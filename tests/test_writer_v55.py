from contextlib import closing
from functools import partial

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_mixed_v49 import Lifetimes
from cleanrl.weight_belief.evolved_writer_mixed_v55 import ACTING, RHO_REF, GaussianPopulation

GENES = 223


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def reference(p, x, s, flags):
    """Independent float64 implementation given the kernel's own draws."""
    learn, show, scaled = flags
    x, m, rho = x.double(), s["m"], s["rho"]
    n = len(x)
    lam, beta = p.rates[:, 0].double(), p.rates[:, 1].double()
    r = x[:, 17]
    surprise = torch.zeros_like(r)
    if not s["fresh"]:
        if s["weight"].any():
            surprise = r - s["total"]/s["weight"]
        s["total"] = s["total"] + beta*(r-s["total"])
        s["weight"] = s["weight"] + beta*(1-s["weight"])
    s["fresh"] = False
    eps = p.draw.double().view(n, 44, 4)
    sigma = F.softplus(rho)
    w = m + s["radius"]/176**.5*sigma*eps
    f = torch.cat((x[:, :8], .1*x[:, 8:17], s["previous"], x[:, 17:], x.new_ones(n, 1)), 1)
    h = torch.einsum("nk,nkj->nj", f, w[:, :25]).tanh()
    z = torch.einsum("nk,nkj->nj", f, m[:, :25])
    hm = z.tanh()
    act = torch.einsum("nk,njk->nj", h, w[:, 32:38]).tanh()
    heads = torch.einsum("nk,njk->nj", hm, m[:, 38:41])
    alpha = F.softplus(heads[:, 2]-6.9072552373)
    src, dst = torch.zeros_like(m), hm[:, None].expand(-1, 44, -1).clone()
    src[:, :25], dst[:, :25] = f[..., None], h[:, None]
    src[:, 32:38], dst[:, 32:38] = h[:, None], act[..., None]
    src[:, 38:41], dst[:, 38:41] = hm[:, None], heads[..., None]
    credit = surprise[:, None, None]*s["trace"]*show
    position = p.position.double().view(1, 44, 4, 4).expand(n, -1, -1, -1)
    own = torch.stack((rho-RHO_REF, credit[:, 0].view_as(m), credit[:, 1].view_as(m)), -1)
    query = torch.cat((torch.stack((m, src, dst), -1), position, own), -1)
    rule = torch.cat((m[:, 25:32], m[:, 41:44]), 1)
    q = (torch.einsum("nijq,nqk->nijk", query, rule) + z[:, None, None]).tanh()
    d, d_rho = torch.einsum("nijk,nk->nij", q, m[:, 38]), torch.einsum("nijk,nk->nij", q, m[:, 39])
    move = alpha[:, None, None]*d*((sigma/.1)**2 if scaled else 1)
    new = m + move
    s["m"] = new*s["radius"]/new.norm(dim=(1, 2), keepdim=True)
    s["rho"] = rho + learn*.01*d_rho
    mask = torch.zeros(44, 1, device=x.device, dtype=x.dtype)
    mask[ACTING] = 1
    gain = (1-lam*lam).sqrt()[:, None]
    e1, e2 = (eps*mask).flatten(1), ((eps**2-1)/2**.5*mask).flatten(1)
    s["trace"] = lam[:, None, None]*s["trace"] + gain[..., None]*torch.stack((e1, e2), 1)
    s["previous"] = act
    return act


@pytest.mark.parametrize("flags", [(1, 1, 0), (1, 1, 1), (0, 1, 1), (1, 0, 0)])
def test_kernel_matches_reference(flags):
    learn, show, scaled = map(bool, flags)
    p = GaussianPopulation(16, native=True, learn_sigma=learn, show_draws=show, variance_scaled=scaled)
    g = torch.randn(16, GENES, device="cuda")*.4
    # Large rates make every term visible within a few decisions.
    g[:, 160:164] = 3*torch.randn(16, 4, device="cuda")
    p.reset(g)
    p.boundary()
    s = dict(m=p.w.double(), rho=p.rho.double(), radius=p.radius.double(), previous=p.previous.double(),
             trace=p.trace.double(), total=torch.zeros(16, device="cuda", dtype=torch.float64),
             weight=torch.zeros(16, device="cuda", dtype=torch.float64), fresh=True)
    for t in range(12):
        x = torch.randn(16, 18, device="cuda")
        if t == 6:
            p.boundary()
            s["trace"].zero_()
            s["previous"].zero_()
            s["fresh"] = True
        p.step(x)
        act = reference(p, x, s, flags)
        close = partial(torch.testing.assert_close, rtol=2e-4, atol=2e-4)
        close(p.previous.double(), act)
        close(p.w.double(), s["m"])
        close(p.rho.double(), s["rho"])
        close(p.trace.double(), s["trace"])
    if not learn:
        assert torch.equal(p.rho, p.initial_rho)
    else:
        assert not torch.equal(p.rho, p.initial_rho)


def test_noise_reaches_actions_but_never_the_stored_mean():
    p = GaussianPopulation(4096, native=False)
    g = (torch.randn(1, GENES, device="cuda")*.4).repeat(4096, 1)
    p.reset(g)
    p.boundary()
    # Independent streams on one genome and one observation.
    p.counter.copy_(torch.arange(4096, device="cuda") << 40)
    x = torch.randn(1, 18, device="cuda").repeat(4096, 1)
    p.enabled.zero_()
    p.step(x)
    assert p.previous.std(0).min() > 1e-3
    assert torch.equal(p.w, p.initial) and torch.equal(p.rho, p.initial_rho)
    eps = p.draw.view(-1, 44, 4)
    acting = eps[:, ACTING]
    assert abs(acting.mean()) < .01 and abs(acting.std()-1) < .01
    writer = [i for i in range(44) if i not in ACTING]
    assert not eps[:, writer].any()


def test_persistence_correlates_draws_and_mirrored_genomes_share_them():
    p = GaussianPopulation(512, persistent=True)
    g = torch.randn(512, GENES, device="cuda")*.15
    p.reset(g)
    p.boundary()
    p.counter.copy_(torch.arange(256, device="cuda").repeat(2) << 40)
    p.rates[:, 2] = .9
    x = torch.randn(512, 18, device="cuda")
    p.step(x)
    first = p.draw.view(-1, 44, 4)[:, ACTING].clone()
    p.step(x)
    second = p.draw.view(-1, 44, 4)[:, ACTING]
    assert abs((first*second).mean()-.9) < .02 and abs(second.std()-1) < .02
    assert torch.equal(second[:256], second[256:])


def test_draw_credit_moves_the_mean_toward_reward():
    """A hand-built rule using only surprise times draw must climb either sign.

    Hold everything except the credited actor path at birth. Otherwise writes to
    the rule's own inputs add a drift common to both signs.
    """
    learnable = torch.zeros(44, 4, dtype=torch.bool, device="cuda")
    learnable[24, 0] = learnable[32, 0] = True
    final = {}
    for sign in (1., -1.):
        p = GaussianPopulation(512, native=True)
        g = torch.zeros(512, GENES, device="cuda")
        g[:, 24*4] = 1.        # bias drives hidden unit 0
        g[:, 42*4+1] = 3.      # credit_mean -> rule unit 1
        g[:, 38*4+1] = 1.      # rule unit 1 -> mean write
        g[:, 40*4] = 6.        # step size near 0.09
        p.reset(g)
        p.boundary()
        p.counter.copy_(torch.arange(512, device="cuda") << 40)
        x = torch.zeros(512, 18, device="cuda")
        for _ in range(400):
            x[:, 17] = sign*10*p.step(x)["action"][:, 0]
            p.w.copy_(torch.where(learnable, p.w, p.initial))
        w = p.w
        final[sign] = (w[:, 24].tanh()*w[:, 32]).sum(1).tanh()
    gap = final[1.]-final[-1.]
    assert gap.mean() > 5*gap.std()/512**.5
    assert final[1.].mean() > 0 > final[-1.].mean()


def test_erase_restores_both_moments_and_runs_repeat():
    runner = Lifetimes(16, 1, native=True, population=partial(GaussianPopulation, variance_scaled=True))
    bank = torch.randn(16, GENES, device="cuda")*.15
    seeds = np.random.default_rng(1).integers(10000000, size=(5, 16))
    with closing(make_mujoco_vector_env("Hopper-v4", 16, num_threads=2, max_episode_steps=1001, copy=False)) as env:
        live, ages = runner.run(env, bank, seeds, [256]*5)
        assert (ages < 256).any()
        assert not torch.equal(runner.pop.w, runner.pop.initial)
        assert set(np.shape(v) for v in runner.pop.lifetime_metrics(slice(None), int(ages.sum())+80).values()) == {()}
        runner.pop.erase()
        assert torch.equal(runner.pop.w, runner.pop.initial)
        assert torch.equal(runner.pop.rho, runner.pop.initial_rho)
        assert not runner.pop.reward_state.any()
        erased, _ = runner.run(env, bank, seeds, [256]*5, erase=True)
        np.testing.assert_array_equal(live[0], erased[0])
        again, _ = runner.run(env, bank, seeds, [256]*5)
        np.testing.assert_array_equal(live, again)
