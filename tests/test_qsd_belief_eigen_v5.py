"""qsd_belief_eigen_v5's eigenbasis Adam against speed_v1's Adam kernel and its own invariants.

1. With identity bases a run of critic steps equals speed_v1's fused Adam kernel.
2. The basis rows are autograd's layer inputs and output gradients, and the bases diagonalize their second moments.
3. A basis change keeps the first moment in weight space and never loses second-moment mass or inflates an Adam step.
4. Graph capture leaves weights and moments untouched.
"""
import torch

import cleanrl.ppo_continuous_action_qsd_belief_eigen_v5 as eigen
import tests.test_qsd_belief_critic_v3 as v3
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import FastEnsCriticV1
from tests.test_qsd_belief_critic_v3 import envs, runtime  # noqa: F401  (fixtures)

CACHES = ("cached_oano", "cached_sa_emb", "cached_target_zs", "cached_alpha", "cached_beta", "cached_rew", "cached_term",
          "cached_prior", "cached_targets", "min_target", "max_target", "block_sums")


def make(envs, cls):  # noqa: F811
    donor = v3.make_trainer(envs, belief_sample=False)
    args = eigen._base_validate_args(eigen.Args(**{k: v for k, v in vars(donor.args).items() if not k.startswith(("belief", "critic_belief"))}))
    t = cls(donor.agent, donor.buffer, args, v3.DEVICE)
    with torch.no_grad():
        for name in CACHES:
            getattr(t, name).copy_(getattr(donor, name))
    t.cache_generation, t._cached_enc_version = 1, t.target_version
    t._prepare_enc_segment()
    return t


def run(t, steps, pin_sampling=False):
    """pin_sampling: undo each step's priority writes. A rounding-level TD difference otherwise moves a sampled row
    by one and the two runs train on different batches within a few steps."""
    torch.manual_seed(7)
    priorities = [t.buffer.raw_priority, t.buffer.eff_priority, t.block_sums] if pin_sampling else []
    saved = [x.clone() for x in priorities]
    with torch.no_grad():
        for i in range(steps):
            t._crit_step_5k(i + 1, log_metrics=False)
            for x, value in zip(priorities, saved):
                x.copy_(value)
        t.critic_opt.advance_step(steps)


def test_identity_basis_is_speed_v1_adam(envs):  # noqa: F811
    results = []
    for cls in (FastEnsCriticV1, eigen.EigenAdamCritic):
        t = make(envs, cls)
        start = t.critic_opt.master.clone()
        run(t, 8, pin_sampling=True)
        results.append(t.critic_opt.master - start)
    assert results[0].norm() > 0
    assert v3.rel_err(results[1], results[0]) < 0.02


def test_basis_rows_and_diagonalization(envs):  # noqa: F811
    t = make(envs, eigen.EigenAdamCritic)
    torch.manual_seed(3)
    inputs, grads = t._basis_rows()
    total = [torch.einsum("kni,kno->kio", torch.nn.functional.pad(x, (0, 1), value=1.0), g) for x, g in zip(inputs, grads)]
    weights = [torch.cat(layer.master, 1).detach().requires_grad_() for layer in t.layers]
    h = torch.nn.functional.pad(inputs[0], (0, 1), value=1.0) @ weights[0]
    h = torch.cat((h / h.abs().mean(-1, keepdim=True), inputs[1][..., 256:]), -1)
    for w in weights[1:3]:
        h = torch.nn.functional.elu(torch.nn.functional.pad(h, (0, 1), value=1.0) @ w)
    q = torch.nn.functional.pad(h, (0, 1), value=1.0) @ weights[3]
    for got, want in zip(total, torch.autograd.grad(q.sum(), weights)):
        assert v3.rel_err(got, want) < 1e-3
    t.set_basis()
    torch.manual_seed(3)
    for layer, x, g in zip(t.layers, *t._basis_rows()):
        for rows in layer.project(x, g):
            energy = rows.square().mean(1)
            assert torch.allclose(energy.sum(1), rows.square().sum(-1).mean(1), rtol=1e-3)
        identity = layer.u_in.mT @ layer.u_in
        assert (identity - torch.eye(identity.shape[-1], device=v3.DEVICE)).abs().max() < 1e-3


def test_basis_change_keeps_the_moments(envs):  # noqa: F811
    t = make(envs, eigen.EigenAdamCritic)
    run(t, 8)
    before = [(layer.rotate(layer.m), layer.v.sum((1, 2))) for layer in t.layers]
    t.set_basis()
    for layer, (m, trace) in zip(t.layers, before):
        assert v3.rel_err(layer.rotate(layer.m), m) < 2e-3
        assert (layer.v.sum((1, 2)) >= trace * (1 - 1e-3)).all()
        assert (layer.v >= 0).all()


def test_basis_change_does_not_inflate_the_step(envs):  # noqa: F811
    """Near-collinear inputs that change after the moments formed: v4's re-measured v left m without variance."""
    t = make(envs, eigen.EigenAdamCritic)
    run(t, 32)
    sa = t.cached_sa_emb[:, : t.sa_dim]
    sa.copy_(sa[:, :1].expand_as(sa) * torch.linspace(0.5, 1.5, t.sa_dim, device=v3.DEVICE))
    t.set_basis()
    correction1, correction2 = 1 - 0.9**32, 1 - 0.999**32
    for layer in t.layers:
        assert ((layer.m / correction1).abs() / (layer.v / correction2).sqrt().clamp_min(1e-12)).max() < 1.001


def test_capture_preserves_the_optimizer(envs):  # noqa: F811
    t = make(envs, eigen.EigenAdamCritic)
    run(t, 4)
    state = [t.critic_opt.master, t.critic_opt.shadow, *(x for layer in t.layers for x in (layer.m, layer.v))]
    saved = [x.clone() for x in state]
    t.capture()
    assert all(torch.equal(a, b) for a, b in zip(state, saved))
    t.joint_block_graph.replay()
    assert not torch.equal(state[0], saved[0]) and torch.isfinite(state[0]).all()
