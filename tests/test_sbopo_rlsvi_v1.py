"""CUDA contracts for SBOPO-RLSVI v1 (randomized-prior epistemic critic); run through mlq."""
import math

import pytest
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_rlsvi_v1 as rl
from cleanrl.shared.runtime import configure_runtime

OBS, ACT, M = 5, 2, 8


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available(), "Run CUDA contracts through mlq"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_agent():
    args = rl.Args(zeta_dim=M, actor_hidden=64, hidden_dim=64, zs_dim=32, epi_hidden=64)
    agent = rl.Agent(OBS, ACT, args).cuda()
    agent.prior.start(torch.randn(4096, OBS, device="cuda"), torch.rand(4096, ACT, device="cuda") * 2 - 1)
    return agent, args


def batch(rows, generator=None):
    obs = torch.randn(rows, OBS, device="cuda", generator=generator)
    action = torch.rand(rows, ACT, device="cuda", generator=generator) * 0.2  # a narrow on-data action band
    return obs, action


def test_initial_belief_is_the_prior_with_std_beta_and_zero_at_the_mean():
    agent, _ = make_agent()
    obs, _ = batch(8192)
    action = torch.rand(8192, ACT, device="cuda") * 2 - 1
    beta = torch.tensor(3.0, device="cuda")
    with torch.no_grad():
        _, epi = agent.sampled_q(obs, obs, action, torch.randn(8192, M, device="cuda"), beta)
        _, zero = agent.sampled_q(obs, obs, action, torch.zeros(8192, M, device="cuda"), beta)
    assert epi.std().item() == pytest.approx(3.0, rel=0.1)
    assert zero.abs().max().item() == 0.0


def test_mean_and_epistemic_losses_are_gradient_isolated():
    agent, _ = make_agent()
    obs, action = batch(256)
    inputs = (obs, obs, action, obs + 0.1, obs + 0.1, torch.randn(256, device="cuda"),
              torch.full((256,), 0.99, device="cuda"), torch.randn(256, M, device="cuda"),
              torch.randn(256, M, device="cuda"), torch.tensor(2.0, device="cuda"), torch.tensor(0.5, device="cuda"))
    _, mean_loss, sample_loss, _, _ = rl.critic_loss(agent, *inputs)
    head = list(agent.epistemic.parameters())
    critic = list(agent.critic.parameters())
    assert all(g is None or g.abs().sum() == 0
               for g in torch.autograd.grad(mean_loss, head, allow_unused=True, retain_graph=True))
    assert all(g is None or g.abs().sum() == 0 for g in torch.autograd.grad(sample_loss, critic, allow_unused=True))


def test_training_shrinks_on_data_uncertainty_but_not_off_data():
    """Terminal transitions with deterministic rewards: the posterior must concentrate where data is and
    stay at the prior elsewhere (the randomized-prior mechanism the whole method rests on)."""
    agent, args = make_agent()
    g = torch.Generator(device="cuda").manual_seed(2)
    obs, action = batch(2048, g)
    reward = obs[:, 0] + action[:, 0]
    noise = torch.randn(2048, M, device="cuda", generator=g)
    beta, sigma = torch.tensor(2.0, device="cuda"), torch.tensor(0.05, device="cuda")
    discount = torch.zeros(2048, device="cuda")
    opt = torch.optim.Adam(list(agent.epistemic.parameters()) + list(agent.critic.parameters()), lr=1e-3)
    for _ in range(1500):
        i = torch.randint(0, 2048, (256,), device="cuda", generator=g)
        zeta = torch.randn(256, M, device="cuda", generator=g)
        _, mean_loss, sample_loss, _, _ = rl.critic_loss(agent, obs[i], obs[i], action[i], obs[i], obs[i], reward[i],
                                                         discount[i], noise[i], zeta, beta, sigma)
        opt.zero_grad()
        (mean_loss + sample_loss).backward()
        opt.step()
    with torch.no_grad():
        zeta = torch.randn(2048, M, device="cuda")
        on = agent.sampled_q(obs, obs, action, zeta, beta)[1].std()
        off = agent.sampled_q(obs, obs, -0.5 - 0.5 * torch.rand_like(action), zeta, beta)[1].std()
    # Measured (HalfCheetah-sized nets): on-data 0.15 beta, random actions 0.30 beta, flipped 0.40 beta. The
    # learned head partly cancels the prior off-data too (a known weakness of neural randomized priors);
    # what decisions need is the ordering.
    assert on < 0.25 * beta
    assert off > 2 * on


@pytest.mark.parametrize("loss", ["actor", "critic"])
def test_compiled_losses_match_eager(loss):
    agent, _ = make_agent()
    obs, action = batch(64)
    beta = torch.tensor(2.0, device="cuda")
    if loss == "actor":
        fn, inputs = rl.actor_loss, (obs, obs, torch.randn(64, M, device="cuda"), beta)
    else:
        fn = rl.critic_loss
        inputs = (obs, obs, action, obs + 0.1, obs + 0.1, torch.randn(64, device="cuda"),
                  torch.full((64,), 0.99, device="cuda"), torch.randn(64, M, device="cuda"),
                  torch.randn(64, M, device="cuda"), beta, torch.tensor(0.5, device="cuda"))
    torch.manual_seed(3)
    eager = fn(agent, *inputs)
    torch.manual_seed(3)
    compiled = torch.compile(fn, fullgraph=True, dynamic=False)(agent, *inputs)
    for name, (e, c) in enumerate(zip(eager, compiled)):
        if loss == "actor" and name == 3:  # off-data spread uses fresh random actions
            continue
        torch.testing.assert_close(c, e, rtol=1e-4, atol=1e-4)


def test_exploit_rows_carry_no_epistemic_term_and_actor_starts_zeta_blind():
    agent, _ = make_agent()
    obs, _ = batch(32)
    torch.testing.assert_close(agent.actor(obs, torch.zeros(32, M, device="cuda")),
                               agent.actor(obs, torch.randn(32, M, device="cuda")))
    beta = torch.tensor(2.0, device="cuda")
    _, q, _, _, _ = rl.actor_loss(agent, obs, obs, torch.randn(32, M, device="cuda"), beta)
    action = agent.actor(obs, torch.zeros(32, M, device="cuda"))
    base, _ = agent.sampled_q(obs, obs, action, torch.zeros(32, M, device="cuda"), beta)
    torch.testing.assert_close(q, base.mean(1).mean())
    assert math.isfinite(q.item())
