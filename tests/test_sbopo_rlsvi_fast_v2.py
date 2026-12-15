"""End-to-end posterior and actor checks against the RLSVI v4 objective via mlq."""
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_rlsvi_fast_v2 as fast
from cleanrl.sbopo import ppo_continuous_action_sbopo_rlsvi_v4 as ref
from cleanrl.shared.runtime import configure_runtime


def test_partial_groups_and_compiled_bootstrap():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    torch.backends.cuda.preferred_linalg_library("cusolver")
    args = fast.Args(hash_planes=3)
    agent = fast.Agent(17, 6, args).cuda()
    n, k = 2051, 7

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    obs, nxt = rand(n, 17), rand(n, 17)
    data = dict(obs=obs, next_obs=nxt, action=rand(n, 6).tanh(), noise=rand(n, k),
                discount=0.99 * (rand(n) > -2), reward=rand(n))
    cell, successor = agent.features.cell(obs), agent.features.cell(nxt)
    codes, prior = rand(k, 16), rand(k, 8, 30)
    inputs = (data, cell, successor, prior, 0.2, 1e-4, 3, 512, codes, True)
    stats = fast.SolveStats()
    compiled = torch.compile(fast.bootstrap_chunk, dynamic=False, fullgraph=True, options={"triton.cudagraphs": False})
    weights, count = fast.fit_draws(agent, compiled, *inputs, stats=stats)
    expected, expected_count = ref.fit_draws(agent, ref.bootstrap_chunk, *inputs)
    torch.testing.assert_close(weights, expected, atol=5e-5, rtol=5e-5)
    assert abs(count - expected_count) < 1e-6
    assert stats.max_residual <= 1e-10 and stats.retries == stats.failures
    samples = torch.randint(k, (n,), device="cuda")
    actors = (agent, obs, nxt, successor, samples, codes, weights)
    params = (*agent.exploit.parameters(), *agent.thompson.parameters())
    grads = torch.autograd.grad(fast.actor_loss(*actors)[0], params)
    torch.testing.assert_close(grads, torch.autograd.grad(ref.actor_loss(*actors)[0], params))
    cg_stats = fast.SolveStats()
    cg_weights, cg_count = fast.fit_draws(agent, compiled, *inputs, stats=cg_stats, initial=prior)
    torch.testing.assert_close(cg_weights, weights, atol=5e-5, rtol=5e-5)
    assert abs(cg_count - count) < 1e-6 and cg_stats.max_residual <= 1e-10
