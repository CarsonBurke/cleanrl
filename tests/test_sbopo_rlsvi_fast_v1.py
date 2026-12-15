"""Compare fast RLSVI against the frozen v3 implementation on ROCm via mlq."""
import pytest
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_rlsvi_fast_v1 as fast
from cleanrl.sbopo import ppo_continuous_action_sbopo_rlsvi_v3 as ref
from cleanrl.shared.runtime import configure_runtime


@pytest.fixture
def agent():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    return fast.Agent(17, 6, fast.Args()).cuda()


def rand(*shape):
    return torch.randn(*shape, device="cuda")


@pytest.mark.parametrize("compiled", [False, True])
@torch.no_grad()
def test_per_draw_bootstrap(agent, compiled):
    obs, codes = rand(513, 17), rand(15, 16)
    fn = torch.compile(fast.bootstrap_chunk, dynamic=False, fullgraph=True) if compiled else fast.bootstrap_chunk
    expected = ref.bootstrap_chunk(agent, obs, codes)
    actual = fn(agent, obs, codes)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    mixed = fast.bootstrap_chunk(agent, obs, codes, bf16=True)
    torch.testing.assert_close(mixed[0], expected[0], atol=2e-6, rtol=2e-5)
    assert mixed[1].dtype == torch.float32 and mixed[1].isfinite().all()


def test_merged_actor_gradients(agent):
    obs, other, codes = rand(1024, 17), rand(1024, 17), rand(15, 16)
    sample = torch.randint(0, 15, (1024,), device="cuda")
    inputs = (agent, obs, other, agent.features.cell(other), sample, codes, rand(15, 128, 30))
    params = (*agent.exploit.parameters(), *agent.thompson.parameters())
    expected, actual = ref.actor_loss(*inputs), fast.actor_loss(*inputs)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual[0], params), torch.autograd.grad(expected[0], params))


@torch.no_grad()
def test_four_sweeps_partial_chunk(agent):
    n = 4099
    obs, nxt, action = rand(n, 17), rand(n, 17), rand(n, 6).tanh()
    hats = agent.features.hats(action)
    cell, next_cell = agent.features.cell(obs), agent.features.cell(nxt)
    window = dict(obs=obs, next_obs=nxt, action=action, hats=hats, reward=rand(n),
                  discount=0.99 * (rand(n) > -2), noise=rand(n, 15))
    gram = ref.block_gram(cell, hats, 128)
    prior, codes = rand(15, 128, 30), rand(15, 16)

    def fit(module):
        return module.fit_draws(agent, module.bootstrap_chunk, window, cell, next_cell, gram, prior.clone(),
                                codes, prior, 0.2, 1e-3, 4, 1024)

    expected, actual = fit(ref), fit(fast)
    assert (actual - expected).norm() / expected.norm() < 1e-5
    unseen = gram.diagonal(dim1=1, dim2=2) == 0
    torch.testing.assert_close(actual[:, unseen], prior[:, unseen], atol=0, rtol=0)
