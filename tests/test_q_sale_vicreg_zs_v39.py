"""Contracts for q_sale v39: v26 plus a VICReg variance/covariance term on the SALE zs embedding."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleanrl.ppo_continuous_action_q_sale_vicreg_zs_v39 import (
    Agent,
    Args,
    CriticTrainer,
    LAPBuffer,
    entropy_effective_rank,
    validate_args,
    vicreg_terms,
)
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v39 trains on CUDA")


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(0)


def test_vicreg_terms_match_a_direct_reference():
    z = torch.randn(64, 8, dtype=torch.float64)*torch.linspace(.2, 2., 8, dtype=torch.float64)
    z[:, 1] = z[:, 0]  # a fully redundant pair
    hinge, covariance = vicreg_terms(z)
    cov = torch.cov(z.T)
    assert hinge.item() == pytest.approx(F.relu(1-(cov.diagonal()+1e-4).sqrt()).mean().item())
    assert covariance.item() == pytest.approx(((cov-torch.diag(cov.diagonal())).square().sum()/8).item())


def test_hinge_is_inactive_on_wide_dimensions_and_covariance_pushes_toward_decorrelation():
    z = (3*torch.randn(256, 4)).requires_grad_()
    hinge, _ = vicreg_terms(z)
    hinge.backward()
    assert hinge.item() == 0 and torch.count_nonzero(z.grad) == 0
    base = torch.randn(256, 1)
    z = torch.cat((base, base+.1*torch.randn(256, 1)), 1).requires_grad_()
    _, covariance = vicreg_terms(z)
    covariance.backward()
    with torch.no_grad():
        stepped = z-1e-2*z.grad
    assert vicreg_terms(stepped)[1] < covariance


def test_entropy_rank_counts_isotropic_directions():
    z = torch.cat((torch.randn(20000, 5), torch.zeros(20000, 3)), 1)
    assert entropy_effective_rank(z).item() == pytest.approx(5., rel=2e-2)


@pytest.mark.parametrize("compiled", [False, True])
def test_encoder_step_logs_the_three_terms_and_trains(compiled):
    args = validate_args(Args(num_envs=2, num_steps=8, actor_gradient_batch_size=16, hidden_dim=16, zs_dim=8,
                              critic_batch_size=8, critic_updates_per_rollout=4, target_update_samples=16,
                              compile=compiled))
    spaces = SimpleNamespace(single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32),
                             single_observation_space=gym.spaces.Box(-np.inf, np.inf, (4,), np.float32))
    agent = Agent(spaces, args).cuda()
    buffer = LAPBuffer(args.batch_size, 4, 2, torch.device("cuda"))
    trainer = CriticTrainer(agent, buffer, args, torch.device("cuda"))
    shape = (args.num_steps, args.num_envs)
    envs = torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(*shape, -1)
    zeros = torch.zeros(*shape, device="cuda")
    buffer.add({"raw_observations": torch.randn(*shape, 4, device="cuda"),
                "raw_next": torch.randn(*shape, 4, device="cuda"),
                "native_actions": torch.rand(*shape, 2, device="cuda").clamp(.01, .99),
                "raw_rewards": torch.randn(*shape, 1, device="cuda"), "env_ids": envs, "clusters": envs},
               zeros, zeros, fresh=True)
    before = [p.detach().clone() for p in agent.encoder.zs1.parameters()]
    metrics = dict(zip(trainer.metric_names, trainer.train_rollout().tolist()))
    total = metrics["zs_prediction_mse"]+args.zs_variance_coef*metrics["zs_variance_hinge"] \
        + args.zs_covariance_coef*metrics["zs_offdiag_covariance"]
    assert metrics["encoder_loss"] == pytest.approx(total, rel=1e-5)
    assert metrics["zs_variance_hinge"] > 0
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.encoder.zs1.parameters()))
