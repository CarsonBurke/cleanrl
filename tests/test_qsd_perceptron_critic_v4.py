"""Unit tests for v4 ZeroSyncRolloutEngineV4 (rho=0 & rho>0) and epistemic-optimistic sigma."""

import gc
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v3 import (
    InvariantRecencyLAPBuffer,
    PerceptronAgentV3,
    QSDPerceptronCriticTrainerV3,
    SmoothedHindsightTrustV3,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v4 import (
    Args,
    PerceptronKFACActorTrainerV4,
    ZeroSyncRolloutEngineV4,
    validate_args,
)


def _dummy_envs(state_dim=17, action_dim=6):
    return SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, shape=(state_dim,), dtype=np.float32),
        single_action_space=gym.spaces.Box(-1.0, 1.0, shape=(action_dim,), dtype=np.float32),
    )


def _cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rho", [0.0, 0.85])
def test_zero_sync_rollout_engine_distribution_and_term_reset(rho):
    device = torch.device("cuda")
    torch.manual_seed(1)
    args = validate_args(Args(num_envs=16, num_steps=64, rho=rho))
    agent = PerceptronAgentV3(_dummy_envs(), args, device)
    engine = ZeroSyncRolloutEngineV4(agent, args, device)
    engine.begin_rollout()

    obs_np = np.zeros((16, 17), dtype=np.float32)
    term_np = np.zeros(16, dtype=np.float32)
    for step in range(64):
        term_np[0] = 1.0 if step == 32 else 0.0
        a = engine.step_act(step, obs_np, term_np)
        assert a.shape == (16, 6)
        assert np.isfinite(a).all()
    engine.upload_rollout()
    assert torch.isfinite(engine.rollout_u_exec).all()
    assert torch.isfinite(engine.rollout_a_unit).all()

    # Verify OU correlation on u1 when rho > 0 (and independence when rho == 0)
    u1 = engine.rollout_u_exec[:, 1:, :64]  # non-resetting envs, obs=0 -> u1 = b1 + delta_b1
    u1_c = u1 - u1.mean(dim=(0, 1), keepdim=True)
    corr1 = float((u1_c[:-1] * u1_c[1:]).mean() / u1_c.var().clamp_min(1e-8))
    if rho == 0.0:
        assert abs(corr1) < 0.08, f"rho=0 should be uncorrelated, got {corr1}"
    else:
        assert abs(corr1 - rho) < 0.06, f"rho={rho} lag-1 corr mismatch: {corr1}"
    del agent, engine
    _cleanup()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("credit_mode", ["backprop", "local"])
def test_v4_epistemic_optimism_step(credit_mode):
    device = torch.device("cuda")
    torch.manual_seed(2)
    args = validate_args(
        Args(
            num_envs=8,
            num_steps=32,
            num_rounds=2,
            rho=0.0,
            credit_mode=credit_mode,
            sigma_optimism=1.5,
            ensemble_heads=4,
            history_span=2,
            critic_batch_size=32,
            critic_graph_block_size=4,
            critic_updates_per_rollout=16,
            target_update_samples=256,
            actor_grad_states=64,
            actor_val_states=64,
            compile=True,
        )
    )
    envs = gym.vector.SyncVectorEnv([lambda: gym.make("HalfCheetah-v4") for _ in range(args.num_envs)])
    try:
        agent = PerceptronAgentV3(envs, args, device)
        engine = ZeroSyncRolloutEngineV4(agent, args, device)
        buf = InvariantRecencyLAPBuffer(
            args.history_span,
            args.num_steps,
            args.num_envs,
            args.history_decay,
            agent.state_dim,
            agent.layout.act_total_dim,
            agent.action_dim,
            device,
        )
        c_trainer = QSDPerceptronCriticTrainerV3(agent, buf, args, device)
        a_trainer = PerceptronKFACActorTrainerV4(agent, args, device)
        hindsight = SmoothedHindsightTrustV3(args)

        obs, _ = envs.reset(seed=1)
        raw_obs = np.asarray(obs, dtype=np.float32)
        prev_term = np.zeros(args.num_envs, dtype=np.float32)
        engine.begin_rollout()
        ro, rn, rw, tm, tr = [], [], [], [], []
        for s in range(args.num_steps):
            act = engine.step_act(s, raw_obs, prev_term)
            raw_next, r, term, trunc, _ = envs.step(act)
            ro.append(raw_obs.copy())
            rn.append(np.asarray(raw_next, dtype=np.float32))
            rw.append(np.asarray(r, dtype=np.float32))
            tm.append(np.asarray(term, dtype=np.float32))
            tr.append(np.asarray(trunc, dtype=np.float32))
            raw_obs = np.asarray(raw_next, dtype=np.float32)
            prev_term = np.asarray(term, dtype=np.float32)
        engine.upload_rollout()
        buf.add_rollout(
            torch.as_tensor(np.stack(ro), device=device),
            torch.as_tensor(np.stack(rn), device=device),
            engine.rollout_u_exec,
            engine.rollout_a_unit,
            torch.as_tensor(np.stack(rw), device=device),
            torch.as_tensor(np.stack(tm), device=device),
            torch.as_tensor(np.stack(tr), device=device),
        )
        for rnd in range(args.num_rounds):
            cm, _ = c_trainer.train_round(8)
            assert torch.isfinite(cm).all()
            am = a_trainer.update(buf, c_trainer, hindsight, run_hindsight=(rnd == 0), record_hindsight=(rnd == 1))
            for k, v in am.items():
                assert torch.isfinite(v).all(), f"nonfinite {k}"
    finally:
        envs.close()
        del agent, engine, buf, c_trainer, a_trainer
        _cleanup()
