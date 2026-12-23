"""Unit tests for v5 Exact Joint (mu, log_sigma) Activation-Space K-FAC."""

import gc

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v3 import (
    InvariantRecencyLAPBuffer,
    PerceptronAgentV3,
    QSDPerceptronCriticTrainerV3,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v4 import (
    ZeroSyncRolloutEngineV4,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v5 import (
    Args,
    JointHindsightTrustV5,
    JointPerceptronKFACActorTrainerV5,
    validate_args,
)


def _cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("credit_mode", ["backprop", "local"])
def test_v5_joint_kfac_mu_and_sigma_step(credit_mode):
    device = torch.device("cuda")
    torch.manual_seed(1)
    args = validate_args(
        Args(
            num_envs=8,
            num_steps=32,
            num_rounds=2,
            rho=0.0,
            credit_mode=credit_mode,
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
        a_trainer = JointPerceptronKFACActorTrainerV5(agent, args, device)
        hindsight = JointHindsightTrustV5(args)

        obs, _ = envs.reset(seed=1)
        raw_obs = np.asarray(obs, dtype=np.float32)
        prev_term = np.zeros(args.num_envs, dtype=np.float32)
        for _ in range(2):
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
                assert 0.0 <= float(am["actor/sigma_kl_share"]) <= 1.0
    finally:
        envs.close()
        del agent, engine, buf, c_trainer, a_trainer
        _cleanup()
