"""Unit, constant-trace K-FAC, 134-perceptron sigma, and CUDA-graph tests for v3."""

import gc
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.shared.staggered_envs import compute_phase_offsets, run_phase_warmup
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v3 import (
    Args,
    GPURolloutEngineV3,
    InvariantRecencyLAPBuffer,
    PerceptronAgentV3,
    PerceptronKFACActorTrainerV3,
    QSDPerceptronCriticTrainerV3,
    SmoothedHindsightTrustV3,
    TrackingPooledObsNorm,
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
def test_per_perceptron_sigma_matches_full_weight_sampling_and_constant_trace_A():
    device = torch.device("cuda")
    torch.manual_seed(1)
    args = validate_args(Args(num_envs=8, num_steps=16, sigma_mode="per_perceptron"))
    agent = PerceptronAgentV3(_dummy_envs(), args, device)
    layout = agent.layout

    # Give every single perceptron a distinct anisotropic sigma to test exact per-node mapping
    aniso = torch.linspace(0.2, 0.8, layout.act_total_dim, device=device)
    agent.log_sigma_param.copy_(aniso.log())
    agent.sync_sigma()

    x_single = torch.randn(1, 17, device=device)
    x_batch = x_single.expand(4096, -1)
    thetas = agent.mu.unsqueeze(0) + agent.sigma_full.unsqueeze(0) * torch.randn(4096, layout.param_dim, device=device)
    _, a_wt, u_wt = layout.forward_batched_weights(x_batch, thetas, agent.action_mid, agent.action_half)

    eps = torch.randn(4096, layout.act_total_dim, device=device)
    a_lr, (u1, u2, u3), (h0, h1, h2), (r1, r2, r3) = layout.forward_local_reparam(x_batch, agent.mu, agent.sigma_node, eps)
    u_lr = torch.cat((u1, u2, u3), dim=-1)

    assert torch.allclose(a_wt.std(0), a_lr.std(0), atol=0.03)
    assert torch.allclose(u_wt.std(0), u_lr.std(0), atol=0.04)

    # Verify exact constant trace of A_l == d_in + 1 for every layer!
    ones = torch.ones(4096, 1, device=device)
    for li, (h_in, r_in) in enumerate(((h0, r1), (h1, r2), (h2, r3))):
        h_norm = torch.cat((h_in, ones), dim=-1) / r_in
        A_l = (h_norm.T @ h_norm) / 4096.0
        expected_tr = float(layout.layer_fan_ins[li] + 1)
        assert abs(float(A_l.trace()) - expected_tr) < 1e-4, f"L{li} trace {float(A_l.trace())} != {expected_tr}"

    # Verify exact lossless e_node reconstruction with anisotropic per-perceptron sigma
    e_rec = layout.reconstruct_e_node(x_batch[:64], u_lr[:64], agent.mu, agent.sigma_node)
    assert torch.allclose(e_rec, eps[:64].clamp(-10.0, 10.0), atol=1e-4, rtol=1e-4)
    del agent
    _cleanup()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("credit_mode", ["backprop", "local"])
def test_end_to_end_v3_two_round_policy_iteration(credit_mode):
    device = torch.device("cuda")
    torch.manual_seed(2)
    args = validate_args(
        Args(
            num_envs=8,
            num_steps=32,
            num_rounds=2,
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
        engine = GPURolloutEngineV3(agent, args, device)
        obs_norm = TrackingPooledObsNorm(args.num_envs, envs.single_observation_space.shape)
        phases = compute_phase_offsets(args.num_envs, 24, seed=1)
        run_phase_warmup(envs, obs_norm=obs_norm, act_fn=engine.act_warmup, horizon=24, phase_offsets=phases, seed=1)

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
        a_trainer = PerceptronKFACActorTrainerV3(agent, args, device)
        hindsight = SmoothedHindsightTrustV3(args)

        raw_obs = obs_norm.raw.copy()
        prev_term = np.zeros(args.num_envs, dtype=np.float32)

        for _ in range(2):
            m_np = obs_norm.means[0].astype(np.float32)
            s_np = np.sqrt(obs_norm.variances[0] + obs_norm.epsilon).astype(np.float32)
            engine.set_obs_frame(m_np, s_np)
            c_trainer.set_obs_frame(m_np, s_np)
            engine.begin_rollout()

            raw_o_list, raw_n_list, rew_list, term_list, trunc_list = [], [], [], [], []
            for _ in range(args.num_steps):
                act = engine.step_act(raw_obs, prev_term)
                raw_next, r, term, trunc, infos = envs.step(act)
                obs_norm.normalize_step(raw_next, term, trunc, infos)
                raw_o_list.append(raw_obs.copy())
                raw_n_list.append(np.asarray(raw_next, dtype=np.float32))
                rew_list.append(np.asarray(r, dtype=np.float32))
                term_list.append(np.asarray(term, dtype=np.float32))
                trunc_list.append(np.asarray(trunc, dtype=np.float32))
                raw_obs = np.asarray(raw_next, dtype=np.float32)
                prev_term = np.asarray(term, dtype=np.float32)

            buf.add_rollout(
                torch.as_tensor(np.stack(raw_o_list), device=device),
                torch.as_tensor(np.stack(raw_n_list), device=device),
                engine.rollout_u_exec,
                engine.rollout_a_unit,
                torch.as_tensor(np.stack(rew_list), device=device),
                torch.as_tensor(np.stack(term_list), device=device),
                torch.as_tensor(np.stack(trunc_list), device=device),
            )
            for rnd in range(args.num_rounds):
                cm, n_upd = c_trainer.train_round(8)
                assert n_upd == 8
                assert torch.isfinite(cm).all()
                am = a_trainer.update(buf, c_trainer, hindsight, run_hindsight=(rnd == 0), record_hindsight=(rnd == 1))
                for k, v in am.items():
                    assert torch.isfinite(v).all(), f"nonfinite {k} in {credit_mode}"
    finally:
        envs.close()
        del agent, engine, buf, c_trainer, a_trainer
        _cleanup()
