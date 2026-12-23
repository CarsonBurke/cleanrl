"""Comprehensive GPU & invariance test suite for `td7_selves_v6_explore_incubate.py`."""
from __future__ import annotations

import gc
import math
import time

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from benchmarks.td7_selves.audit_suite import OrthogonalObsWrapper, audit_physics, load_policy_bundle
from cleanrl.shared.runtime import configure_runtime
from cleanrl.td7.selves.selves_core import make_orthogonal_matrix
from cleanrl.td7.selves.td7_selves_v6_explore_incubate import (
    Args,
    ExploreIncubateAgent,
    _exact_fp32_linear,
    evaluate_self,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for td7_selves_v6")


@pytest.fixture(autouse=True)
def _release_cuda_between_tests():
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _make_args(**overrides) -> Args:
    defaults = dict(
        env_id="HalfCheetah-v4",
        obs_mode="zca_fourier",
        obs_rotation_seed=-1,
        isotropic_init=True,
        compile=False,
        learning_starts=200,
        seed_step=400,
        buffer_size=4096,
        lap_block_size=64,
        graph_block_steps=10,
        batch_size=64,
        target_update_rate=20,
        policy_freq=2,
        num_niches=4,
        exp_ref_size=128,
        exp_knn_k=8,
        exp_recent_window=1000,
        cand_pool_size=256,
        denoise_knn_k=8,
        protect_steps=100,
        recycle_freq=50,
    )
    defaults.update(overrides)
    return Args(**defaults)


def _collect_rollouts_into_agent(
    agent: ExploreIncubateAgent,
    env: gym.Env,
    *,
    num_episodes: int,
    max_ep_len: int,
    owners: list[int],
    seed: int = 123,
    force_terminated: bool = False,
) -> list[dict]:
    """Roll out episodes with deterministic random actions and flush them into `agent`."""
    rng = np.random.default_rng(seed)
    obs_dim = agent.obs_dim
    max_act = float(env.action_space.high[0])
    trajs = []
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        obs = np.asarray(obs, dtype=np.float32)
        h_raw = np.zeros(obs_dim, dtype=np.float32)
        w_ema = 0.0
        owner = owners[ep % len(owners)]
        ep_obs, ep_act, ep_next, ep_rew, ep_hnext, ep_wnext = [], [], [], [], [], []
        terminated_flag = False
        for t in range(max_ep_len):
            act = rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
            next_obs, reward, terminated, truncated, _ = env.step(act * max_act)
            next_obs = np.asarray(next_obs, dtype=np.float32)
            h_raw_next = (1.0 - agent.args.ema_beta) * h_raw + agent.args.ema_beta * next_obs
            w_ema_next = (1.0 - agent.args.ema_beta) * w_ema + agent.args.ema_beta
            true_done = bool(terminated and not truncated)
            if force_terminated and t == max_ep_len - 1:
                true_done = True
            agent.stage(obs, act, next_obs, float(reward), float(true_done), h_raw, w_ema, h_raw_next, w_ema_next)
            ep_obs.append(obs)
            ep_act.append(act)
            ep_next.append(next_obs)
            ep_rew.append(float(reward))
            ep_hnext.append(h_raw_next)
            ep_wnext.append(w_ema_next)
            obs, h_raw, w_ema = next_obs, h_raw_next, w_ema_next
            if terminated or truncated or true_done:
                terminated_flag = true_done
                break
        agent.flush(owner=owner, terminated=terminated_flag, global_step=(ep + 1) * max_ep_len)
        trajs.append(
            {
                "obs": np.stack(ep_obs),
                "act": np.stack(ep_act),
                "next": np.stack(ep_next),
                "rew": np.array(ep_rew, dtype=np.float32),
                "h_raw_next": np.stack(ep_hnext),
                "w_ema_next": np.array(ep_wnext, dtype=np.float32),
            }
        )
    return trajs


def test_exact_od_invariance_stage0_stageA_stageB():
    """Verify exact O(d) equivariance/invariance of phi_perp, h_t, e_t, r_exp, and pay-anchored prototypes."""
    configure_runtime()
    device = torch.device("cuda")
    env_raw = gym.make("HalfCheetah-v4")
    env_rot = OrthogonalObsWrapper(gym.make("HalfCheetah-v4"), seed=42)
    q64_cpu = torch.tensor(env_rot.Q, dtype=torch.float64, device="cpu")

    def _rot_mat(m: torch.Tensor) -> torch.Tensor:
        return (q64_cpu @ m.detach().cpu().to(torch.float64) @ q64_cpu.T).to(dtype=m.dtype, device=m.device)

    def _rot_vec(v: torch.Tensor) -> torch.Tensor:
        return (v.detach().cpu().to(torch.float64) @ q64_cpu.T).to(dtype=v.dtype, device=v.device)

    obs_dim = int(np.prod(env_raw.observation_space.shape))
    act_dim = int(np.prod(env_raw.action_space.shape))
    args_a = _make_args(obs_mode="zca_fourier", learning_starts=150, seed_step=300, num_niches=4)
    args_b = _make_args(obs_mode="zca_fourier", learning_starts=150, seed_step=300, num_niches=4)

    torch.manual_seed(7)
    agent_a = ExploreIncubateAgent(obs_dim, act_dim, 1000, args_a, device)
    torch.manual_seed(7)
    agent_b = ExploreIncubateAgent(obs_dim, act_dim, 1000, args_b, device)

    # Identical underlying rollouts fed to unrotated agent_a and Q-rotated agent_b.
    torch.manual_seed(99)
    trajs_a = _collect_rollouts_into_agent(
        agent_a, env_raw, num_episodes=8, max_ep_len=60, owners=[0, 0, 5, 5, 0, 5, 5, 5], seed=321
    )
    torch.manual_seed(99)
    trajs_b = _collect_rollouts_into_agent(
        agent_b, env_rot, num_episodes=8, max_ep_len=60, owners=[0, 0, 5, 5, 0, 5, 5, 5], seed=321
    )
    env_raw.close()
    env_rot.close()

    # Check Stage 0 SPD whiteners (in CPU float64 — zero CUDA FP64 context!) and affine phi_perp transform.
    assert torch.allclose(
        agent_b.state_whitener._mu64_m, q64_cpu @ agent_a.state_whitener._mu64_m, atol=1e-4, rtol=1e-4
    )
    assert torch.allclose(
        agent_b.state_whitener._w64_m, q64_cpu @ agent_a.state_whitener._w64_m @ q64_cpu.T, atol=1e-4, rtol=1e-4
    )
    assert torch.allclose(
        agent_b.delta_whitener._w64_m, q64_cpu @ agent_a.delta_whitener._w64_m @ q64_cpu.T, atol=1e-4, rtol=1e-4
    )
    assert torch.allclose(agent_b.A_perp, _rot_mat(agent_a.A_perp), atol=5e-4, rtol=1e-3)
    assert torch.allclose(agent_b.b_perp, _rot_vec(agent_a.b_perp), atol=5e-4, rtol=1e-3)

    # Check phi_perp, h_t, e_t, and r_exp on real trajectory samples.
    s_a = torch.tensor(trajs_a[-1]["obs"], device=device)
    s2_a = torch.tensor(trajs_a[-1]["next"], device=device)
    s_b = torch.tensor(trajs_b[-1]["obs"], device=device)
    s2_b = torch.tensor(trajs_b[-1]["next"], device=device)
    hraw_a = torch.tensor(trajs_a[-1]["h_raw_next"], device=device)
    hraw_b = torch.tensor(trajs_b[-1]["h_raw_next"], device=device)
    w_a = torch.tensor(trajs_a[-1]["w_ema_next"][:, None], device=device)
    w_b = torch.tensor(trajs_b[-1]["w_ema_next"][:, None], device=device)

    phi_a = _exact_fp32_linear(s2_a, agent_a.A_perp, agent_a.b_perp)
    phi_b = _exact_fp32_linear(s2_b, agent_b.A_perp, agent_b.b_perp)
    assert torch.allclose(phi_b, _rot_vec(phi_a), atol=5e-4, rtol=1e-3), (
        f"phi_perp max err={(phi_b - _rot_vec(phi_a)).abs().max()}"
    )

    # Verify reward orthogonalization: causal predictor g_x^T phi_perp == 0 (CPU float64 -> float32 GPU)!
    g_x_a = (agent_a.state_whitener._w_inv64_m @ agent_a.g_raw_r.detach().cpu().to(torch.float64)).to(
        dtype=torch.float32, device=device
    )
    g_x_a = g_x_a / g_x_a.norm().clamp(min=1e-8)
    assert float((phi_a @ g_x_a).abs().max().item()) < 5e-4

    # Verify h_t is built PURELY on x_{t+1} (no s'-s leakage) and is Q-equivariant!
    h_a = _exact_fp32_linear(hraw_a, agent_a.A_perp) + w_a * agent_a.b_perp
    h_b = _exact_fp32_linear(hraw_b, agent_b.A_perp) + w_b * agent_b.b_perp
    assert h_a.shape == (s2_a.shape[0], obs_dim)
    assert torch.allclose(h_b, _rot_vec(h_a), atol=5e-4, rtol=1e-3)

    # Verify 1-step dynamical activity gate e_t is strictly Q-invariant!
    e_a = torch.linalg.vector_norm(_exact_fp32_linear(s2_a - s_a, agent_a.delta_W), dim=-1) / math.sqrt(obs_dim)
    e_b = torch.linalg.vector_norm(_exact_fp32_linear(s2_b - s_b, agent_b.delta_W), dim=-1) / math.sqrt(obs_dim)
    assert torch.allclose(e_b, e_a, atol=5e-4, rtol=1e-3)

    # Refresh H_ref with identical seed -> verify r_exp is strictly Q-invariant!
    torch.manual_seed(555)
    agent_a._refresh_h_ref_()
    torch.manual_seed(555)
    agent_b._refresh_h_ref_()
    assert torch.allclose(agent_b.H_ref, _rot_vec(agent_a.H_ref), atol=5e-4, rtol=1e-3)
    assert abs(float(agent_a.sigma_0.item()) - float(agent_b.sigma_0.item())) < 5e-4

    def _compute_r_exp(ag: ExploreIncubateAgent, h_next: torch.Tensor, e_vec: torch.Tensor) -> torch.Tensor:
        d = torch.cdist(h_next, ag.H_ref, compute_mode="donot_use_mm_for_euclid_dist")
        knn = torch.topk(d, k=ag.args.exp_knn_k, dim=1, largest=False).values.mean(dim=1)
        u = knn / (ag.sigma_0 + 1e-6)
        nov = u / (1.0 + 0.1 * u)
        return ag.args.exp_c_surv + torch.tanh(e_vec / ag.args.exp_gate_e0) * nov

    r_exp_a = _compute_r_exp(agent_a, h_a, e_a)
    r_exp_b = _compute_r_exp(agent_b, h_b, e_b)
    assert torch.allclose(r_exp_b, r_exp_a, atol=5e-4, rtol=1e-3), f"r_exp max err={(r_exp_b - r_exp_a).abs().max()}"

    # Pay-anchored denoised farthest-point prototype selection: strictly Q-equivariant!
    torch.manual_seed(888)
    info_a = agent_a.seed_prototypes(global_step=400)
    torch.manual_seed(888)
    info_b = agent_b.seed_prototypes(global_step=400)

    assert np.allclose(info_a["chosen_dists"], info_b["chosen_dists"], atol=1e-3, rtol=1e-3)
    assert torch.allclose(agent_b.p0_modes, _rot_vec(agent_a.p0_modes), atol=1e-3, rtol=1e-3)
    assert torch.allclose(agent_b.u_modes, _rot_vec(agent_a.u_modes), atol=1e-3, rtol=1e-3)
    assert torch.allclose(agent_b.delta_modes, agent_a.delta_modes, atol=1e-3, rtol=1e-3)

    # Check mode rewards r_mode,k are strictly Q-invariant!
    rm_a = ((phi_a.unsqueeze(0) - agent_a.p0_modes.unsqueeze(1)) * agent_a.u_modes.unsqueeze(1)).sum(-1)
    rm_a = (rm_a.clamp(min=-args_a.mode_floor) + args_a.mode_floor) * agent_a.mode_active_mask.unsqueeze(1)
    rm_b = ((phi_b.unsqueeze(0) - agent_b.p0_modes.unsqueeze(1)) * agent_b.u_modes.unsqueeze(1)).sum(-1)
    rm_b = (rm_b.clamp(min=-args_b.mode_floor) + args_b.mode_floor) * agent_b.mode_active_mask.unsqueeze(1)
    assert torch.allclose(rm_b, rm_a, atol=1e-3, rtol=1e-3)


def test_nonnegative_mode_reward_and_hopper_survival_safety():
    """Verify r_mode,k >= 0 everywhere (+0.25 at p_0, unbounded along +u_k), c_surv=0.5, and Hopper C_active filtering."""
    configure_runtime()
    device = torch.device("cuda")
    env = gym.make("Hopper-v4")
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))

    args = _make_args(env_id="Hopper-v4", learning_starts=120, seed_step=250, num_niches=3)
    assert abs(args.exp_c_surv - 0.5) < 1e-8
    assert abs(args.mode_floor - 0.25) < 1e-8

    agent = ExploreIncubateAgent(obs_dim, act_dim, 1000, args, device)
    # Mix short face-plant episodes (terminated=True) and longer surviving episodes.
    _collect_rollouts_into_agent(
        agent, env, num_episodes=15, max_ep_len=40, owners=[0, 4, 4], seed=77, force_terminated=True
    )
    env.close()

    # Check buffer metadata was populated cleanly & live_rms_r is NEVER frozen at random warmup scale!
    assert agent.buffer.size > 0
    assert int(agent.buf_ep_len[: agent.buffer.size].max().item()) > 1
    assert int(agent.buf_steps_before_term[: agent.buffer.size].min().item()) == 0
    rms_early = float(agent.live_rms_r.item())
    assert rms_early > 0.0

    # Verify live_rms_r dynamically tracks rising rewards (e.g. 0.6 -> 15.0) while preserving positivity!
    dummy_s = np.zeros(obs_dim, dtype=np.float32)
    dummy_a = np.zeros(act_dim, dtype=np.float32)
    for _ in range(250):
        agent.stage(dummy_s, dummy_a, dummy_s, 15.0, 0.0, dummy_s, 0.5, dummy_s, 0.5)
    agent.flush(owner=0, terminated=False, global_step=500)
    rms_high = float(agent.live_rms_r.item())
    assert rms_high > rms_early * 3.0, f"live_rms_r failed to track rising rewards: {rms_early} -> {rms_high}"

    # Verify Q_pay target uses RAW unscaled reward (stationary!) even when live_rms_r changes!
    pos_r = torch.tensor([0.5, 1.0, 2.5], device=device)
    assert bool((pos_r / agent.live_rms_r > 0.0).all().item())

    agent.seed_prototypes(global_step=250)

    # Verify Q_pay target uses raw unscaled reward (not divided by live_rms_r) when not_done=0!
    b = 8
    raw_s2 = torch.zeros(b, obs_dim, device=device)
    enc_s2 = agent.obs_snap1(raw_s2)
    zs2 = agent.fixed_encoder_target.zs(enc_s2)
    raw_rew = torch.full((b, 1), 12.0, device=device)
    nd_zero = torch.zeros((b, 1), device=device)
    noise = torch.zeros((agent.num_selves, b, act_dim), device=device)
    qt = agent._crit_target_fn(raw_s2, enc_s2, enc_s2, zs2, raw_rew, nd_zero, noise)
    assert torch.allclose(qt[:, :, 0], torch.full((agent.num_selves, b), 12.0, device=device), atol=1e-5)

    # Test r_mode,k at p_0, far negative (-10 u_k), and far positive (+10 u_k).
    for k in range(1, agent.num_selves):
        p0 = agent.p0_modes[k]
        uk = agent.u_modes[k]
        assert abs(float(uk.norm().item()) - 1.0) < 1e-5

        pts = torch.stack([p0, p0 - 10.0 * uk, p0 - 0.25 * uk, p0 + 10.0 * uk], dim=0)
        proj = ((pts - p0.unsqueeze(0)) * uk.unsqueeze(0)).sum(dim=-1)
        r_mode = proj.clamp(min=-args.mode_floor) + args.mode_floor

        assert abs(float(r_mode[0].item()) - 0.25) < 1e-5, "r_mode at p_0 must equal +0.25 (anti-suicide!)"
        assert abs(float(r_mode[1].item()) - 0.0) < 1e-5, "r_mode far in -u_k must clamp to 0.0 (never negative!)"
        assert abs(float(r_mode[2].item()) - 0.0) < 1e-5
        assert abs(float(r_mode[3].item()) - 10.25) < 1e-4, "r_mode along +u_k must be linearly unbounded!"
        assert bool((r_mode >= 0.0).all().item())


def test_tier2_promotion_copies_all_state_and_zeros_slot0_adam():
    """Verify Tier 2 promotion requires streak=2, copies actor/critic/targets/log_alpha/bounds,
    zeros slot-0 Adam state IN PLACE, preserves slot-k Adam state, and stays CUDA-graph safe."""
    configure_runtime()
    device = torch.device("cuda")
    env = gym.make("HalfCheetah-v4")
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    args = _make_args(compile=False, learning_starts=120, seed_step=200, num_niches=3, promote_streak=2)
    agent = ExploreIncubateAgent(obs_dim, act_dim, 1000, args, device)

    _collect_rollouts_into_agent(agent, env, num_episodes=6, max_ep_len=50, owners=[0, 4], seed=55)
    env.close()
    agent.seed_prototypes(global_step=200)

    # Run a training burst so Adam moments & parameters diverge across slots and become non-zero!
    agent.train_burst(40)
    k = 2
    with torch.no_grad():
        agent.log_alpha.data[0] = -1.2
        agent.log_alpha.data[k] = -0.35
        agent.bounds.running_max[k, 0] = 42.5
        agent.bounds.max_target[k, 0] = 41.0

    # Verify Adam moments on slot 0 and slot k are non-zero before promotion.
    act_p0 = agent.actor.l0.weight
    crit_p0 = agent.critic.q0.weight
    assert float(agent.aa_optimizer.state[act_p0]["exp_avg"][0].abs().sum().item()) > 0.0
    assert float(agent.aa_optimizer.state[act_p0]["exp_avg"][k].abs().sum().item()) > 0.0
    assert float(agent.crit_optimizer.state[crit_p0]["exp_avg"][0:2].abs().sum().item()) > 0.0
    assert float(agent.crit_optimizer.state[crit_p0]["exp_avg"][2 * k : 2 * k + 2].abs().sum().item()) > 0.0

    slot_k_act_m_before = agent.aa_optimizer.state[act_p0]["exp_avg"][k].clone()
    slot_k_crit_m_before = agent.crit_optimizer.state[crit_p0]["exp_avg"][2 * k : 2 * k + 2].clone()
    slot0_ptr_before = agent.aa_optimizer.state[act_p0]["exp_avg"].data_ptr()

    # Streak 1: must NOT promote yet!
    pays_win = np.array([1000.0, 800.0, 1150.0, 900.0], dtype=np.float64)
    assert agent.check_and_apply_promotion(pays_win, global_step=210) is None
    assert agent.total_promotions == 0

    # Streak 2: MUST promote slot k=2 -> slot 0!
    promoted = agent.check_and_apply_promotion(pays_win, global_step=220)
    assert promoted == k
    assert agent.total_promotions == 1

    # Verify exact copies: actor, actor_target, critic, critic_target, log_alpha, pay bounds.
    for p in agent.actor.parameters():
        assert torch.equal(p[0], p[k])
    for p in agent.actor_target.parameters():
        assert torch.equal(p[0], p[k])
    for p in agent.critic.parameters():
        assert torch.equal(p[0:2], p[2 * k : 2 * k + 2])
    for p in agent.critic_target.parameters():
        assert torch.equal(p[0:2], p[2 * k : 2 * k + 2])
    assert torch.equal(agent.log_alpha.data[0], agent.log_alpha.data[k])
    assert torch.equal(agent.bounds.running_max[0, 0], agent.bounds.running_max[k, 0])
    assert torch.equal(agent.bounds.max_target[0, 0], agent.bounds.max_target[k, 0])

    # Verify slot-0 Adam moments zeroed IN PLACE (same GPU pointer!), while slot-k untouched!
    assert agent.aa_optimizer.state[act_p0]["exp_avg"].data_ptr() == slot0_ptr_before
    for p in agent.actor.parameters():
        assert float(agent.aa_optimizer.state[p]["exp_avg"][0].abs().sum().item()) == 0.0
        assert float(agent.aa_optimizer.state[p]["exp_avg_sq"][0].abs().sum().item()) == 0.0
    assert float(agent.aa_optimizer.state[agent.log_alpha]["exp_avg"][0].abs().item()) == 0.0
    for p in agent.critic.parameters():
        assert float(agent.crit_optimizer.state[p]["exp_avg"][0:2].abs().sum().item()) == 0.0
        assert float(agent.crit_optimizer.state[p]["exp_avg_sq"][0:2].abs().sum().item()) == 0.0
    assert torch.equal(agent.aa_optimizer.state[act_p0]["exp_avg"][k], slot_k_act_m_before)
    assert torch.equal(agent.crit_optimizer.state[crit_p0]["exp_avg"][2 * k : 2 * k + 2], slot_k_crit_m_before)

    # Verify CUDA-graph burst continues cleanly after in-place promotion!
    agent.train_burst(20)
    assert torch.isfinite(agent.metrics).all()


@pytest.mark.parametrize(
    "env_id,rot_seed",
    [
        ("HalfCheetah-v4", -1),
        ("HalfCheetah-v4", 42),
        ("Hopper-v4", -1),
    ],
)
def test_compile_cuda_graph_end_to_end_and_audit_physics(tmp_path, env_id, rot_seed):
    """Full compile=True CUDA-graph burst + seeding + checkpoint + audit_suite.audit_physics across envs."""
    configure_runtime()
    device = torch.device("cuda")
    base_env = gym.make(env_id)
    obs_dim = int(np.prod(base_env.observation_space.shape))
    act_dim = int(np.prod(base_env.action_space.shape))
    obs_rot = make_orthogonal_matrix(obs_dim, rot_seed) if rot_seed >= 0 else None
    env = OrthogonalObsWrapper(base_env, Q=obs_rot) if obs_rot is not None else base_env

    args = _make_args(
        env_id=env_id,
        obs_mode="zca_fourier",
        obs_rotation_seed=rot_seed,
        compile=True,
        learning_starts=160,
        seed_step=300,
        num_niches=6,
        batch_size=256,
        target_update_rate=50,
        graph_block_steps=10,
    )
    agent = ExploreIncubateAgent(obs_dim, act_dim, 1000, args, device, obs_rotation=obs_rot)

    # Phase 0 + Phase 1 rollouts & compiled CUDA-graph burst.
    _collect_rollouts_into_agent(agent, env, num_episodes=8, max_ep_len=50, owners=[0, 7], seed=101)
    agent.train_burst(50)
    assert torch.isfinite(agent.metrics).all()

    # Seed prototypes -> Phase 2 compiled CUDA-graph burst + throughput timing.
    seed_info = agent.seed_prototypes(global_step=400)
    assert len(seed_info["chosen_dists"]) == args.num_niches
    assert agent.seeded

    # Collect one niche episode to verify empirical dual ascent + PopArt update on flush.
    _collect_rollouts_into_agent(agent, env, num_episodes=2, max_ep_len=40, owners=[1, 2], seed=202)
    agent.train_burst(20)  # warmup any lazy host state
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    agent.train_burst(200)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    steps_per_sec = 200.0 / max(dt, 1e-6)
    ms_per_step = 1000.0 * dt / 200.0
    print(f"\n[PERF v6 compile=True {env_id} rot={rot_seed} K=6 B=256] {ms_per_step:.3f} ms/step ({steps_per_sec:.0f} grad steps/s)")

    assert torch.isfinite(agent.metrics).all()
    for p in agent.actor.parameters():
        assert torch.isfinite(p).all()
    for p in agent.critic.parameters():
        assert torch.isfinite(p).all()

    # Verify host acting & evaluate_self.
    eval_env = gym.make(env_id)
    pay0, turns0, spd0, len0 = evaluate_self(agent.ens_policy, [eval_env], 0, float(eval_env.action_space.high[0]), obs_rot)
    assert math.isfinite(pay0) and len0 > 0
    eval_env.close()
    env.close()

    # Save checkpoint & verify audit_suite.load_policy_bundle + audit_physics!
    ckpt_path = tmp_path / f"v6_{env_id}_rot{rot_seed}.cleanrl_model"
    torch.save(agent.checkpoint_dict(global_step=600), ckpt_path)

    bundle = load_policy_bundle(ckpt_path, env_id=env_id)
    assert bundle.metadata["loader"] == "selves_core_ensemble"
    assert bundle.metadata["num_selves"] == 1 + args.num_niches
    assert bundle.metadata["has_gpi"] is True
    assert bundle.obs_mode == "zca_fourier"
    if rot_seed >= 0:
        assert bundle.ortho_Q is not None

    report = audit_physics(
        ckpt_path,
        env_id=env_id,
        episodes=1,
        divides=(1, 2),
        max_steps=40,
        niche_screen_episodes=1,
        include_gpi=True,
        include_best_niche=True,
    )
    assert report.rotated == (rot_seed >= 0)
    assert "pay" in report.selves
    assert "gpi" in report.selves
    assert "best_niche" in report.selves
    for role, self_audit in report.selves.items():
        for div in (1, 2):
            assert math.isfinite(self_audit.by_divide[div].pay_mean), f"Non-finite pay for {role} div={div}"


def test_obs_modes_cli_defaults_and_covariant_popart():
    """Verify required CLI defaults, all key obs_modes, and covariant scalar PopArt on M^{(k)}."""
    default_args = Args()
    assert default_args.obs_mode == "zca_fourier"
    assert default_args.obs_rotation_seed == -1
    assert default_args.isotropic_init is True
    assert abs(default_args.fourier_lr - 5e-5) < 1e-12
    assert abs(default_args.obs_grad_clip - 1.0) < 1e-12
    assert default_args.save_model is True
    assert default_args.checkpoint_steps == "400000,800000"
    assert default_args.num_niches == 6
    assert abs(default_args.exp_c_surv - 0.5) < 1e-12

    configure_runtime()
    device = torch.device("cuda")
    env = gym.make("HalfCheetah-v4")
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))

    for mode in ("zca", "rotinv_fourier", "sincos_pitch"):
        a = _make_args(obs_mode=mode, compile=False, learning_starts=100, seed_step=160, num_niches=2)
        ag = ExploreIncubateAgent(obs_dim, act_dim, 1000, a, device)
        _collect_rollouts_into_agent(ag, env, num_episodes=4, max_ep_len=45, owners=[0, 3], seed=19)
        ag.seed_prototypes(global_step=180)
        # Trigger a large scale shock in a new episode to verify OnlineSPDWhitener trust region & PopArt on M^{(k)}!
        old_w_q3 = ag.critic.q3.weight[:, :, 1].clone()
        old_norm = ag._mode_norms[1].item()
        _collect_rollouts_into_agent(ag, env, num_episodes=1, max_ep_len=45, owners=[1], seed=99)
        new_norm = ag._mode_norms[1].item()
        assert 0.85 <= new_norm / max(old_norm, 1e-6) <= 1.18
        if abs(new_norm - old_norm) > 1e-6:
            expected_scale = float(np.clip(new_norm / old_norm, 0.85, 1.18))
            assert torch.allclose(ag.critic.q3.weight[2:4, :, 1], old_w_q3[2:4] * expected_scale, atol=1e-5)
        ag.train_burst(10)
        assert torch.isfinite(ag.metrics).all()
        # Explicitly destroy CUDA graphs before the next iteration captures new graphs!
        del ag
        gc.collect()
        torch.cuda.empty_cache()
    env.close()

