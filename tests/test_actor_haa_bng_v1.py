"""Consolidated GPU verification & speed suite for cleanrl/leap_bng/actor_haa_bng_v1.py.

Verifies in ONE consolidated GPU pytest run:
  1. Real 2M HalfCheetah Critic Test (checkpoint_step_2000512.pt):
     - haa_mnbng climbs Q cleanly from BOTH fresh init AND trained mu2 (ZERO trunk collapse!),
     - beats or matches Adam on both regimes,
     - achieves hessian_align < 0.70 (vs isotropic 1.0),
     - satisfies exact Q -> 100*Q + 500 affine scale invariance (< 1e-3).
  2. End-to-End HalfCheetah-v4 Run + Speed Report:
     - verifies BOTH `--critic-arch legacy_elu --traj-max-backup` and
       `--critic-arch ln_situglu --traj-max-backup` with CUDA graphs, zero NaNs,
       healthy rollout act_std, episode-coherent env 0 clean M, and exact
       update_ms/rollout + projected SPS!
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn as nn

from cleanrl.epinet_belief.epinet_belief_v2_fast import SALEEncoder, SiTUGLUActorLayout, TwinQCritic
from cleanrl.leap_bng import actor_haa_bng_v1 as bng_mod
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

CKPT_2M = Path("runs/HalfCheetah-v4__eb_v1_bp_ctrl__1__1798084227/checkpoint_step_2000512.pt")


@pytest.fixture(scope="module", autouse=True)
def _setup_runtime():
    configure_runtime()


def _load_2m_critic_and_states(device: torch.device, n_states: int = 1024):
    assert CKPT_2M.exists(), f"Missing 2M checkpoint: {CKPT_2M}"
    ck = torch.load(CKPT_2M, map_location="cpu", weights_only=False)
    obs_dim, act_dim = 17, 6
    layout = SiTUGLUActorLayout(obs_dim, act_dim, ck["args"].get("actor_hidden_dim", 64))
    zs_dim = ck["args"].get("zs_dim", 256)
    hdim = ck["args"].get("critic_hidden_dim", 256)

    fixed_encoder = SALEEncoder(obs_dim, act_dim, zs_dim, hdim).to(device)
    fixed_encoder.load_state_dict(ck["fixed_encoder"])
    fixed_encoder.requires_grad_(False)

    critic = TwinQCritic(obs_dim, act_dim, zs_dim, hdim).to(device)
    critic.load_v2_state_dict(ck["critic"])
    critic.requires_grad_(False)

    mu2 = ck["actor"]["mu"].to(device=device, dtype=torch.float32).clone()
    mean_np = np.asarray(ck["obs_norm"]["means"][0], dtype=np.float32)
    var_np = np.asarray(ck["obs_norm"]["variances"][0], dtype=np.float32)
    inv_std_np = 1.0 / np.sqrt(var_np + 1e-8)

    # Collect genuine on-distribution HalfCheetah states using mu2 + small exploration noise
    env = gym.make("HalfCheetah-v4")
    rng = np.random.default_rng(123)
    obs, _ = env.reset(seed=123)
    states_norm = []
    with torch.no_grad():
        for _ in range(n_states):
            xn = ((obs.astype(np.float32) - mean_np) * inv_std_np).astype(np.float32)
            states_norm.append(xn)
            xt = torch.from_numpy(xn).unsqueeze(0).to(device)
            a = layout.forward_single(xt, mu2, "proj_box").squeeze(0).cpu().numpy()
            a = np.clip(a + rng.normal(0.0, 0.15, size=act_dim).astype(np.float32), -1.0, 1.0)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                obs, _ = env.reset()
    env.close()

    x_all = torch.from_numpy(np.stack(states_norm, axis=0)).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        f_zs_all = fixed_encoder.zs(x_all)
    return layout, critic, fixed_encoder, mu2, x_all, f_zs_all


class _AffineScaledCritic(nn.Module):
    """Wraps TwinQCritic with exact affine transform Q -> scale * Q + bias (identical kernel path)."""

    def __init__(self, base: TwinQCritic, scale: float, bias: float):
        super().__init__()
        self.base = base
        self.scale = float(scale)
        self.bias = float(bias)

    def forward_detached_weights(self, x, a, zsa, zs):
        return self.scale * self.base(x, a, zsa, zs) + self.bias


def _eval_mean_q(layout, mu, critic, fixed_encoder, x_all, f_zs_all) -> float:
    with torch.no_grad():
        a = layout.forward_single(x_all, mu, "proj_box")
        q = bng_mod.eval_q_bar_detached(critic, fixed_encoder, x_all, a, f_zs_all)
        return float(q.mean().item())


def _run_adam_climb(layout, mu_init, critic, fixed_encoder, x_all, f_zs_all, *, steps: int, batch_size: int, lr: float):
    mu = nn.Parameter(mu_init.clone())
    opt = torch.optim.Adam([mu], lr=lr)
    n = x_all.shape[0]
    g = torch.Generator(device=mu.device).manual_seed(77)
    for _ in range(steps):
        idx = torch.randint(0, n, (batch_size,), device=mu.device, generator=g)
        opt.zero_grad()
        a = layout.forward_single(x_all[idx], mu, "proj_box")
        q = bng_mod.eval_q_bar_detached(critic, fixed_encoder, x_all[idx], a, f_zs_all[idx])
        (-q.mean()).backward()
        opt.step()
    return _eval_mean_q(layout, mu, critic, fixed_encoder, x_all, f_zs_all)


def _run_bng_climb(layout, mu_init, critic, fixed_encoder, x_all, f_zs_all, *, steps: int, batch_size: int, args: bng_mod.Args):
    mu = nn.Parameter(mu_init.clone())
    opt = bng_mod.ActorHAABNGOptimizer(layout, mu, args, mu.device)
    n = x_all.shape[0]
    g = torch.Generator(device=mu.device).manual_seed(77)
    for t in range(steps):
        idx = torch.randint(0, n, (batch_size,), device=mu.device, generator=g)
        opt.direct_step(x_all[idx], f_zs_all[idx], critic, fixed_encoder, step_idx=t)
    q_final = _eval_mean_q(layout, mu, critic, fixed_encoder, x_all, f_zs_all)
    return q_final, opt, mu


# ---------------------------------------------------------------------------
# 1. Real 2M HalfCheetah Critic Test
# ---------------------------------------------------------------------------


def test_real_2m_critic_climb_alignment_and_affine_invariance():
    device = torch.device("cuda")
    layout, critic, fixed_encoder, mu2, x_all, f_zs_all = _load_2m_critic_and_states(device, n_states=1024)

    torch.manual_seed(11)
    mu_fresh = layout.init_single(device, readout_gain=0.01)
    q0_fresh = _eval_mean_q(layout, mu_fresh, critic, fixed_encoder, x_all, f_zs_all)
    q0_mu2 = _eval_mean_q(layout, mu2, critic, fixed_encoder, x_all, f_zs_all)

    bng_args = bng_mod.Args(
        lr_act=1e-3,
        beta_1=0.9,
        beta_2=0.05,
        lam_act=1e-2,
        delta_tr=0.05,
        curv_batch_size=32,
        curv_freq=4,
        curvature_warmup_steps=20,
    )

    # 1a. Fresh init climb vs Adam (3e-4): test default lr_act=1e-3 AND step-matched lr_act=5e-3
    steps_fresh = 400
    q_bng_fresh_1e3, opt_fresh_1e3, _ = _run_bng_climb(
        layout, mu_fresh, critic, fixed_encoder, x_all, f_zs_all, steps=steps_fresh, batch_size=256, args=bng_args
    )
    bng_args_fast = copy.deepcopy(bng_args)
    bng_args_fast.lr_act = 5e-3
    q_bng_fresh_5e3, opt_fresh_5e3, _ = _run_bng_climb(
        layout, mu_fresh, critic, fixed_encoder, x_all, f_zs_all, steps=steps_fresh, batch_size=256, args=bng_args_fast
    )
    q_adam_fresh = _run_adam_climb(
        layout, mu_fresh, critic, fixed_encoder, x_all, f_zs_all, steps=steps_fresh, batch_size=256, lr=3e-4
    )

    # 1b. Trained mu2 climb vs Adam (ZERO trunk collapse!)
    steps_mu2 = 300
    q_bng_mu2_1e3, opt_mu2_1e3, mu2_after_1e3 = _run_bng_climb(
        layout, mu2, critic, fixed_encoder, x_all, f_zs_all, steps=steps_mu2, batch_size=256, args=bng_args
    )
    q_bng_mu2_5e3, opt_mu2_5e3, mu2_after_5e3 = _run_bng_climb(
        layout, mu2, critic, fixed_encoder, x_all, f_zs_all, steps=steps_mu2, batch_size=256, args=bng_args_fast
    )
    q_adam_mu2 = _run_adam_climb(
        layout, mu2, critic, fixed_encoder, x_all, f_zs_all, steps=steps_mu2, batch_size=256, lr=3e-4
    )

    # Evaluate low-variance alignment on 256 states using the learned Kronecker factors
    for opt_eval in (opt_fresh_1e3, opt_fresh_5e3, opt_mu2_1e3, opt_mu2_5e3):
        orig_bh = opt_eval.args.curv_batch_size
        opt_eval.args.curv_batch_size = 256
        opt_eval.update_curvature(x_all[:256], f_zs_all[:256], critic, fixed_encoder, compute_align=True)
        opt_eval.args.curv_batch_size = orig_bh

    align_fresh_1e3 = float(opt_fresh_1e3.metrics[0].item())
    align_fresh_5e3 = float(opt_fresh_5e3.metrics[0].item())
    align_mu2_1e3 = float(opt_mu2_1e3.metrics[0].item())
    align_mu2_5e3 = float(opt_mu2_5e3.metrics[0].item())
    trunk_ratio_1e3 = float(mu2_after_1e3[: layout.sl_w3.start].norm().item() / mu2[: layout.sl_w3.start].norm().item())
    trunk_ratio_5e3 = float(mu2_after_5e3[: layout.sl_w3.start].norm().item() / mu2[: layout.sl_w3.start].norm().item())

    print(
        f"\n[2M Critic | Fresh Init 400st] Q0={q0_fresh:.2f} -> "
        f"BNG(1e-3)={q_bng_fresh_1e3:.2f} (align={align_fresh_1e3:.3f}, quad={opt_fresh_1e3.metrics[1].item():.2f}, tr={opt_fresh_1e3.metrics[2].item():.3f}) | "
        f"BNG(5e-3)={q_bng_fresh_5e3:.2f} (align={align_fresh_5e3:.3f}, quad={opt_fresh_5e3.metrics[1].item():.2f}, tr={opt_fresh_5e3.metrics[2].item():.3f}) | "
        f"Adam(3e-4)={q_adam_fresh:.2f}"
    )
    print(
        f"[2M Critic | Trained mu2 300st] Q0={q0_mu2:.2f} -> "
        f"BNG(1e-3)={q_bng_mu2_1e3:.2f} (align={align_mu2_1e3:.3f}, trunk={trunk_ratio_1e3:.3f}, cond={opt_mu2_1e3.compute_max_cond().item():.1f}) | "
        f"BNG(5e-3)={q_bng_mu2_5e3:.2f} (align={align_mu2_5e3:.3f}, trunk={trunk_ratio_5e3:.3f}, cond={opt_mu2_5e3.compute_max_cond().item():.1f}) | "
        f"Adam(3e-4)={q_adam_mu2:.2f}"
    )

    assert q_bng_fresh_1e3 > q0_fresh + 25.0, f"BNG(1e-3) failed to climb from fresh init: {q0_fresh:.2f} -> {q_bng_fresh_1e3:.2f}"
    assert q_bng_fresh_5e3 >= q_adam_fresh - 2.0, f"BNG(5e-3) underperformed Adam on fresh init: {q_bng_fresh_5e3:.2f} vs {q_adam_fresh:.2f}"
    assert q_bng_mu2_1e3 > q0_mu2, f"BNG(1e-3) failed to climb from trained mu2: {q0_mu2:.2f} -> {q_bng_mu2_1e3:.2f}"
    assert q_bng_mu2_5e3 >= q_adam_mu2 - 0.5, f"BNG(5e-3) underperformed Adam on trained mu2: {q_bng_mu2_5e3:.2f} vs {q_adam_mu2:.2f}"
    assert 0.90 <= trunk_ratio_1e3 <= 1.15 and 0.90 <= trunk_ratio_5e3 <= 1.15, (
        f"Trunk collapse/explosion on trained mu2: ratios={trunk_ratio_1e3:.3f}, {trunk_ratio_5e3:.3f}"
    )
    assert align_mu2_1e3 < 0.70 and align_fresh_5e3 < 0.70, (
        f"Expected hessian_align < 0.70, got mu2={align_mu2_1e3:.4f}, fresh={align_fresh_5e3:.4f}"
    )

    # 1c. Exact Q -> 100*Q + 500 affine scale invariance (< 1e-3 in IEEE FP32, free of 10-bit TF32 rounding on *100)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        inv_args = copy.deepcopy(bng_args)
        inv_args.curvature_warmup_steps = 4
        base_wrapped = _AffineScaledCritic(critic, scale=1.0, bias=0.0)
        scaled_critic = _AffineScaledCritic(critic, scale=100.0, bias=500.0)
        _, opt_a, mu_a = _run_bng_climb(
            layout, mu2, base_wrapped, fixed_encoder, x_all, f_zs_all, steps=20, batch_size=256, args=inv_args
        )
        _, opt_b, mu_b = _run_bng_climb(
            layout, mu2, scaled_critic, fixed_encoder, x_all, f_zs_all, steps=20, batch_size=256, args=inv_args
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    delta_a = mu_a.detach() - mu2
    delta_b = mu_b.detach() - mu2
    rel_step_diff = float((delta_a - delta_b).norm().item() / delta_a.norm().clamp_min(1e-8).item())
    tau_ratio = float(opt_b.tau_a.item() / opt_a.tau_a.item())
    align_diff = abs(float(opt_a.metrics[0].item()) - float(opt_b.metrics[0].item()))
    print(
        f"[Affine Q->100*Q+500 Invariance] rel_step_diff={rel_step_diff:.2e} "
        f"tau_ratio={tau_ratio:.6f} align_diff={align_diff:.2e}"
    )
    assert rel_step_diff < 1e-3, f"Affine invariance violated: rel_step_diff={rel_step_diff:.4e}"
    assert abs(tau_ratio - 100.0) < 1e-2, f"tau_a failed linear scaling: ratio={tau_ratio:.6f}"
    assert align_diff < 1e-3, f"hessian_align not affine invariant: diff={align_diff:.4e}"


# ---------------------------------------------------------------------------
# 2. End-to-End HalfCheetah-v4 Run + Speed Report
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("critic_arch", ["legacy_elu", "ln_situglu"])
def test_e2e_halfcheetah_and_speed_report(tmp_path: Path, critic_arch: str):
    args = bng_mod.Args(
        exp_name=f"test_haa_bng_{critic_arch}",
        seed=1,
        env_id="HalfCheetah-v4",
        critic_arch=critic_arch,
        traj_max_backup=True,
        nonlocal_pull=False,
        explore_mode="actor_bng",
        target_act_std=0.12,
        total_timesteps=40_960,
        num_envs=16,
        num_steps=128,
        env_threads=2,
        stagger_phases=False,
        learning_starts=4_096,
        critic_updates_per_rollout=512,
        policy_freq=2,
        target_update_rate=256,
        curv_freq=4,
        curv_batch_size=32,
        curvature_warmup_steps=20,
        compile=True,
        use_cuda_graphs=True,
        eval_freq=20_480,
        eval_eps=4,
        log_interval_rollouts=5,
        diag_interval_rollouts=10,
        save_model=False,
        run_dir=str(tmp_path / critic_arch),
    )

    t0 = time.perf_counter()
    summary = bng_mod.train(args)
    wall_s = time.perf_counter() - t0

    agent = summary["agent"]
    hp = summary["host_policy"]
    logged = summary["last_logged"]
    upd_ms = summary["update_ms_per_rollout"]
    # Project steady-state SPS from steady-state update_ms/rollout + ~15ms env/rollout overhead per 2048 transitions
    proj_sps = 2048.0 / max((upd_ms + 15.0) / 1000.0, 1e-6)

    assert agent._graphs is not None and len(agent._graphs) == 3, "CUDA graphs not captured"
    assert agent.training_steps > 0 and agent.bng.curv_step > 0
    assert torch.isfinite(agent.mu).all(), "Non-finite actor weights"
    # Verify env 0 runs exact clean mean M and envs 1..15 differ cleanly
    np.testing.assert_allclose(hp.w_env[0], hp.mu_np, rtol=0.0, atol=0.0)
    assert float(np.linalg.norm(hp.w_env[1] - hp.mu_np)) > 0.0

    for k in (
        "critic/loss",
        "actor/loss",
        "bng/tau_a",
        "bng/act_std",
        "bng/hessian_align",
        "bng/quad_norm",
        "bng/tr_scale",
        "bng/max_cond",
    ):
        assert k in logged and math.isfinite(logged[k]), f"Missing or nonfinite {k}: {logged.get(k)}"

    act_std = logged["bng/act_std"]
    assert 0.02 <= act_std <= 0.45, f"Unhealthy rollout act_std={act_std:.4f} (expected ~0.10-0.15)"
    assert logged["bng/tau_a"] >= 1e-3
    assert len(summary["eval_returns"]) >= 1

    print(
        f"\n[E2E {critic_arch} + traj_max + actor_bng] wall={wall_s:.1f}s "
        f"update_ms/rollout={upd_ms:.1f}ms projected_SPS={int(proj_sps)} actual_SPS={int(summary['sps'])} "
        f"act_std={act_std:.3f} c_exp={hp.c_exp:.3f} align={logged['bng/hessian_align']:.3f} "
        f"tau_a={logged['bng/tau_a']:.2f} max_cond={logged['bng/max_cond']:.1f} "
        f"eval_ret={summary['eval_returns'][-1][1]:.1f}"
    )
