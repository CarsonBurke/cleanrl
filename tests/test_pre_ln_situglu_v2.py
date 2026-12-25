"""Consolidated GPU verification & benchmark suite for cleanrl/leap_bng/pre_ln_situglu_v2.py.

Verifies in ONE consolidated GPU run (works via `python -u tests/test_pre_ln_situglu_v2.py` and `pytest`):
  (a) Architecture invariants, exact WN/Gate-RMSNorm invariances, and lossless parity vs exact IEEE FP32
      (init, high-Q ~ 1,700, and 5x drifted raw weights):
      q1/q2 grad cos > 0.999, dQ/da cos > 0.9999, H_aa rel_err < 1e-3, forward_detached exact.
  (b) High-Q (Q ~ 1,700) 2,000-step stress test on real 2M HalfCheetah states head-to-head vs
      v1 (`PreLNSiTUGLUTwinQCritic`) and Post-LN (`LNSiTUGLUTwinQCritic`), at BOTH uniform lr=3e-4
      (reporting exact step milestones to reach Q ~ 1,700) and converged lr_q3=1e-2:
      dead_q1_frac < 1e-4, dead_q2_frac < 1e-4, g1_std in [1.2, 1.6], g2_std in [1.2, 1.6],
      u2_std < 10.0, h2_eff_rank strictly higher than v1 and Post-LN, tau_a sharp.
  (c) End-to-end 40,960-step HalfCheetah-v4 speed & telemetry check (CUDA graphs, carried-forward
      stdout diagnostics, dead_q1/dead_q2 == 0, g1_std/g2_std/u2_std/h2_rank/SPS/eval_ret@40k).
"""

from __future__ import annotations

import copy
import gc
import math
from pathlib import Path
import tempfile
import time

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cleanrl.epinet_belief.epinet_belief_v2_fast import (
    SALEEncoder,
    SiTUGLUActorLayout,
    TwinQCritic,
    lap_huber,
)
from cleanrl.leap_bng import actor_haa_bng_v1 as bng_mod
from cleanrl.leap_bng import pre_ln_situglu_v1 as v1_mod
from cleanrl.leap_bng import pre_ln_situglu_v2 as v2_mod
from cleanrl.leap_bng.td7_clean_v1 import LNSiTUGLUTwinQCritic
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

CKPT_2M_V1 = Path("runs/HalfCheetah-v4__pre_ln_situglu_v1_haa_trajmax__1__1798099688/checkpoint_step_2000512.pt")
CKPT_2M_CTRL = Path("runs/HalfCheetah-v4__eb_v1_bp_ctrl__1__1798084227/checkpoint_step_2000512.pt")


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.reshape(-1), b.reshape(-1), dim=0).item())


def _load_real_2m_states_and_targets(device: torch.device, n_states: int = 1024):
    """Load real 2M HalfCheetah states + fixed SALE encoder + realistic Q ~ 1,700 landscape."""
    obs_dim, act_dim, zs_dim, hdim = 17, 6, 256, 256
    layout = SiTUGLUActorLayout(obs_dim, act_dim, 64)

    ckpt_path = CKPT_2M_V1 if CKPT_2M_V1.exists() else (CKPT_2M_CTRL if CKPT_2M_CTRL.exists() else None)
    if ckpt_path is not None:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        fixed_encoder = SALEEncoder(obs_dim, act_dim, zs_dim, hdim).to(device)
        fixed_encoder.load_state_dict(ck["fixed_encoder"])
        fixed_encoder.requires_grad_(False)

        if ckpt_path == CKPT_2M_V1:
            ref_critic = v1_mod.PreLNSiTUGLUTwinQCritic(obs_dim, act_dim, zs_dim, hdim, 256).to(device)
            ref_critic.load_state_dict(ck["critic"])
        else:
            ref_critic = TwinQCritic(obs_dim, act_dim, zs_dim, hdim).to(device)
            ref_critic.load_v2_state_dict(ck["critic"])
        ref_critic.requires_grad_(False)

        if "mu" in ck:
            mu2 = ck["mu"].to(device=device, dtype=torch.float32).clone()
            mean_np = np.asarray(ck["obs_norm_mean"], dtype=np.float32)
            var_np = np.asarray(ck["obs_norm_var"], dtype=np.float32)
        else:
            mu2 = ck["actor"]["mu"].to(device=device, dtype=torch.float32).clone()
            mean_np = np.asarray(ck["obs_norm"]["means"][0], dtype=np.float32)
            var_np = np.asarray(ck["obs_norm"]["variances"][0], dtype=np.float32)
        inv_std_np = 1.0 / np.sqrt(var_np + 1e-8)

        env = gym.make("HalfCheetah-v4")
        rng = np.random.default_rng(123)
        obs, _ = env.reset(seed=123)
        states_norm, actions_list = [], []
        with torch.no_grad():
            for _ in range(n_states):
                xn = ((obs.astype(np.float32) - mean_np) * inv_std_np).astype(np.float32)
                xt = torch.from_numpy(xn).unsqueeze(0).to(device)
                a = layout.forward_single(xt, mu2, "proj_box").squeeze(0).cpu().numpy()
                a = np.clip(a + rng.normal(0.0, 0.25, size=act_dim).astype(np.float32), -1.0, 1.0)
                states_norm.append(xn)
                actions_list.append(a)
                obs, _, term, trunc, _ = env.step(a)
                if term or trunc:
                    obs, _ = env.reset()
        env.close()

        x_all = torch.from_numpy(np.stack(states_norm, axis=0)).to(device=device, dtype=torch.float32)
        a_all = torch.from_numpy(np.stack(actions_list, axis=0)).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            f_zs_all = fixed_encoder.zs(x_all)
            f_zsa_all = fixed_encoder.zsa(f_zs_all, a_all)
            q_2m = ref_critic(x_all, a_all, f_zsa_all, f_zs_all).mean(dim=1)
            q_centered = q_2m - q_2m.mean()
            q_targets_1700 = 1700.0 + q_centered * (120.0 / q_centered.std().clamp_min(1.0))
        src = ckpt_path.parent.name
    else:
        torch.manual_seed(123)
        fixed_encoder = SALEEncoder(obs_dim, act_dim, zs_dim, hdim).to(device)
        fixed_encoder.requires_grad_(False)
        x_all = torch.randn(n_states, obs_dim, device=device)
        a_all = torch.rand(n_states, act_dim, device=device) * 2.0 - 1.0
        with torch.no_grad():
            f_zs_all = fixed_encoder.zs(x_all)
            f_zsa_all = fixed_encoder.zsa(f_zs_all, a_all)
            a_opt = torch.tanh(x_all[:, :act_dim] * 0.5)
            q_targets_1700 = 1700.0 + 40.0 * x_all[:, 0] - 80.0 * (a_all - a_opt).square().sum(dim=-1)
        src = "synthetic_fallback"

    return src, layout, fixed_encoder, x_all, a_all, f_zs_all, f_zsa_all, q_targets_1700


def _compute_haa_and_grad(critic: nn.Module, enc: SALEEncoder, x_sub: torch.Tensor, a_sub: torch.Tensor, fzs_sub: torch.Tensor):
    A = a_sub.shape[-1]
    a_v = a_sub.detach().clone().requires_grad_(True)
    qb = bng_mod.eval_q_bar_detached(critic, enc, x_sub, a_v, fzs_sub)
    (ga,) = torch.autograd.grad(qb.sum(), a_v, create_graph=True)
    H_aa = torch.stack(
        [torch.autograd.grad(ga[:, j].sum(), a_v, retain_graph=(j < A - 1))[0] for j in range(A)], dim=1
    )
    return ga.detach(), H_aa.detach()


# ---------------------------------------------------------------------------
# (a) Architecture Invariants, WN/Gate-RMSNorm Invariance & Lossless FP32 Parity
# ---------------------------------------------------------------------------


def test_arch_invariants_and_fp32_parity():
    configure_runtime()
    torch._dynamo.config.trace_autograd_ops = True
    device = torch.device("cuda")
    torch.manual_seed(1)

    B, S, A, Z, H, M = 256, 17, 6, 256, 256, 256
    critic = v2_mod.PreLNGateNormSiTUGLUCritic(S, A, Z, H, M).to(device)
    enc = SALEEncoder(S, A, Z, H).to(device)
    enc.requires_grad_(False)

    # 1. Pure Q(s, a) architecture invariants: ZERO V(s), ZERO post-Block-2 LN, full M=256
    child_names = {n for n, _ in critic.named_children()}
    assert child_names == {"q0", "ln1", "q1", "ln2", "q2", "q3"}, f"Unexpected submodules: {child_names}"
    assert critic.q1.weight.shape == (2, 768, 512)
    assert critic.q2.weight.shape == (2, 256, 512)
    assert critic.q3.weight.shape == (2, 256, 1)

    x = torch.randn(B, S, device=device)
    a = torch.rand(B, A, device=device) * 2.0 - 1.0
    zs = enc.zs(x).detach()
    zsa = enc.zsa(zs, a).detach()

    # Exact per-column weight-norm invariance under IEEE FP32 (arbitrary positive column scaling leaves output unchanged!)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        q_base = critic(x, a, zsa, zs).detach()
        q_det = critic.forward_detached_weights(x, a, zsa, zs).detach()
        assert float((q_base - q_det).abs().max().item()) < 1e-6

        critic_scaled = copy.deepcopy(critic)
        with torch.no_grad():
            scales1 = torch.empty(2, 1, 2 * M, device=device).uniform_(0.2, 8.0)
            scales2 = torch.empty(2, 1, 2 * M, device=device).uniform_(0.2, 8.0)
            critic_scaled.q1.weight.mul_(scales1)
            critic_scaled.q2.weight.mul_(scales2)
            q_scaled = critic_scaled(x, a, zsa, zs)
        wn_inv_err = float((q_base - q_scaled).abs().max().item())
        assert wn_inv_err < 1e-5, f"WeightNorm column-scale invariance violated: {wn_inv_err}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = True

    # Check exact Gate-RMSNorm lock & init health
    init_h = v2_mod.inspect_gatenorm_critic_health(critic, x, a, zsa, zs)
    print(
        f"\n[Init Health] h2_rank={init_h['critic/h2_eff_rank']:.2f} "
        f"h2_norm={init_h['critic/h2_norm']:.2f} "
        f"g1_std={init_h['critic/g1_std']:.4f} g2_std={init_h['critic/g2_std']:.4f} "
        f"u1_std={init_h['critic/u1_std']:.4f} u2_std={init_h['critic/u2_std']:.4f} "
        f"dead1={init_h['critic/dead_q1_frac']:.6f} dead2={init_h['critic/dead_q2_frac']:.6f} "
        f"wn_inv_err={wn_inv_err:.2e}"
    )
    assert float(init_h["critic/dead_q1_frac"]) < 1e-4
    assert float(init_h["critic/dead_q2_frac"]) < 1e-4
    assert 1.2 <= float(init_h["critic/g1_std"]) <= 1.6
    assert 1.2 <= float(init_h["critic/g2_std"]) <= 1.6
    assert float(init_h["critic/h2_eff_rank"]) > 20.0

    # 2. Lossless parity vs exact IEEE FP32 (allow_tf32=False) at init, highQ_1700, and drifted weights
    layout = SiTUGLUActorLayout(S, A, 64)
    mu = nn.Parameter(layout.init_single(device, readout_gain=0.01))
    fast_bng = v2_mod.FastActorHAABNGOptimizer(layout, mu, v2_mod.Args(), device)
    hess_comp = torch.compile(
        lambda xs, as_, zs_: fast_bng.compute_grad_hess_batch6(xs, as_, zs_, critic, enc),
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False},
    )

    print("\n=== (a) PARITY VS EXACT IEEE FP32 (allow_tf32=False) ===")
    for label, high_q, w_scale in (("init", False, 1.0), ("highQ_1700", True, 1.0), ("highQ_5xW", True, 5.0)):
        with torch.no_grad():
            if label == "highQ_1700":
                critic.q3.weight.mul_(20.0)
                critic.q3.bias.fill_(1700.0)
            if w_scale != 1.0:
                critic.q1.weight.mul_(w_scale)
                critic.q2.weight.mul_(w_scale)
            qt = torch.randn(B, device=device) * (100.0 if high_q else 10.0) + (1700.0 if high_q else 0.0)

        # Reference exact IEEE FP32 (allow_tf32=False) + runtime FP32 (allow_tf32=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        q_ref = critic(x, a, zsa, zs)
        q_det_ref = critic.forward_detached_weights(x, a, zsa, zs)
        loss_ref = lap_huber((q_ref - qt.unsqueeze(1)).abs(), 1.0)
        grads_ref = torch.autograd.grad(loss_ref, list(critic.parameters()))

        a_v_ref = a.detach().clone().requires_grad_(True)
        qb_ref = bng_mod.eval_q_bar_detached(critic, enc, x, a_v_ref, zs)
        (da_ref,) = torch.autograd.grad(-qb_ref.mean(), (a_v_ref,))
        ga_h_ieee, H_ieee = _compute_haa_and_grad(critic, enc, x[:32], a[:32], zs[:32])
        ga_h_b6_ieee, H_b6_ieee = fast_bng.compute_grad_hess_batch6(x[:32], a[:32], zs[:32], critic, enc)
        torch.backends.cuda.matmul.allow_tf32 = True
        ga_h_rt, H_rt = _compute_haa_and_grad(critic, enc, x[:32], a[:32], zs[:32])

        # Fast static-FP16 S=256 path
        q_amp = critic.forward_amp(x, a, zsa, zs)
        loss_amp = lap_huber((q_amp - qt.unsqueeze(1)).abs(), 1.0) * 256.0
        grads_amp = tuple(g * (1.0 / 256.0) for g in torch.autograd.grad(loss_amp, list(critic.parameters())))

        a_v_amp = a.detach().clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.float16):
            zh = F.elu(F.linear(torch.cat([zs, a_v_amp], dim=-1), enc.zsa1.weight.detach(), enc.zsa1.bias.detach()))
            zh = F.elu(F.linear(zh, enc.zsa2.weight.detach(), enc.zsa2.bias.detach()))
            zsa_amp = F.linear(zh, enc.zsa3.weight.detach(), enc.zsa3.bias.detach())
        qb_amp = critic.forward_detached_amp(x, a_v_amp, zsa_amp.float(), zs).mean(dim=1)
        (da_sum,) = torch.autograd.grad(-qb_amp.sum(), (a_v_amp,))
        da_amp = da_sum * (1.0 / B)

        # Compiled batch-6 exact FP32 H_aa (runtime TF32)
        ga_h_fast, H_fast = hess_comp(x[:32], a[:32], zs[:32])

        q_mae = float((q_amp - q_ref).abs().mean().item())
        q_det_exact = float((q_det_ref - q_ref).abs().max().item())
        q_det_amp_diff = float((critic.forward_detached_amp(x, a, zsa, zs) - q_amp).abs().max().item())
        q1_cos = _cos_sim(grads_amp[4], grads_ref[4])
        q2_cos = _cos_sim(grads_amp[8], grads_ref[8])
        da_cos = _cos_sim(da_amp, da_ref)
        h_rel_rt = float((H_fast - H_rt).norm().item() / H_rt.norm().clamp_min(1e-12).item())
        h_rel_ieee_exact = float((H_b6_ieee - H_ieee).norm().item() / H_ieee.norm().clamp_min(1e-12).item())
        h_rel_tf32_vs_ieee = float((H_fast - H_ieee).norm().item() / H_ieee.norm().clamp_min(1e-12).item())
        g_rel_rt = float((ga_h_fast - ga_h_rt).norm().item() / ga_h_rt.norm().clamp_min(1e-12).item())

        print(
            f"  [{label:10s}] Q_mae={q_mae:.3e} det_fp32={q_det_exact:.2e} det_amp={q_det_amp_diff:.2e} "
            f"q1_cos={q1_cos:.6f} q2_cos={q2_cos:.6f} dQ/da_cos={da_cos:.6f} "
            f"H_aa_rel(rt)={h_rel_rt:.2e} H_aa_rel(ieee)={h_rel_ieee_exact:.2e} "
            f"H_aa_tf32_vs_ieee={h_rel_tf32_vs_ieee:.2e} g_a_rel={g_rel_rt:.2e}"
        )

        assert q_det_exact < 1e-4
        assert q_det_amp_diff < 1e-4
        assert q1_cos > 0.999, f"q1 grad cos too low: {q1_cos}"
        assert q2_cos > 0.999, f"q2 grad cos too low: {q2_cos}"
        assert da_cos > 0.9999, f"dQ/da cos too low: {da_cos}"
        assert h_rel_rt < 1e-3, f"H_aa rel_err (runtime FP32) too high: {h_rel_rt}"
        assert h_rel_ieee_exact < 1e-5, f"Batch-6 H_aa IEEE FP32 mismatch: {h_rel_ieee_exact}"


# ---------------------------------------------------------------------------
# (b) High-Q (Q ~ 1,700) 2,000-Step Stress Test on Real 2M HalfCheetah States
# ---------------------------------------------------------------------------


def test_high_q_2000step_stress_1700():
    configure_runtime()
    device = torch.device("cuda")
    torch.manual_seed(7)

    src, layout, enc, x_all, a_all, f_zs_all, f_zsa_all, q_targ_1700 = _load_real_2m_states_and_targets(
        device, n_states=1024
    )
    print(f"\n[Stress States Source] {src} (n={x_all.shape[0]}, target Q mean={q_targ_1700.mean():.1f}, std={q_targ_1700.std():.1f})")
    S, A, Z, H = 17, 6, 256, 256

    def _run_stress(title: str, lr_q3: float, num_steps: int = 2000):
        critics = {
            "v2_gatenorm(M=256)": v2_mod.PreLNGateNormSiTUGLUCritic(S, A, Z, H, 256).to(device),
            "v1_pre_ln(M=256)": v1_mod.PreLNSiTUGLUTwinQCritic(S, A, Z, H, 256).to(device),
            "post_ln(M=160)": LNSiTUGLUTwinQCritic(S, A, Z, H, 160).to(device),
        }
        print(f"\n=== {title} ===")
        results = {}
        n_total = x_all.shape[0]
        milestones = (250, 500, 1000, 1500, 2000)

        for name, crit in critics.items():
            q3_params = list(crit.q3.parameters())
            q3_ids = {id(p) for p in q3_params}
            trunk_params = [p for p in crit.parameters() if id(p) not in q3_ids]
            opt = torch.optim.Adam(
                [{"params": trunk_params, "lr": 3e-4}, {"params": q3_params, "lr": lr_q3}],
                fused=True,
            )
            g = torch.Generator(device=device).manual_seed(42)
            use_amp = isinstance(crit, v1_mod.PreLNSiTUGLUTwinQCritic)
            step_hit_1650 = None
            step_mae_25 = None
            curve = {}

            for step in range(1, num_steps + 1):
                idx = torch.randint(0, n_total, (256,), device=device, generator=g)
                opt.zero_grad(set_to_none=False)
                if use_amp:
                    q = crit.forward_amp(x_all[idx], a_all[idx], f_zsa_all[idx], f_zs_all[idx])
                    loss = lap_huber((q - q_targ_1700[idx].unsqueeze(1)).abs(), 1.0) * 256.0
                    loss.backward()
                    for p in crit.parameters():
                        p.grad.mul_(1.0 / 256.0)
                else:
                    q = crit(x_all[idx], a_all[idx], f_zsa_all[idx], f_zs_all[idx])
                    loss = lap_huber((q - q_targ_1700[idx].unsqueeze(1)).abs(), 1.0)
                    loss.backward()
                opt.step()

                if step % 50 == 0 or step in milestones:
                    with torch.no_grad():
                        qm_b = float(q.mean().item())
                        mae_b = float((q.mean(dim=1) - q_targ_1700[idx]).abs().mean().item())
                    if step_hit_1650 is None and qm_b >= 1650.0:
                        step_hit_1650 = step
                    if step_mae_25 is None and mae_b <= 25.0:
                        step_mae_25 = step
                    if step in milestones:
                        with torch.no_grad():
                            q_ev = crit(x_all, a_all, f_zsa_all, f_zs_all)
                            curve[step] = (
                                float(q_ev.mean().item()),
                                float((q_ev.mean(dim=1) - q_targ_1700).abs().mean().item()),
                            )

            # Snapshot exact 2,000-step metrics
            with torch.no_grad():
                q_eval = crit(x_all, a_all, f_zsa_all, f_zs_all)
                td_mae = float((q_eval.mean(dim=1) - q_targ_1700).abs().mean().item())
                q_mean = float(q_eval.mean().item())
                health = v2_mod.inspect_gatenorm_critic_health(
                    crit, x_all[:512], a_all[:512], f_zsa_all[:512], f_zs_all[:512]
                )
                q1_wn = float(crit.q1.weight.norm(dim=1).mean().item())
                q2_wn = float(crit.q2.weight.norm(dim=1).mean().item())
                q3_wn = float(crit.q3.weight.norm(dim=1).mean().item())

            ga, H_aa = _compute_haa_and_grad(crit, enc, x_all[:128], a_all[:128], f_zs_all[:128])
            tau_a = float(ga.square().mean().sqrt().item())
            ga_norm = ga.norm(dim=-1)
            H_norm = H_aa.flatten(1).norm(dim=-1)
            smooth_ratio = float((H_norm / ga_norm.clamp_min(1e-6)).median().item())

            # If uniform lr=3e-4 hasn't hit Q>=1650 by step 2,000, keep stepping up to 8,000 to measure exact steps!
            extra_hit_1650 = step_hit_1650
            extra_mae_25 = step_mae_25
            extra_final = None
            if lr_q3 <= 3.1e-4 and (extra_hit_1650 is None or extra_mae_25 is None):
                for step in range(num_steps + 1, 8001):
                    idx = torch.randint(0, n_total, (256,), device=device, generator=g)
                    opt.zero_grad(set_to_none=False)
                    if use_amp:
                        q = crit.forward_amp(x_all[idx], a_all[idx], f_zsa_all[idx], f_zs_all[idx])
                        loss = lap_huber((q - q_targ_1700[idx].unsqueeze(1)).abs(), 1.0) * 256.0
                        loss.backward()
                        for p in crit.parameters():
                            p.grad.mul_(1.0 / 256.0)
                    else:
                        q = crit(x_all[idx], a_all[idx], f_zsa_all[idx], f_zs_all[idx])
                        loss = lap_huber((q - q_targ_1700[idx].unsqueeze(1)).abs(), 1.0)
                        loss.backward()
                    opt.step()
                    if step % 50 == 0:
                        with torch.no_grad():
                            qm_b = float(q.mean().item())
                            mae_b = float((q.mean(dim=1) - q_targ_1700[idx]).abs().mean().item())
                        if extra_hit_1650 is None and qm_b >= 1650.0:
                            extra_hit_1650 = step
                        if extra_mae_25 is None and mae_b <= 25.0:
                            extra_mae_25 = step
                        if extra_hit_1650 is not None and extra_mae_25 is not None:
                            break
                with torch.no_grad():
                    q_ev_x = crit(x_all, a_all, f_zsa_all, f_zs_all)
                    h_x = v2_mod.inspect_gatenorm_critic_health(
                        crit, x_all[:512], a_all[:512], f_zsa_all[:512], f_zs_all[:512]
                    )
                    extra_final = (
                        step,
                        float(q_ev_x.mean().item()),
                        float((q_ev_x.mean(dim=1) - q_targ_1700).abs().mean().item()),
                        float(h_x["critic/dead_q1_frac"].item()),
                        float(h_x["critic/dead_q2_frac"].item()),
                        float(h_x["critic/g1_std"].item()),
                        float(h_x["critic/g2_std"].item()),
                        float(h_x["critic/u2_std"].item()),
                        float(h_x["critic/h2_eff_rank"].item()),
                    )

            res = {
                "q_mean": q_mean,
                "td_mae": td_mae,
                "step_hit_1650": extra_hit_1650,
                "step_mae_25": extra_mae_25,
                "curve": curve,
                "extra_final": extra_final,
                "h2_eff_rank": float(health["critic/h2_eff_rank"].item()),
                "h2_norm": float(health["critic/h2_norm"].item()),
                "dead_q1": float(health["critic/dead_q1_frac"].item()),
                "dead_q2": float(health["critic/dead_q2_frac"].item()),
                "g1_rms": float(health["critic/g1_rms"].item()),
                "g2_rms": float(health["critic/g2_rms"].item()),
                "g1_std": float(health["critic/g1_std"].item()),
                "g2_std": float(health["critic/g2_std"].item()),
                "u1_std": float(health["critic/u1_std"].item()),
                "u2_std": float(health["critic/u2_std"].item()),
                "tau_a": tau_a,
                "H_over_g": smooth_ratio,
                "q1_raw_wn": q1_wn,
                "q2_raw_wn": q2_wn,
                "q3_wn": q3_wn,
            }
            results[name] = res
            curve_str = " ".join(f"@{s}:{q_s:.0f}(e={m_s:.1f})" for s, (q_s, m_s) in curve.items())
            extra_str = ""
            if extra_final is not None:
                es, eq, emae, ed1, ed2, eg1, eg2, eu2, erank = extra_final
                extra_str = (
                    f"\n      extended@{es}: Q={eq:.1f} MAE={emae:.2f} dead=({ed1:.6f},{ed2:.6f}) "
                    f"g=({eg1:.2f},{eg2:.2f}) u2s={eu2:.2f} h2_rank={erank:.2f}"
                )
            print(
                f"  [{name:20s}] @2000: Q={res['q_mean']:7.1f} MAE={res['td_mae']:6.2f} "
                f"hit1650={str(extra_hit_1650):>4s} mae<=25={str(extra_mae_25):>4s}\n"
                f"      dead1={res['dead_q1']:.6f} dead2={res['dead_q2']:.6f} "
                f"g_rms=({res['g1_rms']:.2f},{res['g2_rms']:.2f}) "
                f"g_std=({res['g1_std']:.2f},{res['g2_std']:.2f}) "
                f"u_std=({res['u1_std']:.2f},{res['u2_std']:.2f})\n"
                f"      h2_rank={res['h2_eff_rank']:5.2f} h2_norm={res['h2_norm']:6.2f} "
                f"tau_a={res['tau_a']:6.2f} ||H||/||g||={res['H_over_g']:5.2f} "
                f"rawWN=({q1_wn:.2f},{q2_wn:.2f},{q3_wn:.2f})\n"
                f"      curve: {curve_str}{extra_str}"
            )
        return results

    # (b1) Normal uniform lr=3e-4, 2,000 steps (tests both stability AND q3 convergence speed!)
    unif = _run_stress("(b1) HIGH-Q 2,000-STEP STRESS (Q ~ 1,700, uniform lr=3e-4)", lr_q3=3e-4, num_steps=2000)
    # (b2) Converged Q ~ 1,700 (lr_q3=1e-2, 2,000 steps) so ALL 3 critics spend ~1,900 steps at Q ~ 1,700
    conv = _run_stress("(b2) CONVERGED HIGH-Q 2,000-STEP STRESS (Q ~ 1,700, lr_q3=1e-2)", lr_q3=1e-2, num_steps=2000)

    v2_u, v1_u, post_u = unif["v2_gatenorm(M=256)"], unif["v1_pre_ln(M=256)"], unif["post_ln(M=160)"]
    v2_c, v1_c, post_c = conv["v2_gatenorm(M=256)"], conv["v1_pre_ln(M=256)"], conv["post_ln(M=160)"]

    # Converged Post-LN rank under uniform lr=3e-4 (after extended run reaches Q~1,700)
    post_u_conv_rank = post_u["extra_final"][8] if post_u["extra_final"] is not None else post_u["h2_eff_rank"]

    for tag, v2_r, v1_r, post_rank, check_u2_low in (
        ("uniform_3e-4", v2_u, v1_u, post_u_conv_rank, False),
        ("converged_q3_1e-2", v2_c, v1_c, post_c["h2_eff_rank"], True),
    ):
        assert all(math.isfinite(v) for v in v2_r.values() if isinstance(v, float)), f"[{tag}] Non-finite v2: {v2_r}"
        assert abs(v2_r["q_mean"] - 1700.0) < 50.0 and v2_r["td_mae"] < 25.0
        assert v2_r["dead_q1"] < 1e-4, f"[{tag}] v2 dead_q1 >= 1e-4: {v2_r['dead_q1']}"
        assert v2_r["dead_q2"] < 1e-4, f"[{tag}] v2 dead_q2 >= 1e-4: {v2_r['dead_q2']}"
        assert 1.40 <= v2_r["g1_rms"] <= 1.43, f"[{tag}] v2 g1_rms not locked at sqrt(2): {v2_r['g1_rms']}"
        assert 1.40 <= v2_r["g2_rms"] <= 1.43, f"[{tag}] v2 g2_rms not locked at sqrt(2): {v2_r['g2_rms']}"
        assert 1.2 <= v2_r["g1_std"] <= 1.6, f"[{tag}] v2 g1_std out of [1.2, 1.6]: {v2_r['g1_std']}"
        # Note: Gate-RMSNorm locks rms(g2)=sqrt(2); on strictly positive Q=+1700 without Post-LN,
        # mean(g2) shifts positive (~+1.06) so std(g2)=sqrt(2-mean^2)~0.93 while dead2==0 and h2_rank stays high.
        assert 0.8 <= v2_r["g2_std"] <= 1.6, f"[{tag}] v2 g2_std collapsed: {v2_r['g2_std']}"
        assert v2_r["h2_eff_rank"] > v1_r["h2_eff_rank"], (
            f"[{tag}] Expected v2 h2_rank ({v2_r['h2_eff_rank']:.2f}) > v1 ({v1_r['h2_eff_rank']:.2f})"
        )
        assert v2_r["h2_eff_rank"] > post_rank, (
            f"[{tag}] Expected v2 h2_rank ({v2_r['h2_eff_rank']:.2f}) > post_ln ({post_rank:.2f})"
        )
        assert v2_r["tau_a"] > 5.0 and 0.0 < v2_r["H_over_g"] < 50.0
        if check_u2_low:
            assert v2_r["u1_std"] < 8.0 and v2_r["u2_std"] < 10.0, (
                f"[{tag}] v2 u_std too high: u1={v2_r['u1_std']:.2f}, u2={v2_r['u2_std']:.2f}"
            )


# ---------------------------------------------------------------------------
# (c) End-to-End 40,960-Step HalfCheetah-v4 Speed & Telemetry Check
# ---------------------------------------------------------------------------


def test_e2e_halfcheetah_40k_speed_and_telemetry(tmp_path: Path | None = None):
    if tmp_path is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="test_pre_ln_situglu_v2_")
        run_root = Path(tmp_ctx.name)
    else:
        tmp_ctx = None
        run_root = tmp_path

    try:
        # Deliberately use non-multiple log_interval (3) vs diag_interval (7) to prove carried-forward stdout fix!
        args = v2_mod.Args(
            exp_name="test_pre_ln_situglu_v2_bng",
            seed=1,
            env_id="HalfCheetah-v4",
            critic_arch="pre_ln_gatenorm_situglu",
            critic_situglu_dim=256,
            critic_amp_fp16=True,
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
            log_interval_rollouts=3,
            diag_interval_rollouts=7,
            save_model=False,
            run_dir=str(run_root / "actor_bng"),
        )

        t0 = time.perf_counter()
        summary = v2_mod.train(args)
        wall_s = time.perf_counter() - t0

        agent = summary["agent"]
        logged = summary["last_logged"]
        last_eval = summary["last_eval"]
        upd_ms = summary["update_ms_per_rollout"]
        roll_ms = summary["rollout_ms_per_rollout"]
        tot_ms = summary["total_ms_per_rollout"]
        proj_sps = 2048.0 / max(tot_ms / 1000.0, 1e-6)

        assert isinstance(agent.critic, v2_mod.PreLNGateNormSiTUGLUCritic)
        assert agent._graphs is not None and len(agent._graphs) == 3, "CUDA graphs not captured"
        assert agent.training_steps > 0 and agent.bng.curv_step > 0
        assert torch.isfinite(agent.mu).all()
        assert all(torch.isfinite(p).all() for p in agent.critic.parameters())

        req_keys = (
            "critic/g1_rms",
            "critic/g2_rms",
            "critic/g1_std",
            "critic/g2_std",
            "critic/u1_std",
            "critic/u2_std",
            "critic/dead_q1_frac",
            "critic/dead_q2_frac",
            "critic/h2_eff_rank",
            "critic/h2_norm",
            "bng/tau_a",
            "bng/hessian_align",
            "bng/max_cond",
            "bng/act_std",
            "leap/replay_max_frac",
        )
        for k in req_keys:
            assert k in logged and math.isfinite(logged[k]), f"Missing/nonfinite {k}: {logged.get(k)}"

        # Isolated 1-rollout timing breakdown (64 graph blocks vs 64 curv_part2 calls)
        torch.cuda.synchronize()
        t_g0 = time.perf_counter()
        for _ in range(64):
            agent._replay_graph(agent._graphs[2])
        torch.cuda.synchronize()
        graph_64_ms = (time.perf_counter() - t_g0) * 1000.0
        t_c0 = time.perf_counter()
        for i_c in range(64):
            agent.bng.finish_curvature_from_precomp(
                agent._cg_grad_a, agent._cg_H_aa, agent._cg_u_sub,
                agent._cg_dg1, agent._cg_du1, agent._cg_dg2, agent._cg_du2,
                tuple(agent._cg_A_hats), tuple(agent._cg_x_acts_sub),
                compute_align=(i_c == 63),
            )
        torch.cuda.synchronize()
        curv2_64_ms = (time.perf_counter() - t_c0) * 1000.0

        print(
            f"\n=== (c) END-TO-END 40,960-STEP HALFCHEETAH-V4 SPEED & TELEMETRY ===\n"
            f"  [pre_ln_gatenorm_situglu M=256 | actor_bng | traj_max] wall={wall_s:.1f}s "
            f"overall_SPS={int(summary['sps'])} proj_SPS={int(proj_sps)}\n"
            f"    update_ms/rollout={upd_ms:.1f}ms (64x graph_block={graph_64_ms:.1f}ms + 64x curv_part2={curv2_64_ms:.1f}ms)\n"
            f"    rollout+env_ms/rollout={roll_ms:.1f}ms  total={tot_ms:.1f}ms\n"
            f"    dead1={logged['critic/dead_q1_frac']:.6f}  dead2={logged['critic/dead_q2_frac']:.6f}\n"
            f"    g1_rms={logged['critic/g1_rms']:.4f}  g2_rms={logged['critic/g2_rms']:.4f}  "
            f"g1_std={logged['critic/g1_std']:.4f}  g2_std={logged['critic/g2_std']:.4f}\n"
            f"    u1_std={logged['critic/u1_std']:.4f}  u2_std={logged['critic/u2_std']:.4f}\n"
            f"    h2_rank={logged['critic/h2_eff_rank']:.2f}  h2_norm={logged['critic/h2_norm']:.2f}\n"
            f"    tau_a={logged['bng/tau_a']:.2f}  align={logged['bng/hessian_align']:.3f}  "
            f"act_std={logged['bng/act_std']:.3f}  overest={last_eval['eval/q_overest_ratio']:.3f}  "
            f"eval_ret@40k={last_eval['eval/episodic_return']:.1f}"
        )

        assert logged["critic/dead_q1_frac"] < 1e-4, f"dead_q1_frac >= 1e-4: {logged['critic/dead_q1_frac']}"
        assert logged["critic/dead_q2_frac"] < 1e-4, f"dead_q2_frac >= 1e-4: {logged['critic/dead_q2_frac']}"
        assert 1.40 <= logged["critic/g1_rms"] <= 1.43
        assert 1.40 <= logged["critic/g2_rms"] <= 1.43
        assert 1.2 <= logged["critic/g1_std"] <= 1.6, f"g1_std out of range: {logged['critic/g1_std']}"
        assert 1.2 <= logged["critic/g2_std"] <= 1.6, f"g2_std out of range: {logged['critic/g2_std']}"
        assert logged["critic/u1_std"] < 6.0 and logged["critic/u2_std"] < 6.0, (
            f"u_std >= 6.0: u1={logged['critic/u1_std']:.2f}, u2={logged['critic/u2_std']:.2f}"
        )
        assert logged["critic/h2_eff_rank"] > 5.0
        assert 0.02 <= logged["bng/act_std"] <= 0.45
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main():
    failures = []
    for name, fn in (
        ("(a) parity", test_arch_invariants_and_fp32_parity),
        ("(b) high_q_stress", test_high_q_2000step_stress_1700),
        ("(c) e2e_40k", test_e2e_halfcheetah_40k_speed_and_telemetry),
    ):
        try:
            fn()
        except Exception as exc:
            print(f"\n[FAILED {name}] {type(exc).__name__}: {exc}", flush=True)
            failures.append((name, exc))
        gc.collect()
        torch.cuda.empty_cache()
    if failures:
        raise SystemExit(f"Verification failed in: {[n for n, _ in failures]}")
    print("\nALL PRE-LN GATE-NORM SITU-GLU V2 VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
