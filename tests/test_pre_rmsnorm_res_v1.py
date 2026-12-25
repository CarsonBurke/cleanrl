"""Consolidated GPU verification & benchmark suite for cleanrl/leap_bng/pre_rmsnorm_res_v1.py.

Verifies in ONE consolidated GPU run (works via `python -u tests/test_pre_rmsnorm_res_v1.py` and `pytest`):
  (a) Architecture invariants, immediate Step-1 full-rank gradient flow across every layer
      (q0, q_in, up1, down1, up2, q3, r1, p1, r2, p2), and lossless static-FP16 (S=256) parity vs
      exact IEEE FP32 (allow_tf32=False) at both init and high-Q (Q ~ 1,700):
      q_in/up1/down1/up2 grad cos > 0.999, dQ/da cos > 0.9999, H_aa rel_err < 1e-3.
  (b) Head-to-head stress tests on real 2M HalfCheetah states (`pre_rmsnorm_res_v1` vs `v1_pre_ln`
      vs `v2_gatenorm`):
      - (b1) Static Q ~ 1,700 (2,000 steps, uniform lr=3e-4): fast hit1650 <= 300, MAE < 2.5,
             sharp tau_a >= 14.5, smooth ||H_aa||/||g_a||, near-zero dead units.
      - (b3) Non-stationary TD-drift stress (10,000 steps, uniform lr=3e-4, N(0, 80^2) TD noise +
             scale ramp + rotating state-action target): verifies v1_pre_ln suffers Block-1 drift
             while pre_rmsnorm_res_v1 stays < 0.005 dead with lower MAE and lower g1/u1 inflation.
  (c) End-to-end 40,960-step HalfCheetah-v4 CUDA-graphed check: SPS, eval_ret@40k, overest,
      dead1/dead2, g1s/g2s/u1s/u2s, h2_rank, h2_norm, up1/up2/down1/q3 wnorms, r/p scalars,
      tau_a, and carried-forward stdout/TB telemetry.
"""

from __future__ import annotations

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
from cleanrl.leap_bng import pre_rmsnorm_res_v1 as rms_mod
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


def _compute_haa_and_grad(
    critic: nn.Module, enc: SALEEncoder, x_sub: torch.Tensor, a_sub: torch.Tensor, fzs_sub: torch.Tensor
):
    A = a_sub.shape[-1]
    a_v = a_sub.detach().clone().requires_grad_(True)
    qb = bng_mod.eval_q_bar_detached(critic, enc, x_sub, a_v, fzs_sub)
    (ga,) = torch.autograd.grad(qb.sum(), a_v, create_graph=True)
    H_aa = torch.stack(
        [torch.autograd.grad(ga[:, j].sum(), a_v, retain_graph=(j < A - 1))[0] for j in range(A)], dim=1
    )
    return ga.detach(), H_aa.detach()


# ---------------------------------------------------------------------------
# (a) Architecture Invariants, Step-1 Gradient Flow & Lossless FP32 Parity
# ---------------------------------------------------------------------------


def test_arch_grad_flow_and_fp32_parity():
    configure_runtime()
    torch._dynamo.config.trace_autograd_ops = True
    device = torch.device("cuda")
    torch.manual_seed(1)

    B, S, A, Z, H, M = 256, 17, 6, 256, 256, 256
    critic = rms_mod.PreRMSNormResSiTUGLUCritic(S, A, Z, H, M, down1_gain=0.5, b2_skip=True).to(device)
    enc = SALEEncoder(S, A, Z, H).to(device)
    enc.requires_grad_(False)

    # 1. Pure Q(s, a) invariants: ZERO V(s), ZERO LN affines, ZERO WeightNorm/GateNorm, ZERO linear down2
    child_names = {n for n, _ in critic.named_children()}
    assert child_names == {"q0", "q_in", "up1", "down1", "up2", "q3"}, f"Unexpected submodules: {child_names}"
    assert critic.q_in.weight.shape == (2, 768, 256)
    assert critic.up1.weight.shape == (2, 256, 512)
    assert critic.down1.weight.shape == (2, 256, 256)
    assert critic.up2.weight.shape == (2, 256, 512)
    assert critic.q3.weight.shape == (2, 256, 1)
    assert critic.r1.shape == (2, 1, 1) and critic.p1.shape == (2, 1, 1)
    assert critic.r2.shape == (2, 1, 1) and critic.p2.shape == (2, 1, 1)
    assert abs(float(critic.q_in.weight.detach().norm(dim=1).mean().item()) - 1.0) < 1e-4
    assert abs(float(critic.up1.weight.detach().norm(dim=1).mean().item()) - math.sqrt(2.0)) < 1e-4
    assert abs(float(critic.down1.weight.detach().norm(dim=1).mean().item()) - 0.5) < 1e-4
    assert abs(float(critic.up2.weight.detach().norm(dim=1).mean().item()) - math.sqrt(2.0)) < 1e-4

    x = torch.randn(B, S, device=device)
    a = torch.rand(B, A, device=device) * 2.0 - 1.0
    zs = enc.zs(x).detach()
    zsa = enc.zsa(zs, a).detach()
    qt_init = torch.randn(B, device=device) * 10.0 + 5.0

    init_h = rms_mod.inspect_pre_rmsnorm_critic_health(critic, x, a, zsa, zs)
    print(
        f"\n=== (a) INIT HEALTH, STEP-1 GRAD FLOW & LOSSLESS STATIC-FP16 PARITY ===\n"
        f"  [Init Health] h2_rank={init_h['critic/h2_eff_rank']:.2f} h2_norm={init_h['critic/h2_norm']:.2f} "
        f"g1s={init_h['critic/g1_std']:.4f} g2s={init_h['critic/g2_std']:.4f} "
        f"u1s={init_h['critic/u1_std']:.4f} u2s={init_h['critic/u2_std']:.4f} "
        f"dead=({init_h['critic/dead_q1_frac']:.6f},{init_h['critic/dead_q2_frac']:.6f}) "
        f"upW=({init_h['critic/up1_wnorm']:.3f},{init_h['critic/up2_wnorm']:.3f}) "
        f"down1W={init_h['critic/down1_wnorm']:.3f}"
    )
    assert float(init_h["critic/dead_q1_frac"]) < 1e-4
    assert float(init_h["critic/dead_q2_frac"]) < 1e-4
    assert 1.3 <= float(init_h["critic/g1_std"]) <= 1.5
    assert 1.3 <= float(init_h["critic/g2_std"]) <= 1.5
    assert float(init_h["critic/h2_eff_rank"]) > 20.0

    # 2. Immediate Step-1 full-rank gradient flow (every single layer & scalar active on Step 1!)
    param_names = [n for n, _ in critic.named_parameters()]
    params_list = list(critic.parameters())
    q_s1 = critic.forward_amp(x, a, zsa, zs)
    grads_s1 = dict(
        zip(
            param_names,
            (
                g * (1.0 / 256.0)
                for g in torch.autograd.grad(lap_huber((q_s1 - qt_init.unsqueeze(1)).abs(), 1.0) * 256.0, params_list)
            ),
        )
    )
    g1_norms = {n: float(g.norm().item()) for n, g in grads_s1.items()}
    print(
        f"  [Step-1 grads] q0={g1_norms['q0.weight']:.3e} q_in={g1_norms['q_in.weight']:.3e} "
        f"up1={g1_norms['up1.weight']:.3e} down1={g1_norms['down1.weight']:.3e} "
        f"up2={g1_norms['up2.weight']:.3e} q3={g1_norms['q3.weight']:.3e} "
        f"r=({g1_norms['r1']:.2e},{g1_norms['r2']:.2e}) p=({g1_norms['p1']:.2e},{g1_norms['p2']:.2e})"
    )
    for req_p in ("q0.weight", "q_in.weight", "up1.weight", "down1.weight", "up2.weight", "q3.weight", "r1", "p1", "r2", "p2"):
        assert g1_norms[req_p] > 1e-5, f"Step-1 gradient too small for {req_p}: {g1_norms[req_p]}"

    # 3. Lossless static-FP16 (S=256) parity vs exact IEEE FP32 (allow_tf32=False) at init & highQ_1700
    layout = SiTUGLUActorLayout(S, A, 64)
    mu = nn.Parameter(layout.init_single(device, readout_gain=0.01))
    fast_bng = rms_mod.FastActorHAABNGOptimizer(layout, mu, rms_mod.Args(), device)
    hess_comp = torch.compile(
        lambda xs, as_, zs_: fast_bng.compute_grad_hess_batch6(xs, as_, zs_, critic, enc),
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False},
    )

    for label, high_q in (("init", False), ("highQ_1700", True)):
        with torch.no_grad():
            if high_q:
                critic.q3.weight.mul_(20.0)
                critic.q3.bias.fill_(1700.0)
            qt = torch.randn(B, device=device) * (100.0 if high_q else 10.0) + (1700.0 if high_q else 5.0)

        torch.backends.cuda.matmul.allow_tf32 = False
        q_ref = critic(x, a, zsa, zs)
        q_det_ref = critic.forward_detached_weights(x, a, zsa, zs)
        loss_ref = lap_huber((q_ref - qt.unsqueeze(1)).abs(), 1.0)
        grads_ref = dict(zip(param_names, torch.autograd.grad(loss_ref, params_list)))

        a_v_ref = a.detach().clone().requires_grad_(True)
        qb_ref = bng_mod.eval_q_bar_detached(critic, enc, x, a_v_ref, zs)
        (da_ref,) = torch.autograd.grad(-qb_ref.mean(), (a_v_ref,))
        ga_h_ieee, H_ieee = _compute_haa_and_grad(critic, enc, x[:32], a[:32], zs[:32])
        ga_h_b6_ieee, H_b6_ieee = fast_bng.compute_grad_hess_batch6(x[:32], a[:32], zs[:32], critic, enc)
        torch.backends.cuda.matmul.allow_tf32 = True
        ga_h_rt, H_rt = _compute_haa_and_grad(critic, enc, x[:32], a[:32], zs[:32])

        q_amp = critic.forward_amp(x, a, zsa, zs)
        loss_amp = lap_huber((q_amp - qt.unsqueeze(1)).abs(), 1.0) * 256.0
        grads_amp = dict(
            zip(param_names, (g * (1.0 / 256.0) for g in torch.autograd.grad(loss_amp, params_list)))
        )

        a_v_amp = a.detach().clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.float16):
            zh = F.elu(F.linear(torch.cat([zs, a_v_amp], dim=-1), enc.zsa1.weight.detach(), enc.zsa1.bias.detach()))
            zh = F.elu(F.linear(zh, enc.zsa2.weight.detach(), enc.zsa2.bias.detach()))
            zsa_amp = F.linear(zh, enc.zsa3.weight.detach(), enc.zsa3.bias.detach())
        qb_amp = critic.forward_detached_amp(x, a_v_amp, zsa_amp.float(), zs).mean(dim=1)
        (da_sum,) = torch.autograd.grad(-qb_amp.sum(), (a_v_amp,))
        da_amp = da_sum * (1.0 / B)

        ga_h_fast, H_fast = hess_comp(x[:32], a[:32], zs[:32])

        q_mae = float((q_amp - q_ref).abs().mean().item())
        q_det_exact = float((q_det_ref - q_ref).abs().max().item())
        q_det_amp_diff = float((critic.forward_detached_amp(x, a, zsa, zs) - q_amp).abs().max().item())
        cos_qin = _cos_sim(grads_amp["q_in.weight"], grads_ref["q_in.weight"])
        cos_up1 = _cos_sim(grads_amp["up1.weight"], grads_ref["up1.weight"])
        cos_dn1 = _cos_sim(grads_amp["down1.weight"], grads_ref["down1.weight"])
        cos_up2 = _cos_sim(grads_amp["up2.weight"], grads_ref["up2.weight"])
        da_cos = _cos_sim(da_amp, da_ref)
        h_rel_rt = float((H_fast - H_rt).norm().item() / H_rt.norm().clamp_min(1e-12).item())
        h_rel_ieee = float((H_b6_ieee - H_ieee).norm().item() / H_ieee.norm().clamp_min(1e-12).item())
        g_rel_rt = float((ga_h_fast - ga_h_rt).norm().item() / ga_h_rt.norm().clamp_min(1e-12).item())

        print(
            f"  [{label:10s}] Q_mae={q_mae:.3e} det=({q_det_exact:.1e},{q_det_amp_diff:.1e}) "
            f"cos(q_in={cos_qin:.6f}, up1={cos_up1:.6f}, dn1={cos_dn1:.6f}, up2={cos_up2:.6f}) "
            f"dQ/da={da_cos:.6f} H_aa_rel(rt={h_rel_rt:.2e}, ieee={h_rel_ieee:.2e}) g_a_rel={g_rel_rt:.2e}"
        )

        assert q_det_exact < 1e-4 and q_det_amp_diff < 1e-4
        for lname, cval in (("q_in", cos_qin), ("up1", cos_up1), ("down1", cos_dn1), ("up2", cos_up2)):
            assert cval > 0.999, f"[{label}] {lname} grad cos too low: {cval}"
        assert da_cos > 0.9999, f"[{label}] dQ/da cos too low: {da_cos}"
        assert h_rel_rt < 1e-3, f"[{label}] H_aa rel_err (rt) too high: {h_rel_rt}"
        assert h_rel_ieee < 1e-5, f"[{label}] H_aa batch-6 IEEE mismatch: {h_rel_ieee}"


# ---------------------------------------------------------------------------
# (b) Head-to-Head Static Q ~ 1,700 (b1) + Non-Stationary TD-Drift (b3) Stress
# ---------------------------------------------------------------------------


def test_high_q_static_and_nonstationary_drift_stress():
    configure_runtime()
    device = torch.device("cuda")
    torch.manual_seed(7)

    src, _layout, enc, x_all, a_all, f_zs_all, f_zsa_all, q_targ_1700 = _load_real_2m_states_and_targets(
        device, n_states=1024
    )
    print(
        f"\n[Stress States Source] {src} (n={x_all.shape[0]}, "
        f"target Q mean={q_targ_1700.mean():.1f}, std={q_targ_1700.std():.1f})"
    )
    S, A, Z, H, M = 17, 6, 256, 256, 256
    n_total = x_all.shape[0]

    def _make_critics() -> dict[str, nn.Module]:
        torch.manual_seed(7)
        return {
            "pre_rmsnorm_res_v1": rms_mod.PreRMSNormResSiTUGLUCritic(S, A, Z, H, M, down1_gain=0.5, b2_skip=True).to(device),
            "v1_pre_ln": v1_mod.PreLNSiTUGLUTwinQCritic(S, A, Z, H, M).to(device),
            "v2_gatenorm": v2_mod.PreLNGateNormSiTUGLUCritic(S, A, Z, H, M).to(device),
        }

    def _summarize(crit: nn.Module, q_target: torch.Tensor) -> dict[str, float]:
        with torch.no_grad():
            q_ev = crit(x_all, a_all, f_zsa_all, f_zs_all)
            qm = float(q_ev.mean().item())
            mae = float((q_ev.mean(dim=1) - q_target).abs().mean().item())
            h = rms_mod.inspect_pre_rmsnorm_critic_health(crit, x_all[:512], a_all[:512], f_zsa_all[:512], f_zs_all[:512])
        ga, H_aa = _compute_haa_and_grad(crit, enc, x_all[:128], a_all[:128], f_zs_all[:128])
        tau_a = float(ga.square().mean().sqrt().item())
        hg = float((H_aa.flatten(1).norm(dim=-1) / ga.norm(dim=-1).clamp_min(1e-6)).median().item())
        w1 = float((crit.up1 if isinstance(crit, rms_mod.PreRMSNormResSiTUGLUCritic) else crit.q1).weight.norm(dim=1).mean().item())
        w2 = float((crit.up2 if isinstance(crit, rms_mod.PreRMSNormResSiTUGLUCritic) else crit.q2).weight.norm(dim=1).mean().item())
        return {
            "q_mean": qm,
            "mae": mae,
            "dead1": float(h["critic/dead_q1_frac"].item()),
            "dead2": float(h["critic/dead_q2_frac"].item()),
            "g1s": float(h["critic/g1_std"].item()),
            "g2s": float(h["critic/g2_std"].item()),
            "u1s": float(h["critic/u1_std"].item()),
            "u2s": float(h["critic/u2_std"].item()),
            "h2_rank": float(h["critic/h2_eff_rank"].item()),
            "h2_norm": float(h["critic/h2_norm"].item()),
            "tau_a": tau_a,
            "hg": hg,
            "w1": w1,
            "w2": w2,
            "w3": float(crit.q3.weight.norm(dim=1).mean().item()),
        }

    # --- (b1) Static Q ~ 1,700 (2,000 steps, uniform lr=3e-4) ---
    print("\n=== (b1) STATIC Q ~ 1,700 STRESS (2,000 steps, uniform lr=3e-4) ===")
    b1_res = {}
    for name, crit in _make_critics().items():
        opt = torch.optim.Adam(crit.parameters(), lr=3e-4, fused=True)
        g = torch.Generator(device=device).manual_seed(42)
        hit1650 = None
        for step in range(1, 2001):
            idx = torch.randint(0, n_total, (256,), device=device, generator=g)
            opt.zero_grad(set_to_none=False)
            q = crit.forward_amp(x_all[idx], a_all[idx], f_zsa_all[idx], f_zs_all[idx])
            (lap_huber((q - q_targ_1700[idx].unsqueeze(1)).abs(), 1.0) * 256.0).backward()
            for p in crit.parameters():
                p.grad.mul_(1.0 / 256.0)
            opt.step()
            if hit1650 is None and step % 25 == 0 and float(q.detach().mean().item()) >= 1650.0:
                hit1650 = step
        r = _summarize(crit, q_targ_1700)
        r["hit1650"] = hit1650
        b1_res[name] = r
        print(
            f"  [{name:<19s}] hit={str(hit1650):>4s} Q={r['q_mean']:7.1f} MAE={r['mae']:5.2f} "
            f"dead=({r['dead1']:.5f},{r['dead2']:.5f}) g=({r['g1s']:.2f},{r['g2s']:.2f}) "
            f"u=({r['u1s']:.2f},{r['u2s']:.2f}) rank={r['h2_rank']:4.2f} h2N={r['h2_norm']:6.1f} "
            f"tau_a={r['tau_a']:5.2f} H/g={r['hg']:.2f} W=({r['w1']:.2f},{r['w2']:.2f},{r['w3']:.2f})"
        )

    # --- (b3) Non-Stationary TD-Drift Stress (10,000 steps, uniform lr=3e-4, noise=80 + drift + rot) ---
    with torch.no_grad():
        g_b = torch.Generator(device=device).manual_seed(999)
        sa_cat = torch.cat([x_all, a_all], dim=-1)
        W_b1 = torch.randn(sa_cat.shape[-1], 32, device=device, generator=g_b) / math.sqrt(sa_cat.shape[-1])
        W_b2 = torch.randn(sa_cat.shape[-1], 32, device=device, generator=g_b) / math.sqrt(sa_cat.shape[-1])
        v_b1 = torch.randn(32, device=device, generator=g_b)
        v_b2 = torch.randn(32, device=device, generator=g_b)
        b1_raw = torch.sin(sa_cat @ W_b1) @ v_b1
        b2_raw = torch.cos(sa_cat @ W_b2) @ v_b2
        basis1 = (b1_raw - b1_raw.mean()) / b1_raw.std().clamp_min(1e-6)
        basis2 = (b2_raw - b2_raw.mean()) / b2_raw.std().clamp_min(1e-6)
        q_centered = q_targ_1700 - q_targ_1700.mean()

    def target_at_step(step: int) -> torch.Tensor:
        q_mean_t = (200.0 + 1500.0 * (step / 4000.0)) if step <= 4000 else (1800.0 + 300.0 * math.sin(2.0 * math.pi * (step - 4000) / 3000.0))
        theta = 2.0 * math.pi * step / 2500.0
        return q_mean_t + q_centered + 180.0 * (math.cos(theta) * basis1 + math.sin(theta) * basis2)

    print("\n=== (b3) NON-STATIONARY TD-DRIFT STRESS (10,000 steps, uniform lr=3e-4, noise=80, drift+rot) ===")
    b3_res = {}
    for name, crit in _make_critics().items():
        opt = torch.optim.Adam(crit.parameters(), lr=3e-4, fused=True)
        g = torch.Generator(device=device).manual_seed(42)
        for step in range(1, 10001):
            idx = torch.randint(0, n_total, (256,), device=device, generator=g)
            if (step - 1) % 256 == 0:
                q_clean_t = target_at_step(step)
            y_b = q_clean_t[idx] + torch.randn(256, device=device, generator=g) * 80.0
            opt.zero_grad(set_to_none=False)
            q = crit.forward_amp(x_all[idx], a_all[idx], f_zsa_all[idx], f_zs_all[idx])
            (lap_huber((q - y_b.unsqueeze(1)).abs(), 1.0) * 256.0).backward()
            for p in crit.parameters():
                p.grad.mul_(1.0 / 256.0)
            opt.step()
        r = _summarize(crit, q_clean_t)
        b3_res[name] = r
        print(
            f"  [{name:<19s}] @10k MAE={r['mae']:5.2f} "
            f"dead=({r['dead1']:.5f},{r['dead2']:.5f}) g=({r['g1s']:.2f},{r['g2s']:.2f}) "
            f"u=({r['u1s']:.2f},{r['u2s']:.2f}) rank={r['h2_rank']:4.2f} h2N={r['h2_norm']:6.1f} "
            f"tau_a={r['tau_a']:5.2f} H/g={r['hg']:.2f} W=({r['w1']:.2f},{r['w2']:.2f},{r['w3']:.2f})"
        )

    # Assertions
    r1 = b1_res["pre_rmsnorm_res_v1"]
    v2_1 = b1_res["v2_gatenorm"]
    assert r1["hit1650"] is not None and r1["hit1650"] <= 300, f"Slow convergence: hit1650={r1['hit1650']}"
    assert r1["hit1650"] < v2_1["hit1650"], f"Expected faster than v2 ({v2_1['hit1650']}), got {r1['hit1650']}"
    assert abs(r1["q_mean"] - 1700.0) < 50.0 and r1["mae"] < 2.5
    assert r1["dead1"] < 0.005 and r1["dead2"] < 0.005
    assert r1["tau_a"] >= 14.5 and 0.0 < r1["hg"] < 3.0

    r3 = b3_res["pre_rmsnorm_res_v1"]
    v1_3 = b3_res["v1_pre_ln"]
    assert r3["dead1"] < 0.005 and r3["dead2"] < 0.005, f"(b3) dead units too high: {r3['dead1']}, {r3['dead2']}"
    assert r3["dead1"] < 0.1 * max(v1_3["dead1"], 1e-4), (
        f"Expected >=10x lower Block-1 dead frac than v1 ({v1_3['dead1']:.5f}), got {r3['dead1']:.5f}"
    )
    assert r3["g1s"] < v1_3["g1s"] and r3["u1s"] < v1_3["u1s"]
    assert r3["mae"] < v1_3["mae"], f"Expected lower (b3) MAE than v1 ({v1_3['mae']:.2f}), got {r3['mae']:.2f}"


# ---------------------------------------------------------------------------
# (c) End-to-End 40,960-Step HalfCheetah-v4 CUDA-Graphed Check
# ---------------------------------------------------------------------------


def test_e2e_halfcheetah_40k_speed_and_telemetry(tmp_path: Path | None = None):
    if tmp_path is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="test_pre_rmsnorm_res_v1_")
        run_root = Path(tmp_ctx.name)
    else:
        tmp_ctx = None
        run_root = tmp_path

    try:
        # Non-multiple log_interval (3) vs diag_interval (7) verifies carried-forward telemetry
        args = rms_mod.Args(
            exp_name="test_pre_rmsnorm_res_v1_bng",
            seed=1,
            env_id="HalfCheetah-v4",
            critic_arch="pre_rmsnorm_res_situglu",
            down1_init_gain=0.5,
            b2_skip=True,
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
        summary = rms_mod.train(args)
        wall_s = time.perf_counter() - t0

        agent = summary["agent"]
        logged = summary["last_logged"]
        last_eval = summary["last_eval"]
        upd_ms = summary["update_ms_per_rollout"]
        roll_ms = summary["rollout_ms_per_rollout"]
        tot_ms = summary["total_ms_per_rollout"]
        proj_sps = 2048.0 / max(tot_ms / 1000.0, 1e-6)

        assert isinstance(agent.critic, rms_mod.PreRMSNormResSiTUGLUCritic)
        assert agent._graphs is not None and len(agent._graphs) == 3, "CUDA graphs not captured"
        assert agent.training_steps > 0 and agent.bng.curv_step > 0
        assert torch.isfinite(agent.mu).all()
        assert all(torch.isfinite(p).all() for p in agent.critic.parameters())

        req_keys = (
            "critic/dead_q1_frac",
            "critic/dead_q2_frac",
            "critic/g1_std",
            "critic/g2_std",
            "critic/u1_std",
            "critic/u2_std",
            "critic/h2_eff_rank",
            "critic/h2_norm",
            "critic/up1_wnorm",
            "critic/up2_wnorm",
            "critic/down1_wnorm",
            "critic/q3_wnorm",
            "critic/r1",
            "critic/p1",
            "critic/r2",
            "critic/p2",
            "bng/tau_a",
            "bng/hessian_align",
            "bng/max_cond",
            "bng/act_std",
            "leap/replay_max_frac",
        )
        for k in req_keys:
            assert k in logged and math.isfinite(logged[k]), f"Missing/nonfinite {k}: {logged.get(k)}"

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
            f"  [pre_rmsnorm_res_v1 | b1_res(ortho down1=0.5) + b2_skip | actor_bng | traj_max]\n"
            f"    wall={wall_s:.1f}s  overall_SPS={int(summary['sps'])}  proj_SPS={int(proj_sps)}\n"
            f"    update_ms/rollout={upd_ms:.1f}ms (64x graph_block={graph_64_ms:.1f}ms + 64x curv_part2={curv2_64_ms:.1f}ms)\n"
            f"    rollout+env_ms/rollout={roll_ms:.1f}ms  total={tot_ms:.1f}ms\n"
            f"    eval_ret@40k={last_eval['eval/episodic_return']:.1f}  overest={last_eval['eval/q_overest_ratio']:.3f}\n"
            f"    dead1={logged['critic/dead_q1_frac']:.6f}  dead2={logged['critic/dead_q2_frac']:.6f}\n"
            f"    g1s={logged['critic/g1_std']:.4f}  g2s={logged['critic/g2_std']:.4f}  "
            f"u1s={logged['critic/u1_std']:.4f}  u2s={logged['critic/u2_std']:.4f}\n"
            f"    h2_rank={logged['critic/h2_eff_rank']:.2f}  h2_norm={logged['critic/h2_norm']:.2f}\n"
            f"    upW=({logged['critic/up1_wnorm']:.3f},{logged['critic/up2_wnorm']:.3f})  "
            f"dn1W={logged['critic/down1_wnorm']:.3f}  q3W={logged['critic/q3_wnorm']:.3f}\n"
            f"    r=({logged['critic/r1']:.3f},{logged['critic/r2']:.3f})  "
            f"p=({logged['critic/p1']:.3f},{logged['critic/p2']:.3f})\n"
            f"    tau_a={logged['bng/tau_a']:.2f}  align={logged['bng/hessian_align']:.3f}  "
            f"act_std={logged['bng/act_std']:.3f}"
        )

        assert logged["critic/dead_q1_frac"] < 0.005, f"dead_q1_frac >= 0.005: {logged['critic/dead_q1_frac']}"
        assert logged["critic/dead_q2_frac"] < 0.005, f"dead_q2_frac >= 0.005: {logged['critic/dead_q2_frac']}"
        assert logged["critic/h2_eff_rank"] > 5.0
        assert 0.02 <= logged["bng/act_std"] <= 0.45
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main():
    failures = []
    for name, fn in (
        ("(a) parity", test_arch_grad_flow_and_fp32_parity),
        ("(b) static_and_drift_stress", test_high_q_static_and_nonstationary_drift_stress),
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
    print("\nALL PRE-RMSNORM RESIDUAL SITU-GLU V1 VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
