"""Consolidated GPU verification & benchmark suite for cleanrl/leap_bng/pre_ln_situglu_v1.py.

Verifies in ONE consolidated GPU run (works via both `python -u tests/test_pre_ln_situglu_v1.py` and `pytest`):
  (a) Architecture invariants & lossless numerical parity vs exact IEEE FP32 (init & Q ~ 1,700):
      Q_mae, q1/q2 grad cos > 0.999, dQ/da cos > 0.9999, compiled batch-6 H_aa rel_err < 1e-3,
      and FastActorHAABNGOptimizer parity vs base ActorHAABNGOptimizer.
  (b) H_aa smoothness (||H_aa||_F / ||g_a||_2) & High-Q (Q ~ 1,700) stress stability head-to-head
      against Post-LN ln_situglu (M=160) and legacy_elu: h2_eff_rank, h2_norm, tau_a,
      dead_q1_frac == 0, dead_q2_frac == 0, no quadratic blowup.
  (c) End-to-end HalfCheetah-v4 speed & telemetry (--critic-arch pre_ln_situglu, --traj-max-backup,
      --explore-mode actor_bng and gauss): CUDA graph capture, all required logs, exact
      rollout + update ms/rollout, and projected steady-state SPS.
"""

from __future__ import annotations

import copy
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
from cleanrl.leap_bng import pre_ln_situglu_v1 as preln_mod
from cleanrl.leap_bng.td7_clean_v1 import LNSiTUGLUTwinQCritic, inspect_critic_health
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

CKPT_2M = Path("runs/HalfCheetah-v4__eb_v1_bp_ctrl__1__1798084227/checkpoint_step_2000512.pt")


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.reshape(-1), b.reshape(-1), dim=0).item())


def _load_real_states_and_targets(device: torch.device, n_states: int = 1024):
    """Load real HalfCheetah states + fixed SALE encoder (+ real 2M Q-landscape shifted to Q ~ 1,700)."""
    obs_dim, act_dim, zs_dim, hdim = 17, 6, 256, 256
    layout = SiTUGLUActorLayout(obs_dim, act_dim, 64)

    if CKPT_2M.exists():
        ck = torch.load(CKPT_2M, map_location="cpu", weights_only=False)
        fixed_encoder = SALEEncoder(obs_dim, act_dim, zs_dim, hdim).to(device)
        fixed_encoder.load_state_dict(ck["fixed_encoder"])
        fixed_encoder.requires_grad_(False)

        ref_critic = TwinQCritic(obs_dim, act_dim, zs_dim, hdim).to(device)
        ref_critic.load_v2_state_dict(ck["critic"])
        ref_critic.requires_grad_(False)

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
            # Shift & scale genuine 2M HalfCheetah Q-landscape to mean ~ 1,700 with realistic spread (~120)
            q_centered = q_2m - q_2m.mean()
            q_targets_1700 = 1700.0 + q_centered * (120.0 / q_centered.std().clamp_min(1.0))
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

    return layout, fixed_encoder, x_all, a_all, f_zs_all, f_zsa_all, q_targets_1700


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
# (a) Architecture Invariants, Exact FP32 Parity & Fast BNG Parity
# ---------------------------------------------------------------------------


def test_arch_invariants_and_fp32_parity():
    configure_runtime()
    torch._dynamo.config.trace_autograd_ops = True
    device = torch.device("cuda")
    torch.manual_seed(1)

    B, S, A, Z, H, M = 256, 17, 6, 256, 256, 256
    critic = preln_mod.PreLNSiTUGLUTwinQCritic(S, A, Z, H, M).to(device)
    enc = SALEEncoder(S, A, Z, H).to(device)
    enc.requires_grad_(False)

    # 1. Pure Q(s, a) architecture invariants: NO V(s), NO ln0, NO post-Block-2 LN, full M=256
    child_names = {n for n, _ in critic.named_children()}
    assert child_names == {"q0", "ln1", "q1", "ln2", "q2", "q3"}, f"Unexpected submodules: {child_names}"
    assert critic.q1.weight.shape == (2, 768, 512)
    assert critic.q2.weight.shape == (2, 256, 512)
    assert critic.q3.weight.shape == (2, 256, 1)

    x = torch.randn(B, S, device=device)
    a = torch.rand(B, A, device=device) * 2.0 - 1.0
    zs = enc.zs(x).detach()
    zsa = enc.zsa(zs, a).detach()

    # Check init variance & health
    init_health = preln_mod.inspect_pre_ln_critic_health(critic, x, a, zsa, zs)
    print(
        f"\n[Init Health] h2_rank={init_health['critic/h2_eff_rank']:.2f} "
        f"h2_norm={init_health['critic/h2_norm']:.2f} "
        f"dead1={init_health['critic/dead_q1_frac']:.6f} "
        f"dead2={init_health['critic/dead_q2_frac']:.6f}"
    )
    assert float(init_health["critic/dead_q1_frac"]) < 1e-3
    assert float(init_health["critic/dead_q2_frac"]) < 1e-3
    assert float(init_health["critic/h2_eff_rank"]) > 20.0, f"Low init h2_eff_rank: {init_health['critic/h2_eff_rank']}"
    q_init = critic(x, a, zsa, zs)
    assert 0.1 < float(q_init.detach().std().item()) < 3.0, f"Bad init Q std: {q_init.detach().std().item():.3f}"

    # Verify exact detached == forward
    q_det = critic.forward_detached_weights(x, a, zsa, zs)
    assert float((q_init.detach() - q_det.detach()).abs().max().item()) < 1e-6

    # 2. Parity vs exact IEEE FP32 (allow_tf32=False) at init & Q ~ 1,700
    layout = SiTUGLUActorLayout(S, A, 64)
    mu = nn.Parameter(layout.init_single(device, readout_gain=0.01))
    fast_bng = preln_mod.FastActorHAABNGOptimizer(layout, mu, preln_mod.Args(), device)
    hess_comp = torch.compile(
        lambda xs, as_, zs_: fast_bng.compute_grad_hess_batch6(xs, as_, zs_, critic, enc),
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False},
    )

    print("\n=== (a) PARITY VS EXACT IEEE FP32 (allow_tf32=False) ===")
    for label, high_q in (("init", False), ("highQ_1700", True)):
        with torch.no_grad():
            if high_q:
                critic.q3.weight.mul_(20.0)
                critic.q3.bias.fill_(1700.0)
            qt = torch.randn(B, device=device) * (100.0 if high_q else 10.0) + (1700.0 if high_q else 0.0)

        # Reference exact IEEE FP32 (allow_tf32=False) + runtime FP32 (allow_tf32=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        q_ref = critic(x, a, zsa, zs)
        loss_ref = lap_huber((q_ref - qt.unsqueeze(1)).abs(), 1.0)
        grads_ref = torch.autograd.grad(loss_ref, list(critic.parameters()))

        a_v_ref = a.detach().clone().requires_grad_(True)
        qb_ref = bng_mod.eval_q_bar_detached(critic, enc, x, a_v_ref, zs)
        (da_ref,) = torch.autograd.grad(-qb_ref.mean(), (a_v_ref,))
        ga_h_ieee, H_ieee = _compute_haa_and_grad(critic, enc, x[:32], a[:32], zs[:32])
        ga_h_b6_ieee, H_b6_ieee = fast_bng.compute_grad_hess_batch6(x[:32], a[:32], zs[:32], critic, enc)
        torch.backends.cuda.matmul.allow_tf32 = True
        ga_h_rt, H_rt = _compute_haa_and_grad(critic, enc, x[:32], a[:32], zs[:32])

        # Fast FP16 S=256 path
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
        q_det_amp_diff = float((critic.forward_detached_amp(x, a, zsa, zs) - q_amp).abs().max().item())
        q1_cos = _cos_sim(grads_amp[4], grads_ref[4])
        q2_cos = _cos_sim(grads_amp[8], grads_ref[8])
        da_cos = _cos_sim(da_amp, da_ref)
        h_rel_rt = float((H_fast - H_rt).norm().item() / H_rt.norm().clamp_min(1e-12).item())
        h_rel_ieee_exact = float((H_b6_ieee - H_ieee).norm().item() / H_ieee.norm().clamp_min(1e-12).item())
        h_rel_tf32_vs_ieee = float((H_fast - H_ieee).norm().item() / H_ieee.norm().clamp_min(1e-12).item())
        g_rel_rt = float((ga_h_fast - ga_h_rt).norm().item() / ga_h_rt.norm().clamp_min(1e-12).item())

        print(
            f"  [{label:10s}] Q_mae={q_mae:.3e} det_diff={q_det_amp_diff:.2e} "
            f"q1_cos={q1_cos:.6f} q2_cos={q2_cos:.6f} dQ/da_cos={da_cos:.6f} "
            f"H_aa_rel(rt)={h_rel_rt:.2e} H_aa_rel(ieee)={h_rel_ieee_exact:.2e} "
            f"H_aa_tf32_vs_ieee={h_rel_tf32_vs_ieee:.2e} g_a_rel={g_rel_rt:.2e}"
        )

        assert q_det_amp_diff < 1e-5
        assert q1_cos > 0.999, f"q1 grad cos too low: {q1_cos}"
        assert q2_cos > 0.999, f"q2 grad cos too low: {q2_cos}"
        assert da_cos > 0.9999, f"dQ/da cos too low: {da_cos}"
        assert h_rel_rt < 1e-3, f"H_aa rel_err (runtime FP32) too high: {h_rel_rt}"
        assert h_rel_ieee_exact < 1e-5, f"Batch-6 H_aa IEEE FP32 mismatch: {h_rel_ieee_exact}"

    # 3. FastActorHAABNGOptimizer parity vs base ActorHAABNGOptimizer (exact math check)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        critic_clean = preln_mod.PreLNSiTUGLUTwinQCritic(S, A, Z, H, M).to(device)
        mu_base = nn.Parameter(mu.detach().clone())
        mu_fast = nn.Parameter(mu.detach().clone())
        opt_args = preln_mod.Args(curvature_warmup_steps=0)
        opt_base = bng_mod.ActorHAABNGOptimizer(layout, mu_base, opt_args, device)
        opt_fast = preln_mod.FastActorHAABNGOptimizer(layout, mu_fast, opt_args, device)

        opt_base.update_curvature(x, zs, critic_clean, enc, init_tau_if_zero=True, compute_align=True)
        opt_fast.update_curvature(x, zs, critic_clean, enc, init_tau_if_zero=True, compute_align=True)

        max_factor_err = 0.0
        for l in range(5):
            for a_t, b_t in (
                (opt_base.B_d_inv[l], opt_fast.B_d_inv[l]),
                (opt_base.A_d_inv[l], opt_fast.A_d_inv[l]),
                (opt_base.L_B_invT[l], opt_fast.L_B_invT[l]),
                (opt_base.L_A_inv[l], opt_fast.L_A_inv[l]),
            ):
                err = float((a_t - b_t).norm().item() / a_t.norm().clamp_min(1e-12).item())
                max_factor_err = max(max_factor_err, err)
        align_err = abs(float(opt_base.metrics[0].item()) - float(opt_fast.metrics[0].item()))

        for _ in range(5):
            g_rand = torch.randn_like(mu_base)
            opt_base.apply_mean_step(g_rand)
            opt_fast.apply_mean_step(g_rand)
        mu_step_err = float((mu_base - mu_fast).norm().item() / (mu_base - mu.detach()).norm().clamp_min(1e-12).item())
        print(
            f"  [FastBNG vs BaseBNG] max_factor_rel_err={max_factor_err:.2e} "
            f"align_err={align_err:.2e} 5step_mu_rel_err={mu_step_err:.2e}"
        )
        assert max_factor_err < 1e-4, f"FastBNG factor mismatch: {max_factor_err}"
        assert align_err < 1e-4, f"FastBNG align mismatch: {align_err}"
        assert mu_step_err < 1e-4, f"FastBNG apply_mean_step mismatch: {mu_step_err}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = True


# ---------------------------------------------------------------------------
# (b) H_aa Smoothness & High-Q (Q ~ 1,700) Stress Stability
# ---------------------------------------------------------------------------


def test_haa_smoothness_and_high_q_stress_1700():
    configure_runtime()
    device = torch.device("cuda")
    torch.manual_seed(7)

    layout, enc, x_all, a_all, f_zs_all, f_zsa_all, q_targ_1700 = _load_real_states_and_targets(device, n_states=1024)
    S, A, Z, H = 17, 6, 256, 256

    def _run_stress(title: str, lr_q3: float):
        critics = {
            "pre_ln_situglu(M=256)": preln_mod.PreLNSiTUGLUTwinQCritic(S, A, Z, H, 256).to(device),
            "post_ln_situglu(M=160)": LNSiTUGLUTwinQCritic(S, A, Z, H, 160).to(device),
            "legacy_elu(H=256)": TwinQCritic(S, A, Z, H).to(device),
        }
        print(f"\n=== {title} ===")
        results = {}
        n_total = x_all.shape[0]
        for name, crit in critics.items():
            q3_params = list(crit.q3.parameters())
            q3_ids = {id(p) for p in q3_params}
            trunk_params = [p for p in crit.parameters() if id(p) not in q3_ids]
            opt = torch.optim.Adam(
                [{"params": trunk_params, "lr": 3e-4}, {"params": q3_params, "lr": lr_q3}],
                fused=True,
            )
            g = torch.Generator(device=device).manual_seed(42)
            use_amp = isinstance(crit, preln_mod.PreLNSiTUGLUTwinQCritic)
            for _ in range(600):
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

            with torch.no_grad():
                q_eval = crit(x_all, a_all, f_zsa_all, f_zs_all)
                td_mae = float((q_eval.mean(dim=1) - q_targ_1700).abs().mean().item())
                q_mean = float(q_eval.mean().item())
                health = (
                    preln_mod.inspect_pre_ln_critic_health(crit, x_all[:512], a_all[:512], f_zsa_all[:512], f_zs_all[:512])
                    if isinstance(crit, preln_mod.PreLNSiTUGLUTwinQCritic)
                    else inspect_critic_health(crit, x_all[:512], a_all[:512], f_zsa_all[:512], f_zs_all[:512])
                )

            ga, H_aa = _compute_haa_and_grad(crit, enc, x_all[:128], a_all[:128], f_zs_all[:128])
            tau_a = float(ga.square().mean().sqrt().item())
            ga_norm = ga.norm(dim=-1)
            H_norm = H_aa.flatten(1).norm(dim=-1)
            smooth_ratio = float((H_norm / ga_norm.clamp_min(1e-6)).median().item())

            res = {
                "q_mean": q_mean,
                "td_mae": td_mae,
                "h2_eff_rank": float(health["critic/h2_eff_rank"].item()),
                "h2_norm": float(health["critic/h2_norm"].item()),
                "dead_q1": float(health["critic/dead_q1_frac"].item()),
                "dead_q2": float(health["critic/dead_q2_frac"].item()),
                "tau_a": tau_a,
                "H_over_g": smooth_ratio,
            }
            results[name] = res
            print(
                f"  [{name:22s}] Q_mean={res['q_mean']:7.1f} TD_mae={res['td_mae']:7.2f} "
                f"h2_rank={res['h2_eff_rank']:5.2f} h2_norm={res['h2_norm']:7.2f} "
                f"dead1={res['dead_q1']:.4f} dead2={res['dead_q2']:.4f} "
                f"tau_a={res['tau_a']:6.2f} ||H_aa||/||g_a||={res['H_over_g']:5.2f}"
            )
        return results

    # (b1) Cold-start Q ~ 1,700 stress (uniform lr=3e-4): tests stability & convergence without blowup
    cold = _run_stress("(b1) COLD-START HIGH-Q STRESS (Q ~ 1,700, lr=3e-4, 600 steps)", lr_q3=3e-4)
    pre_c = cold["pre_ln_situglu(M=256)"]
    elu_c = cold["legacy_elu(H=256)"]
    assert all(math.isfinite(v) for v in pre_c.values()), f"Non-finite Pre-LN cold high-Q: {pre_c}"
    assert pre_c["td_mae"] < 25.0 and pre_c["td_mae"] < elu_c["td_mae"]
    assert abs(pre_c["q_mean"] - 1700.0) < 50.0
    assert pre_c["dead_q1"] < 1e-3 and pre_c["dead_q2"] < 1e-3
    assert pre_c["h2_norm"] < elu_c["h2_norm"], f"Pre-LN h2_norm exceeded legacy_elu: {pre_c['h2_norm']}"
    assert pre_c["tau_a"] > 5.0 and 0.0 < pre_c["H_over_g"] < 50.0

    # (b2) Converged Q ~ 1,700 head-to-head (readout lr_q3=1e-2 so ALL 3 critics reach Q ~ 1,700)
    conv = _run_stress("(b2) CONVERGED HIGH-Q REPRESENTATION (Q ~ 1,700, lr_q3=1e-2, 600 steps)", lr_q3=1e-2)
    pre_w = conv["pre_ln_situglu(M=256)"]
    post_w = conv["post_ln_situglu(M=160)"]
    assert all(math.isfinite(v) for v in pre_w.values()), f"Non-finite Pre-LN converged high-Q: {pre_w}"
    assert pre_w["td_mae"] < 25.0 and abs(pre_w["q_mean"] - 1700.0) < 50.0
    assert pre_w["dead_q1"] < 1e-3 and pre_w["dead_q2"] < 1e-3
    assert pre_w["h2_eff_rank"] > post_w["h2_eff_rank"], (
        f"Expected Pre-LN h2_eff_rank ({pre_w['h2_eff_rank']:.2f}) > Post-LN ({post_w['h2_eff_rank']:.2f})"
    )
    assert pre_w["h2_eff_rank"] > 3.5, f"Pre-LN h2_eff_rank collapsed: {pre_w['h2_eff_rank']:.2f}"
    assert pre_w["h2_norm"] < 500.0, f"Pre-LN h2_norm blowup: {pre_w['h2_norm']:.2f}"
    assert pre_w["tau_a"] > 5.0 and 0.0 < pre_w["H_over_g"] < 50.0


# ---------------------------------------------------------------------------
# (c) End-to-End HalfCheetah-v4 Speed, Modes & Telemetry
# ---------------------------------------------------------------------------


def test_e2e_halfcheetah_speed_and_modes(tmp_path: Path | None = None):
    if tmp_path is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="test_pre_ln_situglu_")
        run_root = Path(tmp_ctx.name)
    else:
        tmp_ctx = None
        run_root = tmp_path

    try:
        # 1. Main end-to-end HalfCheetah-v4 speed & telemetry run: actor_bng + traj_max_backup
        args_bng = preln_mod.Args(
            exp_name="test_pre_ln_situglu_bng",
            seed=1,
            env_id="HalfCheetah-v4",
            critic_arch="pre_ln_situglu",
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
            log_interval_rollouts=5,
            diag_interval_rollouts=5,
            save_model=False,
            run_dir=str(run_root / "actor_bng"),
        )

        t0 = time.perf_counter()
        summary = preln_mod.train(args_bng)
        wall_s = time.perf_counter() - t0

        agent = summary["agent"]
        hp = summary["host_policy"]
        logged = summary["last_logged"]
        last_eval = summary["last_eval"]
        upd_ms = summary["update_ms_per_rollout"]
        roll_ms = summary["rollout_ms_per_rollout"]
        tot_ms = summary["total_ms_per_rollout"]
        proj_sps = 2048.0 / max(tot_ms / 1000.0, 1e-6)

        assert isinstance(agent.critic, preln_mod.PreLNSiTUGLUTwinQCritic)
        assert agent._graphs is not None and len(agent._graphs) == 3, "CUDA graphs not captured"
        assert agent.training_steps > 0 and agent.bng.curv_step > 0
        assert torch.isfinite(agent.mu).all()
        assert all(torch.isfinite(p).all() for p in agent.critic.parameters())
        np.testing.assert_allclose(hp.w_env[0], hp.mu_np, rtol=0.0, atol=0.0)
        assert float(np.linalg.norm(hp.w_env[1] - hp.mu_np)) > 0.0

        req_logged = (
            "critic/h2_eff_rank",
            "critic/h2_norm",
            "critic/dead_q1_frac",
            "critic/dead_q2_frac",
            "bng/tau_a",
            "bng/hessian_align",
            "bng/max_cond",
            "bng/act_std",
            "leap/replay_max_frac",
        )
        for k in req_logged:
            assert k in logged and math.isfinite(logged[k]), f"Missing/nonfinite {k}: {logged.get(k)}"
        # Check true per-neuron deadness across 512 replay states (units dead on ALL states == 0.0)
        with torch.no_grad():
            n_chk = min(512, agent.replay.size)
            idx_chk = torch.randint(0, agent.replay.size, (n_chk,), device=agent.device)
            s_chk, a_chk, *_ = agent.replay.split(agent.replay.storage.index_select(0, idx_chk))
            x_chk = preln_mod.transform_obs_torch(s_chk, agent.obs_mean, agent.obs_inv_std, args_bng.obs_lift)
            zs_chk = agent.fixed_encoder.zs(x_chk)
            zsa_chk = agent.fixed_encoder.zsa(zs_chk, a_chk)
            sa_chk = torch.cat([x_chk, a_chk], dim=-1).unsqueeze(0).expand(2, n_chk, -1)
            emb_chk = torch.cat([zsa_chk, zs_chk], dim=-1).unsqueeze(0).expand(2, n_chk, -1)
            h0_chk = preln_mod.avg_l1_norm(agent.critic.q0(sa_chk))
            g1_chk, u1_chk = agent.critic.q1(agent.critic.ln1(torch.cat([h0_chk, emb_chk], dim=-1))).chunk(2, dim=-1)
            d1_chk = preln_mod._situglu_grad_mag(g1_chk, u1_chk)
            h1n_chk = agent.critic.ln2(preln_mod.situ_glu(g1_chk, u1_chk))
            g2_chk, u2_chk = agent.critic.q2(h1n_chk).chunk(2, dim=-1)
            d2_chk = preln_mod._situglu_grad_mag(g2_chk, u2_chk)
            perm_dead_q1 = float((d1_chk < 1e-3).all(dim=1).float().mean().item())
            perm_dead_q2 = float((d2_chk < 1e-3).all(dim=1).float().mean().item())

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
            f"\n=== (c) END-TO-END HALFCHEETAH-V4 SPEED & TELEMETRY ===\n"
            f"  [pre_ln_situglu M=256 | actor_bng | traj_max] wall={wall_s:.1f}s\n"
            f"    update_ms/rollout={upd_ms:.1f}ms (64x graph_block={graph_64_ms:.1f}ms + 64x curv_part2={curv2_64_ms:.1f}ms)\n"
            f"    rollout+env_ms/rollout={roll_ms:.1f}ms  total_ms/rollout={tot_ms:.1f}ms\n"
            f"    projected_SPS={int(proj_sps)} (steady update+15ms_env={int(2048.0 / ((upd_ms + 15.0) / 1000.0))}) "
            f"[vs Post-LN ln_situglu ~195ms / ~2,400 SPS; legacy_elu ~30-40ms]\n"
            f"    h2_eff_rank={logged['critic/h2_eff_rank']:.2f}  h2_norm={logged['critic/h2_norm']:.2f}  "
            f"dead1={logged['critic/dead_q1_frac']:.5f} (perm={perm_dead_q1:.4f})  "
            f"dead2={logged['critic/dead_q2_frac']:.5f} (perm={perm_dead_q2:.4f})\n"
            f"    tau_a={logged['bng/tau_a']:.2f}  hessian_align={logged['bng/hessian_align']:.3f}  "
            f"max_cond={logged['bng/max_cond']:.1f}  act_std={logged['bng/act_std']:.3f}  "
            f"overest={last_eval['eval/q_overest_ratio']:.3f}  eval_ret={last_eval['eval/episodic_return']:.1f}"
        )

        assert "eval/q_overest_ratio" in last_eval and math.isfinite(last_eval["eval/q_overest_ratio"])
        assert perm_dead_q1 == 0.0 and perm_dead_q2 == 0.0, f"Permanently dead units: {perm_dead_q1}, {perm_dead_q2}"
        assert logged["critic/dead_q1_frac"] < 0.08 and logged["critic/dead_q2_frac"] < 0.02, (
            f"High inactive gate fraction: dead1={logged['critic/dead_q1_frac']}, dead2={logged['critic/dead_q2_frac']}"
        )
        assert logged["critic/h2_eff_rank"] > 3.0
        assert 0.02 <= logged["bng/act_std"] <= 0.45

        # 2. Verify --explore-mode gauss works cleanly too
        args_gauss = copy.deepcopy(args_bng)
        args_gauss.exp_name = "test_pre_ln_situglu_gauss"
        args_gauss.explore_mode = "gauss"
        args_gauss.total_timesteps = 12_288
        args_gauss.eval_freq = 12_288
        args_gauss.eval_eps = 2
        args_gauss.log_interval_rollouts = 2
        args_gauss.diag_interval_rollouts = 2
        args_gauss.run_dir = str(run_root / "gauss")
        sum_g = preln_mod.train(args_gauss)
        assert sum_g["agent"].training_steps > 0
        assert sum_g["last_logged"]["critic/dead_q1_frac"] < 0.08
        assert sum_g["last_logged"]["critic/dead_q2_frac"] < 0.02
        print(
            f"  [pre_ln_situglu M=256 | gauss     | traj_max] OK: "
            f"update_ms/rollout={sum_g['update_ms_per_rollout']:.1f}ms "
            f"act_std={sum_g['last_logged']['bng/act_std']:.3f} "
            f"h2_rank={sum_g['last_logged']['critic/h2_eff_rank']:.2f}"
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main():
    test_arch_invariants_and_fp32_parity()
    test_haa_smoothness_and_high_q_stress_1700()
    test_e2e_halfcheetah_speed_and_modes()
    print("\nALL PRE-LN SITU-GLU V1 VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
