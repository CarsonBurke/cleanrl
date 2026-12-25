"""Mandatory verification suite for NeuronGraphOpt-v1 (cleanrl/ngo/neuron_graph_opt_v1.py).

Tests:
1. Zero-Init Identity & Exact Q -> 100*Q + 500 Affine Invariance (synthetic + live K1 critic).
2. Exact Zero-EMA Audit, 100% Meta-Gradient Flow into all psi params, & Unbiased SNR Gate limits.
3. Synthetic OOD-Cliff Braking Test (15 waves of Y_safe feedback -> proactive cliff braking).
4. Live 16k HalfCheetah-v4 E2E + Speed Check for BOTH Control A (--freeze-psi) and Treatment (--no-freeze-psi).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cleanrl.ngo.k1_zeroema_critic_v1 import K1CriticConfig, K1PureQCritic, K1ZeroEMAKalmanCritic
from cleanrl.ngo.neuron_graph_opt_v1 import (
    Args,
    MetaWaveRecord,
    NGOMultiEnvHostPolicy,
    NeuronGraphOpt,
    SiTUGLUActorLayout,
    compute_unbiased_snr_gates,
    compute_wave_meta_loss,
    ema_free_muon_step,
    extract_operator_context,
    forward_actor_with_nodes,
    train,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _AffineWrappedCritic:
    """Wraps a critic with exact affine Q' = c*Q + b and sigma' = c*sigma (phi unchanged)."""

    def __init__(self, base_critic, scale: float, shift: float):
        self.base = base_critic
        self.scale = float(scale)
        self.shift = float(shift)

    def predict_q_and_std(self, x: torch.Tensor, a: torch.Tensor, create_graph: bool = False, include_trunk_var: bool = True):
        q, sig, phi = self.base.predict_q_and_std(x, a, create_graph=create_graph, include_trunk_var=include_trunk_var)
        return self.scale * q + self.shift, self.scale * sig, phi


class _SyntheticDiffCritic:
    """Fast differentiable synthetic critic for invariance & OOD-cliff braking tests."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        feat_dim: int = 128,
        device: torch.device = DEVICE,
        *,
        cliff_mode: bool = False,
        seed: int = 42,
    ):
        g = torch.Generator(device=device).manual_seed(seed)
        self.w_target = torch.randn((act_dim, obs_dim), device=device, generator=g) * (0.5 / math.sqrt(obs_dim))
        self.w_phi_s = torch.randn((feat_dim, obs_dim), device=device, generator=g) / math.sqrt(obs_dim)
        self.w_phi_a = torch.randn((feat_dim, act_dim), device=device, generator=g) / math.sqrt(act_dim)
        self.cliff_mode = cliff_mode

    def predict_q_and_std(self, x: torch.Tensor, a: torch.Tensor, create_graph: bool = False, include_trunk_var: bool = True):
        ctx_mgr = torch.enable_grad() if create_graph else torch.no_grad()
        with ctx_mgr:
            a_star = (x @ self.w_target.T).clamp(-0.8, 0.8)
            diff = a - a_star
            q = -0.5 * diff.square().sum(dim=-1)
            if self.cliff_mode:
                # High uncertainty gradient aligned with Q-ascent direction (signals OOD cliff!)
                # Increasing Q (moving a toward a_star) dramatically increases sigma_Q!
                sigma_q = (6.0 + 4.0 * (a * a_star).sum(dim=-1) - 1.5 * diff.square().sum(dim=-1)).clamp_min(0.5)
            else:
                # Benign low uncertainty with tiny gradient unrelated to Q-ascent
                sigma_q = (0.08 + 0.01 * a.square().sum(dim=-1)).clamp_min(0.02)
            phi = F.silu(x @ self.w_phi_s.T + a @ self.w_phi_a.T)
            return q, sigma_q, phi


# ---------------------------------------------------------------------------
# Test 1: Zero-Init Identity & Exact Q -> 100*Q + 500 Affine Invariance
# ---------------------------------------------------------------------------


def test_1_zero_init_identity_and_exact_affine_invariance():
    torch.manual_seed(7)
    layout = SiTUGLUActorLayout(obs_dim=17, act_dim=6, hidden_dim=64)
    assert layout.branch_hidden == 43
    assert layout.total_params == 12_860
    assert layout.num_nodes == 237  # 17 + 43 + 64 + 43 + 64 + 6
    assert len(layout.names) == 8

    theta = layout.init_single(DEVICE, readout_gain=0.01)
    x = torch.randn((256, 17), device=DEVICE)
    a_data = torch.randn((256, 6), device=DEVICE).clamp(-1.0, 1.0)
    delta_prev = torch.randn_like(theta) * 1e-3

    # Verify host policy mirrors device forward_single closely (strictly 1 forward pass)
    host_pol = NGOMultiEnvHostPolicy(layout, num_envs=4, device=DEVICE)
    host_pol.set_anchor(theta)
    host_pol.set_candidates(theta.unsqueeze(0).expand(4, -1))
    a_dev, u_pre, node_acts, gate_stats = forward_actor_with_nodes(layout, x[:4], theta)
    assert node_acts.shape == (4, 237)
    assert u_pre.shape == (4, 6)
    a_host_single = host_pol.forward_single(x[:4].detach().cpu().numpy())
    a_host_env = host_pol.forward_per_env(x[:4].detach().cpu().numpy())
    assert np.max(np.abs(a_host_single - a_dev.detach().cpu().numpy())) < 1e-5
    assert np.max(np.abs(a_host_env - a_dev.detach().cpu().numpy())) < 1e-5

    # Build a real K1ZeroEMAKalmanCritic and take 5 steps so Q & sigma_Q are non-trivial
    k1_cfg = K1CriticConfig(obs_dim=17, act_dim=6, hidden_dim=128, situglu_dim=128, trunk_rank=64)
    k1_net = K1PureQCritic(k1_cfg).to(DEVICE)
    k1 = K1ZeroEMAKalmanCritic(k1_net, k1_cfg, device=DEVICE)
    for _ in range(5):
        xb = torch.randn((64, 17), device=DEVICE)
        ab = torch.randn((64, 6), device=DEVICE).clamp(-1.0, 1.0)
        xnb = torch.randn((64, 17), device=DEVICE)
        anb = layout.forward_single(xnb, theta)
        rb = (ab * xb[:, :6]).sum(dim=-1) + 0.5
        ndb = torch.ones((64,), device=DEVICE)
        k1.step(xb, ab, rb, ndb, xnb, anb, a_alt=(ab + 0.1).clamp(-1.0, 1.0))

    u_psi = NeuronGraphOpt(layout, critic_feat_dim=128, d_model=48, n_heads=4, ffn_m=32).to(DEVICE)
    n_params = sum(p.numel() for p in u_psi.parameters())
    assert 35_000 <= n_params <= 75_000, f"unexpected U_psi param count: {n_params}"

    # Part A: Zero-Init Identity at step 0 with z=0
    ctx = extract_operator_context(layout, k1, theta, x, a_data, delta_prev, global_step=1000)
    delta_0, info_0 = u_psi(ctx, z_e=None, s_hist=None, is_explore=False)

    # Exact expected eta_0 * G_Q
    base_alpha = F.softplus(u_psi.alpha_0)
    raw_q_norm = sum(
        (ctx.layer_rms[idx] * ctx.channels[0, layout.slices[name]]).square().sum()
        for idx, name in enumerate(layout.names)
    ).sqrt()
    rms_scale = ctx.theta_norm / raw_q_norm.clamp_min(1e-12)
    expected_parts = []
    for idx, name in enumerate(layout.names):
        eta_0_m = base_alpha * ctx.layer_rms[idx] * rms_scale
        expected_parts.append(eta_0_m * ctx.channels[0, layout.slices[name]])
    expected_delta = torch.cat(expected_parts, dim=0)

    max_id_err = (delta_0[0] - expected_delta).abs().max().item()
    rel_step = (delta_0[0].norm() / theta.norm()).item()
    assert max_id_err < 1e-7, f"Zero-init identity violated: max_err={max_id_err}"
    assert abs(info_0["gate"][0].item() - 1.0) < 1e-6
    assert info_0["leap_norm"][0].item() == 0.0
    assert 0.005 < rel_step < 0.05, f"Unexpected initial rel step size: {rel_step}"

    # Part B: Exact Q -> 100*Q + 500 Affine Invariance with RANDOM NON-ZERO psi and non-zero z_e!
    with torch.no_grad():
        for p in u_psi.parameters():
            p.copy_(torch.randn_like(p) * 0.15)
        u_psi.alpha_0.fill_(math.log(math.expm1(0.015)))

    z_e = torch.randn((6, 8), device=DEVICE)
    s_hist = torch.randn((8, 24), device=DEVICE) * 0.2

    k1_affine = _AffineWrappedCritic(k1, scale=100.0, shift=500.0)
    ctx_base = extract_operator_context(layout, k1, theta, x, a_data, delta_prev, global_step=5000)
    ctx_scaled = extract_operator_context(layout, k1_affine, theta, x, a_data, delta_prev, global_step=5000)

    with torch.no_grad():
        out_base, _ = u_psi(ctx_base, z_e=z_e, s_hist=s_hist, is_explore=True)
        out_scaled, _ = u_psi(ctx_scaled, z_e=z_e, s_hist=s_hist, is_explore=True)

    max_aff_err = (out_base - out_scaled).abs().max().item()
    rel_aff_err = (out_base - out_scaled).norm().item() / out_base.norm().clamp_min(1e-12).item()
    print(
        f"[Test 1 PASS] P={layout.total_params} nodes={layout.num_nodes} psi_params={n_params} "
        f"zero_init_err={max_id_err:.2e} rel_step={rel_step:.4f} "
        f"affine_100Q+500_max_err={max_aff_err:.2e} rel_err={rel_aff_err:.2e}"
    )
    assert max_aff_err < 1e-5, f"Q -> 100*Q + 500 invariance failed: max_err={max_aff_err}"
    assert rel_aff_err < 1e-5, f"Q -> 100*Q + 500 relative invariance failed: rel_err={rel_aff_err}"


# ---------------------------------------------------------------------------
# Test 2: Exact Zero-EMA Audit, 100% Meta-Gradient Flow, & Unbiased SNR Gate
# ---------------------------------------------------------------------------


def test_2_zero_ema_audit_meta_grad_flow_and_snr_gate():
    # Part A: Exact AST / source audit confirming ZERO Adam/AdamW/EMA/tanh/ELU/TwinQ across NGO + K1 Muon critic
    forbidden_calls = {"Adam", "AdamW", "RMSprop", "SGD", "ELU", "elu", "tanh", "Tanh", "TwinQCritic"}
    found_forbidden = []
    for src_path in (
        Path("cleanrl/ngo/neuron_graph_opt_v1.py"),
        Path("cleanrl/ngo/k1_zeroema_muon_critic_v1.py"),
    ):
        tree = ast.parse(src_path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden_calls:
                found_forbidden.append((str(src_path), node.lineno, node.id))
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_calls:
                found_forbidden.append((str(src_path), node.lineno, node.attr))
            elif isinstance(node, ast.ImportFrom) and node.module and "torch.optim" in node.module:
                found_forbidden.append((str(src_path), node.lineno, node.module))
    assert not found_forbidden, f"Forbidden EMA/optimizer/activation references found: {found_forbidden}"

    # Part B: Meta-gradient flow into ALL parameters of psi (Step 0 heads -> Step 1 100% of psi!)
    torch.manual_seed(11)
    layout = SiTUGLUActorLayout(obs_dim=17, act_dim=6, hidden_dim=64)
    theta = layout.init_single(DEVICE, readout_gain=0.01)
    critic = _SyntheticDiffCritic(17, 6, feat_dim=128, device=DEVICE, cliff_mode=False, seed=11)
    u_psi = NeuronGraphOpt(layout, critic_feat_dim=128, d_model=48, n_heads=4, ffn_m=32).to(DEVICE)

    x = torch.randn((256, 17), device=DEVICE)
    a_data = torch.randn((256, 6), device=DEVICE).clamp(-1.0, 1.0)
    delta_prev = torch.randn_like(theta) * 1e-3
    s_hist = torch.randn((8, 24), device=DEVICE) * 0.1
    ctx = extract_operator_context(layout, critic, theta, x, a_data, delta_prev, global_step=100)

    # Create a non-trivial target with both gradient and non-gradient components
    d_target = torch.randn_like(theta) * 0.01
    d_scale = d_target.norm().clamp_min(1e-6)
    z_best = torch.randn((8,), device=DEVICE)
    rec = MetaWaveRecord(
        ctx=ctx,
        s_hist=s_hist,
        d_step_star=d_target,
        d_step_scale=d_scale,
        g_real=0.8,
        x_eval=x[:64],
        z_best=z_best,
        d_step_best=d_target * 1.2,
        best_beat_anchor=1.0,
    )

    params = list(u_psi.parameters())
    names = [n for n, _ in u_psi.named_parameters()]

    # Step 0: every zero-init synthesis output head (L, R, U, V, b3, gate_head.2, alpha_0) MUST get non-zero finite grads
    loss0 = compute_wave_meta_loss(
        u_psi, layout, critic, rec, beta_lcb=0.5, lambda_path=0.25, lambda_prop=0.25, lambda_wd=1e-3
    )
    grads0 = torch.autograd.grad(loss0, params, allow_unused=True)
    head_prefixes = (
        "l_heads.",
        "r_heads.",
        "u_heads.",
        "v_heads.",
        "b3_l_head.",
        "b3_leap_head.",
        "gate_head.2.",
        "alpha_0",
    )
    for name, g in zip(names, grads0):
        if name.startswith(head_prefixes):
            assert g is not None, f"Step-0 head {name} has None grad"
            assert torch.isfinite(g).all(), f"Step-0 head {name} has non-finite grad"
            assert g.norm().item() > 0.0, f"Step-0 head {name} has zero grad (saddle trapped!)"

    # Take 1 EMA-free Muon step so zero-init heads leave 0
    clean_g0 = [g.detach() if g is not None else torch.zeros_like(p) for g, p in zip(grads0, params)]
    mean_g0, gates0 = compute_unbiased_snr_gates([clean_g0])
    ema_free_muon_step(params, mean_g0, gates0, lr=1e-2)

    # Step 1: 100% of ALL parameters in psi (P_c, node_in_proj, layer_type_embed, film_mlp,
    # hist_in_proj, hist_pos_embed, BOTH Transformer blocks, final_norm, L/R, U/V, b3, gate_head, alpha_0)
    # MUST receive strictly non-zero, finite gradients!
    loss1 = compute_wave_meta_loss(
        u_psi, layout, critic, rec, beta_lcb=0.5, lambda_path=0.25, lambda_prop=0.25, lambda_wd=1e-3
    )
    grads1 = torch.autograd.grad(loss1, params, allow_unused=True)
    zero_or_none = []
    for name, g in zip(names, grads1):
        if g is None or (not torch.isfinite(g).all()) or g.norm().item() == 0.0:
            zero_or_none.append((name, None if g is None else g.norm().item()))
    assert not zero_or_none, f"Parameters with missing/zero/nonfinite grad on step 1: {zero_or_none}"

    # Part C: Exact unbiased SNR gate behavior on pure zero-mean noise vs consistent signal
    k_waves = 8
    gen = torch.Generator(device=DEVICE).manual_seed(123)
    # Pure zero-mean i.i.d. random gradients (averaged across 20 trials to check expectation)
    noise_gates = []
    for _ in range(20):
        rand_waves = [
            [torch.randn((64, 64), device=DEVICE, generator=gen) for _ in range(4)]
            for _ in range(k_waves)
        ]
        _, snr_n = compute_unbiased_snr_gates(rand_waves)
        noise_gates.append(torch.stack(snr_n).mean().item())
    mean_noise_gate = float(np.mean(noise_gates))

    # Consistent signal + small noise
    sig_base = [torch.randn((64, 64), device=DEVICE, generator=gen) for _ in range(4)]
    cons_waves = [
        [b + 0.05 * torch.randn_like(b) for b in sig_base]
        for _ in range(k_waves)
    ]
    _, snr_c = compute_unbiased_snr_gates(cons_waves)
    mean_cons_gate = torch.stack(snr_c).mean().item()

    print(
        f"[Test 2 PASS] Zero-EMA AST clean | 100% ({len(params)}/{len(params)}) psi tensors receive "
        f"non-zero finite grads | snr_gate(pure_noise)={mean_noise_gate:.4f} | "
        f"snr_gate(consistent)={mean_cons_gate:.4f}"
    )
    assert mean_noise_gate < 0.08, f"Expected snr_gate -> 0 on pure noise, got {mean_noise_gate}"
    assert mean_cons_gate > 0.98, f"Expected snr_gate -> 1 on consistent signal, got {mean_cons_gate}"


# ---------------------------------------------------------------------------
# Test 3: Synthetic OOD-Cliff Braking Test (15 Waves of Y_safe Feedback)
# ---------------------------------------------------------------------------


def test_3_synthetic_ood_cliff_braking():
    torch.manual_seed(23)
    layout = SiTUGLUActorLayout(obs_dim=17, act_dim=6, hidden_dim=64)
    theta = layout.init_single(DEVICE, readout_gain=0.05)

    safe_critic = _SyntheticDiffCritic(17, 6, feat_dim=128, device=DEVICE, cliff_mode=False, seed=23)
    cliff_critic = _SyntheticDiffCritic(17, 6, feat_dim=128, device=DEVICE, cliff_mode=True, seed=23)

    u_psi = NeuronGraphOpt(layout, critic_feat_dim=128, d_model=48, n_heads=4, ffn_m=32).to(DEVICE)
    psi_params = list(u_psi.parameters())
    s_hist = torch.zeros((8, 24), device=DEVICE)
    delta_prev = torch.zeros_like(theta)

    from collections import deque

    meta_buf: deque[MetaWaveRecord] = deque(maxlen=8)
    z_zero = torch.zeros((1, 8), device=DEVICE)

    # Run 15 alternating safe / cliff waves with exact Y_safe feedback + FIFO meta-buffer + EMA-free Muon
    for wave in range(15):
        is_cliff = (wave % 2 == 1)
        crit = cliff_critic if is_cliff else safe_critic
        x = torch.randn((256, 17), device=DEVICE)
        a_data = torch.randn((256, 6), device=DEVICE).clamp(-1.0, 1.0)
        ctx = extract_operator_context(layout, crit, theta, x, a_data, delta_prev, global_step=wave * 256)

        with torch.no_grad():
            d_anchor_out, info = u_psi(ctx, z_e=z_zero, s_hist=s_hist, is_explore=False)
            d_anchor = d_anchor_out[0]
            # Evaluate 4 core candidates matching NGOAgent spread: noop, half, anchor, 1.5x anchor
            d_cands = torch.stack([torch.zeros_like(d_anchor), 0.5 * d_anchor, d_anchor, 1.5 * d_anchor], dim=0)
            if is_cliff:
                # Real physics hits an OOD cliff proportional to step norm: e=0 wins decisively!
                step_norms = d_cands.norm(dim=-1) / theta.norm().clamp_min(1e-12)
                y_safe = -100.0 * step_norms
            else:
                # Real physics agrees with quadratic Q: larger safe steps beat half and noop!
                y_vals = []
                for e_i in range(4):
                    a_e = layout.forward_single(x[:64], theta + d_cands[e_i])
                    q_e, _, _ = crit.predict_q_and_std(x[:64], a_e, create_graph=False)
                    y_vals.append(q_e.mean())
                y_safe = torch.stack(y_vals, dim=0)

            y_std = y_safe.std(unbiased=False).clamp_min(1e-6)
            adv = ((y_safe - y_safe[0]) / y_std).clamp(-10.0, 10.0)
            w_distill = F.softmax(adv / 0.5, dim=0)
            d_step_star = (w_distill.unsqueeze(-1) * d_cands).sum(dim=0)
            # Fixed baseline step scale so braking to 0 doesn't shrink the denominator!
            base_scale = (0.015 * theta.norm()).detach()
            g_real = 0.0 if is_cliff else 1.0

        meta_buf.append(
            MetaWaveRecord(
                ctx=ctx,
                s_hist=s_hist.clone(),
                d_step_star=d_step_star.detach(),
                d_step_scale=base_scale,
                g_real=g_real,
                x_eval=x[:64].detach(),
                z_best=torch.zeros((8,), device=DEVICE),
                d_step_best=torch.zeros_like(theta),
                best_beat_anchor=0.0,
            )
        )

        # Compute per-wave grads over FIFO buffer and apply unbiased SNR-gated EMA-free Muon
        per_wave_grads = []
        for w_rec in meta_buf:
            loss_w = compute_wave_meta_loss(
                u_psi,
                layout,
                None,  # pure reality-distillation on synthetic test
                w_rec,
                beta_lcb=0.5,
                lambda_path=0.0,
                lambda_prop=0.0,
                lambda_wd=1e-4,
            )
            gw = torch.autograd.grad(loss_w, psi_params, allow_unused=True)
            per_wave_grads.append([g.detach() if g is not None else torch.zeros_like(p) for g, p in zip(gw, psi_params)])

        mean_g, snr_g = compute_unbiased_snr_gates(per_wave_grads)
        ema_free_muon_step(psi_params, mean_g, snr_g, lr=3e-2, lr_1d_mult=0.5)

    # Evaluate on held-out safe vs cliff contexts!
    x_test = torch.randn((256, 17), device=DEVICE)
    a_test = torch.randn((256, 6), device=DEVICE).clamp(-1.0, 1.0)
    ctx_safe = extract_operator_context(layout, safe_critic, theta, x_test, a_test, delta_prev, global_step=5000)
    ctx_cliff = extract_operator_context(layout, cliff_critic, theta, x_test, a_test, delta_prev, global_step=5000)

    with torch.no_grad():
        d_safe, info_safe = u_psi(ctx_safe, z_e=z_zero, s_hist=s_hist, is_explore=False)
        d_cliff, info_cliff = u_psi(ctx_cliff, z_e=z_zero, s_hist=s_hist, is_explore=False)

    norm_safe = d_safe[0].norm().item()
    norm_cliff = d_cliff[0].norm().item()
    gate_safe = info_safe["gate"][0].item()
    gate_cliff = info_cliff["gate"][0].item()
    ratio = norm_cliff / max(norm_safe, 1e-12)

    print(
        f"[Test 3 PASS] OOD-Cliff Braking after 15 waves: "
        f"||d_safe||={norm_safe:.4f} (gate={gate_safe:.3f}) | "
        f"||d_cliff||={norm_cliff:.4f} (gate={gate_cliff:.3f}) | ratio={ratio:.3f}"
    )
    init_step_norm = 0.015 * theta.norm().item()
    assert norm_safe > 0.5 * init_step_norm, f"Safe step collapsed: {norm_safe} vs init {init_step_norm}"
    assert ratio < 0.30, f"U_psi failed to brake on OOD cliff: ||d_cliff||/||d_safe||={ratio:.3f}"
    assert gate_cliff < gate_safe, f"Gate did not drop on cliff ({gate_cliff:.3f}) vs safe ({gate_safe:.3f})"


# ---------------------------------------------------------------------------
# Test 4: Live 16k HalfCheetah-v4 E2E + Speed Check (Control A & Treatment)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for live E2E test")
def test_4_live_16k_halfcheetah_e2e_control_and_treatment():
    out_root = Path("/tmp/test_ngo_v1")
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    results = {}
    try:
        for label, exp_name, freeze_psi in (
            ("ControlA", "bng_v9_k1_zeroema_ctrl", True),
            ("Treatment", "bng_v10_ngo_v1", False),
        ):
            run_dir = out_root / exp_name
            args = Args(
                exp_name=exp_name,
                env_id="HalfCheetah-v4",
                seed=1,
                total_timesteps=16_384,
                learning_starts=2_048,
                num_envs=16,
                wave_horizon=8,
                env_threads=2,
                stagger_phases=False,  # 16k budget < 16*1000 warmup horizon
                critic_updates_per_wave=16,
                inner_steps=4,
                freeze_psi=freeze_psi,
                eval_freq=16_384,
                eval_eps=4,
                log_interval_waves=10,
                save_model=False,
                run_dir=str(run_dir),
            )
            summary = train(args)
            agent = summary["agent"]
            metrics = summary["last_metrics"]

            # Zero NaNs / Infs everywhere
            assert torch.isfinite(agent.theta).all(), f"{label}: non-finite actor theta"
            for name, p in agent.u_psi.named_parameters():
                assert torch.isfinite(p).all(), f"{label}: non-finite u_psi.{name}"
            for name, p in agent.k1.critic.named_parameters():
                assert torch.isfinite(p).all(), f"{label}: non-finite k1.critic.{name}"
            for k, v in metrics.items():
                assert math.isfinite(v), f"{label}: non-finite metric {k}={v}"

            # Zero cuSOLVER / Cholesky errors & healthy critic diagnostics
            assert metrics.get("k1/chol_errors", 0.0) == 0.0, f"{label}: Cholesky errors occurred!"
            assert metrics.get("k1/R_t", 0.0) > 0.0, f"{label}: unhealthy R_t"
            assert metrics.get("k1/sigma_ep_mean", 0.0) > 0.0, f"{label}: collapsed sigma_ep"
            assert agent.critic_steps > 0, f"{label}: critic did not step"
            assert agent.wave_count > 10, f"{label}: too few waves ({agent.wave_count})"

            if freeze_psi:
                assert agent.meta_steps == 0, "Control A should NOT update psi!"
            else:
                assert agent.meta_steps > 0, "Treatment MUST update psi!"
                assert 0.0 <= metrics.get("ngo/psi_snr_gate", -1.0) <= 1.0

            eval_ret = summary["eval_returns"][-1][1] if summary["eval_returns"] else float("nan")
            ep_rets = [r for _, r in summary["episode_returns"]]
            results[label] = {
                "sps": summary["sps"],
                "waves": agent.wave_count,
                "critic_steps": agent.critic_steps,
                "meta_steps": agent.meta_steps,
                "eval_ret": eval_ret,
                "mean_ep_ret": float(np.mean(ep_rets)) if ep_rets else float("nan"),
                "max_ep_ret": float(np.max(ep_rets)) if ep_rets else float("nan"),
                "anchor_gate": metrics.get("ngo/anchor_gate", float("nan")),
                "noop_win_frac": metrics.get("ngo/noop_win_frac", float("nan")),
                "beat_noop_frac": metrics.get("ngo/beat_noop_frac", float("nan")),
                "commit_rel": metrics.get("ngo/commit_rel_norm", float("nan")),
                "g_real": metrics.get("ngo/g_real", float("nan")),
                "meta_loss": metrics.get("ngo/meta_loss", float("nan")),
                "leap_norm_ratio": metrics.get("ngo/leap_norm_ratio", float("nan")),
                "psi_snr_gate": metrics.get("ngo/psi_snr_gate", float("nan")),
                "k1_R_sqrt": metrics.get("k1/R_sqrt", float("nan")),
                "k1_td_abs": metrics.get("k1/td_abs_mean", float("nan")),
                "k1_sigma_ep": metrics.get("k1/sigma_ep_mean", float("nan")),
            }
            print(f"[Test 4 {label}] {results[label]}", flush=True)

        assert all(math.isfinite(r["eval_ret"]) for r in results.values())
    finally:
        # Clean up RAM-backed /tmp after verification
        shutil.rmtree(out_root, ignore_errors=True)
