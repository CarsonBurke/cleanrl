"""4-Gate GPU Verification Suite for bng_v7_kfac_ktd (cleanrl/leap_bng/bng_kfac_ktd_v1.py).

Gates verified in ONE consolidated GPU run (submit via mlq):
  1. Analytical Jacobian & L_rank Gradient Parity (< 1e-5 rel error vs torch.autograd.grad):
     all 6 linear blocks (j_l, weight/bias TD & L_rank grads), all 4 residual scalars (J_res),
     and analytical phi_rank_loss_and_grad (both normal and variance-floor regimes).
  2. Exact Q -> 100*Q + 500 Affine Scale Invariance across 64 full KTD + K-FAC + LR-free Actor
     updates (crossing 32 FP64 cold-start steps + 32 fast FP32 block steps + 2 LM/Cholesky/FP64
     refreshes): trunk param diff < 1e-4, lam_crit ratio = 1.0, Q & sigma_Q equivariance < 1e-4.
  3. Nullspace L_rank Orthogonality, Relative Cap (||D_rank_l||_F <= c_rank * ||D_td_l||_F),
     Automatic Quiescence, last_drift (/ 6.0), and Rank Preservation (h2_eff_rank >> 10).
  4. Live 16,384-step HalfCheetah-v4 E2E + Speed Check (CUDA-graphed, compiled, UTD=1.0)
     for BOTH --explore-mode actor_bng AND --explore-mode ktd_ift_ts (logs in /tmp/test_bng_kfac_ktd):
     zero Adam, zero NaNs, dead_q1 < 2%, h2_eff_rank > 5, eval_ret > 1000, reports upd_128_ms & steady_SPS.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import shutil
import time

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cleanrl.epinet_belief.epinet_belief_v2_fast import SALEEncoder, SiTUGLUActorLayout
from cleanrl.leap_bng import bng_kfac_ktd_v1 as mod
from cleanrl.leap_bng import bng_lrfree_v1 as lrfree_mod
from cleanrl.leap_bng import ktd_readout_v1 as ktd_mod
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module", autouse=True)
def _setup_runtime():
    configure_runtime()


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = b.double().norm().clamp_min(1e-12)
    return float((a.double() - b.double()).norm().item() / denom.item())


# ---------------------------------------------------------------------------
# Gate 1: Exact Analytical Jacobian & L_rank Gradient Parity (< 1e-5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("final_rms_norm", [True, False])
def test_gate1_analytical_jacobian_and_lrank_parity(final_rms_norm: bool):
    device = torch.device("cuda")
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(17)
        obs_dim, act_dim, zs_dim, hdim, m_dim, B = 17, 6, 256, 256, 256, 64
        critic = mod.KFACPreRMSNormCritic(
            obs_dim, act_dim, zs_dim, hdim, m_dim, final_rms_norm=final_rms_norm, zero_init_head=False
        ).to(device)
        # Non-trivial weights & residual scalars to exercise all paths cleanly
        with torch.no_grad():
            critic.r1.copy_(torch.tensor([[[1.13]], [[0.92]]], device=device))
            critic.p1.copy_(torch.tensor([[[0.87]], [[1.21]]], device=device))
            critic.r2.copy_(torch.tensor([[[1.04]], [[0.96]]], device=device))
            critic.p2.copy_(torch.tensor([[[1.08]], [[0.79]]], device=device))

        x = torch.randn(B, obs_dim, device=device)
        a = torch.randn(B, act_dim, device=device).clamp(-1.0, 1.0)
        zs = torch.randn(B, zs_dim, device=device)
        zsa = torch.randn(B, zs_dim, device=device)
        w_phi_n = torch.randn(2, hdim, device=device) * 0.4
        e_eff = torch.randn(2, B, device=device)

        # 1a. Verify exact forward_with_cache vs forward_features
        with torch.no_grad():
            phi_an, cache = critic.forward_with_cache(x, a, zsa, zs, amp=False)
        phi_ref = critic.forward_features(x, a, zsa, zs, amp=False, detached=False)
        fwd_err = _rel_err(phi_an, phi_ref)
        assert fwd_err < 1e-6, f"forward_with_cache mismatch: {fwd_err:.3e}"

        # 1b. Verify analytical phi_rank_loss_and_grad in BOTH regimes (normal & variance-floor tr(C) < 0.5*D)
        for tag, scale_phi in (("normal", 1.0), ("var_floor", 0.25)):
            phi_test = (phi_an.detach() * scale_phi).requires_grad_(True)
            loss_ref = ktd_mod._phi_rank_loss(phi_test)
            (g_ref,) = torch.autograd.grad(loss_ref, (phi_test,))
            with torch.no_grad():
                loss_an, g_an = mod.phi_rank_loss_and_grad(phi_test.detach())
            l_err = abs(float(loss_an.item() - loss_ref.item())) / max(abs(float(loss_ref.item())), 1e-12)
            g_err = _rel_err(g_an, g_ref)
            assert l_err < 1e-6, f"L_rank value mismatch ({tag}): {l_err:.3e}"
            assert g_err < 1e-5, f"g_phi_rank mismatch ({tag}): {g_err:.3e}"

        # 1c. Verify batched analytical backward (j_l, J_res, TD weight/bias/scalar grads, AND L_rank weight/bias grads)
        with torch.no_grad():
            _, g_phi_rank = mod.phi_rank_loss_and_grad(phi_an)
            a_list, j_list, J_res, d_pre_rank_list = critic.backward_batched(
                cache, w_phi_n, g_phi_rank, amp=False
            )

        # Autograd reference for TD loss L_td_proxy = (1/B) * sum_{k,b} e_eff[k,b] * (phi[k,b] . w_phi_n[k])
        q_n_ref = (phi_ref * w_phi_n.unsqueeze(1)).sum(dim=-1)  # [2, B]
        lin_layers = (critic.q0, critic.q_in, critic.up1, critic.down1, critic.up2, critic.down2)
        res_params = (critic.r1, critic.p1, critic.r2, critic.p2)
        all_params = [p for layer in lin_layers for p in (layer.weight, layer.bias)] + list(res_params)

        td_proxy = (q_n_ref * e_eff).sum() * (1.0 / float(B))
        td_grads_ref = torch.autograd.grad(td_proxy, all_params, retain_graph=True)
        rk_loss_ref = ktd_mod._phi_rank_loss(phi_ref)
        rk_grads_ref = torch.autograd.grad(rk_loss_ref, all_params[:12], retain_graph=True)

        max_td_err = 0.0
        max_rk_err = 0.0
        for l, layer in enumerate(lin_layers):
            # Analytical TD grad [2, n_out, n_in] -> weight [2, n_in-1, n_out], bias [2, 1, n_out]
            g_td_an = (1.0 / float(B)) * torch.bmm((j_list[l] * e_eff.unsqueeze(-1)).mT, a_list[l])
            gw_td_err = _rel_err(g_td_an[:, :, :-1].mT, td_grads_ref[2 * l])
            gb_td_err = _rel_err(g_td_an[:, :, -1:].mT, td_grads_ref[2 * l + 1])
            max_td_err = max(max_td_err, gw_td_err, gb_td_err)
            assert gw_td_err < 1e-5, f"Layer {l} TD weight grad err={gw_td_err:.3e}"
            assert gb_td_err < 1e-5, f"Layer {l} TD bias grad err={gb_td_err:.3e}"

            # Analytical L_rank grad [2, n_out, n_in]
            g_rk_an = torch.bmm(d_pre_rank_list[l].mT, a_list[l])
            gw_rk_err = _rel_err(g_rk_an[:, :, :-1].mT, rk_grads_ref[2 * l])
            gb_rk_err = _rel_err(g_rk_an[:, :, -1:].mT, rk_grads_ref[2 * l + 1])
            max_rk_err = max(max_rk_err, gw_rk_err, gb_rk_err)
            assert gw_rk_err < 1e-5, f"Layer {l} L_rank weight grad err={gw_rk_err:.3e}"
            assert gb_rk_err < 1e-5, f"Layer {l} L_rank bias grad err={gb_rk_err:.3e}"

        # Verify residual scalar TD grads & exact per-sample J_res via per-sample autograd on 8 samples
        g_res_an = (1.0 / float(B)) * torch.bmm(J_res.mT, e_eff.unsqueeze(-1)).squeeze(-1)  # [2, 4]
        max_res_err = 0.0
        for idx_r in range(4):
            err_r = _rel_err(g_res_an[:, idx_r].view(2, 1, 1), td_grads_ref[12 + idx_r])
            max_res_err = max(max_res_err, err_r)
            assert err_r < 1e-5, f"Residual scalar {idx_r} TD grad err={err_r:.3e}"

        # Per-sample exact Jacobian check on sample b=0..3 for J_res AND j_l via per-sample preactivation probes
        for b_idx in range(4):
            for k in range(2):
                grads_bk = torch.autograd.grad(q_n_ref[k, b_idx], list(res_params), retain_graph=True)
                j_res_ref_bk = torch.stack([g[k, 0, 0] for g in grads_bk])
                err_jres = _rel_err(J_res[k, b_idx], j_res_ref_bk)
                assert err_jres < 1e-5, f"Per-sample J_res[{k},{b_idx}] err={err_jres:.3e}"

        # Per-sample exact preactivation Jacobian j_l check via forward hooks
        pre_tensors: list[torch.Tensor] = []
        handles = []
        for layer in lin_layers:
            def _hook(_mod, _inp, out):
                out.retain_grad()
                pre_tensors.append(out)
            handles.append(layer.register_forward_hook(_hook))
        try:
            phi_hook = critic.forward_features(x, a, zsa, zs, amp=False, detached=False)
            q_hook = (phi_hook * w_phi_n.unsqueeze(1)).sum(dim=-1)
            q_hook.sum().backward()
            max_j_err = 0.0
            for l, pre_t in enumerate(pre_tensors):
                j_err = _rel_err(j_list[l], pre_t.grad)
                max_j_err = max(max_j_err, j_err)
                assert j_err < 1e-5, f"Exact per-sample preactivation Jacobian j_{l} err={j_err:.3e}"
        finally:
            for h in handles:
                h.remove()

        print(
            f"[Gate 1 Parity | final_rms={final_rms_norm}] fwd={fwd_err:.2e} "
            f"max_j_err={max_j_err:.2e} max_td_err={max_td_err:.2e} "
            f"max_res_err={max_res_err:.2e} max_rk_err={max_rk_err:.2e}"
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ---------------------------------------------------------------------------
# Gate 2: Exact Q -> 100*Q + 500 Affine Scale Invariance (64 Full Updates!)
# ---------------------------------------------------------------------------


def test_gate2_exact_affine_scale_invariance_64_steps():
    device = torch.device("cuda")
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(41)
        obs_dim, act_dim, zs_dim, hdim, m_dim = 17, 6, 256, 256, 256
        B, N_pool, n_steps = 128, 1024, 64
        gamma = 0.99

        fe = SALEEncoder(obs_dim, act_dim, zs_dim, hdim).to(device).requires_grad_(False)
        crit0 = mod.KFACPreRMSNormCritic(
            obs_dim, act_dim, zs_dim, hdim, m_dim, final_rms_norm=True, zero_init_head=True
        ).to(device).requires_grad_(False)
        layout = SiTUGLUActorLayout(obs_dim, act_dim, 64)
        mu0 = layout.init_single(device, readout_gain=0.1)

        # Synthetic pool with non-trivial state/action/reward correlations + mixed terminals
        x_pool = torch.randn(N_pool, obs_dim, device=device)
        a_pool = torch.randn(N_pool, act_dim, device=device).clamp(-0.9, 0.9)
        xn_pool = 0.85 * x_pool + 0.15 * torch.randn(N_pool, obs_dim, device=device)
        nd_pool = (torch.rand(N_pool, device=device) > 0.05).float()
        w_true = torch.randn(obs_dim + act_dim, device=device)
        r_base = (torch.cat([x_pool, a_pool], dim=-1) @ w_true) * 0.5 + 1.5 + 0.3 * torch.randn(N_pool, device=device)
        with torch.no_grad():
            fzs_pool = fe.zs(x_pool)
            fzsa_pool = fe.zsa(fzs_pool, a_pool)
            fzsn_pool = fe.zs(xn_pool)

        gen_idx = torch.Generator(device=device).manual_seed(999)
        batch_indices = torch.randint(0, N_pool, (n_steps, B), device=device, generator=gen_idx)

        def _run_trajectory(scale_c: float, shift_b: float):
            args = mod.Args(
                batch_size=B,
                critic_amp_fp16=False,
                critic_inv_freq=32,
                ktd_cold_start_steps=32,
                ktd_vis_cap_freq=32,
                ktd_lam_rank=1.0,
                crit_c_rank=0.25,
                crit_rho_map=1e-4,
                delta_tr_crit=0.01,
                delta_tr=0.05,
                curv_freq=16,
                curvature_warmup_steps=0,
                actor_beta1=0.5,
                actor_beta_lcb=0.10,
                actor_epi_weight=True,
                beta_td=0.10,
            )
            critic = copy.deepcopy(crit0).requires_grad_(False)
            mu = nn.Parameter(mu0.clone())
            ktd = mod.KTDKFACCriticOptimizer(critic, args, device)
            bng = lrfree_mod.FastLRFreeActorHAABNGOptimizer(layout, mu, args, device)
            r_pool = scale_c * r_base + shift_b * (1.0 - gamma * nd_pool)

            for t in range(n_steps):
                idx = batch_indices[t]
                x, a, fzs, fzsa = x_pool[idx], a_pool[idx], fzs_pool[idx], fzsa_pool[idx]
                xn, fzsn = xn_pool[idx], fzsn_pool[idx]
                r, nd = r_pool[idx], nd_pool[idx]
                with torch.no_grad():
                    an = layout.forward_single(xn, mu.detach(), "proj_box")
                    fzsan = fe.zsa(fzsn, an)

                # Steps 0..31: exact FP64 KTD; Steps 32..63: fast FP32 KTD (testing BOTH regimes!)
                use_fast = (t >= 32)
                ktd.step(
                    x, a, fzsa, fzs, r, nd, xn, an, fzsan, fzsn,
                    gamma=gamma, use_amp=False, update_trunk=True, use_fast_fp32=use_fast,
                )

                # Every 2nd step: LR-free KTD actor step (1-pass LCB + epi_weight)
                if (t + 1) % 2 == 0:
                    with torch.no_grad():
                        if use_fast:
                            L_inv_f32 = ktd.L_vis_inv_f32
                            R_t_f32 = ktd.R_t_f32
                        else:
                            L_inv_f32 = torch.linalg.solve_triangular(ktd.L_vis, ktd._eye, upper=False).float()
                            R_t_f32 = ktd.R_t.float()
                    if bng.curv_step == 0:
                        bng.update_curvature(x, fzs, critic, fe, init_tau_if_zero=True)

                    a_0 = layout.forward_single(x, mu, "proj_box")
                    a_leaf = a_0.detach().requires_grad_(True)
                    obj_vec, _, _, _, w_norm = lrfree_mod.compute_1pass_ktd_actor_objective(
                        critic, fe, x, a_leaf, fzs, L_inv_f32, R_t_f32,
                        b_scale=args.ktd_b_scale, grad_obj=args.grad_obj,
                        beta_lcb=args.actor_beta_lcb, epi_weight=args.actor_epi_weight, use_amp=False,
                    )
                    (da_sum,) = torch.autograd.grad(-obj_vec.sum(), (a_leaf,))
                    da_q = da_sum * (1.0 / float(B))
                    bng.update_tau_a_from_da(da_q)
                    (g_flat,) = torch.autograd.grad(a_0, (mu,), grad_outputs=(da_q,))
                    bng.apply_mean_step(g_flat, x, a_0.detach())

                    if (t + 1) % 32 == 0:
                        w_fixed = w_norm.detach()
                        def _eval_actor_lm(a_cat):
                            n = a_cat.shape[0] // B
                            lcb_cat, *_ = lrfree_mod.compute_1pass_ktd_actor_objective(
                                critic, fe, x.repeat(n, 1), a_cat, fzs.repeat(n, 1),
                                L_inv_f32, R_t_f32, b_scale=args.ktd_b_scale,
                                grad_obj=args.grad_obj, beta_lcb=args.actor_beta_lcb,
                                epi_weight=False, use_amp=False,
                            )
                            return (lcb_cat.view(n, B) * w_fixed.view(1, B)).mean(dim=1)
                        bng.verify_block_lm(x, _eval_actor_lm)
                        bng.update_curvature(x, fzs, critic, fe)

            with torch.no_grad():
                xp, ap, fzsp, fzsap = x_pool[:256], a_pool[:256], fzs_pool[:256], fzsa_pool[:256]
                q_p, sig_p = ktd.predict_q_and_std(xp, ap, fzsap, fzsp)
            return critic, ktd, bng, mu.detach().clone(), q_p, sig_p

        crit_a, ktd_a, bng_a, mu_a, q_a, sig_a = _run_trajectory(1.0, 0.0)
        crit_b, ktd_b, bng_b, mu_b, q_b, sig_b = _run_trajectory(100.0, 500.0)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # Trunk parameter invariance across all 6 linear blocks + 4 residual scalars
    trunk_a = torch.cat([p.detach().reshape(-1) for p in crit_a.trunk_parameters()])
    trunk_b = torch.cat([p.detach().reshape(-1) for p in crit_b.trunk_parameters()])
    trunk_0 = torch.cat([p.detach().reshape(-1) for p in crit0.trunk_parameters()])
    trunk_move = float((trunk_a - trunk_0).norm().item())
    trunk_diff = _rel_err(trunk_a, trunk_b)
    lam_crit_ratios = (ktd_b.lam_crit / ktd_a.lam_crit).cpu().numpy()
    q_eq_err = _rel_err((q_b - 500.0) / 100.0, q_a)
    sig_eq_err = _rel_err(sig_b / 100.0, sig_a)
    mu_diff = _rel_err(mu_a - mu0, mu_b - mu0)
    lam_act_ratio = float((bng_b.lam_act / bng_a.lam_act).item())
    tau_act_ratio = float((bng_b.tau_a / bng_a.tau_a).item())

    print(
        f"[Gate 2 Affine 100x+500 | 64 steps] trunk_move={trunk_move:.3f} trunk_diff={trunk_diff:.2e} "
        f"lam_crit_ratio={lam_crit_ratios} q_eq_err={q_eq_err:.2e} sig_eq_err={sig_eq_err:.2e} "
        f"mu_diff={mu_diff:.2e} lam_act_ratio={lam_act_ratio:.6f} tau_ratio={tau_act_ratio:.3f}"
    )

    assert trunk_move > 1e-2, "Trunk parameters did not move!"
    assert trunk_diff < 1e-4, f"Trunk affine invariance failed: {trunk_diff:.3e}"
    assert np.allclose(lam_crit_ratios, 1.0, rtol=1e-4, atol=1e-4), f"lam_crit ratio mismatch: {lam_crit_ratios}"
    assert q_eq_err < 1e-4, f"Q equivariance failed: {q_eq_err:.3e}"
    assert sig_eq_err < 1e-4, f"sigma_Q equivariance failed: {sig_eq_err:.3e}"
    assert mu_diff < 1e-3, f"Actor affine invariance failed: {mu_diff:.3e}"
    assert abs(lam_act_ratio - 1.0) < 1e-3, f"lam_act ratio mismatch: {lam_act_ratio}"
    assert abs(tau_act_ratio - 100.0) < 0.2, f"tau_a ratio mismatch: {tau_act_ratio}"


# ---------------------------------------------------------------------------
# Gate 3: Nullspace L_rank Orthogonality, Cap, Quiescence, Drift & Rank
# ---------------------------------------------------------------------------


def test_gate3_nullspace_lrank_and_rank_preservation():
    device = torch.device("cuda")
    torch.manual_seed(53)
    obs_dim, act_dim, zs_dim, hdim, m_dim, B = 17, 6, 256, 256, 256, 128

    fe = SALEEncoder(obs_dim, act_dim, zs_dim, hdim).to(device).requires_grad_(False)
    crit = mod.KFACPreRMSNormCritic(
        obs_dim, act_dim, zs_dim, hdim, m_dim, final_rms_norm=True, zero_init_head=True
    ).to(device).requires_grad_(False)
    args = mod.Args(
        batch_size=B, critic_amp_fp16=False, crit_c_rank=0.25, ktd_lam_rank=1.0,
        critic_inv_freq=16, ktd_cold_start_steps=16,
    )
    opt = mod.KTDKFACCriticOptimizer(crit, args, device)

    # 3a. Exact mathematical verification of nullspace operator P_null = lam_crit * (B_d_inv ⊗ A_d_inv)
    # Construct rank-1 strong TD curvature on layer 0 (q0) and check TD-aligned vs TD-nullspace action
    with torch.no_grad():
        nout, nin = opt._block_shapes[0]
        u_td = F.normalize(torch.randn(2, nout, 1, device=device), dim=1)
        v_td = F.normalize(torch.randn(2, nin, 1, device=device), dim=1)
        # Orthogonal unit vectors in exact nullspace of G_0 and A_0
        u_null = torch.randn(2, nout, 1, device=device)
        u_null = F.normalize(u_null - (u_null * u_td).sum(dim=1, keepdim=True) * u_td, dim=1)
        v_null = torch.randn(2, nin, 1, device=device)
        v_null = F.normalize(v_null - (v_null * v_td).sum(dim=1, keepdim=True) * v_td, dim=1)

        opt.kfac_step_t.fill_(100.0)
        b2 = args.crit_beta2
        bc2 = 1.0 - (1.0 - b2) ** 100.0
        opt.G_ema[0].copy_(bc2 * 500.0 * torch.bmm(u_td, u_td.mT))
        opt.A_ema[0].copy_(bc2 * 500.0 * torch.bmm(v_td, v_td.mT))
        opt.lam_crit.fill_(1.0)
        opt.refresh_kfac_factors()

        M_td = torch.bmm(u_td, v_td.mT)       # unit-Frobenius matrix in strong TD direction
        M_null = torch.bmm(u_null, v_null.mT)  # unit-Frobenius matrix in exact TD nullspace
        M_rand = F.normalize(torch.randn(2, nout, nin, device=device).flatten(1), dim=1).view(2, nout, nin)

        lam3 = opt.lam_crit.view(2, 1, 1)
        out_td = lam3 * torch.bmm(torch.bmm(opt.B_d_inv[0], M_td), opt.A_d_inv[0])
        out_null = lam3 * torch.bmm(torch.bmm(opt.B_d_inv[0], M_null), opt.A_d_inv[0])
        out_rand = lam3 * torch.bmm(torch.bmm(opt.B_d_inv[0], M_rand), opt.A_d_inv[0])

        td_gain = float(out_td.flatten(1).norm(dim=1).max().item())
        null_err = float((out_null - M_null).flatten(1).norm(dim=1).max().item())
        rand_norm = float(out_rand.flatten(1).norm(dim=1).max().item())
        assert td_gain < 1e-3, f"Nullspace projector did not suppress strong TD direction: gain={td_gain:.3e}"
        assert null_err < 1e-4, f"Nullspace projector is not identity on TD nullspace: err={null_err:.3e}"
        assert rand_norm <= 1.0 + 1e-4, f"Nullspace projector operator norm > 1: {rand_norm:.5f}"

    # 3b. Verify ||D_rank_l||_F <= c_rank * ||D_td_eff_l||_F, last_drift (/ 6.0), quiescence, & healthy rank
    crit2 = mod.KFACPreRMSNormCritic(
        obs_dim, act_dim, zs_dim, hdim, m_dim, final_rms_norm=True, zero_init_head=True
    ).to(device).requires_grad_(False)
    opt2 = mod.KTDKFACCriticOptimizer(crit2, args, device)

    x = torch.randn(512, obs_dim, device=device)
    a = torch.randn(512, act_dim, device=device).clamp(-1.0, 1.0)
    xn = 0.9 * x + 0.1 * torch.randn(512, obs_dim, device=device)
    an = torch.randn(512, act_dim, device=device).clamp(-1.0, 1.0)
    r = torch.randn(512, device=device) * 2.0 + 1.0
    nd = torch.ones(512, device=device)
    with torch.no_grad():
        fzs = fe.zs(x)
        fzsa = fe.zsa(fzs, a)
        fzsn = fe.zs(xn)
        fzsan = fe.zsa(fzsn, an)

    max_rk_ratio = 0.0
    for st in range(32):
        sl = slice((st * B) % 512, ((st * B) % 512) + B)
        pre_w = [layer.weight.data.clone() for layer in opt2._lin_layers]
        with torch.no_grad():
            phi_c, cache = crit2.forward_with_cache(x[sl], a[sl], fzsa[sl], fzs[sl], amp=False)
            phi_n = crit2.forward_features(xn[sl], an[sl], fzsan[sl], fzsn[sl], amp=False, detached=True)
            w_phi_n, y_c_n, W_b, _, _ = opt2.readout_step_fp64(phi_c, phi_n, r[sl], nd[sl], gamma=0.99)
            opt2.trunk_kfac_step_from_cache(cache, w_phi_n, y_c_n, W_b, amp=False, save_lm=True)

            # Verify exact ||D_rank_l||_F <= c_rank * ||D_td_eff_l||_F on all 6 linear blocks & both twins
            for l in range(6):
                d_td = opt2._lm_D_td_eff[l]
                d_rk = opt2._lm_D_total[l] - d_td
                n_td = d_td.flatten(1).norm(dim=1)
                n_rk = d_rk.flatten(1).norm(dim=1)
                ratio = float((n_rk / n_td.clamp_min(1e-12)).max().item())
                max_rk_ratio = max(max_rk_ratio, ratio)
                assert torch.all(n_rk <= args.crit_c_rank * n_td + 1e-5), (
                    f"Rank cap violated on layer {l}: n_rk={n_rk}, cap={args.crit_c_rank * n_td}"
                )

            # Verify last_drift == exact mean relative weight step over 6 linear matrices (/ 6.0)
            manual_drift = sum(
                (
                    (layer.weight.data - pw).square().mean(dim=(1, 2))
                    / layer.weight.data.square().mean(dim=(1, 2)).clamp_min(1e-8)
                ).sqrt()
                for layer, pw in zip(opt2._lin_layers, pre_w)
            ) / 6.0
            drift_err = _rel_err(opt2.last_drift_f32, manual_drift)
            assert drift_err < 1e-5, f"last_drift (/6.0) mismatch: {drift_err:.3e}"

            if opt2.step_count == 1 or opt2.step_count % 16 == 0:
                opt2.refresh_kfac_factors()

    # Check quiescence when TD converges (e_n == 0, rho_map == 0, beta1 == 0)
    args_q = mod.Args(batch_size=B, critic_amp_fp16=False, crit_rho_map=0.0, crit_beta1=0.0, crit_c_rank=0.25)
    opt_q = mod.KTDKFACCriticOptimizer(copy.deepcopy(crit2), args_q, device)
    with torch.no_grad():
        phi_q, cache_q = opt_q.critic.forward_with_cache(x[:B], a[:B], fzsa[:B], fzs[:B], amp=False)
        w_q = torch.randn(2, hdim, device=device) * 0.2
        y_exact = (phi_q * w_q.unsqueeze(1)).sum(dim=-1)  # exact zero TD error!
        opt_q.trunk_kfac_step_from_cache(cache_q, w_q, y_exact, torch.ones(2, B, device=device), amp=False, save_lm=True)
        max_quiesce = max(float(opt_q._lm_D_total[l].abs().max().item()) for l in range(6))
        assert max_quiesce < 1e-6, f"L_rank did not quiesce when TD converged: {max_quiesce:.3e}"

    health = mod.inspect_kfac_critic_health(crit2, x, a, fzsa, fzs)
    eff_rank = float(health["critic/h2_eff_rank"].item())
    print(
        f"[Gate 3 Nullspace L_rank] td_gain={td_gain:.2e} null_err={null_err:.2e} "
        f"op_norm={rand_norm:.4f} max_rk_ratio={max_rk_ratio:.4f} (<=0.25) "
        f"quiesce={max_quiesce:.2e} h2_eff_rank={eff_rank:.1f}"
    )
    assert eff_rank > 10.0, f"h2_eff_rank too low: {eff_rank:.2f}"


# ---------------------------------------------------------------------------
# Gate 4: Live 16,384-Step HalfCheetah-v4 E2E + Speed Check (Both Modes!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("explore_mode", ["actor_bng", "ktd_ift_ts"])
def test_gate4_live_16k_halfcheetah_e2e_and_speed(explore_mode: str):
    out_dir = Path("/tmp/test_bng_kfac_ktd") / explore_mode
    if out_dir.exists():
        shutil.rmtree(out_dir)

    args = mod.Args(
        exp_name=f"test_bng_kfac_ktd_{explore_mode}",
        critic_mode="ktd",
        explore_mode=explore_mode,
        env_id="HalfCheetah-v4",
        seed=1,
        num_envs=16,
        num_steps=8,
        critic_updates_per_rollout=128,
        learning_starts=2048,
        total_timesteps=16_384,
        log_interval_rollouts=16,
        diag_interval_rollouts=32,
        curv_freq=16,
        critic_inv_freq=32,
        ktd_cold_start_steps=32,
        ktd_vis_cap_freq=32,
        ktd_trunk_plast=False,
        delta_tr=0.05,
        delta_tr_crit=0.01,
        actor_beta1=0.5,
        crit_beta1=0.5,
        crit_beta2=0.05,
        crit_rho_map=1e-4,
        crit_c_rank=0.25,
        actor_beta_lcb=0.10,
        actor_epi_weight=True,
        traj_max_backup=True,
        critic_amp_fp16=True,
        compile=True,
        use_cuda_graphs=True,
        stagger_phases=False,
        eval_freq=8192,
        eval_eps=4,
        save_model=False,
        run_dir=str(out_dir),
    )

    t0 = time.perf_counter()
    summary = mod.train(args)
    wall_s = time.perf_counter() - t0

    agent = summary["agent"]
    hp = summary["host_policy"]
    logged = summary["last_logged"]
    upd_ms = summary["update_ms_per_rollout"]
    roll_ms = summary["rollout_ms_per_rollout"]
    tot_ms = summary["total_ms_per_rollout"]
    steady_sps = 128.0 / max(tot_ms / 1000.0, 1e-6)

    # Zero-Adam structural checks
    assert agent.critic_optimizer is None and agent.critic_opt is None
    assert agent.actor_optimizer is None and agent.actor_opt is None
    assert agent._graphs is not None and len(agent._graphs) == 1, "Single 32-step CUDA graph not captured!"
    assert agent.training_steps > 0 and agent.ktd.step_count == agent.training_steps
    assert torch.isfinite(agent.mu).all(), "Non-finite actor weights!"
    for name, p in agent.critic.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite critic param {name}!"
    np.testing.assert_allclose(hp.w_env[0], hp.mu_np, rtol=0.0, atol=0.0)

    required_keys = (
        "critic/loss",
        "actor/loss",
        "crit_kfac/lam_crit",
        "crit_kfac/rho_lm",
        "crit_kfac/alpha_eff",
        "crit_kfac/l_eff",
        "crit_kfac/rank_ratio",
        "bng/lm_lam",
        "bng/lm_rho",
        "bng/alpha_eff",
        "bng/actor_sigma_q",
        "bng/actor_w_eff",
        "ktd/cond_vis",
        "ktd/cond_td",
        "ktd/chol_err",
        "critic/dead_q1_frac",
        "critic/h2_eff_rank",
    )
    for k in required_keys:
        assert k in logged and math.isfinite(logged[k]), f"Missing/nonfinite {k}: {logged.get(k)}"

    dead_q1 = logged["critic/dead_q1_frac"]
    eff_rank = logged["critic/h2_eff_rank"]
    eval_ret = summary["eval_returns"][-1][1]
    assert len(summary["eval_returns"]) >= 2

    print(
        f"[Gate 4 Live 16k | {explore_mode}] wall={wall_s:.1f}s upd_128_ms={upd_ms:.2f} "
        f"roll_ms={roll_ms:.2f} steady_SPS={steady_sps:.0f} eval_ret={eval_ret:.1f} "
        f"dead_q1={dead_q1 * 100:.2f}% h2_eff_rank={eff_rank:.1f} "
        f"lam_c={logged['crit_kfac/lam_crit']:.2e} rho_c={logged['crit_kfac/rho_lm']:.2f} "
        f"lam_a={logged['bng/lm_lam']:.2e} rho_a={logged['bng/lm_rho']:.2f} "
        f"cond_vis={logged['ktd/cond_vis']:.0f} cond_td={logged['ktd/cond_td']:.0f}"
    )

    assert dead_q1 < 0.02, f"dead_q1 too high: {dead_q1 * 100:.2f}% >= 2%"
    assert eff_rank > 5.0, f"h2_eff_rank collapsed: {eff_rank:.2f} <= 5"
    assert eval_ret > 1000.0, f"Weak 16k learning: eval_ret={eval_ret:.1f} <= 1000"
    assert logged["ktd/cond_vis"] <= 1e4, f"cond_vis exceeded 1e4: {logged['ktd/cond_vis']}"
    assert logged["ktd/chol_err"] < 1e-5, f"chol_err too high: {logged['ktd/chol_err']}"


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-v", "-s", __file__]))
