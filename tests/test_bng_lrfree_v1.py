"""Fast 1-pass GPU parity, invariance, cuSOLVER-safety & live streaming verification for bng_lrfree_v1.py.

Verifies in ONE consolidated GPU run:
  1. Exact Q -> 100*Q + 500 affine invariance of FastLRFreeActorHAABNGOptimizer (both actor_beta1=0.5 & 0.0).
  2. Zero cuSOLVER crashes on degenerate inputs (zero-init KTD head, rank-1 collapsed inputs, ill-conditioned).
  3. Exact 1-pass KTD LCB braking + per-state epistemic weighting gradient parity (autograd vs central FD < 1e-4)
     plus exact variance parity vs KTDReadoutCriticOptimizer and Q -> 100*Q equivariance.
  4. Live 16,384-step streaming HalfCheetah-v4 CUDA-graph verification (UTD=1.0, num_steps=8, 128 upd/rollout)
     for BOTH:
       - `--critic-mode polyak --explore-mode actor_bng` (bng_v4_lrfree_actor)
       - `--critic-mode ktd --explore-mode ktd_ift_ts`   (bng_v5_lrfree_ktd_ts)
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import time

import numpy as np
import pytest
import torch
import torch.nn as nn

from cleanrl.epinet_belief.epinet_belief_v2_fast import SALEEncoder, SiTUGLUActorLayout
from cleanrl.leap_bng import bng_lrfree_v1 as mod
from cleanrl.leap_bng import ktd_readout_v1 as ktd_mod
from cleanrl.leap_bng import pre_rmsnorm_res_v1 as rms_mod
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module", autouse=True)
def _setup_runtime():
    configure_runtime()


class _AffineScaledCritic(nn.Module):
    def __init__(self, base: nn.Module, scale: float, bias: float):
        super().__init__()
        self.base = base
        self.scale = float(scale)
        self.bias = float(bias)

    def forward_detached_weights(self, x, a, zsa, zs):
        return self.scale * self.base.forward_detached_weights(x, a, zsa, zs) + self.bias


# ---------------------------------------------------------------------------
# 1. Exact Q -> 100*Q + 500 Affine Invariance (with actor_beta1=0.5 & 0.0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("actor_beta1", [0.5, 0.0])
def test_exact_lm_affine_invariance(actor_beta1: float):
    device = torch.device("cuda")
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(7)
        obs_dim, act_dim = 17, 6
        layout = SiTUGLUActorLayout(obs_dim, act_dim, 64)
        mu0 = layout.init_single(device, readout_gain=0.1)
        fe = SALEEncoder(obs_dim, act_dim, 256, 256).to(device).requires_grad_(False)
        crit = rms_mod.PreRMSNormResSiTUGLUCritic(obs_dim, act_dim, 256, 256, 256).to(device).requires_grad_(False)
        x_pool = torch.randn(512, obs_dim, device=device)
        with torch.no_grad():
            fzs_pool = fe.zs(x_pool)

        base_c = _AffineScaledCritic(crit, scale=1.0, bias=0.0)
        scaled_c = _AffineScaledCritic(crit, scale=100.0, bias=500.0)

        def _run(c_mod):
            args = mod.Args(
                actor_beta1=actor_beta1,
                delta_tr=0.01,
                delta_a=0.10,
                curv_freq=4,
                curvature_warmup_steps=0,
            )
            mu = nn.Parameter(mu0.clone())
            opt = mod.FastLRFreeActorHAABNGOptimizer(layout, mu, args, device)
            g = torch.Generator(device=device).manual_seed(123)
            for t in range(16):
                idx = torch.randint(0, 512, (128,), device=device, generator=g)
                xb, fzb = x_pool[idx], fzs_pool[idx]
                a0 = layout.forward_single(xb, mu, "proj_box")
                al = a0.detach().requires_grad_(True)
                zsa = fe.zsa(fzb, al)
                qt = c_mod.forward_detached_weights(xb, al, zsa, fzb)
                q_obj = qt.min(dim=1).values
                (da_q,) = torch.autograd.grad(-q_obj.mean(), (al,))
                opt.update_tau_a_from_da(da_q)
                (g_flat,) = torch.autograd.grad(a0, (mu,), grad_outputs=(da_q,))
                if t % 4 == 0:
                    opt.update_curvature(xb, fzb, c_mod, fe)
                opt.apply_mean_step(g_flat, xb, a0.detach())
                if (t + 1) % 4 == 0:
                    def _eval_batch(a_cat):
                        n = a_cat.shape[0] // xb.shape[0]
                        xc = xb.repeat(n, 1)
                        fc = fzb.repeat(n, 1)
                        zc = fe.zsa(fc, a_cat)
                        q = c_mod.forward_detached_weights(xc, a_cat, zc, fc).min(dim=1).values
                        return q.view(n, xb.shape[0]).mean(dim=1)
                    opt.verify_block_lm(xb, _eval_batch)
            return mu.detach().clone(), opt

        mu_a, opt_a = _run(base_c)
        mu_b, opt_b = _run(scaled_c)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    da, db = mu_a - mu0, mu_b - mu0
    rel_diff = float((da - db).norm().item() / da.norm().clamp_min(1e-8).item())
    tau_ratio = float(opt_b.tau_a.item() / opt_a.tau_a.item())
    lam_ratio = float(opt_b.lam_act.item() / opt_a.lam_act.item())
    rho_diff = abs(float(opt_a.metrics[2].item() - opt_b.metrics[2].item()))
    align_diff = abs(float(opt_a.metrics[0].item() - opt_b.metrics[0].item()))
    print(
        f"[Affine Invariance b1={actor_beta1:.1f}] rel_diff={rel_diff:.2e} "
        f"tau_ratio={tau_ratio:.6f} lam_ratio={lam_ratio:.6f} rho_diff={rho_diff:.2e} align_diff={align_diff:.2e}"
    )
    assert da.norm().item() > 1e-4, "Zero step taken!"
    assert rel_diff < 1e-3, f"Affine invariance failed: {rel_diff:.4e}"
    assert abs(tau_ratio - 100.0) < 1e-2
    assert abs(lam_ratio - 1.0) < 1e-3
    assert rho_diff < 1e-3
    assert align_diff < 1e-3


# ---------------------------------------------------------------------------
# 2. Zero cuSOLVER Crashes on Degenerate / Zero-Init KTD / Rank-1 Matrices
# ---------------------------------------------------------------------------


def test_zero_cusolver_crashes_degenerate_inputs():
    device = torch.device("cuda")
    torch.manual_seed(13)
    obs_dim, act_dim = 17, 6
    layout = SiTUGLUActorLayout(obs_dim, act_dim, 64)
    mu = nn.Parameter(layout.init_single(device, readout_gain=0.01))
    fe = SALEEncoder(obs_dim, act_dim, 256, 256).to(device).requires_grad_(False)
    # Zero-initialized KTD readout -> identically zero Q, grad_a, H_aa, B_hats!
    ktd_crit = ktd_mod.KTDPreRMSNormCritic(obs_dim, act_dim, 256, 256, 256, zero_init_head=True).to(device).requires_grad_(False)
    args = mod.Args(critic_mode="ktd", curv_batch_size=32, curvature_warmup_steps=0)
    opt = mod.FastLRFreeActorHAABNGOptimizer(layout, mu, args, device)

    x_rand = torch.randn(128, obs_dim, device=device)
    with torch.no_grad():
        fzs_rand = fe.zs(x_rand)

    # Case A: identically zero KTD head
    opt.update_curvature(x_rand, fzs_rand, ktd_crit, fe, init_tau_if_zero=True)
    assert float(opt.tau_a.item()) == 0.0, "Zero-init head should leave tau_a=0 until first real gradient!"
    assert torch.isfinite(opt._eB_pad).all() and torch.isfinite(opt._UB_pad).all()

    # Case B: rank-1 identical rows across entire batch (maximal eigenvalue degeneracy)
    x_rank1 = x_rand[:1].expand(128, obs_dim).contiguous()
    fzs_rank1 = fzs_rand[:1].expand(128, 256).contiguous()
    with torch.no_grad():
        ktd_crit.q3.weight.normal_(0.0, 0.2)
    opt.update_curvature(x_rank1, fzs_rank1, ktd_crit, fe, init_tau_if_zero=True)
    assert float(opt.tau_a.item()) > 1e-3, "tau_a failed to initialize on first non-zero gradient!"
    for l in range(5):
        assert torch.isfinite(opt.B_d_inv[l]).all() and torch.isfinite(opt.A_d_inv[l]).all()
        assert torch.isfinite(opt.L_B_invT[l]).all() and torch.isfinite(opt.L_A_inv[l]).all()

    # Case C: extreme ill-conditioning direct _safe_batched_eigh stress
    bad = torch.zeros(10, 86, 86, device=device)
    bad[:, 0, 0] = 1e6
    bad[:, 1, 1] = 1e-6
    ev, U = mod._safe_batched_eigh(bad)
    assert torch.isfinite(ev).all() and torch.isfinite(U).all()

    # Case D: Dual-Lagrange-multiplier guard: binding trust region (quad_m > 2*delta_tr) MUST increase lam_act even if rho > 0.75
    opt.lam_act.fill_(0.05)
    opt._lm_active.fill_(True)
    opt._lm_alpha1.fill_(0.10)
    opt._lm_d1_norm.fill_(1.0)
    opt._lm_d2_norm.fill_(0.1)
    opt._lm_quad_m.fill_(1.0)  # >> 2 * delta_tr (0.02)
    opt.tau_a.fill_(1.0)
    opt._lm_mu_pre.copy_(opt.mu.detach())
    opt._lm_d_flat.zero_()
    # Perfect linear gain delta_q = 0.10 -> rho_1 ~ 1.0 > 0.75, yet TR is binding!
    opt.verify_block_lm(x_rand[:32], lambda a_cat: torch.tensor([1.0, 1.10], device=device) if a_cat.shape[0] == 64 else torch.tensor([1.05], device=device))
    assert float(opt.lam_act.item()) > 0.05, f"Dual-LM guard failed: lam dropped to {opt.lam_act.item()} when TR binding!"
    print("[cuSOLVER + Dual-LM Guard] zero-head + rank-1 + 1e12-cond + TR-binding guard PASSED")


# ---------------------------------------------------------------------------
# 3. Exact 1-Pass Differentiable LCB + Epistemic Weighting Gradient Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("grad_obj", ["q_min", "q_bar"])
def test_1pass_ktd_lcb_gradient_parity_and_scale_equivariance(grad_obj: str):
    device = torch.device("cuda")
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(29)
        obs_dim, act_dim = 17, 6
        B = 32
        fe = SALEEncoder(obs_dim, act_dim, 256, 256).to(device).requires_grad_(False)
        crit = ktd_mod.KTDPreRMSNormCritic(obs_dim, act_dim, 256, 256, 256, zero_init_head=False).to(device).requires_grad_(False)
        ktd_args = ktd_mod.Args()
        ktd = ktd_mod.KTDReadoutCriticOptimizer(crit, ktd_args, device)

        # Populate non-trivial M_vis, L_vis, and R_t via 3 real KTD readout steps
        x = torch.randn(B, obs_dim, device=device)
        a = torch.randn(B, act_dim, device=device).clamp(-0.8, 0.8)
        xn = torch.randn(B, obs_dim, device=device)
        an = torch.randn(B, act_dim, device=device).clamp(-0.8, 0.8)
        with torch.no_grad():
            fzs = fe.zs(x)
            fzsa = fe.zsa(fzs, a)
            fzsn = fe.zs(xn)
            fzsan = fe.zsa(fzsn, an)
            phi_c = crit.forward_features(x, a, fzsa, fzs, amp=False, detached=True)
            phi_n = crit.forward_features(xn, an, fzsan, fzsn, amp=False, detached=True)
            for _ in range(3):
                ktd.readout_step_from_features(phi_c, phi_n, torch.randn(B, device=device) * 5.0 + 3.0, torch.ones(B, device=device))
            L_vis_inv = torch.linalg.solve_triangular(ktd.L_vis, ktd._eye, upper=False).float()
            R_t = ktd.R_t.float()

        # 3a. Verify exact 1-pass sigma_Q matches KTDReadoutCriticOptimizer.predict_variance_from_features
        a_leaf = a.clone().requires_grad_(True)
        obj_vec, _, sigma_q, w_raw_mean, w_norm = mod.compute_1pass_ktd_actor_objective(
            crit, fe, x, a_leaf, fzs, L_vis_inv, R_t,
            b_scale=ktd.b_scale, grad_obj=grad_obj, beta_lcb=0.25, epi_weight=True, use_amp=False,
        )
        with torch.no_grad():
            ref_var = ktd.predict_variance_from_features(phi_c)
            ref_sig = ref_var.clamp_min(1e-12).sqrt().mean(dim=1)
        sig_rel_err = float((sigma_q.detach() - ref_sig).abs().max().item() / ref_sig.abs().max().clamp_min(1e-8).item())
        assert sig_rel_err < 1e-4, f"1-pass sigma_Q mismatch vs KTD reference: {sig_rel_err:.4e}"

        # 3b. Exact FP64 autograd vs central finite differences on d(obj_vec.sum())/da (freezing detached w_norm)
        fe64 = SALEEncoder(obs_dim, act_dim, 256, 256).to(device=device, dtype=torch.float64).requires_grad_(False)
        fe64.load_state_dict({k: v.double() for k, v in fe.state_dict().items()})
        crit64 = ktd_mod.KTDPreRMSNormCritic(obs_dim, act_dim, 256, 256, 256, zero_init_head=False).to(
            device=device, dtype=torch.float64
        ).requires_grad_(False)
        crit64.load_state_dict({k: v.double() for k, v in crit.state_dict().items()})
        x64, a64, fzs64 = x.double(), a.double(), fzs.double()
        L_vis_inv64 = torch.linalg.solve_triangular(ktd.L_vis, ktd._eye, upper=False)
        R_t64 = ktd.R_t.clone()

        a_leaf64 = a64.clone().requires_grad_(True)
        obj64, _, _, _, w_norm64 = mod.compute_1pass_ktd_actor_objective(
            crit64, fe64, x64, a_leaf64, fzs64, L_vis_inv64, R_t64,
            b_scale=ktd.b_scale, grad_obj=grad_obj, beta_lcb=0.25, epi_weight=True, use_amp=False,
        )
        (g_auto64,) = torch.autograd.grad(obj64.sum(), (a_leaf64,))
        w_fixed64 = w_norm64.detach()
        eps = 1e-6
        g_fd64 = torch.zeros_like(g_auto64)
        with torch.no_grad():
            for j in range(act_dim):
                ap = a64.clone(); ap[:, j] += eps
                am = a64.clone(); am[:, j] -= eps
                op, *_ = mod.compute_1pass_ktd_actor_objective(
                    crit64, fe64, x64, ap, fzs64, L_vis_inv64, R_t64,
                    b_scale=ktd.b_scale, grad_obj=grad_obj, beta_lcb=0.25, epi_weight=False, use_amp=False,
                )
                om, *_ = mod.compute_1pass_ktd_actor_objective(
                    crit64, fe64, x64, am, fzs64, L_vis_inv64, R_t64,
                    b_scale=ktd.b_scale, grad_obj=grad_obj, beta_lcb=0.25, epi_weight=False, use_amp=False,
                )
                g_fd64[:, j] = ((w_fixed64 * op) - (w_fixed64 * om)) / (2.0 * eps)

        rel_grad_err = float((g_auto64 - g_fd64).norm().item() / g_fd64.norm().clamp_min(1e-12).item())
        assert rel_grad_err < 1e-4, f"1-pass LCB grad parity failed ({grad_obj}): rel_err={rel_grad_err:.4e}"

        # Also check FP32 autograd matches FP64 autograd tightly
        (g_auto,) = torch.autograd.grad(obj_vec.sum(), (a_leaf,))
        w_fixed = w_norm.detach()
        fp32_vs_64 = float((g_auto.double() - g_auto64).norm().item() / g_auto64.norm().clamp_min(1e-12).item())
        assert fp32_vs_64 < 1e-4, f"FP32 vs FP64 1-pass LCB grad mismatch: {fp32_vs_64:.4e}"

        # 3c. Exact Q -> 100*Q scale equivariance (q3 *= 100, R_t *= 10000)
        with torch.no_grad():
            crit.q3.weight.mul_(100.0)
            crit.q3.bias.mul_(100.0)
        a_leaf2 = a.clone().requires_grad_(True)
        obj2, _, sig2, _, w_norm2 = mod.compute_1pass_ktd_actor_objective(
            crit, fe, x, a_leaf2, fzs, L_vis_inv, R_t * 10000.0,
            b_scale=ktd.b_scale, grad_obj=grad_obj, beta_lcb=0.25, epi_weight=True, use_amp=False,
        )
        (g_auto2,) = torch.autograd.grad(obj2.sum(), (a_leaf2,))
        w_diff = float((w_norm2.detach() - w_fixed).abs().max().item())
        g_scale_err = float((g_auto2 - 100.0 * g_auto).norm().item() / (100.0 * g_auto).norm().clamp_min(1e-8).item())
        print(
            f"[1-Pass KTD LCB Parity | {grad_obj}] sig_rel_err={sig_rel_err:.2e} "
            f"grad_fd_rel_err={rel_grad_err:.2e} w_eff={float(w_raw_mean.item()):.3f} "
            f"scale100_w_diff={w_diff:.2e} scale100_g_err={g_scale_err:.2e}"
        )
        assert w_diff < 1e-5, f"Epistemic weight not scale-invariant: {w_diff:.4e}"
        assert g_scale_err < 1e-5, f"1-pass LCB grad not c-equivariant: {g_scale_err:.4e}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ---------------------------------------------------------------------------
# 4. Live 16,384-Step Streaming HalfCheetah-v4 CUDA-Graph Check (polyak & ktd)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "critic_mode,explore_mode",
    [
        ("polyak", "actor_bng"),
        ("ktd", "ktd_ift_ts"),
    ],
)
def test_live_streaming_halfcheetah_cuda_graph(tmp_path: Path, critic_mode: str, explore_mode: str):
    args = mod.Args(
        exp_name=f"test_bng_lrfree_{critic_mode}",
        critic_mode=critic_mode,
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
        beta_2=0.15,
        curvature_warmup_steps=16,
        actor_beta1=0.5,
        delta_tr=0.01,
        delta_a=0.10,
        traj_max_backup=True,
        critic_amp_fp16=True,
        target_mode="polyak",
        tau_critic=0.05,
        tau_actor=0.05,
        tau_enc=0.05,
        clamp_target=False,
        ktd_trunk_plast=False,
        ktd_vis_cap_freq=32,
        actor_beta_lcb=0.10,
        actor_epi_weight=True,
        compile=True,
        use_cuda_graphs=True,
        stagger_phases=False,
        eval_freq=8192,
        eval_eps=4,
        save_model=False,
        run_dir=str(tmp_path / critic_mode),
    )

    t0 = time.perf_counter()
    summary = mod.train(args)
    wall_s = time.perf_counter() - t0

    agent = summary["agent"]
    hp = summary["host_policy"]
    logged = summary["last_logged"]
    upd_ms = summary["update_ms_per_rollout"]
    tot_ms = summary["total_ms_per_rollout"]
    steady_sps = 128.0 / max(tot_ms / 1000.0, 1e-6)

    expected_graphs = 3 if critic_mode == "polyak" else 5
    assert agent._graphs is not None and len(agent._graphs) == expected_graphs, "CUDA graphs not captured"
    assert agent.training_steps > 0 and agent.bng.curv_step > 0
    assert torch.isfinite(agent.mu).all(), "Non-finite actor weights"
    np.testing.assert_allclose(hp.w_env[0], hp.mu_np, rtol=0.0, atol=0.0)

    for k in (
        "critic/loss",
        "actor/loss",
        "bng/tau_a",
        "bng/lm_lam",
        "bng/lm_rho",
        "bng/alpha_eff",
        "bng/da_rms_step",
        "bng/reject_frac",
        "bng/hessian_align",
        "bng/l_eff",
    ):
        assert k in logged and math.isfinite(logged[k]), f"Missing/nonfinite {k}: {logged.get(k)}"

    assert args.lam_min <= logged["bng/lm_lam"] <= args.lam_max
    assert 1.0 <= logged["bng/l_eff"] <= 5.0
    assert len(summary["eval_returns"]) >= 2
    eval_ret = summary["eval_returns"][-1][1]
    assert math.isfinite(eval_ret) and abs(eval_ret) > 1.0, f"Degenerate eval_ret={eval_ret}"

    extra = ""
    if critic_mode == "ktd":
        assert "bng/actor_sigma_q" in logged and math.isfinite(logged["bng/actor_sigma_q"])
        assert "bng/actor_w_eff" in logged and 0.0 < logged["bng/actor_w_eff"] <= 1.0
        assert "ktd/cond_max" in logged and logged["ktd/cond_max"] < 1e5
        extra = (
            f" sig_q={logged['bng/actor_sigma_q']:.2f} w_eff={logged['bng/actor_w_eff']:.3f}"
            f" ktd_cond=({logged.get('ktd/cond_vis', 0.0):.0f},{logged.get('ktd/cond_td', 0.0):.0f})"
        )

    print(
        f"[LIVE 16k {critic_mode}|{explore_mode}] wall={wall_s:.1f}s "
        f"upd_128={upd_ms:.1f}ms tot_128={tot_ms:.1f}ms steady_SPS={int(steady_sps)} actual_SPS={int(summary['sps'])} "
        f"lam={logged['bng/lm_lam']:.2e} rho={logged['bng/lm_rho']:.2f} "
        f"a={logged['bng/alpha_eff']:.3f} da={logged['bng/da_rms_step']:.3f} rej={logged['bng/reject_frac']:.2f} "
        f"align={logged['bng/hessian_align']:.3f} act_std={logged['bng/act_std']:.3f} "
        f"eval_ret={eval_ret:.1f}{extra}"
    )


if __name__ == "__main__":
    configure_runtime()
    for b1 in (0.5, 0.0):
        test_exact_lm_affine_invariance(b1)
    test_zero_cusolver_crashes_degenerate_inputs()
    for go in ("q_min", "q_bar"):
        test_1pass_ktd_lcb_gradient_parity_and_scale_equivariance(go)
    with tempfile.TemporaryDirectory() as td:
        for cm, em in (("polyak", "actor_bng"), ("ktd", "ktd_ift_ts")):
            test_live_streaming_halfcheetah_cuda_graph(Path(td), cm, em)
    print("\nALL BNG_LRFREE_V1 GPU VERIFICATION TESTS PASSED!")
