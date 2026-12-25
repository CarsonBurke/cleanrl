"""Verification Suite for Part 1: K=1 Zero-EMA Bayesian Kalman Critic (v1).

Run via mlq on CUDA:
  mlq submit --name test_k1_zeroema_critic_v1 --time-limit 15m --memory 6G --vram 2.5G --cpus 2 \
    --cwd /home/marvin/Documents/repositories/cleanrl -- \
    .venv/bin/python -u tests/test_k1_zeroema_critic_v1.py
"""

from __future__ import annotations

import argparse
import inspect
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from cleanrl.epinet_belief.epinet_belief_v2_fast import SALEEncoder, SiTUGLUActorLayout
from cleanrl.leap_bng.actor_haa_bng_v1 import eval_q_bar_detached
from cleanrl.leap_bng.td7_clean_v1 import LNSiTUGLUTwinQCritic
from cleanrl.ngo.k1_zeroema_critic_v1 import (
    K1CriticConfig,
    K1PureQCritic,
    K1ZeroEMAKalmanCritic,
    _solve_1d_marginal_drift,
    apply_woodbury_drift,
    compress_trunk_precision,
    phi_rank_loss_1d,
    phi_rank_loss_and_grad_1d,
)
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

CKPT_2M = Path("runs/HalfCheetah-v4__td7c_v1_lnsituglu_trajmax__1__1798094825/checkpoint_step_2000512.pt")


def _r2(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.reshape(-1).double()
    target = target.reshape(-1).double()
    ss_res = (pred - target).square().sum()
    ss_tot = (target - target.mean()).square().sum().clamp_min(1e-12)
    return float(1.0 - ss_res / ss_tot)


def _eff_rank_svd(H: torch.Tensor) -> float:
    Hc = H - H.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Hc.float())
    p = s.square()
    p = p / p.sum().clamp_min(1e-12)
    ent = -(p * p.clamp_min(1e-12).log()).sum()
    return float(torch.exp(ent).item())


# ---------------------------------------------------------------------------
# Test 1: Analytical 1-Pass Jacobian Parity (< 1e-5 rel error on all 64 samples)
# ---------------------------------------------------------------------------


def test_1_jacobian_parity(device: torch.device) -> dict:
    print("\n=== TEST 1: Analytical 1-Pass Jacobian Parity (B=64) ===", flush=True)
    # Disable TF32 for exact FP32 parity against per-sample autograd (GEMV vs GEMM TF32 diff is ~3e-4)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(101)
        cfg = K1CriticConfig()
        critic = K1PureQCritic(cfg).to(device)
        # Set non-zero readout so J_trunk is non-trivial
        with torch.no_grad():
            critic.q3.weight.normal_(0.0, 0.5)
            critic.q3.bias.fill_(1.23)

        B = 64
        x = torch.randn(B, cfg.obs_dim, device=device)
        a = torch.randn(B, cfg.act_dim, device=device).clamp(-1.0, 1.0)

        q_an, phi_an, J_an = critic.forward_with_jacobian(x, a)
        phi_ref = critic.forward_features(x, a, detached=False)
        q_ref = critic.readout(phi_ref, detached=False)

        q_err = float((q_an - q_ref).abs().max().item())
        phi_err = float((phi_an - phi_ref).abs().max().item())

        trunk_params = critic.trunk_parameters()
        J_ref = torch.empty_like(J_an)
        for b in range(B):
            grads = torch.autograd.grad(q_ref[b], trunk_params, retain_graph=(b < B - 1))
            J_ref[b] = torch.cat([g.reshape(-1) for g in grads], dim=0)

        per_sample_rel = (J_an - J_ref).norm(dim=-1) / J_ref.norm(dim=-1).clamp_min(1e-12)
        max_rel = float(per_sample_rel.max().item())
        mean_rel = float(per_sample_rel.mean().item())

        # Also verify analytical phi_rank_loss_and_grad_1d + trunk_grad_from_dphi parity
        a_alt = torch.randn(B, cfg.act_dim, device=device).clamp(-1.0, 1.0)
        phi_a_ref = critic.forward_features(x, a, detached=False)
        phi_b_ref = critic.forward_features(x, a_alt, detached=False)
        loss_ref = phi_rank_loss_1d(phi_a_ref - phi_b_ref)
        g_rank_ref = torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss_ref, trunk_params)], dim=0)

        with torch.no_grad():
            loss_an, g_dphi = phi_rank_loss_and_grad_1d(phi_a_ref.detach() - phi_b_ref.detach())
            g_rank_an = critic.trunk_grad_from_dphi(
                torch.cat([x, x], dim=0),
                torch.cat([a, a_alt], dim=0),
                torch.cat([g_dphi, -g_dphi], dim=0),
            )
        rank_grad_rel = float((g_rank_an - g_rank_ref).norm().item() / g_rank_ref.norm().clamp_min(1e-12).item())

        # Verify create_graph=True on predict_q_and_std gives exact dQ/da and non-zero d(sigma_Q)/da
        # (Run 1 step first so M_head is non-isotropic on the ||phi||=sqrt(D) sphere!)
        kalman = K1ZeroEMAKalmanCritic(K1PureQCritic(cfg).to(device), cfg, device)
        r_dummy = torch.randn(B, device=device)
        nd_dummy = torch.ones(B, device=device)
        kalman.step(x, a, r_dummy, nd_dummy, x, a)
        a_req = a.clone().detach().requires_grad_(True)
        q_cg, sig_cg, _ = kalman.predict_q_and_std(x, a_req, create_graph=True)
        (gq_a,) = torch.autograd.grad(q_cg.sum(), (a_req,), retain_graph=True)
        (gs_a,) = torch.autograd.grad(sig_cg.sum(), (a_req,))
        param_grads_none = all(p.grad is None for p in kalman.critic.parameters())
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    print(
        f"  P_trunk={critic.num_trunk_params} | q_abs_err={q_err:.2e} | phi_abs_err={phi_err:.2e} | "
        f"J_rel_err (FP32): max={max_rel:.2e} mean={mean_rel:.2e} (<1e-5) | rank_vjp_rel={rank_grad_rel:.2e} | "
        f"||dQ/da||={float(gq_a.norm().item()):.3f} ||dsig/da||={float(gs_a.norm().item()):.3f} "
        f"detached_params={param_grads_none}",
        flush=True,
    )
    assert q_err < 1e-5, f"q mismatch: {q_err}"
    assert phi_err < 1e-5, f"phi mismatch: {phi_err}"
    assert max_rel < 1e-5, f"Jacobian parity failed: max_rel={max_rel}"
    assert rank_grad_rel < 1e-5, f"Analytical action-rank VJP mismatch: {rank_grad_rel}"
    assert float(gq_a.norm().item()) > 0.0 and float(gs_a.norm().item()) > 0.0
    assert param_grads_none, "predict_q_and_std(create_graph=True) leaked grads onto critic params!"
    print("  [TEST 1 PASS]", flush=True)
    return {"max_rel": max_rel, "mean_rel": mean_rel, "num_trunk_params": critic.num_trunk_params}


# ---------------------------------------------------------------------------
# Test 2: Exact Woodbury Covariance Drift & Conservative Compression Identity
# ---------------------------------------------------------------------------


def test_2_woodbury_and_compression(device: torch.device) -> dict:
    print("\n=== TEST 2: Exact Woodbury Drift & Conservative Compression (P=200, r=16) ===", flush=True)
    # Disable TF32 for exact FP32 algebraic identity verification
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(202)
        P, r, B = 200, 16, 16
        D = torch.empty(P, device=device).uniform_(2.0, 20.0)
        M = torch.randn(P, r, device=device) * 0.5
        q_vec = torch.empty(P, device=device).uniform_(0.0, 0.05)

        # 2a. Exact Woodbury covariance drift identity: Lambda_new^{-1} == Lambda^{-1} + diag(q)
        D64, M64, q64 = D.double().cpu(), M.double().cpu(), q_vec.double().cpu()
        Lambda_old = torch.diag(D64) + M64 @ M64.T
        P_old = torch.linalg.inv(Lambda_old)
        P_expected = P_old + torch.diag(q64)

        D_new, M_new = apply_woodbury_drift(D, M, q_vec, D_prior=None)
        Lambda_new = torch.diag(D_new.double().cpu()) + M_new.double().cpu() @ M_new.double().cpu().T
        P_got = torch.linalg.inv(Lambda_new)

        drift_rel_err = float((P_got - P_expected).norm().item() / P_expected.norm().item())

        # 2b. Prior variance ceiling D_new >= D_prior
        D_prior = torch.full((P,), 5.0, device=device)
        D_ceil, _ = apply_woodbury_drift(D, M, q_vec * 100.0, D_prior=D_prior)
        ceil_ok = bool((D_ceil >= D_prior - 1e-6).all().item())

        # 2c. Exact conservative r+B -> r compression: M_new M_new^T <= M M^T + J_w^T J_w and P_trunc >= P_exact
        J_w = torch.randn(B, P, device=device) * 0.8
        D_c, M_c = compress_trunk_precision(D, M, J_w, rank=r, drop_conservative=True)
        assert torch.equal(D_c, D)

        # Check in CPU FP64 for exact eigenvalue verification (no batched GPU FP64 eigh!)
        M_cpu, Jw_cpu, Mc_cpu, D_cpu = M.double().cpu(), J_w.double().cpu(), M_c.double().cpu(), D.double().cpu()
        exact_lr = M_cpu @ M_cpu.T + Jw_cpu.T @ Jw_cpu
        diff_prec = exact_lr - Mc_cpu @ Mc_cpu.T
        diff_prec = 0.5 * (diff_prec + diff_prec.T)
        min_eig_prec = float(torch.linalg.eigvalsh(diff_prec).min().item())
        max_eig_prec = float(torch.linalg.eigvalsh(0.5 * (exact_lr + exact_lr.T)).max().item())
        min_eig_prec_rel = min_eig_prec / max(max_eig_prec, 1e-12)

        Lambda_exact = torch.diag(D_cpu) + exact_lr
        Lambda_trunc = torch.diag(D_cpu) + Mc_cpu @ Mc_cpu.T
        P_exact = torch.linalg.inv(Lambda_exact)
        P_trunc = torch.linalg.inv(Lambda_trunc)
        diff_cov = 0.5 * ((P_trunc - P_exact) + (P_trunc - P_exact).T)
        min_eig_cov = float(torch.linalg.eigvalsh(diff_cov).min().item())

        # 2d. 1D marginal-likelihood drift solver exactness
        a_eig = torch.linspace(0.5, 10.0, 64, device=device)
        c_sq_quiet = torch.full((64,), 0.8, device=device)
        q_quiet = float(_solve_1d_marginal_drift(a_eig, c_sq_quiet, q_max=1.0).item())
        c_sq_loud = torch.full((64,), 3.5, device=device)
        q_loud = _solve_1d_marginal_drift(a_eig, c_sq_loud, q_max=10.0)
        f_at_root = float((a_eig / (1.0 + q_loud * a_eig) * (1.0 - c_sq_loud / (1.0 + q_loud * a_eig))).sum().item())
        f_rel = abs(f_at_root) / float(a_eig.sum().item())
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    print(
        f"  drift_rel_err={drift_rel_err:.2e} (<1e-5) | ceil_ok={ceil_ok} | "
        f"min_eig_rel(Lambda_exact - Lambda_trunc)={min_eig_prec_rel:.2e} (>= -1e-5) | "
        f"min_eig(P_trunc - P_exact)={min_eig_cov:.2e} (>= -1e-5) | "
        f"q_quiet={q_quiet:.1e} (==0) | q_loud={float(q_loud.item()):.4f} |f(q*)|/sum(a)={f_rel:.2e}",
        flush=True,
    )
    assert drift_rel_err < 1e-5, f"Woodbury drift error too large: {drift_rel_err}"
    assert ceil_ok, "Prior ceiling violated!"
    assert min_eig_prec_rel >= -1e-5, f"Precision compression not conservative: {min_eig_prec_rel}"
    assert min_eig_cov >= -1e-5, f"Covariance not conservative (P_trunc < P_exact): {min_eig_cov}"
    assert q_quiet == 0.0, f"q_t* should be strictly 0 when sum(a*c^2) <= sum(a), got {q_quiet}"
    assert f_rel < 1e-5, f"1D drift root inaccurate: f_rel={f_rel}"
    print("  [TEST 2 PASS]", flush=True)
    return {
        "drift_rel_err": drift_rel_err,
        "min_eig_prec": min_eig_prec,
        "min_eig_cov": min_eig_cov,
    }


# ---------------------------------------------------------------------------
# Test 3: Exact Q -> 100*Q + 500 Affine Invariance & Zero-EMA Audit
# ---------------------------------------------------------------------------


def test_3_affine_invariance_and_zero_ema_audit(device: torch.device) -> dict:
    print("\n=== TEST 3: Exact Q -> 100*Q + 500 Affine Invariance & Zero-EMA Audit ===", flush=True)
    # Disable TF32 (10-bit mantissa ~1e-3 rounding for non-power-of-2 scale c=100) for exact FP32 equivariance test
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    c_scale = 100.0
    d_shift = 500.0

    results = {}
    try:
        for mode_name, gamma_val in (("supervised_g0", 0.0), ("bellman_g99", 0.99)):
            cfg = K1CriticConfig(gamma=gamma_val, beta_lcb=0.5, action_rank_weight=0.05)

            torch.manual_seed(303)
            critic_base = K1PureQCritic(cfg).to(device)
            k_base = K1ZeroEMAKalmanCritic(critic_base, cfg, device)

            torch.manual_seed(303)
            critic_aff = K1PureQCritic(cfg).to(device)
            k_aff = K1ZeroEMAKalmanCritic(critic_aff, cfg, device)

            gen = torch.Generator(device=device).manual_seed(404)
            N_pool = 512
            x_pool = torch.randn(N_pool, cfg.obs_dim, device=device, generator=gen)
            a_pool = torch.randn(N_pool, cfg.act_dim, device=device, generator=gen).clamp(-1.0, 1.0)
            xn_pool = 0.9 * x_pool + 0.1 * torch.randn(N_pool, cfg.obs_dim, device=device, generator=gen)
            an_pool = torch.randn(N_pool, cfg.act_dim, device=device, generator=gen).clamp(-1.0, 1.0)
            # True smooth Q_true to make consistent rewards r = Q_true(x,a) - gamma*nd*Q_true(xn,an) + noise
            w_true = torch.randn(cfg.obs_dim + cfg.act_dim, device=device, generator=gen)
            q_true = torch.cat([x_pool, a_pool], dim=-1) @ w_true + 0.5 * (a_pool.square().sum(dim=-1))
            qn_true = torch.cat([xn_pool, an_pool], dim=-1) @ w_true + 0.5 * (an_pool.square().sum(dim=-1))
            nd_pool = (torch.rand(N_pool, device=device, generator=gen) > 0.05).float()
            noise = 0.2 * torch.randn(N_pool, device=device, generator=gen)
            r_pool = q_true - gamma_val * nd_pool * qn_true + noise

            # Affine transform: Q' = c * Q + d => r' = c * r + (1 - gamma * nd) * d
            r_pool_aff = c_scale * r_pool + (1.0 - gamma_val * nd_pool) * d_shift

            for _ in range(50):
                idx = torch.randint(0, N_pool, (64,), device=device, generator=gen)
                a_alt = torch.randn(64, cfg.act_dim, device=device, generator=gen).clamp(-1.0, 1.0)
                k_base.step(
                    x_pool[idx], a_pool[idx], r_pool[idx], nd_pool[idx],
                    xn_pool[idx], an_pool[idx], a_alt=a_alt,
                )
                k_aff.step(
                    x_pool[idx], a_pool[idx], r_pool_aff[idx], nd_pool[idx],
                    xn_pool[idx], an_pool[idx], a_alt=a_alt,
                )

            q0, s0, _ = k_base.predict_q_and_std(x_pool[:128], a_pool[:128])
            q1, s1, _ = k_aff.predict_q_and_std(x_pool[:128], a_pool[:128])

            q1_back = (q1 - d_shift) / c_scale
            s1_back = s1 / c_scale
            r1_back = k_aff.R_t / (c_scale * c_scale)

            q_rel = float((q1_back - q0).abs().max().item() / q0.abs().mean().clamp_min(1e-6).item())
            sig_rel = float((s1_back - s0).abs().max().item() / s0.abs().mean().clamp_min(1e-6).item())
            R_rel = float((r1_back - k_base.R_t).abs().item() / k_base.R_t.abs().clamp_min(1e-12).item())
            theta_rel = float(
                (critic_aff.get_trunk_flat() - critic_base.get_trunk_flat()).norm().item()
                / critic_base.get_trunk_flat().norm().clamp_min(1e-6).item()
            )
            print(
                f"  [{mode_name}] q_rel={q_rel:.2e} | sig_rel={sig_rel:.2e} | "
                f"R_rel={R_rel:.2e} | theta_rel={theta_rel:.2e} (all < 1e-3) | "
                f"chol_err=({k_base.chol_errors},{k_aff.chol_errors})",
                flush=True,
            )
            assert q_rel < 1e-3, f"{mode_name}: q affine invariance failed: {q_rel}"
            assert sig_rel < 1e-3, f"{mode_name}: sigma affine invariance failed: {sig_rel}"
            assert R_rel < 1e-3, f"{mode_name}: R_t affine invariance failed: {R_rel}"
            assert theta_rel < 1e-3, f"{mode_name}: trunk affine invariance failed: {theta_rel}"
            assert k_base.chol_errors == 0 and k_aff.chol_errors == 0
            results[mode_name] = {"q_rel": q_rel, "sig_rel": sig_rel, "R_rel": R_rel, "theta_rel": theta_rel}
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # Zero-EMA & K=1 structural audit
    import cleanrl.ngo.k1_zeroema_critic_v1 as mod

    src = inspect.getsource(mod)
    forbidden_tokens = [
        "torch.optim",
        "Adam(",
        "AdamW(",
        "nn.Tanh",
        "nn.ELU",
        "F.elu",
        "A_ema",
        "G_ema",
        "R_ema",
        "nu_ema",
        "critic_target",
        "ent_coef",
    ]
    for tok in forbidden_tokens:
        assert tok not in src, f"Forbidden token found in module source: {tok}"

    # Verify zero EMA attributes on runtime instances
    cfg0 = K1CriticConfig()
    c0 = K1PureQCritic(cfg0).to(device)
    k0 = K1ZeroEMAKalmanCritic(c0, cfg0, device)
    assert c0.q3.out_features == 1, "Must be strictly K=1!"
    for attr in list(vars(k0).keys()) + list(vars(c0).keys()):
        assert "ema" not in attr.lower(), f"Forbidden EMA attribute found: {attr}"
        assert "target" not in attr.lower(), f"Forbidden target attribute found: {attr}"

    print("  Zero-EMA / K=1 / No-Adam / No-Target-Net audit: CLEAN", flush=True)
    print("  [TEST 3 PASS]", flush=True)
    return results


# ---------------------------------------------------------------------------
# Test 4: Frozen-Oracle HalfCheetah Probe (500 updates, B=64)
# ---------------------------------------------------------------------------


def _load_ckpt_2m(device: torch.device) -> dict:
    ck = torch.load(CKPT_2M, map_location=device, weights_only=False)
    obs_dim, act_dim = 17, 6
    layout = SiTUGLUActorLayout(obs_dim, act_dim, hidden_dim=int(ck["args"]["actor_hidden_dim"]))
    mu = ck["mu"].to(device=device, dtype=torch.float32)
    enc = SALEEncoder(obs_dim, act_dim, int(ck["args"]["zs_dim"]), int(ck["args"]["critic_hidden_dim"])).to(device)
    enc.load_state_dict(ck["fixed_encoder"])
    enc.eval()
    ref_critic = LNSiTUGLUTwinQCritic(
        obs_dim, act_dim, int(ck["args"]["zs_dim"]), int(ck["args"]["critic_hidden_dim"]),
        int(ck["args"]["critic_situglu_dim"]),
    ).to(device)
    ref_critic.load_state_dict(ck["critic"])
    ref_critic.eval()
    mean = np.asarray(ck["obs_norm_mean"], dtype=np.float32)
    inv_std = 1.0 / np.sqrt(np.maximum(np.asarray(ck["obs_norm_var"], dtype=np.float32), 1e-8) + 1e-8)
    return {
        "layout": layout, "mu": mu, "encoder": enc, "ref_critic": ref_critic,
        "obs_mean": mean, "obs_inv_std": inv_std,
    }


@torch.no_grad()
def _collect_mc_dataset(
    ck: dict,
    device: torch.device,
    *,
    num_envs: int = 16,
    horizon: int = 600,
    keep_steps: int = 300,
    noise_std: float = 0.25,
    gamma: float = 0.99,
    seed: int = 101,
) -> dict[str, torch.Tensor]:
    envs = make_mujoco_vector_env("HalfCheetah-v4", num_envs, num_threads=2)
    rng = np.random.default_rng(seed)
    layout, mu = ck["layout"], ck["mu"]
    mean, inv_std = ck["obs_mean"], ck["obs_inv_std"]
    obs, _ = envs.reset(seed=seed)

    xs = np.zeros((horizon, num_envs, 17), dtype=np.float32)
    xns = np.zeros((horizon, num_envs, 17), dtype=np.float32)
    acts = np.zeros((horizon, num_envs, 6), dtype=np.float32)
    rews = np.zeros((horizon, num_envs), dtype=np.float32)
    nds = np.zeros((horizon, num_envs), dtype=np.float32)

    for t in range(horizon):
        x_norm = (obs.astype(np.float32) - mean) * inv_std
        x_t = torch.from_numpy(x_norm).to(device)
        a_mu = layout.forward_single(x_t, mu, "proj_box").cpu().numpy()
        if noise_std > 0.0:
            scales = np.linspace(0.0, noise_std, num_envs, dtype=np.float32)[:, None]
            a_np = np.clip(a_mu + scales * rng.standard_normal(a_mu.shape).astype(np.float32), -1.0, 1.0)
        else:
            a_np = a_mu
        nxt_obs, r, term, _, _ = envs.step(a_np)
        xs[t] = x_norm
        xns[t] = (nxt_obs.astype(np.float32) - mean) * inv_std
        acts[t] = a_np
        rews[t] = r.astype(np.float32)
        nds[t] = 1.0 - term.astype(np.float32)
        obs = nxt_obs
    envs.close()

    x_tail = torch.from_numpy(xns[-1]).to(device)
    a_tail = layout.forward_single(x_tail, mu, "proj_box")
    zs_tail = ck["encoder"].zs(x_tail)
    zsa_tail = ck["encoder"].zsa(zs_tail, a_tail)
    q_tail = ck["ref_critic"](x_tail, a_tail, zsa_tail, zs_tail).mean(dim=1).cpu().numpy()

    y_mc = np.zeros((horizon, num_envs), dtype=np.float32)
    ret = q_tail.copy()
    for t in range(horizon - 1, -1, -1):
        ret = rews[t] + gamma * nds[t] * ret
        y_mc[t] = ret

    x_t = torch.from_numpy(xs[:keep_steps].reshape(-1, 17)).to(device)
    xn_t = torch.from_numpy(xns[:keep_steps].reshape(-1, 17)).to(device)
    a_t = torch.from_numpy(acts[:keep_steps].reshape(-1, 6)).to(device)
    r_t = torch.from_numpy(rews[:keep_steps].reshape(-1)).to(device)
    nd_t = torch.from_numpy(nds[:keep_steps].reshape(-1)).to(device)
    y_t = torch.from_numpy(y_mc[:keep_steps].reshape(-1)).to(device)
    an_t = layout.forward_single(xn_t, mu, "proj_box")
    return {
        "x": x_t, "a": a_t, "x_next": xn_t, "a_next": an_t,
        "r": r_t, "nd": nd_t, "y_true": y_t,
    }


@torch.no_grad()
def _collect_impulse_mc_dataset(
    ck: dict,
    device: torch.device,
    *,
    num_chunks: int = 8,
    num_envs: int = 16,
    warmup_steps: int = 100,
    eval_horizon: int = 400,
    max_noise: float = 0.50,
    gamma: float = 0.99,
    seed: int = 250,
) -> dict[str, torch.Tensor]:
    envs = make_mujoco_vector_env("HalfCheetah-v4", num_envs, num_threads=2)
    rng = np.random.default_rng(seed)
    layout, mu = ck["layout"], ck["mu"]
    mean, inv_std = ck["obs_mean"], ck["obs_inv_std"]
    scales = np.linspace(0.0, max_noise, num_envs, dtype=np.float32)[:, None]

    xs_all, acts_all, ys_all = [], [], []
    for c_idx in range(num_chunks):
        obs, _ = envs.reset(seed=seed + c_idx * 31)
        for _ in range(warmup_steps + int(rng.integers(0, 60))):
            x_t = torch.from_numpy((obs.astype(np.float32) - mean) * inv_std).to(device)
            a_np = layout.forward_single(x_t, mu, "proj_box").cpu().numpy()
            obs, _, _, _, _ = envs.step(a_np)

        x0 = (obs.astype(np.float32) - mean) * inv_std
        a_mu = layout.forward_single(torch.from_numpy(x0).to(device), mu, "proj_box").cpu().numpy()
        a0 = np.clip(a_mu + scales * rng.standard_normal(a_mu.shape).astype(np.float32), -1.0, 1.0)
        obs, r0, term0, _, _ = envs.step(a0)
        ret = r0.astype(np.float64)
        disc = gamma * (1.0 - term0.astype(np.float64))

        for _ in range(eval_horizon):
            x_t = torch.from_numpy((obs.astype(np.float32) - mean) * inv_std).to(device)
            a_np = layout.forward_single(x_t, mu, "proj_box").cpu().numpy()
            obs, r, term, _, _ = envs.step(a_np)
            ret += disc * r.astype(np.float64)
            disc *= gamma * (1.0 - term.astype(np.float64))

        x_tail = torch.from_numpy((obs.astype(np.float32) - mean) * inv_std).to(device)
        a_tail = layout.forward_single(x_tail, mu, "proj_box")
        zs_tail = ck["encoder"].zs(x_tail)
        q_tail = ck["ref_critic"](x_tail, a_tail, ck["encoder"].zsa(zs_tail, a_tail), zs_tail).mean(dim=1).cpu().numpy()
        ret += disc * q_tail

        xs_all.append(x0)
        acts_all.append(a0)
        ys_all.append(ret.astype(np.float32))
    envs.close()

    return {
        "x": torch.from_numpy(np.concatenate(xs_all, axis=0)).to(device),
        "a": torch.from_numpy(np.concatenate(acts_all, axis=0)).to(device),
        "y_true": torch.from_numpy(np.concatenate(ys_all, axis=0)).to(device),
    }


def _grad_a_cos(
    critic: K1PureQCritic,
    ref_critic: LNSiTUGLUTwinQCritic,
    encoder: SALEEncoder,
    x: torch.Tensor,
    a: torch.Tensor,
) -> float:
    a1 = a.detach().clone().requires_grad_(True)
    q1 = critic.readout(critic.forward_features(x, a1, detached=True), detached=True)
    (g1,) = torch.autograd.grad(q1.sum(), (a1,))

    zs = encoder.zs(x)
    a2 = a.detach().clone().requires_grad_(True)
    q2 = eval_q_bar_detached(ref_critic, encoder, x, a2, zs)
    (g2,) = torch.autograd.grad(q2.sum(), (a2,))
    return float(F.cosine_similarity(g1.reshape(-1), g2.reshape(-1), dim=0).item())


def test_4_halfcheetah_probe_and_speed(device: torch.device) -> dict:
    print("\n=== TEST 4: Frozen-Oracle HalfCheetah Probe (500 updates, B=64) & Speed ===", flush=True)
    assert CKPT_2M.exists(), f"Missing 2M HalfCheetah checkpoint: {CKPT_2M}"
    ck2 = _load_ckpt_2m(device)
    ds_train = _collect_mc_dataset(ck2, device, horizon=800, keep_steps=400, noise_std=0.10, seed=101)
    ds_eval = _collect_mc_dataset(ck2, device, horizon=800, keep_steps=160, noise_std=0.0, seed=202)
    ds_imp = _collect_impulse_mc_dataset(ck2, device, num_chunks=8, max_noise=0.50, seed=250)
    N = ds_train["x"].shape[0]
    print(
        f"  Collected HalfCheetah-v4 MC datasets: train={N} eval={ds_eval['x'].shape[0]} "
        f"impulse={ds_imp['x'].shape[0]} | y_eval mean={float(ds_eval['y_true'].mean().item()):.1f} "
        f"std={float(ds_eval['y_true'].std().item()):.1f}",
        flush=True,
    )

    # Pure policy evaluation (beta_lcb=0.0) and LCB (beta_lcb=0.5) + optional Lyapunov guard check
    summary = {}
    for label, beta_lcb, lyap in (
        ("pure_eval_b0", 0.0, False),
        ("lcb_b05", 0.5, False),
        ("lcb_b05_lyap", 0.5, True),
    ):
        cfg = K1CriticConfig(beta_lcb=beta_lcb, lyapunov_guard=lyap, action_rank_weight=0.05)
        torch.manual_seed(1)
        critic = K1PureQCritic(cfg).to(device)
        kalman = K1ZeroEMAKalmanCritic(critic, cfg, device)
        gen = torch.Generator(device=device).manual_seed(505)

        for st in range(1, 501):
            idx = torch.randint(0, N, (64,), device=device, generator=gen)
            a_alt = torch.empty((64, 6), device=device).uniform_(-1.0, 1.0, generator=gen)
            kalman.step(
                ds_train["x"][idx], ds_train["a"][idx],
                ds_train["r"][idx], ds_train["nd"][idx],
                ds_train["x_next"][idx], ds_train["a_next"][idx],
                replay_ratio_M=1.0, a_alt=a_alt,
            )

        with torch.no_grad():
            q_ev, sig_ev, _ = kalman.predict_q_and_std(ds_eval["x"], ds_eval["a"])
            q_imp, _, _ = kalman.predict_q_and_std(ds_imp["x"], ds_imp["a"])
            assert torch.isfinite(q_ev).all() and torch.isfinite(sig_ev).all()
            assert torch.isfinite(q_imp).all()

            r2_ev = _r2(q_ev, ds_eval["y_true"])
            r2_imp = _r2(q_imp, ds_imp["y_true"])
            q_mean_ev = float(q_ev.mean().item())

            x_id = ds_train["x"][:512]
            a_id = ck2["layout"].forward_single(x_id, ck2["mu"], "proj_box")
            _, s_id, _ = kalman.predict_q_and_std(x_id, a_id)
            _, s_opp, _ = kalman.predict_q_and_std(x_id, -a_id)
            a_rnd = torch.empty_like(a_id).uniform_(-1.0, 1.0)
            _, s_rnd, _ = kalman.predict_q_and_std(x_id, a_rnd)
            x_xood = 5.0 * torch.randn_like(x_id)
            _, s_xood, _ = kalman.predict_q_and_std(x_xood, a_rnd)

            id_med = float(s_id.median().item())
            opp_id = float(s_opp.median().item()) / max(id_med, 1e-8)
            rnd_id = float(s_rnd.median().item()) / max(id_med, 1e-8)
            xood_id = float(s_xood.median().item()) / max(id_med, 1e-8)

            health = critic.inspect_health(x_id, a_id, a_alt=a_rnd)
            phi_pr = float(health["critic/phi_eff_rank"].item())
            dphi_pr = float(health["critic/delta_phi_eff_rank"].item())
            dead_q1 = float(health["critic/dead_q1_frac"].item())
            dead_q2 = float(health["critic/dead_q2_frac"].item())
            phi_ev_f = critic.forward_features(x_id, a_id, detached=True)
            phi_alt_f = critic.forward_features(x_id, a_rnd, detached=True)
            phi_svd = _eff_rank_svd(phi_ev_f)
            dphi_svd = _eff_rank_svd(phi_ev_f - phi_alt_f)

        g_cos = _grad_a_cos(critic, ck2["ref_critic"], ck2["encoder"], ds_eval["x"][:256], ds_eval["a"][:256])
        diag = kalman.diagnostics()
        chol_err = kalman.chol_errors
        assert chol_err == 0, f"{label}: non-zero chol_errors={chol_err}"

        row = {
            "r2_eval": r2_ev, "r2_imp": r2_imp, "q_mean": q_mean_ev, "grad_a_cos": g_cos,
            "phi_pr": phi_pr, "dphi_pr": dphi_pr, "phi_svd": phi_svd, "dphi_svd": dphi_svd,
            "dead_q1": dead_q1, "dead_q2": dead_q2,
            "id_sig": id_med, "opp_id": opp_id, "rnd_id": rnd_id, "xood_id": xood_id,
            "R_sqrt": float(diag["k1/R_sqrt"].item()),
            "q_drift": float(diag["k1/q_drift"].item()),
            "p_reset": float(diag["k1/p_reset"].item()),
            "chol_errors": chol_err,
        }
        summary[label] = row
        print(
            f"  [{label:12s}] Q_R2={r2_ev:.4f} | imp_R2={r2_imp:.4f} | q_mean={q_mean_ev:.1f} | "
            f"grad_a_cos={g_cos:.3f} | phi_rank=(PR:{phi_pr:.1f}, SVD:{phi_svd:.1f}) | "
            f"dphi_rank=(PR:{dphi_pr:.1f}, SVD:{dphi_svd:.1f}) | dead=({dead_q1:.3f},{dead_q2:.3f})\n"
            f"                 sig_id={id_med:.2f} | opp/id={opp_id:.2f} rnd/id={rnd_id:.2f} xood/id={xood_id:.2f} | "
            f"R_sqrt={row['R_sqrt']:.2f} q*={row['q_drift']:.2e} p_rst={row['p_reset']:.2e} chol_err={chol_err}",
            flush=True,
        )

    # Timed speed benchmark (200 consecutive B=64 updates on CUDA, eager + compiled)
    n_bench = 200 if device.type == "cuda" else 20
    n_warm = 20 if device.type == "cuda" else 3
    cfg_spd = K1CriticConfig(beta_lcb=0.5, lyapunov_guard=False, action_rank_weight=0.05)
    critic_spd = K1PureQCritic(cfg_spd).to(device)
    kalman_spd = K1ZeroEMAKalmanCritic(critic_spd, cfg_spd, device)
    bx = ds_train["x"][:64].contiguous()
    ba = ds_train["a"][:64].contiguous()
    br = ds_train["r"][:64].contiguous()
    bnd = ds_train["nd"][:64].contiguous()
    bxn = ds_train["x_next"][:64].contiguous()
    ban = ds_train["a_next"][:64].contiguous()
    balt = torch.empty_like(ba).uniform_(-1.0, 1.0)

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Eager timing
    for _ in range(n_warm):
        kalman_spd.step(bx, ba, br, bnd, bxn, ban, a_alt=None)
    _sync()
    t0 = time.perf_counter()
    for _ in range(n_bench):
        kalman_spd.step(bx, ba, br, bnd, bxn, ban, a_alt=None)
    _sync()
    ms_no_alt_eager = (time.perf_counter() - t0) * 1000.0 / n_bench

    # Compiled timing (production mode on CUDA)
    if device.type == "cuda":
        kalman_spd.compile_kernels(mode="default")
        for _ in range(10):
            kalman_spd.step(bx, ba, br, bnd, bxn, ban, a_alt=None)
        _sync()
        t1 = time.perf_counter()
        for _ in range(n_bench):
            kalman_spd.step(bx, ba, br, bnd, bxn, ban, a_alt=None)
        _sync()
        ms_no_alt = (time.perf_counter() - t1) * 1000.0 / n_bench

        for _ in range(10):
            kalman_spd.step(bx, ba, br, bnd, bxn, ban, a_alt=balt)
        _sync()
        t2 = time.perf_counter()
        for _ in range(n_bench):
            kalman_spd.step(bx, ba, br, bnd, bxn, ban, a_alt=balt)
        _sync()
        ms_with_alt = (time.perf_counter() - t2) * 1000.0 / n_bench
    else:
        ms_no_alt = ms_no_alt_eager
        t2 = time.perf_counter()
        for _ in range(n_bench):
            kalman_spd.step(bx, ba, br, bnd, bxn, ban, a_alt=balt)
        ms_with_alt = (time.perf_counter() - t2) * 1000.0 / n_bench

    assert kalman_spd.chol_errors == 0
    print(
        f"  Speed (B=64, {n_bench} {device.type.upper()} updates): eager_no_alt={ms_no_alt_eager:.3f} ms | "
        f"compiled_no_alt={ms_no_alt:.3f} ms | compiled_with_a_alt={ms_with_alt:.3f} ms "
        f"(GPU target < 2.0 ms) | chol_err={kalman_spd.chol_errors}",
        flush=True,
    )
    summary["ms_no_alt_eager"] = ms_no_alt_eager
    summary["ms_no_alt"] = ms_no_alt
    summary["ms_with_alt"] = ms_with_alt
    print("  [TEST 4 COMPLETE]", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        configure_runtime()
        dev_name = torch.cuda.get_device_name(device)
    else:
        dev_name = "CPU (diagnostic math check)"
    print(f"Running K1ZeroEMAKalmanCritic v1 Verification Suite on {dev_name}", flush=True)
    t_start = time.perf_counter()
    test_1_jacobian_parity(device)
    test_2_woodbury_and_compression(device)
    test_3_affine_invariance_and_zero_ema_audit(device)
    test_4_halfcheetah_probe_and_speed(device)
    print(f"\nALL VERIFICATION TESTS FINISHED in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
