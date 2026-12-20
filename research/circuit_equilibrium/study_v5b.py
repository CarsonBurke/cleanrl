"""V5b study: additive bilateral tangent geometry, V4 strong controls, and fast batched continuous unification.

Fixes all review catches from V5:
1. Compares V1 asymmetric R (rank 16, 133% cut-swap error), Harmonic R_harm (rank 1, freezes
   rotational tangents), and Additive Bilateral Tangent R_add (rank 31 = exact rank-1 tangent
   space, ~1e-15 cut-swap invariance, exact R_add h = v). Verifies exact_correlated_kg to <1e-12
   via scipy adaptive quadrature.
2. Runs V4 strong full-covariance controls (total_var_eig, cut_bald) on Codex's exact 48 tasks.
3. Runs BatchedStructuralMixture (Bayes-consistent sigma^2/n prior scaling, predictive birth_var,
   noise-floor lambda(n) = c_lam * sigma * sqrt(16/n), ~100x batched CUDA SVD) on:
   (a) 24-task continuous noisy active decision acquisition (sigma=0.25, 64 queries from n=0),
       directly comparing random, unified_var, unified_eig, unified_harmonic_kg, unified_tangent_kg,
       plus V1 asymmetric vs V1 swapped-cut controls.
   (b) 24-task online contextual bandit with decoy arm (decoy_bias=0.35 -> rank-2 true cut,
       rank-16 wrong cuts; warmup=8, batch=4, horizon=192) comparing greedy, UCB, and online KG.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy import integrate
from torch.utils.tensorboard import SummaryWriter

from belief_v3 import Belief
from equilibrium_v1 import Circuit
from study_v1 import CUTS, D, DEVICE, SHAPE, product
from study_v4 import direct_gain
from unified_v5 import BatchedStructuralMixture, SymmetricCircuit, exact_correlated_kg

SWAPPED_CUTS = [(2, 3, 0, 1), (1, 3, 0, 2), (1, 2, 0, 3)]


def record(writer, out_path, label, **data):
    line = json.dumps(dict(label=label, **data), allow_nan=False)
    print(line, flush=True)
    with out_path.open("a") as f:
        print(line, file=f)
    for k, v in data.items():
        if isinstance(v, (float, int)):
            writer.add_scalar(f"{label}/{k}", v, data.get("n", 0))
    writer.flush()


def symmetry_audit(writer, out_path):
    """Compare V1 asymmetric R vs Harmonic R_harm vs Additive Tangent R_add + exact KG check."""
    g = torch.Generator(device="cuda").manual_seed(1)
    stream = torch.randn(900, D, generator=g, **DEVICE).sign()
    a, b, c, d = [stream[31 - lag : 900 - lag] for lag in (0, 1, 7, 31)]
    u, v = [torch.linalg.qr(torch.randn(D, D, generator=g, **DEVICE))[0] / math.sqrt(D) for _ in range(2)]
    truth = ((a @ u) * c).sum(1) * ((b @ v) * d).sum(1)
    x = product(a, b, c, d)[:512]
    y = truth[:512] + 0.1 * torch.randn(512, generator=g, **DEVICE)

    v1_a, v1_b = Circuit(SHAPE, CUTS, 0.04), Circuit(SHAPE, SWAPPED_CUTS, 0.04)
    sym_a, sym_b = SymmetricCircuit(SHAPE, CUTS, 0.04), SymmetricCircuit(SHAPE, SWAPPED_CUTS, 0.04)
    for m in (v1_a, v1_b, sym_a, sym_b):
        m.observe(x, y)
        m.settle(tolerance=1e-10, limit=4096)

    r_v1_a, r_v1_b = v1_a.susceptibility(), v1_b.susceptibility()
    r_harm_a, r_harm_b = sym_a.susceptibility("harmonic"), sym_b.susceptibility("harmonic")
    r_tang_a, r_tang_b = sym_a.susceptibility("tangent"), sym_b.susceptibility("tangent")
    drive = sym_a.drive / sym_a.n

    # Verify exact_correlated_kg to machine precision via scipy adaptive quadrature on 16 random rows
    mu_test = torch.randn(16, 8, generator=g, **DEVICE)
    c_test = 0.7 * torch.randn(16, 8, generator=g, **DEVICE)
    kg_exact = exact_correlated_kg(mu_test, c_test).cpu().numpy()
    mu_np, c_np = mu_test.cpu().numpy(), c_test.cpu().numpy()
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    max_quad_err = 0.0
    for row in range(16):
        mr, cr = mu_np[row], c_np[row]
        # Pass exact pairwise breakpoints to quad so adaptive integration is exact on piecewise linear max
        pts = set()
        for i in range(8):
            for j in range(i + 1, 8):
                if abs(cr[j] - cr[i]) > 1e-14:
                    z_bp = (mr[i] - mr[j]) / (cr[j] - cr[i])
                    if -12.0 < z_bp < 12.0:
                        pts.add(float(z_bp))
        val, _ = integrate.quad(
            lambda z: float(np.max(mr + cr * z)) * inv_sqrt2pi * math.exp(-0.5 * z * z),
            -12.0,
            12.0,
            points=sorted(pts),
            epsabs=1e-13,
            epsrel=1e-13,
            limit=200,
        )
        max_quad_err = max(max_quad_err, abs(kg_exact[row] - (val - float(np.max(mr)))))

    record(
        writer,
        out_path,
        "symmetry_audit",
        v_diff_v1=float((v1_a.v - v1_b.v).norm()),
        r_rel_diff_v1=float((r_v1_a - r_v1_b).norm() / r_v1_a.norm()),
        r_rel_diff_harm=float((r_harm_a - r_harm_b).norm() / r_harm_a.norm()),
        r_rel_diff_tang=float((r_tang_a - r_tang_b).norm() / r_tang_a.norm()),
        fixed_point_err_v1=float((r_v1_a @ drive - v1_a.v).norm()),
        fixed_point_err_harm=float((r_harm_a @ drive - sym_a.v).norm()),
        fixed_point_err_tang=float((r_tang_a @ drive - sym_a.v).norm()),
        rank_r_v1=int((torch.linalg.eigvalsh(r_v1_a) > 1e-9).sum()),
        rank_r_harm=int((torch.linalg.eigvalsh(r_harm_a) > 1e-9).sum()),
        rank_r_tang=int((torch.linalg.eigvalsh(r_tang_a) > 1e-9).sum()),
        kg_vs_adaptive_quad_max_abs=float(max_quad_err),
    )


def cut_bald_scores(belief):
    key, scale = belief.factors()
    p_plus_given_c = torch.where(key == -1, (1.0 + scale) / 2.0, torch.full_like(scale, 0.5))
    p_minus_given_c = 1.0 - p_plus_given_c
    w = belief.weight[:, None]
    p_plus = (w * p_plus_given_c).sum(0).clamp_min(1e-15)
    p_minus = (w * p_minus_given_c).sum(0).clamp_min(1e-15)

    def entropy(probs):
        return -(probs * probs.clamp_min(1e-15).log()).sum(0)

    h_prior = -(belief.weight * belief.weight.clamp_min(1e-15).log()).sum()
    h_post = p_plus * entropy((w * p_plus_given_c) / p_plus[None, :]) + p_minus * entropy(
        (w * p_minus_given_c) / p_minus[None, :]
    )
    return (h_prior - h_post).clamp_min(0.0)


def discrete_strong_controls(writer, out_path):
    """Exact 48-task V3/V4 benchmark with full-covariance EIG and cut-BALD controls."""
    torch.manual_seed(1)
    ids = torch.cartesian_prod(*[torch.arange(4, device="cuda") for _ in range(4)])
    modes = ("random", "variance", "direct", "cut_bald", "total_var_eig", "value", "value_variance")
    results = {m: [] for m in modes}
    for case in range(48):
        i, j, k, l = CUTS[case % 3]
        signs = torch.randn(2, 16, **DEVICE).sign()
        truth = signs[0, 4 * ids[:, i] + ids[:, j]] * signs[1, 4 * ids[:, k] + ids[:, l]]
        priority = torch.rand(65, len(ids), **DEVICE)
        for m in modes:
            belief = Belief(ids, CUTS, 4)
            available = torch.ones_like(truth, dtype=torch.bool)
            best = truth.view(-1, 4).amax(1).mean()
            rows = []
            for t in range(65):
                mean, cov, value = belief.utility(4)
                scores = mean.view(-1, 4)
                ties = scores >= scores.amax(1, keepdim=True) - 1e-12
                regret = best - ((ties * truth.view(-1, 4)).sum(1) / ties.sum(1)).mean()
                rows.append(torch.stack([regret, (mean - truth).square().mean(), belief.weight.max()]))
                diag = cov.diagonal()
                if m == "random":
                    primary = torch.zeros_like(mean)
                elif m == "variance":
                    primary = diag
                elif m == "direct":
                    primary = direct_gain(mean)
                elif m == "total_var_eig":
                    primary = torch.where(diag > 1e-12, cov.square().sum(1) / diag.clamp_min(1e-12), torch.zeros_like(diag))
                elif m == "cut_bald":
                    primary = cut_bald_scores(belief)
                else:
                    primary = value
                primary = primary.masked_fill(~available, -torch.inf)
                eligible = primary >= primary.max() - 1e-12
                if m == "value_variance":
                    sec = diag.masked_fill(~eligible, -torch.inf)
                    eligible = sec >= sec.max() - 1e-12
                elif m == "cut_bald":
                    eig = torch.where(diag > 1e-12, cov.square().sum(1) / diag.clamp_min(1e-12), torch.zeros_like(diag))
                    sec = eig.masked_fill(~eligible, -torch.inf)
                    eligible = sec >= sec.max() - 1e-12
                query = priority[t].masked_fill(~eligible, -torch.inf).argmax()
                available.scatter_(0, query.view(1), False)
                belief.condition(query, truth[query])
            results[m].append(torch.stack(rows))

    areas = {}
    for m, curves in results.items():
        data = torch.stack(curves)
        areas[m] = data[:, :64, 0].sum(1)
        for t in (16, 24, 32, 48, 64):
            regret, mse, top_p = data[:, t].mean(0).tolist()
            record(writer, out_path, f"v4plus_{m}", n=t, regret=regret, mse=mse, top_cut_prob=top_p)
        record(writer, out_path, f"v4plus_{m}_area", cumulative=float(areas[m].mean()))

    for name, ref in (
        ("value", "total_var_eig"),
        ("value", "cut_bald"),
        ("total_var_eig", "variance"),
        ("total_var_eig", "direct"),
        ("value_variance", "total_var_eig"),
    ):
        diff = areas[name] - areas[ref]
        record(
            writer,
            out_path,
            f"v4plus_{name}_minus_{ref}",
            mean=float(diff.mean()),
            paired_se=float(diff.std() / len(diff) ** 0.5),
            wins=int((diff < -1e-10).sum()),
            losses=int((diff > 1e-10).sum()),
        )


def make_continuous_tasks(g, n_tasks, decoy_bias=0.0):
    """Generate T matched continuous 64x4 tasks in R^256 (balanced across all 3 true cuts).

    When decoy_bias=0: truth is rank-1 in true cut, rank-16 in wrong cuts.
    When decoy_bias>0: adding decoy_bias * 1[action==0] yields rank-2 in true cut, rank-16 in wrong cuts.
    """
    ids = torch.cartesian_prod(*[torch.arange(4, device="cuda") for _ in range(4)])
    feats_list, truth_list, cuts_list = [], [], []
    for case in range(n_tasks):
        cut_idx = case % 3
        codebooks = [torch.linalg.qr(torch.randn(D, D, generator=g, **DEVICE))[0] * math.sqrt(D) for _ in range(4)]
        factors = [codebooks[k][ids[:, k]] for k in range(4)]
        feat = product(*factors)
        i, j, k, l = CUTS[cut_idx]
        u = torch.linalg.qr(torch.randn(D, D, generator=g, **DEVICE))[0] / math.sqrt(D)
        v = torch.linalg.qr(torch.randn(D, D, generator=g, **DEVICE))[0] / math.sqrt(D)
        truth = ((factors[i] @ u) * factors[j]).sum(1) * ((factors[k] @ v) * factors[l]).sum(1)
        if decoy_bias != 0.0:
            truth = truth + decoy_bias * (ids[:, 3] == 0).to(truth.dtype)
        feats_list.append(feat)
        truth_list.append(truth)
        cuts_list.append(cut_idx)
    return torch.stack(feats_list), torch.stack(truth_list), torch.tensor(cuts_list, device="cuda")


def run_batched_continuous_active(features, truth, true_cuts, noise, priority, mode, *, noise_std=0.25):
    """Run T continuous noisy active learning tasks in parallel on CUDA."""
    t_dim, n_pts, _ = features.shape
    noise_var = noise_std ** 2
    metric_mode = "harmonic" if "harmonic" in mode else "tangent"
    model = BatchedStructuralMixture(
        t_dim,
        SHAPE,
        CUTS,
        noise_std=noise_std,
        c_lambda=1.25,
        birth_pred_var=0.5,
        x_norm2=256.0,
        metric_scale=1.0,
        metric_mode=metric_mode,
    )
    available = torch.ones((t_dim, n_pts), dtype=torch.bool, device="cuda")
    best = truth.view(t_dim, 64, 4).amax(2).mean(1)  # [T]
    t_idx = torch.arange(t_dim, device="cuda")
    rows = []

    for step in range(65):
        mean, cov = model.mixture_moments(features)  # [T, 256], [T, 256, 256]
        cov_diag = cov.diagonal(dim1=-2, dim2=-1).clamp_min(0.0)
        scores = mean.view(t_dim, 64, 4)
        ties = scores >= scores.amax(2, keepdim=True) - 1e-12
        decision = ((ties * truth.view(t_dim, 64, 4)).sum(2) / ties.sum(2)).mean(1)
        regret = best - decision
        mse = (mean - truth).square().mean(1)
        unobs_var = (cov_diag * available).sum(1) / available.sum(1).clamp_min(1)
        true_cut_p = model.cut_probs[t_idx, true_cuts]
        rows.append(torch.stack([regret, mse, unobs_var, true_cut_p], dim=1))  # [T, 4]

        if step == 64:
            break

        if mode == "random":
            crit = torch.zeros_like(mean)
        elif mode == "unified_var":
            crit = cov_diag
        elif mode == "unified_eig":
            crit = cov.square().sum(2) / (noise_var + cov_diag)
        elif mode in ("unified_tangent_kg", "unified_harmonic_kg"):
            denom = (noise_var + cov_diag).sqrt()[:, :, None]  # [T, 256, 1]
            sig_cols = (cov / denom).view(t_dim, n_pts, 64, 4)
            mu_ctx = mean.view(t_dim, 1, 64, 4).expand(t_dim, n_pts, 64, 4)
            crit = exact_correlated_kg(mu_ctx, sig_cols).mean(dim=2)  # [T, 256]
        else:
            raise ValueError(mode)

        crit = crit.masked_fill(~available, -torch.inf)
        eligible = crit >= crit.amax(1, keepdim=True) - 1e-12
        query = priority[:, step, :].masked_fill(~eligible, -torch.inf).argmax(dim=1)  # [T]
        available[t_idx, query] = False

        x_q = features[t_idx, query].unsqueeze(1)                         # [T, 1, 256]
        y_q = (truth[t_idx, query] + noise[:, step]).unsqueeze(1)         # [T, 1]
        model.observe_and_update(x_q, y_q, dr_iters=32)

    return torch.stack(rows, dim=1)  # [T, 65, 4]


def continuous_unification(writer, out_path):
    """24-task noisy continuous active decision acquisition (sigma=0.25, n=0..64)."""
    g = torch.Generator(device="cuda").manual_seed(101)
    n_tasks = 24
    noise_std = 0.25
    features, truth, true_cuts = make_continuous_tasks(g, n_tasks, decoy_bias=0.0)
    noise = noise_std * torch.randn(n_tasks, 65, generator=g, **DEVICE)
    priority = torch.rand(n_tasks, 65, 256, generator=g, **DEVICE)

    modes = ("random", "unified_var", "unified_eig", "unified_harmonic_kg", "unified_tangent_kg")
    areas = {}
    for m in modes:
        data = run_batched_continuous_active(features, truth, true_cuts, noise, priority, m, noise_std=noise_std)
        areas[m] = data[:, :64, 0].sum(1)  # [T]
        for t in (16, 32, 48, 64):
            reg, mse, uvar, tp = data[:, t].mean(0).tolist()
            record(writer, out_path, f"cont_{m}", n=t, regret=reg, mse=mse, unobs_var=uvar, true_cut_prob=tp)
        record(writer, out_path, f"cont_{m}_area", cumulative=float(areas[m].mean()), se=float(areas[m].std() / n_tasks**0.5))

    for name, ref in (
        ("unified_tangent_kg", "random"),
        ("unified_tangent_kg", "unified_var"),
        ("unified_tangent_kg", "unified_eig"),
        ("unified_tangent_kg", "unified_harmonic_kg"),
        ("unified_eig", "unified_var"),
    ):
        diff = areas[name] - areas[ref]
        record(
            writer,
            out_path,
            f"cont_{name}_minus_{ref}",
            mean=float(diff.mean()),
            paired_se=float(diff.std() / n_tasks**0.5),
            wins=int((diff < -1e-10).sum()),
            losses=int((diff > 1e-10).sum()),
        )


def hard_online_bandit(writer, out_path):
    """24-task online contextual bandit with decoy arm (decoy_bias=0.35, warmup=8, batch=4, H=192)."""
    g = torch.Generator(device="cuda").manual_seed(202)
    n_tasks = 24
    noise_std = 0.25
    noise_var = noise_std ** 2
    horizon, warmup, batch = 192, 8, 4

    features, truth, true_cuts = make_continuous_tasks(g, n_tasks, decoy_bias=0.35)
    ctx_seq = torch.randint(64, (n_tasks, horizon), generator=g, device="cuda")
    warm_arms = torch.randint(4, (n_tasks, warmup), generator=g, device="cuda")
    obs_noise = noise_std * torch.randn(n_tasks, horizon, 4, generator=g, **DEVICE)

    feat_ctx = features.view(n_tasks, 64, 4, 256)
    truth_ctx = truth.view(n_tasks, 64, 4)
    t_idx = torch.arange(n_tasks, device="cuda")
    b_idx = torch.arange(batch, device="cuda")

    modes = ("unified_greedy", "unified_var_ucb", "unified_eig_online", "unified_harmonic_kg", "unified_tangent_kg")
    regrets = {}

    for mode in modes:
        metric_mode = "harmonic" if "harmonic" in mode else "tangent"
        model = BatchedStructuralMixture(
            n_tasks,
            SHAPE,
            CUTS,
            noise_std=noise_std,
            c_lambda=1.25,
            birth_pred_var=0.5,
            x_norm2=256.0,
            metric_scale=1.0,
            metric_mode=metric_mode,
        )
        cum_regret = torch.zeros(n_tasks, **DEVICE)

        for start in range(0, horizon, batch):
            ctxs = ctx_seq[:, start : start + batch]                           # [T, B]
            b_feat = feat_ctx[t_idx[:, None], ctxs]                            # [T, B, 4, 256]
            b_truth = truth_ctx[t_idx[:, None], ctxs]                          # [T, B, 4]

            if start < warmup:
                chosen = warm_arms[:, start : start + batch]                   # [T, B]
            else:
                all_mean, all_cov = model.mixture_moments(features)            # [T, 256], [T, 256, 256]
                all_diag = all_cov.diagonal(dim1=-2, dim2=-1).clamp_min(0.0)   # [T, 256]
                cand_idx = (ctxs[:, :, None] * 4 + torch.arange(4, device="cuda")[None, None, :]).reshape(n_tasks, batch * 4)
                c_mean = all_mean.gather(1, cand_idx)                          # [T, B*4]
                c_diag = all_diag.gather(1, cand_idx)                          # [T, B*4]

                if mode == "unified_greedy":
                    score = c_mean
                elif mode == "unified_var_ucb":
                    beta = math.sqrt(2.0 * math.log(max(model.n, 2)))
                    score = c_mean + beta * c_diag.sqrt()
                elif mode == "unified_eig_online":
                    # Mean + horizon-scaled full-cov expected MSE reduction root
                    c_rows = all_cov.gather(1, cand_idx[:, :, None].expand(-1, -1, 256))  # [T, B*4, 256]
                    eig = c_rows.square().mean(dim=2) / (noise_var + c_diag)              # [T, B*4]
                    beta = math.sqrt(2.0 * math.log(max(model.n, 2)))
                    score = c_mean + beta * eig.sqrt()
                else:
                    # Principled Ryzhov-Powell-Frazier online KG: mean + rem_decisions * KG
                    # Scale by remaining batches (rem / batch) since each batch acts on B parallel contexts
                    rem_steps = max(0.0, float(horizon - start - batch) / batch)
                    c_rows = all_cov.gather(1, cand_idx[:, :, None].expand(-1, -1, 256))  # [T, B*4, 256]
                    sig_cols = (c_rows / (noise_var + c_diag).sqrt()[:, :, None]).view(n_tasks, batch * 4, 64, 4)
                    mu_ctx = all_mean.view(n_tasks, 1, 64, 4).expand(n_tasks, batch * 4, 64, 4)
                    kg = exact_correlated_kg(mu_ctx, sig_cols).mean(dim=2)                # [T, B*4]
                    score = c_mean + rem_steps * kg
                chosen = score.view(n_tasks, batch, 4).argmax(dim=2)           # [T, B]

            step_reg = (b_truth.amax(2) - b_truth[t_idx[:, None], b_idx[None, :], chosen]).sum(dim=1)
            cum_regret = cum_regret + step_reg

            x_obs = b_feat[t_idx[:, None], b_idx[None, :], chosen]             # [T, B, 256]
            y_obs = b_truth[t_idx[:, None], b_idx[None, :], chosen] + obs_noise[
                t_idx[:, None], start + b_idx[None, :], chosen
            ]
            model.observe_and_update(x_obs, y_obs, dr_iters=32)

        regrets[mode] = cum_regret
        record(
            writer,
            out_path,
            f"bandit_{mode}",
            mean_regret=float(cum_regret.mean()),
            se=float(cum_regret.std() / n_tasks**0.5),
            final_true_cut_prob=float(model.cut_probs[t_idx, true_cuts].mean()),
        )

    for ref in ("unified_greedy", "unified_var_ucb", "unified_eig_online", "unified_harmonic_kg"):
        diff = regrets["unified_tangent_kg"] - regrets[ref]
        record(
            writer,
            out_path,
            f"bandit_tangent_kg_minus_{ref}",
            mean=float(diff.mean()),
            paired_se=float(diff.std() / n_tasks**0.5),
            wins=int((diff < -1e-10).sum()),
            losses=int((diff > 1e-10).sum()),
        )


if __name__ == "__main__":
    t0 = time.perf_counter()
    torch.manual_seed(1)
    run_dir = Path(f"runs/Circuit__circuit_equilibrium_v5b__1__{int(time.time())}")
    out_path = Path("research/circuit_equilibrium/results/v5b.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    with SummaryWriter(str(run_dir)) as writer, torch.no_grad():
        symmetry_audit(writer, out_path)
        discrete_strong_controls(writer, out_path)
        continuous_unification(writer, out_path)
        hard_online_bandit(writer, out_path)
        record(writer, out_path, "timing", total_seconds=float(time.perf_counter() - t0))
