"""V5 study: symmetric bilateral geometry, V4 strong controls, and continuous-noisy unification.

Three experiments run in one seed-1 CUDA float64 script:
1. symmetry_audit: Proves V1's asymmetric R changes dramatically under swapping cut halves
   while SymmetricCircuit's harmonic R_sym is invariant and preserves R_sym h = v.
   Also verifies exact_correlated_kg against high-order Gauss-Hermite quadrature.
2. discrete_strong_controls: Completes V4 on Codex's exact 48 discrete tasks by adding
   full-covariance expected total MSE reduction (total_var_eig) and exact structural
   entropy reduction (cut_bald) alongside value, direct, variance, and random.
3. continuous_unification: Bridges V1 and V3 in continuous noisy space (sigma = 0.25)
   on both (a) 24-task noisy active decision acquisition from n=0 and (b) 12-task online
   contextual bandit with a decoy arm where greedy gets trapped.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from belief_v3 import Belief
from equilibrium_v1 import Circuit
from study_v1 import CUTS, D, DEVICE, SHAPE, product
from study_v4 import direct_gain
from unified_v5 import ContinuousStructuralMixture, SymmetricCircuit, exact_correlated_kg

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
    """Verify cut-swap invariance of SymmetricCircuit vs V1's asymmetric flaw, and exact KG."""
    g = torch.Generator(device="cuda").manual_seed(1)
    stream = torch.randn(900, D, generator=g, **DEVICE).sign()
    a, b, c, d = [stream[31 - lag : 900 - lag] for lag in (0, 1, 7, 31)]
    u, v = [torch.linalg.qr(torch.randn(D, D, generator=g, **DEVICE))[0] / math.sqrt(D) for _ in range(2)]
    truth = ((a @ u) * c).sum(1) * ((b @ v) * d).sum(1)
    x = product(a, b, c, d)[:512]
    y = truth[:512] + 0.1 * torch.randn(512, generator=g, **DEVICE)

    v1_a = Circuit(SHAPE, CUTS, 0.04)
    v1_b = Circuit(SHAPE, SWAPPED_CUTS, 0.04)
    sym_a = SymmetricCircuit(SHAPE, CUTS, 0.04)
    sym_b = SymmetricCircuit(SHAPE, SWAPPED_CUTS, 0.04)
    for m in (v1_a, v1_b, sym_a, sym_b):
        m.observe(x, y)
        m.settle(tolerance=1e-10, limit=4096)

    r_v1_a, r_v1_b = v1_a.susceptibility(), v1_b.susceptibility()
    r_sym_a, r_sym_b = sym_a.susceptibility(), sym_b.susceptibility()
    drive = sym_a.drive / sym_a.n

    # Verify exact_correlated_kg against 31-point Gauss-Hermite quadrature.
    mu_test = torch.randn(256, 8, generator=g, **DEVICE)
    c_test = 0.5 * torch.randn(256, 8, generator=g, **DEVICE)
    kg_exact = exact_correlated_kg(mu_test, c_test)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
    gh_z = torch.as_tensor(gh_x * math.sqrt(2.0), **DEVICE)
    gh_p = torch.as_tensor(gh_w / math.sqrt(math.pi), **DEVICE)
    kg_gh = ((mu_test[:, :, None] + c_test[:, :, None] * gh_z[None, None, :]).amax(1) @ gh_p) - mu_test.amax(1)

    record(
        writer,
        out_path,
        "symmetry_audit",
        v_diff_v1=float((v1_a.v - v1_b.v).norm()),
        v_diff_sym=float((sym_a.v - sym_b.v).norm()),
        r_frob_diff_v1=float((r_v1_a - r_v1_b).norm()),
        r_rel_diff_v1=float((r_v1_a - r_v1_b).norm() / r_v1_a.norm()),
        r_frob_diff_sym=float((r_sym_a - r_sym_b).norm()),
        r_rel_diff_sym=float((r_sym_a - r_sym_b).norm() / r_sym_a.norm()),
        fixed_point_err_v1=float((r_v1_a @ drive - v1_a.v).norm()),
        fixed_point_err_sym=float((r_sym_a @ drive - sym_a.v).norm()),
        rank_r_v1=int((torch.linalg.eigvalsh(r_v1_a) > 1e-9).sum()),
        rank_r_sym=int((torch.linalg.eigvalsh(r_sym_a) > 1e-9).sum()),
        kg_vs_gh31_max_abs=float((kg_exact - kg_gh).abs().max()),
    )


def cut_bald_scores(belief):
    """Exact expected Shannon entropy reduction of p(cut | D) for every candidate binary query."""
    key, scale = belief.factors()
    # Per-cut probability of observing +1 at each query q:
    # If key == -1, outcome is deterministic (scale in {-1,+1}); else 0.5.
    p_plus_given_c = torch.where(key == -1, (1.0 + scale) / 2.0, torch.full_like(scale, 0.5))  # [C, N]
    p_minus_given_c = 1.0 - p_plus_given_c
    w = belief.weight[:, None]  # [C, 1]
    p_plus = (w * p_plus_given_c).sum(0).clamp_min(1e-15)    # [N]
    p_minus = (w * p_minus_given_c).sum(0).clamp_min(1e-15)  # [N]

    def entropy(probs):
        p = probs.clamp_min(1e-15)
        return -(probs * p.log()).sum(0)

    h_prior = -(belief.weight * belief.weight.clamp_min(1e-15).log()).sum()
    post_plus = (w * p_plus_given_c) / p_plus[None, :]
    post_minus = (w * p_minus_given_c) / p_minus[None, :]
    h_post = p_plus * entropy(post_plus) + p_minus * entropy(post_minus)
    return (h_prior - h_post).clamp_min(0.0)


def discrete_episode(ids, truth, priority, mode):
    belief = Belief(ids, CUTS, 4)
    available = torch.ones_like(truth, dtype=torch.bool)
    best = truth.view(-1, 4).amax(1).mean()
    rows = []
    for t in range(65):
        mean, cov, value = belief.utility(4)
        scores = mean.view(-1, 4)
        ties = scores >= scores.amax(1, keepdim=True) - 1e-12
        regret = best - ((ties * truth.view(-1, 4)).sum(1) / ties.sum(1)).mean()
        mse = (mean - truth).square().mean()
        rows.append(torch.stack([regret, mse, belief.weight.max()]))

        diag = cov.diagonal()
        if mode == "random":
            primary = torch.zeros_like(mean)
        elif mode == "variance":
            primary = diag
        elif mode == "direct":
            primary = direct_gain(mean)
        elif mode == "total_var_eig":
            # Exact expected total MSE reduction for binary Q: sum_{q'} Cov(q, q')^2 / Var(q)
            primary = torch.where(diag > 1e-12, cov.square().sum(1) / diag.clamp_min(1e-12), torch.zeros_like(diag))
        elif mode == "cut_bald":
            primary = cut_bald_scores(belief)
        elif mode in ("value", "value_variance"):
            primary = value
        else:
            raise ValueError(mode)

        primary = primary.masked_fill(~available, -torch.inf)
        eligible = primary >= primary.max() - 1e-12
        if mode == "value_variance":
            secondary = diag.masked_fill(~eligible, -torch.inf)
            eligible = secondary >= secondary.max() - 1e-12
        elif mode == "cut_bald":
            # Once cut is identified (BALD == 0 everywhere), break ties with total_var_eig
            # so cut_bald doesn't degenerate to random after cut discovery!
            eig = torch.where(diag > 1e-12, cov.square().sum(1) / diag.clamp_min(1e-12), torch.zeros_like(diag))
            secondary = eig.masked_fill(~eligible, -torch.inf)
            eligible = secondary >= secondary.max() - 1e-12

        query = priority[t].masked_fill(~eligible, -torch.inf).argmax()
        available.scatter_(0, query.view(1), False)
        belief.condition(query, truth[query])
    return torch.stack(rows)


def discrete_strong_controls(writer, out_path):
    """Exact 48-task V3/V4 benchmark with strong full-covariance baselines added."""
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
            results[m].append(discrete_episode(ids, truth, priority, m))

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


def make_continuous_table(g, cut_idx, decoy_bias=0.0):
    """64 contexts x 4 actions in R^256 with planted rank-1 interaction in cut_idx."""
    # 4 discrete normalized basis vectors per factor -> 256 points, continuous linear features
    # Use random orthogonal 4x4 factor codebooks so features are continuous & full-rank.
    codebooks = [torch.linalg.qr(torch.randn(D, D, generator=g, **DEVICE))[0] * math.sqrt(D) for _ in range(4)]
    ids = torch.cartesian_prod(*[torch.arange(4, device="cuda") for _ in range(4)])
    factors = [codebooks[k][ids[:, k]] for k in range(4)]
    features = product(*factors)  # [256, 256], rows have norm 16
    # Normalize feature rows to unit scale per coordinate (norm = sqrt(256) / 16 = 1 -> scale to unit norm? Keep ~O(1) target!)
    i, j, k, l = CUTS[cut_idx]
    u = torch.linalg.qr(torch.randn(D, D, generator=g, **DEVICE))[0] / math.sqrt(D)
    v = torch.linalg.qr(torch.randn(D, D, generator=g, **DEVICE))[0] / math.sqrt(D)
    truth = ((factors[i] @ u) * factors[j]).sum(1) * ((factors[k] @ v) * factors[l]).sum(1)
    if decoy_bias != 0.0:
        # Action 0 (ids[:, 3] == 0) gets a constant decoy bonus; optimal action still varies by context.
        truth = truth + decoy_bias * (ids[:, 3] == 0).to(truth.dtype)
    return features, truth


def continuous_active_episode(features, truth, noise, priority, mode, noise_std=0.25):
    """Active decision acquisition in continuous noisy space (64 queries from n=0)."""
    noise_var = noise_std ** 2
    n_pts = len(truth)
    available = torch.ones(n_pts, dtype=torch.bool, device="cuda")
    best = truth.view(-1, 4).amax(1).mean()
    rows = []

    use_v1 = mode.startswith("v1_")
    if use_v1:
        cuts = SWAPPED_CUTS if "swapped" in mode else CUTS
        model = Circuit(SHAPE, cuts, 0.04)
    else:
        model = ContinuousStructuralMixture(SHAPE, CUTS, cost=0.04, noise_std=noise_std, birth_var=0.02, metric_scale=1.0)

    for t in range(65):
        if use_v1:
            if model.n == 0:
                mean = torch.zeros_like(truth)
                cov_diag = torch.ones_like(truth)
                top_p = 1.0 / 3.0
            else:
                mean = model.predict(features)
                resp = model.susceptibility()
                cov_diag = ((features @ resp) * features).sum(1).clamp_min(0.0)
                top_p = float(model.mass.sum(1).max() / model.mass.sum().clamp_min(1e-12))
        else:
            mean, cov = model.mixture_moments(features)
            cov_diag = cov.diagonal().clamp_min(0.0)
            top_p = float(model.cut_probs.max())

        scores = mean.view(-1, 4)
        ties = scores >= scores.amax(1, keepdim=True) - 1e-12
        regret = best - ((ties * truth.view(-1, 4)).sum(1) / ties.sum(1)).mean()
        mse = (mean - truth).square().mean()
        rows.append(torch.stack([regret, mse, torch.tensor(top_p, **DEVICE)]))

        if t == 64:
            break

        if mode == "random":
            crit = torch.zeros_like(mean)
        elif mode in ("v1_asym_var", "v1_swapped_var", "unified_var"):
            crit = cov_diag
        elif mode == "unified_eig":
            # Full-covariance expected total MSE reduction: sum_{q'} Cov(q, q')^2 / (sigma^2 + Var(q))
            crit = cov.square().sum(1) / (noise_var + cov_diag)
        elif mode == "unified_kg":
            # Exact continuous correlated Knowledge Gradient across all 64 contexts x 4 actions!
            # sig_cols[q, ctx, arm] = Cov(q, (ctx, arm)) / sqrt(sigma^2 + Var(q))
            denom = (noise_var + cov_diag).sqrt()[:, None]
            sig_cols = (cov / denom).view(n_pts, 64, 4)
            mu_ctx = mean.view(1, 64, 4).expand(n_pts, 64, 4)
            crit = exact_correlated_kg(mu_ctx, sig_cols).mean(dim=1)
        else:
            raise ValueError(mode)

        crit = crit.masked_fill(~available, -torch.inf)
        eligible = crit >= crit.max() - 1e-12
        query = priority[t].masked_fill(~eligible, -torch.inf).argmax()
        available.scatter_(0, query.view(1), False)
        x_q = features[query : query + 1]
        y_q = (truth[query] + noise[t]).reshape(1)
        if use_v1:
            model.observe(x_q, y_q)
            model.settle(tolerance=1e-5, limit=128)
        else:
            model.observe_and_update(x_q, y_q, tolerance=1e-5, limit=128)

    return torch.stack(rows)


def continuous_unification(writer, out_path):
    """24-task noisy continuous active decision acquisition (bridges V1 and V3)."""
    g = torch.Generator(device="cuda").manual_seed(101)
    noise_std = 0.25
    modes = ("random", "v1_asym_var", "v1_swapped_var", "unified_var", "unified_eig", "unified_kg")
    results = {m: [] for m in modes}
    n_tasks = 24
    for case in range(n_tasks):
        features, truth = make_continuous_table(g, case % 3)
        noise = noise_std * torch.randn(65, generator=g, **DEVICE)
        priority = torch.rand(65, len(truth), generator=g, **DEVICE)
        for m in modes:
            results[m].append(continuous_active_episode(features, truth, noise, priority, m, noise_std=noise_std))

    areas = {}
    for m, curves in results.items():
        data = torch.stack(curves)
        areas[m] = data[:, :64, 0].sum(1)
        for t in (16, 32, 48, 64):
            regret, mse, top_p = data[:, t].mean(0).tolist()
            record(writer, out_path, f"cont_{m}", n=t, regret=regret, mse=mse, top_cut_prob=top_p)
        record(writer, out_path, f"cont_{m}_area", cumulative=float(areas[m].mean()))

    for name, ref in (
        ("unified_kg", "random"),
        ("unified_kg", "v1_asym_var"),
        ("unified_kg", "v1_swapped_var"),
        ("unified_kg", "unified_var"),
        ("unified_kg", "unified_eig"),
        ("v1_asym_var", "v1_swapped_var"),
    ):
        diff = areas[name] - areas[ref]
        record(
            writer,
            out_path,
            f"cont_{name}_minus_{ref}",
            mean=float(diff.mean()),
            paired_se=float(diff.std() / len(diff) ** 0.5),
            wins=int((diff < -1e-10).sum()),
            losses=int((diff > 1e-10).sum()),
        )


def hard_online_bandit(writer, out_path):
    """Online contextual bandit with tiny warmup & decoy arm where greedy gets trapped."""
    g = torch.Generator(device="cuda").manual_seed(202)
    noise_std = 0.25
    noise_var = noise_std ** 2
    n_tasks = 12
    horizon = 256
    warmup = 8
    batch = 8
    modes = ("greedy", "v1_adaptive", "v1_birth", "unified_greedy", "unified_var_ucb", "unified_kg")
    regrets = {m: [] for m in modes}

    for case in range(n_tasks):
        features, truth = make_continuous_table(g, case % 3, decoy_bias=0.35)
        ctx_seq = torch.randint(64, (horizon,), generator=g, device="cuda")
        warm_arms = torch.randint(4, (warmup,), generator=g, device="cuda")
        obs_noise = noise_std * torch.randn(horizon, 4, generator=g, **DEVICE)

        feat_ctx = features.view(64, 4, -1)
        truth_ctx = truth.view(64, 4)

        for mode in modes:
            is_v1 = mode in ("greedy", "v1_adaptive", "v1_birth")
            if is_v1:
                model = Circuit(SHAPE, CUTS, 0.04)
            else:
                model = ContinuousStructuralMixture(
                    SHAPE, CUTS, cost=0.04, noise_std=noise_std, birth_var=0.02, metric_scale=1.0
                )

            cum_regret = 0.0
            for start in range(0, horizon, batch):
                ctxs = ctx_seq[start : start + batch]
                b_feat = feat_ctx[ctxs]  # [B, 4, 256]
                b_truth = truth_ctx[ctxs]
                if start < warmup:
                    chosen = warm_arms[start : start + batch]
                elif is_v1:
                    flat = b_feat.reshape(-1, 256)
                    score = model.predict(flat)
                    if mode == "v1_adaptive":
                        resp = model.susceptibility()
                        var = ((flat @ resp) * flat).sum(1).clamp_min(0.0) / model.n
                        score = score + 0.5 * var.sqrt()
                    elif mode == "v1_birth":
                        from study_v1 import optimistic_gain
                        score = score + optimistic_gain(model, flat, model.susceptibility(), 0.125 / model.n)
                    chosen = score.view(batch, 4).argmax(1)
                else:
                    # Online decision: score each arm of the current context via mean + remaining_horizon * KG
                    flat = b_feat.reshape(-1, 256)
                    if mode == "unified_greedy":
                        score = model.predict(flat).view(batch, 4)
                    elif mode == "unified_var_ucb":
                        mean_b, cov_b = model.mixture_moments(flat)
                        score = (mean_b + 1.0 * cov_b.diagonal().clamp_min(0.0).sqrt()).view(batch, 4)
                    else:
                        # Compute exact cross-context KG against all 64 contexts!
                        all_mean, all_cov = model.mixture_moments(features)
                        rem = max(1, horizon - start - batch)
                        # Effective horizon discount (capped so exploration stays well-calibrated)
                        h_eff = min(float(rem), 32.0)
                        cand_idx = ctxs[:, None] * 4 + torch.arange(4, device="cuda")[None, :]  # [B, 4]
                        flat_idx = cand_idx.reshape(-1)
                        c_rows = all_cov[flat_idx]  # [B*4, 256]
                        c_diag = all_cov.diagonal()[flat_idx].clamp_min(0.0)
                        sig_cols = (c_rows / (noise_var + c_diag).sqrt()[:, None]).view(batch * 4, 64, 4)
                        mu_ctx = all_mean.view(1, 64, 4).expand(batch * 4, 64, 4)
                        kg = exact_correlated_kg(mu_ctx, sig_cols).mean(dim=1)
                        score = (all_mean[flat_idx] + h_eff * kg).view(batch, 4)
                    chosen = score.argmax(1)

                step_reg = (b_truth.amax(1) - b_truth[torch.arange(batch, device="cuda"), chosen]).sum()
                cum_regret += float(step_reg)
                x_obs = b_feat[torch.arange(batch, device="cuda"), chosen]
                y_obs = b_truth[torch.arange(batch, device="cuda"), chosen] + obs_noise[
                    torch.arange(start, start + batch, device="cuda"), chosen
                ]
                if is_v1:
                    model.observe(x_obs, y_obs)
                    model.settle(tolerance=1e-5, limit=256)
                else:
                    model.observe_and_update(x_obs, y_obs, tolerance=1e-5, limit=256)

            regrets[mode].append(cum_regret)

    t_reg = {m: torch.tensor(v, **DEVICE) for m, v in regrets.items()}
    for m, vals in t_reg.items():
        record(writer, out_path, f"bandit_{m}", mean_regret=float(vals.mean()), se=float(vals.std() / len(vals) ** 0.5))
    for ref in ("greedy", "v1_adaptive", "v1_birth", "unified_greedy", "unified_var_ucb"):
        diff = t_reg["unified_kg"] - t_reg[ref]
        record(
            writer,
            out_path,
            f"bandit_unified_kg_minus_{ref}",
            mean=float(diff.mean()),
            paired_se=float(diff.std() / len(diff) ** 0.5),
            wins=int((diff < -1e-10).sum()),
            losses=int((diff > 1e-10).sum()),
        )


if __name__ == "__main__":
    torch.manual_seed(1)
    run_dir = Path(f"runs/Circuit__circuit_equilibrium_v5__1__{int(time.time())}")
    out_path = Path("research/circuit_equilibrium/results/v5.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    with SummaryWriter(str(run_dir)) as writer, torch.no_grad():
        symmetry_audit(writer, out_path)
        discrete_strong_controls(writer, out_path)
        continuous_unification(writer, out_path)
        hard_online_bandit(writer, out_path)
