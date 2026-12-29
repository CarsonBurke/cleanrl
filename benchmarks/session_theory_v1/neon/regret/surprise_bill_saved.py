"""Measure the one-turn surprise bill (SurpriseBill.lean, item 17) on saved HalfCheetah lives.

For held-out lived episodes strictly AFTER each checkpoint e in {5, 10, 15, 19, 29, 39, 49},
at each lived turn t in 0..999:
  miss_t  = (s_{t+1} - s_hat_{t+1},  r_t - r_hat_t)   from a causal one-turn body fit on ep 0..e
  worth_t = (r_t - r_hat_t) + V(s_{t+1}) - V(s_hat_{t+1})   (one-turn reads only; nothing walked)

Framing (REGRET_LINE.md item 17, Lead 50a4984d):
  - (a) signed sum vs (c) root sum of squares measures how well the learnt one-turn law and critic
    judge the LIVED way (cancellation on the lived way does NOT imply small eps in the regret bill).
  - (b) sum of absolute values and (d) worst-1% concentration measure how strongly pay after hangs
    on one turn without cancellation.
  - (e) trajectory across ep 5..49 (N = 6k..50k rows) measures how fast (b) and (b)/return fall.

Trap controls:
  1. Critic error & flatness: V_saved (checkpoint WorthNet) vs causal finite-horizon V_mc(s, 999-t)
     at all 7 checkpoints; plus saved V_tape, V_new1, V_new2 (how_unsure/{natural,old}.pt) at ep 49
     with exact cross-critic shared-signal decomposition corr(dV_new1, dV_new2).
  2. Body quality: causal WideReluRF(23, 1536) ridge (`body_rf`) and linear ridge (`body_lin`) at
     all 7 checkpoints, compared at ep 49 against the saved 2x512 LayerNorm+SiLU MLP (`body_mlp`).
  3. Episode end at t = 1,000: compare endless-life V_saved against finite-horizon V_mc(s, 999-t)
     (V_mc(s, 0) = 0), and split per-turn |dV_t| on t < 900 vs t >= 900.

Saved lived rows and saved checkpoints only; no simulator, no world-model rollouts, no act chosen.
"""
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet, make_mlp  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME = "/var/tmp/oab/lead"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CKPTS = (5, 10, 15, 19, 29, 39, 49)
LAM_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4)
BODY_RF_DIM = 1536
VMC_RF_DIM = 512
MC_DRAWS = 16  # 8 antithetic pairs, shared identically between s_{t+1} and s_hat_{t+1}
EVAL_EPS = 3   # held-out episodes e+1 .. e+3 strictly after checkpoint e

STUCK_LIVES = [
    "one_life_neural_v5_lives_v5_g99_nudge2_s1_std0.1",
    "one_life_windows_v5_windows_v5_carry0_n0_s1_std0.1",
    "one_life_windows_v5_windows_v5_carry0_n1_s1_std0.1",
    "one_life_windows_v5_windows_v5_carry0_n2_s1_std0.1",
    "one_life_windows_v5_windows_v5_carry0_n3_s1_std0.1",
    "one_life_windows_v5_windows_v5_carry1_n0_s1_std0.1",
    "one_life_windows_v5_windows_v5_carry1_n3_s1_std0.1",
]


# ---------------------------------------------------------------------------
# Fast fixed 2-layer wide ReLU + linear random feature map
# ---------------------------------------------------------------------------
class WideReluRF:
    def __init__(self, in_dim: int, total_dim: int, seed: int):
        g = torch.Generator(device="cpu").manual_seed(seed)
        rf_dim = total_dim - in_dim - 1
        assert rf_dim > 0
        self.W1 = (torch.randn(in_dim, rf_dim, generator=g) / math.sqrt(in_dim)).to(DEV)
        self.b1 = (torch.randn(rf_dim, generator=g) * 0.5).to(DEV)
        self.W2 = (torch.randn(rf_dim, rf_dim, generator=g) / math.sqrt(rf_dim)).to(DEV)
        self.b2 = (torch.randn(rf_dim, generator=g) * 0.5).to(DEV)
        self.scale = math.sqrt(2.0 / rf_dim)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        h1 = torch.relu(x @ self.W1 + self.b1)
        h2 = torch.relu(h1 @ self.W2 + self.b2) * self.scale
        ones = torch.ones((len(x), 1), device=x.device, dtype=x.dtype)
        return torch.cat((x * (1.0 / math.sqrt(x.shape[1])), ones * 0.5, h2), dim=1)


# ---------------------------------------------------------------------------
# Fast Gram accumulation (chunked FP32 matmul -> FP64 accumulator) + FP64 Cholesky
# ---------------------------------------------------------------------------
@torch.no_grad()
def gram_and_rhs(Phi: torch.Tensor, Y: torch.Tensor, chunk: int = 8192) -> tuple[torch.Tensor, torch.Tensor]:
    """Centered IEEE-FP32 chunked matmul + exact FP64 mean restoration (fast & <2e-5 accurate)."""
    D = Phi.shape[1]
    K = Y.shape[1]
    G = torch.zeros((D, D), device=Phi.device, dtype=torch.float64)
    B = torch.zeros((D, K), device=Phi.device, dtype=torch.float64)
    for i in range(0, len(Phi), chunk):
        p = Phi[i : i + chunk]
        y = Y[i : i + chunk]
        m = len(p)
        mp = p.double().mean(dim=0)
        my = y.double().mean(dim=0)
        pc = (p.double() - mp).float()
        yc = (y.double() - my).float()
        G.add_((pc.mT @ pc).double())
        G.add_(torch.outer(mp, mp), alpha=float(m))
        B.add_((pc.mT @ yc).double())
        B.add_(torch.outer(mp, my), alpha=float(m))
    return G, B


@torch.no_grad()
def solve_ridge_chol(G: torch.Tensor, B: torch.Tensor, lam: float) -> torch.Tensor:
    G_reg = G.clone()
    G_reg.diagonal().add_(lam)
    L = torch.linalg.cholesky(G_reg)
    return torch.cholesky_solve(B, L).float()


@torch.no_grad()
def solve_ridge_chol_batch(G: torch.Tensor, B: torch.Tensor, lams: list[float]) -> torch.Tensor:
    """Solve (G + lam_i I) W_i = B for all lambdas in one batched FP64 Cholesky call."""
    nL = len(lams)
    D = G.shape[0]
    G_batch = G.unsqueeze(0).expand(nL, D, D).clone()
    lam_t = torch.tensor(lams, device=G.device, dtype=torch.float64)[:, None]
    G_batch.diagonal(dim1=-2, dim2=-1).add_(lam_t)
    L = torch.linalg.cholesky(G_batch)
    B_batch = B.unsqueeze(0).expand(nL, D, B.shape[1])
    return torch.cholesky_solve(B_batch, L).float()  # (nL, D, K)


@torch.no_grad()
def fit_causal_ridge_per_col(
    Phi_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    Phi_val: torch.Tensor,
    Y_val: torch.Tensor,
    lam_grid: tuple[float, ...] = LAM_GRID,
) -> tuple[torch.Tensor, list[float]]:
    """Select per-output lambda strictly on validation slice (batched, 1 sync), then refit on tr+val."""
    G_tr, B_tr = gram_and_rhs(Phi_tr, Y_tr)
    G_val, B_val = gram_and_rhs(Phi_val, Y_val)
    W_all = solve_ridge_chol_batch(G_tr, B_tr, list(lam_grid))  # (nL, D, K)
    pred_val = torch.einsum("nd,ldk->lnk", Phi_val, W_all)      # (nL, N_val, K)
    mses = (pred_val - Y_val.unsqueeze(0)).square().mean(dim=1) # (nL, K)
    best_idx = mses.argmin(dim=0).cpu().tolist()
    best_lam = [lam_grid[i] for i in best_idx]

    uniq_lams = sorted(set(best_lam))
    G_full = G_tr + G_val
    B_full = B_tr + B_val
    W_uniq = solve_ridge_chol_batch(G_full, B_full, uniq_lams)  # (U, D, K)
    lam_to_u = {l: u for u, l in enumerate(uniq_lams)}
    col_u = torch.tensor([lam_to_u[l] for l in best_lam], device=Phi_tr.device, dtype=torch.long)
    col_k = torch.arange(Y_tr.shape[1], device=Phi_tr.device, dtype=torch.long)
    W_out = W_uniq[col_u, :, col_k].mT.contiguous()  # (D, K)
    return W_out, best_lam


# ---------------------------------------------------------------------------
# Causal finite-horizon critic V_mc(s, h) features (h = turns remaining in 1..1000)
# ---------------------------------------------------------------------------
@torch.no_grad()
def vmc_features(s_norm: torch.Tensor, h_rem: torch.Tensor, v_rf: WideReluRF) -> torch.Tensor:
    u = (h_rem / 1000.0).unsqueeze(-1)
    inp = torch.cat((s_norm, 2.0 * u - 1.0), dim=-1)
    return torch.cat((v_rf(inp), u * s_norm), dim=-1)


@torch.no_grad()
def eval_vmc(
    s_raw: torch.Tensor,
    h_rem: torch.Tensor,
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    v_rf: WideReluRF,
    W_v: torch.Tensor,
    g_mean: float,
    g_std: float,
) -> torch.Tensor:
    s_norm = ((s_raw - obs_mean) / obs_std).clamp(-10.0, 10.0)
    phi = vmc_features(s_norm, h_rem, v_rf)
    val = (phi @ W_v).squeeze(-1) * g_std + g_mean
    return torch.where(h_rem > 0, val, torch.zeros_like(val))


# ---------------------------------------------------------------------------
# WorthNet evaluation with fixed antithetic common random numbers
# ---------------------------------------------------------------------------
@torch.no_grad()
def make_antithetic_z(n_draws: int = MC_DRAWS, seed: int = 42) -> torch.Tensor:
    assert n_draws % 2 == 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    half = torch.randn(n_draws // 2, 6, generator=g)
    return torch.cat((half, -half), dim=0).to(DEV)


@torch.no_grad()
def eval_worth_v(
    s_raw: torch.Tensor,
    actor_net: nn.Module,
    worth_net: nn.Module,
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    act_std: float,
    z_unit: torch.Tensor,
    chunk: int = 4096,
) -> torch.Tensor:
    """V(s) = E_{z ~ N(0, I)}[ Q(norm(s), clip(m(s) + act_std * z, -1, 1)) ] using fixed antithetic z."""
    N = len(s_raw)
    M = len(z_unit)
    z_scaled = z_unit * act_std  # (M, 6)
    out = torch.empty(N, device=s_raw.device, dtype=torch.float32)
    for i in range(0, N, chunk):
        sn = ((s_raw[i : i + chunk] - obs_mean) / obs_std).clamp(-10.0, 10.0)
        m = actor_net(sn).clamp(-1.0, 1.0)  # (C, 6)
        a_mc = (m[:, None, :] + z_scaled[None, :, :]).clamp(-1.0, 1.0)  # (C, M, 6)
        sn_mc = sn[:, None, :].expand(-1, M, -1)
        sa = torch.cat((sn_mc, a_mc), dim=-1).reshape(-1, 23)
        q = worth_net(sa).view(len(sn), M)
        out[i : i + chunk] = q.mean(dim=1)
    return out


# ---------------------------------------------------------------------------
# Per-episode Surprise Bill metrics (a)-(d) + contact & truncation diagnostics
# ---------------------------------------------------------------------------
def compute_episode_metrics(
    dr: torch.Tensor,          # (E, 1000) pay miss r_t - r_hat_t
    dV: torch.Tensor,          # (E, 1000) worth miss V(s_{t+1}) - V(s_hat_{t+1})
    ep_ret: torch.Tensor,      # (E,) actual episode returns
    vel_jump: torch.Tensor,    # (E, 1000) standardized velocity jump ||Delta qvel_t||
    body_err: torch.Tensor,    # (E, 1000) standardized landing error ||s' - s'_hat||
    pitch_next: torch.Tensor,  # (E, 1000) |s_{t+1}[1]|
) -> dict[str, float]:
    w = dr + dV  # (E, 1000)
    abs_w = w.abs()
    A = w.sum(dim=1)                     # (E,) signed sum
    B = abs_w.sum(dim=1).clamp(min=1e-9) # (E,) absolute sum
    C = w.square().sum(dim=1).sqrt().clamp(min=1e-9)
    B_dr = dr.abs().sum(dim=1)
    B_dV = dV.abs().sum(dim=1)
    ret_abs = ep_ret.abs().clamp(min=1.0)

    # Worst 1% turns (top 10 of 1000)
    E, T = w.shape
    k1 = max(1, T // 100)  # 10
    top_vals, top_idx = torch.topk(abs_w, k=k1, dim=1)
    top1_share = top_vals.sum(dim=1) / B

    mask_top = torch.zeros_like(w, dtype=torch.bool)
    mask_top.scatter_(1, top_idx, True)
    mask_rest = ~mask_top

    def enrich(feat: torch.Tensor) -> torch.Tensor:
        t_mean = (feat * mask_top).sum(dim=1) / k1
        r_mean = (feat * mask_rest).sum(dim=1) / (T - k1)
        return t_mean / r_mean.clamp(min=1e-9)

    sens = dV.abs() / (body_err + 1e-6)
    enr_vel = enrich(vel_jump)
    enr_berr = enrich(body_err)
    enr_sens = enrich(sens)

    falls = (pitch_next > 1.5).float()
    fall_all = falls.mean(dim=1)
    fall_top = (falls * mask_top).sum(dim=1) / k1
    late_top = (top_idx >= 900).float().mean(dim=1)

    dV_abs = dV.abs()
    late_dV_ratio = dV_abs[:, 900:].mean(dim=1) / dV_abs[:, :900].mean(dim=1).clamp(min=1e-9)
    last_turn_dV = dV_abs[:, 999]

    # Pack all 23 metrics into ONE GPU->CPU transfer (1 sync instead of 23)
    keys = (
        "ret", "A", "absA", "B", "C", "B_dr", "B_dV",
        "A_over_ret", "absA_over_ret", "B_over_ret", "C_over_ret",
        "absA_over_B", "absA_over_C", "top1_share",
        "enr_vel", "enr_berr", "enr_sens",
        "fall_all", "fall_top", "late_top",
        "late_dV_ratio", "last_turn_dV", "frac_absA_lt_thirdB",
    )
    vals = torch.stack([
        ep_ret.mean(),
        A.mean(),
        A.abs().mean(),
        B.mean(),
        C.mean(),
        B_dr.mean(),
        B_dV.mean(),
        (A / ret_abs).mean(),
        (A.abs() / ret_abs).mean(),
        (B / ret_abs).mean(),
        (C / ret_abs).mean(),
        (A.abs() / B).mean(),
        (A.abs() / C).mean(),
        top1_share.mean(),
        enr_vel.mean(),
        enr_berr.mean(),
        enr_sens.mean(),
        fall_all.mean(),
        fall_top.mean(),
        late_top.mean(),
        late_dV_ratio.mean(),
        last_turn_dV.mean(),
        (A.abs() < (B / 3.0)).float().mean(),
    ]).cpu().tolist()
    return dict(zip(keys, vals))


def summarize_lives(rows: list[dict[str, float]], keys: list[str]) -> dict[str, tuple[float, float, float]]:
    """Return {k: (median, mean, se)} across lives."""
    out = {}
    n = len(rows)
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        med = float(np.median(vals))
        mean = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        out[k] = (med, mean, se)
    return out


# ---------------------------------------------------------------------------
# Fail-fast Unit Tests (UT1 - UT3)
# ---------------------------------------------------------------------------
def run_unit_tests():
    print("=== Running Fail-Fast Unit Tests (UT1-UT3) ===", flush=True)
    torch.manual_seed(777)

    # UT1: Exact telescoping on linear body + synthetic linear V + CRN zero check
    N_tr, N_val, N_te = 4000, 1000, 1000
    X = torch.randn(N_tr + N_val + N_te, 23, device=DEV)
    W_true = torch.randn(23, 18, device=DEV) * 0.2
    Y = X @ W_true
    Phi_lin = torch.cat((X, torch.ones(len(X), 1, device=DEV)), dim=1)
    W_fit, _ = fit_causal_ridge_per_col(
        Phi_lin[:N_tr], Y[:N_tr], Phi_lin[N_tr : N_tr + N_val], Y[N_tr : N_tr + N_val],
        lam_grid=(1e-8, 1e-6, 1e-4, 1e-2),
    )
    Y_hat = Phi_lin[N_tr + N_val :] @ W_fit
    max_err = (Y[N_tr + N_val :] - Y_hat).abs().max().item()
    assert max_err < 1e-3, f"UT1 exact linear body failed: max_err={max_err}"

    # Analytical linear V check
    v_vec = torch.randn(17, device=DEV)
    ds = torch.randn(1, 1000, 17, device=DEV) * 0.1
    dr = torch.randn(1, 1000, device=DEV) * 0.05
    dV = (ds * v_vec).sum(dim=-1)
    w_exact = dr + dV
    m = compute_episode_metrics(
        dr, dV, torch.tensor([1000.0], device=DEV),
        torch.ones(1, 1000, device=DEV), torch.ones(1, 1000, device=DEV), torch.zeros(1, 1000, device=DEV),
    )
    A_exp = w_exact.sum().item()
    B_exp = w_exact.abs().sum().item()
    C_exp = w_exact.square().sum().sqrt().item()
    t1_exp = torch.topk(w_exact.abs(), 10, dim=1).values.sum().item() / B_exp
    assert abs(m["A"] - A_exp) < 1e-4 and abs(m["B"] - B_exp) < 1e-4, "UT1 A/B mismatch"
    assert abs(m["C"] - C_exp) < 1e-4 and abs(m["top1_share"] - t1_exp) < 1e-6, "UT1 C/top1 mismatch"

    # CRN exact zero check for WorthNet
    actor = ActorNet(17, 6, 128).to(DEV).eval()
    worth = WorthNet(17, 6, 256).to(DEV).eval()
    z_unit = make_antithetic_z(MC_DRAWS, seed=42)
    s_test = torch.randn(256, 17, device=DEV)
    om, os_ = torch.zeros(17, device=DEV), torch.ones(17, device=DEV)
    v1 = eval_worth_v(s_test, actor.net, worth.net, om, os_, 0.1, z_unit)
    v2 = eval_worth_v(s_test, actor.net, worth.net, om, os_, 0.1, z_unit)
    assert (v1 - v2).abs().max().item() == 0.0, "UT1 CRN zero check failed"
    print(f"  [PASS] UT1_exact_telescoping: lin_err={max_err:.2e}, analytical_err<1e-6, CRN_diff=0.0", flush=True)

    # UT2: Pure i.i.d. Gaussian noise vs constant bias + exact 3.62% top-1% benchmark
    E_syn = 300
    w_gauss = torch.randn(E_syn, 1000, device=DEV)
    zeros = torch.zeros_like(w_gauss)
    ones = torch.ones_like(w_gauss)
    mg = compute_episode_metrics(zeros, w_gauss, torch.full((E_syn,), 1000.0, device=DEV), ones, ones, zeros)
    exp_ac = math.sqrt(2.0 / math.pi)
    exp_ab = 1.0 / math.sqrt(1000.0)
    exp_t1 = 0.03624
    assert abs(mg["absA_over_C"] - exp_ac) < 0.08, f"UT2 Gauss |A|/C={mg['absA_over_C']}"
    assert abs(mg["absA_over_B"] - exp_ab) < 0.006, f"UT2 Gauss |A|/B={mg['absA_over_B']}"
    assert abs(mg["top1_share"] - exp_t1) < 0.003, f"UT2 Gauss top1={mg['top1_share']}"

    w_bias = 1.0 + 0.1 * torch.randn(50, 1000, device=DEV)
    mb = compute_episode_metrics(
        torch.zeros_like(w_bias), w_bias, torch.full((50,), 1000.0, device=DEV),
        torch.ones_like(w_bias), torch.ones_like(w_bias), torch.zeros_like(w_bias),
    )
    assert mb["absA_over_B"] > 0.999 and abs(mb["absA_over_C"] - math.sqrt(1000.0)) < 0.5, "UT2 bias failed"
    print(
        f"  [PASS] UT2_noise_vs_bias: gauss |A|/C={mg['absA_over_C']:.3f} (exp {exp_ac:.3f}), "
        f"|A|/B={mg['absA_over_B']:.4f} (exp {exp_ab:.4f}), top1={mg['top1_share']*100:.2f}% (exp 3.62%); "
        f"bias |A|/B={mb['absA_over_B']:.4f}",
        flush=True,
    )

    # UT3: FP32-matmul/FP64-accum Gram accuracy vs full FP64 + strict causal isolation
    rf = WideReluRF(23, 512, seed=99)
    Phi = rf(torch.randn(6000, 23, device=DEV))
    Y_syn = torch.randn(6000, 18, device=DEV)
    G_fast, B_fast = gram_and_rhs(Phi, Y_syn)
    P64, Y64 = Phi.double(), Y_syn.double()
    G_ref, B_ref = P64.mT @ P64, P64.mT @ Y64
    W_fast = solve_ridge_chol(G_fast, B_fast, 1e-2)
    W_ref = solve_ridge_chol(G_ref, B_ref, 1e-2)
    rel_w = (W_fast - W_ref).norm().item() / W_ref.norm().item()
    rel_pred = (Phi @ (W_fast - W_ref)).norm().item() / (Phi @ W_ref).norm().item()
    # Expected IEEE-FP32 Gram floor: eps_fp32 (~1.2e-7) * cond(G+lam I) ~ O(1e-5) in W, O(1e-6) in predictions
    assert rel_w < 5e-5 and rel_pred < 5e-5, f"UT3 FP32 Gram error too large: rel_w={rel_w}, rel_pred={rel_pred}"

    # Strict causality: corrupt rows >= 5000, fit on 0..4999 must be bit-identical
    Phi_cor = Phi.clone()
    Y_cor = Y_syn.clone()
    Phi_cor[5000:] = 1e6
    Y_cor[5000:] = 1e6
    W1, _ = fit_causal_ridge_per_col(Phi[:4000], Y_syn[:4000], Phi[4000:5000], Y_syn[4000:5000])
    W2, _ = fit_causal_ridge_per_col(Phi_cor[:4000], Y_cor[:4000], Phi_cor[4000:5000], Y_cor[4000:5000])
    assert (W1 - W2).abs().max().item() == 0.0, "UT3 causality leak!"
    print(f"  [PASS] UT3_causal_and_fp32_gram: rel_W_err={rel_w:.2e}, rel_pred_err={rel_pred:.2e}, causal_diff=0.0\n", flush=True)


# ---------------------------------------------------------------------------
# Load a saved single-life network from batched how_unsure/*.pt dict
# ---------------------------------------------------------------------------
def load_batched_mlp_slice(state_batched: dict[str, torch.Tensor], idx: int, template: nn.Module) -> nn.Module:
    sd = {k: v[idx].to(DEV) for k, v in state_batched.items()}
    template.load_state_dict(sd)
    template.eval()
    return template


# ---------------------------------------------------------------------------
# Main evaluation for one family
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_family(
    fam_name: str,
    life_names: list[str],
    body_rf: WideReluRF,
    v_rf: WideReluRF,
    z_unit: torch.Tensor,
    how_unsure_path: str | None = None,
):
    t0 = time.perf_counter()
    hu = torch.load(how_unsure_path, map_location="cpu", weights_only=False) if how_unsure_path else None
    hu_idx = {name: i for i, name in enumerate(hu["lives"])} if hu else {}

    # Storage: results[e][arm] = list of life metric dicts
    results: dict[int, dict[str, list[dict[str, float]]]] = {
        e: {
            "rf_Vsaved": [],
            "rf_Vmc": [],
            "lin_Vsaved": [],
            "lin_Vmc": [],
            "body_stats": [],
            "vmc_stats": [],
        }
        for e in CKPTS
    }
    ep49_extra: dict[str, list[dict[str, float]]] = {
        "mlp_Vsaved": [],
        "mlp_Vtape": [],
        "mlp_Vnew1": [],
        "mlp_Vnew2": [],
        "mlp_Vmc": [],
        "rf_Vnew1": [],
        "mlp_Vsaved_10ep": [],
        "mlp_Vnew1_10ep": [],
        "mlp_Vmc_10ep": [],
        "cross_critics": [],
        "mlp_body_stats": [],
    }

    b_w_hu = int(hu["body"]["0.weight"].shape[1]) if hu else 512
    q_w_hu = int(hu["minds"][0]["0.weight"].shape[1]) if hu else 256
    mlp_body_tpl = make_mlp(23, (b_w_hu, b_w_hu), 18, zero_last=True).to(DEV) if hu else None
    worth_tpl = WorthNet(17, 6, q_w_hu).to(DEV) if hu else None

    for li, lname in enumerate(life_names):
        ldir = os.path.join(HOME, lname)
        D = torch.load(os.path.join(ldir, "life_rows.pt"), map_location="cpu", weights_only=False)
        S_all = D["S"][:60000].float().to(DEV)   # ep 0..59 (60k rows covers all ckpts + ep50..59)
        A_all = D["A"][:60000].float().to(DEV)
        R_all = D["R"][:60000].float().to(DEV)
        Sn_all = D["Sn"][:60000].float().to(DEV)
        dS_all = Sn_all - S_all
        Y_all = torch.cat((dS_all, R_all[:, None]), dim=-1)  # (60000, 18)

        # Remaining returns per episode: G_rem[ep, t] = sum_{j=t}^{999} r_{ep, j}
        R_ep = R_all.view(60, 1000)
        G_rem_ep = R_ep.flip(1).cumsum(1).flip(1)  # (60, 1000)
        ep_rets = R_ep.sum(dim=1)                  # (60,)
        h_grid = torch.arange(1000, 0, -1, device=DEV, dtype=torch.float32)  # 1000..1 at state s_t
        h_next_grid = torch.arange(999, -1, -1, device=DEV, dtype=torch.float32)  # 999..0 after t

        for e in CKPTS:
            ck = torch.load(os.path.join(ldir, f"ckpt_ep{e:02d}.pt"), map_location=DEV, weights_only=False)
            N_tr_end = e * 1000
            N_full = (e + 1) * 1000
            assert int(ck["step"]) == N_full, f"{lname} ep{e}: step={ck['step']} != {N_full}"

            om = ck["obs_mean"].float().to(DEV)
            os_ = ck["obs_std"].float().to(DEV).clamp(min=1e-6)
            act_std = float(ck["args"]["act_std"])
            q_width = int(ck["args"]["q_width"])
            act_width = int(ck["args"]["act_width"])

            actor = ActorNet(17, 6, act_width).to(DEV).eval()
            actor.load_state_dict(ck["actor"])
            worth = WorthNet(17, 6, q_width).to(DEV).eval()
            worth.load_state_dict(ck["worth"])

            # Held-out evaluation slice: ep e+1 .. e+EVAL_EPS
            ev_s = N_full
            ev_e = N_full + EVAL_EPS * 1000
            S_ev = S_all[ev_s:ev_e]
            A_ev = A_all[ev_s:ev_e]
            R_ev = R_all[ev_s:ev_e]
            Sn_ev = Sn_all[ev_s:ev_e]
            Y_ev = Y_all[ev_s:ev_e]
            rets_ev = ep_rets[e + 1 : e + 1 + EVAL_EPS]

            # Causal normalization for body targets on ep 0..e
            Y_past = Y_all[:N_full]
            y_mean = Y_past.mean(dim=0)
            y_std = Y_past.std(dim=0).clamp(min=1e-6)
            Yn_past = (Y_past - y_mean) / y_std

            Sn_past_norm = ((S_all[:N_full] - om) / os_).clamp(-10.0, 10.0)
            X_past = torch.cat((Sn_past_norm, A_all[:N_full]), dim=-1)
            S_ev_norm = ((S_ev - om) / os_).clamp(-10.0, 10.0)
            X_ev = torch.cat((S_ev_norm, A_ev), dim=-1)

            # 1. Fit causal body_rf (WideReluRF 1536) and body_lin (24) strictly on ep 0..e
            Phi_past = body_rf(X_past)
            Phi_ev = body_rf(X_ev)
            W_rf, _ = fit_causal_ridge_per_col(
                Phi_past[:N_tr_end], Yn_past[:N_tr_end],
                Phi_past[N_tr_end:N_full], Yn_past[N_tr_end:N_full],
            )
            Yhat_rf = (Phi_ev @ W_rf) * y_std + y_mean
            Sn_hat_rf = S_ev + Yhat_rf[:, :17]
            R_hat_rf = Yhat_rf[:, 17]

            # Linear body reference
            Plin_past = torch.cat((X_past, torch.ones(N_full, 1, device=DEV)), dim=-1)
            Plin_ev = torch.cat((X_ev, torch.ones(len(X_ev), 1, device=DEV)), dim=-1)
            W_lin, _ = fit_causal_ridge_per_col(
                Plin_past[:N_tr_end], Yn_past[:N_tr_end],
                Plin_past[N_tr_end:N_full], Yn_past[N_tr_end:N_full],
            )
            Yhat_lin = (Plin_ev @ W_lin) * y_std + y_mean
            Sn_hat_lin = S_ev + Yhat_lin[:, :17]
            R_hat_lin = Yhat_lin[:, 17]

            # Body R^2 diagnostics on held-out ep e+1..e+3
            var_y_ev = Y_ev.var(dim=0).clamp(min=1e-9)
            r2_rf = 1.0 - (Y_ev - Yhat_rf).square().mean(dim=0) / var_y_ev
            r2_lin = 1.0 - (Y_ev - Yhat_lin).square().mean(dim=0) / var_y_ev
            results[e]["body_stats"].append({
                "rf_ds_mean": r2_rf[:17].mean().item(),
                "rf_ds_min": r2_rf[:17].min().item(),
                "rf_r": r2_rf[17].item(),
                "lin_ds_mean": r2_lin[:17].mean().item(),
                "lin_r": r2_lin[17].item(),
            })

            # 2. Fit causal finite-horizon critic V_mc(s, h) strictly on ep 0..e
            h_past = h_grid.repeat(e + 1)
            G_past = G_rem_ep[: e + 1].reshape(-1, 1)
            g_mean = G_past.mean().item()
            g_std = G_past.std().clamp(min=1.0).item()
            Gn_past = (G_past - g_mean) / g_std
            Phiv_past = vmc_features(Sn_past_norm, h_past, v_rf)
            W_vmc, _ = fit_causal_ridge_per_col(
                Phiv_past[:N_tr_end], Gn_past[:N_tr_end],
                Phiv_past[N_tr_end:N_full], Gn_past[N_tr_end:N_full],
            )

            # Check V_mc calibration and V_saved spread on held-out states s_t (t=0..999)
            h_ev_curr = h_grid.repeat(EVAL_EPS)
            G_ev_true = G_rem_ep[e + 1 : e + 1 + EVAL_EPS].reshape(-1)
            Vmc_ev_curr = eval_vmc(S_ev, h_ev_curr, om, os_, v_rf, W_vmc, g_mean, g_std)
            vmc_r2_all = 1.0 - (G_ev_true - Vmc_ev_curr).square().mean().item() / G_ev_true.var().clamp(min=1e-6).item()
            # Clock-demeaned R^2: how well V_mc predicts state variation beyond E[G | t]
            G_ev_2d = G_ev_true.view(EVAL_EPS, 1000)
            Vmc_ev_2d = Vmc_ev_curr.view(EVAL_EPS, 1000)
            G_dm = G_ev_2d - G_ev_2d.mean(dim=0, keepdim=True)
            V_dm = Vmc_ev_2d - Vmc_ev_2d.mean(dim=0, keepdim=True)
            vmc_r2_state = 1.0 - (G_dm - V_dm).square().mean().item() / G_dm.var().clamp(min=1e-6).item()

            # 3. Evaluate V_saved and V_mc on real Sn_ev vs predicted Sn_hat_rf, Sn_hat_lin
            h_ev_next = h_next_grid.repeat(EVAL_EPS)
            V_sav_real = eval_worth_v(Sn_ev, actor.net, worth.net, om, os_, act_std, z_unit)
            V_sav_rf = eval_worth_v(Sn_hat_rf, actor.net, worth.net, om, os_, act_std, z_unit)
            V_sav_lin = eval_worth_v(Sn_hat_lin, actor.net, worth.net, om, os_, act_std, z_unit)

            V_mc_real = eval_vmc(Sn_ev, h_ev_next, om, os_, v_rf, W_vmc, g_mean, g_std)
            V_mc_rf = eval_vmc(Sn_hat_rf, h_ev_next, om, os_, v_rf, W_vmc, g_mean, g_std)
            V_mc_lin = eval_vmc(Sn_hat_lin, h_ev_next, om, os_, v_rf, W_vmc, g_mean, g_std)

            results[e]["vmc_stats"].append({
                "sd_Grem": G_ev_true.std().item(),
                "sd_Gdm": G_dm.std().item(),
                "sd_Vsav": V_sav_real.std().item(),
                "sd_Vmc": V_mc_real.std().item(),
                "vmc_r2_all": vmc_r2_all,
                "vmc_r2_state": vmc_r2_state,
            })

            # Contact / jump & error features on ep e+1..e+3
            vel_jump = ((Sn_ev[:, 8:17] - S_ev[:, 8:17]) / y_std[8:17]).square().mean(dim=-1).sqrt().view(EVAL_EPS, 1000)
            berr_rf = ((Sn_ev - Sn_hat_rf) / y_std[:17]).square().mean(dim=-1).sqrt().view(EVAL_EPS, 1000)
            berr_lin = ((Sn_ev - Sn_hat_lin) / y_std[:17]).square().mean(dim=-1).sqrt().view(EVAL_EPS, 1000)
            pitch_ev = Sn_ev[:, 1].abs().view(EVAL_EPS, 1000)

            dr_rf = (R_ev - R_hat_rf).view(EVAL_EPS, 1000)
            dr_lin = (R_ev - R_hat_lin).view(EVAL_EPS, 1000)

            results[e]["rf_Vsaved"].append(
                compute_episode_metrics(dr_rf, (V_sav_real - V_sav_rf).view(EVAL_EPS, 1000), rets_ev, vel_jump, berr_rf, pitch_ev)
            )
            results[e]["rf_Vmc"].append(
                compute_episode_metrics(dr_rf, (V_mc_real - V_mc_rf).view(EVAL_EPS, 1000), rets_ev, vel_jump, berr_rf, pitch_ev)
            )
            results[e]["lin_Vsaved"].append(
                compute_episode_metrics(dr_lin, (V_sav_real - V_sav_lin).view(EVAL_EPS, 1000), rets_ev, vel_jump, berr_lin, pitch_ev)
            )
            results[e]["lin_Vmc"].append(
                compute_episode_metrics(dr_lin, (V_mc_real - V_mc_lin).view(EVAL_EPS, 1000), rets_ev, vel_jump, berr_lin, pitch_ev)
            )

            # 4. At ep 49, cross-check saved 2x512 MLP body & saved critics (tape, new1, new2) if available
            if e == 49 and hu is not None and lname in hu_idx:
                j = hu_idx[lname]
                # Load saved MLP body
                load_batched_mlp_slice(hu["body"], j, mlp_body_tpl)
                y0_hu = hu["y0"][j, 0].float().to(DEV)
                y1_hu = hu["y1"][j, 0].float().to(DEV)

                # Evaluate on both 3-ep (ep 50..52) and 10-ep (ep 50..59) windows
                S10 = S_all[50000:60000]
                A10 = A_all[50000:60000]
                R10 = R_all[50000:60000]
                Sn10 = Sn_all[50000:60000]
                Y10 = Y_all[50000:60000]
                X10 = torch.cat((((S10 - om) / os_).clamp(-10.0, 10.0), A10), dim=-1)

                Yhat_mlp10 = mlp_body_tpl(X10) * y1_hu + y0_hu
                Sn_hat_mlp10 = S10 + Yhat_mlp10[:, :17]
                R_hat_mlp10 = Yhat_mlp10[:, 17]

                # MLP body R^2 on ep 50..52 (exact match to rf) and ep 50..59
                r2_mlp3 = 1.0 - (Y10[:3000] - Yhat_mlp10[:3000]).square().mean(dim=0) / Y10[:3000].var(dim=0).clamp(min=1e-9)
                ep49_extra["mlp_body_stats"].append({
                    "mlp_ds_mean": r2_mlp3[:17].mean().item(),
                    "mlp_ds_min": r2_mlp3[:17].min().item(),
                    "mlp_r": r2_mlp3[17].item(),
                })

                # Sanity check: minds[0] ('saved') matches ckpt_ep49 worth
                c_names = hu["critics"]
                idx_sav = c_names.index("saved")
                idx_tape = c_names.index("tape")
                idx_new1 = c_names.index("new1")
                idx_new2 = c_names.index("new2")

                if li == 0:
                    load_batched_mlp_slice(hu["minds"][idx_sav], j, worth_tpl.net)
                    v_chk = eval_worth_v(Sn10[:1000], actor.net, worth_tpl.net, om, os_, act_std, z_unit)
                    diff_chk = (v_chk - V_sav_real[:1000]).abs().max().item()
                    assert diff_chk < 1e-3, f"how_unsure saved critic mismatch: {diff_chk}"

                # Evaluate V_saved, V_tape, V_new1, V_new2, V_mc on ep 50..59 (first 3k = ep 50..52)
                V_sav10_r = eval_worth_v(Sn10, actor.net, worth.net, om, os_, act_std, z_unit)
                V_sav10_m = eval_worth_v(Sn_hat_mlp10, actor.net, worth.net, om, os_, act_std, z_unit)

                load_batched_mlp_slice(hu["minds"][idx_tape], j, worth_tpl.net)
                V_tape3_r = eval_worth_v(Sn10[:3000], actor.net, worth_tpl.net, om, os_, act_std, z_unit)
                V_tape3_m = eval_worth_v(Sn_hat_mlp10[:3000], actor.net, worth_tpl.net, om, os_, act_std, z_unit)

                load_batched_mlp_slice(hu["minds"][idx_new1], j, worth_tpl.net)
                V_new1_10_r = eval_worth_v(Sn10, actor.net, worth_tpl.net, om, os_, act_std, z_unit)
                V_new1_10_m = eval_worth_v(Sn_hat_mlp10, actor.net, worth_tpl.net, om, os_, act_std, z_unit)
                V_new1_3_rf = eval_worth_v(Sn_hat_rf, actor.net, worth_tpl.net, om, os_, act_std, z_unit)

                load_batched_mlp_slice(hu["minds"][idx_new2], j, worth_tpl.net)
                V_new2_3_r = eval_worth_v(Sn10[:3000], actor.net, worth_tpl.net, om, os_, act_std, z_unit)
                V_new2_3_m = eval_worth_v(Sn_hat_mlp10[:3000], actor.net, worth_tpl.net, om, os_, act_std, z_unit)

                h10_next = h_next_grid.repeat(10)
                V_mc10_r = eval_vmc(Sn10, h10_next, om, os_, v_rf, W_vmc, g_mean, g_std)
                V_mc10_m = eval_vmc(Sn_hat_mlp10, h10_next, om, os_, v_rf, W_vmc, g_mean, g_std)

                vel10 = ((Sn10[:, 8:17] - S10[:, 8:17]) / y_std[8:17]).square().mean(dim=-1).sqrt().view(10, 1000)
                berr10 = ((Sn10 - Sn_hat_mlp10) / y_std[:17]).square().mean(dim=-1).sqrt().view(10, 1000)
                pitch10 = Sn10[:, 1].abs().view(10, 1000)
                dr10 = (R10 - R_hat_mlp10).view(10, 1000)
                rets10 = ep_rets[50:60]

                # 3-ep (ep 50..52)
                ep49_extra["mlp_Vsaved"].append(
                    compute_episode_metrics(dr10[:3], (V_sav10_r[:3000] - V_sav10_m[:3000]).view(3, 1000), rets10[:3], vel10[:3], berr10[:3], pitch10[:3])
                )
                ep49_extra["mlp_Vtape"].append(
                    compute_episode_metrics(dr10[:3], (V_tape3_r - V_tape3_m).view(3, 1000), rets10[:3], vel10[:3], berr10[:3], pitch10[:3])
                )
                ep49_extra["mlp_Vnew1"].append(
                    compute_episode_metrics(dr10[:3], (V_new1_10_r[:3000] - V_new1_10_m[:3000]).view(3, 1000), rets10[:3], vel10[:3], berr10[:3], pitch10[:3])
                )
                ep49_extra["mlp_Vnew2"].append(
                    compute_episode_metrics(dr10[:3], (V_new2_3_r - V_new2_3_m).view(3, 1000), rets10[:3], vel10[:3], berr10[:3], pitch10[:3])
                )
                ep49_extra["mlp_Vmc"].append(
                    compute_episode_metrics(dr10[:3], (V_mc10_r[:3000] - V_mc10_m[:3000]).view(3, 1000), rets10[:3], vel10[:3], berr10[:3], pitch10[:3])
                )
                ep49_extra["rf_Vnew1"].append(
                    compute_episode_metrics(dr_rf, (V_new1_10_r[:3000] - V_new1_3_rf).view(3, 1000), rets10[:3], vel_jump, berr_rf, pitch_ev)
                )

                # 10-ep stability cross-check (ep 50..59)
                ep49_extra["mlp_Vsaved_10ep"].append(
                    compute_episode_metrics(dr10, (V_sav10_r - V_sav10_m).view(10, 1000), rets10, vel10, berr10, pitch10)
                )
                ep49_extra["mlp_Vnew1_10ep"].append(
                    compute_episode_metrics(dr10, (V_new1_10_r - V_new1_10_m).view(10, 1000), rets10, vel10, berr10, pitch10)
                )
                ep49_extra["mlp_Vmc_10ep"].append(
                    compute_episode_metrics(dr10, (V_mc10_r - V_mc10_m).view(10, 1000), rets10, vel10, berr10, pitch10)
                )

                # Cross-critic noise vs signal decomposition (dV_new1 vs dV_new2, dV_saved, dV_mc)
                dV1 = V_new1_10_r[:3000] - V_new1_10_m[:3000]
                dV2 = V_new2_3_r - V_new2_3_m
                dVs = V_sav10_r[:3000] - V_sav10_m[:3000]
                dVm = V_mc10_r[:3000] - V_mc10_m[:3000]
                def safe_corr(a: torch.Tensor, b: torch.Tensor) -> float:
                    if a.std().item() < 1e-9 or b.std().item() < 1e-9:
                        return 0.0
                    return torch.corrcoef(torch.stack((a, b)))[0, 1].item()

                c12 = safe_corr(dV1, dV2)
                cs1 = safe_corr(dVs, dV1)
                cm1 = safe_corr(dVm, dV1)
                prod12 = (dV1 * dV2).mean().item()
                rms1 = dV1.square().mean().sqrt().item()
                rms2 = dV2.square().mean().sqrt().item()
                shared_rms = math.sqrt(max(0.0, prod12))
                shared_frac = shared_rms / max(1e-9, 0.5 * (rms1 + rms2))
                ep49_extra["cross_critics"].append({
                    "sd_Vsav": V_sav10_r[:3000].std().item(),
                    "sd_Vtape": V_tape3_r.std().item(),
                    "sd_Vnew1": V_new1_10_r[:3000].std().item(),
                    "sd_Vnew2": V_new2_3_r.std().item(),
                    "sd_Vmc": V_mc10_r[:3000].std().item(),
                    "corr_n1_n2": c12,
                    "corr_sav_n1": cs1,
                    "corr_mc_n1": cm1,
                    "shared_rms": shared_rms,
                    "mean_rms_n12": 0.5 * (rms1 + rms2),
                    "shared_frac": shared_frac,
                })

    elapsed = time.perf_counter() - t0
    print(f"\n================ FAMILY: {fam_name.upper()} (n={len(life_names)} lives, {elapsed:.1f}s) ================", flush=True)

    # 1. Trajectory along the life (ep 5..49) for rf_Vsaved and rf_Vmc
    for arm_label, arm_key in [("body_rf + V_saved (endless-life ckpt critic)", "rf_Vsaved"),
                               ("body_rf + V_mc    (causal finite-horizon critic)", "rf_Vmc")]:
        print(f"\n--- Trajectory along life: {arm_label} (medians across lives) ---", flush=True)
        print(
            f"{'ep':>3} {'N':>5} | {'ret':>6} | {'A':>7} {'|A|':>6} {'B':>7} {'C':>6} | "
            f"{'B/ret':>6} {'|A|/B':>6} {'|A|/C':>5} {'<B/3':>5} | "
            f"{'B_dr':>6} {'B_dV':>7} | {'top1%':>6} {'eVel':>5} {'eErr':>5} {'eSns':>5} {'lateR':>5}",
            flush=True,
        )
        b_meds, bret_meds, ns = [], [], []
        for e in CKPTS:
            s = summarize_lives(
                results[e][arm_key],
                ["ret", "A", "absA", "B", "C", "B_over_ret", "absA_over_B", "absA_over_C",
                 "frac_absA_lt_thirdB", "B_dr", "B_dV", "top1_share", "enr_vel", "enr_berr", "enr_sens", "late_dV_ratio"],
            )
            N = (e + 1) * 1000
            b_meds.append(s["B"][0])
            bret_meds.append(s["B_over_ret"][0])
            ns.append(N)
            print(
                f"{e:3d} {N:5d} | {s['ret'][0]:6.0f} | {s['A'][0]:+7.1f} {s['absA'][0]:6.1f} {s['B'][0]:7.1f} {s['C'][0]:6.1f} | "
                f"{s['B_over_ret'][0]:6.3f} {s['absA_over_B'][0]:6.3f} {s['absA_over_C'][0]:5.2f} {s['frac_absA_lt_thirdB'][0]:5.2f} | "
                f"{s['B_dr'][0]:6.1f} {s['B_dV'][0]:7.1f} | {s['top1_share'][0]*100:5.2f}% "
                f"{s['enr_vel'][0]:5.2f} {s['enr_berr'][0]:5.2f} {s['enr_sens'][0]:5.2f} {s['late_dV_ratio'][0]:5.2f}",
                flush=True,
            )
        # Decay rates ep10 -> ep49 and log-log slope vs N (ep 5..49)
        idx10 = CKPTS.index(10)
        idx49 = CKPTS.index(49)
        b_ratio = b_meds[idx49] / max(1e-9, b_meds[idx10])
        bret_ratio = bret_meds[idx49] / max(1e-9, bret_meds[idx10])
        logN = np.log(np.array(ns, dtype=np.float64))
        slope_b = float(np.polyfit(logN, np.log(np.maximum(1e-9, b_meds)), 1)[0])
        slope_bret = float(np.polyfit(logN, np.log(np.maximum(1e-9, bret_meds)), 1)[0])
        # Also life-wise median & mean±SE of ep49/ep10 ratio
        r_b_l = np.array([results[49][arm_key][i]["B"] / max(1e-9, results[10][arm_key][i]["B"]) for i in range(len(life_names))])
        r_br_l = np.array([results[49][arm_key][i]["B_over_ret"] / max(1e-9, results[10][arm_key][i]["B_over_ret"]) for i in range(len(life_names))])
        se_br = float(np.std(r_br_l, ddof=1) / math.sqrt(len(life_names))) if len(life_names) > 1 else 0.0
        print(
            f"  Decay (ep49/ep10): med_B ratio={b_ratio:.3f} (per-life med={np.median(r_b_l):.3f}), "
            f"med_B/ret ratio={bret_ratio:.3f} (per-life med={np.median(r_br_l):.3f}, mean={np.mean(r_br_l):.3f}+-{se_br:.3f}) | "
            f"log-log slope vs N: B={slope_b:+.2f}, B/ret={slope_bret:+.2f}",
            flush=True,
        )

    # 2. Body R^2 and critic spread / V_mc calibration across checkpoints
    print(f"\n--- Body R^2 & Critic Spread / V_mc Calibration ({fam_name}, medians) ---", flush=True)
    print(
        f"{'ep':>3} | {'rf_ds':>6} {'rf_min':>6} {'rf_r':>6} | {'lin_ds':>6} {'lin_r':>6} | "
        f"{'sd_Grem':>7} {'sd_Gdm':>6} {'sd_Vsav':>7} {'sd_Vmc':>7} | {'Vmc_R2':>6} {'Vmc_dmR2':>8}",
        flush=True,
    )
    for e in CKPTS:
        bs = summarize_lives(results[e]["body_stats"], ["rf_ds_mean", "rf_ds_min", "rf_r", "lin_ds_mean", "lin_r"])
        vs = summarize_lives(results[e]["vmc_stats"], ["sd_Grem", "sd_Gdm", "sd_Vsav", "sd_Vmc", "vmc_r2_all", "vmc_r2_state"])
        print(
            f"{e:3d} | {bs['rf_ds_mean'][0]:6.3f} {bs['rf_ds_min'][0]:6.3f} {bs['rf_r'][0]:6.3f} | "
            f"{bs['lin_ds_mean'][0]:6.3f} {bs['lin_r'][0]:6.3f} | "
            f"{vs['sd_Grem'][0]:7.1f} {vs['sd_Gdm'][0]:6.1f} {vs['sd_Vsav'][0]:7.1f} {vs['sd_Vmc'][0]:7.1f} | "
            f"{vs['vmc_r2_all'][0]:6.3f} {vs['vmc_r2_state'][0]:+8.3f}",
            flush=True,
        )

    # 3. Linear body check at ep 49 + fall/late-turn diagnostics
    lin_s = summarize_lives(results[49]["lin_Vsaved"], ["B", "B_over_ret", "absA_over_B", "top1_share"])
    rf_s = summarize_lives(results[49]["rf_Vsaved"], ["B", "B_over_ret", "absA_over_B", "top1_share", "fall_all", "fall_top", "late_top", "last_turn_dV"])
    mc_s = summarize_lives(results[49]["rf_Vmc"], ["B", "B_over_ret", "absA_over_B", "top1_share", "fall_all", "fall_top", "late_top", "last_turn_dV"])
    print(
        f"\n--- ep 49 Linear vs RF body & Truncation/Fall checks ({fam_name}) ---\n"
        f"  lin+Vsaved: B={lin_s['B'][0]:.1f} (B/ret={lin_s['B_over_ret'][0]:.3f}), |A|/B={lin_s['absA_over_B'][0]:.3f}, top1={lin_s['top1_share'][0]*100:.2f}%\n"
        f"  rf+Vsaved : B={rf_s['B'][0]:.1f} (B/ret={rf_s['B_over_ret'][0]:.3f}), fall_top/all={rf_s['fall_top'][0]:.3f}/{rf_s['fall_all'][0]:.3f}, "
        f"late_top={rf_s['late_top'][0]*100:.1f}% (unif 10%), |dV_999|={rf_s['last_turn_dV'][0]:.3f}\n"
        f"  rf+Vmc    : B={mc_s['B'][0]:.1f} (B/ret={mc_s['B_over_ret'][0]:.3f}), fall_top/all={mc_s['fall_top'][0]:.3f}/{mc_s['fall_all'][0]:.3f}, "
        f"late_top={mc_s['late_top'][0]*100:.1f}% (unif 10%), |dV_999|={mc_s['last_turn_dV'][0]:.3f}",
        flush=True,
    )

    # 4. At ep 49, full body_mlp & saved-critics matrix (if how_unsure available)
    if ep49_extra["mlp_Vsaved"]:
        mbs = summarize_lives(ep49_extra["mlp_body_stats"], ["mlp_ds_mean", "mlp_ds_min", "mlp_r"])
        print(
            f"\n--- ep 49 Cross-Check: Saved 2x512 MLP Body (R^2 ds={mbs['mlp_ds_mean'][0]:.3f}, "
            f"min={mbs['mlp_ds_min'][0]:.3f}, r={mbs['mlp_r'][0]:.3f}) & Saved Critics ---",
            flush=True,
        )
        print(
            f"{'arm':<18} | {'A':>7} {'|A|':>6} {'B':>7} {'C':>6} | {'B/ret':>6} {'mean+-SE':>13} | "
            f"{'|A|/B':>6} {'|A|/C':>5} {'<B/3':>5} | {'B_dr':>6} {'B_dV':>7} | {'top1%':>6} {'eVel':>5} {'eErr':>5} {'eSns':>5} {'lateR':>5}",
            flush=True,
        )
        arms = [
            ("mlp + V_saved (3ep)", "mlp_Vsaved"),
            ("mlp + V_tape  (3ep)", "mlp_Vtape"),
            ("mlp + V_new1  (3ep)", "mlp_Vnew1"),
            ("mlp + V_new2  (3ep)", "mlp_Vnew2"),
            ("mlp + V_mc    (3ep)", "mlp_Vmc"),
            ("rf  + V_new1  (3ep)", "rf_Vnew1"),
            ("mlp + V_saved(10ep)", "mlp_Vsaved_10ep"),
            ("mlp + V_new1 (10ep)", "mlp_Vnew1_10ep"),
            ("mlp + V_mc   (10ep)", "mlp_Vmc_10ep"),
        ]
        for label, key in arms:
            s = summarize_lives(
                ep49_extra[key],
                ["A", "absA", "B", "C", "B_over_ret", "absA_over_B", "absA_over_C",
                 "frac_absA_lt_thirdB", "B_dr", "B_dV", "top1_share", "enr_vel", "enr_berr", "enr_sens", "late_dV_ratio"],
            )
            print(
                f"{label:<18} | {s['A'][0]:+7.1f} {s['absA'][0]:6.1f} {s['B'][0]:7.1f} {s['C'][0]:6.1f} | "
                f"{s['B_over_ret'][0]:6.3f} {s['B_over_ret'][1]:6.3f}+-{s['B_over_ret'][2]:5.3f} | "
                f"{s['absA_over_B'][0]:6.3f} {s['absA_over_C'][0]:5.2f} {s['frac_absA_lt_thirdB'][0]:5.2f} | "
                f"{s['B_dr'][0]:6.1f} {s['B_dV'][0]:7.1f} | {s['top1_share'][0]*100:5.2f}% "
                f"{s['enr_vel'][0]:5.2f} {s['enr_berr'][0]:5.2f} {s['enr_sens'][0]:5.2f} {s['late_dV_ratio'][0]:5.2f}",
                flush=True,
            )

        # Ratios: mlp/rf and Vnew1/Vsaved
        r_mlp_rf_sav = [ep49_extra["mlp_Vsaved"][i]["B"] / max(1e-9, results[49]["rf_Vsaved"][i]["B"]) for i in range(len(life_names))]
        r_mlp_rf_new1 = [ep49_extra["mlp_Vnew1"][i]["B"] / max(1e-9, ep49_extra["rf_Vnew1"][i]["B"]) for i in range(len(life_names))]
        r_new1_sav = [ep49_extra["mlp_Vnew1"][i]["B"] / max(1e-9, ep49_extra["mlp_Vsaved"][i]["B"]) for i in range(len(life_names))]
        r_mc_sav = [ep49_extra["mlp_Vmc"][i]["B"] / max(1e-9, ep49_extra["mlp_Vsaved"][i]["B"]) for i in range(len(life_names))]

        cc = summarize_lives(
            ep49_extra["cross_critics"],
            ["sd_Vsav", "sd_Vtape", "sd_Vnew1", "sd_Vnew2", "sd_Vmc",
             "corr_n1_n2", "corr_sav_n1", "corr_mc_n1", "shared_rms", "mean_rms_n12", "shared_frac"],
        )
        print(
            f"\n--- ep 49 Critic Signal vs Noise & Flatness Decomposition ({fam_name}, medians) ---\n"
            f"  sd(V): V_saved={cc['sd_Vsav'][0]:.1f}, V_tape={cc['sd_Vtape'][0]:.1f}, "
            f"V_new1={cc['sd_Vnew1'][0]:.1f}, V_new2={cc['sd_Vnew2'][0]:.1f}, V_mc={cc['sd_Vmc'][0]:.1f}\n"
            f"  Cross-critic dV corr: corr(new1, new2)={cc['corr_n1_n2'][0]:+.3f} (mean {cc['corr_n1_n2'][1]:+.3f}+-{cc['corr_n1_n2'][2]:.3f}), "
            f"corr(saved, new1)={cc['corr_sav_n1'][0]:+.3f}, corr(Vmc, new1)={cc['corr_mc_n1'][0]:+.3f}\n"
            f"  Shared energy (new1 x new2): sqrt(E[dV1*dV2])={cc['shared_rms'][0]:.3f} vs mean_rms={cc['mean_rms_n12'][0]:.3f} "
            f"(shared fraction={cc['shared_frac'][0]*100:.1f}%)\n"
            f"  Ratios (medians): B(mlp/rf)|Vsav={np.median(r_mlp_rf_sav):.3f}, B(mlp/rf)|Vnew1={np.median(r_mlp_rf_new1):.3f}, "
            f"B(Vnew1/Vsav)|mlp={np.median(r_new1_sav):.2f}x, B(Vmc/Vsav)|mlp={np.median(r_mc_sav):.2f}x",
            flush=True,
        )


def main():
    t_start = time.perf_counter()
    configure_runtime()
    # Exact IEEE FP32 matmuls (no 10-bit TF32 jitter in V(s') - V(s'_hat) or Gram matrices)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"SurpriseBill (eps) saved-row measurement | dev={DEV} | ckpts={CKPTS}", flush=True)
    run_unit_tests()

    body_rf = WideReluRF(23, BODY_RF_DIM, seed=101)
    v_rf = WideReluRF(18, VMC_RF_DIM, seed=202)
    z_unit = make_antithetic_z(MC_DRAWS, seed=42)

    nat_lives = torch.load(f"{HOME}/how_unsure/natural.pt", map_location="cpu", weights_only=False)["lives"]
    old_lives = torch.load(f"{HOME}/how_unsure/old.pt", map_location="cpu", weights_only=False)["lives"]

    evaluate_family("natural", nat_lives, body_rf, v_rf, z_unit, how_unsure_path=f"{HOME}/how_unsure/natural.pt")
    evaluate_family("old", old_lives, body_rf, v_rf, z_unit, how_unsure_path=f"{HOME}/how_unsure/old.pt")
    evaluate_family("stuck", STUCK_LIVES, body_rf, v_rf, z_unit, how_unsure_path=None)

    print(f"\n=== DONE in {time.perf_counter() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
