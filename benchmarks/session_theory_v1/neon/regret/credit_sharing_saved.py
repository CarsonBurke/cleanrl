"""Measure Credit Horizon (Gamma) and Cross-Place Sharing (U) on saved HalfCheetah lives.

Implements Astra's ContrastScore (`2 F Y - F^2`, ContrastScore.lean) for forward n-turn
pay sums Y^(n) (n = 1, 3, 10, 30, 100, 300) using exact PRNG-replayed pre-clip action
noise z_t ~ N(0, I_6) (verified to rms < 1e-4 at ckpt_ep49 for every life, matching
slope_left_on_the_tape.py).

Because z_t is drawn independently of history F_t (including s_t and current weights),
any zero-mean contrast F(s_t, z_t) = g(s_t)^T (0.1 z_t) is EXACTLY centered under the
life's own action law p(z | F_t) — ZERO policy-fit bias and ZERO place leakage even at
n = 300 (certified by built-in pure-state null checks `null_cross` and `null_raw`).

Compares two un-handcrafted contrast learners for g(s) in R^6:
  - `arc_rf`: 256-dim random 2-layer wide ReLU + linear state features x 6 actions (1536 dims),
    closed-form ridge per horizon with lambda tuned strictly on validation episodes 40..44.
  - `mlp`: standard 2-layer 128-wide SiLU MLP mapping s -> g(s) trained directly on
    Astra's ContrastScore loss `mean(F^2 - 2 F Y_tilde)`.

Saved lived rows only; no simulator, no world model, no sampled critics, no act chosen.
"""
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import ActorNet  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME = "/var/tmp/oab/lead"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

HORIZONS = (1, 3, 10, 30, 100, 300)
SIG = 0.1
STATE_RF_DIM = 256
BASE_RF_DIM = 512
LAM_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e5)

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
# Bit-exact PRNG replay of each life's pre-clip action noise z_t ~ N(0, I_6)
# ---------------------------------------------------------------------------
@torch.no_grad()
def drawn_noise(args: dict, turns: int = 100000) -> torch.Tensor:
    """Replay the exact N(0, I_6) pre-clip noise stream for a saved life (slope_left_on_the_tape.py)."""
    chunk = 500
    rng = torch.Generator(device=DEV).manual_seed(args["seed"] + 100)
    k = args["u_q"] + args["u_act"]
    bs = args["batch_size"]
    out = [torch.randn(1, 6, device=DEV, generator=rng)]
    for _ in range((turns + chunk - 1) // chunk):
        torch.empty((chunk, k, bs), dtype=torch.int32, device=DEV).random_(generator=rng)
        out.append(torch.empty((chunk, 6), device=DEV).normal_(generator=rng))
        torch.empty((chunk, k, bs, 6), device=DEV).normal_(generator=rng)
    return torch.cat(out, dim=0)[:turns]


# ---------------------------------------------------------------------------
# Forward n-turn pay sums (strictly within each episode, never crossing reset)
# ---------------------------------------------------------------------------
@torch.no_grad()
def forward_sums(R_ep: torch.Tensor, horizons: tuple[int, ...] = HORIZONS) -> torch.Tensor:
    """R_ep: (E, 1000) -> (E, 1000, H); valid indices for h are [0, 1000 - h]."""
    E, T = R_ep.shape
    cs = torch.zeros((E, T + 1), device=R_ep.device, dtype=torch.float32)
    cs[:, 1:] = R_ep.cumsum(dim=1)
    out = []
    for h in horizons:
        y = torch.zeros((E, T), device=R_ep.device, dtype=torch.float32)
        y[:, : T - h + 1] = cs[:, h : T + 1] - cs[:, : T - h + 1]
        out.append(y)
    return torch.stack(out, dim=-1)


# ---------------------------------------------------------------------------
# Fixed random 2-layer wide ReLU + linear state feature map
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


@torch.no_grad()
def fit_ridge_multi(Phi: torch.Tensor, Y: torch.Tensor, lam: float) -> torch.Tensor:
    P64 = Phi.double()
    G = P64.mT @ P64
    G.diagonal().add_(lam)
    rhs = P64.mT @ Y.double()
    L = torch.linalg.cholesky(G)
    return torch.cholesky_solve(rhs, L).float()


@torch.no_grad()
def tensor_prod_features(Psi_s: torch.Tensor, eps_a: torch.Tensor) -> torch.Tensor:
    """Exact zero-mean contrast features Psi(s) ⊗ (0.1 z): (N, P) x (N, 6) -> (N, 6*P)."""
    return (Psi_s[:, :, None] * eps_a[:, None, :]).reshape(len(Psi_s), -1)


@torch.no_grad()
def score_episodes(
    F_ep: torch.Tensor,
    Y_ep: torch.Tensor,
    V_ep: torch.Tensor,
    horizons: tuple[int, ...] = HORIZONS,
    mask_ep: torch.Tensor | None = None,
) -> dict:
    """Astra's ContrastScore `2 F (Y - V) - F^2` averaged per episode block."""
    E, T, H = F_ep.shape
    Y_tilde = Y_ep - V_ep
    scores = np.zeros((E, H), dtype=np.float64)
    r2s = np.zeros((E, H), dtype=np.float64)
    for hi, h in enumerate(horizons):
        vT = T - h + 1
        F_h = F_ep[:, :vT, hi]
        Yt_h = Y_tilde[:, :vT, hi]
        pt_score = 2.0 * F_h * Yt_h - F_h.square()
        if mask_ep is None:
            scores[:, hi] = pt_score.mean(dim=1).cpu().numpy()
            y_var = Yt_h.var(dim=1).clamp(min=1e-12).cpu().numpy()
        else:
            mk = mask_ep[:, :vT].float()
            cnt = mk.sum(dim=1).clamp(min=1.0)
            scores[:, hi] = ((pt_score * mk).sum(dim=1) / cnt).cpu().numpy()
            mu_y = (Yt_h * mk).sum(dim=1, keepdim=True) / cnt[:, None]
            y_var = (((Yt_h - mu_y).square() * mk).sum(dim=1) / cnt).clamp(min=1e-12).cpu().numpy()
        r2s[:, hi] = scores[:, hi] / y_var
    return {"ep_scores": scores, "ep_r2": r2s}


# ---------------------------------------------------------------------------
# Fast MLP contrast learner: s -> g_MLP(s) in R^{6 x H}, F(s, z) = g(s)^T (0.1 z)
# ---------------------------------------------------------------------------
class GradContrastMLP(nn.Module):
    def __init__(self, in_dim: int, n_horizons: int, width: int = 128):
        super().__init__()
        self.H = n_horizons
        self.net = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 6 * n_horizons),
        )

    def forward(self, s: torch.Tensor, eps_a: torch.Tensor) -> torch.Tensor:
        g = self.net(s).view(-1, 6, self.H)
        return (g * eps_a[:, :, None]).sum(dim=1)  # (N, H), exact E[F | s] = 0!


def fit_grad_mlp(
    S_tr: torch.Tensor,
    Eps_tr: torch.Tensor,
    Yt_tr: torch.Tensor,
    S_val: torch.Tensor,
    Eps_val: torch.Tensor,
    Yt_val: torch.Tensor,
    steps: int = 240,
    batch_size: int = 2048,
    seed: int = 7,
) -> GradContrastMLP:
    torch.manual_seed(seed)
    H = Yt_tr.shape[1]
    y_std = Yt_tr.std(0).clamp(min=1e-4)
    Yn_tr = Yt_tr / y_std
    Yn_val = Yt_val / y_std

    model = GradContrastMLP(S_tr.shape[1], H, width=128).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    N = len(S_tr)
    best_per_h = np.full(H, -1e18)
    best_states = [{k: v.detach().clone() for k, v in model.state_dict().items()} for _ in range(H)]
    best_overall = -1e18
    best_state_all = {k: v.detach().clone() for k, v in model.state_dict().items()}

    with torch.enable_grad():
        for step in range(steps):
            idx = torch.randint(0, N, (batch_size,), device=DEV)
            F_b = model(S_tr[idx], Eps_tr[idx])
            loss = (F_b.square() - 2.0 * F_b * Yn_tr[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (step + 1) % 30 == 0:
                with torch.no_grad():
                    F_v = model(S_val, Eps_val)
                    sc = (2.0 * F_v * Yn_val - F_v.square()).mean(0)
                    tot = sc.mean().item()
                    if tot > best_overall:
                        best_overall = tot
                        best_state_all = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state_all)
    with torch.no_grad():
        # Rescale output layer per horizon back to raw reward units
        w = model.net[-1].weight.view(6, H, -1)
        b = model.net[-1].bias.view(6, H)
        w.mul_(y_std[None, :, None])
        b.mul_(y_std[None, :])
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Fail-fast Unit Tests (UT1 - UT3)
# ---------------------------------------------------------------------------
def run_unit_tests():
    print("=== Running Unit Tests (UT1-UT3) ===", flush=True)
    torch.manual_seed(123)
    E_tr, E_te, T = 20, 10, 1000
    S_all = torch.randn(E_tr + E_te, T, 17, device=DEV)
    Eps_all = torch.randn(E_tr + E_te, T, 6, device=DEV) * SIG

    V_huge = 1000.0 * (S_all[:, :, 0] + 0.5 * torch.sin(S_all[:, :, 1]))
    contrast_true = 15.0 * Eps_all[:, :, 0] + 10.0 * S_all[:, :, 0] * Eps_all[:, :, 1]
    true_var = contrast_true[E_tr:].square().mean().item()

    s_rf = WideReluRF(17, STATE_RF_DIM, seed=11)
    b_rf = WideReluRF(17, BASE_RF_DIM, seed=12)

    S_tr_f, Eps_tr_f = S_all[:E_tr].reshape(-1, 17), Eps_all[:E_tr].reshape(-1, 6)
    S_te_f, Eps_te_f = S_all[E_tr:].reshape(-1, 17), Eps_all[E_tr:].reshape(-1, 6)
    Phi_tr = tensor_prod_features(s_rf(S_tr_f), Eps_tr_f)
    Phi_te = tensor_prod_features(s_rf(S_te_f), Eps_te_f)

    # UT1: Pure huge state-only Y (std ~ 1000, zero action effect) -> score <= 0, raw cross = 0 +- SE
    W_v = fit_ridge_multi(b_rf(S_tr_f), V_huge[:E_tr].reshape(-1, 1), lam=1.0)
    V_hat_tr = (b_rf(S_tr_f) @ W_v)[:, 0]
    V_hat_te = (b_rf(S_te_f) @ W_v)[:, 0]
    W_null = fit_ridge_multi(Phi_tr, (V_huge[:E_tr].reshape(-1) - V_hat_tr)[:, None], lam=100.0)
    F_null = (Phi_te @ W_null)[:, 0]
    ep_null = (2.0 * F_null * (V_huge[E_tr:].reshape(-1) - V_hat_te) - F_null.square()).view(E_te, T).mean(1).cpu().numpy()
    ep_raw = (2.0 * F_null * V_huge[E_tr:].reshape(-1)).view(E_te, T).mean(1).cpu().numpy()
    se_null = ep_null.std(ddof=1) / math.sqrt(E_te)
    se_raw = ep_raw.std(ddof=1) / math.sqrt(E_te)
    print(f"  UT1_zero_place_leak (V std ~1000): score={ep_null.mean():.4f} ± {se_null:.4f}, raw_cross={ep_raw.mean():.2f} ± {se_raw:.2f}", flush=True)
    assert ep_null.mean() < 2.5 * se_null + 0.05
    assert abs(ep_raw.mean()) < 3.0 * se_raw + 0.5

    # UT2: Known signal contrast_true buried under 30x-larger-std state level -> recovers true_var
    V_med = 50.0 * (S_all[:, :, 0] + 0.5 * torch.sin(S_all[:, :, 1]))
    W_vm = fit_ridge_multi(b_rf(S_tr_f), V_med[:E_tr].reshape(-1, 1), lam=1.0)
    Vm_tr, Vm_te = (b_rf(S_tr_f) @ W_vm)[:, 0], (b_rf(S_te_f) @ W_vm)[:, 0]
    Y_sig_tr = ((V_med[:E_tr] + contrast_true[:E_tr]).reshape(-1) - Vm_tr)[:, None]
    Y_sig_te = (V_med[E_tr:] + contrast_true[E_tr:]).reshape(-1) - Vm_te
    n_fit = 16 * T
    best_sc_v, best_w = -1e30, None
    for lam in LAM_GRID:
        W_try = fit_ridge_multi(Phi_tr[:n_fit], Y_sig_tr[:n_fit], lam=lam)
        Fv = (Phi_tr[n_fit:] @ W_try)[:, 0]
        sc_v = (2.0 * Fv * Y_sig_tr[n_fit:, 0] - Fv.square()).mean().item()
        if sc_v > best_sc_v:
            best_sc_v, best_w = sc_v, W_try
    F_sig = (Phi_te @ best_w)[:, 0]
    ep_sig = (2.0 * F_sig * Y_sig_te - F_sig.square()).view(E_te, T).mean(1).cpu().numpy()
    se_sig = ep_sig.std(ddof=1) / math.sqrt(E_te)
    ratio = ep_sig.mean() / true_var
    print(f"  UT2_signal_recovery (true_var={true_var:.3f}): score={ep_sig.mean():.3f} ± {se_sig:.3f} (ratio={ratio:.3f})", flush=True)
    assert 0.75 < ratio < 1.15

    # UT3: Deliberately leaking state (+0.05 * s_0) into Eps triggers huge raw_cross -> null catches it!
    Eps_bad_tr = Eps_tr_f.clone()
    Eps_bad_tr[:, 0] += 0.05 * S_tr_f[:, 0]
    Eps_bad_te = Eps_te_f.clone()
    Eps_bad_te[:, 0] += 0.05 * S_te_f[:, 0]
    Phi_btr = tensor_prod_features(s_rf(S_tr_f), Eps_bad_tr)
    Phi_bte = tensor_prod_features(s_rf(S_te_f), Eps_bad_te)
    W_bad = fit_ridge_multi(Phi_btr, V_huge[:E_tr].reshape(-1, 1), lam=10.0)
    F_bad = (Phi_bte @ W_bad)[:, 0]
    leak_sc = (2.0 * F_bad * V_huge[E_tr:].reshape(-1)).mean().item()
    print(f"  UT3_bad_centering_caught (+0.05*s_0 leak on V_huge): raw_cross={leak_sc:.1f}", flush=True)
    assert leak_sc > 10000.0
    print("=== All Unit Tests PASSED ===\n", flush=True)


# ---------------------------------------------------------------------------
# Main analysis across a family of saved lives
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_family(label: str, lives: list[str], s_rf: WideReluRF, b_rf: WideReluRF, run_mlp: bool = True):
    print(f"=== FAMILY: {label} ({len(lives)} lives) ===", flush=True)
    H = len(HORIZONS)
    D_FEAT = 6 * STATE_RF_DIM
    TR_EPS = list(range(20, 40))       # 20 training episodes
    VAL_EPS = list(range(40, 45))      # 5 validation episodes (lambda selection)
    SAME_EPS = list(range(45, 50))     # 5 held-out same-regime episodes
    LAT10_EPS = list(range(55, 65))    # 10 later episodes (+15..+24 past train)
    LAT40_EPS = list(range(85, 95))    # 10 far-later episodes (+45..+54 past train)

    # Preload lives + verify bit-exact PRNG noise replay at ckpt_ep49
    cache = []
    max_verify_rms = 0.0
    t_load = time.time()
    for name in lives:
        r = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        c49 = torch.load(f"{HOME}/{name}/ckpt_ep49.pt", map_location=DEV, weights_only=False)
        S_raw = r["S"].float().to(DEV).view(100, 1000, 17)
        A_raw = r["A"].float().to(DEV).view(100, 1000, 6)
        R_raw = r["R"].float().to(DEV).view(100, 1000)

        # Replay exact N(0, I_6) pre-clip noise stream and verify against ckpt_ep49 at step=50000
        z_all = drawn_noise(c49["args"], turns=100000)
        step = int(c49["step"])
        actor = ActorNet(17, 6, c49["args"]["act_width"]).to(DEV)
        actor.load_state_dict(c49["actor"])
        m50 = actor(S_raw.view(-1, 17)[step : step + 1], c49["obs_mean"].to(DEV), c49["obs_std"].to(DEV)).clamp(-1, 1)
        a_rec = (m50 + SIG * z_all[step : step + 1]).clamp(-1, 1)
        v_rms = (A_raw.view(-1, 6)[step : step + 1] - a_rec).square().mean().sqrt().item()
        max_verify_rms = max(max_verify_rms, v_rms)
        assert v_rms < 1e-4, f"PRNG noise mismatch on {name}: rms={v_rms}"

        # Executed action variance at ep 50 right after ckpt_ep49 (for honest support reporting)
        m_ep50 = actor(S_raw[50], c49["obs_mean"].to(DEV), c49["obs_std"].to(DEV)).clamp(-1, 1)
        exec_var50 = (A_raw[50] - m_ep50).square().sum(dim=-1).mean().item()

        Eps_all = (SIG * z_all).view(100, 1000, 6)
        S_tr_raw = S_raw[TR_EPS].reshape(-1, 17)
        s_mu = S_tr_raw.mean(0)
        s_sd = S_tr_raw.std(0).clamp(min=1e-4)
        S_norm = ((S_raw - s_mu) / s_sd).clamp(-10.0, 10.0)
        Y_all = forward_sums(R_raw, HORIZONS)

        # State-only baseline V_n(s) fitted strictly on valid starts t <= 1000 - h
        Psi_b_tr = b_rf(S_norm[TR_EPS].reshape(-1, 17)).view(len(TR_EPS), 1000, BASE_RF_DIM)
        Psi_b_va = b_rf(S_norm[VAL_EPS].reshape(-1, 17)).view(len(VAL_EPS), 1000, BASE_RF_DIM)
        W_v = torch.zeros((BASE_RF_DIM, H), device=DEV, dtype=torch.float32)
        W_v_null = torch.zeros((BASE_RF_DIM, H), device=DEV, dtype=torch.float32)
        for hi, h in enumerate(HORIZONS):
            vT = 1000 - h + 1
            W_v[:, hi : hi + 1] = fit_ridge_multi(
                Psi_b_tr[:, :vT].reshape(-1, BASE_RF_DIM), Y_all[TR_EPS, :vT, hi].reshape(-1, 1), lam=50.0
            )
            W_v_null[:, hi : hi + 1] = fit_ridge_multi(
                Psi_b_va[:, :vT].reshape(-1, BASE_RF_DIM), Y_all[VAL_EPS, :vT, hi].reshape(-1, 1), lam=50.0
            )

        cache.append({
            "name": name,
            "S_raw": S_raw,
            "S_norm": S_norm,
            "s_mu": s_mu,
            "s_sd": s_sd,
            "A": A_raw,
            "Eps": Eps_all,
            "Y": Y_all,
            "W_v": W_v,
            "W_v_null": W_v_null,
            "exec_var50": exec_var50,
        })
    print(f"  loaded {len(lives)} lives + verified bit-exact PRNG noise (max rms={max_verify_rms:.2e}) in {time.time() - t_load:.1f}s", flush=True)

    def _feat(item, eps, s_mu_ov=None, s_sd_ov=None):
        S_e = item["S_norm"][eps] if s_mu_ov is None else ((item["S_raw"][eps] - s_mu_ov) / s_sd_ov).clamp(-10.0, 10.0)
        Eps_e = item["Eps"][eps]
        A_e = item["A"][eps]
        Phi = tensor_prod_features(s_rf(S_e.reshape(-1, 17)), Eps_e.reshape(-1, 6)).view(len(eps), 1000, D_FEAT)
        unclip = (A_e.abs() < 0.999).float().mean().item()
        eff_var = (Eps_e.square() * (A_e.abs() < 0.999).float()).sum(dim=-1).mean().item()
        return S_e, Eps_e, Phi, unclip, eff_var

    SPLIT_KEYS = ("same_ep", "later_+10", "later_+40", "near_half", "far_tail20", "other_life", "null_cross", "null_raw")
    res_rf = {k: [] for k in SPLIT_KEYS}
    res_r2 = {k: [] for k in SPLIT_KEYS}
    res_effvar = {k: [] for k in SPLIT_KEYS}
    res_unclip = {k: [] for k in SPLIT_KEYS}
    res_reg_seen, res_reg_far = [], []
    res_mlp = {k: [] for k in ("same_ep", "later_+10", "later_+40", "far_tail20", "other_life")}
    MLP_H_IDX = [0, 1, 2, 3]

    t_fit = time.time()
    for j, item in enumerate(cache):
        S_tr, Eps_tr, Phi_tr, _, _ = _feat(item, TR_EPS)
        S_va, Eps_va, Phi_va, _, _ = _feat(item, VAL_EPS)
        S_sa, Eps_sa, Phi_sa, uc_sa, ev_sa = _feat(item, SAME_EPS)
        S_10, Eps_10, Phi_10, uc_10, ev_10 = _feat(item, LAT10_EPS)
        S_40, Eps_40, Phi_40, uc_40, ev_40 = _feat(item, LAT40_EPS)

        V_tr = (b_rf(S_tr.reshape(-1, 17)) @ item["W_v"]).view(len(TR_EPS), 1000, H)
        V_va = (b_rf(S_va.reshape(-1, 17)) @ item["W_v"]).view(len(VAL_EPS), 1000, H)
        V_sa = (b_rf(S_sa.reshape(-1, 17)) @ item["W_v"]).view(len(SAME_EPS), 1000, H)
        V_10 = (b_rf(S_10.reshape(-1, 17)) @ item["W_v"]).view(len(LAT10_EPS), 1000, H)
        V_40 = (b_rf(S_40.reshape(-1, 17)) @ item["W_v"]).view(len(LAT40_EPS), 1000, H)

        # Fit ridge per horizon strictly on valid starts t < 1000 - h + 1; select lam on validation ep 40..44
        Yt_tr_ep = item["Y"][TR_EPS] - V_tr
        best_W = torch.zeros((D_FEAT, H), device=DEV, dtype=torch.float32)
        for hi, h in enumerate(HORIZONS):
            vT = 1000 - h + 1
            Ph = Phi_tr[:, :vT].reshape(-1, D_FEAT).double()
            Yh = Yt_tr_ep[:, :vT, hi].reshape(-1, 1).double()
            Gh = Ph.mT @ Ph
            Bh = Ph.mT @ Yh
            best_v, best_w = -1e30, None
            Phi_va_h = Phi_va[:, :vT].reshape(-1, D_FEAT)
            Yt_va_h = item["Y"][VAL_EPS, :vT, hi] - V_va[:, :vT, hi]
            for lam in LAM_GRID:
                Gl = Gh.clone()
                Gl.diagonal().add_(lam)
                wl = torch.cholesky_solve(Bh, torch.linalg.cholesky(Gl)).float()[:, 0]
                Fv = (Phi_va_h @ wl).view(len(VAL_EPS), vT)
                sc_v = (2.0 * Fv * Yt_va_h - Fv.square()).mean().item()
                if sc_v > best_v:
                    best_v, best_w = sc_v, wl
            best_W[:, hi] = best_w

        def _eval_rf(Phi_s, Y_s, V_s, mask=None):
            F_s = (Phi_s.reshape(-1, D_FEAT) @ best_W).view(len(Phi_s), 1000, H)
            return score_episodes(F_s, Y_s, V_s, mask_ep=mask), F_s

        # 1. same_ep
        s_sa, F_sa = _eval_rf(Phi_sa, item["Y"][SAME_EPS], V_sa)
        res_rf["same_ep"].append(s_sa["ep_scores"].mean(0))
        res_r2["same_ep"].append(s_sa["ep_r2"].mean(0))
        res_effvar["same_ep"].append(ev_sa)
        res_unclip["same_ep"].append(uc_sa)

        # 2. later +10 and +40
        s_10, _ = _eval_rf(Phi_10, item["Y"][LAT10_EPS], V_10)
        s_40, _ = _eval_rf(Phi_40, item["Y"][LAT40_EPS], V_40)
        res_rf["later_+10"].append(s_10["ep_scores"].mean(0))
        res_r2["later_+10"].append(s_10["ep_r2"].mean(0))
        res_effvar["later_+10"].append(ev_10)
        res_unclip["later_+10"].append(uc_10)
        res_rf["later_+40"].append(s_40["ep_scores"].mean(0))
        res_r2["later_+40"].append(s_40["ep_r2"].mean(0))
        res_effvar["later_+40"].append(ev_40)
        res_unclip["later_+40"].append(uc_40)

        # 3. near_half vs far_tail20 (nearest-neighbor state distance to train subsample on ep 45..49 + 55..64)
        S_sub_tr = S_tr.reshape(-1, 17)[::5]
        S_pool = torch.cat((S_sa, S_10), dim=0)
        Phi_pool = torch.cat((Phi_sa, Phi_10), dim=0)
        Y_pool = torch.cat((item["Y"][SAME_EPS], item["Y"][LAT10_EPS]), dim=0)
        V_pool = torch.cat((V_sa, V_10), dim=0)
        d_min = torch.cdist(S_pool.reshape(-1, 17), S_sub_tr).min(dim=1).values.view(len(S_pool), 1000)
        q50, q80 = torch.quantile(d_min.reshape(-1), torch.tensor([0.50, 0.80], device=DEV))
        s_near, _ = _eval_rf(Phi_pool, Y_pool, V_pool, mask=(d_min <= q50))
        s_far, _ = _eval_rf(Phi_pool, Y_pool, V_pool, mask=(d_min >= q80))
        res_rf["near_half"].append(s_near["ep_scores"].mean(0))
        res_r2["near_half"].append(s_near["ep_r2"].mean(0))
        res_effvar["near_half"].append(ev_sa)
        res_unclip["near_half"].append(uc_sa)
        res_rf["far_tail20"].append(s_far["ep_scores"].mean(0))
        res_r2["far_tail20"].append(s_far["ep_r2"].mean(0))
        res_effvar["far_tail20"].append(ev_10)
        res_unclip["far_tail20"].append(uc_10)

        # 4. Built-in place-leakage null checks on same_ep (pure state-only Y_null, WITHOUT -F^2!)
        Y_null_sa = (b_rf(S_sa.reshape(-1, 17)) @ item["W_v_null"]).view(len(SAME_EPS), 1000, H)
        nc, nr = np.zeros(H), np.zeros(H)
        for hi, h in enumerate(HORIZONS):
            vT = 1000 - h + 1
            nc[hi] = (2.0 * F_sa[:, :vT, hi] * (Y_null_sa[:, :vT, hi] - V_sa[:, :vT, hi])).mean().item()
            nr[hi] = (2.0 * F_sa[:, :vT, hi] * Y_null_sa[:, :vT, hi]).mean().item()
        res_rf["null_cross"].append(nc)
        res_rf["null_raw"].append(nr)
        res_r2["null_cross"].append(np.zeros(H))
        res_r2["null_raw"].append(np.zeros(H))
        res_effvar["null_cross"].append(ev_sa)
        res_effvar["null_raw"].append(ev_sa)
        res_unclip["null_cross"].append(uc_sa)
        res_unclip["null_raw"].append(uc_sa)

        # 5. Posture-region holdout (fit pitch <= q50 in train, grade on <= q50 vs >= q75 in ep 45..49)
        pitch_tr_ep = item["S_raw"][TR_EPS, :, 1]
        p50, p75 = torch.quantile(pitch_tr_ep.reshape(-1), torch.tensor([0.50, 0.75], device=DEV))
        mk_tr_lo_ep = (pitch_tr_ep <= p50)
        mk_va_lo_ep = (item["S_raw"][VAL_EPS, :, 1] <= p50)
        W_reg = torch.zeros((D_FEAT, H), device=DEV, dtype=torch.float32)
        for hi, h in enumerate(HORIZONS[:4]):
            vT = 1000 - h + 1
            mk_h = mk_tr_lo_ep[:, :vT].reshape(-1)
            Ph = Phi_tr[:, :vT].reshape(-1, D_FEAT)[mk_h].double()
            Yh = Yt_tr_ep[:, :vT, hi].reshape(-1, 1)[mk_h].double()
            Gh = Ph.mT @ Ph
            Bh = Ph.mT @ Yh
            best_v, best_w = -1e30, None
            mk_vh = mk_va_lo_ep[:, :vT]
            Yt_vh = item["Y"][VAL_EPS, :vT, hi] - V_va[:, :vT, hi]
            Phi_va_h = Phi_va[:, :vT].reshape(-1, D_FEAT)
            for lam in LAM_GRID:
                Gl = Gh.clone()
                Gl.diagonal().add_(lam)
                wl = torch.cholesky_solve(Bh, torch.linalg.cholesky(Gl)).float()[:, 0]
                Fv = (Phi_va_h @ wl).view(len(VAL_EPS), vT)
                sc_v = ((2.0 * Fv * Yt_vh - Fv.square())[mk_vh]).mean().item()
                if sc_v > best_v:
                    best_v, best_w = sc_v, wl
            W_reg[:, hi] = best_w
        F_sa_reg = (Phi_sa.reshape(-1, D_FEAT) @ W_reg).view(len(SAME_EPS), 1000, H)
        pitch_sa = item["S_raw"][SAME_EPS, :, 1]
        res_reg_seen.append(score_episodes(F_sa_reg, item["Y"][SAME_EPS], V_sa, mask_ep=(pitch_sa <= p50))["ep_scores"].mean(0))
        res_reg_far.append(score_episodes(F_sa_reg, item["Y"][SAME_EPS], V_sa, mask_ep=(pitch_sa >= p75))["ep_scores"].mean(0))

        # 6. Cross-life transfer (other_life): grade life j's best_W on life (j+1) ep 45..49,
        #    using life (j+1)'s OWN exact noise z_t and state baseline!
        other = cache[(j + 1) % len(cache)]
        S_ot, Eps_ot, Phi_ot, uc_ot, ev_ot = _feat(other, SAME_EPS, s_mu_ov=item["s_mu"], s_sd_ov=item["s_sd"])
        V_ot = (b_rf(other["S_norm"][SAME_EPS].reshape(-1, 17)) @ other["W_v"]).view(len(SAME_EPS), 1000, H)
        s_ot, _ = _eval_rf(Phi_ot, other["Y"][SAME_EPS], V_ot)
        res_rf["other_life"].append(s_ot["ep_scores"].mean(0))
        res_r2["other_life"].append(s_ot["ep_r2"].mean(0))
        res_effvar["other_life"].append(ev_ot)
        res_unclip["other_life"].append(uc_ot)

        # 7. Standard MLP comparison (n = 1, 3, 10, 30)
        if run_mlp:
            tr_sl = slice(0, 970)
            mlp = fit_grad_mlp(
                S_tr[:, tr_sl].reshape(-1, 17), Eps_tr[:, tr_sl].reshape(-1, 6),
                (item["Y"][TR_EPS, tr_sl] - V_tr[:, tr_sl])[..., MLP_H_IDX].reshape(-1, 4),
                S_va[:, tr_sl].reshape(-1, 17), Eps_va[:, tr_sl].reshape(-1, 6),
                (item["Y"][VAL_EPS, tr_sl] - V_va[:, tr_sl])[..., MLP_H_IDX].reshape(-1, 4),
                steps=240, seed=7 + j,
            )
            h4 = tuple(HORIZONS[i] for i in MLP_H_IDX)
            Eps_pool = torch.cat((Eps_sa, Eps_10), dim=0)
            for key, S_e, Eps_e, Y_e, V_e, mk in (
                ("same_ep", S_sa, Eps_sa, item["Y"][SAME_EPS], V_sa, None),
                ("later_+10", S_10, Eps_10, item["Y"][LAT10_EPS], V_10, None),
                ("later_+40", S_40, Eps_40, item["Y"][LAT40_EPS], V_40, None),
                ("far_tail20", S_pool, Eps_pool, Y_pool, V_pool, (d_min >= q80)),
                ("other_life", S_ot, Eps_ot, other["Y"][SAME_EPS], V_ot, None),
            ):
                F_m = mlp(S_e.reshape(-1, 17), Eps_e.reshape(-1, 6)).view(len(S_e), 1000, 4)
                res_mlp[key].append(score_episodes(F_m, Y_e[..., MLP_H_IDX], V_e[..., MLP_H_IDX], horizons=h4, mask_ep=mk)["ep_scores"].mean(0))

    print(f"  fitted & evaluated {len(lives)} lives in {time.time() - t_fit:.1f}s (ep50 exact exec_var={np.mean([c['exec_var50'] for c in cache]):.4f})", flush=True)

    def _fmt(arr):
        a = np.asarray(arr)
        mu = a.mean(0)
        se = a.std(0, ddof=1) / math.sqrt(len(a))
        return mu, se

    print(f"\n--- [{label}] PART (a): CREDIT HORIZON (`arc_rf`, exact PRNG z_t, mean ± SE across {len(lives)} lives) ---")
    print("  split        | eff_var (unclip) | " + " | ".join(f"n={h:3d}           " for h in HORIZONS))
    for key in ("same_ep", "null_cross", "null_raw"):
        mu, se = _fmt(res_rf[key])
        ev = float(np.mean(res_effvar[key]))
        uc = float(np.mean(res_unclip[key]))
        cols = " | ".join(f"{mu[i]:+7.3f}±{se[i]:6.3f}" for i in range(H))
        print(f"  {key:12s} | {ev:7.4f} ({uc:5.3f})  | {cols}")
    mu_sa, se_sa = _fmt(res_rf["same_ep"])
    mu_r2, _ = _fmt(res_r2["same_ep"])
    print("  same_ep R^2  |                  | " + " | ".join(f"{mu_r2[i]:15.4f}" for i in range(H)))
    print("  sqrt(max S,0)|                  | " + " | ".join(f"{math.sqrt(max(mu_sa[i], 0.0)):15.3f}" for i in range(H)))
    print("  same_ep t-st |                  | " + " | ".join(f"{mu_sa[i] / max(se_sa[i], 1e-12):15.2f}" for i in range(H)))

    print(f"\n--- [{label}] PART (b): SHARING / TRANSFER (`arc_rf`, exact PRNG z_t) ---")
    for key in ("same_ep", "later_+10", "later_+40", "near_half", "far_tail20", "other_life"):
        mu, se = _fmt(res_rf[key])
        ev = float(np.mean(res_effvar[key]))
        uc = float(np.mean(res_unclip[key]))
        cols = " | ".join(f"{mu[i]:+7.3f}±{se[i]:6.3f}" for i in range(H))
        print(f"  {key:12s} | {ev:7.4f} ({uc:5.3f})  | {cols}")
    print("  Transfer retention (mean / same_ep mean) for n = 1, 3, 10, 30:")
    for key in ("later_+10", "later_+40", "near_half", "far_tail20", "other_life"):
        mu, _ = _fmt(res_rf[key])
        rats = " | ".join(f"n={HORIZONS[i]:2d}: {100.0 * mu[i] / max(mu_sa[i], 1e-9):5.1f}%" for i in range(4))
        print(f"    {key:12s}: {rats}")

    mu_rs, se_rs = _fmt(res_reg_seen)
    mu_rf, se_rf = _fmt(res_reg_far)
    print("  Posture-region holdout (fit pitch <= q50, grade on <= q50 vs >= q75 in ep 45..49):")
    print("    seen (<=q50): " + " | ".join(f"n={HORIZONS[i]:2d}: {mu_rs[i]:+6.3f}±{se_rs[i]:5.3f}" for i in range(4)))
    print("    far  (>=q75): " + " | ".join(f"n={HORIZONS[i]:2d}: {mu_rf[i]:+6.3f}±{se_rf[i]:5.3f} ({100.0*mu_rf[i]/max(mu_rs[i],1e-9):5.1f}%)" for i in range(4)))

    if run_mlp:
        print(f"\n--- [{label}] STANDARD MLP CHECK (2x128 SiLU s->g(s), n = 1, 3, 10, 30) ---")
        mu_m0, _ = _fmt(res_mlp["same_ep"])
        for key in ("same_ep", "later_+10", "later_+40", "far_tail20", "other_life"):
            mu, se = _fmt(res_mlp[key])
            cols = " | ".join(f"n={HORIZONS[i]:2d}: {mu[i]:+6.3f}±{se[i]:5.3f} ({100.0*mu[i]/max(mu_m0[i],1e-9):5.1f}%)" for i in range(4))
            print(f"    {key:12s}: {cols}")
    print("", flush=True)


def main():
    t0 = time.time()
    configure_runtime()
    run_unit_tests()

    s_rf = WideReluRF(17, STATE_RF_DIM, seed=101)
    b_rf = WideReluRF(17, BASE_RF_DIM, seed=102)

    K_nat = torch.load(f"{HOME}/how_unsure/natural.pt", map_location="cpu", weights_only=False)
    run_family("natural (16 rising lives)", K_nat["lives"], s_rf, b_rf, run_mlp=True)
    run_family("stuck (7 back-crawl lives)", STUCK_LIVES, s_rf, b_rf, run_mlp=True)

    print(f"Total wall-clock time: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
