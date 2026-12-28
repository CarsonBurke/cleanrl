"""PRE-REGISTERED COARSE RESOLVENT TEST AGAINST slope_bank_{0,1}.pt (per Lead 0c38ebfe):
Tests the chaotic linear-response prediction on HalfCheetah (both lives, 10,000 lived rows, current rule = rule_10):
- Off-policy 1-step Bellman equation for the CURRENT rule pi_10:
    Q(s_t, a_t) - 0.99 * Q(s_{t+1}, pi_10(s_{t+1})) = r_t
  solved on all 9,990 non-boundary lived transitions (ZERO simulator, ZERO model draws).
- Smooth family of growing resolution (coarse -> fine):
    1) poly1 (linear Q, 24 params), poly2_bres (degree-2 poly, 300 params), poly2_lstd (Galerkin LSTDQ, 300 params)
    2) Exact 9,990 x 9,990 Gaussian RBF Bellman-kernel resolvent Q(z) = b_0 + f(z) with b_0 ~ N(0, 1/(1-G)^2)
       and k_L(u, v) = exp(-||u - v||^2 / (2 L^2)) across 10 lengthscales from ultra-coarse to fine:
       L in (32.0, 20.0, 12.0, 8.0, 5.0, 3.5, 2.5, 1.8, 1.2, 0.8)  (resolution = 1 / L).
- PRE-REGISTERED RESOLUTION-SELECTION RULES (using ONLY the 10,000 lived rows, stated BEFORE scoring):
    * PRIMARY RULE (Rule 1 - Held-out multi-step off-policy telescoping error E_50):
      Using 5-fold episode-blocked CV (2 episodes per fold: 0-1, 2-3, 4-5, 6-7, 8-9), compute the exact
      off-policy 1-step TD residual delta_t = r_t + 0.99 Q_fold(s_{t+1}, pi_10(s_{t+1})) - Q_fold(s_t, a_t)
      on held-out policy episodes (1..9), and form the 50-step discounted telescoping sum
      E_50(t) = sum_{k=0}^{49} 0.99^k delta_{t+k} (identically 0 for the true Q^{pi_10} on ANY off-policy episode,
      low-pass filtering high-frequency chaotic ripples while catching persistent value errors).
      Pick (L, lam_rel) minimizing held-out RMSE(E_50) across episodes 1..9!
    * SECONDARY RULE (Rule 2 - AR(1) path-correlated misfit marginal evidence):
      Fit r ~ N(0, a * (1 + K_bell(L)) + sigma_e^2 * Sigma_AR1(rho)) by exact marginal likelihood over
      (L, lam_rel, rho in {0.0, 0.5, 0.8, 0.95}) on all 9,990 rows; compare rho > 0 (path-correlated misfit)
      against rho = 0 (i.i.d. misfit, as in value_memory).
    * Also report 1-step held-out Bellman CV RMSE(E_1) pick as a contrast.
- Scoring against /var/tmp/oab/leak/slope_bank_{life}.pt (100 random actor changes, chance +-0.10):
    score = corr(g . change(m), true_slope(m)) on ep10 (first 256 places) and ep10_49 (last 256 places).
    Pre-registered target: > +0.50 in BOTH lives; < +0.30 in either means it isn't there.
    Shows the ENTIRE curve across resolution L (not a picked best), plus the exact score at each pre-registered pick.

Usage: .venv/bin/python -u /var/tmp/oab/neon/coarse_resolvent_bank.py LIFE
"""
import sys, os, math, time
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, ".")
from cleanrl.shared.runtime import configure_runtime
configure_runtime()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

LEAK = "/var/tmp/oab/leak/"
NEON = "/var/tmp/oab/neon/"
life = int(sys.argv[1])
dev = "cuda"
dd = torch.double
N_ROWS = 10000
G = 0.99
EPS, M_BANK = 0.05, 100
ENC_LEN = (17 + 1) * 256 + 2 * (256 + 1) * 256  # 136,192
ACT_LEN = (35 + 1) * 256 + (530 + 1) * 256 + (256 + 1) * 256 + (256 + 1) * 12  # 214,028
L_GRID = (32.0, 20.0, 12.0, 8.0, 5.0, 3.5, 2.5, 1.8, 1.2, 0.8)
LAM_REL_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
RHO_GRID = (0.0, 0.5, 0.8, 0.95)
K_TELE = 50
begun = time.time()

log = SummaryWriter(f"runs/HalfCheetah-v4__coarse_resolvent_bank_life{life}__1__{int(begun)}")

# --- Load saved data and slope_bank (ZERO simulator!)
bank = torch.load(f"{LEAK}slope_bank_{life}.pt", weights_only=False, map_location="cpu")
true_ep10 = bank["true"][:, :256].mean(1)
true_ep10_49 = bank["true"][:, 256:].mean(1)
kept11 = torch.load(LEAK + "varied_rules_11000.pt", weights_only=False, map_location="cpu")
v_data = torch.load(LEAK + "varied_lives_50000.pt", weights_only=False, mmap=True, map_location="cpu")
rows_10k = v_data["rows"][life, :N_ROWS].double()
rule0_np = kept11["rules"][10][life].copy()
pay_want = np.eye(18, dtype=np.float32)[0]
want_vec_gpu = torch.tensor(pay_want, device=dev, dtype=torch.float32)

def policy_forward_diff(w_full, s_gpu):
    at = 0
    norm = lambda z: z / z.abs().mean(-1, keepdim=True).clamp(min=1e-8)
    elu, relu = torch.nn.functional.elu, torch.relu
    want = want_vec_gpu.expand(len(s_gpu), 18)
    def dense(z, inp, out):
        nonlocal at
        W = w_full[at:at + inp * out].view(inp, out)
        b = w_full[at + inp * out:at + (inp + 1) * out]
        at += (inp + 1) * out
        return z @ W + b
    z = norm(dense(elu(dense(elu(dense(s_gpu, 17, 256)), 256, 256)), 256, 256))
    y = norm(dense(torch.cat([s_gpu, want], 1), 35, 256))
    y = relu(dense(relu(dense(torch.cat([y, z, want], 1), 530, 256)), 256, 256))
    pre = dense(y, 256, 12)[:, :6]
    assert at == len(w_full)
    return pre.tanh()

s_10k_gpu = rows_10k[:, :17].float().to(dev)
sn_10k_gpu = rows_10k[:, 23:40].float().to(dev)
a_10k_gpu = rows_10k[:, 17:23].float().to(dev)
r_10k_gpu = rows_10k[:, 57].double().to(dev)
w_enc_const = torch.tensor(rule0_np[:ENC_LEN], device=dev, dtype=torch.float32)
w_full_const = torch.tensor(rule0_np, device=dev, dtype=torch.float32)

with torch.no_grad():
    a0_10k = policy_forward_diff(w_full_const, s_10k_gpu)
    an0_10k = policy_forward_diff(w_full_const, sn_10k_gpu)

# Reconstruct the exact 100 actor changes from slope_bank.py (identical rng [2718, m] & calibration!)
def make_bank_changes():
    ds = []
    for m in range(M_BANK):
        d = np.random.default_rng([2718, m]).standard_normal(ACT_LEN).astype(np.float32)
        d[-257 * 12:].reshape(257, 12)[:, 6:] = 0.0
        d = np.concatenate([np.zeros(ENC_LEN, dtype=np.float32), d])
        g = torch.tensor(d, device=dev)
        lo, hi = 0.0, 0.02
        with torch.no_grad():
            size = lambda c: sum((policy_forward_diff(w_full_const + h * c * g, s_10k_gpu[::5]) - a0_10k[::5]).square().mean() for h in (1, -1)).div(2).sqrt().item()
            while size(hi) < EPS:
                hi *= 2.0
            for _ in range(16):
                c = 0.5 * (lo + hi)
                lo, hi = (c, hi) if size(c) < EPS else (lo, c)
        ds.append(c * d)
    return np.stack(ds, axis=0)  # (100, 350220)

D_bank = make_bank_changes()  # (100, 350220)
# Sanity check: score bank's saved critic_gradient against true slopes!
crit_pred = D_bank @ bank["critic_gradient"]
print(f"== life {life}: slope_bank loaded ({time.time()-begun:.1f}s) | TD7 critic sanity corr = {np.corrcoef(crit_pred, true_ep10)[0,1]:+.3f} / {np.corrcoef(crit_pred, true_ep10_49)[0,1]:+.3f}", flush=True)

def chain_to_w_actor(ga_10k, sl=slice(0, N_ROWS)):
    w_act = torch.tensor(rule0_np[ENC_LEN:], device=dev, dtype=torch.float32, requires_grad=True)
    w_full = torch.cat([w_enc_const, w_act])
    s_use = s_10k_gpu[sl]
    g_use = ga_10k[sl]
    tot = torch.zeros((), device=dev, dtype=torch.float32)
    for bs, ga in zip(s_use.split(2000), g_use.split(2000)):
        tot = tot + (policy_forward_diff(w_full, bs) * ga).sum()
    (tot / len(s_use)).backward()
    g_act = w_act.grad.detach().clone()
    g_act[-257 * 12:].view(257, 12)[:, 6:] = 0.0
    return np.concatenate([np.zeros(ENC_LEN, dtype=np.float32), g_act.cpu().numpy()])

def score_grad(g_vec):
    pred = D_bank @ g_vec
    r0 = float(np.corrcoef(pred, true_ep10)[0, 1])
    r1 = float(np.corrcoef(pred, true_ep10_49)[0, 1])
    return r0, r1, float(pred.std())

# --- Prepare all 9,990 non-boundary transitions (999 per episode x 10 episodes)
idx_all = torch.arange(N_ROWS, device=dev)
valid_idx = idx_all[(idx_all % 1000) != 999]  # 9,990 rows = 10 episodes x 999 steps
N_TR = len(valid_idx)
ep_of_tr = (valid_idx // 1000).cpu().numpy()  # 0..9, 999 each
fold_id = ep_of_tr // 2                        # 5 folds of 2 episodes each

z_lived = torch.cat([s_10k_gpu[valid_idx], a_10k_gpu[valid_idx]], dim=1).double()
z_next_pi = torch.cat([sn_10k_gpu[valid_idx], an0_10k[valid_idx]], dim=1).double()
z_eval_pi = torch.cat([s_10k_gpu, a0_10k], dim=1).double()
r_tr = r_10k_gpu[valid_idx]

mz = z_lived.mean(0)
sz = z_lived.std(0).clamp(min=1e-6)
u_lived = (z_lived - mz) / sz
u_next = (z_next_pi - mz) / sz
u_eval = (z_eval_pi - mz) / sz

# Helper: compute held-out RMSE(E_1) and RMSE(E_K) on policy episodes 1..9 from a (9990,) vector of held-out 1-step TD residuals delta_cv
disc_K = torch.tensor(G ** np.arange(K_TELE), device=dev, dtype=dd)

def tele_metrics(delta_cv_9990):
    """Given out-of-fold delta_t = r_t + G Q(z'_t) - Q(z_t) for all 10x999 rows,
    compute RMSE(E_1) and RMSE(E_50) strictly on policy episodes 1..9 (skipping uniform ep 0)."""
    d_ep = delta_cv_9990.view(10, 999)[1:]  # (9, 999)
    rmse_1 = float(d_ep.square().mean().sqrt().item())
    # Exact 50-step discounted sliding sum inside each episode (9, 950)
    win = d_ep.unfold(1, K_TELE, 1)  # (9, 950, 50)
    e50 = (win * disc_K).sum(-1)
    rmse_50 = float(e50.square().mean().sqrt().item())
    # Also whole-episode discounted return error (first step of each of the 9 episodes + 200-step windows)
    win200 = d_ep.unfold(1, 200, 1)
    d200 = torch.tensor(G ** np.arange(200), device=dev, dtype=dd)
    rmse_200 = float((win200 * d200).sum(-1).square().mean().sqrt().item())
    return rmse_1, rmse_50, rmse_200

# Baseline (zero Q): what is RMSE(E_1, E_50, E_200) of predicting Q = const (r_bar / (1-G))?
r_zero = r_tr - r_tr.mean()
b1, b50, b200 = tele_metrics(r_zero)
print(f"   Baseline (constant Q): held-out RMSE E_1={b1:.3f}, E_50={b50:.2f}, E_200={b200:.2f}", flush=True)

# --- 1. Polynomial coarse baselines: poly1 (24 params) and poly2 (300 params, bres & lstd)
tri_i, tri_j = torch.triu_indices(23, 23, device=dev)
def poly_feat(u, deg):
    if deg == 1:
        return torch.cat([torch.ones((len(u), 1), device=dev, dtype=dd), u], dim=1)
    return torch.cat([torch.ones((len(u), 1), device=dev, dtype=dd), u, u[:, tri_i] * u[:, tri_j]], dim=1)

print("\n=== COARSE POLYNOMIAL RESOLVENTS (deg 1 & deg 2) ===", flush=True)
poly_records = []
for name, deg, mode in (("poly1_bres", 1, "bres"), ("poly2_bres", 2, "bres"), ("poly2_lstd", 2, "lstd")):
    Pt = poly_feat(u_lived, deg)
    Pn = poly_feat(u_next, deg)
    Dp = Pt - G * Pn
    Pdim = Dp.shape[1]
    best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
        delta_cv = torch.zeros(N_TR, device=dev, dtype=dd)
        for f in range(5):
            va = torch.tensor(fold_id == f, device=dev)
            tr = ~va
            if mode == "bres":
                A = (Dp[tr].T @ Dp[tr]) / int(tr.sum()) + lam * torch.eye(Pdim, device=dev, dtype=dd)
                b = (Dp[tr].T @ r_tr[tr]) / int(tr.sum())
            else:
                A = (Pt[tr].T @ Dp[tr]) / int(tr.sum()) + lam * torch.eye(Pdim, device=dev, dtype=dd)
                b = (Pt[tr].T @ r_tr[tr]) / int(tr.sum())
            th = torch.linalg.solve(A, b)
            delta_cv[va] = r_tr[va] - Dp[va] @ th
        e1, e50, e200 = tele_metrics(delta_cv)
        if best is None or e50 < best[0]:
            best = (e50, e1, e200, lam)
    e50, e1, e200, lam_b = best
    if mode == "bres":
        th_full = torch.linalg.solve((Dp.T @ Dp) / N_TR + lam_b * torch.eye(Pdim, device=dev, dtype=dd), (Dp.T @ r_tr) / N_TR)
    else:
        th_full = torch.linalg.solve((Pt.T @ Dp) / N_TR + lam_b * torch.eye(Pdim, device=dev, dtype=dd), (Pt.T @ r_tr) / N_TR)
    av = a0_10k.double().detach().requires_grad_(True)
    u_ev = (torch.cat([s_10k_gpu.double(), av], dim=1) - mz) / sz
    ga = torch.autograd.grad((poly_feat(u_ev, deg) @ th_full).sum(), av)[0].float().detach()
    g_all = chain_to_w_actor(ga, slice(0, N_ROWS))
    g_last2k = chain_to_w_actor(ga, slice(8000, N_ROWS))
    r0, r1, st = score_grad(g_all)
    r0_2k, r1_2k, _ = score_grad(g_last2k)
    print(f"   {name:<11} (lam={lam_b:5g}): E_1={e1:.3f} E_50={e50:5.2f} E_200={e200:5.2f} | rms(dQ/da)={float(ga.square().mean().sqrt()):6.2f} | corr(all10k) {r0:+.3f} / {r1:+.3f} | corr(last2k) {r0_2k:+.3f} / {r1_2k:+.3f}", flush=True)
    log.add_scalar(f"poly/{name}_corr_ep10", r0, life)
    log.add_scalar(f"poly/{name}_corr_ep10_49", r1, life)
    poly_records.append((name, e50, e1, e200, r0, r1, r0_2k, r1_2k))

# --- 2. Precompute exact pairwise distances + block-diagonal AR(1) correlation matrices Sigma_AR1(rho)
with torch.no_grad():
    d2_zz = torch.cdist(u_lived, u_lived, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_zn = torch.cdist(u_lived, u_next, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_nn = torch.cdist(u_next, u_next, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_ez = torch.cdist(u_eval, u_lived, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_en = torch.cdist(u_eval, u_next, compute_mode="donot_use_mm_for_euclid_dist").square()

    # Exact block-diagonal AR(1) correlation matrices (10 blocks of 999x999)
    ar1_idx = torch.arange(999, device=dev)
    ar1_dist = (ar1_idx[:, None] - ar1_idx[None, :]).abs().double()
    ar1_blocks = {rho: (torch.eye(999, device=dev, dtype=dd) if rho == 0.0 else rho ** ar1_dist) for rho in RHO_GRID}

def add_ar1_inplace(mat, scale, rho):
    if rho == 0.0:
        mat.diagonal().add_(scale)
    else:
        blk = ar1_blocks[rho]
        for ep in range(10):
            sl = slice(ep * 999, (ep + 1) * 999)
            mat[sl, sl].add_(blk, alpha=scale)

print(f"\n=== SMOOTH RBF BELLMAN RESOLVENT CURVE (L = 32.0 -> 0.8; resolution = 1/L) === ({time.time()-begun:.1f}s)", flush=True)
print("   L     1/L   |  CV(E_50) best: lam    E_1    E_50   E_200 | rms(dQ/da) | corr(ep10 / ep10_49) | last2k | NLL_iid  NLL_ar1(rho) | corr_at_ar1", flush=True)

curve = []
best_E50_pick = None     # Rule 1 (PRIMARY): min held-out RMSE(E_50) over (L, lam_rel)
best_E200_pick = None    # Diagnostic: min held-out RMSE(E_200)
best_E1_pick = None      # Contrast: min held-out 1-step Bellman RMSE(E_1)
best_NLL_iid = None      # Contrast: min i.i.d. marginal NLL (value_memory-like)
best_NLL_ar1 = None      # Rule 2 (SECONDARY): min AR(1)-misfit marginal NLL over (L, lam_rel, rho)

ua_eval = u_eval[:, 17:23]
ua_lived = u_lived[:, 17:23]
ua_next = u_next[:, 17:23]

def solve_and_score_rbf(L, K_bell_base, diag_sc, lam_rel, rho=0.0):
    inv2L2 = 1.0 / (2.0 * L * L)
    with torch.no_grad():
        K_tot = K_bell_base.clone()
        add_ar1_inplace(K_tot, lam_rel * diag_sc + 1e-10, rho)
        C = torch.linalg.cholesky(K_tot)
        al = torch.cholesky_solve(r_tr[:, None], C)[:, 0]
        # Exact profile marginal NLL (up to additive constant): 0.5 * [ N log(r^T K^-1 r / N) + 2 sum log diag(C) ]
        quad = float((r_tr * al).sum().item())
        logdet = 2.0 * float(C.diagonal().log().sum().item())
        nll = 0.5 * (N_TR * math.log(max(quad / N_TR, 1e-30)) + logdet)
        del K_tot, C

        K_ez = torch.exp(-d2_ez * inv2L2)
        K_en = torch.exp(-d2_en * inv2L2)
        g_ua = -(1.0 / (L * L)) * (
            (K_ez @ al)[:, None] * ua_eval - K_ez @ (al[:, None] * ua_lived)
            - G * ((K_en @ al)[:, None] * ua_eval - K_en @ (al[:, None] * ua_next))
        )
        ga = (g_ua / sz[17:23]).float()
        del K_ez, K_en
    g_all = chain_to_w_actor(ga, slice(0, N_ROWS))
    g_2k = chain_to_w_actor(ga, slice(8000, N_ROWS))
    r0, r1, st = score_grad(g_all)
    r0_2k, r1_2k, _ = score_grad(g_2k)
    rms_ga = float(ga.square().mean().sqrt().item())
    return dict(nll=nll, r0=r0, r1=r1, r0_2k=r0_2k, r1_2k=r1_2k, rms_ga=rms_ga, std_pred=st, ga_vec=g_all)

for step_idx, L in enumerate(L_GRID):
    inv2L2 = 1.0 / (2.0 * L * L)
    with torch.no_grad():
        # Include exact unpenalized constant baseline b_0 ~ N(0, 1/(1-G)^2) => +1.0 on K_bell
        K_bell = 1.0 + torch.exp(-d2_zz * inv2L2) - G * (torch.exp(-d2_zn * inv2L2) + torch.exp(-d2_zn.T * inv2L2)) + (G * G) * torch.exp(-d2_nn * inv2L2)
        # Scale lam relative to non-constant diagonal variance (K_bell - 1.0)
        diag_sc = float((K_bell.diagonal() - 1.0).mean().item())

        # 5-fold episode-blocked CV across LAM_REL_GRID (exact held-out E_1, E_50, E_200)
        best_e50_L = None
        best_e1_L = None
        for lam_rel in LAM_REL_GRID:
            lam = lam_rel * diag_sc + 1e-10
            delta_cv = torch.zeros(N_TR, device=dev, dtype=dd)
            for f in range(5):
                va = torch.tensor(fold_id == f, device=dev)
                tr = ~va
                K_tt = K_bell[tr][:, tr].clone()
                K_tt.diagonal().add_(lam)
                C = torch.linalg.cholesky(K_tt)
                al_f = torch.cholesky_solve(r_tr[tr, None], C)[:, 0]
                delta_cv[va] = r_tr[va] - K_bell[va][:, tr] @ al_f
                del K_tt, C
            e1, e50, e200 = tele_metrics(delta_cv)
            if best_e50_L is None or e50 < best_e50_L[0]:
                best_e50_L = (e50, e1, e200, lam_rel)
            if best_e1_L is None or e1 < best_e1_L[0]:
                best_e1_L = (e1, e50, e200, lam_rel)
            if best_E50_pick is None or e50 < best_E50_pick[0]:
                best_E50_pick = (e50, L, lam_rel, e1, e200)
            if best_E200_pick is None or e200 < best_E200_pick[0]:
                best_E200_pick = (e200, L, lam_rel, e1, e50)
            if best_E1_pick is None or e1 < best_E1_pick[0]:
                best_E1_pick = (e1, L, lam_rel, e50, e200)

        # Marginal evidence NLL for i.i.d. (rho=0) and AR(1)-misfit (rho in RHO_GRID)
        best_iid_L = None
        best_ar1_L = None
        for rho in RHO_GRID:
            for lam_rel in LAM_REL_GRID:
                K_tot = K_bell.clone()
                add_ar1_inplace(K_tot, lam_rel * diag_sc + 1e-10, rho)
                C = torch.linalg.cholesky(K_tot)
                al = torch.cholesky_solve(r_tr[:, None], C)[:, 0]
                quad = float((r_tr * al).sum().item())
                logdet = 2.0 * float(C.diagonal().log().sum().item())
                nll = 0.5 * (N_TR * math.log(max(quad / N_TR, 1e-30)) + logdet)
                del K_tot, C
                if rho == 0.0 and (best_iid_L is None or nll < best_iid_L[0]):
                    best_iid_L = (nll, lam_rel, rho)
                if best_ar1_L is None or nll < best_ar1_L[0]:
                    best_ar1_L = (nll, lam_rel, rho)
                if rho == 0.0 and (best_NLL_iid is None or nll < best_NLL_iid[0]):
                    best_NLL_iid = (nll, L, lam_rel, rho)
                if best_NLL_ar1 is None or nll < best_NLL_ar1[0]:
                    best_NLL_ar1 = (nll, L, lam_rel, rho)

    e50_L, e1_L, e200_L, lam_e50_L = best_e50_L
    sc_e50 = solve_and_score_rbf(L, K_bell, diag_sc, lam_e50_L, rho=0.0)
    sc_ar1 = solve_and_score_rbf(L, K_bell, diag_sc, best_ar1_L[1], rho=best_ar1_L[2])
    sc_iid = solve_and_score_rbf(L, K_bell, diag_sc, best_iid_L[1], rho=0.0)
    sc_e1 = solve_and_score_rbf(L, K_bell, diag_sc, best_e1_L[3], rho=0.0)
    del K_bell

    print(f"   {L:5.1f} {1/L:5.3f} | {lam_e50_L:6g} {e1_L:6.3f} {e50_L:6.2f} {e200_L:6.2f} | {sc_e50['rms_ga']:10.2f} | {sc_e50['r0']:+.3f} / {sc_e50['r1']:+.3f}        | {sc_e50['r0_2k']:+.3f}/{sc_e50['r1_2k']:+.3f} | {best_iid_L[0]:8.1f} {best_ar1_L[0]:8.1f}({best_ar1_L[2]:.2f}) | {sc_ar1['r0']:+.3f}/{sc_ar1['r1']:+.3f}", flush=True)
    log.add_scalar("curve/corr_ep10_at_E50lam", sc_e50["r0"], step_idx)
    log.add_scalar("curve/corr_ep10_49_at_E50lam", sc_e50["r1"], step_idx)
    log.add_scalar("curve/rmse_E50", e50_L, step_idx)
    log.add_scalar("curve/rmse_E1", e1_L, step_idx)
    log.add_scalar("curve/rms_dQ_da", sc_e50["rms_ga"], step_idx)
    log.add_scalar("curve/nll_ar1", best_ar1_L[0], step_idx)
    log.add_scalar("curve/corr_ep10_at_ar1", sc_ar1["r0"], step_idx)
    curve.append(dict(L=L, e50_pick=best_e50_L, sc_e50=sc_e50, e1_pick=best_e1_L, sc_e1=sc_e1, iid_pick=best_iid_L, sc_iid=sc_iid, ar1_pick=best_ar1_L, sc_ar1=sc_ar1))

# --- 3. Print exact scores at each PRE-REGISTERED SELECTION RULE (ZERO peeking!)
print(f"\n=== PRE-REGISTERED SELECTION RULE PICKS (life {life}; target > +0.50 in both lives, < +0.30 = not there) ===", flush=True)
def report_pick(label, L_pick, lam_pick, rho_pick, info_str):
    inv2L2 = 1.0 / (2.0 * L_pick * L_pick)
    with torch.no_grad():
        K_bell = 1.0 + torch.exp(-d2_zz * inv2L2) - G * (torch.exp(-d2_zn * inv2L2) + torch.exp(-d2_zn.T * inv2L2)) + (G * G) * torch.exp(-d2_nn * inv2L2)
        diag_sc = float((K_bell.diagonal() - 1.0).mean().item())
    sc = solve_and_score_rbf(L_pick, K_bell, diag_sc, lam_pick, rho=rho_pick)
    del K_bell
    print(f"   {label:<32} -> L={L_pick:4.1f}, lam_rel={lam_pick:6g}, rho={rho_pick:.2f} ({info_str}) | corr ep10={sc['r0']:+.3f}, ep10_49={sc['r1']:+.3f} (last2k: {sc['r0_2k']:+.3f}/{sc['r1_2k']:+.3f}) | rms(dQ/da)={sc['rms_ga']:.2f}", flush=True)
    log.add_scalar(f"picks/{label.split()[0]}_corr_ep10", sc["r0"], life)
    log.add_scalar(f"picks/{label.split()[0]}_corr_ep10_49", sc["r1"], life)
    return sc

p_e50 = report_pick("RULE_1_PRIMARY (min E_50)", best_E50_pick[1], best_E50_pick[2], 0.0, f"E_50={best_E50_pick[0]:.2f}, E_1={best_E50_pick[3]:.3f}")
p_e200 = report_pick("DIAG_E200 (min E_200)", best_E200_pick[1], best_E200_pick[2], 0.0, f"E_200={best_E200_pick[0]:.2f}")
p_e1 = report_pick("CONTRAST_E1 (min 1-step E_1)", best_E1_pick[1], best_E1_pick[2], 0.0, f"E_1={best_E1_pick[0]:.3f}")
p_ar1 = report_pick("RULE_2_AR1_EVIDENCE (min NLL)", best_NLL_ar1[1], best_NLL_ar1[2], best_NLL_ar1[3], f"NLL={best_NLL_ar1[0]:.1f}")
p_iid = report_pick("CONTRAST_IID_EVIDENCE (rho=0)", best_NLL_iid[1], best_NLL_iid[2], 0.0, f"NLL={best_NLL_iid[0]:.1f}")

torch.save(dict(life=life, curve=curve, poly=poly_records, picks=dict(e50=best_E50_pick, e200=best_E200_pick, e1=best_E1_pick, ar1=best_NLL_ar1, iid=best_NLL_iid)), f"{NEON}coarse_resolvent_bank_life{life}.pt")
log.close()
print(f"\nDone coarse_resolvent_bank life {life} in {time.time()-begun:.1f}s!", flush=True)
