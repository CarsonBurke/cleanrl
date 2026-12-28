"""PRE-REGISTERED OFF-POLICY MULTI-STEP TELESCOPING + FACTORED (V + g.da + da^T H da) KERNEL RESOLVENT
TEST AGAINST slope_bank_{0,1}.pt (follow-up to 48889/48890 and 48912/48913):

Diagnosis from 48889-48913:
1. Isotropic 23D RBF k_L(s, a) squashed dQ/da by 1/L^2 at large L (rms 0.17-0.27).
2. 1-step Bellman-residual minimization ||(I - 0.99 P) Q - r||^2 + lam ||Q||_H^2 squared slow long-horizon
   eigenvalues to (1 - 0.99 lambda_P)^2 ~ 1e-4, causing ridge lam >= 1e-4 to crush slow modes.

Exact fix tested here (ZERO simulator, ZERO model draws, ZERO importance weights, ZERO off-policy bias):
1. Factored state-smooth kernel centered at current rule pi_10(s) (da_t := a_t - pi_10(s_t)):
     Q(s, a) = b_0 + V(s) + g(s).da + (1/2) da^T H(s) da
   Because da' = pi_10(s') - pi_10(s') == 0 identically, g and H drop out at s', giving exact 1-step kernel:
     K_bell[i, j] = 1 + sigma_V^2 * [k_L(s_i,s_j) - G k_L(s_i,s'_j) - G k_L(s'_i,s_j) + G^2 k_L(s'_i,s'_j)]
                      + k_L(s_i,s_j) * [ (da_i . da_j) + 0.5 (da_i . da_j)^2 ]
   with discount-matched prior ratio sigma_V^2 = 1 / (1 - G) = 100 (no free parameter; also check sigma_V^2 = 1).
   Here g_hat(s) = dQ(s, pi_10(s))/da = sum_j alpha_j k_L(s, s_j) da_j is NEVER squashed by 1/L^2.
2. Exact K-step off-policy telescoping objective ||S_K ((I - 0.99 P) Q - r)||^2 + lam ||Q||_H^2:
   Gram matrix K_tele = S_K K_bell S_K^T (exact SPD), target y = S_K r, alpha = S_K^T beta.
   Sweeps K in (1, 20, 100) and state smoothness L in (32.0, 16.0, 8.0, 4.0, 2.0) (5 octaves).

Pre-registered zero-simulator selection rule & bar (stated BEFORE scoring):
- Primary selection rule (Rule 1): 5-fold episode-blocked CV minimizing held-out 50-step off-policy telescoping
  RMSE(E_50) on policy episodes 1..9 over (K, L, lam_rel). (Also report min E_200 and fixed-K curves.)
- Target on /var/tmp/oab/leak/slope_bank_{0,1}.pt (100 random changes, chance +-0.10):
  > +0.50 in BOTH lives = real breakthrough; < +0.30 in either = not there.

Usage: .venv/bin/python -u /var/tmp/oab/neon/tele_factored_bank.py LIFE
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
ENC_LEN = (17 + 1) * 256 + 2 * (256 + 1) * 256
ACT_LEN = (35 + 1) * 256 + (530 + 1) * 256 + (256 + 1) * 256 + (256 + 1) * 12
K_GRID = (1, 20, 100)
L_GRID = (32.0, 16.0, 8.0, 4.0, 2.0)
LAM_REL_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
SIGMA_V2 = 1.0 / (1.0 - G)  # 100.0 (discount-matched prior variance of V vs 1-step A)
begun = time.time()

log = SummaryWriter(f"runs/HalfCheetah-v4__tele_factored_bank_life{life}__1__{int(begun)}")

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
    return np.stack(ds, axis=0)

D_bank = make_bank_changes()

def chain_to_w_actor(ga_10k, sl=slice(0, N_ROWS)):
    w_act = torch.tensor(rule0_np[ENC_LEN:], device=dev, dtype=torch.float32, requires_grad=True)
    w_full = torch.cat([w_enc_const, w_act])
    s_use, g_use = s_10k_gpu[sl], ga_10k[sl]
    tot = torch.zeros((), device=dev, dtype=torch.float32)
    for bs, ga in zip(s_use.split(2000), g_use.split(2000)):
        tot = tot + (policy_forward_diff(w_full, bs) * ga).sum()
    (tot / len(s_use)).backward()
    g_act = w_act.grad.detach().clone()
    g_act[-257 * 12:].view(257, 12)[:, 6:] = 0.0
    return np.concatenate([np.zeros(ENC_LEN, dtype=np.float32), g_act.cpu().numpy()])

def score_ga(ga_10k, sl=slice(0, N_ROWS)):
    g_vec = chain_to_w_actor(ga_10k, sl)
    pred = D_bank @ g_vec
    return float(np.corrcoef(pred, true_ep10)[0, 1]), float(np.corrcoef(pred, true_ep10_49)[0, 1]), float(pred.std())

# --- Prepare 9,990 transitions (10 episodes x 999 steps)
idx_all = torch.arange(N_ROWS, device=dev)
valid_idx = idx_all[(idx_all % 1000) != 999]
N_TR = len(valid_idx)
ep_len = 999
r_tr = r_10k_gpu[valid_idx]  # (9990,)

# 17D standardized state coordinates + exact departure da = a - pi_10(s)
s_lived = s_10k_gpu[valid_idx].double()
s_next = sn_10k_gpu[valid_idx].double()
s_eval = s_10k_gpu.double()
da_lived = (a_10k_gpu[valid_idx] - a0_10k[valid_idx]).double()  # (9990, 6)

ms = s_lived.mean(0)
ss = s_lived.std(0).clamp(min=1e-6)
us_lived = (s_lived - ms) / ss
us_next = (s_next - ms) / ss
us_eval = (s_eval - ms) / ss

with torch.no_grad():
    d2_ss = torch.cdist(us_lived, us_lived, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_sn = torch.cdist(us_lived, us_next, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_nn = torch.cdist(us_next, us_next, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_es = torch.cdist(us_eval, us_lived, compute_mode="donot_use_mm_for_euclid_dist").square()
    # Action departure Gram matrix: da . da^T + 0.5 (da . da^T)^2
    da_gram = da_lived @ da_lived.T
    act_kern = da_gram + 0.5 * da_gram.square()
    del da_gram

# Build per-episode K-step discounted causal sum matrix S_ep (M_ep x 999) for each K in K_GRID
# Note: for K = 1, S_ep = I_999. For K > 1, M_ep = 999 - K + 1.
def build_S_ep(K):
    M_ep = ep_len - K + 1
    S = torch.zeros((M_ep, ep_len), device=dev, dtype=dd)
    disc = torch.tensor(G ** np.arange(K), device=dev, dtype=dd)
    for t in range(M_ep):
        S[t, t:t + K] = disc
    return S

S_eps = {K: build_S_ep(K) for K in K_GRID}

def apply_S_left(K, mat_9990):
    """Apply block-diagonal S_K on the left to a (9990, C) matrix -> (10*M_ep, C)."""
    if K == 1:
        return mat_9990
    S = S_eps[K]
    M_ep = S.shape[0]
    if mat_9990.ndim == 1:
        return (S @ mat_9990.view(10, ep_len).T).T.reshape(10 * M_ep)
    # mat is (10, 999, C)
    return torch.einsum("mt,etc->emc", S, mat_9990.view(10, ep_len, -1)).reshape(10 * M_ep, -1)

def apply_S_both(K, K_mat):
    """Exact S_K @ K_mat @ S_K^T exploiting 10-episode block structure: (9990, 9990) -> (10*M_ep, 10*M_ep)."""
    if K == 1:
        return K_mat.clone()
    S = S_eps[K]
    M_ep = S.shape[0]
    # First left-multiply: (10, M_ep, 10, 999)
    tmp = torch.einsum("mt,etfu->emfu", S, K_mat.view(10, ep_len, 10, ep_len))
    # Then right-multiply: (10, M_ep, 10, M_ep)
    out = torch.einsum("emfu,nu->emfn", tmp, S).reshape(10 * M_ep, 10 * M_ep)
    del tmp
    return out

def apply_ST_vec(K, beta_win):
    """Exact S_K^T @ beta_win -> (9990,)."""
    if K == 1:
        return beta_win
    S = S_eps[K]
    M_ep = S.shape[0]
    return torch.einsum("mt,em->et", S, beta_win.view(10, M_ep)).reshape(N_TR)

disc_50 = torch.tensor(G ** np.arange(50), device=dev, dtype=dd)
disc_200 = torch.tensor(G ** np.arange(200), device=dev, dtype=dd)

def tele_metrics(delta_cv_9990):
    """Exact out-of-fold 1-step, 50-step, and 200-step off-policy telescoping RMSE on policy episodes 1..9."""
    d_ep = delta_cv_9990.view(10, ep_len)[1:]  # (9, 999)
    e1 = float(d_ep.square().mean().sqrt().item())
    e50 = float((d_ep.unfold(1, 50, 1) * disc_50).sum(-1).square().mean().sqrt().item())
    e200 = float((d_ep.unfold(1, 200, 1) * disc_200).sum(-1).square().mean().sqrt().item())
    return e1, e50, e200

print(f"== life {life}: tele_factored_bank (sigma_V2={SIGMA_V2:g}, {time.time()-begun:.1f}s) ==", flush=True)
print("   K    L    lam    |  E_1    E_50   E_200 | rms(g_hat) | corr all10k (ep10/10_49) | corr last2k (ep10/10_49)", flush=True)

records = []
best_rule1 = None   # Primary: min E_50 over (K, L, lam_rel)
best_e200 = None    # Diagnostic: min E_200 over (K, L, lam_rel)

for L in L_GRID:
    inv2L2 = 1.0 / (2.0 * L * L)
    with torch.no_grad():
        K_ss = torch.exp(-d2_ss * inv2L2)
        K_sn = torch.exp(-d2_sn * inv2L2)
        K_nn = torch.exp(-d2_nn * inv2L2)
        K_V_bell = K_ss - G * (K_sn + K_sn.T) + (G * G) * K_nn
        K_bell = 1.0 + SIGMA_V2 * K_V_bell + K_ss * act_kern
        K_es = torch.exp(-d2_es * inv2L2)
        del K_ss, K_sn, K_nn, K_V_bell

    for K in K_GRID:
        M_ep = ep_len - K + 1
        ep_win = np.repeat(np.arange(10), M_ep)
        fold_win = ep_win // 2
        fold_row = np.repeat(np.arange(10), ep_len) // 2

        with torch.no_grad():
            K_tele = apply_S_both(K, K_bell)
            y_tele = apply_S_left(K, r_tr)
            # Scale lam relative to mean diagonal of K_tele (excluding constant baseline contribution ((1-G^K)/(1-G))^2 * (1-G)^2 * (1/(1-G)^2) = ((1-G^K)/(1-G))^2)
            # Wait: the constant 1.0 in K_bell maps to ((1-G^K)/(1-G))^2 in K_tele!
            c_base = ((1.0 - G ** K) / (1.0 - G)) ** 2
            diag_sc = max(float((K_tele.diagonal() - c_base).mean().item()), 1e-6)

            best_KL = None
            for lam_rel in LAM_REL_GRID:
                lam = lam_rel * diag_sc + 1e-10
                delta_cv = torch.zeros(N_TR, device=dev, dtype=dd)
                for f in range(5):
                    va_w = torch.tensor(fold_win == f, device=dev)
                    tr_w = ~va_w
                    va_r = torch.tensor(fold_row == f, device=dev)
                    K_tt = K_tele[tr_w][:, tr_w].clone()
                    K_tt.diagonal().add_(lam)
                    C = torch.linalg.cholesky(K_tt)
                    beta_f = torch.cholesky_solve(y_tele[tr_w, None], C)[:, 0]
                    del K_tt, C
                    # Map beta_f back to full 1-step alpha_f (zero on va_r!) to get EXACT 1-step held-out TD residual delta_cv[va_r]!
                    beta_full = torch.zeros(10 * M_ep, device=dev, dtype=dd)
                    beta_full[tr_w] = beta_f
                    alpha_f = apply_ST_vec(K, beta_full)
                    delta_cv[va_r] = r_tr[va_r] - K_bell[va_r] @ alpha_f
                e1, e50, e200 = tele_metrics(delta_cv)
                if best_KL is None or e50 < best_KL[0]:
                    best_KL = (e50, e1, e200, lam_rel)
                if best_rule1 is None or e50 < best_rule1[0]:
                    best_rule1 = (e50, K, L, lam_rel, e1, e200)
                if best_e200 is None or e200 < best_e200[0]:
                    best_e200 = (e200, K, L, lam_rel, e1, e50)

            # Fit full model at best lam_rel for this (K, L) and read EXACT posterior mean g_hat(s) = dQ(s, pi_10(s))/da!
            e50_b, e1_b, e200_b, lam_b = best_KL
            K_fit = K_tele.clone()
            K_fit.diagonal().add_(lam_b * diag_sc + 1e-10)
            C_full = torch.linalg.cholesky(K_fit)
            beta_full = torch.cholesky_solve(y_tele[:, None], C_full)[:, 0]
            alpha_full = apply_ST_vec(K, beta_full)
            del K_fit, C_full, K_tele

            # Exact posterior mean of g(s) = dQ(s, pi_10(s))/da = sum_j alpha_j * k_L(s, s_j) * da_j!
            ga_hat = (K_es @ (alpha_full[:, None] * da_lived)).float()
            rms_g = float(ga_hat.square().mean().sqrt().item())

        r0, r1, st = score_ga(ga_hat, slice(0, N_ROWS))
        r0_2k, r1_2k, _ = score_ga(ga_hat, slice(8000, N_ROWS))
        print(f"   {K:3d} {L:5.1f} {lam_b:6g} | {e1_b:6.3f} {e50_b:6.2f} {e200_b:6.2f} | {rms_g:10.3f} | {r0:+.3f} / {r1:+.3f}              | {r0_2k:+.3f} / {r1_2k:+.3f}", flush=True)
        log.add_scalar(f"K{K}/corr_ep10", r0, int(round(1000 / L)))
        log.add_scalar(f"K{K}/corr_ep10_49", r1, int(round(1000 / L)))
        log.add_scalar(f"K{K}/rmse_E50", e50_b, int(round(1000 / L)))
        records.append(dict(K=K, L=L, lam=lam_b, e1=e1_b, e50=e50_b, e200=e200_b, rms_g=rms_g, r0=r0, r1=r1, r0_2k=r0_2k, r1_2k=r1_2k))
    del K_bell, K_es

# Report exact scores at pre-registered Rule 1 (min E_50) and E_200 picks!
def find_rec(K_p, L_p):
    return next(x for x in records if x["K"] == K_p and abs(x["L"] - L_p) < 1e-9)

rec1 = find_rec(best_rule1[1], best_rule1[2])
rec2 = find_rec(best_e200[1], best_e200[2])
print(f"\n=== PRE-REGISTERED PICKS (life {life}; target > +0.50 in both lives, < +0.30 = not there) ===", flush=True)
print(f"   RULE_1_PRIMARY (min E_50): K={rec1['K']}, L={rec1['L']:g}, lam={rec1['lam']:g} (E_50={rec1['e50']:.2f}, E_200={rec1['e200']:.2f}) | corr ep10={rec1['r0']:+.3f}, ep10_49={rec1['r1']:+.3f} (last2k: {rec1['r0_2k']:+.3f}/{rec1['r1_2k']:+.3f}) | rms(g)={rec1['rms_g']:.3f}", flush=True)
print(f"   DIAG_E200 (min E_200):     K={rec2['K']}, L={rec2['L']:g}, lam={rec2['lam']:g} (E_200={rec2['e200']:.2f}, E_50={rec2['e50']:.2f}) | corr ep10={rec2['r0']:+.3f}, ep10_49={rec2['r1']:+.3f} (last2k: {rec2['r0_2k']:+.3f}/{rec2['r1_2k']:+.3f}) | rms(g)={rec2['rms_g']:.3f}", flush=True)
log.add_scalar("picks/rule1_corr_ep10", rec1["r0"], life)
log.add_scalar("picks/rule1_corr_ep10_49", rec1["r1"], life)

torch.save(dict(life=life, records=records, rule1=rec1, e200=rec2), f"{NEON}tele_factored_bank_life{life}.pt")
log.close()
print(f"\nDone tele_factored_bank life {life} in {time.time()-begun:.1f}s!", flush=True)
