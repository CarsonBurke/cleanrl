"""PRE-REGISTERED TEST: Cracking the Life 0 fall-cliff wall via ARD smooth state V + updated Matern body belief.

Tests two principled, zero-simulator, zero-rollout upgrades over 48929/48930 on slope_bank_{0,1}.pt (m = 5, 10 fresh eps;
plus m = 100 diagnostic ceiling):
  1. Cross-episode ARD smooth state V_ARD(s): learns 17 per-coordinate lengthscales l_1..17 and noise lam by
     cross-episode held-out predictive MSE (even eps -> odd eps, plus reverse; zero temporal-autocorrelation overfitting,
     zero hand-tuned features). Tested on BOTH:
       (a) Direct MC R_200 regression V_ARD_MC(s),
       (b) K=10 telescoping pure-state Bellman V_ARD_Bell(s) (Markov variance reduction on bimodal fall episodes!).
     Pre-registered selector between MC and Bell: whichever achieves lower held-out episode 50-step telescoping error E_50.
  2. Online-updated Matern body belief Mat_aug: appends the m fresh real episodes directly to the 10k old rows
     (10k + 5k = 15k for m=5; 10k + 10k = 20k for m=10; reusing the exact 10k lengthscales, zero extra tuning).
     Compares Mat_old (10k old only), Mat_aug (10k old + m fresh), and Oracle 1-step MuJoCo side by side.

Pre-registered bar: > +0.50 in BOTH lives (ep10 & ep10_49) strictly ONLINE on the m fresh episodes' own places
using Mat_aug + selected ARD smooth V (no simulator). < +0.30 in either life = fails.

Usage: .venv/bin/python -u /var/tmp/oab/neon/ard_fresh_V_bank.py LIFE
"""
import sys, os, math, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import gymnasium as gym
import mujoco
from mujoco import rollout as mj_rollout
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, ".")
from cleanrl.shared.runtime import configure_runtime
configure_runtime()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

FOLDER = "benchmarks/session_theory_v1/belief/update_price/"
LEAK = "/var/tmp/oab/leak/"
life = int(sys.argv[1])
dev = "cuda"
dd = torch.double
N_ROWS = 10000
G = 0.99
STD = 0.1
EPS, M_BANK = 0.05, 100
TH = 4
ENC_LEN = (17 + 1) * 256 + 2 * (256 + 1) * 256
ACT_LEN = (35 + 1) * 256 + (530 + 1) * 256 + (256 + 1) * 256 + (256 + 1) * 12
STATE_NAMES = [
    "z_pos", "pitch", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot",
    "vx", "vz", "wpitch", "wbthigh", "wbshin", "wbfoot", "wfthigh", "wfshin", "wffoot",
]
begun = time.time()

log = SummaryWriter(f"runs/HalfCheetah-v4__ard_fresh_V_bank_life{life}__1__{int(begun)}")

bank = torch.load(f"{LEAK}slope_bank_{life}.pt", weights_only=False, map_location="cpu")
true_ep10 = bank["true"][:, :256].mean(1)
true_ep10_49 = bank["true"][:, 256:].mean(1)
places_bank = bank["places"].astype(np.float64)
kept11 = torch.load(LEAK + "varied_rules_11000.pt", weights_only=False, map_location="cpu")
o_loc = torch.load(LEAK + f"local_varied_{life}_10000.pt", weights_only=False, map_location="cpu")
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
s_bank_gpu = torch.tensor(places_bank, device=dev, dtype=torch.float32)
w_full_const = torch.tensor(rule0_np, device=dev, dtype=torch.float32)
with torch.no_grad():
    a0_10k = policy_forward_diff(w_full_const, s_10k_gpu)
    a0_bank = policy_forward_diff(w_full_const, s_bank_gpu)

D_bank_gpu = []
for m in range(M_BANK):
    d = np.random.default_rng([2718, m]).standard_normal(ACT_LEN).astype(np.float32)
    d[-257 * 12:].reshape(257, 12)[:, 6:] = 0.0
    d = np.concatenate([np.zeros(ENC_LEN, dtype=np.float32), d])
    g = torch.tensor(d, device=dev)
    lo, hi = 0.0, 0.02
    with torch.no_grad():
        size = lambda c: sum((policy_forward_diff(w_full_const + h * c * g, s_10k_gpu[::5]) - a0_10k[::5]).square().mean() for h in (1, -1)).div(2).sqrt().item()
        while size(hi) < EPS: hi *= 2.0
        for _ in range(16):
            c = 0.5 * (lo + hi); lo, hi = (c, hi) if size(c) < EPS else (lo, c)
    D_bank_gpu.append(c * g)

def moved_for_states(s_g):
    out = torch.empty((M_BANK, len(s_g), 6), device=dev, dtype=dd)
    with torch.no_grad():
        for m, dg in enumerate(D_bank_gpu):
            out[m] = ((policy_forward_diff(w_full_const + dg, s_g) - policy_forward_diff(w_full_const - dg, s_g)) * 0.5).double()
    return out

def corr_from_c(mv, c_ng):
    told = torch.einsum("mnj,nj->mn", mv, c_ng.double()).mean(1).cpu().numpy()
    r0 = float(np.corrcoef(told, true_ep10)[0, 1])
    r1 = float(np.corrcoef(told, true_ep10_49)[0, 1])
    sc0 = float((told @ true_ep10) / (true_ep10 @ true_ep10) * ((1 - G ** 200) / (1 - G)))
    return r0, r1, sc0

def cos_t(x, y):
    return float((x * y).sum() / (x.norm() * y.norm() + 1e-18))

# --- 1. Matern helpers (fit hyperparams on 10k old rows once; can solve alphas on any augmented dataset!)
code_m = open(FOLDER + "moves_matern.py").read()
env_m = dict(torch=torch, math=math, dev=dev, dd=dd, NEAR=128)
exec(code_m[code_m.index("class Matern"):code_m.index("def solve")], env_m)
Matern, gap2, climb = env_m["Matern"], env_m["gap2"], env_m["climb"]

r8 = rows_10k[:8000]
change_8k = r8[:, 23:40] - r8[:, :17]
my, sy = change_8k.mean(0).to(dev), change_8k.std(0).to(dev)
mx, sx = r8[:, :23].mean(0).to(dev), r8[:, :23].std(0).to(dev)
x_old_raw = rows_10k[:, :23].to(dev)
y_old_raw = (rows_10k[:, 23:40] - rows_10k[:, :17]).to(dev)
sp_old_raw = (rows_10k[:, 57] + 0.1 * rows_10k[:, 17:23].square().sum(1)).to(dev)
ms_sp, ss_sp = sp_old_raw[:8000].mean(), sp_old_raw[:8000].std()

x_train_10k = (x_old_raw - mx) / sx
t_sp_10k = (sp_old_raw - ms_sp) / ss_sp
best_sp = None
for v_nu in (1.5, 2.5):
    w_sp = climb(lambda w: x_train_10k / w[:23].exp(), o_loc["laws"][8]["lengths"].to(dev, dd).log(), t_sp_10k, N_ROWS // 2, N_ROWS, v_nu, 150, False)[0]
    with torch.no_grad():
        X = x_train_10k / w_sp.exp()
        K = Matern.apply(gap2(X, X), v_nu); K.diagonal().add_(1e-10)
        C = torch.linalg.cholesky(K); del K
        out = torch.linalg.solve_triangular(C, t_sp_10k[:, None], upper=False)
        e_sp, s_sp = out[N_ROWS // 2:, 0], C.diagonal()[N_ROWS // 2:].square()
        loss_sp = 0.5 * (e_sp.square().mean().log() + s_sp.log().mean()).item()
        if best_sp is None or loss_sp < best_sp[0]:
            best_sp = (loss_sp, v_nu, w_sp.exp())
        del C
_, sp_nu, sp_w = best_sp
dyn_specs = [(float(o_loc["laws"][j]["index"]), o_loc["laws"][j]["lengths"].to(dev, dd)) for j in range(17)]

def build_matern_model(x_raw, y_raw, sp_raw):
    """Solve exact Matern Cholesky alphas on (x_raw, y_raw, sp_raw) with fixed 10k lengthscales."""
    x_n = (x_raw - mx) / sx
    y_n = (y_raw - my) / sy
    t_sp = (sp_raw - ms_sp) / ss_sp
    with torch.no_grad():
        X_sp = x_n / sp_w
        K = Matern.apply(gap2(X_sp, X_sp), sp_nu); K.diagonal().add_(1e-8)
        C = torch.linalg.cholesky(K); del K
        al_sp = torch.cholesky_solve(t_sp[:, None], C)[:, 0]; del C
        models = []
        for j, (v_nu, w_l) in enumerate(dyn_specs):
            X = x_n / w_l
            K = Matern.apply(gap2(X, X), v_nu); K.diagonal().add_(1e-8)
            C = torch.linalg.cholesky(K); del K
            al_j = torch.cholesky_solve(y_n[:, j:j + 1], C)[:, 0]; del C
            models.append((v_nu, w_l, X.cpu(), al_j.cpu()))
    torch.cuda.empty_cache()
    return (X_sp.cpu(), al_sp.cpu(), models)

def matern_jac(mdl, s_g, a_g, chunk=512):
    X_sp_c, al_sp_c, models = mdl
    X_sp, al_sp = X_sp_c.to(dev), al_sp_c.to(dev)
    N = len(s_g)
    s_d, a_d = s_g.double(), a_g.double()
    dr_da = torch.empty((N, 6), device=dev, dtype=dd)
    mu_n = torch.empty((N, 17), device=dev, dtype=dd)
    dmu_da = torch.empty((N, 17, 6), device=dev, dtype=dd)
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        a_v = a_d[i0:i1].clone().requires_grad_(True)
        z = (torch.cat([s_d[i0:i1], a_v], dim=1) - mx) / sx
        r_hat = (Matern.apply(gap2(z / sp_w, X_sp), sp_nu) @ al_sp) * ss_sp + ms_sp - 0.1 * a_v.square().sum(1)
        dr_da[i0:i1] = torch.autograd.grad(r_hat.sum(), a_v)[0].detach()
    del X_sp, al_sp
    for j, (v_nu, w_l, X_c, al_c) in enumerate(models):
        X, al_j = X_c.to(dev), al_c.to(dev)
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            a_v2 = a_d[i0:i1].clone().requires_grad_(True)
            z2 = (torch.cat([s_d[i0:i1], a_v2], dim=1) - mx) / sx
            dy = Matern.apply(gap2(z2 / w_l, X), v_nu) @ al_j
            mu_n[i0:i1, j] = (s_d[i0:i1, j] + my[j] + sy[j] * dy.detach())
            dmu_da[i0:i1, j, :] = torch.autograd.grad((sy[j] * dy).sum(), a_v2)[0].detach()
        del X, al_j
    torch.cuda.empty_cache()
    return dr_da, mu_n, dmu_da

body = gym.make("HalfCheetah-v4").unwrapped
model, SKIP, dt = body.model, body.frame_skip, body.dt
datas = [mujoco.MjData(model) for _ in range(TH)]
pool = ThreadPoolExecutor(TH)

def mj_step1(s_np, a_np):
    N = len(s_np)
    start = np.concatenate([np.zeros((N, 1)), s_np.astype(np.float64)], axis=1)
    A = a_np.astype(np.float64)
    cuts = np.linspace(0, N, TH + 1).astype(int)
    new = np.concatenate(list(pool.map(
        lambda j: mj_rollout.rollout(model, datas[j], start[cuts[j]:cuts[j + 1]],
                                     np.repeat(A[cuts[j]:cuts[j + 1], None], SKIP, 1))[0][:, -1].copy(),
        range(TH))))
    pay = new[:, 0] / dt - 0.1 * (A ** 2).sum(1)
    return pay, new[:, 1:]

def mj_jac(s_np, a_np, eps=1e-3):
    N = len(s_np)
    _, sn = mj_step1(s_np, a_np)
    dr = np.zeros((N, 6), dtype=np.float64)
    ds = np.zeros((N, 17, 6), dtype=np.float64)
    for j in range(6):
        ap, am = np.clip(a_np.copy(), -1.0, 1.0), np.clip(a_np.copy(), -1.0, 1.0)
        ap[:, j] = np.clip(a_np[:, j] + eps, -1.0, 1.0)
        am[:, j] = np.clip(a_np[:, j] - eps, -1.0, 1.0)
        den = np.maximum(ap[:, j] - am[:, j], 1e-6)
        rp, sp = mj_step1(s_np, ap); rm, sm = mj_step1(s_np, am)
        dr[:, j] = (rp - rm) / den
        ds[:, :, j] = (sp - sm) / den[:, None]
    return torch.tensor(dr, device=dev, dtype=dd), torch.tensor(sn, device=dev, dtype=dd), torch.tensor(ds, device=dev, dtype=dd)

# --- 2. Simulate 100 fresh episodes of rule_10 (exact slope_fresh seed)
E, T = 100, 1000
dice = np.random.default_rng(99 + life)
state = np.concatenate([dice.uniform(-0.1, 0.1, (E, 9)), 0.1 * dice.standard_normal((E, 9))], 1)
state[:, :9] += body.init_qpos
cut = np.linspace(0, E, TH + 1).astype(int)
S_fr = torch.empty(T + 1, E, 17, device=dev)
A_fr = torch.empty(T, E, 6, device=dev)
P_fr = torch.empty(T, E, device=dev, dtype=dd)
MEAN_fr = torch.empty(T + 1, E, 6, device=dev)
with torch.no_grad():
    for t in range(T + 1):
        S_fr[t] = torch.tensor(state[:, 1:], device=dev)
        MEAN_fr[t] = policy_forward_diff(w_full_const, S_fr[t])
        if t == T: break
        act = (MEAN_fr[t] + STD * torch.tensor(dice.standard_normal((E, 6)), device=dev, dtype=torch.float32)).clamp(-1, 1)
        A_fr[t] = act
        u = act.double().cpu().numpy()
        new = np.concatenate(list(pool.map(
            lambda j: mj_rollout.rollout(model, datas[j], state[cut[j]:cut[j + 1]],
                                         np.repeat(u[cut[j]:cut[j + 1], None], SKIP, 1))[0][:, -1].copy(),
            range(TH))))
        P_fr[t] = torch.tensor((new[:, 0] - state[:, 0]) / dt - 0.1 * (u ** 2).sum(1), device=dev)
        state = new

ep_rets = P_fr.sum(0).cpu().numpy()
print(f"== life {life}: first 10 fresh ep returns: {np.round(ep_rets[:10], 0).astype(int)}", flush=True)
USE = T - 200
g200 = torch.zeros(USE, E, device=dev, dtype=dd)
for j in reversed(range(200)): g200 = P_fr[j:j + USE] + G * g200

mdl_old = build_matern_model(x_old_raw, y_old_raw, sp_old_raw)
mv_bank = moved_for_states(s_bank_gpu)
dr_t_b, sn_t_b, dmu_t_b = mj_jac(places_bank, a0_bank.cpu().numpy())
dr_mo_b, mu_mo_b, dmu_mo_b = matern_jac(mdl_old, s_bank_gpu, a0_bank)
print(f"   Mat_old ready at {time.time()-begun:.1f}s | ep10 cos(dr)={cos_t(dr_mo_b[:256], dr_t_b[:256]):+.3f} cos(ds')={cos_t(dmu_mo_b[:256], dmu_t_b[:256]):+.3f}", flush=True)

# --- 3. Cross-episode ARD RBF lengthscale optimizer (even eps <-> odd eps, zero temporal leak!)
def fit_ard_lengths(S_ep, Y_ep):
    """S_ep: (T_u, m_eps, 17) double standardized, Y_ep: (T_u, m_eps) centered double.
       Optimizes 17 log-lengthscales (clamped in [log(0.8), log(50)]) + log_lam via symmetric cross-episode MSE."""
    T_u, m_eps, _ = S_ep.shape
    stride_opt = max(1, (T_u * m_eps) // 2400)
    ev = torch.arange(0, m_eps, 2, device=dev)
    od = torch.arange(1, m_eps, 2, device=dev)
    Se, Ye = S_ep[::stride_opt, ev].reshape(-1, 17), Y_ep[::stride_opt, ev].reshape(-1)
    So, Yo = S_ep[::stride_opt, od].reshape(-1, 17), Y_ep[::stride_opt, od].reshape(-1)

    eye_e = torch.eye(len(Se), device=dev, dtype=dd)
    eye_o = torch.eye(len(So), device=dev, dtype=dd)
    log_l = torch.full((17,), math.log(6.0), device=dev, dtype=dd, requires_grad=True)
    log_lam = torch.tensor(math.log(1.0), device=dev, dtype=dd, requires_grad=True)
    opt = torch.optim.Adam([log_l, log_lam], lr=0.08)
    best = (1e18, None, None)
    for step in range(120):
        opt.zero_grad()
        l = log_l.clamp(math.log(0.8), math.log(50.0)).exp()
        lam = log_lam.clamp(math.log(1e-3), math.log(100.0)).exp()
        Xe, Xo = Se / l, So / l
        # Even -> Odd
        K_ee = torch.exp(-0.5 * torch.cdist(Xe, Xe, compute_mode="donot_use_mm_for_euclid_dist").square()) + lam * eye_e
        C_e = torch.linalg.cholesky(K_ee)
        al_e = torch.cholesky_solve(Ye[:, None], C_e)[:, 0]
        K_oe = torch.exp(-0.5 * torch.cdist(Xo, Xe, compute_mode="donot_use_mm_for_euclid_dist").square())
        pred_o = K_oe @ al_e
        # Odd -> Even
        K_oo = torch.exp(-0.5 * torch.cdist(Xo, Xo, compute_mode="donot_use_mm_for_euclid_dist").square()) + lam * eye_o
        C_o = torch.linalg.cholesky(K_oo)
        al_o = torch.cholesky_solve(Yo[:, None], C_o)[:, 0]
        pred_e = K_oe.T @ al_o
        loss = 0.5 * ((pred_o - Yo).square().mean() + (pred_e - Ye).square().mean())
        lv = float(loss.item())
        if lv < best[0]:
            best = (lv, l.detach().clone(), float(lam.detach().item()))
        loss.backward()
        opt.step()
    return math.sqrt(best[0]), best[1], best[2]

# Helper for E_50 held-out episode score on pure-state V_fn(s_d)
disc_50 = torch.tensor(G ** np.arange(50), device=dev, dtype=dd)
def heldout_e50(V_grid, P_grid):
    """V_grid: (T+1, m_eps), P_grid: (T, m_eps) -> RMSE of 50-step discounted TD residual."""
    delta = P_grid + G * V_grid[1:] - V_grid[:-1]  # (T, m_eps)
    s50 = (delta.T.unfold(1, 50, 1) * disc_50).sum(-1)
    return float(s50.square().mean().sqrt().item())

# --- 4. Evaluate m in (5, 10, 100)
for m_eps in (5, 10, 100):
    print(f"\n==================== m = {m_eps} FRESH EPISODES (life {life}) ====================", flush=True)
    # Build Mat_aug for m <= 10 (realizable online: 10k old + m*1000 fresh real transitions!)
    if m_eps <= 10:
        x_fr = torch.cat([S_fr[:T, :m_eps].reshape(-1, 17), A_fr[:T, :m_eps].reshape(-1, 6)], dim=1).double()
        y_fr = (S_fr[1:T + 1, :m_eps] - S_fr[:T, :m_eps]).reshape(-1, 17).double()
        sp_fr = (P_fr[:T, :m_eps].reshape(-1) + 0.1 * A_fr[:T, :m_eps].reshape(-1, 6).double().square().sum(1))
        mdl_aug = build_matern_model(torch.cat([x_old_raw, x_fr]), torch.cat([y_old_raw, y_fr]), torch.cat([sp_old_raw, sp_fr]))
        dr_ma_b, mu_ma_b, dmu_ma_b = matern_jac(mdl_aug, s_bank_gpu, a0_bank)
        print(f"   Mat_aug (N={10000+m_eps*1000}): ep10 cos(dr)={cos_t(dr_ma_b[:256], dr_t_b[:256]):+.3f} (was {cos_t(dr_mo_b[:256], dr_t_b[:256]):+.3f}) | cos(ds')={cos_t(dmu_ma_b[:256], dmu_t_b[:256]):+.3f} (was {cos_t(dmu_mo_b[:256], dmu_t_b[:256]):+.3f})", flush=True)
    else:
        mdl_aug = None

    # Standardize states using ONLY the m_eps fresh episodes
    stride_tr = 1 if m_eps <= 10 else 10
    S_ep_tr = S_fr[:USE:stride_tr, :m_eps].double()
    Y_ep_tr = g200[::stride_tr, :m_eps]
    ms_m = S_ep_tr.reshape(-1, 17).mean(0)
    ss_m = S_ep_tr.reshape(-1, 17).std(0).clamp(min=1e-6)
    U_ep_tr = (S_ep_tr - ms_m) / ss_m
    ym = Y_ep_tr.mean(); Yc_ep_tr = Y_ep_tr - ym

    # Learn cross-episode ARD lengthscales!
    cv_rmse_ard, l_ard, lam_ard = fit_ard_lengths(U_ep_tr, Yc_ep_tr)
    order = torch.argsort(l_ard)
    top5 = ", ".join(f"{STATE_NAMES[i]}:{float(l_ard[i]):.2f}" for i in order[:5])
    bot3 = ", ".join(f"{STATE_NAMES[i]}:{float(l_ard[i]):.1f}" for i in order[-3:])
    print(f"   ARD CV RMSE={cv_rmse_ard:.2f} (std={float(Y_ep_tr.std()):.1f}), lam={lam_ard:.3g} | shortest: [{top5}] | longest: [{bot3}]", flush=True)

    # Online eval places (1600 evenly from the same m_eps fresh episodes)
    s_on_all = S_fr[:USE, :m_eps].reshape(-1, 17)
    a_on_all = MEAN_fr[:USE, :m_eps].reshape(-1, 6)
    idx_on = torch.linspace(0, len(s_on_all) - 1, min(1600, len(s_on_all)), device=dev).long()
    s_on, a_on = s_on_all[idx_on], a_on_all[idx_on]
    mv_on = moved_for_states(s_on)
    dr_t_on, sn_t_on, dmu_t_on = mj_jac(s_on.cpu().numpy(), a_on.cpu().numpy())
    dr_mo_on, mu_mo_on, dmu_mo_on = matern_jac(mdl_old, s_on, a_on)
    if mdl_aug is not None:
        dr_ma_on, mu_ma_on, dmu_ma_on = matern_jac(mdl_aug, s_on, a_on)

    # ---- Method (a): ARD MC R_200 ----
    u_tr = U_ep_tr.reshape(-1, 17)
    yc_tr = Yc_ep_tr.reshape(-1)
    x_tr = u_tr / l_ard
    with torch.no_grad():
        K_tt = torch.exp(-0.5 * torch.cdist(x_tr, x_tr, compute_mode="donot_use_mm_for_euclid_dist").square())
        K_tt.diagonal().add_(lam_ard)
        al_mc = torch.cholesky_solve(yc_tr[:, None], torch.linalg.cholesky(K_tt))[:, 0]; del K_tt

    # Exact FD sanity check on dV_ARD_MC/ds (once on m=5)
    def V_ard_mc(s_d):
        ux = (s_d - ms_m) / ss_m
        xx = ux / l_ard
        out = torch.empty(len(xx), device=dev, dtype=dd)
        for i0 in range(0, len(xx), 2048):
            i1 = min(len(xx), i0 + 2048)
            out[i0:i1] = torch.exp(-0.5 * torch.cdist(xx[i0:i1], x_tr, compute_mode="donot_use_mm_for_euclid_dist").square()) @ al_mc + ym
        return out

    def dV_ard_mc(s_d):
        ux = (s_d - ms_m) / ss_m
        xx = ux / l_ard
        Kx = torch.exp(-0.5 * torch.cdist(xx, x_tr, compute_mode="donot_use_mm_for_euclid_dist").square())
        # d/ds_j exp(-0.5 sum_k ((s_k - s'_k)/(ss_k l_k))^2) = -1/(ss_j l_j^2) * ((s_j - s'_j)/ss_j) * K
        return (-((Kx @ al_mc)[:, None] * ux - Kx @ (al_mc[:, None] * u_tr)) / (ss_m * l_ard.square()))

    if m_eps == 5:
        with torch.no_grad():
            s0_chk = s_bank_gpu[:16].double()
            ga_chk = dV_ard_mc(s0_chk)
            gfd_chk = torch.zeros_like(ga_chk)
            for j in range(17):
                sp_, sm_ = s0_chk.clone(), s0_chk.clone(); sp_[:, j] += 1e-6; sm_[:, j] -= 1e-6
                gfd_chk[:, j] = (V_ard_mc(sp_) - V_ard_mc(sm_)) / 2e-6
            rel = float((ga_chk - gfd_chk).abs().max() / (gfd_chk.abs().max() + 1e-12))
            assert rel < 1e-5, f"ARD dV FD failed: {rel}"
            print(f"   [FD exactness check dV_ARD/ds: max_rel={rel:.2e}]", flush=True)

    # Cross-episode E_50 for ARD MC (2-fold even/odd eps!)
    with torch.no_grad():
        V_cv_mc = torch.empty(T + 1, m_eps, device=dev, dtype=dd)
        ep_ids_tr = torch.arange(len(u_tr), device=dev) % m_eps
        for ev_va in (0, 1):
            va_m = (ep_ids_tr % 2 == ev_va); tr_m = ~va_m
            K_cv = torch.exp(-0.5 * torch.cdist(x_tr[tr_m], x_tr[tr_m], compute_mode="donot_use_mm_for_euclid_dist").square())
            K_cv.diagonal().add_(lam_ard)
            al_cv = torch.cholesky_solve(yc_tr[tr_m, None], torch.linalg.cholesky(K_cv))[:, 0]; del K_cv
            cols_va = torch.arange(ev_va, m_eps, 2, device=dev)
            S_va = ((S_fr[:, cols_va].double() - ms_m) / ss_m / l_ard).reshape(-1, 17)
            pred_va = torch.empty(len(S_va), device=dev, dtype=dd)
            for i0 in range(0, len(S_va), 2048):
                i1 = min(len(S_va), i0 + 2048)
                pred_va[i0:i1] = torch.exp(-0.5 * torch.cdist(S_va[i0:i1], x_tr[tr_m], compute_mode="donot_use_mm_for_euclid_dist").square()) @ al_cv + ym
            V_cv_mc[:, cols_va] = pred_va.view(T + 1, len(cols_va))
        e50_mc = heldout_e50(V_cv_mc, P_fr[:, :m_eps])

    def report_V(tag, dV_fn, e50_val):
        with torch.no_grad():
            gt_on = dr_t_on + G * torch.einsum("ni,nia->na", dV_fn(sn_t_on), dmu_t_on)
            gmo_on = dr_mo_on + G * torch.einsum("ni,nia->na", dV_fn(mu_mo_on), dmu_mo_on)
            rt_o0, rt_o1, st_o = corr_from_c(mv_on, gt_on)
            rmo_o0, rmo_o1, smo_o = corr_from_c(mv_on, gmo_on)
            gt_b = dr_t_b + G * torch.einsum("ni,nia->na", dV_fn(sn_t_b), dmu_t_b)
            rt_b0, _, _ = corr_from_c(mv_bank[:, :256], gt_b[:256])
            _, rt_b1, _ = corr_from_c(mv_bank[:, 256:], gt_b[256:])
            aug_str = ""
            rma_o0 = rmo_o0
            if mdl_aug is not None:
                gma_on = dr_ma_on + G * torch.einsum("ni,nia->na", dV_fn(mu_ma_on), dmu_ma_on)
                rma_o0, rma_o1, sma_o = corr_from_c(mv_on, gma_on)
                gma_b = dr_ma_b + G * torch.einsum("ni,nia->na", dV_fn(mu_ma_b), dmu_ma_b)
                rma_b0, _, _ = corr_from_c(mv_bank[:, :256], gma_b[:256])
                _, rma_b1, _ = corr_from_c(mv_bank[:, 256:], gma_b[256:])
                aug_str = f" | Mat_aug {rma_o0:+.3f}/{rma_o1:+.3f} (sc {sma_o:+.2f}, cos={cos_t(gma_on, gt_on):+.3f}) [BANK {rma_b0:+.3f}/{rma_b1:+.3f}]"
            print(f"   {tag:16s} E50={e50_val:5.2f} | ONLINE Mat_old {rmo_o0:+.3f}/{rmo_o1:+.3f} True {rt_o0:+.3f}/{rt_o1:+.3f} [BANK True {rt_b0:+.3f}/{rt_b1:+.3f}]{aug_str}", flush=True)
            log.add_scalar(f"ard_m{m_eps}/{tag}_mat_aug_ep10", rma_o0, 0)
            log.add_scalar(f"ard_m{m_eps}/{tag}_true_ep10", rt_o0, 0)
        return e50_val, rma_o0

    e50_a, _ = report_V("ARD_MC_R200", dV_ard_mc, e50_mc)

    # ---- Method (b): ARD K=10 Telescoping Pure-State Bellman (for m <= 10!) ----
    if m_eps <= 10:
        K_TEL = 10
        ep_len = 999
        M_ep = ep_len - K_TEL + 1  # 990
        S_ep_op = torch.zeros((M_ep, ep_len), device=dev, dtype=dd)
        disc_K = torch.tensor(G ** np.arange(K_TEL), device=dev, dtype=dd)
        for t in range(M_ep): S_ep_op[t, t:t + K_TEL] = disc_K
        # Shape (m_eps, ep_len, 17)
        u_s_b = ((S_fr[:ep_len, :m_eps].double().transpose(0, 1) - ms_m) / ss_m).reshape(m_eps * ep_len, 17)
        u_n_b = ((S_fr[1:ep_len + 1, :m_eps].double().transpose(0, 1) - ms_m) / ss_m).reshape(m_eps * ep_len, 17)
        x_s_b, x_n_b = u_s_b / l_ard, u_n_b / l_ard
        r_b = P_fr[:ep_len, :m_eps].T.reshape(m_eps, ep_len)
        y_b = (r_b @ S_ep_op.T).reshape(m_eps * M_ep)
        with torch.no_grad():
            K_bell = (0.01 + torch.exp(-0.5 * torch.cdist(x_s_b, x_s_b, compute_mode="donot_use_mm_for_euclid_dist").square())
                      - G * (torch.exp(-0.5 * torch.cdist(x_s_b, x_n_b, compute_mode="donot_use_mm_for_euclid_dist").square())
                             + torch.exp(-0.5 * torch.cdist(x_n_b, x_s_b, compute_mode="donot_use_mm_for_euclid_dist").square()))
                      + (G * G) * torch.exp(-0.5 * torch.cdist(x_n_b, x_n_b, compute_mode="donot_use_mm_for_euclid_dist").square()))
            tmp = torch.einsum("mt,etfu->emfu", S_ep_op, K_bell.view(m_eps, ep_len, m_eps, ep_len))
            K_tele = torch.einsum("emfu,nu->emfn", tmp, S_ep_op).reshape(m_eps * M_ep, m_eps * M_ep)
            del tmp, K_bell
            c_base = 0.01 * (((1.0 - G ** K_TEL) / (1.0 - G)) ** 2)
            diag_sc = max(float((K_tele.diagonal() - c_base).mean().item()), 1e-6)
            # Pick lam_rel by 2-fold even/odd episodes E_50!
            best_b = None
            for lam_rel in (1e-3, 1e-2, 1e-1, 1.0):
                lam_v = lam_rel * diag_sc + 1e-10
                V_cv_b = torch.empty(T + 1, m_eps, device=dev, dtype=dd)
                ep_idx_w = torch.arange(m_eps, device=dev).repeat_interleave(M_ep)
                for ev_va in (0, 1):
                    tr_w = (ep_idx_w % 2 != ev_va)
                    K_tt = K_tele[tr_w][:, tr_w].clone(); K_tt.diagonal().add_(lam_v)
                    bf = torch.cholesky_solve(y_b[tr_w, None], torch.linalg.cholesky(K_tt))[:, 0]; del K_tt
                    bfull = torch.zeros(m_eps * M_ep, device=dev, dtype=dd); bfull[tr_w] = bf
                    af = torch.einsum("mt,em->et", S_ep_op, bfull.view(m_eps, M_ep)).reshape(m_eps * ep_len)
                    cols_va = torch.arange(ev_va, m_eps, 2, device=dev)
                    S_va = ((S_fr[:, cols_va].double() - ms_m) / ss_m / l_ard).reshape(-1, 17)
                    pred_va = torch.empty(len(S_va), device=dev, dtype=dd)
                    b0_cv = (0.01 / (1.0 - G)) * af.sum()
                    for i0 in range(0, len(S_va), 2048):
                        i1 = min(len(S_va), i0 + 2048)
                        pred_va[i0:i1] = (b0_cv + torch.exp(-0.5 * torch.cdist(S_va[i0:i1], x_s_b, compute_mode="donot_use_mm_for_euclid_dist").square()) @ af
                                          - G * (torch.exp(-0.5 * torch.cdist(S_va[i0:i1], x_n_b, compute_mode="donot_use_mm_for_euclid_dist").square()) @ af))
                    V_cv_b[:, cols_va] = pred_va.view(T + 1, len(cols_va))
                e50_v = heldout_e50(V_cv_b, P_fr[:, :m_eps])
                if best_b is None or e50_v < best_b[0]: best_b = (e50_v, lam_rel)
            e50_bell, lam_rel_b = best_b
            K_fit = K_tele.clone(); K_fit.diagonal().add_(lam_rel_b * diag_sc + 1e-10)
            beta_b = torch.cholesky_solve(y_b[:, None], torch.linalg.cholesky(K_fit))[:, 0]; del K_fit, K_tele
            alpha_b = torch.einsum("mt,em->et", S_ep_op, beta_b.view(m_eps, M_ep)).reshape(m_eps * ep_len)
        def dV_ard_bell(s_d):
            ux = (s_d - ms_m) / ss_m
            xx = ux / l_ard
            Ks = torch.exp(-0.5 * torch.cdist(xx, x_s_b, compute_mode="donot_use_mm_for_euclid_dist").square())
            Kn = torch.exp(-0.5 * torch.cdist(xx, x_n_b, compute_mode="donot_use_mm_for_euclid_dist").square())
            return -(((Ks @ alpha_b)[:, None] * ux - Ks @ (alpha_b[:, None] * u_s_b))
                     - G * ((Kn @ alpha_b)[:, None] * ux - Kn @ (alpha_b[:, None] * u_n_b))) / (ss_m * l_ard.square())
        report_V(f"ARD_Bell_K10({lam_rel_b:g})", dV_ard_bell, e50_bell)
        pick = "ARD_MC_R200" if e50_mc <= e50_bell else f"ARD_Bell_K10({lam_rel_b:g})"
        print(f"   -> PRE-REGISTERED E_50 PICK (m={m_eps}): {pick} (E50 MC={e50_mc:.2f} vs Bell={e50_bell:.2f})", flush=True)
        del alpha_b, u_s_b, u_n_b, x_s_b, x_n_b
    del mdl_aug
    torch.cuda.empty_cache()

log.close()
print(f"\nDone ard_fresh_V_bank life {life} in {time.time()-begun:.1f}s!", flush=True)
