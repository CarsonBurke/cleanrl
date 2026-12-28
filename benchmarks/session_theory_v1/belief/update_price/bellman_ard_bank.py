"""PRE-REGISTERED TEST: Bellman-optimized ARD pure-state V_Bell(s) + unpegged lam_rel (1e-6..1e-1) + Mat_aug on slope_bank_{0,1}.pt.

Fixes two exact defects discovered in 48933/48934:
  1. In 48933/48934, ARD_Bell_K10 hit the bottom edge lam_rel=1e-3 with scale sc=0.07 (L0) / 0.31 (L1) because
     long-horizon value modes of (I - G P) K (I - G P)^T have eigenvalues of order (1 - G)^2 = 1e-4.
     Expanding lam_rel to (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1) un-crushes long-horizon V modes.
  2. In 48933, ARD lengthscales fitted to noisy bimodal MC R_200 set z_pos=50.0 at m=10 (missing falls) while
     m=100 found pitch=1.14, z_pos=1.60. Here we optimize the 17 ARD lengthscales directly by minimizing
     exact cross-episode held-out 50-step telescoping Bellman error E_50 (even eps <-> odd eps, 2-step strided).

Tests m in {2, 5, 10} fresh rule_10 episodes, K in {1, 5, 10}, picking (K, lam_rel) strictly by held-out E_50.
Pre-registered bar: > +0.50 in BOTH lives (ep10 & ep10_49) strictly ONLINE on the m fresh episodes' own places
using Mat_aug (10k old + m fresh real rows) + E_50-picked Bellman ARD V (zero simulator, zero rollouts).

Usage: .venv/bin/python -u /var/tmp/oab/neon/bellman_ard_bank.py LIFE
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
LAM_REL_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
K_GRID = (1, 5, 10)
STATE_NAMES = [
    "z_pos", "pitch", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot",
    "vx", "vz", "wpitch", "wbthigh", "wbshin", "wbfoot", "wfthigh", "wfshin", "wffoot",
]
begun = time.time()

log = SummaryWriter(f"runs/HalfCheetah-v4__bellman_ard_bank_life{life}__1__{int(begun)}")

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

# --- 1. Matern body belief helpers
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

def matern_gram_inplace(X, v_nu):
    """Memory-lean exact Matern Gram matrix (no autograd): peak ~2 matrices instead of 6!"""
    r = torch.cdist(X, X, compute_mode="donot_use_mm_for_euclid_dist")
    same = (r == 0)
    if v_nu == 0.25:
        K = torch.exp(-r.sqrt()); del r
    elif v_nu == 0.5:
        r.mul_(-1.0); K = r.exp_()
    elif v_nu == 1.0:
        z = r.mul_(math.sqrt(2.0))
        K = z * torch.special.modified_bessel_k1(z); del z
    elif v_nu == 1.5:
        z = r.mul_(math.sqrt(3.0))
        K = torch.exp(-z); K.mul_(z.add_(1.0)); del z
    elif v_nu == 2.0:
        z = r.mul_(2.0)
        K = 0.5 * z * z * torch.special.modified_bessel_k0(z) + z * torch.special.modified_bessel_k1(z); del z
    elif v_nu == 2.5:
        z = r.mul_(math.sqrt(5.0))
        K = torch.exp(-z)
        poly = z.square().div_(3.0).add_(z).add_(1.0); del z
        K.mul_(poly); del poly
    elif v_nu == 3.5:
        z = r.mul_(math.sqrt(7.0))
        K = torch.exp(-z)
        z2 = z.square()
        poly = z2 * z / 15.0 + 0.4 * z2 + z + 1.0; del z, z2
        K.mul_(poly); del poly
    else:
        K = Matern.apply(r.square(), v_nu); del r
    K.masked_fill_(same, 1.0); del same
    return K

def build_matern_model(x_raw, y_raw, sp_raw):
    x_n = (x_raw - mx) / sx
    y_n = (y_raw - my) / sy
    t_sp = (sp_raw - ms_sp) / ss_sp
    with torch.no_grad():
        X_sp = x_n / sp_w
        K = matern_gram_inplace(X_sp, sp_nu); K.diagonal().add_(1e-8)
        C = torch.linalg.cholesky(K); del K
        al_sp = torch.cholesky_solve(t_sp[:, None], C)[:, 0]; del C
        torch.cuda.empty_cache()
        models = []
        for j, (v_nu, w_l) in enumerate(dyn_specs):
            X = x_n / w_l
            K = matern_gram_inplace(X, v_nu); K.diagonal().add_(1e-8)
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

# --- 2. Simulate 10 fresh rule_10 episodes (exact slope_fresh seed)
E, T = 10, 1000
dice = np.random.default_rng(99 + life)
state = np.concatenate([dice.uniform(-0.1, 0.1, (E, 9)), 0.1 * dice.standard_normal((E, 9))], 1)
state[:, :9] += body.init_qpos
# Wait: match exact 100-ep RNG sequence from slope_fresh by drawing E=100!
E_FULL = 100
dice = np.random.default_rng(99 + life)
state = np.concatenate([dice.uniform(-0.1, 0.1, (E_FULL, 9)), 0.1 * dice.standard_normal((E_FULL, 9))], 1)
state[:, :9] += body.init_qpos
cut = np.linspace(0, E_FULL, TH + 1).astype(int)
S_fr = torch.empty(T + 1, E_FULL, 17, device=dev)
A_fr = torch.empty(T, E_FULL, 6, device=dev)
P_fr = torch.empty(T, E_FULL, device=dev, dtype=dd)
MEAN_fr = torch.empty(T + 1, E_FULL, 6, device=dev)
with torch.no_grad():
    for t in range(T + 1):
        S_fr[t] = torch.tensor(state[:, 1:], device=dev)
        MEAN_fr[t] = policy_forward_diff(w_full_const, S_fr[t])
        if t == T: break
        act = (MEAN_fr[t] + STD * torch.tensor(dice.standard_normal((E_FULL, 6)), device=dev, dtype=torch.float32)).clamp(-1, 1)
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
mdl_old = build_matern_model(x_old_raw, y_old_raw, sp_old_raw)
mv_bank = moved_for_states(s_bank_gpu)
dr_t_b, sn_t_b, dmu_t_b = mj_jac(places_bank, a0_bank.cpu().numpy())
dr_mo_b, mu_mo_b, dmu_mo_b = matern_jac(mdl_old, s_bank_gpu, a0_bank)

# --- 3. Optimize 17 ARD lengthscales DIRECTLY on cross-episode 50-step Bellman E_50 (5-step coarse blocks -> exact & fast!)
def fit_bellman_ard_lengths(U_ep, P_ep):
    """U_ep: (T+1, m_eps, 17) standardized double, P_ep: (T, m_eps) double.
       Groups each episode into 5-step transitions (200 blocks/ep, 1000/2000 total rows!) so 10-block telescoping
       equals exact 50-step Bellman error E_50, optimized symmetrically across even <-> odd episodes!"""
    m_eps = P_ep.shape[1]
    B_STEP = 5
    N_B = 1000 // B_STEP  # 200 blocks per episode!
    G5 = G ** B_STEP
    disc_b = torch.tensor(G ** np.arange(B_STEP), device=dev, dtype=dd)
    # Build 5-step transitions: (m_eps, N_B, 17) and R5: (m_eps, N_B)
    Us = U_ep[:1000:B_STEP].transpose(0, 1).contiguous()           # (m_eps, 200, 17)
    Un = U_ep[B_STEP:1001:B_STEP].transpose(0, 1).contiguous()     # (m_eps, 200, 17)
    R5 = (P_ep[:1000].T.view(m_eps, N_B, B_STEP) * disc_b).sum(-1) # (m_eps, 200)

    # 10-block (= 50-step!) telescoping weights
    disc_10 = torch.tensor(G5 ** np.arange(10), device=dev, dtype=dd)
    ev = torch.arange(0, m_eps, 2, device=dev)
    od = torch.arange(1, m_eps, 2, device=dev)
    Us_e, Un_e, R_e = Us[ev].reshape(-1, 17), Un[ev].reshape(-1, 17), R5[ev].reshape(-1)
    Us_o, Un_o, R_o = Us[od].reshape(-1, 17), Un[od].reshape(-1, 17), R5[od].reshape(-1)
    eye_e = torch.eye(len(R_e), device=dev, dtype=dd)
    eye_o = torch.eye(len(R_o), device=dev, dtype=dd)

    log_l = torch.full((17,), math.log(5.0), device=dev, dtype=dd, requires_grad=True)
    log_lam = torch.tensor(math.log(1e-3), device=dev, dtype=dd, requires_grad=True)
    opt = torch.optim.Adam([log_l, log_lam], lr=0.08)
    best = (1e18, None, None)

    def bell_K(xa_s, xa_n, xb_s, xb_n):
        return (0.01
                + torch.exp(-0.5 * torch.cdist(xa_s, xb_s, compute_mode="donot_use_mm_for_euclid_dist").square())
                - G5 * (torch.exp(-0.5 * torch.cdist(xa_s, xb_n, compute_mode="donot_use_mm_for_euclid_dist").square())
                        + torch.exp(-0.5 * torch.cdist(xa_n, xb_s, compute_mode="donot_use_mm_for_euclid_dist").square()))
                + (G5 * G5) * torch.exp(-0.5 * torch.cdist(xa_n, xb_n, compute_mode="donot_use_mm_for_euclid_dist").square()))

    for step in range(90):
        opt.zero_grad()
        l = log_l.clamp(math.log(0.8), math.log(50.0)).exp()
        lam = log_lam.clamp(math.log(1e-7), math.log(1.0)).exp()
        xs_e, xn_e = Us_e / l, Un_e / l
        xs_o, xn_o = Us_o / l, Un_o / l
        K_ee = bell_K(xs_e, xn_e, xs_e, xn_e) + lam * eye_e
        K_oo = bell_K(xs_o, xn_o, xs_o, xn_o) + lam * eye_o
        K_oe = bell_K(xs_o, xn_o, xs_e, xn_e)
        al_e = torch.cholesky_solve(R_e[:, None], torch.linalg.cholesky(K_ee))[:, 0]
        al_o = torch.cholesky_solve(R_o[:, None], torch.linalg.cholesky(K_oo))[:, 0]
        res_o = (R_o - K_oe @ al_e).view(len(od), N_B)
        res_e = (R_e - K_oe.T @ al_o).view(len(ev), N_B)
        # Exact 50-step discounted telescoping error on held-out episodes!
        e50_o = (res_o.unfold(1, 10, 1) * disc_10).sum(-1).square().mean()
        e50_e = (res_e.unfold(1, 10, 1) * disc_10).sum(-1).square().mean()
        loss = 0.5 * (e50_o + e50_e)
        lv = float(loss.item())
        if lv < best[0]:
            best = (lv, l.detach().clone(), float(lam.detach().item()))
        loss.backward()
        opt.step()
    return math.sqrt(best[0]), best[1], best[2]

disc_50 = torch.tensor(G ** np.arange(50), device=dev, dtype=dd)
def heldout_e50(V_grid, P_grid):
    delta = P_grid + G * V_grid[1:] - V_grid[:-1]
    s50 = (delta.T.unfold(1, 50, 1) * disc_50).sum(-1)
    return float(s50.square().mean().sqrt().item())

USE = T - 200
for m_eps in (2, 5, 10):
    print(f"\n==================== m = {m_eps} FRESH EPISODES (life {life}) ====================", flush=True)
    x_fr = torch.cat([S_fr[:T, :m_eps].reshape(-1, 17), A_fr[:T, :m_eps].reshape(-1, 6)], dim=1).double()
    y_fr = (S_fr[1:T + 1, :m_eps] - S_fr[:T, :m_eps]).reshape(-1, 17).double()
    sp_fr = (P_fr[:T, :m_eps].reshape(-1) + 0.1 * A_fr[:T, :m_eps].reshape(-1, 6).double().square().sum(1))
    mdl_aug = build_matern_model(torch.cat([x_old_raw, x_fr]), torch.cat([y_old_raw, y_fr]), torch.cat([sp_old_raw, sp_fr]))

    S_ep = S_fr[:, :m_eps].double()
    P_ep = P_fr[:, :m_eps]
    ms_m = S_ep[:T].reshape(-1, 17).mean(0)
    ss_m = S_ep[:T].reshape(-1, 17).std(0).clamp(min=1e-6)
    U_ep = (S_ep - ms_m) / ss_m

    e50_opt, l_ard, lam_opt = fit_bellman_ard_lengths(U_ep, P_ep)
    order = torch.argsort(l_ard)
    top5 = ", ".join(f"{STATE_NAMES[i]}:{float(l_ard[i]):.2f}" for i in order[:5])
    bot3 = ", ".join(f"{STATE_NAMES[i]}:{float(l_ard[i]):.1f}" for i in order[-3:])
    print(f"   Bellman-ARD 5-step E50={e50_opt:.2f}, lam_opt={lam_opt:.2e} | shortest: [{top5}] | longest: [{bot3}]", flush=True)

    # Online eval places (1600 evenly from the same m_eps fresh episodes)
    s_on_all = S_fr[:USE, :m_eps].reshape(-1, 17)
    a_on_all = MEAN_fr[:USE, :m_eps].reshape(-1, 6)
    idx_on = torch.linspace(0, len(s_on_all) - 1, min(1600, len(s_on_all)), device=dev).long()
    s_on, a_on = s_on_all[idx_on], a_on_all[idx_on]
    mv_on = moved_for_states(s_on)
    dr_t_on, sn_t_on, dmu_t_on = mj_jac(s_on.cpu().numpy(), a_on.cpu().numpy())
    dr_mo_on, mu_mo_on, dmu_mo_on = matern_jac(mdl_old, s_on, a_on)
    dr_ma_on, mu_ma_on, dmu_ma_on = matern_jac(mdl_aug, s_on, a_on)
    dr_ma_b, mu_ma_b, dmu_ma_b = matern_jac(mdl_aug, s_bank_gpu, a0_bank)

    # Full 1-step state Bellman kernel on (m_eps, 999)
    ep_len = 999
    u_s_b = U_ep[:ep_len].transpose(0, 1).reshape(m_eps * ep_len, 17).contiguous()
    u_n_b = U_ep[1:ep_len + 1].transpose(0, 1).reshape(m_eps * ep_len, 17).contiguous()
    x_s_b, x_n_b = u_s_b / l_ard, u_n_b / l_ard
    r_b = P_ep[:ep_len].T.contiguous()  # (m_eps, 999)

    with torch.no_grad():
        K_bell_1 = (0.01 + torch.exp(-0.5 * torch.cdist(x_s_b, x_s_b, compute_mode="donot_use_mm_for_euclid_dist").square())
                    - G * (torch.exp(-0.5 * torch.cdist(x_s_b, x_n_b, compute_mode="donot_use_mm_for_euclid_dist").square())
                           + torch.exp(-0.5 * torch.cdist(x_n_b, x_s_b, compute_mode="donot_use_mm_for_euclid_dist").square()))
                    + (G * G) * torch.exp(-0.5 * torch.cdist(x_n_b, x_n_b, compute_mode="donot_use_mm_for_euclid_dist").square()))
        # Precompute evaluation kernels for cross-episode CV E_50 (T+1, m_eps)
        S_ev_all = (U_ep / l_ard).reshape(-1, 17)
        K_ev_s = torch.empty((len(S_ev_all), len(x_s_b)), device=dev, dtype=dd)
        K_ev_n = torch.empty((len(S_ev_all), len(x_n_b)), device=dev, dtype=dd)
        for i0 in range(0, len(S_ev_all), 2048):
            i1 = min(len(S_ev_all), i0 + 2048)
            K_ev_s[i0:i1] = torch.exp(-0.5 * torch.cdist(S_ev_all[i0:i1], x_s_b, compute_mode="donot_use_mm_for_euclid_dist").square())
            K_ev_n[i0:i1] = torch.exp(-0.5 * torch.cdist(S_ev_all[i0:i1], x_n_b, compute_mode="donot_use_mm_for_euclid_dist").square())

    best_overall = None
    for K_TEL in K_GRID:
        M_ep = ep_len - K_TEL + 1
        S_ep_op = torch.zeros((M_ep, ep_len), device=dev, dtype=dd)
        disc_K = torch.tensor(G ** np.arange(K_TEL), device=dev, dtype=dd)
        for t in range(M_ep): S_ep_op[t, t:t + K_TEL] = disc_K
        y_b = (r_b @ S_ep_op.T).reshape(m_eps * M_ep)
        with torch.no_grad():
            if K_TEL == 1:
                K_tele = K_bell_1
            else:
                tmp = torch.einsum("mt,etfu->emfu", S_ep_op, K_bell_1.view(m_eps, ep_len, m_eps, ep_len))
                K_tele = torch.einsum("emfu,nu->emfn", tmp, S_ep_op).reshape(m_eps * M_ep, m_eps * M_ep)
                del tmp
            c_base = 0.01 * (((1.0 - G ** K_TEL) / (1.0 - G)) ** 2)
            diag_sc = max(float((K_tele.diagonal() - c_base).mean().item()), 1e-6)
            ep_idx_w = torch.arange(m_eps, device=dev).repeat_interleave(M_ep)

            best_K = None
            for lam_rel in LAM_REL_GRID:
                lam_v = lam_rel * diag_sc + 1e-10
                V_cv_b = torch.empty(T + 1, m_eps, device=dev, dtype=dd)
                ok = True
                for ev_va in (0, 1):
                    tr_w = (ep_idx_w % 2 != ev_va)
                    K_tt = K_tele[tr_w][:, tr_w].clone(); K_tt.diagonal().add_(lam_v)
                    try:
                        C_cv = torch.linalg.cholesky(K_tt)
                    except RuntimeError:
                        ok = False; break
                    bf = torch.cholesky_solve(y_b[tr_w, None], C_cv)[:, 0]; del K_tt, C_cv
                    bfull = torch.zeros(m_eps * M_ep, device=dev, dtype=dd); bfull[tr_w] = bf
                    af = bfull if K_TEL == 1 else torch.einsum("mt,em->et", S_ep_op, bfull.view(m_eps, M_ep)).reshape(m_eps * ep_len)
                    b0_cv = (0.01 / (1.0 - G)) * af.sum()
                    pred_all = (b0_cv + K_ev_s @ af - G * (K_ev_n @ af)).view(T + 1, m_eps)
                    cols_va = torch.arange(ev_va, m_eps, 2, device=dev)
                    V_cv_b[:, cols_va] = pred_all[:, cols_va]
                if not ok: continue
                e50_v = heldout_e50(V_cv_b, P_ep)
                if best_K is None or e50_v < best_K[0]: best_K = (e50_v, lam_rel)

            e50_b, lam_rel_b = best_K
            K_fit = K_tele.clone(); K_fit.diagonal().add_(lam_rel_b * diag_sc + 1e-10)
            beta_b = torch.cholesky_solve(y_b[:, None], torch.linalg.cholesky(K_fit))[:, 0]; del K_fit
            if K_TEL > 1: del K_tele
            alpha_b = beta_b if K_TEL == 1 else torch.einsum("mt,em->et", S_ep_op, beta_b.view(m_eps, M_ep)).reshape(m_eps * ep_len)
            std_V = float(((0.01 / (1.0 - G)) * alpha_b.sum() + K_ev_s @ alpha_b - G * (K_ev_n @ alpha_b)).std().item())

            def dV_fn(s_d):
                ux = (s_d - ms_m) / ss_m
                xx = ux / l_ard
                Ks = torch.exp(-0.5 * torch.cdist(xx, x_s_b, compute_mode="donot_use_mm_for_euclid_dist").square())
                Kn = torch.exp(-0.5 * torch.cdist(xx, x_n_b, compute_mode="donot_use_mm_for_euclid_dist").square())
                return -(((Ks @ alpha_b)[:, None] * ux - Ks @ (alpha_b[:, None] * u_s_b))
                         - G * ((Kn @ alpha_b)[:, None] * ux - Kn @ (alpha_b[:, None] * u_n_b))) / (ss_m * l_ard.square())

            gt_on = dr_t_on + G * torch.einsum("ni,nia->na", dV_fn(sn_t_on), dmu_t_on)
            gmo_on = dr_mo_on + G * torch.einsum("ni,nia->na", dV_fn(mu_mo_on), dmu_mo_on)
            gma_on = dr_ma_on + G * torch.einsum("ni,nia->na", dV_fn(mu_ma_on), dmu_ma_on)
            rt_o0, rt_o1, st_o = corr_from_c(mv_on, gt_on)
            rmo_o0, rmo_o1, smo_o = corr_from_c(mv_on, gmo_on)
            rma_o0, rma_o1, sma_o = corr_from_c(mv_on, gma_on)

            gma_b = dr_ma_b + G * torch.einsum("ni,nia->na", dV_fn(mu_ma_b), dmu_ma_b)
            gt_b = dr_t_b + G * torch.einsum("ni,nia->na", dV_fn(sn_t_b), dmu_t_b)
            rma_b0, _, _ = corr_from_c(mv_bank[:, :256], gma_b[:256])
            _, rma_b1, _ = corr_from_c(mv_bank[:, 256:], gma_b[256:])
            rt_b0, _, _ = corr_from_c(mv_bank[:, :256], gt_b[:256])
            _, rt_b1, _ = corr_from_c(mv_bank[:, 256:], gt_b[256:])

            if best_overall is None or e50_b < best_overall[0]:
                best_overall = (e50_b, K_TEL, lam_rel_b, rma_o0, rma_o1, rt_o0, rt_o1, sma_o)

            print(f"   K={K_TEL:2d} lam={lam_rel_b:6g} E50={e50_b:5.2f} stdV={std_V:5.1f} cos={cos_t(gma_on, gt_on):+.3f} | ONLINE Mat_aug {rma_o0:+.3f}/{rma_o1:+.3f} (sc {sma_o:+.2f}) Mat_old {rmo_o0:+.3f}/{rmo_o1:+.3f} True {rt_o0:+.3f}/{rt_o1:+.3f} | BANK Mat_aug {rma_b0:+.3f}/{rma_b1:+.3f} True {rt_b0:+.3f}/{rt_b1:+.3f}", flush=True)
            log.add_scalar(f"bell_ard_m{m_eps}/mat_aug_ep10", rma_o0, K_TEL)
            log.add_scalar(f"bell_ard_m{m_eps}/true_ep10", rt_o0, K_TEL)

    print(f"   -> PRE-REGISTERED E_50 PICK (m={m_eps}): K={best_overall[1]}, lam={best_overall[2]:g} (E50={best_overall[0]:.2f}) | ONLINE Mat_aug {best_overall[3]:+.3f}/{best_overall[4]:+.3f} (sc {best_overall[7]:+.2f}) | True {best_overall[5]:+.3f}/{best_overall[6]:+.3f}", flush=True)
    del K_bell_1, K_ev_s, K_ev_n, mdl_aug
    torch.cuda.empty_cache()

log.close()
print(f"\nDone bellman_ard_bank life {life} in {time.time()-begun:.1f}s!", flush=True)
