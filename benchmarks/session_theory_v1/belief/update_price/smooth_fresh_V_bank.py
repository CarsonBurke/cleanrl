"""PRE-REGISTERED TEST: Smooth state RBF V_L(s) on m fresh rule_10 episodes + 10k OLD-row Matern 1-step Jacobian.

Hypothesis:
  In 48927/48928, Lead's rough 1,000-tanh own V(m) failed on Life 0 (cos(Mat, True)=0.62, Mat=-0.46 at m=10)
  while smooth state RBF V_L(s) preserved Matern contraction (cos=0.915) and hit +0.653 on ep10_49.
  Tests whether pairing 10k OLD-row Matern 1-step analytic Jacobian with CV-picked smooth state RBF V_L(s)
  (MC R_200 and K=20 Bellman, L in {16, 8, 4, 2}) on m in {2, 5, 10, 100} fresh episodes clears > +0.50 in BOTH lives
  on slope_bank_{0,1}.pt (evaluated both online at those m episodes' own places and diagnostically at bank['places']).
  Also compares strict 2-fold vs in-sample No-body k=1 to resolve the 48928 (+0.822) vs slope_fresh (+0.48) gap.

Usage: .venv/bin/python -u /var/tmp/oab/neon/smooth_fresh_V_bank.py LIFE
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
L_GRID = (16.0, 8.0, 4.0, 2.0)
begun = time.time()

log = SummaryWriter(f"runs/HalfCheetah-v4__smooth_fresh_V_bank_life{life}__1__{int(begun)}")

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

# --- 1. Fit 10k OLD-row Matern 1-step body
code_m = open(FOLDER + "moves_matern.py").read()
env_m = dict(torch=torch, math=math, dev=dev, dd=dd, NEAR=128)
exec(code_m[code_m.index("class Matern"):code_m.index("def solve")], env_m)
Matern, gap2, climb = env_m["Matern"], env_m["gap2"], env_m["climb"]

r8 = rows_10k[:8000]
change_8k = r8[:, 23:40] - r8[:, :17]
my, sy = change_8k.mean(0).to(dev), change_8k.std(0).to(dev)
mx, sx = r8[:, :23].mean(0).to(dev), r8[:, :23].std(0).to(dev)
x_train = (rows_10k[:, :23].to(dev) - mx) / sx
y_train = ((rows_10k[:, 23:40] - rows_10k[:, :17]).to(dev) - my) / sy

speed_10k = rows_10k[:, 57] + 0.1 * rows_10k[:, 17:23].square().sum(1)
ms_sp, ss_sp = speed_10k[:8000].mean().to(dev), speed_10k[:8000].std().to(dev)
t_sp = (speed_10k.to(dev) - ms_sp) / ss_sp
best_sp = None
for v_nu in (1.5, 2.5):
    w_sp = climb(lambda w: x_train / w[:23].exp(), o_loc["laws"][8]["lengths"].to(dev, dd).log(), t_sp, N_ROWS // 2, N_ROWS, v_nu, 150, False)[0]
    with torch.no_grad():
        X = x_train / w_sp.exp()
        K = Matern.apply(gap2(X, X), v_nu); K.diagonal().add_(1e-10)
        C = torch.linalg.cholesky(K); del K
        out = torch.linalg.solve_triangular(C, t_sp[:, None], upper=False)
        e_sp, s_sp = out[N_ROWS // 2:, 0], C.diagonal()[N_ROWS // 2:].square()
        loss_sp = 0.5 * (e_sp.square().mean().log() + s_sp.log().mean()).item()
        if best_sp is None or loss_sp < best_sp[0]:
            best_sp = (loss_sp, v_nu, w_sp.exp(), torch.linalg.solve_triangular(C.T, out, upper=True)[:, 0])
        del C
_, sp_nu, sp_w, sp_alpha = best_sp
x_tr_sp = x_train / sp_w

mat_models = []
for j in range(17):
    law = o_loc["laws"][j]
    w_l, v_nu = law["lengths"].to(dev, dd), float(law["index"])
    with torch.no_grad():
        X = x_train / w_l
        K = Matern.apply(gap2(X, X), v_nu); K.diagonal().add_(1e-10)
        C = torch.linalg.cholesky(K); del K
        alpha_j = torch.cholesky_solve(y_train[:, j:j + 1], C)[:, 0]; del C
    mat_models.append((v_nu, w_l, X, alpha_j))

def matern_jac(s_g, a_g, chunk=512):
    N = len(s_g)
    s_d, a_d = s_g.double(), a_g.double()
    dr_da = torch.empty((N, 6), device=dev, dtype=dd)
    mu_n = torch.empty((N, 17), device=dev, dtype=dd)
    dmu_da = torch.empty((N, 17, 6), device=dev, dtype=dd)
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        a_v = a_d[i0:i1].clone().requires_grad_(True)
        z = (torch.cat([s_d[i0:i1], a_v], dim=1) - mx) / sx
        r_hat = (Matern.apply(gap2(z / sp_w, x_tr_sp), sp_nu) @ sp_alpha) * ss_sp + ms_sp - 0.1 * a_v.square().sum(1)
        dr_da[i0:i1] = torch.autograd.grad(r_hat.sum(), a_v)[0].detach()
        for j, (v_nu, w_l, X, alpha_j) in enumerate(mat_models):
            a_v2 = a_d[i0:i1].clone().requires_grad_(True)
            z2 = (torch.cat([s_d[i0:i1], a_v2], dim=1) - mx) / sx
            dy = Matern.apply(gap2(z2 / w_l, X), v_nu) @ alpha_j
            mu_n[i0:i1, j] = (s_d[i0:i1, j] + my[j] + sy[j] * dy.detach())
            dmu_da[i0:i1, j, :] = torch.autograd.grad((sy[j] * dy).sum(), a_v2)[0].detach()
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

# --- 2. Simulate 100 fresh rule_10 episodes (exact slope_fresh seed)
E, T = 100, 1000
dice = np.random.default_rng(99 + life)
state = np.concatenate([dice.uniform(-0.1, 0.1, (E, 9)), 0.1 * dice.standard_normal((E, 9))], 1)
state[:, :9] += body.init_qpos
cut = np.linspace(0, E, TH + 1).astype(int)
S_fr = torch.empty(T + 1, E, 17, device=dev)
DEP_fr = torch.empty(T, E, 6, device=dev)
P_fr = torch.empty(T, E, device=dev, dtype=dd)
MEAN_fr = torch.empty(T + 1, E, 6, device=dev)
with torch.no_grad():
    for t in range(T + 1):
        S_fr[t] = torch.tensor(state[:, 1:], device=dev)
        MEAN_fr[t] = policy_forward_diff(w_full_const, S_fr[t])
        if t == T: break
        act = (MEAN_fr[t] + STD * torch.tensor(dice.standard_normal((E, 6)), device=dev, dtype=torch.float32)).clamp(-1, 1)
        DEP_fr[t] = act - MEAN_fr[t]
        u = act.double().cpu().numpy()
        new = np.concatenate(list(pool.map(
            lambda j: mj_rollout.rollout(model, datas[j], state[cut[j]:cut[j + 1]],
                                         np.repeat(u[cut[j]:cut[j + 1], None], SKIP, 1))[0][:, -1].copy(),
            range(TH))))
        P_fr[t] = torch.tensor((new[:, 0] - state[:, 0]) / dt - 0.1 * (u ** 2).sum(1), device=dev)
        state = new

USE = T - 200
g200 = torch.zeros(USE, E, device=dev, dtype=dd)
for j in reversed(range(200)): g200 = P_fr[j:j + USE] + G * g200
print(f"== life {life}: Matern + 100 fresh eps ready at {time.time()-begun:.1f}s", flush=True)

# Precompute bank Jacobians
mv_bank = moved_for_states(s_bank_gpu)
dr_m_b, mu_n_b, dmu_m_b = matern_jac(s_bank_gpu, a0_bank)
dr_t_b, sn_t_b, dmu_t_b = mj_jac(places_bank, a0_bank.cpu().numpy())

# --- 3. Check 2-fold vs in-sample No-body k=1 on m=10 (resolving 48928 +0.822 vs slope_fresh +0.48!)
fmean, fstd = S_fr[:T].reshape(-1, 17).mean(0), S_fr[:T].reshape(-1, 17).std(0)
gen_f = torch.Generator(dev).manual_seed(5)
Wf = torch.randn(17, 1000, device=dev, generator=gen_f) * 0.5
bf = torch.randn(1000, device=dev, generator=gen_f) * 2.0
def feat(x):
    return torch.cat([(((x.float() - fmean) / fstd) @ Wf + bf).tanh(), torch.ones(*x.shape[:-1], 1, device=dev)], -1).double()

def eval_nobody_k1(V_grid, m_eps, label):
    # V_grid: (USE+1, m_eps)
    adv = P_fr[:USE, :m_eps] + G * V_grid[1:USE + 1] - V_grid[:USE]
    adv = adv - adv.mean()
    c = (DEP_fr[:USE, :m_eps].double() / (STD ** 2)) * adv[:, :, None]
    s_m = S_fr[:USE, :m_eps].reshape(-1, 17)
    c_f = c.reshape(-1, 6)
    told = torch.zeros(M_BANK, device=dev, dtype=dd)
    with torch.no_grad():
        for i0 in range(0, len(s_m), 2000):
            i1 = min(len(s_m), i0 + 2000)
            told += torch.einsum("mnj,nj->m", moved_for_states(s_m[i0:i1]), c_f[i0:i1])
    told = (told / len(s_m)).cpu().numpy()
    r0 = float(np.corrcoef(told, true_ep10)[0, 1])
    r1 = float(np.corrcoef(told, true_ep10_49)[0, 1])
    sc0 = float((told @ true_ep10) / (true_ep10 @ true_ep10) * ((1 - G ** 200) / (1 - G)))
    print(f"   {label:30s}: ep10={r0:+.3f} / ep10_49={r1:+.3f} (sc {sc0:+.2f}, std(adv)={float(adv.std()):.2f})", flush=True)

print(f"\n=== AUDIT: 2-FOLD vs IN-SAMPLE own V (1000-tanh) on m=10 fresh eps ===", flush=True)
V_in = torch.empty(USE + 1, 10, device=dev, dtype=dd)
F10 = feat(S_fr[:USE, :10]).view(-1, 1001); y10 = g200[:, :10].reshape(-1); ym10 = y10.mean()
w_in = torch.linalg.solve(F10.T @ F10 + 3e-3 * len(F10) * torch.eye(1001, device=dev, dtype=dd), F10.T @ (y10 - ym10))
V_in = feat(S_fr[:USE + 1, :10]) @ w_in + ym10
eval_nobody_k1(V_in, 10, "No-body k=1 (IN-SAMPLE 10ep)")
V_2f = torch.empty(USE + 1, 10, device=dev, dtype=dd)
for fit_s, use_s in ((slice(0, 5), slice(5, 10)), (slice(5, 10), slice(0, 5))):
    Ff = feat(S_fr[:USE, fit_s]).view(-1, 1001); yf = g200[:, fit_s].reshape(-1); ymf = yf.mean()
    wf = torch.linalg.solve(Ff.T @ Ff + 3e-3 * len(Ff) * torch.eye(1001, device=dev, dtype=dd), Ff.T @ (yf - ymf))
    V_2f[:, use_s] = feat(S_fr[:USE + 1, use_s]) @ wf + ymf
eval_nobody_k1(V_2f, 10, "No-body k=1 (2-FOLD CV 10ep)")

# --- 4. Smooth State RBF V_L(s) (MC R_200) on m in {2, 5, 10, 100} fresh episodes!
# For m=100, subsample 8000 training points evenly (80/ep) so Gram is 8000x8000 (exact & fast).
for m_eps in (2, 5, 10, 100):
    stride = 1 if m_eps <= 10 else 10
    s_tr = S_fr[:USE:stride, :m_eps].reshape(-1, 17).double()
    y_tr = g200[::stride, :m_eps].reshape(-1)
    n_per_ep = len(S_fr[:USE:stride, 0])
    ms_m = s_tr.mean(0); ss_m = s_tr.std(0).clamp(min=1e-6)
    u_tr = (s_tr - ms_m) / ss_m
    ym = y_tr.mean(); yc = y_tr - ym

    # Online eval places from the same m_eps fresh episodes (up to 1600 evenly spaced)
    s_on_all = S_fr[:USE, :m_eps].reshape(-1, 17)
    a_on_all = MEAN_fr[:USE, :m_eps].reshape(-1, 6)
    idx_on = torch.linspace(0, len(s_on_all) - 1, min(1600, len(s_on_all)), device=dev).long()
    s_on, a_on = s_on_all[idx_on], a_on_all[idx_on]
    mv_on = moved_for_states(s_on)
    dr_m_on, mu_n_on, dmu_m_on = matern_jac(s_on, a_on)
    dr_t_on, sn_t_on, dmu_t_on = mj_jac(s_on.cpu().numpy(), a_on.cpu().numpy())

    u_mu_on = (mu_n_on - ms_m) / ss_m
    u_tr_on = (sn_t_on - ms_m) / ss_m
    u_mu_b = (mu_n_b - ms_m) / ss_m
    u_tr_b = (sn_t_b - ms_m) / ss_m

    with torch.no_grad():
        d2_tt = torch.cdist(u_tr, u_tr, compute_mode="donot_use_mm_for_euclid_dist").square()
        d2_mo = torch.cdist(u_mu_on, u_tr, compute_mode="donot_use_mm_for_euclid_dist").square()
        d2_to = torch.cdist(u_tr_on, u_tr, compute_mode="donot_use_mm_for_euclid_dist").square()
        d2_mb = torch.cdist(u_mu_b, u_tr, compute_mode="donot_use_mm_for_euclid_dist").square()
        d2_tb = torch.cdist(u_tr_b, u_tr, compute_mode="donot_use_mm_for_euclid_dist").square()

    print(f"\n=== SMOOTH STATE RBF V_L(s) -> R_200 on m={m_eps} fresh eps (N_tr={len(u_tr)}, std(R200)={float(y_tr.std()):.1f}) ===", flush=True)
    n_folds = min(m_eps, 5)
    best_cv = None
    for L in L_GRID:
        inv2L2 = 1.0 / (2.0 * L * L)
        with torch.no_grad():
            K_tt = torch.exp(-d2_tt * inv2L2)
            best_L = None
            for lam in (1e-2, 1e-1, 1.0, 10.0, 100.0):
                sq = 0.0
                for f in range(n_folds):
                    e0, e1 = (f * m_eps) // n_folds, ((f + 1) * m_eps) // n_folds
                    va = torch.zeros(len(u_tr), dtype=torch.bool, device=dev)
                    # Note reshape(-1) was (T, m_eps) -> ep is col index!
                    ep_ids = torch.arange(len(u_tr), device=dev) % m_eps
                    va = (ep_ids >= e0) & (ep_ids < e1)
                    tr = ~va
                    Kf = K_tt[tr][:, tr].clone(); Kf.diagonal().add_(lam)
                    al = torch.cholesky_solve(yc[tr, None], torch.linalg.cholesky(Kf))[:, 0]; del Kf
                    pred = K_tt[va][:, tr] @ al
                    sq += float((pred - yc[va]).square().sum().item())
                rmse = math.sqrt(sq / len(u_tr))
                if best_L is None or rmse < best_L[0]: best_L = (rmse, lam)
            rmse_b, lam_b = best_L
            Kf = K_tt.clone(); Kf.diagonal().add_(lam_b)
            al = torch.cholesky_solve(yc[:, None], torch.linalg.cholesky(Kf))[:, 0]; del Kf, K_tt

            fac = -1.0 / (L * L)
            def dV_from_d2(d2_x, ux):
                Kx = torch.exp(-d2_x * inv2L2)
                return fac * ((Kx @ al)[:, None] * ux - Kx @ (al[:, None] * u_tr)) / ss_m

            dVm_on, dVt_on = dV_from_d2(d2_mo, u_mu_on), dV_from_d2(d2_to, u_tr_on)
            dVm_b, dVt_b = dV_from_d2(d2_mb, u_mu_b), dV_from_d2(d2_tb, u_tr_b)

            gm_on = dr_m_on + G * torch.einsum("ni,nia->na", dVm_on, dmu_m_on)
            gt_on = dr_t_on + G * torch.einsum("ni,nia->na", dVt_on, dmu_t_on)
            gm_b = dr_m_b + G * torch.einsum("ni,nia->na", dVm_b, dmu_m_b)
            gt_b = dr_t_b + G * torch.einsum("ni,nia->na", dVt_b, dmu_t_b)

            cos_on = cos_t(gm_on, gt_on)
            rm_o0, rm_o1, sm_o = corr_from_c(mv_on, gm_on)
            rt_o0, rt_o1, st_o = corr_from_c(mv_on, gt_on)
            rm_b0, _, _ = corr_from_c(mv_bank[:, :256], gm_b[:256])
            _, rm_b1, _ = corr_from_c(mv_bank[:, 256:], gm_b[256:])
            rt_b0, _, _ = corr_from_c(mv_bank[:, :256], gt_b[:256])
            _, rt_b1, _ = corr_from_c(mv_bank[:, 256:], gt_b[256:])

            if best_cv is None or rmse_b < best_cv[0]:
                best_cv = (rmse_b, L, lam_b, rm_o0, rm_o1, rt_o0, rt_o1, rm_b0, rm_b1)
        print(f"   L={L:4.1f} lam={lam_b:5g} RMSE={rmse_b:5.2f} cos={cos_on:+.3f} | ONLINE Mat {rm_o0:+.3f}/{rm_o1:+.3f} (sc {sm_o:+.2f}) True {rt_o0:+.3f}/{rt_o1:+.3f} | BANK Mat {rm_b0:+.3f}/{rm_b1:+.3f} True {rt_b0:+.3f}/{rt_b1:+.3f}", flush=True)
        log.add_scalar(f"smooth_m{m_eps}/online_mat_ep10", rm_o0, int(round(1000 / L)))
        log.add_scalar(f"smooth_m{m_eps}/online_true_ep10", rt_o0, int(round(1000 / L)))
    print(f"   -> CV PICK m={m_eps}: L={best_cv[1]:g}, lam={best_cv[2]:g} | ONLINE Mat {best_cv[3]:+.3f}/{best_cv[4]:+.3f} True {best_cv[5]:+.3f}/{best_cv[6]:+.3f} | BANK Mat {best_cv[7]:+.3f}/{best_cv[8]:+.3f}", flush=True)

log.close()
print(f"\nDone smooth_fresh_V_bank life {life} in {time.time()-begun:.1f}s!", flush=True)
