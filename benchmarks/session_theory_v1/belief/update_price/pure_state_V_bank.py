"""PRE-REGISTERED PURE STATE-SPACE V_L(s) TEST ON slope_bank_{0,1}.pt (testing our Q_fake degeneracy theorem):

In 48920-48923, unconstrained off-policy Q(s, a) = b_0 + V(s) + g(s).da + 0.5 da^T H(s) da exploited an exact
non-identifiability degeneracy (Q_fake): because da_t = a_t - pi_10(s_t) != 0 on lived rows and == 0 at next
actions pi_10(s'), the model fit r_t into A(s, a) with E_200 = 8.02 (97.3% variance explained) while collapsing
V(s) to a near-constant (std(V) = 0.9 instead of ~40!).

Exact test of eliminating Q_fake (ZERO action argument in V(s), ZERO model draws in fitting V):
Fit PURE STATE-SPACE smooth V_L(s) (17D state RBF k_L(s, s') only!) on real transitions (s_t, r_t, s_{t+1}) via:
  (A) Exact K-step telescoping Bellman solve S_K K_V_bell S_K^T (K = 20, L in {16, 8, 4, 2}, lam by held-out E_50)
      on windows: ep1_9 (9k policy rows), last_3k (eps 7-9), and last_1k (ep 9, closest to rule_10).
  (B) Direct smooth RBF regression of V_L(s) onto realized 200-step discounted returns R_200(t) on ep1_9 and last_3k
      (zero Bellman equation, guaranteed O(40) state-value scale; lam & L picked by held-out episode CV RMSE).
Pull grad_s V_L(s') through 1-step Matern Jacobian (method) and oracle 1-step MuJoCo Jacobian (diagnosis),
evaluating on slope_bank_{0,1}.pt (target > +0.50 in both lives; < +0.30 = not there).

Usage: .venv/bin/python -u /var/tmp/oab/neon/pure_state_V_bank.py LIFE
"""
import sys, os, math, time, copy
import numpy as np
import torch
import gymnasium as gym
import mujoco
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, ".")
from cleanrl.shared.runtime import configure_runtime
configure_runtime()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from cleanrl.shared.hc_lives import Life, _library

FOLDER = "benchmarks/session_theory_v1/belief/update_price/"
LEAK = "/var/tmp/oab/leak/"
NEON = "/var/tmp/oab/neon/"
life = int(sys.argv[1])
dev = "cuda"
dd = torch.double
N_ROWS = 10000
G = 0.99
EPS, M_BANK = 0.05, 100
THREADS = 8
ENC_LEN = (17 + 1) * 256 + 2 * (256 + 1) * 256
ACT_LEN = (35 + 1) * 256 + (530 + 1) * 256 + (256 + 1) * 256 + (256 + 1) * 12
L_GRID = (16.0, 8.0, 4.0, 2.0)
LAM_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
begun = time.time()

log = SummaryWriter(f"runs/HalfCheetah-v4__pure_state_V_bank_life{life}__1__{int(begun)}")

bank = torch.load(f"{LEAK}slope_bank_{life}.pt", weights_only=False, map_location="cpu")
true_ep10 = bank["true"][:, :256].mean(1)
true_ep10_49 = bank["true"][:, 256:].mean(1)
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
sn_10k_gpu = rows_10k[:, 23:40].float().to(dev)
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
            while size(hi) < EPS: hi *= 2.0
            for _ in range(16):
                c = 0.5 * (lo + hi); lo, hi = (c, hi) if size(c) < EPS else (lo, c)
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
    return float(np.corrcoef(pred, true_ep10)[0, 1]), float(np.corrcoef(pred, true_ep10_49)[0, 1])

# --- 1. Matern 1-step (mu_next, dmu_da, dr_hat_da) + Oracle 1-step MuJoCo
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
s_10k_d, a0_10k_d = s_10k_gpu.double(), a0_10k.double()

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

dr_hat_da = torch.zeros((N_ROWS, 6), device=dev, dtype=torch.float32)
x_tr_sp = x_train / sp_w
for i0 in range(0, N_ROWS, 500):
    i1 = min(N_ROWS, i0 + 500)
    a_v = a0_10k_d[i0:i1].clone().requires_grad_(True)
    z = (torch.cat([s_10k_d[i0:i1], a_v], dim=1) - mx) / sx
    r_hat = (Matern.apply(gap2(z / sp_w, x_tr_sp), sp_nu) @ sp_alpha) * ss_sp + ms_sp - 0.1 * a_v.square().sum(1)
    dr_hat_da[i0:i1] = torch.autograd.grad(r_hat.sum(), a_v)[0].float().detach()

mu_next = torch.zeros((N_ROWS, 17), device=dev, dtype=torch.float32)
dmu_da = torch.zeros((N_ROWS, 17, 6), device=dev, dtype=torch.float32)
for j in range(17):
    law = o_loc["laws"][j]
    w_l, v_nu = law["lengths"].to(dev, dd), float(law["index"])
    with torch.no_grad():
        X = x_train / w_l
        K = Matern.apply(gap2(X, X), v_nu); K.diagonal().add_(1e-10)
        C = torch.linalg.cholesky(K); del K
        alpha_j = torch.cholesky_solve(y_train[:, j:j + 1], C)[:, 0]; del C
    for i0 in range(0, N_ROWS, 500):
        i1 = min(N_ROWS, i0 + 500)
        a_v = a0_10k_d[i0:i1].clone().requires_grad_(True)
        z = (torch.cat([s_10k_d[i0:i1], a_v], dim=1) - mx) / sx
        dy_b = Matern.apply(gap2(z / w_l, X), v_nu) @ alpha_j
        mu_next[i0:i1, j] = (s_10k_d[i0:i1, j] + my[j] + sy[j] * dy_b.detach()).float()
        dmu_da[i0:i1, j, :] = torch.autograd.grad((sy[j] * dy_b).sum(), a_v)[0].float().detach()
    del X, alpha_j

body = gym.make("HalfCheetah-v4").unwrapped
body.reset(seed=0); model = body.model; frame_skip = body.frame_skip
energy = copy.deepcopy(model); energy.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
CHUNK_1S = 2000
data_1s = [mujoco.MjData(model) for _ in range(CHUNK_1S)]
scratch_1s = [mujoco.MjData(energy) for _ in range(CHUNK_1S)]

def step1_mujoco(states_np, acts_np):
    N_tot = len(states_np)
    r_out, s_out = np.zeros(N_tot, dtype=np.float64), np.zeros((N_tot, 17), dtype=np.float64)
    for i0 in range(0, N_tot, CHUNK_1S):
        i1 = min(N_tot, i0 + CHUNK_1S); m = i1 - i0
        pays, ends = np.zeros((m, 1), dtype=np.float64), np.zeros((2, m, 17), dtype=np.float64)
        act_c = np.ascontiguousarray(acts_np[i0:i1, None, :], dtype=np.float32)
        for i in range(m):
            mujoco.mj_resetData(model, data_1s[i])
            data_1s[i].qpos[1:] = states_np[i0 + i, :8]; data_1s[i].qvel[:] = states_np[i0 + i, 8:]
        lives = (Life * m)()
        for i, l in enumerate(lives):
            l.model, l.data, l.energy_model, l.scratch = model._address, data_1s[i]._address, energy._address, scratch_1s[i]._address
            l.wants, l.first, l.final = pay_want.ctypes.data, ends[0, i].ctypes.data, ends[1, i].ctypes.data
            l.steps, l.frame_skip = 1, frame_skip
            l.obs, l.positions, l.act, l.want, l.zs, l.hidden = 17, 0, 6, 18, 256, 256
            l.actions, l.rewards = act_c[i].ctypes.data, pays[i].ctypes.data
        _library().cleanrl_live(lives, m, THREADS)
        r_out[i0:i1], s_out[i0:i1] = pays[:, 0], ends[1]
    return r_out, s_out

s_10k_np = rows_10k[:, :17].numpy().astype(np.float64)
a0_10k_np = a0_10k.cpu().numpy().astype(np.float32)
_, s_true_next_np = step1_mujoco(s_10k_np, a0_10k_np)
eps_mj = 1e-3
dr_true_da_np = np.zeros((N_ROWS, 6), dtype=np.float32)
ds_true_da_np = np.zeros((N_ROWS, 17, 6), dtype=np.float32)
for j in range(6):
    ap, am = np.clip(a0_10k_np.copy(), -1.0, 1.0), np.clip(a0_10k_np.copy(), -1.0, 1.0)
    ap[:, j] = np.clip(a0_10k_np[:, j] + eps_mj, -1.0, 1.0)
    am[:, j] = np.clip(a0_10k_np[:, j] - eps_mj, -1.0, 1.0)
    denom = np.maximum(ap[:, j] - am[:, j], 1e-6).astype(np.float64)
    rp, sp = step1_mujoco(s_10k_np, ap); rm, sm = step1_mujoco(s_10k_np, am)
    dr_true_da_np[:, j] = ((rp - rm) / denom).astype(np.float32)
    ds_true_da_np[:, :, j] = ((sp - sm) / denom[:, None]).astype(np.float32)

s_true_next_g = torch.tensor(s_true_next_np, device=dev, dtype=torch.float32)
dr_true_da = torch.tensor(dr_true_da_np, device=dev, dtype=torch.float32)
ds_true_da = torch.tensor(ds_true_da_np, device=dev, dtype=torch.float32)
print(f"== life {life}: Matern + 1-step MuJoCo ready at {time.time()-begun:.1f}s", flush=True)

# Standardized 17D states
ms = s_10k_gpu.double().mean(0)
ss = s_10k_gpu.double().std(0).clamp(min=1e-6)
us_all = (s_10k_gpu.double() - ms) / ss
us_nxt_all = (sn_10k_gpu.double() - ms) / ss
us_mu_next = (mu_next.double() - ms) / ss
us_tr_next = (s_true_next_g.double() - ms) / ss

# --- (A) Pure state-space K=20 telescoping Bellman V_L(s) (NO action argument at all -> Q_fake IMPOSSIBLE!)
ep_len = 999
K_TEL = 20
M_ep = ep_len - K_TEL + 1
S_ep = torch.zeros((M_ep, ep_len), device=dev, dtype=dd)
disc_K = torch.tensor(G ** np.arange(K_TEL), device=dev, dtype=dd)
for t in range(M_ep):
    S_ep[t, t:t + K_TEL] = disc_K
disc_50 = torch.tensor(G ** np.arange(50), device=dev, dtype=dd)

def eval_pure_bellman_window(w_name, ep_list):
    n_ep = len(ep_list)
    idxs = torch.cat([torch.arange(e * 1000, e * 1000 + ep_len, device=dev) for e in ep_list])
    u_s = us_all[idxs]
    u_n = us_nxt_all[idxs]
    r_w = r_10k_gpu[idxs]
    y_w = (S_ep @ r_w.view(n_ep, ep_len).T).T.reshape(n_ep * M_ep)
    with torch.no_grad():
        d2_ss = torch.cdist(u_s, u_s, compute_mode="donot_use_mm_for_euclid_dist").square()
        d2_sn = torch.cdist(u_s, u_n, compute_mode="donot_use_mm_for_euclid_dist").square()
        d2_nn = torch.cdist(u_n, u_n, compute_mode="donot_use_mm_for_euclid_dist").square()
        d2_ms = torch.cdist(us_mu_next, u_s, compute_mode="donot_use_mm_for_euclid_dist").square()
        d2_mn = torch.cdist(us_mu_next, u_n, compute_mode="donot_use_mm_for_euclid_dist").square()
        d2_ts = torch.cdist(us_tr_next, u_s, compute_mode="donot_use_mm_for_euclid_dist").square()
        d2_tn = torch.cdist(us_tr_next, u_n, compute_mode="donot_use_mm_for_euclid_dist").square()

    print(f"\n=== (A) PURE STATE V_L(s) K=20 BELLMAN (window={w_name}, eps={ep_list[0]}..{ep_list[-1]}) ===", flush=True)
    best_pick = None
    for L in L_GRID:
        inv2L2 = 1.0 / (2.0 * L * L)
        with torch.no_grad():
            K_bell = 0.01 + torch.exp(-d2_ss * inv2L2) - G * (torch.exp(-d2_sn * inv2L2) + torch.exp(-d2_sn.T * inv2L2)) + (G * G) * torch.exp(-d2_nn * inv2L2)
            tmp = torch.einsum("mt,etfu->emfu", S_ep, K_bell.view(n_ep, ep_len, n_ep, ep_len))
            K_tele = torch.einsum("emfu,nu->emfn", tmp, S_ep).reshape(n_ep * M_ep, n_ep * M_ep)
            del tmp
            c_base = 0.01 * (((1.0 - G ** K_TEL) / (1.0 - G)) ** 2)
            diag_sc = max(float((K_tele.diagonal() - c_base).mean().item()), 1e-6)

            # Leave-1-episode-out CV (if n_ep >= 3, else 5 contiguous time blocks in ep 9!)
            n_folds = n_ep if n_ep >= 3 else 5
            best_L = None
            for lam_rel in LAM_GRID:
                lam = lam_rel * diag_sc + 1e-10
                delta_cv = torch.zeros(n_ep * ep_len, device=dev, dtype=dd)
                for f in range(n_folds):
                    if n_ep >= 3:
                        va_w = torch.zeros(n_ep * M_ep, dtype=torch.bool, device=dev); va_w[f * M_ep:(f + 1) * M_ep] = True
                        va_r = torch.zeros(n_ep * ep_len, dtype=torch.bool, device=dev); va_r[f * ep_len:(f + 1) * ep_len] = True
                    else:
                        b0, b1 = f * (M_ep // 5), (f + 1) * (M_ep // 5) if f < 4 else M_ep
                        va_w = torch.zeros(M_ep, dtype=torch.bool, device=dev); va_w[b0:b1] = True
                        r0, r1 = f * (ep_len // 5), (f + 1) * (ep_len // 5) if f < 4 else ep_len
                        va_r = torch.zeros(ep_len, dtype=torch.bool, device=dev); va_r[r0:r1] = True
                    tr_w = ~va_w
                    K_tt = K_tele[tr_w][:, tr_w].clone(); K_tt.diagonal().add_(lam)
                    C = torch.linalg.cholesky(K_tt)
                    bf = torch.cholesky_solve(y_w[tr_w, None], C)[:, 0]; del K_tt, C
                    bfull = torch.zeros(n_ep * M_ep, device=dev, dtype=dd); bfull[tr_w] = bf
                    af = torch.einsum("mt,em->et", S_ep, bfull.view(n_ep, M_ep)).reshape(n_ep * ep_len)
                    delta_cv[va_r] = r_w[va_r] - K_bell[va_r] @ af
                e50 = float((delta_cv.view(n_ep, ep_len).unfold(1, 50, 1) * disc_50).sum(-1).square().mean().sqrt().item())
                if best_L is None or e50 < best_L[0]: best_L = (e50, lam_rel)
                if best_pick is None or e50 < best_pick[0]: best_pick = (e50, L, lam_rel)

            e50_b, lam_b = best_L
            K_fit = K_tele.clone(); K_fit.diagonal().add_(lam_b * diag_sc + 1e-10)
            C = torch.linalg.cholesky(K_fit)
            beta = torch.cholesky_solve(y_w[:, None], C)[:, 0]; del K_fit, C, K_tele
            alpha = torch.einsum("mt,em->et", S_ep, beta.view(n_ep, M_ep)).reshape(n_ep * ep_len)

            K_ms, K_mn = torch.exp(-d2_ms * inv2L2), torch.exp(-d2_mn * inv2L2)
            K_ts, K_tn = torch.exp(-d2_ts * inv2L2), torch.exp(-d2_tn * inv2L2)
            V_mu = K_ms @ alpha - G * (K_mn @ alpha)
            std_V = float(V_mu.std().item())
            fac = -1.0 / (L * L)
            dV_m = (fac * ((K_ms @ alpha)[:, None] * us_mu_next - K_ms @ (alpha[:, None] * u_s) - G * ((K_mn @ alpha)[:, None] * us_mu_next - K_mn @ (alpha[:, None] * u_n))) / ss).float()
            dV_t = (fac * ((K_ts @ alpha)[:, None] * us_tr_next - K_ts @ (alpha[:, None] * u_s) - G * ((K_tn @ alpha)[:, None] * us_tr_next - K_tn @ (alpha[:, None] * u_n))) / ss).float()
            del K_bell, K_ms, K_mn, K_ts, K_tn

            gV_m = G * torch.einsum("ni,nia->na", dV_m, dmu_da)
            gV_t = G * torch.einsum("ni,nia->na", dV_t, ds_true_da)
            cos_mt = float((gV_m * gV_t).sum() / (gV_m.norm() * gV_t.norm() + 1e-18))
            rms_m = float(gV_m.square().mean().sqrt().item())

        mf0, mf1 = score_ga(dr_hat_da + gV_m)
        mv0, mv1 = score_ga(gV_m)
        tf0, tf1 = score_ga(dr_true_da + gV_t)
        tv0, tv1 = score_ga(gV_t)
        print(f"   L={L:4.1f} lam={lam_b:6g} E50={e50_b:5.2f} | std(V)={std_V:5.1f} cos={cos_mt:+.3f} rms={rms_m:.3f} | Matern full {mf0:+.3f}/{mf1:+.3f} V {mv0:+.3f}/{mv1:+.3f} | True full {tf0:+.3f}/{tf1:+.3f} V {tv0:+.3f}/{tv1:+.3f}", flush=True)
        log.add_scalar(f"bell_{w_name}/matern_full_ep10", mf0, int(round(1000 / L)))
        log.add_scalar(f"bell_{w_name}/true_V_ep10", tv0, int(round(1000 / L)))
    print(f"   -> CV pick for {w_name}: L={best_pick[1]:g}, lam={best_pick[2]:g} (E50={best_pick[0]:.2f})", flush=True)

eval_pure_bellman_window("ep1_9", list(range(1, 10)))
eval_pure_bellman_window("last_3k", [7, 8, 9])
eval_pure_bellman_window("last_1k", [9])

# --- (B) Direct smooth RBF V_L(s) fitted to realized 200-step discounted returns R_200(t) (ZERO Bellman eq!)
disc_200 = torch.tensor(G ** np.arange(200), device=dev, dtype=dd)
R200_ep = r_10k_gpu.view(10, 1000).unfold(1, 200, 1)  # (10, 801, 200)
R200_val = (R200_ep * disc_200).sum(-1)               # (10, 801)

def eval_mc_window(w_name, ep_list):
    n_ep = len(ep_list)
    idxs = torch.cat([torch.arange(e * 1000, e * 1000 + 801, device=dev) for e in ep_list])
    u_s = us_all[idxs]
    y_mc = R200_val[ep_list].reshape(-1)
    y_mean = y_mc.mean()
    y_c = y_mc - y_mean
    with torch.no_grad():
        d2_ss = torch.cdist(u_s, u_s, compute_mode="donot_use_mm_for_euclid_dist").square()
        d2_ms = torch.cdist(us_mu_next, u_s, compute_mode="donot_use_mm_for_euclid_dist").square()
        d2_ts = torch.cdist(us_tr_next, u_s, compute_mode="donot_use_mm_for_euclid_dist").square()

    print(f"\n=== (B) DIRECT SMOOTH MC V_L(s) -> R_200 (window={w_name}, std(R200)={float(y_mc.std()):.1f}) ===", flush=True)
    best_pick = None
    for L in L_GRID:
        inv2L2 = 1.0 / (2.0 * L * L)
        with torch.no_grad():
            K_ss = torch.exp(-d2_ss * inv2L2)
            n_folds = n_ep if n_ep >= 3 else 5
            best_L = None
            for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
                sq = 0.0
                for f in range(n_folds):
                    va = torch.zeros(len(u_s), dtype=torch.bool, device=dev)
                    va[f * 801:(f + 1) * 801] = True
                    tr = ~va
                    K_tt = K_ss[tr][:, tr].clone(); K_tt.diagonal().add_(lam)
                    C = torch.linalg.cholesky(K_tt)
                    al = torch.cholesky_solve(y_c[tr, None], C)[:, 0]; del K_tt, C
                    pred = K_ss[va][:, tr] @ al
                    sq += float((pred - y_c[va]).square().sum().item())
                rmse = math.sqrt(sq / len(u_s))
                if best_L is None or rmse < best_L[0]: best_L = (rmse, lam)
                if best_pick is None or rmse < best_pick[0]: best_pick = (rmse, L, lam)

            rmse_b, lam_b = best_L
            K_fit = K_ss.clone(); K_fit.diagonal().add_(lam_b)
            C = torch.linalg.cholesky(K_fit)
            alpha = torch.cholesky_solve(y_c[:, None], C)[:, 0]; del K_fit, C, K_ss
            K_ms, K_ts = torch.exp(-d2_ms * inv2L2), torch.exp(-d2_ts * inv2L2)
            V_mu = K_ms @ alpha
            std_V = float(V_mu.std().item())
            fac = -1.0 / (L * L)
            dV_m = (fac * ((K_ms @ alpha)[:, None] * us_mu_next - K_ms @ (alpha[:, None] * u_s)) / ss).float()
            dV_t = (fac * ((K_ts @ alpha)[:, None] * us_tr_next - K_ts @ (alpha[:, None] * u_s)) / ss).float()
            del K_ms, K_ts

            gV_m = G * torch.einsum("ni,nia->na", dV_m, dmu_da)
            gV_t = G * torch.einsum("ni,nia->na", dV_t, ds_true_da)
            cos_mt = float((gV_m * gV_t).sum() / (gV_m.norm() * gV_t.norm() + 1e-18))
            rms_m = float(gV_m.square().mean().sqrt().item())

        mf0, mf1 = score_ga(dr_hat_da + gV_m)
        mv0, mv1 = score_ga(gV_m)
        tf0, tf1 = score_ga(dr_true_da + gV_t)
        tv0, tv1 = score_ga(gV_t)
        print(f"   L={L:4.1f} lam={lam_b:5g} RMSE={rmse_b:5.2f} | std(V)={std_V:5.1f} cos={cos_mt:+.3f} rms={rms_m:.3f} | Matern full {mf0:+.3f}/{mf1:+.3f} V {mv0:+.3f}/{mv1:+.3f} | True full {tf0:+.3f}/{tf1:+.3f} V {tv0:+.3f}/{tv1:+.3f}", flush=True)
        log.add_scalar(f"mc_{w_name}/matern_full_ep10", mf0, int(round(1000 / L)))
        log.add_scalar(f"mc_{w_name}/true_V_ep10", tv0, int(round(1000 / L)))
    print(f"   -> CV pick for MC {w_name}: L={best_pick[1]:g}, lam={best_pick[2]:g} (RMSE={best_pick[0]:.2f})", flush=True)

eval_mc_window("ep1_9", list(range(1, 10)))
eval_mc_window("last_3k", [7, 8, 9])

log.close()
print(f"\nDone pure_state_V_bank life {life} in {time.time()-begun:.1f}s!", flush=True)
