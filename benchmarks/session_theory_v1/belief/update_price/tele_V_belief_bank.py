"""PRE-REGISTERED SEPARATION TEST FOR THE TELESCOPING FACTORED RESOLVENT V_hat(s) (follow-up to 48920/48921):
In 48920/48921, our off-policy K-step telescoping + factored kernel Q(s, a) = b_0 + V(s) + g(s).da + 0.5 da^T H(s) da
slashed held-out off-policy 200-step telescoping error E_200 from 43.70 -> 17.17 (life 0) and 48.56 -> 8.02 (life 1,
97.3% variance explained!), yet g_hat(s) alone had tiny rms (0.107 in L1) and failed on life 1 (-0.191 / -0.031).

Zero-retuning test: using the EXACT SAME fitted V_hat(s) = SIGMA_V2 * sum_j alpha_j [k_L(s, s_j) - G k_L(s, s'_j)]
from 48920/48921 (exact lam_rel from Rule 1 min E_50, NO new hyperparameters!), pull grad_s V_hat(s') through:
1. 1-step Matern belief Jacobian: Matern full = dr_hat/da + 0.99 grad_s V_hat(s'_hat) . ds'_hat/da (and V-only).
2. Oracle 1-step MuJoCo Jacobian (simulator measures only): True full and True V-only.
Also prints V_hat(s) std on lived states and checks exactness of grad_s V_hat via eps=1e-6 FD.

Pre-registered bar at the ALREADY-PICKED Rule 1 setting (K=20, L=16 in BOTH lives):
> +0.50 in BOTH lives on slope_bank_{0,1}.pt = breakthrough; < +0.30 in either = not there.

Usage: .venv/bin/python -u /var/tmp/oab/neon/tele_V_belief_bank.py LIFE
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
SIGMA_V2 = 1.0 / (1.0 - G)  # 100.0 (exact match to 48920/48921)
begun = time.time()

log = SummaryWriter(f"runs/HalfCheetah-v4__tele_V_belief_bank_life{life}__1__{int(begun)}")

saved_t = torch.load(f"{NEON}tele_factored_bank_life{life}.pt", weights_only=False, map_location="cpu")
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
    return float(np.corrcoef(pred, true_ep10)[0, 1]), float(np.corrcoef(pred, true_ep10_49)[0, 1])

# --- 1. Matern 1-step (mu_next, dmu_da, dr_hat_da)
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
print(f"== life {life}: Matern ready at {time.time()-begun:.1f}s", flush=True)

# --- 2. Oracle 1-step MuJoCo Jacobian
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

# --- 3. Exact factored telescoping V_hat(s) across all (K, L) from 48920/48921 (ZERO re-tuning!)
idx_all = torch.arange(N_ROWS, device=dev)
valid_idx = idx_all[(idx_all % 1000) != 999]
N_TR = len(valid_idx)
ep_len = 999
r_tr = r_10k_gpu[valid_idx]
s_lived = s_10k_gpu[valid_idx].double()
s_next = sn_10k_gpu[valid_idx].double()
da_lived = (a_10k_gpu[valid_idx] - a0_10k[valid_idx]).double()
ms, ss = s_lived.mean(0), s_lived.std(0).clamp(min=1e-6)
us_lived = (s_lived - ms) / ss
us_next = (s_next - ms) / ss
us_mu_next = (mu_next.double() - ms) / ss
us_tr_next = (s_true_next_g.double() - ms) / ss

with torch.no_grad():
    d2_ss = torch.cdist(us_lived, us_lived, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_sn = torch.cdist(us_lived, us_next, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_nn = torch.cdist(us_next, us_next, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_ms = torch.cdist(us_mu_next, us_lived, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_mn = torch.cdist(us_mu_next, us_next, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_ts = torch.cdist(us_tr_next, us_lived, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_tn = torch.cdist(us_tr_next, us_next, compute_mode="donot_use_mm_for_euclid_dist").square()
    da_gram = da_lived @ da_lived.T
    act_kern = da_gram + 0.5 * da_gram.square()
    del da_gram

def build_S_ep(K):
    M_ep = ep_len - K + 1
    S = torch.zeros((M_ep, ep_len), device=dev, dtype=dd)
    disc = torch.tensor(G ** np.arange(K), device=dev, dtype=dd)
    for t in range(M_ep):
        S[t, t:t + K] = disc
    return S

S_eps = {K: build_S_ep(K) for K in (1, 20, 100)}
def apply_S_left(K, vec):
    if K == 1: return vec
    S = S_eps[K]; return (S @ vec.view(10, ep_len).T).T.reshape(10 * S.shape[0])
def apply_S_both(K, K_mat):
    if K == 1: return K_mat.clone()
    S = S_eps[K]; M_ep = S.shape[0]
    tmp = torch.einsum("mt,etfu->emfu", S, K_mat.view(10, ep_len, 10, ep_len))
    out = torch.einsum("emfu,nu->emfn", tmp, S).reshape(10 * M_ep, 10 * M_ep)
    del tmp; return out
def apply_ST_vec(K, beta_win):
    if K == 1: return beta_win
    S = S_eps[K]; return torch.einsum("mt,em->et", S, beta_win.view(10, S.shape[0])).reshape(N_TR)

r1_pick = saved_t["rule1"]
print(f"\n=== TELESCOPING V_hat(s') + 1-STEP JACOBIAN (exact Rule 1 pick: K={r1_pick['K']}, L={r1_pick['L']:g}) ===", flush=True)
print("   K    L    lam    | std(V) cos(dV_m,t) rms(dV_m) | Matern full (ep10/10_49) | Matern V-only | True full (oracle) | True V-only (oracle)", flush=True)

fd_done = False
for L in (32.0, 16.0, 8.0, 4.0, 2.0):
    inv2L2 = 1.0 / (2.0 * L * L)
    with torch.no_grad():
        K_ss = torch.exp(-d2_ss * inv2L2)
        K_sn = torch.exp(-d2_sn * inv2L2)
        K_nn = torch.exp(-d2_nn * inv2L2)
        K_bell = 1.0 + SIGMA_V2 * (K_ss - G * (K_sn + K_sn.T) + (G * G) * K_nn) + K_ss * act_kern
        del K_ss, K_sn, K_nn
        K_ms, K_mn = torch.exp(-d2_ms * inv2L2), torch.exp(-d2_mn * inv2L2)
        K_ts, K_tn = torch.exp(-d2_ts * inv2L2), torch.exp(-d2_tn * inv2L2)

    for K in (1, 20, 100):
        rec = next(x for x in saved_t["records"] if x["K"] == K and abs(x["L"] - L) < 1e-9)
        lam_b = rec["lam"]
        with torch.no_grad():
            K_tele = apply_S_both(K, K_bell)
            y_tele = apply_S_left(K, r_tr)
            c_base = ((1.0 - G ** K) / (1.0 - G)) ** 2
            diag_sc = max(float((K_tele.diagonal() - c_base).mean().item()), 1e-6)
            K_tele.diagonal().add_(lam_b * diag_sc + 1e-10)
            C = torch.linalg.cholesky(K_tele)
            beta = torch.cholesky_solve(y_tele[:, None], C)[:, 0]
            alpha = apply_ST_vec(K, beta)
            del K_tele, C

            # V_hat(mu_next) and exact closed-form grad_s V_hat at mu_next and s_true_next!
            V_mu = SIGMA_V2 * (K_ms @ alpha - G * (K_mn @ alpha))
            std_V = float(V_mu.std().item())
            fac = -(SIGMA_V2 / (L * L))
            gu_m = fac * ((K_ms @ alpha)[:, None] * us_mu_next - K_ms @ (alpha[:, None] * us_lived) - G * ((K_mn @ alpha)[:, None] * us_mu_next - K_mn @ (alpha[:, None] * us_next)))
            gu_t = fac * ((K_ts @ alpha)[:, None] * us_tr_next - K_ts @ (alpha[:, None] * us_lived) - G * ((K_tn @ alpha)[:, None] * us_tr_next - K_tn @ (alpha[:, None] * us_next)))
            dV_ds_m = (gu_m / ss).float()
            dV_ds_t = (gu_t / ss).float()

            if not fd_done and K == 20 and L == 16.0:
                ci = torch.tensor([100, 2500, 5000, 7500, 9900], device=dev)
                ep = 1e-6
                fd_g = torch.zeros((5, 17), device=dev, dtype=dd)
                for jj in range(17):
                    sp, sm = mu_next[ci].double().clone(), mu_next[ci].double().clone()
                    sp[:, jj] += ep; sm[:, jj] -= ep
                    def ev_V(sv):
                        uv = (sv - ms) / ss
                        k1 = torch.exp(-torch.cdist(uv, us_lived, compute_mode="donot_use_mm_for_euclid_dist").square() * inv2L2)
                        k2 = torch.exp(-torch.cdist(uv, us_next, compute_mode="donot_use_mm_for_euclid_dist").square() * inv2L2)
                        return SIGMA_V2 * (k1 @ alpha - G * (k2 @ alpha))
                    fd_g[:, jj] = (ev_V(sp) - ev_V(sm)) / (2 * ep)
                rel = float((fd_g - dV_ds_m[ci].double()).abs().max() / (fd_g.abs().max() + 1e-12))
                print(f"   [FD exactness check grad_s V_hat (K=20, L=16, eps=1e-6): max_rel={rel:.2e}]", flush=True)
                assert rel < 1e-5
                fd_done = True

            gV_m = G * torch.einsum("ni,nia->na", dV_ds_m, dmu_da)
            gV_t = G * torch.einsum("ni,nia->na", dV_ds_t, ds_true_da)
            cos_mt = float((gV_m * gV_t).sum() / (gV_m.norm() * gV_t.norm() + 1e-18))
            rms_m = float(gV_m.square().mean().sqrt().item())

        mf0, mf1 = score_ga(dr_hat_da + gV_m)
        mv0, mv1 = score_ga(gV_m)
        tf0, tf1 = score_ga(dr_true_da + gV_t)
        tv0, tv1 = score_ga(gV_t)
        star = " <-- RULE_1 PICK" if (K == r1_pick["K"] and abs(L - r1_pick["L"]) < 1e-6) else ""
        print(f"   {K:3d} {L:5.1f} {lam_b:6g} | {std_V:6.1f} {cos_mt:+9.3f} {rms_m:9.3f} | {mf0:+.3f} / {mf1:+.3f}            | {mv0:+.3f} / {mv1:+.3f} | {tf0:+.3f} / {tf1:+.3f}      | {tv0:+.3f} / {tv1:+.3f}{star}", flush=True)
        log.add_scalar(f"K{K}/matern_full_ep10", mf0, int(round(1000 / L)))
        log.add_scalar(f"K{K}/matern_V_ep10", mv0, int(round(1000 / L)))
        log.add_scalar(f"K{K}/true_full_ep10", tf0, int(round(1000 / L)))
        log.add_scalar(f"K{K}/true_V_ep10", tv0, int(round(1000 / L)))
    del K_bell, K_ms, K_mn, K_ts, K_tn

log.close()
print(f"\nDone tele_V_belief_bank life {life} in {time.time()-begun:.1f}s!", flush=True)
