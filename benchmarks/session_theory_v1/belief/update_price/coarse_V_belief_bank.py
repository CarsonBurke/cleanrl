"""PRE-REGISTERED SEPARATION TEST ON slope_bank_{0,1}.pt (follow-up to coarse_resolvent_bank.py 48889/48890):
In 48889/48890, isotropic coarse Q_L(s, a) cut held-out off-policy 50-step telescoping error E_50 by 56-58% in BOTH
lives (21.31 -> 15.15 L0; 22.85 -> 14.80 L1 at L=20.0), yet direct dQ_L/da was tiny (rms 0.17-0.27) and failed on
life 1 (-0.120 / +0.005).

Hypothesis: An isotropic coarse kernel in 23D (s, a) squashes the O(1) action advantage A(s, a) underneath the O(200)
state value V(s). Separating them -- using V_L(s) := Q_L(s, pi_10(s)) from the EXACT SAME off-policy coarse resolvent
(at the EXACT lam_rel already chosen by Rule 1 min E_50 in 48889/48890, ZERO re-tuning!) and pulling grad_s V_L(s')
through the 1-step Matern belief Jacobian (dr_hat/da, ds'_hat/da) -- tests:
1. Does belief_full(L) = dr_hat/da + 0.99 grad_s V_L(s'_hat) . ds'_hat/da clear > +0.50 in BOTH lives on slope_bank
   at the ALREADY-PICKED Rule 1 resolution L = 20.0? (< +0.30 in either = not there.)
2. Does coarser L prevent the cos(ds'/da) = 0.665 -> cos(dV/da) = 0.236 collapse seen with sharp neural V_TD7?
3. Oracle ceiling (simulator measures only): true_full(L) and true_V_only(L) with exact 1-step MuJoCo Jacobian.

Usage: .venv/bin/python -u /var/tmp/oab/neon/coarse_V_belief_bank.py LIFE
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
begun = time.time()

log = SummaryWriter(f"runs/HalfCheetah-v4__coarse_V_belief_bank_life{life}__1__{int(begun)}")

# Load saved bank, 48889/48890 picks, and lived rows
saved_c = torch.load(f"{NEON}coarse_resolvent_bank_life{life}.pt", weights_only=False, map_location="cpu")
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
    an0_10k = policy_forward_diff(w_full_const, sn_10k_gpu)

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

# --- 1. Exact 1-step Matern (mu_next, dmu_da, dr_hat_da) on all 10,000 rows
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
ms, ss = speed_10k[:8000].mean().to(dev), speed_10k[:8000].std().to(dev)
t_sp = (speed_10k.to(dev) - ms) / ss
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
    r_hat = (Matern.apply(gap2(z / sp_w, x_tr_sp), sp_nu) @ sp_alpha) * ss + ms - 0.1 * a_v.square().sum(1)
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
print(f"== life {life}: Matern 1-step (mu, dmu/da, dr/da) ready at {time.time()-begun:.1f}s", flush=True)

# --- 2. Oracle 1-step MuJoCo Jacobian (simulator measures ONLY!)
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

# Baseline pay-only scores on slope_bank
rp0, rp1 = score_ga(dr_hat_da)
rt0, rt1 = score_ga(dr_true_da)
print(f"   1-step pay ONLY on slope_bank: Matern {rp0:+.3f} / {rp1:+.3f} | True {rt0:+.3f} / {rt1:+.3f}", flush=True)

# --- 3. Exact off-policy coarse resolvent V_L(s) = Q_L(s, pi_10(s)) across the exact L curve from 48889/48890!
idx_all = torch.arange(N_ROWS, device=dev)
valid_idx = idx_all[(idx_all % 1000) != 999]
N_TR = len(valid_idx)
z_lived = torch.cat([s_10k_gpu[valid_idx], a_10k_gpu[valid_idx]], dim=1).double()
z_next_pi = torch.cat([sn_10k_gpu[valid_idx], an0_10k[valid_idx]], dim=1).double()
r_tr = r_10k_gpu[valid_idx]
mz, sz = z_lived.mean(0), z_lived.std(0).clamp(min=1e-6)
u_lived = (z_lived - mz) / sz
u_next = (z_next_pi - mz) / sz

# Also compute poly2_bres V(s')!
tri_i, tri_j = torch.triu_indices(23, 23, device=dev)
def poly2_feat(u):
    return torch.cat([torch.ones((len(u), 1), device=dev, dtype=dd), u, u[:, tri_i] * u[:, tri_j]], dim=1)
Dp = poly2_feat(u_lived) - G * poly2_feat(u_next)
lam_p2 = 0.1 if life == 0 else 1e-4  # exact saved CV lam from 48889/48890
th_p2 = torch.linalg.solve((Dp.T @ Dp) / N_TR + lam_p2 * torch.eye(Dp.shape[1], device=dev, dtype=dd), (Dp.T @ r_tr) / N_TR)

def grad_V_poly2(s_in):
    out = []
    for bs in s_in.split(2000):
        sv = bs.detach().requires_grad_(True)
        av = policy_forward_diff(w_full_const, sv)
        u = (torch.cat([sv, av], dim=1).double() - mz) / sz
        out.append(torch.autograd.grad((poly2_feat(u) @ th_p2).sum(), sv)[0].float().detach())
    return torch.cat(out, dim=0)

gV_m_p2 = G * torch.einsum("ni,nia->na", grad_V_poly2(mu_next), dmu_da)
gV_t_p2 = G * torch.einsum("ni,nia->na", grad_V_poly2(s_true_next_g), ds_true_da)
cos_p2 = float((gV_m_p2 * gV_t_p2).sum() / (gV_m_p2.norm() * gV_t_p2.norm() + 1e-18))
print(f"\n=== poly2_bres + 1-step Jacobian (lam={lam_p2:g}) ===", flush=True)
print(f"   cos(dV_matern/da, dV_true/da)={cos_p2:+.3f} | rms(dV_m/da)={float(gV_m_p2.square().mean().sqrt()):.3f}", flush=True)
print(f"   Matern full: {score_ga(dr_hat_da + gV_m_p2)[0]:+.3f} / {score_ga(dr_hat_da + gV_m_p2)[1]:+.3f} | Matern V-only: {score_ga(gV_m_p2)[0]:+.3f} / {score_ga(gV_m_p2)[1]:+.3f}", flush=True)
print(f"   True   full: {score_ga(dr_true_da + gV_t_p2)[0]:+.3f} / {score_ga(dr_true_da + gV_t_p2)[1]:+.3f} | True   V-only: {score_ga(gV_t_p2)[0]:+.3f} / {score_ga(gV_t_p2)[1]:+.3f}", flush=True)

with torch.no_grad():
    d2_zz = torch.cdist(u_lived, u_lived, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_zn = torch.cdist(u_lived, u_next, compute_mode="donot_use_mm_for_euclid_dist").square()
    d2_nn = torch.cdist(u_next, u_next, compute_mode="donot_use_mm_for_euclid_dist").square()

def grad_V_rbf(L, alpha_L, s_in):
    inv2L2 = 1.0 / (2.0 * L * L)
    out = []
    for bs in s_in.split(500):
        sv = bs.detach().requires_grad_(True)
        av = policy_forward_diff(w_full_const, sv)
        u = (torch.cat([sv, av], dim=1).double() - mz) / sz
        with torch.no_grad():
            k1 = torch.exp(-torch.cdist(u, u_lived, compute_mode="donot_use_mm_for_euclid_dist").square() * inv2L2)
            k2 = torch.exp(-torch.cdist(u, u_next, compute_mode="donot_use_mm_for_euclid_dist").square() * inv2L2)
            gu = -(1.0 / (L * L)) * (
                (k1 @ alpha_L)[:, None] * u - k1 @ (alpha_L[:, None] * u_lived)
                - G * ((k2 @ alpha_L)[:, None] * u - k2 @ (alpha_L[:, None] * u_next))
            )
            gz = (gu / sz).float()
        gs = torch.autograd.grad((torch.cat([sv, av], dim=1) * gz).sum(), sv)[0]
        out.append(gs.detach())
    return torch.cat(out, dim=0)

L_rule1 = saved_c["picks"]["e50"][1]
print(f"\n=== SEPARATED V_L(s') + 1-STEP JACOBIAN CURVE (exact lam_rel from 48889/48890; Rule 1 pick L={L_rule1:g}) ===", flush=True)
print("   L     1/L   lam    | cos(dV_m,dV_t) rms(dV_m) | Matern full (ep10/10_49) | Matern V-only | True full (oracle) | True V-only (oracle)", flush=True)

rows_out = []
for step_idx, entry in enumerate(saved_c["curve"]):
    L = entry["L"]
    lam_rel = entry["e50_pick"][3]
    inv2L2 = 1.0 / (2.0 * L * L)
    with torch.no_grad():
        K_bell = 1.0 + torch.exp(-d2_zz * inv2L2) - G * (torch.exp(-d2_zn * inv2L2) + torch.exp(-d2_zn.T * inv2L2)) + (G * G) * torch.exp(-d2_nn * inv2L2)
        diag_sc = float((K_bell.diagonal() - 1.0).mean().item())
        K_bell.diagonal().add_(lam_rel * diag_sc + 1e-10)
        C = torch.linalg.cholesky(K_bell)
        al = torch.cholesky_solve(r_tr[:, None], C)[:, 0]
        del K_bell, C

    dV_ds_m = grad_V_rbf(L, al, mu_next)
    dV_ds_t = grad_V_rbf(L, al, s_true_next_g)
    gV_m = G * torch.einsum("ni,nia->na", dV_ds_m, dmu_da)
    gV_t = G * torch.einsum("ni,nia->na", dV_ds_t, ds_true_da)
    cos_mt = float((gV_m * gV_t).sum() / (gV_m.norm() * gV_t.norm() + 1e-18))
    rms_m = float(gV_m.square().mean().sqrt().item())

    mf0, mf1 = score_ga(dr_hat_da + gV_m)
    mv0, mv1 = score_ga(gV_m)
    tf0, tf1 = score_ga(dr_true_da + gV_t)
    tv0, tv1 = score_ga(gV_t)
    star = " <-- RULE_1 PICK" if abs(L - L_rule1) < 1e-6 else ""
    print(f"   {L:5.1f} {1/L:5.3f} {lam_rel:6g} | {cos_mt:+14.3f} {rms_m:9.3f} | {mf0:+.3f} / {mf1:+.3f}            | {mv0:+.3f} / {mv1:+.3f} | {tf0:+.3f} / {tf1:+.3f}      | {tv0:+.3f} / {tv1:+.3f}{star}", flush=True)
    log.add_scalar("sep_curve/matern_full_ep10", mf0, step_idx)
    log.add_scalar("sep_curve/matern_V_ep10", mv0, step_idx)
    log.add_scalar("sep_curve/true_full_ep10", tf0, step_idx)
    log.add_scalar("sep_curve/true_V_ep10", tv0, step_idx)
    log.add_scalar("sep_curve/cos_dV_m_t", cos_mt, step_idx)
    rows_out.append(dict(L=L, lam_rel=lam_rel, cos_mt=cos_mt, rms_m=rms_m, mf=(mf0, mf1), mv=(mv0, mv1), tf=(tf0, tf1), tv=(tv0, tv1)))

torch.save(dict(life=life, L_rule1=L_rule1, rows=rows_out, pay_m=(rp0, rp1), pay_t=(rt0, rt1)), f"{NEON}coarse_V_belief_bank_life{life}.pt")
log.close()
print(f"\nDone coarse_V_belief_bank life {life} in {time.time()-begun:.1f}s!", flush=True)
