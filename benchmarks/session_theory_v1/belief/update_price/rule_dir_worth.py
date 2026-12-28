"""Direction 3 pre-registered measurement (incorporating Lead's 4 statistical amendments before running):
From the SAME 10,000 lived rows where acts_worth.py failed, is the value difference of a RULE DIRECTION
(specifically its ODD / slope part [D(+v) - D(-v)]/2) better determined than a single act?

Amendments incorporated BEFORE running:
1. Truth noise check FIRST, before evaluating any route: 256 held-out places x 4 draws (split 2+2 halves h1, h2;
   common random numbers across all rules). Prints half-half correlation and signal share = E[h1*h2] / E[(h1^2+h2^2)/2]
   for both full D and odd part D_odd. Aborts before evaluating any route if signal share < 0.80 on feedback42 eps=0.05.
   Unbiased noise-corrected error^2/true^2 = sum (d - h1)(d - h2) / sum (h1 * h2) used identically for EVERY route
   including constant.
2. ODD part [D(+v) - D(-v)]/2 reported by itself as the PRIMARY metric (pure slope, mean zero by symmetry,
   cannot cheat by predicting all moves hurt). Full D and EVEN part [D(+v) + D(-v)]/2 also reported.
3. Single pre-registered primary route bet: Route C (direct row regression on varied 10k rows, h=200, NO critic).
   Routes A (TD7 critic), B (1-step Matern + TD7 V), Route C (h=1, 20), and kept (zero-noise) are description only.
   Verdict line on primary (Route C varied h=200, feedback42, eps=0.05, ODD part, BOTH lives 0 and 1):
     - PASS: unbiased error^2/true^2 < 0.70 AND > 2 SE below 1.0, corr > 0.50 AND > 2 SE above 0,
             AND positive net gain from choosing sign(D_hat_odd) vs 0 (and positive top-1 choice gain).
     - FAIL: unbiased error^2/true^2 >= 0.85 OR net sign-choice gain <= 0 in either life.
     - UNDECIDED: 0.70 <= error^2/true^2 < 0.85 (or within 2 SE of boundary).
4. Evaluation places (256 states) come from episodes 10-49 (lived by later rules), noted explicitly;
   first 5 unseen episodes (10-14) also checked in diagnostic.

Usage: .venv/bin/python -u /var/tmp/oab/neon/rule_dir_worth.py LIFE
"""
import sys, os, math, time, copy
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
from cleanrl.shared.hc_lives import Life, _library
from cleanrl.shared.td7_stack import layouts, views, zs_net, zsa_net, critic_net

FOLDER = "benchmarks/session_theory_v1/belief/update_price/"
LEAK = "/var/tmp/oab/leak/"
life = int(sys.argv[1])
dev = "cuda"
dd = torch.double
N_ROWS = 10000
G = 0.99
H = 200
N_STATES = 256
DRAWS = 4
N_PAIRS = 30
M_DIRS = 2 * N_PAIRS
THREADS = 8
STD = 0.1
begun = time.time()

log = SummaryWriter(f"runs/HalfCheetah-v4__rule_dir_worth_life{life}__1__{int(begun)}")

# --- Load exact saved data from the same 10,000-row lives as acts_worth.py
kept = torch.load(LEAK + "varied_rules_11000.pt", weights_only=False, map_location="cpu")
o_loc = torch.load(LEAK + f"local_varied_{life}_10000.pt", weights_only=False, map_location="cpu")
v_data = torch.load(LEAK + "varied_lives_50000.pt", weights_only=False, mmap=True, map_location="cpu")
rows = v_data["rows"][life].double()                    # (50000, 59)
means_lived = v_data["means"][life, :N_ROWS].double()   # (10000, 6)
rows_10k = rows[:N_ROWS]                                # strictly the 10,000 lived rows
rule0_np = kept["rules"][10][life].copy()               # (350220,) float32

# Two unseen place sets (256 places each, 4 draws = 2+2 halves):
# (1) ep10: rows 10000..10999 (episode 10, lived by rule_0 itself, 100% unseen by 0..9999 learner!)
# (2) ep10_49: episodes 10..49 (lived by later rules, exact same pool as acts_worth.py)
rng_states = np.random.default_rng(1234 + life)
ep10_at = 10000 + np.sort(rng_states.choice(1000, size=N_STATES, replace=False))
at_pool = o_loc["at"].numpy()
ep10_49_at = at_pool[np.sort(rng_states.choice(len(at_pool), size=N_STATES, replace=False))]
PLACE_SETS = {
    "ep10": (rows[ep10_at, :17].numpy().astype(np.float64), ep10_at // 1000),
    "ep10_49": (rows[ep10_49_at, :17].numpy().astype(np.float64), ep10_49_at // 1000),
}
print(f"== life {life}: two unseen place sets ({N_STATES} places x {DRAWS} draws each, H={H}, G={G}): ep10 (rule_0's own unseen next episode) and ep10_49 (eps 10..49, lived by later rules)", flush=True)

# --- Unpack policy forward pass cleanly on GPU (matches keep_lives_varied.py / hc_lives.c bit-for-bit)
pay_want = np.eye(18, dtype=np.float32)[0]
logit_std = math.atanh((math.log(STD) + 5.0) / 2.5 - 1.0)

def make_spread_policy(p_np):
    p = p_np.copy()
    head = p[-257 * 12:].reshape(257, 12)
    head[:256, 6:] = 0.0
    head[256, 6:] = logit_std
    return p

rule0_spread_np = make_spread_policy(rule0_np)

def unpack_policy_gpu(p_np):
    w = torch.tensor(p_np, device=dev, dtype=torch.float32)
    at = 0
    layers = []
    for inp, out in ((17, 256), (256, 256), (256, 256), (17 + 18, 256), (256 + 256 + 18, 256), (256, 256), (256, 12)):
        W = w[at:at + inp * out].view(inp, out)
        b = w[at + inp * out:at + (inp + 1) * out]
        at += (inp + 1) * out
        layers.append((W, b))
    assert at == len(w), (at, len(w))
    return layers

layers0 = unpack_policy_gpu(rule0_np)
want_vec_gpu = torch.tensor(pay_want, device=dev, dtype=torch.float32)

@torch.no_grad()
def policy_hidden_and_pre(s_gpu, layers=layers0):
    norm = lambda z: z / z.abs().mean(-1, keepdim=True).clamp(min=1e-8)
    elu, relu = torch.nn.functional.elu, torch.relu
    want = want_vec_gpu.expand(len(s_gpu), 18)
    z = s_gpu
    for idx in (0, 1):
        W, b = layers[idx]
        z = elu(z @ W + b)
    W, b = layers[2]
    z = norm(z @ W + b)
    W, b = layers[3]
    y = norm(torch.cat([s_gpu, want], 1) @ W + b)
    W, b = layers[4]
    y = relu(torch.cat([y, z, want], 1) @ W + b)
    W, b = layers[5]
    y = relu(y @ W + b)
    W, b = layers[6]
    pre = (y @ W + b)[:, :6]
    return y, pre

# --- Build 42D smooth PCA basis strictly from the 10,000 lived states (zero simulator, zero fixed features)
s_10k = rows_10k[:, :17]
s_mean = s_10k.mean(0)
s_std = s_10k.std(0).clamp(min=1e-6)
s_10k_norm = (s_10k - s_mean) / s_std
_, _, Vt = torch.linalg.svd(s_10k_norm, full_matrices=False)
pca_V = Vt[:6].T.contiguous()  # (17, 6)
pca_proj = s_10k_norm @ pca_V
pca_std = pca_proj.std(0).clamp(min=1e-6)

s_mean_g = s_mean.float().to(dev)
s_std_g = s_std.float().to(dev)
pca_V_g = pca_V.float().to(dev)
pca_std_g = pca_std.float().to(dev)

def feedback_features_gpu(s_gpu):
    sn = (s_gpu - s_mean_g) / s_std_g
    p6 = (sn @ pca_V_g) / pca_std_g
    return torch.cat([torch.ones(len(s_gpu), 1, device=dev, dtype=s_gpu.dtype), p6], dim=1)

s_10k_gpu = s_10k.float().to(dev)
y_10k_gpu, pre0_10k_gpu = policy_hidden_and_pre(s_10k_gpu)
a0_10k_gpu = pre0_10k_gpu.tanh()
f_10k_gpu = feedback_features_gpu(s_10k_gpu)
y1_10k_gpu = torch.cat([y_10k_gpu, torch.ones(N_ROWS, 1, device=dev, dtype=torch.float32)], dim=1)

# --- Construct 60 directions (30 +- pairs) for BOTH families, scaled to exact rms act shift = eps on lived states
# Note: calibrate each PAIR (+v, -v) with the SAME positive scalar alpha so (+v, -v) are exact opposites in logit space!
rng_dirs = np.random.default_rng(2026 + life)
B_half = torch.tensor(rng_dirs.standard_normal((N_PAIRS, 7, 6)), device=dev, dtype=torch.float32)
DW_half = torch.tensor(rng_dirs.standard_normal((N_PAIRS, 257, 6)), device=dev, dtype=torch.float32)

@torch.no_grad()
def calibrate_pair_scale(delta_pre_half, eps):
    """Single positive alpha per +- pair so average rms(tanh(pre0 +- alpha*dp) - tanh(pre0)) == eps."""
    alphas = torch.ones(len(delta_pre_half), device=dev, dtype=torch.float32)
    for k in range(len(delta_pre_half)):
        dp = delta_pre_half[k]
        lo, hi = 0.0, 1.0
        def rms_pair(sc):
            r_p = ((pre0_10k_gpu + sc * dp).tanh() - a0_10k_gpu).square().mean()
            r_m = ((pre0_10k_gpu - sc * dp).tanh() - a0_10k_gpu).square().mean()
            return (0.5 * (r_p + r_m)).sqrt().item()
        while rms_pair(hi) < eps and hi < 1e4:
            hi *= 2.0
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            if rms_pair(mid) < eps:
                lo = mid
            else:
                hi = mid
        alphas[k] = 0.5 * (lo + hi)
    return alphas

dpre_fb_half = torch.einsum("ni,kij->knj", f_10k_gpu, B_half)
dpre_hw_half = torch.einsum("ni,kij->knj", y1_10k_gpu, DW_half)

EPS_LIST = (0.05, 0.20)
B_scaled, DW_scaled = {}, {}
for eps in EPS_LIST:
    af = calibrate_pair_scale(dpre_fb_half, eps)
    ah = calibrate_pair_scale(dpre_hw_half, eps)
    Bp = B_half * af[:, None, None]
    DWp = DW_half * ah[:, None, None]
    B_scaled[eps] = torch.cat([Bp, -Bp], dim=0)
    DW_scaled[eps] = torch.cat([DWp, -DWp], dim=0)

# --- Simulator runners (strictly for measuring ground truth!)
body = gym.make("HalfCheetah-v4").unwrapped
body.reset(seed=0)
model = body.model
dt = body.dt
frame_skip = body.frame_skip
energy = copy.deepcopy(model)
energy.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY

POOL_C = N_STATES * DRAWS
data_c = [mujoco.MjData(model) for _ in range(POOL_C)]
scratch_c = [mujoco.MjData(energy) for _ in range(POOL_C)]

def eval_policy_c(policy_spread_np, places_arr, noise_all):
    m = POOL_C
    pays = np.zeros((m, H), dtype=np.float64)
    ends = np.zeros((2, m, 17), dtype=np.float64)
    pl_wide = np.repeat(places_arr, DRAWS, axis=0)
    for i in range(m):
        mujoco.mj_resetData(model, data_c[i])
        data_c[i].qpos[1:] = pl_wide[i, :8]
        data_c[i].qvel[:] = pl_wide[i, 8:]
    lives = (Life * m)()
    for i, l in enumerate(lives):
        l.model = model._address
        l.data = data_c[i]._address
        l.energy_model = energy._address
        l.scratch = scratch_c[i]._address
        l.wants = pay_want.ctypes.data
        l.first = ends[0, i].ctypes.data
        l.final = ends[1, i].ctypes.data
        l.steps = H
        l.frame_skip = frame_skip
        l.obs, l.positions, l.act, l.want, l.zs, l.hidden = 17, 0, 6, 18, 256, 256
        l.policy = policy_spread_np.ctypes.data
        l.noise = noise_all[i].ctypes.data
        l.rewards = pays[i].ctypes.data
    _library().cleanrl_live(lives, m, THREADS)
    return pays.reshape(N_STATES, DRAWS, H)

data_py = [mujoco.MjData(model) for _ in range(THREADS)]
pool_py = ThreadPoolExecutor(THREADS)

def make_init_mj(places_arr):
    init_b = np.zeros((N_STATES, model.nq + model.nv), dtype=np.float64)
    init_b[:, 1:model.nq] = places_arr[:, :8]
    init_b[:, model.nq:] = places_arr[:, 8:]
    return np.repeat(init_b, DRAWS, axis=0)  # (1024, 18)

def mj_step_batch(states_mj, actions_f64):
    n = len(states_mj)
    cuts = np.linspace(0, n, THREADS + 1).astype(int)
    u = np.repeat(actions_f64[:, None, :], frame_skip, axis=1)
    def run_chunk(i):
        a, b = cuts[i], cuts[i + 1]
        out, _ = mj_rollout.rollout(model, data_py[i], states_mj[a:b], u[a:b])
        return out[:, -1, :].copy()
    nxt = np.concatenate(list(pool_py.map(run_chunk, [i for i in range(THREADS) if cuts[i + 1] > cuts[i]])), axis=0)
    rew = (nxt[:, 0] - states_mj[:, 0]) / dt - 0.1 * np.square(actions_f64).sum(axis=1)
    return nxt, rew

@torch.no_grad()
def eval_feedback_batch(B_batch_gpu, init_mj_wide, noise_all_gpu):
    K_b = len(B_batch_gpu)
    B_tot = K_b * POOL_C
    states = np.tile(init_mj_wide, (K_b, 1))
    pays = np.zeros((B_tot, H), dtype=np.float64)
    for t in range(H):
        obs_np = np.concatenate([states[:, 1:model.nq], states[:, model.nq:]], axis=1)
        obs_g = torch.tensor(obs_np, device=dev, dtype=torch.float32)
        _, pre = policy_hidden_and_pre(obs_g)
        feat = feedback_features_gpu(obs_g).view(K_b, POOL_C, 7)
        delta = torch.einsum("kni,kij->knj", feat, B_batch_gpu).reshape(B_tot, 6)
        mean_a = (pre + delta).tanh()
        eps_t = noise_all_gpu[:, t, :].repeat(K_b, 1)
        act = (mean_a + STD * eps_t).clamp(-1.0, 1.0).cpu().numpy().astype(np.float64)
        states, rew = mj_step_batch(states, act)
        pays[:, t] = rew
    return pays.reshape(K_b, N_STATES, DRAWS, H)

rng_noise = np.random.default_rng(777 + life)
noise_all = rng_noise.standard_normal((POOL_C, H, 6), dtype=np.float32)
noise_all_gpu = torch.tensor(noise_all, device=dev, dtype=torch.float32)
disc = G ** np.arange(H)

# --- STEP 1: Evaluate ground truth on BOTH place sets and CHECK SIGNAL-TO-NOISE FIRST!
def truth_noise_report(ret_diffs, title):
    h1 = ret_diffs[:, :, ::2].mean(axis=(1, 2))   # (60,)
    h2 = ret_diffs[:, :, 1::2].mean(axis=(1, 2))  # (60,)
    h1_odd = 0.5 * (h1[:N_PAIRS] - h1[N_PAIRS:])
    h2_odd = 0.5 * (h2[:N_PAIRS] - h2[N_PAIRS:])
    h1_even = 0.5 * (h1[:N_PAIRS] + h1[N_PAIRS:])
    h2_even = 0.5 * (h2[:N_PAIRS] + h2[N_PAIRS:])

    def stats(a, b, demean=False):
        if demean:
            a, b = a - a.mean(), b - b.mean()
        cov = float((a * b).mean())
        tot = float(0.5 * ((a * a).mean() + (b * b).mean()))
        sig_share = cov / max(tot, 1e-18)
        ca, cb = a - a.mean(), b - b.mean()
        corr = float((ca * cb).sum() / max(np.sqrt((ca * ca).sum() * (cb * cb).sum()), 1e-18))
        rms = float(np.sqrt(max(cov, 0.0)))
        return rms, sig_share, corr

    f_rms, f_sig, f_cor = stats(h1, h2, demean=False)
    fm_rms, fm_sig, fm_cor = stats(h1, h2, demean=True)
    o_rms, o_sig, o_cor = stats(h1_odd, h2_odd, demean=False)
    e_rms, e_sig, e_cor = stats(h1_even, h2_even, demean=False)
    print(f"   TRUTH QUALITY [{title}]:", flush=True)
    print(f"      FULL (raw):    rms={f_rms:6.2f} | signal_share={f_sig:.3f} | half-half corr={f_cor:.3f} | mean={0.5*(h1+h2).mean():+.2f}", flush=True)
    print(f"      FULL (demean): rms={fm_rms:6.2f} | signal_share={fm_sig:.3f} | half-half corr={fm_cor:.3f}", flush=True)
    print(f"      ODD  (slope):  rms={o_rms:6.2f} | signal_share={o_sig:.3f} | half-half corr={o_cor:.3f}", flush=True)
    print(f"      EVEN (curve):  rms={e_rms:6.2f} | signal_share={e_sig:.3f} | half-half corr={e_cor:.3f} | mean={0.5*(h1_even+h2_even).mean():+.2f}", flush=True)
    return dict(full_sig=f_sig, demean_sig=fm_sig, odd_sig=o_sig, odd_corr=o_cor, even_sig=e_sig)

truth = {}
for ps_name, (places_arr, _) in PLACE_SETS.items():
    init_mj_w = make_init_mj(places_arr)
    base_pay_c = eval_policy_c(rule0_spread_np, places_arr, noise_all)
    base_pay_py = eval_feedback_batch(torch.zeros((1, 7, 6), device=dev), init_mj_w, noise_all_gpu)[0]
    diff_0 = float(np.abs(base_pay_c[:, :, 0] - base_pay_py[:, :, 0]).max())
    med_5 = float(np.median(np.abs(base_pay_c[:, :, :5] - base_pay_py[:, :, :5])))
    base_ret_c = (base_pay_c * disc).sum(-1)
    base_ret_py = (base_pay_py * disc).sum(-1)
    print(f"   [{ps_name}] base sim verify: step0 max|C-py|={diff_0:.2e}, steps0..4 med|C-py|={med_5:.2e}, mean 200-step ret C={base_ret_c.mean():.2f} py={base_ret_py.mean():.2f}; {time.time()-begun:.1f}s", flush=True)
    assert diff_0 < 5e-3 and med_5 < 5e-4, f"Simulator mismatch: diff_0={diff_0}, med_5={med_5}"

    # Primary first: feedback42 eps=0.05 (paired against base_ret_py so CRN is bit-exact!)
    out_fb05 = []
    for i in range(0, M_DIRS, 6):
        p_b = eval_feedback_batch(B_scaled[0.05][i:i + 6], init_mj_w, noise_all_gpu)
        out_fb05.append((p_b * disc).sum(-1) - base_ret_py[None])
    truth[(ps_name, "feedback42", 0.05)] = np.concatenate(out_fb05, axis=0)
    q_prim = truth_noise_report(truth[(ps_name, "feedback42", 0.05)], f"life {life} | {ps_name} | feedback42 | eps=0.05")
    log.add_scalar(f"truth_quality/{ps_name}_fb05_odd_sig", q_prim["odd_sig"], life)
    log.add_scalar(f"truth_quality/{ps_name}_fb05_odd_corr", q_prim["odd_corr"], life)

    if q_prim["odd_sig"] < 0.80 or q_prim["demean_sig"] < 0.80:
        print(f"ABORT BEFORE READING ANY ROUTE [{ps_name}]: primary truth signal share too low (odd={q_prim['odd_sig']:.3f}, demean={q_prim['demean_sig']:.3f} < 0.80). Buy more places!", flush=True)
        log.close()
        sys.exit(2)

    out_fb20 = []
    for i in range(0, M_DIRS, 6):
        p_b = eval_feedback_batch(B_scaled[0.20][i:i + 6], init_mj_w, noise_all_gpu)
        out_fb20.append((p_b * disc).sum(-1) - base_ret_py[None])
    truth[(ps_name, "feedback42", 0.20)] = np.concatenate(out_fb20, axis=0)
    truth_noise_report(truth[(ps_name, "feedback42", 0.20)], f"life {life} | {ps_name} | feedback42 | eps=0.20")

    for eps in EPS_LIST:
        DW_all = DW_scaled[eps].cpu().numpy()
        out_hw = []
        for k in range(M_DIRS):
            p_k = rule0_spread_np.copy()
            head = p_k[-257 * 12:].reshape(257, 12)
            head[:, :6] += DW_all[k]
            p_k_pay = eval_policy_c(p_k, places_arr, noise_all)
            out_hw.append((p_k_pay * disc).sum(-1) - base_ret_c)
        truth[(ps_name, "head257x6", eps)] = np.stack(out_hw, axis=0)
        truth_noise_report(truth[(ps_name, "head257x6", eps)], f"life {life} | {ps_name} | head257x6 | eps={eps}")
    print(f"   [{ps_name}] all ground truth done at {time.time()-begun:.1f}s", flush=True)

# --- STEP 2: Learner estimates strictly from the 10,000 lived rows (NO simulator!)
shapes = layouts(17, 6, 18, 256, 256)
nets = {q: views(kept["nets"][q].to(dev), shapes[kind][0], members)
        for q, kind, members in (("fixed_encoder", "encoder", 2), ("critic", "critic", 4))}

@torch.no_grad()
def Q_td7(s_g, a_g):
    out = []
    for x, y in zip(s_g.split(8000), a_g.split(8000)):
        x2, y2 = x[None].expand(2, -1, -1), y[None].expand(2, -1, -1)
        w = torch.zeros(*x2.shape[:2], 18, device=dev)
        w[..., 0] = 1.0
        e = nets["fixed_encoder"]
        z = zs_net(e, x2)
        out.append(critic_net(nets["critic"], x2, y2, zsa_net(e, z, y2), z, w)[life, :, :, 0].mean(0))
    return torch.cat(out).double()

@torch.no_grad()
def V_td7(s_g):
    _, pre = policy_hidden_and_pre(s_g)
    return Q_td7(s_g, pre.tanh())

q0_10k = Q_td7(s_10k_gpu, a0_10k_gpu)

# Exact 1-step Matern move + speed beliefs on rows[:10000]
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

move_laws = []
with torch.no_grad():
    for j in range(17):
        law = o_loc["laws"][j]
        w_l = law["lengths"].to(dev, dd)
        v_nu = float(law["index"])
        X = x_train / w_l
        K = Matern.apply(gap2(X, X), v_nu)
        K.diagonal().add_(1e-10)
        C = torch.linalg.cholesky(K)
        del K
        alpha_j = torch.cholesky_solve(y_train[:, j:j + 1], C)[:, 0]
        del C
        move_laws.append((w_l, v_nu, alpha_j))

speed_10k = rows_10k[:, 57] + 0.1 * rows_10k[:, 17:23].square().sum(1)
ms, ss = speed_10k[:8000].mean().to(dev), speed_10k[:8000].std().to(dev)
t_sp = (speed_10k.to(dev) - ms) / ss
best_sp = None
for v_nu in (1.5, 2.5):
    w_sp = climb(lambda w: x_train / w[:23].exp(), o_loc["laws"][8]["lengths"].to(dev, dd).log(), t_sp, N_ROWS // 2, N_ROWS, v_nu, 150, False)[0]
    with torch.no_grad():
        X = x_train / w_sp.exp()
        K = Matern.apply(gap2(X, X), v_nu)
        K.diagonal().add_(1e-10)
        C = torch.linalg.cholesky(K)
        del K
        out = torch.linalg.solve_triangular(C, t_sp[:, None], upper=False)
        e_sp, s_sp = out[N_ROWS // 2:, 0], C.diagonal()[N_ROWS // 2:].square()
        loss_sp = 0.5 * (e_sp.square().mean().log() + s_sp.log().mean()).item()
        if best_sp is None or loss_sp < best_sp[0]:
            best_sp = (loss_sp, v_nu, w_sp.exp(), torch.linalg.solve_triangular(C.T, out, upper=True)[:, 0])
        del C
_, sp_nu, sp_w, sp_alpha = best_sp

@torch.no_grad()
def predict_1step_value(s_sub_gpu, a_sub_gpu):
    z = (torch.cat([s_sub_gpu.double(), a_sub_gpu.double()], dim=1) - mx) / sx
    sp_preds = [Matern.apply(gap2(bz / sp_w, x_train / sp_w), sp_nu) @ sp_alpha for bz in z.split(1000)]
    r_hat = torch.cat(sp_preds) * ss + ms - 0.1 * a_sub_gpu.double().square().sum(1)
    dy = torch.empty((len(z), 17), device=dev, dtype=dd)
    for j, (w_l, v_nu, alpha_j) in enumerate(move_laws):
        Xj = x_train / w_l
        dy[:, j] = torch.cat([Matern.apply(gap2(bz / w_l, Xj), v_nu) @ alpha_j for bz in z.split(1000)])
    s_next_hat = (s_sub_gpu.double() + my + sy * dy).float()
    return r_hat + G * V_td7(s_next_hat)

sub_idx = torch.arange(1000, N_ROWS, 18, device=dev)  # 500 states from rows 1k..10k
s_sub_gpu = s_10k_gpu[sub_idx]
a0_sub_gpu = a0_10k_gpu[sub_idx]
b0_sub = predict_1step_value(s_sub_gpu, a0_sub_gpu)

# --- Route C (PRIMARY BET: direct row regression on 10k lived rows, NO critic!)
def compute_direct_row_regression(rows_src, means_src, label):
    r_np = rows_src.numpy()
    s_all, a_all, rew_all = r_np[:, :17], r_np[:, 17:23], r_np[:, 57]
    R_dict = {}
    for h_win in (1, 20, 200):
        R = np.zeros(N_ROWS, dtype=np.float64)
        for ep_i in range(10):
            sl = rew_all[ep_i * 1000:(ep_i + 1) * 1000]
            for t in range(1000):
                end = min(1000, t + h_win)
                seg = sl[t:end]
                R[ep_i * 1000 + t] = np.sum(seg * (G ** np.arange(len(seg))))
        R_dict[h_win] = R

    sn = (s_all - s_mean.numpy()) / s_std.numpy()
    p6 = (sn @ pca_V.numpy()) / pca_std.numpy()
    f7 = np.concatenate([np.ones((N_ROWS, 1)), p6], axis=1)
    sl_use = slice(1000, N_ROWS)
    X_s = np.concatenate([
        np.ones((9000, 1)), sn[sl_use], sn[sl_use] ** 2,
        np.array([p6[sl_use, i] * p6[sl_use, j] for i in range(6) for j in range(i, 6)]).T
    ], axis=1)
    if means_src is not None:
        da = a_all[sl_use] - means_src[sl_use].numpy()
    else:
        with torch.no_grad():
            _, pre_k = policy_hidden_and_pre(torch.tensor(s_all[sl_use], device=dev, dtype=torch.float32))
            da = a_all[sl_use] - pre_k.tanh().cpu().numpy()
    X_a = (f7[sl_use, :, None] * da[:, None, :]).reshape(9000, 42)
    sv = np.linalg.svd(X_a / np.sqrt(len(X_a)), compute_uv=False)
    print(f"   Route C ({label}): 42D regressor sv min={sv[-1]:.4f} med={np.median(sv):.4f} max={sv[0]:.4f} cond={sv[0]/max(sv[-1],1e-12):.1f}", flush=True)

    grads = {}
    ep_ids_all = np.repeat(np.arange(1, 10), 1000)
    t_in_ep = np.tile(np.arange(1000), 9)
    for h_win, R in R_dict.items():
        # Use only complete-horizon rows (t_in_ep <= 1000 - h_win) so every row has identical horizon h_win!
        ok = t_in_ep <= (1000 - h_win)
        y = R[sl_use][ok]
        Xs_ok = X_s[ok]
        Xa_ok = X_a[ok]
        ep_ids = ep_ids_all[ok]
        best_r_s = None
        for lam_s in (1.0, 10.0, 100.0, 1000.0):
            errs = []
            for e_val in range(1, 10):
                tr, va = ep_ids != e_val, ep_ids == e_val
                w_s = np.linalg.solve(Xs_ok[tr].T @ Xs_ok[tr] + lam_s * np.eye(Xs_ok.shape[1]), Xs_ok[tr].T @ y[tr])
                errs.append(np.mean((y[va] - Xs_ok[va] @ w_s) ** 2))
            sc = float(np.mean(errs))
            if best_r_s is None or sc < best_r_s[0]:
                best_r_s = (sc, lam_s)
        lam_s = best_r_s[1]
        w_s = np.linalg.solve(Xs_ok.T @ Xs_ok + lam_s * np.eye(Xs_ok.shape[1]), Xs_ok.T @ y)
        y_res = y - Xs_ok @ w_s
        W_as = np.linalg.solve(Xs_ok.T @ Xs_ok + lam_s * np.eye(Xs_ok.shape[1]), Xs_ok.T @ Xa_ok)
        Xa_res = Xa_ok - Xs_ok @ W_as
        # Also check residualized regressor singular values (effective overlap after controlling for state!)
        if h_win == 200:
            sv_r = np.linalg.svd(Xa_res / np.sqrt(len(Xa_res)), compute_uv=False)
            print(f"   Route C ({label}) state-residualized sv (n={len(Xa_res)}): min={sv_r[-1]:.4f} med={np.median(sv_r):.4f} max={sv_r[0]:.4f} (kept frac={float((sv_r**2).sum()/(sv**2).sum()):.3f})", flush=True)
        best_r_a = None
        for lam_a in (1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4):
            errs = []
            for e_val in range(1, 10):
                tr, va = ep_ids != e_val, ep_ids == e_val
                w_a = np.linalg.solve(Xa_res[tr].T @ Xa_res[tr] + lam_a * np.eye(42), Xa_res[tr].T @ y_res[tr])
                errs.append(np.mean((y_res[va] - Xa_res[va] @ w_a) ** 2))
            sc = float(np.mean(errs))
            if best_r_a is None or sc < best_r_a[0]:
                best_r_a = (sc, lam_a)
        lam_a = best_r_a[1]
        w_a = np.linalg.solve(Xa_res.T @ Xa_res + lam_a * np.eye(42), Xa_res.T @ y_res)
        grads[h_win] = w_a.reshape(7, 6)
    return grads

grads_C_varied = compute_direct_row_regression(rows_10k, means_lived, "varied-10k")
kept300_rows = torch.load(LEAK + "kept_300000.pt", weights_only=False, mmap=True, map_location="cpu")["rows"][life, :N_ROWS].double()
grads_C_kept = compute_direct_row_regression(kept300_rows, None, "kept-nonoise-10k")

# --- Evaluation helpers: ODD part (PRIMARY), FULL mean-removed, and EVEN part
def eval_odd_and_full(d_est, ret_diffs, label, is_primary=False, tag_prefix=""):
    h1 = ret_diffs[:, :, ::2].mean(axis=(1, 2))   # (60,)
    h2 = ret_diffs[:, :, 1::2].mean(axis=(1, 2))  # (60,)
    both = 0.5 * (h1 + h2)

    # ODD part: 30 independent pairs!
    d_odd = 0.5 * (d_est[:N_PAIRS] - d_est[N_PAIRS:])
    h1_odd = 0.5 * (h1[:N_PAIRS] - h1[N_PAIRS:])
    h2_odd = 0.5 * (h2[:N_PAIRS] - h2[N_PAIRS:])
    both_odd = 0.5 * (h1_odd + h2_odd)

    def jk_ratio_30(num, den):
        tot_n, tot_d = num.sum(), den.sum()
        val = tot_n / tot_d if abs(tot_d) > 1e-12 else np.nan
        jks = np.array([(tot_n - num[i]) / (tot_d - den[i]) for i in range(N_PAIRS)])
        se = np.sqrt((N_PAIRS - 1) / N_PAIRS * np.sum((jks - jks.mean()) ** 2))
        return float(val), float(se)

    def jk_corr_30(x, y):
        def _c(a, b):
            # Odd part is symmetric around 0 -> uncentered cosine = centered corr in expectation; compute centered corr
            a, b = a - a.mean(), b - b.mean()
            den = np.sqrt((a * a).sum() * (b * b).sum())
            return float((a * b).sum() / den) if den > 1e-12 else 0.0
        val = _c(x, y)
        jks = np.array([_c(np.delete(x, i), np.delete(y, i)) for i in range(N_PAIRS)])
        se = float(np.sqrt((N_PAIRS - 1) / N_PAIRS * np.sum((jks - jks.mean()) ** 2)))
        return val, se

    # ODD unbiased noise-corrected error^2 / true^2
    err_o = (d_odd - h1_odd) * (d_odd - h2_odd)
    true2_o = h1_odd * h2_odd
    odd_r = jk_ratio_30(err_o, true2_o)

    # Rescaled ODD (fit single scalar scale c on odd part, unbiased)
    c_o = float((d_odd * both_odd).sum() / max((d_odd * d_odd).sum(), 1e-18))
    fit_o = jk_ratio_30((c_o * d_odd - h1_odd) * (c_o * d_odd - h2_odd), true2_o)

    corr_o = jk_corr_30(d_odd, both_odd)
    sign_o = float(((d_odd >= 0) == (both_odd >= 0)).mean())
    # Choosing +v if d_odd > 0 else -v (pure sign choice on odd part!):
    # Expected gain over random sign (0) is mean(sign(d_odd) * both_odd)!
    sgn_choice = np.where(d_odd > 0, 1.0, np.where(d_odd < 0, -1.0, 0.0))
    gain_odd = float((sgn_choice * both_odd).mean())
    true_odd_gain = float((0.5 * (np.sign(h1_odd) * h2_odd + np.sign(h2_odd) * h1_odd)).mean())

    # FULL mean-removed error^2 / true^2 (grouped by 30 pairs)
    dm = d_est - d_est.mean()
    h1m, h2m = h1 - h1.mean(), h2 - h2.mean()
    err_mr_p = ((dm - h1m) * (dm - h2m))[:N_PAIRS] + ((dm - h1m) * (dm - h2m))[N_PAIRS:]
    t2_mr_p = (h1m * h2m)[:N_PAIRS] + (h1m * h2m)[N_PAIRS:]
    mr_r = jk_ratio_30(err_mr_p, t2_mr_p)
    gain_pos_full = float(((d_est > 0) * both).mean())
    top1_full = float(both[int(np.argmax(d_est))])
    # Top-1 on ODD (choose best direction among all 60 using odd slope):
    top_pair = int(np.argmax(np.abs(d_odd)))
    top1_odd_sign = top_pair if d_odd[top_pair] >= 0 else top_pair + N_PAIRS
    top1_odd_gain = float(both[top1_odd_sign])

    # Pre-registered verdict on ODD part:
    passed = (odd_r[0] < 0.70) and (odd_r[0] + 2 * odd_r[1] < 1.0) and (corr_o[0] > 0.50) and (corr_o[0] - 2 * corr_o[1] > 0.0) and (gain_odd > 0.0) and (top1_odd_gain > 0.0)
    failed = (odd_r[0] >= 0.85) or (gain_odd <= 0.0)
    verdict = "PASS" if passed else ("FAIL" if failed else "UNDECIDED")
    star = " [PRIMARY BET]" if is_primary else ""

    print(f"    {label:<34} ODD err^2/t^2 {odd_r[0]:5.2f}+-{odd_r[1]:.2f} (fit {fit_o[0]:4.2f} x{c_o:+.2f}) | r_odd {corr_o[0]:+.2f}+-{corr_o[1]:.2f} | sgn {sign_o:.2f} | odd_gain {gain_odd:+5.2f}/{true_odd_gain:+5.2f} | top1 {top1_odd_gain:+6.2f} | FULL mr {mr_r[0]:5.2f}+-{mr_r[1]:.2f} g(>0) {gain_pos_full:+5.2f} -> {verdict}{star}", flush=True)
    if tag_prefix:
        log.add_scalar(f"{tag_prefix}/odd_err_over_true", odd_r[0], life)
        log.add_scalar(f"{tag_prefix}/odd_corr", corr_o[0], life)
        log.add_scalar(f"{tag_prefix}/odd_gain", gain_odd, life)
        log.add_scalar(f"{tag_prefix}/full_mr_err", mr_r[0], life)
    return dict(odd_err=odd_r, odd_fit=fit_o, odd_scale=c_o, odd_corr=corr_o, sign_odd=sign_o, gain_odd=gain_odd, top1_odd=top1_odd_gain, full_mr=mr_r, gain_pos_full=gain_pos_full, top1_full=top1_full, verdict=verdict)

results_save = dict(life=life, truth=truth, metrics={})

# Precompute learner estimates ONCE per (family, eps) (they depend ONLY on the 10k lived rows!)
learner_ests = {}
pdl_scale = (1.0 - G ** H) / (1.0 - G)
for family in ("feedback42", "head257x6"):
    for eps in EPS_LIST:
        if family == "feedback42":
            dpre_all = torch.einsum("ni,kij->knj", f_10k_gpu, B_scaled[eps])
        else:
            dpre_all = torch.einsum("ni,kij->knj", y1_10k_gpu, DW_scaled[eps])

        est_A_9k, est_A_1k, est_B = [np.zeros(M_DIRS) for _ in range(3)]
        est_C_var = {h_w: np.zeros(M_DIRS) for h_w in (1, 20, 200)}
        est_C_kept = {h_w: np.zeros(M_DIRS) for h_w in (20, 200)}

        with torch.no_grad():
            f_sub_np = f_10k_gpu[1000:].cpu().numpy()
            for k in range(M_DIRS):
                ak_10k = (pre0_10k_gpu + dpre_all[k]).tanh()
                dq = (Q_td7(s_10k_gpu, ak_10k) - q0_10k) * pdl_scale
                est_A_9k[k] = dq[1000:].mean().item()
                est_A_1k[k] = dq[9000:].mean().item()

                est_B[k] = ((predict_1step_value(s_sub_gpu, ak_10k[sub_idx]) - b0_sub) * pdl_scale).mean().item()

                da_k = (ak_10k[1000:] - a0_10k_gpu[1000:]).cpu().numpy()
                cov_fa = (f_sub_np.T @ da_k) / len(da_k)
                for h_w in (1, 20, 200):
                    est_C_var[h_w][k] = float(np.sum(grads_C_varied[h_w] * cov_fa)) * pdl_scale
                for h_w in (20, 200):
                    est_C_kept[h_w][k] = float(np.sum(grads_C_kept[h_w] * cov_fa)) * pdl_scale
        learner_ests[(family, eps)] = (est_A_9k, est_A_1k, est_B, est_C_var, est_C_kept)

for ps_name in ("ep10", "ep10_49"):
    for family in ("feedback42", "head257x6"):
        for eps in EPS_LIST:
            ret_diffs = truth[(ps_name, family, eps)]
            est_A_9k, est_A_1k, est_B, est_C_var, est_C_kept = learner_ests[(family, eps)]
            print(f"\n=== life {life} | {ps_name} | {family} | eps={eps} ===", flush=True)

            h1_f = ret_diffs[:, :, ::2].mean(axis=(1, 2))
            h2_f = ret_diffs[:, :, 1::2].mean(axis=(1, 2))
            both_f = 0.5 * (h1_f + h2_f)
            est_const = np.zeros(M_DIRS)
            for i in range(N_PAIRS):
                keep = [j for j in range(M_DIRS) if j != i and j != i + N_PAIRS]
                est_const[i] = est_const[i + N_PAIRS] = both_f[keep].mean()

            pfx = f"{ps_name}_{family}_eps{int(eps*100)}"
            is_prim_cond = (family == "feedback42" and eps == 0.05)
            m_dict = {}
            m_dict["C_var_h200"] = eval_odd_and_full(est_C_var[200], ret_diffs, "C  direct rows (varied, h=200)", is_primary=is_prim_cond, tag_prefix=f"{pfx}_Cvar200")
            m_dict["C_var_h20"] = eval_odd_and_full(est_C_var[20], ret_diffs, "C  direct rows (varied, h=20)", tag_prefix=f"{pfx}_Cvar20")
            m_dict["C_var_h1"] = eval_odd_and_full(est_C_var[1], ret_diffs, "C  direct rows (varied, h=1)", tag_prefix=f"{pfx}_Cvar1")
            m_dict["A_TD7_9k"] = eval_odd_and_full(est_A_9k, ret_diffs, "A  TD7 critic (rows 1k..10k)", tag_prefix=f"{pfx}_A9k")
            m_dict["A_TD7_1k"] = eval_odd_and_full(est_A_1k, ret_diffs, "A  TD7 critic (last 1k)", tag_prefix=f"{pfx}_A1k")
            m_dict["B_Matern_V"] = eval_odd_and_full(est_B, ret_diffs, "B  Matern 1-step + TD7 V", tag_prefix=f"{pfx}_B")
            m_dict["C_kept_h200"] = eval_odd_and_full(est_C_kept[200], ret_diffs, "C  direct rows (KEPT no-noise 200)", tag_prefix=f"{pfx}_Ckept200")
            m_dict["C_kept_h20"] = eval_odd_and_full(est_C_kept[20], ret_diffs, "C  direct rows (KEPT no-noise 20)", tag_prefix=f"{pfx}_Ckept20")
            m_dict["zero_const"] = eval_odd_and_full(est_const, ret_diffs, "constant (LOO mean; odd=0)", tag_prefix="")
            results_save["metrics"][(ps_name, family, eps)] = m_dict

torch.save(results_save, f"/var/tmp/oab/neon/rule_dir_worth_life{life}.pt")
log.close()
print(f"\nDone life {life} in {time.time() - begun:.1f}s!", flush=True)
