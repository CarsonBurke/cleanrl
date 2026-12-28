"""DIAGNOSTIC: Separating (1) value age, (2) place distribution shift, and (3) body-belief transfer on slope_bank_{0,1}.pt.

Answers two direct open questions from THEORY.md (line 2982-2983) and jobs 48920-48925:
  PART 1 (Pure diagnostic on bank['places'] = 256 ep10 + 256 ep10_49 places):
    Do the 10,000 OLD rows hold V^{rule_10} or the 1-step body (dr/da, ds'/da) when asked at rule_10's OWN places?
    Evaluates:
      - 10k Matern 1-step Jacobian accuracy (cos with oracle 1-step MuJoCo) at ep10 & ep10_49 places.
      - TD7 Q_grad, TD7 V + 1-step (Matern / MuJoCo), tele_factored g_hat, pure_state_V (Bellman K=20 & MC R_200)
        + 1-step (Matern / MuJoCo), scored at ep10 places, ep10_49 places, AND s_10k old rows side by side.
  PART 2 (Transfer test: "The body never ages" — 10k OLD-row Matern + fresh on-policy own V):
    Simulates 100 fresh episodes of rule_10 (measurement only, matching slope_fresh.py) and fits own V
    (Lead's 1,000 random tanh features, plus smooth state RBF) on m in {1, 2, 5, 10, 100} fresh episodes.
    Tests whether 10k OLD-row Matern 1-step body matches Oracle MuJoCo 1-step body when paired with own V(m),
    evaluated on:
      (a) the m fresh episodes' OWN places (realizable online if agent lives m episodes with current rule),
      (b) bank['places'] (ep10 upright & ep10_49 mixed — tests Life 0 fall-distribution mismatch hypothesis),
      (c) old rows 1000..9999 (tests Cause 1 vs Cause 2).
    Compares BOTH pointwise 1-step Jacobian AND STD=0.1 Gaussian-smoothed 1-step slope (matching slope_bank noise).

Usage: .venv/bin/python -u /var/tmp/oab/neon/own_places_diag.py LIFE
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
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from cleanrl.shared.td7_stack import layouts, views, zs_net, zsa_net, critic_net

FOLDER = "benchmarks/session_theory_v1/belief/update_price/"
LEAK = "/var/tmp/oab/leak/"
NEON = "/var/tmp/oab/neon/"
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
begun = time.time()

log = SummaryWriter(f"runs/HalfCheetah-v4__own_places_diag_life{life}__1__{int(begun)}")

bank = torch.load(f"{LEAK}slope_bank_{life}.pt", weights_only=False, map_location="cpu")
true_ep10 = bank["true"][:, :256].mean(1)
true_ep10_49 = bank["true"][:, 256:].mean(1)
places_bank = bank["places"].astype(np.float64)  # (512, 17): [:256]=ep10, [256:]=ep10_49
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

shapes = layouts(17, 6, 18, 256, 256)
nets = {q: views(kept11["nets"][q].to(dev), shapes[kind][0], members)
        for q, kind, members in (("fixed_encoder", "encoder", 2), ("critic", "critic", 4))}

def Q_td7_diff(s_g, a_g):
    x2, y2 = s_g[None].expand(2, -1, -1), a_g[None].expand(2, -1, -1)
    w = torch.zeros(*x2.shape[:2], 18, device=dev, dtype=torch.float32)
    w[..., 0] = 1.0
    e = nets["fixed_encoder"]
    z = zs_net(e, x2)
    return critic_net(nets["critic"], x2, y2, zsa_net(e, z, y2), z, w)[life, :, :, 0].mean(0)

s_10k_gpu = rows_10k[:, :17].float().to(dev)
sn_10k_gpu = rows_10k[:, 23:40].float().to(dev)
r_10k_gpu = rows_10k[:, 57].double().to(dev)
s_bank_gpu = torch.tensor(places_bank, device=dev, dtype=torch.float32)
w_full_const = torch.tensor(rule0_np, device=dev, dtype=torch.float32)
with torch.no_grad():
    a0_10k = policy_forward_diff(w_full_const, s_10k_gpu)
    a0_bank = policy_forward_diff(w_full_const, s_bank_gpu)

# Bank weight changes (exact match to slope_bank.py)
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
    """(M_BANK, N, 6) central action shifts at states s_g (exact slope_fresh convention)."""
    out = torch.empty((M_BANK, len(s_g), 6), device=dev, dtype=dd)
    with torch.no_grad():
        for m, dg in enumerate(D_bank_gpu):
            out[m] = ((policy_forward_diff(w_full_const + dg, s_g) - policy_forward_diff(w_full_const - dg, s_g)) * 0.5).double()
    return out

mv_bank = moved_for_states(s_bank_gpu)  # (100, 512, 6)
mv_ep10 = mv_bank[:, :256]
mv_ep10_49 = mv_bank[:, 256:]

def corr_from_c(mv, c_ng):
    """c_ng: (N, 6) double/float -> (r_ep10, r_ep10_49, scale_ep10)."""
    told = torch.einsum("mnj,nj->mn", mv, c_ng.double()).mean(1).cpu().numpy()
    r0 = float(np.corrcoef(told, true_ep10)[0, 1])
    r1 = float(np.corrcoef(told, true_ep10_49)[0, 1])
    sc0 = float((told @ true_ep10) / (true_ep10 @ true_ep10) * ((1 - G ** 200) / (1 - G)))
    return r0, r1, sc0

# --- 1. Fit 10k Matern 1-step body belief (ONLY from rows[0:10000] — ZERO fresh data!)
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

def matern_predict(s_g, a_g, chunk=2000):
    """Predict (r_hat, s_next_hat) for (N, 17), (N, 6) in double."""
    N = len(s_g)
    s_d, a_d = s_g.double(), a_g.double()
    r_out = torch.empty(N, device=dev, dtype=dd)
    sn_out = torch.empty((N, 17), device=dev, dtype=dd)
    with torch.no_grad():
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            z = (torch.cat([s_d[i0:i1], a_d[i0:i1]], dim=1) - mx) / sx
            r_out[i0:i1] = (Matern.apply(gap2(z / sp_w, x_tr_sp), sp_nu) @ sp_alpha) * ss_sp + ms_sp - 0.1 * a_d[i0:i1].square().sum(1)
            for j, (v_nu, w_l, X, alpha_j) in enumerate(mat_models):
                dy = Matern.apply(gap2(z / w_l, X), v_nu) @ alpha_j
                sn_out[i0:i1, j] = s_d[i0:i1, j] + my[j] + sy[j] * dy
    return r_out, sn_out

def matern_jac(s_g, a_g, chunk=512):
    """Exact 1-step Matern (r_hat, dr_da, mu_next, dmu_da) at (s_g, a_g)."""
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

# --- 2. MuJoCo 1-step helper (exact mj_rollout, matching slope_fresh.py)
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

print(f"== life {life}: 10k Matern ready at {time.time()-begun:.1f}s", flush=True)

# --- 3. Compare 10k Matern vs Oracle MuJoCo 1-step at bank['places'] (512 states!)
dr_m_b, mu_n_b, dmu_m_b = matern_jac(s_bank_gpu, a0_bank)
dr_t_b, sn_t_b, dmu_t_b = mj_jac(places_bank, a0_bank.cpu().numpy())

def cos_t(x, y):
    return float((x * y).sum() / (x.norm() * y.norm() + 1e-18))

for name, sl in (("ep10 (256)", slice(0, 256)), ("ep10_49 (256)", slice(256, 512))):
    s_err = float((mu_n_b[sl] - sn_t_b[sl]).square().mean().sqrt().item())
    s_std = float((sn_t_b[sl] - s_bank_gpu[sl].double()).square().mean().sqrt().item())
    print(f"   1-step Matern at {name}: cos(dr/da)={cos_t(dr_m_b[sl], dr_t_b[sl]):+.3f} | cos(ds'/da)={cos_t(dmu_m_b[sl], dmu_t_b[sl]):+.3f} | rms(ds'_err)/rms(ds')={s_err:.3f}/{s_std:.3f}", flush=True)

# Precompute 32 antithetic STD=0.1 perturbations at bank['places'] (exact slope_fresh smoothed 1-step operator!)
gen = torch.Generator(dev).manual_seed(314 + life)
half_b = torch.randn(16, 512, 6, device=dev, generator=gen)
z_b = torch.cat([half_b, -half_b], dim=0)  # (32, 512, 6)
a_pert_b = (a0_bank[None] + STD * z_b).clamp(-1.0, 1.0)
dep_b = (a_pert_b - a0_bank[None]).double() / (STD ** 2)  # (32, 512, 6)
s_rep_b = s_bank_gpu[None].expand(32, -1, -1).reshape(-1, 17)
a_rep_b = a_pert_b.reshape(-1, 6)
pay_m_b, land_m_b = matern_predict(s_rep_b, a_rep_b)
pay_m_b, land_m_b = pay_m_b.view(32, 512), land_m_b.view(32, 512, 17)
pay_t_np, land_t_np = mj_step1(np.tile(places_bank, (32, 1)), a_rep_b.cpu().numpy())
pay_t_b = torch.tensor(pay_t_np, device=dev, dtype=dd).view(32, 512)
land_t_b = torch.tensor(land_t_np, device=dev, dtype=dd).view(32, 512, 17)

def eval_V_at_bank(label, V_fn, dV_fn=None):
    """Evaluate a state value function V_fn(s_double) -> (N,) at bank['places'] under:
       - Matern STD=0.1 smoothed 1-step
       - Oracle MuJoCo STD=0.1 smoothed 1-step
       - (optional) analytic Matern / MuJoCo 1-step Jacobian if dV_fn is given
    """
    with torch.no_grad():
        Vm_l = V_fn(land_m_b.reshape(-1, 17)).view(32, 512)
        Vt_l = V_fn(land_t_b.reshape(-1, 17)).view(32, 512)
        qm = pay_m_b + G * Vm_l
        qt = pay_t_b + G * Vt_l
        cm = (dep_b * (qm - qm.mean(0, keepdim=True))[:, :, None]).mean(0)  # (512, 6)
        ct = (dep_b * (qt - qt.mean(0, keepdim=True))[:, :, None]).mean(0)
        cos_mt = cos_t(cm[:256], ct[:256])
        rm0, _, sm0 = corr_from_c(mv_ep10, cm[:256])
        _, rm1, _ = corr_from_c(mv_ep10_49, cm[256:])
        rt0, _, st0 = corr_from_c(mv_ep10, ct[:256])
        _, rt1, _ = corr_from_c(mv_ep10_49, ct[256:])
    extra = ""
    if dV_fn is not None:
        dVm = dV_fn(mu_n_b)
        dVt = dV_fn(sn_t_b)
        jm = dr_m_b + G * torch.einsum("ni,nia->na", dVm, dmu_m_b)
        jt = dr_t_b + G * torch.einsum("ni,nia->na", dVt, dmu_t_b)
        jrm0, _, _ = corr_from_c(mv_ep10, jm[:256])
        _, jrm1, _ = corr_from_c(mv_ep10_49, jm[256:])
        jrt0, _, _ = corr_from_c(mv_ep10, jt[:256])
        _, jrt1, _ = corr_from_c(mv_ep10_49, jt[256:])
        extra = f" | Jac Mat {jrm0:+.3f}/{jrm1:+.3f} True {jrt0:+.3f}/{jrt1:+.3f}"
    print(f"   {label:30s} | Sm0.1 Mat {rm0:+.3f}/{rm1:+.3f} (sc {sm0:+.2f}) True {rt0:+.3f}/{rt1:+.3f} (sc {st0:+.2f}) cos={cos_mt:+.3f}{extra}", flush=True)
    return (rm0, rm1, rt0, rt1)

# --- PART 1: OLD-ROW VALUES EVALUATED AT bank['places'] (answering THEORY.md line 2983!)
print(f"\n=== PART 1: OLD-ROW (10k) VALUES EVALUATED AT RULE_10'S OWN PLACES (ep10 / ep10_49) ===", flush=True)
# Pay alone
eval_V_at_bank("Pay alone (V=0)", lambda x: torch.zeros(len(x), device=dev, dtype=dd),
               lambda x: torch.zeros((len(x), 17), device=dev, dtype=dd))

# TD7 direct Q grad at bank['places']
a_b_req = a0_bank.clone().requires_grad_(True)
q_td7_g = torch.autograd.grad(Q_td7_diff(s_bank_gpu, a_b_req).sum(), a_b_req)[0].detach()
r0_q, _, sc_q = corr_from_c(mv_ep10, q_td7_g[:256])
_, r1_q, _ = corr_from_c(mv_ep10_49, q_td7_g[256:])
print(f"   {'TD7 direct dQ/da at bank':30s} | ep10={r0_q:+.3f} / ep10_49={r1_q:+.3f} (sc {sc_q:+.2f})", flush=True)

# TD7 V(s) + 1-step
def V_td7(x_d):
    xf = x_d.float()
    return torch.cat([Q_td7_diff(b, policy_forward_diff(w_full_const, b)).detach() for b in xf.split(8000)]).double()
eval_V_at_bank("TD7 V(s) (10k old)", V_td7)

# Pure state-space V_L(s) from 10k old rows: Bellman K=20 (ep1_9, last_3k) and MC R_200 (ep1_9)
ms = s_10k_gpu.double().mean(0)
ss = s_10k_gpu.double().std(0).clamp(min=1e-6)
us_all = (s_10k_gpu.double() - ms) / ss
us_nxt = (sn_10k_gpu.double() - ms) / ss

def fit_pure_bellman(ep_list, L, lam_rel):
    ep_len, K_TEL = 999, 20
    M_ep = ep_len - K_TEL + 1
    n_ep = len(ep_list)
    S_ep = torch.zeros((M_ep, ep_len), device=dev, dtype=dd)
    disc_K = torch.tensor(G ** np.arange(K_TEL), device=dev, dtype=dd)
    for t in range(M_ep): S_ep[t, t:t + K_TEL] = disc_K
    idxs = torch.cat([torch.arange(e * 1000, e * 1000 + ep_len, device=dev) for e in ep_list])
    u_s, u_n, r_w = us_all[idxs], us_nxt[idxs], r_10k_gpu[idxs]
    y_w = (S_ep @ r_w.view(n_ep, ep_len).T).T.reshape(n_ep * M_ep)
    inv2L2 = 1.0 / (2.0 * L * L)
    with torch.no_grad():
        d2_ss = torch.cdist(u_s, u_s, compute_mode="donot_use_mm_for_euclid_dist").square()
        d2_sn = torch.cdist(u_s, u_n, compute_mode="donot_use_mm_for_euclid_dist").square()
        d2_nn = torch.cdist(u_n, u_n, compute_mode="donot_use_mm_for_euclid_dist").square()
        K_bell = 0.01 + torch.exp(-d2_ss * inv2L2) - G * (torch.exp(-d2_sn * inv2L2) + torch.exp(-d2_sn.T * inv2L2)) + (G * G) * torch.exp(-d2_nn * inv2L2)
        tmp = torch.einsum("mt,etfu->emfu", S_ep, K_bell.view(n_ep, ep_len, n_ep, ep_len))
        K_tele = torch.einsum("emfu,nu->emfn", tmp, S_ep).reshape(n_ep * M_ep, n_ep * M_ep)
        del tmp, K_bell, d2_ss, d2_sn, d2_nn
        c_base = 0.01 * (((1.0 - G ** K_TEL) / (1.0 - G)) ** 2)
        diag_sc = max(float((K_tele.diagonal() - c_base).mean().item()), 1e-6)
        K_tele.diagonal().add_(lam_rel * diag_sc + 1e-10)
        C = torch.linalg.cholesky(K_tele)
        beta = torch.cholesky_solve(y_w[:, None], C)[:, 0]; del K_tele, C
        alpha = torch.einsum("mt,em->et", S_ep, beta.view(n_ep, M_ep)).reshape(n_ep * ep_len)
    def V_fn(x_d):
        ux = (x_d - ms) / ss
        out = torch.empty(len(ux), device=dev, dtype=dd)
        for i0 in range(0, len(ux), 2048):
            i1 = min(len(ux), i0 + 2048)
            K_xs = torch.exp(-torch.cdist(ux[i0:i1], u_s, compute_mode="donot_use_mm_for_euclid_dist").square() * inv2L2)
            K_xn = torch.exp(-torch.cdist(ux[i0:i1], u_n, compute_mode="donot_use_mm_for_euclid_dist").square() * inv2L2)
            out[i0:i1] = K_xs @ alpha - G * (K_xn @ alpha)
        return out
    def dV_fn(x_d):
        ux = (x_d - ms) / ss
        K_xs = torch.exp(-torch.cdist(ux, u_s, compute_mode="donot_use_mm_for_euclid_dist").square() * inv2L2)
        K_xn = torch.exp(-torch.cdist(ux, u_n, compute_mode="donot_use_mm_for_euclid_dist").square() * inv2L2)
        fac = -1.0 / (L * L)
        return fac * ((K_xs @ alpha)[:, None] * ux - K_xs @ (alpha[:, None] * u_s) - G * ((K_xn @ alpha)[:, None] * ux - K_xn @ (alpha[:, None] * u_n))) / ss
    return V_fn, dV_fn

for L_t in (16.0, 4.0):
    Vf, dVf = fit_pure_bellman(list(range(1, 10)), L_t, 0.1 if life == 0 else 1.0)
    eval_V_at_bank(f"Old Bell ep1_9 L={L_t:g}", Vf, dVf)
for L_t in (16.0, 4.0):
    Vf, dVf = fit_pure_bellman([7, 8, 9], L_t, 0.1 if life == 0 else 1.0)
    eval_V_at_bank(f"Old Bell last3k L={L_t:g}", Vf, dVf)

# Direct smooth MC R_200 from old ep1_9
disc_200 = torch.tensor(G ** np.arange(200), device=dev, dtype=dd)
R200_val = (r_10k_gpu.view(10, 1000).unfold(1, 200, 1) * disc_200).sum(-1)
idxs_mc = torch.cat([torch.arange(e * 1000, e * 1000 + 801, device=dev) for e in range(1, 10)])
u_mc = us_all[idxs_mc]
y_mc = R200_val[1:10].reshape(-1); ym_mc = y_mc.mean()
for L_t, lam_t in ((8.0, 10.0), (2.0, 10.0)):
    inv2L2 = 1.0 / (2.0 * L_t * L_t)
    with torch.no_grad():
        K_ss = torch.exp(-torch.cdist(u_mc, u_mc, compute_mode="donot_use_mm_for_euclid_dist").square() * inv2L2)
        K_ss.diagonal().add_(lam_t)
        al_mc = torch.cholesky_solve((y_mc - ym_mc)[:, None], torch.linalg.cholesky(K_ss))[:, 0]; del K_ss
    def make_mc_fns(al_c, inv_c, L_c):
        def V_fn(x_d):
            ux = (x_d - ms) / ss
            out = torch.empty(len(ux), device=dev, dtype=dd)
            for i0 in range(0, len(ux), 2048):
                i1 = min(len(ux), i0 + 2048)
                out[i0:i1] = torch.exp(-torch.cdist(ux[i0:i1], u_mc, compute_mode="donot_use_mm_for_euclid_dist").square() * inv_c) @ al_c + ym_mc
            return out
        def dV_fn(x_d):
            ux = (x_d - ms) / ss
            K_xs = torch.exp(-torch.cdist(ux, u_mc, compute_mode="donot_use_mm_for_euclid_dist").square() * inv_c)
            return (-1.0 / (L_c * L_c)) * ((K_xs @ al_c)[:, None] * ux - K_xs @ (al_c[:, None] * u_mc)) / ss
        return V_fn, dV_fn
    Vf, dVf = make_mc_fns(al_mc, inv2L2, L_t)
    eval_V_at_bank(f"Old MC ep1_9 L={L_t:g}", Vf, dVf)

# --- PART 2: FRESH rule_10 EPISODES (own V from m=1,2,5,10,100) + 10k OLD-ROW MATERN!
print(f"\n=== PART 2: BODY NEVER AGES — 10k OLD-ROW MATERN + FRESH own V (m=1..100 eps of rule_10) ===", flush=True)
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

ep_rets = P_fr.sum(0).cpu().numpy()
print(f"   100 fresh rule_10 eps: mean={ep_rets.mean():.0f}+-{ep_rets.std()/10:.0f}, median={np.median(ep_rets):.0f}, share>1000={(ep_rets>1000).mean():.2f}, share<0={(ep_rets<0).mean():.2f} ({time.time()-begun:.1f}s)", flush=True)

USE = T - 200
g200 = torch.zeros(USE, E, device=dev, dtype=dd)
for j in reversed(range(200)): g200 = P_fr[j:j + USE] + G * g200

# Exact same random tanh feature basis as slope_fresh.py!
fmean, fstd = S_fr[:T].reshape(-1, 17).mean(0), S_fr[:T].reshape(-1, 17).std(0)
gen_f = torch.Generator(dev).manual_seed(5)
Wf = torch.randn(17, 1000, device=dev, generator=gen_f) * 0.5
bf = torch.randn(1000, device=dev, generator=gen_f) * 2.0
def feat(x):
    return torch.cat([(((x.float() - fmean) / fstd) @ Wf + bf).tanh(), torch.ones(*x.shape[:-1], 1, device=dev)], -1).double()

def fit_own_V(m_eps, lam_scale=3e-3):
    F = feat(S_fr[:USE, :m_eps]).view(-1, 1001)
    y = g200[:, :m_eps].reshape(-1)
    ym = y.mean()
    w = torch.linalg.solve(F.T @ F + lam_scale * len(F) * torch.eye(1001, device=dev, dtype=dd), F.T @ (y - ym))
    return lambda x_d: feat(x_d) @ w + ym

# Evaluate own V(m) at bank['places'] first!
print("   -- (2a) own V(m) evaluated at bank['places'] (ep10 / ep10_49) --", flush=True)
for m_eps in (1, 2, 5, 10, 100):
    V_m = fit_own_V(m_eps)
    rm0, rm1, rt0, rt1 = eval_V_at_bank(f"own V ({m_eps:3d} fresh eps)", V_m)
    log.add_scalar("bank_ep10/matern_ownV", rm0, m_eps)
    log.add_scalar("bank_ep10/true_ownV", rt0, m_eps)
    log.add_scalar("bank_ep10_49/matern_ownV", rm1, m_eps)
    log.add_scalar("bank_ep10_49/true_ownV", rt1, m_eps)

# Evaluate own V(m) at the m fresh episodes' OWN places (REALIZABLE ONLINE — zero future states!)
print("   -- (2b) REALIZABLE ONLINE: 10k OLD-row Matern + own V(m) evaluated at those SAME m fresh eps' places --", flush=True)
for m_eps in (1, 2, 5, 10):
    V_m = fit_own_V(m_eps)
    # Sample up to 2000 places from the first m_eps episodes
    s_m = S_fr[:USE, :m_eps].reshape(-1, 17)
    a_m = MEAN_fr[:USE, :m_eps].reshape(-1, 6)
    dep_own = DEP_fr[:USE, :m_eps].reshape(-1, 6).double() / (STD ** 2)
    adv1 = (P_fr[:USE, :m_eps] + G * V_m(S_fr[1:USE + 1, :m_eps].reshape(-1, 17)).view(USE, m_eps) - V_m(s_m).view(USE, m_eps)).reshape(-1)
    adv1 = adv1 - adv1.mean()
    # Subsample at most 2000 places evenly for 1-step Matern/MuJoCo evaluation
    idx_sub = torch.linspace(0, len(s_m) - 1, min(2000, len(s_m)), device=dev).long()
    s_sub, a_sub = s_m[idx_sub], a_m[idx_sub]
    mv_sub = moved_for_states(s_sub)
    # Pure on-policy k=1 (no body model) on ALL m_eps * 800 rows (chunked, zero subsampling!)
    told_p = torch.zeros(M_BANK, device=dev, dtype=dd)
    c_p_all = dep_own * adv1[:, None]
    with torch.no_grad():
        for i0 in range(0, len(s_m), 2000):
            i1 = min(len(s_m), i0 + 2000)
            mv_ch = moved_for_states(s_m[i0:i1])
            told_p += torch.einsum("mnj,nj->m", mv_ch, c_p_all[i0:i1])
    told_p = (told_p / len(s_m)).cpu().numpy()
    rp0 = float(np.corrcoef(told_p, true_ep10)[0, 1])
    rp1 = float(np.corrcoef(told_p, true_ep10_49)[0, 1])

    # 32 antithetic STD=0.1 draws at s_sub
    half_s = torch.randn(16, len(s_sub), 6, device=dev, generator=gen)
    z_s = torch.cat([half_s, -half_s], dim=0)
    ap_s = (a_sub[None] + STD * z_s).clamp(-1.0, 1.0)
    dep_s = (ap_s - a_sub[None]).double() / (STD ** 2)
    sr_s = s_sub[None].expand(32, -1, -1).reshape(-1, 17)
    ar_s = ap_s.reshape(-1, 6)
    pm_s, lm_s = matern_predict(sr_s, ar_s)
    pm_s, lm_s = pm_s.view(32, len(s_sub)), lm_s.view(32, len(s_sub), 17)
    pt_np, lt_np = mj_step1(np.tile(s_sub.cpu().numpy(), (32, 1)), ar_s.cpu().numpy())
    pt_s = torch.tensor(pt_np, device=dev, dtype=dd).view(32, len(s_sub))
    lt_s = torch.tensor(lt_np, device=dev, dtype=dd).view(32, len(s_sub), 17)
    with torch.no_grad():
        qm_s = pm_s + G * V_m(lm_s.reshape(-1, 17)).view(32, len(s_sub))
        qt_s = pt_s + G * V_m(lt_s.reshape(-1, 17)).view(32, len(s_sub))
        cm_s = (dep_s * (qm_s - qm_s.mean(0, keepdim=True))[:, :, None]).mean(0)
        ct_s = (dep_s * (qt_s - qt_s.mean(0, keepdim=True))[:, :, None]).mean(0)
        rm0, rm1, sm0 = corr_from_c(mv_sub, cm_s)
        rt0, rt1, st0 = corr_from_c(mv_sub, ct_s)
    print(f"   m={m_eps:2d} eps ({len(s_sub):4d} pl) | No-body k=1 {rp0:+.3f}/{rp1:+.3f} | 10k-Matern+ownV {rm0:+.3f}/{rm1:+.3f} (sc {sm0:+.2f}) | True+ownV {rt0:+.3f}/{rt1:+.3f} (sc {st0:+.2f})", flush=True)
    log.add_scalar("online_ep10/nobody_k1", rp0, m_eps)
    log.add_scalar("online_ep10/matern10k_ownV", rm0, m_eps)
    log.add_scalar("online_ep10/true_ownV", rt0, m_eps)

# --- (2c) Check Life 0 Fall-Subspace Hypothesis: own V(100) evaluated ONLY on upright (>1000) vs fallen (<0) fresh episodes!
if (ep_rets > 1000).sum() >= 5 and (ep_rets < 0).sum() >= 5:
    V_100 = fit_own_V(100)
    up_idx = np.where(ep_rets > 1000)[0][:20]
    dn_idx = np.where(ep_rets < 0)[0][:20]
    for gname, eidx in (("upright fresh eps (>1000)", up_idx), ("fallen fresh eps (<0)", dn_idx)):
        s_g = S_fr[:USE:4, eidx].reshape(-1, 17)
        a_g = MEAN_fr[:USE:4, eidx].reshape(-1, 6)
        idx_sub = torch.linspace(0, len(s_g) - 1, min(2000, len(s_g)), device=dev).long()
        s_sub, a_sub = s_g[idx_sub], a_g[idx_sub]
        mv_sub = moved_for_states(s_sub)
        half_s = torch.randn(16, len(s_sub), 6, device=dev, generator=gen)
        ap_s = (a_sub[None] + STD * torch.cat([half_s, -half_s], dim=0)).clamp(-1.0, 1.0)
        dep_s = (ap_s - a_sub[None]).double() / (STD ** 2)
        pt_np, lt_np = mj_step1(np.tile(s_sub.cpu().numpy(), (32, 1)), ap_s.reshape(-1, 6).cpu().numpy())
        pt_s = torch.tensor(pt_np, device=dev, dtype=dd).view(32, len(s_sub))
        lt_s = torch.tensor(lt_np, device=dev, dtype=dd).view(32, len(s_sub), 17)
        with torch.no_grad():
            qt_s = pt_s + G * V_100(lt_s.reshape(-1, 17)).view(32, len(s_sub))
            ct_s = (dep_s * (qt_s - qt_s.mean(0, keepdim=True))[:, :, None]).mean(0)
            rt0, rt1, st0 = corr_from_c(mv_sub, ct_s)
        print(f"   SPLIT {gname:26s}: True+ownV(100) {rt0:+.3f}/{rt1:+.3f} (sc {st0:+.2f})", flush=True)

log.close()
print(f"\nDone own_places_diag life {life} in {time.time()-begun:.1f}s!", flush=True)
