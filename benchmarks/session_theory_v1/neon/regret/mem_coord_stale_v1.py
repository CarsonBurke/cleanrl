"""Accounting on /var/tmp/oab/lead/stuck_n10000_path_l{1,2,3}.bin:
How much of HERE - PATH does a linear change of memory coordinates m -> T m explain?
Uses Lead's exact HERE, PATH, F_b (100-row blocks), and 6 steepest escape directions V[:, :6]
from stuck_point_v1.py / stuck_width_v1.py.
Measures:
  1. Built-in finite-difference unit test verifying exact congruence S(T)^{-T} F S(T)^{-1} in the linear-erf limit.
  2. Best single global T in GL(4) minimizing raw Frobenius and HERE-whitened Frobenius error.
  3. Trajectory-fitted per-block T_b^mem (m_HERE ~ T_b m_way[b]) + actual memory-trajectory linear R^2.
  4. Oracle per-block T_b^opt in GL(4) (100 blocks) minimizing raw Frobenius and HERE-whitened Frobenius error.
  5. Diagnostic block split (map 240x240 vs readout 65x65) and softmax-weight W_t swap check.
Usage: mem_coord_stale_v1.py LIFE N"""
import sys, os, math, time
import numpy as np
import torch

life, n = int(sys.argv[1]), int(sys.argv[2])
dev, W, D, H, RI = 'cuda', 9, 4, 50, 100
hs = math.sqrt(math.pi) / 2.0
torch.set_default_dtype(torch.float64)
t0 = time.time()

# Load stream and Lead's saved mean, covariance, and path
with open('/var/tmp/oab/neon/stream_hybrid_s4.bin', 'rb') as f:
    L_, T_len = np.fromfile(f, 'i4', 2)
    a = torch.tensor(np.fromfile(f, 'u1', L_ * T_len).reshape(L_, T_len)[life].astype('i8'), device=dev)
    w = torch.tensor(np.fromfile(f, 'u1', L_ * T_len).reshape(L_, T_len)[life].astype('i8'), device=dev)
    r = torch.tensor(np.fromfile(f, 'u1', L_ * T_len).reshape(L_, T_len)[life].astype('i8'), device=dev)
    tl = torch.tensor(np.fromfile(f, 'f8', L_ * T_len).reshape(L_, T_len)[life], device=dev)

sy = torch.where(a == 1, w, torch.full_like(w, W))
last = torch.cat([torch.full((1,), W + 3, device=dev), W + 1 + r[:-1]])

g = np.fromfile(f'/var/tmp/oab/lead/stuck_n{n}_l{life}.bin')
N, B = int(g[0]), float(g[2])
x = torch.tensor(g[4 + D:4 + N], device=dev)
P = N - D
Pc = torch.tensor(g[4 + N:4 + N + N * N].reshape(N, N)[D:, D:], device=dev)
n1, n2 = D * D + D, D + 1
prior = torch.tensor(np.r_[np.tile(np.r_[np.full(D * D, 1.0 / 0.09), np.ones(D)], 12), np.ones(13 * n2)], device=dev)
Pr = torch.diag(prior)

M_ = 8
z = np.fromfile(f'/var/tmp/oab/lead/stuck_n{n}_path_l{life}.bin')
nb = (len(z) - M_) // (M_ * N)
lw = z[-M_:]
way = torch.tensor(z[:-M_].reshape(nb, M_, N)[:, int(lw.argmax()), D:], device=dev)

def logp(th, lo, hi, full=False, B_override=None, ret_m=False):
    B_use = B if B_override is None else B_override
    K = th.shape[0]
    o = th[:, :12 * n1].view(K, 12, n1)
    A = torch.cat([o[..., :D * D], torch.zeros(K, 1, D * D, device=dev)], 1).view(K, 13, D, D)
    c = torch.cat([o[..., D * D:], torch.zeros(K, 1, D, device=dev)], 1)
    R = th[:, 12 * n1:].view(K, 13, n2)
    st = torch.arange(lo, hi, H, device=dev)
    m = torch.zeros(K, len(st), D, device=dev)
    ls, lr, ms_w, ms_r = [], [], [], []
    for t in range(-RI, H):
        i = st + t
        live = (i >= 0)[None, :, None]
        i = i.clamp(0, T_len - 1)
        for z_idx, s in ((0, last[i]), (1, sy[i])):
            u = (A[:, s] @ m[..., None])[..., 0] + c[:, s]
            m = torch.where(live, B_use * torch.erf(hs / B_use * u), m)
            if t >= 0:
                if ret_m:
                    (ms_r if z_idx else ms_w).append(m)
                if z_idx:
                    lr.append((m @ R[..., :D].transpose(1, 2) + R[:, None, :, D])[..., W:])
                else:
                    ls.append(m @ R[:, :W, :D].transpose(1, 2) + R[:, None, :W, D])
    q = lambda v: torch.stack(v, 2).flatten(1, 2)[:, :hi - lo]
    ls, lr = q(ls), q(lr)
    A_ = a[lo:hi]
    lr = torch.where(A_[None, :, None] == 1, lr[..., 2:], lr[..., :2])
    if ret_m:
        return q(ms_w), q(ms_r)
    lp = (A_[None] * ls.log_softmax(-1).gather(-1, w[lo:hi][None, :, None].expand(K, -1, 1))[..., 0]
          + lr.log_softmax(-1).gather(-1, r[lo:hi][None, :, None].expand(K, -1, 1))[..., 0])
    return (lp, ls, lr) if full else lp

def gn(J, l, wt):
    p = l[0].softmax(-1).float()
    c = (J - (J * p).sum(-1, keepdim=True)) * p.sqrt() * wt[None, :, None].float().sqrt()
    c = c.flatten(1)
    return (c @ c.T).double()

# Exact parameter-space transform induced by linear memory coordinate change m' = T m:
#   A_o' = T A_o T^{-1},  c_o' = T c_o,  R_k' = R_k T^{-1},  b_k' = b_k
# On Jacobian / Fisher side: J' = J S(T)^{-1}, so F' = S(T)^{-T} F S(T)^{-1} = Q(T) F Q(T)^T
# where Q(T) = S(T)^{-T} acts on:
#   vec(A_o) by (T^{-T} kron T),  c_o by T^{-T},  R_k by T,  b_k by 1.
def build_Q(Tmat):
    # Tmat: (..., D, D) -> Q: (..., P, P)
    TiT = torch.linalg.inv(Tmat).transpose(-1, -2)  # T^{-T}
    # Kronecker product (T^{-T} kron T): (..., D*D, D*D) where row (i,j) col (k,l) is TiT[i,k]*T[j,l]
    kron = (TiT[..., :, None, :, None] * Tmat[..., None, :, None, :]).reshape(*Tmat.shape[:-2], D * D, D * D)
    Q = torch.zeros(*Tmat.shape[:-2], P, P, device=Tmat.device, dtype=Tmat.dtype)
    for o in range(12):
        off = o * n1
        Q[..., off:off + D * D, off:off + D * D] = kron
        Q[..., off + D * D:off + n1, off + D * D:off + n1] = TiT
    for k in range(13):
        off = 12 * n1 + k * n2
        Q[..., off:off + D, off:off + D] = Tmat
        Q[..., off + D, off + D] = 1.0
    return Q

def transform_theta(th, Tmat):
    # Exact forward parameter map S(T) * th: A' = T A T^{-1}, c' = T c, R' = R T^{-1}, b' = b
    Tinv = torch.linalg.inv(Tmat)
    o = th[:12 * n1].view(12, n1)
    A = o[:, :D * D].view(12, D, D)
    c = o[:, D * D:]
    R = th[12 * n1:].view(13, n2)
    A_new = Tmat @ A @ Tinv
    c_new = (Tmat @ c.unsqueeze(-1)).squeeze(-1)
    R_new = R[:, :D] @ Tinv
    b_new = R[:, D:D + 1]
    return torch.cat([torch.cat([A_new.reshape(12, D * D), c_new], 1).reshape(-1),
                      torch.cat([R_new, b_new], 1).reshape(-1)])

# UT1: Verify exact congruence F(S(T) theta) == Q(T) F(theta) Q(T)^T in linear-erf limit (B = 1e6)
I = torch.eye(P, device=dev)
h = 1e-4
def block_info(th, lo, hi, B_override=None, l_override=None):
    A1, A2 = [], []
    with torch.no_grad():
        for i in range(0, P, 61):
            d = I[i:i + 61] * h
            _, p1, p2 = logp(th + d, lo, hi, True, B_override=B_override)
            _, m1, m2 = logp(th - d, lo, hi, True, B_override=B_override)
            A1.append(((p1 - m1) / (2 * h)).float())
            A2.append(((p2 - m2) / (2 * h)).float())
        if l_override is None:
            _, l1, l2 = logp(th[None], lo, hi, True, B_override=B_override)
        else:
            l1, l2 = l_override
        return gn(torch.cat(A1), l1, a[lo:hi].double()) + gn(torch.cat(A2), l2, torch.ones(hi - lo, device=dev, dtype=torch.float64))

torch.manual_seed(7)
T_ut = torch.eye(D, device=dev) + 0.35 * torch.randn(D, D, device=dev)
th_ut = x * 0.2
F_ut1 = block_info(th_ut, 0, 100, B_override=1e6)
F_ut2 = block_info(transform_theta(th_ut, T_ut), 0, 100, B_override=1e6)
Q_ut = build_Q(T_ut)
F_ut2_pred = Q_ut @ F_ut1 @ Q_ut.T
ut_rel = (F_ut2 - F_ut2_pred).norm() / F_ut2.norm()
assert ut_rel < 1e-5, f'UT1 failed: rel={ut_rel.item()}'
print(f'UT1 exact congruence check (linear-erf limit): rel_err = {ut_rel.item():.2e} OK', flush=True)

# Compute exact Hs, F_HERE (and per-block F_here_b), F_PATH (and per-block F_path_b), and V[:, :6]
def grad_full(th):
    th = th.clone().requires_grad_()
    (-logp(th, 0, n).sum()).backward()
    return th.grad

Hs = torch.empty(P, P, device=dev)
for i in range(0, P, 32):
    d = I[i:i + 32] * h
    Hs[i:i + 32] = (grad_full(x + d) - grad_full(x - d)) / (2 * h)
Hs = (Hs + Hs.T) / 2.0

F_here_blocks = []
F_path_blocks = []
F_path_with_hereW = torch.zeros(P, P, device=dev)
T_mem_blocks = []
mem_r2_all, mem_r2_early, mem_r2_late = [], [], []
mem_r2_aff_all, mem_r2_aff_early = [], []

for b in range(nb):
    lo, hi = 100 * b, min(100 * b + 100, n)
    with torch.no_grad():
        _, l1_h, l2_h = logp(x[None], lo, hi, True)
        mw_h, mr_h = logp(x[None], lo, hi, ret_m=True)
        mw_p, mr_p = logp(way[b][None], lo, hi, ret_m=True)
        Mh = torch.cat([mw_h[0], mr_h[0]], 0)  # (200, D)
        Mp = torch.cat([mw_p[0], mr_p[0]], 0)  # (200, D)
        # Best linear T_b: Mh ~ Mp @ T_b.T (OLS with tiny Tikhonov only if rank-deficient)
        G_mp = Mp.T @ Mp + 1e-8 * torch.eye(D, device=dev)
        Tb = torch.linalg.solve(G_mp, Mp.T @ Mh).T  # (D, D)
        # Ensure invertibility for Q(Tb)
        svals = torch.linalg.svdvals(Tb)
        if svals[-1] < 1e-3:
            U_s, S_s, Vh_s = torch.linalg.svd(Tb)
            Tb = U_s @ torch.diag(S_s.clamp(min=1e-3)) @ Vh_s
        T_mem_blocks.append(Tb)
        r2_lin = 1.0 - (Mh - Mp @ Tb.T).pow(2).sum().item() / (Mh.pow(2).sum().item() + 1e-12)
        Mp1 = torch.cat([Mp, torch.ones(Mp.shape[0], 1, device=dev)], 1)
        Wa = torch.linalg.solve(Mp1.T @ Mp1 + 1e-8 * torch.eye(D + 1, device=dev), Mp1.T @ Mh)
        r2_aff = 1.0 - (Mh - Mp1 @ Wa).pow(2).sum().item() / (Mh.pow(2).sum().item() + 1e-12)
        mem_r2_all.append(r2_lin)
        mem_r2_aff_all.append(r2_aff)
        if b < max(1, nb // 10):
            mem_r2_early.append(r2_lin)
            mem_r2_aff_early.append(r2_aff)
        if b >= nb - max(1, nb // 10):
            mem_r2_late.append(r2_lin)
    Fh_b = block_info(x, lo, hi, l_override=(l1_h, l2_h))
    Fp_b = block_info(way[b], lo, hi)
    Fp_hw = block_info(way[b], lo, hi, l_override=(l1_h, l2_h))
    F_here_blocks.append(Fh_b)
    F_path_blocks.append(Fp_b)
    F_path_with_hereW += Fp_hw

F_HERE = torch.stack(F_here_blocks).sum(0)
F_PATH = torch.stack(F_path_blocks).sum(0)
HERE = Pr + F_HERE
PATH = Pr + F_PATH
iH = torch.linalg.inv(HERE)
iP = torch.linalg.inv(PATH)

# 6 steepest escape directions (exact match to stuck_point_v1.py)
eH, VH = torch.linalg.eigh(HERE)
RH = VH / eH.sqrt()
q_esc, U_esc = torch.linalg.eigh(RH.T @ Hs @ RH)
V = RH @ U_esc  # V[:, :6] are the 6 steepest escape directions

# HERE^{-1/2} for whitened Frobenius metric
H_mhalf = VH @ torch.diag(1.0 / eH.sqrt()) @ VH.T
def whiten(M):
    return H_mhalf @ M @ H_mhalf

# 4-block index masks: A_o (12*16=192), c_o (12*4=48), R_k (13*4=52), b_k (13)
idx_A = torch.tensor([o * n1 + j for o in range(12) for j in range(D * D)], device=dev)
idx_c = torch.tensor([o * n1 + D * D + j for o in range(12) for j in range(D)], device=dev)
idx_R = torch.tensor([12 * n1 + k * n2 + j for k in range(13) for j in range(D)], device=dev)
idx_b = torch.tensor([12 * n1 + k * n2 + D for k in range(13)], device=dev)

def r2_blk(Fh, idx):
    d0 = (F_HERE - F_PATH)[idx][:, idx]
    d1 = (F_HERE - Fh)[idx][:, idx]
    return 1.0 - (d1.pow(2).sum() / (d0.pow(2).sum() + 1e-30)).item()

def gauss_kl_sym(Fh):
    # Symmetric Gaussian KL between N(0, HERE^{-1}) and N(0, (Pr + Fh)^{-1}) per weight
    Hhat = Pr + Fh
    iHat = torch.linalg.inv(Hhat)
    tr1 = (Hhat * iH).sum()
    tr2 = (HERE * iHat).sum()
    return (0.5 * (tr1 + tr2 - 2.0 * P) / P).item()

def metrics(name, F_hat, T_show=None):
    diff_base = F_HERE - F_PATH
    diff_hat = F_HERE - F_hat
    r2_frob = 1.0 - (diff_hat.pow(2).sum() / diff_base.pow(2).sum()).item()
    r2A, r2c, r2R, r2b = r2_blk(F_hat, idx_A), r2_blk(F_hat, idx_c), r2_blk(F_hat, idx_R), r2_blk(F_hat, idx_b)
    w_base = whiten(diff_base)
    w_hat = whiten(diff_hat)
    r2_white = 1.0 - (w_hat.pow(2).sum() / w_base.pow(2).sum()).item()
    kl_s = gauss_kl_sym(F_hat)
    iHat = torch.linalg.inv(Pr + F_hat)
    vrat = [((V[:, k] @ iHat @ V[:, k]) / (V[:, k] @ iH @ V[:, k])).item() for k in range(6)]
    tstr = ''
    if T_show is not None:
        sv = torch.linalg.svdvals(T_show).cpu().numpy()
        tstr = f' | sv(T)={[round(float(s),2) for s in sv]}'
    print(f'  {name:22s} | R2={r2_frob:+.4f} (A={r2A:+.3f}, c={r2c:+.3f}, R={r2R:+.3f}, b={r2b:+.3f}) | R2w={r2_white:+.4f} | sKL={kl_s:7.2f} | esc6: '
          + ' '.join(f'{v:.3f}' for v in vrat) + f' ({np.mean(vrat):.3f}){tstr}', flush=True)
    return r2_frob, r2_white, vrat

# Optimization helper for global T and per-block T_b
def fit_global_T(metric_mode='frob', restarts=3, steps=250):
    best_loss, best_F, best_T = float('inf'), None, None
    target_w = whiten(F_HERE) if metric_mode == 'white' else F_HERE
    for rs in range(restarts):
        if rs == 0:
            T0 = torch.eye(D, device=dev)
        else:
            torch.manual_seed(100 + rs)
            T0 = torch.eye(D, device=dev) + 0.25 * torch.randn(D, D, device=dev)
        Tp = torch.nn.Parameter(T0.clone())
        opt = torch.optim.Adam([Tp], lr=2e-2)
        for it in range(steps):
            opt.zero_grad()
            Q = build_Q(Tp)
            Fh = Q @ F_PATH @ Q.T
            if metric_mode == 'kl':
                Hhat = Pr + Fh
                loss = 0.5 * ((Hhat * iH).sum() + (HERE * torch.linalg.inv(Hhat)).sum() - 2.0 * P)
            else:
                diff = (whiten(Fh) - target_w) if metric_mode == 'white' else (Fh - target_w)
                loss = diff.pow(2).sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            Q = build_Q(Tp)
            Fh = Q @ F_PATH @ Q.T
            if metric_mode == 'kl':
                Hhat = Pr + Fh
                lv = (0.5 * ((Hhat * iH).sum() + (HERE * torch.linalg.inv(Hhat)).sum() - 2.0 * P)).item()
            else:
                diff = (whiten(Fh) - target_w) if metric_mode == 'white' else (Fh - target_w)
                lv = diff.pow(2).sum().item()
            if lv < best_loss:
                best_loss, best_F, best_T = lv, Fh.clone(), Tp.detach().clone()
    return best_F, best_T

def fit_per_block_T(metric_mode='frob', steps=160):
    Fp_stack = torch.stack(F_path_blocks)  # (nb, P, P)
    target_w = whiten(F_HERE) if metric_mode == 'white' else F_HERE
    T0 = torch.eye(D, device=dev).unsqueeze(0).repeat(nb, 1, 1)
    Tp = torch.nn.Parameter(T0.clone())
    opt = torch.optim.Adam([Tp], lr=3e-2)
    for it in range(steps):
        opt.zero_grad()
        Q = build_Q(Tp)
        Fh = (Q @ Fp_stack @ Q.transpose(-1, -2)).sum(0)
        if metric_mode == 'kl':
            Hhat = Pr + Fh
            loss = 0.5 * ((Hhat * iH).sum() + (HERE * torch.linalg.inv(Hhat)).sum() - 2.0 * P)
        else:
            diff = (whiten(Fh) - target_w) if metric_mode == 'white' else (Fh - target_w)
            loss = diff.pow(2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        Q = build_Q(Tp)
        Fh = (Q @ Fp_stack @ Q.transpose(-1, -2)).sum(0)
    return Fh

# Trajectory-fitted per-block T_b^mem (with safe sv floor 0.2 to prevent b=0 m~0 inversion blowup)
T_mem_safe = []
for b, Tb in enumerate(T_mem_blocks):
    if b == 0:
        T_mem_safe.append(torch.eye(D, device=dev))
    else:
        U_s, S_s, Vh_s = torch.linalg.svd(Tb)
        T_mem_safe.append(U_s @ torch.diag(S_s.clamp(min=0.2, max=5.0)) @ Vh_s)
with torch.no_grad():
    Q_mem = build_Q(torch.stack(T_mem_safe))
    F_mem_hat = (Q_mem @ torch.stack(F_path_blocks) @ Q_mem.transpose(-1, -2)).sum(0)

print(f'\n=== LIFE {life} n={n} B={B:.0f} (elapsed {time.time()-t0:.1f}s) ===', flush=True)
print(f'Memory trajectory linear fit (m_HERE ~ T_b m_way[b]): mean R2={np.mean(mem_r2_all):.3f} '
      f'(early 10%: {np.mean(mem_r2_early):.3f}, late 10%: {np.mean(mem_r2_late):.3f}) | '
      f'affine mean R2={np.mean(mem_r2_aff_all):.3f} (early 10%: {np.mean(mem_r2_aff_early):.3f})', flush=True)
for nm, idx in (('A', idx_A), ('c', idx_c), ('R', idx_R), ('b', idx_b)):
    nh = F_HERE[idx][:, idx].norm().item()
    np_ = F_PATH[idx][:, idx].norm().item()
    nd = (F_HERE - F_PATH)[idx][:, idx].norm().item()
    print(f'  Block {nm} norm: HERE={nh:10.1f}, PATH={np_:10.1f}, HERE-PATH={nd:10.1f}', flush=True)

metrics('PATH (untransformed)', F_PATH)
metrics('PATH + HERE W_t only', F_path_with_hereW)
metrics('Traj T_mem (b>=1,clmp)', F_mem_hat)

F_g_frob, T_gf = fit_global_T('frob')
metrics('Global T (opt frob)', F_g_frob, T_gf)

F_g_kl, T_gkl = fit_global_T('kl')
metrics('Global T (opt symKL)', F_g_kl, T_gkl)

F_b_kl = fit_per_block_T('kl')
metrics('Per-blk T_b (opt sKL)', F_b_kl)

F_b_frob = fit_per_block_T('frob')
metrics('Per-blk T_b (opt frob)', F_b_frob)

vrat_held = [((V[:, k] @ Pc @ V[:, k]) / (V[:, k] @ iH @ V[:, k])).item() for k in range(6)]
kl_held = (0.5 * ((torch.linalg.inv(Pc) * iH).sum() + (HERE * Pc).sum() - 2.0 * P) / P).item()
print(f'  HELD (v13 Pc)          | sKL={kl_held:7.2f} | esc6: ' + ' '.join(f'{v:.3f}' for v in vrat_held) + f' ({np.mean(vrat_held):.3f}) | total {time.time()-t0:.1f}s', flush=True)
