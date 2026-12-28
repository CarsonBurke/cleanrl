"""PRE-REGISTERED EXPERIMENT 2A: Smooth-Updating One-Life Body/Value-Split Agent on HalfCheetah-v4 from t = 0.

Hypothesis:
  TD7's varied_lives_50000.pt trapped all off-policy gradient methods because TD7 teleported its policy by
  rms = 0.72-1.41 at every episode boundary. Keeping actor steps smooth (action-space trust-region rms = 0.08/ep)
  allows a completely self-contained one-life agent from t = 0 (ZERO TD7, ZERO replay-buffer Q(s, a), ZERO
  learned-world rollouts, ZERO bonuses, ZERO hardcoded reward formula, ZERO simulator inside the method) to:
    - Learn a stationary 1-step Matern-3/2 body belief b_body over ALL transitions lived since birth (0..t,
      23 ARD lengthscales learned by online 1-step predictive log-likelihood `ahead`, predicting all 18 outputs
      [s'-s, r] directly).
    - Track a pure 17D state-space Bellman-ARD value V(s) (ZERO action argument -> Q_fake impossible!) on ONLY
      the last W_EP = 3 episodes, with 17 ARD lengthscales + (K in {1, 5, 10}, lam_rel) selected strictly by
      cross-episode held-out 50-step Bellman error E_50.
    - Update the actor via action-space Gauss-Newton trust region (delta_a = 0.08 rms/ep) along
      g_a(s) = dr_hat/da + G * (ds'_hat/da)^T * grad_s V(s'_hat).
  Control note: fixed STD = 0.1 Gaussian action spread is held as a fair apples-to-apples control matching
  varied_lives TD7 (NOT claimed as the final exploration rule; Exp 2B will replace STD = 0.1 with emergent VoI).

Independent simulator audits (measurement only, NEVER seen by the agent) at episodes e = 2, 5, 10, 15, 19:
  - 50 random actor changes (size 0.05 rms) evaluated for 200 steps from 128 states of episode e:
    reports r_agent (our Mat + Bellman-ARD V), r_oracle_body (Oracle 1-step MuJoCo + our V), and true gain of
    the agent's own actual step pi_{e+1} vs pi_e in units of random-shift rms.
Pre-registered bar:
  (1) r_agent > +0.50 on >= 4 of 5 checkpoints from its own single life (zero extra episodes).
  (2) Climbs past +2,000 episode return within 20,000 steps (seed 1), without TD7's -550 early collapse.

Usage: .venv/bin/python -u /var/tmp/oab/neon/one_life_smooth_split.py [SEED=1] [DELTA_A=0.08]
"""
import sys, os, math, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
import mujoco
from mujoco import rollout as mj_rollout
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, ".")
from cleanrl.shared.runtime import configure_runtime
configure_runtime()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
DELTA_A = float(sys.argv[2]) if len(sys.argv) > 2 else 0.08
N_EPS = 20
EP_LEN = 1000
W_EP = 3
N_MAX_BODY = 12000
G = 0.99
STD = 0.1
TH = 4
AUDIT_EPS = {2, 5, 10, 15, 19}
LAM_REL_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
K_GRID = (1, 5, 10)
STATE_NAMES = [
    "z_pos", "pitch", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot",
    "vx", "vz", "wpitch", "wbthigh", "wbshin", "wbfoot", "wfthigh", "wfshin", "wffoot",
]
dev = "cuda"
dd = torch.double
begun = time.time()

torch.manual_seed(SEED)
np.random.seed(SEED)
log = SummaryWriter(f"runs/HalfCheetah-v4__one_life_smooth_split_d{DELTA_A:g}__s{SEED}__{int(begun)}")

# --- 1. Clean 2-layer MLP Actor with built-in input standardization buffers
class SmoothActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(17, 128), nn.ELU(),
            nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, 6),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.05)
        self.register_buffer("obs_mean", torch.zeros(17))
        self.register_buffer("obs_std", torch.ones(17))

    def forward(self, s):
        z = ((s - self.obs_mean) / self.obs_std).clamp(-10.0, 10.0)
        return torch.tanh(self.net(z))

actor = SmoothActor().to(dev)
N_PARAMS = sum(p.numel() for p in actor.parameters())

def get_flat_params(mod):
    return torch.cat([p.detach().reshape(-1) for p in mod.parameters()])

def set_flat_params(mod, vec):
    at = 0
    with torch.no_grad():
        for p in mod.parameters():
            n = p.numel()
            p.copy_(vec[at:at + n].view_as(p))
            at += n

# --- 2. Matern-3/2 Stationary 1-Step Body Belief (ALL 18 outputs [s'-s, r], ZERO hardcoded reward!)
class Matern32(torch.autograd.Function):
    @staticmethod
    def forward(ctx, d2):
        z = (3.0 * d2).sqrt()
        e = torch.exp(-z)
        k = (1.0 + z) * e
        same = (d2 == 0)
        ctx.save_for_backward((-1.5 * e).masked_fill(same, 0.0))
        return k.masked_fill(same, 1.0)

    @staticmethod
    def backward(ctx, out):
        return out * ctx.saved_tensors[0]

def gap2(a, b):
    return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist").square()

def matern32_gram_inplace(X):
    r = torch.cdist(X, X, compute_mode="donot_use_mm_for_euclid_dist")
    same = (r == 0)
    z = r.mul_(math.sqrt(3.0))
    K = torch.exp(-z)
    K.mul_(z.add_(1.0)); del z
    K.masked_fill_(same, 1.0); del same
    return K

def fit_matern32_lengths(x_n, y_n, init_log_l=None, steps=120, near=96):
    """Optimize 23 ARD log-lengthscales per output (18 outputs) by exact online 1-step predictive NLL `ahead`."""
    N = len(x_n)
    # Score on up to 1024 evenly spaced rows in the second half (given their `near` nearest earlier rows!)
    n_sc = min(1024, N // 2)
    rows_sc = torch.linspace(N // 2, N - 1, n_sc, device=dev).long()
    eye = torch.eye(near + 1, device=dev, dtype=dd)
    lengths_out = []
    for j in range(18):
        yj = y_n[:, j]
        log_l = (init_log_l[j].clone() if init_log_l is not None else torch.full((23,), math.log(4.0), device=dev, dtype=dd)).detach().requires_grad_(True)
        opt = torch.optim.Adam([log_l], lr=0.06)
        best = (1e18, log_l.detach().clone())
        for st in range(steps):
            opt.zero_grad()
            l = log_l.clamp(math.log(0.2), math.log(100.0)).exp()
            z = x_n / l
            with torch.no_grad():
                d = torch.cdist(z[rows_sc].float(), z[:int(rows_sc.max())].float())
                d.masked_fill_(torch.arange(d.shape[1], device=dev)[None] >= rows_sc[:, None], torch.inf)
                idx = torch.cat([d.topk(near, largest=False).indices, rows_sc[:, None]], dim=1)
            p = z[idx]  # (n_sc, near+1, 23)
            d2 = torch.cdist(p, p, compute_mode="donot_use_mm_for_euclid_dist").square()
            K = Matern32.apply(d2) + 1e-8 * eye
            L = torch.linalg.cholesky(K)
            out = torch.linalg.solve_triangular(L, yj[idx][:, :, None], upper=False)
            e_sc = out[:, -1, 0]
            s_sc = L[:, -1, -1].square()
            loss = 0.5 * (e_sc.square().mean().log() + s_sc.log().mean())
            lv = float(loss.item())
            if lv < best[0]:
                best = (lv, log_l.detach().clone())
            loss.backward()
            opt.step()
        lengths_out.append(best[1].clamp(math.log(0.2), math.log(100.0)).exp())
    return lengths_out

def solve_matern_body(x_raw, y_raw, lengths_list):
    """Solve exact Matern-3/2 Cholesky alphas for all 18 outputs [ds(17), r(1)]."""
    mx, sx = x_raw.mean(0), x_raw.std(0).clamp(min=1e-4)
    my, sy = y_raw.mean(0), y_raw.std(0).clamp(min=1e-4)
    x_n = (x_raw - mx) / sx
    y_n = (y_raw - my) / sy
    models = []
    with torch.no_grad():
        for j in range(18):
            w_l = lengths_list[j]
            X = x_n / w_l
            K = matern32_gram_inplace(X); K.diagonal().add_(1e-6)
            C = torch.linalg.cholesky(K); del K
            al = torch.cholesky_solve(y_n[:, j:j + 1], C)[:, 0]; del C
            models.append((w_l, X.cpu(), al.cpu()))
            torch.cuda.empty_cache()
    return (mx, sx, my, sy, models)

def matern_body_jac(body_mdl, s_g, a_g, chunk=512):
    """Exact 1-step Matern-3/2 (dr_da, mu_next, dmu_da) at (s_g, a_g)."""
    mx, sx, my, sy, models = body_mdl
    N = len(s_g)
    s_d, a_d = s_g.double(), a_g.double()
    dr_da = torch.empty((N, 6), device=dev, dtype=dd)
    mu_n = torch.empty((N, 17), device=dev, dtype=dd)
    dmu_da = torch.empty((N, 17, 6), device=dev, dtype=dd)
    for j, (w_l, X_c, al_c) in enumerate(models):
        X, al_j = X_c.to(dev), al_c.to(dev)
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            a_v = a_d[i0:i1].clone().requires_grad_(True)
            z = (torch.cat([s_d[i0:i1], a_v], dim=1) - mx) / sx
            dy = Matern32.apply(gap2(z / w_l, X)) @ al_j
            g_a = torch.autograd.grad((sy[j] * dy).sum(), a_v)[0].detach()
            if j < 17:
                mu_n[i0:i1, j] = s_d[i0:i1, j] + my[j] + sy[j] * dy.detach()
                dmu_da[i0:i1, j, :] = g_a
            else:
                dr_da[i0:i1] = g_a
        del X, al_j
    torch.cuda.empty_cache()
    return dr_da, mu_n, dmu_da

# --- 3. Pure 17D State-Space Bellman-ARD V(s) on recent W_EP episodes (ZERO action argument -> NO Q_fake!)
disc_50 = torch.tensor(G ** np.arange(50), device=dev, dtype=dd)
def heldout_e50(V_grid, P_grid):
    delta = P_grid + G * V_grid[1:] - V_grid[:-1]
    s50 = (delta.T.unfold(1, 50, 1) * disc_50).sum(-1)
    return float(s50.square().mean().sqrt().item())

def fit_bellman_ard_V(S_ep, P_ep):
    """S_ep: (EP_LEN+1, m_eps, 17) double, P_ep: (EP_LEN, m_eps) double.
       Optimizes 17 ARD lengthscales by cross-episode 5-step E_50, then picks (K in {1,5,10}, lam_rel) by E_50."""
    m_eps = P_ep.shape[1]
    ms_m = S_ep[:EP_LEN].reshape(-1, 17).mean(0)
    ss_m = S_ep[:EP_LEN].reshape(-1, 17).std(0).clamp(min=1e-4)
    U_ep = (S_ep - ms_m) / ss_m

    # Optimize 17 ARD lengthscales on 5-step coarse blocks (exact 50-step cross-episode E_50)
    B_STEP = 5
    N_B = EP_LEN // B_STEP
    G5 = G ** B_STEP
    disc_b = torch.tensor(G ** np.arange(B_STEP), device=dev, dtype=dd)
    Us = U_ep[:EP_LEN:B_STEP].transpose(0, 1).contiguous()
    Un = U_ep[B_STEP:EP_LEN + 1:B_STEP].transpose(0, 1).contiguous()
    R5 = (P_ep[:EP_LEN].T.view(m_eps, N_B, B_STEP) * disc_b).sum(-1)
    disc_10 = torch.tensor(G5 ** np.arange(10), device=dev, dtype=dd)
    ev = torch.arange(0, m_eps, 2, device=dev)
    od = torch.arange(1, m_eps, 2, device=dev)
    Us_e, Un_e, R_e = Us[ev].reshape(-1, 17), Un[ev].reshape(-1, 17), R5[ev].reshape(-1)
    Us_o, Un_o, R_o = Us[od].reshape(-1, 17), Un[od].reshape(-1, 17), R5[od].reshape(-1)
    eye_e = torch.eye(len(R_e), device=dev, dtype=dd)
    eye_o = torch.eye(len(R_o), device=dev, dtype=dd)

    def bell_K(xa_s, xa_n, xb_s, xb_n):
        return (0.01
                + torch.exp(-0.5 * gap2(xa_s, xb_s))
                - G5 * (torch.exp(-0.5 * gap2(xa_s, xb_n)) + torch.exp(-0.5 * gap2(xa_n, xb_s)))
                + (G5 * G5) * torch.exp(-0.5 * gap2(xa_n, xb_n)))

    log_l = torch.full((17,), math.log(5.0), device=dev, dtype=dd, requires_grad=True)
    log_lam = torch.tensor(math.log(1e-3), device=dev, dtype=dd, requires_grad=True)
    opt = torch.optim.Adam([log_l, log_lam], lr=0.08)
    best = (1e18, torch.full((17,), 5.0, device=dev, dtype=dd))
    for _ in range(80):
        opt.zero_grad()
        l = log_l.clamp(math.log(0.8), math.log(50.0)).exp()
        lam = log_lam.clamp(math.log(1e-6), math.log(1.0)).exp()
        xs_e, xn_e = Us_e / l, Un_e / l
        xs_o, xn_o = Us_o / l, Un_o / l
        K_ee = bell_K(xs_e, xn_e, xs_e, xn_e) + lam * eye_e
        K_oo = bell_K(xs_o, xn_o, xs_o, xn_o) + lam * eye_o
        K_oe = bell_K(xs_o, xn_o, xs_e, xn_e)
        al_e = torch.cholesky_solve(R_e[:, None], torch.linalg.cholesky(K_ee))[:, 0]
        al_o = torch.cholesky_solve(R_o[:, None], torch.linalg.cholesky(K_oo))[:, 0]
        res_o = (R_o - K_oe @ al_e).view(len(od), N_B)
        res_e = (R_e - K_oe.T @ al_o).view(len(ev), N_B)
        loss = 0.5 * ((res_o.unfold(1, 10, 1) * disc_10).sum(-1).square().mean()
                      + (res_e.unfold(1, 10, 1) * disc_10).sum(-1).square().mean())
        lv = float(loss.item())
        if lv < best[0]: best = (lv, l.detach().clone())
        loss.backward()
        opt.step()
    l_ard = best[1]

    # Full 1-step Bellman Gram on (m_eps, 999) and CV over (K, lam_rel)
    ep_len = EP_LEN - 1
    u_s_b = U_ep[:ep_len].transpose(0, 1).reshape(m_eps * ep_len, 17).contiguous()
    u_n_b = U_ep[1:ep_len + 1].transpose(0, 1).reshape(m_eps * ep_len, 17).contiguous()
    x_s_b, x_n_b = u_s_b / l_ard, u_n_b / l_ard
    r_b = P_ep[:ep_len].T.contiguous()
    with torch.no_grad():
        K_bell_1 = (0.01 + torch.exp(-0.5 * gap2(x_s_b, x_s_b))
                    - G * (torch.exp(-0.5 * gap2(x_s_b, x_n_b)) + torch.exp(-0.5 * gap2(x_n_b, x_s_b)))
                    + (G * G) * torch.exp(-0.5 * gap2(x_n_b, x_n_b)))
        S_ev_all = (U_ep / l_ard).reshape(-1, 17)
        K_ev_s = torch.exp(-0.5 * gap2(S_ev_all, x_s_b))
        K_ev_n = torch.exp(-0.5 * gap2(S_ev_all, x_n_b))

        best_pick = None
        for K_TEL in K_GRID:
            M_ep = ep_len - K_TEL + 1
            S_ep_op = torch.zeros((M_ep, ep_len), device=dev, dtype=dd)
            disc_K = torch.tensor(G ** np.arange(K_TEL), device=dev, dtype=dd)
            for t in range(M_ep): S_ep_op[t, t:t + K_TEL] = disc_K
            y_b = (r_b @ S_ep_op.T).reshape(m_eps * M_ep)
            if K_TEL == 1:
                K_tele = K_bell_1
            else:
                tmp = torch.einsum("mt,etfu->emfu", S_ep_op, K_bell_1.view(m_eps, ep_len, m_eps, ep_len))
                K_tele = torch.einsum("emfu,nu->emfn", tmp, S_ep_op).reshape(m_eps * M_ep, m_eps * M_ep)
                del tmp
            c_base = 0.01 * (((1.0 - G ** K_TEL) / (1.0 - G)) ** 2)
            diag_sc = max(float((K_tele.diagonal() - c_base).mean().item()), 1e-6)
            ep_idx_w = torch.arange(m_eps, device=dev).repeat_interleave(M_ep)

            for lam_rel in LAM_REL_GRID:
                lam_v = lam_rel * diag_sc + 1e-10
                V_cv_b = torch.empty(EP_LEN + 1, m_eps, device=dev, dtype=dd)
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
                    pred_all = (b0_cv + K_ev_s @ af - G * (K_ev_n @ af)).view(EP_LEN + 1, m_eps)
                    cols_va = torch.arange(ev_va, m_eps, 2, device=dev)
                    V_cv_b[:, cols_va] = pred_all[:, cols_va]
                if not ok: continue
                e50_v = heldout_e50(V_cv_b, P_ep)
                if best_pick is None or e50_v < best_pick[0]:
                    best_pick = (e50_v, K_TEL, lam_rel)
            if K_TEL > 1: del K_tele

        # Refit best (K_TEL, lam_rel) on ALL m_eps episodes!
        e50_b, K_b, lam_b = best_pick
        M_ep = ep_len - K_b + 1
        S_ep_op = torch.zeros((M_ep, ep_len), device=dev, dtype=dd)
        disc_K = torch.tensor(G ** np.arange(K_b), device=dev, dtype=dd)
        for t in range(M_ep): S_ep_op[t, t:t + K_b] = disc_K
        y_b = (r_b @ S_ep_op.T).reshape(m_eps * M_ep)
        if K_b == 1:
            K_tele = K_bell_1.clone()
        else:
            tmp = torch.einsum("mt,etfu->emfu", S_ep_op, K_bell_1.view(m_eps, ep_len, m_eps, ep_len))
            K_tele = torch.einsum("emfu,nu->emfn", tmp, S_ep_op).reshape(m_eps * M_ep, m_eps * M_ep)
            del tmp
        c_base = 0.01 * (((1.0 - G ** K_b) / (1.0 - G)) ** 2)
        diag_sc = max(float((K_tele.diagonal() - c_base).mean().item()), 1e-6)
        K_tele.diagonal().add_(lam_b * diag_sc + 1e-10)
        beta_b = torch.cholesky_solve(y_b[:, None], torch.linalg.cholesky(K_tele))[:, 0]; del K_tele
        alpha_b = beta_b if K_b == 1 else torch.einsum("mt,em->et", S_ep_op, beta_b.view(m_eps, M_ep)).reshape(m_eps * ep_len)
        std_V = float(((0.01 / (1.0 - G)) * alpha_b.sum() + K_ev_s @ alpha_b - G * (K_ev_n @ alpha_b)).std().item())
        del K_bell_1, K_ev_s, K_ev_n

    def dV_fn(s_d):
        ux = (s_d - ms_m) / ss_m
        xx = ux / l_ard
        out = torch.empty((len(s_d), 17), device=dev, dtype=dd)
        for i0 in range(0, len(s_d), 1024):
            i1 = min(len(s_d), i0 + 1024)
            Ks = torch.exp(-0.5 * gap2(xx[i0:i1], x_s_b))
            Kn = torch.exp(-0.5 * gap2(xx[i0:i1], x_n_b))
            out[i0:i1] = -(((Ks @ alpha_b)[:, None] * ux[i0:i1] - Ks @ (alpha_b[:, None] * u_s_b))
                           - G * ((Kn @ alpha_b)[:, None] * ux[i0:i1] - Kn @ (alpha_b[:, None] * u_n_b))) / (ss_m * l_ard.square())
        return out

    return dV_fn, dict(e50=e50_b, K=K_b, lam=lam_b, stdV=std_V, l_ard=l_ard)

# --- 4. Independent Simulator Audit (MEASUREMENT ONLY — NEVER seen by agent!)
env_live = gym.make("HalfCheetah-v4")
body_sim = gym.make("HalfCheetah-v4").unwrapped
model_mj, SKIP, dt_mj = body_sim.model, body_sim.frame_skip, body_sim.dt
datas_mj = [mujoco.MjData(model_mj) for _ in range(TH)]
pool_mj = ThreadPoolExecutor(TH)

def mj_step1(s_np, a_np):
    N = len(s_np)
    start = np.concatenate([np.zeros((N, 1)), s_np.astype(np.float64)], axis=1)
    A = a_np.astype(np.float64)
    cuts = np.linspace(0, N, TH + 1).astype(int)
    new = np.concatenate(list(pool_mj.map(
        lambda j: mj_rollout.rollout(model_mj, datas_mj[j], start[cuts[j]:cuts[j + 1]],
                                     np.repeat(A[cuts[j]:cuts[j + 1], None], SKIP, 1))[0][:, -1].copy(),
        range(TH))))
    pay = new[:, 0] / dt_mj - 0.1 * (A ** 2).sum(1)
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

def eval_actor_200(actor_mod, places_np, noise_arr):
    """Exact 200-step discounted returns from places_np (P, 17) with fixed common noise (P, 200, 6)."""
    P_st, H = len(places_np), noise_arr.shape[1]
    state = np.concatenate([np.zeros((P_st, 1)), places_np.astype(np.float64)], axis=1)
    cuts = np.linspace(0, P_st, TH + 1).astype(int)
    disc = G ** np.arange(H)
    ret = np.zeros(P_st, dtype=np.float64)
    with torch.no_grad():
        for t in range(H):
            s_t = torch.tensor(state[:, 1:], device=dev, dtype=torch.float32)
            a_t = (actor_mod(s_t).cpu().numpy() + STD * noise_arr[:, t]).clip(-1.0, 1.0).astype(np.float64)
            new = np.concatenate(list(pool_mj.map(
                lambda j: mj_rollout.rollout(model_mj, datas_mj[j], state[cuts[j]:cuts[j + 1]],
                                             np.repeat(a_t[cuts[j]:cuts[j + 1], None], SKIP, 1))[0][:, -1].copy(),
                range(TH))))
            pay = (new[:, 0] - state[:, 0]) / dt_mj - 0.1 * (a_t ** 2).sum(1)
            ret += disc[t] * pay
            state = new
    return ret

def run_audit(ep_idx, actor_old, actor_new, s_recent, g_a_mat, dV_fn):
    """Independent slope_bank-style audit at episode ep_idx: 50 random shifts (0.05 rms) + actual step pi_new."""
    M_AUD = 50
    P_AUD = 128
    rng_a = np.random.default_rng(7000 + ep_idx)
    idx_p = np.sort(rng_a.choice(min(1000, len(s_recent)), size=P_AUD, replace=False))
    places = s_recent[-1000:][idx_p].cpu().numpy().astype(np.float64)
    noise_a = rng_a.standard_normal((P_AUD, 200, 6)).astype(np.float32)

    w0 = get_flat_params(actor_old)
    with torch.no_grad():
        a0_rec = actor_old(s_recent)
    # Build 50 random weight shifts scaled to rms 0.05 on s_recent
    tmp_actor = SmoothActor().to(dev)
    tmp_actor.obs_mean.copy_(actor_old.obs_mean)
    tmp_actor.obs_std.copy_(actor_old.obs_std)
    # Oracle 1-step body on s_recent for comparison
    dr_t, sn_t, dmu_t = mj_jac(s_recent.cpu().numpy(), a0_rec.cpu().numpy())
    with torch.no_grad():
        g_a_true = dr_t + G * torch.einsum("ni,nia->na", dV_fn(sn_t), dmu_t)
        cos_mt = float((g_a_mat * g_a_true).sum() / (g_a_mat.norm() * g_a_true.norm() + 1e-18))

    true_slopes, told_mat, told_true = [], [], []
    for m in range(M_AUD):
        d = torch.tensor(np.random.default_rng([3141, ep_idx, m]).standard_normal(N_PARAMS), device=dev, dtype=torch.float32)
        lo, hi = 0.0, 0.02
        with torch.no_grad():
            def sz(c):
                set_flat_params(tmp_actor, w0 + c * d); ap = tmp_actor(s_recent[::4])
                set_flat_params(tmp_actor, w0 - c * d); am = tmp_actor(s_recent[::4])
                return float((((ap - a0_rec[::4]).square().mean() + (am - a0_rec[::4]).square().mean()) * 0.5).sqrt().item())
            while sz(hi) < 0.05: hi *= 2.0
            for _ in range(14):
                c = 0.5 * (lo + hi); lo, hi = (c, hi) if sz(c) < 0.05 else (lo, c)
            dc = c * d
            set_flat_params(tmp_actor, w0 + dc); ap_all = tmp_actor(s_recent)
            ret_p = eval_actor_200(tmp_actor, places, noise_a)
            set_flat_params(tmp_actor, w0 - dc); am_all = tmp_actor(s_recent)
            ret_m = eval_actor_200(tmp_actor, places, noise_a)
            mv = ((ap_all - am_all) * 0.5).double()
            true_slopes.append(float(((ret_p - ret_m) * 0.5).mean()))
            told_mat.append(float((mv * g_a_mat).sum(1).mean().item()))
            told_true.append(float((mv * g_a_true).sum(1).mean().item()))
    true_slopes = np.array(true_slopes)
    r_mat = float(np.corrcoef(told_mat, true_slopes)[0, 1])
    r_tru = float(np.corrcoef(told_true, true_slopes)[0, 1])
    rand_rms = float(np.sqrt((true_slopes ** 2).mean()))
    # Evaluate actual step pi_new vs pi_old on the same 128 places!
    ret_old = eval_actor_200(actor_old, places, noise_a)
    ret_new = eval_actor_200(actor_new, places, noise_a)
    step_gain = float((ret_new - ret_old).mean())
    step_se = float((ret_new - ret_old).std() / math.sqrt(P_AUD))
    print(f"   [AUDIT ep={ep_idx:2d}] r_agent(Mat+V)={r_mat:+.3f} | r_oracle_body={r_tru:+.3f} | cos(Mat,True)={cos_mt:+.3f} | step_gain={step_gain:+.2f}+-{step_se:.2f} (rand_rms@0.05={rand_rms:.2f}, ratio={step_gain/(rand_rms*DELTA_A/0.05 + 1e-9):+.2f}x)", flush=True)
    log.add_scalar("audit/r_agent_mat", r_mat, ep_idx * EP_LEN)
    log.add_scalar("audit/r_oracle_body", r_tru, ep_idx * EP_LEN)
    log.add_scalar("audit/step_gain_200", step_gain, ep_idx * EP_LEN)
    return r_mat, r_tru, step_gain

# --- 5. Main One-Life Training Loop (20 Episodes = 20,000 Steps, ZERO TD7!)
all_S = []   # list of (EP_LEN+1, 17) float64 numpy
all_A = []   # list of (EP_LEN, 6) float64 numpy
all_R = []   # list of (EP_LEN,) float64 numpy
all_M = []   # list of (EP_LEN, 6) float64 numpy (policy means lived)
body_lengths = None
rng_act = np.random.default_rng(SEED + 101)
ep_returns = []

print(f"== Starting one_life_smooth_split (seed={SEED}, DELTA_A={DELTA_A}, W_EP={W_EP}, N_EPS={N_EPS}) ==", flush=True)
for ep in range(N_EPS):
    obs, _ = env_live.reset(seed=SEED + ep if ep == 0 else None)
    S_e = np.zeros((EP_LEN + 1, 17), dtype=np.float64)
    A_e = np.zeros((EP_LEN, 6), dtype=np.float64)
    M_e = np.zeros((EP_LEN, 6), dtype=np.float64)
    R_e = np.zeros((EP_LEN,), dtype=np.float64)
    S_e[0] = obs
    with torch.no_grad():
        for t in range(EP_LEN):
            s_t = torch.tensor(obs, device=dev, dtype=torch.float32).unsqueeze(0)
            m_t = actor(s_t)[0].cpu().numpy()
            a_t = np.clip(m_t + STD * rng_act.standard_normal(6), -1.0, 1.0)
            nxt, rew, term, trunc, _ = env_live.step(a_t)
            M_e[t], A_e[t], R_e[t], S_e[t + 1] = m_t, a_t, rew, nxt
            obs = nxt
    ep_ret = float(R_e.sum())
    ep_returns.append(ep_ret)
    all_S.append(S_e); all_A.append(A_e); all_R.append(R_e); all_M.append(M_e)
    log.add_scalar("life/ep_return", ep_ret, (ep + 1) * EP_LEN)
    print(f"ep {ep:2d} (t={(ep+1)*EP_LEN:5d}) | return = {ep_ret:+7.1f} | mean_vx = {S_e[:, 8].mean():+5.2f} | min_z = {S_e[:, 0].min():+.2f} | {time.time()-begun:.1f}s", flush=True)

    # Update actor starting after episode 1 (once >= 2 episodes exist for cross-episode Bellman-ARD!)
    if ep < 1:
        continue

    # 5a. Build/update stationary 1-step Matern-3/2 body belief from ALL transitions lived so far (up to N_MAX_BODY)
    x_list = [np.concatenate([all_S[k][:EP_LEN], all_A[k]], axis=1) for k in range(ep + 1)]
    y_list = [np.concatenate([all_S[k][1:] - all_S[k][:EP_LEN], all_R[k][:, None]], axis=1) for k in range(ep + 1)]
    x_raw = torch.tensor(np.concatenate(x_list, axis=0)[-N_MAX_BODY:], device=dev, dtype=dd)
    y_raw = torch.tensor(np.concatenate(y_list, axis=0)[-N_MAX_BODY:], device=dev, dtype=dd)
    if body_lengths is None or (ep + 1) in (2, 4, 8, 14):
        mx_l, sx_l = x_raw.mean(0), x_raw.std(0).clamp(min=1e-4)
        my_l, sy_l = y_raw.mean(0), y_raw.std(0).clamp(min=1e-4)
        init_ll = [l.log() for l in body_lengths] if body_lengths is not None else None
        body_lengths = fit_matern32_lengths((x_raw - mx_l) / sx_l, (y_raw - my_l) / sy_l, init_log_l=init_ll, steps=100 if body_lengths is None else 60)
    body_mdl = solve_matern_body(x_raw, y_raw, body_lengths)

    # 5b. Fit pure-state Bellman-ARD V(s) on ONLY the last W_EP episodes!
    e_start = max(0, ep + 1 - W_EP)
    S_win = torch.tensor(np.stack(all_S[e_start:ep + 1], axis=1), device=dev, dtype=dd)  # (EP_LEN+1, m_w, 17)
    P_win = torch.tensor(np.stack(all_R[e_start:ep + 1], axis=1), device=dev, dtype=dd)  # (EP_LEN, m_w)
    dV_fn, v_info = fit_bellman_ard_V(S_win, P_win)

    # 5c. Compute action gradient g_a(s) on the last 2 episodes' states!
    s_rec_np = np.concatenate([all_S[k][:EP_LEN] for k in range(max(0, ep - 1), ep + 1)], axis=0)
    s_rec = torch.tensor(s_rec_np, device=dev, dtype=torch.float32)
    with torch.no_grad():
        a0_rec = actor(s_rec)
        # Measure actual policy drift from lived means on this window
        m_rec = torch.tensor(np.concatenate([all_M[k] for k in range(max(0, ep - 1), ep + 1)], axis=0), device=dev, dtype=torch.float32)
        drift_win = float((a0_rec - m_rec).square().mean().sqrt().item())
    dr_m, mu_m, dmu_m = matern_body_jac(body_mdl, s_rec, a0_rec)
    with torch.no_grad():
        g_a_mat = dr_m + G * torch.einsum("ni,nia->na", dV_fn(mu_m), dmu_m)  # (N_rec, 6) double

    # Check half-window internal consistency cos_half (ep-1 vs ep)
    actor_old = SmoothActor().to(dev)
    actor_old.load_state_dict(actor.state_dict())
    def grad_w_slice(sl):
        actor.zero_grad()
        loss = -(actor(s_rec[sl]) * g_a_mat[sl].float()).sum() / len(s_rec[sl])
        loss.backward()
        return torch.cat([p.grad.detach().reshape(-1) for p in actor.parameters()])
    mid = len(s_rec) // 2
    gw_0, gw_1 = grad_w_slice(slice(0, mid)), grad_w_slice(slice(mid, len(s_rec)))
    cos_half = float((gw_0 * gw_1).sum() / (gw_0.norm() * gw_1.norm() + 1e-18))

    # 5d. Action-Space Gauss-Newton Trust-Region Step (exact rms action shift = DELTA_A!)
    with torch.no_grad():
        # Update obs_mean/obs_std smoothly on first few episodes, then fit pi_new to a_target seamlessly
        new_mean = s_rec.mean(0)
        new_std = s_rec.std(0).clamp(min=1e-2)
        g_f = g_a_mat.float()
        g_rms = float(g_f.square().mean().sqrt().item()) + 1e-8
        lo, hi = 0.0, DELTA_A / g_rms
        while float(((a0_rec + hi * g_f).clamp(-0.98, 0.98) - a0_rec).square().mean().sqrt().item()) < DELTA_A and hi < 1e4:
            hi *= 2.0
        for _ in range(16):
            tau = 0.5 * (lo + hi)
            mv_sz = float(((a0_rec + tau * g_f).clamp(-0.98, 0.98) - a0_rec).square().mean().sqrt().item())
            lo, hi = (tau, hi) if mv_sz < DELTA_A else (lo, tau)
        a_target = (a0_rec + tau * g_f).clamp(-0.98, 0.98)
        # Re-normalize actor input smoothly while keeping output continuous!
        actor.obs_mean.copy_(0.8 * actor.obs_mean + 0.2 * new_mean if ep > 1 else new_mean)
        actor.obs_std.copy_(0.8 * actor.obs_std + 0.2 * new_std if ep > 1 else new_std)

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-3)
    for _ in range(250):
        opt_a.zero_grad()
        pred_a = actor(s_rec)
        loss_a = (pred_a - a_target).square().mean()
        loss_a.backward()
        opt_a.step()
    with torch.no_grad():
        actual_step = float((actor(s_rec) - a0_rec).square().mean().sqrt().item())
        fit_r2 = float(1.0 - (actor(s_rec) - a_target).square().mean() / ((a_target - a0_rec).square().mean() + 1e-12))

    order = torch.argsort(v_info["l_ard"])
    top3 = ",".join(f"{STATE_NAMES[i]}:{float(v_info['l_ard'][i]):.1f}" for i in order[:3])
    print(f"   update ep={ep:2d}: Bell K={v_info['K']:2d} lam={v_info['lam']:5g} E50={v_info['e50']:5.2f} stdV={v_info['stdV']:5.1f} [{top3}] | drift={drift_win:.3f} step={actual_step:.3f} (R2={fit_r2:.2f}) cos_half={cos_half:+.3f}", flush=True)
    log.add_scalar("update/e50", v_info["e50"], (ep + 1) * EP_LEN)
    log.add_scalar("update/std_V", v_info["stdV"], (ep + 1) * EP_LEN)
    log.add_scalar("update/drift_win", drift_win, (ep + 1) * EP_LEN)
    log.add_scalar("update/actual_step", actual_step, (ep + 1) * EP_LEN)
    log.add_scalar("update/cos_half", cos_half, (ep + 1) * EP_LEN)

    if (ep + 1) in AUDIT_EPS or ep in AUDIT_EPS:
        if ep in AUDIT_EPS:
            run_audit(ep, actor_old, actor, s_rec, g_a_mat, dV_fn)

    del body_mdl, dV_fn
    torch.cuda.empty_cache()

print(f"\n== Summary (seed={SEED}, DELTA_A={DELTA_A}): ep returns = {np.round(ep_returns, 0).astype(int).tolist()}", flush=True)
print(f"   mean eps 1..9 = {np.mean(ep_returns[1:10]):+.1f} | mean eps 10..19 = {np.mean(ep_returns[10:]):+.1f} | best ep = {max(ep_returns):+.1f} | total {time.time()-begun:.1f}s", flush=True)
log.close()
