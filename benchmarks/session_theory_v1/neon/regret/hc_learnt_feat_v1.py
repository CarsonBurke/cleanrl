"""Learnt worth features & shared closure trunk on frozen 100k random HalfCheetah-v4 rows (337baa4a).

Modes (split into parallel ~1 min jobs via mlq, reusing /var/tmp/oab/neon/rand100k.npz & k1_rand100k.pt):
  --mode rand_closure : Linear next-feature & pay closure error for random features d=128/512/2048
                        (both state phi(o) and state-action psi(o,a)), plus held-out distance reference.
  --mode arm_a1_past  : Small MLP h_net(o) for past-acts average-pay worth (lived landings only, no discount).
  --mode arm_a2_now   : Small MLP Q_net(o,a) for present-way average-pay worth (lived landings only,
                        exact greedy a*(o'_i) via batched projected ascent, NO penalty/clip/noise).
  --mode arm_b_trunk  : Shared closure trunks (d=128, LayerNorm) jointly forecasting pay, landing, and
                        their own next features linearly, with linear (131) & positive-averaging reads.

Every rollout reports:
  - 16-episode (seeds 101..116) returns for direct/learnt-fact acting; 10-episode (seeds 101..110)
    returns for measurement-only true 1-step MuJoCo body.
  - Bound share (|a_j| > 0.99), act spread, ||a||_2 (random ref = sqrt(2) = 1.414, corner = 2.449),
    and distance from chosen (o, a) to the 100k random rows (d_oa in [arcsinh(o), a] and d_a_at_o
    at the nearest row state, vs fresh random-row nearest-neighbor references!).
"""
from dataclasses import dataclass
import math
import sys
import time
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import tyro

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

sys.path.insert(0, "benchmarks/session_theory_v1/neon/regret")
from hc_act_v1 import (
    DEV, F32, F64,
    PlaceholderFeatures, PlaceholderQFeatures,
    build_deterministic_starts_flat, make_fact_input, solve_best_action_Q,
)
from hc_frozen_worth_v1 import DATA_PATH, BEL_PATH, fmt_ret, true_step_from_state
from hc_pos_avg_v1 import dobrushin_tau, solve_best_action_pos

HO_PATH = "/var/tmp/oab/neon/rand_ho2k.npz"


@dataclass
class Args:
    mode: str = "rand_closure"   # rand_closure | arm_a1_past | arm_a2_now | arm_b_trunk
    seed: int = 1
    d_trunk: int = 128
    steps: int = 12_000
    batch_size: int = 512
    lr: float = 3e-4
    n_eval_learnt: int = 16      # >= 10 episodes as requested
    n_eval_true: int = 10        # >= 10 episodes for true 1-step body


def get_heldout_2k():
    """2,000 fresh uniform-random transitions (seeds 901..908) for leak-free closure & distance refs."""
    if not __import__("os").path.exists(HO_PATH):
        envs = make_mujoco_vector_env("HalfCheetah-v4", 8, num_threads=2)
        obs, _ = envs.reset(seed=[901, 902, 903, 904, 905, 906, 907, 908])
        rng = np.random.default_rng(999)
        O, A, R, ON = [], [], [], []
        for _ in range(250):
            a = rng.uniform(-1.0, 1.0, size=(8, 6)).astype(np.float32)
            nx, r, _, tr, info = envs.step(a)
            real = nx.copy()
            if tr.any():
                for i in np.flatnonzero(tr): real[i] = info["final_observation"][i]
            O.append(obs.copy()); A.append(a); R.append(r.astype(np.float32)); ON.append(real)
            obs = nx
        envs.close()
        np.savez(
            HO_PATH,
            O=np.concatenate(O, 0), A=np.concatenate(A, 0),
            R=np.concatenate(R, 0), ON=np.concatenate(ON, 0),
        )
    d = np.load(HO_PATH)
    return (
        torch.as_tensor(d["O"], device=DEV, dtype=F32),
        torch.as_tensor(d["A"], device=DEV, dtype=F32),
        torch.as_tensor(d["R"], device=DEV, dtype=F64),
        torch.as_tensor(d["ON"], device=DEV, dtype=F32),
    )


def load_100k():
    dat = np.load(DATA_PATH)
    return (
        torch.as_tensor(dat["O"], device=DEV, dtype=F32),
        torch.as_tensor(dat["A"], device=DEV, dtype=F32),
        torch.as_tensor(dat["R"], device=DEV, dtype=F64),
        torch.as_tensor(dat["ON"], device=DEV, dtype=F32),
    )


@torch.no_grad()
def build_row_ref(O: torch.Tensor, A: torch.Tensor, n_ref: int = 10_000):
    """Subsample 10k rows on GPU for fast exact nearest-neighbor distance measurement."""
    idx = torch.linspace(0, O.shape[0] - 1, n_ref, device=DEV).long()
    u_ref = torch.asinh(O[idx])                                        # (10k, 17)
    a_ref = A[idx]                                                     # (10k, 6)
    oa_ref = torch.cat([u_ref, a_ref], dim=1)                          # (10k, 23)
    return u_ref, a_ref, oa_ref


@torch.no_grad()
def measure_dist_to_rows(o_pts: torch.Tensor, a_pts: torch.Tensor, u_ref: torch.Tensor, a_ref: torch.Tensor, oa_ref: torch.Tensor):
    """Measure distance of rollout (o, a) points to the 100k random rows:
      - d_oa     : mean min_{i in ref} ||[arcsinh(o), a] - [arcsinh(o_i), a_i]||_2
      - d_o      : mean min_{i in ref} ||arcsinh(o) - arcsinh(o_i)||_2
      - d_a_at_o : mean ||a - a_{nn(o)}||_2 at nearest state in ref
      - a_norm   : mean ||a||_2 (random uniform ref = sqrt(2) = 1.414, corner = sqrt(6) = 2.449)
    """
    u_p = torch.asinh(o_pts)                                           # (M, 17)
    oa_p = torch.cat([u_p, a_pts], dim=1)                              # (M, 23)
    M = oa_p.shape[0]
    d_oa_sum = d_o_sum = d_a_sum = 0.0
    chk = 512
    for s0 in range(0, M, chk):
        s1 = min(M, s0 + chk)
        dist_oa = torch.cdist(oa_p[s0:s1], oa_ref)                     # (b, 10k)
        d_oa_sum += float(dist_oa.min(dim=1).values.sum().item())
        dist_o = torch.cdist(u_p[s0:s1], u_ref)
        min_o, nn_o = dist_o.min(dim=1)
        d_o_sum += float(min_o.sum().item())
        d_a_sum += float((a_pts[s0:s1] - a_ref[nn_o]).norm(dim=1).sum().item())
    return d_oa_sum / M, d_o_sum / M, d_a_sum / M, float(a_pts.norm(dim=1).mean().item())


@torch.no_grad()
def linear_closure_metrics_fn(
    z_src_fn,              # callable(s0, s1) -> (b, d)
    z_nxt_fn,              # callable(s0, s1) -> (b, dn)
    N_tr: int, d: int, dn: int, R_tr: torch.Tensor,
    Z_ho: torch.Tensor, ZN_ho: torch.Tensor, R_ho: torch.Tensor,
    ridge: float = 1e-4,
):
    """Chunked O(chunk*d) VRAM exact least-squares linear closure (handles d=2048 in <200MB VRAM!)."""
    G = torch.zeros(d + 1, d + 1, device=DEV, dtype=F64)
    idx = torch.arange(1, d + 1, device=DEV)
    G[idx, idx] = ridge
    GZ = torch.zeros(d + 1, dn, device=DEV, dtype=F64)
    GR = torch.zeros(d + 1, device=DEV, dtype=F64)
    zn_sum = torch.zeros(dn, device=DEV, dtype=F64)
    zn_sq = torch.zeros(dn, device=DEV, dtype=F64)
    chk = 4096
    for s0 in range(0, N_tr, chk):
        s1 = min(N_tr, s0 + chk)
        Z = z_src_fn(s0, s1).to(F64)
        ZN = z_nxt_fn(s0, s1).to(F64)
        P = torch.cat([torch.ones(s1 - s0, 1, device=DEV, dtype=F64), Z], dim=1)
        G += P.T @ P
        GZ += P.T @ ZN
        GR += P.T @ R_tr[s0:s1]
        zn_sum += ZN.sum(dim=0)
        zn_sq += (ZN * ZN).sum(dim=0)
    G_cpu = G.cpu()
    W_z = torch.linalg.solve(G_cpu, GZ.cpu()).to(DEV)
    w_r = torch.linalg.solve(G_cpu, GR.cpu()).to(DEV)

    # Train error (chunked)
    sq_z = 0.0; sq_r = 0.0
    for s0 in range(0, N_tr, chk):
        s1 = min(N_tr, s0 + chk)
        Z = z_src_fn(s0, s1).to(F64)
        ZN = z_nxt_fn(s0, s1).to(F64)
        P = torch.cat([torch.ones(s1 - s0, 1, device=DEV, dtype=F64), Z], dim=1)
        sq_z += float(((ZN - P @ W_z) ** 2).sum().item())
        sq_r += float(((R_tr[s0:s1] - P @ w_r) ** 2).sum().item())
    zn_var_tr = float((zn_sq - (zn_sum * zn_sum) / N_tr).sum().item())
    r_var_tr = float(((R_tr - R_tr.mean()) ** 2).sum().item())
    cf_tr, cp_tr = sq_z / max(zn_var_tr, 1e-12), sq_r / max(r_var_tr, 1e-12)

    # Held-out error
    P_ho = torch.cat([torch.ones(Z_ho.shape[0], 1, device=DEV, dtype=F64), Z_ho.to(F64)], dim=1)
    ZN_ho64 = ZN_ho.to(F64)
    sq_zh = float(((ZN_ho64 - P_ho @ W_z) ** 2).sum().item())
    sq_rh = float(((R_ho - P_ho @ w_r) ** 2).sum().item())
    zn_var_ho = float(((ZN_ho64 - ZN_ho64.mean(dim=0, keepdim=True)) ** 2).sum().item())
    r_var_ho = float(((R_ho - R_ho.mean()) ** 2).sum().item())
    return cf_tr, sq_zh / max(zn_var_ho, 1e-12), cp_tr, sq_rh / max(r_var_ho, 1e-12)


@torch.no_grad()
def linear_closure_metrics(
    Z_tr: torch.Tensor, ZN_tr: torch.Tensor, R_tr: torch.Tensor,
    Z_ho: torch.Tensor, ZN_ho: torch.Tensor, R_ho: torch.Tensor,
    ridge: float = 1e-4,
):
    return linear_closure_metrics_fn(
        lambda s0, s1: Z_tr[s0:s1], lambda s0, s1: ZN_tr[s0:s1],
        Z_tr.shape[0], Z_tr.shape[1], ZN_tr.shape[1], R_tr,
        Z_ho, ZN_ho, R_ho, ridge=ridge,
    )


@torch.no_grad()
def run_rand_closure(args: Args):
    O, A, R, ON = load_100k()
    Oh, Ah, Rh, ONh = get_heldout_2k()
    N = O.shape[0]
    u_ref, a_ref, oa_ref = build_row_ref(O, A)
    d_oa_r, d_o_r, d_a_r, an_r = measure_dist_to_rows(Oh, Ah, u_ref, a_ref, oa_ref)
    print(f"=== HELD-OUT RANDOM-ROW DISTANCE REF (2k fresh random rows vs 10k subsample of 100k) ===", flush=True)
    print(f"  fresh_random: d_oa={d_oa_r:.3f} | d_o={d_o_r:.3f} | d_a_at_o={d_a_r:.3f} | ||a||_2={an_r:.3f} (corner=2.449)", flush=True)

    print("\n=== LINEAR CLOSURE ERROR FOR RANDOM FEATURES (d = 128, 512, 2048; train 100k / held-out 2k) ===", flush=True)
    for d in (128, 512, 2048):
        fo = PlaceholderFeatures(d, False, args.seed)
        Zo_ho = fo.phi(Oh); ZNo_ho = fo.phi(ONh)
        cf_tr, cf_ho, cp_tr, cp_ho = linear_closure_metrics_fn(
            lambda s0, s1: fo.phi(O[s0:s1]), lambda s0, s1: fo.phi(ON[s0:s1]),
            N, d, d, R, Zo_ho, ZNo_ho, Rh,
        )
        print(f"  rand phi(o)    d={d:4d}: clos_feat tr/ho = {cf_tr:.4f} / {cf_ho:.4f} | clos_pay tr/ho = {cp_tr:.4f} / {cp_ho:.4f}", flush=True)

        fq = PlaceholderQFeatures(d, args.seed)
        Zq_ho = fq.psi(Oh, Ah)
        cf_so_tr, cf_so_ho, cp_q_tr, cp_q_ho = linear_closure_metrics_fn(
            lambda s0, s1: fq.psi(O[s0:s1], A[s0:s1]), lambda s0, s1: fo.phi(ON[s0:s1]),
            N, d, d, R, Zq_ho, ZNo_ho, Rh,
        )
        Zqn0_ho = fq.psi(ONh, torch.zeros_like(Ah))
        cf_q0_tr, cf_q0_ho, _, _ = linear_closure_metrics_fn(
            lambda s0, s1: fq.psi(O[s0:s1], A[s0:s1]), lambda s0, s1: fq.psi(ON[s0:s1], torch.zeros_like(A[s0:s1])),
            N, d, d, R, Zq_ho, Zqn0_ho, Rh,
        )
        print(
            f"  rand psi(o,a)  d={d:4d}: clos_next_phi(o') tr/ho = {cf_so_tr:.4f} / {cf_so_ho:.4f} | "
            f"clos_next_psi(o',0) tr/ho = {cf_q0_tr:.4f} / {cf_q0_ho:.4f} | clos_pay tr/ho = {cp_q_tr:.4f} / {cp_q_ho:.4f}",
            flush=True,
        )


# ----------------------------------------------------------------------
# Differentiable projected BB/backtracking act solver for ANY PyTorch scalar fn f(o, a)
# ----------------------------------------------------------------------
def solve_best_action_fn(o: torch.Tensor, a_hint: torch.Tensor, score_fn, n_starts: int = 14, n_steps: int = 10, base_starts=None):
    """Deterministic multi-start projected ascent on [-1,1]^6 for any differentiable score_fn(o_exp, a) -> (E, S)."""
    E = o.shape[0]
    if base_starts is None:
        base_starts = build_deterministic_starts_flat(n_starts)
    a = base_starts[None, :, :].expand(E, n_starts, 6).clone()
    if n_starts >= 2:
        a[:, 1, :] = a_hint
    o_exp = o[:, None, :].expand(E, n_starts, 17)

    def val_grad(a_in):
        a_v = a_in.detach().requires_grad_(True)
        with torch.enable_grad():
            v = score_fn(o_exp, a_v)
            g = torch.autograd.grad(v.sum(), a_v)[0]
        return v.detach(), g.detach()

    F, g = val_grad(a)
    gn = g.abs().amax(dim=-1).clamp(min=1e-6)
    alpha = 0.5 / gn
    for _ in range(n_steps):
        a_cand = (a + alpha[:, :, None] * g).clamp(-1.0, 1.0)
        F_c, g_c = val_grad(a_cand)
        imp = F_c > F
        da = a_cand - a; dg = g_c - g
        da2 = (da * da).sum(dim=-1); dadg = -(da * dg).sum(dim=-1)
        bb = torch.where(dadg > 1e-12, da2 / dadg.clamp(min=1e-12), alpha * 1.5).clamp(min=1e-5, max=1e3)
        alpha = torch.where(imp, bb, alpha * 0.25)
        a = torch.where(imp[:, :, None], a_cand, a)
        F = torch.where(imp, F_c, F)
        g = torch.where(imp[:, :, None], g_c, g)
    bi = F.argmax(dim=1)
    ei = torch.arange(E, device=DEV)
    return a[ei, bi], F[ei, bi]


def make_k1_predict_fn(bel_ckpt: dict, E: int):
    """Differentiable batched K=1 1-step (r_hat, o_next_hat) for E eval lives (cycling 8 trained nets)."""
    idx = [i % bel_ckpt["m"].shape[0] for i in range(E)]
    m_e = bel_ckpt["m"][idx].to(DEV)
    s_e = torch.sqrt(bel_ckpt["v_obs"][idx].to(DEV)).to(F32)
    W0 = m_e[:, :18 * 24].view(E, 18, 24)
    W1 = m_e[:, 18 * 24:18 * 24 + 64 * 24].view(E, 64, 24)
    W2 = m_e[:, 18 * 24 + 64 * 24:].view(E, 18, 64)

    def pred(o_exp: torch.Tensor, a: torch.Tensor):
        # o_exp: (E, S, 17), a: (E, S, 6)
        x = make_fact_input(o_exp, a, "arcsinh")
        y = (torch.bmm(x, W0.transpose(1, 2)) + torch.bmm(torch.tanh(torch.bmm(x, W1.transpose(1, 2))), W2.transpose(1, 2)) / 8.0) * s_e[:, None, :]
        return y[:, :, 17], o_exp + y[:, :, :17]
    return pred


def eval_learnt_rollout(n_eps: int, act_fn, u_ref, a_ref, oa_ref, label: str):
    """Run n_eps frozen greedy episodes (seeds 101..100+n_eps) and report returns + distance to 100k rows."""
    envs = make_mujoco_vector_env("HalfCheetah-v4", n_eps, num_threads=2)
    obs_np, _ = envs.reset(seed=[101 + i for i in range(n_eps)])
    o_cur = torch.as_tensor(obs_np, device=DEV, dtype=F32)
    a_prev = torch.zeros(n_eps, 6, device=DEV, dtype=F32)
    ret = np.zeros(n_eps, dtype=np.float64)
    bnd = 0.0
    acts_rec = np.empty((1000, n_eps, 6), dtype=np.float32)
    samp_o, samp_a = [], []
    for t in range(1000):
        a_t = act_fn(o_cur, a_prev)
        a_np = a_t.detach().cpu().numpy()
        acts_rec[t] = a_np
        bnd += float((np.abs(a_np) > 0.99).mean())
        if t % 5 == 0:
            samp_o.append(o_cur.detach()); samp_a.append(a_t.detach())
        obs_np, rew_np, _, _, _ = envs.step(a_np)
        ret += rew_np
        o_cur = torch.as_tensor(obs_np, device=DEV, dtype=F32)
        a_prev = a_t.detach()
    envs.close()
    spr = float(acts_rec.std(axis=0).mean())
    d_oa, d_o, d_a, an = measure_dist_to_rows(torch.cat(samp_o, 0), torch.cat(samp_a, 0), u_ref, a_ref, oa_ref)
    print(
        f"  {label:28s}: {fmt_ret(ret)} | bnd={100*bnd/1000:4.1f}% spr={spr:.3f} ||a||={an:.2f} | "
        f"d_oa={d_oa:.3f} d_o={d_o:.3f} d_a@o={d_a:.3f}",
        flush=True,
    )
    return ret


@torch.no_grad()
def eval_true_body_rollout(n_eps: int, next_worth_fn, u_ref, a_ref, oa_ref, label: str):
    """Measurement-only n_eps frozen greedy rollouts with TRUE 1-step MuJoCo physics (32 rand + 13 fixed + a_prev)."""
    raw_env = gym.make("HalfCheetah-v4").unwrapped
    rng = np.random.default_rng(777)
    probe_base = np.vstack([np.zeros((1, 6), np.float32), np.eye(6, dtype=np.float32), -np.eye(6, dtype=np.float32)])
    rets, bnds, sprs = [], [], []
    samp_o, samp_a = [], []
    for i in range(n_eps):
        o_s, _ = raw_env.reset(seed=101 + i)
        a_prev = np.zeros(6, dtype=np.float32)
        tot = 0.0
        acts_ep = np.empty((1000, 6), dtype=np.float32)
        for t in range(1000):
            qp, qv = raw_env.data.qpos.copy(), raw_env.data.qvel.copy()
            cands = np.vstack([a_prev[None, :], probe_base, rng.uniform(-1.0, 1.0, size=(32, 6)).astype(np.float32)])
            nA = len(cands)
            o_ns = np.empty((nA, 17), np.float32)
            rs = np.empty(nA, np.float32)
            for k in range(nA):
                o_ns[k], rs[k] = true_step_from_state(raw_env, qp, qv, cands[k])
            on_t = torch.as_tensor(o_ns, device=DEV, dtype=F32)
            ah_t = torch.as_tensor(cands, device=DEV, dtype=F32)
            vn = next_worth_fn(on_t, ah_t).detach().cpu().numpy()
            bk = int(np.argmax(rs + vn))
            a_ch = cands[bk]
            if t % 5 == 0:
                samp_o.append(o_s.astype(np.float32).copy()); samp_a.append(a_ch.copy())
            raw_env.set_state(qp, qv)
            o_s, r_real, _, _, _ = raw_env.step(a_ch)
            tot += float(r_real)
            a_prev = a_ch
            acts_ep[t] = a_ch
        rets.append(tot)
        bnds.append(float((np.abs(acts_ep) > 0.99).mean()))
        sprs.append(float(acts_ep.std(axis=0).mean()))
    raw_env.close()
    ret_arr = np.array(rets)
    d_oa, d_o, d_a, an = measure_dist_to_rows(
        torch.as_tensor(np.array(samp_o), device=DEV, dtype=F32),
        torch.as_tensor(np.array(samp_a), device=DEV, dtype=F32),
        u_ref, a_ref, oa_ref,
    )
    print(
        f"  {label:28s}: {fmt_ret(ret_arr)} | bnd={100*np.mean(bnds):4.1f}% spr={np.mean(sprs):.3f} ||a||={an:.2f} | "
        f"d_oa={d_oa:.3f} d_o={d_o:.3f} d_a@o={d_a:.3f}",
        flush=True,
    )
    return ret_arr


class SmallMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)[..., 0]


def run_arm_a1_past(args: Args):
    """Arm (a1): small MLP h_net(o) for past-acts average-pay worth, trained on lived landings only."""
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    O, A, R, ON = load_100k()
    Oh, Ah, Rh, ONh = get_heldout_2k()
    N = O.shape[0]; std_r = float(R.std().item())
    R32 = R.to(F32)
    bel_ckpt = torch.load(BEL_PATH, map_location="cpu", weights_only=True)
    u_ref, a_ref, oa_ref = build_row_ref(O, A)

    h_net = SmallMLP(17, 128).to(DEV)
    h_tgt = SmallMLP(17, 128).to(DEV)
    h_tgt.load_state_dict(h_net.state_dict())
    rho = torch.tensor(float(R32.mean().item()), device=DEV)
    opt = torch.optim.Adam(h_net.parameters(), lr=args.lr)

    print(f"=== ARM (a1): SMALL MLP h_net(o) PAST-ACTS AVERAGE-PAY (100k lived rows, {args.steps} steps) ===", flush=True)
    for st in range(1, args.steps + 1):
        idx = torch.randint(0, N, (args.batch_size,), device=DEV)
        u_c = torch.asinh(O[idx]); u_n = torch.asinh(ON[idx]); r_b = R32[idx]
        with torch.no_grad():
            hn_t = h_tgt(u_n)
            hc_t = h_tgt(u_c)
            # Gauge: center h_tgt on batch so mean(h) stays ~0, update rho by EMA of (r + hn - hc)
            rho = 0.995 * rho + 0.005 * (r_b + hn_t - hc_t).mean()
            y = r_b - rho + (hn_t - hc_t.mean())
        h_pred = h_net(u_c)
        # Keep gauge mean(h)=0 via tiny centering of target; pure MSE on Bellman residual
        loss = ((h_pred - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for p, pt in zip(h_net.parameters(), h_tgt.parameters()):
                pt.lerp_(p, 0.005)
        if st in (2000, 6000, args.steps):
            with torch.no_grad():
                hc_all = h_net(torch.asinh(O)); hn_all = h_net(torch.asinh(ON))
                res_tr = float(((R32 + hn_all - rho - hc_all) ** 2).mean().sqrt().item())
                hc_ho = h_net(torch.asinh(Oh)); hn_ho = h_net(torch.asinh(ONh))
                res_ho = float(((Rh.to(F32) + hn_ho - rho - hc_ho) ** 2).mean().sqrt().item())
                span_h = float((hc_all.max() - hc_all.min()).item())
                print(f"  step {st:5d} ({time.perf_counter()-t0:4.1f}s): rho={rho.item():+.4f} span(h)={span_h:5.2f} res tr/ho={res_tr:.4f}/{res_ho:.4f} ({res_ho/std_r:.2f}sr)", flush=True)

    # Evaluate 16 eps learnt K=1 facts and 10 eps true 1-step body!
    h_net.eval()
    pred_k1 = make_k1_predict_fn(bel_ckpt, args.n_eval_learnt)
    bs14 = build_deterministic_starts_flat(14)

    def score_k1(o_exp, a):
        r_h, o_nh = pred_k1(o_exp, a)
        return r_h + h_net(torch.asinh(o_nh))

    eval_learnt_rollout(
        args.n_eval_learnt,
        lambda o, ap: solve_best_action_fn(o, ap, score_k1, 14, 10, bs14)[0],
        u_ref, a_ref, oa_ref, "(a1) h_net + learnt K=1",
    )
    eval_true_body_rollout(
        args.n_eval_true,
        lambda on, ah: h_net(torch.asinh(on)),
        u_ref, a_ref, oa_ref, "(a1) h_net + TRUE 1-step",
    )
    print(f"DONE arm_a1_past in {time.perf_counter()-t0:.1f}s", flush=True)


def run_arm_a2_now(args: Args):
    """Arm (a2): small MLP Q_net(o, a) for present-way average-pay worth (lived landings only, NO penalty/clip)."""
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    O, A, R, ON = load_100k()
    Oh, Ah, Rh, ONh = get_heldout_2k()
    N = O.shape[0]; std_r = float(R.std().item())
    R32 = R.to(F32)
    bel_ckpt = torch.load(BEL_PATH, map_location="cpu", weights_only=True)
    u_ref, a_ref, oa_ref = build_row_ref(O, A)

    q_net = SmallMLP(23, 128).to(DEV)
    q_tgt = SmallMLP(23, 128).to(DEV)
    q_tgt.load_state_dict(q_net.state_dict())
    rho = torch.tensor(float(R32.mean().item()), device=DEV)
    opt = torch.optim.Adam(q_net.parameters(), lr=args.lr)
    bs8 = build_deterministic_starts_flat(8)
    bs14 = build_deterministic_starts_flat(14)

    def q_score_tgt(o_exp, a):
        return q_tgt(torch.cat([torch.asinh(o_exp), a], dim=-1))

    def q_score_cur(o_exp, a):
        return q_net(torch.cat([torch.asinh(o_exp), a], dim=-1))

    print(f"=== ARM (a2): SMALL MLP Q_net(o,a) PRESENT-WAY AVERAGE-PAY (100k lived rows, NO penalty, {args.steps} steps) ===", flush=True)
    for st in range(1, args.steps + 1):
        idx = torch.randint(0, N, (args.batch_size,), device=DEV)
        o_c = O[idx]; a_c = A[idx]; o_n = ON[idx]; r_b = R32[idx]
        # Exact greedy a*(o_n) under q_tgt via 8x5 projected ascent (lived landings ONLY!)
        _, qn_max = solve_best_action_fn(o_n, a_c, q_score_tgt, 8, 5, bs8)
        with torch.no_grad():
            qc_t = q_tgt(torch.cat([torch.asinh(o_c), a_c], dim=-1))
            rho = 0.995 * rho + 0.005 * (r_b + qn_max - qc_t).mean()
            y = r_b - rho + (qn_max - qc_t.mean())
        q_pred = q_net(torch.cat([torch.asinh(o_c), a_c], dim=-1))
        loss = ((q_pred - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for p, pt in zip(q_net.parameters(), q_tgt.parameters()):
                pt.lerp_(p, 0.005)
        if st in (1000, 3000, 6000, args.steps):
            # Evaluate exact Bellman residual on 2,000 held-out rows
            an_ho, qn_ho = solve_best_action_fn(ONh, Ah, q_score_cur, 8, 5, bs8)
            with torch.no_grad():
                qc_ho = q_net(torch.cat([torch.asinh(Oh), Ah], dim=-1))
                res_ho = float(((Rh.to(F32) + qn_ho - rho - qc_ho) ** 2).mean().sqrt().item())
                span_q = float((qc_ho.max() - qc_ho.min()).item())
                bnd_pi = float((an_ho.abs() > 0.99).float().mean().item())
                print(
                    f"  step {st:5d} ({time.perf_counter()-t0:4.1f}s): rho={rho.item():+7.3f} span(Q)={span_q:6.2f} "
                    f"res_ho={res_ho:.4f}({res_ho/std_r:.2f}sr) bnd_a*={100*bnd_pi:4.1f}%",
                    flush=True,
                )
            if not math.isfinite(res_ho) or res_ho > 1e5:
                print("  DIVERGED — stopping training early!", flush=True)
                break

    q_net.eval()
    eval_learnt_rollout(
        args.n_eval_learnt,
        lambda o, ap: solve_best_action_fn(o, ap, q_score_cur, 14, 10, bs14)[0],
        u_ref, a_ref, oa_ref, "(a2) Q_net direct argmaxQ",
    )
    # Also Q_net + learnt K=1 facts (1-step lookahead using 64 rand + 13 fixed + a_prev)
    pred_k1 = make_k1_predict_fn(bel_ckpt, args.n_eval_learnt)
    rng_ev = np.random.default_rng(777)
    probe_t = torch.as_tensor(
        np.vstack([np.zeros((1, 6), np.float32), np.eye(6, dtype=np.float32), -np.eye(6, dtype=np.float32)]),
        device=DEV, dtype=F32,
    )

    def act_a2_k1(o_c, ap):
        E = o_c.shape[0]
        ra = torch.as_tensor(rng_ev.uniform(-1.0, 1.0, size=(E, 64, 6)).astype(np.float32), device=DEV, dtype=F32)
        cands = torch.cat([ap[:, None, :], probe_t[None].expand(E, 13, 6), ra], dim=1)
        S = cands.shape[1]
        with torch.no_grad():
            r_h, o_nh = pred_k1(o_c[:, None, :].expand(E, S, 17), cands)
        _, v_nh = solve_best_action_fn(o_nh.reshape(E * S, 17), cands.reshape(E * S, 6), q_score_cur, 8, 5, bs8)
        bk = (r_h + v_nh.view(E, S)).argmax(dim=1)
        return cands[torch.arange(E, device=DEV), bk]

    eval_learnt_rollout(args.n_eval_learnt, act_a2_k1, u_ref, a_ref, oa_ref, "(a2) Q_net + learnt K=1")
    eval_true_body_rollout(
        args.n_eval_true,
        lambda on, ah: solve_best_action_fn(on, ah, q_score_cur, 8, 5, bs8)[1],
        u_ref, a_ref, oa_ref, "(a2) Q_net + TRUE 1-step",
    )
    print(f"DONE arm_a2_now in {time.perf_counter()-t0:.1f}s", flush=True)


class ClosureTrunk(nn.Module):
    """Shared feature trunk forecasting pay, landing, AND its own next features linearly!"""

    def __init__(self, in_dim: int, d_feat: int, has_action_in: bool):
        super().__init__()
        self.has_action_in = has_action_in
        self.enc = nn.Sequential(
            nn.Linear(in_dim, d_feat), nn.LayerNorm(d_feat), nn.SiLU(),
            nn.Linear(d_feat, d_feat), nn.LayerNorm(d_feat),
        )
        # Linear heads for (pay, Delta o) from [z, a] (if state trunk) or z (if state-action trunk)
        fact_in = d_feat if has_action_in else (d_feat + 6)
        self.head_r = nn.Linear(fact_in, 1)
        self.head_do = nn.Linear(fact_in, 17)
        # Linear self-closure head predicting next features z' from z (exact linear Markov closure!)
        self.head_next = nn.Linear(d_feat, d_feat)

    def feat(self, x):
        return self.enc(x)


def run_arm_b_trunk(args: Args):
    """Arm (b): Shared closure trunks (b_past on o, b_now on (o,a)) with exact linear (131) & pos_avg reads."""
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    O, A, R, ON = load_100k()
    Oh, Ah, Rh, ONh = get_heldout_2k()
    N = O.shape[0]; std_r = float(R.std().item()); d = args.d_trunk
    R32 = R.to(F32)
    DO = ON - O
    do_std = DO.std(dim=0).clamp(min=1e-6)
    r_std = R32.std().clamp(min=1e-6)
    bel_ckpt = torch.load(BEL_PATH, map_location="cpu", weights_only=True)
    u_ref, a_ref, oa_ref = build_row_ref(O, A)
    bs14 = build_deterministic_starts_flat(14)
    bs8 = build_deterministic_starts_flat(8)

    # ------------------------------------------------------------------
    # (b1) STATE CLOSURE TRUNK f(o) -> linear (131) past-acts worth h(o) = w' f(o)
    # ------------------------------------------------------------------
    print(f"=== ARM (b1): SHARED STATE CLOSURE TRUNK f(o) d={d} + LINEAR (131) WORTH ===", flush=True)
    tr_o = ClosureTrunk(17, d, has_action_in=False).to(DEV)
    opt_o = torch.optim.Adam(tr_o.parameters(), lr=1e-3)
    for st in range(1, args.steps + 1):
        idx = torch.randint(0, N, (args.batch_size,), device=DEV)
        u_c = torch.asinh(O[idx]); u_n = torch.asinh(ON[idx]); a_b = A[idx]
        z_c = tr_o.feat(u_c)
        z_n = tr_o.feat(u_n)
        za = torch.cat([z_c, a_b], dim=-1)
        r_hat = tr_o.head_r(za)[..., 0]
        do_hat = tr_o.head_do(za)
        zn_hat = tr_o.head_next(z_c)
        l_r = ((r_hat - R32[idx]) / r_std).pow(2).mean()
        l_do = ((do_hat - DO[idx]) / do_std[None, :]).pow(2).mean()
        # Predict next features linearly (differentiate through both z_c and z_n; LayerNorm prevents collapse!)
        l_cl = (zn_hat - z_n).pow(2).mean()
        loss = l_r + l_do + l_cl
        opt_o.zero_grad(); loss.backward(); opt_o.step()
    tr_o.eval()

    with torch.no_grad():
        Z_tr = tr_o.feat(torch.asinh(O)); ZN_tr = tr_o.feat(torch.asinh(ON))
        Z_ho = tr_o.feat(torch.asinh(Oh)); ZN_ho = tr_o.feat(torch.asinh(ONh))
        cf_tr, cf_ho, cp_tr, cp_ho = linear_closure_metrics(Z_tr, ZN_tr, R, Z_ho, ZN_ho, Rh)
        # Held-out trunk fact accuracy
        zah = torch.cat([Z_ho, Ah], dim=-1)
        ho_r_mse = float((((tr_o.head_r(zah)[..., 0] - Rh.to(F32)) ** 2).mean() / Rh.to(F32).var()).item())
        ho_do_mse = float((((tr_o.head_do(zah) - (ONh - Oh)) ** 2).mean(dim=0) / (ONh - Oh).var(dim=0)).mean().item())
        # Exact (131) linear worth solve on ALL 100k rows!
        D_m = d + 1
        M_o = torch.zeros(D_m, D_m, device=DEV, dtype=F64)
        M_o[torch.arange(1, D_m, device=DEV), torch.arange(1, D_m, device=DEV)] = 1.0
        b_o = torch.zeros(D_m, device=DEV, dtype=F64)
        for s0 in range(0, N, 8192):
            s1 = min(N, s0 + 8192)
            ones = torch.ones(s1 - s0, 1, device=DEV, dtype=F64)
            p = torch.cat([ones, Z_tr[s0:s1].to(F64)], dim=1)
            df = torch.cat([ones, (Z_tr[s0:s1] - ZN_tr[s0:s1]).to(F64)], dim=1)
            M_o += p.T @ df; b_o += p.T @ R[s0:s1]
        th_o = torch.linalg.solve(M_o.cpu(), b_o.cpu())
        rho_o = float(th_o[0].item()); w_o64 = th_o[1:].to(DEV); w_o32 = w_o64.to(F32)
        res_tr = float(((R + ZN_tr.to(F64) @ w_o64 - rho_o - Z_tr.to(F64) @ w_o64) ** 2).mean().sqrt().item())
        res_ho = float(((Rh + ZN_ho.to(F64) @ w_o64 - rho_o - Z_ho.to(F64) @ w_o64) ** 2).mean().sqrt().item())
        smin_o = float(torch.linalg.svdvals(M_o.cpu())[-1].item())
        print(
            f"  (b1) trunk f(o) ({time.perf_counter()-t0:.1f}s): clos_feat tr/ho={cf_tr:.4f}/{cf_ho:.4f} clos_pay={cp_tr:.4f}/{cp_ho:.4f} | "
            f"trunk_fact ho L_err/L0: do={ho_do_mse:.4f} pay={ho_r_mse:.4f} | "
            f"(131) rho={rho_o:+.4f} ||w||={w_o64.norm().item():.2f} min_s={smin_o:.1f} res tr/ho={res_tr:.4f}/{res_ho:.4f} ({res_ho/std_r:.2f}sr)",
            flush=True,
        )

    # Eval (b1): trunk's own facts, K=1 learnt facts, and true 1-step body
    def score_b1_own(o_exp, a):
        z = tr_o.feat(torch.asinh(o_exp))
        za = torch.cat([z, a], dim=-1)
        r_h = tr_o.head_r(za)[..., 0]
        on_h = o_exp + tr_o.head_do(za)
        return r_h + (tr_o.feat(torch.asinh(on_h)) * w_o32).sum(dim=-1)

    pred_k1 = make_k1_predict_fn(bel_ckpt, args.n_eval_learnt)
    def score_b1_k1(o_exp, a):
        r_h, on_h = pred_k1(o_exp, a)
        return r_h + (tr_o.feat(torch.asinh(on_h)) * w_o32).sum(dim=-1)

    eval_learnt_rollout(args.n_eval_learnt, lambda o, ap: solve_best_action_fn(o, ap, score_b1_own, 14, 10, bs14)[0], u_ref, a_ref, oa_ref, "(b1) trunk_o + own facts")
    eval_learnt_rollout(args.n_eval_learnt, lambda o, ap: solve_best_action_fn(o, ap, score_b1_k1, 14, 10, bs14)[0], u_ref, a_ref, oa_ref, "(b1) trunk_o + learnt K=1")
    eval_true_body_rollout(args.n_eval_true, lambda on, ah: (tr_o.feat(torch.asinh(on)) * w_o32).sum(dim=-1), u_ref, a_ref, oa_ref, "(b1) trunk_o + TRUE 1-step")

    # ------------------------------------------------------------------
    # (b2) STATE-ACTION CLOSURE TRUNK g(o,a) -> linear signed PI AND Astra pos_avg Q(o,a)
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    print(f"\n=== ARM (b2): SHARED STATE-ACTION CLOSURE TRUNK g(o,a) d={d} + LINEAR PRESENT-WAY WORTH ===", flush=True)
    tr_q = ClosureTrunk(23, d, has_action_in=True).to(DEV)
    opt_q = torch.optim.Adam(tr_q.parameters(), lr=1e-3)
    # Pair consecutive rows within the 100k dataset? No! Predict next feature at neutral a'=0 AND random a' (closure of next state!)
    # Better: predict g(o', a_next_rand) where a_next_rand is a fresh/next lived action, PLUS g(o', 0) -> forces linear closure of next state!
    for st in range(1, args.steps + 1):
        idx = torch.randint(0, N, (args.batch_size,), device=DEV)
        x_c = torch.cat([torch.asinh(O[idx]), A[idx]], dim=-1)
        x_n0 = torch.cat([torch.asinh(ON[idx]), torch.zeros_like(A[idx])], dim=-1)
        z_c = tr_q.feat(x_c)
        z_n0 = tr_q.feat(x_n0)
        r_hat = tr_q.head_r(z_c)[..., 0]
        do_hat = tr_q.head_do(z_c)
        zn_hat = tr_q.head_next(z_c)
        l_r = ((r_hat - R32[idx]) / r_std).pow(2).mean()
        l_do = ((do_hat - DO[idx]) / do_std[None, :]).pow(2).mean()
        l_cl = (zn_hat - z_n0).pow(2).mean()
        loss = l_r + l_do + l_cl
        opt_q.zero_grad(); loss.backward(); opt_q.step()
    tr_q.eval()

    with torch.no_grad():
        Zq_tr = tr_q.feat(torch.cat([torch.asinh(O), A], dim=-1))
        Zqn0_tr = tr_q.feat(torch.cat([torch.asinh(ON), torch.zeros_like(A)], dim=-1))
        Zq_ho = tr_q.feat(torch.cat([torch.asinh(Oh), Ah], dim=-1))
        Zqn0_ho = tr_q.feat(torch.cat([torch.asinh(ONh), torch.zeros_like(Ah)], dim=-1))
        cf_tr, cf_ho, cp_tr, cp_ho = linear_closure_metrics(Zq_tr, Zqn0_tr, R, Zq_ho, Zqn0_ho, Rh)
        print(f"  (b2) trunk g(o,a) ({time.perf_counter()-t1:.1f}s): clos_next_g(o',0) tr/ho={cf_tr:.4f}/{cf_ho:.4f} | clos_pay={cp_tr:.4f}/{cp_ho:.4f}", flush=True)

    # Exact full-100k Signed Present-Way PI on learnt trunk features g(o,a) (12 iters)
    D_m = d + 1
    A_s = torch.zeros(D_m, D_m, device=DEV, dtype=F64)
    A_s[torch.arange(1, D_m, device=DEV), torch.arange(1, D_m, device=DEV)] = 1.0
    b_s = torch.zeros(D_m, device=DEV, dtype=F64)
    with torch.no_grad():
        for s0 in range(0, N, 8192):
            s1 = min(N, s0 + 8192)
            p = torch.cat([torch.ones(s1 - s0, 1, device=DEV, dtype=F64), Zq_tr[s0:s1].to(F64)], dim=1)
            A_s += p.T @ p; b_s += p.T @ R[s0:s1]
    A_s_cpu = A_s.cpu(); b_s_cpu = b_s.cpu()

    a_star = torch.zeros(N, 6, device=DEV, dtype=F32)
    w_q32 = torch.zeros(d, device=DEV, dtype=F32)
    w_q64 = torch.zeros(d, device=DEV, dtype=F64)
    rho_q = 0.0

    def q_trunk_score(o_exp, a):
        z = tr_q.feat(torch.cat([torch.asinh(o_exp), a], dim=-1))
        return (z * w_q32).sum(dim=-1)

    for it in range(12):
        B_s = torch.zeros(D_m, D_m, device=DEV, dtype=F64)
        da_sum = 0.0
        a_new = torch.empty_like(a_star)
        for s0 in range(0, N, 4096):
            s1 = min(N, s0 + 4096)
            an = a_star[s0:s1] if it == 0 else solve_best_action_fn(ON[s0:s1], a_star[s0:s1], q_trunk_score, 8, 5, bs8)[0]
            a_new[s0:s1] = an
            da_sum += float((an - a_star[s0:s1]).norm(dim=1).sum().item())
            with torch.no_grad():
                p = torch.cat([torch.ones(s1 - s0, 1, device=DEV, dtype=F64), Zq_tr[s0:s1].to(F64)], dim=1)
                zn = tr_q.feat(torch.cat([torch.asinh(ON[s0:s1]), an], dim=-1)).to(F64)
                qn = torch.cat([torch.zeros(s1 - s0, 1, device=DEV, dtype=F64), zn], dim=1)
                B_s += p.T @ qn
        a_star = a_new
        M_cpu = A_s_cpu - B_s.cpu()
        th_q, info = torch.linalg.solve_ex(M_cpu, b_s_cpu[:, None])
        th_q = th_q[:, 0] if int(info.item()) == 0 else torch.linalg.lstsq(M_cpu, b_s_cpu[:, None]).solution[:, 0]
        rho_q = float(th_q[0].item()); w_q64 = th_q[1:].to(DEV); w_q32 = w_q64.to(F32)
        if it in (0, 1, 4, 11) or da_sum / N < 1e-3:
            with torch.no_grad():
                zn_all = torch.cat([tr_q.feat(torch.cat([torch.asinh(ON[s0:s0+8192]), a_star[s0:s0+8192]], dim=-1)) for s0 in range(0, N, 8192)], dim=0)
                res_q = float(((R + zn_all.to(F64) @ w_q64 - rho_q - Zq_tr.to(F64) @ w_q64) ** 2).mean().sqrt().item())
                smin_q = float(torch.linalg.svdvals(M_cpu)[-1].item())
                # Also measure closure error under the PRESENT WAY a_star!
                an_ho = solve_best_action_fn(ONh, Ah, q_trunk_score, 8, 5, bs8)[0]
                zn_ho = tr_q.feat(torch.cat([torch.asinh(ONh), an_ho], dim=-1))
                cf_now_tr, cf_now_ho, _, _ = linear_closure_metrics(Zq_tr, zn_all, R, Zq_ho, zn_ho, Rh)
                print(
                    f"    (b2 signed) PI {it+1:2d}: rho={rho_q:+7.3f} ||w||={w_q64.norm().item():6.2f} da={da_sum/N:.3f} "
                    f"res={res_q:.3f}({res_q/std_r:.2f}sr) min_s={smin_q:.2e} | clos_now tr/ho={cf_now_tr:.4f}/{cf_now_ho:.4f}",
                    flush=True,
                )
            if da_sum / N < 1e-3 and it >= 2:
                break

    rng_ev = np.random.default_rng(777)
    probe_t = torch.as_tensor(
        np.vstack([np.zeros((1, 6), np.float32), np.eye(6, dtype=np.float32), -np.eye(6, dtype=np.float32)]),
        device=DEV, dtype=F32,
    )

    def make_k1_lookahead_act(q_sc_fn):
        def _act(o_c, ap):
            E = o_c.shape[0]
            ra = torch.as_tensor(rng_ev.uniform(-1.0, 1.0, size=(E, 64, 6)).astype(np.float32), device=DEV, dtype=F32)
            cands = torch.cat([ap[:, None, :], probe_t[None].expand(E, 13, 6), ra], dim=1)
            S = cands.shape[1]
            with torch.no_grad():
                r_h, o_nh = pred_k1(o_c[:, None, :].expand(E, S, 17), cands)
            _, v_nh = solve_best_action_fn(o_nh.reshape(E * S, 17), cands.reshape(E * S, 6), q_sc_fn, 8, 5, bs8)
            bk = (r_h + v_nh.view(E, S)).argmax(dim=1)
            return cands[torch.arange(E, device=DEV), bk]
        return _act

    eval_learnt_rollout(args.n_eval_learnt, lambda o, ap: solve_best_action_fn(o, ap, q_trunk_score, 14, 10, bs14)[0], u_ref, a_ref, oa_ref, "(b2) trunk_q signed direct")
    eval_learnt_rollout(args.n_eval_learnt, make_k1_lookahead_act(q_trunk_score), u_ref, a_ref, oa_ref, "(b2) trunk_q signed + K=1")
    eval_true_body_rollout(args.n_eval_true, lambda on, ah: solve_best_action_fn(on, ah, q_trunk_score, 8, 5, bs8)[1], u_ref, a_ref, oa_ref, "(b2) trunk_q signed + TRUE")

    # Also Astra positive-averaging read b = softmax(g(o,a)) on the SAME learnt closure trunk (zero ridge)!
    with torch.no_grad():
        B_tr = torch.softmax(Zq_tr, dim=-1).to(F64)
        n_v = B_tr.sum(dim=0); inv_n = 1.0 / n_v
        r_D = (B_tr.T @ R / n_v).cpu()
        lam_p = float((B_tr * inv_n[None, :]).min(dim=1).values.sum().item())
    a_p = torch.zeros(N, 6, device=DEV, dtype=F32)
    u_p32 = torch.zeros(d, device=DEV, dtype=F32)
    u_p64 = torch.zeros(d, device=DEV, dtype=F64)
    eye_d = torch.eye(d, dtype=F64)

    def q_pos_trunk_score(o_exp, a):
        b = torch.softmax(tr_q.feat(torch.cat([torch.asinh(o_exp), a], dim=-1)), dim=-1)
        return (b * u_p32).sum(dim=-1)

    for it in range(12):
        XY = torch.zeros(d, d, device=DEV, dtype=F64)
        da_p = 0.0
        a_np = torch.empty_like(a_p)
        for s0 in range(0, N, 4096):
            s1 = min(N, s0 + 4096)
            an = a_p[s0:s1] if it == 0 else solve_best_action_fn(ON[s0:s1], a_p[s0:s1], q_pos_trunk_score, 8, 5, bs8)[0]
            a_np[s0:s1] = an; da_p += float((an - a_p[s0:s1]).norm(dim=1).sum().item())
            with torch.no_grad():
                Yb = torch.softmax(tr_q.feat(torch.cat([torch.asinh(ON[s0:s1]), an], dim=-1)), dim=-1).to(F64)
                XY += B_tr[s0:s1].T @ Yb
        a_p = a_np
        K_m = (XY * inv_n[:, None]).cpu()
        Mp = eye_d - K_m; Mp[:, 0] = 1.0
        sol = torch.linalg.solve(Mp, r_D)
        rho_p = float(sol[0].item()); u_cpu = sol.clone(); u_cpu[0] = 0.0
        u_p64 = u_cpu.to(DEV); u_p32 = u_p64.to(F32)
        if it in (1, 11) or da_p / N < 1e-3:
            with torch.no_grad():
                q_c = B_tr @ u_p64
                q_n = torch.cat([torch.softmax(tr_q.feat(torch.cat([torch.asinh(ON[s0:s0+8192]), a_p[s0:s0+8192]], dim=-1)), dim=-1).to(F64) @ u_p64 for s0 in range(0, N, 8192)])
                res_p = float(((R + q_n - rho_p - q_c) ** 2).mean().sqrt().item())
                tau_p = dobrushin_tau(K_m)
                print(
                    f"    (b2 pos_avg) PI {it+1:2d}: rho={rho_p:+.4f} span(u/Q)={float(u_p64.max()-u_p64.min()):.2f}/{float(q_c.max()-q_c.min()):.3f} "
                    f"da={da_p/N:.3f} res={res_p:.4f}({res_p/std_r:.2f}sr) tau={tau_p:.4f} lam={lam_p:.4f}",
                    flush=True,
                )
            if da_p / N < 1e-3 and it >= 2:
                break

    eval_learnt_rollout(args.n_eval_learnt, lambda o, ap: solve_best_action_fn(o, ap, q_pos_trunk_score, 14, 10, bs14)[0], u_ref, a_ref, oa_ref, "(b2) trunk_q pos_avg direct")
    eval_learnt_rollout(args.n_eval_learnt, make_k1_lookahead_act(q_pos_trunk_score), u_ref, a_ref, oa_ref, "(b2) trunk_q pos_avg + K=1")
    eval_true_body_rollout(args.n_eval_true, lambda on, ah: solve_best_action_fn(on, ah, q_pos_trunk_score, 8, 5, bs8)[1], u_ref, a_ref, oa_ref, "(b2) trunk_q pos_avg + TRUE")
    print(f"DONE arm_b_trunk in {time.perf_counter()-t0:.1f}s", flush=True)


def run_cand_control(args: Args):
    """25s matched-candidate control: evaluates a1 (h_net + K=1), b1 (trunk_o + own/K=1), and a2 (Q_net direct)
    on the EXACT SAME 46 in-support candidates (32 uniform rand + 13 fixed + a_prev) used by TRUE 1-step,
    isolating thin-corner continuous-argmax extrapolation (bnd 70-97%) from interior fact/worth error!
    """
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    O, A, R, ON = load_100k()
    N = O.shape[0]; R32 = R.to(F32); DO = ON - O
    do_std = DO.std(dim=0).clamp(min=1e-6); r_std = R32.std().clamp(min=1e-6)
    bel_ckpt = torch.load(BEL_PATH, map_location="cpu", weights_only=True)
    u_ref, a_ref, oa_ref = build_row_ref(O, A)
    pred_k1 = make_k1_predict_fn(bel_ckpt, args.n_eval_learnt)
    rng_ev = np.random.default_rng(777)
    probe_t = torch.as_tensor(
        np.vstack([np.zeros((1, 6), np.float32), np.eye(6, dtype=np.float32), -np.eye(6, dtype=np.float32)]),
        device=DEV, dtype=F32,
    )

    def make_cand46_act(score_fn):
        def _act(o_c, ap):
            E = o_c.shape[0]
            ra = torch.as_tensor(rng_ev.uniform(-1.0, 1.0, size=(E, 32, 6)).astype(np.float32), device=DEV, dtype=F32)
            cands = torch.cat([ap[:, None, :], probe_t[None].expand(E, 13, 6), ra], dim=1)  # exact 46 acts!
            with torch.no_grad():
                sc = score_fn(o_c[:, None, :].expand(E, 46, 17), cands)
            return cands[torch.arange(E, device=DEV), sc.argmax(dim=1)]
        return _act

    print("=== MATCHED-46-CANDIDATE CONTROL (ISOLATING CORNER EXTRAPOLATION VS INTERIOR MODEL ERROR) ===", flush=True)
    # 0. myopic + learnt K=1 on 46 candidates (vs -596.3 continuous, -133.2 TRUE 46-cand)
    eval_learnt_rollout(args.n_eval_learnt, make_cand46_act(lambda o_e, a: pred_k1(o_e, a)[0]), u_ref, a_ref, oa_ref, "myopic + K=1 (46-cand)")

    # 1. Exact replay of (a1) h_net(o) (seed=1, 12k steps -> 15s)
    torch.manual_seed(args.seed)
    h_net = SmallMLP(17, 128).to(DEV); h_tgt = SmallMLP(17, 128).to(DEV); h_tgt.load_state_dict(h_net.state_dict())
    rho = torch.tensor(float(R32.mean().item()), device=DEV); opt = torch.optim.Adam(h_net.parameters(), lr=args.lr)
    for _ in range(12000):
        idx = torch.randint(0, N, (args.batch_size,), device=DEV)
        u_c = torch.asinh(O[idx]); u_n = torch.asinh(ON[idx]); r_b = R32[idx]
        with torch.no_grad():
            hn_t = h_tgt(u_n); hc_t = h_tgt(u_c)
            rho = 0.995 * rho + 0.005 * (r_b + hn_t - hc_t).mean()
            y = r_b - rho + (hn_t - hc_t.mean())
        loss = ((h_net(u_c) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for p, pt in zip(h_net.parameters(), h_tgt.parameters()): pt.lerp_(p, 0.005)
    h_net.eval()
    eval_learnt_rollout(
        args.n_eval_learnt,
        make_cand46_act(lambda o_e, a: pred_k1(o_e, a)[0] + h_net(torch.asinh(pred_k1(o_e, a)[1]))),
        u_ref, a_ref, oa_ref, "(a1) h_net + K=1 (46-cand)",
    )

    # 2. Exact replay of (b1) trunk_o (seed=1, 12k steps -> 18s)
    torch.manual_seed(args.seed)
    tr_o = ClosureTrunk(17, args.d_trunk, has_action_in=False).to(DEV)
    opt_o = torch.optim.Adam(tr_o.parameters(), lr=1e-3)
    for _ in range(12000):
        idx = torch.randint(0, N, (args.batch_size,), device=DEV)
        z_c = tr_o.feat(torch.asinh(O[idx])); z_n = tr_o.feat(torch.asinh(ON[idx]))
        za = torch.cat([z_c, A[idx]], dim=-1)
        loss = ((tr_o.head_r(za)[..., 0] - R32[idx]) / r_std).pow(2).mean() + ((tr_o.head_do(za) - DO[idx]) / do_std[None, :]).pow(2).mean() + (tr_o.head_next(z_c) - z_n).pow(2).mean()
        opt_o.zero_grad(); loss.backward(); opt_o.step()
    tr_o.eval()
    with torch.no_grad():
        Z_tr = tr_o.feat(torch.asinh(O)); ZN_tr = tr_o.feat(torch.asinh(ON))
        D_m = args.d_trunk + 1; M_o = torch.zeros(D_m, D_m, device=DEV, dtype=F64)
        M_o[torch.arange(1, D_m, device=DEV), torch.arange(1, D_m, device=DEV)] = 1.0
        b_o = torch.zeros(D_m, device=DEV, dtype=F64)
        for s0 in range(0, N, 8192):
            s1 = min(N, s0 + 8192); ones = torch.ones(s1 - s0, 1, device=DEV, dtype=F64)
            p = torch.cat([ones, Z_tr[s0:s1].to(F64)], dim=1)
            df = torch.cat([ones, (Z_tr[s0:s1] - ZN_tr[s0:s1]).to(F64)], dim=1)
            M_o += p.T @ df; b_o += p.T @ R[s0:s1]
        w_o32 = torch.linalg.solve(M_o.cpu(), b_o.cpu())[1:].to(DEV, dtype=F32)
    eval_learnt_rollout(
        args.n_eval_learnt,
        make_cand46_act(lambda o_e, a: tr_o.head_r(torch.cat([tr_o.feat(torch.asinh(o_e)), a], -1))[..., 0] + (tr_o.feat(torch.asinh(o_e + tr_o.head_do(torch.cat([tr_o.feat(torch.asinh(o_e)), a], -1)))) * w_o32).sum(-1)),
        u_ref, a_ref, oa_ref, "(b1) trunk_o + own (46-cand)",
    )
    eval_learnt_rollout(
        args.n_eval_learnt,
        make_cand46_act(lambda o_e, a: pred_k1(o_e, a)[0] + (tr_o.feat(torch.asinh(pred_k1(o_e, a)[1])) * w_o32).sum(-1)),
        u_ref, a_ref, oa_ref, "(b1) trunk_o + K=1 (46-cand)",
    )
    print(f"DONE cand_control in {time.perf_counter()-t0:.1f}s", flush=True)


def run_b2_own_check(args: Args):
    """25s check: does (b2) trunk_q's OWN nonlinear fact head (clos_pay=0.025 vs K=1's 0.172!) rescue
    learnt-fact rollouts on (b2) trunk_q signed & myopic without any true physics?"""
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    O, A, R, ON = load_100k()
    Oh, Ah, Rh, ONh = get_heldout_2k()
    N = O.shape[0]; d = args.d_trunk; R32 = R.to(F32); DO = ON - O
    do_std = DO.std(dim=0).clamp(min=1e-6); r_std = R32.std().clamp(min=1e-6)
    u_ref, a_ref, oa_ref = build_row_ref(O, A)
    bs8 = build_deterministic_starts_flat(8); bs14 = build_deterministic_starts_flat(14)

    # Exact replay of (b2) trunk_q (seed=1, 12k steps -> 11s)
    tr_q = ClosureTrunk(23, d, has_action_in=True).to(DEV)
    opt_q = torch.optim.Adam(tr_q.parameters(), lr=1e-3)
    for _ in range(args.steps):
        idx = torch.randint(0, N, (args.batch_size,), device=DEV)
        z_c = tr_q.feat(torch.cat([torch.asinh(O[idx]), A[idx]], dim=-1))
        z_n0 = tr_q.feat(torch.cat([torch.asinh(ON[idx]), torch.zeros_like(A[idx])], dim=-1))
        loss = ((tr_q.head_r(z_c)[..., 0] - R32[idx]) / r_std).pow(2).mean() + ((tr_q.head_do(z_c) - DO[idx]) / do_std[None, :]).pow(2).mean() + (tr_q.head_next(z_c) - z_n0).pow(2).mean()
        opt_q.zero_grad(); loss.backward(); opt_q.step()
    tr_q.eval()
    with torch.no_grad():
        zh = tr_q.feat(torch.cat([torch.asinh(Oh), Ah], dim=-1))
        ho_r = float((((tr_q.head_r(zh)[..., 0] - Rh.to(F32)) ** 2).mean() / Rh.to(F32).var()).item())
        ho_do = float((((tr_q.head_do(zh) - (ONh - Oh)) ** 2).mean(dim=0) / (ONh - Oh).var(dim=0)).mean().item())
        print(f"=== (b2) TRUNK_Q OWN NONLINEAR FACTS CHECK ({time.perf_counter()-t0:.1f}s): ho L_err/L0 do={ho_do:.4f} pay={ho_r:.4f} ===", flush=True)

        Zq_tr = tr_q.feat(torch.cat([torch.asinh(O), A], dim=-1))
        D_m = d + 1
        A_s = torch.zeros(D_m, D_m, device=DEV, dtype=F64)
        A_s[torch.arange(1, D_m, device=DEV), torch.arange(1, D_m, device=DEV)] = 1.0
        b_s = torch.zeros(D_m, device=DEV, dtype=F64)
        for s0 in range(0, N, 8192):
            s1 = min(N, s0 + 8192)
            p = torch.cat([torch.ones(s1 - s0, 1, device=DEV, dtype=F64), Zq_tr[s0:s1].to(F64)], dim=1)
            A_s += p.T @ p; b_s += p.T @ R[s0:s1]
    A_s_cpu = A_s.cpu(); b_s_cpu = b_s.cpu()
    a_star = torch.zeros(N, 6, device=DEV, dtype=F32)
    w_q32 = torch.zeros(d, device=DEV, dtype=F32)
    def q_trunk_score(o_exp, a):
        return (tr_q.feat(torch.cat([torch.asinh(o_exp), a], dim=-1)) * w_q32).sum(dim=-1)
    for it in range(12):
        B_s = torch.zeros(D_m, D_m, device=DEV, dtype=F64)
        a_new = torch.empty_like(a_star)
        for s0 in range(0, N, 4096):
            s1 = min(N, s0 + 4096)
            an = a_star[s0:s1] if it == 0 else solve_best_action_fn(ON[s0:s1], a_star[s0:s1], q_trunk_score, 8, 5, bs8)[0]
            a_new[s0:s1] = an
            with torch.no_grad():
                p = torch.cat([torch.ones(s1 - s0, 1, device=DEV, dtype=F64), Zq_tr[s0:s1].to(F64)], dim=1)
                zn = tr_q.feat(torch.cat([torch.asinh(ON[s0:s1]), an], dim=-1)).to(F64)
                B_s += p.T @ torch.cat([torch.zeros(s1 - s0, 1, device=DEV, dtype=F64), zn], dim=1)
        a_star = a_new
        M_cpu = A_s_cpu - B_s.cpu()
        th_q, info = torch.linalg.solve_ex(M_cpu, b_s_cpu[:, None])
        th_q = th_q[:, 0] if int(info.item()) == 0 else torch.linalg.lstsq(M_cpu, b_s_cpu[:, None]).solution[:, 0]
        w_q32 = th_q[1:].to(DEV, dtype=F32)

    rng_ev = np.random.default_rng(777)
    probe_t = torch.as_tensor(np.vstack([np.zeros((1, 6), np.float32), np.eye(6, dtype=np.float32), -np.eye(6, dtype=np.float32)]), device=DEV, dtype=F32)

    def own_myopic_46(o_c, ap):
        E = o_c.shape[0]
        ra = torch.as_tensor(rng_ev.uniform(-1.0, 1.0, size=(E, 32, 6)).astype(np.float32), device=DEV, dtype=F32)
        cands = torch.cat([ap[:, None, :], probe_t[None].expand(E, 13, 6), ra], dim=1)
        with torch.no_grad():
            z = tr_q.feat(torch.cat([torch.asinh(o_c[:, None, :].expand(E, 46, 17)), cands], dim=-1))
            r_h = tr_q.head_r(z)[..., 0]
        return cands[torch.arange(E, device=DEV), r_h.argmax(dim=1)]

    def own_signed_46(o_c, ap):
        E = o_c.shape[0]
        ra = torch.as_tensor(rng_ev.uniform(-1.0, 1.0, size=(E, 32, 6)).astype(np.float32), device=DEV, dtype=F32)
        cands = torch.cat([ap[:, None, :], probe_t[None].expand(E, 13, 6), ra], dim=1)
        with torch.no_grad():
            o_e = o_c[:, None, :].expand(E, 46, 17)
            z = tr_q.feat(torch.cat([torch.asinh(o_e), cands], dim=-1))
            r_h = tr_q.head_r(z)[..., 0]
            o_nh = o_e + tr_q.head_do(z)
        _, v_nh = solve_best_action_fn(o_nh.reshape(E * 46, 17), cands.reshape(E * 46, 6), q_trunk_score, 8, 5, bs8)
        bk = (r_h + v_nh.view(E, 46)).argmax(dim=1)
        return cands[torch.arange(E, device=DEV), bk]

    eval_learnt_rollout(args.n_eval_learnt, lambda o, ap: solve_best_action_fn(o, ap, lambda oe, a: tr_q.head_r(tr_q.feat(torch.cat([torch.asinh(oe), a], -1)))[..., 0], 14, 10, bs14)[0], u_ref, a_ref, oa_ref, "myopic + trunk_q own (cont)")
    eval_learnt_rollout(args.n_eval_learnt, own_myopic_46, u_ref, a_ref, oa_ref, "myopic + trunk_q own (46-c)")
    eval_learnt_rollout(args.n_eval_learnt, own_signed_46, u_ref, a_ref, oa_ref, "(b2) trunk_q + own (46-cand)")
    print(f"DONE b2_own_check in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False, cpu_threads=1)
    args = tyro.cli(Args)
    if args.mode == "rand_closure":
        run_rand_closure(args)
    elif args.mode == "arm_a1_past":
        run_arm_a1_past(args)
    elif args.mode == "arm_a2_now":
        run_arm_a2_now(args)
    elif args.mode == "arm_b_trunk":
        run_arm_b_trunk(args)
    elif args.mode == "cand_control":
        run_cand_control(args)
    elif args.mode == "b2_own_check":
        run_b2_own_check(args)
    else:
        raise ValueError(args.mode)
