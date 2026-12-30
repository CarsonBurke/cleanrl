"""Frozen 100k-row exposure-separation experiment (4b2ffbaa):
Separates exposure failure from worth-read failure on HalfCheetah-v4 (measurement only; NOT an agent):
  1. --mode gen_data : Generate 100,000 lived uniform-random transitions U([-1,1]^6) (8 lives x 12,500
                       steps, seeds 1..8, real final_observation on truncation, NO reset links) and
                       fit K=1 fact nets (r=18, H=64, l0=1.0) on CUDA; save to /var/tmp/oab/neon/.
  2. --mode eval_cell --dim <128|512|2048> :
                       On the exact same 100,000 rows, fit:
                         (a) past_acts worth h(o) = w' phi(o) via exact (131) LSTD (1 solve).
                         (b) present_way worth Q(o,a) = w' psi(o,a) on LIVED LANDINGS ONLY via exact
                             full-re-read Policy Iteration (20 iters, ALL 100k rows re-read each iter,
                             zero staleness).
                       Then evaluate 5 frozen greedy episodes (seeds 101..105) under:
                         - past_acts + learnt K=1 facts
                         - past_acts + true 1-step MuJoCo body (measurement only)
                         - present_way direct argmax Q(o,a)
                         - present_way + learnt K=1 facts (argmax [r_hat + max_{a'} Q(o_hat', a')])
                         - present_way + true 1-step MuJoCo body (measurement only)
                       Plus myopic (learnt K=1 r_hat alone, and true 1-step r alone) on same seeds.
  3. --mode small_visit :
                       Exact small-body singular-value audit comparing unweighted behavior-law M_mu
                       vs target-visit-law-weighted M_pi on an ergodic Baird-style star AND 200
                       random ergodic 10-state bodies.
"""
from dataclasses import dataclass
import math
import os
import sys
import time
import gymnasium as gym
import numpy as np
import torch
import tyro

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

sys.path.insert(0, "benchmarks/session_theory_v1/neon/regret")
from hc_act_v1 import (
    DEV, F32, F64,
    K1Belief, K1BeliefView, PlaceholderFeatures, PlaceholderQFeatures,
    build_deterministic_starts_flat, eval_F_and_grad_impl, make_fact_input,
    solve_best_action, solve_best_action_Q,
)

DATA_DIR = "/var/tmp/oab/neon"
DATA_PATH = f"{DATA_DIR}/rand100k.npz"
BEL_PATH = f"{DATA_DIR}/k1_rand100k.pt"


@dataclass
class Args:
    mode: str = "eval_cell"     # "gen_data", "eval_cell", or "small_visit"
    dim: int = 128              # feature dimension for eval_cell: 128, 512, or 2048
    n_pi: int = 20              # exact full-re-read policy iterations for present_way
    n_eval_eps: int = 5         # frozen greedy evaluation episodes (seeds 101..105)
    lambda0: float = 1.0        # (131) ridge on features (intercept unpenalized)
    seed: int = 1


@torch.no_grad()
def run_gen_data(args: Args):
    os.makedirs(DATA_DIR, exist_ok=True)
    L = 8
    T = 12_500                  # 8 x 12,500 = 100,000 lived transitions!
    envs = make_mujoco_vector_env("HalfCheetah-v4", L, num_threads=2)
    obs_np, _ = envs.reset(seed=[1, 2, 3, 4, 5, 6, 7, 8])
    rng = np.random.default_rng(args.seed)

    O = np.empty((T, L, 17), dtype=np.float32)
    A = np.empty((T, L, 6), dtype=np.float32)
    R = np.empty((T, L), dtype=np.float32)
    ON = np.empty((T, L, 17), dtype=np.float32)

    torch.manual_seed(args.seed)
    w1_init = torch.randn(64 * 24, device=DEV, dtype=F32)
    bel = K1Belief(L, 24, 18, 64, 18, 1.0, w1_init, has_kappa_skip=False)

    t0 = time.perf_counter()
    ep_rets = []
    cur_ret = np.zeros(L, dtype=np.float64)
    err_last = np.zeros(18, dtype=np.float64)
    var_last = []
    for t in range(T):
        a_np = rng.uniform(-1.0, 1.0, size=(L, 6)).astype(np.float32)
        obs_next_np, rew_np, _, trunc_np, info = envs.step(a_np)
        o_real_np = obs_next_np.copy()
        if trunc_np.any():
            for i in np.flatnonzero(trunc_np):
                o_real_np[i] = info["final_observation"][i]
        O[t] = obs_np
        A[t] = a_np
        R[t] = rew_np
        ON[t] = o_real_np
        cur_ret += rew_np
        if trunc_np.any():
            ep_rets.append(cur_ret.copy())
            cur_ret[:] = 0.0

        o_t = torch.as_tensor(obs_np, device=DEV, dtype=F32)
        a_t = torch.as_tensor(a_np, device=DEV, dtype=F32)
        on_t = torch.as_tensor(o_real_np, device=DEV, dtype=F32)
        r_t = torch.as_tensor(rew_np, device=DEV, dtype=F32)
        targ = torch.cat([on_t - o_t, r_t[:, None]], dim=1)
        _, e_raw, _ = bel.update(make_fact_input(o_t, a_t, "arcsinh"), targ)
        if t >= T - 2000:
            err_last += (e_raw ** 2).mean(dim=0).cpu().numpy()
            var_last.append(targ.cpu().numpy())
        obs_np = obs_next_np
        if (t + 1) % 2500 == 0:
            print(f"  gen_data step {t+1:5d}/{T} ({time.perf_counter()-t0:5.1f}s) | l_med={bel.l_cur.median().item():.2e}", flush=True)
    envs.close()

    # Flatten (T, L, ...) -> (100000, ...)
    O_f = O.reshape(-1, 17)
    A_f = A.reshape(-1, 6)
    R_f = R.reshape(-1)
    ON_f = ON.reshape(-1, 17)
    np.savez(DATA_PATH, O=O_f, A=A_f, R=R_f, ON=ON_f)

    # Save K=1 belief parameters (all 8 lives; eval uses lives 0..4 for seeds 101..105!)
    torch.save({
        "m": bel.m.cpu(), "v_obs": bel.v_obs.cpu(), "l_cur": bel.l_cur.cpu(),
        "G": bel.G, "H": bel.H, "P_base": bel.P_base,
    }, BEL_PATH)

    # Held-out 1-step check on 2,000 fresh random rows (seed 999)
    ev = make_mujoco_vector_env("HalfCheetah-v4", L, num_threads=2)
    ho_obs, _ = ev.reset(seed=[901, 902, 903, 904, 905, 906, 907, 908])
    ho_rng = np.random.default_rng(999)
    ho_e2 = np.zeros(18, dtype=np.float64)
    ho_t = []
    s_vec = torch.sqrt(bel.v_obs).to(F32)
    for _ in range(250):
        ha = ho_rng.uniform(-1.0, 1.0, size=(L, 6)).astype(np.float32)
        hnext, hrew, _, htr, hinfo = ev.step(ha)
        hreal = hnext.copy()
        if htr.any():
            for i in np.flatnonzero(htr): hreal[i] = hinfo["final_observation"][i]
        ot = torch.as_tensor(ho_obs, device=DEV, dtype=F32)
        at = torch.as_tensor(ha, device=DEV, dtype=F32)
        x = make_fact_input(ot, at, "arcsinh")
        y_dim, _ = bel._fj_fn(bel.m, x, None)
        y_raw = y_dim * s_vec
        targ = torch.cat([torch.as_tensor(hreal - ho_obs, device=DEV, dtype=F32), torch.as_tensor(hrew, device=DEV, dtype=F32)[:, None]], dim=1)
        ho_e2 += ((targ - y_raw) ** 2).mean(dim=0).cpu().numpy()
        ho_t.append(targ.cpu().numpy())
        ho_obs = hnext
    ev.close()
    ho_var = np.var(np.concatenate(ho_t, axis=0), axis=0)
    tr_var = np.var(np.concatenate(var_last, axis=0), axis=0)
    all_rets = np.concatenate(ep_rets)
    print(
        f"GEN_DATA DONE ({time.perf_counter()-t0:.1f}s): {len(R_f)} rows | "
        f"rand ret={all_rets.mean():+.1f}±{all_rets.std(ddof=1)/math.sqrt(len(all_rets)):.1f} ({len(all_rets)} eps) | "
        f"K=1 last-2k L_err/L0={((err_last/2000.0)/tr_var).mean():.4f} (pay {(err_last[17]/2000.0)/tr_var[17]:.4f}) | "
        f"HELD-OUT 2k L_err/L0={((ho_e2/250.0)/ho_var).mean():.4f} (pay {(ho_e2[17]/250.0)/ho_var[17]:.4f}, "
        f"pay RMSE={math.sqrt(ho_e2[17]/250.0):.4f}, land RMSE={math.sqrt(ho_e2[:17].mean()/250.0):.4f})",
        flush=True,
    )


def true_step_from_state(raw_env, qpos, qvel, action):
    raw_env.set_state(qpos, qvel)
    o_next, r, _, _, _ = raw_env.step(action)
    return o_next.astype(np.float32), float(r)


@torch.no_grad()
def greedy_eval_learnt_facts(
    n_eps: int,
    bel_ckpt: dict,
    w_o: torch.Tensor | None,
    feats_o: PlaceholderFeatures | None,
    w_q: torch.Tensor | None,
    feats_q: PlaceholderQFeatures | None,
    mode_act: str,
):
    """Batched 5-episode frozen greedy rollout using learnt K=1 facts (or direct Q)."""
    E = n_eps
    envs = make_mujoco_vector_env("HalfCheetah-v4", E, num_threads=2)
    obs_np, _ = envs.reset(seed=[101 + i for i in range(E)])
    o_cur = torch.as_tensor(obs_np, device=DEV, dtype=F32)
    a_prev = torch.zeros(E, 6, device=DEV, dtype=F32)

    m_e = bel_ckpt["m"][:E].to(DEV)
    s_e = torch.sqrt(bel_ckpt["v_obs"][:E].to(DEV)).to(F32)
    P_base = bel_ckpt["P_base"]
    bs14 = build_deterministic_starts_flat(14)
    bs8 = build_deterministic_starts_flat(8)

    class _BV:
        def __init__(self):
            self.m = m_e; self.v_obs = bel_ckpt["v_obs"][:E].to(DEV)
            self.G = 18; self.H = 64; self.P_base = P_base; self.has_kappa_skip = False
    bv = _BV()

    ret = np.zeros(E, dtype=np.float64)
    bnd = 0.0
    acts_rec = np.empty((1000, E, 6), dtype=np.float32)

    # For present_way + learnt facts: evaluate 64 random + 13 fixed + a_prev = 78 candidate acts per step
    rng = np.random.default_rng(777)
    probe_base = np.vstack([np.zeros((1, 6), np.float32), np.eye(6, dtype=np.float32), -np.eye(6, dtype=np.float32)])
    probe_t = torch.as_tensor(probe_base, device=DEV, dtype=F32)

    for t in range(1000):
        if mode_act == "myopic_learnt":
            a_t, _, _, _ = solve_best_action(o_cur, a_prev, bv, None, None, None, 14, 10, "arcsinh", bs14)
        elif mode_act == "past_learnt":
            a_t, _, _, _ = solve_best_action(o_cur, a_prev, bv, w_o.expand(E, -1), feats_o, None, 14, 10, "arcsinh", bs14)
        elif mode_act == "present_direct":
            a_b, _ = solve_best_action_Q(o_cur[:, None, :], a_prev[:, None, :], w_q.expand(E, -1), feats_q, 14, 10, bs14)
            a_t = a_b[:, 0, :]
        elif mode_act == "present_learnt":
            # 1-step lookahead with learnt K=1 facts + v_now(o_hat') = max_{a'} Q(o_hat', a')!
            ra = torch.as_tensor(rng.uniform(-1.0, 1.0, size=(E, 64, 6)).astype(np.float32), device=DEV, dtype=F32)
            cands = torch.cat([a_prev[:, None, :], probe_t[None].expand(E, 13, 6), ra], dim=1)  # (E, 78, 6)
            S = cands.shape[1]
            o_exp = o_cur[:, None, :].expand(E, S, 17)
            x = make_fact_input(o_exp, cands, "arcsinh")
            W0 = m_e[:, :18 * 24].view(E, 18, 24)
            W1 = m_e[:, 18 * 24:18 * 24 + 64 * 24].view(E, 64, 24)
            W2 = m_e[:, 18 * 24 + 64 * 24:].view(E, 18, 64)
            y = (torch.bmm(x, W0.transpose(1, 2)) + torch.bmm(torch.tanh(torch.bmm(x, W1.transpose(1, 2))), W2.transpose(1, 2)) / 8.0) * s_e[:, None, :]
            o_hat_n = o_exp + y[:, :, :17]
            r_hat = y[:, :, 17]
            _, v_hat = solve_best_action_Q(o_hat_n, cands, w_q.expand(E, -1), feats_q, 8, 5, bs8)
            bk = (r_hat + v_hat).argmax(dim=1)
            a_t = cands[torch.arange(E, device=DEV), bk]
        else:
            raise ValueError(mode_act)

        a_np = a_t.cpu().numpy()
        acts_rec[t] = a_np
        bnd += float((np.abs(a_np) > 0.99).mean())
        obs_np, rew_np, _, _, _ = envs.step(a_np)
        ret += rew_np
        o_cur = torch.as_tensor(obs_np, device=DEV, dtype=F32)
        a_prev = a_t
    envs.close()
    spr = float(acts_rec.std(axis=0).mean())
    return ret, bnd / 1000.0, spr


@torch.no_grad()
def greedy_eval_true_body(
    n_eps: int,
    w_o: torch.Tensor | None,
    feats_o: PlaceholderFeatures | None,
    w_q: torch.Tensor | None,
    feats_q: PlaceholderQFeatures | None,
    mode_act: str,
):
    """Measurement-only frozen greedy rollout with TRUE 1-step MuJoCo physics (32 rand + 13 fixed + a_prev = 46 acts)."""
    raw_env = gym.make("HalfCheetah-v4").unwrapped
    rng = np.random.default_rng(777)
    probe_base = np.vstack([np.zeros((1, 6), np.float32), np.eye(6, dtype=np.float32), -np.eye(6, dtype=np.float32)])
    bs8 = build_deterministic_starts_flat(8)
    rets = []
    bnds = []
    sprs = []
    for i in range(n_eps):
        raw_env.reset(seed=101 + i)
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
            if mode_act == "myopic_true":
                sc = rs
            elif mode_act == "past_true":
                hs = (feats_o.phi(torch.as_tensor(o_ns, device=DEV, dtype=F32)) @ w_o[0]).cpu().numpy()
                sc = rs + hs
            elif mode_act == "present_true":
                on_t = torch.as_tensor(o_ns, device=DEV, dtype=F32)[None, :, :]
                ah_t = torch.as_tensor(cands, device=DEV, dtype=F32)[None, :, :]
                _, v_n = solve_best_action_Q(on_t, ah_t, w_q, feats_q, 8, 5, bs8)
                sc = rs + v_n[0].cpu().numpy()
            else:
                raise ValueError(mode_act)
            bk = int(np.argmax(sc))
            a_ch = cands[bk]
            raw_env.set_state(qp, qv)
            _, r_real, _, _, _ = raw_env.step(a_ch)
            tot += float(r_real)
            a_prev = a_ch
            acts_ep[t] = a_ch
        rets.append(tot)
        bnds.append(float((np.abs(acts_ep) > 0.99).mean()))
        sprs.append(float(acts_ep.std(axis=0).mean()))
    raw_env.close()
    return np.array(rets), float(np.mean(bnds)), float(np.mean(sprs))


def fmt_ret(arr):
    se = arr.std(ddof=1) / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return f"{arr.mean():+7.1f}±{se:5.1f} (med {np.median(arr):+7.1f} min {arr.min():+7.1f} max {arr.max():+7.1f})"


@torch.no_grad()
def run_eval_cell(args: Args):
    t_all = time.perf_counter()
    d = args.dim
    dat = np.load(DATA_PATH)
    O = torch.as_tensor(dat["O"], device=DEV, dtype=F32)       # (N, 17)
    A = torch.as_tensor(dat["A"], device=DEV, dtype=F32)       # (N, 6)
    R = torch.as_tensor(dat["R"], device=DEV, dtype=F64)       # (N,)
    ON = torch.as_tensor(dat["ON"], device=DEV, dtype=F32)     # (N, 17)
    N = O.shape[0]
    std_r = float(R.std().item())
    bel_ckpt = torch.load(BEL_PATH, map_location="cpu", weights_only=True)

    print(f"=== EVAL CELL dim={d} (N={N} frozen random rows, std_r={std_r:.4f}, lambda0={args.lambda0}) ===", flush=True)

    # ------------------------------------------------------------------
    # (a) PAST-ACTS WORTH h(o) = w' phi(o), ONE EXACT SOLVE ON ALL 100k ROWS
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    feats_o = PlaceholderFeatures(d, use_kappa=False, seed=args.seed)
    D_m = d + 1
    M_o = torch.zeros(D_m, D_m, device=DEV, dtype=F64)
    idx_f = torch.arange(1, D_m, device=DEV)
    M_o[idx_f, idx_f] = float(args.lambda0)
    b_o = torch.zeros(D_m, device=DEV, dtype=F64)
    chunk = 8192
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        ones = torch.ones(s1 - s0, 1, device=DEV, dtype=F64)
        p = torch.cat([ones, feats_o.phi(O[s0:s1]).to(F64)], dim=1)
        pn = feats_o.phi(ON[s0:s1]).to(F64)
        diff = torch.cat([ones, p[:, 1:] - pn], dim=1)
        M_o += p.T @ diff
        b_o += p.T @ R[s0:s1]

    M_o_cpu = M_o.cpu()
    b_o_cpu = b_o.cpu()
    th_o = torch.linalg.solve(M_o_cpu, b_o_cpu)
    rho_o = float(th_o[0].item())
    w_o64 = th_o[1:].to(DEV)
    w_o32 = w_o64.to(F32)[None, :]
    # Spectrum of full M_o and of the feature block M_o[1:, 1:]
    smin_o = float(torch.linalg.svdvals(M_o_cpu)[-1].item())
    Mf_o = M_o_cpu[1:, 1:]
    smin_fo = float(torch.linalg.svdvals(Mf_o)[-1].item())
    emin_fo = float(torch.linalg.eigvalsh(0.5 * (Mf_o + Mf_o.T))[0].item())

    # Exact Bellman residual across all 100k rows
    sq_o = 0.0
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        ho = feats_o.phi(O[s0:s1]).to(F64) @ w_o64
        hon = feats_o.phi(ON[s0:s1]).to(F64) @ w_o64
        sq_o += float(((R[s0:s1] + hon - rho_o - ho) ** 2).sum().item())
    res_o = math.sqrt(sq_o / N)
    print(
        f"  (a) PAST_ACTS d={d:4d} ({time.perf_counter()-t0:.1f}s): rho={rho_o:+.4f} ||w||={w_o64.norm().item():.2f} | "
        f"res={res_o:.4f} ({res_o/std_r:.2f}sr) | min_sigma(M)={smin_o:.3e} min_sigma(Mf)={smin_fo:.3e} min_eig(sym(Mf))={emin_fo:+.3e}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # (b) PRESENT-WAY WORTH Q(o,a) = w' psi(o,a), LIVED LANDINGS ONLY, EXACT FULL RE-READ PI
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    feats_q = PlaceholderQFeatures(d, seed=args.seed)
    A_q = torch.zeros(D_m, D_m, device=DEV, dtype=F64)
    A_q[idx_f, idx_f] = float(args.lambda0)
    b_q = torch.zeros(D_m, device=DEV, dtype=F64)
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        ones = torch.ones(s1 - s0, 1, device=DEV, dtype=F64)
        p = torch.cat([ones, feats_q.psi(O[s0:s1], A[s0:s1]).to(F64)], dim=1)
        A_q += p.T @ p
        b_q += p.T @ R[s0:s1]
    A_q_cpu = A_q.cpu()
    b_q_cpu = b_q.cpu()

    # Exact Policy Iteration over ALL 100k lived landings (zero staleness!)
    bs8 = build_deterministic_starts_flat(8)
    a_star = torch.zeros(N, 6, device=DEV, dtype=F32)  # iter 0: a*=0 (neutral start, zero bias!)
    w_q32 = torch.zeros(1, d, device=DEV, dtype=F32)
    w_q64 = torch.zeros(d, device=DEV, dtype=F64)
    rho_q = 0.0
    best_pi_state = None  # also record final iteration's exact state

    print(f"  (b) PRESENT_WAY d={d:4d} (setup {time.perf_counter()-t0:.1f}s), {args.n_pi} exact full-100k PI iters:", flush=True)
    for it in range(args.n_pi):
        ti = time.perf_counter()
        B_q = torch.zeros(D_m, D_m, device=DEV, dtype=F64)
        da_sum = 0.0
        a_new_all = torch.empty_like(a_star)
        for s0 in range(0, N, 4096):
            s1 = min(N, s0 + 4096)
            if it == 0:
                a_n = a_star[s0:s1]
            else:
                a_n, _ = solve_best_action_Q(
                    ON[None, s0:s1, :], a_star[None, s0:s1, :], w_q32, feats_q, 8, 5, bs8
                )
                a_n = a_n[0]
            a_new_all[s0:s1] = a_n
            da_sum += float((a_n - a_star[s0:s1]).norm(dim=1).sum().item())

            ones = torch.ones(s1 - s0, 1, device=DEV, dtype=F64)
            zeros = torch.zeros(s1 - s0, 1, device=DEV, dtype=F64)
            p = torch.cat([ones, feats_q.psi(O[s0:s1], A[s0:s1]).to(F64)], dim=1)
            qn = torch.cat([zeros, feats_q.psi(ON[s0:s1], a_n).to(F64)], dim=1)
            B_q += p.T @ qn

        a_star = a_new_all
        mean_da = da_sum / N
        M_q_cpu = A_q_cpu - B_q.cpu()
        th_q, info = torch.linalg.solve_ex(M_q_cpu, b_q_cpu[:, None])
        th_q = th_q[:, 0]
        if int(info.item()) != 0 or (not torch.isfinite(th_q).all()):
            th_q = torch.linalg.lstsq(M_q_cpu, b_q_cpu[:, None]).solution[:, 0]
        rho_q = float(th_q[0].item())
        w_q64 = th_q[1:].to(DEV)
        w_q32 = w_q64.to(F32)[None, :]

        # Exact residual under current a_star and spectrum on key iters (0, 1, 2, 5, 10, 15, last)
        if it in (0, 1, 2, 4, 9, 14, args.n_pi - 1) or mean_da < 1e-3:
            sq_q = 0.0
            for s0 in range(0, N, chunk):
                s1 = min(N, s0 + chunk)
                qc = feats_q.psi(O[s0:s1], A[s0:s1]).to(F64) @ w_q64
                qn = feats_q.psi(ON[s0:s1], a_star[s0:s1]).to(F64) @ w_q64
                sq_q += float(((R[s0:s1] + qn - rho_q - qc) ** 2).sum().item())
            res_q = math.sqrt(sq_q / N)
            smin_q = float(torch.linalg.svdvals(M_q_cpu)[-1].item())
            Mf_q = M_q_cpu[1:, 1:]
            smin_fq = float(torch.linalg.svdvals(Mf_q)[-1].item())
            emin_fq = float(torch.linalg.eigvalsh(0.5 * (Mf_q + Mf_q.T))[0].item())
            print(
                f"    PI {it+1:2d} ({time.perf_counter()-ti:4.1f}s): rho={rho_q:+8.3f} ||w||={w_q64.norm().item():9.2f} "
                f"da={mean_da:.3f} res={res_q:7.3f}({res_q/std_r:5.2f}sr) | "
                f"min_s(M)={smin_q:.2e} min_s(Mf)={smin_fq:.2e} min_e(symMf)={emin_fq:+.2e}",
                flush=True,
            )
            if mean_da < 1e-3 and it >= 2:
                break

    # ------------------------------------------------------------------
    # FROZEN GREEDY ROLLOUTS (5 episodes, seeds 101..105)
    # ------------------------------------------------------------------
    print(f"  --- FROZEN GREEDY ROLLOUTS dim={d} ({args.n_eval_eps} eps, seeds 101..{100+args.n_eval_eps}) ---", flush=True)
    if d == 128:
        # Print myopic references once (independent of d!)
        r_ml, b_ml, s_ml = greedy_eval_learnt_facts(args.n_eval_eps, bel_ckpt, None, None, None, None, "myopic_learnt")
        print(f"    myopic + learnt K=1 facts : {fmt_ret(r_ml)} | bnd={100*b_ml:4.1f}% spr={s_ml:.3f}", flush=True)
        r_mt, b_mt, s_mt = greedy_eval_true_body(args.n_eval_eps, None, None, None, None, "myopic_true")
        print(f"    myopic + TRUE 1-step body : {fmt_ret(r_mt)} | bnd={100*b_mt:4.1f}% spr={s_mt:.3f}", flush=True)

    r_pl, b_pl, s_pl = greedy_eval_learnt_facts(args.n_eval_eps, bel_ckpt, w_o32, feats_o, None, None, "past_learnt")
    print(f"    (a) past + learnt K=1     : {fmt_ret(r_pl)} | bnd={100*b_pl:4.1f}% spr={s_pl:.3f}", flush=True)
    r_pt, b_pt, s_pt = greedy_eval_true_body(args.n_eval_eps, w_o32, feats_o, None, None, "past_true")
    print(f"    (a) past + TRUE 1-step    : {fmt_ret(r_pt)} | bnd={100*b_pt:4.1f}% spr={s_pt:.3f}", flush=True)

    r_qd, b_qd, s_qd = greedy_eval_learnt_facts(args.n_eval_eps, bel_ckpt, None, None, w_q32, feats_q, "present_direct")
    print(f"    (b) present direct argmaxQ: {fmt_ret(r_qd)} | bnd={100*b_qd:4.1f}% spr={s_qd:.3f}", flush=True)
    r_ql, b_ql, s_ql = greedy_eval_learnt_facts(args.n_eval_eps, bel_ckpt, None, None, w_q32, feats_q, "present_learnt")
    print(f"    (b) present + learnt K=1  : {fmt_ret(r_ql)} | bnd={100*b_ql:4.1f}% spr={s_ql:.3f}", flush=True)
    r_qt, b_qt, s_qt = greedy_eval_true_body(args.n_eval_eps, None, None, w_q32, feats_q, "present_true")
    print(f"    (b) present + TRUE 1-step : {fmt_ret(r_qt)} | bnd={100*b_qt:4.1f}% spr={s_qt:.3f}", flush=True)
    print(f"  DONE dim={d} in {time.perf_counter()-t_all:.1f}s", flush=True)


def stationary_dist(P: np.ndarray) -> np.ndarray:
    """Exact stationary distribution d' P = d' of an ergodic transition matrix P."""
    n = P.shape[0]
    A = (P.T - np.eye(n))
    A[-1, :] = 1.0
    b = np.zeros(n); b[-1] = 1.0
    d = np.linalg.solve(A, b)
    return d / d.sum()


def run_small_visit(args: Args):
    """Exact small-body visit-law check: min_sigma and min_eig(sym(M_feat)) WITHOUT vs WITH true visit weights d_pi."""
    print("=== SMALL-BODY EXACT VISIT-LAW AUDIT: UNWEIGHTED (d_mu) VS TRUE VISIT WEIGHTS (d_pi) ===", flush=True)

    # 1. Ergodic Baird-style 7-state star MDP (S=7, A=2: action 0=dashed -> uniform upper 1..6, action 1=solid -> hub 0)
    #    Classic Baird features in R^8: upper state i has [2 e_i, 1]; hub 0 has [0, 2]; ergodic via eps=0.05 mixing.
    #    Behavior mu: P(a=0)=6/7, P(a=1)=1/7 (uniformly visits upper states).
    #    Target pi:   P(a=1)=1-eps, P(a=0)=eps (mostly solid -> sits at hub 0!).
    S, A = 7, 2
    eps = 0.05
    # Transition kernels P_sa[s, a, s']
    P_sa = np.zeros((S, A, S))
    for s in range(S):
        P_sa[s, 0, 1:] = 1.0 / 6.0              # dashed: jumps uniformly to upper states 1..6
        P_sa[s, 1, 0] = 1.0 - eps               # solid: goes to hub 0 (with eps uniform mixing for ergodicity)
        P_sa[s, 1, 1:] = eps / 6.0
    # State-action pairs X = S*A = 14; features Phi(s, a) in R^8 (standard Baird state features x action-indicator or shared)
    # Use Baird's exact state-value linear feature map Phi(s) in R^8 (pure state-visit mismatch!) AND state-action Q map!
    Phi_s = np.zeros((S, 8))
    for i in range(1, S):
        Phi_s[i, i - 1] = 2.0; Phi_s[i, 7] = 1.0
    Phi_s[0, 6] = 1.0; Phi_s[0, 7] = 2.0

    # Exact transition matrices P_mu and P_pi on S=7 states
    P_mu = (6.0 / 7.0) * P_sa[:, 0, :] + (1.0 / 7.0) * P_sa[:, 1, :]
    P_pi = eps * P_sa[:, 0, :] + (1.0 - eps) * P_sa[:, 1, :]
    d_mu = stationary_dist(P_mu)
    d_pi = stationary_dist(P_pi)

    # Full (131) matrices M = [1, Phi]' D [1, Phi - P_pi Phi] (no ridge so exact geometry is exposed, and with ridge 1e-3)
    for ridge in (0.0, 1e-3):
        ones = np.ones((S, 1))
        P_aug = np.hstack([ones, Phi_s])
        Q_aug = np.hstack([np.zeros((S, 1)), P_pi @ Phi_s])
        M_unw = P_aug.T @ np.diag(d_mu) @ (P_aug - Q_aug)
        M_wgt = P_aug.T @ np.diag(d_pi) @ (P_aug - Q_aug)
        if ridge > 0:
            R_reg = np.diag([0.0] + [ridge] * 8)
            M_unw = M_unw + R_reg; M_wgt = M_wgt + R_reg
        # Restrict feature block to the 7-D column space of Phi_s (or check full 8x8 with ridge)
        # Note: rank(Phi_s) = 7 on 7 states, so remove constant-1 nullspace for exact non-constant spectrum
        U_nc, _, _ = np.linalg.svd(Phi_s - Phi_s.mean(0, keepdims=True), full_matrices=False)  # 7x6 or 7x7
        # Use 6-D non-constant Baird features (exact rank 6 < S=7 so M_feat is full rank!)
        Phi6 = Phi_s[:, :6]  # wait: keep hub feature col 7! Drop col 5 -> 7x7? Keep cols [0,1,2,3,4,6,7] -> rank 6 non-const!
        # Better: exact 7-state Baird with 6 features: upper i=1..5 have [2 e_i, 1], upper 6 has [0, 1], hub 0 has [0, 2]!
        Phi_b = np.zeros((S, 6))
        for i in range(1, 6):
            Phi_b[i, i - 1] = 2.0; Phi_b[i, 5] = 1.0
        Phi_b[6, 5] = 1.0
        Phi_b[0, 5] = 2.0
        Pa = np.hstack([ones, Phi_b]); Qa = np.hstack([np.zeros((S, 1)), P_pi @ Phi_b])
        Mu = Pa.T @ np.diag(d_mu) @ (Pa - Qa) + np.diag([0.0] + [ridge] * 6)
        Mw = Pa.T @ np.diag(d_pi) @ (Pa - Qa) + np.diag([0.0] + [ridge] * 6)
        # Feature block projected orthogonal to 1: Phi_b' D (I - P_pi) Phi_b
        Mfu = Mu[1:, 1:]; Mfw = Mw[1:, 1:]
        su, sw = np.linalg.svd(Mu, compute_uv=False)[-1], np.linalg.svd(Mw, compute_uv=False)[-1]
        sfu, sfw = np.linalg.svd(Mfu, compute_uv=False)[-1], np.linalg.svd(Mfw, compute_uv=False)[-1]
        eu = np.linalg.eigvalsh(0.5 * (Mfu + Mfu.T))[0]
        ew = np.linalg.eigvalsh(0.5 * (Mfw + Mfw.T))[0]
        print(
            f"  [Baird-star S=7 d=6 ridge={ridge:.0e}] "
            f"UNWEIGHTED(d_mu): min_s(M)={su:.4e} min_s(Mf)={sfu:.4e} min_eig(symMf)={eu:+.4e} | "
            f"WEIGHTED(d_pi): min_s(M)={sw:.4e} min_s(Mf)={sfw:.4e} min_eig(symMf)={ew:+.4e}",
            flush=True,
        )

    # 2. Sweep feature scale c on hub (Phi_b[0, 5] = c in [1.0..4.0]) to show exact zero-crossing POLE in M_unw!
    print("  [Baird-star pole sweep: hub feature weight c in [1.0..4.0], ridge=0]:", flush=True)
    for c in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        Phi_c = np.zeros((S, 6))
        for i in range(1, 6): Phi_c[i, i - 1] = 2.0; Phi_c[i, 5] = 1.0
        Phi_c[6, 5] = 1.0; Phi_c[0, 5] = c
        Pa = np.hstack([np.ones((S, 1)), Phi_c]); Qa = np.hstack([np.zeros((S, 1)), P_pi @ Phi_c])
        Mu = Pa.T @ np.diag(d_mu) @ (Pa - Qa); Mw = Pa.T @ np.diag(d_pi) @ (Pa - Qa)
        su, sw = np.linalg.svd(Mu, compute_uv=False)[-1], np.linalg.svd(Mw, compute_uv=False)[-1]
        eu = np.linalg.eigvalsh(0.5 * (Mu[1:, 1:] + Mu[1:, 1:].T))[0]
        ew = np.linalg.eigvalsh(0.5 * (Mw[1:, 1:] + Mw[1:, 1:].T))[0]
        print(f"    c={c:.1f}: UNW min_s(M)={su:.3e} min_e(symMf)={eu:+.3e} | WGT(d_pi) min_s(M)={sw:.3e} min_e(symMf)={ew:+.3e}", flush=True)

    # 3. 200 random ergodic 10-state, 4-action Q-bodies (X=40 pairs, d=12 random tanh features, exact analog of HC!)
    rng = np.random.default_rng(1)
    S2, A2, d2 = 10, 4, 12
    X2 = S2 * A2
    su_all, sw_all, eu_all, ew_all = [], [], [], []
    neg_u = neg_w = 0
    for _ in range(200):
        # Random sparse-ish ergodic MDP (Dirichlet(0.3) transitions -> realistic state-dependent dynamics!)
        P_s2 = rng.dirichlet(np.full(S2, 0.3), size=(S2, A2))
        # Target policy pi: eps=0.05 smooth greedy (picks a=0 with prob 1-eps, uniform eps)
        pi_prob = np.full((S2, A2), 0.05 / A2); pi_prob[:, 0] += 0.95
        mu_prob = np.full((S2, A2), 1.0 / A2)
        # Transition matrices on state-action pairs X2 = S2 * A2
        P_x_mu = np.zeros((X2, X2))
        P_x_pi = np.zeros((X2, X2))
        for s in range(S2):
            for a in range(A2):
                row = s * A2 + a
                for sn in range(S2):
                    p = P_s2[s, a, sn]
                    P_x_mu[row, sn * A2:(sn + 1) * A2] = p * mu_prob[sn]
                    P_x_pi[row, sn * A2:(sn + 1) * A2] = p * pi_prob[sn]
        d_mu2 = stationary_dist(P_x_mu)
        d_pi2 = stationary_dist(P_x_pi)
        Phi2 = np.tanh(rng.standard_normal((X2, d2)))
        Pa = np.hstack([np.ones((X2, 1)), Phi2])
        Qa = np.hstack([np.zeros((X2, 1)), P_x_pi @ Phi2])
        Mu = Pa.T @ np.diag(d_mu2) @ (Pa - Qa)
        Mw = Pa.T @ np.diag(d_pi2) @ (Pa - Qa)
        su_all.append(np.linalg.svd(Mu, compute_uv=False)[-1])
        sw_all.append(np.linalg.svd(Mw, compute_uv=False)[-1])
        eu = np.linalg.eigvalsh(0.5 * (Mu[1:, 1:] + Mu[1:, 1:].T))[0]
        ew = np.linalg.eigvalsh(0.5 * (Mw[1:, 1:] + Mw[1:, 1:].T))[0]
        eu_all.append(eu); ew_all.append(ew)
        if eu < -1e-12: neg_u += 1
        if ew < -1e-12: neg_w += 1
    su_all = np.array(su_all); sw_all = np.array(sw_all)
    eu_all = np.array(eu_all); ew_all = np.array(ew_all)
    print(
        f"  [200 random ergodic Q-bodies S=10 A=4 d=12, ridge=0]:\n"
        f"    UNWEIGHTED(d_mu): neg_sym={neg_u:3d}/200 ({100*neg_u/200:5.1f}%) | "
        f"min_s(M) min={su_all.min():.3e} p05={np.quantile(su_all,0.05):.3e} med={np.median(su_all):.3e} | "
        f"min_e(symMf) min={eu_all.min():+.3e} med={np.median(eu_all):+.3e}\n"
        f"    WEIGHTED  (d_pi): neg_sym={neg_w:3d}/200 ({100*neg_w/200:5.1f}%) | "
        f"min_s(M) min={sw_all.min():.3e} p05={np.quantile(sw_all,0.05):.3e} med={np.median(sw_all):.3e} | "
        f"min_e(symMf) min={ew_all.min():+.3e} med={np.median(ew_all):+.3e}",
        flush=True,
    )


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False, cpu_threads=1)
    args = tyro.cli(Args)
    if args.mode == "gen_data":
        run_gen_data(args)
    elif args.mode == "eval_cell":
        run_eval_cell(args)
    elif args.mode == "small_visit":
        run_small_visit(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")
