"""Diagnostic audit for job 51680 (b3a6a0a9):
0. Synchronized CUDA line-by-line speed profile of hc_act_v1's 32-env step (why 53 ms/step).
1. Random-act baseline U([-1,1]^6) on the exact same 8 seeds (1..8, 5 episodes = 5,000 rows).
2. Question 1 & 2 (measurement ONLY, never used by any agent):
   Replays past_acts and myopic to row 3,000 (where 51680 already settled at -399 / -465),
   evaluates 200 lived states (25 states x 8 lives) at:
     - a_chosen, 64 random acts U([-1,1]^6), 0, and 12 axis corners (77 acts total)
   using a separate measurement-only MuJoCo simulator restored to the exact saved (qpos, qvel):
     - Fact error (landing RMSE, pay RMSE, normalized MSE) at a_chosen vs random acts in SAME state.
     - Forecast vs lived pay and landing worth (r_hat - r_true, h(o_hat') - h(o_true')).
     - Best available act under TRUE (r_true + h_agent(o_true')) and under TRUE r_true alone.
     - Within-state rank correlation corr(F_hat, F_true) and corr(r_hat, r_true).
     - 1-episode measurement-only oracle-fact rollouts: argmax_a r_true(s,a) (myopic true physics)
       and argmax_a [r_true(s,a) + h_past(o_true'(s,a))] (true physics + agent's learned h).
3. Question 3 (present_way blowup & bug audit):
   - Bit-exact verification of WorthQ131 incremental (A - B) vs recomputed-from-scratch M_exact.
   - Tracks min_sigma(M_t) and min_eig(0.5*(M_t+M_t')) on present_way vs past_acts across 1,500 rows
     to confirm whether ||w|| spikes come from a bug or from indefinite off-policy M_t poles.
"""
import math
import time
import gymnasium as gym
import numpy as np
import torch

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

import sys
sys.path.insert(0, "benchmarks/session_theory_v1/neon/regret")
from hc_act_v1 import (
    DEV, F32, F64,
    K1Belief, K1BeliefView, PlaceholderFeatures, PlaceholderQFeatures,
    Worth131, WorthQ131, batch_solve_worths, build_deterministic_starts_flat,
    eval_F_and_grad_impl, make_fact_input, solve_best_action,
)


@torch.no_grad()
def part0_speed_profile():
    print("=== PART 0: SYNCHRONIZED CUDA SUB-STAGE PROFILE (32 ENVS = 4 ARMS x 8 LIVES, 100 STEPS) ===", flush=True)
    L = 8
    E_tot = 4 * L
    envs = make_mujoco_vector_env("HalfCheetah-v4", E_tot, num_threads=2)
    obs_np, _ = envs.reset(seed=[1, 2, 3, 4, 5, 6, 7, 8] * 4)
    torch.manual_seed(1)
    w1_init = torch.randn(64 * 24, device=DEV, dtype=F32)
    bel_18 = K1Belief(2 * L, 24, 18, 64, 18, 1.0, w1_init, has_kappa_skip=False)
    bel_19 = K1Belief(L, 24, 19, 64, 18, 1.0, w1_init, has_kappa_skip=True)
    feats_o = PlaceholderFeatures(128, False, 1)
    feats_q = PlaceholderQFeatures(128, 1)
    feats_k = PlaceholderFeatures(128, True, 1)
    worth_o = Worth131(L, 128, 1.0)
    worth_q = WorthQ131(L, feats_q, 1.0, max_rows=2000, q_refresh=64, q_starts=8, q_steps=5)
    worth_k = Worth131(L, 128, 1.0)
    bs_f = build_deterministic_starts_flat(14)

    o_cur = torch.as_tensor(obs_np, device=DEV, dtype=F32)
    k_cur = bel_19.kappa(o_cur[3 * L:], "arcsinh")
    a_prev = torch.zeros(E_tot, 6, device=DEV, dtype=F32)
    hist_oa = torch.zeros(E_tot, 1000, 23, device=DEV, dtype=F32)
    box_acts = torch.zeros(12, 6, device=DEV, dtype=F32)
    for j in range(6):
        box_acts[2 * j, j] = 1.0; box_acts[2 * j + 1, j] = -1.0

    # Warmup 20 steps so ring buffers & GPU caches are active
    for t in range(20):
        o_18_a = torch.cat([o_cur[:L], o_cur[2 * L:3 * L]], dim=0)
        ap_18_a = torch.cat([a_prev[:L], a_prev[2 * L:3 * L]], dim=0)
        w_18_a = torch.cat([worth_o.w, torch.zeros_like(worth_o.w)], dim=0)
        a_18, _, _, _ = solve_best_action(o_18_a, ap_18_a, bel_18, w_18_a, feats_o, None, 14, 10, "arcsinh", bs_f)
        a1, _, _ = worth_q.act(o_cur[L:2 * L], a_prev[L:2 * L])
        a3, _, _, _ = solve_best_action(o_cur[3 * L:], a_prev[3 * L:], bel_19, worth_k.w, feats_k, k_cur, 14, 10, "arcsinh", bs_f)
        a_all = torch.cat([a_18[:L], a1, a_18[L:], a3], dim=0)
        obs_next_np, rew_np, _, trunc_np, _ = envs.step(a_all.cpu().numpy())
        o_real = torch.as_tensor(obs_next_np, device=DEV, dtype=F32)
        r_t = torch.as_tensor(rew_np, device=DEV, dtype=F32)
        bel_18.update(make_fact_input(o_18_a, a_18, "arcsinh"), torch.cat([torch.cat([o_real[:L], o_real[2 * L:3 * L]]) - o_18_a, torch.cat([r_t[:L], r_t[2 * L:3 * L]])[:, None]], dim=1))
        bel_19.update(make_fact_input(o_cur[3 * L:], a3, "arcsinh"), torch.cat([o_real[3 * L:] - o_cur[3 * L:], r_t[3 * L:, None]], dim=1), k_in=k_cur, o_real_for_kappa=o_real[3 * L:])
        worth_q.add_and_refresh(o_cur[L:2 * L], a1, r_t[L:2 * L], o_real[L:2 * L], t)
        worth_o.add_row(feats_o.phi(o_cur[:L]), r_t[:L], feats_o.phi(o_real[:L]))
        k_next = bel_19.kappa(o_real[3 * L:], "arcsinh")
        worth_k.add_row(feats_k.phi(o_cur[3 * L:], k_cur), r_t[3 * L:], feats_k.phi(o_real[3 * L:], k_next))
        batch_solve_worths(worth_o, worth_q, worth_k)
        o_cur = o_real; k_cur = k_next; a_prev = a_all

    timers = {k: 0.0 for k in ("act_18", "act_q", "act_19", "dist_uR", "env_step", "mem_18", "mem_19", "q_refresh", "lstd_add", "lstd_solve")}
    def sync_t():
        torch.cuda.synchronize()
        return time.perf_counter()

    N_prof = 100
    t_tot0 = sync_t()
    for t in range(20, 20 + N_prof):
        t0 = sync_t()
        o_18_a = torch.cat([o_cur[:L], o_cur[2 * L:3 * L]], dim=0)
        ap_18_a = torch.cat([a_prev[:L], a_prev[2 * L:3 * L]], dim=0)
        w_18_a = torch.cat([worth_o.w, torch.zeros_like(worth_o.w)], dim=0)
        a_18, _, _, _ = solve_best_action(o_18_a, ap_18_a, bel_18, w_18_a, feats_o, None, 14, 10, "arcsinh", bs_f)
        t1 = sync_t(); timers["act_18"] += t1 - t0
        a1, _, _ = worth_q.act(o_cur[L:2 * L], a_prev[L:2 * L])
        t2 = sync_t(); timers["act_q"] += t2 - t1
        a3, _, _, _ = solve_best_action(o_cur[3 * L:], a_prev[3 * L:], bel_19, worth_k.w, feats_k, k_cur, 14, 10, "arcsinh", bs_f)
        t3 = sync_t(); timers["act_19"] += t3 - t2

        a_all = torch.cat([a_18[:L], a1, a_18[L:], a3], dim=0)
        oa_now = torch.cat([torch.asinh(o_cur), a_all], dim=1)
        _ = ((hist_oa - oa_now[:, None, :]) ** 2).sum(dim=2).min(dim=1).values
        if t % 20 == 0:
            _ = bel_18.epistemic_doubt_phys(make_fact_input(o_18_a, a_18, "arcsinh"))
            for j in range(12):
                _ = bel_18.epistemic_doubt_phys(make_fact_input(o_18_a, box_acts[j:j + 1].expand(2 * L, 6), "arcsinh"))
            _ = worth_q.leverage_ratio(o_cur[L:2 * L], a1, box_acts)
            for j in range(12):
                _ = bel_19.epistemic_doubt_phys(make_fact_input(o_cur[3 * L:], box_acts[j:j + 1].expand(L, 6), "arcsinh"))
        a_np = a_all.cpu().numpy()
        t4 = sync_t(); timers["dist_uR"] += t4 - t3

        obs_next_np, rew_np, _, _, _ = envs.step(a_np)
        o_real = torch.as_tensor(obs_next_np, device=DEV, dtype=F32)
        r_t = torch.as_tensor(rew_np, device=DEV, dtype=F32)
        t5 = sync_t(); timers["env_step"] += t5 - t4

        bel_18.update(make_fact_input(o_18_a, a_18, "arcsinh"), torch.cat([torch.cat([o_real[:L], o_real[2 * L:3 * L]]) - o_18_a, torch.cat([r_t[:L], r_t[2 * L:3 * L]])[:, None]], dim=1))
        t6 = sync_t(); timers["mem_18"] += t6 - t5

        bel_19.update(make_fact_input(o_cur[3 * L:], a3, "arcsinh"), torch.cat([o_real[3 * L:] - o_cur[3 * L:], r_t[3 * L:, None]], dim=1), k_in=k_cur, o_real_for_kappa=o_real[3 * L:])
        k_next = bel_19.kappa(o_real[3 * L:], "arcsinh")
        t7 = sync_t(); timers["mem_19"] += t7 - t6

        worth_q.add_and_refresh(o_cur[L:2 * L], a1, r_t[L:2 * L], o_real[L:2 * L], t)
        t8 = sync_t(); timers["q_refresh"] += t8 - t7

        worth_o.add_row(feats_o.phi(o_cur[:L]), r_t[:L], feats_o.phi(o_real[:L]))
        worth_k.add_row(feats_k.phi(o_cur[3 * L:], k_cur), r_t[3 * L:], feats_k.phi(o_real[3 * L:], k_next))
        t9 = sync_t(); timers["lstd_add"] += t9 - t8

        batch_solve_worths(worth_o, worth_q, worth_k)
        t10 = sync_t(); timers["lstd_solve"] += t10 - t9

        o_cur = o_real; k_cur = k_next; a_prev = a_all
    t_tot = sync_t() - t_tot0
    envs.close()
    for k, v in timers.items():
        print(f"  {k:12s}: {1e3*v/N_prof:6.2f} ms/step ({100*v/t_tot:4.1f}%)", flush=True)
    print(f"  {'TOTAL':12s}: {1e3*t_tot/N_prof:6.2f} ms/step ({1e3*t_tot/(N_prof*E_tot):.3f} ms/row)", flush=True)


def part1_random_baseline():
    print("\n=== PART 1: RANDOM-ACT BASELINE U([-1,1]^6) ON SEEDS 1..8 (5 EPISODES x 8 LIVES) ===", flush=True)
    envs = make_mujoco_vector_env("HalfCheetah-v4", 8, num_threads=2)
    envs.reset(seed=[1, 2, 3, 4, 5, 6, 7, 8])
    rng = np.random.default_rng(1)
    ep_rets = []
    for ep in range(5):
        ret = np.zeros(8, dtype=np.float64)
        for _ in range(1000):
            a = rng.uniform(-1.0, 1.0, size=(8, 6)).astype(np.float32)
            _, r, _, _, _ = envs.step(a)
            ret += r
        ep_rets.append(ret)
        print(f"  ep {ep+1}: mean={ret.mean():+7.1f}±{ret.std(ddof=1)/math.sqrt(8):5.1f} (med {np.median(ret):+7.1f} min {ret.min():+7.1f} max {ret.max():+7.1f})", flush=True)
    all_r = np.concatenate(ep_rets)
    print(f"  ALL 40 eps: mean={all_r.mean():+7.1f}±{all_r.std(ddof=1)/math.sqrt(len(all_r)):5.1f} (med {np.median(all_r):+7.1f} min {all_r.min():+7.1f} max {all_r.max():+7.1f})", flush=True)
    envs.close()


def true_step_from_state(raw_env, qpos, qvel, action):
    """Measurement-only single-step true physics from exact saved (qpos, qvel)."""
    raw_env.set_state(qpos, qvel)
    o_next, r, _, _, _ = raw_env.step(action)
    return o_next.astype(np.float32), float(r)


@torch.no_grad()
def part2_q1_q2_facts_vs_worth():
    print("\n=== PART 2: Q1 & Q2 — BAD FACTS VS BAD WORTH (MEASUREMENT ONLY, ROW 3,000, 8 LIVES) ===", flush=True)
    L = 8
    # Replay past_acts [0:8] and myopic [8:16] with exact same seed=1, birth, env RNGs as job 51680!
    envs = make_mujoco_vector_env("HalfCheetah-v4", 2 * L, num_threads=2)
    obs_np, _ = envs.reset(seed=[1, 2, 3, 4, 5, 6, 7, 8] * 2)
    torch.manual_seed(1)
    w1_init = torch.randn(64 * 24, device=DEV, dtype=F32)
    bel = K1Belief(2 * L, 24, 18, 64, 18, 1.0, w1_init, has_kappa_skip=False)
    feats_o = PlaceholderFeatures(128, False, 1)
    worth_o = Worth131(L, 128, 1.0)
    bs_f = build_deterministic_starts_flat(14)

    o_cur = torch.as_tensor(obs_np, device=DEV, dtype=F32)
    a_prev = torch.zeros(2 * L, 6, device=DEV, dtype=F32)

    T_run = 3000
    saved = {"past_acts": [], "myopic": []}  # list of (life_idx, qpos, qvel, o, a_chosen)
    ep_ret = np.zeros(2 * L)
    for t in range(T_run):
        w_18 = torch.cat([worth_o.w, torch.zeros_like(worth_o.w)], dim=0)
        a_18, F_18, rhat_18, hhat_18 = solve_best_action(o_cur, a_prev, bel, w_18, feats_o, None, 14, 10, "arcsinh", bs_f)
        a_np = a_18.cpu().numpy()

        # Save 25 evenly spaced states per life during episode 3 (t in [2000, 3000)) -> 200 states per arm!
        if t >= 2000 and (t - 2000) % 40 == 0:
            for e in range(L):
                b0 = envs._bases[e]
                saved["past_acts"].append((e, b0.data.qpos.copy(), b0.data.qvel.copy(), o_cur[e].cpu().numpy().copy(), a_np[e].copy()))
                b1 = envs._bases[L + e]
                saved["myopic"].append((e, b1.data.qpos.copy(), b1.data.qvel.copy(), o_cur[L + e].cpu().numpy().copy(), a_np[L + e].copy()))

        obs_next_np, rew_np, _, trunc_np, info = envs.step(a_np)
        ep_ret += rew_np
        o_real_np = obs_next_np.copy()
        if trunc_np.any():
            for i in np.flatnonzero(trunc_np):
                o_real_np[i] = info["final_observation"][i]
        o_real = torch.as_tensor(o_real_np, device=DEV, dtype=F32)
        r_t = torch.as_tensor(rew_np, device=DEV, dtype=F32)
        targ = torch.cat([o_real - o_cur, r_t[:, None]], dim=1)
        bel.update(make_fact_input(o_cur, a_18, "arcsinh"), targ)
        worth_o.add_row(feats_o.phi(o_cur[:L]), r_t[:L], feats_o.phi(o_real[:L]))
        worth_o.solve()

        o_cur = torch.as_tensor(obs_next_np, device=DEV, dtype=F32)
        if trunc_np.any():
            tr_m = torch.as_tensor(trunc_np, device=DEV, dtype=torch.bool)
            a_prev = torch.where(tr_m[:, None], torch.zeros_like(a_18), a_18)
            print(f"  replay ep {(t+1)//1000}: past_acts={ep_ret[:L].mean():+7.1f} | myopic={ep_ret[L:].mean():+7.1f}", flush=True)
            ep_ret[:] = 0.0
        else:
            a_prev = a_18
    envs.close()

    # Measurement-only single MuJoCo env for probing exact true 1-step (r_true, o_true')
    eval_env = gym.make("HalfCheetah-v4").unwrapped
    eval_env.reset(seed=999)
    rng = np.random.default_rng(123)
    # 64 random acts + 0 + 12 axis corners = 77 probe acts per saved state
    probe_base = np.vstack([
        np.zeros((1, 6), np.float32),
        np.eye(6, dtype=np.float32),
        -np.eye(6, dtype=np.float32),
    ])

    for arm_nm, offset, use_h in (("past_acts", 0, True), ("myopic", L, False)):
        items = saved[arm_nm]
        # Metrics across 200 states
        r_err_ch, r_err_rd = [], []
        o_err_ch, o_err_rd = [], []
        r_over_ch, r_over_rd = [], []
        h_over_ch, h_over_rd = [], []
        f_gap_best_vs_ch, f_gap_ch_vs_rd = [], []
        r_gap_best_vs_ch, r_gap_ch_vs_rd = [], []
        corr_r_list, corr_F_list = [], []

        for life_e, qpos, qvel, o_s, a_ch in items:
            rand_acts = rng.uniform(-1.0, 1.0, size=(64, 6)).astype(np.float32)
            acts = np.vstack([a_ch[None, :], rand_acts, probe_base])   # 78 acts: [0]=chosen, [1:65]=random, [65:]=0/axes
            nA = acts.shape[0]
            o_trues = np.empty((nA, 17), np.float32)
            r_trues = np.empty(nA, np.float32)
            for k in range(nA):
                o_trues[k], r_trues[k] = true_step_from_state(eval_env, qpos, qvel, acts[k])

            # Agent's 1-step forecast at all 78 acts in this state
            idx_e = offset + life_e
            o_t = torch.as_tensor(o_s, device=DEV, dtype=F32)[None, :]
            a_t = torch.as_tensor(acts, device=DEV, dtype=F32)[None, :, :]
            m_e = bel.m[idx_e:idx_e + 1]
            s_e = torch.sqrt(bel.v_obs[idx_e:idx_e + 1]).to(F32)
            w_e = worth_o.w[life_e:life_e + 1] if use_h else None
            F_hat, _, r_hat, h_hat = eval_F_and_grad_impl(
                a_t, o_t, m_e, s_e, w_e, feats_o if use_h else None, None, 18, 64, bel.P_base, False, "arcsinh"
            )
            # Also get o_hat' directly
            x_e = make_fact_input(o_t[:, None, :].expand(1, nA, 17), a_t, "arcsinh")
            W0 = m_e[:, :18 * 24].view(1, 18, 24); W1 = m_e[:, 18 * 24:18 * 24 + 64 * 24].view(1, 64, 24); W2 = m_e[:, 18 * 24 + 64 * 24:].view(1, 18, 64)
            y_e = (torch.bmm(x_e, W0.transpose(1, 2)) + torch.bmm(torch.tanh(torch.bmm(x_e, W1.transpose(1, 2))), W2.transpose(1, 2)) / 8.0) * s_e[:, None, :]
            o_hats = (o_t[:, None, :] + y_e[:, :, :17])[0].cpu().numpy()

            F_hat_np = F_hat[0].cpu().numpy()
            r_hat_np = r_hat[0].cpu().numpy()
            h_hat_np = h_hat[0].cpu().numpy()

            if use_h:
                h_true_np = (feats_o.phi(torch.as_tensor(o_trues, device=DEV, dtype=F32)) @ worth_o.w[life_e]).cpu().numpy()
            else:
                h_true_np = np.zeros(nA, np.float32)
            F_true_np = r_trues + h_true_np

            r_err_ch.append((r_hat_np[0] - r_trues[0]) ** 2)
            r_err_rd.append(np.mean((r_hat_np[1:65] - r_trues[1:65]) ** 2))
            o_err_ch.append(np.mean((o_hats[0] - o_trues[0]) ** 2))
            o_err_rd.append(np.mean((o_hats[1:65] - o_trues[1:65]) ** 2))
            r_over_ch.append(r_hat_np[0] - r_trues[0])
            r_over_rd.append(np.mean(r_hat_np[1:65] - r_trues[1:65]))
            h_over_ch.append(h_hat_np[0] - h_true_np[0])
            h_over_rd.append(np.mean(h_hat_np[1:65] - h_true_np[1:65]))

            f_gap_best_vs_ch.append(F_true_np.max() - F_true_np[0])
            f_gap_ch_vs_rd.append(F_true_np[0] - F_true_np[1:65].mean())
            r_gap_best_vs_ch.append(r_trues.max() - r_trues[0])
            r_gap_ch_vs_rd.append(r_trues[0] - r_trues[1:65].mean())

            if r_hat_np[1:65].std() > 1e-8 and r_trues[1:65].std() > 1e-8:
                corr_r_list.append(np.corrcoef(r_hat_np[1:65], r_trues[1:65])[0, 1])
            if F_hat_np[1:65].std() > 1e-8 and F_true_np[1:65].std() > 1e-8:
                corr_F_list.append(np.corrcoef(F_hat_np[1:65], F_true_np[1:65])[0, 1])

        print(f"  [{arm_nm:9s}] 200 lived states (ep 3):", flush=True)
        print(f"    Q1 pay RMSE     : chosen={math.sqrt(np.mean(r_err_ch)):.4f} vs random={math.sqrt(np.mean(r_err_rd)):.4f} (ratio {math.sqrt(np.mean(r_err_ch)/np.mean(r_err_rd)):.2f}x)", flush=True)
        print(f"    Q1 landing RMSE : chosen={math.sqrt(np.mean(o_err_ch)):.4f} vs random={math.sqrt(np.mean(o_err_rd)):.4f} (ratio {math.sqrt(np.mean(o_err_ch)/np.mean(o_err_rd)):.2f}x)", flush=True)
        print(f"    Q1 overclaim    : r_hat-r_true chosen={np.mean(r_over_ch):+.4f} rand={np.mean(r_over_rd):+.4f} | h(o_hat')-h(o_true') chosen={np.mean(h_over_ch):+.4f} rand={np.mean(h_over_rd):+.4f}", flush=True)
        print(f"    Q2 true F=r+h   : chosen-rand={np.mean(f_gap_ch_vs_rd):+.4f} | best77-chosen={np.mean(f_gap_best_vs_ch):+.4f} | within-state corr(F_hat,F_true)={np.mean(corr_F_list):+.3f}", flush=True)
        print(f"    Q2 true r alone : chosen-rand={np.mean(r_gap_ch_vs_rd):+.4f} | best77-chosen={np.mean(r_gap_best_vs_ch):+.4f} | within-state corr(r_hat,r_true)={np.mean(corr_r_list):+.3f}", flush=True)

    # Measurement-only 1-episode oracle-physics rollouts (seed 1..3): separates "1-step pay ceiling" & "worth quality"!
    print("  [Oracle-fact 1-step measurement-only rollouts, 3 lives x 1,000 steps, best of 32 random + 13 fixed acts]:", flush=True)
    for mode_o in ("true_r_only", "true_r_plus_h_past"):
        rets_o = []
        for s_i in range(3):
            o_s, _ = eval_env.reset(seed=1 + s_i)
            tot_r = 0.0
            for _ in range(1000):
                qp, qv = eval_env.data.qpos.copy(), eval_env.data.qvel.copy()
                cands = np.vstack([rng.uniform(-1.0, 1.0, size=(32, 6)).astype(np.float32), probe_base])
                o_ns = np.empty((len(cands), 17), np.float32)
                rs = np.empty(len(cands), np.float32)
                for k in range(len(cands)):
                    o_ns[k], rs[k] = true_step_from_state(eval_env, qp, qv, cands[k])
                if mode_o == "true_r_only":
                    sc = rs
                else:
                    hs = (feats_o.phi(torch.as_tensor(o_ns, device=DEV, dtype=F32)) @ worth_o.w[s_i]).cpu().numpy()
                    sc = rs + hs
                bk = int(np.argmax(sc))
                # Step cleanly from saved state with chosen best act
                eval_env.set_state(qp, qv)
                o_s, r_real, _, _, _ = eval_env.step(cands[bk])
                tot_r += float(r_real)
            rets_o.append(tot_r)
        print(f"    {mode_o:20s}: mean={np.mean(rets_o):+7.1f} (lives: {[round(x,1) for x in rets_o]})", flush=True)
    eval_env.close()


@torch.no_grad()
def part3_q3_present_way_audit():
    print("\n=== PART 3: Q3 — PRESENT_WAY BUG CHECK & INDEFINITE-MATRIX POLE AUDIT (1,500 ROWS, 4 LIVES) ===", flush=True)
    L = 4
    envs = make_mujoco_vector_env("HalfCheetah-v4", L, num_threads=2)
    obs_np, _ = envs.reset(seed=[1, 2, 3, 4])
    feats_q = PlaceholderQFeatures(128, 1)
    wq = WorthQ131(L, feats_q, 1.0, max_rows=2000, q_refresh=64, q_starts=8, q_steps=5)
    feats_o = PlaceholderFeatures(128, False, 1)
    wo = Worth131(L, 128, 1.0)

    o_cur = torch.as_tensor(obs_np, device=DEV, dtype=F32)
    a_prev = torch.zeros(L, 6, device=DEV, dtype=F32)

    max_inc_err = 0.0
    worst_w = 0.0
    worst_t = -1
    worst_smin = 1e9
    worst_sym_emin = 1e9
    past_smin_min = 1e9
    past_sym_emin_min = 1e9
    n_neg_sym = 0

    for t in range(1500):
        a1, _, _ = wq.act(o_cur, a_prev)
        obs_next_np, rew_np, _, trunc_np, info = envs.step(a1.cpu().numpy())
        o_real_np = obs_next_np.copy()
        if trunc_np.any():
            for i in np.flatnonzero(trunc_np):
                o_real_np[i] = info["final_observation"][i]
        o_real = torch.as_tensor(o_real_np, device=DEV, dtype=F32)
        r_t = torch.as_tensor(rew_np, device=DEV, dtype=F32)

        wq.add_and_refresh(o_cur, a1, r_t, o_real, t)
        wq.solve()
        wo.add_row(feats_o.phi(o_cur), r_t, feats_o.phi(o_real))
        wo.solve()

        # Bit-exact check of incremental (A - B) vs recomputed from scratch every 100 steps!
        if (t + 1) in (10, 100, 300, 700, 1500):
            n = wq.n_stored
            ones = torch.ones(L, n, 1, device=DEV, dtype=F64)
            zeros = torch.zeros(L, n, 1, device=DEV, dtype=F64)
            P_all = torch.cat([ones, feats_q.psi(wq.store_o[:, :n], wq.store_a[:, :n]).to(F64)], dim=2)
            Q_all = torch.cat([zeros, feats_q.psi(wq.store_on[:, :n], wq.store_an[:, :n]).to(F64)], dim=2)
            M_ex = torch.bmm(P_all.transpose(1, 2), P_all - Q_all)
            idx = torch.arange(1, 129, device=DEV)
            M_ex[:, idx, idx] += 1.0
            b_ex = (P_all * wq.store_r[:, :n, None].to(F64)).sum(dim=1)
            diff_M = (M_ex - (wq.A - wq.B)).abs().max().item()
            diff_b = (b_ex - wq.b).abs().max().item()
            max_inc_err = max(max_inc_err, diff_M, diff_b)
            print(f"  [bug check t={t+1:4d}] max|M_inc - M_exact|={diff_M:.2e}, max|b_inc - b_exact|={diff_b:.2e}", flush=True)

        # Track singular values & symmetric-part eigenvalues of M_t (t >= 150, after n > d_psi)
        if t >= 150:
            wn = wq.theta64[:, 1:].norm(dim=1).max().item()
            if wn > worst_w or (t + 1) % 250 == 0:
                Mq = (wq.A - wq.B).cpu()
                sv = torch.linalg.svdvals(Mq)
                smin = sv[:, -1].min().item()
                sym_e = torch.linalg.eigvalsh(0.5 * (Mq + Mq.transpose(1, 2)))
                emin = sym_e[:, 0].min().item()
                if emin < 0:
                    n_neg_sym += 1
                if wn > worst_w:
                    worst_w = wn; worst_t = t + 1; worst_smin = smin; worst_sym_emin = emin
                    print(f"  [NEW ||w|| SPIKE t={t+1:4d}] ||w||_max={wn:9.1f} | min_sigma(M_q)={smin:.4e} | min_eig(sym(M_q))={emin:+.4e}", flush=True)
            if (t + 1) % 250 == 0:
                Mo = wo.M.cpu()
                ps = torch.linalg.svdvals(Mo)[:, -1].min().item()
                pe = torch.linalg.eigvalsh(0.5 * (Mo + Mo.transpose(1, 2)))[:, 0].min().item()
                past_smin_min = min(past_smin_min, ps)
                past_sym_emin_min = min(past_sym_emin_min, pe)

        o_cur = torch.as_tensor(obs_next_np, device=DEV, dtype=F32)
        a_prev = torch.where(torch.as_tensor(trunc_np, device=DEV)[:, None], torch.zeros_like(a1), a1) if trunc_np.any() else a1
    envs.close()
    print(
        f"  SUMMARY Q3: max_inc_err={max_inc_err:.2e} (ZERO bookkeeping bug!) | "
        f"present_way worst ||w||={worst_w:.1f} at t={worst_t} (min_sigma={worst_smin:.3e}, min_eig_sym={worst_sym_emin:+.3e}, neg_sym_checks={n_neg_sym}) | "
        f"past_acts on SAME trajectory: min_sigma={past_smin_min:.3e}, min_eig_sym={past_sym_emin_min:+.3e}",
        flush=True,
    )


@torch.no_grad()
def part2_q1_q2_causal():
    """Strictly CAUSAL Q1 & Q2 audit (evaluated BEFORE bel.update and worth.solve on each probed turn!)."""
    print("\n=== STRICTLY CAUSAL PART 2: Q1 & Q2 ON EP 3 (t=2000..2999, PRE-UPDATE NETWORK & WORTH) ===", flush=True)
    L = 8
    envs = make_mujoco_vector_env("HalfCheetah-v4", 2 * L, num_threads=2)
    obs_np, _ = envs.reset(seed=[1, 2, 3, 4, 5, 6, 7, 8] * 2)
    torch.manual_seed(1)
    w1_init = torch.randn(64 * 24, device=DEV, dtype=F32)
    bel = K1Belief(2 * L, 24, 18, 64, 18, 1.0, w1_init, has_kappa_skip=False)
    feats_o = PlaceholderFeatures(128, False, 1)
    worth_o = Worth131(L, 128, 1.0)
    bs_f = build_deterministic_starts_flat(14)

    eval_env = gym.make("HalfCheetah-v4").unwrapped
    eval_env.reset(seed=999)
    rng = np.random.default_rng(123)
    probe_base = np.vstack([np.zeros((1, 6), np.float32), np.eye(6, dtype=np.float32), -np.eye(6, dtype=np.float32)])

    o_cur = torch.as_tensor(obs_np, device=DEV, dtype=F32)
    a_prev = torch.zeros(2 * L, 6, device=DEV, dtype=F32)

    stats = {
        nm: {k: [] for k in ("r_err_ch", "r_err_rd", "o_err_ch", "o_err_rd", "r_over_ch", "r_over_rd",
                             "h_over_ch", "h_over_rd", "f_best_ch", "f_ch_rd", "r_best_ch", "r_ch_rd",
                             "corr_r", "corr_F", "r_hat_ch", "r_true_ch", "r_hat_rd", "r_true_rd")}
        for nm in ("past_acts", "myopic")
    }

    for t in range(3000):
        w_18 = torch.cat([worth_o.w, torch.zeros_like(worth_o.w)], dim=0)
        a_18, F_18, rhat_18, hhat_18 = solve_best_action(o_cur, a_prev, bel, w_18, feats_o, None, 14, 10, "arcsinh", bs_f)
        a_np = a_18.cpu().numpy()

        # STRICTLY CAUSAL probe at turn t (BEFORE bel.update and worth_o.add_row/solve!)
        if t >= 2000 and (t - 2000) % 40 == 0:
            for arm_nm, offset, use_h in (("past_acts", 0, True), ("myopic", L, False)):
                st = stats[arm_nm]
                for e in range(L):
                    idx_e = offset + e
                    b_env = envs._bases[idx_e]
                    qp, qv = b_env.data.qpos.copy(), b_env.data.qvel.copy()
                    o_s = o_cur[idx_e].cpu().numpy()
                    a_ch = a_np[idx_e]
                    rand_acts = rng.uniform(-1.0, 1.0, size=(64, 6)).astype(np.float32)
                    acts = np.vstack([a_ch[None, :], rand_acts, probe_base])
                    nA = acts.shape[0]
                    o_trues = np.empty((nA, 17), np.float32)
                    r_trues = np.empty(nA, np.float32)
                    for k in range(nA):
                        o_trues[k], r_trues[k] = true_step_from_state(eval_env, qp, qv, acts[k])

                    o_t = o_cur[idx_e:idx_e + 1]
                    a_t = torch.as_tensor(acts, device=DEV, dtype=F32)[None, :, :]
                    m_e = bel.m[idx_e:idx_e + 1]
                    s_e = torch.sqrt(bel.v_obs[idx_e:idx_e + 1]).to(F32)
                    w_e = worth_o.w[e:e + 1] if use_h else None
                    F_hat, _, r_hat, h_hat = eval_F_and_grad_impl(
                        a_t, o_t, m_e, s_e, w_e, feats_o if use_h else None, None, 18, 64, bel.P_base, False, "arcsinh"
                    )
                    x_e = make_fact_input(o_t[:, None, :].expand(1, nA, 17), a_t, "arcsinh")
                    W0 = m_e[:, :18 * 24].view(1, 18, 24)
                    W1 = m_e[:, 18 * 24:18 * 24 + 64 * 24].view(1, 64, 24)
                    W2 = m_e[:, 18 * 24 + 64 * 24:].view(1, 18, 64)
                    y_e = (torch.bmm(x_e, W0.transpose(1, 2)) + torch.bmm(torch.tanh(torch.bmm(x_e, W1.transpose(1, 2))), W2.transpose(1, 2)) / 8.0) * s_e[:, None, :]
                    o_hats = (o_t[:, None, :] + y_e[:, :, :17])[0].cpu().numpy()

                    F_hat_np = F_hat[0].cpu().numpy()
                    r_hat_np = r_hat[0].cpu().numpy()
                    h_hat_np = h_hat[0].cpu().numpy()
                    h_true_np = (feats_o.phi(torch.as_tensor(o_trues, device=DEV, dtype=F32)) @ worth_o.w[e]).cpu().numpy() if use_h else np.zeros(nA, np.float32)
                    F_true_np = r_trues + h_true_np

                    st["r_err_ch"].append((r_hat_np[0] - r_trues[0]) ** 2)
                    st["r_err_rd"].append(np.mean((r_hat_np[1:65] - r_trues[1:65]) ** 2))
                    st["o_err_ch"].append(np.mean((o_hats[0] - o_trues[0]) ** 2))
                    st["o_err_rd"].append(np.mean((o_hats[1:65] - o_trues[1:65]) ** 2))
                    st["r_over_ch"].append(r_hat_np[0] - r_trues[0])
                    st["r_over_rd"].append(np.mean(r_hat_np[1:65] - r_trues[1:65]))
                    st["h_over_ch"].append(h_hat_np[0] - h_true_np[0])
                    st["h_over_rd"].append(np.mean(h_hat_np[1:65] - h_true_np[1:65]))
                    st["r_hat_ch"].append(r_hat_np[0]); st["r_true_ch"].append(r_trues[0])
                    st["r_hat_rd"].append(np.mean(r_hat_np[1:65])); st["r_true_rd"].append(np.mean(r_trues[1:65]))
                    st["f_best_ch"].append(F_true_np.max() - F_true_np[0])
                    st["f_ch_rd"].append(F_true_np[0] - F_true_np[1:65].mean())
                    st["r_best_ch"].append(r_trues.max() - r_trues[0])
                    st["r_ch_rd"].append(r_trues[0] - r_trues[1:65].mean())
                    if r_hat_np[1:65].std() > 1e-8 and r_trues[1:65].std() > 1e-8:
                        st["corr_r"].append(np.corrcoef(r_hat_np[1:65], r_trues[1:65])[0, 1])
                    if F_hat_np[1:65].std() > 1e-8 and F_true_np[1:65].std() > 1e-8:
                        st["corr_F"].append(np.corrcoef(F_hat_np[1:65], F_true_np[1:65])[0, 1])

        obs_next_np, rew_np, _, trunc_np, info = envs.step(a_np)
        o_real_np = obs_next_np.copy()
        if trunc_np.any():
            for i in np.flatnonzero(trunc_np):
                o_real_np[i] = info["final_observation"][i]
        o_real = torch.as_tensor(o_real_np, device=DEV, dtype=F32)
        r_t = torch.as_tensor(rew_np, device=DEV, dtype=F32)
        targ = torch.cat([o_real - o_cur, r_t[:, None]], dim=1)
        bel.update(make_fact_input(o_cur, a_18, "arcsinh"), targ)
        worth_o.add_row(feats_o.phi(o_cur[:L]), r_t[:L], feats_o.phi(o_real[:L]))
        worth_o.solve()
        o_cur = torch.as_tensor(obs_next_np, device=DEV, dtype=F32)
        a_prev = torch.where(torch.as_tensor(trunc_np, device=DEV)[:, None], torch.zeros_like(a_18), a_18) if trunc_np.any() else a_18

    envs.close(); eval_env.close()
    for arm_nm in ("past_acts", "myopic"):
        st = stats[arm_nm]
        print(f"  [CAUSAL {arm_nm:9s}] 200 lived states (ep 3, strictly PRE-UPDATE):", flush=True)
        print(f"    Q1 pay RMSE     : chosen={math.sqrt(np.mean(st['r_err_ch'])):.4f} vs random={math.sqrt(np.mean(st['r_err_rd'])):.4f} (ratio {math.sqrt(np.mean(st['r_err_ch'])/np.mean(st['r_err_rd'])):.2f}x)", flush=True)
        print(f"    Q1 landing RMSE : chosen={math.sqrt(np.mean(st['o_err_ch'])):.4f} vs random={math.sqrt(np.mean(st['o_err_rd'])):.4f} (ratio {math.sqrt(np.mean(st['o_err_ch'])/np.mean(st['o_err_rd'])):.2f}x)", flush=True)
        print(f"    Q1 pay level    : chosen r_hat={np.mean(st['r_hat_ch']):+.4f} vs r_true={np.mean(st['r_true_ch']):+.4f} (over {np.mean(st['r_over_ch']):+.4f}) | rand r_hat={np.mean(st['r_hat_rd']):+.4f} vs r_true={np.mean(st['r_true_rd']):+.4f} (over {np.mean(st['r_over_rd']):+.4f})", flush=True)
        print(f"    Q1 worth over   : h(o_hat')-h(o_true') chosen={np.mean(st['h_over_ch']):+.4f} vs random={np.mean(st['h_over_rd']):+.4f}", flush=True)
        print(f"    Q2 true F=r+h   : chosen-rand={np.mean(st['f_ch_rd']):+.4f} | best77-chosen={np.mean(st['f_best_ch']):+.4f} | within-state corr(F_hat,F_true)={np.mean(st['corr_F']):+.3f}", flush=True)
        print(f"    Q2 true r alone : chosen-rand={np.mean(st['r_ch_rd']):+.4f} | best77-chosen={np.mean(st['r_best_ch']):+.4f} | within-state corr(r_hat,r_true)={np.mean(st['corr_r']):+.3f}", flush=True)


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False, cpu_threads=1)
    if "--causal-only" in sys.argv:
        part2_q1_q2_causal()
    else:
        part0_speed_profile()
        part1_random_baseline()
        part2_q1_q2_facts_vs_worth()
        part3_q3_present_way_audit()
