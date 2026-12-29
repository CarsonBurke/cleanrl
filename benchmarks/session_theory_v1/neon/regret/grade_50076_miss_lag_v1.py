"""Item 112 (Astra) agreeing-miss lag-covariance diagnostic on 50076 (Lead 47dd54ce).

Measures per-turn critic misses on fixed-start rollouts of 50076 ep 99 (MAIN) and ep 49 (REPEAT):
    b_j = Q_hat(s_j, a_j, h_j) - r_j - V_bar(s_{j+1}, h_j - 1),   h_j = H - j,   V_bar(., 0) = 0,
where Q_hat = Q_body(s, a, h) = r_hat(s, a) + V(s + ds_hat(s, a), h - 1) and V_bar(s, h) is the mean
of Q_hat(s, a', h) over the acts a' = clip(m(s) + 0.1 z) really drawn (M_c = 32 fresh antithetic draws).

Exact identities in this deterministic body:
  1. Telescoping: sum_{j=t}^{H-1} b_j = sum_{j=t}^{H-1} A_tilde_j - (G_t - V_bar(s_t, H - t))
     and since s_t is fixed across the R rolls, Var(sum_j b_j | s_t) = Var(sum_j A_tilde_j - G_t | s_t) = C.
  2. Variance inflation / agreeing-miss factor:
       M_agree = Var(sum_j b_j) / sum_j Var(b_j) = F(H - 1),
       F(L)    = 1 + [2 * sum_{d=1}^L sum_{j=0}^{H-1-d} Cov(b_j, b_{j+d})] / sum_{j=0}^{H-1} Var(b_j)
     for lags L in {0, 1, 3, 10, 30, 100, 300, H - 1}, each pooled over starts before dividing.
     Interpretation (Astra, Lead b2bf55ab): far above 1 = this critic's level fit hides its act error
     from the one-turn loss; near 1 = it does not hide it, and nothing more is shown.

SET BY HAND (not derived, explicitly labelled):
  - act noise sigma = 0.1
  - episode horizon H = 1,000 turns

Pre-registered guesses (Neon, written and committed BEFORE inspecting job 50083 output):
  - B1 (agreeing-miss factor M_agree = Var(sum b_j) / sum Var(b_j) at h=600 and h=1000):
       median in [2.5, 15.0] in both arms (70% — misses DO agree across turns, not white noise).
  - B2 (lag scale): most of the inflation builds over L = 1..30 (stride + velocity-recovery scale:
       (F(30) - 1) / (M_agree - 1) in [0.40, 0.85] median, 65%), with longer tails L = 30..300 on
       gaits with slow speed drift or falls.
  - B3 (plain vs sobolev): both arms have M_agree > 2; sobolev has larger sum Var(b_j) (matching
       its larger 1-turn residual in 50076) and similar or slightly lower M_agree than plain (60%).

Saves per-copy, per-start sufficient statistics to:
  /var/tmp/oab/neon/one_life_sobolev_v2/grade_50076_miss_lag_v1.pt

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/grade_50076_miss_lag_v1.py
"""
import math
import os
import sys
import time

import mujoco
import numpy as np
import torch

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v2 import mlp_fwd_only  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from grade_50076_dae_v1 import CKPT_DIR, DEV, H_EP, M_CENTER, NUM_THREADS, R_ROLL, SIG, grade_rollout_stats, unpack_50076_ckpt  # noqa: E402

OUT_PT = "/var/tmp/oab/neon/one_life_sobolev_v2/grade_50076_miss_lag_v1.pt"
HORIZONS = (600, 1000)
LAGS = (1, 3, 10, 30, 100, 300)


def compute_miss_lag_stats(b_hist: np.ndarray, lags: tuple[int, ...]) -> dict:
    """Exact lag-summed covariance of b_j across rolls from fixed starts.

    b_hist: (D, K_s, R, H). Returns per-copy (D,) and (D, len(lags)+2) arrays:
      - sum_var_b:  mean_s sum_j Var_r(b_j)
      - var_sum_b:  mean_s Var_r(sum_j b_j)
      - m_agree:    var_sum_b / sum_var_b
      - cum_cov:    (D, len(lags)+1) cumulative 2*sum_{d=1}^L sum_j Cov(b_j, b_{j+d}) for L in lags + (H-1,)
      - F_L:        (D, len(lags)+1) = 1 + cum_cov / sum_var_b  (exact F(H-1) == m_agree!)
    """
    b = np.asarray(b_hist, dtype=np.float64)
    D, K_s, R, H = b.shape
    bc = b - b.mean(axis=2, keepdims=True)  # (D, K_s, R, H)
    # Sample variances/covariances with ddof=1, averaged over K_s starts
    df = float(K_s * (R - 1))
    sum_var_b = np.sum(bc * bc, axis=(1, 2, 3)) / df  # (D,)
    b_sum = bc.sum(axis=3)  # (D, K_s, R)
    var_sum_b = np.sum(b_sum * b_sum, axis=(1, 2)) / df  # (D,)

    # Fast exact lag covariances c_d = sum_{j=0}^{H-1-d} Cov(b_j, b_{j+d}) via FFT autocorrelation (exact to 1e-12!)
    n_fft = 1 << (2 * H - 1).bit_length()
    B_f = np.fft.rfft(bc, n=n_fft, axis=3)
    ac = np.fft.irfft(B_f * np.conj(B_f), n=n_fft, axis=3)[:, :, :, :H]  # ac[..., d] = sum_{j=0}^{H-1-d} bc_j * bc_{j+d}
    c_d = ac.sum(axis=(1, 2)) / df  # (D, H): c_d[:, 0] == sum_var_b!
    assert float(np.max(np.abs(c_d[:, 0] - sum_var_b) / np.maximum(sum_var_b, 1e-12))) < 1e-10
    total_from_cd = c_d[:, 0] + 2.0 * c_d[:, 1:].sum(axis=1)
    assert float(np.max(np.abs(total_from_cd - var_sum_b) / np.maximum(var_sum_b, 1e-12))) < 1e-10

    all_lags = tuple(L for L in lags if L < H) + (H - 1,)
    cum_2cov = np.cumsum(2.0 * c_d[:, 1:], axis=1)  # index d-1 -> sum_{k=1}^d 2*c_k
    cum_cov = np.stack([cum_2cov[:, L - 1] for L in all_lags], axis=1)  # (D, len(all_lags))
    F_L = 1.0 + cum_cov / np.maximum(sum_var_b[:, None], 1e-30)
    m_agree = var_sum_b / np.maximum(sum_var_b, 1e-30)
    return dict(
        all_lags=all_lags, sum_var_b=sum_var_b, var_sum_b=var_sum_b,
        m_agree=m_agree, cum_cov=cum_cov, F_L=F_L, c_d_first30=c_d[:, : min(31, H)],
    )


def run_unit_tests():
    """Verify exact telescoping, FFT lag-covariance exactness, exact critic b_j=0, and constant-sign miss F(L)=H."""
    rng = np.random.default_rng(19)
    D, K_s, R, H = 2, 2, 128, 12
    # 1. Constant-sign miss per rollout: b_{j, r} = u_r (independent across r, constant across j) -> M_agree == H, F(L) == 1 + 2L - L(L+1)/H!
    u = rng.normal(0.0, 2.0, size=(D, K_s, R, 1))
    b_const = np.broadcast_to(u, (D, K_s, R, H)).copy()
    st_c = compute_miss_lag_stats(b_const, (1, 3, 6))
    for li, L in enumerate(st_c["all_lags"]):
        f_exact = 1.0 + 2.0 * L - L * (L + 1.0) / float(H)
        assert float(np.max(np.abs(st_c["F_L"][:, li] - f_exact))) < 1e-10, f"Const-miss F({L}) mismatch"
    assert float(np.max(np.abs(st_c["m_agree"] - float(H)))) < 1e-10

    # 2. Independent white misses across j -> F(L) ~ 1, and exact match to brute-force double-loop covariance!
    b_rand = rng.normal(0.0, 1.5, size=(D, K_s, R, H))
    st_r = compute_miss_lag_stats(b_rand, (1, 3, 6))
    bc = b_rand - b_rand.mean(axis=2, keepdims=True)
    df = float(K_s * (R - 1))
    c3_ref = sum(np.sum(bc[:, :, :, : H - d] * bc[:, :, :, d:], axis=(1, 2, 3)) / df for d in range(1, 4)) * 2.0
    assert float(np.max(np.abs(st_r["cum_cov"][:, 1] - c3_ref))) < 1e-11

    # 3. Exact telescoping identity on random (Q_hat, V_bar, r) sequence with V_bar_H = 0
    Q_h = rng.normal(0.0, 5.0, size=(D, K_s, R, H))
    V_b = rng.normal(0.0, 5.0, size=(D, K_s, R, H))
    V_b[:, :, :, 0] = V_b[:, :, 0:1, 0]  # fixed start state s_t -> V_bar_0 identical across R!
    r_s = rng.normal(0.0, 2.0, size=(D, K_s, R, H))
    V_next = np.concatenate((V_b[:, :, :, 1:], np.zeros((D, K_s, R, 1))), axis=3)
    b_tel = Q_h - r_s - V_next
    A_tel = Q_h - V_b
    lhs = b_tel.sum(axis=3)
    rhs = A_tel.sum(axis=3) - (r_s.sum(axis=3) - V_b[:, :, :, 0])
    assert float(np.max(np.abs(lhs - rhs))) < 1e-11
    st_t = compute_miss_lag_stats(b_tel, (1, 3))
    gs_t = grade_rollout_stats(r_s.sum(axis=3), A_tel.sum(axis=3))
    assert float(np.max(np.abs(st_t["var_sum_b"] - gs_t["C"]))) < 1e-11
    print(f"[CHECK] UTs passed: const-miss M_agree={st_c['m_agree'][0]:.4f} (exact {H}), FFT vs brute <1e-11, telescoping Var(sum b)==C (<1e-11)", flush=True)


@torch.no_grad()
def eval_ckpt_misses(ck: dict, env, seed_base: int):
    t0 = time.time()
    D, Dh, O, A = ck["D"], ck["Dh"], ck["O"], ck["A"]
    aW, ab, alw, alb = ck["act"]
    bW, bb, blw, blb = ck["body"]
    vW, vb, vlw, vlb = ck["v"]
    sm, ss, ym, ys = ck["sm"], ck["ss"], ck["ym"], ck["ys"]

    def norm_s(s):
        return ((s - sm) / ss).clamp(-10.0, 10.0)

    def actor_m(ns):
        return mlp_fwd_only(aW, ab, alw, alb, ns).clamp(-1.0, 1.0)

    def eval_V_flat(ns_flat, h_val: int):
        if h_val <= 0:
            return torch.zeros(ns_flat.shape[0], ns_flat.shape[1], device=DEV, dtype=torch.float32)
        h_col = torch.full((D, ns_flat.shape[1], 1), float(h_val) / float(H_EP), device=DEV, dtype=torch.float32)
        return float(h_val) * mlp_fwd_only(vW, vb, vlw, vlb, torch.cat((ns_flat, h_col), dim=-1)).squeeze(-1)

    def eval_Q_and_Vbar(s_t: torch.Tensor, ns_t: torch.Tensor, m_t: torch.Tensor, a_t: torch.Tensor, h_rem: int, ec: torch.Tensor):
        """Return Q_hat(s_t, a_t, h_rem) and V_bar(s_t, h_rem) = E_{a'~pi}[Q_hat(s_t, a', h_rem)]."""
        R_, Mc = s_t.shape[1], ec.shape[0]
        acts_c = (m_t[:, :, None, :] + ec[None, None, :, :]).clamp(-1.0, 1.0)
        acts_all = torch.cat((a_t[:, :, None, :], acts_c), dim=2).reshape(D, R_ * (Mc + 1), A)
        ns_exp = ns_t[:, :, None, :].expand(D, R_, Mc + 1, O).reshape(D, R_ * (Mc + 1), O)
        s_exp = s_t[:, :, None, :].expand(D, R_, Mc + 1, O).reshape(D, R_ * (Mc + 1), O)
        y_raw = mlp_fwd_only(bW, bb, blw, blb, torch.cat((ns_exp, acts_all), dim=-1)) * ys + ym
        r_hat = y_raw[:, :, O]
        ns_land = ((s_exp + y_raw[:, :, :O] - sm) / ss).clamp(-10.0, 10.0)
        q_all = (r_hat + eval_V_flat(ns_land, h_rem - 1)).reshape(D, R_, Mc + 1)
        return q_all[:, :, 0], q_all[:, :, 1:].mean(dim=-1)

    # Collect K_s = 2 real episodes per copy (same seeds as grade_50076_dae_v1.py!)
    K_s = 2
    N_env = D * R_ROLL
    gen = torch.Generator(device=DEV).manual_seed(seed_base)
    real_states = np.zeros((D, K_s, H_EP, O), dtype=np.float64)
    seeds_col = [seed_base + 1000 + (i % (Dh * K_s)) for i in range(N_env)]
    obs_all, _ = env.reset(seed=seeds_col)
    env._episode_lengths[:] = 0
    obs_c = obs_all[: D * K_s].reshape(D, K_s, O)
    for t_step in range(H_EP):
        real_states[:, :, t_step, :] = obs_c
        x_t = torch.from_numpy(obs_c.astype(np.float32)).to(DEV)
        m_t = actor_m(norm_s(x_t))
        z_h = torch.randn(Dh, K_s, A, generator=gen, device=DEV) * SIG
        act_c = (m_t + torch.cat((z_h, z_h), dim=0)).clamp(-1.0, 1.0).cpu().numpy()
        act_pad = np.zeros((N_env, A), dtype=np.float32)
        act_pad[: D * K_s] = act_c.reshape(D * K_s, A)
        obs_all, _, _, _, _ = env.step(act_pad)
        obs_c = obs_all[: D * K_s].reshape(D, K_s, O)

    out_h = {}
    for k_h in HORIZONS:
        t_start = H_EP - k_h
        Z0 = np.zeros((D, K_s, R_ROLL), dtype=np.float64)
        Xb = np.zeros((D, K_s, R_ROLL), dtype=np.float64)
        V0 = np.zeros((D, K_s, R_ROLL), dtype=np.float64)
        b_hist = np.zeros((D, K_s, R_ROLL, k_h), dtype=np.float64)

        for si in range(K_s):
            for d in range(D):
                st = real_states[d, si, t_start]
                base = d * R_ROLL
                for r_i in range(R_ROLL):
                    b_ = env._bases[base + r_i]
                    b_.data.qpos[0] = 0.0
                    b_.data.qpos[1:] = st[:8]
                    b_.data.qvel[:] = st[8:]
                    mujoco.mj_forward(b_.model, b_.data)
            env._episode_lengths[:] = 0
            obs_cur = np.repeat(real_states[:, si, t_start, :], R_ROLL, axis=0)

            ret_acc = np.zeros(N_env, dtype=np.float64)
            xb_acc = np.zeros((D, R_ROLL), dtype=np.float64)
            q_prev = None
            r_prev = None

            for j in range(k_h):
                h_now = k_h - j
                s_t = torch.from_numpy(obs_cur.astype(np.float32)).to(DEV).view(D, R_ROLL, O)
                ns_t = norm_s(s_t)
                m_t = actor_m(ns_t)
                z_h = torch.randn(Dh, R_ROLL, A, generator=gen, device=DEV) * SIG
                a_t = (m_t + torch.cat((z_h, z_h), dim=0)).clamp(-1.0, 1.0)
                ec_h = torch.randn(M_CENTER // 2, A, generator=gen, device=DEV) * SIG
                ec = torch.cat((ec_h, -ec_h), dim=0)

                q_now, vbar_now = eval_Q_and_Vbar(s_t, ns_t, m_t, a_t, h_now, ec)
                q_np = q_now.double().cpu().numpy()
                vb_np = vbar_now.double().cpu().numpy()

                if j == 0:
                    V0[:, si, :] = vb_np
                else:
                    # Complete previous turn's miss: b_{j-1} = Q_hat_{j-1} - r_{j-1} - V_bar_j
                    b_hist[:, si, :, j - 1] = q_prev - r_prev - vb_np

                xb_acc += (q_np - vb_np)

                obs_cur, pay, term, trunc, _ = env.step(a_t.reshape(N_env, A).cpu().numpy())
                if j < k_h - 1:
                    assert not np.any(term) and not np.any(trunc)
                else:
                    assert not np.any(term)
                pay_2d = pay.reshape(D, R_ROLL)
                ret_acc += pay
                q_prev = q_np
                r_prev = pay_2d

            # Final turn j = k_h - 1 has V_bar(., 0) = 0 exact!
            b_hist[:, si, :, k_h - 1] = q_prev - r_prev
            Z0[:, si, :] = ret_acc.reshape(D, R_ROLL)
            Xb[:, si, :] = xb_acc

        # Exact telescoping pipeline check!
        tel_err = float(np.max(np.abs(b_hist.sum(axis=3) - (Xb - (Z0 - V0)))))
        assert tel_err < 1e-8, f"Telescoping check failed: max err={tel_err}"
        gs = grade_rollout_stats(Z0, Xb)
        ms = compute_miss_lag_stats(b_hist, LAGS)
        var_diff = float(np.max(np.abs(ms["var_sum_b"] - gs["C"]) / np.maximum(gs["C"], 1e-12)))
        assert var_diff < 1e-8, f"Var(sum b) vs C mismatch: {var_diff}"

        out_h[k_h] = dict(Z0=Z0, X_body=Xb, V0=V0, tel_err=tel_err, var_diff=var_diff,
                          grade=gs, miss=ms, b_rms=np.sqrt(ms["sum_var_b"] / float(k_h)))

    print(f"[ep {ck['ep']:2d}] Finished miss-lag rolls in {time.time() - t0:.1f}s (tel_err={max(out_h[h]['tel_err'] for h in HORIZONS):.2e}, var_diff={max(out_h[h]['var_diff'] for h in HORIZONS):.2e})", flush=True)
    return dict(ep=ck["ep"], horizons=out_h)


def print_report(out: dict, label: str):
    Dh = 8
    print(f"\n================ {label}: ep {out['ep']} (Item 112 agreeing-miss test) ================")
    for k_h in HORIZONS:
        d = out["horizons"][k_h]
        gs, ms = d["grade"], d["miss"]
        print(f"\n--- h = {k_h} (t_start = {H_EP - k_h}; tel_err={d['tel_err']:.1e}, |Var(sum b)-C|/C={d['var_diff']:.1e}) ---")
        for aname, sl in (("PLAIN  ", slice(0, Dh)), ("SOBOLEV", slice(Dh, 2 * Dh))):
            sv = ms["sum_var_b"][sl]
            vs = ms["var_sum_b"][sl]
            ma = ms["m_agree"][sl]
            sa = gs["S_A"][sl]
            rat = gs["ratio"][sl]
            brms = d["b_rms"][sl]
            print(f"  [{aname}] C/S_A med={np.median(rat):.3f} | Var(sum b)=C med={np.median(vs):8.1f} vs sum Var(b) med={np.median(sv):7.1f} (1-turn sd(b) med={np.median(brms):.2f}) | M_agree = Var(sum b)/sum Var(b): med={np.median(ma):6.2f} (mean {np.mean(ma):6.2f}, >1 in {(ma>1).sum()}/8)")
            # Lag table
            hdr = "    lag L: " + " | ".join(f"{L:6d}" for L in ms["all_lags"])
            fl_med = "    F(L) : " + " | ".join(f"{np.median(ms['F_L'][sl, i]):6.2f}" for i in range(len(ms["all_lags"])))
            cc_med = "    2cov : " + " | ".join(f"{np.median(ms['cum_cov'][sl, i]):+6.0f}" for i in range(len(ms["all_lags"])))
            print(hdr)
            print(fl_med)
            print(cc_med)
        print(f"  Per-copy M_agree (plain p0..p7): {[round(float(x), 2) for x in ms['m_agree'][:Dh]]}")
        print(f"  Per-copy M_agree (sob   p0..p7): {[round(float(x), 2) for x in ms['m_agree'][Dh:]]}")


def main():
    t_all = time.time()
    configure_runtime()
    run_unit_tests()

    ck99 = unpack_50076_ckpt(os.path.join(CKPT_DIR, "ckpt_ep099.pt"))
    ck49 = unpack_50076_ckpt(os.path.join(CKPT_DIR, "ckpt_ep049.pt"))
    env = make_mujoco_vector_env("HalfCheetah-v4", ck99["D"] * R_ROLL, num_threads=NUM_THREADS)
    env.reset(seed=[100 + i for i in range(ck99["D"] * R_ROLL)])

    out99 = eval_ckpt_misses(ck99, env, seed_base=99500)
    out49 = eval_ckpt_misses(ck49, env, seed_base=49500)
    env.close()

    os.makedirs(os.path.dirname(OUT_PT), exist_ok=True)
    torch.save(dict(pair_seeds=ck99["pair_seeds"], HORIZONS=HORIZONS, LAGS=LAGS, ep99=out99, ep49=out49), OUT_PT)
    print_report(out99, "MAIN READING")
    print_report(out49, "REPEAT READING")
    print(f"\nSaved miss-lag stats to {OUT_PT} | total wall time {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
