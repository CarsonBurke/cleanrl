"""The measurement of hc_act_worth_noisy.py on TD7's own critic and rule (reference only). DIR is its saved model, EP is ignored.

Noisy-continuation act-contrast audit (reuses bamdp/hc_act_worth.py setup + exact raw MjData threading).

Measures, at 160 recent lived places (same rng(3) selection as hc_act_worth.py), the effect of moving
one joint by +-c (default 0.1) for one turn, followed by the frozen rule WITH later act noise (std=0.1)
averaged over M=16 independent noise draws (common random numbers across +, -, and 0 for each draw).

Reports at H in (1, 2, 5, 10, 20, 50, 100, 200):
  - single-draw rms vs 16-draw mean rms vs exact MC standard error & noise-corrected true_rms
    (directly tests whether the expected effect levels off with horizon once chaotic tails average out)
  - Pearson r, Spearman rho, sign agreement with model contrast, and corr with H=50 and H=200
  - Even part (curvature around m: (G+ + G-)/2 - G0) vs model curvature (tests whether q knows
    curvature at its own converged peak m(s) even when first-order slope residual is near zero).

Usage:
  .venv/bin/python -u /var/tmp/oab/neon/hc_act_worth_noisy.py DIR EP [C=0.1] [LATER_STD=0.1] [M_DRAWS=16]
"""
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import gymnasium as gym
import mujoco
import numpy as np
import torch

sys.path.insert(0, ".")

dev = torch.device("cuda")
TH = 6


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x.ravel())).astype(np.float64)
    ry = np.argsort(np.argsort(y.ravel())).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    t0 = time.perf_counter()
    d = sys.argv[1]
    ep = int(sys.argv[2])
    c = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
    later_std = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1
    M_DRAWS = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    N, T = 160, 200
    HORIZONS = (1, 2, 5, 10, 20, 50, 100, 200)

    from cleanrl.td7_continuous_action import Actor, Critic, Encoder

    torch.set_grad_enabled(False)
    C = torch.load(d, map_location=dev, weights_only=False)
    actor, enc, critic = Actor(17, 6).to(dev), Encoder(17, 6).to(dev), Critic(17, 6).to(dev)
    actor.load_state_dict(C["actor"]), enc.load_state_dict(C["encoder"]), critic.load_state_dict(C["critic"])
    st = [None, None]
    pi = lambda s, *_: actor(s, enc.zs(s))

    def Q(s, x):
        zs = enc.zs(s)
        return critic(s, x, enc.zsa(zs, x), zs).mean(1)

    # Places: the last 3,000 turns' worth of the rule as it is, with its own act noise.
    env0, S = gym.make("HalfCheetah-v4"), []
    rg = np.random.default_rng(7)
    for e in range(3):
        o, _ = env0.reset(seed=100 + e)
        R = 0.0
        for t in range(1000):
            S.append(o)
            x = pi(torch.as_tensor(o[None], dtype=torch.float32, device=dev))[0].cpu().numpy()
            o, r, *_ = env0.step(np.clip(x + 0.1 * rg.normal(size=6), -1, 1))
            R += r
        print("  episode return of the saved rule, with noise: %.0f" % R, flush=True)
    L, n = {"S": torch.as_tensor(np.array(S), device=dev)}, 3000

    torch.set_grad_enabled(False)
    # Exact same 160 places as bamdp/hc_act_worth.py
    g = np.random.default_rng(3)
    s = L["S"].float()[n - 3000 : n][torch.as_tensor(g.choice(3000, N, replace=False), device=dev)]
    m = pi(s, *st[:2])

    # 13 initial actions per place: [0: m], [1..6: m + c*e_j], [7..12: m - c*e_j]
    I = c * torch.eye(6, device=dev)
    U13 = torch.cat([m[:, None, :], (m[:, None, :] + I).clamp(-1.0, 1.0), (m[:, None, :] - I).clamp(-1.0, 1.0)], dim=1)  # (N, 13, 6)
    S13 = s.unsqueeze(1).expand(N, 13, 17).reshape(-1, 17)
    Q13 = Q(S13, U13.reshape(-1, 6)).cpu().numpy().reshape(N, 13)
    p_odd = 0.5 * (Q13[:, 1:7] - Q13[:, 7:13])               # (N, 6)
    p_even = 0.5 * (Q13[:, 1:7] + Q13[:, 7:13]) - Q13[:, :1]  # (N, 6)

    env = gym.make("HalfCheetah-v4")
    model = env.unwrapped.model
    nq = model.nq

    # Process draws in batches of CHUNK_D=4 to keep MjData RAM compact (~200 MB) and fast
    CHUNK_D = min(4, M_DRAWS)
    assert M_DRAWS % CHUNK_D == 0
    M_env = N * 13 * CHUNK_D
    ds = [mujoco.MjData(model) for _ in range(M_env)]
    chunks = np.array_split(np.arange(M_env), TH)
    s_np = s.double().cpu().numpy()       # (N, 17)
    u0_np = U13.double().cpu().numpy()    # (N, 13, 6)

    # Store cumulative returns at the 8 horizons for each draw: D_all (M_DRAWS, len(H), N, 6), E_all (M_DRAWS, len(H), N, 6)
    H_idx = {h: k for k, h in enumerate(HORIZONS)}
    D_all = np.zeros((M_DRAWS, len(HORIZONS), N, 6), dtype=np.float64)
    E_all = np.zeros((M_DRAWS, len(HORIZONS), N, 6), dtype=np.float64)
    pay_tail_sum = 0.0

    rng_noise = np.random.default_rng(12345 + ep)
    obs_buf = np.empty((M_env, 17), dtype=np.float32)
    cum_r = np.zeros(M_env, dtype=np.float64)

    with ThreadPoolExecutor(max_workers=TH) as pool:
        for d0 in range(0, M_DRAWS, CHUNK_D):
            # Reset all M_env MjData to (CHUNK_D, N, 13) initial states
            def init_chunk(ci):
                for idx in chunks[ci]:
                    pl = (idx // 13) % N
                    st_i = s_np[pl]
                    dd = ds[idx]
                    mujoco.mj_resetData(model, dd)
                    dd.qpos[0] = 0.0
                    dd.qpos[1:] = st_i[:8]
                    dd.qvel[:] = st_i[8:]
                    mujoco.mj_forward(model, dd)
                    obs_buf[idx, :8] = dd.qpos[1:]
                    obs_buf[idx, 8:] = dd.qvel[:]

            list(pool.map(init_chunk, range(TH)))
            cum_r[:] = 0.0

            # Pre-generate CRN later noise (CHUNK_D, N, 1, 6) per step -> shared across all 13 branches!
            for t in range(T):
                if t == 0:
                    acts = np.broadcast_to(u0_np[None, :, :, :], (CHUNK_D, N, 13, 6)).reshape(M_env, 6)
                else:
                    m_t = pi(torch.from_numpy(obs_buf).to(dev), *st[:2]).cpu().numpy().reshape(CHUNK_D, N, 13, 6)
                    if later_std > 0.0:
                        eps = rng_noise.standard_normal((CHUNK_D, N, 1, 6)).astype(np.float32)
                        acts = np.clip(m_t + later_std * eps, -1.0, 1.0).reshape(M_env, 6).astype(np.float64)
                    else:
                        acts = m_t.reshape(M_env, 6).astype(np.float64)

                def step_chunk(ci):
                    for idx in chunks[ci]:
                        dd = ds[idx]
                        x0 = dd.qpos[0]
                        a_i = acts[idx]
                        dd.ctrl[:] = a_i
                        for _ in range(5):
                            mujoco.mj_step(model, dd)
                        r_i = (dd.qpos[0] - x0) / 0.05 - 0.1 * float(np.sum(a_i * a_i))
                        cum_r[idx] += r_i
                        obs_buf[idx, :8] = dd.qpos[1:]
                        obs_buf[idx, 8:] = dd.qvel[:]

                list(pool.map(step_chunk, range(TH)))
                if t >= 150:
                    pass
                h_now = t + 1
                if h_now in H_idx:
                    hk = H_idx[h_now]
                    g_view = cum_r.reshape(CHUNK_D, N, 13)
                    D_all[d0 : d0 + CHUNK_D, hk] = 0.5 * (g_view[:, :, 1:7] - g_view[:, :, 7:13])
                    E_all[d0 : d0 + CHUNK_D, hk] = 0.5 * (g_view[:, :, 1:7] + g_view[:, :, 7:13]) - g_view[:, :, :1]
                    if h_now == 200:
                        pay_tail_sum += float(g_view[:, :, 0].mean())

    env.close()
    pay_per_turn = pay_tail_sum / (M_DRAWS // CHUNK_D) / T

    D_bar = D_all.mean(0)  # (len(H), N, 6)
    E_bar = E_all.mean(0)  # (len(H), N, 6)
    cc = lambda x, y: float(np.corrcoef(x.ravel(), y.ravel())[0, 1])

    print(
        f"=== {d.split('/')[-1]} ep{ep:02d} (c={c}, later_std={later_std}, M={M_DRAWS}, N={N}) "
        f"| pay/turn={pay_per_turn:.2f} | model odd_rms={math.sqrt(np.mean(p_odd**2)):.3f} even_mean={p_even.mean():+.3f} ===",
        flush=True,
    )
    for hk, H in enumerate(HORIZONS):
        dm = D_bar[hk]
        single_rms = float(np.sqrt(np.mean(D_all[:, hk] ** 2)))
        mean_rms = float(np.sqrt(np.mean(dm ** 2)))
        med_abs = float(np.median(np.abs(dm)))
        # Exact unbiased MC SE^2 of M-draw average across draws for each (place, joint)
        mc_var = float(np.mean(np.var(D_all[:, hk], axis=0, ddof=1) / M_DRAWS)) if M_DRAWS > 1 else 0.0
        mc_se = math.sqrt(mc_var)
        true_rms = math.sqrt(max(mean_rms ** 2 - mc_var, 0.0))
        sig_share = max(0.0, 1.0 - mc_var / max(float(np.var(dm)), 1e-12))
        r_p = cc(dm, p_odd)
        r_s = spearman(dm, p_odd)
        r_corr = r_p / math.sqrt(sig_share) if sig_share > 0.05 else float("nan")
        sgn = float((np.sign(dm) == np.sign(p_odd)).mean())
        c50 = cc(dm, D_bar[H_idx[50]])
        c200 = cc(dm, D_bar[H_idx[200]])
        print(
            f"  H={H:3d}: 1-draw={single_rms:5.2f} | M{M_DRAWS}_rms={mean_rms:5.2f} (med={med_abs:4.2f}) "
            f"mc_se={mc_se:5.2f} sig={sig_share:.2f} -> true_rms={true_rms:5.2f} | "
            f"r={r_p:+.2f} (corr={r_corr:+.2f} sp={r_s:+.2f}) sgn={sgn:.2f} | c50={c50:+.2f} c200={c200:+.2f}",
            flush=True,
        )
    print("  EVEN (curvature (G+ + G-)/2 - G0 vs model):", flush=True)
    for H in (1, 10, 20, 50, 100, 200):
        hk = H_idx[H]
        em = E_bar[hk]
        e_se = math.sqrt(float(np.mean(np.var(E_all[:, hk], axis=0, ddof=1) / M_DRAWS))) if M_DRAWS > 1 else 0.0
        print(
            f"  H={H:3d}: true_even mean={em.mean():+.3f} rms={math.sqrt(np.mean(em**2)):5.2f} (se={e_se:4.2f}) "
            f"| model_even mean={p_even.mean():+.3f} rms={math.sqrt(np.mean(p_even**2)):4.2f} | r_even={cc(em, p_even):+.2f} sp={spearman(em, p_even):+.2f}",
            flush=True,
        )
    print(f"  [done in {time.perf_counter()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
