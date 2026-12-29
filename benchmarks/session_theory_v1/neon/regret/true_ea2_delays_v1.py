"""Exact per-state true E[||a||^2] at delays 1, 3, 10, 30, 100 for ckpt_ep024 & ckpt_ep099 of 50216 (Lead d81c61c3).

Upgraded to r_roll = 256 independent rollouts/state (128 + 128 strictly independent halves, 16x less split-half
noise variance at k=100 than 32+32!) x 64 real states/life x 8 lives = 131,072 trajectories per checkpoint.

Computes BOTH:
  - Cumulative horizon G_i^k = sum_{j=0}^{k-1} r_{i+j} for k in (1, 3, 10, 30, 100):
      E[||a_i(k)||^2] (sum over 6 action coords; divide by 6 for per-coord mean)
  - Marginal single-delay r_{i+d-1} for d in (1, 3, 10, 30, 100):
      E[||a_{i,d}||^2] (sum over 6 action coords; divide by 6 for per-coord mean)
  - Plus sharper Item 246 K_246(oracle) vs K_true decomposition and per-state split-half overshoot M at H=10,30,100.

Reports 8 contiguous state-block errors within each life AND life-level SEs across the 8 lives.
Saves /var/tmp/oab/neon/one_life_shared_q_v2/one_life_shared_q_v2_b256/true_ea2_delays_v1.pt.
"""
import argparse
import math
import os
import sys
import time

import mujoco
import numpy as np
import torch

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v2 import FlatLayout, mlp_fwd_only  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from delay_belief_eb_v1 import split_half_overshoot  # noqa: E402
from grade_live_shared_q_v1 import A, AW, DEV, Dh, O, SIG, clipped_gauss_rb_score  # noqa: E402

DEFAULT_DIR = "/var/tmp/oab/neon/one_life_shared_q_v2/one_life_shared_q_v2_b256"
DELAYS = (1, 3, 10, 30, 100)
H_MAX = 100


@torch.no_grad()
def measure_ckpt(run_dir: str, traj_life: torch.Tensor, ep_idx: int, n_states: int = 64, r_half: int = 128, threads: int = 8):
    t0 = time.time()
    ckpt = torch.load(os.path.join(run_dir, f"ckpt_ep{ep_idx:03d}.pt"), map_location="cpu", weights_only=False)
    act_lay = FlatLayout(O, (AW, AW), A)
    lay_u = act_lay.unpack(ckpt["act_P"].to(DEV))
    sm = torch.from_numpy(ckpt["s_norms"][:, :O]).to(DEV).unsqueeze(1)
    ss = torch.from_numpy(ckpt["s_norms"][:, O : 2 * O]).to(DEV).unsqueeze(1)

    t_grid = np.linspace(50, 850, n_states, dtype=int)
    st_all = traj_life[:, ep_idx * 1000 + t_grid, :O].numpy().astype(np.float64)

    # Run 2 passes of r_half=128 (Half 1, then Half 2) on n_env = 8 * 128 = 1024 envs
    n_env = Dh * r_half
    env = make_mujoco_vector_env("HalfCheetah-v4", n_env, num_threads=threads)
    env.reset(seed=[248500 + ep_idx * 1000 + i for i in range(n_env)])
    gen = torch.Generator(device=DEV).manual_seed(248600 + ep_idx)
    n_d = len(DELAYS)

    cum_z_st = np.zeros((Dh, n_states, n_d), dtype=np.float64)
    marg_z_st = np.zeros((Dh, n_states, n_d), dtype=np.float64)
    cum_urb_st = np.zeros((Dh, n_states, n_d), dtype=np.float64)
    k246_or_st = np.zeros((Dh, n_states, n_d), dtype=np.float64)
    k4h2_st = np.zeros((Dh, n_states, n_d), dtype=np.float64)
    A1_all = np.zeros((Dh, n_states, A, H_MAX), dtype=np.float64)
    A2_all = np.zeros((Dh, n_states, A, H_MAX), dtype=np.float64)

    def roll_half(st):
        for i, b_env in enumerate(env._bases):
            li = i // r_half
            b_env.data.qpos[0] = 0.0
            b_env.data.qpos[1:] = st[li, :8]
            b_env.data.qvel[:] = st[li, 8:]
            mujoco.mj_forward(b_env.model, b_env.data)
        env._episode_lengths[:] = 0
        obs = np.repeat(st.astype(np.float32), r_half, axis=0)
        R_seq = np.empty((Dh, r_half, H_MAX), dtype=np.float64)
        z0_np, u0_np = None, None
        for t in range(H_MAX):
            s_t = torch.from_numpy(obs.astype(np.float32)).to(DEV).view(Dh, r_half, O)
            ns_t = ((s_t - sm) / ss).clamp(-10.0, 10.0)
            mu_t = mlp_fwd_only(*lay_u, ns_t).clamp(-1.0, 1.0)
            z_t = torch.randn(Dh, r_half, A, generator=gen, device=DEV)
            a_t = (mu_t + SIG * z_t).clamp(-1.0, 1.0)
            if t == 0:
                z0_np = z_t.double().cpu().numpy()
                u0_np = (clipped_gauss_rb_score(a_t, mu_t, SIG) * SIG).double().cpu().numpy()
            obs, pay, *_ = env.step(a_t.reshape(n_env, A).cpu().numpy())
            R_seq[:, :, t] = pay.astype(np.float64).reshape(Dh, r_half)
        return R_seq, z0_np, u0_np

    for si in range(n_states):
        st = st_all[:, si, :]
        R1, Z1, U1 = roll_half(st)
        R2, Z2, U2 = roll_half(st)
        Y1 = R1 - R2.mean(axis=1, keepdims=True)
        Y2 = R2 - R1.mean(axis=1, keepdims=True)
        A1_all[:, si] = np.einsum("lrc,lrd->lcd", Z1, Y1) / float(r_half)
        A2_all[:, si] = np.einsum("lrc,lrd->lcd", Z2, Y2) / float(r_half)
        CS1, CS2 = np.cumsum(Y1, axis=2), np.cumsum(Y2, axis=2)

        for di, d in enumerate(DELAYS):
            g1, g2 = CS1[:, :, d - 1], CS2[:, :, d - 1]  # (Dh, r_half)
            a1c = (Z1 * g1[:, :, None]).mean(axis=1)     # (Dh, 6)
            a2c = (Z2 * g2[:, :, None]).mean(axis=1)
            cum_z_st[:, si, di] = (a1c * a2c).sum(axis=1)

            u1c = (U1 * g1[:, :, None]).mean(axis=1)
            u2c = (U2 * g2[:, :, None]).mean(axis=1)
            cum_urb_st[:, si, di] = (u1c * u2c).sum(axis=1)

            a1m = (Z1 * Y1[:, :, d - 1 : d]).mean(axis=1)
            a2m = (Z2 * Y2[:, :, d - 1 : d]).mean(axis=1)
            marg_z_st[:, si, di] = (a1m * a2m).sum(axis=1)

            # Also sharper Item 246 oracle & 4E[h^2] (sum over 6 coords -> divide by 6 for per-coord)
            h1c = 0.5 * ((Z1 ** 2 - 1.0) * g1[:, :, None]).mean(axis=1)
            h2c = 0.5 * ((Z2 ** 2 - 1.0) * g2[:, :, None]).mean(axis=1)
            k4h2_st[:, si, di] = 4.0 * (h1c * h2c).sum(axis=1)
            c1 = (g2 ** 2).mean(axis=1, keepdims=True)
            c2 = (g1 ** 2).mean(axis=1, keepdims=True)
            k246_1 = 0.5 * ((Z1 ** 2 - 1.0) * (g1 ** 2 - c1)[:, :, None]).mean(axis=1).sum(axis=1)
            k246_2 = 0.5 * ((Z2 ** 2 - 1.0) * (g2 ** 2 - c2)[:, :, None]).mean(axis=1).sum(axis=1)
            k246_or_st[:, si, di] = 0.5 * (k246_1 + k246_2)

    env.close()

    n_blk = 8
    cum_z_blk = cum_z_st.reshape(Dh, n_blk, n_states // n_blk, n_d).mean(axis=2)
    marg_z_blk = marg_z_st.reshape(Dh, n_blk, n_states // n_blk, n_d).mean(axis=2)
    cum_urb_blk = cum_urb_st.reshape(Dh, n_blk, n_states // n_blk, n_d).mean(axis=2)
    k246_blk = k246_or_st.reshape(Dh, n_blk, n_states // n_blk, n_d).mean(axis=2)
    k4h2_blk = k4h2_st.reshape(Dh, n_blk, n_states // n_blk, n_d).mean(axis=2)

    print(f"\n=== TRUE PER-STATE E[||a||^2] (sum 6 act coords; /6 per-coord) | ep{ep_idx:02d} (r=256, {time.time()-t0:.1f}s) ===", flush=True)
    for di, d in enumerate(DELAYS):
        cl = cum_z_blk[:, :, di].mean(axis=1)
        cb_se = cum_z_blk[:, :, di].std(axis=1, ddof=1) / math.sqrt(n_blk)
        ml = marg_z_blk[:, :, di].mean(axis=1)
        mb_se = marg_z_blk[:, :, di].std(axis=1, ddof=1) / math.sqrt(n_blk)
        ul = cum_urb_blk[:, :, di].mean(axis=1)
        kl = k246_blk[:, :, di].mean(axis=1)
        hl = k4h2_blk[:, :, di].mean(axis=1)
        dl = kl - cl - hl
        print(
            f"  d={d:3d} | CUM(1..d) sum6={cl.mean():7.3f}±{cl.std(ddof=1)/math.sqrt(Dh):.3f} (blkSE_med={np.median(cb_se):.3f}, u_rb={ul.mean():.3f}) "
            f"| MARG(d) sum6={ml.mean():+.4f}±{ml.std(ddof=1)/math.sqrt(Dh):.4f} (blkSE_med={np.median(mb_se):.4f})",
            flush=True,
        )
        if d in (10, 30, 100):
            print(
                f"        246(or) sum6={kl.mean():+7.3f}±{kl.std(ddof=1)/math.sqrt(Dh):.3f} ({kl.mean()/max(cl.mean(),1e-9):.2f}x true) | "
                f"4E[h^2]={hl.mean():+.3f} | DeltaV={dl.mean():+.3f}±{dl.std(ddof=1)/math.sqrt(Dh):.3f}",
                flush=True,
            )

    # Sharper overshoot at H=10, 30, 100 (128+128 rollouts/state!)
    S1 = np.cumsum(A1_all.reshape(Dh, n_states * A, H_MAX), axis=2)
    S2 = np.cumsum(A2_all.reshape(Dh, n_states * A, H_MAX), axis=2)
    ov_res = {}
    for H_read in (10, 30, 100):
        m2_l = np.zeros(Dh); a2_l = np.zeros(Dh); raw_l = np.zeros(Dh); null_l = np.zeros(Dh)
        for l in range(Dh):
            s1h, s2h = S1[l, :, :H_read], S2[l, :, :H_read]
            m2_s, _, m2_r = split_half_overshoot(s1h, s2h)
            m2_l[l] = m2_s; raw_l[l] = m2_r; a2_l[l] = float((s1h[:, -1] * s2h[:, -1]).mean())
            Dn = 0.5 * (s1h - s2h); Da = Dn[:, -1]
            du = np.max(Dn - np.maximum(0.0, Da)[:, None], axis=1)
            dd = np.max(np.minimum(0.0, Da)[:, None] - Dn, axis=1)
            null_l[l] = float((np.maximum(0.0, np.maximum(du, dd)) ** 2).mean())
        rm = math.sqrt(max(float(m2_l.mean()), 0.0))
        ra = math.sqrt(max(float(a2_l.mean()), 0.0))
        rm_se = 0.5 * float(m2_l.std(ddof=1) / math.sqrt(Dh)) / max(rm, 1e-9)
        ra_se = 0.5 * float(a2_l.std(ddof=1) / math.sqrt(Dh)) / max(ra, 1e-9)
        print(
            f"  OV H={H_read:3d}: RMS(M)_split={rm:.3f}±{rm_se:.3f} | RMS(A)={ra:.3f}±{ra_se:.3f} | "
            f"RMS(M)/RMS(A)={rm/max(ra,1e-9):.3f} | raw={math.sqrt(raw_l.mean()):.3f} (null={math.sqrt(null_l.mean()):.3f})",
            flush=True,
        )
        ov_res[H_read] = {"m2_l": m2_l, "a2_l": a2_l, "raw_l": raw_l, "null_l": null_l}

    return {
        "delays": DELAYS,
        "cum_z_st": cum_z_st,
        "cum_z_blk": cum_z_blk,
        "cum_urb_st": cum_urb_st,
        "cum_urb_blk": cum_urb_blk,
        "marg_z_st": marg_z_st,
        "marg_z_blk": marg_z_blk,
        "k246_blk": k246_blk,
        "k4h2_blk": k4h2_blk,
        "overshoot": ov_res,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=str, default=DEFAULT_DIR)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    configure_runtime()
    t0 = time.time()
    traj = torch.load(os.path.join(args.run_dir, "traj_life.pt"), map_location="cpu", weights_only=False)
    traj_life = traj["life"]
    del traj

    r24 = measure_ckpt(args.run_dir, traj_life, 24, n_states=64, r_half=128, threads=args.threads)
    r99 = measure_ckpt(args.run_dir, traj_life, 99, n_states=64, r_half=128, threads=args.threads)

    out_path = os.path.join(args.run_dir, "true_ea2_delays_v1.pt")
    torch.save(
        {
            "ep024": r24,
            "ep099": r99,
            "delays": DELAYS,
            "note": "r_roll=256 (128+128 halves) x 64 states/life x 8 lives; sum over 6 action coords (divide by 6 for per-coord); z_0 ~ N(0,I_6) exact pre-clip",
        },
        out_path,
    )
    print(f"\nSaved {out_path} | total wall {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
