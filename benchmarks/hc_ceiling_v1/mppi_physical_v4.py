"""HalfCheetah-v4 PHYSICAL ceiling: C+OpenMP Colored-Noise iCEM (v4).

Key improvements over v3 (which reached 19.3k in 756s with 310 penetration fallbacks):
  * Native C + OpenMP rollout kernel (hc_rollout_v4.c) linking libmujoco.so.2.3.3 directly:
    zero IPC pickling, zero (N, 200, 18) trajectory allocation, zero np.repeat(U, 5).
    Tracks joint speed and contact penetration directly inside mj_step with early abort
    on catastrophic blowup. ~10x faster wall clock.
  * Colored-noise iCEM (mixed power-law beta=1.5/0.8/0.0 via length-2H rfft to avoid
    periodic wrap-around) + shifted elite bank + per-(t,j) std adaptation within each
    step's iterations (fresh std each timestep, no manual anneal schedule).
  * Soft penetration penalty beyond pen_thresh (default 4.5 cm, respecting half_cheetah.xml's
    solref=0.02 1) inside the rollout objective, eliminating v3's 310 post-hoc fallbacks.
  * Two-stage dt-robust scoring: all N at h=0.01, top-K at h=0.005, scored by min(R_c, R_f).
  * Strict physicality validation: gym replay, windowed-40 h/2 AND h/4 consistency,
    constraint work (P_contact, P_limit), energy ratio, max joint speed, min contact dist.
"""
import argparse
import copy
import ctypes
import json
import os
import subprocess
import time

import gymnasium as gym
import mujoco
import numpy as np

FRAME_SKIP, DT, CTRL_W = 5, 0.05, 0.1
NQ, NV, NU = 9, 9, 6
HERE = os.path.dirname(os.path.abspath(__file__))


def _xml_path():
    import gymnasium.envs.mujoco as gm
    return os.path.join(os.path.dirname(gm.__file__), "assets", "half_cheetah.xml")


def _load_c_lib():
    c_src = os.path.join(HERE, "hc_rollout_v4.c")
    so_path = os.path.join(HERE, "libhc_rollout_v4.so")
    mj_dir = os.path.dirname(mujoco.__file__)
    mj_inc = os.path.join(mj_dir, "include")
    if (not os.path.exists(so_path)) or (os.path.getmtime(c_src) > os.path.getmtime(so_path)):
        cmd = [
            "gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
            f"-I{mj_inc}", c_src,
            f"-L{mj_dir}", f"-Wl,-rpath,{mj_dir}", "-l:libmujoco.so.2.3.3", "-lm",
            "-o", so_path,
        ]
        subprocess.check_call(cmd)
    lib = ctypes.CDLL(so_path)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    lib.engine_create.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.engine_create.restype = ctypes.c_void_p
    lib.engine_destroy.argtypes = [ctypes.c_void_p]
    lib.engine_destroy.restype = None
    lib.engine_eval.argtypes = [
        ctypes.c_void_p, ctypes.c_int, c_dp, c_dp, c_dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_dp, c_dp, c_ip,
    ]
    lib.engine_eval.restype = None
    return lib


class CEngine:
    def __init__(self, xml_path, nthreads):
        self.lib = _load_c_lib()
        self.ptr = self.lib.engine_create(xml_path.encode(), int(nthreads))
        if not self.ptr:
            raise RuntimeError("engine_create failed")

    def eval(self, is_fine, s0, w0, U, k_vx, term_eff, max_jv, pen_thresh, pen_weight):
        N, H, _ = U.shape
        U_c = np.ascontiguousarray(U, dtype=np.float64)
        s0_c = np.ascontiguousarray(s0[:NQ + NV], dtype=np.float64)
        w0_c = np.ascontiguousarray(w0[:NV], dtype=np.float64)
        R_val = np.empty(N, dtype=np.float64)
        R_raw = np.empty(N, dtype=np.float64)
        m_jv = np.empty(N, dtype=np.float64)
        m_dist = np.empty(N, dtype=np.float64)
        ok = np.empty(N, dtype=np.int32)
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
        self.lib.engine_eval(
            self.ptr, int(is_fine),
            s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp), U_c.ctypes.data_as(c_dp),
            N, H, int(k_vx), float(term_eff), float(max_jv), float(pen_thresh), float(pen_weight),
            R_val.ctypes.data_as(c_dp), R_raw.ctypes.data_as(c_dp),
            m_jv.ctypes.data_as(c_dp), m_dist.ctypes.data_as(c_dp), ok.ctypes.data_as(c_ip),
        )
        return R_val, R_raw, m_jv, m_dist, ok

    def close(self):
        if self.ptr:
            self.lib.engine_destroy(self.ptr)
            self.ptr = None


def sample_colored_noise(rng, n, H, nu, beta):
    """Power-law 1/f^(beta/2) noise over length 2H, sliced to [:H] to avoid wrap-around."""
    if n <= 0:
        return np.empty((0, H, nu), dtype=np.float64)
    if beta <= 0.0 or H <= 2:
        return rng.standard_normal((n, H, nu))
    L = 2 * H
    freqs = np.fft.rfftfreq(L)
    scale = np.ones_like(freqs)
    scale[1:] = freqs[1:] ** (-0.5 * beta)
    scale[0] = 0.0
    # Normalize variance in time domain
    w = rng.standard_normal((n, L, nu))
    W = np.fft.rfft(w, axis=1) * scale[None, :, None]
    x = np.fft.irfft(W, n=L, axis=1)[:, :H, :]
    std = x.std(axis=(1, 2), keepdims=True) + 1e-8
    return x / std


def sample_mixed_noise(rng, n, H, nu):
    """Mix beta=1.5 (40%), beta=0.8 (30%), and white beta=0.0 (30%) for both gait & contact timing."""
    n1 = int(0.4 * n)
    n2 = int(0.3 * n)
    n3 = n - n1 - n2
    return np.concatenate([
        sample_colored_noise(rng, n1, H, nu, 1.5),
        sample_colored_noise(rng, n2, H, nu, 0.8),
        sample_colored_noise(rng, n3, H, nu, 0.0),
    ], axis=0)


def env_state(env):
    d = env.unwrapped.data
    return np.concatenate([d.qpos, d.qvel]).copy(), d.qacc_warmstart.copy()


def run_icem(eng, H, N, iters, K, E, E_keep, sigma, sigma_min, alpha,
             term_steps, k_vx, max_jv, pen_thresh, pen_weight, seed,
             first_iters=20, exec_steps=1):
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    rng = np.random.default_rng(seed)

    mean = np.zeros((H, NU), dtype=np.float64)
    elite_bank = []  # list of (H_cur, NU) arrays shifted from previous step
    acts, rews, t0 = [], [], time.time()
    total_fallbacks = 0
    t = 0
    next_log = 100

    while t < 1000:
        s0, w0 = env_state(env)
        H_eff = min(H, 1000 - t)
        term_eff = min(term_steps, max(0, 1000 - t - H_eff))
        mean_t = mean[:H_eff].copy()
        std_t = np.full((H_eff, NU), sigma, dtype=np.float64)
        bank_t = [e[:H_eff] for e in elite_bank]

        best_score = -np.inf
        best_U = None
        step_pool = []  # (score, U)

        n_iters = first_iters if t == 0 else iters
        for it in range(n_iters):
            fixed = [mean_t] + bank_t
            n_fixed = len(fixed)
            n_samp = max(0, N - n_fixed)
            noise = sample_mixed_noise(rng, n_samp, H_eff, NU)

            # 20% of noisy samples always use full sigma to prevent premature collapse
            n_wide = int(0.2 * n_samp)
            scales = np.broadcast_to(std_t, (n_samp, H_eff, NU)).copy()
            if n_wide > 0:
                scales[:n_wide] = sigma

            # Center half of noisy samples on mean_t, half on shifted elites (when available)
            centers = np.broadcast_to(mean_t, (n_samp, H_eff, NU)).copy()
            if bank_t and n_samp > 1:
                half = n_samp // 2
                idx = rng.integers(0, len(bank_t), size=n_samp - half)
                bank_arr = np.asarray(bank_t, dtype=np.float64)
                centers[half:] = bank_arr[idx]

            U_samp = np.clip(centers + noise * scales, -1.0, 1.0)
            U = np.concatenate([np.asarray(fixed, dtype=np.float64), U_samp], axis=0)

            Rv_c, _, jv_c, _, ok_c = eng.eval(
                False, s0, w0, U, k_vx, term_eff, max_jv, pen_thresh, pen_weight
            )
            feas = np.flatnonzero(ok_c)
            if len(feas) == 0:
                top = np.argsort(jv_c)[:min(K, N)]
            elif len(feas) <= K:
                top = feas
            else:
                part = np.argpartition(-Rv_c[feas], K - 1)[:K]
                top = feas[part]

            U_top = U[top]
            Rv_f, _, _, _, ok_f = eng.eval(
                True, s0, w0, U_top, k_vx, term_eff, max_jv, pen_thresh, pen_weight
            )
            good = ok_f.astype(bool) & ok_c[top].astype(bool)
            if not good.any():
                rob = Rv_c[top]
                total_fallbacks += 1
            else:
                rob = np.where(good, np.minimum(Rv_c[top], Rv_f), -np.inf)

            order = np.argsort(-rob)
            valid = order[np.isfinite(rob[order])]
            if len(valid) == 0:
                continue

            if rob[valid[0]] > best_score:
                best_score = float(rob[valid[0]])
                best_U = U_top[valid[0]].copy()

            elites = U_top[valid[:min(E, len(valid))]]
            mean_t = (1.0 - alpha) * mean_t + alpha * elites.mean(axis=0)
            if len(elites) >= 2:
                std_t = np.maximum(sigma_min, (1.0 - alpha) * std_t + alpha * elites.std(axis=0))

            for idx_e in valid[:min(E_keep, len(valid))]:
                step_pool.append((float(rob[idx_e]), U_top[idx_e].copy()))

        if best_U is None:
            best_U = mean_t.copy()
            total_fallbacks += 1

        step_k = min(exec_steps, H_eff)
        for j in range(step_k):
            a = np.clip(best_U[j], -1.0, 1.0)
            _, rwd, _, _, _ = env.step(a)
            acts.append(a.copy())
            rews.append(float(rwd))
        t += step_k

        # Shift mean and top elites forward by step_k steps; damp new tail steps
        if H_eff > step_k:
            tail = np.repeat(0.5 * mean_t[-1:], step_k, axis=0)
            mean = np.concatenate([mean_t[step_k:], tail], axis=0)
            step_pool.sort(key=lambda x: -x[0])
            new_bank = []
            for _, u_e in step_pool:
                if len(new_bank) >= E_keep:
                    break
                if not new_bank or np.mean(np.abs(u_e - new_bank[-1])) > 1e-3:
                    et = np.repeat(0.5 * u_e[-1:], step_k, axis=0)
                    new_bank.append(np.concatenate([u_e[step_k:], et], axis=0))
            elite_bank = new_bank
        else:
            mean = mean_t
            elite_bank = []

        if t >= next_log:
            print(
                f"  H={H} N={N} I={iters} ex={exec_steps} t={t:4d} ret={sum(rews):8.1f} "
                f"vx100={sum(rews[-100:])/100:5.2f} x={env.unwrapped.data.qpos[0]:6.1f} "
                f"fb={total_fallbacks} {time.time()-t0:5.1f}s",
                flush=True,
            )
            next_log += 100

    env.close()
    return np.asarray(acts, dtype=np.float64), float(sum(rews)), total_fallbacks, time.time() - t0


def validate(acts, xml):
    """Full physicality audit: gym replay, h/2 & h/4 windowed40, constraint work, energy."""
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    m = copy.deepcopy(env.unwrapped.model)
    m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    d0 = copy.deepcopy(env.unwrapped.data)

    ret, states = 0.0, []
    for a in acts:
        d = env.unwrapped.data
        states.append((np.concatenate([d.qpos, d.qvel]).copy(), d.qacc_warmstart.copy()))
        ret += env.step(a)[1]
    env.close()

    # Substep audit with constraint-work decomposition (same as analyze_exploit_v1.py)
    d = copy.deepcopy(d0)
    s = mujoco.MjData(m)
    h = m.opt.timestep
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)]
    touch = {n: 0 for n in names if n != "floor"}
    CONTACT = {
        int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS),
        int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL),
        int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC),
    }
    LIMIT = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)

    E0, Wact, Wpass, Wcon, Wlim = None, 0.0, 0.0, 0.0, 0.0
    max_ratio, max_jv, min_dist = 0.0, 0.0, np.inf
    pitch, vx = [], []

    for t, a in enumerate(acts):
        x0, seen = d.qpos[0], set()
        d.ctrl[:] = a
        for _ in range(FRAME_SKIP):
            s.qpos[:] = d.qpos
            s.qvel[:] = d.qvel
            s.ctrl[:] = d.ctrl
            s.qacc_warmstart[:] = d.qacc_warmstart
            s.time = d.time
            mujoco.mj_forward(m, s)
            v = d.qvel
            Wact += h * float(s.qfrc_actuator @ v)
            Wpass += h * float(s.qfrc_passive @ v)
            if s.nefc:
                J = s.efc_J.reshape(s.nefc, m.nv)
                f = s.efc_force[:s.nefc]
                typ = s.efc_type[:s.nefc]
                pw = (J @ v) * f
                Wcon += h * float(pw[np.isin(typ, list(CONTACT))].sum())
                Wlim += h * float(pw[typ == LIMIT].sum())
            for c in s.contact[:s.ncon]:
                min_dist = min(min_dist, float(c.dist))
                if floor in (c.geom1, c.geom2):
                    seen.add(names[c.geom2 if c.geom1 == floor else c.geom1])
            E = float(s.energy.sum())
            E0 = E if E0 is None else E0
            mujoco.mj_step(m, d)
            max_jv = max(max_jv, float(np.abs(d.qvel[3:]).max()))
        if t >= 50:
            max_ratio = max(max_ratio, (E - E0) / max(Wact, 1.0))
        for n in seen:
            touch[n] += 1
        pitch.append(float(d.qpos[2]))
        vx.append((d.qpos[0] - x0) / DT)

    def windowed_fine(scale):
        mf = mujoco.MjModel.from_xml_path(xml)
        mf.opt.timestep /= scale
        df = mujoco.MjData(mf)
        win_c, win_f = [], []
        for idx in range(0, len(acts), 40):
            A = acts[idx:idx + 40]
            win_c.append(float(np.sum(vx[idx:idx + 40]) - CTRL_W * np.sum(A ** 2)))
            st, wm = states[idx]
            df.qpos[:], df.qvel[:], df.qacc_warmstart[:] = st[:NQ], st[NQ:], wm
            df.time = 0.0
            x_start = df.qpos[0]
            for a_i in A:
                df.ctrl[:] = a_i
                mujoco.mj_step(mf, df, FRAME_SKIP * scale)
            win_f.append(float((df.qpos[0] - x_start) / DT - CTRL_W * np.sum(A ** 2)))
        return float(np.sum(win_f)), float(np.min(np.array(win_f) / np.maximum(np.array(win_c), 1e-6)))

    w40_h2, w40_h2_min = windowed_fine(2)
    w40_h4, w40_h4_min = windowed_fine(4)
    vx = np.asarray(vx)
    pitch = np.asarray(pitch)
    wrapped = (pitch + np.pi) % (2 * np.pi) - np.pi
    return {
        "gym_return": float(ret),
        "mean_vx": float(vx.mean()),
        "max_step_vx": float(vx.max()),
        "vx_by_100": [round(float(vx[i:i + 100].mean()), 2) for i in range(0, len(vx), 100)],
        "windowed40_h2": w40_h2,
        "windowed40_h2_ratio": round(w40_h2 / max(ret, 1e-6), 4),
        "windowed40_h2_min_ratio": w40_h2_min,
        "windowed40_h4": w40_h4,
        "windowed40_h4_ratio": round(w40_h4 / max(ret, 1e-6), 4),
        "windowed40_h4_min_ratio": w40_h4_min,
        "net_rotations": float(pitch[-1] / (2 * np.pi)),
        "frac_inverted": float(np.mean(np.abs(wrapped) > np.pi / 2)),
        "min_contact_dist": float(min_dist),
        "max_joint_speed": float(max_jv),
        "max_energy_over_actuator_work": float(max_ratio),
        "work_J": {
            "P_act": round(Wact, 1),
            "P_pass": round(Wpass, 1),
            "P_contact": round(Wcon, 1),
            "P_limit": round(Wlim, 1),
        },
        "contact_frac": {k: round(v / len(acts), 3) for k, v in touch.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v4")
    p.add_argument("--H", type=int, default=40)
    p.add_argument("--N", type=int, default=2048)
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--first-iters", type=int, default=25)
    p.add_argument("--K", type=int, default=96)
    p.add_argument("--E", type=int, default=24)
    p.add_argument("--E-keep", type=int, default=12)
    p.add_argument("--sigma", type=float, default=0.65)
    p.add_argument("--sigma-min", type=float, default=0.10)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--term-steps", type=float, default=18.0)
    p.add_argument("--k-vx", type=int, default=8)
    p.add_argument("--max-jv", type=float, default=50.0)
    p.add_argument("--pen-thresh", type=float, default=0.045)
    p.add_argument("--pen-weight", type=float, default=2000.0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--exec-steps", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=HERE)
    a = p.parse_args()

    xml = _xml_path()
    eng = CEngine(xml, a.threads)
    try:
        acts, ret, nfb, secs = run_icem(
            eng, a.H, a.N, a.iters, a.K, a.E, a.E_keep,
            a.sigma, a.sigma_min, a.alpha, a.term_steps, a.k_vx,
            a.max_jv, a.pen_thresh, a.pen_weight, a.seed, a.first_iters, a.exec_steps,
        )
    finally:
        eng.close()

    name = f"{a.tag}_H{a.H}_N{a.N}_I{a.iters}_ex{a.exec_steps}_T{int(a.term_steps)}"
    np.save(os.path.join(a.out, f"actions_{name}.npy"), acts)
    val = validate(acts, xml)
    res = {
        "name": name, "H": a.H, "N": a.N, "iters": a.iters, "K": a.K, "E": a.E,
        "sigma": a.sigma, "term_steps": a.term_steps, "threads": a.threads,
        "exec_return": ret, "fallbacks": nfb, "seconds": round(secs, 2), **val,
    }
    with open(os.path.join(a.out, f"results_{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
