"""HalfCheetah-v4 PHYSICAL ceiling: 100% Fused C+OpenMP 3-Stage Halving MPPI (v9).

Motivated by the empirical N*I phase transition (v6A @ 7,680 samples/replan -> 22.7k, 44.7 m/s)
and profiling 51.7s of wasted single-threaded Python noise/concat overhead in v6A:
  * Entire multi-iteration MPPI loop fused into one C+OpenMP call (hc_turbo_v9.c):
    thread-local xoshiro256++ RNG + fast AR(1) colored noise, dual-center (mean + prev_best),
    periodic tail tiling, 3-stage coarse halving (H1=12 -> H2=26 -> H=40) with 15% Stage-1
    spin-diverse slots, h=0.005 fine verification, and in-C softmax update.
  * Delivers 16,384 to 24,576 samples/replan (2.1x-3.2x v6A) inside the 5-minute cap on 8 CPUs.
  * Live TensorBoard logging using only standard planner/* tags (matching tb_export_v2.py).
"""
import argparse
import ctypes
import json
import os
import subprocess
import time

import gymnasium as gym
import mujoco
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from benchmarks.hc_ceiling_v1.mppi_physical_v4 import _xml_path, env_state, validate

NQ, NV, NU = 9, 9, 6
HERE = os.path.dirname(os.path.abspath(__file__))


def _load_c_lib():
    c_src = os.path.join(HERE, "hc_turbo_v9.c")
    so_path = os.path.join(HERE, "libhc_turbo_v9.so")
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
    lib.engine_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.engine_create.restype = ctypes.c_void_p
    lib.engine_destroy.argtypes = [ctypes.c_void_p]
    lib.engine_destroy.restype = None
    lib.engine_mppi_plan.argtypes = [
        ctypes.c_void_p, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp, c_dp,
    ]
    lib.engine_mppi_plan.restype = ctypes.c_int
    return lib


class TurboCEngine:
    def __init__(self, xml_path, nthreads, max_N1, max_H, seed):
        self.lib = _load_c_lib()
        self.ptr = self.lib.engine_create(xml_path.encode(), int(nthreads), int(max_N1), int(max_H), int(seed))
        if not self.ptr:
            raise RuntimeError("engine_create failed")

    def plan(self, s0, w0, mean, pbest, N1, N2, N3, K_fine, iters, exec_steps,
             temp, sigma, term_eff, k_vx, max_jv, jv_soft, jv_weight, pen_thresh, pen_weight):
        H = mean.shape[0]
        s0_c = np.ascontiguousarray(s0[:NQ + NV], dtype=np.float64)
        w0_c = np.ascontiguousarray(w0[:NV], dtype=np.float64)
        mean_c = np.ascontiguousarray(mean, dtype=np.float64)
        pbest_c = np.ascontiguousarray(pbest, dtype=np.float64)
        best_U = np.empty((H, NU), dtype=np.float64)
        best_sc = ctypes.c_double(0.0)
        c_dp = ctypes.POINTER(ctypes.c_double)
        ok = self.lib.engine_mppi_plan(
            self.ptr,
            s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp),
            mean_c.ctypes.data_as(c_dp), pbest_c.ctypes.data_as(c_dp),
            H, int(N1), int(N2), int(N3), int(K_fine), int(iters), int(exec_steps),
            float(temp), float(sigma), float(term_eff), int(k_vx),
            float(max_jv), float(jv_soft), float(jv_weight), float(pen_thresh), float(pen_weight),
            best_U.ctypes.data_as(c_dp), ctypes.byref(best_sc),
        )
        return mean_c, pbest_c, best_U, float(best_sc.value), bool(ok)

    def close(self):
        if self.ptr:
            self.lib.engine_destroy(self.ptr)
            self.ptr = None


def run_turbo_v9(eng, H, N1, N2, N3, K_fine, iters, first_iters, exec_steps,
                 temp, sigma, term_steps, k_vx, max_jv, jv_soft, jv_weight,
                 pen_thresh, pen_weight, tb_dir):
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    writer = SummaryWriter(tb_dir)

    mean = np.zeros((H, NU), dtype=np.float64)
    pbest = np.zeros((H, NU), dtype=np.float64)
    acts, rews, fallbacks, t0 = [], [], 0, time.time()
    t, next_log = 0, 100

    while t < 1000:
        s0, w0 = env_state(env)
        H_eff = min(H, 1000 - t)
        term_eff = min(term_steps, max(0, 1000 - t - H_eff))
        n_iters = first_iters if t == 0 else iters

        mean_t, pbest_t, best_U, _, ok = eng.plan(
            s0, w0, mean[:H_eff], pbest[:H_eff],
            N1, N2, N3, K_fine, n_iters, exec_steps,
            temp, sigma, term_eff, k_vx, max_jv, jv_soft, jv_weight, pen_thresh, pen_weight,
        )
        if not ok:
            fallbacks += 1

        step_k = min(exec_steps, H_eff)
        for j in range(step_k):
            a = np.clip(best_U[j], -1.0, 1.0)
            _, rwd, _, _, info = env.step(a)
            acts.append(a.copy())
            rews.append(float(rwd))
            d = env.unwrapped.data
            writer.add_scalar("planner/cumulative_return", sum(rews), t + j)
            writer.add_scalar("planner/step_reward", float(rwd), t + j)
            writer.add_scalar("planner/x_velocity", float(info["x_velocity"]), t + j)
            writer.add_scalar("planner/pitch_rad", float(d.qpos[2]), t + j)
            writer.add_scalar("planner/pitch_rate", float(d.qvel[2]), t + j)
        t += step_k

        if t % 50 == 0:
            writer.flush()

        if H_eff > step_k:
            tail_b = np.repeat(0.5 * best_U[-1:], step_k, axis=0)
            tail_m = np.repeat(0.5 * mean_t[-1:], step_k, axis=0)
            pbest = np.concatenate([best_U[step_k:], tail_b], axis=0)
            mean = np.concatenate([mean_t[step_k:], tail_m], axis=0)
        else:
            pbest = best_U
            mean = mean_t

        if t >= next_log:
            d = env.unwrapped.data
            print(
                f"  H={H} N={N1}->{N2}->{N3} I={iters} ex={exec_steps} t={t:4d} ret={sum(rews):8.1f} "
                f"vx100={sum(rews[-100:])/100:5.2f} vx={d.qvel[0]:5.1f} wy={d.qvel[2]:5.1f} "
                f"fb={fallbacks} {time.time()-t0:5.1f}s",
                flush=True,
            )
            next_log += 100

    writer.flush()
    writer.close()
    env.close()
    return np.asarray(acts, dtype=np.float64), float(sum(rews)), fallbacks, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v9")
    p.add_argument("--H", type=int, default=40)
    p.add_argument("--N1", type=int, default=4096)
    p.add_argument("--N2", type=int, default=1024)
    p.add_argument("--N3", type=int, default=384)
    p.add_argument("--K-fine", type=int, default=64)
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--first-iters", type=int, default=20)
    p.add_argument("--exec-steps", type=int, default=2)
    p.add_argument("--temp", type=float, default=0.25)
    p.add_argument("--sigma", type=float, default=0.65)
    p.add_argument("--term-steps", type=float, default=15.0)
    p.add_argument("--k-vx", type=int, default=6)
    p.add_argument("--max-jv", type=float, default=50.0)
    p.add_argument("--jv-soft", type=float, default=42.0)
    p.add_argument("--jv-weight", type=float, default=0.5)
    p.add_argument("--pen-thresh", type=float, default=0.045)
    p.add_argument("--pen-weight", type=float, default=2000.0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=HERE)
    a = p.parse_args()

    xml = _xml_path()
    name = f"{a.tag}_H{a.H}_N{a.N1}_I{a.iters}_ex{a.exec_steps}_T{int(a.term_steps)}"
    tb_dir = os.path.join("runs", f"HalfCheetah-v4__hc_ceiling_{name}__1__{int(time.time())}")
    print(f"TensorBoard dir: {tb_dir}", flush=True)

    eng = TurboCEngine(xml, a.threads, a.N1, a.H, a.seed)
    try:
        acts, ret, nfb, secs = run_turbo_v9(
            eng, a.H, a.N1, a.N2, a.N3, a.K_fine, a.iters, a.first_iters, a.exec_steps,
            a.temp, a.sigma, a.term_steps, a.k_vx, a.max_jv, a.jv_soft, a.jv_weight,
            a.pen_thresh, a.pen_weight, tb_dir,
        )
    finally:
        eng.close()

    np.save(os.path.join(a.out, f"actions_{name}.npy"), acts)
    val = validate(acts, xml)
    res = {
        "name": name, "tb_dir": tb_dir, "H": a.H, "N1": a.N1, "N2": a.N2, "N3": a.N3,
        "K_fine": a.K_fine, "iters": a.iters, "exec_steps": a.exec_steps,
        "term_steps": a.term_steps, "threads": a.threads,
        "exec_return": ret, "fallbacks": nfb, "seconds": round(secs, 2), **val,
    }
    with open(os.path.join(a.out, f"results_{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
