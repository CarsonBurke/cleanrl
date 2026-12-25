"""Generate return matrices R[world, policy, horizon] and nominal-world transitions for HalfCheetah."""
import ctypes, os, subprocess, sys, time
from pathlib import Path
import numpy as np, mujoco, gymnasium

HERE = Path(__file__).parent
OUT = HERE / "data"; OUT.mkdir(exist_ok=True)
mj = Path(mujoco.__file__).parent
so = OUT / "hc_worlds.so"
subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(HERE / "hc_worlds.c"), "-o", str(so),
                f"-I{mj}/include", f"{mj}/libmujoco.so.2.3.3", f"-Wl,-rpath,{mj}", "-lm"], check=True)
L = ctypes.CDLL(str(so))
xml = str(Path(gymnasium.__file__).parent / "envs/mujoco/assets/half_cheetah.xml").encode()
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
D = ctypes.c_double
threads = int(os.environ.get("HC_THREADS", 8))
rng = np.random.default_rng(1)
CP = np.array([10, 30, 100, 300, 1000], np.int32)
good = np.load(HERE.parents[2] / "hc_ceiling_v1/theta_v5C_H120_P96_s1.npy")
nx, nw = 256, 256
glob = rng.normal(size=(nx // 2, 506)) * rng.uniform(1, 4, size=(nx // 2, 1))
sig = np.geomspace(0.01, 0.5, nx // 2)[:, None]
loc = good + sig * rng.normal(size=(nx // 2, 506)); loc[0] = good
TH = np.ascontiguousarray(np.concatenate([glob, loc]))
worlds = {"p1": np.repeat(np.exp(rng.uniform(np.log(.7), np.log(1 / .7), (nw, 1))), 20, 1),
          "p20": np.exp(rng.uniform(np.log(.7), np.log(1 / .7), (nw, 20)))}
worlds["p1"][:, :7] = 1; worlds["p1"][:, 13:] = 1  # one unknown scalar: motor strength
for k, W in worlds.items():
    W = np.ascontiguousarray(W); R = np.zeros((nw, nx, len(CP))); t = time.time()
    assert L.returns(xml, P(W), nw, P(TH), nx, P(CP), len(CP), threads, P(R)) == 0
    np.savez(OUT / f"ret_{k}.npz", R=R, W=W, cp=CP)
    print(k, "sec", round(time.time() - t), "nan", np.isnan(R).mean(), "ret quantiles", np.nanquantile(R[..., -1], [0, .1, .5, .9, 1]).round(), flush=True)
H = 1000
dist = np.zeros((nx, 2, H)); tr = np.zeros((nx, H, 41)); dr = np.zeros((nx, 3))
assert L.probe(xml, P(TH), nx, H, D(1e-8), threads, P(dist), P(tr), P(dr)) == 0
np.savez(OUT / "probe.npz", dist=dist, tr=tr.astype(np.float64), dr=dr, TH=TH)
print("nominal returns: good policy", dr[nx // 2], "global max", dr[:nx // 2, 0].max(), "local quantiles", np.quantile(dr[nx // 2:, 0], [0, .25, .5, .75, 1]).round())
