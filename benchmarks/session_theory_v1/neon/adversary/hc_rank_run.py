"""DIAGNOSTIC ONLY (resettable simulator, many worlds). (1) Does the return-linear dimension saturate as more worlds and
policies near a good gait are sampled? By Eckart-Young the r-truncation error of R lower-bounds the RMS error of EVERY
r-dimensional feature map. (2) How rough is the return as a function of one physical scalar (motor strength)?"""
import ctypes, os
from pathlib import Path
import numpy as np, gymnasium
HERE = Path(__file__).parent; OUT = HERE / "data"
L = ctypes.CDLL(str(OUT / "hc_worlds.so")); P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
xml = str(Path(gymnasium.__file__).parent / "envs/mujoco/assets/half_cheetah.xml").encode(); th = int(os.environ.get("HC_THREADS", 8))
rng = np.random.default_rng(2); CP = np.array([100, 1000], np.int32)
good = np.load(HERE.parents[2] / "hc_ceiling_v1/theta_v5C_H120_P96_s1.npy")
def run(W, TH):
    W, TH = np.ascontiguousarray(W), np.ascontiguousarray(TH); R = np.zeros((len(W), len(TH), 2))
    assert L.returns(xml, P(W), len(W), P(TH), len(TH), P(CP), 2, th, P(R)) == 0; return R
TH = good + np.geomspace(.01, .5, 512)[:, None] * rng.normal(size=(512, 506))
deltas = 10.0 ** -np.arange(1, 13); W = np.ones((13, 20)); W[1:, 7:13] += deltas[:, None]
R = run(W, TH[:256:4]); spread = R[0, :, 1].std()
print("motor strength changed by", deltas); print("median |return change|", np.median(np.abs(R[1:, :, 1] - R[0, :, 1]), 1).round(3), "spread across policies", spread.round(), flush=True)
W = np.exp(rng.uniform(np.log(.7), np.log(1 / .7), (512, 20))); R = run(W, TH); np.savez(OUT / "ret_big.npz", R=R, W=W)
for h in (0, 1):
    for n in (64, 128, 256, 512):
        M = R[:, :, h][np.ix_(rng.permutation(512)[:n], rng.permutation(512)[:n])]; D = np.median(np.ptp(M, axis=1))
        s = np.linalg.svd(M, compute_uv=False); e = np.sqrt(np.maximum(0, (s**2).sum() - np.cumsum(s**2)) / M.size) / D
        print(f"H={CP[h]} {n}x{n}: features needed by ANY linear representation for RMS error 5%/2%/1%/0.1% of Delta:", [int((e > q).sum() + 1) for q in (.05, .02, .01, .001)], flush=True)
