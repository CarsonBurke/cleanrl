"""Noiseless runs of the pay self, +pitch and five rays between, 10 normal resets, at the standard physics step and at 1/8 of it. usage: pay_measure.py FILES... -> FILE.npz: pay, pitch (net change in ranges), broke, speed as (step, self, episode)"""
import sys, os, numpy as np, torch, gymnasium as gym, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ["CUDA_VISIBLE_DEVICES"] = ""; import own_fork as F
T, C, E, DEG, DIVIDE = F.T, F.C, 10, (0, 15, 30, 45, 60, 75, 90), (1, 8); reach = np.load(F.OUT + "reach.npy")[1]; ENVS = {}
W = np.zeros((len(DEG), 1 + C), np.float32); W[:, 0], W[:, 2] = np.cos(np.radians(DEG)), np.sin(np.radians(DEG)); W[-1, 0] = 0; W = np.repeat(W, E, 0)
def make(divide): e = gym.make("HalfCheetah-v4"); b, dt = e.unwrapped, e.unwrapped.dt; b.model.opt.timestep /= divide; b.frame_skip *= divide; assert abs(b.dt - dt) < 1e-9; return e
def measure(path):
    if os.path.exists(path[:-3] + ".npz"): return path + " kept"
    sv = torch.load(path, map_location="cpu", weights_only=False); enc, act = T.Encoder(25, 6), T.Actor(25, 6, 1 + C, state_dependent=True); enc.load_state_dict(sv["fixed_encoder"]); act.load_state_dict(sv["actor"]); P = T.HostPolicy(enc, act); P.refresh(); sense = T.make_sense(range(8)); out = {k: [] for k in ("pay", "pitch", "broke", "speed")}
    for d in DIVIDE:
        if d not in ENVS: ENVS[d] = [make(d) for _ in W]; [e.reset(seed=0) for e in ENVS[d]]
        envs = ENVS[d]; brs = [T.Breaks(e) for e in envs] if d not in BR else BR[d]; BR[d] = brs; o = np.stack([e.reset(seed=9000 + i % E)[0] for i, e in enumerate(envs)]); [b.reset() for b in brs]; start, pay, broke, speed = o.copy(), np.zeros(len(W)), np.zeros(len(W), bool), np.zeros(len(W))
        for t in range(1000):
            a = P(sense(o), W)[0]
            for i, e in enumerate(envs): o[i], r, *_ = e.step(a[i]); pay[i] += r; broke[i] |= brs[i].step(a[i])
            speed = np.maximum(speed, np.abs(o[:, 11:]).max(1))
        sh = lambda x: x.reshape(len(DEG), E); [out[k].append(sh(v)) for k, v in (("pay", pay), ("pitch", (o - start)[:, 1] / reach), ("broke", broke), ("speed", speed))]
    np.savez(path[:-3] + ".part.npz", deg=DEG, divide=DIVIDE, **{k: np.stack(v) for k, v in out.items()}); os.replace(path[:-3] + ".part.npz", path[:-3] + ".npz"); return path
BR = {}
if __name__ == "__main__":
    with mp.Pool(min(3, len(sys.argv) - 1)) as p:
        for x in p.imap_unordered(measure, sys.argv[1:]): print(x, flush=True)
