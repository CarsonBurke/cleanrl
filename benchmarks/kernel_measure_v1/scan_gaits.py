"""Which checkpoints hold more than one gait? Reads logged training streams only (no simulation)."""
import glob, sys
import numpy as np
for name in ["base", "lr6e4", "g97", "g995", "steps256", "ent01", "ep4", "lam85"]:
    d = sorted(glob.glob(f"runs/HalfCheetah-v4__prior_gate_log_v1_{name}__1__*"))[-1]
    obs, rew, done = (np.load(f"{d}/{k}.npy", mmap_mode="r") for k in ("obs", "rew", "done"))
    pitch, done, rew = np.array(obs[..., 1]), np.array(done), np.array(rew)
    rows = []
    for lane in range(16):
        ends = np.flatnonzero(done[:, lane])
        for a, b in zip(ends[:-1], ends[1:]):
            if b - a != 1000: continue
            p = pitch[a + 1:b + 1, lane]; w = np.cos(p[200:])
            rows.append((a, (w < 0).mean(), rew[a + 1:b + 1, lane].sum(), np.abs(np.diff(p)).mean()))
    r = np.array(rows); r = r[np.argsort(r[:, 0])]
    print(f"\n{name}: {len(r)} full episodes; per eighth of training: frac episodes mostly inverted | mixed | return p10/50/90")
    for q in np.array_split(r, 8):
        inv = q[:, 1] > .8; up = q[:, 1] < .2
        s = f"  {q[0,0]*16/1e6:4.1f}M inv {inv.mean():.2f} up {up.mean():.2f} mixed {(~inv&~up).mean():.2f}  R {np.percentile(q[:,2],[10,50,90]).round()}"
        if inv.sum() > 5 and up.sum() > 5: s += f"  R inv {np.median(q[inv,2]):.0f} up {np.median(q[up,2]):.0f}"
        print(s)
