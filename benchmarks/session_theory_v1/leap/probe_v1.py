"""Do ordinary recorded HalfCheetah transitions support the winding-class account? CPU, reads files only.
P1: which observed coordinates have displacement that keeps growing with lag.  P2: x advance per turn."""
import glob, sys, numpy as np, torch
NAMES = ["z", "pitch", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"]
DT = 0.05
def segments(o, n):
    """Maximal runs where next state equals the following state (ordered, same env, no reset)."""
    ok = np.all(np.abs(n[:-1] - o[1:]) < 1e-5, axis=1)
    cut = np.flatnonzero(~ok) + 1
    return np.split(np.arange(len(o)), cut)
def load(f):
    d = torch.load(f, map_location="cpu", weights_only=False)["replay"]
    o, n, r = (d[k].numpy().astype(np.float64) for k in ("raw_obs", "raw_next", "rew"))
    return o, n, r
for f in sorted(glob.glob("benchmarks/pc_interp_v1/snapshots/replay/iter*.pt")):
    o, n, r = load(f)
    best = None
    for stride in (1, 16):
        idx = np.concatenate([np.arange(s, len(o), stride) for s in range(stride)])
        segs = [idx[s] for s in segments(o[idx], n[idx])]
        L = np.mean([len(s) for s in segs])
        if best is None or L > best[0]: best = (L, stride, segs)
    L, stride, segs = best
    segs = [s for s in segs if len(s) >= 200]
    print(f"\n{f.split('/')[-1]} stride={stride} mean_seg={L:.0f} segs>=200: {len(segs)} "
          f"pitch range [{o[:,1].min():.1f},{o[:,1].max():.1f}] |rate|>5: {np.mean(abs(o[:,10])>5):.4f} "
          f"mean vx {o[:,8].mean():.2f}")
    if not segs: continue
    for j, nm in enumerate(NAMES):
        row = []
        for T in (1, 5, 20, 50, 100, 190):
            d = np.concatenate([o[s[T:], j] - o[s[:-T], j] for s in segs])
            row.append(np.sqrt(np.mean(d**2)))
        print(f"  {nm:7s} rms displacement at lag 1,5,20,50,100,190: " + " ".join(f"{v:6.2f}" for v in row)
              + f"   190/20 = {row[-1]/row[2]:.2f}")
    # P2: windows of 20 steps: net turn against x advance, raw and conditional on entry speed
    W = 20; dth, dx, v0 = [], [], []
    for s in segs:
        for a in range(0, len(s) - W, W):
            w = s[a:a+W]; dth.append(o[w, 10].sum()*DT); dx.append(o[w, 8].sum()*DT); v0.append(o[w[0], 8])
    dth, dx, v0 = map(np.array, (dth, dx, v0))
    A = np.c_[np.ones_like(dth), dth, v0]; b, *_ = np.linalg.lstsq(A, dx, rcond=None)
    big = np.abs(dth) > np.pi
    print(f"  P2 windows {len(dth)}, |turn|>half: {big.sum()}, slope m/turn raw {np.polyfit(dth,dx,1)[0]*2*np.pi:.2f}, "
          f"given entry speed {b[1]*2*np.pi:.2f}; mean dx half-turn windows fwd {dx[dth>np.pi].mean() if (dth>np.pi).any() else np.nan:.1f} "
          f"back {dx[dth<-np.pi].mean() if (dth<-np.pi).any() else np.nan:.1f} all {dx.mean():.1f}")
