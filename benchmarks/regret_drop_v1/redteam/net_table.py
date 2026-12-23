"""Collect the q3_net curves: situations needed to cut excess error to a level (best of 3 learning rates, 3-seed geometric mean)."""
import subprocess, pathlib, numpy as np
rows = [l.split() for l in (pathlib.Path(__file__).parent / "jobs_net.txt").read_text().splitlines()]
levels = (.3, .1, .05, .03); C = {}
for t, when, sig, init, job in rows:
    L = subprocess.run(["mlq", "logs", job], capture_output=True, text=True).stdout.splitlines(); ini = [l for l in L if l.startswith("init")]
    c = np.array([list(map(float, l.split()[1:])) for l in L if l.startswith("CURVE")])
    if len(c) < 26: print("incomplete", t, when, sig, init, job, len(c)); continue
    C[when, sig, init, t] = c
def need(n, y, lev):                                         # smoothed curve y[marks]; log-log interpolation
    z = np.log(np.maximum(y, 1e-9)); z = np.convolve(np.r_[z[0], z, z[-1]], np.ones(3) / 3, "valid"); k = np.argmax(z <= np.log(lev))
    if z[k] > np.log(lev): return np.inf
    return n[0] if k == 0 else np.exp(np.interp(np.log(lev), [z[k], z[k - 1]], np.log([n[k], n[k - 1]])))
for key in dict.fromkeys(k[:3] for k in C):
    print(f"\npayoff {key[0]}, noise {key[1]}, start {key[2]}\n{'target':<12}" + "".join(f"{'to '+str(l):>9}" for l in levels) + "   seed range at 0.1  / 0.05   final excess (best rate)")
    for k, c in C.items():
        if k[:3] != key: continue
        n = c[:, 0]; Y = np.log(np.nan_to_num(c[:, 1:], nan=1e9, posinf=1e9)).reshape(len(c), 3, 3); gm = np.exp(Y.mean(2)); N = np.array([[need(n, gm[:, i], l) for l in levels] for i in range(3)]); b = N[:, 1].argmin()
        s = [need(n, np.exp(Y[:, b, j]), .1) for j in range(3)]; b2 = N[:, 2].argmin(); s2 = [need(n, np.exp(Y[:, b2, j]), .05) for j in range(3)]; e = np.exp(Y[-3:].mean((0, 2)))
        print(f"{k[3]:<12}" + "".join(f"{x:>9.0f}" for x in N.min(0)) + f"   {min(s):.0f}..{max(s):.0f} / {min(s2):.0f}..{max(s2):.0f}   {e.min():.4f}")
