"""What good upright scraps does a life stuck on its back hold? Saved rows only.

A best-way critic can piece together turns that were lived in different episodes. It can only rank
upright above the back from rows alone if the upright rows hold enough pay to piece together.
"""
import glob, numpy as np, torch
L = "/var/tmp/oab/lead/one_life_windows_v5_windows_v5_carry"
dirs = [f"{L}0_n{i}_s1_std0.1" for i in range(4)]+[f"{L}1_n0_s1_std0.1", f"{L}1_n3_s1_std0.1", "/var/tmp/oab/lead/one_life_neural_v5_lives_v5_g99_nudge2_s1_std0.1"]
for d in dirs:
    r = torch.load(d+"/life_rows.pt", map_location="cpu", weights_only=False)
    up = (np.cos(r["S"][:, 1].numpy()) >= 0).reshape(-1, 1000); R = r["R"].numpy().reshape(-1, 1000)
    back = R[50:][~up[50:]].mean()
    late = up.copy(); late[:10] = False                       # upright rows after the 10th episode
    q = np.quantile(R[up], [.5, .9, .99]); cs = np.cumsum(np.pad(R, ((0, 0), (1, 0))), 1); cu = np.cumsum(np.pad(up, ((0, 0), (1, 0))), 1)
    best = {}
    for w in (10, 30, 100, 300):                              # best mean pay over w turns upright in a row
        ok = cu[:, w:]-cu[:, :-w] == w; m = (cs[:, w:]-cs[:, :-w])/w
        best[w] = f"{m[ok].max():5.2f}(ep{np.argwhere(ok & (m == m[ok].max()))[0][0]:02d})" if ok.any() else "  none     "
    print(f"{d.split('/')[-1][9:-11]:32s} back {back:5.2f} | upright rows {up.sum():6d}, after ep10 {late.sum():5d} | their pay: middle {q[0]:5.2f} top tenth {q[1]:5.2f} top hundredth {q[2]:5.2f}, share above back {np.mean(R[up] > back):.2f} | best run of 10/30/100/300:", " ".join(best.values()))

print("\nceiling on any joining that uses each upright turn once: mean pay of the best 30/100/300/1000 upright turns, wherever lived")
for d in dirs:
    r = torch.load(d+"/life_rows.pt", map_location="cpu", weights_only=False)
    up = (np.cos(r["S"][:, 1].numpy()) >= 0).reshape(-1, 1000); R = r["R"].numpy().reshape(-1, 1000)
    top = np.sort(R[up])[::-1]
    print(f"{d.split('/')[-1][9:-11]:32s} back {R[50:][~up[50:]].mean():5.2f} |", " ".join(f"{top[:w].mean():5.2f}" for w in (30, 100, 300, 1000)))

print("\nlongest loop of distinct upright turns that could out-pay the back; and best 1,000 upright turns, best first, against the back, both at g = .99")
g = .99**np.arange(1000)
for d in dirs:
    r = torch.load(d+"/life_rows.pt", map_location="cpu", weights_only=False)
    up = (np.cos(r["S"][:, 1].numpy()) >= 0).reshape(-1, 1000); R = r["R"].numpy().reshape(-1, 1000)
    top = np.sort(R[up])[::-1]; back = R[50:][~up[50:]].mean()
    n = int((np.cumsum(top)/np.arange(1, len(top)+1) > back).sum())
    print(f"{d.split('/')[-1][9:-11]:32s} loop {n:4d} | {(g*top[:1000]).sum():6.1f} against {(g*back).sum():6.1f}")
