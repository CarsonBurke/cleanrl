"""Looked at afterwards: how the roll's pay goes with its turning, when the pay self takes it over, what practice cost. usage: pay_course.py"""
import glob, re, os, json, numpy as np; O = "/var/tmp/infogain/pay/"; K = (10, 20, 30, 40, 50, 60)
Z = {}; [Z.setdefault((m[1], int(m[2])), {}).__setitem__(int(m[3]), np.load(f)) for f in glob.glob(O + "*_*_*.npz") if (m := re.match(r"([a-z]+)_(\d)_(\d+)\.npz", os.path.basename(f)))]
b1 = np.load(O + "start_b1.npz"); X = np.array([[z["pitch"][0, 6].mean(), z["pay"][0, 6].mean(), z["pitch"][1, 6].mean(), z["pay"][1, 6].mean()] for (a, r), v in Z.items() if a in ("on", "bare", "rays") for z in [b1, *v.values()]])
print("+pitch self in on, bare, rays: pay by ranges turned (standard, then step / 8)")
for lo, hi in ((100, 130), (130, 160), (160, 190), (190, 220), (220, 270)): j = (X[:, 0] >= lo) & (X[:, 0] < hi); print(f"  {lo}-{hi}: n {j.sum()} pay {X[j, 1].mean():.0f}  /8 {X[j, 3].mean():.0f} (turned {X[j, 2].mean():.0f})" if j.any() else f"  {lo}-{hi}: none")
ctl = [json.load(open(f"{O}control_{r}_life.json"))["pays"] for r in (1, 2)]; ctl = np.mean(ctl, 0); before = sum(json.load(open(O + "start_e_life.json"))) - sum(json.load(open(O + "start_b1_life.json")))
for (a, r), v in sorted(Z.items()):
    if a == "control" or len(v) < 6: continue
    roll = [max(v[k]["pay"][0, s].mean() if v[k]["pitch"][0, s].mean() >= 40 else -1 for s in range(7)) for k in K]; selfp = [v[k]["pay"][0, 0].mean() for k in K]; turn = [v[k]["pitch"][0, 0].mean() for k in K]; pays = np.array(json.load(open(f"{O}{a}_{r}_life.json"))["pays"]); d = before + np.cumsum(ctl - pays); c = np.mean([v2[k]["pay"][0, 0].mean() for b, v2 in Z.items() if b[0] == "control" for k in (50, 60)])
    f = lambda t: next((k for k, x in zip(K, t) if x), None); gain = pays[-10:].mean() - ctl[-10:].mean()
    print(f"{a} {r}: a rolling self pays as much as the control's pay self from {f([x >= np.mean([v2[k]['pay'][0, 0].mean() for b, v2 in Z.items() if b[0] == 'control']) for x, k in zip(roll, K)])}k; pay self rolls from {f([x >= 40 for x in turn])}k | life: debt {d[-1] / 1e6:.2f}M at 60k (highest {d.max() / 1e6:.2f}M at {int(d.argmax()) + 1}k), last 10k {gain:+.0f} per episode" + (f", paid back after {d[-1] / gain:.0f}k more at that rate" if gain > 0 else ""))
