"""+pitch in the own-practice forks (looked at afterwards): the ratio at each checkpoint, and the rates with all 34 wants sharing the batches. usage: own_rates.py"""
import numpy as np, json; O = "/var/tmp/infogain/own/"; W = 1; K = (10, 20, 30, 40); base = np.load(O + "past_100.npz")["net"].mean(1)[W]
rise = {a: np.array([[np.load(f"{O}{a}_{s}_{k}.npz")["net"].mean(1)[W] - base for k in K] for s in (1, 2)]) for a in ("b1", "bs", "b0", "b", "m", "x", "d", "a")}  # run, checkpoint
prac = {a: np.array([[(lambda o: sum(o[:-1]) / sum(o))(json.load(open(f"{O}{a}_{s}_own.json")))] for s in (1, 2)]) * np.array(K) for a in rise}
def rates(own, oth, pay, at):
    c0 = rise[pay][:, at].mean() / np.array(K)[at].mean(); f = lambda arms: np.mean([rise[a][:, at].mean() - c0 * (np.array(K)[at].mean() - prac[a][:, at].mean()) for a in arms]) / np.mean([prac[a][:, at].mean() for a in arms]); return f(own), f(oth), c0
def err(own, oth, pay, at, n=4000):  # each arm's mean moved by the noise between two runs, pooled over these arms
    keep = {a: rise[a].copy() for a in rise}; sd = np.sqrt(np.mean([rise[a][:, at].mean(1).var(ddof=1) for a in rise])); rng = np.random.default_rng(0); R = []
    for _ in range(n):
        for a in rise: rise[a] = keep[a] + sd / 2 ** .5 * rng.standard_normal()
        c = rates(own, oth, pay, at); R.append([*c, c[1] / c[0]])
    rise.update(keep); return sd, np.percentile(R, [5, 95], 0).round(2)
for name, own, oth, pay in (("batches on +pitch", ["b1"], ["bs"], "b0"), ("batches even; others = m, x, d", ["b"], ["m", "x", "d"], "a")):
    for lab, at in (("10k", [0]), ("20k", [1]), ("30k", [2]), ("40k", [3]), ("20-40k", [1, 2, 3])):
        c = rates(own, oth, pay, at); sd, q = err(own, oth, pay, at); net = lambda a: np.mean([rise[x][:, at].mean() for x in a]) - rise[pay][:, at].mean()
        print(f"{name:32s}{lab:7s} rise own {np.mean([rise[a][:, at].mean() for a in own]):5.1f} others {np.mean([rise[a][:, at].mean() for a in oth]):5.1f} pay {rise[pay][:, at].mean():5.1f} | others/own net of pay {net(oth) / net(own):5.2f} | c1 {c[0]:5.2f} c2 {c[1]:5.2f} c0 {c[2]:5.2f} c2/c1 {c[1] / c[0]:5.2f} [{q[0, 3]}, {q[1, 3]}] | sd between runs {sd:.1f}")
