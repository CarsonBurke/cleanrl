"""Does v11's belief know how fast practice unfolds? Recorded lives, no training. 1. forecasts of the later practices of each goal against what came; 2. what silence leaves of a
late start; 3. the simplest rule: goals in turn, each dropped after 3 practices without a record, then live by the best. usage: belief_check.py"""
import sys; sys.path.insert(0, ".")
import glob, json
import numpy as np
from benchmarks.one_rule.price_replay import MARKS, begin
M = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512.0]); fine = np.unique(np.concatenate([M, np.geomspace(1, 512, 37)]))
lives = {}
for life in MARKS:
    d = glob.glob(f"runs/HalfCheetah-v4__td7_practice_value_{life}__1__*")[0]
    P, S = ([json.loads(l) for l in open(f"{d}/{f}.jsonl")] for f in ("plan", "stretches")); lives[life] = P, [s for s in S if s["ray"] is not None and s["step"] <= 500000]
def around(R, k):
    """Own clock, pay and movement per episode of a goal, over windows of about one episode (or a fifth of the practice so far)."""
    L = np.array([r["steps"] for r in R]) / 1000; n = np.cumsum(L); sg = 1 if k < 17 else -1
    pay, net = np.array([r["pay"] for r in R]), np.array([sg * r["change"][k % 17] for r in R]); out = []
    for i in range(len(R)):
        m = np.abs(n - n[i]) <= max(.5, .1 * n[i]); out.append((n[i], pay[m].sum() / L[m].sum(), net[m].sum() / L[m].sum()))
    return np.array(out).T
rows, late = [], []
for life, (P, S) in lives.items():
    ps = np.array([p["step"] for p in P])
    for k in range(34):
        R = [s for s in S if s["ray"] == k]
        if sum(r["steps"] for r in R) < 3000: continue
        n, pay, net = around(R, k); end = n[-1]; i = len(n) - 1
        then = np.array([P[max(np.searchsorted(ps, r["step"]) - 1, 0)]["pay"] for r in R]); two = np.array([pay[(n <= z) & (n > z - 2)].mean() if z >= 2 else -np.inf for z in n])
        reached = np.flatnonzero(two >= .9 * then); paid = len(reached) > 0; Yend = then[reached[0]] * .9 if paid else then[-1]  # paid: over two episodes, nine tenths of what the pay self paid then
        for start in (1, 2, 3, 5, 8, 13, 20, 32):
            if start > .67 * end: break
            i = np.flatnonzero(n >= start)[0]; T = R[i]["step"]; b = begin(P)
            for s in S:
                if s["step"] <= T: b.record(s["ray"], s["steps"], np.array(s["change"]), s["pay"])
            f, x, _, _ = b.course(k, fine); now = b.own[k]; Y = b.pay_level()
            for what, y, F in (("pay", pay, f), ("movement", net, x)):
                for m in (1, 3, 10, 30):
                    if now + m > end: continue
                    came = np.interp(now + m, n, y); q = np.array([np.interp(m, fine, F[:, j]) for j in range(0, F.shape[1], 4)]); lo, md, hi = np.quantile(q, [.05, .5, .95])
                    late.append((life, k, paid, what, start, m, came, lo, md, hi, q.mean(), np.interp(now, n, y)))
                top = y[n > now].max() if (n > now).any() else -np.inf
                # practices to the level the goal really had at its end (paid), or to pay as much as running (stalled)
                level = (np.interp(n[reached[0]], n, y) if paid else np.interp(end, n, y)) if what == "movement" else Yend
                hit = n[(n > now) & (y >= level)]
                if len(hit) and hit[0] - now > .5 and F[0].mean() < level:
                    need = np.array([fine[np.argmax(c >= level)] if (c >= level).any() else np.inf for c in F.T]); mean = F.mean(1); by_mean = fine[np.argmax(mean >= level)] if (mean >= level).any() else np.inf
                    rows.append((life, k, paid, what, start, hit[0] - now, np.median(need), by_mean, np.mean(need <= hit[0] - now), level))
                elif not len(hit) and what == "pay":
                    m = end - now; rows.append((life, k, paid, "never", start, m, np.nan, np.nan, np.mean([(np.interp(np.linspace(0, m, 9), fine, c) >= Yend).any() for c in F.T[::4]]), level))
print("1a. forecast against what came: share within 5-95%, share above 95% (belief too low or too slow), below 5%")
for paid in (True, False):
    for what in ("pay", "movement"):
        for m in (1, 3, 10, 30):
            q = [r for r in late if r[2] == paid and r[3] == what and r[5] == m]
            if len(q) > 3: c, lo, md, hi, mean, nw = np.array([r[6:] for r in q], float).T; print(f"  {'paid   ' if paid else 'stalled'} {what} {m} ahead: {len(q)} cases, {len({r[:2] for r in q})} goals | inside {np.mean((c >= lo) & (c <= hi)):.2f}, above {np.mean(c > hi):.2f}, below {np.mean(c < lo):.2f} | median now {np.median(nw):.4g}, came {np.median(c):.4g}, forecast median {np.median(md):.4g}, forecast mean {np.median(mean):.4g}")
print("goals:", {l: [("+" if k < 17 else "-") + str(k % 17) + ("*" if p else "") for k, p in sorted({(r[1], r[2]) for r in late if r[0] == l})] for l in lives}, "* = paid")
print("1b. practices needed, predicted / actual, to the level reached (movement: its last; pay: what the pay self had). inf: over 512 practices")
for paid in (True, False):
    for what in ("pay", "movement"):
        q = [r for r in rows if r[2] == paid and r[3] == what]
        if q:
            r1, r2 = np.array([r[6] / r[5] for r in q]), np.array([r[7] / r[5] for r in q]); f = lambda z: "%.2g (%.2g to %.2g)" % tuple(np.quantile(z, [.5, .25, .75], method="nearest"))
            print(f"  {'paid' if paid else 'stalled'} {what}: {len(q)} cases, {len({r[:2] for r in q})} goals | half of the draws: {f(r1)} | the mean course: {f(r2)} | chance given to being there by then {np.mean([r[8] for r in q]):.2f}")
q = [r for r in rows if r[3] == "never"]; print(f"  never as good as the pay self in its record: {len(q)} cases, {len({r[:2] for r in q})} goals | chance the belief gave it {np.mean([r[8] for r in q]):.2f}, median record left {np.median([r[5] for r in q]):.1f} practices")
print("  +1 case by case (life, own practice, needed, half of draws, mean course, chance given by then):", *[f"\n    {r[0]} {r[3]} from {r[4]}: {r[5]:.1f}, {r[6]:.3g}, {r[7]:.3g}, {r[8]:.2f}" for r in rows if r[1] == 1 and r[3] != "never"])
print("2. silence (movement 0 +- .1, pay -300 +- 60 per episode): chance sustained, chance of a start still to come, that it comes within 10 / 60 / 900 more; chance that pay beats 5000 within 60")
P, S = lives["v11"]
for free, k in ((.86, 1), (.68, 0), (.06, 5), (.01, 9), (.001, 3)):
    for n in (0, 1, 3, 10, 30):
        b = begin(P); b.free[k] = free; rng = np.random.default_rng(1)
        for s in S:
            if s["ray"] == -1 and s["step"] <= 40000: b.record(-1, s["steps"], np.zeros(17), s["pay"])
        for _ in range(n): c = np.zeros(17); c[k] = .1 * rng.standard_normal(); b.record(k, 1000, c, -300 + 60 * rng.standard_normal())
        f, x, _, _ = b.course(k, fine); s, l = b.told[k]; beat = (f[fine <= 60] > 5000).any(0).mean()
        print(f"  free {free}: {n} silent | sustained {s:.3f}, still to start {l:.3f}, within " + " / ".join(f"{l * (m / (m + n) if n else 1):.3f}" for m in (10, 60, 900)) + f" | beats 5000 within 60: {beat:.3f}")
print("3. goals in turn, dropped after 3 without a record (20 orders), own clocks as in B; pay self first in line as v11 has to start with it")
for life, (_, _) in lives.items():
    d = glob.glob(f"runs/HalfCheetah-v4__td7_practice_value_{life}__1__*")[0]; S = [json.loads(l) for l in open(d + "/stretches.jsonl")]; eps = []
    for k in range(35):
        R = [s for s in S if s["ray"] is not None and s["ray"] % 35 == k]; e, n, p = [], 0, 0.0
        for r in R:
            n += r["steps"]; p += r["pay"]
            if n >= 1000: e.append(p * 1000 / n); n, p = 0, 0.0
        eps.append(e if e else [p * 1000 / n if n else 0.0])
    ep = lambda k, i: eps[k][i] if i < len(eps[k]) else eps[k][-1 - (i % min(2, len(eps[k])))]; out = []
    for o in range(20):
        order = [34] + list(np.random.default_rng(o).permutation(34)); used, best, t, total, at = np.zeros(35, int), np.full(35, -np.inf), 26, 0.0, None
        for k in order:
            dry = 0
            while dry < 3 and t < 500:
                p = ep(k, used[k]); used[k] += 1; t += 1; total += p; dry = 0 if p > best[k] else dry + 1; best[k] = max(best[k], p); at = t if k == 1 and used[1] == MARKS[life][2] else at
        while t < 500: k = int(best.argmax()); p = ep(k, used[k]); used[k] += 1; t += 1; total += p; best[k] = max(best[k], p); at = t if k == 1 and used[1] == MARKS[life][2] else at
        out.append((at or 999, used[1], used[34], total / 1e6, int(best.argmax())))
    a = np.array(out, float); print(f"  {life}: +1 has {MARKS[life][2]} episodes at median {np.median(a[:, 0]):.0f}k (999 = never), in {np.mean(a[:, 0] < 999):.2f} of orders; +1 {np.median(a[:, 1]):.0f}, pay {np.median(a[:, 2]):.0f} episodes; life pay {np.median(a[:, 3]):.2f}M ({a[:, 3].min():.2f} to {a[:, 3].max():.2f}); ends with {sorted(((int(k) % 17 if k < 34 else 'pay'), int(c)) for k, c in zip(*np.unique(a[:, 4], return_counts=True)))if False else [int(k) for k in np.unique(a[:, 4])]}")
