"""The rule of least price on v11's belief, on recorded practice lives. No training. Criteria: DESIGN.md, "v2, v11's belief with the rule of least price".
A: the recorded belief, what has the least price at every recorded choice. B: the rule's own life, each goal answering with its own next recorded episode.
Looked at after the first result: HORIZON caps the episodes left (the time in which a lift common to all skills would halve their losses); PAST gives goals other than +1 no episode
from later than the present, which favours +1 by hand and so is a generous test. usage: price_replay.py LIFE OUT.json [HORIZON] [PAST] [DRAWS] [BELIEF]   |   price_replay.py read OUT.json..."""
import glob, importlib, json, sys; sys.path.insert(0, ".")
from collections import Counter
import numpy as np
from cleanrl.td7.one_rule.price import Price, V11Belief
MARKS = dict(v5=(256, 370, 32, 57), v7=(157, 190, 13, 29), v8=(165, 230, 20, 34), v11=(114, 150, 11, 21))  # sustained, paid (k steps); own practice of +1 and of the 33 others at `paid`
name = lambda k: "pay" if k == 34 else ("+" if k < 17 else "-") + str(k % 17)
def begin(P, seed=1, draws=2048, belief="v11"):
    """belief: v11, or module:function, called with (first lines of plan.jsonl, seed, draws). It needs record(skill, steps, change, pay), change in ranges of random acting."""
    if belief != "v11": m, f = belief.split(":"); return getattr(importlib.import_module(m), f)(P, seed, draws)
    b = V11Belief(17, seed, draws); b.reach = np.ones(17); b.free = np.array(P[0]["free"]); b.pay_reach = next(p["pay"] / p["reached"] for p in P if p["reached"] > 1.01); return b
def live(life, out, cap=1000, past=0, draws=2048, belief="v11"):
    d = glob.glob(f"runs/HalfCheetah-v4__td7_practice_value_{life}__1__*")[0]
    P, S = ([json.loads(l) for l in open(f"{d}/{f}.jsonl")] for f in ("plan", "stretches")); S = [s for s in S if s["ray"] is not None]; res = dict(life=life, cap=cap, past=past, A=[], B=[])
    one, two, i = begin(P, 1, draws, belief), begin(P, 2, draws, belief), 0; own = np.zeros(35); price = [Price(one, 1), Price(two, 2)]
    for p in P:
        if p["step"] > MARKS[life][1] * 1000: break
        while i < len(S) and S[i]["step"] <= p["step"]:
            for b in (one, two): b.record(S[i]["ray"], S[i]["steps"], np.array(S[i]["change"]), S[i]["pay"])
            own[S[i]["ray"]] += S[i]["steps"] / 1000; i += 1
        I, J = (b.index(min(cap, 1000 - p["step"] / 1000)) for b in price); res["A"].append(dict(step=p["step"], index=I.round(1).tolist(), other=J.round(1).tolist(), pay=p["pay"], own=own.round(2).tolist()))
    rows = [[s for s in S if s["ray"] % 35 == k] for k in range(35)]; used, b, own = np.zeros(35, int), begin(P, 1, draws, belief), np.zeros(35); price = Price(b, 1)
    for t in range(26, 500):
        I = price.index(min(cap, 1000 - t)) if own[34] else None; k = 34 if I is None else int(I.argmax()); n, pay, over = 0, 0.0, 0
        R = rows[k] if not past or k in (1, 34) else [s for s in rows[k] if s["step"] <= t * 1000] or rows[k][:1]
        while n < 1000 and R:
            r = R[used[k]] if used[k] < len(R) else None
            if r is None:  # the record is over: its last two episodes again
                over = 1; L = np.cumsum([s["steps"] for s in R[::-1]]); tail = R[-(int(np.searchsorted(L, 2000)) + 1):]; r = tail[(used[k] - len(R)) % len(tail)]
            own[k] += r["steps"] / 1000; b.record(k, r["steps"], np.array(r["change"]), r["pay"]); n += r["steps"]; pay += r["pay"]; used[k] += 1
        if not R: own[k] += 1; b.record(k, 1000, np.zeros(17), 0.0); over = 1
        res["B"].append(dict(t=t, k=k, pay=pay * 1000 / max(n, 1), over=over, own=own[k], index=None if I is None else I.round(1).tolist()))
    json.dump(res, open(out, "w"))
def read(files):
    x, D = Price(None), 2048; g = np.array([0, 1, 2, 4, 8, 16.0]); f = np.tile(np.array([[5.0]]), (6, D))
    dead = np.random.default_rng(0).random(D) < .9; two = np.where(dead, 0, 10.0) * np.ones((6, 1)); mass = lambda B: (B ** g[:-1] - B ** g[1:]) / (1 - B); B = 100 / 101
    exact = .1 * 10 / (1 - B) / (.1 / (1 - B) + .9)  # leave after one look if dead
    print(f"check of the index: sure pay 5 -> {x._index([f, f * 0], (.01, .01), g, np.arange(1, 6), mass(B), B):.3f}; 10 with chance .1, seen at once -> {x._index([two, two * 0], (.01, .01), g, np.arange(1, 6), mass(B), B):.2f}, by hand {exact * 0 + (.1 * 10 / (1 - B)) / (.1 / (1 - B) + .9):.2f}")
    for file in files:
        r = json.load(open(file)); life = r["life"]; s, p, own, others = MARKS[life]; A = r["A"]; t = np.array([a["step"] for a in A]) / 1000; I = np.array([a["index"] for a in A]); J = np.array([a["other"] for a in A]); f = I.argmax(1)
        print(f"\n{life} horizon {r.get('cap', 1000)}, no later episodes {r.get('past', 0)} A: +1 first: {np.mean(f[t < s] == 1):.2f} of choices before it was sustained ({s}k), first time {t[f == 1][0] if (f == 1).any() else None}k; {np.mean(f[t >= s] == 1):.2f} from there to {p}k | same first with other draws {np.mean(f == J.argmax(1)):.2f}")
        for a, m in (("before", t < s), ("after", t >= s)): print("  first", a, [(name(k), c) for k, c in Counter(f[m]).most_common(8)], f"| median index of first {np.median(I[m].max(1)):.3g}, +1 {np.median(I[m][:, 1]):.3g}, pay self {np.median(I[m][:, 34]):.3g}, pay lived {np.median([a['pay'] for a, q in zip(A, m) if q]):.0f}")
        Bk = np.array([b["k"] for b in r["B"]]); T = np.array([b["t"] for b in r["B"]]); pay = np.array([b["pay"] for b in r["B"]]); got = np.flatnonzero(np.cumsum(Bk == 1) >= own); at = T[got[0]] if len(got) else None
        spent = int(((Bk != 1) & (Bk != 34) & (T <= (at or 500))).sum()); print(f"  B: +1 has {own} episodes at {at}k (recorded life {p}k); the 33 others got {spent} by then (recorded {others}); passes {at is not None and at <= p and spent <= others}")
        for a, z in ((26, 60), (60, 100), (100, 200), (200, 300), (300, 500)):
            m = (T >= a) & (T < z); print(f"    {a}-{z}k: pay {np.mean(Bk[m] == 34):.2f}, +1 {np.mean(Bk[m] == 1):.2f}, others {np.mean((Bk[m] != 1) & (Bk[m] != 34)):.2f} {[(name(k), c) for k, c in Counter(Bk[m]).most_common(6)]}; record over in {np.mean([b['over'] for b, q in zip(r['B'], m) if q]):.2f}; paid {pay[m].mean():.0f}")
        c = Counter(Bk); print("    whole life, episodes per goal:", [(name(k), c[k]) for k in sorted(c, key=lambda k: -c[k])], f"never tried {34 - len(set(c) - {34})}; changes of goal {(np.diff(Bk) != 0).sum()}; life pay {pay.sum() / 1e6:.2f}M")
    print("\nforecast of a goal's next stretch against what came (bare, over 300 steps, 100k on), in pay per episode, by episodes of life since it was last practised")
    E = []
    for life in MARKS:
        d = glob.glob(f"runs/HalfCheetah-v4__td7_practice_value_{life}__1__*")[0]; P, S = ([json.loads(l) for l in open(f"{d}/{q}.jsonl")] for q in ("plan", "stretches")); ps = np.array([q["step"] for q in P]); last = {}
        for q in S:
            k = q["ray"]
            if k is None or k < 0 or q["step"] > 500000: continue
            j = np.searchsorted(ps, q["step"] - q["steps"], side="right") - 1
            if j >= 0 and q["steps"] > 300 and q["step"] > 1e5 and k in last and k != 1: E.append(((q["step"] - q["steps"] - last[k]) / 1000, q["pay"] * 1000 / q["steps"] - P[j]["yields"][k], P[j]["own"][k], P[j]["pay"]))
            last[k] = q["step"]
    E = np.array(E)
    for a, z in ((0, 3), (3, 10), (10, 30), (30, 100), (100, 500)):
        m = (E[:, 0] >= a) & (E[:, 0] < z); print(f"  {a}-{z}: {m.sum()} stretches, came - forecast median {np.median(E[m, 1]):.0f}, mean {E[m, 1].mean():.0f} +- {E[m, 1].std() / max(m.sum(), 1) ** .5:.0f}, own practice {np.median(E[m, 2]):.1f}, pay self {np.median(E[m, 3]):.0f}")
if __name__ == "__main__": read(sys.argv[2:]) if sys.argv[1] == "read" else live(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6]), *sys.argv[6:7])
