"""When does a goal first stand out of unpractised episodes, and what must any rule spend that starts with all 34 alike? Recorded lives, no belief.
Episode of a goal: its bare stretches in order, any 1000 steps in a row. Noise: 1000 steps put together at random from stretches of the other goals that had under one own
practice, lived up to then (so they carry the speed of the self before and what the shared networks had learned, as the goal's own do). Movement: in ranges of random acting, in the
goal's direction. Out: above all but P of 4000 such episodes, and again in the next 1000 steps. usage: floor.py"""
import glob, json
import numpy as np
LIMIT = dict(v5=(57, 370), v7=(29, 190), v8=(34, 230), v11=(21, 150)); name = lambda k: "pay" if k == 34 else ("+" if k < 17 else "-") + str(k % 17)
rng = np.random.default_rng(1)
for life, (limit, paid) in LIMIT.items():
    d = glob.glob(f"runs/HalfCheetah-v4__td7_practice_value_{life}__1__*")[0]; S = [s for s in map(json.loads, open(d + "/stretches.jsonl")) if s["ray"] is not None and s["step"] <= 500000]
    n, own, rows = np.zeros(35), [], [[] for _ in range(35)]
    for s in S:
        k = s["ray"] % 35; r = (s["step"], s["steps"], s["pay"], (1 if k < 17 else -1) * s["change"][k % 17] if k < 34 else 0.0)
        if n[k] < 1 and k < 34: own.append((k, *r))
        n[k] += s["steps"] / 1000; rows[k].append((*r, n[k]))
    own = np.array(own)
    def noise(k, step):
        z = own[(own[:, 0] != k) & (own[:, 1] <= max(step, 50000))]; i = rng.integers(len(z), size=(4000, 60)); L = np.cumsum(z[i, 2], 1); m = np.concatenate([np.ones((4000, 1), bool), L[:, :-1] < 1000], 1)
        T = (z[i, 2] * m).sum(1) / 1000; return (z[i, 3] * m).sum(1) / T, (z[i, 4] * m).sum(1) / T
    print(f"\n{life} (to 500k); own practice when it first stands out, step over the noise's median in the next 2 practices")
    first, table = {}, []
    for k in range(35):
        R = np.array(rows[k]).reshape(-1, 5); end = np.cumsum(R[:, 1]) if len(R) else np.zeros(0); out = {}
        for i in range(len(R)):
            if end[i] < 1000 or k == 34 and i % 5: continue
            a = np.searchsorted(end, end[i] - 1000, side="right"); b = np.searchsorted(end, end[i] + 1000); w = slice(a, i + 1)
            if all((c, p) in out for c in (0, 1) for p in (.01, .001)): break
            base = noise(k, R[i, 0])
            for c in (0, 1):
                if k == 34 and c: continue
                for p in (.01, .001):
                    if (c, p) in out: continue
                    top = np.quantile(base[c], 1 - p); now = R[w, 2 + c].sum() / R[w, 1].sum() * 1000; nxt = R[i + 1:b + 1]; again = nxt[:, 2 + c].sum() / nxt[:, 1].sum() * 1000 if len(nxt) and nxt[:, 1].sum() > 500 else None
                    if now > top and (again is None or again > top):
                        far = R[i:np.searchsorted(end, end[i] + 2000) + 1]; out[c, p] = (end[i] / 1000, far[:, 2 + c].sum() / far[:, 1].sum() * 1000 - np.median(base[c]), R[i, 0] / 1000)
        table.append((k, end[-1] / 1000 if len(end) else 0, out))
        if k == 1: first = out
    seen = [t for t in table if t[1] >= 1]; print(f"  {len(seen)} of 35 have an own episode; the others can't be judged: {[name(t[0]) for t in table if t[1] < 1]}")
    f = lambda o: "never" if o is None else f"{o[0]:.1f} (+{o[1]:.0f}, at {o[2]:.0f}k)"
    for k, e, o in seen: print(f"    {name(k)}: own {e:.0f} | pay p=.001 {f(o.get((0, .001)))}, p=.01 {f(o.get((0, .01)))} | movement {'-' if k == 34 else f(o.get((1, .001)))}, p=.01 {'-' if k == 34 else f(o.get((1, .01)))}")
    b = noise(1, paid * 1000); print(f"  noise up to {paid}k: pay median {np.median(b[0]):.0f}, 99.9% {np.quantile(b[0], .999):.0f}; movement {np.median(b[1]):.2f}, {np.quantile(b[1], .999):.2f}")
    for p in (.001, .01):
        for what, cs in (("pay only", (0,)), ("pay and movement", (0, 1))):
            got = [first[c, p][0] for c in cs if (c, p) in first]
            if not got: print(f"  p={p} {what}: never stands out"); continue
            m = int(np.ceil(min(got) - 1e-9)); print(f"  p={p} {what}: pitch needs {m}; others before it, any rule: mean at least {16.5 * m:.0f}, in the worst place {33 * m}; chance to stay within {limit}: at most {min(limit // m + 1, 34) / 34:.2f}")
