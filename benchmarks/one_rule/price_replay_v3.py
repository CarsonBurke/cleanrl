"""v3's rule and a new belief on the recorded lives v5, v7, v8, v11. No training. Criteria: DESIGN.md, "v3". Written before the final belief was run on any life.
The belief is told what v3 will tell it: movement (less that of random acting) and pay per whole episode, in spreads of the 26 random episodes (unpractised.py), nothing else. Whole
episodes are put together from a goal's stretches in order; a stretch that ends one is not split. A joint that is pushed to its stop again in every stretch then seems to travel far;
that favours goals that never pay, over untried ones. `pay` for ROWS leaves movement out.
Ties: a goal among n of equal index counts 1 / n, and is `first at some choice` only when it is first alone.
A (deciding): first by the recorded belief. B (reported): the rule's own life, every practice answered with the goal's next recorded episode.
usage: price_replay_v3.py run LIFE OUT.json FILE:CLASS [move|pay]   |   price_replay_v3.py read OUT.json..."""
import glob, json, sys; sys.path.insert(0, ".")
from collections import Counter
import numpy as np
MARKS = dict(v5=(256, 370, 32, 57), v7=(157, 190, 13, 29), v8=(165, 230, 20, 34), v11=(114, 150, 11, 21))  # sustained, paid (k steps); own practice of +1 and of the 33 others at `paid`
FLOOR = dict(v5=66, v7=33, v8=50, v11=33)  # what the others cost on average before one that stands out is met, floor.py
name = lambda k: "pay" if k == 34 else ("+" if k < 17 else "-") + str(k % 17)
def whole(S, U, moves):
    """Recorded stretches -> per skill its whole episodes: (step at the end, movement, pay)."""
    rows, part = [[] for _ in range(35)], {}
    for s in S:
        k = s["ray"] % 35; n, c, p = part.get(k, (0, 0.0, 0.0)); n, c, p = n + s["steps"], c + np.array(s["change"]) * U["reach"], p + s["pay"]
        if n >= 1000:
            move = np.nan if k == 34 or not moves else (1 if k < 17 else -1) * (c * 1000 / n - U["move_mean"])[k % 17] / U["move_spread"][k % 17]
            rows[k].append((s["step"], float(move), p * 1000 / n)); n, c, p = 0, 0.0, 0.0
        part[k] = n, c, p
    return rows
def live(life, out, path, told="move"):
    from cleanrl.td7.one_rule.least_price import LeastPrice, load_belief
    d = glob.glob(f"runs/HalfCheetah-v4__td7_practice_value_{life}__1__*")[0]; U = {k: np.array(v) for k, v in json.load(open("/var/tmp/one_rule/unpractised.json")).items()}
    P, S = ([json.loads(l) for l in open(f"{d}/{f}.jsonl")] for f in ("plan", "stretches")); rows = whole([s for s in S if s["ray"] is not None], U, told == "move"); res = dict(life=life, told=told, A=[], B=[])
    make = load_belief(path); new = lambda: LeastPrice(make(U["floor"], U["spread"], skills=35, seed=1), 1); rule, order = new(), sorted((r[0], k, r[1], r[2]) for k in range(35) for r in rows[k]); i = 0
    for p in P:
        if p["step"] > MARKS[life][1] * 1000: break
        while i < len(order) and order[i][0] <= p["step"]: rule.belief.record(order[i][1], order[i][2], order[i][3]); i += 1
        index = rule.price.index(1000 - p["step"] / 1000); res["A"].append(dict(step=p["step"], index=index.round(1).tolist(), first=np.flatnonzero(index == index.max()).tolist(), own=rule.belief.own.tolist()))
    rule, used, paid = new(), np.zeros(35, int), []
    for t in range(26, 500):
        c = rule.choose(1000 - t); k, over = c["skill"], False
        if c["again"] is not None: pay = paid[c["again"]]; rule.relived(c["again"], pay)
        else:
            over = used[k] >= len(rows[k]); r = rows[k][used[k]] if not over else rows[k][-1 - (used[k] % min(2, len(rows[k])))] if rows[k] else (0, 0.0 if told == "move" and k < 34 else np.nan, float(U["floor"]))
            used[k] += 1; pay = r[2]; rule.practised(k, r[1], pay); paid.append(pay)
        res["B"].append(dict(t=t, k=k, again=c["again"], pay=pay, over=bool(over), index=float(c["index"].max()), best=c["best"], ties=c["ties"], common=[round(float(x), 3) for x in rule.belief.common()["mean"]]))
    json.dump(res, open(out, "w"))
def read(files):
    passed = []
    for r in (json.load(open(f)) for f in files):
        life = r["life"]; sus, paid, own, others = MARKS[life]; t = np.array([a["step"] for a in r["A"]]) / 1000; share = np.array([(1 in a["first"]) / len(a["first"]) for a in r["A"]]); alone = np.array([a["first"] == [1] for a in r["A"]])
        early, late = bool(alone[t < sus].any()), share[t >= sus].mean(); passed.append(early and late >= .5); I = np.array([a["index"] for a in r["A"]])
        print(f"\n{life}, told {r['told']}. A {'passes' if passed[-1] else 'fails'}: +1 first alone at {t[alone][0] if alone.any() else None}k (sustained at {sus}k), share of choices before that {share[t < sus].mean():.2f}, from there to {paid}k {late:.2f}")
        for a, m in (("before", t < sus), ("after", t >= sus)):
            c = Counter()
            for q in np.flatnonzero(m):
                for k in r["A"][q]["first"]: c[k] += 1 / len(r["A"][q]["first"]) / m.sum()
            print(f"  first {a}: {[(name(k), round(v, 2)) for k, v in c.most_common(6)]} | median index: first {np.median(I[m].max(1)):.3g}, +1 {np.median(I[m][:, 1]):.3g}, pay {np.median(I[m][:, 34]):.3g}")
        B = r["B"]; k = np.array([b["k"] for b in B]); new = np.array([b["again"] is None for b in B]); T = np.array([b["t"] for b in B]); got = np.flatnonzero(np.cumsum((k == 1) & new) >= own); at = T[got[0]] if len(got) else None; spent = int((new & (k != 1) & (k != 34) & (T <= (at or 500))).sum())
        print(f"  B (reported only): +1 has {own} episodes at {at}k (recorded life {paid}k); others {spent} by then (old limit {others}, mean floor {FLOOR[life]}); pay skill practised {((k == 34) & new).sum()}, saved states lived {(~new).sum()}, records over {np.mean([b['over'] for b in B]):.2f}; most practised {[(name(j), c) for j, c in Counter(k[new]).most_common(6)]}")
    print(f"\nA: {sum(passed)} of {len(passed)} lives, 3 of 4 needed")
if __name__ == "__main__": read(sys.argv[2:]) if sys.argv[1] == "read" else live(*sys.argv[2:])
