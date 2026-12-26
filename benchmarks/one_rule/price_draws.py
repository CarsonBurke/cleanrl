"""How many draws does the ranking need? Two or more independent sets of draws on the recorded belief at choices spread evenly over part A of the replay.
usage: price_draws.py LIFE OUT.json CHOICES DRAWS:SETS... [BELIEF]   |   price_draws.py read OUT.json..."""
import glob, itertools, json, sys, time; sys.path.insert(0, ".")
import numpy as np
from benchmarks.one_rule.price_replay import MARKS, begin
from cleanrl.td7.one_rule.price import Price
if sys.argv[1] == "read":
    R = [r for f in sys.argv[2:] for r in json.load(open(f))]
    for D in sorted({r["draws"] for r in R}):
        q = [r for r in R if r["draws"] == D]; pairs = [(a, b) for r in q for a, b in itertools.combinations(r["index"], 2)]
        same = np.array([np.argmax(a) == np.argmax(b) for a, b in pairs]); per = np.array([np.mean([np.argmax(a) == np.argmax(b) for a, b in itertools.combinations(r["index"], 2)]) for r in q])
        lost = np.array([1 - b[int(np.argmax(a))] / max(b) for a, b in pairs])
        print(f"{D} draws: same first skill in {same.mean():.3f} +- {per.std() / len(per) ** .5:.3f} of {len(q)} choices; where not, the other's first is worth {np.median(lost[~same]) if (~same).any() else 0:.2f} less (median); {np.mean([r['seconds'] for r in q]):.1f} s per episode end")
else:
    life, out, choices = sys.argv[1], sys.argv[2], int(sys.argv[3]); belief = sys.argv[-1] if sys.argv[-1].count(":") and not sys.argv[-1][0].isdigit() else "v11"; res = []
    d = glob.glob(f"runs/HalfCheetah-v4__td7_practice_value_{life}__1__*")[0]; P, S = ([json.loads(l) for l in open(f"{d}/{f}.jsonl")] for f in ("plan", "stretches"))
    for step in [P[i]["step"] for i in np.linspace(0, sum(p["step"] <= MARKS[life][1] * 1000 for p in P) - 1, choices).round().astype(int)]:
        for D, sets in (map(int, a.split(":")) for a in sys.argv[4:] if a[0].isdigit()):
            index, t = [], time.time()
            for seed in range(1, sets + 1):
                b = begin(P, seed, D, belief)
                for s in S:
                    if s["step"] <= step and s["ray"] is not None: b.record(s["ray"], s["steps"], np.array(s["change"]), s["pay"])
                index.append(Price(b, seed).index(1000 - step / 1000).tolist())
            res.append(dict(life=life, step=step, draws=D, index=index, seconds=(time.time() - t) / sets))
        json.dump(res, open(out, "w"))
