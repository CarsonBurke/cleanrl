"""Applies the criteria written at the top of gauss.py to the output of gauss.py and shapes.py: `judge.py gauss` or `judge.py shapes`. `skip=_high` leaves out cells, which is not part of the criteria. Plain arithmetic, no GPU.
Added after the first shapes run, where every scale of some shapes has a worst cell of 0: worst cells within 1 point of each other count as tied and the higher mean wins."""
import json, statistics as st, sys
from pathlib import Path

name = sys.argv[1]; skip = [a[5:] for a in sys.argv[2:] if a.startswith("skip=")]; where = Path(__file__).with_name("shape_scores"); raw = [json.loads((where / f"{name}_{d}.json").read_text()) for d in (0, 1)]


def table(x):
    """{(rule, scale, r): {cell: [score per instance]}}; for shapes the instances are losses in units of the mean optimum."""
    out = {}
    for key, v in x.items():
        if name == "gauss": kind, belief, r, rule, c, k = key.split(","); out.setdefault((rule, float(c), float(r)), {}).setdefault(f"{kind}_{belief}", []).append(v[0])
        else: cell, r, rule, c = key.split(","); out.setdefault((rule, float(c), float(r)), {})[cell] = [v[0] + 100 * (st.mean(v[2]) - x) for x in v[2]]
    return out


spread = {(rule, float(c), float(r), cell, d): v[1] for d, x in enumerate(raw) if name == "shapes" for key, v in x.items() for cell, r, rule, c in [key.split(",")]}  # the suite's own standard error


old, new = map(table, raw); cells = [c for c in next(iter(new.values())) if not any(x in c for x in skip)]; worst = lambda row: min(st.mean(row[c]) for c in cells); mean = lambda row: st.mean(st.mean(row[c]) for c in cells); right = [c for c in cells if c.endswith("_right") or c in ("climb", "clues", "luck")]
se = lambda x: st.stdev(x) / len(x) ** 0.5; show = lambda x, key: f"{st.mean(x):.0f} ({spread.get(key) or se(x):.0f})"; print(" " * 22 + "".join(f"{c:>18s}" for c in cells) + "   worst"); pick = {}
for r in (0.0, 0.5):
    for rule in dict.fromkeys(k[0] for k in old):
        rows = {c: row for (u, c, q), row in old.items() if (u, q) == (rule, r)}; top = max(worst(x) for x in rows.values()); c = max((c for c, x in rows.items() if worst(x) >= top - 1), key=lambda c: mean(rows[c])); pick[rule, r] = c; row, base = new[rule, c, r], new["none", 1.0, r]
        alive = all(st.mean(row[x]) >= (80 if x in right else 60) for x in cells) and all(st.mean(row[x]) >= st.mean(base[x]) - 5 for x in cells if x not in right)
        for d, (tag, y) in enumerate((("tuning", rows[c]), ("fresh", row))): print(f"r{r} {rule:5s} c={c:<7g}{tag:7s}" + "".join(f"{show(y[x], (rule, c, r, x, d)):>18s}" for x in cells) + f"{worst(y):8.1f}" + ("  SURVIVES" if tag == "fresh" and alive else ""))
        if (rule, 1.0, r) in new and rule not in ("none", "draw"): print(f"      theory scale 1    worst fresh cell {worst(new[rule, 1.0, r]):.1f}: {'usable' if worst(new[rule, 1.0, r]) >= worst(row) - 5 else 'not usable'}; cells " + " ".join(f"{st.mean(new[rule, 1.0, r][x]):.0f}" for x in cells))
rules = [u for u, r in pick if r == 0.0]
for u in rules: d = [st.mean(new[u, pick[u, 0.0], 0.0][x]) - st.mean(new[u, pick[u, 0.0], 0.5][x]) for x in cells if (u, pick[u, 0.0], 0.5) in new]; print(f"{u}: every step minus refrozen at 0.5, fresh, same scale: " + " ".join(f"{x:+.1f}" for x in d))
for u in rules:
    for v in rules:
        x, y = new[u, pick[u, 0.5], 0.5], new[v, pick[v, 0.5], 0.5]
        if u != v and worst(x) > worst(y): cu = min(cells, key=lambda c: st.mean(y[c])); d = [a - b for a, b in zip(x[cu], y[cu])]; gap = worst(x) - worst(y); print(f"{u} over {v}: worst cell higher by {gap:.1f}; in {v}'s worst cell {cu} the paired difference is {st.mean(d):+.1f} ({se(d):.1f}) -> {'beats' if st.mean(d) > 2 * se(d) and gap > 2 * se(d) else 'not separated'}")
