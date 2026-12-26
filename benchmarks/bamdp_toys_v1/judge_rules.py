"""Criterion 3 of rules.py on draws 4 and 5 together, 16 instances per member. Plain arithmetic, no GPU.
A score's standard error is over instances. `every` also lists the score per instance; `blocks` judges the rules of blocks.py there, `fresh` its last ones on draws 6 and 7; `losses` gives the largest ratio of a rule's loss against knowing the world to
the optimum's, the number the theorems bound."""
import json, math, statistics as st, sys
from pathlib import Path

name, draws = next(((a, (4, 5)) for a in sys.argv if a == "blocks"), ("blocks", (6, 7)) if "fresh" in sys.argv else ("rules", (4, 5))); raw = [json.loads(Path(__file__).with_name("shape_scores").joinpath(f"{name}_{d}.json").read_text()) for d in draws]
RIGHT, WRONG = ("climb", "clues_far", "luck", "practice", "practice_linked", "practice_probe"), ("climb_wrong_prior", "practice_wrong_prior", "luck_overcount"); cells = RIGHT + WRONG; short = [c.replace("practice", "pr").replace("wrong_prior", "wrong") for c in cells]
row = lambda m, r: {k: raw[0][f"{m},{r}"][k] + raw[1][f"{m},{r}"][k] for k in ("loss", "best", "ratio")} if f"{m},{r}" in raw[0] and f"{m},{r}" in raw[1] else None
print(" " * 14 + "".join(f"{c:>17s}" for c in short))
names = list(dict.fromkeys(k.split(",")[1] for x in raw for k in x))
if "losses" in sys.argv:  # an agent that never learns: per instance from the row farthest from the optimum, since any row implies it
    out = []
    for m in cells:
        rows = [x for x in (row(m, r) for r in names) if x]
        far = [max(((abs(x["ratio"][i] - 1), x["best"][i] * (x["ratio"][i] - 1) / x["loss"][i]) for x in rows if abs(x["ratio"][i] - 1) > 1e-3), default=(0, math.nan))[1] for i in range(len(rows[0]["loss"]))] if rows else [math.nan]; out.append(f"{1 + max(far):.1f}")
    print(f"{'never learning':14s}" + "".join(f"{'0        x' + o:>17s}" for o in out))
for r in names:
    out, fail = [], []
    for m in cells:
        x = row(m, r)
        if x is None: out.append(f"{'-':>17s}"); continue
        l, b = x["loss"], x["best"]; s = 1 - sum(l) / sum(b); se = st.stdev([u - (1 - s) * v for u, v in zip(l, b)]) / st.mean(b) / len(b) ** 0.5
        out.append(f"{100 * s:9.0f} ({100 * se:4.1f})" + (f"x{max(x['ratio']):.1f}"[:5] if "losses" in sys.argv else " ")); fail += [m] * (100 * s < (80 if m in RIGHT else 60))
        if "every" in sys.argv: print(f"    {r} {m}: " + " ".join(f"{100 * (1 - u / v):.0f}" for u, v in zip(l, b)))
    print(f"{r:14s}" + "".join(out) + ("  GOOD ON ALL" if not fail and not any(o.strip() == "-" for o in out) else ""))
