"""Ranks of forward pitch by what the critics claim, by own practice and by the plan, and the test of the claims against what is really reached.

usage (repo root): python benchmarks/practice_critic/score.py DIR_WITH_CLAIMS
"""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, "benchmarks/practice_course")
import data  # noqa: E402
from forecast import Life  # noqa: E402

data.LAST["practice_value_v11"], data.SHORT["practice_value_v11"] = 325, "v11"
LIVES = ["practice_value_v3_pitchenc", "practice_value_v3", "practice_value_v3_full", "practice_value_v5", "practice_value_v7", "practice_value_v8", "practice_value_v11",
         "practice_control_v1_fixedshare", "practice_value_v1", "practice_value_v1_pitchenc", "practice_value_v4"]
PITCH, BACK = 1, 18


def rank(x, k=PITCH):
    """1 = first; ties share the middle place."""
    return 1 + (x > x[k]).sum() + ((x == x[k]).sum() - 1) / 2


def times_next(x):
    return x[PITCH] / max(np.delete(x, PITCH).max(), 1e-9)


def practice(life, t):
    """Own steps in thousands, bare and mixed, and the change reached over the last 1k bare steps."""
    d = life.raw
    mine = np.array([d["steps"][(d["ray"] == k) & (d["want"] != data.PAY) & (d["t"] <= t)].sum() for k in range(34)])
    return mine, np.array([life.recent(k, t)[1] for k in range(34)])


def quantities(z):
    r, unit = z["reach"], z["scale"]
    raw = {"gap": z["pool_claim"].mean(1) - z["pool_base"].mean(1), "claim": z["pool_claim"].mean(1), "edge": z["pool_edge"]}
    out = {name: x / r for name, x in raw.items()} | {f"{name}, own unit": x * unit for name, x in raw.items()}
    out["twins apart"] = z["pool_twin"] / r
    out["truth"], out["truth at 400"] = z["true_gap"].mean(1) / r, z["true_net"].mean(1) / r
    out["alone at 400"] = z["true_net_own"].mean(1) / r
    out["unit alone"] = r * unit
    out["gap / twins"], out["claim / twins"] = out["gap"] / out["twins apart"], out["claim"] / out["twins apart"]
    out["switch gap"] = (z["switch_claim"] - z["switch_base"]).mean(1) / r
    return out


def without_steps(x, own):
    """What a line in log own steps leaves."""
    line = np.c_[np.ones(34), np.log(own + 0.1)]
    return x - line @ np.linalg.lstsq(line, x, rcond=None)[0]


def show(label, rows):
    print(f"\n{label}")
    for row in rows:
        print("  ".join(str(c).rjust(w) for c, w in zip(row, [14] + [9] * (len(row) - 1))))


def after_the_fact(table, where):
    """Looked at after the first tables: units, direction, signal over twin noise, and one trial per want."""
    for step in (100, 200, 300):
        rows = []
        for name in LIVES:
            if (name, step) in table:
                q, own, reached = table[name, step]
                z = np.load(where / f"{name}_{step}000.npz")
                trial = z["true_net_own"] / z["reach"][:, None]
                rows.append([data.SHORT[name], f"{rank(q['unit alone']):g}", *(f"{rank(q[n]):g}" for n in ("gap / twins", "claim / twins", "alone at 400")),
                             *(f"{x[PITCH]:.2f}/{x[BACK]:.2f}" for x in (q["claim"], q["gap"], q["alone at 400"], reached)), f"{own[PITCH]:.1f}/{own[BACK]:.1f}",
                             f"{np.mean([rank(trial[:, e]) == 1 for e in range(trial.shape[1])]):.2f}", f"{np.median([rank(trial[:, e]) for e in range(trial.shape[1])]):g}"])
        show(f"{step}k, after the fact: ranks, then forward/backward pitch", [["life", "unit", "gap/tw", "claim/tw", "alone", "claim +/-", "gap +/-", "moves +/-", "lived +/-", "own +/-", "1 trial", "med rank"], *rows])


def main():
    where, table, moved = Path(sys.argv[1]), {}, []
    names = ["gap", "claim", "edge", "gap, own unit", "claim, own unit", "edge, own unit", "twins apart", "truth", "truth at 400"]
    for step in (100, 200, 300):
        rows, null, tops = [], [], []
        for life_name in LIVES:
            path = where / f"{life_name}_{step}000.npz"
            if not path.exists():
                continue
            z, life = np.load(path), Life(life_name)
            q, (own, reached) = quantities(z), practice(life, step)
            table[life_name, step] = (q, own, reached)
            left = without_steps(q["gap"], own)
            rows.append([data.SHORT[life_name], *(f"{rank(q[n]):g}" for n in names), f"{rank(reached):g}", f"{rank(z['share']):g}", f"{rank(z['free']):g}", f"{rank(own):g}", f"{rank(left):g}",
                         f"{own[PITCH]:.1f}", f"{own.min():.2f}"])
            over = q["switch gap"] - q["truth"]
            null.append([data.SHORT[life_name], *(f"{spearmanr(a, b)[0]:+.2f}" for a, b in ((q["gap"], own), (over, own), (q["switch gap"], q["truth"]), (q["twins apart"], own), (reached, q["truth"]))),
                         f"{np.median(over):+.2f}", f"{over[PITCH]:+.2f}", f"{q['switch gap'][PITCH]:.2f}", f"{q['truth'][PITCH]:.2f}", f"{q['truth at 400'][PITCH]:.2f}", f"{times_next(q['gap']):.2f}"])
            order = np.argsort(-q["gap"])[:4]
            true = np.argsort(-q["truth at 400"])[:4]
            tops.append([data.SHORT[life_name], "claimed", *(f"{data.WANTS[k]} {q['gap'][k]:.2f}" for k in order), "true@400", *(f"{data.WANTS[k]} {q['truth at 400'][k]:.2f}" for k in true)])
        show(f"{step}k: rank of forward pitch among 34 by", [["life", "gap", "claim", "edge", "gap u", "claim u", "edge u", "twins", "truth", "true400", "reached", "share", "free", "own", "gap-own", "own k", "least k"], *rows])
        print("mean rank".rjust(14) + "  " + "  ".join(f"{np.mean([float(r[c]) for r in rows]):9.1f}" for c in range(1, 15)))
        show(f"{step}k: null", [["life", "gap~own", "over~own", "gap~true", "twin~own", "rch~true", "over med", "over +1", "gap +1", "true +1", "t400 +1", "x next"], *null])
        show(f"{step}k: first four", tops)
    print("\nchange of what a want really moves in 400 steps between checkpoints, against own steps (bare and mixed) in between")
    for life_name in LIVES:
        for a, b in ((100, 200), (200, 300)):
            if (life_name, b) in table:
                (qa, oa, _), (qb, ob, _) = table[life_name, a], table[life_name, b]
                steps, rise = ob - oa, qb["alone at 400"] - qa["alone at 400"]
                k = np.arange(34) != PITCH
                few = k & (steps < 1)
                many = k & (steps >= 1)
                moved.append([data.SHORT[life_name], f"{a}-{b}", few.sum(), *(f"{x:.2f}" for x in (np.mean(rise[few]) if few.any() else np.nan, np.mean(rise[many]) if many.any() else np.nan,
                              np.abs(rise[few]).max() if few.any() else np.nan, spearmanr(steps[k], rise[k])[0], steps[PITCH], rise[PITCH]))])
    show("", [["life", "steps", "wants<1k", "rise few", "rise many", "most few", "corr", "pitch k", "rise +1"], *moved])
    after_the_fact(table, where)
    for path in sorted((p for p in where.glob("*.npz") if p.stem[:4] in ("fit_", "past")), key=lambda p: (p.stem.split("_")[0], int(p.stem.split("_")[1]))):
        z = np.load(path)
        q = quantities(z)
        over = q["switch gap"] - q["truth"]
        print(f"\n{path.stem}: rank of forward pitch " + ", ".join(f"{n} {rank(q[n]):g}" for n in names) + f"; backward by gap {rank(q['gap'], BACK):g}")
        print("   unit alone %g, gap / twins %g, moves alone %g; forward / backward: claim %.2f / %.2f, gap %.2f / %.2f, moves %.2f / %.2f" % (
            rank(q["unit alone"]), rank(q["gap / twins"]), rank(q["alone at 400"]), *(q[n][k] for n in ("claim", "gap", "alone at 400") for k in (PITCH, BACK))))
        print("   gap~true %+.2f, median overclaim %+.2f, pitch claimed %.2f true %.2f; first four %s; true@400 %s" % (
            spearmanr(q["switch gap"], q["truth"])[0], np.median(over), q["switch gap"][PITCH], q["truth"][PITCH],
            ", ".join(f"{data.WANTS[k]} {q['gap'][k]:.2f}" for k in np.argsort(-q["gap"])[:4]), ", ".join(f"{data.WANTS[k]} {q['truth at 400'][k]:.2f}" for k in np.argsort(-q["truth at 400"])[:4])))


if __name__ == "__main__":
    main()
