"""Readings of roll_fork.py as fixed in its header. usage: roll_read.py [RUNS, default 1,2]"""
import sys, json, numpy as np
RUNS = [int(r) for r in (sys.argv[1] if len(sys.argv) > 1 else "1,2").split(",")]; DEG = (0, 15, 30, 45, 60, 75, 90); D = {(a, r): json.load(open(f"/var/tmp/practice/roll/{a}_{r}.json"))["log"] for a in ("back", "graft", "bare") for r in RUNS}
get = lambda a, r, k, d="fine": np.array([x[d][k] for x in D[a, r]], float); last = slice(-3, None)
for a in ("back", "graft", "bare"):
    for r in RUNS:
        L = D[a, r]; print(f"{a} run {r}: life pay M at 20k..100k", [round(x["life"] / 1e6, 3) for x in L[2::2]], "lived breaks", L[-1]["broke"], "| broken in evaluation /8", int(get(a, r, "broke").sum()), "standard", int(get(a, r, "broke", "standard").sum()))
        for name, i in (("pay", 0), ("+30", 2), ("+pitch", 6)): print(f"   {name:7s} /8 pay", get(a, r, "pay")[:, i].astype(int).tolist(), "turns", get(a, r, "turns")[:, i].astype(int).tolist(), "| standard, last three", int(get(a, r, "counted", "standard")[last, i].mean()))
base = {r: get("back", r, "pay")[:, 0] for r in RUNS}; bs = {r: get("back", r, "counted", "standard")[:, 0] for r in RUNS}
for a in ("graft", "bare"):
    for i, d in enumerate(DEG):
        if a == "graft" and i: continue
        c = np.array([(get(a, r, "pay")[:, i] - base[r])[last] for r in RUNS]); m = c.mean(1); s = np.array([(get(a, r, "counted", "standard")[:, i] - bs[r])[last].mean() for r in RUNS]); rise = [get(a, r, "pay")[last, i].mean() - get(a, r, "pay")[5:8, i].mean() for r in RUNS]
        print(f"{a} {'pay' if i == 0 else f'ray {d}':7s} - back pay, /8, last three: runs {np.round(m).astype(int).tolist()} ({np.round(100 * m / [base[r][last].mean() for r in RUNS], 1).tolist()}%), mean {m.mean():+.0f}, sd between runs {m.std(ddof=1) if len(m) > 1 else float('nan'):.0f}, over checkpoints {np.round(c.std(1, ddof=1)).astype(int).tolist()}; turns {[int(get(a, r, 'turns')[last, i].mean()) for r in RUNS]}; rise since 50-70k {np.round(rise).astype(int).tolist()}; standard {np.round(s).astype(int).tolist()}")
print("back pay self, last three:", {r: int(base[r][last].mean()) for r in RUNS}, "standard", {r: int(bs[r][last].mean()) for r in RUNS})
