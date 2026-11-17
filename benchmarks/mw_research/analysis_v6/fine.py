import numpy as np, sys
z = np.load(sys.argv[-1] if sys.argv[-1].endswith(".npz") else "benchmarks/mw_research/analysis_v6/scalars.npz")
A = ["_a0", "_a1", "_a2", "_a3"]
lo, hi = float(sys.argv[1]), float(sys.argv[2])
tags = sys.argv[3].split(",")
def series(a, t):
    return dict(zip(z[f"{a}|{t}|s"].tolist(), z[f"{a}|{t}|v"].tolist()))
mr = [series(a, "charts/mean_reward") for a in A]
ts = [series("_a0", t) for t in tags]
print("step     " + " ".join(f"{a:>6}" for a in A) + " " + " ".join(f"{t.split('/')[-1][:11]:>11}" for t in tags))
for s in sorted(mr[0]):
    if lo <= s <= hi:
        row = " ".join(f"{m.get(s, np.nan)*1000:6.0f}" for m in mr)
        ex = " ".join(f"{d.get(s, np.nan):11.4g}" for d in ts)
        print(f"{s/1e6:7.4f} {row} {ex}")
