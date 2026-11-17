import numpy as np, sys
z = np.load(sys.argv[5] if len(sys.argv) > 5 else "benchmarks/mw_research/analysis_v6/scalars.npz")
def get(a, tag):
    return z[f"{a}|{tag}|s"], z[f"{a}|{tag}|v"]
A = ["_a0", "_a1", "_a2", "_a3"]
lo, hi, step = [float(x) for x in sys.argv[1:4]]
tags = sys.argv[4].split(",") if len(sys.argv) > 4 else []
edges = np.arange(lo, hi + step, step)
hdr = "step   " + " ".join(f"{a:>7}" for a in A) + " | " + " ".join(f"{t.split('/')[-1][:12]:>12}" for t in tags)
print(hdr)
for e0, e1 in zip(edges[:-1], edges[1:]):
    row = []
    for a in A:
        s, v = get(a, "charts/mean_reward")
        m = (s >= e0) & (s < e1)
        row.append(f"{v[m].mean()*1000:7.0f}" if m.any() else "      -")
    extra = []
    for t in tags:
        s, v = get("_a0", t)
        m = (s >= e0) & (s < e1)
        extra.append(f"{np.mean(v[m]):12.4g}" if m.any() else "           -")
    print(f"{e0/1e6:5.2f}M " + " ".join(row) + " | " + " ".join(extra))
