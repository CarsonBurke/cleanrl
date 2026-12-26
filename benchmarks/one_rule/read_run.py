"""What the rule did and whether its forecasts were right. usage: python read_run.py RUN_FOLDER [upto_step]"""
import json, sys
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1] + "/decisions.jsonl")]
upto = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
rows = [r for r in rows if r["step"] <= upto]
G = np.array([r["goal"] for r in rows]); step = np.array([r["step"] for r in rows]); paid = np.array([r["paid"] for r in rows])
said, sd, b = (np.array([r[k] for r in rows]) for k in ("forecast", "spread", "b")); turn = np.r_[0, np.degrees(np.arccos(np.clip((G[1:] * G[:-1]).sum(1), -1, 1)))]
broke = np.array([r["broke"] for r in rows]); turns = np.array([r["turns"] for r in rows]); felt = np.array([r["felt"] for r in rows])
last = np.r_[paid[0], paid[:-1]]
near = np.array([paid[max(range(i), key=lambda j: G[j] @ G[i] + 1e-6 * j)] if i else paid[0] for i in range(len(rows))])  # last pay of the most alike goal
print("steps            episodes life(M) paid  forecast  in1  in2  err/last err/alike  turned>25  median angle to pay  b=0  body turns (most) broke")
edges = [26000, 40000, 60000, 80000, 100000] + list(range(150000, 500001, 50000))
for a, c in zip(edges[:-1], edges[1:]):
    m = (step > a) & (step <= c)
    if not m.any(): break
    z = np.abs(paid - said)[m] / sd[m]; e = ((paid - said)[m] ** 2).mean()
    print(f"{a:6d}-{c:6d} {m.sum():6d} {paid[step <= c].sum() / 1e6:8.2f} {paid[m].mean():7.0f} {said[m].mean():7.0f} {(z < 1).mean():6.2f} {(z < 2).mean():4.2f} {e / ((paid - last)[m] ** 2).mean():7.2f} {e / ((paid - near)[m] ** 2).mean():7.2f}"
          f" {(turn[m] > 25).mean():9.2f} {np.degrees(np.arccos(np.clip(np.median(G[m, 0]), -1, 1))):12.0f} {(b[m] == 0).mean():12.2f} {turns[m].mean():8.0f} ({turns[m][np.abs(turns[m]).argmax()]:.0f}) {broke[m].sum()}")
print("\nstretches of one goal (turn under 25 degrees), at least 4 episodes: first step, episodes, pay part, two largest sensors, paid first and last, index, b")
start = 0
for i in range(1, len(rows) + 1):
    if i == len(rows) or turn[i] > 25:
        if i - start >= 4:
            g = G[i - 1]; k = np.argsort(-np.abs(g[1:]))[:2]
            print(f"  {step[start]:6d} {i - start:4d}  {g[0]:.2f}  " + "  ".join(f"{g[1 + j]:+.2f} on {j}" for j in k) + f"  paid {paid[start]:.0f} -> {paid[i - 1]:.0f}  index {rows[i - 1]['index']:.0f}  b {b[i - 1]}")
        start = i
