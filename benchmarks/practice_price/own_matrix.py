"""Second question of the own-practice forks: does it matter which other want is practised? Even batches, arms b m x d (and a), wants not practised. usage: own_matrix.py"""
import numpy as np, json; O = "/var/tmp/infogain/own/"; C = 17; name = lambda k: ("+" if k < C else "-") + str(k % C); F = {"b": 1, "m": 18, "x": json.load(open(O + "X.json"))["want"]}
for q in ("net", "aim", "pay"):
    g = lambda z: z["pay"][1:].mean(1) if q == "pay" else z[q].mean(1); base = g(np.load(O + "past_100.npz")); G = {a: np.array([np.mean([g(np.load(f"{O}{a}_{s}_{k}.npz")) for k in (20, 30, 40)], 0) - base for s in (1, 2)]) for a in ("b", "m", "x", "d", "a", "e")}
    keep = [k for k in range(2 * C) if k not in F.values()]; rows = np.stack([G[a] for a in "bmxd"])[:, :, keep]  # arm, run, want
    within = rows.var(1, ddof=1).mean(0); between = rows.mean(1).var(0, ddof=1) - within / 2; tot = rows.mean(1).var(0, ddof=1) * 2 / np.maximum(within, 1e-12)  # F with 3, 4 df per want
    print(f"{q}: want not practised, 31: variance of arm means x 2 / variance between runs, median {np.median(tot):.2f} (1 = nothing), share above 6.6 (5% by chance) {np.mean(tot > 6.6):.2f}; pooled after scaling by each want's sd {np.mean(rows.mean(1).var(0, ddof=1) * 2 / within.clip(1e-12)) if q != 'net' else np.mean(rows.mean(1).var(0, ddof=1)) * 2 / np.mean(within):.2f}")
    print("   mean rise over the 31:", {a: round(float(v[:, keep].mean()), 3) for a, v in G.items()}, "sd between runs of that mean", round(float(np.sqrt(np.mean([v[:, keep].mean(1).var(ddof=1) for v in G.values()]))), 3))
    print("   on each other: " + "; ".join(f"{name(k)} under {a}: {G[a][:, k].round(2).tolist()}" for k in F.values() for a in "bmxda"))
