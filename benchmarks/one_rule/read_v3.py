"""v3's reader. L: life pay to 500k, a broken episode counts 0, one above 26k counts 26k. S: 200 episodes without noise at 200k, broken ones and those above 26k count 0 (DESIGN.md).
usage: read_v3.py life RUN...                          L and what was lived for, from the logs of a run folder
       read_v3.py score MODEL...                       S of saved networks, each living the want it was saved with (v3: best_200000, the others: their pay self)
       read_v3.py compare v3=L:S,L:S,... v11=... control=...   the reading fixed in DESIGN.md"""
import itertools, json, os, sys; sys.path.insert(0, ".")
import numpy as np
CAP = 26000
def life(run, upto=500000):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    e = EventAccumulator(run, size_guidance={"scalars": 0}); e.Reload(); pay, broke = e.Scalars("life/mixed_return"), e.Scalars("breaks/episode"); assert [x.step for x in pay] == [x.step for x in broke]
    step = np.array([x.step for x in pay]) + 1; p = np.array([x.value for x in pay]); b = np.array([x.value for x in broke]) > 0; m = step <= upto; counted = np.where(b, 0, np.minimum(p, CAP)); at = [k for k in (100, 200, 300, 400, 500) if k * 1000 <= step.max()]
    print(f"{os.path.basename(run.rstrip('/'))}: L {counted[m].sum() / 1e6:.3f}M to {step[m].max()} | by step (k) {[(k, round(float(counted[step <= k * 1000].sum()) / 1e6, 2)) for k in at]} | broken {b[m].sum()}, above 26k {(~b & (p > CAP))[m].sum()} of {m.sum()} episodes")
    if not os.path.exists(run + "/decisions.jsonl"): return
    E = [json.loads(l) for l in open(run + "/episodes.jsonl")]; D = {d["step"]: d for d in map(json.loads, open(run + "/decisions.jsonl")) if "step" in d}; E = [r for r in E if r["skill"] is not None and r["step"] <= upto]; name = lambda k: "pay" if k == 34 else ("+" if k < 17 else "-") + str(k % 17)
    print("   steps (k)  pay practised  saved lived  others (different, new)   paid less forecast: median, mean   most practised"); tried = set(); last = {}; again = []
    for a, z in zip((26, 60, 100, 150, 200, 300, 400), (60, 100, 150, 200, 300, 400, 500)):
        R = [r for r in E if a * 1000 < r["step"] <= z * 1000]; P = [r for r in R if r["again"] is None]; k = [r["skill"] for r in P]; other = set(k) - {34}
        if not R: break
        gap = [r["told"] - D[r["step"] - r["steps"]]["told"][r["skill"]] for r in P]; top = sorted(set(k), key=lambda q: -k.count(q))[:4]
        print(f"   {a:3d}-{z:3d}   {k.count(34):6d} {len(R) - len(P):14d} {len(k) - k.count(34):10d} ({len(other)}, {len(other - tried)}) {np.median(gap) if gap else 0:20.0f} {np.mean(gap) if gap else 0:8.0f}      {[(name(q), k.count(q)) for q in top]}"); tried |= other
    for i, r in enumerate(E):  # goals taken up again after at least 5 other episodes
        if r["again"] is None and r["skill"] != 34:
            if r["skill"] in last and i - last[r["skill"]][0] > 5: again.append(r["told"] - last[r["skill"]][1])
            last[r["skill"]] = i, r["told"]
    print(f"   order of first practice: {[name(k) for k in dict.fromkeys(r['skill'] for r in E if r['again'] is None)]}\n   goals taken up again after 5 or more other episodes: {len(again)}, pay then less pay when left: median {np.median(again) if again else float('nan'):.0f}")
    V = {x.step: x.value for x in e.Scalars("charts/episodic_return")}; print("   pay self in evaluation / what the belief expects of it:", [(s // 1000, round(V[s]), round(D[max(q for q in D if q <= s)]["told"][34])) for s in range(50000, upto + 1, 50000) if s in V])
def score(models, N=200):
    import gymnasium as gym, torch
    from cleanrl.td7.one_rule import td7_one_rule_v3 as T
    torch.set_num_threads(1); envs = [gym.make("HalfCheetah-v4") for _ in range(N)]; watch = [T.Breaks(e) for e in envs]
    for f in models:
        sv = torch.load(f, map_location="cpu", weights_only=False); E, A = T.Encoder(25, 6), T.Actor(25, 6, 18, state_dependent=True); E.load_state_dict(sv["fixed_encoder"]); A.load_state_dict(sv["actor"]); P = T.HostPolicy(E, A); P.refresh()
        for i, e in enumerate(envs): e.reset(seed=70000 + i)
        want = np.asarray(sv["want"], np.float32); p, _, _, b = T.evaluate(P, T.make_sense(sv["positions"]), envs, watch, np.repeat(want[None], N, 0), 1.0); c = np.where(b | (p > CAP), 0, p)
        print(f"{f}: S {c.mean():.0f} +- {c.std() / N**.5:.0f}; broken {b.sum()}, above 26k {(~b & (p > CAP)).sum()} of {N}; want {[(int(i), float(want[i])) for i in np.flatnonzero(want)]}", flush=True)
def compare(groups):
    G = {g.split("=")[0]: np.array([[float(x) for x in q.split(":")] for q in g.split("=")[1].split(",")]) for g in groups}; L = {k: v[:, 0] for k, v in G.items()}; M = {k: v.mean(0) for k, v in G.items()}
    for k, v in G.items(): print(f"{k}: L {np.round(v[:, 0], 2)} mean {M[k][0]:.2f}; S {v[:, 1].round()} mean {M[k][1]:.0f}")
    def chance(a, b):
        x = np.concatenate([a, b]); d = [x[list(c)].mean() - np.delete(x, list(c)).mean() for c in itertools.combinations(range(len(x)), len(a))]; return np.mean(np.array(d) >= a.mean() - b.mean() - 1e-12)
    p = {k: chance(L["v3"], L[k]) for k in ("v11", "control")}; print("p by permutation, one-sided:", {k: round(float(v), 3) for k, v in p.items()})
    better = all(M["v3"][0] > M[k][0] and p[k] <= .1 for k in p); good = M["v3"][0] >= .95 * M["v11"][0] and M["v3"][1] >= M["v11"][1]; drop = M["v3"][0] < M["control"][0] and M["v3"][1] <= M["control"][1]
    print("reading:", ", ".join([t for t, ok in (("better over a life", better), ("as good as v11", good), ("dropped", drop)) if ok]) or "undecided")
if __name__ == "__main__":
    if sys.argv[1] == "life": [life(r) for r in sys.argv[2:]]
    else: dict(score=score, compare=compare)[sys.argv[1]](sys.argv[2:])
