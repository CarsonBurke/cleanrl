"""Would the rule have put the movement that later paid first? Recorded practice lives, no training. Criteria: DESIGN.md, v2. Stretches lived for the same signed
coordinate at the same mix (bare, or mixed with pay) are put together, in order, until they make 1000 steps: one row. usage: python grow_replay.py"""
import glob, json, sys; sys.path.insert(0, ".")
from collections import Counter
import gymnasium as gym, numpy as np
from cleanrl.td7.one_rule.grow import Grow
env = gym.make("HalfCheetah-v4"); env.action_space.seed(1); o = env.reset(seed=1)[0]; X, Y, reach = [], [], np.zeros(17)
for _ in range(26):
    xs, pay = [o], 0
    for _ in range(1000): o, r, *_ = env.step(env.action_space.sample()); xs.append(o); pay += r
    xs = np.array(xs); X.append(xs[-1] - xs[0]); Y.append(pay); reach = np.maximum(reach, np.ptp(xs, 0)); o = env.reset()[0]
X, Y = np.array(X), np.array(Y); unit = np.sqrt((X**2).mean(0)) / reach  # the logs count in ranges of random acting
print("unit of x, in ranges:", np.round(unit, 2), "(sensor 1 is pitch)")
name = lambda k: ("+" if k < 17 else "-") + str(k % 17)
bare = np.zeros((34, 18)); bare[np.arange(34), 1 + np.arange(34) % 17] = np.where(np.arange(34) < 17, 1, -1)
for life, sustained, paid in (("v5", 256, 370), ("v7", 157, 190), ("v8", 165, 230), ("v11", 114, 150)):
    d = glob.glob(f"runs/HalfCheetah-v4__td7_practice_value_{life}__1__*")[0]; rule = Grow(17, 1)
    for x, p in zip(X, Y): rule.lived(None, x / reach / unit, p)
    pile, log, best, own = {}, [], -np.inf, 0.0
    for line in open(d + "/stretches.jsonl"):
        r = json.loads(line)
        if r["step"] > paid * 1000: break
        w0, w1 = r["want"]; kind = "pay" if w0 > .999 else (r["coord"], w1 > 0, w0 < .001)
        s = pile.setdefault(kind, [0, np.zeros(18), np.zeros(17), 0.0]); goal = np.zeros(18); goal[0] = w0; goal[1 + r["coord"]] += w1
        s[0] += r["steps"]; s[1] += r["steps"] * goal; s[2] += r["change"]; s[3] += r["pay"]
        if s[0] < 1000: continue
        f = 1000 / s[0]; goal = s[1] / np.linalg.norm(s[1]); rule.lived(goal, s[2] * f / unit, s[3] * f); del pile[kind]
        if kind == "pay": best = max(best, s[3] * f)
        own += (kind[0] == 1 and kind[1]) * goal[2] ** 2 if kind != "pay" else 0
        if best < 0: continue
        ratio, gain, loss = rule.score(bare, best); order = np.argsort(-ratio); u = rule.choose(best); v, g, l = rule.score(np.stack([u, bare[1]]), best); m = rule.memory.read(rule.key(u[None]))[0][0]
        log.append(dict(step=r["step"], first=order[0], rank=int(np.flatnonzero(order == 1)[0]) + 1, gain=gain[1], loss=loss[1], own=own, others=np.median(np.delete(gain, 1)), top=u, beats=v[0] / v[1], easy=m[-1] > .9 * best, x=rule.memory.read(rule.key(bare[1:2]))[0][0][1]))
    t = np.array([q["step"] for q in log]) / 1000; rank = np.array([q["rank"] for q in log]); before, after = t < sustained, t >= sustained
    at = t[np.flatnonzero(rank == 1)[0]] if (rank == 1).any() else None
    print(f"\n{life}: rows {len(log)}; +1 first at {at}k (sustained {sustained}k); first in {np.mean(rank[before] == 1):.2f} of choices before, {np.mean(rank[after] == 1):.2f} from there to {paid}k; median rank {np.median(rank[before]):.0f}, {np.median(rank[after]):.0f}")
    for a, b, m in (("before", "", before), ("after", "", after)): print("  first", a, [(name(k), c) for k, c in Counter(q["first"] for q, y in zip(log, m) if y).most_common(7)], f"| best of all mixtures: answered by running {np.mean([q['easy'] for q, y in zip(log, m) if y]):.2f}, its score over that of +1 {np.median([q['beats'] for q, y in zip(log, m) if y]):.1f}, its pay part {np.median([q['top'][0] for q, y in zip(log, m) if y]):.2f}, its part of +1 {np.median([q['top'][2] for q, y in zip(log, m) if y]):.2f}")
    for q in log[:: max(1, len(log) // 9)]: print(f"    {q['step'] // 1000}k own {q['own']:.1f} rank {q['rank']} gain {q['gain']:.3f} (median other {q['others']:.3f}) loss {q['loss']:.0f} forecast movement {q['x']:.0f} first {name(q['first'])}")
