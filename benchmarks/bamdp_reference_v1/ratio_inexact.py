"""How much the target rule loses when its plan for a target is not the one with the least price. Search over the two-step worlds of ratio_episodes.py, ratio to the Bayes optimum.

mean       plan for j by (average loss) / (average chance of a visit) instead of the average of the quotients
near C     any plan whose price is within a factor C of the least, the worst of them for the loss from here on, picked anew after every episode. C = 1 is the exact rule

usage: ratio_inexact.py search OUT.json SEED SECONDS EPISODES BATCH mean|near [C]
       ratio_inexact.py check FILE.json      runs the saved worst worlds again
"""
import inspect, json, sys, time
import numpy as np
import ratio_episodes as E


def variant(rule, c=1.0):
    """ratio_episodes.solve with one line replaced."""
    line, new = {
        "mean": ('D = np.einsum("bm,bmpj->bpj", z, X)',
                 'er = np.einsum("bm,bmpj->bpj", z, R); D = np.where(er > 0, l[..., None] / np.maximum(er, 1e-300), np.where(l[..., None] > 0, 1e30, 0))'),
        "near": ("sj = D.argmin(1)  # B 6", "sj = np.where(D <= C * D.min(1, keepdims=True) * (1 + 1e-12), tot[:, :, 1][:, :, None], -1).argmax(1)"),
    }[rule]
    source = inspect.getsource(E.solve)
    assert source.count(line) == 1
    space = dict(E.__dict__, C=c)
    exec(source.replace(line, new), space)
    return space["solve"]


def ratios(solve, w, n):
    v = solve(w, n)
    return np.where(v[:, 0] > 1e-7, v[:, 1] / np.maximum(v[:, 0], 1e-300), 0)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        for r in json.load(open(sys.argv[2])):
            w = [np.array(y)[None] for y in r["w"]]
            print(r["rule"], r["C"], "N", r["N"], "saved", round(r["ratio"], 3), "now", round(float(ratios(variant(r["rule"], r["C"]), w, r["N"])[0]), 3),
                  "exact rule here", round(float(ratios(E.solve, w, r["N"])[0]), 3))
        sys.exit()
    out, seed, secs, n, batch, rule = sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
    c = float(sys.argv[8]) if rule == "near" else 1.0
    solve, rng, end, top, count = variant(rule, c), np.random.default_rng(seed), time.time() + secs, [], 0
    while time.time() < end:
        w = E.sample(rng, batch, 3)
        if top and rng.random() < .8:  # climb from one of the best so far
            best = top[rng.integers(len(top))][1]
            w = E.jiggle(rng, [np.repeat(y[None], batch, 0) for y in best], float(np.exp(rng.uniform(np.log(.02), 0))))
        r = ratios(solve, w, n); count += batch; k = int(r.argmax())
        top = sorted(top + [(float(r[k]), [y[k] for y in w])], key=lambda t: -t[0])[:4]
    json.dump([{"rule": rule, "C": c, "N": n, "worlds": count, "ratio": top[0][0], "w": [y.tolist() for y in top[0][1]]}], open(out, "w"))
