"""Choosing the plan for a target by (average loss) / (average chance of a visit) is not enough when moves are unknown.

World 0 has prior q = 2^-L. There test `a` always says yes and all doors are shut. World k >= 1 has prior (1 - q) 2^-k. There `a` says yes with chance 1/2 and only door k is open.
Plan A tests `a` and stops. Plan S tests `a` and on yes goes to target j. Both lose 1 in world 0 and 0 elsewhere. Plan D_k looks at door k and, if it is open, goes to j. It loses
q 2^(1.12 k - 3) in every world. Target j tells the world, after which nothing is lost: a safe plan, with its own target, loses 0 in world 0. The agent that plays S until it has seen j loses 1 once in world 0 and 0 elsewhere.
(Going to j costs a tiny amount more, which is left out, so that A is the plan for target `a`.)

The target rule draws a target with chance proportional to 1 / expected loss of its plan. We count its draws of `a` in world 0 before j is seen or world 0 is certain to 1e-6. Draws that
show nothing new are skipped. Every target gets the same expected loss, so for many episodes the rule loses `targets` * (draws of `a`) times what S loses: `factor`. `bound` is targets * 2, what
target_ratio proves for `quotient`, a plan visiting at most two targets. There are L + 60 doors, so the number of targets grows with log(1/q). With a fixed number of doors the count stays bounded.
`average`: plan for j by average loss / average chance. `quotient`: by the average over worlds of loss / chance, as in BamdpTarget.

usage: ratio_average.py OUT.json L RUNS SEED   (L up to about 1000, beyond that the weights overflow)
"""
import json, math, random, sys


def tests(rng, L, average, growth=1.12, start=-3.0):
    doors, yes, count = list(range(1, L + 61)), 0, 0
    loss = {d: start - L + d * growth for d in doors}  # log2
    while True:
        rest = math.fsum(2.0 ** (doors[0] - d) for d in doors)
        odds = yes - L - (math.log2(rest) - doors[0])  # log2 of world 0 : others
        p, other = 1 / (1 + 2.0 ** -odds), 1 / (1 + 2.0 ** odds)
        if other < 1e-6: return count
        own = math.log2(p)
        price, plan, cost = own - math.log2(p + other / 2), None, own
        if average:  # D_d never reaches j in world 0, so its average quotient is infinite
            for d in doors:
                v = loss[d] - math.log2(other) + (d - doors[0]) + math.log2(rest)
                if v < price: price, plan, cost = v, d, loss[d]
        draws = [("a", -own), ("j", -cost)] + [(d, -loss[d]) for d in doors]
        top = max(w for _, w in draws)
        pick = rng.choices([t for t, _ in draws], [2.0 ** (w - top) for _, w in draws])[0]
        if pick == "a": count += 1; yes += 1
        elif pick == "j" and plan is None: return count  # S in world 0 reaches j
        else: doors.remove(plan if pick == "j" else pick)


if __name__ == "__main__":
    out, L, runs, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    targets = L + 62
    res = {"L": L, "runs": runs, "targets": targets, "bound": 2 * targets}
    for name, average in ("average", True), ("quotient", False):
        rng = random.Random(seed)
        x = [tests(rng, L, average) for _ in range(runs)]
        m = sum(x) / runs
        res[name] = m; res[name + "_factor"] = targets * m; res[name + "_se"] = (sum((y - m) ** 2 for y in x) / (runs - 1) / runs) ** .5
    json.dump(res, open(out, "w")); print(res)
