"""Is there one measurable thing in every set of data from which forward pitch was learnt, and in none from which it wasn't? See the fifth test in RESULTS.md.

usage (repo root): python benchmarks/practice_updates/event.py
"""

import sys

import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/practice_critic", "benchmarks/practice_updates"]
from learn import FORK, OUT, RANDOM, WANT, recorded, without  # noqa: E402
from measure import SELF, Selves  # noqa: E402
from turns import kept_by  # noqa: E402

MOVED = ("100k", "half", "quarter", "none", "75kturns", "noturns", "noother")
STILL = ("75k", "50k", "75kother")
SECOND = "/var/tmp/infogain/own_p2/fork.pt"  # another copy of v8, seed 2, lived by the fork-test agent; its forward pitch not looked at
GAMMA, BINS = 0.99, 16


def ahead(x, n):
    """Sum of the next n values from every step, episodes apart; shorter at the end."""
    total = np.concatenate([np.zeros((len(x), 1)), np.cumsum(x, 1)], 1)
    return total[:, np.minimum(np.arange(1000) + n, 1000)] - total[:, :1000]


def to_come(x):
    out, run = np.zeros_like(x), np.zeros(len(x))
    for t in range(999, -1, -1):
        out[:, t] = run = x[:, t] + GAMMA * run
    return out


def signs(rows, way=1):
    """name -> (value of every step, how a set is scored from them), for forward pitch or, ``way`` -1, backward pitch"""
    step = way * rows[:, 57].astype(float).reshape(-1, 1000)
    turned = np.cumsum(step, 1) / (2 * np.pi)
    before = turned - step / (2 * np.pi)
    phase = before % 1
    back = np.abs(phase - 0.5) < 0.1
    swing = turned - np.minimum.accumulate(np.minimum(before, turned), 1)
    selves = Selves(OUT + "75k_1_0.pt")  # knows only what was lived before 75k
    scale, selves.sense = selves.scale[WANT], lambda x: x  # the rows hold the sensed states
    claim, then = (way * selves.psi(rows[:, a : a + 25], SELF[1 if way > 0 else 2])[:, :, 1 + WANT].mean(1).reshape(step.shape).astype(float) for a in (0, 31))
    came = to_come(step * scale)
    feet = np.zeros_like(step)  # from the back to the feet within 100 steps, by sign of the way round
    for e, t in np.argwhere(back):
        off = turned[e, t : t + 100] - np.floor(before[e, t]) - 0.5
        feet[e, t] = 1.0 if off.max() > 0.4 else -1.0 if off.min() < -0.4 else 0.0
    top = lambda v, m: v[m].max()  # noqa: E731
    count = lambda v, m: float(v[m].sum())  # noqa: E731
    which = (phase * BINS).astype(int) % BINS
    weakest = lambda f: lambda v, m: min(f(v[m & (which == b)]) if (m & (which == b)).any() else 0.0 for b in range(BINS))  # noqa: E731
    out = {
        "furthest forward turn in an episode": (turned, top),
        "largest forward swing in an episode": (swing, top),
        **{f"largest forward change in {n} steps": (ahead(step, n), top) for n in (10, 30, 100, 300)},
        "fastest forward step": (step, top),
        "largest discounted forward change to come": (came, top),
        "furthest forwards in 50 steps from the back": (np.where(back, ahead(step, 50), -9), top),
        "times from the back to the feet, forwards": (feet > 0, count),
        "times from the back to the feet, either way": (feet != 0, count),
        "chain: forward steps in the rarest phase": (step > 0, weakest(np.sum)),
        "chain: fastest forward step in the weakest phase": (step, weakest(np.max)),
        "chain: best 10 steps forwards in the weakest phase": (ahead(step, 10), weakest(np.max)),
        "critic: largest error of its claim, one step": (step * scale + GAMMA * then - claim, top),
        "critic: largest rise of its claim, one step": (then - claim, top),
        "critic: most that came above its claim": (came - claim, top),
        "critic: 99.9% of what came above its claim": (came - claim, lambda v, m: np.quantile(v[m], 0.999)),
    }
    return out


def sets(rows):
    wants, stretch, _ = recorded()
    lived = np.arange(len(rows))
    masks = {"100k": lived >= 0, "75k": lived < 75000, "50k": lived < 50000, **{a: ~without(wants, stretch, k, 1) for a, k in (("half", 0.5), ("quarter", 0.25), ("none", 0.0))}}
    masks |= {a: kept_by(rows, a) for a in ("75kturns", "75kother", "noturns", "noother")}
    return {a: m.reshape(-1, 1000) for a, m in masks.items()}


def apart(score):
    """Gap between the least of those that moved and the most of those that did not; positive: it tells them apart."""
    return min(score[a] for a in MOVED) - max(score[a] for a in STILL)


def chance(rows, masks, draws=3000):
    """Share of arbitrary readings (the top of a random mixture of what is recorded, over 1, 10 or 30 steps) that tell the sets apart as well."""
    rng, x = np.random.default_rng(0), torch.from_numpy(np.delete(rows[:, :74], np.s_[31:56], 1)).double().cuda()
    x = (x - x.mean(0)) / x.std(0).clamp(min=1e-9)
    kept, hits = {a: torch.from_numpy(m.ravel()).cuda() for a, m in masks.items()}, {}
    for n in (1, 10, 30):
        total = torch.cat([torch.zeros(len(x) // 1000, 1, x.shape[1], device="cuda"), x.reshape(-1, 1000, x.shape[1]).cumsum(1)], 1)
        w = (total[:, np.minimum(np.arange(1000) + n, 1000)] - total[:, :1000]).reshape(-1, x.shape[1])
        for kind in ("one column", "mixture"):
            mix = torch.cat([torch.eye(x.shape[1]), -torch.eye(x.shape[1])]).double().cuda() if kind == "one column" else torch.from_numpy(rng.standard_normal((draws, x.shape[1]))).cuda()
            top = {a: torch.cat([(w[m] @ part.T).amax(0) for part in mix.split(500)]) for a, m in kept.items()}
            gap = torch.stack([top[a] for a in MOVED]).amin(0) - torch.stack([top[a] for a in STILL]).amax(0)
            hits[f"{kind}, {n} steps"] = (round((gap > 0).double().mean().item(), 3), len(mix))
    return hits


def main():
    rows = torch.load(FORK, map_location="cpu", weights_only=False)["storage"].numpy()
    masks, found = sets(rows), signs(rows)
    print(len(found), "candidates;", *(f"{a} {m.sum()}" for a, m in masks.items()))
    print(f"{'':52}", *(f"{a:>9}" for a in MOVED + STILL), "  tells apart")
    for name, (value, by) in found.items():
        score = {a: float(by(value, m)) for a, m in masks.items()}
        print(f"{name:52}", *(f"{score[a]:9.2f}" for a in MOVED + STILL), "  YES" if apart(score) > 0 else "  no")
    print("\nwhat tells them apart, read for backward pitch in this life, then for both in the second relived life; + if beyond the middle of the gap above")
    second = torch.load(SECOND, map_location="cpu", weights_only=False)["storage"].numpy()
    whole, others = np.arange(100000), []
    for data, way, label in ((rows, -1, "back"), (second, 1, "2nd"), (second, -1, "2nd back")):
        others += [(f"{label} {k}k", signs(data, way), (whole < 1000 * k).reshape(-1, 1000)) for k in (50, 75, 100)]
    print(f"{'':52}{'middle':>9}", *(f"{label:>14}" for label, *_ in others))
    for name, (value, by) in found.items():
        score = {a: float(by(value, m)) for a, m in masks.items()}
        if apart(score) > 0:
            middle = max(score[a] for a in STILL) + apart(score) / 2
            read = [float(f[name][1](f[name][0], m)) for _, f, m in others]
            print(f"{name:52}{middle:9.2f}", *(f"{x:12.2f} {'+' if x > middle else '.'}" for x in read))
    print("\nshare of arbitrary readings that tell them apart, and how many were drawn:", chance(rows, masks))
    print("episodes after the random phase that alone hold the top of each candidate that tells apart, best five:")
    for name, (value, by) in found.items():
        if apart({a: float(by(value, m)) for a, m in masks.items()}) > 0:
            each = np.array([by(value[[e]], np.ones((1, 1000), bool)) if "chain" not in name else np.nan for e in range(RANDOM, 100)])
            if not np.isnan(each).any():
                order = np.argsort(-each)[:5]
                print(f"  {name:52}", {int(e) + RANDOM: round(float(each[e]), 2) for e in order})


if __name__ == "__main__":
    main()
