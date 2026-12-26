"""Offline: does a life know early which movements come when they are asked for? The drawn lives on file (v4, v5, v6); nothing is trained here.
Law of a stretch of n acts lived under the want (w0, m), change parts m, whose body moved at the rate v in the stretch before (0 after a reset):
  net change S = n (a + b w0 + B m + d v) + noise, its variance in proportion to n;  a: what happens whatever is asked, d: how much of the rate before is carried on.
Of a want m only the answer along it counts, r = m.(a + B m), the rate it brings when asked for from rest. Belief: the scalar regression of m.S, exact for its Gaussian;
  prior spread of a, b and B m: that of the life's own whole episodes, m.(sum S S'/ sum T).m / 1000, so a want never asked for could bring what this life has moved;  d: no prior;
  noise from the residuals. Sizes of wants by C, an act's second moment: no units, no basis, no number but the 1000 acts of an episode.
Practice goes over wants m ~ N(0, G) (v5's) in proportion to the believed size of the answer, E[(r+)^2] / m.C.m: 0 if it is known not to come, the prior's if it was never asked.
``forward``: the part of it on wants with forward pitch, of those with |pitch part| > .38, by own acts (practice acts with |pitch part| > .38, half of them: about those of either side).
usage: python benchmarks/whole_life_v1/answers_read.py [half-life in acts of what the law remembers; none: all]"""
import glob
import json
import re
import sys

import numpy as np
from scipy.special import ndtr

HALF = float(sys.argv[1]) if len(sys.argv) > 1 else np.inf
EPISODE, OWN = 1000, (500, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000)


def positive_square(mean, sd):
    z = mean / np.maximum(sd, 1e-300)
    return (mean**2 + sd**2) * ndtr(z) + mean * sd * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)


def answers(m, x, v, S, n, long, C, carry=True):
    """(mean, sd) of the answer of every want in m (k, 17); x (N, 19): 1, w0 and the whitened change parts; v (N, 17) rates before."""
    root = np.linalg.cholesky(C)
    y, before = S @ m.T, v @ m.T  # (N, k)
    p = x.shape[1]
    H, xy, xv = (x * n[:, None]).T @ x, x.T @ y, (x * n[:, None]).T @ before  # y is a sum over n acts, so its weight is 1 / n and x's n cancels
    vv, vy, yy = (n[:, None] * before**2).sum(0), (before * y).sum(0), (y**2 / n[:, None]).sum(0)
    ask = np.c_[np.ones(len(m)), np.zeros(len(m)), m @ root]
    prior = np.einsum("ki,ij,kj->k", m, long, m) / EPISODE
    noise, out = yy / len(n), None
    if carry:  # d has no prior: take out of x and y what goes with it
        vv = np.maximum(vv, 1e-300)
        gone = vy / vv
    for _ in range(6):
        M = H[None] + (noise / prior)[:, None, None] * np.eye(p)
        b = xy.T.copy()
        if carry:
            M = M - np.einsum("ik,jk->kij", xv, xv / vv)
            b = b - (xv * gone).T
        P = np.linalg.inv(M)
        theta = np.einsum("kij,kj->ki", P, b)
        d = (vy - np.einsum("ik,ki->k", xv, theta)) / vv if carry else 0.0
        fit = x @ theta.T + (before * d if carry else 0)
        noise = ((y - n[:, None] * fit) ** 2 / n[:, None]).sum(0) / len(n)
        out = (ask * theta).sum(1), np.sqrt(noise * np.einsum("ki,kij,kj->k", ask, P, ask)), d
    return out


PARTS = (("life act, thousands", lambda s: s[:, 1] / 1e3, 0), ("turns / 1000 acts, asked forward", lambda s: s[:, 4], 1), ("  doubt", lambda s: s[:, 6], 1), ("asked backward", lambda s: s[:, 5], 1), ("  doubt", lambda s: s[:, 7], 1),
         ("backward weight: share of height", lambda s: s[:, 8], 2), ("  of pitch", lambda s: s[:, 9], 2), ("  of speed", lambda s: s[:, 10], 2), ("  mean part of height", lambda s: s[:, 11], 2))
runs = [f for v in (4, 5, 6) for f in sorted(glob.glob(f"runs/HalfCheetah-v4__td7_practice_stack_v{v}_*__1__*")) if any(k in f for k in ("apart", "beside", "drawn"))]
rng = np.random.default_rng(0)
print("forward part by own acts of either side: " + " ".join(f"{o / 1000:6.1f}k" for o in OWN) + " | nine tenths for good from own acts (life act); lowest after 2k; carried on d")
for run in runs:
    name = re.search(r"stack_(v\d_.+)__1__", run)[1]
    record = np.load(f"{run}/steps.npy", mmap_mode="r")
    change, place = np.asarray(record["change"], float), np.asarray(record["place"])
    ok = np.isfinite(change).all(1) & ~np.asarray(record["broke"])
    change[~ok] = 0
    total = np.concatenate([np.zeros((1, 17)), np.cumsum(change, 0)])
    outer = [json.loads(line) for line in open(f"{run}/episodes.jsonl")]
    ends = np.array([r["step"] for r in outer])
    whole = [(r["step"], r["steps"], total[r["step"]] - total[r["step"] - r["steps"]]) for r in outer if not r["broke"]]
    X, V, S, N, at, side, own = [], [], [], [], [], [], 0.0
    before = np.zeros(17)
    for r in (json.loads(line) for line in open(f"{run}/stretches.jsonl")):
        a, b, w = r["step"] - r["steps"], r["step"], np.array(r["want"])
        size = None
        for c, d in zip([a, *ends[(ends > a) & (ends < b)]], [*ends[(ends > a) & (ends < b)], b]):  # a stretch over a reset is two
            if place[c] == 0:
                before = np.zeros(17)
            X.append(w), V.append(before), S.append(total[d] - total[c]), N.append(d - c), at.append(d)
            before = S[-1] / N[-1]
            side.append((d - c) * (r["ray"] != -1 and abs(w[2]) > 0.38) / 2)
    X, V, S, N, at, own = np.array(X), np.array(V), np.array(S), np.array(N, float), np.array(at), np.cumsum(side)
    seen = []
    for o in np.unique(np.round(np.geomspace(300, own[-1], 60))):
        i = min(np.searchsorted(own, o) + 1, len(own))
        t = at[i - 1]
        past = change[: int(t)]
        C = past.T @ past / t
        size = np.sqrt(np.diag(C))
        done = [q for q in whole if q[0] <= t]
        long = sum(np.outer(q[2], q[2]) for q in done) / sum(q[1] for q in done)
        # wants as v5 drew them; a want on file is in the critic's units: of a change over its rms
        inverse = np.linalg.inv(C)
        value, vector = np.linalg.eigh(inverse @ long @ inverse)
        m = rng.standard_normal((400, 17)) @ (vector * np.sqrt(value.clip(0))).T
        m /= np.linalg.norm(m * size, axis=1, keepdims=True)
        root = np.linalg.cholesky(C)
        x = np.c_[np.ones(i), X[:i, 0], X[:i, 1:] / size @ root]
        keep = 0.5 ** ((t - at[:i]) / HALF / 2)[:, None]
        n = N[:i] * keep[:, 0] ** 2  # an old stretch counts as a shorter one
        mean, sd, d = answers(m, x, V[:i], S[:i] * keep**2, n, long, C)
        weight = positive_square(mean, sd) / np.einsum("ki,ij,kj->k", m, C, m)
        pitch = m[:, 1] * size[1]
        turned = np.abs(pitch) > 0.38
        pure = np.zeros((2, 17))
        pure[:, 1] = 1.0, -1.0
        turn, doubt, _ = answers(pure, x, V[:i], S[:i] * keep**2, n, long, C)
        back = weight * (turned & (pitch < 0))
        lead = np.average(np.c_[(m * size)[:, [0, 1, 8]] ** 2, m[:, 0] * size[0]], axis=0, weights=back + 1e-300)
        seen.append((o, t, weight[turned & (pitch > 0)].sum() / weight[turned].sum(), np.median(d), *(turn / 2 / np.pi * 1000), *(doubt / 2 / np.pi * 1000), *lead))
    seen = np.array(seen)
    low = np.flatnonzero(seen[:, 2] < 0.9)
    first = low[-1] + 1 if len(low) else 0
    settled = f"{seen[first, 0] / 1000:5.1f}k ({seen[first, 1] / 1000:.0f}k)" if first < len(seen) else "never"
    print(f"{name:22}" + " " * 19 + " ".join(f"{np.interp(o, seen[:, 0], seen[:, 2]):7.2f}" if o <= seen[-1, 0] else "      -" for o in OWN)
          + "\n".join([""] + [f"    {label:36}" + " ".join(f"{np.interp(o, seen[:, 0], f(seen)):7.{q}f}" if o <= seen[-1, 0] else "      -" for o in OWN) for label, f, q in PARTS])
          + f" | {settled}; {seen[seen[:, 0] >= 2000, 2].min():.2f}; {np.interp(16000, seen[:, 0], seen[:, 3]):.2f}", flush=True)
