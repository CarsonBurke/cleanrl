"""The hazard of leaving rest, by the likelihood of whole courses under the two-stage law; and how far selection could have raised it.

mlq submit --name practice_law_start --max-parallel-runs 12 --cpus 4 --cwd "$PWD" -- .venv/bin/python benchmarks/practice_law/start.py
"""
from itertools import product
from multiprocessing import Pool

import laws
import numpy as np
from compare import FOLDER, bin_past
from judge import FAMILIES

START = np.round(np.geomspace(0.02, 5, 23), 3)
OTHERS = [(4.0, 0.2, 0.1)] + [v for v in product((2.5, 4.0, 6.0, 9.0), (0.1, 0.2, 0.3), (0.1, 0.2, 0.3)) if v != (4.0, 0.2, 0.1)]


def courses():
    runs = np.load(FOLDER / "curves.npz")
    for key in runs.files:
        n, y = runs[key]
        task, family, _ = key.split("|")
        gain = (y - y[:50].mean()) / y[:50].std()
        yield task, family, bin_past(n, gain, 1.0, n[-1], n[199] / (n <= n[199]).sum())


COURSES = list(courses())


def evidence(job):
    """Log likelihood of each course at every START, and the chance of having started, with rows' noise counted, by gain passing 1 spread."""
    rate, jump, down = job
    K = laws.jump_kernel(jump, down)
    return np.array([[laws._filter(past, 10.0, rate, K, 0.1, h, "episode")[1] for h in START] for _, _, past in COURSES])


def waits(h):
    """Ln practice before leaving rest: posterior mean per course at hazard h, by filtering each course up to each row and asking when it had still been resting."""
    K, out = laws.jump_kernel(0.2, 0.1), []
    for _, _, past in COURSES:
        rest = [laws._filter(laws.Past(*(v[: i + 1] for v in past)), 10.0, 4.0, K, 0.1, h, "episode")[0][-1] for i in range(len(past.n))]
        t = np.maximum(1 + np.log(past.n), 0)
        out.append((np.r_[1.0, rest] * np.diff(np.r_[0, t], append=t[-1])[: len(t) + 1]).sum())
    return np.array(out)


def summary(name, ll, rng):
    """Peak, 90% likelihood interval treating courses as independent, and 90% bootstrap over families."""
    total = ll.sum(0)
    fine = np.geomspace(START[0], START[-1], 400)
    at = lambda v: np.interp(np.log(fine), np.log(START), v)  # noqa: E731
    curve = at(total)
    ok = fine[curve > curve.max() - 1.35]
    family = np.array([f for _, f, _ in COURSES])
    each = np.array([ll[family == f].sum(0) for f in FAMILIES if (family == f).any()])
    boots = [fine[np.argmax(at(each[rng.integers(len(each), size=len(each))].sum(0)))] for _ in range(2000)]
    print(f"{name:52s} h {fine[np.argmax(curve)]:.2f}, likelihood 90% [{ok[0]:.2f} {ok[-1]:.2f}], families 90% [{np.quantile(boots, 0.05):.2f} {np.quantile(boots, 0.95):.2f}]")
    return fine[np.argmax(curve)]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    with Pool(4) as pool:
        tables = pool.map(evidence, OTHERS, 1)
    first, task = tables[0], np.array([t for t, _, _ in COURSES])
    length = np.array([1 + np.log(p.n[-1]) for _, _, p in COURSES])
    print(len(COURSES), "courses; ln practice in unpractised episodes at the first row", np.quantile([1 + np.log(p.n[0]) for _, _, p in COURSES], [0, 0.5, 1]).round(1), "and the last", np.quantile(length, [0, 0.5, 1]).round(1))
    h = summary("rate 4, jump .2, down .1", first, rng)
    for t in sorted(set(task)):
        print("  ", t, START[np.argmax(first[task == t].sum(0))])
    best = max(range(len(OTHERS)), key=lambda i: tables[i].sum(0).max())
    summary(f"likeliest others {OTHERS[best]} (+{tables[best].sum(0).max() - first.sum(0).max():.0f} nats)", tables[best], rng)
    seen = np.log(-np.expm1(-START * length[:, None]))
    summary("only courses that start within the run are kept", first - seen, rng)
    family = np.array([f for _, f, _ in COURSES])
    print("   h without one family:", [START[np.argmax(first[family != f].sum(0))] for f in FAMILIES if (family == f).any()])
    K = laws.jump_kernel(0.2, 0.1)
    row = np.array([[laws._filter(past, 10.0, 4.0, K, 0.1, v, "row")[1] for v in START] for _, _, past in COURSES])
    summary("clock from one unit before the first row", row, rng)
    w = waits(h)
    print("ln practice at rest per course, quantiles 0 .25 .5 .75 1:", np.quantile(w, [0, 0.25, 0.5, 0.75, 1]).round(1), "episodes at the median", np.exp(np.median(w) - 1).round(0))
    for lost in (0.1, 0.25, 0.5, 0.75):
        print(f"if {lost:.0%} of all courses never started and were lost: h {len(w) / (w.sum() + lost / (1 - lost) * length.sum()):.2f}")
