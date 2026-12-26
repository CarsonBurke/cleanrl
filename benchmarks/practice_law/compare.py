"""Score every law, with every setting of its constants, on every recorded course. See RESULTS.md for the criteria.

mlq submit --name practice_law_compare --max-parallel-runs 12 --cpus 4 --cwd "$PWD" -- .venv/bin/python benchmarks/practice_law/compare.py [laws]
"""
import sys
import time
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import laws  # noqa: E402

FOLDER = Path("/var/tmp/practice_law")
STARTS, FACTORS, SIZE = (0.01, 0.03, 0.10, 0.30), (2, 4, 10), 1000
_dumb = dict(sd=(0.7, 1.0, 1.5, 2.5, 4.0), unit=(1.0, 5.0, 20.0, 50.0, 100.0), wobble=(0.1, 0.2, 0.3, 0.5))
_curves = dict(wobble=(0.35, 0.6, 1.0), top=(3.0, 4.0, 5.0, 6.0), top_sd=(0.5, 1.0, 2.0), late=(0.0, 1.0, 2.0))
LAWS = {
    "stay": _dumb,
    "slope": _dumb,
    "log_slope": _dumb,
    "walk": dict(unit=(3.0, 10.0, 30.0, 100.0), drift=(0.2, 0.4, 0.6, 0.8), sd=(0.3, 0.5, 0.7, 0.9), wobble=(0.1, 0.2, 0.35)),
    "walk_free": dict(drift=(0.2, 0.4, 0.6, 0.8), sd=(0.3, 0.45, 0.6, 0.8), wobble=(0.05, 0.1, 0.2), unit=(None,)),
    "trend": dict(decay=(1.0, 4.0), sd=(0.3, 0.45, 0.6), slope_sd=(0.2, 0.5, 1.0), slope_mean=(0.4, 0.6), unit=(10.0, 30.0)),
    "ceiling_walk": dict(pull=(0.1, 0.2, 0.35), top=(5.0, 6.0, 7.0), top_sd=(0.5, 1.0, 2.0), sd=(0.4, 0.7), unit=(10.0, 30.0)),
    "jumps": dict(unit=(3.0, 10.0, 30.0, 100.0), rate=(1.0, 1.5, 2.5, 4.0), jump=(0.1, 0.2, 0.3, 0.45), wobble=(0.1, 0.2, 0.3)),
    "jumps_room": dict(room=(0.5, 1.0, 2.0, 4.0), unit=(10.0, 30.0), rate=(1.5, 2.5, 4.0), jump=(0.2, 0.3, 0.45), wobble=(0.2,)),
    "jumps_down": dict(down=(0.1, 0.2, 0.3), unit=(3.0, 10.0, 30.0), rate=(2.5, 4.0, 6.0), jump=(0.1, 0.2, 0.3), wobble=(0.1, 0.2)),
    "jumps_alike": dict(rate=(2.5, 4.0, 6.0, 9.0), jump=(0.1, 0.2, 0.3, 0.45), down=(0.1, 0.2, 0.3), unit=(10.0,), wobble=(0.1,), clock=("episode",)),
    "jumps_staged": dict(start=(0.1, 0.2, 0.4, 0.8, 1.6, 3.2), rate=(2.5, 4.0, 6.0, 9.0), jump=(0.1, 0.2, 0.3), down=(0.1, 0.2, 0.3), unit=(10.0,), wobble=(0.1,),
                         clock=("episode",)),
    "jumps_rest": dict(start=(0.15,), rate=(2.5, 4.0, 6.0, 9.0), jump=(0.1, 0.2, 0.3, 0.45), down=(0.1, 0.2, 0.3), unit=(10.0,), wobble=(0.1,), clock=("episode",)),
    "jumps_down_room": dict(room=(1.0, 2.0, 4.0), down=(0.1, 0.2), unit=(10.0, 30.0), rate=(2.5, 4.0, 6.0), jump=(0.2, 0.3), wobble=(0.2,)),
    "jumps_own": dict(alike=(0.5, 1.0, 3.0), unit=(10.0, 30.0), rate=(1.5, 2.5, 4.0), jump=(0.2, 0.3), wobble=(0.2,)),
    "jumps_free": dict(rate=(1.0, 2.0, 4.0), jump=(0.1, 0.2, 0.35), wobble=(0.1, 0.2), unit=(None,)),
    "hill": _curves,
    "self_feeding": _curves,
    "present_belief": dict(wobble=(0.1, 0.2, 0.35, 0.6)),
}


def bin_past(n, gain, unit_sd, upto, length=1.0):
    """At most 40 rows, practice in unpractised episodes."""
    m = n <= upto
    n, gain = n[m], gain[m]
    edges = np.unique(np.searchsorted(n, np.geomspace(n[0], upto * (1 + 1e-9), 41)))
    edges[-1] = len(n)
    rows = [(n[a:b].mean() / length, gain[a:b].mean(), max(gain[a:b].std(), unit_sd) / np.sqrt(b - a)) for a, b in zip(edges, edges[1:]) if b > a]
    return laws.Past(*np.array(rows).T)


def cases():
    """One dict per run and start: the past, and the later pay it is judged on. Pay is in the run's own unpractised spreads above its unpractised mean."""
    runs, store = np.load(FOLDER / "curves.npz"), []
    final = {}
    for key in runs.files:
        n, y = runs[key]
        final.setdefault(key.split("|")[0], []).append(y[n > 0.9 * n[-1]].mean())
    for i, key in enumerate(runs.files):
        n, y = runs[key]
        task, family, _ = key.split("|")
        floor, unit = y[:50].mean(), y[:50].std()
        gain = (y - floor) / unit
        first = n <= n[199]
        length = n[199] / first.sum()  # steps of an unpractised episode
        for start in STARTS:
            now = start * n[-1]
            if (n <= now).sum() < 100:
                continue
            seen = [(f, gain[(n > 0.95 * f * now) & (n < 1.05 * f * now)]) for f in FACTORS if f * start <= 0.95]
            times = np.geomspace(now, n[-1], 13)[1:]
            rest = np.array([gain[(n > a) & (n <= b)].mean() for a, b in zip(np.r_[now, times], times)])
            share = np.diff(np.r_[now, times]) / (n[-1] - now)
            store.append(dict(run=i, task=task, family=family, start=start, past=bin_past(n, gain, 1.0, now, length), factors=[f for f, _ in seen],
                              pay=np.array([g.mean() for _, g in seen]), se=np.array([g.std() / np.sqrt(len(g)) for _, g in seen]),
                              lnr=np.log(times * 0.5 + 0.5 * np.r_[now, times][:-1]) - np.log(now), share=share, rest=(rest * share).sum(), scale=unit / np.median(final[task])))
    return store


def crps(draws, truth):
    x = np.sort(draws)
    k = len(x)
    return np.abs(x - truth).mean() - (x * (2 * np.arange(1, k + 1) - k - 1)).sum() / k**2


def score(case, law, constants, size=SIZE):
    """Rows (log score, CRPS as a share of the task's final pay, place of the truth among the draws, truth less mean forecast in the same
    share, ln of truth over median forecast) for each factor, last the mean of the rest."""
    rng = np.random.default_rng(1)
    ahead = np.r_[np.log(case["factors"]), case["lnr"]]
    order = np.argsort(ahead)
    path, wobble = law(case["past"], ahead[order], size, rng, **constants)
    path = np.clip(path[:, np.argsort(order)], -1e6, 1e6)
    k, z = len(case["factors"]), rng.standard_normal((size, 1))
    gain = np.c_[path[:, :k], path[:, k:] @ case["share"]]
    truth, se = np.r_[case["pay"], case["rest"]], np.r_[case["se"], 0]
    sd = laws.spread(gain, se, wobble)
    broad = 3 * max(np.abs(case["past"].gain).max(), 10)
    dens = (np.exp(-0.5 * ((truth - gain) / sd) ** 2) / sd).mean(0)
    # Every law is mixed with 2% of one broad guess, so that a single miss costs a bounded amount.
    dens = 0.98 * dens + 0.02 * np.exp(-0.5 * np.minimum(np.abs(truth) / broad, 6) ** 2) / broad
    draws = gain + sd * z
    return np.stack([np.log(dens * 0.3989), [crps(d, t) * case["scale"] for d, t in zip(draws.T, truth)], (draws < truth).mean(0), (truth - gain.mean(0)) * case["scale"],
                     np.log(np.maximum(truth, 0) + 10) - np.log(np.maximum(np.median(gain, 0), 0) + 10)], 1)


def work(job):
    i, name = job
    fn = getattr(laws, name.split("_")[0] if name.startswith(("walk", "jumps")) else name)
    out = np.full((len(settings(name)), 4, 5), np.nan)
    for j, constants in enumerate(settings(name)):
        s = score(CASES[i], fn, constants)
        out[j, : len(s) - 1], out[j, 3] = s[:-1], s[-1]
    return i, name, out


def settings(name):
    return [dict(zip(LAWS[name], v)) for v in product(*LAWS[name].values())]


CASES = cases()

if __name__ == "__main__":
    names = sys.argv[1:] or list(LAWS)
    began = time.time()
    with Pool(4) as pool:
        for name in names:
            table = np.stack([o for _, _, o in sorted(pool.imap_unordered(work, [(i, name) for i in range(len(CASES))]), key=lambda r: r[0])])
            np.save(FOLDER / f"score_{name}.npy", table)
            print(f"{name:15s} cases {table.shape[0]} settings {table.shape[1]} {time.time() - began:.0f} s", flush=True)
