"""Does a life's own past say how much its later updates will add? (items 88-90; the simplest summary there is)

G at episode e, read crudely: mean return of the episodes still to come (to 100) less the present level (mean of the last 5).
Summary phi = (1, last return, mean of the last 5, mean of the last 15), in units of the life's own spread so far.
  none : G = 0 (updates add nothing more)
  own  : ridge fit, on this life's own episodes before e only, of the next phi on phi, run forward by its means (items 88, 90);
         the ridge is picked by the evidence of those rows
  line : straight line through the life's last 20 returns, run on
  others : ridge of G on phi and level at the same e, fitted on lives of OTHER settings; what lives have in common
Lives: 42 of 100 episodes, 12 settings of 2 or 4 copies. Error: root mean square over lives, in return; pairs by setting.
Returns are only a noisy shadow of the memory; failure here speaks against this summary, not against every summary.

Guess (lead, before the run): own no better than none at 30 and 50; line worse than none; others better than none by a fifth.
Read: own beats none by over 2 standard errors (settings as units) at both ages -> returns alone carry some G.
Usage: .venv/bin/python benchmarks/session_theory_v1/neon/regret/own_past_foretells_gain.py
"""
import collections
import glob
import os
import re

import numpy as np
import torch

G = collections.defaultdict(list)
for f in sorted(glob.glob("/var/tmp/oab/lead/*/life_rows.pt")):
    m = re.search(r"(.*(?:_n|nudge))(\d)(_s1.*)?$", os.path.basename(os.path.dirname(f)))
    if m:
        e = np.array(torch.load(f, map_location="cpu", weights_only=False, mmap=True)["ep_returns"], float)
        if len(e) >= 100:
            G[m.group(1)].append(e[:100])
sets = [k for k, v in G.items() if len(v) > 1]
R = np.concatenate([np.stack(G[k]) for k in sets])
own_set = np.concatenate([[i] * len(G[k]) for i, k in enumerate(sets)])


def phi(r, t):  # what is known after episodes 0..t-1
    return np.array([1.0, r[t - 1], r[max(0, t - 5):t].mean(), r[max(0, t - 15):t].mean()])


def evidence_ridge(X, Y):
    n, d = X.shape
    best = None
    for lam in 10.0 ** np.arange(-4, 5):
        V = X.T @ X + lam * np.eye(d)
        W = np.linalg.solve(V, X.T @ Y)
        s2 = np.maximum((Y * Y - Y * (X @ W)).sum(0) / n, 1e-12)
        ev = (-n / 2 * np.log(s2)).sum() + Y.shape[1] / 2 * (d * np.log(lam) - np.linalg.slogdet(V)[1])
        if best is None or ev > best[0]:
            best = ev, W, lam
    return best[1]


def own(r, e):
    c, s = r[:e].mean(), r[:e].std() + 1e-9
    z = (r - c) / s
    P = np.stack([phi(z, t) for t in range(1, e + 1)])
    W = evidence_ridge(P[:-1], P[1:, 1:] - P[:-1, 1:])
    x, tot = P[-1].copy(), 0.0
    for _ in range(100 - e):
        x[1:] = x[1:] + x @ W
        x = np.clip(x, -1e6, 1e6)
        tot += x[1]
    return (tot / (100 - e) - P[-1][2]) * s


def line(r, e):
    t = np.arange(e - 20, e)
    b, a = np.polyfit(t, r[e - 20:e], 1)
    return a + b * np.arange(e, 100).mean() - r[e - 5:e].mean()


print(f"{len(R)} lives, {len(sets)} settings")
for e in (30, 50, 70):
    lev = R[:, e - 5:e].mean(1)
    true = R[:, e:].mean(1) - lev
    X = np.stack([np.r_[phi(r, e), r[:e].std()] for r in R]) / np.array([1, 1e3, 1e3, 1e3, 1e3])
    oth = np.zeros(len(R))
    for k in range(len(sets)):
        te = own_set == k
        mu = np.r_[0, X[~te][:, 1:].mean(0)]
        A = X[~te] - mu
        W = np.linalg.solve(A.T @ A + np.diag([1e-9, 1, 1, 1, 1]), A.T @ true[~te])
        oth[te] = (X[te] - mu) @ W
    say = dict(none=np.zeros(len(R)), own=np.array([own(r, e) for r in R]), line=np.array([line(r, e) for r in R]), others=oth)
    print(f"episode {e}: true G mean {true.mean():+.0f}, spread {true.std():.0f}, spread within a setting {np.sqrt(np.mean([true[own_set == k].var(ddof=1) for k in range(len(sets))])):.0f}")
    base = np.abs(true)
    for n, g in say.items():
        er = true - g
        d = np.array([(np.abs(er) - base)[own_set == k].mean() for k in range(len(sets))])
        c = np.corrcoef(g, true)[0, 1] if g.std() > 0 else np.nan
        print(f"   {n:7s} rms error {np.sqrt((er**2).mean()):7.0f} | median |error| {np.median(np.abs(er)):6.0f} | mean |error| less none, by setting {d.mean():+6.0f} +- {d.std(ddof=1)/len(sets)**.5:4.0f} | correlation with true {c:+.2f}")
