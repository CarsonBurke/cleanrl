"""Do short gains foretell longer ones, and can a gain be traced to what the life did just before?   Saved natural lives, lived rows only.

GeneralizingClaims.lean carries a lived gain to longer stretches; it needs gains that are there to carry, and tell something of the way before them.
R_e: pay of episode e. level(e): mean of e-2..e. short(e) = mean R over e+1..e+5 less level; long(e) = the same over e+21..e+40.
The worth of learning is a gain against holding still, which these lives never did: level(e) stands in for it, with regression to the mean in it.
Trace: target(e) = mean R over e+1..e+5 less mean over e-5..e-1, over the spread of the ten, centred per episode over lives. Read by ridge from
  noise   sum over turns of the act noise as replayed, times (1, normed place): 108 numbers. Drawn apart from all else, so a trace here is of a cause;
  way     mean and spread of places and acts in e, less those of the five episodes before: 46 numbers. NOT a cause for sure: a rule already changed
          stays changed, and shows in both.
  own     R_e less the mean of e-5..e-1: 1 number, for comparison.
Whole families of lives are held out. R2 is the best over six ridges. Control: noise on R_e's own departure, which acts are known to move.
First run (job 49963) slid the features along the lives for its null. All lives share one noise stream, and sliding moved the places too, so that null
was not the right one. Now: for noise, the whole stream is drawn afresh, one for all lives as in truth, the places left as they were (exact if noise
does nothing later). For way and own, slid as before: a rough guide only. way is also read beyond own. Short and long gain subtracted one and the same
noisy level; now also with levels from different episodes (short from e, e-2; long from e-1, e-3).
Power: about 1,300 rows of 13 families; if lives share one noise stream the rows are fewer in truth. A null rules out strong, linear, common traces only.
Guesses before running: short and long gains rank-correlated over .3 across lives (55%); long >= short in over 70% (75%); control seen (75%);
noise not seen on later gain (80%); way seen, R2 over 2% (50%).
"""
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from credit_sharing_saved import drawn_noise  # noqa: E402

RIDGE = (.01, .1, 1., 10., 100., 1e3)
HOME, dev, EPS = "/var/tmp/oab/lead", torch.device("cuda"), np.arange(5, 95)


def family(name):
    n = name.split("_s1_std")[0]
    return "natural_v1" if "natural_v1" in n else n.replace("1000b", "1000")


def main():
    torch.cuda.set_per_process_memory_fraction(.1)
    t0 = time.time()
    lives = torch.load(f"{HOME}/how_unsure/natural.pt", map_location="cpu", weights_only=False)["lives"]
    Rs, noise, way, firsts, place = [], [], [], [], []
    pair = lambda z, s: torch.einsum("eti,etj->eij", z, s).flatten(1) / 1000 ** .5
    for name in lives:
        d = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        c = torch.load(f"{HOME}/{name}/ckpt_ep49.pt", map_location="cpu", weights_only=False)
        S, A = d["S"].float().to(dev), d["A"].float().to(dev)
        Rs.append(d["R"].double().view(100, 1000).sum(1).numpy())
        s = ((S - c["obs_mean"].to(dev)) / c["obs_std"].to(dev)).clamp(-5, 5).view(100, 1000, 17)
        z = drawn_noise(c["args"], 100000).view(-1, 6)[:100000].to(dev).view(100, 1000, 6)
        firsts.append(z[0, 0].cpu().numpy())
        place.append(torch.cat((torch.ones_like(s[..., :1]), s), 2))
        noise.append(pair(z, place[-1]))
        both = torch.cat((s, A.view(100, 1000, 6)), 2)
        m = torch.cat((both.mean(1), both.std(1)), 1)
        w = torch.zeros_like(m)
        for e in range(5, 100):
            w[e] = m[e] - m[e - 5:e].mean(0)
        way.append(w)
    R, noise, way = np.stack(Rs), torch.stack(noise).double(), torch.stack(way).double()
    fam = np.array([family(n) for n in lives])
    print(f"{len(lives)} lives, {len(set(fam))} families; different noise streams: {len({tuple(f.round(4)) for f in firsts})}")

    print("\nshort against long gain")
    one = [np.where(fam == f)[0][0] for f in dict.fromkeys(fam)]  # one life of each family
    lev = np.stack([R[:, e - 2:e + 1].mean(1) for e in range(5, 60)], 1)
    sh = np.stack([R[:, e + 1:e + 6].mean(1) for e in range(5, 60)], 1) - lev
    lo = np.stack([R[:, e + 21:e + 41].mean(1) for e in range(5, 60)], 1) - lev
    pre = lev - np.stack([R[:, e - 5:e - 2].mean(1) for e in range(5, 60)], 1)
    for a, b in ((0, 15), (15, 35), (35, 55)):
        c = [spearmanr(sh[one, e], lo[one, e])[0] for e in range(a, b)]
        cp = [spearmanr(pre[one, e], lo[one, e])[0] for e in range(a, b)]
        print(f"  episodes {a + 5}-{b + 4}: mean short {sh[one, a:b].mean():6.0f}  long {lo[one, a:b].mean():6.0f}   long>=short {np.mean(lo[one, a:b] >= sh[one, a:b]):.2f}"
              f"   long<0 {np.mean(lo[one, a:b] < 0):.2f}   rank corr, short-long {np.mean(c):.2f}, past gain-long {np.mean(cp):.2f}")

    la, lb = (np.stack([(R[:, e - i] + R[:, e - i - 2]) / 2 for e in range(5, 60)], 1) for i in (0, 1))
    c = [spearmanr((sh + lev - la)[one, e], (lo + lev - lb)[one, e])[0] for e in range(55)]
    print("  levels from different episodes: rank corr, short-long " + "  ".join(f"{np.mean(c[a:b]):.2f}" for a, b in ((0, 15), (15, 35), (35, 55))))

    n = len(EPS)
    aft = np.stack([R[:, e + 1:e + 6].mean(1) for e in EPS], 1)
    bef = np.stack([R[:, e - 5:e].mean(1) for e in EPS], 1)
    sp = np.stack([R[:, np.r_[e - 5:e, e + 1:e + 6]].std(1) for e in EPS], 1) + 50
    centre = lambda y: torch.tensor((y - y.mean(0)).ravel(), device=dev)
    later, now = centre((aft - bef) / sp), centre((R[:, EPS] - bef) / sp)
    own = torch.tensor((R - np.stack([R[:, max(0, e - 5):max(1, e)].mean(1) for e in range(100)], 1)), device=dev)[:, :, None]
    g = np.repeat(fam, n)
    folds = [torch.tensor(g == f, device=dev) for f in dict.fromkeys(fam)]

    def score(X, y):  # in the space of the features: 108 at most
        X = X[:, EPS]
        X = (X - X.mean(0)).flatten(0, 1)
        X = X / (X.std(0) + 1e-9) / X.shape[1] ** .5
        C, c = X.T @ X, X.T @ y
        Cs = torch.stack([C - X[t].T @ X[t] for t in folds])
        cs = torch.stack([c - X[t].T @ y[t] for t in folds])
        lam, U = torch.linalg.eigh(Cs)
        q = (U.mT @ cs[..., None])[..., 0]
        W = torch.stack([(U @ (q / (lam.clamp(min=0) + r))[..., None])[..., 0] for r in RIDGE])  # ridge, fold, feature
        res = torch.zeros(len(RIDGE), len(y), device=dev, dtype=torch.double)
        for i, t in enumerate(folds):
            res[:, t] = W[:, i] @ X[t].T
        return float((1 - ((y - res) ** 2).sum(1) / (y ** 2).sum()).max())

    def show(tag, seen, null):
        null = np.array(null)
        print(f"  {tag:40s}{100 * seen:6.2f}   {100 * np.median(null):8.2f} {100 * np.quantile(null, .95):8.2f} {100 * null.max():8.2f}   {np.mean(null >= seen):.3f}", flush=True)

    print("\nheld-out R2, %                              seen   null: median  95th     most   share of null at or above")
    gen, a, b = torch.Generator(device=dev).manual_seed(5), [], []
    for _ in range(300):
        z = torch.randn(100, 1000, 6, device=dev, generator=gen)
        X = torch.stack([pair(z, s) for s in place]).double()
        a.append(score(X, now))
        b.append(score(X, later))
    show("control: noise on the same episode", score(noise, now), a)
    show("noise on later gain", score(noise, later), b)
    rng = np.random.default_rng(1)
    for tag, move, keep in (("way on later gain", way, None), ("own pay on later gain", own, None), ("way beyond own pay", way, own)):
        f = lambda m: score(m if keep is None else torch.cat((m, keep * 1.0), 2), later)
        null = []
        for _ in range(200):
            m = move.clone()
            m[:, 5:95] = torch.roll(move[:, 5:95], int(rng.integers(10, 80)), 1)
            null.append(f(m))
        show(tag, f(move), null)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
