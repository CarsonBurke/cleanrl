"""Does what one episode shows of how fast life settles a direction tell how long a reading there stays of use?

ReuseHorizon.lean: known to precision p, taught z a turn by ordinary life, a reading is reused for l turns, 1 / l = 1 / L + z / p, and its saving at
turn j falls as (1 + j z / p) ^ -2.  Here p and z are read off a belief whose features are unsure too (straight part and wide-net kernel, sizes by
evidence, as in unsure_features.py), on saved lives.  Direction: the claim of pay at one (place, act), x.  v(x) its variance,
  zeta(x) = mean over the rows x' of the last episode of cov(x, x')^2 / ((v(x') + s^2) v(x)),   the share of v(x) one ordinary row takes away.
Forecast from the checkpoint alone: v after n rows = v / (1 + n zeta).  Truth: v once the life's real later rows are in (needs no pays).
Graded at x of three kinds: lived in the last episode; lived 40 episodes later; places of the last episode with acts drawn evenly from the box.
l is graded as the summed (v_j / v_0)^2 over the 40 episodes, in episodes, against the forecast's own sum.
A life is thinned to THIN rows an episode; a turn here is a thinned row.  Nothing walked, no act chosen for doing.
Guesses fixed before running (lead, 29 Dec), natural: rank correlation of forecast and true l, within life and kind, over .6 in the median (60%);
median true l over forecast between .5 and 2 on places lived in the last episode (55%), and on evenly drawn acts (35%): life there drifts.
"""
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.getcwd(), "benchmarks/session_theory_v1/belief/update_price"]
from unsure_features import evidence, kernel  # noqa: E402

from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME, THIN, EVID, EPS, AHEAD, dev = "/var/tmp/oab/lead", 40, 1000, (5, 19, 49), (1, 5, 10, 20, 40), torch.device("cuda")
KINDS = ("lived now", "lived 40 on", "even acts")


def main():
    configure_runtime()
    torch.cuda.set_per_process_memory_fraction(.05)  # the card is shared
    lives = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location="cpu", weights_only=False)["lives"]
    gen, t0 = torch.Generator(device=dev).manual_seed(1), time.time()
    out = np.zeros((len(lives), len(EPS), len(KINDS), 5 + 2 * len(AHEAD)))
    for j, name in enumerate(lives):
        r = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        S, A, R = (r[k].float().to(dev) for k in ("S", "A", "R"))
        for i, ep in enumerate(EPS):
            c = torch.load(f"{HOME}/{name}/ckpt_ep{ep:02d}.pt", map_location=dev, weights_only=False)
            z = torch.cat((((S - c["obs_mean"]) / c["obs_std"]).clamp(-10, 10), A), 1).double()
            seen = (ep + 1) * 1000
            y = ((R - R[:seen].mean()) / R[:seen].std()).double()[:, None]
            few = torch.randperm(seen, device=dev, generator=gen)[:EVID]
            h, _ = evidence(z[few], y[few])
            with torch.no_grad():
                noise = (2 * h[26]).exp() + 1e-8
                rows = (torch.arange(100, device=dev)[:, None] * 1000 + torch.rand(100, THIN, device=dev, generator=gen).mul(1000).long())
                last = z[ep * 1000:seen]
                pick = torch.randperm(1000, device=dev, generator=gen)[:200]
                even = torch.cat((last[pick, :17], 2 * torch.rand(200, 6, device=dev, generator=gen, dtype=torch.double) - 1), 1)
                x = torch.stack((last[pick], z[(ep + 40) * 1000 + pick], even)).flatten(0, 1)
                life = z[rows[:ep + 41].flatten()]
                G = kernel(h, life, life)
                G.diagonal().add_(noise)
                L = torch.linalg.cholesky(G)
                w = torch.linalg.solve_triangular(L, kernel(h, life, x), upper=False)
                # rows enter in the order lived, so partial sums of w^2 give the variance after each episode
                own = torch.cat([kernel(h, q, q).diagonal() for q in x.split(200)])
                left = own - w.square().view(ep + 41, THIN, -1).sum(1).cumsum(0)
                v = left[ep:].clamp(min=1e-12)  # after the checkpoint and each of 40 later episodes
                n0 = (ep + 1) * THIN
                U = torch.linalg.solve_triangular(L[:n0, :n0], kernel(h, life[:n0], last), upper=False)
                cov = kernel(h, x, last) - w[:n0].mT @ U
                vlast = torch.cat([kernel(h, q, q).diagonal() for q in last.split(200)]) - U.square().sum(0)
                zeta = (cov.square() / (vlast + noise)).mean(1) / v[0]
                steps = torch.arange(41, device=dev)[:, None] * THIN
                told = 1 / (1 + steps * zeta)
                true = v / v[0]
                el, est = true[:40].square().sum(0), told[:40].square().sum(0)
                rank = lambda q: q.view(3, 200).argsort(1).argsort(1).double()
                a, b = rank(el), rank(est)
                a, b = a - a.mean(1, True), b - b.mean(1, True)
                rho = (a * b).sum(1) / (a.square().sum(1) * b.square().sum(1)).sqrt()
                med = lambda q: q.view(3, 200).median(1).values
                cells = [rho, med(el), med(est), med((el / est).log()).exp(), med(v[0] / own)]
                cells += [med(true[k]) for k in AHEAD] + [med(told[k]) for k in AHEAD]
                out[j, i] = torch.stack(cells, 1).cpu().numpy()
        print(f"life {j + 1}, {time.time() - t0:.0f} s: rank {out[j, :, :, 0].mean(0).round(2)}, l true {out[j, :, :, 1].mean(0).round(1)}, told {out[j, :, :, 2].mean(0).round(1)}", flush=True)
    np.savez(f"{HOME}/reuse_horizon_{sys.argv[1]}.npz", X=out)
    q = lambda v: f"{np.median(v):.2f} ({np.quantile(v, .25):.2f} to {np.quantile(v, .75):.2f})"
    for i, ep in enumerate(EPS):
        for k, kind in enumerate(KINDS):
            X = out[:, i, k]
            print(f"ep {ep:2d}, {kind:11s}: rank {q(X[:, 0])} | l of 40 episodes, true {q(X[:, 1])}, told {q(X[:, 2])}, true/told {q(X[:, 3])} | unsure still {np.median(X[:, 4]):.3f} of birth | v left after {AHEAD}: true {np.median(X[:, 5:10], 0).round(2)}, told {np.median(X[:, 10:], 0).round(2)}")


main()
