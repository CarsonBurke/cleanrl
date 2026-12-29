"""How fast does one body run out of news?  Information about the one-turn law, episode by episode, on saved lives.

One law serves every turn, so what a life can still learn is bounded by what is unknown of that law, not by the number of ways of acting.  In a
continuous body no place repeats, and one law by itself promises nothing at a new place.  So it is measured: rows enter in the order lived;
  told news of a row = log(foretold variance / noise) / 2, in nats, per output (its mean information about the law, if the belief is right);
  honesty = squared miss over foretold variance, before the row is learnt (1 if right);
  real gain = log loss of a belief that never updates past episode FIRST less that of this one, nats per output.
Belief: straight part and wide ReLU net, sizes by greatest evidence on episodes before FIRST only (unsure_features.py).  Nothing walked, no act chosen.
Rows are thinned to THIN an episode, so news per thinned row is more than per real row; read the trend, not the level.
The exponent is the slope of log total news on log rows over episodes 20-99: 1 = every row as new as the first, 0 = nothing new.
Guesses fixed before running (lead, 29 Dec), natural medians: pay's exponent under .7 (60%), steps' under .8 (55%);
news an episode at 90-99 under a third of that at 10-19 (45%); honesty at 90-99 between .5 and 2 for pay (35%) and for steps (30%):
the sizes are set on crawling and judged on running.
"""
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.getcwd(), "benchmarks/session_theory_v1/belief/update_price"]
from unsure_features import evidence, kernel  # noqa: E402

from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME, THIN, FIRST, EVID, dev = "/var/tmp/oab/lead", 40, 10, 400, torch.device("cuda")
SPANS = ((10, 20), (20, 40), (40, 60), (60, 90), (90, 100))


def main():
    configure_runtime()
    torch.cuda.set_per_process_memory_fraction(.06)  # the card is shared
    lives = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location="cpu", weights_only=False)["lives"]
    gen, t0 = torch.Generator().manual_seed(1), time.time()
    rows = (torch.arange(100)[:, None] * 1000 + torch.rand(100, THIN, generator=gen).mul(1000).long()).flatten()
    out = np.zeros((len(lives), 2, len(SPANS), 3))
    slope = np.zeros((len(lives), 2))
    for j, name in enumerate(lives):
        r = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        S, A, R, Sn = (r[k][rows].double().to(dev) for k in ("S", "A", "R", "Sn"))
        n0 = FIRST * THIN
        x = torch.cat(((S - S[:n0].mean(0)) / S[:n0].std(0), A), 1)
        y = torch.cat((Sn - S, R[:, None]), 1)
        y = (y - y[:n0].mean(0)) / y[:n0].std(0)
        for p, o in enumerate((slice(17, 18), slice(0, 17))):
            h, _ = evidence(x[:EVID], y[:EVID, o])
            with torch.no_grad():
                noise = (2 * h[26]).exp() + 1e-8
                G = kernel(h, x, x)
                own = G.diagonal() + noise
                G.diagonal().add_(noise)
                L = torch.linalg.cholesky(G)
                e = torch.linalg.solve_triangular(L, y[:, o], upper=False)
                size = e[:n0].square().mean(0)
                var = L.diagonal().square()
                w = torch.linalg.solve_triangular(L[:n0, :n0], G[:n0], upper=False)
                held = own - w.square().sum(0)
                miss = y[:, o] - w.mT @ e[:n0]
                q, q0 = e.square() / size, miss.square() / (held[:, None] * size)
                news = .5 * (var / noise).log()
                gain = .5 * ((held / var).log() + q0.mean(1) - q.mean(1))
                per = torch.stack((news, q.mean(1), gain)).view(3, 100, THIN).mean(2)
            out[j, p] = torch.stack([per[:, a:b].mean(1) for a, b in SPANS]).cpu().numpy()
            tot = np.log(per[0].cumsum(0)[19:].cpu().numpy())
            slope[j, p] = np.polyfit(np.log(np.arange(20, 101)), tot, 1)[0]
        print(f"life {j}, {time.time() - t0:.0f} s: exponent pay {slope[j, 0]:.2f} steps {slope[j, 1]:.2f}, "
              f"honesty at 90-99 pay {out[j, 0, -1, 1]:.2g} steps {out[j, 1, -1, 1]:.2g}", flush=True)
    for p, part in enumerate(("pay", "steps")):
        print(f"{part}: exponent, quartiles {np.percentile(slope[:, p], [25, 50, 75]).round(2)}")
        for s, (a, b) in enumerate(SPANS):
            m = np.percentile(out[:, p, s], [25, 50, 75], 0)
            print(f"  ep {a:2d}-{b - 1:2d}: " + " | ".join(f"{n} {m[1, i]:.3g} ({m[0, i]:.3g} to {m[2, i]:.3g})"
                                                          for i, n in enumerate(("news a row", "honesty", "real gain"))))
    np.savez(f"{HOME}/news_{sys.argv[1]}.npz", out=out, slope=slope)


if __name__ == "__main__":
    main()
