"""Must what one row tells of others keep being learnt?  Same rows, same belief, its sizes set at episode 10 or set again now.

news_saved.py: with sizes set on episodes 0-9, natural lives' squared miss rises to 4 (pay) and 6 (steps) times what is foretold.  The sizes say how
far a row carries to others (which inputs count, straight or bent, noise).  Here both beliefs learn the very same rows, THIN an episode up to E, and
are graded on the next 10 episodes, one turn ahead.  They differ only in when the sizes were set: on rows before 10, or on as many rows drawn from
all before E.  Nothing walked, no act chosen.
Guesses fixed before running (lead, 29 Dec), medians at E = 40 and 80: set again, squared miss over foretold is between .5 and 2 for pay (65%) and
steps (50%); its squared miss itself is lower than the frozen one's by a tenth or more (50%); its log loss is lower in over 3/4 of lives (80%).
"""
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.getcwd(), "benchmarks/session_theory_v1/belief/update_price"]
from unsure_features import evidence, kernel  # noqa: E402

from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME, THIN, FIRST, EVID, ENDS, dev = "/var/tmp/oab/lead", 40, 10, 400, (40, 80), torch.device("cuda")


def grade(h, x, y, n, m):
    """Mean squared miss, honesty and log loss on rows n..m, the belief having learnt rows 0..n."""
    noise = (2 * h[26]).exp() + 1e-8
    G = kernel(h, x[:n], x[:n])
    G.diagonal().add_(noise)
    L = torch.linalg.cholesky(G)
    e = torch.linalg.solve_triangular(L, y[:n], upper=False)
    w = torch.linalg.solve_triangular(L, kernel(h, x[:n], x[n:m]), upper=False)
    var = (kernel(h, x[n:m], x[n:m]).diagonal() + noise - w.square().sum(0))[:, None] * e.square().mean(0)
    miss = (y[n:m] - w.mT @ e).square()
    return [v.item() for v in (miss.mean(), (miss / var).mean(), .5 * (var.log() + miss / var).mean())]


def main():
    configure_runtime()
    torch.cuda.set_per_process_memory_fraction(.06)  # the card is shared
    lives = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location="cpu", weights_only=False)["lives"][::2]
    gen, t0 = torch.Generator().manual_seed(1), time.time()
    rows = (torch.arange(100)[:, None] * 1000 + torch.rand(100, THIN, generator=gen).mul(1000).long()).flatten()
    out = np.full((len(lives), len(ENDS), 2, 2, 3), np.nan)
    for j, name in enumerate(lives):
        r = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        S, A, R, Sn = (r[k][rows].double().to(dev) for k in ("S", "A", "R", "Sn"))
        n0 = FIRST * THIN
        x = torch.cat(((S - S[:n0].mean(0)) / S[:n0].std(0), A), 1)
        y = torch.cat((Sn - S, R[:, None]), 1)
        y = (y - y[:n0].mean(0)) / y[:n0].std(0)
        for p, o in enumerate((slice(17, 18), slice(0, 17))):
            old, _ = evidence(x[:EVID], y[:EVID, o])
            for i, end in enumerate(ENDS):
                n = end * THIN
                few = torch.randperm(n, generator=gen)[:EVID].to(dev)
                new, _ = evidence(x[few], y[few, o])
                with torch.no_grad():
                    for k, h in enumerate((old, new)):
                        out[j, i, p, k] = grade(h, x, y[:, o], n, n + 10 * THIN)
        print(f"life {j}, {time.time() - t0:.0f} s: at {ENDS[-1]}, honesty pay {out[j, -1, 0, :, 1].round(2)} steps {out[j, -1, 1, :, 1].round(2)}", flush=True)
    for i, end in enumerate(ENDS):
        for p, part in enumerate(("pay", "steps")):
            v = out[:, i, p]
            q = np.percentile(v, [25, 50, 75], 0)
            print(f"E {end} {part}: " + " | ".join(f"{w} honesty {q[1, k, 1]:.2f} ({q[0, k, 1]:.2f} to {q[2, k, 1]:.2f}), miss {q[1, k, 0]:.3g}" for k, w in enumerate(("frozen", "relearnt")))
                  + f" | miss relearnt/frozen {np.median(v[:, 1, 0] / v[:, 0, 0]):.2f}, log loss lower in {(v[:, 1, 2] < v[:, 0, 2]).sum()} of {len(v)}, by {np.median(v[:, 0, 2] - v[:, 1, 2]):.2f}")
    np.savez(f"{HOME}/relearnt_{sys.argv[1]}.npz", out=out)


if __name__ == "__main__":
    main()
