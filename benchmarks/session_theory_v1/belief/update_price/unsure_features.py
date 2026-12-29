"""Is a belief about the body honest on sums over later episodes once its features are unsure too?

lasting_misses.py: a belief on the last weights of a taught net is hundreds of times too sure of an episode's summed pay, since what fixed features
leave out is shared by many later rows and is nowhere in the belief.  Here nothing is taught beforehand.  The belief is Gaussian over functions of
place and act: a straight part, plus a net of two endlessly wide ReLU layers (arc-cosine kernel, Cho & Saul 2009), plus noise.  How much each input
counts, the size of each part, the constant and the noise come from greatest evidence on EVID of the learnt rows; the belief is then updated in
closed form on ROWS rows drawn from episodes 0-49 (a sixth of what the net saw; cut from 16,000 after three lives, for want of room on the card).  One kernel for pay, one shared by the 17 steps up to their scale.
Same later rows, one turn ahead, nothing walked.  Read as in lasting_misses.py.
Guesses fixed before running (lead, 29 Dec), natural, 40 on, means: squared summed pay miss over foretold variance under 10 (50%); size of the
summed pay miss under the 44 of net and line together (35%); turn by turn, pay under 4 (55%); steps missed less than the net's .046 (35%).
"""
import math
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.getcwd()]
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME, LEARNT, ROWS, EVID, STEPS, dev = "/var/tmp/oab/lead", 50000, 8000, 1500, 150, torch.device("cuda")
SPANS = {"learnt 47-49": (47, 50), "+10": (58, 61), "+40": (87, 92)}


def layer(k, da, db):
    """Covariance after one wide ReLU layer, scaled to keep the diagonal."""
    r = (da[:, None] * db).sqrt()
    c = (k / r).clamp(-1 + 1e-12, 1 - 1e-12)
    return r * ((1 - c * c).sqrt() + (math.pi - c.acos()) * c) / math.pi


def kernel(h, a, b):
    """h: log weights of the 23 inputs, log constant, log size of straight part, log size of wide net."""
    w = h[:24].exp()
    a, b = (torch.cat((v * w[:23], w[23].expand(len(v), 1)), 1) for v in (a, b))
    k, da, db = a @ b.mT, a.square().sum(1), b.square().sum(1)
    return (2 * h[24]).exp() * k + (2 * h[25]).exp() * layer(layer(k, da, db), da, db)


def evidence(x, y):
    """Greatest evidence with the outputs' common scale solved out; returns log weights and log noise share."""
    h = torch.cat((torch.full((24,), -.5 * math.log(24.)), torch.tensor([-.7, -.7, -2.]))).double().to(dev).requires_grad_()
    opt = torch.optim.Adam([h], lr=.05)
    eye = torch.eye(len(x), device=dev, dtype=torch.double)
    for _ in range(STEPS):
        L = torch.linalg.cholesky(kernel(h, x, x) + ((2 * h[26]).exp() + 1e-8) * eye)
        q = torch.linalg.solve_triangular(L, y, upper=False).square().mean(0)
        loss = .5 * q.log().mean() + L.diagonal().log().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return h.detach(), loss.item()


def main():
    configure_runtime()
    torch.cuda.set_per_process_memory_fraction(.12)  # the card is shared
    K = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location="cpu", weights_only=False)
    out, kept = [], []
    for j, name in enumerate(K["lives"]):
        c = torch.load(f"{HOME}/{name}/ckpt_ep49.pt", map_location=dev, weights_only=False)
        r = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        S, A, R, N = (r[k].float().to(dev) for k in ("S", "A", "R", "Sn"))
        scale = K["y1"][j, 0, 17].item()
        z = torch.cat((((S - c["obs_mean"]) / c["obs_std"]).clamp(-10, 10), A), 1).double()
        y = ((torch.cat((N - S, R[:, None]), 1) - K["y0"][j].to(dev)) / K["y1"][j].to(dev)).double()
        pick = torch.randperm(LEARNT, generator=torch.Generator().manual_seed(1))[:ROWS].to(dev)
        spent = [0.0, 0.0]
        cells = np.full((len(SPANS), 9), np.nan)
        for part, o in (("steps", slice(0, 17)), ("pay", slice(17, 18))):
            t0 = time.time()
            h, ev = evidence(z[pick[:EVID]], y[pick[:EVID], o])
            t1 = time.time()
            with torch.no_grad():
                noise, x = (2 * h[26]).exp() + 1e-8, z[pick]
                G = torch.cat([kernel(h, t, x) for t in x.split(2000)])
                G.diagonal().add_(noise)
                L = torch.linalg.cholesky(G)
                del G
                v = torch.linalg.solve_triangular(L, y[pick, o], upper=False)
                size = v.square().mean(0)
                m = torch.linalg.solve_triangular(L.mT, v, upper=True)
                kept.append((part == "pay", h[24].item(), h[25].item(), h[26].item(), ev))
                for s, (a, b) in enumerate(SPANS.values()):
                    got = []
                    for e in range(a, b):
                        t = z[e * 1000:(e + 1) * 1000]
                        k = kernel(h, t, x)
                        own = kernel(h, t, t)
                        miss = k @ m - y[e * 1000:(e + 1) * 1000, o]
                        V = torch.linalg.solve_triangular(L, k.mT, upper=False)
                        var = (own.diagonal() - V.square().sum(0) + noise)[:, None] * size
                        q = (miss.square() / var).mean().item()
                        if part == "steps":
                            got.append((miss.square().mean().item(), miss.mean(0).square().mean().item(), q))
                        else:
                            far = (own.sum() - V.sum(1).square().sum() + 1000 * noise) * size[0]
                            pay = miss.sum()
                            got.append(((pay * scale).item(), (pay * scale).abs().item(), miss.square().mean().item(), q, (pay ** 2 / far).item(), far.sqrt().item() * scale))
                    g = np.mean(got, 0)
                    cells[s, [2, 4, 5] if part == "steps" else [0, 1, 3, 6, 7, 8]] = g if part == "pay" else [g[0], g[1] / g[0], g[2]]
                del L, V, k
            spent = [spent[0] + t1 - t0, spent[1] + time.time() - t1]
        out.append(cells)
        print(f"life {j + 1}: 40 on, pay summed {cells[2, 0]:.0f}, foretold spread {cells[2, 8]:.0f}, ratio {cells[2, 7]:.1f} | seconds, evidence {spent[0]:.0f}, rest {spent[1]:.0f}", flush=True)
    X, kept = np.array(out), np.array(kept)
    np.savez(f"{HOME}/unsure_features_{sys.argv[1]}.npz", X=X, kept=kept)
    for w, part in enumerate(("steps", "pay")):
        print(f"{part}: medians of log size straight, log size wide, log noise, loss: {np.round(np.median(kept[kept[:, 0] == w][:, 1:], 0), 2)}")
    for s, span in enumerate(SPANS):
        v = X[:, s]
        f = lambda i, d=1: f"{v[:, i].mean():.{d}f} ({np.median(v[:, i]):.{d}f})"
        print(f"  {span:12s} pay summed {v[:, 0].mean():.0f} ± {v[:, 0].std(ddof=1) / len(v) ** .5:.0f}, size {f(1, 0)}, foretold spread {f(8, 0)}, ratio {f(7)} | missed steps {f(2, 3)}, pay {f(3, 3)} | turn by turn, steps {f(5)}, pay {f(6)} | lasting share {f(4, 2)}")


if __name__ == "__main__":
    main()
