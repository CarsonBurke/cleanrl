"""Do one-turn forecasts of the body err to one side for whole episodes on a life's later course, and does a belief with a straight part err less?

body_far_ahead.py: later steps are foretold to a few hundredths of their variance.  Worth adds misses up, so what counts is the part that keeps its
sign.  Same nets (taught on episodes 0-49), same later rows, one turn ahead, nothing walked.  Forecasts:
  net     the net as taught           line    least squares on place and act
  joint   a Gaussian belief on weights of both the net's last features and the straight part, each part with its own spread, and the noise, by
          greatest evidence for each reading apart: `a` evidence on the learnt rows; `b` evidence on episodes 50-51, whose rows the features were
          never taught; weights in both from episodes 0-49 only.  How far the straight part is trusted is thus told by the rows, not set.
Read by lag: pay, sum of signed misses over an episode, points (mean over lives, and mean size); steps, share of the mean square miss that is the
episode's own mean miss; share of variance missed; `sure`, mean miss² over foretold variance (1 honest); for the belief also the square of the
episode's summed pay miss over its foretold variance with the belief's own correlation between turns (1 honest).
Guesses fixed before running (lead, 28 Dec), natural, 40 on: size of the net's summed pay miss over 300 points (60%); smaller for line than net
(75%); joint b sure, steps, under 5 (40%); joint b misses less of the pay than the net (70%).
Second word `bare`: the same belief with the straight part taken out (a constant kept), so that what refitting the last layer mends is not laid to
the straight part.  Guess fixed after the first runs and before this one: natural, 40 on, joint b's summed pay miss stays under 66 points in size,
1.5 times the 44 with the straight part, so that the refit does most of the mending (65%).
"""
import os
import sys

import numpy as np
import torch
from torch.func import functional_call

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import make_mlp  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME, ROWS, dev = "/var/tmp/oab/lead", 50000, torch.device("cuda")
SPANS = {"learnt 45-49": (45, 50), "+5": (53, 56), "+10": (58, 61), "+20": (68, 71), "+40": (87, 92), "+50": (97, 100)}


def spreads(M, b, yy, n, part, rounds=60):
    """Greatest-evidence precision of each part and of the noise, for each reading (MacKay's fixed point)."""
    d, out = len(M), b.shape[1]
    alpha, beta = torch.ones(out, 2, device=dev, dtype=torch.double), n / yy
    eye = torch.eye(d, device=dev, dtype=torch.double)
    for _ in range(rounds):
        L = torch.linalg.cholesky(beta[:, None, None] * M + alpha[:, part].diag_embed())
        m = torch.cholesky_solve((beta * b).mT[..., None], L)[..., 0]
        var = torch.linalg.solve_triangular(L, eye.expand(out, -1, -1), upper=False).square().sum(1)
        for g in (0, 1):
            on = part == g
            alpha[:, g] = ((on.sum() - alpha[:, g] * var[:, on].sum(1)).clamp(min=1e-6) / m[:, on].square().sum(1).clamp(min=1e-12)).clamp(1e-10, 1e10)
        used = d - (alpha[:, part] * var).sum(1)
        miss = (yy - 2 * (m * b.mT).sum(1) + ((m @ M) * m).sum(1)).clamp(min=1e-9)
        beta = (n - used) / miss
    return alpha, beta


@torch.no_grad()
def main():
    configure_runtime()
    bare = "bare" in sys.argv[2:]
    K = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location=dev, weights_only=False)
    net, out, kept = make_mlp(23, (512, 512), 18, zero_last=True).to(dev), [], []
    for j, name in enumerate(K["lives"]):
        c = torch.load(f"{HOME}/{name}/ckpt_ep49.pt", map_location=dev, weights_only=False)
        r = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        S, A, R, N = (r[k].float().to(dev) for k in ("S", "A", "R", "Sn"))
        p, scale = {k: v[j] for k, v in K["body"].items()}, K["y1"][j, 0, 17].item()
        x = ((S - c["obs_mean"]) / c["obs_std"]).clamp(-10, 10)
        y = ((torch.cat((N - S, R[:, None]), 1) - K["y0"][j]) / K["y1"][j]).double()
        F = functional_call(net[:-1], ({k: v for k, v in p.items() if not k.startswith("6.")}, {}), (torch.cat((x, A), 1),)).double()
        X = torch.cat((x, A, torch.ones_like(x[:, :1])), 1).double()
        said = {"net": F @ p["6.weight"].mT.double() + p["6.bias"].double(), "line": X @ torch.linalg.lstsq(X[:ROWS], y[:ROWS]).solution}
        Z = torch.cat((F, X[:, -1:] if bare else X), 1)
        part = (torch.arange(Z.shape[1], device=dev) >= F.shape[1]).long()
        M, b = Z[:ROWS].mT @ Z[:ROWS], Z[:ROWS].mT @ y[:ROWS]
        roots = {}
        for kind, t in (("joint a", slice(0, ROWS)), ("joint b", slice(ROWS, ROWS + 2000))):
            alpha, beta = spreads(Z[t].mT @ Z[t], Z[t].mT @ y[t], y[t].square().sum(0), len(y[t]), part)
            L = torch.linalg.cholesky(beta[:, None, None] * M + alpha[:, part].diag_embed())
            m = torch.cholesky_solve((beta * b).mT[..., None], L)[..., 0]
            said[kind], roots[kind] = Z @ m.mT, (L, beta)
            kept.append((kind == "joint b", *alpha[:17].log10().median(0).values.tolist(), *alpha[17].log10().tolist(), beta[17].item() ** -.5))
        cells = []
        for u, v in SPANS.values():
            t, E = slice(u * 1000, v * 1000), v - u
            for kind, f in said.items():
                e = f[t] - y[t]
                ep = e.view(E, 1000, 18)
                sure = whole = [np.nan] * 2
                if kind in roots:
                    L, beta = roots[kind]
                    var = torch.stack([torch.linalg.solve_triangular(L[o], Z[t].mT, upper=False).square().sum(0) for o in range(18)], 1) + 1 / beta
                    q = (e.square() / var).mean(0)
                    sure = [q[:17].mean().item(), q[17].item()]
                    g = Z[t].view(E, 1000, -1).sum(1)
                    far = torch.linalg.solve_triangular(L[17], g.mT, upper=False).square().sum(0) + 1000 / beta[17]
                    whole = [(ep[..., 17].sum(1).square() / far).mean().item(), far.sqrt().mean().item() * scale]
                pay = ep[..., 17].sum(1) * scale
                stay = ep[..., :17].mean(1).square().mean() / ep[..., :17].square().mean()
                cells.append([pay.mean().item(), pay.abs().mean().item(), e[:, :17].square().mean().item(), e[:, 17].square().mean().item(), stay.item(), *sure, *whole])
        out.append(cells)
        print("life", j + 1, "of", len(K["lives"]), flush=True)
    X = np.array(out).reshape(len(out), len(SPANS), 4, -1)
    np.savez(f"{HOME}/lasting_misses_{sys.argv[1]}{'_bare' * bare}.npz", X=X)
    kept = np.array(kept)
    print(f"{sys.argv[1]}{', no straight part' * bare}, {len(X)} lives; log10 precision, medians: steps net part, straight part | pay net part, straight part | noise in pay")
    for q, kind in enumerate(("joint a", "joint b")):
        print(f"  {kind}: {np.round(np.median(kept[kept[:, 0] == q][:, 1:], 0), 3)}")
    se = lambda v: v.std(ddof=1) / len(v) ** .5
    for s, span in enumerate(SPANS):
        for k, kind in enumerate(("net", "line", "joint a", "joint b")):
            z = X[:, s, k]
            print(f"  {span:12s} {kind:7s} pay summed {z[:, 0].mean():7.0f} ± {se(z[:, 0]):4.0f}, size {z[:, 1].mean():5.0f} (median {np.median(z[:, 1]):4.0f}) | missed steps {z[:, 2].mean():.3f} ({np.median(z[:, 2]):.3f}), pay {z[:, 3].mean():.3f} ({np.median(z[:, 3]):.3f}) | lasting share, steps {z[:, 4].mean():.2f}"
                  + (f" | sure steps {z[:, 5].mean():.1f} ({np.median(z[:, 5]):.1f}), pay {z[:, 6].mean():.1f} ({np.median(z[:, 6]):.1f}) | whole episode's pay {z[:, 7].mean():.1f} ({np.median(z[:, 7]):.1f}), foretold spread {z[:, 8].mean():.0f}" if k > 1 else ""))


main()
