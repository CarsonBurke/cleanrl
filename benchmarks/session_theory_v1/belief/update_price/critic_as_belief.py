"""Does the critic still take a life's later gains for losses when it is a belief with unsure features, brought up to date in closed form?

For a sure body and rule m, each lived turn reads the critic's claims without error: r = rho + q(s, a) - q(s', m(s')).  (GPTD, Engel et al. 2005,
for claims of an act.)  So with a Gaussian belief on functions q and a flat one on rho, the critic for the rule as it is now follows from the lived
rows in closed form: no learning rate, no old targets, no net to forget with.  Belief: straight part and two endlessly wide ReLU layers
(as in unsure_features.py), its input weights, sizes and noise by greatest evidence on EVID of the rows lived up to the checkpoint; then updated on up
to ROWS of them.  The noise stands for what the belief cannot tell and for a' being taken at the rule's mean.
Graded on episodes k later, beside the net critic frozen at the same checkpoint (which was taught on the same life):
  claimed  summed leads q(s, a) - q(s, m(s)) of the later acts    real  pay of that episode less the mean of episodes e and e + 1
  foretold pay of the episode, sum of rho + q(s, a) - q(s', m(s')), against its real pay; ratio, squared miss over foretold variance, 1 honest
Later acts and places were picked by later news, so an honest frozen belief falls short too: this grades beliefs against each other, not against 0.
Undiscounted lives.  Saved rows only; nothing walked, no act chosen.
Guesses fixed before running (lead, 29 Dec), natural, 40 on: claimed above the net's (65%); at least half of real (25%); ratio under 10 in the
median cell (45%); pay foretold nearer than by the net, in mean size of miss (65%).
"""
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from unsure_features import kernel  # noqa: E402

from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME, EPS, LAGS, dev = "/var/tmp/oab/lead", (5, 10, 19, 49), (-3, 10, 20, 40), torch.device("cuda")
ROWS, EVID, FIRST, MORE, FLAT = 8000, 1500, 120, 40, 100.0


def readings(h, a, b):
    """Covariance between the pays of turns a and b, each a pair of (place, act lived) and (next place, rule's act), rho flat."""
    n, m = len(a[0]), len(b[0])
    k = kernel(h, torch.cat(a), torch.cat(b))
    return k[:n, :m] - k[:n, m:] - k[n:, :m] + k[n:, m:] + FLAT


def evidence(h, x, y, steps):
    h = h.clone().requires_grad_()
    opt = torch.optim.Adam([h], lr=.05)
    eye = torch.eye(len(y), device=dev, dtype=torch.double)
    for _ in range(steps):
        L = torch.linalg.cholesky(readings(h, x, x) + ((2 * h[26]).exp() + 1e-6) * eye)
        q = torch.linalg.solve_triangular(L, y[:, None], upper=False).square().mean()
        loss = .5 * q.log() + L.diagonal().log().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return h.detach()


def main():
    configure_runtime()
    torch.cuda.set_per_process_memory_fraction(.12)  # the card is shared
    lives = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location="cpu", weights_only=False)["lives"]
    out = []
    for name in lives:
        r = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        S, A, R, N = (r[k].float().to(dev) for k in ("S", "A", "R", "Sn"))
        pay = R.double().view(100, 1000).sum(1).cpu().numpy()
        cells, t0 = np.full((len(EPS), len(LAGS), 8), np.nan), time.time()
        h = torch.cat((torch.full((24,), -.5 * np.log(24.)), torch.tensor([0., 0., -1.]))).double().to(dev)
        for i, ep in enumerate(EPS):
            c = torch.load(f"{HOME}/{name}/ckpt_ep{ep:02d}.pt", map_location=dev, weights_only=False)
            if c["args"].get("gamma", 1.0) != 1.0:
                break
            with torch.no_grad():
                actor, worth = ActorNet(17, 6, c["args"]["act_width"]).to(dev), WorthNet(17, 6, c["args"]["q_width"]).to(dev)
                actor.load_state_dict(c["actor"])
                worth.load_state_dict(c["worth"])
                see = lambda s: ((s - c["obs_mean"]) / c["obs_std"]).clamp(-10, 10)
                rule = lambda s: actor(s, c["obs_mean"], c["obs_std"]).clamp(-1, 1)
                lived, ruled, after = torch.cat((see(S), A), 1), torch.cat((see(S), rule(S)), 1), torch.cat((see(N), rule(N)), 1)
                net = [worth.net(x)[..., 0].double() for x in (lived, ruled, after)]
                lived, ruled, after = lived.double(), ruled.double(), after.double()
            seen = (ep + 1) * 1000
            mid, wide = R[:seen].double().mean(), R[:seen].double().std()
            y = (R.double() - mid) / wide
            pick = torch.randperm(seen, generator=torch.Generator().manual_seed(1))[:ROWS].to(dev)
            few = pick[:EVID]
            h = evidence(h, (lived[few], after[few]), y[few], MORE if i else FIRST)
            with torch.no_grad():
                noise, x = (2 * h[26]).exp() + 1e-6, (lived[pick], after[pick])
                G = torch.cat([readings(h, (a, b), x) for a, b in zip(x[0].split(1000), x[1].split(1000))])
                G.diagonal().add_(noise)
                L = torch.linalg.cholesky(G)
                del G
                v = torch.linalg.solve_triangular(L, y[pick, None], upper=False)
                size = v.square().mean()
                for k, lag in enumerate(LAGS):
                    if ep + lag >= 100:
                        continue
                    e = ep + lag
                    t = slice(e * 1000, e * 1000 + 1000)
                    a = (lived[t], after[t])
                    lead = kernel(h, torch.cat((lived[t], ruled[t])), torch.cat(x))
                    n = len(pick)
                    g = lead[:1000].sum(0) - lead[1000:].sum(0)
                    w = torch.linalg.solve_triangular(L, torch.stack((readings(h, a, x).sum(0), g[:n] - g[n:]), 1), upper=False)
                    own = kernel(h, torch.cat((lived[t], ruled[t])), torch.cat((lived[t], ruled[t])))
                    own = own[:1000, :1000].sum() - own[1000:, :1000].sum() - own[:1000, 1000:].sum() + own[1000:, 1000:].sum()
                    far = (readings(h, a, a).sum() + 1000 * noise - w[:, 0].square().sum()) * size
                    miss = (w[:, 0] @ v[:, 0] - y[t].sum()) * wide
                    netpay = 1000 * c["rho"] + (net[0][t] - net[2][t]).sum()
                    cells[i, k] = [float(q) for q in ((w[:, 1] @ v[:, 0]) * wide, ((own - w[:, 1].square().sum()).clamp(min=0) * size).sqrt() * wide, (net[0][t] - net[1][t]).sum(),
                                   pay[e] - pay[ep:ep + 2].mean(), miss, far.sqrt() * wide, netpay - pay[e], (miss / wide) ** 2 / far)]
                del L, lead
        else:
            out.append(cells)
            print(f"life {len(out)}, {time.time() - t0:.0f} s: 40 on, claimed {cells[:, 3, 0].round()}, net {cells[:, 3, 2].round()}, real {cells[:, 3, 3].round()}", flush=True)
    X = np.stack(out)
    np.savez(f"{HOME}/critic_as_belief_{sys.argv[1]}.npz", X=X, eps=EPS, lags=LAGS)
    say = lambda z: f"{z.mean():7.0f} ± {z.std(ddof=1) / len(z) ** .5:4.0f}"
    print(f"{sys.argv[1]}, {len(X)} undiscounted lives, points an episode, means over checkpoints then lives")
    for k, lag in enumerate(LAGS):
        z = X[:, :, k]
        z = z[:, np.isfinite(z[0, :, 0])]
        print(f"  lag {lag:3d}: claimed, belief {say(z[..., 0].mean(1))} (foretold spread {z[..., 1].mean():.0f}), net {say(z[..., 2].mean(1))}, real {say(z[..., 3].mean(1))} | foretold pay less real, belief {say(z[..., 4].mean(1))} (size {abs(z[..., 4]).mean():.0f}, foretold spread {z[..., 5].mean():.0f}, ratio {z[..., 7].mean():.1f}, median {np.median(z[..., 7]):.1f}), net {say(z[..., 6].mean(1))} (size {abs(z[..., 6]).mean():.0f})")
        print(f"      by checkpoint: belief {z[..., 0].mean(0).round()} net {z[..., 2].mean(0).round()} real {z[..., 3].mean(0).round()}")


main()
