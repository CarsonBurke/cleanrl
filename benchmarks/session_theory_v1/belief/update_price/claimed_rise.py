"""Of the gain a critic claims for a move of the rule, how much comes true?

Critic q, rule m, average pay rho frozen at a checkpoint e; v(s) the mean of q over the act noise about m(s).  Were q right for rule m, then for
*any* way of acting the pay of its episode is 1000 rho + v(first) - v(last) + sum of leads q(s, a) - v(s) along that same episode (exact for sure
bodies with undiscounted claims; a mean otherwise).  So the leads summed over an episode lived k episodes later are the critic's claim for how much
the rule's move since e has won.  No cutoff for being down, no act of reference but the critic's own rule.
A Bayes agent picks the act its claim favours and is still right on average: its claims need no mark-down for having been picked.
Read, for lag k (later: rows never learnt at e; earlier: rows learnt), means over lives of life means over checkpoints:
  claimed  the summed leads        real  pay of that episode less pay under rule m, told by the mean of episodes e and e+1 (lived by rules about m)
  slope    of real on claimed over all cells through nought, left-one-life-out range, and within checkpoints (both centred over lives)
Lives with undiscounted claims only (all natural; the old ones with gamma 1).  Saved rows and checkpoints only.
Added after the run: at lags 0 and 1 the episode is itself half of what it is held against, so `real` there is not to be read.
Not matched: real is a rise over a noisy pair of episodes; the life went on learning, which moves the rule, and that is what is graded.
Guesses fixed before running (lead, 28 Dec), natural: claimed above nought at lag 5 in over 9 of 10 cells (70%); under a third of what is claimed
at lag 5 comes true (55%); a larger share comes true at lag 2 than at lag 10 (55%); at lag -5, on learnt rows, claimed and real have one sign in the mean (75%).
"""
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME, EPS, LAGS, SIG, dev = "/var/tmp/oab/lead", (2, 5, 10, 15, 19, 29, 39, 49), (-10, -5, -2, 0, 1, 2, 3, 5, 10, 20, 40), .1, torch.device("cuda")


@torch.no_grad()
def read(name):
    """checkpoint x lag x (claimed, real, 1000 rho + ends, pay, rms move of the rule)."""
    r = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
    S, A, N = (r[k].float().to(dev) for k in ("S", "A", "Sn"))
    pay = r["R"].double().numpy().reshape(100, 1000).sum(1)
    gen, out = torch.Generator(device=dev).manual_seed(1), np.full((len(EPS), len(LAGS), 5), np.nan)
    z = torch.randn(16, 1, 6, device=dev, generator=gen)
    z = SIG * torch.cat((z, -z))
    for i, ep in enumerate(EPS):
        c = torch.load(f"{HOME}/{name}/ckpt_ep{ep:02d}.pt", map_location=dev, weights_only=False)
        if c["args"].get("gamma", 1.0) != 1.0:
            return None
        assert c["args"]["act_std"] == SIG and int(c["step"]) == (ep + 1) * 1000
        actor, worth = ActorNet(17, 6, c["args"]["act_width"]).to(dev), WorthNet(17, 6, c["args"]["q_width"]).to(dev)
        actor.load_state_dict(c["actor"])
        worth.load_state_dict(c["worth"])
        q = lambda s, a: worth.net(torch.cat((((s - c["obs_mean"]) / c["obs_std"]).clamp(-10, 10), a), -1))[..., 0]
        rule = lambda s: actor(s, c["obs_mean"], c["obs_std"])
        v = lambda s: q(s.expand(32, -1, -1), (rule(s) + z).clamp(-1, 1)).mean(0)
        for k, lag in enumerate(LAGS):
            e = ep + lag
            if 0 <= e < 100:
                at = slice(e * 1000, e * 1000 + 1000)
                s, a = S[at], A[at]
                here = v(s)
                ends = float(here[0] - v(N[at][-1:])[0])
                out[i, k] = float((q(s, a) - here).double().sum()), pay[e] - pay[ep : ep + 2].mean(), 1000 * c["rho"] + ends, pay[e], float((a - rule(s)).square().mean().sqrt())
    return out


def main():
    configure_runtime()
    lives = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location="cpu", weights_only=False)["lives"]
    X = np.stack([x for x in map(read, lives) if x is not None])
    J = len(X)
    np.savez(f"{HOME}/claimed_rise_{sys.argv[1]}.npz", X=X, lags=LAGS, eps=EPS)
    say = lambda z: f"{z.mean():7.0f} ± {z.std(ddof=1) / len(z) ** .5:5.0f}"
    print(f"{sys.argv[1]}, {J} lives with undiscounted claims; points an episode")
    for k, lag in enumerate(LAGS):
        z = X[:, :, k]
        ok = np.isfinite(z[0, :, 0])
        z = z[:, ok]
        c, y = z[..., 0], z[..., 1]
        slope = lambda c, y: (c * y).sum() / (c * c).sum()
        out = [slope(np.delete(c, j, 0), np.delete(y, j, 0)) for j in range(J)]
        cc, yc = c - c.mean(0), y - y.mean(0)
        print(f"  lag {lag:3d}, {ok.sum()} checkpoints: claimed {say(c.mean(1))} | real {say(y.mean(1))} | share {y.mean() / c.mean():6.2f} | slope {slope(c, y):5.2f} ({min(out):.2f} to {max(out):.2f}), within checkpoint {slope(cc, yc):5.2f} | claimed above 0 {(c > 0).sum()}/{c.size} | claimed pay less real {say((z[..., 0] + z[..., 2] - z[..., 3]).mean(1))} | act off the rule {z[..., 4].mean():.2f}")
        print(f"      by checkpoint, claimed {' '.join(f'{v:.0f}' for v in c.mean(0))} | real {' '.join(f'{v:.0f}' for v in y.mean(0))}")


main()
