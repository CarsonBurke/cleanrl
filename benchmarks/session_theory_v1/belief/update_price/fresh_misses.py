"""Do the critic's misses on turns it has not yet learnt from keep pointing one way?

A belief's next surprise has mean nought given what was lived.  So if a life's critic claims too much, turn on turn, at rows lived after it was
saved, and does so again at the next checkpoint, the false hope could be foretold from the life's own record: that is a loss a Bayes learner has not.
For each checkpoint, critic, actor, rho and norm frozen there; the overclaim of a row is q(s, a) + rho - r - gamma q(s', x), read two ways:
  rule   x = the checkpoint rule's act at s' (the life's own lesson)       lived   x = the act really done there next
Rows: the last episode learnt from, the next one, and all from the checkpoint to the next.  An episode's last turn is left out (no act after it).
A place is down when |pitch| > 1.5.  The critic is fixed while the life went on learning, so
later rows also hold what the rule became: the next episode is the main reading.  Critics differ in gamma, so sizes are not one quantity over lives.
Totals, not means, and no cell left out: whether a row is down is known before its act, but how many rows will be is not, and keeping only cells
with many down rows makes a perfect critic look hopeful (Astra).  A first run (49832/3) did so, with a floor of 50 rows; its readings are void.
Reading: the sum of overclaims over the down (upright) rows, in points an episode, nought where there are none.  The unit is the life.
Foretelling: a tag t fixed at the checkpoint, scored on the next episode's down rows by the sum of 2 t d - t^2, whose mean is at most nought if
the overclaim d has mean nought given the past.  Tags: last, this life's mean overclaim a down row in the episode after the checkpoint before;
earlier, that over all its earlier such episodes; others, that over the other lives up to the same checkpoint.
Guesses fixed before running (lead, 28 Dec), `lived`, next episode, down: old, overclaim above nought in over 2/3 of cells (60%);
old, the mean of earlier readings foretells with less square error than nought (55%); old, on learnt rows under a third of the next episode's (50%).
They were fixed for the first form; here they are read as: over nought in over 2/3 of cells with down rows, and in the mean over lives; the score
of `earlier` above nought in the mean over lives; and the same third, of totals.
Saved rows and checkpoints only.
"""
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME, EPS, dev = "/var/tmp/oab/lead", (2, 5, 10, 15, 19, 29, 39, 49), torch.device("cuda")
say = lambda x: f"{np.mean(x):9.1f} ± {np.std(x, ddof=1) / len(x) ** .5:7.1f} (median {np.median(x):8.1f}, above 0 in {(x > 0).sum()}, below in {(x < 0).sum()} of {len(x)})"


@torch.no_grad()
def read(name):
    """Summed overclaim: checkpoint x (learnt, next, until the next checkpoint) x (rule, lived) x (down, upright), and rows in each."""
    r = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
    out, count = np.zeros((len(EPS), 3, 2, 2)), np.zeros((len(EPS), 3, 2), int)
    for i, ep in enumerate(EPS):
        c = torch.load(f"{HOME}/{name}/ckpt_ep{ep:02d}.pt", map_location=dev, weights_only=False)
        assert int(c["step"]) == (ep + 1) * 1000
        actor, worth = ActorNet(17, 6, c["args"]["act_width"]).to(dev), WorthNet(17, 6, c["args"]["q_width"]).to(dev)
        actor.load_state_dict(c["actor"])
        worth.load_state_dict(c["worth"])
        t0, g = int(c["step"]), c["args"].get("gamma", 1.0)  # one old trainer had no gamma: its lesson was undiscounted
        t1 = (EPS[i + 1] + 1) * 1000 if i + 1 < len(EPS) else t0 + 10000
        S, A, R, N = (r[k][t0 - 1000 : t1].float().to(dev) for k in ("S", "A", "R", "Sn"))
        norm = lambda s: ((s - c["obs_mean"]) / c["obs_std"]).clamp(-10, 10)
        q = lambda s, a: worth.net(torch.cat((norm(s), a), 1))[:, 0]
        inside = torch.arange(len(S), device=dev) % 1000 != 999
        assert (S[1:][inside[:-1]] - N[:-1][inside[:-1]]).abs().max() < 1e-4
        told = q(S, A) + c["rho"] - R
        over = torch.stack((told - g * q(N, actor(N, c["obs_mean"], c["obs_std"])), told - g * q(N, A.roll(-1, 0))))
        down, k = S[:, 1].abs() > 1.5, torch.arange(len(S), device=dev)
        for w, when in enumerate((k < 1000, (k >= 1000) & (k < 2000), k >= 1000)):
            for p, place in enumerate((down, ~down)):
                m = when & place & inside
                count[i, w, p] = int(m.sum())
                out[i, w, :, p] = (over.double() * m).sum(1).cpu().numpy()
    return out, count


def main():
    configure_runtime()
    lives = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location="cpu", weights_only=False)["lives"]
    X, n = (np.stack(x) for x in zip(*map(read, lives)))  # life x checkpoint x ...
    J, spans = len(lives), np.array([*np.diff(EPS), 10])
    np.savez(f"{HOME}/fresh_misses_{sys.argv[1]}.npz", X=X, n=n)
    print(f"{sys.argv[1]}, {J} lives; summed overclaim, points an episode, each life's mean over its {len(EPS)} checkpoints")
    for p, place in enumerate(("down", "upright")):
        for w, when in enumerate(("learnt", "next", "until next")):
            long = spans if w == 2 else np.ones(len(EPS))
            print(f"  {place}, {when}: rows an episode, by checkpoint, mean over lives: {' '.join(f'{v:.0f}' for v in (n[:, :, w, p] / long).mean(0))}; cells with any {(n[:, :, w, p] > 0).sum()}/{J * len(EPS)}")
            for x, way in enumerate(("rule", "lived")):
                z = X[:, :, w, x, p] / long
                print(f"    {way:5s} {say(z.mean(1))} | cells above 0: {(z > 0).sum()}, below {(z < 0).sum()} | a row, all lives: {X[:, :, w, x, p].sum() / max(1, n[:, :, w, p].sum()):.2f} | by checkpoint, mean: {' '.join(f'{v:.0f}' for v in z.mean(0))}")
    for x, way in enumerate(("rule", "lived")):
        d, m = X[:, :, 1, x, 0], n[:, :, 1, 0]  # the next episode, down
        per = lambda a, b: np.divide(a, b, out=np.zeros_like(a), where=b > 0)
        last = per(d[:, :-1], m[:, :-1])
        cd, cm = d.cumsum(1)[:, :-1], m.cumsum(1)[:, :-1]
        tags = {"last": last, "earlier": per(cd, cm), "others": per(cd.sum(0) - cd, cm.sum(0) - cm)}
        for name, t in tags.items():
            score = 2 * t * d[:, 1:] - t ** 2 * m[:, 1:]
            print(f"  foretelling, down, {way:5s}, {name:7s}: score summed over a life {say(score.sum(1))} | all lives {score.sum():.0f}, without its best life {score.sum() - score.sum(1).max():.0f} | tag, median where any {np.median(t[t != 0]):.2f}")


main()
