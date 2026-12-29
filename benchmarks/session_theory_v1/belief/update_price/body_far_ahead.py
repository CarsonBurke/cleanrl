"""Does a belief about the body's one step still hold for the acts and places of a life's later self, where the critic's comparisons fail?

claimed_rise.py: a critic frozen at a checkpoint holds the acts of 10 to 40 episodes later to be losses, though they pay more.  Worth follows from
pay and step alone, so if those are still foretold there, the link between tried and untried acts is in the body and it is the critic that loses it.
Body: the net saved for each life, taught pay and landing on its first 50 episodes (how_unsure_of_the_act.py).  Graded one turn ahead, on lived
rows of episodes 50 to 99, never learnt from.  Nothing is walked and no act is chosen.
  left     share of the variance of the thing foretold that is missed (variance taken over the learnt rows, one scale throughout), steps (mean of 17) and pay
  linear   the same for least squares on place and act
  act      1 - miss with the act done / miss with the act of the rule at episode 49 put in its place: what knowing the act is worth
  sure     mean of miss² / foretold variance, by a Gaussian belief on the net's last weights, spread and noise by the greatest evidence on the
           learnt rows; 1 is honest, above 1 too sure.  The features were taught on those rows, which the evidence does not know.
Guesses fixed before running (lead, 28 Dec), natural: steps left at 40 episodes on under twice those on episodes 45-49 (50%); knowing the act takes
away over half the miss in pay at 40 on (65%); the belief there over 2 by `sure`, steps (70%).
Note: a good one-turn forecast on the later course is not yet a good worth: small lasting misses add up over many turns.
"""
import os
import sys

import numpy as np
import torch
from torch.func import functional_call

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import ActorNet, make_mlp  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME, ROWS, dev = "/var/tmp/oab/lead", 50000, torch.device("cuda")
SPANS = {"learnt 0-4": (0, 5), "learnt 45-49": (45, 50), "+1": (50, 51), "+2-3": (51, 53), "+5": (53, 56), "+10": (58, 61), "+20": (68, 71), "+40": (87, 92), "+50": (97, 100)}


def belief(M, b, yy, n):
    """Weights' spread and noise by greatest evidence (fixed-point), per output; M = F'F, b = F'y, yy = y'y."""
    lam, U = torch.linalg.eigh(M)
    lam, z = lam.clamp(min=0), U.mT @ b
    alpha, beta = torch.ones(b.shape[1], device=dev, dtype=torch.double), n / yy
    for _ in range(200):
        post = beta * lam[:, None] + alpha
        m = beta * z / post
        used = (beta * lam[:, None] / post).sum(0)
        miss = (yy - 2 * (m * z).sum(0) + (lam[:, None] * m * m).sum(0)).clamp(min=1e-9)
        alpha, beta = used / (m * m).sum(0), (n - used) / miss
    return U, m, alpha, beta, lam, used


@torch.no_grad()
def main():
    configure_runtime()
    K = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location=dev, weights_only=False)
    net, J, out, kept = make_mlp(23, (512, 512), 18, zero_last=True).to(dev), len(K["lives"]), [], []
    for j, name in enumerate(K["lives"]):
        c = torch.load(f"{HOME}/{name}/ckpt_ep49.pt", map_location=dev, weights_only=False)
        r = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        S, A, R, N = (r[k].float().to(dev) for k in ("S", "A", "R", "Sn"))
        actor = ActorNet(17, 6, c["args"]["act_width"]).to(dev)
        actor.load_state_dict(c["actor"])
        p = {k: v[j] for k, v in K["body"].items()}
        x = ((S - c["obs_mean"]) / c["obs_std"]).clamp(-10, 10)
        y = (torch.cat((N - S, R[:, None]), 1) - K["y0"][j]) / K["y1"][j]
        rule = actor(S, c["obs_mean"], c["obs_std"])
        hid = lambda a: functional_call(net[:-1], ({k: v for k, v in p.items() if not k.startswith("6.")}, {}), (torch.cat((x, a), 1),)).double()
        say = lambda f: f @ p["6.weight"].mT.double() + p["6.bias"].double()
        F, G = hid(A), hid(rule)
        miss, other = (say(F) - y).square(), (say(G) - y).square()
        X = torch.cat((x, A, torch.ones_like(x[:, :1])), 1).double()
        flat = (X @ torch.linalg.lstsq(X[:ROWS], y[:ROWS].double()).solution - y).square()
        F1 = torch.cat((F, torch.ones_like(F[:, :1])), 1)
        U, m, alpha, beta, lam, used = belief(F1[:ROWS].mT @ F1[:ROWS], F1[:ROWS].mT @ y[:ROWS].double(), y[:ROWS].double().square().sum(0), ROWS)
        H = F1 @ U
        var = 1 / beta + H.square() @ (1 / (beta * lam[:, None] + alpha))
        sure = (H @ m - y).square() / var
        cells = []
        for a, b in SPANS.values():
            t = slice(a * 1000, b * 1000)
            two = lambda e: [e[t][:, :17].mean().item(), e[t][:, 17].mean().item()]
            cells.append([*two(miss), *two(flat), *two(other), *two(sure), *two((1 / beta).expand_as(var) / var), (A[t] - rule[t]).square().mean().sqrt().item()])
        out.append(cells)
        kept.append([alpha.log10().median().item(), beta[:17].median().item() ** -.5, beta[17].item() ** -.5, used.median().item()])
    X = np.array(out)
    np.savez(f"{HOME}/body_far_ahead_{sys.argv[1]}.npz", X=X)
    print(f"{sys.argv[1]}, {J} lives; belief, medians: log10 precision, noise steps, noise pay, weights settled of 513: {np.round(np.median(kept, 0), 3)}")
    med = lambda v: f"{v.mean():6.3f} ({np.median(v):.3f}, most {v.max():.3f})"
    for s, name in enumerate(SPANS):
        z = X[:, s]
        for i, what in enumerate(("steps", "pay")):
            print(f"  {name:13s} {what:5s} left {med(z[:, i])} | linear {med(z[:, 2 + i])} | act {med(1 - z[:, i] / z[:, 4 + i])} | sure {med(z[:, 6 + i])} | noise share of foretold variance {z[:, 8 + i].mean():.2f}" + (f" | act off the rule {z[:, 10].mean():.2f}" if i == 0 else ""))


main()
