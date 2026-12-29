"""Which reading of the slope in the act is nearest the truth, graded by real pay and by no critic?

Astra's test.  Under a held rule with act noise sigma Z, Y = (Z/sigma)(G - b), G the real pay to the end and b fixed
before the act, has mean g(s), the true smoothed slope of the act.  So for any reading w(s) made without these episodes
  E[2 w.Y - |w|^2] = E|g|^2 - E|g - w|^2,
how much nearer the truth w is than no slope at all; no critic is taken for true and g itself is never estimated.  The
difference of two readings' scores is the difference of their squared errors.  A reading made of the same old rows that
scores over the saved critic's shows that those rows were not read as well as they could be; a tie shows nothing.
Readings, all by critics saved by how_unsure_of_the_act.py (rule of episode 49, EPS real episodes a life):
  from the life's rows   saved; tape (10,000 lessons more); halves (mean of the two taught on alternate episodes);
                         tape, act (slope of the critic in its own act, no body)
  from new rows          24 (mean of two critics with 24 new episodes each); scratch (the same rows, from nothing)
Are the taught-on critics to be trusted themselves (Astra)?  With d1, d2 the changes of slope from the saved one by two
sets of new episodes, C = E d1.d2, L = E|d1 - d2|^2/2 and A the score of their mean less the saved one's: were each the
best reading of its own rows, A = C + 3L/2, whether or not the saved one is right.  Each is off by what it could have
known by at least (A - C - 3L/2)^2 / 4(C + L).  For scratch the same, against the saved one.
|w|^2 is taken as a product under separate draws of the act noise.  Beside each score, the one factor on w that would
serve it best over the other lives, and the score with it.  All joints, a joint's mean.
Guesses fixed before running (lead, 28 Dec), median natural life: saved scores above 0 (50%); halves over tape (65%);
24 over saved (65%); scratch over 24 (60%); tape over tape, act (60%);
for the 24s A falls short of C + 3L/2 (80%).
The simulator only measures; none of this is a method.  Argument: natural or old.
"""
import os
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet, make_mlp  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME, SIG, EPS, dev = "/var/tmp/oab/lead", .1, 128, torch.device("cuda")


@torch.no_grad()
def main():
    configure_runtime()
    K = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location=dev, weights_only=False)
    minds, F, y0, y1, J = dict(zip(K["critics"], K["minds"])), K["body"], K["y0"], K["y1"], len(K["lives"])
    C = [torch.load(f"{HOME}/{n}/ckpt_ep49.pt", map_location=dev, weights_only=False) for n in K["lives"]]
    nets = []
    for c in C:
        a = ActorNet(17, 6, 128).to(dev)
        a.load_state_dict(c["actor"])
        nets.append(a.net)
    P, one = stack_module_state(nets)[0], nets[0]
    oneq, oneb = WorthNet(17, 6, C[0]["args"]["q_width"]).to(dev).net, make_mlp(23, (512, 512), 18, zero_last=True).to(dev)
    call, worth, says = (vmap(lambda p, x, n=n: functional_call(n, (p, {}), (x,))) for n in (one, oneq, oneb))
    om, sd = (torch.stack([c[k].float() for c in C])[:, None] for k in ("obs_mean", "obs_std"))
    disc = torch.tensor([c["args"].get("gamma") or 1.0 for c in C], device=dev)[:, None]
    norm = lambda s: ((s - om) / sd).clamp(-10, 10)
    rule = lambda x: call(P, x).clamp(-1, 1)

    env = make_mujoco_vector_env("HalfCheetah-v4", J * EPS, num_threads=8)
    o = env.reset(seed=[90000 + e for e in range(J * EPS)])[0]
    gen = torch.Generator(device=dev).manual_seed(123)
    S, Z, R = torch.empty(1000, J, EPS, 17, device=dev), torch.empty(1000, J, EPS, 6, device=dev), torch.empty(1000, J, EPS, device=dev)
    for t in range(1000):
        S[t] = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J, EPS, 17)
        Z[t] = torch.randn(J, EPS, 6, device=dev, generator=gen)
        o, pay, _, _, _ = env.step((rule(norm(S[t])) + SIG * Z[t]).clamp(-1, 1).flatten(0, 1).cpu().numpy())
        R[t] = torch.from_numpy(np.asarray(pay, np.float32)).to(dev).view(J, EPS)
    env.close()
    G = R.double().flip(0).cumsum(0).flip(0)
    # less what the turn and its place tell already: a mean by turn and a line, both of the other half of the episodes only
    X = torch.cat((torch.stack([norm(S[t]) for t in range(1000)]), torch.ones(1000, J, EPS, 1, device=dev)), 3).double()
    half, left, flat = torch.arange(EPS, device=dev) % 2, torch.empty_like(G), lambda y: y.transpose(0, 1).flatten(1, 2)
    for h in (0, 1):
        there, here = half != h, half == h
        age = G[:, :, there].mean(2, True)
        x, y = flat(X[:, :, there]), flat(G[:, :, there] - age)
        k = torch.linalg.solve(x.mT @ x + 1e-3 * x.shape[1] * torch.eye(18, device=dev, dtype=x.dtype), x.mT @ y[..., None])
        left[:, :, here] = G[:, :, here] - age - (flat(X[:, :, here]) @ k)[..., 0].view(J, 1000, -1).transpose(0, 1)
    Y = (Z * left.float()[..., None] / SIG)

    def reading(W, x, z, own):
        """Slope of the smoothed gain in the command: through the learnt body, or of the critic in its own act."""
        e1 = z.roll(1, 1)
        n0 = norm(x)
        with torch.enable_grad():
            u = rule(n0).detach().requires_grad_()
            to = 0
            for w in (1, -1):
                v = (u + w * z).clamp(-1, 1)
                if own:
                    to = to + worth(W, torch.cat((n0, v), 2))[..., 0] / 2
                    continue
                y = says(F, torch.cat((n0, v), 2)) * y1 + y0
                n1 = norm(x + y[..., :17])
                m1 = rule(n1)
                to = to + (y[..., 17] + disc * sum(worth(W, torch.cat((n1, (m1 + q).clamp(-1, 1)), 2))[..., 0] for q in (e1, -e1)) / 2) / 2
            return torch.autograd.grad(to.sum(), u)[0]

    mixes = {"saved": (("saved",), 0), "tape": (("tape",), 0), "halves": (("odd", "even"), 0), "tape, act": (("tape",), 1),
             "24": (("24a", "24b"), 0), "scratch": (("new1", "new2"), 0)}
    names, pairs = list(mixes), {"24": ("24a", "24b"), "scratch": ("new1", "new2")}
    CL = np.zeros((2, 2, J))
    A, N = np.zeros((len(names), J, EPS)), np.zeros((len(names), J, EPS))  # w.Y and |w|^2 by episode, a joint's mean
    for t in range(0, 1000, 5):
        x = S[t : t + 5].transpose(0, 1).flatten(1, 2)
        y = Y[t : t + 5].transpose(0, 1).flatten(1, 2)
        zs = [SIG * torch.randn(J, x.shape[1], 6, device=dev, generator=gen) for _ in range(2)]
        got = {(c, own): [reading(minds[c], x, z, own) for z in zs] for who, own in mixes.values() for c in who}
        for i, two in enumerate(pairs.values()):
            (p1, p2), (q1, q2) = ([got[c, 0][k] - got["saved", 0][k] for k in (0, 1)] for c in two)
            CL[i, 0] += ((p1 * q2 + p2 * q1) / 2).mean((1, 2)).cpu().numpy() / 200
            CL[i, 1] += ((p1 - q1) * (p2 - q2) / 2).mean((1, 2)).cpu().numpy() / 200
        for i, (who, own) in enumerate(mixes.values()):
            a, b = (sum(got[c, own][k] for c in who) / len(who) for k in (0, 1))
            A[i] += ((a + b) / 2 * y).mean(2).view(J, 5, EPS).sum(1).cpu().numpy() / 1000
            N[i] += (a * b).mean(2).view(J, 5, EPS).sum(1).cpu().numpy() / 1000
    score = 2 * A - N
    say = lambda x: f"{x.mean():8.2f} ± {x.std(ddof=1) / len(x) ** .5:6.2f} (median {np.median(x):6.2f}, up {(x > 0).sum()}/{len(x)})"
    L, size = score.mean(2), N.mean(2)
    print(f"{sys.argv[1]}, {J} lives, {EPS} real episodes each, pay {G[0].mean():.0f}; spread of the pay to come less its baseline {left.std((0, 2)).median():.0f} (median life)")
    print("score: how much nearer the true slope than no slope, squares a joint; ± over lives; [error within the median life, by episodes]")
    print("   lives:", " ".join(f"{k:>7s}" for k in names))
    for j in range(J):
        print(f"   {j:5d}: " + " ".join(f"{v:7.1f}" for v in L[:, j]) + f" | ± {score[1, j].std(ddof=1) / EPS ** .5:.1f}")
    for i, k in enumerate(names):
        c = np.array([np.median(np.delete(A[i].mean(1) / size[i], j)) for j in range(J)])
        fit = 2 * c * A[i].mean(1) - c ** 2 * size[i]
        print(f"   {k:10s} size² {np.median(size[i]):6.2f} | score {say(L[i])} [± {np.median(score[i].std(1, ddof=1)) / EPS ** .5:.2f}] | best factor, other lives {np.median(c):+.2f}: {say(fit)}")
    print("differences of scores (first nearer the truth if above 0)")
    for a, b in (("halves", "tape"), ("halves", "saved"), ("tape", "saved"), ("tape", "tape, act"), ("24", "saved"), ("24", "halves"), ("scratch", "24"), ("scratch", "halves")):
        d = score[names.index(a)] - score[names.index(b)]
        z = d.mean(1) / (d.std(1, ddof=1) / EPS ** .5)
        print(f"   {a:8s} less {b:10s} {say(d.mean(1))} | lives over 2 errors up {(z > 2).sum()}, down {(z < -2).sum()}")

    print("are the critics of new rows the best readings of them? then A = C + 3L/2")
    for (k, _), (c, l) in zip(pairs.items(), CL):
        a = L[names.index(k)] - L[0]
        print(f"   {k:8s} C {say(c)} | L {say(l)} | A {say(a)} | A - C - 3L/2 {say(a - c - 1.5 * l)}")
        q, d = (a + c + l / 2) / 2, c + l
        f = np.array([np.median(np.delete(q / d, j)) for j in range(J)])
        print(f"            one such critic, its change from the saved one times {np.median(f):+.2f} (best for the other lives), less the change whole: {say(2 * f * q - f * f * d - 2 * q + d)}; less no change: {say(2 * f * q - f * f * d)}")


if __name__ == "__main__":
    main()
