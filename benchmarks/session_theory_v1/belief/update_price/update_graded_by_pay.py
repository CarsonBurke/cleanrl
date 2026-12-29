"""Is the change the shared rule makes nearer the truth than the slope it is made from?

graded_by_pay.py grades the critic's slope place by place, and in natural lives finds a tenth of it true.  But the rule
is one net: what it can issue is the slope's projection on the changes its weights allow, and misses that differ from
place to place drop out of that (Astra: g = (1, 1), slope read (4, -2), one shared act: the read scores below nothing
and the update is exact).  So here the change itself is graded.  For each critic a copy of the rule of 49 is taught, on
the last ROWS rows of the life's own tape, to move its commands by c times the critic's slope there (c for an rms of
MOVE), which makes a field u(s) = m'(s) - m(s) with nothing seen of the grading episodes.  On EPS real episodes of the rule of 49
  real = E u.Y,  claimed = E u.w,  Y the raw score of the act times the real pay to come, w the critic's slope,
both for a unit of rms of u.  Real over claimed is 1 for a calibrated update.  Beside it the same for the slope itself
(E w.Y over |w|^2, a unit of its rms).
Guesses fixed before running (lead, 28 Dec), natural lives, saved critic, ratio of the medians: the update's is over
twice the slope's own (60%); it is over .5 (35%).  Old lives: update's between .7 and 1.4 (50%).
Second form: the first (jobs 49754, 49755) taught the net's raw outputs towards commands cut to the motors' range, which
drags every output past a limit back to it, whatever the critic says; that common drift was most of u (cosine with the
slope .1, the same real gain for all four critics).  Now an output is asked for its change only.  The cosine of u with
the asked change on the tape and its size are printed, and slopes are read at all ages.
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

HOME, SIG, EPS, dev = "/var/tmp/oab/lead", .1, 512, torch.device("cuda")
ROWS, MOVE, STEPS, SOME = 10000, .02, 3000, 64  # SOME: episodes on which slopes are read, all give Y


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
    half, left = torch.arange(EPS, device=dev) % 2, torch.empty_like(G)
    more = lambda t, on: torch.cat((norm(S[t])[:, on], torch.ones(J, int(on.sum()), 1, device=dev)), 2).double()
    for h in (0, 1):
        there, here = half != h, half == h
        age = G[:, :, there].mean(2, True)
        xx, xy = torch.zeros(J, 18, 18, device=dev, dtype=torch.double), torch.zeros(J, 18, 1, device=dev, dtype=torch.double)
        for t in range(1000):
            x = more(t, there)
            xx += x.mT @ x
            xy += x.mT @ (G[t][:, there] - age[t])[..., None]
        k = torch.linalg.solve(xx + 1e-3 * 500 * EPS * torch.eye(18, device=dev, dtype=torch.double), xy)
        for t in range(1000):
            left[t][:, here] = G[t][:, here] - age[t] - (more(t, here) @ k)[..., 0]
    left = left.float()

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

    names = {"saved": "saved", "tape": "tape", "24a": "24", "24b": "24", "new1": "scratch", "new2": "scratch"}
    tape = torch.stack([torch.load(f"{HOME}/{n}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)["S"][int(c["step"]) - ROWS : int(c["step"])].float() for n, c in zip(K["lives"], C)]).to(dev)
    noise = lambda x: SIG * torch.randn(J, x.shape[1], 6, device=dev, generator=gen)
    stand, lane = rule(norm(tape)), torch.arange(J, device=dev)[:, None]
    far = vmap(torch.func.grad(lambda p, x, y: (functional_call(one, (p, {}), (x,)) - y).square().sum(1).mean()))
    moved, factor, rule_of = {}, {}, lambda W, x: call(W, x).clamp(-1, 1)
    for k in names:
        g = torch.cat([sum(reading(minds[k], x, noise(x), 0) for _ in range(4)) / 4 for x in tape.split(500, 1)], 1)
        c = MOVE / g.square().mean((1, 2), True).sqrt()
        aim = (stand + c * g).clamp(-1, 1)
        ask = aim - stand
        aim = call(P, norm(tape)) + ask  # a command held by a limit is asked for nothing
        W = {n: v.clone() for n, v in P.items()}
        M1, M2 = ({n: torch.zeros_like(v) for n, v in W.items()} for _ in range(2))
        for t in range(1, STEPS + 1):
            at = torch.randint(ROWS, (J, 512), device=dev, generator=gen)
            d, lr = far(W, norm(tape[lane, at]), aim[lane, at]), 1e-4 * (1 - (t - 1) / STEPS)
            for n, v in d.items():
                M1[n].lerp_(v, .1)
                M2[n].lerp_(v * v, .001)
                W[n] -= lr * (M1[n] / (1 - .9 ** t)) / ((M2[n] / (1 - .999 ** t)).sqrt() + 1e-8)
        moved[k] = W
        got = rule_of(W, norm(tape)) - stand
        dot, a2, g2 = (y.sum((1, 2)) for y in (got * ask, ask * ask, got * got))
        factor[k] = np.stack([q.cpu().numpy() for q in (dot / a2, dot / (a2 * g2).sqrt(), (g2 / a2).sqrt())])  # share of the asked change it makes
    real, claim, size = (np.zeros((len(names), J, EPS)) for _ in range(3))
    own_real, own_size, claim_n = (np.zeros((len(names), J)) for _ in range(3))
    for t in range(1000):
        x, y = norm(S[t]), Z[t] * left[t][..., None] / SIG
        m = rule(x)
        some = slice(t % 4 * SOME // 4, (t % 4 + 1) * SOME // 4)
        zs = [noise(S[t][:, some]) for _ in range(2)]
        for i, k in enumerate(names):
            u = rule_of(moved[k], x) - m
            real[i] += (u * y).mean(2).cpu().numpy() / 1000
            size[i] += u.square().mean(2).cpu().numpy() / 1000
            a, b = (reading(minds[k], S[t][:, some], z, 0) for z in zs)
            claim_n[i] += (u[:, some] * (a + b) / 2).mean((1, 2)).cpu().numpy() / 1000
            own_real[i] += ((a + b) / 2 * y[:, some]).mean((1, 2)).cpu().numpy() / 1000
            own_size[i] += (a * b).mean((1, 2)).cpu().numpy() / 1000
    say = lambda x: f"{x.mean():7.2f} ± {x.std(ddof=1) / len(x) ** .5:5.2f} (median {np.median(x):6.2f}, up {(x > 0).sum()}/{len(x)})"
    print(f"{sys.argv[1]}, {J} lives, {EPS} real episodes each, pay {G[0].mean():.0f}; slopes a joint for a unit of rms of the field")
    for who in dict.fromkeys(names.values()):
        i = [j for j, k in enumerate(names.values()) if k == who]
        rms = np.sqrt(size[i].mean(2))
        re, cl = (real[i].mean(2) / rms).mean(0), (claim_n[i] / rms).mean(0)
        se = np.median(real[i].std(2, ddof=1) / rms) / EPS ** .5
        o = np.sqrt(np.maximum(own_size[i], 1e-9))
        ore, ocl = (own_real[i] / o).mean(0), o.mean(0)
        print(f"   {who:8s} UPDATE on the tape: part of the ask, cosine, size {np.median(np.concatenate([factor[k] for k in names if names[k] == who], 1), 1).round(2)}; real {say(re)} [± {se:.2f} a life], claimed {say(cl)}, ratio of medians {np.median(re) / np.median(cl):+.2f}, median of ratios {np.median(re / cl):+.2f}")
        print(f"            SLOPE  real {say(ore)}, claimed {say(ocl)}, ratio of medians {np.median(ore) / np.median(ocl):+.2f}")


if __name__ == "__main__":
    main()
