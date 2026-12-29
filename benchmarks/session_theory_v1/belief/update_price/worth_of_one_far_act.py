"""Does a life's critic know what one act far from its rule's is worth, the rule going on after it?

The learnt body tells the landing of far acts (reach_of_small_acts.py).  Left open is the worth of where they land.
Real episodes of the saved rule (act noise .1), begun anew, no setting back.  Two turns of each are marked, u and u +
450, u even over 50..449; with even chances the first, the second or neither has its act drawn evenly from the whole
motor box in place of the rule's own noisy act.  A mark counts only if the other mark was left to the rule (Astra), so
every one is at a place the rule reached and the rule alone goes on after it.  Y is the pay
from that turn to the end less a line in place, turn, turn squared and the critic's worth of the rule there, fitted on
the other half of the episodes, which act it was included.  The act is drawn without regard to the place, so for any claim c(s, a)
made without these episodes and centred over evenly drawn acts at s,
  E[2 c Y - c^2] = E A^2 - E (A - c)^2,   A the act's true worth about the mean far act there,
and E[c Y] / E[c^2] is the factor that would serve the claim best; c^2 is a product under separate draws of the smoothing noise.  Claims, all with the critic whole (no slope):
  act      the critic at the far act itself
  body     the learnt body's pay and landing, then the critic at the rule's act there
  lived    the pay and landing that came, then the critic there; centred by the body's mean over acts, so its
           level at a place is not exactly centred and it is only read beside `body`
  pay      the learnt body's pay of the one turn alone
Level: what the mean far act costs against the rule's act, real and claimed.  By fifths of the claim against
the rule's act: claimed and real, the real one against turns left to the rule.
What each outcome would say: claims near true: what the lives lack is not the worth of one far act but of many in a
row, a rule that differs for long.  Claims poor with landings known: the critic past the landing is the lack already
one turn off the rule.
Second form (jobs after 49774; Astra): the fifths and the acts claimed above the rule were first set against all turns
left to the rule, though such claims are commoner at some places.  Now the unused far draw of a mark left to the rule is
labelled too, and far is set against rule within the label, cut points from the other half of the episodes.  And the
real cost is given again with each critic's own gamma, in lives of gamma 1 and below 1 apart.
Guesses fixed before running (lead, 28 Dec), median natural life: body's score above 0 (65%); its best factor in
.5 to 1.5 (45%); claimed level cost within a factor 2 of the real one (55%); the fifth claimed best is really no better
than the rule (85%); lived scores above body (60%).
The simulator only lives episodes; none of this is a method.  Argument: natural or old.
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

HOME, SIG, EPS, ROUNDS, DRAWS, dev = "/var/tmp/oab/lead", .1, 256, 4, 64, torch.device("cuda")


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
    rule = lambda n: call(P, n).clamp(-1, 1)
    gen = torch.Generator(device=dev).manual_seed(321)

    kept = [[] for _ in range(7)]  # place, far draw (used or not), coin, turn, pay from there on, pay of the turn and landing, pay on at the critic's gamma
    env = make_mujoco_vector_env("HalfCheetah-v4", J * EPS, num_threads=8)
    every, two = torch.arange(J * EPS, device=dev)[:, None], torch.arange(2, device=dev)
    for r in range(ROUNDS):
        o = env.reset(seed=[700000 + r * J * EPS + e for e in range(J * EPS)])[0]
        when = torch.randint(50, 450, (J * EPS, 1), device=dev, generator=gen) + 450 * two
        coin = torch.randint(0, 3, (J * EPS, 1), device=dev, generator=gen) == two
        box = torch.rand(J * EPS, 2, 6, device=dev, generator=gen) * 2 - 1
        at, to = (torch.zeros(J * EPS, 2, k, device=dev) for k in (17, 18))
        pay = torch.empty(1000, J * EPS, device=dev)
        for t in range(1000):
            s = torch.from_numpy(np.asarray(o, np.float32)).to(dev)
            a = (rule(norm(s.view(J, EPS, 17))) + SIG * torch.randn(J, EPS, 6, device=dev, generator=gen)).clamp(-1, 1).flatten(0, 1)
            now = when == t
            a = torch.where((now & coin)[..., None], box, a[:, None]).gather(1, now.long().argmax(1)[:, None, None].expand(-1, 1, 6))[:, 0]
            o, p, _, _, _ = env.step(a.cpu().numpy())
            pay[t] = torch.from_numpy(np.asarray(p, np.float32)).to(dev)
            n = torch.from_numpy(np.asarray(o, np.float32)).to(dev)
            at = torch.where(now[..., None], s[:, None], at)
            to = torch.where(now[..., None], torch.cat((n, pay[t][:, None]), 1)[:, None], to)
        G = pay.double().flip(0).cumsum(0).flip(0)[when, every]
        g, own = disc.expand(-1, EPS).flatten().double(), pay.double()
        for t in range(998, -1, -1):
            own[t] += g * own[t + 1]
        for k, v in zip(kept, (at, box, coin, when, G, to, own[when, every])):
            k.append(v.view(J, EPS, 2, *v.shape[2:]))
    env.close()
    S, A, far, turn, G, to, Gown = (torch.cat(k, 1).flatten(1, 2) for k in kept)  # lives, events, ...
    M = S.shape[1]
    ep = torch.arange(M, device=dev) // 2
    n0 = norm(S)
    keep = ~far.view(J, -1, 2).flip(2).flatten(1)  # the other mark was the rule's
    f, t = (far & keep).double(), (~far & keep).double()

    def settled(W, n1):
        """The critic at the rule's act there, over the act noise."""
        m, z = rule(n1), [SIG * torch.randn(*n1.shape[:2], 6, device=dev, generator=gen) for _ in range(4)]
        return sum(worth(W, torch.cat((n1, (m + w * q).clamp(-1, 1)), 2))[..., 0] for q in z for w in (1, -1)) / 8

    def claims(W, a):
        y = says(F, torch.cat((n0, a), 2)) * y1 + y0
        return torch.stack((worth(W, torch.cat((n0, a), 2))[..., 0], y[..., 17] + disc * settled(W, norm(S + y[..., :17])), y[..., 17]))

    names = ("act", "body", "lived", "pay")
    say = lambda x: f"{np.mean(x):8.2f} ± {np.std(x, ddof=1) / len(x) ** .5:5.2f} (median {np.median(x):7.2f}, up {(np.asarray(x) > 0).sum()}/{len(x)})"
    print(f"{sys.argv[1]}, {J} lives, {M // 2} real episodes and {M} marks each, pay of an episode so disturbed {G.mean():.0f} from the turn on")
    for mind in ("saved", "tape"):
        W = minds[mind]
        V = settled(W, n0)
        X = torch.cat((n0, torch.stack((torch.ones_like(V), turn / 1e3, (turn / 1e3) ** 2, V / 1e3, far.float()), 2)), 2).double()
        Y = torch.empty_like(G)
        for h in (0, 1):
            there, here = ep % 2 != h, ep % 2 == h
            x, y = X[:, there], G[:, there]
            q = keep[:, there, None] * x
            k = torch.linalg.solve(q.mT @ x + 1e-3 * torch.eye(x.shape[2], device=dev, dtype=x.dtype), q.mT @ y[..., None])[..., 0]
            k[:, -1] = 0  # the far act's own part is left in
            Y[:, here] = G[:, here] - (X[:, here] @ k[..., None])[..., 0]
        means = [sum(claims(W, torch.rand(J, M, 6, device=dev, generator=gen) * 2 - 1) for _ in range(DRAWS)) / DRAWS for _ in range(2)]
        usual = sum(claims(W, (rule(n0) + SIG * torch.randn(J, M, 6, device=dev, generator=gen)).clamp(-1, 1)) for _ in range(8)) / 8
        four = lambda m, lived: torch.stack((m[0], m[1], lived, m[2])).double()
        fulls = [four(claims(W, A), to[..., 17] + disc * settled(W, norm(to[..., :17]))) for _ in range(2)]
        mids, home = [four(m, m[1]) for m in means], four(usual, usual[1])
        full, mid = sum(fulls) / 2, sum(mids) / 2
        ave = lambda x, w: (x * w).sum(-1) / w.sum(-1)
        real = (ave(Y, f) - ave(Y, t)).cpu().numpy()
        err = ave((Y - ave(Y, f)[:, None]) ** 2, f).sqrt().median().item()
        Yf = Y - ave(Y, f)[:, None]
        print(f" critic: {mind}; spread of Y {err:.0f} (median life)\n  mean far act less the rule's, real {say(real)}; error within a life {err * (1 / f.sum(1) + 1 / t.sum(1)).sqrt().median().item():.0f}")
        for i, n in enumerate(names):
            c, cc = full[i] - mid[i], (fulls[0][i] - mids[0][i]) * (fulls[1][i] - mids[1][i])
            xy, xx = (ave(v, f).cpu().numpy() for v in (c * Yf, cc))
            one_e = (ave((2 * c * Yf - cc - ave(2 * c * Yf - cc, f)[:, None]) ** 2, f) / f.sum(1)).sqrt().median().item()
            level = ave(mid[i] - home[i], f).cpu().numpy()
            print(f"  {n:6s} claimed level {say(level)} | spread claimed {np.median(xx) ** .5:6.1f} | score {say(2 * xy - xx)} [± {one_e:.0f}] | best factor: median {np.median(xy / xx):+.2f}, all lives together {xy.sum() / xx.sum():+.2f}")
        cut = (ave(Gown, f) - ave(Gown, t)).cpu().numpy()
        for name, w in (("gamma 1", disc[:, 0] == 1), ("gamma below 1", disc[:, 0] < 1)):
            w = w.cpu().numpy()
            if w.sum() > 1:
                lev = ave(mid[1] - home[1], f).cpu().numpy()[w]
                print(f"  {name}, {w.sum()} lives: real {say(real[w])} | real at the critic's gamma {say(cut[w])} | claimed, body {say(lev)}")
        print("  far less rule at marks of like claim (its far draw against the rule's act), by fifths, worst to best: claimed / real, mean of lives (± over lives)")
        for i in (0, 1):
            d = full[i] - home[i]
            label = torch.empty_like(d, dtype=torch.long)
            for h in (0, 1):
                a, b = ep % 2 != h, ep % 2 == h
                cuts = torch.quantile(d[:, a], torch.tensor([.2, .4, .6, .8], device=dev, dtype=d.dtype), dim=1).mT.contiguous()
                label[:, b] = torch.searchsorted(cuts, d[:, b].contiguous())
            row = []
            for q in range(5):
                w = (label == q).double()
                g = (ave(Y, w * f) - ave(Y, w * t)).cpu().numpy()
                row.append(f"{ave(d, w).mean().item():+.0f} / {g.mean():+.0f} ± {g.std(ddof=1) / J ** .5:.0f}")
            up = (d > 0).double()
            nf, nt = (up * f).sum(1), (up * t).sum(1)
            ok = (nf >= 5) & (nt >= 5)
            g, v = (ave(Y, up * f) - ave(Y, up * t))[ok], ave((Y - ave(Y, f)[:, None]) ** 2, f)[ok]
            n = nf[ok] / nf[ok].sum()
            print(f"   {names[i]:5s} " + " | ".join(row) + f" || claimed above the rule: {nf.sum().item() / f.sum().item():.1%}; there, {ok.sum().item()} lives weighed by such acts, claimed {(ave(d, up * f)[ok] * n).sum().item():+.0f}, real {(g * n).sum().item():+.0f} ± {(n ** 2 * v * (1 / nf[ok] + 1 / nt[ok])).sum().sqrt().item():.0f}")


if __name__ == "__main__":
    main()
