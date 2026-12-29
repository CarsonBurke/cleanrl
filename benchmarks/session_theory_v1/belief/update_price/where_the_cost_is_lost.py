"""One far act costs some ten times what the critic says (worth_of_one_far_act.py).  Where is the cost lost?

The same real episodes: the first, the second or neither of two marks has its act drawn evenly from the motor box, the
rule goes on alone.  For k turns after a mark the claim is the pay that came in those k turns and then the critic at the
place reached; k = 1 is the lived claim, k to the end is the pay itself.  Far less rule's own act, each less a line in
place, turn, turn squared and claimed worth from the other half of the episodes.  The k at which the claim comes up to
the real cost says after which turn the critic knows.
Down: the trunk's pitch beyond 1.5 either way AFTER = 100 turns past the mark.  How much oftener is that after a far act, and how
much of the cost is it?  At those places and at the upright ones: real pay from there to the end, less the upright
ones' at like age, against the critic's difference; and the same by turns left, which the critic is not told.
The gap taken apart exactly (Astra): with h the critic's mean worth of a place, C = r_0 + g h(s_1), G_g the pay at the
critic's own gamma g to the end H turns on, G = C + (G - G_g) - g^H h(s_H) + (G_g + g^H h(s_H) - C): what the discount
leaves out, what the critic claims beyond the end, and the critic's one-turn misses along the walk.
Guesses fixed before running (lead, 28 Dec), natural lives, saved critic: down oftener by over .02 (70%); the marks then
down hold over half of the real cost (65%); the claim at k = 100 still under half of the real cost (65%); the critic's
difference down less upright under half the real one (75%).
The simulator only lives episodes; none of this is a method.  Argument: natural or old.
"""
import os
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME, SIG, EPS, ROUNDS, AFTER, KS, dev = "/var/tmp/oab/lead", .1, 256, 4, 100, (1, 3, 10, 30, 100, 300), torch.device("cuda")


@torch.no_grad()
def main():
    configure_runtime()
    K = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location=dev, weights_only=False)
    minds, J = dict(zip(K["critics"], K["minds"])), len(K["lives"])
    C = [torch.load(f"{HOME}/{n}/ckpt_ep49.pt", map_location=dev, weights_only=False) for n in K["lives"]]
    nets = []
    for c in C:
        a = ActorNet(17, 6, 128).to(dev)
        a.load_state_dict(c["actor"])
        nets.append(a.net)
    P, one = stack_module_state(nets)[0], nets[0]
    oneq = WorthNet(17, 6, C[0]["args"]["q_width"]).to(dev).net
    call, worth = (vmap(lambda p, x, n=n: functional_call(n, (p, {}), (x,))) for n in (one, oneq))
    om, sd = (torch.stack([c[k].float() for c in C])[:, None] for k in ("obs_mean", "obs_std"))
    disc = torch.tensor([c["args"].get("gamma") or 1.0 for c in C], device=dev)[:, None]
    norm = lambda s: ((s - om) / sd).clamp(-10, 10)
    rule = lambda n: call(P, n).clamp(-1, 1)
    gen = torch.Generator(device=dev).manual_seed(321)

    kept = [[] for _ in range(8)]  # coin, turn, pay from there on, place at the mark, pay in the k turns, place after them, pay on at the critic's gamma, last place
    env = make_mujoco_vector_env("HalfCheetah-v4", J * EPS, num_threads=8)
    every, two, ks = torch.arange(J * EPS, device=dev)[:, None], torch.arange(2, device=dev), torch.tensor(KS, device=dev)
    for r in range(ROUNDS):
        o = env.reset(seed=[700000 + r * J * EPS + e for e in range(J * EPS)])[0]
        when = torch.randint(50, 450, (J * EPS, 1), device=dev, generator=gen) + 450 * two
        coin = torch.randint(0, 3, (J * EPS, 1), device=dev, generator=gen) == two
        box = torch.rand(J * EPS, 6, device=dev, generator=gen) * 2 - 1
        pay, P1 = torch.empty(1000, J * EPS, device=dev), torch.empty(1001, J * EPS, 17, device=dev)
        for t in range(1000):
            s = P1[t] = torch.from_numpy(np.asarray(o, np.float32)).to(dev)
            a = (rule(norm(s.view(J, EPS, 17))) + SIG * torch.randn(J, EPS, 6, device=dev, generator=gen)).clamp(-1, 1).flatten(0, 1)
            a = torch.where(((when == t) & coin).any(1, keepdim=True), box, a)
            o, p, _, _, info = env.step(a.cpu().numpy())
            pay[t] = torch.from_numpy(np.asarray(p, np.float32)).to(dev)
        G = torch.cat((pay.double().flip(0).cumsum(0).flip(0), torch.zeros(1, J * EPS, device=dev)))
        P1[1000] = torch.from_numpy(np.stack(info["final_observation"]).astype(np.float32)).to(dev)
        g, own = disc.expand(-1, EPS).flatten().double(), pay.double()
        for t in range(998, -1, -1):
            own[t] += g * own[t + 1]
        to = when[..., None] + ks
        past = to >= 1000  # nothing is left then: the claim is the pay
        g0, g1 = G[when, every], G[to.clamp(max=1000), every[..., None]]
        for k, v in zip(kept, (coin, when, g0, P1[when, every], g0[..., None] - g1, torch.where(past[..., None], torch.nan, P1[to.clamp(max=999), every[..., None]]), own[when, every], P1[1000][:, None].expand(-1, 2, -1))):
            k.append(v.view(J, EPS, 2, *v.shape[2:]))
    env.close()
    far, turn, G, S, came, to, Gown, last = (torch.cat(k, 1).flatten(1, 2) for k in kept)
    M = S.shape[1]
    ep = torch.arange(M, device=dev) // 2
    keep = ~far.view(J, -1, 2).flip(2).flatten(1)  # the other mark was the rule's
    f, u = (far & keep).double(), (~far & keep).double()

    def settled(W, n1):
        """The critic at the rule's act there, over the act noise."""
        m, z = rule(n1), [SIG * torch.randn(*n1.shape[:2], 6, device=dev, generator=gen) for _ in range(4)]
        return sum(worth(W, torch.cat((n1, (m + w * q).clamp(-1, 1)), 2))[..., 0] for q in z for w in (1, -1)) / 8

    ave = lambda x, w: (x * w).sum(-1) / w.sum(-1)
    say = lambda x: f"{np.mean(x):8.2f} ± {np.std(x, ddof=1) / len(x) ** .5:5.2f} (median {np.median(x):7.2f})"
    i100 = KS.index(AFTER)
    there = to[:, :, i100]
    ends = there.isnan().any(-1)
    down = (there[..., 1].abs() > 1.5) & ~ends
    print(f"{sys.argv[1]}, {J} lives, {M // 2} episodes each")
    for mind in ("saved", "tape"):
        W = minds[mind]
        V = settled(W, norm(S))
        X = torch.cat((norm(S), torch.stack((torch.ones_like(V), turn / 1e3, (turn / 1e3) ** 2, V / 1e3, far.float()), 2)), 2).double()

        def less(y):
            """y less a line in what was known before the act, from the other half of the episodes; the act's part left in."""
            out = torch.empty_like(y)
            for h in (0, 1):
                a, b = ep % 2 != h, ep % 2 == h
                x, q = X[:, a], keep[:, a, None] * X[:, a]
                k = torch.linalg.solve(q.mT @ x + 1e-3 * torch.eye(x.shape[2], device=dev, dtype=x.dtype), q.mT @ y[:, a, None])[..., 0]
                k[:, -1] = 0
                out[:, b] = y[:, b] - (X[:, b] @ k[..., None])[..., 0]
            return out

        cost = lambda y: (ave(less(y), f) - ave(less(y), u)).cpu().numpy()
        at = [settled(W, norm(to[:, :, i].nan_to_num())).double() * ~to[:, :, i].isnan().any(-1) for i in range(len(KS))]
        real = cost(G)
        print(f" critic: {mind}; far act less the rule's: real {say(real)}")
        for i, k in enumerate(KS):
            c = cost(came[:, :, i] + at[i])
            print(f"   after {k:3d} turns: pay so far {say(cost(came[:, :, i]))} | with the critic from there {say(c)} | of the real cost, lives together {c.sum() / real.sum():+.2f}")
        one_g = np.array([(c["args"].get("gamma") or 1.0) == 1 for c in C])
        C1, end = came[:, :, 0] + disc.double() * at[0], disc.double() ** (1000 - turn) * settled(W, norm(last)).double()
        split = {"claimed after the first landing": C1, "left out by the discount": G - Gown, "claimed beyond the end, taken off": -end, "misses along the walk": Gown + end - C1}
        split = {k: cost(v) for k, v in split.items()}
        for name, w in (("gamma 1", one_g), ("gamma below 1", ~one_g)):
            if w.sum() > 1:
                print(f"   {name}, {w.sum()} lives: real {say(real[w])} = " + " | ".join(f"{k} {say(v[w])}" for k, v in split.items()))
        Y = less(G)
        d = down.double()
        pf, pu = ave(d, f).cpu().numpy(), ave(d, u).cpu().numpy()
        part = ((Y - ave(Y, u)[:, None]) * d * f).sum(1).cpu().numpy() / f.sum(1).cpu().numpy() - ((Y - ave(Y, u)[:, None]) * d * u).sum(1).cpu().numpy() / u.sum(1).cpu().numpy()
        print(f"   down {AFTER} turns on: after a far act {pf.mean():.3f}, after the rule's own {pu.mean():.3f}; those marks hold {part.mean():+.1f} of {real.mean():+.1f}")
        rest = G - came[:, :, i100]
        for lo, hi in ((0, 900), (0, 300), (300, 600), (600, 900)):
            left = 900 - turn
            w = keep & ~ends & (left > lo) & (left <= hi)
            a, b = (w & down).double(), (w & ~down).double()
            ok = (a.sum(1) >= 5).cpu().numpy()
            if not ok.any():
                continue
            rate = ave(rest / left.clamp(min=1), b)[:, None] * left  # like age: upright pay a turn times the turns left
            r1 = (ave(rest - rate, a) - ave(rest - rate, b)).cpu().numpy()[ok]
            c1 = (ave(at[i100], a) - ave(at[i100], b)).cpu().numpy()[ok]
            print(f"   {lo:3d} to {hi} turns left: down less upright, {ok.sum()} lives, {int(a.sum())} places: real {say(r1)} | critic {say(c1)} | ratio of sums {c1.sum() / r1.sum():.2f}")
    n, spells, share = [], [], []
    for name, c in zip(K["lives"], C):
        th = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)["S"][: int(c["step"]), 1].abs() > 1.5
        share.append(th.float().mean().item())
        e = th[: len(th) // 1000 * 1000].view(-1, 1000)
        n.append(e.any(1).float().sum().item())
        spells.append(e[-20:].float().mean().item())
    print(f" in the life's own rows: share down, median {np.median(share):.3f}; episodes with any, of 50, median {np.median(n):.0f}; share down in the last 20 episodes {np.median(spells):.4f}")


if __name__ == "__main__":
    main()
