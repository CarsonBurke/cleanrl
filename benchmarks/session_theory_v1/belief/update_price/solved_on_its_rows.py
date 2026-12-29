"""Does a critic solved on the life's own rows price a fall, and one far act, as they are?

The saved critics say -140 of being down where it costs 700 to 3,400 (where_the_cost_is_lost.py), even in old lives with
falls in 15 of 50 episodes.  Two things may be at fault apart from few falls: the critic is not told the turns left, though the
life knows them, and one-turn lessons carry a cost of 4 a turn that lasts hundreds of turns only slowly.  Both go at
once here: the saved critic's last hidden layer gives the features f(s, a) (256), and the worth to the end of the
episode is Q = q_saved + rho left + b'x, no discount, nothing after the end, b solved in closed form on the 50,000 rows.
  x      `plain` (f, 1, left) or `aged` (f, 1, left, f left)
  solve  `td`    X'(X - gX) b = X'e, each row tested by its own features, gX the features at the place that came and the
                 rule's own act there (mean over act noise);
         `diff`  least squares of the one-turn misses, the row's own difference as direction, which is unbiased here
                 as the body has no luck of its own (Astra);
         `cross` the same with the noise of the mean over the next acts taken out: the products of rows are between two
                 halves of the draws, as a rare way of getting up can otherwise swamp the price (Astra);
         `pay`   least squares on the pay that really followed, by the rules of then.
Ridge towards the saved critic, its size by the held-out episodes' misses (4 folds; for `pay` the held-out pay; for `td`
the part of the held-out misses that its features tell, since that is what it sets to nought).
Graded on the marked real episodes of worth_of_one_far_act.py: the mean cost of a far act, act claimed and after its real
landing; the place-centred score of the act claims; down against upright 100 turns on, by turns left.
Guesses fixed before running (lead, 28 Dec).  Old lives: `aged diff` prices down over half as dear as it is (60%), the
far act after its landing over half (50%), median score above the saved critic's (55%).  Natural lives, which hardly ever
fell: the far act over .3 of its cost (35%).  Aged nearer than plain on down in old lives (65%); diff nearer than td (55%).
The simulator only grades.  Argument: natural or old.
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

HOME, SIG, EPS, ROUNDS, AFTER, ROWS, dev = "/var/tmp/oab/lead", .1, 256, 4, 100, 50000, torch.device("cuda")
RIDGE = tuple(10.0 ** k for k in range(-8, 3))


@torch.no_grad()
def main():
    configure_runtime()
    K = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location=dev, weights_only=False)
    W, J = K["minds"][list(K["critics"]).index("saved")], len(K["lives"])
    C = [torch.load(f"{HOME}/{n}/ckpt_ep49.pt", map_location=dev, weights_only=False) for n in K["lives"]]
    assert all(int(c["step"]) == ROWS for c in C)
    nets = []
    for c in C:
        a = ActorNet(17, 6, 128).to(dev)
        a.load_state_dict(c["actor"])
        nets.append(a.net)
    P, one = stack_module_state(nets)[0], nets[0]
    trunk = WorthNet(17, 6, C[0]["args"]["q_width"]).to(dev).net[:-1]
    body = {k: v for k, v in W.items() if not k.startswith("9.")}
    call, hidden = (vmap(lambda p, x, n=n: functional_call(n, (p, {}), (x,))) for n in (one, trunk))
    om, sd = (torch.stack([c[k].float() for c in C])[:, None] for k in ("obs_mean", "obs_std"))
    norm = lambda s: ((s - om) / sd).clamp(-10, 10)
    rule = lambda n: call(P, n).clamp(-1, 1)
    gen = torch.Generator(device=dev).manual_seed(321)

    def feats(s, a):
        return hidden(body, torch.cat((norm(s), a), 2))

    def home(s, draws=4):
        """Features at the rule's own act, over the act noise."""
        m, z = rule(norm(s)), [SIG * torch.randn(*s.shape[:2], 6, device=dev, generator=gen) for _ in range(draws // 2)]
        return sum(feats(s, (m + w * q).clamp(-1, 1)) for q in z for w in (1, -1)) / draws

    def wide(f, left):
        """(f, 1, left, f left); the plain form is its first 258."""
        left = left[..., None].double() / 1000
        return torch.cat((f.double(), torch.ones_like(left), left, f.double() * left), -1)

    # the life's rows
    rows = [torch.load(f"{HOME}/{n}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True) for n in K["lives"]]
    S, A, R, N = (torch.stack([r[k][:ROWS].float() for r in rows]).to(dev) for k in ("S", "A", "R", "Sn"))
    assert (S[:, 1:1000] - N[:, :999]).abs().max() < 1e-4
    turn = torch.arange(ROWS, device=dev) % 1000
    left = (1000 - turn).expand(J, -1)
    out, bias = W["9.weight"][:, 0].double(), W["9.bias"].double()
    F0 = torch.cat([feats(S[:, i : i + 5000], A[:, i : i + 5000]) for i in range(0, ROWS, 5000)], 1)
    Fa, Fb = (torch.cat([home(N[:, i : i + 5000], 16) for i in range(0, ROWS, 5000)], 1) for _ in range(2))
    F1 = (Fa + Fb) / 2
    more = (left > 1).double()
    rho = R[:, -10000:].double().mean(1, True)  # a turn's usual pay of late
    q = lambda f: (f.double() @ out[..., None])[..., 0] + bias
    q0, q1 = q(F0) + rho * left, (q(F1) + rho * (left - 1)) * more
    e = R.double() + q1 - q0
    G = R.double().view(J, -1, 1000).flip(2).cumsum(2).flip(2).flatten(1)
    fold = (torch.arange(ROWS, device=dev) // 1000) % 4
    solved, note, sizes = {}, [], torch.tensor(RIDGE, device=dev, dtype=torch.double)
    for form, d in (("plain", 258), ("aged", 514)):
        for how in ("td", "diff", "cross", "pay"):
            bs, miss, lams = [], [], []
            for j in range(J):  # a life at a time, to keep the memory small
                x, z = wide(F0[j], left[j])[:, :d], (wide(F1[j], left[j] - 1) * more[j, :, None])[:, :d]
                L, T, y = {"td": (x, x - z, e[j]), "diff": (x - z, x - z, e[j]), "cross": (x - z, x - z, e[j]), "pay": (x, x, G[j] - q0[j])}[how]
                parts = [(L[fold == i], T[fold == i], y[fold == i]) for i in range(4)]
                M, v = torch.stack([a.mT @ b for a, b, _ in parts]), torch.stack([a.mT @ c for a, _, c in parts])
                if how == "cross":  # what the halves differ by, a quarter of its square a row, is the noise of the mean
                    h = (wide(Fa[j] - Fb[j], left[j] - 1) * more[j, :, None])[:, :d]
                    h[:, 256:258] = 0  # the constant and the turns left are the same in both halves
                    dq = -((Fa[j] - Fb[j]).double() @ out[j]) * more[j]  # the halves' misses with the saved critic, first less second, sign turned
                    H = [(h[fold == i], dq[fold == i]) for i in range(4)]
                    M, v = M - torch.stack([a.mT @ a for a, _ in H]) / 4, v - torch.stack([a.mT @ b for a, b in H]) / 4
                ridge = sizes[:, None, None] * x.square().sum(0).diag_embed()
                m = torch.zeros(len(RIDGE), device=dev, dtype=torch.double)
                was = 0
                for i, (a, b, c) in enumerate(parts):
                    w = torch.linalg.solve(M.sum(0) - M[i] + ridge, (v.sum(0) - v[i])[None, :, None].expand(len(RIDGE), -1, 1))[..., 0]  # sizes, d
                    off = torch.cat((c[:, None], c[:, None] - b @ w.mT), 1)
                    if how == "td":  # its own yardstick: what of the held-out misses its features can tell
                        off = torch.linalg.cholesky(a.mT @ a + 1e-6 * x.square().sum(0).diag_embed()).inverse() @ (a.mT @ off)
                    if how == "cross":
                        a, b = H[i]
                        n = (b[:, None] - a @ torch.cat((torch.zeros_like(w[:1]), w)).mT).square().sum(0) / 4
                        n = off.square().sum(0) - n
                        off = torch.where(n > 0, n, torch.inf).sqrt()[None]  # nought or less: no fit but an unbounded solve
                    was, m = was + off[:, 0].square().sum(), m + off[:, 1:].square().sum(0)
                k = m.nan_to_num(torch.inf).argmin()
                bs.append(torch.linalg.solve(M.sum(0) + ridge[k], v.sum(0)))
                miss.append((m[k] / was).item())
                lams.append(np.log10(RIDGE[int(k)]))
            solved[f"{form} {how}"] = torch.stack(bs)
            note.append(f"   {form} {how:4s}: held-out miss, squared, of the saved critic's {np.median(miss):.3f} | ridge 1e{np.median(lams):+.0f} (median life)")
    down = S[..., 1].abs() > 1.5
    some = (down.sum(1) > 200).cpu().numpy()
    on = lambda w: ((e * w).sum(1) / w.sum(1).clamp(min=1)).cpu().numpy()[some]
    say = lambda x: f"{np.mean(x):8.1f} ± {np.std(x, ddof=1) / len(x) ** .5:5.1f} (median {np.median(x):7.1f})"
    print(f"{sys.argv[1]}, {J} lives; {some.sum()} with over 200 rows down\n on the life's own rows the saved critic's mean one-turn miss: down {say(on(down * more))}, upright {say(on(~down * more))}")
    print("\n".join(note), flush=True)
    del F0, F1, S, A, N
    torch.cuda.empty_cache()

    def worth(name, f, left):
        if name == "saved":
            return q(f)
        x = wide(f, left)
        b = solved[name]
        return q(f) + rho * left + (x[..., : b.shape[1]] @ b[..., None])[..., 0]

    kept = [[] for _ in range(8)]  # coin, far draw, turn, pay to the end, place, pay of the turn, landing, place AFTER turns on
    env = make_mujoco_vector_env("HalfCheetah-v4", J * EPS, num_threads=8)
    every, two = torch.arange(J * EPS, device=dev)[:, None], torch.arange(2, device=dev)
    for r in range(ROUNDS):
        o = env.reset(seed=[700000 + r * J * EPS + i for i in range(J * EPS)])[0]
        when = torch.randint(50, 450, (J * EPS, 1), device=dev, generator=gen) + 450 * two
        coin = torch.randint(0, 3, (J * EPS, 1), device=dev, generator=gen) == two
        box = torch.rand(J * EPS, 2, 6, device=dev, generator=gen) * 2 - 1
        pay, path = torch.empty(1000, J * EPS, device=dev), torch.empty(1000, J * EPS, 17, device=dev)
        for t in range(1000):
            s = path[t] = torch.from_numpy(np.asarray(o, np.float32)).to(dev)
            a = (rule(norm(s.view(J, EPS, 17))) + SIG * torch.randn(J, EPS, 6, device=dev, generator=gen)).clamp(-1, 1).flatten(0, 1)
            now = (when == t) & coin
            a = torch.where(now.any(1, keepdim=True), torch.where(now[:, :1], box[:, 0], box[:, 1]), a)
            o, p, _, _, _ = env.step(a.cpu().numpy())
            pay[t] = torch.from_numpy(np.asarray(p, np.float32)).to(dev)
        go = pay.double().flip(0).cumsum(0).flip(0)
        for k, v in zip(kept, (coin, box, when, go[when, every], path[when, every], pay[when, every], path[when + 1, every], path[(when + AFTER).clamp(max=999), every])):
            k.append(v.view(J, EPS, 2, *v.shape[2:]))
    env.close()
    far, box, turn, G, S, r0, S1, there = (torch.cat(k, 1).flatten(1, 2) for k in kept)
    M = S.shape[1]
    ep = torch.arange(M, device=dev) // 2
    keep = ~far.view(J, -1, 2).flip(2).flatten(1)
    f, u = (far & keep).double(), (~far & keep).double()
    ave = lambda x, w: (x * w).sum(-1) / w.sum(-1)
    left = 1000 - turn
    H0, H1, H2, B = home(S, 8), home(S1, 8), home(there, 8), feats(S, box)
    draws = [feats(S, torch.rand(J, M, 6, device=dev, generator=gen) * 2 - 1) for _ in range(32)]
    X = torch.cat((norm(S), torch.stack((torch.ones_like(G), left / 1e3, (left / 1e3) ** 2, q(H0) / 1e3, far.double()), 2)), 2).double()

    def less(y):
        """y less a line in what was known before the act, from the other half of the episodes; the act's part left in."""
        out = torch.empty_like(y)
        for h in (0, 1):
            a, b = ep % 2 != h, ep % 2 == h
            x, w = X[:, a], keep[:, a, None] * X[:, a]
            k = torch.linalg.solve(w.mT @ x + 1e-3 * torch.eye(x.shape[2], device=dev, dtype=x.dtype), w.mT @ y[:, a, None])[..., 0]
            k[:, -1] = 0
            out[:, b] = y[:, b] - (X[:, b] @ k[..., None])[..., 0]
        return out

    Yr = less(G)
    real = (ave(Yr, f) - ave(Yr, u)).cpu().numpy()
    Yf = Yr - ave(Yr, f)[:, None]
    print(f" mean far act less the rule's, real {say(real)}")
    later = left - AFTER
    fell, up = (there[..., 1].abs() > 1.5) & keep & (later > 0), (there[..., 1].abs() <= 1.5) & keep & (later > 0)
    # pay from there on is not kept apart: real gap of like age from the pay of the walk after the mark's first 100 turns is in where_the_cost_is_lost.py
    for name in ("saved", *solved):
        far_act = lambda f1: worth(name, f1, left)
        mid = sum(far_act(d) for d in draws) / len(draws)
        c = far_act(B) - mid
        level = ave(mid - far_act(H0), f).cpu().numpy()
        C1 = less(r0.double() + worth(name, H1, left - 1))
        landed = (ave(C1, f) - ave(C1, u)).cpu().numpy()
        xy, xx = ave(c * Yf, f).cpu().numpy(), ave(c * c, f).cpu().numpy()
        gap = []
        for lo, hi in ((0, 300), (300, 600), (600, 900)):
            a, b = (w & (later > lo) & (later <= hi) for w in (fell, up))
            ok = (a.sum(1) >= 5).cpu().numpy()
            h = worth(name, H2, later)
            rate = ave(h, b.double())[:, None] / ave(later.double(), b.double())[:, None] if name != "saved" else 0
            y = h - rate * later
            g = (ave(y, a.double()) - ave(y, b.double())).cpu().numpy()[ok]
            gap.append(f"{g.mean():.0f} ({np.median(g):.0f})")
        s = 2 * xy - xx
        print(f"  {name:10s} level by its act {say(level)} | after the landing {say(landed)} | score {say(s)} up {(s > 0).sum()}/{J}, factor {np.median(xy / xx):+.2f} | down less upright, 0-300, 300-600, 600-900 left, mean (median): {'; '.join(gap)}")


if __name__ == "__main__":
    main()
