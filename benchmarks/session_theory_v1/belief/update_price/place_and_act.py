"""One belief over the worth of places and of acts, read from a life's own rows: does it price a fall as it is?

The lives' critics lay the cost of being down on the acts lived (Neon).  Written apart, with A of mean nought under the
rule of now at every place, the rows of a body without luck say
    r_t = V(s_t, left) - V(s_(t+1), left - 1) + A(s_t, a_t, left) + error,   V = 0 at the end,
and for V, A and the errors Gaussian and apart at birth one conditioning gives both: V is then a fit of the pay that
followed, with the acts' parts adding up as errors along the way, and A a fit of the one-turn contrasts (Astra).  No
target is taught to itself, no next act is drawn, no weight between the two is set.  V is linear in (f, 1, left, f left), f the last
hidden layer of an untrained net of the place; A in (g, g left), g that of an untrained net of place and act less its
mean over the rule's acts (32 draws).  Three sizes (V, A, errors) by the likelihood of the rows alone, on a grid of factors 10,
the errors' in closed form.  `apart` that; `tied` the same with one untrained net of (place, act) for Q and no
parting, by differences (32 draws at the next place), sizes by the likelihood too: what the parting itself is worth.
How the belief splits a steady cost, exactly and whatever the pay (Astra): for the longest spell down of a life, u and w the
sums over its n rows of the place's and the act's design, N the posterior's precision, f = N^-1 (u + w): of a constant
over the spell u'f/n goes to the place, w'f/n to the acts, the rest to the errors.
Graded as solved_on_its_rows.py, on the same marked real episodes.
Guesses fixed before running (lead, 28 Dec), `apart`: down less upright within a factor 1.5 of the real cost at 300 to
900 left, natural (45%), old (50%); the mean far act over half its cost, natural (45%), old (40%); median place-centred
score above the saved critic's, natural (40%), old (45%); nearer than `tied` on down in both (65%).
The simulator only grades.  Argument: natural or old.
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

HOME, SIG, EPS, ROUNDS, AFTER, ROWS, dev = "/var/tmp/oab/lead", .1, 256, 4, 100, 50000, torch.device("cuda")
WIDTH, SIZES = 512, tuple(10.0 ** k for k in range(-5, 6))  # prior variance of a kind's part of a turn's pay, over the errors'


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
    torch.manual_seed(1)
    seen, both = (make_mlp(n, (WIDTH, WIDTH), 1).to(dev)[:-1] for n in (17, 23))  # as at birth, the same for every life

    def of_place(s, left):
        k = left[..., None].double() / 1000
        f = seen(norm(s)).double()
        return torch.cat((f, torch.ones_like(k), k, f * k), -1) * (left > 0)[..., None]

    def of_act(s, a, left, mean=None):
        k = left[..., None].double() / 1000
        g = both(torch.cat((norm(s), a), 2)).double()
        g = g if mean is None else g - mean
        return torch.cat((g, g * k), -1) * (left > 0)[..., None]

    def usual(s, draws=32):
        """The untrained features' mean over the rule's acts."""
        m, out = rule(norm(s)), 0
        for _ in range(draws // 2):
            z = SIG * torch.randn(*s.shape[:2], 6, device=dev, generator=gen)
            out = out + sum(both(torch.cat((norm(s), (m + w * z).clamp(-1, 1)), 2)).double() for w in (1, -1))
        return out / draws

    more = (left > 1).double()
    rho = R[:, -10000:].double().mean(1, True)
    q = lambda f: (f.double() @ out[..., None])[..., 0] + bias
    dV, dA, dQ = 2 * WIDTH + 2, 2 * WIDTH, 2 * WIDTH + 2
    grams = {"apart": torch.zeros(J, dV + dA + 1, dV + dA + 1, device=dev, dtype=torch.double), "tied": torch.zeros(J, dQ + 1, dQ + 1, device=dev, dtype=torch.double)}
    y = (R.double() - rho)[..., None]  # the turns left times the usual pay is the mean at birth
    lying, spell = (S[..., 1].abs() > 1.5).cpu().numpy(), np.zeros((J, ROWS), bool)
    for j in range(J):
        long, start = 0, None
        for ep0 in range(0, ROWS, 1000):
            edge = np.flatnonzero(np.diff(np.concatenate(([0], lying[j, ep0 : ep0 + 1000].astype(int), [0]))))
            for x0, x1 in zip(edge[::2], edge[1::2]):
                if x1 - x0 > long:
                    long, start = x1 - x0, ep0 + x0
        if long:
            spell[j, start : start + long] = True
    spell = torch.from_numpy(spell).to(dev)
    sums, turns = torch.zeros(J, dV + dA, device=dev, dtype=torch.double), spell.sum(1).cpu().numpy()
    for i in range(0, ROWS, 1250):
        w = slice(i, i + 1250)
        s, a, n, k = S[:, w], A[:, w], N[:, w], left[:, w]
        m0, m1 = usual(s), usual(n)
        V = of_place(s, k) - of_place(n, k - 1)
        g = both(torch.cat((norm(s), a), 2)).double()
        kk, k1 = k[..., None].double() / 1000, (k - 1)[..., None].double() / 1000
        go = (k > 1)[..., None]
        one1 = torch.ones_like(kk)
        whole = torch.cat((g, one1, kk, g * kk), 2) - torch.cat((m1, one1, k1, m1 * k1), 2) * go
        for name, x in (("apart", torch.cat((V, g - m0, (g - m0) * kk, y[:, w]), 2)), ("tied", torch.cat((whole, y[:, w]), 2))):
            grams[name] += x.mT @ x
            if name == "apart":
                sums += (x[..., :-1] * spell[:, w, None]).sum(1)
    solved, note, size = {}, [], torch.tensor(SIZES, device=dev, dtype=torch.double)
    for name, gram in grams.items():
        d = gram.shape[1] - 1
        kinds = [slice(0, dV), slice(dV, d)] if name == "apart" else [slice(0, d)]
        bs, picks, shares = [], [], []
        for j in range(J):
            M, v, yy = gram[j, :d, :d], gram[j, :d, d], gram[j, d, d]
            unit = [ROWS / M[k, k].diagonal().sum() for k in kinds]  # so that size is the kind's mean square part of a row
            best = None
            for combo in torch.cartesian_prod(*([size] * len(kinds))).view(-1, len(kinds)):
                pre = torch.empty(d, device=dev, dtype=torch.double)
                for k, c, u in zip(kinds, combo, unit):
                    pre[k] = 1 / (c * u)
                L = torch.linalg.cholesky(M + pre.diag_embed())
                b = torch.cholesky_solve(v[:, None], L)[:, 0]
                var = (yy - v @ b) / ROWS
                score = -.5 * ROWS * var.log() - L.diagonal().log().sum() + .5 * pre.log().sum()
                if best is None or score > best[0]:
                    best = (score, b, combo.log10().tolist(), var.sqrt().item(), L)
            bs.append(best[1])
            if name == "apart" and turns[j] >= 50:
                f = torch.cholesky_solve(sums[j, :, None], best[4])[:, 0]
                shares.append([turns[j], *[(sums[j, k] @ f[k]).item() / turns[j] for k in kinds], -(sums[j, kinds[0]] @ best[1][kinds[0]]).item() / turns[j]])
            picks.append([*best[2], best[3]])
        solved[name] = torch.stack(bs)
        note.append(f"   {name}: sizes over the errors', powers of ten, and the errors' rms a turn (medians): {np.round(np.median(picks, 0), 2)}; ranges {np.round(np.min(picks, 0), 2)} to {np.round(np.max(picks, 0), 2)}")
        if shares:
            x = np.array(shares)
            note.append(f"   {name}: {len(x)} lives with a spell down of 50 turns or more, longest of each (median {np.median(x[:, 0]):.0f}): of a constant over it, to the place {np.median(x[:, 1]):+.2f} ({x[:, 1].min():+.2f} to {x[:, 1].max():+.2f}), to the acts {np.median(x[:, 2]):+.2f} ({x[:, 2].min():+.2f} to {x[:, 2].max():+.2f}); price a turn of its entry less its end {np.median(x[:, 3]):.2f}")
    del grams
    e = torch.cat([R[:, w].double() + (q(home(N[:, w])) - q(feats(S[:, w], A[:, w]))) - rho for w in (slice(i, i + 5000) for i in range(0, ROWS, 5000))], 1)
    acts_part = torch.cat([(of_act(S[:, w], A[:, w], left[:, w], usual(S[:, w])) @ solved["apart"][:, dV:, None])[..., 0] for w in (slice(i, i + 5000) for i in range(0, ROWS, 5000))], 1)
    down = S[..., 1].abs() > 1.5
    some = (down.sum(1) > 200).cpu().numpy()
    on = lambda w: ((e * w).sum(1) / w.sum(1).clamp(min=1)).cpu().numpy()[some]
    say = lambda x: f"{np.mean(x):8.1f} ± {np.std(x, ddof=1) / len(x) ** .5:5.1f} (median {np.median(x):7.1f})"
    print(f"{sys.argv[1]}, {J} lives; {some.sum()} with over 200 rows down\n on the life's own rows the saved critic's mean one-turn miss: down {say(on(down * more))}, upright {say(on(~down * more))}")
    print("\n".join(note))
    print(f"   apart: the acts' own part of a turn's worth on the life's rows: down {say(acts_part.mul(down).sum(1).div(down.sum(1).clamp(min=1)).cpu().numpy()[some])}, upright {say(acts_part.mul(~down).sum(1).div((~down).sum(1)).cpu().numpy())}", flush=True)
    del S, A, N, acts_part
    torch.cuda.empty_cache()

    def worth(name, s, a, left):
        """The worth of act a, or with a None of the rule's own acts."""
        if name == "saved":
            return q(home(s, 8) if a is None else feats(s, a))
        b, base = solved[name][..., None], rho * left
        if name == "apart":
            v = base + (of_place(s, left) @ b[:, :dV])[..., 0]
            return v if a is None else v + (of_act(s, a, left, middle[id(s)]) @ b[:, dV:])[..., 0]
        g = usual(s) if a is None else both(torch.cat((norm(s), a), 2)).double()
        k = left[..., None].double() / 1000
        return base + (torch.cat((g, torch.ones_like(k), k, g * k), 2) @ b)[..., 0]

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
    middle = {id(S): usual(S)}
    draws = [torch.rand(J, M, 6, device=dev, generator=gen) * 2 - 1 for _ in range(32)]
    X = torch.cat((norm(S), torch.stack((torch.ones_like(G), left / 1e3, (left / 1e3) ** 2, q(home(S, 8)) / 1e3, far.double()), 2)), 2).double()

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
        mid = sum(worth(name, S, d, left) for d in draws) / len(draws)
        c = worth(name, S, box, left) - mid
        level = ave(mid - worth(name, S, None, left), f).cpu().numpy()
        C1 = less(r0.double() + worth(name, S1, None, left - 1))
        landed = (ave(C1, f) - ave(C1, u)).cpu().numpy()
        xy, xx = ave(c * Yf, f).cpu().numpy(), ave(c * c, f).cpu().numpy()
        gap = []
        for lo, hi in ((0, 300), (300, 600), (600, 900)):
            a, b = (w & (later > lo) & (later <= hi) for w in (fell, up))
            ok = (a.sum(1) >= 5).cpu().numpy()
            h = worth(name, there, None, later)
            rate = ave(h, b.double())[:, None] / ave(later.double(), b.double())[:, None] if name != "saved" else 0
            y = h - rate * later
            g = (ave(y, a.double()) - ave(y, b.double())).cpu().numpy()[ok]
            gap.append(f"{g.mean():.0f} ({np.median(g):.0f})")
        s = 2 * xy - xx
        print(f"  {name:10s} level by its act {say(level)} | after the landing {say(landed)} | score {say(s)} up {(s > 0).sum()}/{J}, factor {np.median(xy / xx):+.2f} | down less upright, 0-300, 300-600, 600-900 left, mean (median): {'; '.join(gap)}")


if __name__ == "__main__":
    main()
