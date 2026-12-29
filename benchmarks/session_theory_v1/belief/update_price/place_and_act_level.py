"""The belief of place_and_act.py laid nothing of a steady cost on the place.  Did it lack an error of the level?

There the rows were r = Dv + A + error with errors white from turn to turn, so that a worth of the place which its
features meet only roughly, by 50 one way at one turn and the other way at the next, costs as much as a turn's pay
misread by 100: the belief would sooner have no price at all.  But features of an untrained net do miss, and what they miss is of
the *level*: r = D(v + m) + A + x, m the part of the place's worth that no feature sees, x that of the act.  Then the errors
have covariance s_x^2 (I + k DD'), D the difference along an episode.  At k = 0 it is the fit of one-turn misses; as k
grows it goes over into the fit of the pay that followed.  Nothing is mixed by hand: k and the sizes of V and A are
picked by the likelihood of the life's rows (which may be unable to tell them, where all acts lived leaned one way, Astra).
  level   k free        white   k = 0
Features, rows, parting of V and A, marks and grading as place_and_act.py; of a constant over the longest spell down,
the shares of place and acts are read by one solve under the same errors.
Guesses fixed before running (lead, 28 Dec), `level`: k above 0 in 9 of 10 lives (90%); down less upright within a factor
1.5 of the real cost at 300 to 900 left, natural (35%), old (35%), and over a third of it in both (60%); the mean far act
over half its cost in natural lives (30%); median place-centred score above the saved critic's in old lives (35%).
Amended before either job had started, after a proof by Astra: where a steady rate of the place and one of the
acts lie on the same rows, k cannot move the share between them, only the sizes can (place t, act u, a turn's error over the spell 1/I: t / (t + u + 1/I), and I falls with k); and at fixed sizes
over the turn's error both heads go to nought as k grows, so "goes over into the fit of the pay that followed" above
holds only for sizes growing with k.  So the grid for A is widened to 10^6, and t and u, the belief's own variance at birth of a
mean over the spell, are printed.  The guesses above stand as fixed; I now think the first two on price less likely (20%).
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
WIDTH, SIZES, LEVELS = 512, ((0, 2, 4, 6, 8), (0, 1, 2, 4, 6)), (0.0, 1.0, 1e2, 1e3, 1e4, 1e5, 1e6)  # prior variance of a kind's part of a turn's pay, over the errors'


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
    dV, dA = 2 * WIDTH + 2, 2 * WIDTH
    d = dV + dA
    step = torch.eye(1000, device=dev, dtype=torch.double) - torch.eye(1001, device=dev, dtype=torch.double)[1:, :-1]
    spread, axes = torch.linalg.eigh(step @ step.mT)
    grams = torch.zeros(len(LEVELS), J, d + 2, d + 2, device=dev, dtype=torch.double)  # last two: pay, and one over the spell
    trace = torch.zeros(J, d, device=dev, dtype=torch.double)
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
    for i in range(0, ROWS, 1000):
        w = slice(i, i + 1000)
        s, a, n, k = S[:, w], A[:, w], N[:, w], left[:, w]
        m0 = usual(s)
        V = of_place(s, k) - of_place(n, k - 1)
        g = both(torch.cat((norm(s), a), 2)).double()
        kk = k[..., None].double() / 1000
        x = torch.cat((V, g - m0, (g - m0) * kk, y[:, w], spell[:, w, None]), 2)
        sums += (x[..., :d] * spell[:, w, None]).sum(1)
        trace += x[..., :d].square().sum(1)
        z = axes.mT @ x
        for h, k in enumerate(LEVELS):
            grams[h] += z.mT @ (z / (1 + k * spread)[:, None])
    solved, note, kinds = {}, [], (slice(0, dV), slice(dV, d))
    for name, levels in (("level", range(len(LEVELS))), ("white", range(1))):
        bs, picks, shares = [], [], []
        for j in range(J):
            unit = [ROWS / trace[j, c].sum() for c in kinds]
            best = None
            for h in levels:
                M, v, yy, tell = grams[h, j, :d, :d], grams[h, j, :d, d], grams[h, j, d, d], grams[h, j, :d, d + 1]
                known = -.5 * ROWS / 1000 * (1 + LEVELS[h] * spread).log().sum()
                for big in SIZES[0]:
                    for small in SIZES[1]:
                        pre = torch.empty(d, device=dev, dtype=torch.double)
                        pre[kinds[0]], pre[kinds[1]] = 10.0 ** -big / unit[0], 10.0 ** -small / unit[1]
                        L = torch.linalg.cholesky(M + pre.diag_embed())
                        b = torch.cholesky_solve(v[:, None], L)[:, 0]
                        var = (yy - v @ b) / ROWS
                        score = -.5 * ROWS * var.log() - L.diagonal().log().sum() + .5 * pre.log().sum() + known
                        if best is None or score > best[0]:
                            f = torch.cholesky_solve(tell[:, None], L)[:, 0]
                            best = (score, b, [big, small, np.log10(max(LEVELS[h], .1)), var.sqrt().item()], f, pre, grams[h, j, d + 1, d + 1])
            bs.append(best[1])
            picks.append(best[2])
            if turns[j] >= 50:
                shares.append([turns[j], *[(sums[j, c] @ best[3][c]).item() / turns[j] for c in kinds], -(sums[j, kinds[0]] @ best[1][kinds[0]]).item() / turns[j], *[((sums[j, c].square() / best[4][c]).sum() / turns[j] ** 2).log10().item() for c in kinds]])
                xi = [10 ** v for v in shares[-1][4:6]]
                write = [(best[4][c] * best[3][c].square()).sum().item() for c in kinds]
                shares[-1] += [(v * w) ** .5 for v, w in zip(xi, write)] + [.5 * (v * best[5].item()) ** .5 for v in xi]
        solved[name] = torch.stack(bs)
        x, p = np.array(shares), np.array(picks)
        note.append(f"   {name}: powers of ten of the sizes of V and A, of k (-1 is none), and s_x: medians {np.round(np.median(p, 0), 2)}, from {np.round(p.min(0), 2)} to {np.round(p.max(0), 2)}; k above 0 in {(p[:, 2] >= 0).sum()}/{J}")
        note.append(f"      {len(x)} lives, longest spell down (median {np.median(x[:, 0]):.0f}): of a constant over it, to the place {np.median(x[:, 1]):+.2f} ({x[:, 1].min():+.2f} to {x[:, 1].max():+.2f}), to the acts {np.median(x[:, 2]):+.2f} ({x[:, 2].min():+.2f} to {x[:, 2].max():+.2f}); price a turn of its entry less its end {np.median(x[:, 3]):.2f}; at birth, power of ten of the variance of a mean over it, over the turn's error's: place {np.median(x[:, 4]):+.1f}, acts {np.median(x[:, 5]):+.1f}, place less acts {np.median(x[:, 4] - x[:, 5]):+.1f} ({(x[:, 4] - x[:, 5]).min():+.1f} to {(x[:, 4] - x[:, 5]).max():+.1f})")
        turn = x[:, 1:3] / x[:, 6:8]
        note.append(f"      ceilings on the shares: from the width at birth alone, place {np.median(x[:, 8]):.4f}, acts {np.median(x[:, 9]):.4f}; with the size of the write, {np.median(x[:, 6]):.4f}, {np.median(x[:, 7]):.4f}; share over the latter, a cosine, {np.median(turn[:, 0]):+.2f}, {np.median(turn[:, 1]):+.2f}")
    del grams
    e = torch.cat([R[:, w].double() + (q(home(N[:, w])) - q(feats(S[:, w], A[:, w]))) - rho for w in (slice(i, i + 5000) for i in range(0, ROWS, 5000))], 1)
    acts_part = torch.cat([(of_act(S[:, w], A[:, w], left[:, w], usual(S[:, w])) @ solved["level"][:, dV:, None])[..., 0] for w in (slice(i, i + 5000) for i in range(0, ROWS, 5000))], 1)
    down = S[..., 1].abs() > 1.5
    some = (down.sum(1) > 200).cpu().numpy()
    on = lambda w: ((e * w).sum(1) / w.sum(1).clamp(min=1)).cpu().numpy()[some]
    say = lambda x: f"{np.mean(x):8.1f} ± {np.std(x, ddof=1) / len(x) ** .5:5.1f} (median {np.median(x):7.1f})"
    print(f"{sys.argv[1]}, {J} lives; {some.sum()} with over 200 rows down\n on the life's own rows the saved critic's mean one-turn miss: down {say(on(down * more))}, upright {say(on(~down * more))}")
    print("\n".join(note))
    print(f"   level: the acts' own part of a turn's worth on the life's rows: down {say(acts_part.mul(down).sum(1).div(down.sum(1).clamp(min=1)).cpu().numpy()[some])}, upright {say(acts_part.mul(~down).sum(1).div((~down).sum(1)).cpu().numpy())}", flush=True)
    del S, A, N, acts_part
    torch.cuda.empty_cache()

    def worth(name, s, a, left):
        """The worth of act a, or with a None of the rule's own acts."""
        if name == "saved":
            return q(home(s, 8) if a is None else feats(s, a))
        b, base = solved[name][..., None], rho * left
        v = base + (of_place(s, left) @ b[:, :dV])[..., 0]
        return v if a is None else v + (of_act(s, a, left, middle[id(s)]) @ b[:, dV:])[..., 0]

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
