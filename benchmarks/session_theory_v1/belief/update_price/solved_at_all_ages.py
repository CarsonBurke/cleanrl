"""One lived turn holds at every age.  Solved so, does a critic price a fall and a far act as they are?

The body has no luck, so a lived turn (s, a, r, s') says of every body still possible, and of any number h of turns left,
  Q_h(s, a) = r + mean over the rule's acts of Q_(h-1)(s', .),   Q_0 = 0   (Astra),
so it also holds of the belief's mean.  Every fit so far used it at the one h at which the turn was lived.  Here it is used at all:
  Q_h = x'w_h,   w_h = (X'X + ridge)^-1 X'(r + Y w_(h-1)),   h = 1 .. 1000,   Y the mean features at the place that came,
one solve and 1,000 small products a life, on lived rows only; no learnt body is walked, no form in the turns left assumed.
What is lost: features do not hold the worths exactly, and rows of one age stand in for others.  Each step's miss is
carried on by the next, and may grow (spectral radius of the step above 1).
  trained  the saved critic's last hidden layer, and 1        fresh  the same net untaught        both
Ridge by the held-out episodes' squared misses of the equation, over all ages alike (4 folds).
Grading as solved_on_its_rows.py.  Guesses fixed before running (lead, 28 Dec), `trained`: down less upright within a factor
1.5 of the real cost (where_the_cost_is_lost.py) at 300-600 and 600-900 left, by means, natural (40%), old (45%); over a third
of it in both (60%); the far act after its landing over half its cost, natural (35%); median score above the saved critic's,
old (45%); radius above 1.01 in over a quarter of the lives (35%).  `fresh` nearer than `trained` on down, both groups (40%).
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
RIDGE = tuple(10.0 ** k for k in range(-8, 1))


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
    torch.manual_seed(1)
    new = stack_module_state([WorthNet(17, 6, C[0]["args"]["q_width"]).to(dev).net[:-1] for _ in C])[0]
    call, hidden = (vmap(lambda p, x, n=n: functional_call(n, (p, {}), (x,))) for n in (one, trunk))
    om, sd = (torch.stack([c[k].float() for c in C])[:, None] for k in ("obs_mean", "obs_std"))
    norm = lambda s: ((s - om) / sd).clamp(-10, 10)
    rule = lambda n: call(P, n).clamp(-1, 1)
    gen = torch.Generator(device=dev).manual_seed(321)

    def feats(s, a):
        """The saved critic's last hidden layer, then that of an untaught one."""
        x = torch.cat((norm(s), a), 2)
        return torch.cat((hidden(body, x), hidden(new, x)), 2)

    def home(s, draws=4):
        """Features at the rule's own act, over the act noise."""
        m, z = rule(norm(s)), [SIG * torch.randn(*s.shape[:2], 6, device=dev, generator=gen) for _ in range(draws // 2)]
        return sum(feats(s, (m + w * q).clamp(-1, 1)) for q in z for w in (1, -1)) / draws

    # the life's rows
    rows = [torch.load(f"{HOME}/{n}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True) for n in K["lives"]]
    S, A, R, N = (torch.stack([r[k][:ROWS].float() for r in rows]).to(dev) for k in ("S", "A", "R", "Sn"))
    assert (S[:, 1:1000] - N[:, :999]).abs().max() < 1e-4
    turn = torch.arange(ROWS, device=dev) % 1000
    left = (1000 - turn).expand(J, -1)
    out, bias = W["9.weight"][:, 0].double(), W["9.bias"].double()
    F0 = torch.cat([feats(S[:, i : i + 5000], A[:, i : i + 5000]) for i in range(0, ROWS, 5000)], 1)
    assert (S[:, 1000] - N[:, 999]).abs().max() > 1e-3  # the last landing of an episode is its own, not the next start
    F1 = torch.cat([home(N[:, i : i + 2500], 16) for i in range(0, ROWS, 2500)], 1)
    width = F0.shape[2] // 2
    more = (left > 1).double()
    rho = R[:, -10000:].double().mean(1, True)  # a turn's usual pay of late
    q = lambda f: (f[..., :width].double() @ out[..., None])[..., 0] + bias
    q0, q1 = q(F0) + rho * left, (q(F1) + rho * (left - 1)) * more
    e = R.double() + q1 - q0
    fold = (torch.arange(ROWS, device=dev) // 1000) % 4
    sets = {"trained": slice(0, width), "fresh": slice(width, 2 * width), "both": slice(0, 2 * width)}
    solved, note, sizes = {}, [], torch.tensor(RIDGE, device=dev, dtype=torch.double)
    for name, c in sets.items():
        ws, picks = [], []
        for j in range(J):
            one1 = torch.ones(ROWS, 1, device=dev, dtype=torch.double)
            z = torch.cat((R[j, :, None].double(), F1[j, :, c].double(), one1, F0[j, :, c].double(), one1), 1)
            d = (z.shape[1] - 1) // 2
            M = torch.stack([z[fold == i].mT @ z[fold == i] for i in range(4)])  # of (pay, Y, X)
            scale = M.sum(0).diagonal()[1 + d :]
            scale = scale + 1e-9 * scale.max()  # features that never fire

            def ages(M, sizes):
                """w_h for h = 0 .. 1000, sizes x 1001 x d, and the step."""
                L = torch.linalg.cholesky(M[1 + d :, 1 + d :] + (sizes[:, None] * scale).diag_embed())
                step = torch.cholesky_solve(M[1 + d :, : 1 + d].expand(len(sizes), -1, -1), L)
                w = torch.zeros(len(sizes), 1001, d, device=dev, dtype=torch.double)
                for h in range(1, 1001):
                    w[:, h] = step[:, :, 0] + (step[:, :, 1:] @ w[:, h - 1, :, None])[..., 0]
                return w, step[:, :, 1:]

            m = 0
            for i in range(4):
                w = ages(M.sum(0) - M[i], sizes)[0]
                v = torch.cat((torch.ones_like(w[:, 1:, :1]), w[:, :-1], -w[:, 1:]), 2)
                m = m + ((v @ M[i]) * v).sum((1, 2)).nan_to_num(torch.inf, torch.inf)
            k = int(m.argmin())
            w, step = ages(M.sum(0), sizes[k : k + 1])
            ws.append(w[0])
            picks.append([np.log10(RIDGE[k]), (m[k] / ROWS / 1000).sqrt().item(), torch.linalg.eigvals(step[0]).abs().max().item()])
        solved[name] = torch.stack(ws)
        p = np.array(picks)
        note.append(f"   {name}: power of ten of the ridge, held-out miss of the equation (rms, all ages), radius of the step: medians {np.round(np.median(p, 0), 3)}, from {np.round(p.min(0), 3)} to {np.round(p.max(0), 3)}; radius above 1.01 in {(p[:, 2] > 1.01).sum()}/{J}")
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
        w = solved[name][torch.arange(J, device=dev)[:, None], left]  # its own weights at every number of turns left
        return (f[..., sets[name]].double() * w[..., :-1]).sum(-1) + w[..., -1]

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
