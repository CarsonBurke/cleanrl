"""Does a worth read off the learnt body's features carry the lesson of a fall further than one read off the critic's?

The all-ages solve is whole on the lived rows; what it gets wrong is claimed for acts not lived there (leak_by_act_or_row.py).  How a lesson
is shared among places and acts is set by the features.  The critic's were made by its own claims.  But pay and step are the only
unknowns and the worth follows from them (SECOND_AGENT.md), so places and acts that the body treats alike should be alike in worth.
Here the solve reads the last hidden layer of the net that foretells the life's one-turn landings, taught on the same 50,000 rows:
  critic  as before (256)        body  the learnt body's last hidden layer (512)        both
No landing of the learnt body is used as a place, none is walked: it only gives features at lived rows and at the acts asked about.
Graded (1) at the old falls, against what today's rule really earned there (rule_at_old_falls.py, saved), and (2) as solved_at_all_ages_v2.py.
Not matched: width, and what each net was taught; an untaught net of the critic's width did far worse, and `both` there gained nothing.
Guesses fixed before running (lead, 28 Dec): rms error at the old falls, mean over lives, lower for `body` than `critic` in both groups (55%);
natural, longest, from the middle, `body` claims under 200 (real -89) (45%); natural, marked, down at 600-900 left over 1,000 by `body` (25%).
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
    tb = {k: v for k, v in K["body"].items() if not k.startswith("6.")}
    call, hidden = (vmap(lambda p, x, n=n: functional_call(n, (p, {}), (x,))) for n in (one, trunk))
    steps = make_mlp(23, (512, 512), 18, zero_last=True).to(dev)[:-1]
    moves = vmap(lambda p, x: functional_call(steps, (p, {}), (x,)))
    om, sd = (torch.stack([c[k].float() for c in C])[:, None] for k in ("obs_mean", "obs_std"))
    norm = lambda s: ((s - om) / sd).clamp(-10, 10)
    rule = lambda n: call(P, n).clamp(-1, 1)
    gen = torch.Generator(device=dev).manual_seed(321)

    def feats(s, a):
        """The saved critic's last hidden layer, then that of the learnt body."""
        x = torch.cat((norm(s), a), 2)
        return torch.cat((hidden(body, x), moves(tb, x)), 2)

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
    width = W["9.weight"].shape[-1]
    more = (left > 1).double()
    rho = R[:, -10000:].double().mean(1, True)  # a turn's usual pay of late
    q = lambda f: (f[..., :width].double() @ out[..., None])[..., 0] + bias
    q0, q1 = q(F0) + rho * left, (q(F1) + rho * (left - 1)) * more
    e = R.double() + q1 - q0
    fold = (torch.arange(ROWS, device=dev) // 1000) % 4
    sets = {"critic": slice(0, width), "body": slice(width, None), "both": slice(0, None)}
    some_rows = torch.randperm(ROWS, device=dev, generator=gen)[:20000]
    solved, note, sizes = {}, [], torch.tensor(RIDGE, device=dev, dtype=torch.double)
    for name, c in sets.items():
        ws, picks = [], []
        for j in range(J):
            one1 = torch.ones(ROWS, 1, device=dev, dtype=torch.double)
            lying = (S[j, :, 1].abs() > 1.5).double()
            z = torch.cat((R[j, :, None].double(), lying[:, None], one1, F1[j, :, c].double(), one1, F0[j, :, c].double(), one1), 1)
            d = (z.shape[1] - 3) // 2
            M = torch.stack([z[fold == i].mT @ z[fold == i] for i in range(4)])  # of (pay, down, 1, Y, X)
            scale = M.sum(0).diagonal()[3 + d :]
            scale = scale + 1e-9 * scale.max()  # features that never fire
            scale[-1] = 0

            def ages(M, sizes):
                """w_h of pay, down and 1 for h = 0 .. 1000, sizes x 1001 x d x 3, and the step."""
                L = torch.linalg.cholesky(M[3 + d :, 3 + d :] + (sizes[:, None] * scale).diag_embed())
                step = torch.cholesky_solve(M[3 + d :, : 3 + d].expand(len(sizes), -1, -1), L)
                w = torch.zeros(len(sizes), 1001, d, 3, device=dev, dtype=torch.double)
                for h in range(1, 1001):
                    w[:, h] = step[:, :, :3] + step[:, :, 3:] @ w[:, h - 1]
                return w, step[:, :, 3:]

            m = 0
            for i in range(4):
                w = ages(M.sum(0) - M[i], sizes)[0][..., 0]
                v = torch.cat((torch.ones_like(w[:, 1:, :1]), torch.zeros_like(w[:, 1:, :2]), w[:, :-1], -w[:, 1:]), 2)
                m = m + ((v @ M[i]) * v).sum((1, 2)).nan_to_num(torch.inf, torch.inf)
            k = int(m.argmin())
            w, step = ages(M.sum(0), sizes[k : k + 1])
            ws.append(w[0, ..., 0])
            x, low = torch.cat((F1[j, some_rows][:, c].double(), one1[some_rows]), 1), (N[j, some_rows, 1].abs() > 1.5)
            chance = x @ (w[0, 1:, :, 1] - w[0, :-1, :, 1]).mT
            bad = ((chance < -.05) | (chance > 1.05)).double().mean(1)
            told = [(x @ w[0, 1000, :, 2]).mean().item() / 1000, bad.mean().item(), bad[low].mean().item() if low.any() else np.nan, bad[~low].mean().item()]
            picks.append([*told, np.log10(RIDGE[k]), (m[k] / ROWS / 1000).sqrt().item(), torch.linalg.eigvals(step[0]).abs().max().item()])
        solved[name] = torch.stack(ws)
        p = np.array(picks)
        note.append(f"   {name}: power of ten of the ridge, held-out miss of the equation (rms, all ages), radius of the step: medians {np.round(np.median(p[:, 4:], 0), 3)}, from {np.round(p[:, 4:].min(0), 3)} to {np.round(p[:, 4:].max(0), 3)}; radius above 1.01 in {(p[:, 6] > 1.01).sum()}/{J}\n      unit {np.median(p[:, 0]):.4f} ({p[:, 0].min():.4f} to {p[:, 0].max():.4f}); chances outside [0, 1]: all {np.median(p[:, 1]):.3f}, down {np.nanmedian(p[:, 2]):.3f}, upright {np.median(p[:, 3]):.3f}, worst life {p[:, 1].max():.3f}")
    old = np.load(f"/var/tmp/oab/lead/rule_at_old_falls_{sys.argv[1]}.npz")["k"]
    of = [np.flatnonzero(old[:, 0] == j) for j in range(J)]
    most = max(map(len, of))
    pad = torch.tensor(np.stack([np.concatenate((old[x, 3], np.zeros(most - len(x)))) for x in of]), device=dev).long()
    f_old, l_old = home(S[torch.arange(J, device=dev)[:, None], pad], 16), left[0][pad]
    for name, w in solved.items():
        v = ((f_old[..., sets[name]].double() * w[torch.arange(J, device=dev)[:, None], l_old][..., :-1]).sum(-1) + w[torch.arange(J, device=dev)[:, None], l_old][..., -1]).cpu().numpy()
        said = np.empty(len(old))
        for j, x in enumerate(of):
            said[x] = v[j, : len(x)]
        for mid, word in ((0, "first turn"), (1, "middle")):
            z = old[:, 4] == mid
            ids = [np.flatnonzero(z & (old[:, 0] == j)) for j in np.unique(old[:, 0])]
            top = np.array([x[old[x, 2].argmax()] for x in ids])
            rms = np.array([np.sqrt(np.mean((said[x] - old[x, 9]) ** 2)) for x in ids])
            over = np.array([(said[x] - old[x, 9]).mean() for x in ids])
            note.append(f"      old falls, {word:10s} {name:6s} longest of a life: claimed {np.median(said[top]):6.0f}, real {np.median(old[top, 9]):6.0f}, lived {np.median(old[top, 6]):6.0f} | all, by life: rms error mean {rms.mean():6.0f}, median {np.median(rms):6.0f}; claimed over real mean {over.mean():6.0f}, median {np.median(over):6.0f}")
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
