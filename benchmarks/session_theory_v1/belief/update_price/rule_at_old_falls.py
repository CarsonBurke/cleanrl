"""Would today's rule get up from where the old falls were lived, as the fit claims?

leak_by_act_or_row.py: along lived spells down the all-ages fit rates today's rule some 4 to 5 a turn above the acts lived.  By
Astra's identity the sum of those gaps is a claim about today's rule from the spell's own places: at a steady loss c while down,
the turns it would spend recovered are the sum over c.  The marked real episodes test today's rule only where it falls itself.
Here the simulator is put at the lived places (the 17 numbers seen are the body's whole state but for where along the track it is) and
today's rule plays, with its act noise, to the end of that episode: 16 plays each from the first turn and the middle of every spell of 50 turns or more.
Measurement only: nothing here is or may be used by an agent.  First the lived act is replayed at each place, as a check of the restoring.
Guesses fixed before running (lead, 28 Dec), longest spell of each life, medians, old: from the middle the real pay to the end is under half
the claim (70%), from the start too (45%); from the middle it gets up (10 turns running) within 500 turns in under half the plays (65%).
Natural lives, from the middle, under half the claim (65%).
Added before running: Astra's bound on the chance of being up within d turns is for the first upright turn with no fall after, not for ten
running, so the first is printed too; with falls after it neither is bound by the claim, and the turns down are the fair comparison.  Argument: natural or old.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import gymnasium
import mujoco
import mujoco.rollout
import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME, SIG, PLAYS, ROWS, dev = "/var/tmp/oab/lead", .1, 16, 50000, torch.device("cuda")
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
    F0 = torch.cat([feats(S[:, i : i + 5000], A[:, i : i + 5000]) for i in range(0, ROWS, 5000)], 1)
    assert (S[:, 1000] - N[:, 999]).abs().max() > 1e-3  # the last landing of an episode is its own, not the next start
    F1 = torch.cat([home(N[:, i : i + 2500], 16) for i in range(0, ROWS, 2500)], 1)
    width = F0.shape[2] // 2
    lying = S[..., 1].abs() > 1.5
    at_rule = torch.cat([home(S[:, i : i + 2500], 16)[..., :width] for i in range(0, ROWS, 2500)], 1)  # today's rule's own acts at the lived places
    fold, sizes = (torch.arange(ROWS, device=dev) // 1000) % 4, torch.tensor(RIDGE, device=dev, dtype=torch.double)
    kept = []
    for j in range(J):
        one1 = torch.ones(ROWS, 1, device=dev, dtype=torch.double)
        X, Y = (torch.cat((f[j, :, :width].double(), one1), 1) for f in (F0, F1))
        y = torch.stack((R[j].double(), lying[j].double()), 1)
        d = X.shape[1]
        z = torch.cat((y, Y, X), 1)
        M = torch.stack([z[fold == i].mT @ z[fold == i] for i in range(4)])
        scale = M.sum(0).diagonal()[2 + d :]
        scale = scale + 1e-9 * scale.max()

        def ages(M, sizes):
            """Weights of pay and count, sizes x 1001 x d x 2."""
            L = torch.linalg.cholesky(M[2 + d :, 2 + d :] + (sizes[:, None] * scale).diag_embed())
            step = torch.cholesky_solve(M[2 + d :, : 2 + d].expand(len(sizes), -1, -1), L)
            w = torch.zeros(len(sizes), 1001, d, 2, device=dev, dtype=torch.double)
            for h in range(1, 1001):
                w[:, h] = step[:, :, :2] + step[:, :, 2:] @ w[:, h - 1]
            return w

        off = 0
        for i in range(4):
            w = ages(M.sum(0) - M[i], sizes)[..., 0]
            v = torch.cat((torch.ones_like(w[:, 1:, :1]), 0 * w[:, 1:, :1], w[:, :-1], -w[:, 1:]), 2)
            off = off + ((v @ M[i]) * v).sum((1, 2)).nan_to_num(torch.inf, torch.inf)
        k = int(off.argmin())
        w = ages(M.sum(0), sizes[k : k + 1])[0]
        Xp = torch.cat((at_rule[j].double(), one1), 1)
        claim = (Xp[:, :, None] * w[left[j]]).sum(1).cpu().numpy()  # pay and turns down to come, at the age lived
        real = y.view(50, 1000, 2).flip(1).cumsum(1).flip(1).flatten(0, 1).cpu().numpy()
        for ep in range(50):
            edge = np.flatnonzero(np.diff(np.concatenate(([0], lying[j, ep * 1000 : ep * 1000 + 1000].cpu().numpy().astype(int), [0]))))
            for a, b in zip(edge[::2] + ep * 1000, edge[1::2] + ep * 1000):
                if b - a >= 50:
                    for at in (a, (a + b) // 2):
                        kept.append([j, ep, b - a, at, at > a, claim[at, 0], real[at, 0], claim[at, 1], real[at, 1]])
    print(f"{sys.argv[1]}, {J} lives")
    k = np.array(kept)
    del F0, F1, at_rule
    torch.cuda.empty_cache()
    env = gymnasium.make("HalfCheetah-v4").unwrapped
    model, skip, dt = env.model, env.frame_skip, env.dt
    lives, at = torch.as_tensor(k[:, 0], device=dev).long(), torch.as_tensor(k[:, 3], device=dev).long()

    def turn_of(s, a, pool):
        """One turn of the body from what is seen (x put at nought) and acts; the place that comes and the pay."""
        full, c = np.concatenate((np.zeros((len(s), 1)), s), 1), np.repeat(a[:, None], skip, 1)  # x, the 17
        cut = [x for x in np.array_split(np.arange(len(s)), len(datas)) if len(x)]
        play = lambda i, x: mujoco.rollout.rollout(model, datas[i], full[x], c[x])[0].copy()
        out = np.concatenate(list(pool.map(play, range(len(cut)), cut)))
        return out[:, -1, 1:], out[:, -1, 0] / dt - .1 * np.square(a).sum(1)

    datas = [mujoco.MjData(model) for _ in range(6)]
    with ThreadPoolExecutor(6) as pool:
        s = S[lives, at].double().cpu().numpy()
        n, p = turn_of(s, A[lives, at].double().cpu().numpy(), pool)
        off, offp = np.abs(n - N[lives, at].cpu().numpy()).max(1), np.abs(p - R[lives, at].cpu().numpy())
        print(f"{sys.argv[1]}, {J} lives, {len(k) // 2} spells\n restoring: largest miss of a lived landing, median {np.median(off):.1e}, 99 in 100 under {np.quantile(off, .99):.1e}; of its pay {np.median(offp):.1e}, {np.quantile(offp, .99):.1e}", flush=True)
        who, s = lives.repeat_interleave(PLAYS), np.repeat(s, PLAYS, 0)
        pick = [torch.nonzero(who == j)[:, 0] for j in range(J)]
        most = max(len(x) for x in pick)
        slot = torch.stack([torch.cat((x, x.new_full((most - len(x),), len(who)))) for x in pick])  # J x most, padded by one place too many
        stay, togo = 0 * k[:, 5].repeat(PLAYS), 1000 - (k[:, 3].astype(int) % 1000).repeat(PLAYS)
        pay, down, run, first, once = stay.copy(), stay.copy(), stay.copy(), stay + 1e9, stay + 1e9
        for h in range(1000):
            go = togo > h
            if not go.any():
                break
            o = torch.cat((torch.from_numpy(s).float().to(dev), torch.zeros(1, 17, device=dev)))
            m = torch.zeros(len(who) + 1, 6, device=dev)
            m[slot.flatten()] = rule(norm(o[slot])).flatten(0, 1)
            a = (m[:-1] + SIG * torch.randn(len(who), 6, device=dev, generator=gen)).clamp(-1, 1).double().cpu().numpy()
            lies = np.abs(s[:, 1]) > 1.5
            down += go * lies
            run = np.where(lies, 0, run + 1)
            first = np.where((run == 10) & go & (first > 1e8), h - 9, first)
            once = np.where((run == 1) & go & (once > 1e8), h, once)
            idx = np.flatnonzero(go)
            s[idx], p = turn_of(s[idx], a[idx], pool)
            pay[idx] += p
    pay, down, first, once = (x.reshape(-1, PLAYS) for x in (pay, down, first, once))
    k = np.column_stack((k, pay.mean(1), down.mean(1), (first < 1e8).mean(1), (first < 500).mean(1), 1000 - k[:, 3] % 1000, (once < 500).mean(1)))
    np.savez(f"/var/tmp/oab/lead/rule_at_old_falls_{sys.argv[1]}.npz", k=k, pay=pay, down=down, first=first, once=once)
    for mid, word in ((0, "from the first turn"), (1, "from the middle")):
        z = k[k[:, 4] == mid]
        longest = np.array([g[g[:, 2].argmax()] for g in (z[z[:, 0] == j] for j in np.unique(z[:, 0]))])
        for name, x in (("all spells", z), ("longest of each life", longest), ("last ten episodes", z[z[:, 1] >= 40])):
            if len(x):
                say = lambda c: f"{np.median(x[:, c]):.0f} ({np.quantile(x[:, c], .25):.0f} to {np.quantile(x[:, c], .75):.0f}; mean {x[:, c].mean():.0f})"
                print(f"  {word}, {name}: {len(x)} in {len(np.unique(x[:, 0]))} lives, turns left {say(13)}\n     pay to the end: claimed {say(5)}, today's rule really {say(9)}, lived {say(6)}; really under half the claim in {(x[:, 9] < x[:, 5] / 2).sum()}\n     turns down: claimed {say(7)}, really {say(10)}, lived {say(8)} | gets up: {np.median(x[:, 11]):.2f} (mean {x[:, 11].mean():.2f}), within 500 turns {np.median(x[:, 12]):.2f} (mean {x[:, 12].mean():.2f}); in under half its plays in {(x[:, 12] < .5).sum()}; one turn upright within 500 {np.median(x[:, 14]):.2f} (mean {x[:, 14].mean():.2f})")


if __name__ == "__main__":
    main()
