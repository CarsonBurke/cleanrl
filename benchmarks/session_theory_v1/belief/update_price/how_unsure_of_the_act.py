"""How far off is the late critic's slope in the act, and what act noise would that call for?

Astra's rule for the spread of the acts, where the end of the life is not known: spend on trying what not knowing
costs now, so spread^2 = P / H^2 a joint, P the squared error of the slope of the worth in the act, H its bend.  Here P
is measured from outside.  Two critics start from the saved one of episode 49 and are taught on by separate new episodes
of its rule.  With d1, d2 their changes of slope at the life's own places,
  mean d1 d2            the squared error of the saved slope: the luck of either set drops out of the product
  mean (d1 - d2)^2 / 2  what the luck of one set (and of the order of its lessons) is worth
That is an error against what this class of critic settles on, not against the truth.  Beside it, what a life could see
without new episodes: two critics taught on alternate episodes of its tape.  Critics here:
  24a 24b            24 new episodes each, separate (6 of them, and another order of lessons, in the first form)
  odd even, tape     halves of the tape, episode by episode; all of it
  new1 new2          24a and 24b learnt from scratch, not from the saved critic
H twice: from the pay the noise costs (12.5 to 18.5 a joint, what_noise_bought.py and before), and from the critic.
The simulator only measures; none of this is a method.
Guesses fixed before running (lead, 28 Dec), natural lives, H = 15: the spread called for by mean d1 d2 of the 24s is
between .04 and .15 (60%); the luck falls at least by half from 6 to 24 episodes (65%); the halves of the tape, luck
halved again for the whole, tell under half of the true squared error (65%), being out of date alike.
Second form (Astra): the first read all critics under one draw of the act noise, so a product of two changes kept the
part of the change that comes and goes with that draw, whatever the number of episodes (jobs 49734, 49735).  Now each
product takes its two factors under separate draws; the first form is printed beside it.  Guess (lead, 28 Dec): the
error falls by over a third in the natural lives (55%), and stays over twice the tape's own reading (75%).
Argument: natural (lives of one_life_natural from birth) or old.
"""
import glob
import os
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet, make_mlp  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("landing", "handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
SIG, dev = .1, torch.device("cuda")
TURNS, BATCH = 6000, 512
CRITICS = ("24a", "24b", "odd", "even", "tape", "new1", "new2")
SETTLE, FRESH = 10000, 60
BORN = ("one_life_natural_v1_natural_v1_w", "one_life_natural_v2_natural_v2_birth", "one_life_natural_v5_natural_v5_w")


@torch.no_grad()
def main():
    configure_runtime()
    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        cks = [os.path.join(rd, f"ckpt_ep{e}.pt") for e in (49, 39)]
        if not (bn.startswith(BORN) if sys.argv[1] == "natural" else "natural" not in bn and not any(k in bn for k in SKIP)) or not all(map(os.path.exists, cks)):
            continue
        D = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        er = np.asarray(D["ep_returns"], float)
        C = [torch.load(c, map_location=dev, weights_only=False) for c in cks]
        if len(er) < 95 or er[45:50].mean() < 2000 or C[0]["args"]["act_width"] != 128:
            continue
        nets = []
        for c in C:
            a = ActorNet(17, 6, 128).to(dev)
            a.load_state_dict(c["actor"])
            nets.append(a.net)
        qs = []
        for c in C:
            q = WorthNet(17, 6, c["args"]["q_width"]).to(dev)
            q.load_state_dict(c["worth"])
            qs.append(q.requires_grad_(False))
        n = [int(c["step"]) for c in C]
        lives.append(dict(name=bn, width=C[0]["args"]["q_width"], nets=nets, om=[c["obs_mean"].float() for c in C], os=[c["obs_std"].float() for c in C],
                          q=qs, n=n, g=C[0]["args"].get("gamma") or 1.0, rows=[D[k].float() for k in ("S", "A", "R", "Sn")]))
    J = len(lives)
    one = lives[0]["nets"][0]
    P = [stack_module_state([L["nets"][i] for L in lives])[0] for i in (0, 1)]
    call = vmap(lambda p, x: functional_call(one, (p, {}), (x,)))
    om = [torch.stack([L["om"][i] for L in lives])[:, None] for i in (0, 1)]
    os_ = [torch.stack([L["os"][i] for L in lives])[:, None] for i in (0, 1)]
    norm = lambda s, i: ((s - om[i]) / os_[i]).clamp(-10, 10)
    rule = lambda s, i: call(P[i], norm(s, i)).clamp(-1, 1)

    i = 0  # the rule of 49; 1 is the rule of 39
    oneq = lives[0]["q"][i].net
    Q0 = stack_module_state([L["q"][i].net for L in lives])[0]
    Q0 = {k: v.detach() for k, v in Q0.items()}
    worth = vmap(lambda p, x: functional_call(oneq, (p, {}), (x,)))
    disc = torch.tensor([L["g"] for L in lives], device=dev)[:, None]

    # The body, as the life's rows so far tell it: (s, a) -> change of s in its own spread, and pay.
    N = lives[0]["n"][i]
    assert all(L["n"][i] == N for L in lives)
    tS, tA, tR, tN = (torch.stack([L["rows"][k][: N + 10000] for L in lives]).to(dev) for k in range(4))
    x_all, y_all = torch.cat((norm(tS, i), tA), 2), torch.cat((tN - tS, tR.view(J, -1, 1)), 2)
    y0, y1 = y_all[:, :N].mean(1, True), y_all[:, :N].std(1, keepdim=True)
    y_all = (y_all - y0) / y1
    torch.manual_seed(1)
    with torch.enable_grad():
        nets = [make_mlp(23, (512, 512), 18, zero_last=True).to(dev) for _ in range(J)]
    F = {k: v.detach().clone() for k, v in stack_module_state(nets)[0].items()}
    says = lambda p, x: functional_call(nets[0], (p, {}), (x,))
    slope = vmap(torch.func.grad(lambda p, x, y: (says(p, x) - y).square().mean()))
    M1, M2 = ({k: torch.zeros_like(v) for k, v in F.items()} for _ in range(2))
    lane = torch.arange(J, device=dev)[:, None]
    for t in range(1, TURNS + 1):
        at = torch.randint(N, (J, BATCH), device=dev)
        g, lr = slope(F, x_all[lane, at], y_all[lane, at]), 1e-3 * (1 - (t - 1) / TURNS)
        for k, x in g.items():
            M1[k].lerp_(x, .1)
            M2[k].lerp_(x * x, .001)
            F[k] -= lr * (M1[k] / (1 - .9 ** t)) / ((M2[k] / (1 - .999 ** t)).sqrt() + 1e-8)
    miss = (vmap(says)(F, x_all[:, N:]) - y_all[:, N:]).square().mean(1)
    fit = 1 - miss / y_all[:, N:].var(1)
    print(f"body on the next 10,000 rows, share of the spread told: change of s {fit[:, :17].mean():.3f} (worst reading {fit[:, :17].mean(0).min():.3f}), pay {fit[:, 17].mean():.3f}")

    sn_all = norm(tN, i)
    lesson = vmap(torch.func.grad(lambda p, x, y: 0.5 * (functional_call(oneq, (p, {}), (x,))[:, 0] - y).square().mean()))

    def fresh(k):
        """FRESH episodes of the rule k of each life: x = (reading, act), pay, next reading, centred pay to the end."""
        env = make_mujoco_vector_env("HalfCheetah-v4", J * FRESH, num_threads=8)
        o = env.reset(seed=[20000 + e for _ in range(J) for e in range(FRESH)])[0]
        gen = torch.Generator(device=dev).manual_seed(77)
        X, pays = torch.empty(1000, J, FRESH, 23, device=dev), torch.empty(1000, J, FRESH, device=dev)
        for t in range(1000):
            x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J, FRESH, 17)
            a = (rule(x, k) + SIG * torch.randn(J, FRESH, 6, device=dev, generator=gen)).clamp(-1, 1)
            o, pay, _, _, _ = env.step(a.flatten(0, 1).cpu().numpy())
            X[t], pays[t] = torch.cat((norm(x, i), a), 2), torch.from_numpy(np.asarray(pay, np.float32)).to(dev).view(J, FRESH)
        env.close()
        left = pays.flip(0).cumsum(0).flip(0)
        left = left - left.mean(2, True)
        flat = lambda y: y[:-1].transpose(0, 1).flatten(1, 2)  # the last turn has no next reading here
        return flat(X), flat(pays), X[1:, ..., :17].transpose(0, 1).flatten(1, 2), flat(left)

    order = lambda y: y.view(J, 999, FRESH, *y.shape[2:]).transpose(1, 2).flatten(1, 2)  # episode after episode
    new = list(map(order, fresh(0)))[:3]
    pool = [torch.cat((old, new[k]), 1) for k, old in enumerate((x_all, tR.view(J, -1), sn_all))]
    A, E = N + 10000, 999
    ep = torch.arange(N, device=dev) // 1000
    span = lambda a, b: torch.arange(A + a * E, A + b * E, device=dev)
    sets = dict(zip(CRITICS, (span(12, 36), span(36, 60), (ep % 2 == 1).nonzero()[:, 0], (ep % 2 == 0).nonzero()[:, 0],
                              torch.arange(N, device=dev), span(12, 36), span(36, 60))))
    which = [sets[c] for c in CRITICS]

    def taught():
        """The saved critic taught on by one-turn lessons, the rule still; lanes are (life, critic), all at once."""
        C, n = len(CRITICS), torch.tensor([len(w) for w in which], device=dev)
        rows = torch.nn.utils.rnn.pad_sequence(which, batch_first=True)
        W = {k: v.repeat_interleave(C, 0).clone() for k, v in Q0.items()}
        for c in (C - 2, C - 1):
            born = stack_module_state([WorthNet(17, 6, L["width"]).to(dev).net for L in lives])[0]
            for k in W:
                W[k][c::C] = born[k].detach()
        P_ = {k: v.repeat_interleave(C, 0) for k, v in P[i].items()}
        life, d = torch.arange(J, device=dev).repeat_interleave(C)[:, None], disc.repeat_interleave(C, 0)
        rho = torch.stack([pool[1][:, w].mean(1) for w in which], 1).view(-1, 1)
        M1, M2 = ({k: torch.zeros_like(v) for k, v in W.items()} for _ in range(2))
        for t in range(1, SETTLE + 1):
            pick = (torch.rand(J, C, BATCH, device=dev) * n[None, :, None]).long().minimum(n[None, :, None] - 1)
            at = rows[None].expand(J, -1, -1).gather(2, pick).view(J * C, BATCH)
            x, sn = pool[0][life, at], pool[2][life, at]
            an = (call(P_, sn).clamp(-1, 1) + SIG * torch.randn(J * C, BATCH, 6, device=dev)).clamp(-1, 1)
            q, v = worth(W, torch.cat((x, torch.cat((sn, an), 2)), 1))[..., 0].chunk(2, 1)
            off = pool[1][life, at] + d * v - rho - q
            rho = rho + 3e-3 * off.mean(1, True)
            g = lesson(W, x, q + off - q.mean(1, True))
            cut = (0.5 / (sum(y.flatten(1).square().sum(1) for y in g.values()).sqrt() + 1e-6)).clamp(max=1)
            for k, y in g.items():
                y = y * cut.view(-1, *[1] * (y.dim() - 1))
                M1[k].lerp_(y, .1)
                M2[k].lerp_(y * y, .001)
                W[k] -= 3e-4 * (M1[k] / (1 - .9 ** t)) / ((M2[k] / (1 - .999 ** t)).sqrt() + 1e-8)
        return [{k: v.view(J, C, *v.shape[1:])[:, c] for k, v in W.items()} for c in range(C)]

    minds = [Q0] + taught()
    os.makedirs("/var/tmp/oab/lead/how_unsure", exist_ok=True)
    torch.save(dict(lives=[L["name"] for L in lives], critics=("saved",) + CRITICS, minds=minds, body=F, y0=y0, y1=y1), f"/var/tmp/oab/lead/how_unsure/{sys.argv[1]}.pt")
    S = torch.stack([L["rows"][0][N - 5000 : N : 2] for L in lives]).to(dev)
    m = call(P[0], norm(S, 0)).clamp(-1, 1)
    draws = [SIG * torch.randn_like(m) for _ in range(8)]  # the first four and the last four are the two reads

    def slope_at(W, x, u, e1):
        """Slope in the act u of pay + worth of the landing, by the learnt body."""
        with torch.enable_grad():
            u = u.detach().requires_grad_()
            y = vmap(says)(F, torch.cat((norm(x, 0), u.clamp(-1, 1)), 2)) * y1 + y0
            n1 = norm(x + y[..., :17], 0)
            m1 = call(P[0], n1).clamp(-1, 1)
            to = y[..., 17] + disc * sum(worth(W, torch.cat((n1, (m1 + z).clamp(-1, 1)), 2))[..., 0] for z in (e1, -e1)) / 2
            return torch.autograd.grad(to.sum(), u)[0]

    G, H = {}, {}  # G: (two separate reads, lives, places, joints)
    for name, W in zip(("saved",) + CRITICS, minds):
        reads, bends = [], []
        for e in draws:
            two = [torch.cat([slope_at(W, x, y + w * z, z.roll(1, 1)) for x, y, z in zip(*(q.split(250, 1) for q in (S, m, e)))], 1) for w in (1, -1)]
            reads.append((two[0] + two[1]) / 2)
            bends.append(-((two[0] - two[1]) * e).mean(1) / (2 * SIG ** 2))
        G[name] = torch.stack(reads)
        H[name] = torch.stack(bends).mean(0).cpu().numpy()  # lives, joints
    free = (m.abs() < .9).float()  # joints of commands that can move both ways
    mean = lambda y: ((y * free).sum((1, 2)) / free.sum((1, 2))).cpu().numpy()

    def apart(x, y):
        """Mean product of the smooth parts: the factors under separate draws, both ways round."""
        a, b = (z.view(2, 4, *z.shape[1:]).mean(1) for z in (x, y))
        return mean((a[0] * b[1] + a[1] * b[0]) / 2)

    alike = lambda x, y: mean((x * y).mean(0))  # the first form
    change = {k: v - G["saved"] for k, v in G.items()}
    say = lambda x: f"{x.mean():8.3f} ± {x.std(ddof=1) / J ** .5:6.3f} (median {np.median(x):7.3f})"
    root = lambda x, h: f"{max(np.median(x), 0) ** .5 / h:.3f}"
    print(f"{sys.argv[1]}, {J} lives; squares of slopes a joint, mean ± error over lives; then the spread sqrt(P)/H of the median life at H = 12.5, 15, 18.5")
    odd, new, own = G["odd"] - G["even"], G["24a"] - G["24b"], {k: v - G["tape"] for k, v in G.items()}
    for title, f in (("separate draws", apart), ("one draw, as first run", alike)):
        print("  " + title)
        out = {"size of the saved slope, squared": f(G["saved"], G["saved"]), "slope the two 24s share": f(G["24a"], G["24b"]),
               "saved slope with that of the 24s": (f(G["saved"], G["24a"]) + f(G["saved"], G["24b"])) / 2,
               "ERROR of the saved slope, by the 24s": f(change["24a"], change["24b"]), "ERROR by scratch": f(change["new1"], change["new2"]),
               "ERROR of the whole tape's critic, by the 24s": f(own["24a"], own["24b"]),
               "luck of 24": f(new, new) / 2, "luck of the tape, by its halves": f(odd, odd) / 4}
        for k, x in out.items():
            print(f"   {k:46s} {say(x)} | " + " ".join(root(x, h) for h in (12.5, 15, 18.5)))
        a, b = out["ERROR of the saved slope, by the 24s"], out["luck of the tape, by its halves"]
        print(f"   over lives, rank correlation of the true error with the tape's own reading {np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1]:+.2f}")
    print("   bend a joint by critic (median life, mean of joints): " + ", ".join(f"{k} {np.median(h.mean(1)):.1f}" for k, h in H.items()))
    was = call(P[1], norm(S, 1)).clamp(-1, 1)
    print(f"   the life's own commands moved over its last ten episodes by {say(mean((m - was) ** 2))} squared, a joint")


if __name__ == "__main__":
    main()
