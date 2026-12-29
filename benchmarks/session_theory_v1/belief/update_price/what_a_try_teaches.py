"""What does living a try teach the critic about it?

p the saved rule, q the rule moved by rms .1 along the landing slope of the saved critic.  The critic is taught
on for 5,000 updates, the rule held at p, on the life's tape plus k = 0, 1, 3 or 10 episodes lived by q (rows
drawn evenly, one-turn lessons, so q's rows need no weights).  Each critic then says what the same q is worth:
its promise D summed over p's places, and over q's places.  By the identity (where_a_promise_goes) the true gain
is the second plus the misses left at q's places, so a critic that has learnt q's places says the gain there.
True gain: 24 other common episodes of p and q.  Simulator only measures and lives the k episodes.
Argument: 39 or 49.

Guesses fixed before running (lead, 28 Dec): with k = 3 the mean gap between the claim at q's places and the gain
is under half of that at k = 0 (60%), and the tie of claim and gain over lives passes +.5 (45%).
If ten episodes hardly close it, news is not what this critic lacks either; its form is.
"""
import glob
import os
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD, short_life_name  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet, make_mlp  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("landing", "handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
SIG, dev = .1, torch.device("cuda")
EPS, TURNS, BATCH, SIZE = 24, 6000, 512, .1
TRIES, SETTLE = (0, 1, 3, 10), 5000


@torch.no_grad()
def main():
    configure_runtime()
    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        cks = [os.path.join(rd, f"ckpt_ep{e}.pt") for e in (49, 39)]
        if any(k in bn for k in SKIP) or not all(map(os.path.exists, cks)):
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
        lives.append(dict(name=short_life_name(bn), nets=nets, om=[c["obs_mean"].float() for c in C], os=[c["obs_std"].float() for c in C],
                          q=qs, n=n, g=C[0]["args"].get("gamma") or 1.0, rows=[D[k].float() for k in ("S", "A", "R", "Sn")]))
    J = len(lives)
    one = lives[0]["nets"][0]
    P = [stack_module_state([L["nets"][i] for L in lives])[0] for i in (0, 1)]
    call = vmap(lambda p, x: functional_call(one, (p, {}), (x,)))
    om = [torch.stack([L["om"][i] for L in lives])[:, None] for i in (0, 1)]
    os_ = [torch.stack([L["os"][i] for L in lives])[:, None] for i in (0, 1)]
    norm = lambda s, i: ((s - om[i]) / os_[i]).clamp(-10, 10)
    rule = lambda s, i: call(P[i], norm(s, i)).clamp(-1, 1)

    i = {"39": 1, "49": 0}[sys.argv[1]]
    oneq = lives[0]["q"][i].net
    Q0 = stack_module_state([L["q"][i].net for L in lives])[0]
    Q0 = {k: v.detach() for k, v in Q0.items()}
    worth = vmap(lambda p, x: functional_call(oneq, (p, {}), (x,)))
    disc = torch.tensor([L["g"] for L in lives], device=dev)[:, None]

    # The body, as the life's rows so far tell it: (s, a) -> change of s in its own spread, and pay.
    N = lives[0]["n"][i]
    assert all(L["n"][i] == N for L in lives)
    tS, tA, tR, tN = (torch.stack([L["rows"][k][: N + 2000] for L in lives]).to(dev) for k in range(4))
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
    body = lambda x: vmap(says)(F, x) * y1 + y0
    miss = (vmap(says)(F, x_all[:, N:]) - y_all[:, N:]).square().mean(1)
    fit = 1 - miss / y_all[:, N:].var(1)
    print(f"body on the next 2,000 rows, share of the spread told: change of s {fit[:, :17].mean():.3f} (worst reading {fit[:, :17].mean(0).min():.3f}), pay {fit[:, 17].mean():.3f}")

    def high(p, x, e1):
        m1, n1 = rule(x, i), norm(x, i)
        return disc * sum(worth(p, torch.cat((n1, (m1 + z).clamp(-1, 1)), 2))[..., 0] for z in (e1, -e1)) / 2

    def told(p, x, u, e1):
        """r + h at the landing, by the learnt body, after act u."""
        y = body(torch.cat((norm(x, i), u.clamp(-1, 1)), 2))
        return y[..., 17] + high(p, x + y[..., :17], e1)

    def slope_at(x, m, e):
        g = 0
        for z in (e, -e):
            with torch.enable_grad():
                u = (m + z).requires_grad_()
                g = g + torch.autograd.grad(told(Q0, x, u, e.roll(1, 1)).sum(), u)[0] / 2
        return g

    S = tS[:, N - 5000 : N]
    m = rule(S, i)
    unit = SIZE / slope_at(S, m, SIG * torch.randn_like(m)).square().mean((1, 2), True).sqrt()
    more = TRIES[-1]
    n_env = 2 * EPS + more  # p, q, and the episodes to learn from
    env = make_mujoco_vector_env("HalfCheetah-v4", J * n_env, num_threads=8)
    seeds = [5000 + e for e in range(EPS)] * 2 + [9000 + e for e in range(more)]
    o = env.reset(seed=seeds * J)[0]
    make = torch.Generator(device=dev).manual_seed(9)
    G, rows, walk = np.zeros(J * n_env), [], []
    for t in range(1000):
        x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J, n_env, 17)
        z, e = (torch.randn(2, n_env, 6, generator=make, device=dev) * SIG)
        z[EPS : 2 * EPS], e[EPS : 2 * EPS] = z[:EPS].clone(), e[:EPS].clone()
        z, e = z.expand(J, n_env, 6), e.expand(J, n_env, 6)
        m = rule(x, i)
        to = (m + unit * slope_at(x, m, e)).clamp(-1, 1)
        if t % 10 == 5:
            walk.append((x[:, : 2 * EPS], m[:, : 2 * EPS] + z[:, : 2 * EPS], to[:, : 2 * EPS] + z[:, : 2 * EPS], e[:, : 2 * EPS]))
        a = (torch.cat((m[:, :EPS], to[:, EPS:]), 1) + z).clamp(-1, 1)
        o, pay, _, _, info = env.step(a.flatten(0, 1).cpu().numpy())
        G += pay
        after = np.stack(info["final_observation"]) if t == 999 else o
        after = torch.from_numpy(np.asarray(after, np.float32)).to(dev).view(J, n_env, 17)
        pays = torch.from_numpy(np.asarray(pay, np.float32)).to(dev).view(J, n_env, 1)
        rows.append([y[:, 2 * EPS :] for y in (x, a, pays, after)])
    G = G.reshape(J, n_env)
    gain = G[:, EPS : 2 * EPS].mean(1) - G[:, :EPS].mean(1)
    new = [torch.stack(y, 2).flatten(1, 2) for y in zip(*rows)]  # lives, episodes x turns
    fS, fA, fR, fN = (torch.cat((old[:, :N].reshape(J, N, -1), y), 1) for old, y in zip((tS, tA, tR, tN), new))
    fx, fsn, fR = torch.cat((norm(fS, i), fA), 2), norm(fN, i), fR[..., 0]

    V = len(TRIES)  # every critic of every life at once
    far = lambda y: y.repeat(V, *[1] * (y.dim() - 1))
    W = {k: far(v).clone() for k, v in Q0.items()}
    PA = {k: far(v) for k, v in P[i].items()}
    upto = torch.tensor([N + 1000 * k for k in TRIES], device=dev).repeat_interleave(J)[:, None]
    of = lane.repeat(V, 1)
    rho, gam = far(fR[:, N - 5000 : N].mean(1, True)), far(disc)
    lesson = vmap(torch.func.grad(lambda p, x, y: 0.5 * (functional_call(oneq, (p, {}), (x,))[:, 0] - y).square().mean()))
    M1, M2 = ({k: torch.zeros_like(v) for k, v in W.items()} for _ in range(2))
    for t in range(1, SETTLE + 1):
        at = (torch.rand(J * V, BATCH, device=dev) * upto).long()
        x, sn = fx[of, at], fsn[of, at]
        an = (call(PA, sn).clamp(-1, 1) + SIG * torch.randn(J * V, BATCH, 6, device=dev)).clamp(-1, 1)
        q, v = worth(W, torch.cat((x, torch.cat((sn, an), 2)), 1))[..., 0].chunk(2, 1)
        off = fR[of, at] + gam * v - rho - q
        rho = rho + 3e-3 * off.mean(1, True)
        g = lesson(W, x, q + off - q.mean(1, True))
        cut = (0.5 / (sum(y.flatten(1).square().sum(1) for y in g.values()).sqrt() + 1e-6)).clamp(max=1)
        for k, y in g.items():
            y = y * cut.view(-1, *[1] * (y.dim() - 1))
            M1[k].lerp_(y, .1)
            M2[k].lerp_(y * y, .001)
            W[k] -= 3e-4 * (M1[k] / (1 - .9 ** t)) / ((M2[k] / (1 - .999 ** t)).sqrt() + 1e-8)

    say = lambda x: f"{x.mean():+6.0f} ± {x.std(ddof=1) / J ** .5:3.0f} ({np.median(x):+5.0f})"
    print(f"rule of {sys.argv[1]}, pay of p {G[:, :EPS].mean():.0f}; true gain of q {say(gain)}, spread over lives {gain.std(ddof=1):.0f}, own error {np.median((G[:, EPS : 2 * EPS] - G[:, :EPS]).std(1, ddof=1)) / EPS ** .5:.0f}")
    minds = [("saved critic", Q0)] + [(f"k = {k:2d}", {n: y[v * J : (v + 1) * J] for n, y in W.items()}) for v, k in enumerate(TRIES)]
    for name, p in minds:
        d = 10 * sum((told(p, x, b, e) - told(p, x, a, e)) for x, a, b, e in walk)  # lives, episodes
        for where, c in (("p", d[:, :EPS]), ("q", d[:, EPS:])):
            c = c.mean(1).cpu().numpy()
            print(f"   {name:12s} claim at {where}'s places {say(c)} | less the gain {say(c - gain)} | tie with gain {np.corrcoef(c, gain)[0, 1]:+.2f} | sign right {(c * gain > 0).sum():2d}/{J}")


if __name__ == "__main__":
    main()
