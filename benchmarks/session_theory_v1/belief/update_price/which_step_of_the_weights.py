"""Which way of moving the weights issues the change of acts that pays?

what_the_net_issues.py: at rms .03 the landing slope pays +193 / +135 when acts are moved directly, +8 / +17 when
Adam moves the shared net along it, +115 / +116 when the net is fitted by least squares to issue that change.
The move of weights that gains most for a given mean square change of the acts at the places lived solves
F d = J'g, F = J'J there: the natural step of a Gaussian rule, priced by how far the acts move and not by how far
the weights do.  How near must it be solved?  One life each, all scaled to rms .03 on the last 5,000 places:
  direct, adam (tape), fitted: as before
  plain   d = J'g on the last 5,000 rows (what conjugate gradients begin with)
  cg10, cg50        that many rounds of conjugate gradients on the last 5,000 rows
  cg50 tape         the same with 5,000 places drawn evenly from the tape
True gain, promise and cosine as before; 24 common episodes a rule; the simulator only measures.  Argument: 39 or 49.

Guesses fixed before running (lead, 28 Dec), both ages pooled: cg50 gains no less than fitted less 30 (60%); cg10
gains over 70 (60%); plain gains less than half of direct (65%); cg50 tape within 40 of cg50 (50%).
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
EPS, TURNS, BATCH, SIZES = 24, 6000, 512, (.03,)
LAST = 5000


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

    def told(x, u, e1):
        """r + h at the landing, by the learnt body, after act u; the standing rule from there on."""
        y = body(torch.cat((norm(x, i), u.clamp(-1, 1)), 2))
        x = x + y[..., :17]
        m1, n1 = rule(x, i), norm(x, i)
        return y[..., 17] + disc * sum(worth(Q0, torch.cat((n1, (m1 + z).clamp(-1, 1)), 2))[..., 0] for z in (e1, -e1)) / 2

    def slopes(x, m, e):
        with torch.enable_grad():
            u = m.detach().requires_grad_()
            return torch.autograd.grad(sum(told(x, u + z, e.roll(1, 1)).sum() for z in (e, -e)) / 2, u)[0]

    noise = lambda m: SIG * torch.randn_like(m)
    acts = lambda W, x: call(W, norm(x, i)).clamp(-1, 1)
    near = tS[:, N - LAST : N]
    m_near = rule(near, i)
    field = sum(slopes(near, m_near, noise(m_near)) for _ in range(8)) / 8
    unit = 1 / slopes(near, m_near, noise(m_near)).square().mean((1, 2), True).sqrt()
    rms = lambda W: (acts(W, near) - m_near).square().mean((1, 2)).sqrt()

    def adam(start, push, lr, steps, stop=None):
        """push(W, t): the slope to go down. With stop, each life keeps the weights at which its acts first moved that far."""
        W, (a1, a2) = {k: v.clone() for k, v in start.items()}, ({k: torch.zeros_like(v) for k, v in start.items()} for _ in range(2))
        kept, done, took = {k: v.clone() for k, v in start.items()}, torch.zeros(J, dtype=torch.bool, device=dev), torch.zeros(J, device=dev)
        for t in range(1, steps + 1):
            for k, x in push(W, t).items():
                a1[k].lerp_(x, .1)
                a2[k].lerp_(x * x, .001)
                W[k] -= lr(t) * (a1[k] / (1 - .9 ** t)) / ((a2[k] / (1 - .999 ** t)).sqrt() + 1e-8)
            if stop is not None:
                now = rms(W)
                first = (now >= stop) & ~done
                back = torch.where(first, stop / now, 0.)
                for k in W:
                    b = back.view(-1, *[1] * (W[k].dim() - 1))
                    kept[k] = torch.where(b > 0, start[k] + b * (W[k] - start[k]), kept[k])
                took[first], done = t, done | first
                if done.all():
                    break
        if stop is not None:  # a life that never got that far is taken where it ended
            for k in W:
                kept[k] = torch.where(done.view(-1, *[1] * (W[k].dim() - 1)), kept[k], W[k])
        return (W if stop is None else kept), took, (~done).sum().item()

    pull = lambda W, x, y: torch.func.grad(lambda w: (acts(w, x) * y).mean((1, 2)).sum())(W)
    lane = torch.arange(J, device=dev)[:, None]

    def climb(low):
        def push(W, t):
            x = tS[lane, torch.randint(low, N, (J, BATCH), device=dev)]
            m = acts(W, x)
            return pull(W, x, -slopes(x, m, noise(m)))
        return push

    def fit(size):
        goal = (m_near + size * unit * field).clamp(-1, 1)

        def push(W, t):
            at = torch.randint(LAST, (J, BATCH), device=dev)
            return pull(W, near[lane, at], 2 * (acts(W, near[lane, at]) - goal[lane, at]))
        return push

    dot = lambda a, b: sum((a[k] * b[k]).flatten(1).sum(1) for k in a)
    plus = lambda a, c, b: {k: a[k] + c.view(-1, *[1] * (a[k].dim() - 1)) * b[k] for k in a}
    size = SIZES[0]

    def solve(x, g, rounds):
        """d after each number of rounds of conjugate gradients on J'J d = J'g at places x."""
        turned = lambda v: torch.func.jvp(lambda w: acts(w, x), (P[i],), (v,))[1]
        d, res = {k: torch.zeros_like(v) for k, v in P[i].items()}, pull(P[i], x, g)
        way, rr, out = res, dot(res, res), [res]
        for t in range(1, max(rounds) + 1):
            Fv = pull(P[i], x, turned(way))
            step = rr / dot(way, Fv)
            d, res = plus(d, step, way), plus(res, -step, Fv)
            new = dot(res, res)
            way, rr = plus(res, new / rr, way), new
            if t in rounds:
                out.append(d)
                jd = turned(d)
                print(f"   {t} rounds: share of g issued on those places {((jd * g).sum((1, 2)) / (jd.square().sum((1, 2)) * g.square().sum((1, 2))).sqrt()).mean():.3f} (cosine)")
        return out

    def scaled(d):
        c = torch.full((J,), 1e-4, device=dev) / dot(d, d).sqrt()
        for _ in range(12):  # the acts are nearly straight in c at this size
            c = c * size / rms(plus(P[i], c, d))
        W = plus(P[i], c, d)
        assert ((rms(W) / size - 1).abs() < .05).all(), rms(W)
        return W

    W, took, short = adam(P[i], climb(0), lambda t: 1e-5, 1500, size)
    assert short == 0
    moves, nets_of = [("direct", size), ("adam", size)], [P[i], W]
    moves.append(("fitted", size))
    nets_of.append(adam(P[i], fit(size), lambda t: 1e-3 * (1 - (t - 1) / 3000), 3000)[0])
    even = tS[lane, torch.randint(N, (J, LAST), device=dev)]
    m_even = rule(even, i)
    field_even = sum(slopes(even, m_even, noise(m_even)) for _ in range(8)) / 8
    for names, x, g, rounds in ((("plain", "cg10", "cg50"), near, field, (10, 50)), (("", "cg50 tape"), even, field_even, (50,))):
        for name, d in zip(names, solve(x, g, rounds)):
            if name:
                moves.append((name, size))
                nets_of.append(scaled(d))
    K, D = 1 + len(moves), len(SIZES)
    much = torch.tensor(SIZES, device=dev).view(1, D, 1, 1)
    # all rules of all lives in one pass: weights of (life, rule)
    every = {k: torch.stack([P[i][k], *[w[k] for w in nets_of]], 1).flatten(0, 1) for k in P[i]}

    def issue(x, e):
        """x (lives, rules, episodes, 17), e of the same: the act each rule means there."""
        n = norm(x.flatten(1, 2), i).view(J * K, EPS, 17)
        m = call(every, n).clamp(-1, 1).view(J, K, EPS, 6)
        d = slopes(x[:, 1 : 1 + D].flatten(1, 2), m[:, 1 : 1 + D].flatten(1, 2), e[:, 1 : 1 + D].flatten(1, 2)) * unit
        m[:, 1 : 1 + D] = (m[:, 1 : 1 + D] + much * d.view(J, D, EPS, 6)).clamp(-1, 1)
        return m

    env = make_mujoco_vector_env("HalfCheetah-v4", J * K * EPS, num_threads=8)
    o = env.reset(seed=[5000 + e for _ in range(J * K) for e in range(EPS)])[0]
    Z = torch.randn(1000, 3, 1, 1, EPS, 6, generator=torch.Generator(device=dev).manual_seed(9), device=dev) * SIG
    G, at_p, dots = np.zeros(J * K * EPS), torch.zeros(J, K, device=dev), torch.zeros(J, K, K, device=dev)
    for t in range(1000):
        x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J, K, EPS, 17)
        z, e, e1 = (Z[t, k].expand(J, K, EPS, 6) for k in range(3))
        to = issue(x, e)
        if t % 2 == 0:  # every rule at the places of the standing one
            x0 = x[:, :1].expand(-1, K, -1, -1)
            there = issue(x0, e)
            claim = told(x0.flatten(1, 2), (there + z).flatten(1, 2), e1.flatten(1, 2)).view(J, K, EPS).mean(2)
            at_p += 2 * (claim - claim[:, :1])
            d = (there - there[:, :1]).flatten(2)
            dots += d @ d.mT / (500 * EPS * 6)
        o, pay, _, _, _ = env.step((to + z).clamp(-1, 1).view(-1, 6).cpu().numpy())
        G += pay
    G, at_p, dots = G.reshape(J, K, EPS).mean(2), at_p.cpu().numpy(), dots.cpu().numpy()
    say = lambda x: f"{x.mean():+6.0f} ± {x.std(ddof=1) / J ** .5:3.0f} ({np.median(x):+5.0f})"
    print(f"rule of {sys.argv[1]}, standing pay {G[:, 0].mean():.0f}; mean ± error over {J} lives (median)")
    for k, (way, size) in enumerate(moves, 1):
        gain, far, ref = G[:, k] - G[:, 0], dots[:, k, k] ** .5, 1 + SIZES.index(size)
        cos = dots[:, k, ref] / (far * dots[:, ref, ref] ** .5)
        print(f"   {way:9s} {size:.2f}: gain {say(gain)}, up {(gain > 0).sum()}/{J} | promise {say(at_p[:, k])} | rms {far.mean():.3f} | cosine with direct {cos.mean():+.2f} ({cos.min():+.2f} to {cos.max():+.2f}) | gain less direct's {say(G[:, k] - G[:, ref])}")


if __name__ == "__main__":
    main()
