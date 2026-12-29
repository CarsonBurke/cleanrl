"""The Bayes critic read through the landing: does it keep its promises?

As where_a_promise_goes.py (gain = promise + places x promise + places x old miss), landing slope, two critics of
each life: the saved one, and the posterior mean of rows_as_equations.py (16,000 rows of the tape as exact
equations, kernel of the saved critic's tangent, pull by the evidence), centred on nought or on the saved critic.
Why: what costs a move is the old critic's miss at new places, and on rows not yet lived the Bayes critic misses
by .92 where the saved one misses by 2.41.  Its own slope in the act was poor (step_by_bayes_critic), but the
landing slope does not use that.  Moves of rms .03, .1, .2; 24 common episodes a rule; simulator only measures.
Arguments: 39 or 49; nought or saved (the centre).

Guesses fixed before running (lead, 28 Dec), centre nought: at .1 the old misses cost less than half of the saved
critic's (65%); the gain at .1 is over 150 higher (50%); at .03 its gain is no higher (55%).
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
EPS, TURNS, BATCH, SIZES = 24, 6000, 512, (.03, .1, .2)
CRITICS, LAMS, ROWS = ("saved", "Bayes"), (1e-1, 1e-2, 1e-3, 1e-4), 16000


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

    def tangent(net, x):
        """Q(x), and for each linear layer its input and the slope of Q in its output."""
        ins, outs = [], []
        hooks = [l.register_forward_hook(lambda l, i, o: ins.append(i[0].detach()) or outs.append(o)) for l in net.modules() if isinstance(l, torch.nn.Linear)]
        with torch.enable_grad():
            q = net(x.clone().requires_grad_())[:, 0]
            back = torch.autograd.grad(q.sum(), outs)
        for h in hooks:
            h.remove()
        return q.detach(), list(zip(ins, back))

    kernel = lambda a, b: sum((ga @ gb.T) * (ha @ hb.T + 1) for (ha, ga), (hb, gb) in zip(a, b))
    torch.manual_seed(1)
    centre, moved = {"saved": 0, "nought": 1}[sys.argv[2]], []
    for n, L in enumerate(lives):
        S, A, R, Sn = (x[: L["n"][i]].to(dev) for x in L["rows"])
        gam, net = L["g"], L["q"][i].net
        nrm = lambda x, e=i: ((x - L["om"][e].to(dev)) / L["os"][e].to(dev)).clamp(-10, 10)
        m_ = lambda x, e: L["nets"][e](nrm(x, e)).clamp(-1, 1)

        def rows(at):
            """H Q, r, and the parts of H: (weight, tangent)."""
            q, X = tangent(net, torch.cat((nrm(S[at]), A[at]), 1))
            e, mn, parts = SIG * torch.randn_like(A[at]), m_(Sn[at], i), [(1.0, X)]
            for sign in (1, -1):
                v, Y = tangent(net, torch.cat((nrm(Sn[at]), (mn + sign * e).clamp(-1, 1)), 1))
                q = q - gam * v / 2
                parts.append((-gam / 2, Y))
            return q, R[at].view(-1), parts

        cross = lambda a, b: sum(x * y * kernel(X, Y) for x, X in a for y, Y in b)
        hq, pay, X = rows(torch.randperm(N, device=dev)[:ROWS])
        G = cross(X, X)
        k0, one_ = G.diagonal().mean(), torch.ones(ROWS, device=dev)
        best = [(-np.inf, None)] * 2
        for lam in LAMS:
            M = G.clone()
            M.diagonal().add_(lam * k0)
            chol = torch.linalg.cholesky(M)
            half = 2 * chol.diagonal().double().log().sum().item()
            w1 = torch.cholesky_solve(one_[:, None], chol)[:, 0]
            for c, y in enumerate((pay - hq, pay)):
                w = torch.cholesky_solve(y[:, None], chol)[:, 0]
                w = w - w1 * (w.sum() / w1.sum())
                ev = -0.5 * ROWS * np.log((y @ w).item() / ROWS) - 0.5 * half
                best[c] = max(best[c], (ev, w), key=lambda p: p[0])
        names = [k for k, l in net.named_modules() if isinstance(l, torch.nn.Linear)]
        dW = []
        for _, w in best:
            t = {k: torch.zeros_like(v) for k, v in net.state_dict().items()}
            for z, Y in X:
                for k, (h, g) in zip(names, Y):
                    gw = g * (w * z)[:, None]
                    t[k + ".weight"] += gw.T @ h
                    t[k + ".bias"] += gw.sum(0)
            dW.append(t)
        moved.append(dW[centre])
    T = {k: torch.stack([w[k] for w in moved]) for k in Q0}
    change = lambda x: torch.func.jvp(lambda p: worth(p, x)[..., 0], (Q0,), (T,))[1]
    minds = (lambda x: worth(Q0, x)[..., 0], change if centre else lambda x: worth(Q0, x)[..., 0] + change(x))

    def high(c, x, e1):
        m1, n1 = rule(x, i), norm(x, i)
        return disc * sum(minds[c](torch.cat((n1, (m1 + z).clamp(-1, 1)), 2)) for z in (e1, -e1)) / 2

    def told(c, x, u, e1):
        """r + h at the landing, by the learnt body, after act u."""
        y = body(torch.cat((norm(x, i), u.clamp(-1, 1)), 2))
        return y[..., 17] + high(c, x + y[..., :17], e1)

    def slopes(x, m, e):
        out = []
        for c in (0, 1):
            g = 0
            for z in (e, -e):
                with torch.enable_grad():
                    u = (m + z).requires_grad_()
                    g = g + torch.autograd.grad(told(c, x, u, e.roll(1, 1)).sum(), u)[0] / 2
            out.append(g)
        return torch.stack(out)

    S = torch.stack([L["rows"][0][L["n"][i] - 5000 : L["n"][i]] for L in lives]).to(dev)
    m = rule(S, i)
    g = slopes(S, m, SIG * torch.randn_like(m))
    unit = 1 / g.square().mean((2, 3), True).sqrt()
    moves = [(c, size) for c in range(2) for size in SIZES]
    K = 1 + len(moves)
    of = torch.tensor([0] + [c for c, _ in moves], device=dev)
    much = torch.tensor([0.0] + [x for _, x in moves], device=dev).view(1, K, 1, 1)
    env = make_mujoco_vector_env("HalfCheetah-v4", J * K * EPS, num_threads=8)
    o = env.reset(seed=[5000 + e for _ in range(J * K) for e in range(EPS)])[0]
    Z = torch.randn(1000, 3, 1, 1, EPS, 6, generator=torch.Generator(device=dev).manual_seed(9), device=dev) * SIG
    G, at_p, at_q = np.zeros(J * K * EPS), torch.zeros(J, K, device=dev), torch.zeros(J, K, device=dev)
    for t in range(1000):
        x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J, K * EPS, 17)
        m = rule(x, i)
        z, e, e1 = (Z[t, k].expand(J, K, EPS, 6).flatten(1, 2) for k in range(3))
        g = (slopes(x, m, e) * unit).view(2, J, K, EPS, 6)
        own = g[of, :, torch.arange(K, device=dev)].transpose(0, 1)
        to = (m.view(J, K, EPS, 6) + much * own).clamp(-1, 1)
        by = lambda both: torch.stack(both).view(2, J, K, EPS)[of, :, torch.arange(K, device=dev)].mean(2).T
        at_q += by([told(c, x, to.flatten(1, 2) + z, e1) - told(c, x, m + z, e1) for c in (0, 1)])
        # every move again at the places of the standing rule
        x0, m0 = x[:, :EPS], m[:, :EPS]
        all_to = (m0[:, None] + much * g[of, :, 0].transpose(0, 1)).clamp(-1, 1).flatten(1, 2)
        far = lambda y: y[:, None].expand(-1, K, *y.shape[1:]).flatten(1, 2)
        at_p += by([told(c, far(x0), all_to + z, e1) - told(c, far(x0), far(m0) + z, e1) for c in (0, 1)])
        a = (to.flatten(1, 2) + z).clamp(-1, 1)
        o, pay, _, _, info = env.step(a.flatten(0, 1).cpu().numpy())
        G += pay
    last = np.stack(info["final_observation"]) if "final_observation" in info else o
    ends = [high(c, torch.from_numpy(np.asarray(last, np.float32)).to(dev).view(J, K * EPS, 17), e1).view(J, K, EPS).mean(2).cpu().numpy() for c in (0, 1)]
    G, at_p, at_q = G.reshape(J, K, EPS).mean(2), at_p.cpu().numpy(), at_q.cpu().numpy()
    say = lambda x: f"{x.mean():+6.0f} ± {x.std(ddof=1) / J ** .5:3.0f} ({np.median(x):+5.0f})"
    print(f"rule of {sys.argv[1]}, centre {sys.argv[2]}, standing pay {G[:, 0].mean():.0f}; mean ± error over {J} lives (median)")
    for k, (c, size) in enumerate(moves, 1):
        gain, dh = G[:, k] - G[:, 0], ends[c][:, k] - ends[c][:, 0]
        print(f"   {CRITICS[c]:8s} {size:.2f}: gain {say(gain)} | promise {say(at_p[:, k])} | places x promise {say(at_q[:, k] - at_p[:, k])} | places x old miss {say(gain + dh - at_q[:, k])} | h at the end {say(dh)}")

    for k in range(1, 4):
        print(f"   Bayes less saved at {SIZES[k - 1]:.2f}: gain {say(G[:, k + 3] - G[:, k])}, up {(G[:, k + 3] > G[:, k]).sum()}/{J}")


if __name__ == "__main__":
    main()
