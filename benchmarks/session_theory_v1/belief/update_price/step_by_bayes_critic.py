"""Does a step along the slope of the Bayes critic earn more than one along the saved critic's?

Critics of one life at one save (argument: 39 or 49), all reading the same tape: the saved one; the posterior
of rows_as_equations.py centred on it; and the posterior centred on nought.  lam by evidence.  The posterior is
kept as one change of the weights, so its slope in the acts can be read anywhere.  The rule moves by
+ and - that slope (averaged over two opposite act noises), each scaled to rms .03 over the life's last 5,000
places.  Pay from 24 common episodes a rule, act noise .1; the simulator only measures.
Half the difference of + and - is the slope of pay along the critic's direction; half their sum less the
standing rule is the bend.

Guesses fixed before running (lead, 28 Dec): the posterior centred on nought has over 1.5 times the saved
critic's half difference (50%); its forward step gains on the standing rule on average at 39 (45%) and at 49 (30%).
If it is no better than the saved critic, a truer fit of the rows does not by itself give a better move.
"""
import glob
import os
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD, short_life_name  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
SIG, dev = .1, torch.device("cuda")
LAMS, ROWS, EPS, STEP = (1e-1, 1e-2, 1e-3, 1e-4), 16000, 24, .03
CRITICS = ("saved", "Bayes on saved", "Bayes on nought")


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
    i = {"39": 1, "49": 0}[sys.argv[1]]
    moves = []
    if True:
        for n, L in enumerate(lives):
            S, A, R, Sn = (x[: L["n"][i]].to(dev) for x in L["rows"])
            N, gam, net = L["n"][i], L["g"], L["q"][i].net
            nrm = lambda x, e=i: ((x - L["om"][e].to(dev)) / L["os"][e].to(dev)).clamp(-10, 10)
            m = lambda x, e: L["nets"][e](nrm(x, e)).clamp(-1, 1)

            def rows(at):
                """H Q, r, and the parts of H: (weight, tangent)."""
                q, X = tangent(net, torch.cat((nrm(S[at]), A[at]), 1))
                e, mn, parts = SIG * torch.randn_like(A[at]), m(Sn[at], i), [(1.0, X)]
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
                F = torch.linalg.cholesky(M)
                half = 2 * F.diagonal().double().log().sum().item()
                w1 = torch.cholesky_solve(one_[:, None], F)[:, 0]
                for c, y in enumerate((pay - hq, pay)):
                    w = torch.cholesky_solve(y[:, None], F)[:, 0]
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
            moves.append(dW)
    oneq = lives[0]["q"][i].net
    Q0 = stack_module_state([L["q"][i].net for L in lives])[0]
    Q0 = {k: v.detach() for k, v in Q0.items()}
    worth = vmap(lambda p, x: functional_call(oneq, (p, {}), (x,)))
    T = [{k: torch.stack([mv[c][k] for mv in moves]) for k in Q0} for c in (0, 1)]
    whole = lambda x: worth(Q0, x)[..., 0]
    told = lambda t, x: torch.func.jvp(lambda p: worth(p, x)[..., 0], (Q0,), (t,))[1]
    critics = (whole, lambda x: whole(x) + told(T[0], x), lambda x: told(T[1], x))

    def slopes(x, m, e):
        """The slope in the acts of each critic at places (lives, rows, 17)."""
        nx, out = norm(x, i), []
        for q in critics:
            g = 0
            for z in (e, -e):
                with torch.enable_grad():
                    u = (m + z).requires_grad_()
                    g = g + torch.autograd.grad(q(torch.cat((nx, u.clamp(-1, 1)), 2)).sum(), u)[0] / 2
            out.append(g)
        return torch.stack(out)  # critics, lives, rows, 6

    S = torch.stack([L["rows"][0][L["n"][i] - 5000 : L["n"][i]] for L in lives]).to(dev)
    m = rule(S, i)
    g = slopes(S, m, SIG * torch.randn_like(m))
    size = STEP / g.square().mean((2, 3), True).sqrt()
    flat = (g * size).flatten(2)
    alike = [((flat[a] * flat[b]).sum(1) / flat[a].norm(dim=1) / flat[b].norm(dim=1)).mean().item() for a, b in ((0, 1), (0, 2), (1, 2))]
    K = 1 + 2 * len(CRITICS)
    env = make_mujoco_vector_env("HalfCheetah-v4", J * K * EPS, num_threads=8)
    o = env.reset(seed=[5000 + e for _ in range(J * K) for e in range(EPS)])[0]
    Z = torch.randn(1000, 2, 1, 1, EPS, 6, generator=torch.Generator(device=dev).manual_seed(9), device=dev) * SIG
    G = np.zeros(J * K * EPS)
    signs = torch.tensor([0] + [1, -1] * len(CRITICS), device=dev).view(1, K, 1, 1)
    of = torch.tensor([0] + [c for c in range(len(CRITICS)) for _ in (0, 1)], device=dev)
    for t in range(1000):
        x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J, K * EPS, 17)
        m = rule(x, i)
        e = Z[t, 1].expand(J, K, EPS, 6)
        g = (slopes(x, m, e.flatten(1, 2)) * size).view(len(CRITICS), J, K, EPS, 6)
        g = g[of, :, torch.arange(K, device=dev)].transpose(0, 1)
        a = ((m.view(J, K, EPS, 6) + signs * g).clamp(-1, 1) + Z[t, 0]).clamp(-1, 1)
        o, pay, _, _, _ = env.step(a.flatten(0, 2).cpu().numpy())
        G += pay
    G = G.reshape(J, K, EPS).mean(2)
    say = lambda x: f"{x.mean():+6.0f} ± {x.std(ddof=1) / J ** .5:3.0f} (median {np.median(x):+5.0f}, up {(x > 0).sum():2d}/{J})"
    print(f"rule of {sys.argv[1]}, standing pay {G[:, 0].mean():.0f}; likeness of directions saved/on saved {alike[0]:+.2f}, saved/on nought {alike[1]:+.2f}, the two {alike[2]:+.2f}")
    half = []
    for c, name in enumerate(CRITICS):
        f, b = G[:, 1 + 2 * c] - G[:, 0], G[:, 2 + 2 * c] - G[:, 0]
        half.append((f - b) / 2)
        print(f"   {name:16s} forward {say(f)} | half difference {say(half[-1])} | bend {say((f + b) / 2)}")
    for c in (1, 2):
        print(f"   {CRITICS[c]} less saved, half difference {say(half[c] - half[0])}; forward {say(G[:, 1 + 2 * c] - G[:, 1])}")


if __name__ == "__main__":
    main()
