"""Bayes on the life's rows as exact equations: how much slope does its own tape hold?

The body is sure, so with the rule held still each row says exactly
    r - rho = Q(s, a) - g E_a' Q(s', a'),
the mean over the rule's own act noise.  Birth belief: Q is Gaussian about a centre, with the kernel k of the
saved critic's tangent (all linear layers).  With H the right-hand side as an operator on rows, the posterior
mean is centre + k(x, X) H' (H K H' + lam k0 I)^-1 (r - rho - H centre): symmetric, so unlike the one-turn
fixed point (best_write_on_the_tape, job 49631, which blew up) it always exists.  lam stands for what is left
of the mean over a' (two opposite noises) and of the tangent's own misfit; it is chosen life by life by the
evidence of the same rows.  Two centres: the saved critic (which has seen these rows already) and nought.
16,000 rows of the tape.  Truth from job 49622.  Misses on the next 2,000 rows are shown, not used.

Guesses fixed before running (lead, 28 Dec), centre at the saved critic, lam by evidence: mean claim at 39
above +500 (40%), at 49 below -150 (40%).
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
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
SIG, dev = .1, torch.device("cuda")
LAMS, ROWS, HELD, TEST = (1e1, 1e0, 1e-1, 1e-2, 1e-3, 1e-4), 16000, 2000, 2000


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

    ref = np.load("/var/tmp/oab/lead/climb_in_the_misses.npz")["true"]
    assert len(ref) == J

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
    for i, end in ((1, "39"), (0, "49")):
        out = np.zeros((2, J, len(LAMS) + 1, 3))
        for n, L in enumerate(lives):
            S, A, R, Sn = (x[: L["n"][i] + HELD].to(dev) for x in L["rows"])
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
            hq2, pay2, X2 = rows(torch.arange(N, N + HELD, device=dev))
            G, G2 = cross(X, X), cross(X2, X)
            x = S[N - 5000 : N][torch.randperm(5000, device=dev)[:TEST]]
            mx = m(x, i)
            step, u = .05 * (m(x, 0) - m(x, 1)), mx + SIG * torch.randn_like(mx)
            up, dn = (tangent(net, torch.cat((nrm(x), (u + z * step).clamp(-1, 1)), 1)) for z in (1, -1))
            row = cross([(1e4, up[1]), (-1e4, dn[1])], X).mean(0)
            was = 1e4 * (up[0] - dn[0]).mean().item()
            k0, one_ = G.diagonal().mean(), torch.ones(ROWS, device=dev)
            spread = lambda x: (x - x.mean()).square().mean().sqrt().item()
            for k, lam in enumerate((None, *LAMS)):
                if lam is not None:
                    M = G.clone()
                    M.diagonal().add_(lam * k0)
                    F = torch.linalg.cholesky(M)
                    half = 2 * F.diagonal().double().log().sum().item()
                    w1 = torch.cholesky_solve(one_[:, None], F)[:, 0]
                for c, (y, y2, base) in enumerate(((pay - hq, pay2 - hq2, was), (pay, pay2, 0.0))):
                    if lam is None:
                        out[c, n, 0] = base, spread(y2), -np.inf
                        continue
                    w = torch.cholesky_solve(y[:, None], F)[:, 0]
                    w = w - w1 * (w.sum() / w1.sum())  # rho, with a flat belief
                    out[c, n, k] = base + (row @ w).item(), spread(y2 - G2 @ w), -0.5 * ROWS * np.log((y @ w).item() / ROWS) - 0.5 * half
        tr = ref[:, i]
        print(f"rule and critic of {end}; true mean {tr.mean():+.0f}, median {np.median(tr):+.0f}")
        for c, centre in enumerate(("saved critic", "nought")):
            pick = out[c, :, :, 2].argmax(1)
            print(f"  centre {centre}; lam by evidence, times each {dict(zip(LAMS, np.bincount(pick, minlength=len(LAMS) + 1)[1:].tolist()))}")
            for name, x in [("centre", out[c, :, 0])] + [(f"lam {lam:.0e}", out[c, :, k + 1]) for k, lam in enumerate(LAMS)] + [("by evidence", out[c, np.arange(J), pick])]:
                y = x[:, 0]
                print(f"   {name:12s} claim {y.mean():+6.0f} ± {y.std(ddof=1) / J ** .5:4.0f}  median {np.median(y):+6.0f}  sign right {(y * tr > 0).sum():2d}/{J}  tie with truth {np.corrcoef(y, tr)[0, 1] if y.any() else 0:+.2f}  miss on next rows {x[:, 1].mean():.3f}")


if __name__ == "__main__":
    main()
