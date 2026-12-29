"""The best write in place of many small steps: how much slope does a life's own tape hold?

Rule held still at the saved one (39, 49).  The critic may change along the tangent of its own weights (all
linear layers): dQ(x) = k(x, X) w, k(x, y) = grad Q(x) . grad Q(y).  The weights w solve the one-turn equations
of 8,000 rows drawn from the whole tape at one go,
    [C (K(X, X) - g K(X', X)) + lam k0 I] w = C miss,    C takes off the mean, k0 the mean of k(x, x),
which is where endless small steps with a pull lam to the saved critic would end.  X' is s' with the saved
rule's act, mean of two opposite noises.  The claim along d = rule 49 - rule 39 is set against the true slope
(job 49622), beside 10,000 more Adam steps on the whole tape (job 49628: +304 at 39, -16 at 49).
lam is chosen life by life by the least one-turn miss on 2,000 other rows of the tape; no pay is looked at.

Guesses fixed before running (lead, 28 Dec), chosen lam: mean claim at 39 above +500 (45%), at 49 below -150
(45%).  If neither end beats Adam's claim, the rows are what is short, not the write.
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
LAMS, ROWS, HELD, TEST = (1e-1, 1e-2, 1e-3, 1e-4), 8000, 2000, 2000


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
        out = np.zeros((J, len(LAMS) + 1, 2))
        for n, L in enumerate(lives):
            S, A, R, Sn = (x[: L["n"][i]].to(dev) for x in L["rows"])
            nrm = lambda x, e=i: ((x - L["om"][e].to(dev)) / L["os"][e].to(dev)).clamp(-10, 10)
            m = lambda x, e: L["nets"][e](nrm(x, e)).clamp(-1, 1)
            net = L["q"][i].net
            at = torch.randperm(len(S), device=dev)[: ROWS + HELD]
            s, sn = S[at], Sn[at]
            q, X = tangent(net, torch.cat((nrm(s), A[at]), 1))
            e, mn = SIG * torch.randn_like(A[at]), m(sn, i)
            v, Kn = 0, 0
            Xt = [(h[:ROWS], g[:ROWS]) for h, g in X]
            for sign in (1, -1):
                v1, X1 = tangent(net, torch.cat((nrm(sn), (mn + sign * e).clamp(-1, 1)), 1))
                v, Kn = v + v1 / 2, Kn + kernel(X1, Xt) / 2
            Kx = kernel(X, Xt)
            H, miss = Kx - L["g"] * Kn, R[at].view(-1) + L["g"] * v - q
            k0 = Kx[:ROWS].diagonal().mean()
            c, b = H[:ROWS].mean(0), miss[:ROWS].mean()
            x = S[-5000:][torch.randperm(5000, device=dev)[:TEST]]
            mx = m(x, i)
            step, u = .05 * (m(x, 0) - m(x, 1)), mx + SIG * torch.randn_like(mx)
            up, dn = (tangent(net, torch.cat((nrm(x), (u + z * step).clamp(-1, 1)), 1)) for z in (1, -1))
            row = (kernel(up[1], Xt) - kernel(dn[1], Xt)).mean(0) * 1000 / .1
            was = ((up[0] - dn[0]).mean() * 1000 / .1).item()
            left = lambda w: (miss[ROWS:] - H[ROWS:] @ w - (miss[ROWS:] - H[ROWS:] @ w).mean()).square().mean().sqrt().item()
            out[n, 0] = was, left(torch.zeros(ROWS, device=dev))
            for k, lam in enumerate(LAMS):
                M = H[:ROWS] - c
                M.diagonal().add_(lam * k0)
                w = torch.linalg.solve(M, miss[:ROWS] - b)
                out[n, k + 1] = was + (row @ w).item(), left(w)
        tr = ref[:, i]
        pick = out[:, :, 1].argmin(1)
        table = [("saved critic", out[:, 0])] + [(f"lam {lam:.0e}", out[:, k + 1]) for k, lam in enumerate(LAMS)] + [("chosen", out[np.arange(J), pick])]
        print(f"rule and critic of {end}; true mean {tr.mean():+.0f}, median {np.median(tr):+.0f}; lam chosen, times each (none first): {np.bincount(pick, minlength=len(LAMS) + 1).tolist()}")
        for name, x in table:
            y = x[:, 0]
            print(f"   {name:12s} claim {y.mean():+6.0f} ± {y.std(ddof=1) / J ** .5:4.0f}  median {np.median(y):+6.0f}  sign right {(y * tr > 0).sum():2d}/{J}  tie with truth {np.corrcoef(y, tr)[0, 1]:+.2f}  held-out miss {x[:, 1].mean():.3f}")


if __name__ == "__main__":
    main()
