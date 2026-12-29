"""Is a life's critic behind its own tape?  Hold the rule still, go on fitting, and watch its claims.

The critic saved at 39 (and at 49) goes on learning with the life's own one-turn loss, rate and rows, but the
rule stands still at the saved one.  Its claimed slope along d = rule 49 - rule 39 is set against the true
slope, known from 48 fresh episodes a point (climb_in_the_misses, job 49622: +1174 at 39, -676 at 49).
Arms: the whole tape so far, and its last 10,000 rows.  Adam starts anew.  No simulator here.
d was made in answer to rows of this tape, which leans claims along it upwards; at 49 the truth is downwards,
so a claim that turns negative there does so against that lean.  At 39 a rise alone proves less.

Guesses fixed before running (lead, 28 Dec), whole tape, 10,000 updates: the mean claim at 39 passes +250
(60%); the mean claim at 49 turns negative (45%).
If neither, the critic is not behind its tape: it lacks rows, not fitting.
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
STOPS, BATCH, LR = (0, 100, 300, 1000, 3000, 10000), 512, 3e-4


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

    oneq = lives[0]["q"][0].net
    PQ = [stack_module_state([L["q"][i].net for L in lives])[0] for i in (0, 1)]
    worth = vmap(lambda p, x: functional_call(oneq, (p, {}), (x,)))

    ref = np.load("/var/tmp/oab/lead/climb_in_the_misses.npz")["true"]
    assert len(ref) == J
    arms = [(i, last) for i in (1, 0) for last in (0, 10000)]
    N = J * len(arms)
    tape = [torch.stack([L["rows"][k][:50000] for L in lives]).to(dev) for k in range(4)]
    who = torch.arange(J, device=dev).repeat(len(arms))
    hi = torch.tensor([L["n"][i] for i, _ in arms for L in lives], device=dev)
    lo = torch.tensor([L["n"][i] - last if last else 0 for i, last in arms for L in lives], device=dev)
    ends = torch.tensor([i for i, _ in arms for _ in lives], device=dev)
    PA = {k: torch.cat([P[i][k] for i, _ in arms]) for k in P[0]}
    W = {k: torch.cat([PQ[i][k] for i, _ in arms]).clone() for k in PQ[0]}
    mu, sd = (torch.cat([x[i] for i, _ in arms]) for x in (om, os_))
    nrm = lambda x: ((x - mu) / sd).clamp(-10, 10)
    disc = torch.tensor([L["g"] for L in lives], device=dev)[who][:, None]
    rho = torch.stack([tape[2][w, h - 5000 : h].mean() for w, h in zip(who, hi)])[:, None]
    M1, M2 = ({k: torch.zeros_like(v) for k, v in W.items()} for _ in range(2))

    def claim():
        out = []
        for a, (i, _) in enumerate(arms):
            S = torch.stack([L["rows"][0][L["n"][i] - 5000 : L["n"][i]] for L in lives]).to(dev)
            m, d, nx = rule(S, i), rule(S, 0) - rule(S, 1), norm(S, i)
            c = 0
            for sign in (1, -1):
                with torch.enable_grad():
                    u = (m + sign * eps).requires_grad_()
                    q = worth({k: v[a * J : (a + 1) * J] for k, v in W.items()}, torch.cat((nx, u.clamp(-1, 1)), 2))
                    c = c + 500 * (torch.autograd.grad(q.sum(), u)[0] * d).sum(2).mean(1)
            out.append(c.cpu().numpy())
        return out

    def loss(p, x, y):
        q = functional_call(oneq, (p, {}), (x,))[:, 0]
        return 0.5 * (q - y).square().mean()

    slope = vmap(torch.func.grad(loss))
    torch.manual_seed(1)
    eps, seen = SIG * torch.randn(5000, 6, device=dev), []
    for t in range(STOPS[-1] + 1):
        if t in STOPS:
            seen.append(claim())
        at = lo[:, None] + (torch.rand(N, BATCH, device=dev) * (hi - lo)[:, None]).long()
        S, A, R, Sn = (x[who[:, None], at] for x in tape)
        nx = torch.cat((nrm(S), A), 2)
        sn = nrm(Sn)
        an = (call(PA, sn).clamp(-1, 1) + SIG * torch.randn_like(A)).clamp(-1, 1)
        q, v = worth(W, torch.cat((nx, torch.cat((sn, an), 2)), 1))[..., 0].chunk(2, 1)
        miss = R.view(N, -1) + disc * v - rho - q
        rho = rho + 3e-3 * miss.mean(1, True)
        g = slope(W, nx, q + miss - q.mean(1, True))
        size = sum(x.flatten(1).square().sum(1) for x in g.values()).sqrt()
        cut = (0.5 / (size + 1e-6)).clamp(max=1)
        for k, x in g.items():
            x = x * cut.view(-1, *[1] * (x.dim() - 1))
            M1[k].lerp_(x, .1)
            M2[k].lerp_(x * x, .001)
            W[k] -= LR * (M1[k] / (1 - .9 ** (t + 1))) / ((M2[k] / (1 - .999 ** (t + 1))).sqrt() + 1e-8)
    for a, (i, last) in enumerate(arms):
        tr = ref[:, i]
        print(f"rule and critic of {'39' if i else '49'}, {'last 10k rows' if last else 'whole tape'}; true mean {tr.mean():+.0f}, median {np.median(tr):+.0f}")
        for n, c in zip(STOPS, seen):
            c = c[a]
            print(f"   {n:5d} updates: claim {c.mean():+6.0f} ± {c.std(ddof=1) / J ** .5:4.0f}  median {np.median(c):+6.0f}  sign right {(c * tr > 0).sum():2d}/{J}  tie with truth {np.corrcoef(c, tr)[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
