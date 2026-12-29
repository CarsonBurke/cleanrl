"""Items 260, 279: one belief that holds the tie's own error, on the same saved lives as landing_marks_bayes_v2.py (job 50337).

effect_k(state) = tied part + error of the tie, both unknown maps of the state with their own ridge prior. The landing mark z (r + b_{k-1}(s') - b_k(s))
tells the tied part with little luck; lived mark minus landing mark tells the tie's whole error at that reach, with all the luck. Each error map is one
shared set of weights, so rows that share an error are not counted as separate (Astra's break of independent errors). Error at reach k is read whole, not
summed over links. Landing marks are remade with the newest b for all past rows, so the error learnt is that of the b in use. No weight or switch time is
set: ridge sizes of both maps, "no error" among them, are weighed by past pre-act score on the lived mark.
ONE = tied + error (no-error included); LUCK, LANDING, BOTH as in v2.
GUESSES (lead, before running), share of the true square. ONE at 3: turns 2k-10k at least .43 (LANDING had .48, LUCK .19), 30k-100k at least .29 (LUCK .29,
LANDING .17). At 10: 2k-10k within .03 of LANDING's .03; 30k-100k .04-.06 (LUCK .04). At 30 and 100 nothing separable from 0: the error is as hard to
see there as the pay itself. If ONE is below LUCK late at 3 or 10 by 2 SE, 279 does not carry over to state-wise errors as built here.
By hand (measuring): reaches, maps, ridge sizes.
"""
import argparse, os, sys, time
import numpy as np, torch
from torch.utils.tensorboard import SummaryWriter
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from foretold_effects_v1 import RUN, O, A, EP, redraw_luck, check_luck  # noqa: E402

KS = (1, 3, 10, 30, 100); LAMB = (1., 30., 1000.)
LAMS = (1., 30., 300., 3e3, 1e5)
SETS = ("constant", "straight", "wide")
PER = 2                                    # lives solved at once


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp-name", default="landing_marks_bayes_v3"); args = ap.parse_args()
    configure_runtime(); dev = torch.device("cuda"); t0 = time.time()
    tr = torch.load(f"{RUN}/traj_life.pt", map_location="cpu", weights_only=False)
    life = tr["life"].to(dev); L, T = life.shape[:2]; nE = T // EP; nK, nl, ns = len(KS), len(LAMS), len(SETS)
    z = redraw_luck(L, T, dev); assert min(check_luck(tr, z, life[..., :O], life[..., O:O + A], dev)) > .95
    norms = torch.as_tensor(tr["s_norms_eps"], device=dev).float()
    nh = ns * nl; nexp = 2 * nh + nh * nh + 1
    def fit(life, z, norms):      # lives are solved apart from each other; a few at a time only saves memory
        L = life.shape[0]
        z = z.view(L, nE, EP, A); obs = life[..., :O].reshape(L, nE, EP, O); aft = life[..., O + A:2 * O + A].reshape(L, nE, EP, O); lamb = torch.tensor(LAMB, device=dev, dtype=torch.float64); pay = life[..., 40].reshape(L, nE, EP)
        c = torch.cat([torch.zeros(L, nE, 1, device=dev), pay.cumsum(2)], 2); tt = torch.arange(EP, device=dev)
        G = torch.stack([c[:, :, (tt + k).clamp(max=EP)] - c[:, :, :EP] for k in KS], -1)      # pay over k turns
        ok = torch.stack([(tt + k <= EP).float() for k in KS], -1)                               # whole window in the episode [EP,K]
        gen = torch.Generator(device=dev).manual_seed(1)
        F = 512; w1 = torch.randn(O, F, device=dev, generator=gen); b1 = torch.randn(F, device=dev, generator=gen)
        def feats(s, x):
            one = torch.ones_like(x[..., :1])
            if s == 0: return one
            lin = torch.cat([one, x], -1) / (O + 1) ** .5
            if s == 1: return lin
            h = torch.nn.functional.silu(x @ w1 * ((.5, 1.)[s - 2] / O ** .5 * 2) + b1) / F ** .5
            return torch.cat([lin, h], -1) / 2 ** .5
        lam = torch.tensor(LAMS, device=dev)
        B = torch.zeros(L, nE, EP, nK, device=dev)                       # pay foretold before the act
        X = torch.zeros(L, nE, EP, nK, A, device=dev); var = torch.ones(L, nE, nK, device=dev)
        logw = torch.zeros(L, nK, nexp, device=dev, dtype=torch.float64); berr = torch.zeros(L, nK, len(LAMB), device=dev, dtype=torch.float64)
        out = torch.zeros(nE, L, nK, nexp + 4, 3, device=dev, dtype=torch.float64)   # [.., experts, none, MIX][score, P.X, P^2] a turn
        for e in range(1, nE):
            nm = norms[e - 1]; mu, sd = nm[:, None, None, :O], nm[:, None, None, O:]
            x = ((obs[:, :e + 1] - mu) / sd).clamp(-10, 10)
            xn = ((aft[:, :e] - mu) / sd).clamp(-10, 10)
            # the tie: b_k solved in a row from finished rows, for each ridge size; the size used is the one whose past forecasts of G were best
            phb = feats(2, x); f = phb.shape[-1]; now_ = phb[:, :e].reshape(L, -1, f); r = pay[:, :e].reshape(L, -1, 1); rm = r.mean(1, keepdim=True)
            d_ = phb[:, :e].double(); M = (d_.mT @ d_).sum(1)[:, None] + lamb[None, :, None, None] * torch.eye(f, device=dev, dtype=torch.float64)
            ch = torch.linalg.cholesky(M); c0 = torch.cholesky_solve(torch.bmm(now_.mT, r - rm).double()[:, None].expand(-1, len(LAMB), -1, -1), ch)
            cross = sum(torch.bmm(d_[:, q].mT, feats(2, xn[:, q]).double()) for q in range(e))
            Tr = torch.cholesky_solve(cross.double()[:, None].expand(-1, len(LAMB), -1, -1), ch)
            lead = berr.argmin(-1) if e > 1 else torch.ones((L, nK), device=dev, dtype=torch.long)
            wk, prv, Bl, Y = c0, torch.zeros_like(c0), [], []; at = torch.arange(L, device=dev)
            for k in range(1, max(KS) + 1):
                if k in KS:
                    j = KS.index(k); Bl.append((phb[:, None, e] @ wk.float())[..., 0] + k * rm)   # [L,nb,EP]
                    wp = prv[at, lead[:, j]].float()
                    Y.append((r - rm + torch.stack([feats(2, xn[:, q]) @ wp for q in range(e)], 1).reshape(L, -1, 1) - now_ @ wk[at, lead[:, j]].float())[..., 0])
                prv = wk; wk = c0 + Tr @ wk
            Bl = torch.stack(Bl, 1); b = Bl[at[:, None], torch.arange(nK, device=dev)[None], lead]
            Y = (z[:, :e].reshape(L, -1, 1, A) * torch.stack(Y, -1)[..., None]).view(L, e, EP, nK, A)      # landing marks
            # moments of each past episode, summed in float64 and shared by both marks and all reaches (float32 sums lose the ridge of 1)
            wts, mks = [], []
            for kind in range(3):
                if kind == 2:      # lived minus landing: the tie's own error
                    mk = (X[:, :e] - Y) * ok[:, :, None]; vr = mk.square().mean(-1).sum(2) / ok.sum(0) + 1e-12
                    wt = (1 / vr).double(); wts.append(wt / wt.mean(1, keepdim=True)); mks.append(mk.double()); continue
                mk = Y if kind else X[:, :e]; vr = mk.square().mean(-1).mean(2) + 1e-12 if kind else var[:, :e]
                wt = (1 / vr).double(); wts.append(wt / wt.mean(1, keepdim=True)); mks.append((mk if kind else mk * ok[:, :, None]).double())
            got = [[], [], []]
            for s in range(ns):
                ph = feats(s, x); f = ph.shape[-1]; old, new = ph[:, :e].double(), ph[:, e]; S = old.mT @ old; eye = torch.eye(f, device=dev, dtype=torch.float64)
                for kind in range(3):
                    rhs = torch.einsum("lqtf,lqtko,lqk->lkfo", old, mks[kind], wts[kind]); gk = []
                    for k in range(nK):
                        cut = old[:, :, EP - KS[k] + 1:] if kind != 1 and KS[k] > 1 else None      # rows whose window leaves the episode
                        Sk = S if cut is None else S - cut.mT @ cut
                        Mx = torch.einsum("lqfg,lq->lfg", Sk, wts[kind][:, :, k])[:, None] + lam.double()[None, :, None, None] * eye
                        beta = torch.cholesky_solve(rhs[:, k][:, None].expand(L, nl, f, A), torch.linalg.cholesky(Mx)).float()
                        gk.append(torch.einsum("ltf,lnfo->lnto", new, beta))
                    got[kind].append(torch.stack(gk, 1))
            ps = got[0] + got[1]; tied, err = torch.cat(got[1], 2), torch.cat(got[2], 2); ps.append((tied[:, :, :, None] + err[:, :, None]).flatten(2, 3))
            P = torch.cat(ps + [torch.zeros_like(ps[0][:, :, :1])], 2)                                    # [L,K,nexp,EP,A]
            g = G[:, e].permute(0, 2, 1); m = ok.T[None]
            B[:, e] = b.permute(0, 2, 1)
            xe = z[:, e][:, None] * (g - b)[..., None]; X[:, e] = xe.permute(0, 2, 1, 3)         # [L,K,EP,A]
            non = torch.full_like(logw, -torch.inf); mixes = []
            for sl in ((0, nh), (nh, 2 * nh), (0, 2 * nh), (nh, nexp - 1)):
                q = non.clone(); q[..., sl[0]:sl[1]] = logw[..., sl[0]:sl[1]]; q[..., -1] = logw[..., -1]; mixes.append(torch.einsum("lkn,lknta->lkta", torch.softmax(q, -1).float(), P))
            P = torch.cat([P, torch.stack(mixes, 2)], 2)
            n = m.sum(-1); px = ((P * xe[:, :, None]).sum(-1) * m[:, :, None]).sum(-1) / n[..., None]
            pp = (P.square().sum(-1) * m[:, :, None]).sum(-1) / n[..., None]
            out[e] = torch.stack([2 * px - pp, px, pp], -1).double()
            var[:, e] = (xe.square().mean(-1) * m).sum(-1) / n
            prev = var[:, e - 1] if e > 1 else var[:, e]
            logw += (out[e, :, :, :nexp, 0] * n[..., None] / (2 * prev[..., None])) if e > 1 else 0
            berr += (((g[:, :, None] - Bl) ** 2 * m[:, :, None]).sum(-1) / n[..., None] / prev[..., None]).double()
            if e == 1: var[:, 0] = var[:, 1]
            if (e + 1) % 25 == 0: print(f"  episode {e + 1}, {time.time() - t0:.0f}s, vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        return out, var, logw, berr
    parts = [fit(life[q:q + PER], z[q:q + PER], norms[:, q:q + PER]) for q in range(0, L, PER)]
    out = torch.cat([q[0] for q in parts], 1); var, logw, berr = (torch.cat([q[i] for q in parts]) for i in (1, 2, 3))
    a, v, W = out.cpu().numpy(), var.sqrt().cpu().numpy(), torch.softmax(logw, -1).cpu().numpy()
    np.savez(f"{RUN}/{args.exp_name}.npz", out=a, spread=v, weights=W); assert np.isfinite(a).all()
    tag = int(time.time())
    names = [f"{q} {s} {l:g}" for q in ("luck", "landing") for s in SETS for l in LAMS]; names += [f"{a_} + error {b_[5:]}" for a_ in names[nh:] for b_ in names[:nh]] + ["none", "LUCK", "LANDING", "BOTH", "ONE"]
    for i in (nexp, nexp + 1, nexp + 2, nexp + 3):
        w = SummaryWriter(f"runs/HalfCheetah-v4__{args.exp_name}_{names[i]}__1__{tag}")
        for e in range(1, nE):
            for j, k in enumerate(KS): w.add_scalar(f"score/k{k}", a[e, :, j, i, 0].mean(), (e + 1) * EP)
        w.close()
    true = (.00325, .0065, .113, 2.25, 15.)
    for lo, hi in ((2, 10), (10, 30), (30, 100)):
        print(f"\n=== turns {lo}k-{hi}k: pre-act score a turn, mean +- SE over 8 lives [lives above 0], share of the true square, gain")
        for j, k in enumerate(KS):
            d = a[lo:hi, :, j]; sc = d.mean(0)[..., 0]; m, se = sc.mean(0), sc.std(0, ddof=1) / L ** .5; line = f"k{k:<4d}"
            for i in (nexp, nexp + 1, nexp + 2, nexp + 3):
                g_ = d[..., i, 1].mean() / max(d[..., i, 2].mean(), 1e-30)
                line += f" | {names[i]} {m[i]:+.3g}+-{se[i]:.2g} [{(sc[:, i] > 0).sum()}] share {m[i] / true[j]:+.3f} gain {g_:.2f} (sized {g_ * d[..., i, 1].mean() / true[j]:.3f})"
            dt = [(lambda q: q.mean() / (q.std(ddof=1) / L ** .5))(sc[:, nexp + 3] - sc[:, u]) for u in (nexp, nexp + 1)]; b_ = nh + int(m[nh:nexp - 1].argmax()); print(line + f" | ONE-LUCK t {dt[0]:+.1f} ONE-LANDING t {dt[1]:+.1f} | hindsight best {names[b_]} share {m[b_] / true[j]:+.3f}")
    print("weight at the end on luck / tie without error / tie with error:", *(np.round(W[:, :, p:q].sum(-1).mean(0), 2) for p, q in ((0, nh), (nh, 2 * nh), (2 * nh, nexp - 1))), "| ridge of the tie, by reach:", [LAMB[int(i)] for i in berr.mean(0).argmin(-1)])
    print(f"wall {time.time() - t0:.0f}s, vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G")


if __name__ == "__main__":
    main()
