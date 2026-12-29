"""landing_marks_bayes_v3.py and _v4.py, made fast: the same measurement from one file.

  v4: (defaults)      v3: --tie-features 512 --tie-ridges 1 30 1000

--tie-features 512 is v3's one-width tie, any other count v4's mixed widths. What changed, all of it arithmetic:
- Gram matrices are true float32 products, an episode at a time, summed in float64. The float32 sums that lost the ridge ran under TF32 (10 bits of
  mantissa), which configure_runtime turns on by default; it is off here, so features are rounded less than in v3 and v4 too.
- The tie's solves use float32 factors, then one correction against the float64 equations. A factorization that fails in float32 is redone in float64.
- The features of a row are made once an episode, and the rows cut at an episode's end are taken off the Gram for all past episodes at once.
"""
import argparse, os, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # shapes grow each episode; the plain cache keeps several times what is used
import numpy as np, torch
from torch.utils.tensorboard import SummaryWriter
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from foretold_effects_v1 import RUN, O, A, EP, redraw_luck, check_luck  # noqa: E402

KS = (1, 3, 10, 30, 100)
LAMS = (1., 30., 300., 3e3, 1e5)
SETS = ("constant", "straight", "wide")
PER = 2                                    # lives solved at once


def gram(a, b):
    """a^T b over all rows, [L,e,EP,f] and [L,e,EP,g] to [L,f,g]: float32 within an episode, float64 across them."""
    tot = torch.zeros(a.shape[0], a.shape[-1], b.shape[-1], device=a.device, dtype=torch.float64)
    for q in range(a.shape[1]): tot += torch.bmm(a[:, q].mT, b[:, q])
    return tot


def factor(M):
    """Inverse of the Cholesky factor of each M, in float32."""
    f = M.shape[-1]; ch, bad = torch.linalg.cholesky_ex(M.float())
    if bad.any(): ch = torch.linalg.cholesky(M).float()
    return torch.linalg.solve_triangular(ch, torch.eye(f, device=M.device).expand_as(ch), upper=False)


def reach_weights(S, C, c, lamb, n):
    """w_k = (S + lamb)^-1 (c + C w_{k-1}) for k = 0..n, w_0 = 0, every ridge: S, C [L,f,f] and c [L,f,1] in float64, to [L,n+1,f,ridges]."""
    L, f = c.shape[:2]; nb = len(lamb)
    Li = factor(S[:, None] + lamb[:, None, None] * torch.eye(f, device=S.device, dtype=S.dtype)); C32 = C.float()[:, None]
    Tr = Li.mT @ (Li @ C32)                                             # the map from w_{k-1} to w_k
    def run(rhs):                                                       # rhs [L,ridges,f,n], one column a reach
        g = (Li.mT @ (Li @ rhs.float())).unbind(-1); w = [g[0]]
        for k in range(1, n): w.append(g[k] + (Tr @ w[-1][..., None])[..., 0])
        return torch.stack(w, -1).double()
    def times(M, W): return (M @ W.transpose(1, 2).reshape(L, f, nb * n)).view(L, f, nb, n).transpose(1, 2)
    first = c[:, None].expand(L, nb, f, n); W = run(first)
    prv = torch.cat([torch.zeros_like(W[..., :1]), W[..., :-1]], -1)
    W = W + run(first + times(C, prv) - times(S, W) - lamb[:, None, None] * W)
    return torch.cat([torch.zeros_like(W[..., :1]), W], -1).permute(0, 3, 2, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp-name", default="landing_marks_bayes_v5")
    ap.add_argument("--tie-features", type=int, default=2048); ap.add_argument("--tie-ridges", type=float, nargs="+", default=[.01, .1, 1., 30.])
    args = ap.parse_args(); LAMB, FB = args.tie_ridges, args.tie_features; start = min(range(len(LAMB)), key=lambda i: abs(LAMB[i] - 30))
    configure_runtime(matmul_precision="highest", allow_tf32=False); dev = torch.device("cuda"); t0 = time.time()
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
        w2 = torch.randn(O, FB, device=dev, generator=gen) * .5 * 8 ** torch.rand(FB, device=dev, generator=gen) * 2 / O ** .5; b2 = torch.randn(FB, device=dev, generator=gen)
        def tie(x):
            if FB == F: return feats(2, x)
            return torch.cat([torch.ones_like(x[..., :1]) / (O + 1) ** .5, x / (O + 1) ** .5, torch.nn.functional.silu(x @ w2 + b2) / FB ** .5], -1) / 2 ** .5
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
            phb, phn = tie(x), tie(xn); f = phb.shape[-1]; now_ = phb[:, :e].reshape(L, -1, f); r = pay[:, :e].reshape(L, -1, 1); rm = r.mean(1, keepdim=True)
            W = reach_weights(gram(phb[:, :e], phb[:, :e]), gram(phb[:, :e], phn), gram(phb[:, :e], (r - rm).view(L, e, EP, 1)), lamb, max(KS)).float()
            lead = berr.argmin(-1) if e > 1 else torch.full((L, nK), start, device=dev)
            at = torch.arange(L, device=dev)[:, None]; ks = torch.tensor(KS, device=dev)
            Bl = (phb[:, e] @ W[:, ks].transpose(1, 2).reshape(L, f, -1)).view(L, EP, nK, -1).permute(0, 2, 3, 1) + (ks * rm[:, 0])[..., None, None]   # [L,K,nb,EP]
            b = Bl[at, torch.arange(nK, device=dev), lead]
            Y = r - rm + phn.view(L, -1, f) @ W[at, ks - 1, :, lead].mT - now_ @ W[at, ks, :, lead].mT
            del phb, phn, now_, W
            Y = (z[:, :e].reshape(L, -1, 1, A) * Y[..., None]).view(L, e, EP, nK, A)      # landing marks
            # moments of each past episode, shared by all marks and reaches
            wts, mks = [], []
            for kind in range(3):
                if kind == 2:      # lived minus landing: the tie's own error
                    mk = (X[:, :e] - Y) * ok[:, :, None]; vr = mk.square().mean(-1).sum(2) / ok.sum(0) + 1e-12
                    wt = (1 / vr).double(); wts.append(wt / wt.mean(1, keepdim=True)); mks.append(mk); continue
                mk = Y if kind else X[:, :e]; vr = mk.square().mean(-1).mean(2) + 1e-12 if kind else var[:, :e]
                wt = (1 / vr).double(); wts.append(wt / wt.mean(1, keepdim=True)); mks.append(mk if kind else mk * ok[:, :, None])
            got = [[], [], []]; wt = torch.stack(wts, 1)                                         # [L,3,e,K]
            wmk = torch.stack([mk * w[:, :, None, :, None].float() for mk, w in zip(mks, wts)], 3).flatten(3)      # [L,e,EP,3*K*A]
            for s in range(ns):
                ph = feats(s, x); f = ph.shape[-1]; old, new = ph[:, :e], ph[:, e]; eye = torch.eye(f, device=dev, dtype=torch.float64)
                S = torch.bmm(old.flatten(0, 1).mT, old.flatten(0, 1)).double().view(L, e, f * f)
                rhs = gram(old, wmk).view(L, f, 3, nK, A).permute(0, 2, 3, 1, 4)
                Mx = (wt.transpose(2, 3).reshape(L, 3 * nK, e) @ S).view(L, 3, nK, f, f); del S
                for k in range(nK):      # rows whose window leaves the episode
                    if KS[k] == 1: continue
                    cut = old[:, :, EP - KS[k] + 1:]
                    for kind in (0, 2): Mx[:, kind, k] -= torch.bmm((cut * wt[:, kind, :, k, None, None].float()).flatten(1, 2).mT, cut.flatten(1, 2))
                ch = torch.linalg.cholesky(Mx[:, :, :, None] + lam.double()[:, None, None] * eye)
                beta = torch.cholesky_solve(rhs[:, :, :, None].expand(L, 3, nK, nl, f, A), ch).float()
                for kind in range(3): got[kind].append(torch.einsum("ltf,lknfo->lknto", new, beta[:, kind]))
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
    print("weight at the end on luck / tie without error / tie with error:", *(np.round(W[:, :, p:q].sum(-1).mean(0), 2) for p, q in ((0, nh), (nh, 2 * nh), (2 * nh, nexp - 1))), "| ridge of the tie, by reach, all lives:", [[LAMB[int(i)] for i in q] for q in berr.argmin(-1).T])
    print(f"wall {time.time() - t0:.0f}s, vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G")


if __name__ == "__main__":
    main()
