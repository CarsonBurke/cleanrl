"""Item 255 follow-up: the same pre-act score as foretold_effects_v1.py, but the forecast is an exact Bayes update in place of gradient steps.

v1 (job 50264): a 256-wide net on replayed rows scores BELOW nought at every reach, only ~.1 of its one-turn forecast real. Price of one number
in the map state -> effect is spread^2/|a|^2, some hundreds of turns: the net has far more numbers than a life can pay for.
Here p(s) = beta'phi(s) with a Gaussian belief on beta, noise of X taken as Gaussian and known per episode. Beliefs differ in how detailed the map
is (constant; straight in the state; 512 random soft features at two scales = the start kernel of a wide net) and in lambda = noise/size of effect,
the price of a number in turns. 'No effect' is one of them. MIX weighs them all by their past pre-act scores: nothing is picked by hand or in
hindsight. (Overlapping windows count evidence too often, item 249, so the weights are sharper than they should be.)
Each episode is foretold from episodes already over. Saved lives of 50216; measurement only, no simulator.
GUESSES (lead, before running), turns 30k-100k, MIX: k=1 at least a fifth of the true square; k=10 and 30 above nought by 2 SE over the 8 lives,
5-20% of the true square; k=100 not separable. MIX nowhere below nought by 2 SE. Straight-in-state beats the wide maps at 10 and 30.
"""
import argparse, os, sys, time
import numpy as np, torch
from torch.utils.tensorboard import SummaryWriter
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from foretold_effects_v1 import RUN, O, A, EP, KS, redraw_luck, check_luck  # noqa: E402

LAMS = (30., 100., 300., 1e3, 3e3, 1e4, 1e5)
SETS = ("constant", "straight", "wide", "wider scale")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp-name", default="foretold_effects_bayes_v2"); args = ap.parse_args()
    configure_runtime(); dev = torch.device("cuda"); t0 = time.time()
    tr = torch.load(f"{RUN}/traj_life.pt", map_location="cpu", weights_only=False)
    life = tr["life"].to(dev); L, T = life.shape[:2]; nE = T // EP; nK, nl, ns = len(KS), len(LAMS), len(SETS)
    z = redraw_luck(L, T, dev); assert min(check_luck(tr, z, life[..., :O], life[..., O:O + A], dev)) > .95
    z = z.view(L, nE, EP, A); obs = life[..., :O].reshape(L, nE, EP, O); pay = life[..., 40].reshape(L, nE, EP)
    norms = torch.as_tensor(tr["s_norms_eps"], device=dev).float()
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
    nexp = ns * nl + 1; logw = torch.zeros(L, nK, nexp, device=dev, dtype=torch.float64); berr = torch.zeros(L, nK, ns * nl, device=dev, dtype=torch.float64)
    out = torch.zeros(nE, L, nK, nexp + 1, 3, device=dev, dtype=torch.float64)   # [.., experts, none, MIX][score, P.X, P^2] a turn
    for e in range(1, nE):
        nm = norms[e - 1]; mu, sd = nm[:, None, None, :O], nm[:, None, None, O:]
        x = ((obs[:, :e + 1] - mu) / sd).clamp(-10, 10)
        wt = 1 / var[:, :e]; wt = wt / wt.mean(1, keepdim=True)      # [L,e,K] quieter episodes count for more
        ps, bs = [], []
        for s in range(ns):
            ph = feats(s, x); f = ph.shape[-1]; old, new = ph[:, :e].reshape(L, e * EP, f), ph[:, e]
            for_k_p, for_k_b = [], []
            for k in range(nK):
                w = (wt[:, :, None, k] * ok[None, None, :, k]).reshape(L, -1, 1)
                M = torch.bmm((old * w).transpose(1, 2), old)
                gm = (G[:, :e, :, k].reshape(L, -1, 1) * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)
                rhs = torch.bmm((old * w).transpose(1, 2), torch.cat([X[:, :e, :, k].reshape(L, -1, A), G[:, :e, :, k].reshape(L, -1, 1) - gm], -1))
                Mx = M[:, None] + lam[None, :, None, None] * torch.eye(f, device=dev)
                beta = torch.cholesky_solve(rhs[:, None].expand(L, nl, f, A + 1), torch.linalg.cholesky(Mx))
                o = torch.einsum("ltf,lnfo->lnto", new, beta)
                for_k_p.append(o[..., :A]); for_k_b.append(o[..., A] + gm)
            ps.append(torch.stack(for_k_p, 1)); bs.append(torch.stack(for_k_b, 1))          # [L,K,nl,EP,(A)]
        P = torch.cat(ps + [torch.zeros_like(ps[0][:, :, :1])], 2); Bs = torch.cat(bs, 2)   # [L,K,nexp,EP,A]
        lead = berr.argmin(-1) if e > 1 else torch.full((L, nK), nl + 2, device=dev)
        b = Bs.gather(2, lead[..., None, None].expand(L, nK, 1, EP)).squeeze(2)             # [L,K,EP]
        g = G[:, e].permute(0, 2, 1); m = ok.T[None]
        B[:, e] = b.permute(0, 2, 1)
        xe = z[:, e][:, None] * (g - b)[..., None]; X[:, e] = xe.permute(0, 2, 1, 3)         # [L,K,EP,A]
        W = torch.softmax(logw, -1).float(); P = torch.cat([P, torch.einsum("lkn,lknta->lkta", W, P)[:, :, None]], 2)
        n = m.sum(-1); px = ((P * xe[:, :, None]).sum(-1) * m[:, :, None]).sum(-1) / n[..., None]
        pp = (P.square().sum(-1) * m[:, :, None]).sum(-1) / n[..., None]
        out[e] = torch.stack([2 * px - pp, px, pp], -1).double()
        var[:, e] = (xe.square().mean(-1) * m).sum(-1) / n
        prev = var[:, e - 1] if e > 1 else var[:, e]
        logw += (out[e, :, :, :nexp, 0] * n[..., None] / (2 * prev[..., None])) if e > 1 else 0
        berr += (((g[:, :, None] - Bs) ** 2 * m[:, :, None]).sum(-1) / n[..., None] / prev[..., None]).double()
        if e == 1: var[:, 0] = var[:, 1]
        if (e + 1) % 25 == 0: print(f"  episode {e + 1}, {time.time() - t0:.0f}s, vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
    a, v, W = out.cpu().numpy(), var.sqrt().cpu().numpy(), torch.softmax(logw, -1).cpu().numpy()
    np.savez(f"{RUN}/{args.exp_name}.npz", out=a, spread=v, weights=W); assert np.isfinite(a).all()
    tag = int(time.time())
    names = [f"{s} {l:g}" for s in SETS for l in LAMS] + ["none", "MIX"]
    for i in (nl + 3, 2 * nl + 3, nexp):
        w = SummaryWriter(f"runs/HalfCheetah-v4__{args.exp_name}_{names[i].replace(' ', '_')}__1__{tag}")
        for e in range(1, nE):
            for j, k in enumerate(KS): w.add_scalar(f"score/k{k}", a[e, :, j, i, 0].mean(), (e + 1) * EP)
        w.close()
    truth = {k: (x, y) for k, x, y in ((1, .0036, .0029), (3, .006, .007), (10, .104, .122), (30, 2.221, 2.281), (100, 20.06, 9.96))}
    for lo, hi in ((2, 10), (10, 30), (30, 100)):
        print(f"\n=== turns {lo}k-{hi}k: score a turn, mean +- SE over 8 lives [lives above 0 by 2 block SE; lives above 0]")
        for j, k in enumerate(KS):
            d = a[lo:hi, :, j]; sc = d.mean(0)[..., 0]; m, se = sc.mean(0), sc.std(0, ddof=1) / L ** .5
            tl = d[..., 0].mean(0) / (d[..., 0].std(0, ddof=1) / (hi - lo) ** .5 + 1e-30)
            best = [s * nl + int(m[s * nl:(s + 1) * nl].argmax()) for s in range(ns)]
            f = lambda i: f"{m[i]:+.3g}+-{se[i]:.2g} [{(tl[:, i] > 2).sum()};{(sc[:, i] > 0).sum()}]"
            print(f"k{k:<4d} spread {np.sqrt((v[:, lo:hi, j] ** 2).mean()):7.2f} true {truth.get(k)} | MIX {f(nexp)} gain {d[..., nexp, 1].mean() / max(d[..., nexp, 2].mean(), 1e-30):.2f} | hindsight best: "
                  + ", ".join(f"{names[i]} {f(i)}" for i in best))
    print("\nfinal weight by map, mean over lives:"); wm = W.mean(0)
    for j, k in enumerate(KS): print(f"k{k:<4d}", " ".join(f"{s} {wm[j, i * nl:(i + 1) * nl].sum():.2f}" for i, s in enumerate(SETS)), f"none {wm[j, -1]:.2f}")
    print(f"wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
