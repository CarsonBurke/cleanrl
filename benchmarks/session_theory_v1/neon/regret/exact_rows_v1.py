"""Is the luck in our readings our own? Lived rows as exact equations, against the same fit with the agent's own later luck left in.

Body and pay are deterministic given (state, act), and the agent knows its own actor. So Q_k(s,a) = r + mean over the actor's OWN luck of Q_{k-1}(s', .)
holds exactly on every lived row, at the real landing s', for today's actor, whatever actor lived the row. Three fits, same features of (state, act), same
rows, same ridges, solved exactly for k = 1..100:
  EXACT  own luck averaged at s', actor of today    LIVED  the next act really taken in its place    SUMMED  the lived pay over k turns as target
Effect of an act's luck foretold = slope of Q_k in the act x .1 x chance of not being clipped. Graded before the act on the unbiased mark z(G - b), as in
landing_marks_bayes_v4.py (job 50349), whose LUCK and LANDING are shown for the same episodes. No drawn world: one-step equations on lived rows only.
GUESSES (lead, before running), share of the true square, turns 30k-100k: EXACT .55 at 3 (LUCK .31), .15 at 10 (LUCK .045), .03 at 30. LIVED below EXACT
at 10, SUMMED far below both at 10. Astra's rival: the equations are met in sample long before the slope is right; past 10 turns the slope, not luck, limits.
SECOND QUESTION (after job 50369; --features 512 and 8192): late in a life the fit misses rows it learnt from nearly as badly as new ones, so is the "noise" a
function too small for its equations? GUESS (lead): EXACT at 3 turns, 30k-100k, goes from .07 to .35 or more with 8192 and below nought with 512.
THIRD QUESTION (--last 3, 10, 30: learn from the last episodes only; a diagnosis, not a window to install): does the function run out because it must also fit
the states and acts of long-gone actors? GUESS (lead): at 3 turns, 30k-100k, 2048 features: .30 with the last 10 (all: .08), less with 3.
By hand (measuring): reaches, features, ridges, 16 draws for the own-luck mean (+- pairs), 16 episodes graded.
"""
import argparse, os, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np, torch
from torch.utils.tensorboard import SummaryWriter
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v2 import FlatLayout, mlp_fwd_only  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from foretold_effects_v1 import RUN, O, A, EP, redraw_luck, check_luck  # noqa: E402
from landing_marks_bayes_v5 import gram, factor, reach_weights  # noqa: E402

KS = (1, 3, 10, 30, 100); LAMB = (.001, .01, .1, 1., 10.); DRAWS = 16
EPS = (2, 4, 6, 9, 12, 16, 20, 25, 29, 35, 45, 55, 65, 75, 85, 95); ARMS = ("EXACT", "LIVED", "SUMMED")
TRUE = (.00325, .0065, .113, 2.25, 15.)


def main():
    global KS, LAMB
    ap = argparse.ArgumentParser(); ap.add_argument("--exp-name", default="exact_rows_v1"); ap.add_argument("--features", type=int, default=2048); ap.add_argument("--ridges", type=float, nargs=5, default=LAMB); ap.add_argument("--reaches", type=int, default=5); ap.add_argument("--last", type=int, default=100)
    args = ap.parse_args(); LAMB = tuple(args.ridges); KS = KS[:args.reaches]; FB = args.features; PER = 2 if FB <= 2048 else 1
    configure_runtime(matmul_precision="highest", allow_tf32=False); dev = torch.device("cuda"); t0 = time.time()
    tr = torch.load(f"{RUN}/traj_life.pt", map_location="cpu", weights_only=False); lay = FlatLayout(O, (128, 128), A)
    life = tr["life"].to(dev); L, T = life.shape[:2]; nE = T // EP; nK, nb = len(KS), len(LAMB)
    z = redraw_luck(L, T, dev); assert min(check_luck(tr, z, life[..., :O], life[..., O:O + A], dev)) > .95
    z = z.view(L, nE, EP, A); norms = torch.as_tensor(tr["s_norms_eps"], device=dev).float(); acts = tr["act_P_eps"]
    obs, act, aft, pay = (q.view(L, nE, EP, -1) for q in (life[..., :O], life[..., O:O + A], life[..., O + A:2 * O + A], life[..., 40:41]))
    c = torch.cat([torch.zeros(L, nE, 1, device=dev), pay[..., 0].cumsum(2)], 2); tt = torch.arange(EP, device=dev)
    G = torch.stack([c[:, :, (tt + k).clamp(max=EP)] - c[:, :, :EP] for k in KS], -1); ok = torch.stack([(tt + k <= EP).float() for k in KS], -1)
    gen = torch.Generator(device=dev).manual_seed(1); I = O + A
    w = torch.randn(I, FB, device=dev, generator=gen) * .5 * 8 ** torch.rand(FB, device=dev, generator=gen) * 2 / I ** .5; b0 = torch.randn(FB, device=dev, generator=gen)
    half = torch.randn(DRAWS // 2, A, device=dev, generator=gen); draws = torch.cat([half, -half]); silu = torch.nn.functional.silu
    def phi(x, a):
        u = torch.cat([x, a], -1); return torch.cat([torch.ones_like(u[..., :1]) / (I + 1) ** .5, u / (I + 1) ** .5, silu(u @ w + b0) / FB ** .5], -1) / 2 ** .5
    lamb = torch.tensor(LAMB, device=dev, dtype=torch.float64); ks = torch.tensor(KS, device=dev)
    out = torch.zeros(len(EPS), L, len(ARMS), nK, nb + 1, 3, device=dev, dtype=torch.float64); fit = torch.zeros(len(EPS), L, len(ARMS), nK, nb, 3, device=dev, dtype=torch.float64)
    for l0 in range(0, L, PER):
        sl = slice(l0, l0 + PER); at = torch.arange(PER, device=dev); past = torch.zeros(PER, len(ARMS), nK, nb, device=dev, dtype=torch.float64)
        for n_, e in enumerate(EPS):
            s0 = max(0, e - args.last); nm = norms[e - 1][sl]; mu, sd = nm[:, None, None, :O], nm[:, None, None, O:]
            pol = lay.unpack(acts[e][sl].to(dev))
            def mean(x): return mlp_fwd_only(*pol, x.flatten(1, 2)).view(*x.shape[:-1], A).clamp(-1, 1)
            x = ((obs[sl, s0:e] - mu) / sd).clamp(-10, 10); xn = ((aft[sl, s0:e] - mu) / sd).clamp(-10, 10); mn = mean(xn)
            ph = phi(x, act[sl, s0:e]); own = sum(phi(xn, (mn + .1 * d).clamp(-1, 1)) for d in draws) / DRAWS
            nxt = torch.cat([act[sl, s0:e, 1:], mn[:, :, -1:]], 2); lived = phi(xn, nxt)      # the last landing of an episode has no act of its own
            f = ph.shape[-1]; r = pay[sl, s0:e]; rm = r.mean((1, 2, 3)); rc = r - rm[:, None, None, None]
            S = gram(ph, ph); rhs = gram(ph, rc); Ws = [reach_weights(S, gram(ph, q), rhs, lamb, max(KS))[:, ks] for q in (own, lived)]      # [L,K,f,nb]
            keep = EP - max(KS) + 1; p2 = ph[:, :, :keep]; Li = factor(gram(p2, p2)[:, None] + lamb[:, None, None] * torch.eye(f, device=dev, dtype=torch.float64))
            Ws.append((Li.mT @ (Li @ gram(p2, G[sl, s0:e, :keep] - ks * rm[:, None, None, None])[:, None].float())).permute(0, 3, 2, 1).double())
            W = torch.stack(Ws, 1).float()                                                         # [L,arm,K,f,nb]
            del own, lived, ph, p2, S, Li
            xe = ((obs[sl, e:e + 1] - mu) / sd).clamp(-10, 10); m = mean(xe); xe, m = xe[:, 0], m[:, 0]; flat = W.permute(0, 3, 1, 2, 4).reshape(PER, f, -1)
            q_at = lambda a: (phi(xe, a) @ flat).view(PER, EP, len(ARMS), nK, nb) + (ks[:, None] * rm[:, None, None, None, None])
            u = torch.cat([xe, m], -1) @ w + b0; ds = torch.sigmoid(u) * (1 + u * (1 - torch.sigmoid(u))) / (2 * FB) ** .5
            slope = torch.stack([(ds * w[O + i]) @ flat[:, I + 1:] + flat[:, None, O + 1 + i] / (2 * (I + 1)) ** .5 for i in range(A)], -1).view(PER, EP, len(ARMS), nK, nb, A)
            nd = torch.distributions.Normal(0., 1.); free = nd.cdf((1 - m) / .1) - nd.cdf((-1 - m) / .1)
            P = .1 * slope * free[:, :, None, None, None]; b = q_at(m); g = G[sl, e][:, :, None, :, None]; mk = ok[:, None, :, None]; cnt = ok.sum(0)[:, None]
            pick = past.argmin(-1) if n_ else torch.full((PER, len(ARMS), nK), 3, device=dev)
            P = torch.cat([P, P.gather(4, pick[:, None, :, :, None, None].expand(-1, EP, -1, -1, 1, A))], 4); bp = b.gather(4, pick[:, None, :, :, None].expand(-1, EP, -1, -1, 1))
            X = z[sl, e][:, :, None, None, None] * (g - bp)[..., None]
            px, pp = (((P * X).sum(-1) * mk).sum(1) / cnt), ((P.square().sum(-1) * mk).sum(1) / cnt)
            out[n_, sl] = torch.stack([2 * px - pp, px, pp], -1).double()
            miss = ((g - q_at(act[sl, e])).square() * mk).sum(1) / cnt; gv = (g * mk).sum(1) / cnt; gv = ((g - gv[:, None]).square() * mk).sum(1) / cnt
            seen = (phi(x[:, -1], act[sl, e - 1]) @ flat).view(PER, EP, len(ARMS), nK, nb) + (ks[:, None] * rm[:, None, None, None, None])
            seen = ((G[sl, e - 1][:, :, None, :, None] - seen).square() * mk).sum(1) / cnt      # the last episode learnt from
            fit[n_, sl] = torch.stack([miss, gv.expand_as(miss), seen], -1).double(); past += (miss / gv).double()
        print(f"  lives {l0}-{l0 + PER - 1}: {time.time() - t0:.0f}s, vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
    a, ft = out.cpu().numpy(), fit.cpu().numpy(); np.savez(f"{RUN}/{args.exp_name}.npz", out=a, fit=ft); assert np.isfinite(a[:, :, :, :4]).all()      # chains to 100 blow up on the first episodes at small ridges; shown as nan
    ref = np.load(f"{RUN}/landing_marks_bayes_v4.npz")["out"][list(EPS)]; r0 = ref.shape[3] - 4; tag = int(time.time())
    for i, nme in enumerate(ARMS):
        sw = SummaryWriter(f"runs/HalfCheetah-v4__{args.exp_name}_{nme}__1__{tag}")
        for n_, e in enumerate(EPS):
            for j, k in enumerate(KS): sw.add_scalar(f"score/k{k}", a[n_, :, i, j, nb, 0].mean(), (e + 1) * EP)
        sw.close()
    tst = lambda q: q.mean() / (q.std(ddof=1) / L ** .5)
    for lo, hi in ((2, 10), (10, 30), (30, 100)):
        s_ = [i for i, e in enumerate(EPS) if lo <= e < hi]; print(f"\n=== turns {lo}k-{hi}k: share of the true square [t over 8 lives], picked ridge | by ridge {LAMB}")
        for j, k in enumerate(KS):
            sc = {nme: a[s_][:, :, i, j, nb, 0].mean(0) for i, nme in enumerate(ARMS)}; sc |= {n2: ref[s_][:, :, j, r0 + q, 0].mean(0) for q, n2 in enumerate(("LUCK", "LANDING"))}
            print(f"k{k:<4d}" + " | ".join(f"{n2} {v.mean() / TRUE[j]:+.3f} [{tst(v):+.1f}]" for n2, v in sc.items()) + f" | EXACT-LIVED t {tst(sc['EXACT'] - sc['LIVED']):+.1f} EXACT-LUCK t {tst(sc['EXACT'] - sc['LUCK']):+.1f}")
            for i, nme in enumerate(ARMS):
                d = a[s_][:, :, i, j]; print(f"      {nme:7s} by ridge {np.round(d[:, :, :nb, 0].mean((0, 1)) / TRUE[j], 3)} gain {d[:, :, nb, 1].mean() / d[:, :, nb, 2].mean():.2f} | unforetold share of new pay {np.round((ft[s_][:, :, i, j, :, 0].mean((0, 1)) / ft[s_][:, :, i, j, :, 1].mean((0, 1))), 4)} | new miss, learnt miss, true square of the effect: {ft[s_][:, :, i, j, 1, 0].mean():.3g} {ft[s_][:, :, i, j, 1, 2].mean():.3g} {TRUE[j]:.3g}")
    print(f"wall {time.time() - t0:.0f}s, vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G")


if __name__ == "__main__":
    main()
