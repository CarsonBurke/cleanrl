"""How much quieter can the reading behind the actor's own update be made, with no bias whatever the value function misses?

Astra: with Q_h from exact rows (exact_rows_v1.py), L the miss of each equation, the mark z(G - b) may be replaced by
   z R + E[z Q_k(s, .)],   R = G - Q_k(s,a) - sum_{j>0} [Q_(k-j)(s_j,a_j) - mean over own luck at s_j]
whose mean is the act's effect for ANY Q fixed before the stretch, and whose luck is nought when Q is right. Its spread is set by E|z|^2 R^2, so the turns
needed for a given certainty about the actor's own way fall in proportion. Measured on episodes not yet learnt from; weights from earlier episodes only.
  LEVEL  R = G - V(s), fitted on the state alone      ACT  also the present act (all of R but the sum)      ROWS  R whole, from the chain Q_1..Q_k
  JOINT  one least-squares fit of G on the present (state, act) and the later centred acts, a head for each later turn (reaches 3 and 10)
GUESSES (lead, before running), turns 30k-100k, mean |z|^2 R^2 against LEVEL: ACT .95 at 3, 1.0 at 10; ROWS .85 at 3, .9 at 10, 1.0 at 30; JOINT .85 at 3, .8 at
10. So less than a third saved: the misses of the levels, not luck, fill R. If ROWS or JOINT is under .33 at 10, the actor's update should be built on it.
By hand (measuring): features, ridges, 16 draws, reaches.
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

KS = (1, 3, 10, 30); LAMB = (.03, .3, 3.); FB, FJ, PER, DRAWS = 2048, 256, 2, 16
EPS = (2, 4, 6, 9, 12, 16, 20, 25, 29, 35, 45, 55, 65, 75, 85, 95); ARMS = ("LEVEL", "ACT", "ROWS", "JOINT")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp-name", default="quiet_marks_v1"); args = ap.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False); dev = torch.device("cuda"); t0 = time.time()
    tr = torch.load(f"{RUN}/traj_life.pt", map_location="cpu", weights_only=False); lay = FlatLayout(O, (128, 128), A)
    life = tr["life"].to(dev); L, T = life.shape[:2]; nE = T // EP; nK, nb = len(KS), len(LAMB)
    z = redraw_luck(L, T, dev); assert min(check_luck(tr, z, life[..., :O], life[..., O:O + A], dev)) > .95
    z = z.view(L, nE, EP, A); norms = torch.as_tensor(tr["s_norms_eps"], device=dev).float(); acts = tr["act_P_eps"]
    obs, act, aft, pay = (q.view(L, nE, EP, -1) for q in (life[..., :O], life[..., O:O + A], life[..., O + A:2 * O + A], life[..., 40:41]))
    c = torch.cat([torch.zeros(L, nE, 1, device=dev), pay[..., 0].cumsum(2)], 2); tt = torch.arange(EP, device=dev)
    G = torch.stack([c[:, :, (tt + k).clamp(max=EP)] - c[:, :, :EP] for k in KS], -1)
    gen = torch.Generator(device=dev).manual_seed(1); I = O + A; silu = torch.nn.functional.silu
    w = torch.randn(I, FB, device=dev, generator=gen) * .5 * 8 ** torch.rand(FB, device=dev, generator=gen) * 2 / I ** .5; b0 = torch.randn(FB, device=dev, generator=gen)
    half = torch.randn(DRAWS // 2, A, device=dev, generator=gen); draws = torch.cat([half, -half])
    def phi(x, a, n=FB):
        u = torch.cat([x, a], -1); return torch.cat([torch.ones_like(u[..., :1]) / (I + 1) ** .5, u / (I + 1) ** .5, silu(u @ w[:, :n] + b0[:n]) / n ** .5], -1) / 2 ** .5
    def own(x, m, n=FB): return sum(phi(x, (m + .1 * d).clamp(-1, 1), n) for d in draws) / DRAWS
    lamb = torch.tensor(LAMB, device=dev, dtype=torch.float64); K = max(KS); hs = torch.arange(K + 1, device=dev)
    # the mean each act was really drawn round: the act less its luck, or the episode's actor where the act was clipped
    lived = act - .1 * z
    for e in range(nE):
        nm = norms[max(e - 1, 0)]; m = mlp_fwd_only(*lay.unpack(acts[e].to(dev)), ((obs[:, e] - nm[:, None, :O]) / nm[:, None, O:]).clamp(-10, 10)).clamp(-1, 1)
        lived[:, e] = torch.where(act[:, e].abs() < .999, lived[:, e], m)
    out = torch.full((len(EPS), L, len(ARMS), nK, nb), torch.nan, device=dev, dtype=torch.float64)
    def solve(S, rhs):      # [L,f,f], [L,f,n] -> [L,nb,f,n]
        Li = factor(S[:, None] + lamb[:, None, None] * torch.eye(S.shape[-1], device=dev, dtype=torch.float64)); return Li.mT @ (Li @ rhs[:, None].float())
    for l0 in range(0, L, PER):
        sl = slice(l0, l0 + PER)
        for n_, e in enumerate(EPS):
            nm = norms[e - 1][sl]; mu, sd = nm[:, None, None, :O], nm[:, None, None, O:]
            pol = lay.unpack(acts[e][sl].to(dev))
            x = ((obs[sl, :e + 1] - mu) / sd).clamp(-10, 10); xn = ((aft[sl, :e] - mu) / sd).clamp(-10, 10)
            mn = mlp_fwd_only(*pol, xn.flatten(1, 2)).view(PER, e, EP, A).clamp(-1, 1); r = pay[sl, :e]; rm = r.mean((1, 2, 3)); rc = r - rm[:, None, None, None]
            ph = phi(x[:, :e], act[sl, :e]); f = ph.shape[-1]
            W = reach_weights(gram(ph, ph), gram(ph, own(xn, mn)), gram(ph, rc), lamb, K).float()                    # [L,K+1,f,nb]
            xe, ae, me, ze = x[:, e], act[sl, e], lived[sl, e], z[sl, e]; pe = phi(xe, ae); W_ = W.permute(0, 2, 1, 3).reshape(PER, f, -1)
            Qa = (pe @ W_).view(PER, EP, K + 1, nb); D = Qa - (own(xe, me) @ W_).view(PER, EP, K + 1, nb)           # own luck's part of Q_h at each row
            zero = torch.zeros_like(x[:, :e, :, :A]); ps = phi(x[:, :e], zero); pse = phi(xe, zero[:, 0])
            sm, sme = (phi(x[:, :e], act[sl, :e], FJ) - own(x[:, :e], lived[sl, :e], FJ)), (phi(xe, ae, FJ) - own(xe, me, FJ)); z2 = ze.square().sum(-1)[..., None]
            for j, k in enumerate(KS):
                n = EP - k + 1; g = G[sl, e, :n, j][..., None] - k * rm[:, None, None]; tgt = (G[sl, :e, :n, j] - k * rm[:, None, None])[..., None]
                def put(i, R): out[n_, sl, i, j] = (z2[:, :n] * R.square()).mean(1).double()
                q = ps[:, :, :n]; put(0, g - (pse[:, :n] @ solve(gram(q, q), gram(q, tgt))[..., 0].mT))
                R = g - Qa[:, :n, k]; put(1, R)
                for q_ in range(1, k): R = R - D[:, q_:q_ + n, k - q_]
                put(2, R)
                if k <= 10:
                    big = torch.cat([ph[:, :, :n]] + [sm[:, :, q_:q_ + n] for q_ in range(1, k)], -1); be = torch.cat([pe[:, :n]] + [sme[:, q_:q_ + n] for q_ in range(1, k)], -1)
                    put(3, g - be @ solve(gram(big, big), gram(big, tgt))[..., 0].mT); del big, be
        print(f"  lives {l0}-{l0 + PER - 1}: {time.time() - t0:.0f}s, vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
    a = out.cpu().numpy(); np.savez(f"{RUN}/{args.exp_name}.npz", out=a); tag = int(time.time())
    for i, nme in enumerate(ARMS):
        sw = SummaryWriter(f"runs/HalfCheetah-v4__{args.exp_name}_{nme}__1__{tag}")
        for n_, e in enumerate(EPS):
            for j, k in enumerate(KS):
                if np.isfinite(a[n_, :, i, j]).all(): sw.add_scalar(f"spread/k{k}", a[n_, :, i, j].mean(0).min(), (e + 1) * EP)
        sw.close()
    for lo, hi in ((2, 10), (10, 30), (30, 100)):
        s_ = [i for i, e in enumerate(EPS) if lo <= e < hi]; print(f"\n=== turns {lo}k-{hi}k: mean |z|^2 R^2 a turn, best ridge of {LAMB} in hindsight; ratio to LEVEL, middle life [least, most]")
        for j, k in enumerate(KS):
            q = a[s_][:, :, :, j].mean(0); q = np.take_along_axis(q, q.mean(0).argmin(-1)[None, :, None].repeat(L, 0), -1)[..., 0]; ra = q / q[:, :1]
            print(f"k{k:<3d}" + " | ".join(f"{nme} {q[:, i].mean():.3g} ratio {np.median(ra[:, i]):.2f} [{ra[:, i].min():.2f}, {ra[:, i].max():.2f}]" for i, nme in enumerate(ARMS)))
    print(f"wall {time.time() - t0:.0f}s, vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G")


if __name__ == "__main__":
    main()
