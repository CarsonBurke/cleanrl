"""Item 256: the pre-act score of 248 for the forecast the run's OWN critic implies: p_k(s) = E_z[z Q(s, clip(m+.1z), k)], Q frozen at the end of
episode 24 or 49 of 50216 and scored on the episodes after it. Q was learnt on the same lived rows by one-turn-back bootstrapping; a map from
luck and pay alone (foretold_effects_bayes_v2.py, job 50267) finds 4 per cent of the true square at 10 turns and .3 at 30.
m is the actor saved at the end of the episode before (known before the act; the live actor has moved on a little, which can only lower the score).
GUESSES (lead, before running), share of the true square on the next 10 episodes: k=10 at least 30%, k=30 at least 10%, k=100 not separable;
forecasts too large at 100 (gain under .3).
"""
import os, sys, time
import numpy as np, torch
from torch.utils.tensorboard import SummaryWriter
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from cleanrl.one_life_shared_q_v2 import FlatLayout, feat_h, mlp_fwd_and_bwd_input, mlp_fwd_only  # noqa: E402
from foretold_effects_v1 import RUN, O, A, EP, redraw_luck  # noqa: E402

KS, NEXT, M = (1, 3, 10, 30, 100), 10, 32
TRUE = {24: (.0036, .006, .104, 2.221, 20.06), 49: (.0033, .0065, .113, 2.25, 15.)}  # ep 49: the mean of episodes 24 and 99, not measured


def main():
    configure_runtime(); dev = torch.device("cuda"); t0 = time.time()
    tr = torch.load(f"{RUN}/traj_life.pt", map_location="cpu", weights_only=False)
    life = tr["life"].to(dev); L, T = life.shape[:2]; z = redraw_luck(L, T, dev); norms = torch.as_tensor(tr["s_norms_eps"], device=dev).float()
    ql, al = FlatLayout(O + 3 + A, (256,) * 3, 1), FlatLayout(O, (128, 128), A); gen = torch.Generator(device=dev).manual_seed(1); tag = int(time.time())
    for ck in (24, 49):
        d = torch.load(f"{RUN}/ckpt_ep{ck:03d}.pt", map_location="cpu", weights_only=False)
        q = ql.unpack(d["q_P"].to(dev)); nq = torch.as_tensor(d["s_norms"], device=dev).float()
        out = np.zeros((NEXT, L, len(KS), 5)); w = SummaryWriter(f"runs/HalfCheetah-v4__foretold_by_critic_v1_ep{ck}__1__{tag}")
        for n in range(NEXT):
            e = ck + 1 + n; s = life[:, e * EP:(e + 1) * EP, :O]; r = life[:, e * EP:(e + 1) * EP, 40]; ze = z[:, e * EP:(e + 1) * EP]
            na = norms[e - 1]; m = mlp_fwd_only(*al.unpack(tr["act_P_eps"][e].to(dev)), ((s - na[:, None, :O]) / na[:, None, O:]).clamp(-10, 10)).clamp(-1, 1)
            x = ((s - nq[:, None, :O]) / nq[:, None, O:]).clamp(-10, 10)
            half = torch.randn(L, EP, M // 2, A, device=dev, generator=gen); zd = torch.cat([half, -half], 2)
            u = m[:, :, None] + .1 * zd; c = torch.cat([torch.zeros(L, 1, device=dev), r.cumsum(1)], 1)
            for j, k in enumerate(KS):
                h = feat_h(torch.full((L, EP * M, 1), float(k), device=dev), 100.)
                inp = torch.cat([x[:, :, None].expand(L, EP, M, O).reshape(L, -1, O), h, u.clamp(-1, 1).reshape(L, -1, A)], -1)
                v, g = mlp_fwd_and_bwd_input(*q, inp, torch.ones(L, EP * M, 1, device=dev))
                p = (.1 * g[..., O + 3:].reshape(L, EP, M, A) * (u.abs() < 1)).mean(2)[:, :EP - k + 1]
                b = v.reshape(L, EP, M).mean(2)[:, :EP - k + 1]; G = c[:, k:] - c[:, :EP - k + 1]
                X = ze[:, :EP - k + 1] * (G - b)[..., None]; pz = (p * torch.randn_like(p)).sum(-1) * (G - b)
                px, pp = (p * X).sum(-1), p.square().sum(-1)
                for i, val in enumerate((2 * px - pp, px, pp, pz, X.square().mean(-1))): out[n, :, j, i] = val.mean(1).cpu().numpy()
                w.add_scalar(f"score/k{k}", out[n, :, j, 0].mean(), (e + 1) * EP)
        w.close(); assert np.isfinite(out).all(); np.save(f"{RUN}/foretold_by_critic_v1_ep{ck}.npy", out)
        for hi in (2, NEXT):
            print(f"\n=== critic of episode {ck}, next {hi} episodes: score a turn +- SE over 8 lives [above 0 by 2 block SE; above 0]")
            for j, k in enumerate(KS):
                o = out[:hi, :, j]; sc = o[..., 0].mean(0); t = o[..., 0].mean(0) / (o[..., 0].std(0, ddof=1) / hi ** .5); se = lambda y: y.std(ddof=1) / L ** .5
                gain = o[..., 1].mean() / o[..., 2].mean(); T0 = TRUE[ck][j]; pl = o[..., 3].mean(0)
                print(f"k{k:<4d} spread {o[..., 4].mean() ** .5:6.2f} score {sc.mean():+.4g}+-{se(sc):.2g} [{(t > 2).sum()};{(sc > 0).sum()}] share of true {sc.mean() / T0:+.3f} | P.X {o[..., 1].mean():+.4g}+-{se(o[..., 1].mean(0)):.2g} "
                      f"P^2 {o[..., 2].mean():.4g} gain {gain:.2f} | rightly sized (hindsight) {o[..., 1].mean() * gain / T0:.3f} of true | placebo t {pl.mean() / se(pl):+.1f}")
    print(f"wall {time.time() - t0:.0f}s, vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G")


if __name__ == "__main__":
    main()
