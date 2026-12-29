"""Item 264 (Astra's identity): the slope of pay along a lasting change of the actor's weights is E v.a, v = change of the mean act at the lived state in units
of luck, a = the effect of the act's luck on all later pay in the episode; the best score of the one-number forecast c v is (E v.a)^2/E|v|^2.
Here v is the way the actor moved over the LAST episode (known before the rows it is graded on), scaled to rms one a turn; graded on the next episode of the 8
saved lives. slope(k) counts k turns of pay. Unbiased by the plain luck mark at every k; only noise limits it. Beside it a random change of the weights
of the same size a layer. Units: pay per act a unit of v (one unit = .1 rms over the six coordinates together).
V2 (Astra's catch): v1 scaled v by its rms over the SAME episode, so later places, which carry the act's luck, leaked into the early marks: not unbiased.
Here the scale comes from the previous episode's states only, v is the true derivative of the net along the way (jvp), and whole lives are the units.
Astra's guess for v2: positive at 3 and 10 pooled, uncertain at 30, not resolved at 100. GUESSES (lead, for v1, before running): own way: above nought by 2 SE at 1, 3, 10 and 30 (about .02, .02, .05, .1), 100 not separable; the best score .003 or less at 10.
Random way: nought everywhere but 1.
"""
import os, sys, time
import numpy as np, torch
from torch.utils.tensorboard import SummaryWriter
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from cleanrl.one_life_sobolev_v2 import FlatLayout, mlp_fwd_only  # noqa: E402
from foretold_effects_v1 import RUN, O, A, EP, redraw_luck  # noqa: E402

KS = (1, 3, 10, 30, 100, 300, 1000); BACK = 15


@torch.no_grad()
def main():
    configure_runtime(); dev = torch.device("cuda"); t0 = time.time(); torch.manual_seed(1)
    tr = torch.load(f"{RUN}/traj_life.pt", map_location="cpu", weights_only=False); life = tr["life"].to(dev); L, T = life.shape[:2]; nE = T // EP
    z = redraw_luck(L, T, dev).view(L, nE, EP, A); obs = life[..., :O].view(L, nE, EP, O); pay = life[..., 40].view(L, nE, EP); al = FlatLayout(O, (128, 128), A)
    nm = torch.as_tensor(tr["s_norms_eps"], device=dev).float(); W = tr["act_P_eps"].to(dev); w1, b1 = torch.randn(O, 256, device=dev), torch.randn(256, device=dev)
    mean = lambda w, n, s: mlp_fwd_only(*al.unpack(w), ((s - n[:, None, :O]) / n[:, None, O:]).clamp(-10, 10)).clamp(-1, 1)
    c = torch.cat([torch.zeros(L, nE, 1, device=dev), pay.cumsum(2)], 2); at = torch.arange(EP, device=dev)
    G = torch.stack([c[:, :, (at + k).clamp(max=EP)] - c[:, :, :EP] for k in KS], -1)              # pay over k turns, cut at the episode's end
    left = torch.stack([(EP - at).clamp(max=k) for k in KS], -1).float() / EP
    out = np.full((2, nE, L, len(KS), 2), np.nan); info = np.full((2, nE, L), np.nan)
    for e in range(2, nE):
        lo = max(0, e - BACK); mu, sd = nm[e - 1][:, None, :O], nm[e - 1][:, None, O:]
        def phi(s, l): x = ((s - mu) / sd).clamp(-10, 10); return torch.cat([torch.ones_like(x[..., :1]), x, torch.nn.functional.silu(x @ w1 / O ** .5 + b1)], -1), l
        old, _ = phi(obs[:, lo:e].reshape(L, -1, O), None); new, _ = phi(obs[:, e], None); tl = left.expand(e - lo, EP, len(KS)).reshape(-1, len(KS))
        y = G[:, lo:e].reshape(L, -1, len(KS)) / tl; M = torch.bmm(old.mT, old).double() + 100 * torch.eye(old.shape[-1], device=dev, dtype=torch.float64); gm = y.mean(1, keepdim=True)
        b = ((new @ torch.cholesky_solve(torch.bmm(old.mT, y - gm).double(), torch.linalg.cholesky(M)).float()) + gm) * left
        X = z[:, e, :, None] * (G[:, e] - b)[..., None]                                             # [L,EP,K,A]
        rnd = torch.randn_like(W[e])
        for part in (0, 1):
            step = W[e] - W[e - 1] if part == 0 else 1e-2 * W[e].abs().mean(1, keepdim=True) * rnd
            tangent = lambda s: torch.func.jvp(lambda w: mean(w, nm[e - 1], s), (W[e],), (step,))[1]
            v = tangent(obs[:, e]) / tangent(obs[:, e - 1]).square().sum(-1).mean(1).sqrt()[:, None, None]; info[part, e] = v.square().sum(-1).mean(1).cpu().numpy()
            q = (v[:, :, None] * X).sum(-1); out[part, e, :, :, 0] = q.mean(1).cpu().numpy(); out[part, e, :, :, 1] = X.square().sum(-1).mean(1).cpu().numpy()
    np.save(f"{RUN}/own_tangent_v2.npy", out); tag = int(time.time())
    for part, name in enumerate(("own", "random")):
        w = SummaryWriter(f"runs/HalfCheetah-v4__own_tangent_v2_{name}__1__{tag}")
        for e in range(2, nE):
            for j, k in enumerate(KS): w.add_scalar(f"slope/k{k}", out[part, e, :, j, 0].mean(), (e + 1) * EP)
        w.close()
        for lo, hi in ((2, 30), (30, 100), (2, 100)):
            print(f"\n=== {name} way, episodes {lo}-{hi}")
            for j, k in enumerate(KS):
                s = out[part, lo:hi, :, j, 0]; l8 = s.mean(0); se8 = l8.std(ddof=1) / L ** .5; seb = s.std(ddof=1) / s.size ** .5; m = l8.mean()
                sc, I = m * m - se8 ** 2, info[part, lo:hi].mean(); need = f"{4 * se8 ** 2 * s.size * EP / sc:.3g}" if sc > 0 else "-"
                print(f"k{k:<5d} slope {m:+.4f} +-{se8:.4f} | t lives {m / se8:+.1f} episodes {m / seb:+.1f} | best score {sc / I:+.2g} (I {I:.2f}) | turns for 2 SE {need} | lives above 0: {(l8 > 0).sum()}")
    print(f"wall {time.time() - t0:.0f}s, vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G")


if __name__ == "__main__":
    main()
