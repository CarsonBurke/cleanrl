"""Item 257: a mark for an act's effect that does not go through its luck: the derivative of LIVED pay, carried along lived rows by a learnt mean
one-turn body. x_i(k) = .1 d(pay i..i+k-1)/d(act i), later acts answering through the actor. The body is only asked for its slope AT rows
that were lived; it is never rolled out and no world is drawn. x_i uses rows after act i, so it is not itself a forecast: a map state -> x is fitted on
finished episodes, and that map is scored before the act on later lives' turns by 248's score with the plain luck mark X (unbiased, whatever the body's errors).
Beside it, the same maps fitted to X on the same episodes.
GUESSES before running. Lead: |x|^2 at least 10 times below |X|^2 at k=10, below it in the middle row but above in the mean at 30; share of
the true square, pre-act, 10-20% at 10, over 3% at 30. Astra (for errors of single marks): x better at 3, worse at 30, 10 hangs on the baseline.
By hand (measuring): 20 episodes to fit, map and ridge chosen on the last 4 of them by how well they foretell x (or X).
"""
import os, sys, time
import numpy as np, torch
from torch.func import functional_call, jacfwd, stack_module_state, vmap
from torch.utils.tensorboard import SummaryWriter
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from cleanrl.one_life_sobolev_v2 import FlatLayout, mlp_fwd_only  # noqa: E402
from foretold_effects_v1 import RUN, O, A, EP, redraw_luck  # noqa: E402

KS = (1, 3, 10, 30, 100); FIT, HOLD, NEXT = 20, 4, 10; LAMS = (1e-2, 1., 1e2, 1e3, 1e4, 1e5); TRUE = (.00325, .0065, .113, 2.25, 15.)


def ridge(phi, y, lam):  # [L,n,f],[L,n,o] -> [L,nlam,f,o]
    M = torch.bmm(phi.mT, phi)[:, None] + lam[:, None, None] * torch.eye(phi.shape[-1], device=phi.device, dtype=phi.dtype)
    return torch.cholesky_solve(torch.bmm(phi.mT, y)[:, None].expand(-1, len(lam), -1, -1), torch.linalg.cholesky(M))


def main():
    configure_runtime(); dev = torch.device("cuda"); t0 = time.time(); torch.manual_seed(1)
    tr = torch.load(f"{RUN}/traj_life.pt", map_location="cpu", weights_only=False)
    life = tr["life"].to(dev); L, T = life.shape[:2]; z = redraw_luck(L, T, dev); norms = torch.as_tensor(tr["s_norms_eps"], device=dev).float()
    al = FlatLayout(O, (128, 128), A); lam = torch.tensor(LAMS, device=dev, dtype=torch.float64); tag = int(time.time())
    w1, b1 = torch.randn(O, 512, device=dev), torch.randn(512, device=dev)
    phis = {"straight": lambda x: torch.cat([torch.ones_like(x[..., :1]), x], -1) / 18 ** .5,
            "wide": lambda x: torch.cat([torch.ones_like(x[..., :1]), x, 6 * torch.nn.functional.silu(x @ w1 / O ** .5 + b1)], -1) / 18 ** .5 / 2 ** .5}
    for E in (49, 89):
        nm = norms[E]; mu, sd = nm[:, None, :O], nm[:, None, O:]
        past = life[:, :(E + 1) * EP]; n = past.shape[1]; inp = torch.cat([(past[..., :O] - mu) / sd, past[..., O:O + A]], -1)
        out = torch.cat([past[..., O + A:2 * O + A] - past[..., :O], past[..., 40:]], -1); om, os_ = out.mean(1, keepdim=True), out.std(1, keepdim=True)
        def make(): return torch.nn.Sequential(torch.nn.Linear(O + A, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, O + 1))
        nets = [make().to(dev) for _ in range(L)]; P, _ = stack_module_state(nets); base = make().to("meta")
        f = lambda p, x: functional_call(base, p, (x,))
        opt = torch.optim.Adam(P.values(), 1e-3, fused=True); steps = 6000; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps)
        loss = torch.compile(lambda x, y: (vmap(f)(P, x) - y).square().mean((1, 2)).sum()); yt = (out - om) / os_; li = torch.arange(L, device=dev)[:, None]
        for _ in range(steps):
            ix = torch.randint(n, (L, 1024), device=dev); opt.zero_grad(set_to_none=True); loss(inp[li, ix], yt[li, ix]).backward(); opt.step(); sch.step()
        P = {k: v.detach() for k, v in P.items()}
        with torch.no_grad():
            nx = life[:, (E + 1) * EP:(E + 2) * EP]; pr = vmap(f)(P, torch.cat([(nx[..., :O] - mu) / sd, nx[..., O:O + A]], -1)) * os_ + om
            r2 = 1 - ((pr - torch.cat([nx[..., O + A:2 * O + A] - nx[..., :O], nx[..., 40:]], -1)) ** 2).mean(1) / os_[:, 0] ** 2
            print(f"\n######## fitted to end of episode {E}: body, share of next episode's one-turn change foretold: mean {r2[:, :O].mean():.3f}, worst part {r2[:, :O].mean(0).min():.3f}, pay {r2[:, O].mean():.3f}  ({time.time() - t0:.0f}s)")
            e0 = E + 1 - FIT; seg = life[:, e0 * EP:(E + 1) * EP]
            jb = vmap(lambda p, x: vmap(jacfwd(lambda q: functional_call(base, p, (q,))))(x), chunk_size=1)
            J = torch.cat([jb(P, c) for c in torch.cat([(seg[..., :O] - mu) / sd, seg[..., O:O + A]], -1).split(2000, 1)], 1) * os_[..., None]  # [L,n,18,23]
            As = J[..., :O, :O] / sd[..., None, :] + torch.eye(O, device=dev); Bs = J[..., :O, O:]; rs = J[..., O, :O] / sd; ra = J[..., O, O:]
            K = torch.zeros(L, FIT * EP, A, O, device=dev)
            for g in range(FIT):  # slope of the actor that lived that episode (saved at its start; it moves a little inside)
                e = e0 + g; na = norms[e - 1]; ap = [q for q in (al.unpack(tr["act_P_eps"][e].to(dev)),)][0]
                x = (life[:, e * EP:(e + 1) * EP, :O] - na[:, None, :O]) / na[:, None, O:]
                cols = []
                for a in range(A):
                    with torch.enable_grad():
                        xg = x.detach().requires_grad_(True); m = mlp_fwd_only(*ap, xg.clamp(-10, 10)); gr = torch.autograd.grad((m[..., a] * (m[..., a].abs() < 1)).sum(), xg)[0]
                    cols.append(gr / na[:, None, O:])
                K[:, g * EP:(g + 1) * EP] = torch.stack(cols, 2)
            un = (seg[..., O:O + A].abs() < .999).float(); K = K * un[..., None]      # an act at its bound does not answer
            C = (As + Bs @ K).view(L, FIT, EP, O, O); cr = (rs + (ra[..., None, :] @ K)[..., 0, :]).view(L, FIT, EP, O)
            S = (Bs * un[..., None, :]).view(L, FIT, EP, O, A); acc = (ra * un).view(L, FIT, EP, A).clone(); xs, size = {}, {}
            for d in range(1, max(KS) + 1):
                if d in KS: xs[d] = .1 * acc.clone(); size[d] = S.square().sum((-1, -2)).sqrt().median().item()
                if d == max(KS): break
                S = S[:, :, :EP - d]; acc = acc[:, :, :EP - d] + (cr[:, :, d:, None, :] @ S)[..., 0, :]; S = C[:, :, d:] @ S
            print("  middle size of d state/d act after k turns:", " ".join(f"k{k} {size[k]:.2f}" for k in KS))
            w = SummaryWriter(f"runs/HalfCheetah-v4__lived_slope_marks_v1_ep{E}__1__{tag}")
            s_all = life[:, e0 * EP:(E + 1 + NEXT) * EP, :O].view(L, FIT + NEXT, EP, O); x_all = ((s_all - mu[:, None]) / sd[:, None]).clamp(-10, 10)
            c = life[:, e0 * EP:(E + 1 + NEXT) * EP, 40].view(L, FIT + NEXT, EP); c = torch.cat([torch.zeros_like(c[..., :1]), c.cumsum(-1)], -1).double(); zz = z[:, e0 * EP:(E + 1 + NEXT) * EP].view(L, FIT + NEXT, EP, A)
            for j, k in enumerate(KS):
                m = EP - k + 1; G = (c[..., k:] - c[..., :m]).float(); zk = zz[:, :, :m]
                ph = {q: fn(x_all[:, :, :m]).double() for q, fn in phis.items()}; fl = lambda t: t.reshape(L, -1, t.shape[-1])
                pw = ph["wide"]; gm = G[:, :FIT].mean((1, 2), keepdim=True); bb = ridge(fl(pw[:, :FIT]), fl((G[:, :FIT] - gm)[..., None].double()), lam[3:4])[:, 0]
                b = (pw.flatten(1, 2) @ bb).view(L, FIT + NEXT, m).float() + gm; X = zk * (G - b)[..., None]
                lx, lX = xs[k].square().sum(-1), X[:, :FIT].square().sum(-1)
                line = f"k{k:<4d} |x|^2 mean {lx.mean():.4g} middle {lx.median():.4g} | |X|^2 mean {lX.mean():.4g} middle {lX.median():.4g} | true {TRUE[j]}"
                for nme, tgt in (("lived slope", xs[k]), ("luck x pay", X[:, :FIT])):
                    best = None; tr_, ho = slice(0, FIT - HOLD), slice(FIT - HOLD, FIT)
                    for q in phis:
                        be = ridge(fl(ph[q][:, tr_]), fl(tgt[:, tr_]).double(), lam); pr = torch.einsum("lnf,lrfo->lrno", fl(ph[q][:, ho]), be)
                        er = (pr - fl(tgt[:, ho])[:, None].double()).square().sum(-1).mean(-1).sum(0) / fl(tgt[:, ho]).double().square().sum(-1).mean(-1).sum()
                        i = int(er.argmin()); best = (er[i].item(), q, i) if best is None or er[i] < best[0] else best
                    er, q, i = best; be = ridge(fl(ph[q][:, :FIT]), fl(tgt).double(), lam[i:i + 1])[:, 0]
                    p = (ph[q][:, FIT:].flatten(1, 2) @ be).view(L, NEXT, m, A).float(); Xn = X[:, FIT:]
                    px, pp = (p * Xn).sum(-1).mean(-1), p.square().sum(-1).mean(-1); sc = (2 * px - pp).cpu().numpy(); gain = (px.mean() / pp.mean()).item(); s8 = sc.mean(1); pxl = px.mean(1)
                    line += f"\n      {nme:11s}: map {q} {LAMS[i]:g} explains {1 - er:+.3f} of held marks | pre-act score {s8.mean():+.4g}+-{s8.std(ddof=1) / L ** .5:.2g} share {s8.mean() / TRUE[j]:+.3f} [{(s8 > 0).sum()} of 8] | P.X t {(pxl.mean() / (pxl.std() / L ** .5)).item():+.1f} gain {gain:.2f} rightly sized {px.mean().item() * gain / TRUE[j]:.3f}"
                    w.add_scalar(f"share_{nme.split()[0]}/reach", s8.mean() / TRUE[j], k)
                print(line, flush=True)
            w.close()
    print(f"wall {time.time() - t0:.0f}s, vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G")


if __name__ == "__main__":
    main()
