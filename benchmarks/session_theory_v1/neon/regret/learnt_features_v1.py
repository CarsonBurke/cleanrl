"""Item 263: is it the features? 262: with marks a hundred times quieter, fixed maps (straight, 512 random soft features) of the state still foretell only a
third of an act's effect over 3 turns. Here a net that learns its features is fitted to the same lived-slope marks (learnt one-turn body, slopes at lived
rows only), from the last 4, 15 or 60 finished episodes, against ridge on the random features with the same rows. Graded before the act on the next 10
episodes by 248's score with the plain luck mark, right on average whatever the body's errors.
GUESSES (lead, before running), share of the true square with 60 episodes: 3 turns .55 for the net, .4 for ridge; 10 turns .10 for the net, .04 ridge;
the net gains from 15 to 60 episodes at 3 turns by a third or more. By hand (measuring): net size, steps; the step is chosen on held-out finished episodes.
"""
import os, sys, time
import numpy as np, torch
from torch.func import functional_call, jacfwd, stack_module_state, vmap
from torch.utils.tensorboard import SummaryWriter
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from cleanrl.one_life_sobolev_v2 import FlatLayout, mlp_fwd_only  # noqa: E402
from foretold_effects_v1 import RUN, O, A, EP, redraw_luck  # noqa: E402

KS = (1, 3, 5, 10); FIT, NEXT = 60, 10; SIZES = (4, 15, 60); LAMS = (1e-2, 1., 1e2, 1e3, 1e4, 1e5); TRUE = (.00325, .0065, None, .113)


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
    for E in (89,):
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
            w = SummaryWriter(f"runs/HalfCheetah-v4__learnt_features_v1_ep{E}__1__{tag}")
            del J, As, Bs, C, S, jb; torch.cuda.empty_cache()
        s_all = life[:, e0 * EP:(E + 1 + NEXT) * EP, :O].view(L, FIT + NEXT, EP, O); x_all = ((s_all - mu[:, None]) / sd[:, None]).clamp(-10, 10)
        c = life[:, e0 * EP:(E + 1 + NEXT) * EP, 40].view(L, FIT + NEXT, EP); c = torch.cat([torch.zeros_like(c[..., :1]), c.cumsum(-1)], -1).double(); zz = z[:, e0 * EP:(E + 1 + NEXT) * EP].view(L, FIT + NEXT, EP, A)
        fl = lambda t: t.reshape(L, -1, t.shape[-1])
        for j, k in enumerate(KS):
            m = EP - k + 1; G = (c[..., k:] - c[..., :m]).float(); xk = x_all[:, :, :m]
            with torch.no_grad():
                pw = phis["wide"](xk); gm = G[:, :FIT].mean((1, 2), keepdim=True); bb = ridge(fl(pw[:, :FIT]).double(), fl((G[:, :FIT] - gm)[..., None].double()), lam[3:4])[:, 0].float()
                Xn = zz[:, FIT:, :m] * (G[:, FIT:] - (pw[:, FIT:].flatten(1, 2) @ bb).view(L, NEXT, m) - gm)[..., None]
            for nep in SIZES:
                ho = torch.arange(FIT - nep, FIT, device=dev)[::max(nep // 6, 4)]; tr_ = torch.tensor([q for q in range(FIT - nep, FIT) if q not in ho.tolist()], device=dev)
                xt, yt, xh, yh = fl(xk[:, tr_]), fl(xs[k][:, tr_]), fl(xk[:, ho]), fl(xs[k][:, ho]); sc_ = yt.square().mean((1, 2), keepdim=True).sqrt(); preds = {}
                with torch.no_grad():
                    be = ridge(fl(pw[:, tr_]).double(), yt.double(), lam); er = (torch.einsum("lnf,lrfo->lrno", fl(pw[:, ho]).double(), be) - yh[:, None]).square().mean((0, 2, 3)); q = int(er.argmin())
                    preds["ridge"] = ((pw[:, FIT:].flatten(1, 2).double() @ be[:, q]).view(L, NEXT, m, A).float(), 1 - er[q].item() / yh.square().mean().item())
                nn_ = [torch.nn.Sequential(torch.nn.Linear(O, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, A)).to(dev) for _ in range(L)]
                Q, _ = stack_module_state(nn_); mb = nn_[0]; h_ = vmap(lambda p, x: functional_call(mb, p, (x,))); op = torch.optim.Adam(Q.values(), 1e-3, fused=True)
                best = torch.full((L,), torch.inf, device=dev); keep = {a_: v.detach().clone() for a_, v in Q.items()}; ls = torch.compile(lambda x, y: (h_(Q, x) - y).square().mean((1, 2)).sum())
                for it in range(2501):
                    if it % 125 == 0:
                        with torch.no_grad():
                            eh = (h_(Q, xh) * sc_ - yh).square().mean((1, 2)); up = eh < best; best = torch.where(up, eh, best)
                            for a_, v in Q.items(): keep[a_][up] = v[up]
                    ix = torch.randint(xt.shape[1], (L, 1024), device=dev); op.zero_grad(set_to_none=True); ls(xt[li, ix], (yt / sc_)[li, ix]).backward(); op.step()
                with torch.no_grad(): preds["net"] = ((h_(keep, xk[:, FIT:].flatten(1, 2)) * sc_).view(L, NEXT, m, A), 1 - (best.sum() / yh.square().mean((1, 2)).sum()).item())
                line = f"k{k:<3d} {nep:3d} episodes"; sco = {}
                for nme, (p, ex) in preds.items():
                    px, pp = (p * Xn).sum(-1).mean(-1), p.square().sum(-1).mean(-1); s8 = (2 * px - pp).mean(1); sco[nme] = s8; T0 = TRUE[j]; gain = (px.mean() / pp.mean()).item()
                    sh = f"share {s8.mean().item() / T0:+.3f} sized {px.mean().item() * gain / T0:.3f}" if T0 else "(true not measured)"
                    line += f" | {nme}: held marks {ex:+.3f} score {s8.mean().item():+.4g}+-{(s8.std() / L ** .5).item():.2g} {sh} gain {gain:.2f} [{(s8 > 0).sum().item()}]"; w.add_scalar(f"{nme}_score/k{k}", s8.mean().item(), nep * EP)
                df = sco["net"] - sco["ridge"]; print(line + f" | net-ridge t {(df.mean() / (df.std() / L ** .5)).item():+.1f}  ({time.time() - t0:.0f}s)", flush=True)
        w.close()
    print(f"wall {time.time() - t0:.0f}s, vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G")


if __name__ == "__main__":
    main()
