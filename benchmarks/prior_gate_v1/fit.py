"""Fit mean q and 32 reward-free deviations (with and without frozen random priors) for every policy of some groups."""
import argparse, math, pickle, time
import numpy as np, torch
from cleanrl.shared.runtime import configure_runtime
from common import *
p = argparse.ArgumentParser(); p.add_argument("--groups", type=int, nargs="+"); p.add_argument("--steps", type=int, default=20000); p.add_argument("--tag", default=""); o = p.parse_args()
configure_runtime(); actors, _ = bank(); specs = pickle.load(open(HERE / "truth.pkl", "rb"))["specs"]; groups = pickle.load(open(HERE / "groups.pkl", "rb"))
W, B, H, TAU = 32, 1024, 256, 0.01

def net(n, out, gen, width=H):
    ps = []
    for i, j in ((23, width), (width, width), (width, out)): ps += [torch.randn(n, i, j, device="cuda", generator=gen) / math.sqrt(i), torch.zeros(n, 1, j, device="cuda")]
    return ps
def ff(ps, x):
    for k in (0, 2): x = torch.nn.functional.silu(torch.nn.functional.layer_norm(x @ ps[k] + ps[k + 1], (ps[k].shape[-1],)))
    return x @ ps[4] + ps[5]

def fit(run, rows, ids, seed):
    d = run_dir(run); load = lambda k: torch.as_tensor(np.load(f"{d}/{k}.npy", mmap_mode="r")[:rows].copy(), device="cuda")
    S, A, R, done = (load(k) for k in ("obs", "act", "rew", "done")); ok = ~done[:-1]; ok[0] = False; ok = ok.flatten().nonzero()[:, 0]
    mu, sd = S[1:].mean((0, 1)), S[1:].std((0, 1)); starts = S[1:][done[:-1]]; rmax = R.abs().max().item(); S0 = starts[torch.randperm(len(starts))[:1024]]
    N = S.shape[1]; pol = Policies(actors, [specs[i] for i in ids]); C = len(ids); gen = torch.Generator("cuda").manual_seed(seed)
    x = lambda s, a: torch.cat(((s - mu) / sd, a), -1)
    prior = net(W, 1, gen, 64)   # frozen; the same 32 worlds for every policy
    def PC(z): return ff(prior, z.reshape(1, -1, 23)).squeeze(-1).T.view(*z.shape[:-1], W)
    on = torch.cat((torch.ones(C), torch.zeros(C))).cuda()[:, None, None]
    q = net(C, 1, gen); f1 = net(C, W, gen); f = [torch.cat((t, t)) for t in f1]                 # both arms start from the same f
    live = [t.requires_grad_() for t in q + f]; tgt = [t.detach().clone() for t in live]; opt = torch.optim.Adam(live, 3e-4, fused=True); hist = []
    # Reward and prior units: q is trained in raw reward units divided by 100 for conditioning.
    @torch.no_grad()
    def evaluate():
        s = S0.expand(C, -1, -1); z = x(s, pol(s)); qv = 100 * ff(tgt[:6], z)[..., 0].mean(1); pr = PC(z)
        return qv, (on * torch.cat((pr, pr)) + ff(tgt[6:], torch.cat((z, z)))).mean(1).view(2, C, W)
    for k in range(o.steps):
        i = ok[torch.randint(len(ok), (B,), device="cuda", generator=gen)]; t, n = i // N, i % N; s, s2 = S[t, n], S[t + 1, n]
        with torch.no_grad():
            s2 = s2.expand(C, -1, -1); z2 = x(s2, pol(s2)); z = x(s, A[t, n]); p2 = PC(z2); p1 = PC(z[None])
            yq = R[t, n] / 100 + GAMMA * ff(tgt[:6], z2)[..., 0]
            yf = GAMMA * (on * torch.cat((p2, p2)) + ff(tgt[6:], torch.cat((z2, z2)))) - on * p1
        lq = (ff(live[:6], z.expand(C, -1, -1))[..., 0] - yq).square().mean(1); lf = (ff(live[6:], z.expand(2 * C, -1, -1)) - yf).square().mean((1, 2))
        opt.zero_grad(); (lq.sum() + lf.sum()).backward(); opt.param_groups[0]["lr"] = 3e-4 * min(1, 2 * (1 - k / o.steps) + .05); opt.step()
        with torch.no_grad(): torch._foreach_lerp_(tgt, live, TAU)
        if (k + 1) % (o.steps // 4) == 0: hist.append([v.cpu().numpy() for v in evaluate()] + [lq.detach().cpu().numpy()])
    qv, Dv, res = hist[-1]
    return dict(ids=ids, q=qv, D=Dv[0], D0=Dv[1], residual=res, q_hist=np.stack([h[0] for h in hist]), rmax=rmax, transitions=len(ok), starts=len(starts))

for gi in o.groups:
    g = groups[gi]; t0 = time.time(); ids = [g["cut"]] + [i for pr in g["pairs"] for i in pr]
    main = fit(g["run"], g["row"], ids, 1000 + gi); cal = fit(g["run"], g["cal_row"], [g["cal_inc"]] + g["cal"], 1000 + gi)
    pickle.dump(dict(main=main, cal=cal), open(HERE / f"fit{o.tag}_{gi}.pkl", "wb")); print(f"group {gi} {g['run']} {g['step']/1e6:.2f}M C={len(ids)} {time.time()-t0:.0f}s max|q| {abs(main['q']).max():.0f} spread {main['D'].std(1).mean():.3g}", flush=True)
