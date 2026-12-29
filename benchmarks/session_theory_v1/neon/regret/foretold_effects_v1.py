"""Items 248-250: can ONE life's pay be read for what an act does k turns later? Saved lives of 50216 (8 lives, 100k turns); no simulator.

One net per life runs through its life in time order. Before act i it foretells, for every delay d = 1..300 at once, the pay b(s_i,d) and the
effect p(s_i,d) of the act's luck z_i on the pay d-1 turns later. Trained on pay already in: |p - z_i Y_i(d)|^2 + (b - r)^2, Y = pay - b said before.
Score for the total effect over k turns: 2P.X - P^2 (P, X summed over d <= k), mean E[a^2] - E|a-P|^2, never above the truth.
ARM 'off': also take from Y the foretold effects z_j.p(s_j, .) of LATER acts j > i. Each has mean nought given all before act j, for any p, so nothing
is biased; if later luck is the noise, a better short forecast makes the long reads quieter. (Known idea: trajectory-wise control variates.)
Both arms of a pair are scored on the same, quieter X. Placebo: same forecasts against fresh luck must give P.X = 0.
z is not in the file: it is redrawn from the run's own seeded generator and checked against the saved acts.
By hand here (a measurement, not an agent): 300 delays, learning rate (4 shown, none picked), 256 replayed rows every 20 turns.
GUESSES (lead, before running): score > 0 at k = 1, 3, 10 within 10k turns; at 30 by 100k; not at 100 in one life. 'off' cuts the spread of X by
a quarter at k = 10, a tenth at 30, nothing at 100 (effects bend too much), and moves the reach little.
"""
import argparse, os, sys, time
import numpy as np, torch
from torch.utils.tensorboard import SummaryWriter
sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_sobolev_v2 import FlatLayout, mlp_fwd_only  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

RUN = "/var/tmp/oab/neon/one_life_shared_q_v2/one_life_shared_q_v2_b256"
D, S, EP, KS = 300, 20, 1000, (1, 3, 10, 30, 100, 300)
LRS = (3e-5, 1e-4, 3e-4, 1e-3)
O, A, R, W, BATCH = 17, 6, 32, 256, 256


def redraw_luck(L, T, dev):
    from cleanrl.one_life_shared_q_v2 import CHUNK
    z = torch.empty(L, T, A, device=dev)
    for l in range(L):
        z[l, 0] = torch.randn(A, generator=torch.Generator(device="cpu").manual_seed(l + 1 + 9999)).to(dev)
    gens = [torch.Generator(device=dev).manual_seed(l + 1 + 1000) for l in range(L)]
    # the same strided buffers as the run, so every generator advances alike
    dp = torch.empty(CHUNK, 6, L, 256, device=dev, dtype=torch.int32)
    rn = torch.empty(CHUNK, 2, L, 256, A, device=dev)
    an = torch.empty(CHUNK, L, A, device=dev)
    for c in range(0, T, CHUNK):
        for i, g in enumerate(gens):
            dp[:, :, i, :].random_(generator=g); rn[:, :, i, :, :].normal_(generator=g); an[:, i, :].normal_(generator=g)
        e = min(c + 1 + CHUNK, T)
        z[:, c + 1:e] = an[: e - c - 1].transpose(0, 1)
    return z


def check_luck(tr, z, obs, act, dev):
    lay = FlatLayout(O, (128, 128), A); out = []
    for ep in (0, 24, 99):
        nm = torch.as_tensor(tr["s_norms_eps"][ep], device=dev).float()
        s = slice(ep * EP + EP - 20, ep * EP + EP)
        x = ((obs[:, s] - nm[:, None, :O]) / nm[:, None, O:]).clamp(-10, 10)
        m = mlp_fwd_only(*lay.unpack(tr["act_P_eps"][ep + 1].to(dev)), x).clamp(-1, 1)
        free = act[:, s].abs() < .999
        out.append(np.corrcoef(((act[:, s] - m) / .1)[free].cpu(), z[:, s][free].cpu())[0, 1])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp-name", default="foretold_effects_v1"); args = ap.parse_args()
    configure_runtime(); dev = torch.device("cuda"); t0 = time.time()
    tr = torch.load(f"{RUN}/traj_life.pt", map_location="cpu", weights_only=False)
    life = tr["life"].to(dev); L, T = life.shape[:2]
    obs, act, pay = life[..., :O], life[..., O:O + A], life[..., 40]
    z = redraw_luck(L, T, dev); cc = check_luck(tr, z, obs, act, dev)
    print("luck redrawn v acts, correlation at ends of episodes 0/24/99:", np.round(cc, 4), flush=True)
    assert min(cc) > .95, "luck not recovered"
    norms = torch.as_tensor(tr["s_norms_eps"], device=dev).float()  # episode e uses what was known at the end of e-1

    arms = [(off, lr) for off in (0, 1) for lr in LRS]; G = len(arms); N = G * L; H = N // 2  # nets H.. are the 'off' half
    lifeof = torch.arange(L, device=dev).repeat(G); lrs = torch.tensor([lr for _, lr in arms], device=dev).repeat_interleave(L)
    gen = torch.Generator(device=dev).manual_seed(1)
    def lin(i, o, gain):  # same start for every arm of a life
        w = torch.empty(L, i, o, device=dev).normal_(generator=gen) * gain / i ** .5
        return torch.cat([w, torch.zeros(L, 1, o, device=dev)], 1).repeat(G, 1, 1).requires_grad_(True)
    ld = torch.log(torch.arange(1, D + 1, device=dev).float()) / np.log(D)
    fd = torch.stack([ld] + [f(np.pi * h * ld) for h in (1, 2, 4, 8) for f in (torch.sin, torch.cos)], -1).expand(N, D, 9)
    P = [lin(O, W, 1.4), lin(W, W, 1.4), lin(W, (A + 1) * R, 0.), lin(9, 128, 1.4), lin(128, R, 1.)]
    def ap1(w, x): return torch.baddbmm(w[:, -1:], x, w[:, :-1])
    def net(P, x):
        h = torch.nn.functional.silu(ap1(P[1], torch.nn.functional.silu(ap1(P[0], x))))
        c = ap1(P[2], h).reshape(N, -1, R); e = ap1(P[4], torch.nn.functional.silu(ap1(P[3], fd)))
        return torch.bmm(c, e.transpose(1, 2)).reshape(N, x.shape[1], A + 1, D)  # [..., :A, :] effect p, [..., A, :] pay b
    dl = torch.arange(D, device=dev)
    def loss_fn(P, x, zi, r, y, ok):
        o = net(P, x); p, b = o[:, :, :A], o[:, :, A]
        l = ((p - zi[..., None] * y[:, :, None]).square().sum(2) + (b - r).square()) * ok
        return (l.sum((1, 2)) / ok.sum((1, 2)).clamp(min=1.)).sum()
    m1 = [torch.zeros_like(p) for p in P]; m2 = [torch.zeros_like(p) for p in P]
    def update(P, m1, m2, k, *a):
        g = torch.autograd.grad(closs(P, *a), P)
        with torch.no_grad():
            for p, q, u, v in zip(P, g, m1, m2):
                u.lerp_(q, .1); v.lerp_(q * q, .001)
                p.sub_(lrs[:, None, None] * (u / (1 - .9 ** k)) / ((v / (1 - .999 ** k)).sqrt() + 1e-8))
    closs = torch.compile(loss_fn); cnet = torch.compile(net); cupd = update

    said_b = torch.zeros(N, T, D, device=dev, dtype=torch.float16)   # pay foretold before act i
    later = torch.zeros(H, T, D, device=dev, dtype=torch.float16)    # [tau, d-1]: foretold effects on pay tau of the acts less than d-1 turns before it
    RB = D + 2 * S; ringp = torch.zeros(N, RB, A, D, device=dev); ringq = torch.zeros(N, RB, D, device=dev)
    nE = T // EP; K = len(KS); acc = torch.zeros(nE, N, K, 7, device=dev, dtype=torch.float64)
    ni = torch.arange(N, device=dev)[:, None]; ks = torch.tensor(KS, device=dev) - 1
    def seen(ix):  # ix [N,B] -> later pay, residual with nothing / with later acts' effects taken off, and which delays lie in the episode
        tau = ix[..., None] + dl; ok = (tau // EP) == (ix[..., None] // EP); tau = tau.clamp(max=T - 1)
        r = pay[lifeof[:, None, None], tau]; y = r - said_b[ni, ix].float()
        return tau, ok, r, y
    for t in range(0, T, S):
        e = t // EP
        nm = norms[e - 1][lifeof] if e else torch.cat([torch.zeros(N, O, device=dev), torch.ones(N, O, device=dev)], 1)
        fx = lambda ix: ((obs[lifeof[:, None], ix] - nm[:, None, :O]) / nm[:, None, O:]).clamp(-10, 10)
        with torch.no_grad():
            now = torch.arange(t, t + S, device=dev).expand(N, S)
            o = cnet(P, fx(now)); rs = now[0] % RB
            ringp[:, rs] = o[:, :, :A].float(); said_b[:, t:t + S] = o[:, :, A].half()
            ringq[:, rs] = (o[:, :, :A] * z[lifeof[:, None], now][..., None]).sum(2)
            src = now[0][:, None] - dl  # act that is d-1 turns before pay tau
            M = ringq[H:][:, src % RB, dl.expand(S, D)] * (src >= e * EP)
            later[:, t:t + S] = (M.cumsum(-1) - M).half()
            if t >= D:  # score rows whose 300 delays are all in: acts t-D .. t-D+S-1 (pay known up to t+S-1)
                ix = torch.arange(t - D, t - D + S, device=dev).expand(N, S)
                tau, ok, r, y = seen(ix); yo = y.clone()
                c = later[torch.arange(H, device=dev)[:, None, None], tau[H:], dl]; yo[H:] = y[H:] - c
                quiet = yo[H:].repeat(2, 1, 1)  # both halves scored on the pair's quieter residual
                cp = (ringp[:, ix[0] % RB] * ok[:, :, None]).cumsum(-1)[..., ks]
                cy = lambda v: (v * ok).cumsum(-1)[..., ks]
                zi = z[lifeof[:, None], ix]; zf = torch.randn_like(zi); f = ok[..., ks].double()
                zp = (cp * zi[..., None]).sum(2); cq, cpl = cy(quiet), cy(y)
                q = torch.stack([2 * zp * cq - cp.square().sum(2), zp * cq, cp.square().sum(2), (cp * zf[..., None]).sum(2) * cq,
                                 cq.square(), cpl.square(), torch.ones_like(cq)], -1).double() * f[..., None]
                acc[(t - D) // EP] += q.sum(1)
        n = t + S
        u = torch.rand(L, BATCH, device=dev, generator=gen).repeat(G, 1); ix = (u * n).long().clamp(max=n - 1)
        tau, ok, r, y = seen(ix); ok = ok & (tau < n)
        y = torch.cat([y[:H], y[H:] - later[torch.arange(H, device=dev)[:, None, None], tau[H:], dl]])
        cupd(P, m1, m2, torch.tensor(t // S + 1., device=dev), fx(ix), z[lifeof[:, None], ix], r, y, ok.float())
        if n % 20000 == 0: print(f"  {n} turns, {time.time() - t0:.0f}s, vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)

    a = acc.cpu().numpy().reshape(nE, G, L, K, 7); np.save(f"{RUN}/{args.exp_name}.npy", a)
    a = np.where(np.isfinite(a).all((0, 2, 3, 4), keepdims=True), a, np.nan)  # an arm that blew up shows as nan
    tag = int(time.time())
    for g, (off, lr) in enumerate(arms):
        w = SummaryWriter(f"runs/HalfCheetah-v4__{args.exp_name}_{'off' if off else 'plain'}_lr{lr:g}__1__{tag}")
        for ep in range(nE):
            for j, k in enumerate(KS):
                v = a[ep, g, :, j]; c = max(v[:, 6].sum(), 1)
                w.add_scalar(f"score/k{k}", v[:, 0].sum() / c, (ep + 1) * EP); w.add_scalar(f"spread/k{k}", (v[:, 4].sum() / c) ** .5, (ep + 1) * EP)
        w.close()
    def mse(x): return x.mean(), x.std(ddof=1) / len(x) ** .5
    for lo, hi in ((1, 10), (10, 30), (30, 100)):
        print(f"\n=== turns {lo}k-{hi}k | score a turn, mean +- SE over 8 lives [lives above 0 by 2 block SE] | gain = P.X/P^2 | placebo t")
        for g, (off, lr) in enumerate(arms):
            s = f"{'off  ' if off else 'plain'} lr {lr:<6g}"
            for j, k in enumerate(KS):
                v = a[lo:hi, g, :, j]; n_ = v[..., 6].sum(0); sc = v[..., 0].sum(0) / n_; m, se = mse(sc)
                blk = v[..., 0] / np.maximum(v[..., 6], 1); use = v[..., 6].sum(1) > 0
                tl = blk[use].mean(0) / (blk[use].std(0, ddof=1) / use.sum() ** .5)
                pl = v[..., 3].sum(0) / n_; pt = pl.mean() / (pl.std(ddof=1) / 8 ** .5)
                s += f" | k{k}: {m:+.3g}+-{se:.2g} [{(tl > 2).sum()}] g{v[..., 1].sum() / v[..., 2].sum():.2f} p{pt:+.1f}"
            print(s)
        for g in range(G // 2, G):
            v = a[lo:hi, g].sum((0, 1)); print(f"  spread of pay after, lr {arms[g][1]:g}: " + " ".join(f"k{k} {(v[j, 5] / v[j, 6]) ** .5:.2f}->{(v[j, 4] / v[j, 6]) ** .5:.2f}" for j, k in enumerate(KS)))
    print(f"wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
