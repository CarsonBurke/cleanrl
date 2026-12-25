"""Known-answer check of the with/without-block slope and of a learned Z.

World: w ~ N(0, I_d), unit features k, y = k.w + sigma*noise. The exact posterior is Kalman.
slope = E[(y - Q_without) * change] / E[change^2], change = Q_with - Q_without.
Independent worlds are independent blocks unless stated (section 4 uses ONE world per slope).
"""
import json, math, pathlib
import torch
torch.manual_seed(1)
D, dev = 16, "cuda"
torch.set_default_dtype(torch.float64)
rnd = lambda *s: torch.randn(*s, device=dev)

def keys(n, t, spec):
    return torch.nn.functional.normalize(rnd(n, t, D) * spec, dim=-1)

def kalman(k, y, sigma, m=None, P=None):
    n = k.shape[0]
    m = torch.zeros(n, D, device=dev) if m is None else m
    P = torch.eye(D, device=dev).expand(n, D, D) if P is None else P
    for i in range(k.shape[1]):
        ki = k[:, i]; Pk = (P @ ki[..., None]).squeeze(-1)
        g = Pk / ((ki * Pk).sum(-1, keepdim=True) + sigma**2)
        m = m + g * (y[:, i] - (ki * m).sum(-1))[:, None]
        P = P - g[..., None] * Pk[:, None]
    return m, P

def delta(k, y, beta, m=None):
    m = torch.zeros(k.shape[0], D, device=dev) if m is None else m
    for i in range(k.shape[1]):
        ki = k[:, i]
        m = m + beta * ki * (y[:, i] - (ki * m).sum(-1))[:, None]
    return m

def oracle_beta(k, y, sigma):
    """Best possible gain restricted to the direction k, using the true error covariance."""
    n = k.shape[0]; m = torch.zeros(n, D, device=dev); P = torch.eye(D, device=dev).expand(n, D, D)
    for i in range(k.shape[1]):
        ki = k[:, i]; Pk = (P @ ki[..., None]).squeeze(-1); s = (ki * Pk).sum(-1)
        b = s / (s + sigma**2)
        m = m + (b * (y[:, i] - (ki * m).sum(-1)))[:, None] * ki
        kk = ki[..., None] * ki[:, None]
        cross = ki[..., None] * Pk[:, None]
        P = P - b[:, None, None] * (cross + cross.mT) + (b**2 * (s + sigma**2))[:, None, None] * kk
    return m

def slope(y, q0, q1):
    c = q1 - q0; r = y - q0
    b = (r * c).mean() / (c * c).mean()
    se = ((r - b * c) * c).std() / (c * c).mean() / math.sqrt(c.numel())
    return b.item(), se.item(), ((c.var()) / (r - c).var()).item()

iso, aniso = torch.ones(D, device=dev), torch.logspace(0, -1.5, D, device=dev)
out = {}

print("1. slope recovery, 20k independent blocks (32 steps before, block 16, 16 steps gap)")
print(f"{'sigma':>6} {'exact':>13} {'overshoot2x':>13} {'noise':>13} {'exact+bias2':>13} {'sub-block':>13} {'var ratio':>10}")
N = 20000
for sigma in (0.3, 1.0, 3.0, 10.0):
    w = rnd(N, D); sp = iso
    k = keys(N, 80, sp); y = (k * w[:, None]).sum(-1) + sigma * rnd(N, 80)
    pre, blk, gap, alt = slice(0, 32), slice(32, 48), slice(48, 64), slice(64, 80)
    m, P = kalman(k[:, pre], y[:, pre], sigma)
    a, Pa = kalman(k[:, blk], y[:, blk], sigma, m, P); a, _ = kalman(k[:, gap], y[:, gap], sigma, a, Pa)
    b, _ = kalman(k[:, gap], y[:, gap], sigma, m, P)
    s, Ps = kalman(k[:, alt], y[:, alt], sigma, m, P); s, _ = kalman(k[:, gap], y[:, gap], sigma, s, Ps)
    q = keys(N, 1, sp)[:, 0]; o = (q * w).sum(-1) + sigma * rnd(N)
    q0, q1, qs = ((q * z).sum(-1) for z in (b, a, s)); c = q1 - q0
    rows = [slope(o, q0, q1), slope(o, q0, q0 + 2 * c), slope(o, q0, q0 + c.std() * rnd(N)), slope(o + 2, q0, q1), slope(o, qs, q1)]
    out[f"recovery_{sigma}"] = rows
    print(f"{sigma:6.1f} " + " ".join(f"{r[0]:6.2f}±{1.96*r[1]:5.2f}" for r in rows) + f" {rows[0][2]:10.4f}", flush=True)

print("\n2. error bar vs number of blocks: actual sd of slope over repeats | sqrt(1/(ratio*n))")
for sigma in (0.3, 3.0):
    w = rnd(N * 5, D); k = keys(N * 5, 48, iso); y = (k * w[:, None]).sum(-1) + sigma * rnd(N * 5, 48)
    m, P = kalman(k[:, :32], y[:, :32], sigma); a, _ = kalman(k[:, 32:], y[:, 32:], sigma, m, P)
    q = keys(N * 5, 1, iso)[:, 0]; o = (q * w).sum(-1) + sigma * rnd(N * 5)
    q0, q1 = (q * m).sum(-1), (q * a).sum(-1); ratio = slope(o, q0, q1)[2]
    for n in (50, 200, 1000):
        c = (q1 - q0).view(-1, n); r = (o - q0).view(-1, n)
        sl = (r * c).mean(1) / (c * c).mean(1)
        out[f"se_{sigma}_{n}"] = (sl.std().item(), (1 / (ratio * n)) ** 0.5)
        print(f"sigma {sigma} n {n:5d}  {sl.std():.3f} | {(1/(ratio*n))**0.5:.3f}   blocks for 80% power, 1 vs 0: {7.85/ratio:.0f}", flush=True)

print("\n3. delta rule vs Kalman: excess-error ratio (mse/kalman mse) on fresh queries")
for name, sp in (("isotropic", iso), ("anisotropic", aniso)):
    for sigma in (0.3, 1.0):
        for T in (32, 256):
            n = 4000; w = rnd(n, D); k = keys(n, T + 16, sp); y = (k * w[:, None]).sum(-1) + sigma * rnd(n, T + 16)
            q = keys(n, 1, sp)[:, 0]; t = (q * w).sum(-1); o = t + sigma * rnd(n)
            mse = lambda m: ((q * m).sum(-1) - t).square().mean().item()
            ka = mse(kalman(k[:, :T], y[:, :T], sigma)[0])
            grid = [(mse(delta(k[:, :T], y[:, :T], b)), b) for b in (0.02, 0.05, 0.1, 0.2, 0.4, 0.8)]
            best, b = min(grid); orc = mse(oracle_beta(k[:, :T], y[:, :T], sigma))
            pre = delta(k[:, :T], y[:, :T], b); post = delta(k[:, T:], y[:, T:], b, pre)
            sl = slope(o, (q * pre).sum(-1), (q * post).sum(-1))
            out[f"delta_{name}_{sigma}_{T}"] = (best / ka, orc / ka, b, sl)
            print(f"{name:12s} sigma {sigma} T {T:4d}  best const beta {b:4.2f}: {best/ka:5.2f}x  oracle beta_t: {orc/ka:5.2f}x  its block slope {sl[0]:5.2f}±{1.96*sl[1]:.2f}", flush=True)

print("\n4. ONE lifetime: exact learner, slope from 100 successive blocks of 16 in a single world")
for sigma in (0.3, 1.0, 3.0):
    n, B = 1000, 100; w = rnd(n, D); m = torch.zeros(n, D, device=dev); P = torch.eye(D, device=dev).expand(n, D, D)
    num, den = torch.zeros(n, B, device=dev), torch.zeros(n, B, device=dev)
    for i in range(B):
        k = keys(n, 16, iso); y = (k * w[:, None]).sum(-1) + sigma * rnd(n, 16)
        m1, P = kalman(k, y, sigma, m, P)
        q = keys(n, 16, iso); o = (q * w[:, None]).sum(-1) + sigma * rnd(n, 16)
        c = (q @ (m1 - m)[..., None]).squeeze(-1); r = o - (q @ m[..., None]).squeeze(-1)
        num[:, i], den[:, i] = (r * c).sum(1), (c * c).sum(1); m = m1
    res = []
    for lab, sel in (("all", slice(0, B)), ("late half", slice(B // 2, B))):
        nu, de = num[:, sel], den[:, sel]; b = nu.sum(1) / de.sum(1); j = nu.shape[1]
        idx = torch.randint(j, (200, j), device=dev)
        bs = nu[:, idx].sum(-1) / de[:, idx].sum(-1); lo, hi = bs.quantile(0.025, 1), bs.quantile(0.975, 1)
        res.append((lab, b.mean().item(), b.std().item(), ((lo < 1) & (hi > 1)).double().mean().item()))
    out[f"single_{sigma}"] = res
    print(f"sigma {sigma}: " + "  ".join(f"{l}: mean {a:.2f} sd across lifetimes {s:.2f}, 95% bootstrap covers 1 in {c:.0%}" for l, a, s, c in res), flush=True)

print("\n5. learned Z (log-variance net) vs constant spread: held-out gain in nats per block")
def make(n, mode):
    c = torch.randint(0, 40, (n,), device=dev).double(); align = torch.rand(n, device=dev)
    p = 1 / (1 + c)                                    # posterior variance along the block's key
    var = align**2 * p**2 / (p + 1.0)                  # exact variance of the change at the query
    x = torch.stack((c.log1p(), align, align.clamp_min(1e-3).log()), -1)
    ch = var.sqrt() * rnd(n)
    if mode == "unpredictable": ch = ch[torch.randperm(n, device=dev)]
    return x, ch, var
for mode in ("predictable", "unpredictable"):
    for n in (100, 1000, 20000):
        gains, orac = [], []
        for rep in range(5):
            x, c, _ = make(n, mode); xt, ct, vt = make(20000, mode)
            sc = c.std(); mu, sd = x.mean(0), x.std(0)
            net = torch.nn.Sequential(torch.nn.Linear(3, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)).to(dev)
            torch.nn.init.zeros_(net[2].weight); torch.nn.init.zeros_(net[2].bias)
            opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
            nll = lambda z, lv: 0.5 * (lv + z**2 * (-lv).exp())
            for _ in range(400):
                loss = nll(c / sc, net((x - mu) / sd).squeeze(-1).clamp(-12, 6)).mean(); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                base = nll(ct / sc, torch.zeros_like(ct)); g = base - nll(ct / sc, net((xt - mu) / sd).squeeze(-1).clamp(-12, 6))
                gains.append(g.mean().item()); orac.append((base - nll(ct / sc, (vt / sc**2).clamp_min(1e-12).log())).mean().item())
        g = torch.tensor(gains); out[f"z_{mode}_{n}"] = (g.mean().item(), g.std().item(), sum(orac) / 5)
        print(f"{mode:14s} train blocks {n:6d}: gain {g.mean():6.3f} (sd over repeats {g.std():.3f})" + (f"  oracle {sum(orac)/5:.3f}" if mode == "predictable" else ""), flush=True)
pathlib.Path(__file__).with_name("synthetic.json").write_text(json.dumps(out, indent=1))
