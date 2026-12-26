"""How much one write changes the memory, what a value would learn from its width, and where climbing it leads. See DESIGN.md. usage (repo root): python benchmarks/whole_life_v1/write.py"""

import numpy as np
import torch

TAPE = "runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/life.f32"
PRACTISED = "/var/tmp/practice/roll/start.full"
D, REGIONS, BLOCK, T = 256, 64, 10, 1000  # features, regions, episodes to a block, episodes of a life
dev = "cuda"


def tape():
    x = torch.from_numpy(np.fromfile(TAPE, np.float32).reshape(-1, 44))
    turn = torch.atan2(x[:, 40], x[:, 41]) - torch.atan2(x[:, 16], x[:, 17])
    return x[:, :18], x[:, 18:24], x[:, 42], (turn + np.pi) % (2 * np.pi) - np.pi


def practised():
    x = torch.load(PRACTISED, map_location="cpu", weights_only=False, mmap=True)["storage"]
    return x[:, :25].clone(), x[:, 25:31].clone(), x[:, 73].clone(), x[:, 57].clone()


def keys(state, action):
    """Fixed random features, scaled on the random steps, unit length."""
    x = torch.cat([state, action], 1).to(dev)
    x = (x - x[:25000].mean(0)) / x[:25000].std(0).clamp(min=1e-3)
    g = torch.Generator(dev).manual_seed(1)
    W = torch.randn(x.shape[1], D, device=dev, generator=g) / x.shape[1] ** 0.5
    k = torch.nn.functional.elu(1.5 * x @ W + 2 * torch.rand(D, device=dev, generator=g) - 1)
    return torch.nn.functional.normalize(k, dim=1).double()


def life(state, action, pay, turn, label, cuts, regress):
    n = len(pay) // 1000 * 1000
    k, pay, turn = keys(state[:n], action[:n]), pay[:n].to(dev).double(), turn[:n].to(dev).double()
    E = n // 1000
    L = torch.eye(D, device=dev, dtype=torch.float64)
    width, share, drop_ep = (torch.zeros(n, device=dev, dtype=torch.float64) for _ in range(3))
    snap = {}
    for e in range(E):
        P = torch.cholesky_inverse(torch.linalg.cholesky(L))
        s = slice(1000 * e, 1000 * (e + 1))
        q = k[s]
        Pq = q @ P
        w = (Pq * q).sum(1)
        width[s] = w
        c = (Pq[:-1] * q[1:]).sum(1)
        share[s][:-1] = c**2 / (1 + w[:-1]) / w[1:]
        L = L + q.T @ q
        after = ((q @ torch.cholesky_inverse(torch.linalg.cholesky(L))) * q).sum(1)
        drop_ep[s] = 1 - after / w
        if e in cuts:
            snap[e] = P
    print(f"\n{label}: {n} steps\n1. SIZE. steps so far: width, median (spread of ln width between steps); share of the next key's width taken by one write, median (90%); that over the spread; by a whole episode, at its own keys")
    for e in cuts:
        s = slice(1000 * (e - 10), 1000 * e)
        sd = width[s].log().std()
        one = share[s][share[s] > 0]
        print(f"   {e:4}k  {width[s].median():.2e} ({sd:.2f})   {one.median():.1e} ({one.quantile(0.9):.1e})   {one.median() / sd:.1e}   {drop_ep[s].median():.2f}")

    beta = None
    if regress:
        ahead = pay.view(E, 1000).cumsum(1)
        ahead = torch.cat([ahead[:, 100:] - ahead[:, :-100], torch.full((E, 100), torch.nan, device=dev)], 1).view(-1) / 100
        g = torch.Generator(dev).manual_seed(2)
        at = torch.randint(26000, n, (REGIONS,), device=dev, generator=g)
        region = torch.cat([(c @ k[at].T).argmax(1) for c in k.split(100000)])
        block = torch.arange(n, device=dev) // (1000 * BLOCK)
        ok = ~ahead.isnan() & (torch.arange(n, device=dev) >= 26000)
        cell = (block * REGIONS + region)[ok]
        size = E // BLOCK * REGIONS
        count = torch.zeros(size, device=dev, dtype=torch.float64).index_add_(0, cell, torch.ones_like(cell, dtype=torch.float64))
        mean = lambda v: torch.zeros(size, device=dev, dtype=torch.float64).index_add_(0, cell, v[ok]) / count.clamp(min=1)  # noqa: E731
        x, y, count = (v.view(-1, REGIONS).cpu().numpy() for v in (mean(width.log()), mean(ahead), count))
        print("2. SLOPE of pay per step over the next 100 steps on ln width; cells of 10k steps x 64 regions with 50 steps or more")
        for name, lo, hi in (("30k to 300k", 3, 30), ("300k to 1M", 30, E // BLOCK), ("all", 3, E // BLOCK)):
            for what in ("between states", "over time", "both fixed"):
                X, Y, W = x[lo:hi], y[lo:hi], np.where(count[lo:hi] >= 50, count[lo:hi], 0)
                rows, cols = W.sum(1) > 0, W.sum(0) > 0
                X, Y, W = (v[rows][:, cols].copy() for v in (X, Y, W))
                raw = (W * (X - (W * X).sum() / W.sum()) ** 2).sum()
                for _ in range(200):
                    for v in (X, Y):
                        if what != "over time":
                            v -= ((W * v).sum(1) / W.sum(1))[:, None]
                        if what != "between states":
                            v -= (W * v).sum(0) / W.sum(0)
                b = (W * X * Y).sum() / (W * X * X).sum()
                score = (W * X * (Y - b * X)).sum(0)
                se = np.sqrt((score**2).sum() * len(score) / (len(score) - 1)) / (W * X * X).sum()
                print(f"   {name:12} {what:15} {b:+.2f} ({se:.2f})   spread of ln width left {(W * X * X).sum() / raw:.2f} of all")
                if name == "all" and what == "both fixed":
                    beta = b, se
                if name == "30k to 300k" and what == "both fixed":
                    early = b, se

        ok5 = np.where(count >= 50, 1.0, np.nan)
        lw, pp = x * ok5, y * ok5
        print("2b. ORDER IN TIME: rise of pay per unit of narrowing from block t to t+1; block means out, ln width at t held fixed")
        for name, lo, hi in (("30k to 300k", 3, 30), ("300k to 1M", 30, E // BLOCK), ("all", 3, E // BLOCK)):
            for h in (1, 5, 10):
                for what in ("before", "after"):
                    t = np.arange(max(lo, 3 + h), min(hi, E // BLOCK - 1 - h))
                    rise = pp[t] - pp[t - h] if what == "before" else pp[t + 1 + h] - pp[t + 1]
                    full = np.stack([rise, lw[t] - lw[t + 1], lw[t]])
                    seen = ~np.isnan(full).any(0)
                    line = f"   {name:12} {h:2} blocks {what:7}"
                    for label_, used, regions in (("width at t fixed", 3, False), ("nothing fixed", 2, False), ("each region's trend fixed", 2, True)):
                        v = np.where(seen, full[:used], 0)
                        for _ in range(200 if regions else 1):
                            v = np.where(seen, v - v.sum(2, keepdims=True) / np.maximum(seen.sum(1), 1)[None, :, None], 0)
                            if regions:
                                v = np.where(seen, v - v.sum(1, keepdims=True) / np.maximum(seen.sum(0), 1)[None, None], 0)
                        A = v[1:].reshape(used - 1, -1)
                        b = np.linalg.solve(A @ A.T, A @ v[0].ravel())
                        score = (v[1:] * (v[0] - np.tensordot(b, v[1:], 1))).sum(1)
                        inv = np.linalg.inv(A @ A.T)
                        se = np.sqrt(np.diag(inv @ (score @ score.T) @ inv))
                        line += f"   {label_} {b[0]:+.2f} ({se[0]:.2f})"
                    print(line + f"   {int(seen.sum())} cells")

    print("3. WORTH OF A WRITE = life left x k'PGPk / (1 + w), g = -ln w, G from the last 20k steps that don't turn; price 1 per unit of ln width")
    rate = turn.view(E, 1000)
    c = torch.cat([torch.zeros(E, 1, device=dev), rate.cumsum(1)], 1)
    mid = torch.arange(1000, device=dev)
    lo, hi = (mid - 50).clamp(min=0), (mid + 50).clamp(max=1000)
    turning = ((c[:, hi] - c[:, lo]) / (hi - lo) * 1000 / 4.06).view(-1)  # ranges per 1k steps
    for e in cuts:
        P, s = snap[e], slice(1000 * (e - 20), 1000 * e)
        q, w, home, rolls = k[s], width[s], turning[s].abs() <= 20, turning[s] > 20
        r = q[home] / ((q[home] @ P * q[home]).sum(1).sqrt()[:, None])
        G = r.T @ r / len(r)
        ww = (q @ P * q).sum(1)
        worth = (T - e) * 1000 * ((q @ (P @ G @ P)) * q).sum(1) / (1 + ww)
        line = f"   {e:4}k  not turning: mean {worth[home].mean():.2f}, spread {worth[home].std():.2f}"
        if rolls.sum() > 100:
            line += f";  turning ({rolls.float().mean():.2f} of steps): mean {worth[rolls].mean():.2f}, ratio of means {worth[rolls].mean() / worth[home].mean():.2f}, of medians {worth[rolls].median() / worth[home].median():.2f}; width ratio {ww[rolls].median() / ww[home].median():.2f}"
            G = q.T @ (q / ww[:, None]) / len(q)
            all_ = ((q @ (P @ G @ P)) * q).sum(1) / (1 + ww)
            line += f"; with G from all steps {all_[rolls].mean() / all_[home].mean():.2f}"
        q0 = k[1000:25000]
        far = ((q0 @ (P @ (r.T @ r / len(r)) @ P)) * q0).sum(1) / (1 + (q0 @ P * q0).sum(1)) * (T - e) * 1000
        print(line + f"; steps of the random phase {far.mean():.2f}; spread of one-step pay {pay[s].std():.2f}, mean {pay[s].mean():.2f}")
    if beta:
        print(f"4. price from 2: both fixed, all {-beta[0]:+.2f} ({beta[1]:.2f}), 30k to 300k {-early[0]:+.2f} ({early[1]:.2f}) pay per step for one unit of ln width")


if __name__ == "__main__":
    life(*tape(), "TAPE, plain TD7", (50, 100, 200, 300, 500, 900), True)
    life(*practised(), "v11_fine, rebuilt", (60, 100, 150, 200, 300, 450), False)
