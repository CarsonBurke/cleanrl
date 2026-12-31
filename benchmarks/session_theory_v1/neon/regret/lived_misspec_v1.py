"""
One ~1-minute GPU run on the saved HalfCheetah lived rows (exact setup of lived_adam_v1.py & 570):
Part 1 — Attack on item 570 (is similarity correlation really law, uneven spread, or unfinished fitting?):
  - Tests raw 570 corr vs properly subset-centered Pearson corr, sign-only corr & row-unit-normalized
    cosine (both 100% immune to uneven spread!), squared-magnitude corr (pure heteroscedasticity),
    in-distribution (ep 0..59 held-out) vs future (ep 60..69), and 60 LM steps (570 budget) vs 200 LM
    steps (full convergence) on h=64 (lives 0, 1) and h=128 (life 0).
Part 2 — r-free online writes on lived_adam_v1.py's exact bar (4 natural lives + 4 random lives,
  60,000 rows in lived order, h=64, p=2,706, evaluated on ep 60..69 across the exact 5 looks 56k..60k):
  Install nothing: zero r, zero learning rate, zero dial, zero named doubt/spread/similarity module.
  - polyak:     exact 1-row Polyak step dth = (0.5 ||e||^2 / ||g||^2) * g (1p memory)
  - polyak_avg: unweighted running average of polyak (2p memory)
  - kaczmarz:   exact 18x18 minimum-norm 1-row projection J' (J J')^{-1} e (1p memory)
  - ogn_diag:   r-free unweighted online diagonal Gauss-Newton with Woodbury (2p memory)

Pre-registered guesses (written before running):
1. Item 570 audit:
   - Sign-only and row-normalized nearest-neighbor correlations stay strongly positive (0.20-0.45),
     proving similarity correlation is predominantly real deterministic law b(x), NOT uneven spread;
     squared-magnitude corr is also positive (0.20-0.50), showing heteroscedastic clustering coexists.
   - Pushing LM from 60 to 200 steps cuts train/future miss modestly (5-25% h=64, 10-35% h=128),
     while nearest-neighbor corr remains > 0.30 at convergence.
   - Held-out in-distribution (ep 0..59) nearest-neighbor corr matches future (0.35-0.55).
2. r-free writes vs lived_adam_v1.py (.0198, .0154, .0196, .0678; reread-all .007-.023):
   - polyak lands ~.015-.050 on lives 0-2 and .05-.15 on life 3 (challenging Adam on 1-2 lives,
     losing where irreducible b^2 is large relative to Adam's tuned small rate).
   - kaczmarz (alpha=1) bounces more (~.03-.15, worse than polyak & Adam).
   - polyak_avg underperforms polyak on shifting lived lives (.03-.10) due to early/drifting weights,
     while beating polyak on stationary random worlds.
   - ogn_diag locks early / averages ep 0..59 (~.04-.15, losing to Adam).
"""

import time
import numpy as np
import torch

HOME = "/var/tmp/oab/lead"
dev = torch.device("cuda")


def run_570_audit():
    print("=== PART 1: AUDIT OF ITEM 570 (UNEVEN SPREAD vs UNFINISHED FITTING vs LAW) ===", flush=True)
    t0 = time.time()
    names = open(f"{HOME}/lives_nat.txt").read().split()
    torch.set_default_dtype(torch.float64)

    def audit_one(name, h, budgets=(60, 200)):
        gen = torch.Generator(dev).manual_seed(1)
        rn = lambda *s: torch.randn(*s, generator=gen, device=dev)
        raw = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        S, A, R, Sn = (raw[c][:70000].double().to(dev) for c in ("S", "A", "R", "Sn"))
        norm = lambda z: (z - z[:60000].mean(0)) / z[:60000].std(0).clamp_min(1e-8)
        one = torch.ones(70000, 1, device=dev)
        x_live = torch.cat((norm(torch.cat((S, A), 1)), one), 1)
        y_live = norm(torch.cat((Sn - S, R[:, None]), 1))
        perm = torch.randperm(60000, generator=gen, device=dev)
        past, ind_val, future = perm[:20000], perm[20000:30000], torch.arange(60000, 70000, device=dev)
        k, o = x_live.shape[1], y_live.shape[1]
        n1, n2, v1, v2 = h * k, (h + 1) * o, 1.5 ** 2 / k, 1.0 / h
        prior = torch.cat((torch.full((n1,), 1.0 / v1, device=dev), torch.full((n2,), 1.0 / v2, device=dev)))
        split = lambda t: (t[:n1].view(h, k), t[n1:].view(o, h + 1))

        def parts(t, x):
            W, V = split(t)
            a = torch.tanh(x @ W.T)
            F = ((1.0 - a * a)[:, :, None] * x[:, None]).flatten(1)
            b = torch.cat((a, torch.ones(len(a), 1, device=dev)), 1)
            return F, b, b @ V.T, V

        def normal(t, x, y, r, t0_v):
            H, g = torch.zeros(n1 + n2, n1 + n2, device=dev), torch.zeros(n1 + n2, device=dev)
            for i in range(0, len(x), 10000):
                F, b, p, V = parts(t, x[i:i + 10000])
                U = V[:, :h]
                C = (U / r[:, None]).T @ U
                H[:n1, :n1] += F.T @ F * C.repeat_interleave(k, 0).repeat_interleave(k, 1)
                Fb = F.T @ b
                cross = (Fb[:, None] * (U / r[:, None]).T.repeat_interleave(k, 0)[:, :, None]).flatten(1)
                H[:n1, n1:] += cross
                H[n1:, :n1] += cross.T
                H[n1:, n1:] += torch.kron(torch.diag(1.0 / r), b.T @ b)
                e = (y[i:i + 10000] - p) / r
                g[:n1] += (F * (e @ U).repeat_interleave(k, 1)).sum(0)
                g[n1:] += (e.T @ b).flatten()
            H.diagonal().add_(prior)
            return H, g - prior * (t - t0_v)

        def loss(t, x, y, r, t0_v):
            W, V = split(t)
            a = torch.tanh(x @ W.T)
            return 0.5 * ((y - a @ V[:, :h].T - V[:, h]).square() / r).sum() + 0.5 * (prior * (t - t0_v).square()).sum()

        def settle(t, x, y, r, t0_v, most, tol):
            lam, L = 1e-2, loss(t, x, y, r, t0_v)
            used = 0
            for _ in range(most):
                H, g = normal(t, x, y, r, t0_v)
                used += 1
                while True:
                    c = t + torch.linalg.solve(H + lam * torch.diag(H.diagonal()), g)
                    Lc = loss(c, x, y, r, t0_v)
                    if Lc < L or lam > 1e8:
                        break
                    lam *= 5
                gain, t, L, lam = L - Lc, c, Lc, lam / 5
                if gain < tol * L:
                    break
            return t, used

        def corr_suite(x_eval, y_eval, t_v, tag, min_gap=50):
            e_raw = y_eval - parts(t_v, x_eval)[2]
            e = (e_raw - e_raw.mean(0)) / e_raw.std(0)
            n_ev = len(x_eval)
            when = torch.arange(n_ev, device=dev)
            d = torch.cdist(x_eval, x_eval)
            if min_gap > 0:
                d = d.masked_fill_((when[:, None] - when).abs() < min_gap, 1e9)
            else:
                d.fill_diagonal_(1e9)
            near, j = d.min(1)

            def centered_corr(u, v):
                uc = u - u.mean(0)
                vc = v - v.mean(0)
                return ((uc * vc).mean(0) / (uc.std(0) * vc.std(0)).clamp_min(1e-12)).median().item()

            # Sign-only & row-unit-normalized (100% immune to uneven per-row spread!)
            sgn = torch.sign(e_raw)
            e_unit = e_raw / e_raw.norm(dim=1, keepdim=True).clamp_min(1e-12)
            e_sq = e * e

            out_str = []
            for q, lbl in ((0.1, "top10%"), (1.0, "all")):
                m = near <= near.quantile(q)
                raw_570 = ((e[m] * e[j[m]]).mean(0) / (e[m].std(0) * e[j[m]].std(0))).median().item()
                cen = centered_corr(e[m], e[j[m]])
                s_c = centered_corr(sgn[m], sgn[j[m]])
                u_c = centered_corr(e_unit[m], e_unit[j[m]])
                sq_c = centered_corr(e_sq[m], e_sq[j[m]])
                # Deduplicated target check (each neighbor j counted once -> no hubness bias)
                idx = torch.nonzero(m, as_tuple=False).squeeze(1)
                j_sub = j[idx]
                _, inv = torch.unique(j_sub, return_inverse=True)
                # Pick first query per unique neighbor
                seen = torch.full((j_sub.max().item() + 1,), -1, dtype=torch.long, device=dev)
                seen[j_sub] = idx
                u_idx = seen[seen >= 0]
                nohub = centered_corr(e[u_idx], e[j[u_idx]])
                out_str.append(
                    f"{lbl}(d={near[m].median():.2f}): raw570={raw_570:.3f} cen={cen:.3f} "
                    f"sign={s_c:.3f} rowUnit={u_c:.3f} e2={sq_c:.3f} noHub={nohub:.3f}"
                )
            print(f"    [{tag}] " + " | ".join(out_str), flush=True)

        start = torch.cat((rn(n1) * v1 ** 0.5, rn(n2) * v2 ** 0.5)) * (0.5 ** 0.5)
        r = torch.full((o,), 0.1, device=dev)
        t = start.clone()
        # 570 exact budget: 3 x 20 with tol=1e-5
        used_tot = 0
        for _ in range(3):
            t, u = settle(t, x_live[past], y_live[past], r, start, 20, 1e-5)
            used_tot += u
            r = (y_live[past] - parts(t, x_live[past])[2]).square().mean(0).clamp_min(1e-6)
        yf, yi = y_live[future], y_live[ind_val]
        m_fut60 = ((yf - parts(t, x_live[future])[2]).square().mean(0) / yf.var(0)).mean().item()
        m_ind60 = ((yi - parts(t, x_live[ind_val])[2]).square().mean(0) / yi.var(0)).mean().item()
        print(f"  {name} h={h} [60-LM, used={used_tot}]: train={r.mean():.5f} inDist={m_ind60:.5f} fut={m_fut60:.5f}", flush=True)
        corr_suite(x_live[future], yf, t, "fut 60-LM", min_gap=50)
        corr_suite(x_live[ind_val], yi, t, "inDist 60-LM", min_gap=0)

        # Continue fitting to 200 LM steps with tight tol=1e-8
        if 200 in budgets:
            used_ext = 0
            for _ in range(4):
                t, u = settle(t, x_live[past], y_live[past], r, start, 35, 1e-8)
                used_ext += u
                r = (y_live[past] - parts(t, x_live[past])[2]).square().mean(0).clamp_min(1e-6)
            m_fut200 = ((yf - parts(t, x_live[future])[2]).square().mean(0) / yf.var(0)).mean().item()
            m_ind200 = ((yi - parts(t, x_live[ind_val])[2]).square().mean(0) / yi.var(0)).mean().item()
            print(f"  {name} h={h} [200-LM, +used={used_ext}]: train={r.mean():.5f} inDist={m_ind200:.5f} fut={m_fut200:.5f}", flush=True)
            corr_suite(x_live[future], yf, t, "fut 200-LM", min_gap=50)

    audit_one(names[0], 64, budgets=(60, 200))
    audit_one(names[1], 64, budgets=(60, 200))
    audit_one(names[0], 128, budgets=(60, 200))
    print(f"Part 1 elapsed: {time.time() - t0:.1f}s\n", flush=True)


def run_rfree_online():
    print("=== PART 2: r-FREE ONLINE WRITES ON lived_adam_v1.py BAR (60k ROWS, h=64, p=2706) ===", flush=True)
    t0 = time.time()
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(1)
    names = open(f"{HOME}/lives_nat.txt").read().split()
    h = 64
    norm = lambda z: (z - z[:60000].mean(0)) / z[:60000].std(0).clamp_min(1e-8)
    X, Y = [], []
    for n in names:
        q = torch.load(f"{HOME}/{n}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        S, A, R, Sn = (q[c][:70000].double().to(dev) for c in ("S", "A", "R", "Sn"))
        X.append(norm(torch.cat((S, A), 1)).float())
        Y.append(norm(torch.cat((Sn - S, R[:, None]), 1)).float())
    k, o, v1, v2 = 24, 18, 1.5 ** 2 / 24, 1.0 / h
    Wt = torch.randn(h, k, device=dev) * v1 ** 0.5
    Vt = torch.randn(o, h + 1, device=dev) * v2 ** 0.5
    one = torch.ones(70000, 1, device=dev)
    for _ in range(len(names)):
        x = torch.randn(70000, 23, device=dev)
        f = torch.tanh(torch.cat((x, one), 1) @ Wt.T) @ Vt[:, :h].T + Vt[:, h]
        X.append(x)
        Y.append((f - f.mean(0)) / f.std(0) + 0.004 ** 0.5 * torch.randn_like(f))
    X = torch.cat((torch.stack(X), one.expand(2 * len(names), -1, -1)), 2)
    Y = torch.stack(Y)
    G = len(X)
    W0 = (torch.randn(h, k, device=dev) * (v1 / 2) ** 0.5).expand(G, h, k).clone()
    V0 = (torch.randn(o, h + 1, device=dev) * (v2 / 2) ** 0.5).expand(G, o, h + 1).clone()
    future = slice(60000, 70000)
    eye_o = torch.eye(o, device=dev).unsqueeze(0)

    def eval_net(W, V):
        a = torch.tanh(X[:, future] @ W.mT)
        p = a @ V[:, :, :h].mT + V[:, :, h][:, None, :]
        return ((Y[:, future] - p).square().mean(1) / Y[:, future].var(1)).mean(-1).cpu().numpy()

    # 1. Polyak step (1p) + running average polyak_avg (2p) — zero r, zero learning rate!
    def step_polyak(W, V, Wbar, Vbar, x, y, inv_t):
        a = torch.tanh((W * x[:, None, :]).sum(-1))
        b = torch.cat((a, torch.ones_like(a[:, :1])), -1)
        e = y - (V @ b[:, :, None])[:, :, 0]
        gV = e[:, :, None] * b[:, None, :]
        gW = ((V[:, :, :h].mT @ e[:, :, None])[:, :, 0] * (1.0 - a * a))[:, :, None] * x[:, None, :]
        gnorm2 = (gW.square().sum((-1, -2)) + gV.square().sum((-1, -2))).clamp_min(1e-12)
        alpha = (0.5 * e.square().sum(-1) / gnorm2)[:, None, None]
        W = W + alpha * gW
        V = V + alpha * gV
        Wbar = Wbar + inv_t * (W - Wbar)
        Vbar = Vbar + inv_t * (V - Vbar)
        return W, V, Wbar, Vbar

    # 2. Exact 18x18 Block-Kaczmarz minimum-norm 1-row projection (1p) + avg (2p) — zero r, zero rate!
    def step_kaczmarz(W, V, Wbar, Vbar, x, y, inv_t):
        a = torch.tanh((W * x[:, None, :]).sum(-1))
        b = torch.cat((a, torch.ones_like(a[:, :1])), -1)
        e = y - (V @ b[:, :, None])[:, :, 0]
        ap2 = (1.0 - a * a).square()                                  # (G, h)
        x2 = x.square().sum(-1)                                       # (G,)
        b2 = b.square().sum(-1)                                       # (G,)
        Vh = V[:, :, :h]                                              # (G, o, h)
        # Exact JJ^T = diag(b2) + x2 * (Vh * ap2) @ Vh^T
        JJ = (Vh * (ap2 * x2[:, None])[:, None, :]) @ Vh.mT + b2[:, None, None] * eye_o
        lam = torch.linalg.solve(JJ + 1e-10 * eye_o, e[:, :, None])[:, :, 0]
        gV = lam[:, :, None] * b[:, None, :]
        gW = ((Vh.mT @ lam[:, :, None])[:, :, 0] * (1.0 - a * a))[:, :, None] * x[:, None, :]
        W = W + gW
        V = V + gV
        Wbar = Wbar + inv_t * (W - Wbar)
        Vbar = Vbar + inv_t * (V - Vbar)
        return W, V, Wbar, Vbar

    # 3. r-free unweighted diagonal Online Gauss-Newton with Woodbury (2p) — zero r, zero rate!
    def step_ogn_diag(W, V, LW, LV, x, y):
        wW = 1.0 / LW
        wV = 1.0 / LV
        a = torch.tanh((W * x[:, None, :]).sum(-1))
        b = torch.cat((a, torch.ones_like(a[:, :1])), -1)
        e = y - (V @ b[:, :, None])[:, :, 0]
        ap = 1.0 - a * a
        x2 = x.square()
        s_x = (wW * x2[:, None, :]).sum(-1) * (ap * ap)               # (G, h)
        Vh = V[:, :, :h]
        # Exact S = J diag(w) J^T
        S = (Vh * s_x[:, None, :]) @ Vh.mT + torch.diag_embed((wV * b.square()[:, None, :]).sum(-1))
        M_inv = torch.linalg.inv(S + eye_o)
        al = (M_inv @ e[:, :, None])[:, :, 0]
        gV = al[:, :, None] * b[:, None, :]
        gW = ((Vh.mT @ al[:, :, None])[:, :, 0] * ap)[:, :, None] * x[:, None, :]
        W = W + wW * gW
        V = V + wV * gV
        # Exact diagonal of J^T J (unweighted, no r!)
        hV = b.square()[:, None, :].expand_as(LV)
        hW = ((Vh.square().sum(1) * (ap * ap))[:, :, None] * x2[:, None, :])
        LW = LW + hW
        LV = LV + hV
        return W, V, LW, LV

    f_pol = torch.compile(step_polyak)
    f_kac = torch.compile(step_kaczmarz)
    f_ogn = torch.compile(step_ogn_diag)

    Wp, Vp, Wpb, Vpb = W0.clone(), V0.clone(), W0.clone(), V0.clone()
    Wk, Vk, Wkb, Vkb = W0.clone(), V0.clone(), W0.clone(), V0.clone()
    Wo, Vo = W0.clone(), V0.clone()
    LW = torch.full_like(W0, 2.0 / v1)
    LV = torch.full_like(V0, 2.0 / v2)

    looks = {nm: [] for nm in ("polyak", "polyak_avg", "kaczmarz", "kacz_avg", "ogn_diag")}
    with torch.no_grad():
        for i in range(60000):
            inv_t = 1.0 / (i + 1)
            xi, yi = X[:, i], Y[:, i]
            Wp, Vp, Wpb, Vpb = f_pol(Wp, Vp, Wpb, Vpb, xi, yi, inv_t)
            Wk, Vk, Wkb, Vkb = f_kac(Wk, Vk, Wkb, Vkb, xi, yi, inv_t)
            Wo, Vo, LW, LV = f_ogn(Wo, Vo, LW, LV, xi, yi)
            if i + 1 >= 56000 and (i + 1) % 1000 == 0:
                looks["polyak"].append(eval_net(Wp, Vp))
                looks["polyak_avg"].append(eval_net(Wpb, Vpb))
                looks["kaczmarz"].append(eval_net(Wk, Vk))
                looks["kacz_avg"].append(eval_net(Wkb, Vkb))
                looks["ogn_diag"].append(eval_net(Wo, Vo))
            if (i + 1) in (5000, 30000):
                print(f"  progress {i + 1}/60000 ({time.time() - t0:.1f}s)", flush=True)

    print(f"Part 2 elapsed: {time.time() - t0:.1f}s", flush=True)
    means = {nm: np.mean(v, 0) for nm, v in looks.items()}
    print("  (Adam bar from lived_adam_v1.py: lived [.0198, .0154, .0196, .0678]; reread-all [.007-.023])", flush=True)
    for g in range(G):
        lbl = ("lived " if g < len(names) else "random") + f" {g % len(names)}"
        row = " | ".join(f"{nm}:{means[nm][g]:.4f}" for nm in ("polyak", "polyak_avg", "kaczmarz", "kacz_avg", "ogn_diag"))
        print(f"  {lbl} | {row}", flush=True)


def main():
    run_570_audit()
    run_rfree_online()


if __name__ == "__main__":
    main()
