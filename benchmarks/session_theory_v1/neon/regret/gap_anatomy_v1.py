"""
Diagnostic decomposition of the 2-3x gap between one-pass O(p) (Adam .015-.068, prox_adagrad
.016-.117) and reread-all (.007-.023) on the exact 4 natural HalfCheetah lives (h=64, p=2706).

PURE DIAGNOSIS (not picking a rule!). Separates four distinct sources of the gap:
  1. Exact per-look trajectory (56k, 57k, 58k, 59k, 60k) of prox_adagrad on lived 0-3 (tests
     whether lived 3's .1166 5-look mean vs .0504 at 60k came from single-row spikes).
  2. Gait-order non-stationarity: one-pass prox_adagrad on SHUFFLED ep 0..59 vs LIVED order.
  3. Multi-pass rereading WITH O(p) diagonal optimizer (20 epochs of Adam over 60k rows) vs
     one-pass Adam, AND vs multi-pass FULL O(p^2) Gauss-Newton (reread 60k vs reread last 15k
     ep 45..59, isolating distribution shift ep 0..59 -> 60..69!).

Pre-registered diagnostic guesses (written before running):
  1. lived 3's prox_adagrad 5-look .1166 vs .0504 at 60k comes from 1-2 spikes > 0.15 at 56k-59k
     (large repair_frac ~ 0.60 on outlier rows).
  2. Shuffled one-pass prox_adagrad improves lived 3 stability (eliminating late gait spikes) while
     slightly hurting lived 0-2 if ep 50..59 gait shift matters, OR improving all 4 if early-tumble
     rows were harming lived order.
  3. Multi-pass diagonal Adam (20 epochs, O(p) memory) closes MOST (> 60%) of the gap to full
     O(p^2) reread-all (proving multi-pass re-evaluation matters at least as much as O(p^2)
     curvature!), while still trailing full O(p^2) LM by 15-40% due to off-diagonal anisotropy.
  4. Rereading only last 15k rows (ep 45..59) matches or beats rereading all 60k rows on ep 60..69
     (confirming ep 0..44 policy-shift bias under misspecification).
"""

import math
import time
import numpy as np
import torch

HOME = "/var/tmp/oab/lead"
dev = torch.device("cuda")


def main():
    t0 = time.time()
    names = open(f"{HOME}/lives_nat.txt").read().split()
    h = 64
    norm = lambda z: (z - z[:60000].mean(0)) / z[:60000].std(0).clamp_min(1e-8)
    X_list, Y_list = [], []
    for n in names:
        q = torch.load(f"{HOME}/{n}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        S, A, R, Sn = (q[c][:70000].double().to(dev) for c in ("S", "A", "R", "Sn"))
        X_list.append(norm(torch.cat((S, A), 1)).float())
        Y_list.append(norm(torch.cat((Sn - S, R[:, None]), 1)).float())
    one = torch.ones(70000, 1, device=dev)
    X = torch.cat((torch.stack(X_list), one.expand(len(names), -1, -1)), 2)   # (4, 70000, 24)
    Y = torch.stack(Y_list)                                                    # (4, 70000, 18)
    G, k, o = len(names), 24, 18
    v1, v2 = 1.5 ** 2 / k, 1.0 / h
    future = slice(60000, 70000)

    def eval_net(W_v, V_v):
        a = torch.tanh(X[:, future] @ W_v.mT)
        p = a @ V_v[:, :, :h].mT + V_v[:, :, h][:, None, :]
        return ((Y[:, future] - p).square().mean(1) / Y[:, future].var(1)).mean(-1).cpu().numpy()

    # --- 1 & 2: Proximal AdaGrad lived order (per-look 56k..60k) vs shuffled order ---
    torch.manual_seed(1)
    W0 = (torch.randn(h, k, device=dev) * (v1 / 2) ** 0.5).expand(G, h, k).clone()
    V0 = (torch.randn(o, h + 1, device=dev) * (v2 / 2) ** 0.5).expand(G, o, h + 1).clone()
    c1, c2 = math.sqrt(0.75 * v1), math.sqrt(0.75 * v2)
    eye_o = torch.eye(o, device=dev).unsqueeze(0)

    def step_prox(W_v, V_v, SW_v, SV_v, x, y):
        a = torch.tanh((W_v * x[:, None, :]).sum(-1))
        b = torch.cat((a, torch.ones_like(a[:, :1])), -1)
        e = y - (V_v @ b[:, :, None])[:, :, 0]
        ap = 1.0 - a * a
        Vh = V_v[:, :, :h]
        gV = e[:, :, None] * b[:, None, :]
        gW = ((Vh.mT @ e[:, :, None])[:, :, 0] * ap)[:, :, None] * x[:, None, :]
        SW_v = SW_v + gW * gW
        SV_v = SV_v + gV * gV
        wW = c1 / (SW_v.sqrt() + 1e-12)
        wV = c2 / (SV_v.sqrt() + 1e-12)
        x2 = x * x
        s_x = (wW * x2[:, None, :]).sum(-1) * (ap * ap)
        S_mat = (Vh * s_x[:, None, :]) @ Vh.mT + torch.diag_embed((wV * (b * b)[:, None, :]).sum(-1))
        al = torch.linalg.solve(S_mat + eye_o, e[:, :, None])[:, :, 0]
        W_v = W_v + wW * (((Vh.mT @ al[:, :, None])[:, :, 0] * ap)[:, :, None] * x[:, None, :])
        V_v = V_v + wV * (al[:, :, None] * b[:, None, :])
        return W_v, V_v, SW_v, SV_v

    fast_prox = torch.compile(step_prox)
    perm = torch.randperm(60000, generator=torch.Generator(dev).manual_seed(1), device=dev)

    for order_name, idx in (("lived_order", torch.arange(60000, device=dev)), ("shuffled_60k", perm)):
        W, V, SW, SV = W0.clone(), V0.clone(), torch.zeros_like(W0), torch.zeros_like(V0)
        looks = []
        with torch.no_grad():
            for step_i in range(60000):
                j = idx[step_i]
                W, V, SW, SV = fast_prox(W, V, SW, SV, X[:, j], Y[:, j])
                if step_i + 1 >= 56000 and (step_i + 1) % 1000 == 0:
                    looks.append(eval_net(W, V))
        looks = np.array(looks)  # (5, 4)
        print(f"\n=== 1-PASS prox_adagrad ({order_name}, elapsed={time.time()-t0:.1f}s) ===", flush=True)
        for g in range(G):
            vals = " ".join(f"{v:.4f}" for v in looks[:, g])
            print(f"  lived {g} | 56k..60k: [{vals}] | mean={looks[:, g].mean():.4f} med={np.median(looks[:, g]):.4f}", flush=True)

    # --- 3: Multi-pass O(p) diagonal Adam (20 epochs, minibatch 256, lr=3e-3 -> 3e-4 cosine) ---
    print(f"\n=== MULTI-PASS O(p) DIAGONAL ADAM (20 epochs over 60k vs last 15k) ===", flush=True)
    for tag, start_i in (("mp_adam_60k", 0), ("mp_adam_last15k", 45000)):
        N = 60000 - start_i
        W = W0.clone().requires_grad_(True)
        V = V0.clone().requires_grad_(True)
        opt = torch.optim.Adam([W, V], lr=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20 * (N // 256))
        gen = torch.Generator(dev).manual_seed(1)
        for ep in range(20):
            p_idx = start_i + torch.randperm(N, generator=gen, device=dev)
            for b0 in range(0, N - 255, 256):
                bi = p_idx[b0:b0 + 256]
                xb, yb = X[:, bi], Y[:, bi]
                a = torch.tanh(xb @ W.mT)
                pred = a @ V[:, :, :h].mT + V[:, :, h][:, None, :]
                loss = (yb - pred).square().mean() * G
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
        with torch.no_grad():
            res = eval_net(W, V)
        print(f"  {tag:16s} | " + " ".join(f"lived{g}:{res[g]:.4f}" for g in range(G)) + f" ({time.time()-t0:.1f}s)", flush=True)

    # --- 4: Full O(p^2) Gauss-Newton LM reread (all 60k vs last 15k ep 45..59, 60 LM steps) ---
    print(f"\n=== FULL O(p^2) GAUSS-NEWTON LM REREAD (all 60k vs last 15k ep 45..59) ===", flush=True)
    torch.set_default_dtype(torch.float64)
    n1, n2 = h * k, (h + 1) * o
    prior = torch.cat((torch.full((n1,), 1.0 / v1, device=dev), torch.full((n2,), 1.0 / v2, device=dev)))
    split = lambda t: (t[:n1].view(h, k), t[n1:].view(o, h + 1))

    def parts(t, x):
        Wm, Vm = split(t)
        a = torch.tanh(x @ Wm.T)
        F = ((1.0 - a * a)[:, :, None] * x[:, None]).flatten(1)
        b = torch.cat((a, torch.ones(len(a), 1, device=dev)), 1)
        return F, b, b @ Vm.T, Vm

    def normal(t, x, y, r, t0_v):
        H, g = torch.zeros(n1 + n2, n1 + n2, device=dev), torch.zeros(n1 + n2, device=dev)
        for i in range(0, len(x), 15000):
            F, b, p, Vm = parts(t, x[i:i + 15000])
            U = Vm[:, :h]
            C = (U / r[:, None]).T @ U
            H[:n1, :n1] += F.T @ F * C.repeat_interleave(k, 0).repeat_interleave(k, 1)
            Fb = F.T @ b
            cross = (Fb[:, None] * (U / r[:, None]).T.repeat_interleave(k, 0)[:, :, None]).flatten(1)
            H[:n1, n1:] += cross
            H[n1:, :n1] += cross.T
            H[n1:, n1:] += torch.kron(torch.diag(1.0 / r), b.T @ b)
            e = (y[i:i + 15000] - p) / r
            g[:n1] += (F * (e @ U).repeat_interleave(k, 1)).sum(0)
            g[n1:] += (e.T @ b).flatten()
        H.diagonal().add_(prior)
        return H, g - prior * (t - t0_v)

    def loss_lm(t, x, y, r, t0_v):
        Wm, Vm = split(t)
        a = torch.tanh(x @ Wm.T)
        return 0.5 * ((y - a @ Vm[:, :h].T - Vm[:, h]).square() / r).sum() + 0.5 * (prior * (t - t0_v).square()).sum()

    def settle(t, x, y, r, t0_v, most=20):
        lam, L = 1e-2, loss_lm(t, x, y, r, t0_v)
        for _ in range(most):
            H, g = normal(t, x, y, r, t0_v)
            while True:
                c = t + torch.linalg.solve(H + lam * torch.diag(H.diagonal()), g)
                Lc = loss_lm(c, x, y, r, t0_v)
                if Lc < L or lam > 1e8:
                    break
                lam *= 5
            gain, t, L, lam = L - Lc, c, Lc, lam / 5
            if gain < 1e-5 * L:
                break
        return t

    for g in range(G):
        xg, yg = X[g].double(), Y[g].double()
        t_start = torch.cat((W0[g].double().ravel(), V0[g].double().ravel()))
        res_g = []
        for tag, sl in (("lm_60k", slice(0, 60000)), ("lm_last15k", slice(45000, 60000))):
            t_cur = t_start.clone()
            r = torch.full((o,), 0.1, device=dev)
            for _ in range(3):
                t_cur = settle(t_cur, xg[sl], yg[sl], r, t_start, 20)
                r = (yg[sl] - parts(t_cur, xg[sl])[2]).square().mean(0).clamp_min(1e-6)
            yf = yg[future]
            fm = ((yf - parts(t_cur, xg[future])[2]).square().mean(0) / yf.var(0)).mean().item()
            res_g.append(f"{tag}:{fm:.4f}")
        print(f"  lived {g} | " + " | ".join(res_g) + f" ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
