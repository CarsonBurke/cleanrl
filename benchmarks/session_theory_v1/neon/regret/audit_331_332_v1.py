"""Audit of REGRET_LINE items 331 (moving_weights_critic/pay) and 332 (early_loss_v1).
Tests rival predictions:
1. 331 critic: unweighted all-state error (code) vs visited-state error (docstring).
2. 331 pay: same-turn d^2 bias bug in `told` (updating G before V += G u) vs causal pre-update G vs exactG.
3. 332 early_loss:
   (a) Zero-ridge bias in `pool` vs neutral-prior model pool (R shrunk to 0, P shrunk to 1/S).
   (b) Why tried acts stay misjudged: visit-count & probability distribution of optimal actions a*(s)
       among tried-but-mischosen states, plus decomposition into R-error vs P-error vs zero-ridge vs staleness.
Uses exact same 100 random tables and RNG seeds as lead's scripts."""
import numpy as np


def make_tables(n=100, S=6, A=3):
    r = np.random.default_rng(1)
    P = r.dirichlet(np.ones(S) * 0.3, (n, S, A))
    R = r.normal(size=(n, S, A))
    return P, R


def pol(x):
    p = np.exp(x - x.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def opt_pay(P, R, g=0.9):
    n, S, A = R.shape
    Q = np.zeros((n, S, A))
    for _ in range(400):
        Q = R + g * np.einsum("nsaz,nz->nsa", P, Q.max(2))
    pi = Q.argmax(2)
    PP = np.take_along_axis(P, pi[:, :, None, None], 2)[:, :, 0]
    mu = np.ones((n, S)) / S
    for _ in range(3000):
        mu = 0.5 * mu + 0.5 * np.einsum("ns,nsz->nz", mu, PP)
    opt = (mu * np.take_along_axis(R, pi[:, :, None], 2)[:, :, 0]).sum(1)
    return opt, pi, Q


def audit_331_critic():
    print("=== 331 CRITIC AUDIT: all-state (code) vs visited-state (docstring) ===")
    g, n, S, A, T = 0.9, 100, 6, 3, 12000
    I = np.eye(S)
    ks = np.array([0.02, 0.05, 0.1, 0.2, 0.4])
    K = len(ks)
    N = np.arange(n)

    def solve(th, P, R):
        p = pol(th)
        M = np.linalg.inv(I - g * np.einsum("nsa,nsaz->nsz", p, P))
        V = np.einsum("nsz,nz->ns", M, (p * R).sum(2))
        Q = R + g * np.einsum("nsaz,nz->nsa", P, V)
        return p, V, M[:, :, :, None] * (p * (Q - V[:, :, None]))[:, None]

    for eta in (0.0, 0.001, 0.01, 0.1):
        P, R = make_tables(n, S, A)
        rng = np.random.default_rng(2)
        cum = P.cumsum(3)
        th = np.zeros((n, S, A))
        s = np.zeros(n, int)
        V = {m: np.zeros((n, K, S)) for m in ("plain", "told", "exactG")}
        G = np.zeros((n, K, S, S, A))
        err_all = {m: np.zeros((n, K)) for m in V}
        err_vis = {m: np.zeros((n, K)) for m in V}
        var_all = np.zeros(n)
        var_vis_sum = np.zeros(n)
        var_vis_sq = np.zeros(n)
        cnt = 0
        for t in range(T):
            p, Vt, Gt = solve(th, P, R)
            a = (p[N, s].cumsum(1) > rng.random((n, 1))).argmax(1)
            s2 = np.minimum((cum[N, s, a] > rng.random((n, 1))).argmax(1), S - 1)
            y = R[N, s, a]
            if t >= T // 10:
                cnt += 1
                vts = Vt[N, s]
                var_all += Vt.var(1)
                var_vis_sum += vts
                var_vis_sq += vts ** 2
                for m in V:
                    err_all[m] += ((V[m] - Vt[:, None]) ** 2).mean(2)
                    err_vis[m] += (V[m][N, :, s] - vts[:, None]) ** 2
            u = eta * Gt.mean(1)
            sc = np.zeros((n, S, A))
            sc[N, s] -= p[N, s]
            sc[N, s, a] += 1
            for m in V:
                d = y[:, None] + g * V[m][N, :, s2] - V[m][N, :, s]
                if m == "told":
                    G[N, :, s] += ks[None, :, None, None] * (d[:, :, None, None] * sc[:, None] + g * G[N, :, s2] - G[N, :, s])
                V[m][N, :, s] += ks * d
            V["told"] += np.einsum("nksza,nza->nks", G, u)
            V["exactG"] += np.einsum("nsza,nza->ns", Gt, u)[:, None]
            th = th + u
            s = s2
        v_vis = np.maximum(var_vis_sq / cnt - (var_vis_sum / cnt) ** 2, 1e-12) * cnt
        res_all = {m: np.median(err_all[m] / var_all[:, None], 0).min() for m in V}
        res_vis = {m: np.median(err_vis[m] / v_vis[:, None], 0).min() for m in V}
        print(
            f"eta={eta:5g} | ALL-state: plain={res_all['plain']:.4f} told={res_all['told']:.4f} exactG={res_all['exactG']:.4f}"
            f" | VISITED-state: plain={res_vis['plain']:.4f} told={res_vis['told']:.4f} exactG={res_vis['exactG']:.4f}"
        )


def audit_331_pay():
    print("\n=== 331 PAY AUDIT: plain vs told(buggy) vs told_causal vs exactG vs true(1step) ===")
    g, n, S, A, T = 0.9, 100, 6, 3, 2000
    P, R = make_tables(n, S, A)
    opt, _, _ = opt_pay(P, R, g)
    cum = P.cumsum(3)
    I = np.eye(S)
    et = np.array([0.01, 0.03, 0.1, 0.3, 1.0])
    ks_std = np.array([0.03, 0.1, 0.2, 0.4])

    for mode in ("plain", "told_buggy", "told_causal", "exactG", "true_every1"):
        ks = np.array([0.0]) if mode == "true_every1" else ks_std
        E, K = np.meshgrid(et, ks, indexing="ij")
        E, K = E.ravel(), K.ravel()
        C = len(E)
        rng = np.random.default_rng(2)
        N, L = np.arange(n)[:, None], np.arange(C)[None]
        th = np.zeros((n, C, S, A))
        V = np.zeros((n, C, S))
        G = np.zeros((n, C, S, S, A))
        s = np.zeros((n, C), int)
        tot = np.zeros((n, C))
        v_bias_500 = None
        for t in range(1, T + 1):
            if mode in ("true_every1", "exactG"):
                p_all = pol(th)
                M = np.linalg.inv(I - g * np.einsum("ncsa,nsaz->ncsz", p_all, P))
                Vt = np.einsum("ncsz,ncz->ncs", M, (p_all * R[:, None]).sum(3))
                if mode == "true_every1":
                    V = Vt
                else:
                    Qt = R[:, None] + g * np.einsum("nsaz,ncz->ncsa", P, Vt)
                    Gt = M[:, :, :, :, None] * (p_all * (Qt - Vt[:, :, :, None]))[:, :, None]
            x = th[N, L, s]
            p = pol(x)
            U = rng.random((n, 1))
            W = rng.random((n, 1))
            a = np.minimum((p.cumsum(2) < U[:, :, None]).sum(2), A - 1)
            s2 = np.minimum((cum[N, s, a] < W[:, :, None]).sum(2), S - 1)
            y = R[N, s, a]
            tot += y
            d = y + g * V[N, L, s2] - V[N, L, s]
            sc = -p
            sc[N, L, a] += 1
            if mode != "true_every1":
                if mode == "told_buggy":
                    Gs = G[N, L, s]
                    Gn = g * G[N, L, s2] - Gs
                    Gn[N, L, s] += d[:, :, None] * sc
                    G[N, L, s] = Gs + K[None, :, None, None] * Gn
                    V[N, L, s] += K * d
                    V += (E * d)[:, :, None] * (np.moveaxis(G, 3, 2)[N, L, s] @ sc[:, :, :, None])[..., 0]
                elif mode == "told_causal":
                    # Apply shift using pre-update G (independent of d_t, sc_t given H_t), then update V and G
                    shift = (E * d)[:, :, None] * (np.moveaxis(G, 3, 2)[N, L, s] @ sc[:, :, :, None])[..., 0]
                    Gs = G[N, L, s]
                    Gn = g * G[N, L, s2] - Gs
                    Gn[N, L, s] += d[:, :, None] * sc
                    G[N, L, s] = Gs + K[None, :, None, None] * Gn
                    V[N, L, s] += K * d
                    V += shift
                elif mode == "exactG":
                    V[N, L, s] += K * d
                    V += (E * d)[:, :, None] * (np.moveaxis(Gt, 3, 2)[N, L, s] @ sc[:, :, :, None])[..., 0]
                else:
                    V[N, L, s] += K * d
            th[N, L, s] += (E * d)[:, :, None] * sc
            s = s2
            if t == 500:
                p_all = pol(th)
                M = np.linalg.inv(I - g * np.einsum("ncsa,nsaz->ncsz", p_all, P))
                Vt = np.einsum("ncsz,ncz->ncs", M, (p_all * R[:, None]).sum(3))
                v_bias_500 = (V - Vt).mean(axis=(0, 2))
            if t in (500, 2000):
                z = tot / t
                z = np.where(np.isfinite(z), z, -9)
                q = z.mean(0)
                i = q.argmax()
                per_eta = " ".join(f"{e:g}:{q[E==e].max():.3f}" for e in et)
                bias_str = f" mean(V-Vt)@eta=1:{v_bias_500[E==1.0].mean():+.2f}" if (t == 500 and v_bias_500 is not None) else ""
                print(f"{mode:11s} t={t:4d}: best(eta={E[i]:g},k={K[i]:g}) pay={q[i]:.4f} | {per_eta}{bias_str}")


def audit_332_early_loss():
    print("\n=== 332 EARLY LOSS AUDIT: zero-ridge vs neutral-prior pool vs oracle-R/P + extinction stats ===")
    g, n, S, A, T = 0.9, 100, 6, 3, 2000
    P, R = make_tables(n, S, A)
    opt, pi_opt, Q_opt = opt_pay(P, R, g)
    cum = P.cumsum(3)
    X = S * A
    et = np.array([0.03, 0.1, 0.3, 1.0, 3.0, 10.0])

    modes = [
        ("all", np.array([0.03, 0.1, 0.2, 0.4, 0.7])),
        ("pool_zero", np.array([0.03, 0.3, 1.0])),
        ("pool_neutral", np.array([0.03, 0.3, 1.0, 3.0])),
        ("pool_trueP", np.array([0.03, 0.3, 1.0])),  # true P for tried acts, neutral prior for untried; R from lived rows
        ("pool_trueR", np.array([0.03, 0.3, 1.0])),  # true R for tried acts, empirical P with neutral prior
        ("seen1T", np.array([0.0])),
        ("allT", np.array([0.0])),
    ]

    for mode, ks in modes:
        E, K = np.meshgrid(et, ks, indexing="ij")
        E, K = E.ravel(), K.ravel()
        C = len(E)
        rng = np.random.default_rng(2)
        N, L = np.arange(n)[:, None], np.arange(C)[None]
        th = np.zeros((n, C, S, A))
        Q = np.zeros((n, C, S, A))
        s = np.zeros((n, C), int)
        tot = np.zeros((n, C))
        H = np.zeros((n, C, X, S))
        c = np.zeros((n, C, X))
        Y = np.zeros((n, C, X))
        I_S = np.eye(S)

        for t in range(1, T + 1):
            p_all = pol(th)
            if mode in ("allT", "seen1T"):
                V = np.linalg.solve(I_S - g * np.einsum("ncsa,nsaz->ncsz", p_all, P), (p_all * R[:, None]).sum(3)[..., None])[..., 0]
                Q = R[:, None] + g * np.einsum("nsaz,ncz->ncsa", P, V)
            elif mode == "pool_zero" and t > 1:
                B = (H[:, :, :, :, None] * p_all[:, :, None]).reshape(n, C, X, X) * (-g)
                B[:, :, np.arange(X), np.arange(X)] += c + K[None, :, None]
                Q = np.linalg.solve(B, Y[..., None])[..., 0].reshape(n, C, S, A)
            elif mode in ("pool_neutral", "pool_trueP", "pool_trueR") and t > 1:
                # Neutral prior: R_hat = Y / (c + k_r) (prior mean 0); P_hat = (H + k_p/S) / (c + k_p) (prior uniform 1/S)
                # Solve V = (I - g P_pi)^-1 R_pi, then Q = R_hat + g P_hat V
                kk = K[None, :, None]
                c_sa = c.reshape(n, C, S, A)
                R_hat = (Y / (c + kk)).reshape(n, C, S, A)
                P_hat = (H + kk[:, :, :, None] / S) / (c[:, :, :, None] + kk[:, :, :, None])
                P_hat = P_hat.reshape(n, C, S, A, S)
                if mode == "pool_trueP":
                    # Give true P only for tried (s,a); untried still uses uniform 1/S
                    seen = (c_sa > 0)[..., None]
                    P_hat = np.where(seen, P[:, None], P_hat)
                    # Note: R is deterministic so for c >= 1, Y/c is exact R! Use k_r=0 for tried, 0 for untried
                    R_hat = np.where(c_sa > 0, (Y / np.maximum(c, 1.0)).reshape(n, C, S, A), 0.0)
                elif mode == "pool_trueR":
                    R_hat = np.where(c_sa > 0, R[:, None], 0.0)
                P_pi = np.einsum("ncsa,ncsaz->ncsz", p_all, P_hat)
                R_pi = (p_all * R_hat).sum(3)
                V = np.linalg.solve(I_S - g * P_pi, R_pi[..., None])[..., 0]
                Q = R_hat + g * np.einsum("ncsaz,ncz->ncsa", P_hat, V)

            p = pol(th[N, L, s])
            U = rng.random((n, 1))
            W = rng.random((n, 1))
            a = np.minimum((p.cumsum(2) < U[:, :, None]).sum(2), A - 1)
            s2 = np.minimum((cum[N, s, a] < W[:, :, None]).sum(2), S - 1)
            y = R[N, s, a]
            tot += y

            i_sa = s * A + a
            H[N, L, i_sa, s2] += 1
            c[N, L, i_sa] += 1
            Y[N, L, i_sa] += y

            if mode == "all":
                Q[N, L, s, a] += K * (y + g * (pol(th[N, L, s2]) * Q[N, L, s2]).sum(2) - Q[N, L, s, a])

            q = Q[N, L, s]
            if mode == "seen1T":
                w = c.reshape(n, C, S, A)[N, L, s] >= 1
                q = np.where(w, q, (p * q * w).sum(2, keepdims=True) / np.maximum((p * w).sum(2, keepdims=True), 1e-12))

            th[N, L, s] += E[None, :, None] * (q - (p * q).sum(2, keepdims=True))
            s = s2

            if t in (100, 500, 2000):
                z = tot / t
                qmean = z.mean(0)
                bi = qmean.argmax()
                # Extinction diagnostic at best (eta, k): for optimal action a*(s), check count and prob
                c_best = c[:, bi].reshape(n, S, A)
                p_best = pol(th[:, bi])
                # Gather counts and probs for optimal action pi_opt[n, s]
                c_opt = np.take_along_axis(c_best, pi_opt[:, :, None], 2)[:, :, 0]
                p_opt = np.take_along_axis(p_best, pi_opt[:, :, None], 2)[:, :, 0]
                wrong = p_opt < 0.5
                tried_wrong = wrong & (c_opt >= 1)
                untried_wrong = wrong & (c_opt == 0)
                extinct_tried = tried_wrong & (p_opt < 0.01)
                med_c_tw = np.median(c_opt[tried_wrong]) if tried_wrong.any() else 0.0
                mean_c_tw = np.mean(c_opt[tried_wrong]) if tried_wrong.any() else 0.0
                print(
                    f"{mode:12s} t={t:4d}: best(eta={E[bi]:g},k={K[bi]:g}) pay={qmean[bi]:.3f}"
                    f" | a* wrong:{wrong.mean():.2f} (untried:{untried_wrong.mean():.2f}, tried:{tried_wrong.mean():.2f},"
                    f" extinct<1%:{extinct_tried.mean():.2f}, med_c_tried_wrong:{med_c_tw:.1f}, mean_c:{mean_c_tw:.1f})"
                )


if __name__ == "__main__":
    audit_331_critic()
    audit_331_pay()
    audit_332_early_loss()
