"""Diagnose the early burst of net_belief_v3.py (H=64, r=64) on HalfCheetah rows (3be88a42 part 1).
Logs exact worst lives, turns, answers, s2, d, a, ||dm||, ||W1||, ||W2||, and compares r=18 vs r=64."""
import numpy as np
import torch

T = 6000
f = np.load("benchmarks/sepclip_stream_ac_v1/mechanism_diagnostic_records.npz")
X, Ac, Rw = (f[k].astype(float) for k in ("x", "native", "reward"))
end = (f["term"] + f["trunc"]) > 0
E, D, G = X.shape[1], 24, 18
inp = np.zeros((T, E, D))
an = np.zeros((T, E, G))
for e in range(E):
    i = np.flatnonzero(~end[:-1, e])[:T]
    inp[:, e] = np.concatenate([X[i, e], Ac[i, e], np.ones((T, 1))], 1)
    an[:, e] = np.concatenate([X[i + 1, e] - X[i, e], Rw[i, e, None]], 1)

print("Answer stds (median across 16 lives):", np.round(np.median(an.std(0), axis=0), 4))
print("Answer stds min/max across 18 answers:", f"{np.median(an.std(0), axis=0).min():.4f} / {np.median(an.std(0), axis=0).max():.4f}")

fin = an.std(0)
dv = torch.device("cuda")
tt = lambda q: torch.as_tensor(q, device=dv, dtype=torch.float64)
mu = tt(an.mean(0))
inp_t, an_t, fin_t = tt(inp) / D**0.5, tt(an), tt(fin)
H = 64
P = G * D + H * D + G * H
eyeG = torch.eye(G, device=dv, dtype=torch.float64)


def fj(m, x):
    W0 = m[:, :G * D].view(E, G, D)
    y = (W0 @ x[..., None])[..., 0]
    Js = [torch.einsum("gk,ei->egki", eyeG, x).reshape(E, G, G * D)]
    W1 = m[:, G * D:G * D + H * D].view(E, H, D)
    W2 = m[:, G * D + H * D:].view(E, G, H)
    h = torch.tanh((W1 @ x[..., None])[..., 0])
    y = y + (W2 @ h[..., None])[..., 0] / H**0.5
    Js += [
        ((W2 * (1 - h * h)[:, None])[..., None] * x[:, None, None] / H**0.5).reshape(E, G, H * D),
        torch.einsum("gk,ei->egki", eyeG, h / H**0.5).reshape(E, G, G * H),
    ]
    return y, torch.cat(Js, 2)


for r in (64, 18):
    torch.manual_seed(1)
    m = torch.zeros(E, P, device=dv, dtype=torch.float64)
    m[:, G * D:G * D + H * D] = torch.randn(H * D, device=dv, dtype=torch.float64)
    K = P - r
    B = torch.zeros(E, r, P, device=dv, dtype=torch.float64)
    a = torch.ones(E, device=dv, dtype=torch.float64)
    c = torch.zeros_like(m)
    v = c.clone()
    S = torch.zeros_like(a)
    Jt = S.clone()
    U = S.clone()
    s2 = torch.ones_like(a)
    d = torch.zeros_like(a)

    L = torch.zeros(2, E, G, device=dv, dtype=torch.float64)
    L0 = L.clone()
    # Record per-turn normalized squared error for first 500 turns (plus max over all T)
    err_hist = np.zeros((T, E, G))
    s2_hist = np.zeros((T, E))
    d_hist = np.zeros((T, E))
    a_hist = np.zeros((T, E))
    dm_hist = np.zeros((T, E))
    floor_hit = np.zeros((T, E), dtype=bool)
    nonlin_err = np.zeros((T, E))

    for t in range(T):
        x = inp_t[t]
        y, J = fj(m, x)
        miss = an_t[t] - y
        hf = int(t >= T // 2)
        nerr = (miss / fin_t) ** 2
        L[hf] += nerr
        L0[hf] += ((an_t[t] - mu) / fin_t) ** 2
        err_hist[t] = nerr.cpu().numpy()
        s2_hist[t] = s2.cpu().numpy()
        d_hist[t] = d.cpu().numpy()
        a_hist[t] = a.cpu().numpy()

        g = (J * miss[..., None]).sum(1)
        N_ = torch.cat([B, J / s2.sqrt()[:, None, None]], 1)
        w, Q = torch.linalg.eigh(N_ @ N_.mT)
        w = w.clamp(min=0)
        R = Q.mT @ N_
        al = a[:, None]
        Rg = (R @ g[..., None])[..., 0] / (al * (al + w))
        dm = (g / al - (Rg[:, None] @ R)[:, 0]) / s2[:, None]
        dm_hist[t] = dm.norm(dim=1).cpu().numpy()

        # Check nonlinearity gap: |(f(m+dm, x) - f(m, x)) - J dm|
        y_after, _ = fj(m + dm, x)
        lin_step = (J @ dm[..., None])[..., 0]
        nonlin_err[t] = ((y_after - y - lin_step) / fin_t).norm(dim=1).cpu().numpy()

        low, top = w[:, :G], w[:, G:]
        var = ((K - G) / a + (1 / (al + low)).sum(1)) / K
        lam = 1 / (1 / (al + top) + d[:, None])
        a = 1 / (var + d)
        B = R[:, G:] * ((lam - a[:, None]).clamp(min=0) / top.clamp(min=1e-12)).sqrt()[..., None]
        Lc = torch.linalg.cholesky(J @ J.mT + 1e-9 * eyeG)
        so = lambda q: torch.linalg.solve_triangular(Lc, q, upper=False)
        Z = so(J)
        de = so(miss[..., None])[..., 0] - (Z @ c[..., None])[..., 0]
        zv = (Z @ v[..., None])[..., 0]
        S = S + (de ** 2).sum(1)
        Jt = Jt + (de * zv).sum(1)
        U = U + (so(eyeG.expand(E, G, G)) ** 2).sum((1, 2))
        raw_s2 = -Jt / U
        fl_s2 = 0.01 * S / U
        floor_hit[t] = (raw_s2 < fl_s2).cpu().numpy()
        s2 = torch.minimum(torch.maximum(raw_s2, fl_s2), S / (2 * U))
        d = (S - 2 * s2 * U).clamp(min=0) / (P * (t + 1))
        v = v + (Z.mT @ (de - zv)[..., None])[..., 0]
        c = c + (Z.mT @ de[..., None])[..., 0] - dm
        m = m + dm

    q = (L / L0).cpu().numpy()
    print(f"\n================ r={r} ================")
    print(f"first half: mean={q[0].mean():.4f}, median={np.median(q[0].mean(1)):.4f}, pay={q[0,:,17].mean():.4f}")
    print(f"second half: mean={q[1].mean():.4f}, median={np.median(q[1].mean(1)):.4f}, pay={q[1,:,17].mean():.4f}")
    print("Per-life first-half mean:", np.round(q[0].mean(1), 4))
    print("Per-life first-half pay :", np.round(q[0, :, 17], 4))
    print("Per-answer first-half mean:", np.round(q[0].mean(0), 4))

    # Find top 10 worst (t, e, g) bursts in first half
    eh0 = err_hist[:3000]
    flat_idx = np.argsort(eh0.ravel())[-10:][::-1]
    print("Top 10 worst single (t, life, ans) normalized sq-misses in first half:")
    for fi in flat_idx:
        t_, e_, g_ = np.unravel_index(fi, eh0.shape)
        print(f"  t={t_:4d} e={e_:2d} g={g_:2d}: nerr={eh0[t_,e_,g_]:10.1f} | prev_dm={dm_hist[max(0,t_-1),e_]:.2f} nonlin={nonlin_err[max(0,t_-1),e_]:.2f} | s2={s2_hist[t_,e_]:.3e} (fl={int(floor_hit[max(0,t_-1),e_])}) d={d_hist[t_,e_]:.3e} a={a_hist[t_,e_]:.3g}")

    # Trace worst life in detail over turns 0..30 and around peak turn
    e_worst = int(np.argmax(q[0].mean(1)))
    t_peak = int(np.argmax(eh0[:, e_worst].sum(1)))
    print(f"Worst life e={e_worst}, peak turn t_peak={t_peak}, frac of first-half err in t<20: {eh0[:20, e_worst].sum()/eh0[:, e_worst].sum():.3f}, in t<100: {eh0[:100, e_worst].sum()/eh0[:, e_worst].sum():.3f}")
    print(f"Trace e={e_worst} around t=0..15 and peak t={t_peak}:")
    ts = sorted(set(list(range(min(16, T))) + list(range(max(0, t_peak - 3), min(T, t_peak + 4)))))
    for t_ in ts:
        gmax = int(np.argmax(eh0[t_, e_worst]))
        print(f"  t={t_:4d}: sum_nerr={eh0[t_,e_worst].sum():10.1f} (max g={gmax:2d}:{eh0[t_,e_worst,gmax]:9.1f}, pay17:{eh0[t_,e_worst,17]:9.1f}) | dm={dm_hist[t_,e_worst]:7.2f} nonlin={nonlin_err[t_,e_worst]:7.2f} | s2={s2_hist[t_,e_worst]:.2e} fl={int(floor_hit[t_,e_worst])} d={d_hist[t_,e_worst]:.2e} a={a_hist[t_,e_worst]:.3g}")
