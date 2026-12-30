"""5-second probe of e=2, T=200 on r=64 vs r=18: isolates EXACT source of pay (g=17) burst!"""
import numpy as np
import torch

T = 200
f = np.load("benchmarks/sepclip_stream_ac_v1/mechanism_diagnostic_records.npz")
X, Ac, Rw = (f[k].astype(float) for k in ("x", "native", "reward"))
end = (f["term"] + f["trunc"]) > 0
E, D, G = 1, 24, 18
e = 2
i = np.flatnonzero(~end[:-1, e])[:6000]
an_full = np.concatenate([X[i + 1, e] - X[i, e], Rw[i, e, None]], 1)
fin17 = an_full[:, 17].std()
inp = np.concatenate([X[i[:T], e], Ac[i[:T], e], np.ones((T, 1))], 1)[None]  # (1, T, D)
an = an_full[:T][None]

dv = torch.device("cuda")
tt = lambda q: torch.as_tensor(q, device=dv, dtype=torch.float64)
inp_t = tt(inp).transpose(0, 1) / D**0.5  # (T, 1, D)
an_t = tt(an).transpose(0, 1)             # (T, 1, G)
H = 64
P = G * D + H * D + G * H
eyeG = torch.eye(G, device=dv, dtype=torch.float64)


def fj(m, x):
    W0 = m[:, :G * D].view(1, G, D)
    y0 = (W0 @ x[..., None])[..., 0]
    Js = [torch.einsum("gk,ei->egki", eyeG, x).reshape(1, G, G * D)]
    W1 = m[:, G * D:G * D + H * D].view(1, H, D)
    W2 = m[:, G * D + H * D:].view(1, G, H)
    h = torch.tanh((W1 @ x[..., None])[..., 0])
    y2 = (W2 @ h[..., None])[..., 0] / H**0.5
    Js += [
        ((W2 * (1 - h * h)[:, None])[..., None] * x[:, None, None] / H**0.5).reshape(1, G, H * D),
        torch.einsum("gk,ei->egki", eyeG, h / H**0.5).reshape(1, G, G * H),
    ]
    return y0 + y2, y0, y2, torch.cat(Js, 2)


for r in (64, 18):
    torch.manual_seed(1)
    m = torch.zeros(1, P, device=dv, dtype=torch.float64)
    m[:, G * D:G * D + H * D] = torch.randn(H * D, device=dv, dtype=torch.float64)
    K = P - r
    B = torch.zeros(1, r, P, device=dv, dtype=torch.float64)
    a = torch.ones(1, device=dv, dtype=torch.float64)
    c = torch.zeros_like(m)
    v = c.clone()
    S = torch.zeros_like(a)
    Jt = S.clone()
    U = S.clone()
    s2 = torch.ones_like(a)
    d = torch.zeros_like(a)
    print(f"\n=== PROBE e=2 r={r} (fin17={fin17:.5f}) ===", flush=True)
    for t in range(T):
        x = inp_t[t]
        y, y0, y2, J = fj(m, x)
        miss = an_t[t] - y
        g_all = (J * miss[..., None]).sum(1)
        g_17 = J[:, 17] * miss[:, 17:18]
        g_oth = g_all - g_17

        N_ = torch.cat([B, J / s2.sqrt()[:, None, None]], 1)
        w, Q = torch.linalg.eigh(N_ @ N_.mT)
        w = w.clamp(min=0)
        R = Q.mT @ N_
        al = a[:, None]

        def apply_Ainv(gv):
            Rg = (R @ gv[..., None])[..., 0] / (al * (al + w))
            return (gv / al - (Rg[:, None] @ R)[:, 0]) / s2[:, None]

        dm = apply_Ainv(g_all)
        dm_from_17 = apply_Ainv(g_17)
        dm_from_oth = apply_Ainv(g_oth)

        # Slice indices for answer 17's private weights: W0[17] and W2[17]
        sl0 = slice(17 * D, 18 * D)
        sl2 = slice(G * D + H * D + 17 * H, G * D + H * D + 18 * H)
        sl1 = slice(G * D, G * D + H * D)

        if t in (0, 1, 2, 5, 10, 50, 100, 166, 167, 168, 169):
            nerr17 = ((miss[0, 17] / fin17) ** 2).item()
            print(
                f"  t={t:3d}: an17={an_t[t,0,17].item():+.4f} y17={y[0,17].item():+.4f} (y0={y0[0,17].item():+.4f} y2={y2[0,17].item():+.4f}) nerr17={nerr17:6.1f} | "
                f"|W0_17|={m[0,sl0].norm().item():.4f} |W2_17|={m[0,sl2].norm().item():.4f} | "
                f"|dm17_self|={(dm_from_17[0,sl0].norm()+dm_from_17[0,sl2].norm()).item():.4f} "
                f"|dm17_crosstalk|={(dm_from_oth[0,sl0].norm()+dm_from_oth[0,sl2].norm()).item():.4f} "
                f"|dm_W1|={dm[0,sl1].norm().item():.3f} | "
                f"|B_on_17|={(B[0,:,sl0].norm()+B[0,:,sl2].norm()).item():.3f}",
                flush=True,
            )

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
        U = U + (so(eyeG.expand(1, G, G)) ** 2).sum((1, 2))
        s2 = torch.minimum(torch.maximum(-Jt / U, 0.01 * S / U), S / (2 * U))
        d = (S - 2 * s2 * U).clamp(min=0) / (P * (t + 1))
        v = v + (Z.mT @ (de - zv)[..., None])[..., 0]
        c = c + (Z.mT @ de[..., None])[..., 0] - dm
        m = m + dm
