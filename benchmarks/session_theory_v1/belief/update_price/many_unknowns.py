# Many unknowns: pay theta.a - |a|^2/2 + noise(v), theta ~ N(0, I) in d dimensions, one reading a turn. Which forecast of later rows should price learning?
# Rule: climb a'Ma/(v + a'Ca) - |a - m|^2, M = int_0^h (C^-1 + s F)^-2 ds. F: mean of all past rows (Astra's bound 10/3), of the last d, of the last row alone, or none.
# The climb is by majorising the ratio (each step solves one linear system and never goes down), from m and from m +- the best eigen direction of M.
# Loss = sum |a - theta|^2, over max of Astra's two floors d(d+1)/2 and (d-1)(2 sqrt(N v) - v), which no agent can beat. So a ratio is an upper estimate of loss over best.
import sys, numpy as np, torch
sys.path.insert(0, ".")
from cleanrl.shared.runtime import configure_runtime
configure_runtime(); f = dict(device="cuda", dtype=torch.float64); LIVES = 128
x, w = np.polynomial.legendre.leggauss(12); x, w = torch.tensor((x + 1) / 2, **f), torch.tensor(w / 2, **f)
mv = lambda A, a: (A @ a[..., None])[..., 0]; dot = lambda a, b: (a * b).sum(-1)
for d, N, v in [tuple(float(y) for y in z.split(",")) for z in sys.argv[1:]]:
    d, N = int(d), int(N); eye = torch.eye(d, **f); out = {}
    for rule in ("all past", "last d", "last row", "none", "one spread along M", "Thompson", "pay"):
        torch.manual_seed(1); theta = torch.randn(LIVES, d, **f); noise = torch.randn(N, LIVES, **f) * v**.5; P = eye.repeat(LIVES, 1, 1); b = torch.zeros(LIVES, d, **f); G = torch.zeros(LIVES, d, d, **f); rows = []; loss = 0
        for t in range(N):
            h = N - 1 - t; C = torch.linalg.inv(P); C = (C + C.mT) / 2; m = mv(C, b)
            if rule == "pay" or h == 0: a = m
            elif rule == "Thompson": a = m + mv(torch.linalg.cholesky(C), torch.randn(LIVES, d, **f))
            else:
                F = G / max(t, 1) if rule in ("all past", "one spread along M") else 0 * G if rule == "none" or not rows else sum(r[:, :, None] * r[:, None] for r in rows[-(d if rule == "last d" else 1):]) / min(len(rows), d if rule == "last d" else 1) / v
                u = torch.expm1(x * np.log1p(h)); W = w * (u + 1) * np.log1p(h)  # nodes even in log(1 + s)
                inv = torch.linalg.inv(P[:, None] + u[:, None, None] * F[:, None]); M = (inv @ inv * W[:, None, None]).sum(1); M = (M + M.mT) / 2
                val, vec = torch.linalg.eigh(M); e = vec[..., -1]; e = e * torch.sign(dot(e, m) + 1e-300)[:, None]
                if rule == "one spread along M": a = m + e * dot(e, mv(C, e)).sqrt()[:, None]
                else:
                    s = max(1.0, (h * v) ** .25); a = torch.stack([m, m + s * e, m - s * e], 1); C3, M3, m3 = C[:, None], M[:, None], m[:, None]
                    for _ in range(40):
                        Ma, wide = mv(M3, a), v + dot(a, mv(C3, a)); a = torch.linalg.solve(eye + (dot(a, Ma) / wide**2)[..., None, None] * C3, m3 + Ma / wide[..., None])
                    score = dot(a, mv(M3, a)) / (v + dot(a, mv(C3, a))) - (a - m3).square().sum(-1); a = a[torch.arange(LIVES), score.argmax(1)]
            loss = loss + (a - theta).square().sum(-1); y = dot(theta, a) + noise[t]; row = a[:, :, None] * a[:, None] / v; P = P + row; G = G + row; b = b + a * y[:, None] / v; rows = (rows + [a])[-d:]
        out[rule] = (loss.mean().item(), loss.std().item() / LIVES**.5)
    floor = max(d * (d + 1) / 2, (d - 1) * (2 * (N * v) ** .5 - v))
    print(f"d {d} life {N} noise {v:g}: loss over the floor {floor:.0f}: " + ", ".join(f"{k} {y / floor:.2f} (+-{z / floor:.2f})" for k, (y, z) in out.items()), flush=True)
