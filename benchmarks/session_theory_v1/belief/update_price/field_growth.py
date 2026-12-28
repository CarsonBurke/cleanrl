"""Does solving up by turns left blow up with an open field as critic? Weights of Astra's free-level field, on real rows.

Child of row i = the place lived next, with the act the present head would take there. That act is unknown here, so it
is stood in for by the lived act moved by one act-noise width (.1) or three. Growth a turn left = spectral radius of
the child weights on differences (the free level drops out). Above 1, claims grow without bound in turns left.
Printed as free level / level known at birth. The head is held fixed over turns left, so this is the long-run rate, not a bound on every h."""
import sys
import numpy as np
import torch

DEV = "cuda"
KER = {
    "rough (exp)": lambda r: torch.exp(-r),
    "Matern 3/2": lambda r: (1 + 3 ** .5 * r) * torch.exp(-3 ** .5 * r),
    "Matern 5/2": lambda r: (1 + 5 ** .5 * r + 5 * r * r / 3) * torch.exp(-5 ** .5 * r),
}
def weights(k, X, Z, free=True):
    n = len(X); one = torch.ones(n, 1, dtype=X.dtype, device=DEV)
    G = k(torch.cdist(X, X)); L = torch.linalg.cholesky(G + 1e-10 * torch.eye(n, dtype=X.dtype, device=DEV))
    A = torch.cholesky_solve(k(torch.cdist(X, Z)), L); u = torch.cholesky_solve(one, L)
    if not free: return A.T                                             # level known at birth
    return (A + u * (1 - A.sum(0, keepdim=True)) / u.sum()).T            # rows sum to 1
X = torch.tensor([[0.], [.1]], dtype=torch.float64, device=DEV)          # Astra's three points, tent kernel
tent = lambda r: torch.where(r <= 1, 1 - 1.5 * r**2 + .75 * r**3, torch.clamp(2 - r, min=0) ** 3 / 4)
print("three points: weights at .3:", weights(tent, X, torch.tensor([[.3]], dtype=torch.float64, device=DEV)).cpu().numpy(), "expected", -31/19, 50/19)
for name in sys.argv[1:]:
    row = torch.load(f"/var/tmp/oab/lead/{name}/life_rows.pt", map_location="cpu", weights_only=False)
    S, A = row["S"].double(), row["A"].double()
    for lo, tag in ((0, "birth"), (50_000, "mid life")):
        n = 1500; s = S[lo:lo + n + 1]; s = (s - s.mean(0)) / s.std(0).clamp_min(.05); a = A[lo:lo + n + 1] / A[lo:lo + n + 1].std(0).clamp_min(.05)
        g = torch.Generator().manual_seed(1); e = torch.randn(n + 1, 6, generator=g, dtype=torch.float64) * .1 / A[lo:lo + n + 1].std(0).clamp_min(.05)
        P = torch.cat([s, a], 1).to(DEV)
        for rng in (3., 10., 30.):
            out = []
            for kn, k in KER.items():
                for m in (1., 3.):
                    Z = torch.cat([s[1:], a[1:] + m * e[1:]], 1).to(DEV)
                    W = weights(lambda r: k(r / rng), P[:n], Z); W = W - W.mean(0, keepdim=True)
                    V = weights(lambda r: k(r / rng), P[:n], Z, free=False)
                    out.append(f"{kn} {m:g}w {torch.linalg.eigvals(W).abs().max().item():5.2f}/{torch.linalg.eigvals(V).abs().max().item():5.2f}")
            print(f"{name[9:30]:21s} {tag:8s} range {rng:4.0f} | " + " | ".join(out))
