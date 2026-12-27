# The price of a row in td7_whole_life_v3.py against (1) the full sum over later turns written out with matrix inverses, and
# (2) the thing itself: Gaussian weights, later rows known with and without the row, best replies in the box taken by grid.
import sys, types, numpy as np, torch
sys.path.insert(0, "cleanrl")
from td7_whole_life_v3 import TD7Agent, best_reply
torch.set_default_dtype(torch.double); torch.manual_seed(0)
D, H, A, P, left, n = 5, 2, 3, 4, 40, 30.0
R = torch.randn(H, 50, D) * torch.tensor([1, 1, .3, .05, 0.]); G = R.mT @ R; got = 50
v, p = torch.tensor([.5, 2.]), torch.tensor([.7, 1.3])
F = G / got / v[:, None, None]; f, U = torch.linalg.eigh(F); f = f.clamp(min=0)
J, m = torch.randn(P, H, D, A), torch.randn(P, H, A); a0, K = torch.rand(P, A) * 2 - 1, torch.tensor(1.5)
psi = torch.randn(H, 6, D)
ag = types.SimpleNamespace(device="cpu", args=types.SimpleNamespace(price_places=200000))
ag.doubt = dict(U=U, f=f, p=p, v=v, n=n, left=float(left), J=torch.einsum("nhda,hde->nhae", J, U), m=m, A=a0, K=K)
full = torch.zeros(6)
for s in range(left):
    for h in range(H):
        C = torch.linalg.inv(p[h] * torch.eye(D) + n * F[h]); Cs = torch.linalg.inv(p[h] * torch.eye(D) + (n + s) * F[h])
        for q in range(P):
            j = J[q, h]; b = ((C - Cs) @ j * j).sum(0).clamp(min=1e-30)
            t2 = (psi[h] @ Cs @ j).pow(2) / (v[h] + ((psi[h] @ Cs) * psi[h]).sum(1))[:, None]
            full += (best_reply(m[q, h], (b + t2).sqrt(), a0[q], K) - best_reply(m[q, h], b.sqrt(), a0[q], K)).sum(1) / H / P
i, s, w = TD7Agent.draw_uses(ag)
est = torch.stack([TD7Agent.telling(ag, psi, (i[c], s[c], w[c]))[:, 0] for c in torch.arange(200000).chunk(100)])
print("sum written out ", full.numpy().round(4)); print("by drawn uses   ", est.mean(0).numpy().round(4)); print("standard error  ", (est.std(0) / 10).numpy().round(4))
# one place, one joint, one row, s = 7 later turns: the best mean itself, with and without the row
h, q, s, N = 0, 0, 7, 1000000
C = torch.linalg.inv(p[h] * torch.eye(D) + n * F[h]); j = J[q, h, :, 0]; x = psi[h, 0]
Cs = torch.linalg.inv(p[h] * torch.eye(D) + (n + s) * F[h]); Cr = torch.linalg.inv(torch.linalg.inv(Cs) + torch.outer(x, x) / v[h])
z = torch.linspace(-1, 1, 2001) - a0[q, 0]
u = torch.linspace(-9, 9, 40001); pdf = torch.exp(-u * u / 2) / (2 * np.pi) ** .5 * (u[1] - u[0])
def H(var): return torch.cat([(c[:, None] * z - K * z**2 / 2).max(1)[0] for c in (m[q, h, 0] + var.sqrt() * u).chunk(40)]) @ pdf
b = j @ (C - Cs) @ j; t2 = (j @ Cs @ x) ** 2 / (v[h] + x @ Cs @ x)
print("spread with the row: %.8f from the two memories, %.8f from the formula" % (j @ (C - Cr) @ j, b + t2))
print("gain by grid %.7f, closed form %.7f" % (H(j @ (C - Cr) @ j) - H(b), best_reply(m[q, h, 0], (b + t2).sqrt(), a0[q, 0], K) - best_reply(m[q, h, 0], b.sqrt(), a0[q, 0], K)))
