"""How far from the best plan was the rule 'spend what not knowing costs now', on places as visited? Read after the fact (Astra):
best >= 2tU - t^2 B for t^2 G <= 1, C the last covariance, U = tr CM, B = tr CMC Lam0, G = max_j |L_j C M_{>j} C L_j'|.
python certificate_on_visited_places.py [life_rows.pt feat(lin|tanh) prior order(lived|shuffled)]
Rule:  |z|^2 = tr(L Lam^-1 L'), z along the least known act direction of the place (K = I), on supplied contexts phi_i (rows), read noise 1."""
import sys
import numpy as np
def cert(Phi, d=6, lam0=1., balanced=True):
    n, q = Phi.shape; p = d * q; C = np.eye(p) / lam0; spend = 0.; Us = np.zeros((n, d, d)); 
    for i in range(n):
        f = Phi[i]; T = C.reshape(d, q, d, q); Cf = np.einsum('aqbr,r->aqb', T, f)      # C L'
        R = np.einsum('aqb,q->ab', Cf, f); w, V = np.linalg.eigh(R); r = w.sum(); spend += r; z = r ** .5 * V[:, -1]
        g = (Cf @ z).reshape(p); C -= np.outer(g, g) / (1 + z @ R @ z)
        if i % 500 == 499: C = (C + C.T) / 2
    F = Phi.T @ Phi; T = C.reshape(d, q, d, q)
    U = np.einsum('aqar,qr->', T, F); CM = C @ np.kron(np.eye(d), F); B = lam0 * np.trace(CM @ C)
    G = 0.; Fl = np.zeros((q, q))
    for j in range(n - 1, -1, -1):
        X = np.einsum('aqbr,r->aqb', T, Phi[j])
        G = max(G, np.linalg.eigvalsh(np.einsum('aqb,qr,arc->bc', X, Fl + 0., X))[-1])
        Fl += np.outer(Phi[j], Phi[j])
    t = min(U / B, G ** -.5); return 2 * spend, 2 * spend / (2 * t * U - t * t * B), U, B, G, spend
def tape(path, feat, lam0, order):
    import torch
    S = torch.load(path, map_location='cpu', weights_only=False)['S'].double().numpy(); n = len(S); r = np.random.default_rng(0)
    Z = np.clip((S - S[:1000].mean(0)) / (S[:1000].std(0) + 1e-6), -10, 10)          # scaled by the first episode only
    if feat == 'lin': P = np.c_[np.ones(n), Z / 17 ** .5]
    else: W = r.normal(size=(17, 48)) / 17 ** .5 * 1.5; P = np.c_[np.ones(n), np.tanh(Z @ W + r.uniform(-1, 1, 48)) / 48 ** .5]
    if order == 'shuffled': P = P[r.permutation(n)]
    t, q, U, B, G, s = cert(P, 6, float(lam0)); print(f'{feat} prior {lam0} {order} n {n}: cost / best <= {q:.2f} (spend/U {s / U:.2f}, G {G:.2f}, B/U {B / U:.3f})')
if __name__ == '__main__' and len(sys.argv) > 1: tape(*sys.argv[1:])
elif __name__ == '__main__':
    r = np.random.default_rng(0)
    for name, P in (('one place', np.ones((3000, 1))), ('random places q=5', r.normal(size=(3000, 5)) / 5 ** .5), ('chance that passes', np.r_[np.ones((15, 1)), np.full((3375, 1), 15 ** -.5)])):
        for d in (1, 3): t, q, U, B, G, _ = cert(P, d); print(f'{name}, d {d}: cost {t:.1f}, cost / best <= {q:.2f} (U {U:.1f} B {B:.2f} G {G:.2f})'); assert name != 'one place' or abs(q - 2 ** .5) < .02
