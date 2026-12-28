"""Slope and bend-times-a-vector of the pay fitted to one tape, from one factorisation (Astra).

Tape rows (state features x, next features y or nought at the end, act a, pay r), R = p_now/p_then of
the act.  A(th) = sum R x (x - y)', A w = sum R x r, fitted pay J^ = c0'w.  With A'j = c0,
d = r + (y - x)'w, L = x'j, l = grad log p, s = l'v, c = (hess log p) v:
  A k = sum R x s d,   A'j_v = sum R L s (y - x),
  grad = sum R L l d,   Hv = sum R {[L (c + l s) + (x'j_v) l] d + L l (y - x)'k}.
Checked against automatic differentiation of J^ itself, with a small tanh net as the rule.
Holds for J^, the fitted pay; how far J^ is from the true pay is another matter.
"""
import torch
from torch.func import grad, hessian, jvp, vmap

torch.set_default_dtype(torch.float64)
torch.manual_seed(1)
N, F, S, AD, W, sig = 400, 8, 4, 2, 5, .3
worst = [0., 0., 0.]
for _ in range(20):
    s, a_mu = torch.randn(N, S), torch.randn(N, AD) * .3
    a, r = a_mu + sig * torch.randn(N, AD), torch.randn(N)
    x = torch.cat((torch.ones(N, 1), torch.randn(N, F - 1)), 1)
    y = .6 * x.roll(-1, 0) + .4 * torch.randn(N, F)
    y[:, 0] = 1
    y[9::10] = 0
    c0 = x[::10].mean(0)
    th = torch.randn(W * S + AD * W) * .3

    def logp(th, s, a):
        m = th[W * S:].view(AD, W) @ torch.tanh(th[:W * S].view(W, S) @ s)
        return -((a - m) ** 2).sum() / (2 * sig ** 2)

    then = -((a - a_mu) ** 2).sum(1) / (2 * sig ** 2)

    def fitted(th):
        R = (vmap(logp, (None, 0, 0))(th, s, a) - then).exp() / (N / 10)
        A = (x * R[:, None]).T @ (x - y)
        return c0 @ torch.linalg.solve(A, (x * R[:, None]).T @ r)

    v = torch.randn_like(th)
    g1, H1 = grad(fitted)(th), hessian(fitted)(th)

    R = (vmap(logp, (None, 0, 0))(th, s, a) - then).exp() / (N / 10)
    A = (x * R[:, None]).T @ (x - y)
    w, j = torch.linalg.solve(A, (x * R[:, None]).T @ r), torch.linalg.solve(A.T, c0)
    dl, L = r + (y - x) @ w, x @ j
    score = vmap(grad(logp), (None, 0, 0))
    l, c = jvp(lambda t: score(t, s, a), (th,), (v,))
    sv = l @ v
    k = torch.linalg.solve(A, x.T @ (R * sv * dl))
    jv = torch.linalg.solve(A.T, (y - x).T @ (R * L * sv))
    g = l.T @ (R * L * dl)
    Hv = (c + l * sv[:, None]).T @ (R * L * dl) + l.T @ (R * (x @ jv) * dl) + l.T @ (R * L * ((y - x) @ k))
    rel = lambda p, q: float((p - q).norm() / q.norm())
    worst = [max(worst[0], rel(g, g1)), max(worst[1], rel(Hv, H1 @ v)), max(worst[2], float((torch.linalg.eigvalsh(H1) > 0).double().mean()))]
print(f"20 tapes: slope off by {worst[0]:.0e}, bend times a vector by {worst[1]:.0e} (relative)")
print(f"share of directions that bend upward, worst tape: {worst[2]:.0%}")
assert max(worst[:2]) < 1e-8

# The same with a critic that reads the act, Q = w'x(s, a), on rows of any past rules, no act ratios.
# A(th) = sum x (x - g y(th))', y = features of (s', rule(s')), J^ = c(th)'w.  With A'j = c, L = x'j:
#   grad = grad of [ mean start Q(s0, rule(s0)) + g sum L Q(s', rule(s')) ],  Q and L held.
# So each old row teaches the actor by L, the fitted visits of the present rule, not equally.
off = 0.
for _ in range(20):
    s, a, s2, r = torch.randn(N, S), torch.randn(N, AD), torch.randn(N, S), torch.randn(N)
    B = torch.randn(S + AD, F - 1)
    feat = lambda s, a: torch.cat((torch.ones(len(s), 1), torch.tanh(torch.cat((s, a), 1) @ B)), 1)
    rule = lambda th, s: torch.tanh(s @ th[:W * S].view(W, S).T) @ th[W * S:].view(AD, W).T
    s0, gam, x = s[:20], .9, feat(s, a)
    th = torch.randn(W * S + AD * W) * .3

    def fitted_q(th):
        A = x.T @ (x - gam * feat(s2, rule(th, s2)))
        return feat(s0, rule(th, s0)).mean(0) @ torch.linalg.solve(A, x.T @ r)

    A = x.T @ (x - gam * feat(s2, rule(th, s2)))
    w = torch.linalg.solve(A, x.T @ r)
    L = x @ torch.linalg.solve(A.T, feat(s0, rule(th, s0)).mean(0))
    by_visits = grad(lambda th: feat(s0, rule(th, s0)).mean(0) @ w + gam * L @ (feat(s2, rule(th, s2)) @ w))(th)
    off = max(off, float((by_visits - grad(fitted_q)(th)).norm() / by_visits.norm()))
print(f"act-reading critic, 20 tapes: slope by fitted visits off by {off:.0e}")
assert off < 1e-9
