"""What jobs 47638 and 47646 leave open, on the same tape and features.
1. few_directions as it is stated: L and tau are the LARGEST size inside and outside p directions over the acts, not means. The best p is taken in hindsight.
2. A learner that writes every act, episode by episode (trips_all): episodes that meet an act wider than u to it, and its error at the acts that aren't.
3. Are the best-paid 100 episodes narrow because they are good, or because they are late? Against the worst-paid 100 of the same stretch, and 100 evenly spaced there.
4. The most an act pays against what the best episode pays an act."""
import sys, numpy as np, torch
src = open('benchmarks/session_theory_v1/belief/bamdp/review/trips/trips.py').read().split("print('d  L/lam")[0]; exec(src)
first = int(good.min()); late_ = torch.arange(first, len(ep)); worst = late_[torch.argsort(ep[late_])[:100]].sort().values; spaced = late_[torch.linspace(0, len(late_) - 1, 100).long()]; even = torch.arange(5, len(ep), 10)
sets = dict(best=good, late_spaced=spaced, late_worst=worst, evenly_spaced=even)
print('4. pay per act: max %.1f, 99.9%% %.1f, 99%% %.1f, best episode %.1f, mean of the best 100 %.1f; share of acts paid below 0: %.3f' % (pay.max(), pay.quantile(.999) if len(pay) < 1.6e7 else 0, np.quantile(pay.numpy(), .99), ep.max() / 1000, ep[good].mean() / 1000, (pay < 0).double().mean()))
print('   sets, mean pay of an episode', {k: round(ep[v].mean().item()) for k, v in sets.items()}, 'first best', first)
def bound_n(p, a, tau, u):      # n log(1+u) <= p log(1 + n a / p) + n tau, a and tau in units of lam
    g = np.log1p(u) - tau
    if g <= 0: return np.inf
    n = 1e9
    for _ in range(300): n = p * np.log1p(n * a / p) / g
    return n
print('1. table of THEORY.md, tau = 0, L / lam = 1e4: ', {(p, u): round(bound_n(p, 1e4, 0, u)) for p in (20, 100) for u in (1, 10)}, ' with tau / L = 1e-4:', {(p, u): bound_n(p, 1e4, 1., u) for p in (20, 100) for u in (1, 10)}, ' 1e-3:', {(p, u): bound_n(p, 1e4, 10., u) for p in (20, 100) for u in (1, 10)})
def write_all(f, lam, u):
    d = f.shape[1]; P = torch.eye(d) / lam; S = torch.zeros(d, y.shape[1]); hit = late = known = 0; err = torch.zeros(y.shape[1]); A = torch.eye(d) * lam
    for e in range(len(ep)):
        F, Y = f[e * 1000:e * 1000 + 1000], y[e * 1000:e * 1000 + 1000]; w = ((F @ P) * F).sum(1); ok = w <= u
        hit += int(not ok.all()); late += int(not ok.all() and e >= len(ep) // 2); known += int(ok.sum()); err += (F[ok] @ (P @ S) - Y[ok]).square().sum(0)
        A += F.T @ F; S += F.T @ Y; P = torch.cholesky_inverse(torch.linalg.cholesky(A))
    e = (err / known).sqrt(); return hit, late, known / n, e[:-1].square().mean().sqrt().item(), e[-1].item()
for seed in map(int, sys.argv[1:] or '123'):      # one seed a run stays under 11 GB
    for d in ((100, 500) if seed == 1 else (500,)):
        f = G = F = None; torch.manual_seed(seed); f = feats(d); top = f.square().sum(1).max().item()
        G = {k: f[v[:, None] * 1000 + torch.arange(1000)].reshape(-1, d) for k, v in sets.items()}
        for k, F in G.items():
            q = torch.linalg.eigvalsh(F.T @ F / len(F)).flip(0); t = q.sum() - q.cumsum(0)
            print(f'3. seed {seed} d {d} {k:13s} directions 1e-1, 1e-2, 1e-3 {[int((t > c).sum()) + 1 for c in (1e-1, 1e-2, 1e-3)]} trips with a new act (writes) at L/lam 1e4 u 1: ' + '%d (%d)' % walk(f, sets[k], top / 1e4, 1.)[0:3:2], flush=True)
        if seed == 1:
            for k in ('best', 'evenly_spaced'):
                F = G[k]; q, V = torch.linalg.eigh(F.T @ F); Z = (F @ V.flip(1)).square(); c = Z.cumsum(1); inside = c.max(0).values.numpy(); out = (c[:, -1:] - c).max(0).values.numpy()
                for rho in (1e2, 1e4):
                    for u in (1., 10.):
                        b = [bound_n(p, inside[p - 1] / (top / rho), max(out[p - 1], 0) / (top / rho), u) for p in range(1, d + 1)]; p = int(np.argmin(b))
                        print(f'1. d {d} {k:13s} L/lam {rho:.0f} u {u:.0f}: bound {b[p]:.0f} of 100 episodes, at p = {p + 1}; least p that says anything {next((i + 1 for i, v in enumerate(b) if np.isfinite(v)), None)}; walk {walk(f, sets[k], top / rho, u)[0]}', flush=True)
        for rho, u in ((1e4, 1.), (1e4, .1), (1e4, .01), (1e2, .1)) if seed == 1 else ((1e4, 1.),):
            r = write_all(f, top / rho, u); print(f'2. seed {seed} d {d} L/lam {rho:.0f} u {u}: episodes with a new act {r[0]}, in the second half {r[1]}; share of acts known {r[2]:.4f}, error there: change {r[3]:.2f} pay {r[4]:.2f}', flush=True)
