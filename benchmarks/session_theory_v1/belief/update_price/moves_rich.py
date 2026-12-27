# moves_belief.py with a net of 1,024 (1.07 million weights an output), to see whether its leftover vanishes and its uncertainty becomes lack of similar rows.
# exact: kernels of all weights' gradients, no squeeze, on at most 24,000 fit rows (all at n = 30,000; evenly spaced among 80,000 at n = 100,000, the net itself fitted on all).
# squeezed: 16,384 numbers a row as in td7_tangent.py, all fit rows; what the squeeze garbles can only show as noise.
# v per output by log score on the held-out episodes (every third turn), over a grid down to 1e-9 of a spread^2 of one: from 1e-4 both ways until twice worse, or no longer factorisable.
# Rule set beforehand: the form fails late in life if, in both lives, log(foretold, most over least unsure tenth) is under half of log(met, the same tenths).
import sys
source = open("benchmarks/session_theory_v1/belief/update_price/moves_belief.py").read().split("fits, foretold = {}")[0]; exec(source)
way, WIDTH, MOST, SIZE = sys.argv[3], 1024, 24000, 16384
VS = [10.0 ** x for x in range(-9, 1)]

def parts(p, x):  # shared by the outputs: what layers read, and the slopes that lead back
    out, h1, h2 = net(p, x); return out, h1, h2, torch.where(h1 > 0, 1., h1 + 1), torch.where(h2 > 0, 1., h2 + 1)
def back(p, t, k):
    d2 = p[4][:, k] * t[4]; return (d2 @ p[2].T) * t[3], d2
def along(p, x, t, k):  # gradient . net's weights
    d1, d2 = back(p, t, k); return ((x @ p[0] + p[1]) * d1).sum(1) + ((t[1] @ p[2] + p[3]) * d2).sum(1) + t[0][:, k]
cut = lambda t, i: [z[i] for z in t]
def pieces(n, size=3000): return torch.arange(n, device=dev).split(size)

class Exact:
    def __init__(self, p, x, y, k):
        self.p, self.k, self.s, self.x = p, k, [z.square().mean() for z in p], x; self.t = parts(p, x); self.d = back(p, self.t, k)
        self.label = y[:, k] - self.t[0][:, k] + along(p, x, self.t, k); self.K = torch.cat([self.kernel(x[i], cut(self.t, i), cut(self.d, i)) for i in pieces(len(x))])
    def kernel(self, x, t, d):
        s = self.s; return (x @ self.x.T * s[0] + s[1]) * (d[0] @ self.d[0].T) + (t[1] @ self.t[1].T * s[2] + s[3]) * (d[1] @ self.d[1].T) + t[2] @ self.t[2].T * s[4] + s[5]
    def look(self, x, y):
        t = parts(self.p, x); d = back(self.p, t, self.k); s = self.s; sq = lambda z: z.square().sum(1)
        own = (sq(x) * s[0] + s[1]) * sq(d[0]) + (sq(t[1]) * s[2] + s[3]) * sq(d[1]) + sq(t[2]) * s[4] + s[5]
        return torch.cat([self.kernel(x[i], cut(t, i), cut(d, i)) for i in pieces(len(x))]).T, own, y[:, self.k] - t[0][:, self.k] + along(self.p, x, t, self.k)
    def solve(self, v):
        A = self.K.clone(); A.diagonal().add_(v); self.L = None; self.L, bad = torch.linalg.cholesky_ex(A); del A
        if bad: return False
        self.z = torch.linalg.solve_triangular(self.L, self.label[:, None], upper=False); return True
    def tell(self, seen):
        cross, own, label = seen; half = torch.linalg.solve_triangular(self.L, cross, upper=False); return label - (half.T @ self.z)[:, 0], (own - half.square().sum(0)).clamp(min=0)

class Squeezed:
    g = torch.Generator(dev).manual_seed(0); draw = lambda n, g=g: (torch.randint(0, SIZE, (n,), device=dev, generator=g), torch.randint(0, 2, (n,), device=dev, generator=g) * 2. - 1)
    hash = [draw(24), draw(WIDTH), draw(WIDTH + 1), draw(WIDTH), draw(WIDTH + 1)]
    def __init__(self, p, x, y, k):
        self.p, self.k, self.s = p, k, [z.square().mean().sqrt() for z in p]; self.A, self.b, self.bad = 0., 0., []
        for i in pieces(len(x), 2000):
            J, label, own = self.rows(x[i], y[i]); self.A, self.b = self.A + J.T @ J, self.b + J.T @ label
    def rows(self, x, y):
        t = parts(self.p, x); d1, d2 = back(self.p, t, self.k); s, one = self.s, torch.ones_like(x[:, :1])
        put = lambda z, h: torch.zeros(len(x), SIZE, device=dev, dtype=dd).index_add_(1, h[0], z * h[1]); f = torch.fft.rfft
        a, b, c = torch.cat([x * s[0], one * s[1]], 1), torch.cat([t[1] * s[2], one * s[3]], 1), torch.cat([t[2] * s[4], one * s[5]], 1); sq = lambda z: z.square().sum(1)
        J = torch.fft.irfft(f(put(a, self.hash[0])) * f(put(d1, self.hash[1])) + f(put(b, self.hash[2])) * f(put(d2, self.hash[3])), n=SIZE) + put(c, self.hash[4])
        return J, y[:, self.k] - t[0][:, self.k] + along(self.p, x, t, self.k), sq(a) * sq(d1) + sq(b) * sq(d2) + sq(c)
    def look(self, x, y): J, label, own = zip(*[self.rows(x[i], y[i]) for i in pieces(len(x), 2000)]); return torch.cat(J), torch.cat(label)
    def solve(self, v):
        A = self.A / v; A.diagonal().add_(1); self.L, bad = torch.linalg.cholesky_ex(A)
        if bad: return False
        self.w = torch.cholesky_solve(self.b[:, None] / v, self.L)[:, 0]; return True
    def tell(self, seen): return seen[1] - seen[0] @ self.w, torch.linalg.solve_triangular(self.L, seen[0].T, upper=False).square().sum(0)

for n in ns:
    cutat = n - max(1000, n // 5 // 1000 * 1000); mx, sx, my, sy = X[:cutat].mean(0), X[:cutat].std(0), Y[:cutat].mean(0), Y[:cutat].std(0); norm = lambda s: ((X[s] - mx) / sx, (Y[s] - my) / sy)
    fit, hold, seen = norm(slice(0, cutat)), norm(slice(cutat, n)), norm(slice(n, n + 6000)); kinds, _ = contacts(n, n + 6000); p, stop = train(*fit, *hold, WIDTH); hold = [z[::3][:4000] for z in hold]
    pick = torch.linspace(0, cutat - 1, min(MOST, cutat), device=dev).long() if way == "exact" else slice(None); fit = [z[pick] for z in fit]; miss, know, noise, flat, plain = [], [], [], [], []
    plain = (seen[1] - net(p, seen[0])[0]).square()
    for k in range(17):
        b = (Exact if way == "exact" else Squeezed)(p, *fit, k); h, u, found = b.look(*hold), b.look(*seen), {}
        def attempt(j):
            if b.solve(VS[j]):
                m, q = b.tell(h); found[j] = (score(m, q + VS[j]).mean().item(), m.square().mean()); return found[j][0]
            return -1e9
        begin, first = 5, attempt(5)
        for step in (-1, 1):
            top, worse, j = first, 0, begin + step
            while 0 <= j < len(VS) and worse < 2:
                now = attempt(j); worse = 0 if now > top else worse + 1; top = max(top, now); j += step
                if now == -1e9: break
        j = max(found, key=lambda j: found[j][0]); b.solve(VS[j]); m, q = b.tell(u); miss.append(m), know.append(q), noise.append(VS[j]), flat.append(found[j][1]); lowest = min(found)
        print(f"      {way} life {life} n {n} output {k}: v {VS[j]:.0e} (tried down to {VS[lowest]:.0e}), met {m.square().mean():.3g} net's own {plain[:, k].mean():.3g} unsure {q.mean():.3g}", flush=True)
        del b, h, u; torch.cuda.empty_cache()
    miss, know, noise, flat = torch.stack(miss, 1), torch.stack(know, 1), torch.tensor(noise, device=dev, dtype=dd), torch.stack(flat)
    print(f"{way} life {life} n {n}, rows in the belief {len(fit[0])}"); report("rich", miss, know, noise, flat, kinds)
    for g, at in GROUPS.items():
        s, m = (know + noise)[:, at], miss[:, at].square(); order = s.argsort(0); ends = lambda z: (z.gather(0, order)[-600:].sum() / z.gather(0, order)[:600].sum()).log().item(); a, c = ends(s), ends(m)
        print(f"   {g}: noise is {noise[at].sum() / s.mean(0).sum():.2f} of foretold; log spread foretold {a:.2f} met {c:.2f}, share {a / c:.2f} -> {'passes' if a >= c / 2 else 'fails'} the half; foretold changing/free {s[kinds == 2].mean() / s[kinds == 0].mean():.2f} met {m[kinds == 2].mean() / m[kinds == 0].mean():.2f}", flush=True)
