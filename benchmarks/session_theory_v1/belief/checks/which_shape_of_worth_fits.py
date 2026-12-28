"""What shape in the act do lived HalfCheetah rows ask for? One-turn pay from (state, act), sure physics, so any held-out error is misfit or too few rows.
Forms: quad = f(x) + a'B g(x) - one bend (as one_belief_v3); bends = + state-dependent full bends a a' x g; joint = random tanh features of (x, a) together;
net = a small trained network on (x, a). Errors: rms over pay spread, on every tenth block of 100 turns (inside the life) and on the last 10,000 turns.
Usage: which_shape_of_worth_fits.py LIFE.pt [LIFE.pt ...]   (through mlq)"""
import sys, torch
dev = 'cuda'; torch.manual_seed(1); D = torch.float64
for path in sys.argv[1:]:
    t = torch.load(path, map_location=dev, weights_only=False); S, A, R = (t[k].to(D) for k in ('S', 'A', 'R')); n = len(R); i = torch.arange(n, device=dev)
    late = i >= n - 10000; held = (i // 100 % 10 == 9) & ~late; tr = ~late & ~held; val = tr & (i // 100 % 10 == 8); fitr = tr & ~val
    z = (S - S[tr].mean(0)) / S[tr].std(0); y0, sd = R[tr].mean(), R[tr].std(); y = (R - y0) / sd; one = torch.ones(n, 1, device=dev, dtype=D); O, K = z.shape[1], A.shape[1]
    def rf(v, m, s=2.): return torch.tanh(v @ (torch.randn(v.shape[1], m, device=dev, dtype=D) * s / v.shape[1] ** .5) + torch.randn(m, device=dev, dtype=D))
    f, g = torch.cat([one, z, rf(z, 2048)], 1), torch.cat([one, z, rf(z, 256)], 1); iu = torch.triu_indices(K, K, device=dev); aa = A[:, iu[0]] * A[:, iu[1]]; ga = torch.cat([one, z, rf(z, 64)], 1)
    lin = (A[:, :, None] * g[:, None]).flatten(1); za = torch.cat([z, A * 2], 1)
    out = {}
    for name, X in (('quad', lambda: torch.cat([f, lin, A * A], 1)), ('bends', lambda: torch.cat([f, lin, (aa[:, :, None] * ga[:, None]).flatten(1)], 1)), ('joint', lambda: torch.cat([one, za, rf(za, 5500)], 1))):
        X = X(); G, b = X[fitr].T @ X[fitr], X[fitr].T @ y[fitr]; best = None
        for lam in (1e-3, 1e-1, 1e1, 1e2):
            w = torch.linalg.solve(G + lam * torch.eye(len(b), device=dev, dtype=D), b); e = X @ w - y; v = e[val].square().mean()
            if best is None or v < best[0]: best = (v, e, lam)
        out[f'{name} ({X.shape[1]})'] = best[1]; del X, G
    net = torch.nn.Sequential(*[m for a, b in ((O + K, 256), (256, 256), (256, 256)) for m in (torch.nn.Linear(a, b), torch.nn.SiLU())], torch.nn.Linear(256, 1)).to(dev); x, yy = za.float(), y.float()
    N = 12000; opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4, fused=True); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, N); idx = fitr.nonzero()[:, 0]; fw = torch.compile(net)
    for _ in range(N):
        j = idx[torch.randint(len(idx), (1024,), device=dev)]; l = (fw(x[j])[:, 0] - yy[j]).square().mean(); opt.zero_grad(set_to_none=True); l.backward(); opt.step(); sch.step()
    with torch.no_grad(): out['net'] = (net(x)[:, 0] - yy).double()
    print(path.split('/')[-2], f'pay spread {sd:.3f}, rows fitted {int(fitr.sum())}')
    for k, e in out.items(): print(f'  {k:14s} fitted {e[fitr].square().mean().sqrt():.3f}  held out {e[held].square().mean().sqrt():.3f}  last 10,000 {e[late].square().mean().sqrt():.3f}', flush=True)
