"""Is 4.5% against 11 to 35% (job 47649) a fair comparison? Same tape, split, features and V as worth.py. Added: each error beside the spread of what it reads, the share explained,
the reading of worth with V(s) handed to it as one more feature (what the change of worth has for free), a constant as the reading of the change, and the median error."""
import numpy as np, torch
src = open('/var/tmp/practice_theory/num/worth.py').read().split("for h in (10")[0]; exec(src)
print('all in units of H = %.2f; ex = share of variance explained on episodes 850-999' % H)
for h in (10, 50, 200):
    c = torch.cat([torch.zeros(1), pay.cumsum(0)]); G = torch.full((n,), torch.nan); idx = torch.arange(n); ok = idx % 1000 < 1000 - h
    G[ok] = c[idx[ok] + h] - c[idx[ok]]; k = ok.clone(); k[:500000] = False; k[700000:] = False
    wv = fit(fv(nz(s[k])), G[k] - G[k].mean()); V = lambda x: torch.cat([fv(nz(x[i:i + 50000])) @ wv for i in range(0, len(x), 50000)])
    tr, te = sl(700, 850), sl(850, 1000); Vs, Vz = V(s), V(z); y = pay + Vz; ch = y - Vs
    print(f'h {h}: spread of worth {y[te].std() / H:.3f}, of its change {ch[te].std() / H:.3f}')
    for d in (0, 75, 475):
        f = rff(24, d, 3); x = torch.cat([nz(s), (a - am) / ad], 1); F, Ft = f(x[tr]), f(x[te])
        g = lambda u: torch.cat([u[0], u[1][:, None] / Vs[tr].std()], 1); F2, Ft2 = g((F, Vs[tr])), g((Ft, Vs[te]))
        out = {}
        for nm, A, B, t in (('worth', F, Ft, y), ('worth, V(s) given', F2, Ft2, y), ('change', F, Ft, ch)):
            e = B @ fit(A, t[tr]) - t[te]; out[nm] = f'{rms(e) / H:.4f} (median {e.abs().median().item() / H:.4f}, ex {1 - e.var() / t[te].var():.3f})'
        print(f'   {25 + d:3d} features | ' + ' | '.join(f'{k} {v}' for k, v in out.items()), flush=True)
