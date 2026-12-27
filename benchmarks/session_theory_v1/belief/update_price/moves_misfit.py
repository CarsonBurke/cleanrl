# Companion of moves_belief.py: are its large misses lack of rows or misfit? The same nets' squared miss on 6 episodes they were FITTED on (spread over the fit rows) and on the 6 unseen after n,
# by contact. Lack of rows shows as unseen far above fitted; misfit as both high, and high where contact changes.
# Also how far unseen misses are spread: share of all squared miss held by the most missed tenth, by contact.
import sys
source = open("benchmarks/session_theory_v1/belief/update_price/moves_belief.py").read().split("fits, foretold = {}")[0]; exec(source)
for n in ns:
    cutat = n - max(1000, n // 5 // 1000 * 1000); mx, sx, my, sy = X[:cutat].mean(0), X[:cutat].std(0), Y[:cutat].mean(0), Y[:cutat].std(0); norm = lambda s: ((X[s] - mx) / sx, (Y[s] - my) / sy); unit = (sy / Y.std(0)).square()
    starts = np.linspace(0, cutat // 1000 - 1, 6).astype(int) * 1000; look = {"fitted": torch.cat([torch.arange(a, a + 1000, device=dev) for a in starts]), "unseen": torch.arange(n, n + 6000, device=dev)}
    kinds = {"fitted": torch.cat([contacts(int(a), int(a) + 1000)[0] for a in starts]), "unseen": contacts(n, n + 6000)[0]}
    for width in (64, 256, 1024):
        p, _ = train(*norm(slice(0, cutat)), *norm(slice(cutat, n)), width); line = []
        for k, i in look.items():
            x, y = norm(i); m = (y - net(p, x)[0]).square() * unit; c = kinds[k]
            for g, at in GROUPS.items():
                e = m[:, at].mean(1); line.append(f"{k} {g} {e.mean():.3g} (free {e[c == 0].mean():.3g} steady {e[c == 1].mean():.3g} changing {e[c == 2].mean():.3g}; most missed tenth holds {e.sort().values[-600:].sum() / e.sum():.2f}, median {e.median():.2g})")
        print(f"life {life} n {n} net of {width}: " + " | ".join(line), flush=True)
