"""Does "known here, not known there" keep coming back in a life?  (saved rows only; item 49)

L(s, a) = f A^-1 f', A = lam I + the sum of f'f over the rows lived so far: how unsettled a linear forecast on features f is at a
place and act, as a share of what it was at birth (f of length 1, so L starts at 1/lam; printed is lam L, 1 to 0).
Features: 1,000 fixed random kinks of (normalised place, act); the number depends on them, on their scale and on lam, so two
scales and two lam are shown.  Read at the rows about to be lived, and at the same places with an act from the whole box.
Neon's lessons need cheap falls of L that go on through life: a spread at the acts the rule takes, not only a slide with age.
Guesses fixed before running (lead): at lived acts the median is under .05 by episode 10 (70%); acts from the box stay over three
times that at episode 50 (65%); within an episode, age explains little: 90th over 10th percentile at lived acts above 5 (60%).
"""
import numpy as np
import torch

torch.set_num_threads(4)
HOME = "/var/tmp/oab/lead"
lives = torch.load(f"{HOME}/how_unsure/natural.pt", map_location="cpu", weights_only=False)["lives"][::4]
AT, g = (1, 2, 5, 10, 20, 50, 99), torch.Generator().manual_seed(0)
for scale in (1., 3.):
    W, b = torch.randn(1000, 23, generator=g) * scale / 23 ** .5, torch.rand(1000, generator=g) * 2 - 1
    for lam in (1e-1, 1e-3):
        out = np.zeros((len(lives), len(AT), 5))
        for i, n in enumerate(lives):
            t = torch.load(f"{HOME}/{n}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
            S, A = t["S"].float(), t["A"].float()
            S = ((S - S.mean(0)) / S.std(0)).clamp(-10, 10)
            f = lambda s, a: torch.nn.functional.normalize(torch.relu(torch.cat((s, a), -1) @ W.T + b), dim=-1).double()
            H = lam * torch.eye(1000, dtype=torch.float64)
            for e in range(max(AT) + 1):
                s, a = S[e * 1000:(e + 1) * 1000], A[e * 1000:(e + 1) * 1000]
                F = f(s, a)
                if e in AT:
                    c = torch.linalg.cholesky(H)
                    L = lambda x: lam * torch.linalg.solve_triangular(c, x.T, upper=False).square().sum(0)
                    l, far = L(F), L(f(s, torch.rand(1000, 6, generator=g) * 2 - 1))
                    out[i, AT.index(e)] = [l.median(), l.quantile(.1), l.quantile(.9), far.median(), (far > l).double().mean()]
                H += F.T @ F
        m = np.median(out, 0)
        print(f"kink scale {scale}, lam {lam}: episodes lived before | lived acts median (10th, 90th) | box acts median | box over lived in")
        for e, r in zip(AT, m): print(f"  {e:3d} | {r[0]:.4f} ({r[1]:.4f}, {r[2]:.4f}) | {r[3]:.4f} | {r[4]:.2f}")
