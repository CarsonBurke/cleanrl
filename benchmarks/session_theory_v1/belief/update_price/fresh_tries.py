"""A bar to beat, not a design: what would short fresh tries, each with a memory of its own, and then going on with the best paid one earn? Saved whole lives only.

Each saved life stands for one try and, if kept, for how it goes on. Tries are drawn with replacement within one setting, so the figures lean on few lives from one birth seed.
"""
import glob, os, re
import numpy as np, torch

L, rng = "/var/tmp/oab/lead/", np.random.default_rng(0)
fam = {"v5 g.99": "one_life_neural_v5_lives_v5_g99_nudge*", "windows carry 1 g.99": "one_life_windows_v[35]_windows_v[35]_*", "windows carry 0": "one_life_windows_v5_windows_v5_carry0_n*"}
for name, pat in fam.items():
    ps = [p for p in sorted(glob.glob(L + pat + "_s1_std0.1/life_rows.pt")) if not name.startswith("windows carry 1") or re.search(r"w32_g99_|v5_carry1", p)]
    R = np.array([torch.load(p, weights_only=False, mmap=True)["ep_returns"] for p in ps])
    N, T = R.shape
    one = R.sum(1)
    print(f"{name}: {N} lives, one life through: mean {one.mean():.0f}, worst {one.min():.0f}, best {one.max():.0f}")
    for l in (2, 3, 5, 10):
        for K in (2, 3, 5):
            draw = rng.integers(N, size=(20000, K))
            tried = R[:, :l].sum(1)[draw].sum(1)
            keep = draw[np.arange(20000), R[:, l - 1][draw].argmax(1)]  # best paid in the last episode of its try
            left = T - K * l
            on = np.cumsum(np.pad(R, ((0, 0), (1, 0))), 1)
            total = tried + on[keep, l + left] - on[keep, l]
            print(f"   {K} tries of {l:2d} episodes: mean {total.mean():7.0f}  tenth from below {np.quantile(total, .1):7.0f} | kept one ends over 3,000 an episode: {(R[keep, -10:].mean(1) > 3000).mean():.2f}")
