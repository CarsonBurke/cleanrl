"""Does a push that pays later in one posture pay later in another?  Saved lives, exact act noise.

Astra's page gets a direction for a stuck life only if an identified change of the trunk's speed has
the same later worth on the back as in the upright opening.  The act noise z is known exactly and is
independent of the place, so the part of the next trunk speed change (dvx, dvz, dw) that is linear in
z is a clean push.  Fit it on other episodes, then regress pay of turns t+1..t+L-1 on it by posture.

Guesses fixed before running (lead, 28 Dec):
 - forward speed in the ground's frame pays later in both postures (80%): that is only momentum;
 - lift and turning: not resolved with one sign in both postures in at least 3 of 4 settings (75%);
 - so nothing beyond "keep moving forward" carries over (70%).
Rule: a push carries over if its pooled coefficient has |t| > 2 and one sign in both postures.
Measurement only; no simulator, no learnt rollouts.

v2: in v1 the push map was fitted life by life and failed upright (held-out R2 -.07 on 2,400 rows), so
the upright coefficients meant nothing.  The body is one and the same in all lives, so the map is now
fitted on the rows of all lives in that posture.  All lives share one noise stream, so folds are by
episode number across lives.  The change was made for the push fit alone; guesses and rule stand.
"""
import glob
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from check_v5_rng_replay import replay_act_noise  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from credit_trace_fade import (  # noqa: E402
    DEV, LEAD, classify_life_end, config_group, short_life_name, verify_noise_on_checkpoints)

SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
NAMES = ("dvx", "dvz", "dw")


def ridge(X, Y, lam):
    G = X.T @ X
    return torch.linalg.solve(G + lam * G.diagonal().mean() * torch.eye(len(G), device=X.device, dtype=X.dtype), X.T @ Y)


def crossfit(X, Y, ep, lam):
    out = torch.zeros_like(Y)
    for f in range(5):
        te = ep % 5 == f
        out[te] = X[te] @ ridge(X[~te], Y[~te], lam)
    return out


def rows(S, Z, R, mask, L, frame):
    """S (100,1000,17), rows t in mask with t+L inside the episode: noise features, push, later pay."""
    E, T = mask.shape
    ok = mask.clone()
    ok[:, T - L - 1:] = False
    e, t = ok.nonzero(as_tuple=True)
    s, d = S[e, t], S[e, t + 1, 8:11] - S[e, t, 8:11]
    if frame == "trunk":
        c, sn = s[:, 1].cos(), s[:, 1].sin()
        d = torch.stack((c * d[:, 0] - sn * d[:, 1], sn * d[:, 0] + c * d[:, 1], d[:, 2]), 1)
    cum = torch.cat((torch.zeros(E, 1, device=R.device, dtype=R.dtype), R.cumsum(1)), 1)
    G = (cum[e, t + L] - cum[e, t + 1])[:, None]
    f = torch.cat((s[:, :1], s[:, 1:2].sin(), s[:, 1:2].cos(), s[:, 2:]), 1)
    f = (f - MU) / SD
    g = torch.Generator(device=S.device).manual_seed(0)
    W = torch.randn(18, 300, generator=g, device=S.device, dtype=S.dtype) * .25
    phi = torch.cat((torch.ones_like(f[:, :1]), f, (f @ W).cos(), (f @ W).sin()), 1)
    z = Z[e, t]
    d, G = d - crossfit(phi, d, e, 1e-3), G - crossfit(phi, G, e, 1e-3)
    inter = (z[:, :, None] * torch.cat((torch.ones_like(f[:, :1]), f), 1)[:, None]).flatten(1)
    return e, inter, d, G


def fit_maps(parts):
    """One act-to-push map per held-out fold, on the rows of every life in the posture."""
    XX, XY = [], []
    for f in range(5):
        XX.append(sum(X[e % 5 == f].T @ X[e % 5 == f] for e, X, d, G in parts))
        XY.append(sum(X[e % 5 == f].T @ d[e % 5 == f] for e, X, d, G in parts))
    eye = torch.eye(len(XX[0]), device=DEV, dtype=torch.float64)
    A, B = sum(XX), sum(XY)
    return [torch.linalg.solve(A - XX[f] + 1e-2 * A.diagonal().mean() * eye, B - XY[f]) for f in range(5)]


def study(part, maps):
    e, X, d, G = part
    E, push = 100, torch.zeros_like(d)
    for f in range(5):
        push[e % 5 == f] = X[e % 5 == f] @ maps[f]
    r2 = 1 - (d - push).square().sum(0) / d.square().sum(0)
    sd = push.std(0)
    U = push / sd                                   # coefficient: later pay per typical push
    H = torch.linalg.inv(U.T @ U)
    b = H @ (U.T @ G[:, 0])
    sc = U * (G - U @ b[:, None])
    by = torch.zeros(E, 3, device=DEV, dtype=d.dtype).index_add_(0, e, sc)
    se = (H @ (by.T @ by) @ H).diagonal().sqrt()
    return (b / sd).cpu().numpy(), (se / sd).cpu().numpy(), r2.cpu().numpy(), len(e)


def main():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    zs = replay_act_noise(1, 8, 4, 256, 100000, 6, DEV, D=4, d_idx=0)
    Z = zs.reshape(100, 1000, 6).double()
    stuck, level = [], {}
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd = os.path.dirname(p)
        bn = os.path.basename(rd)
        if any(k in bn for k in SKIP):
            continue
        D = torch.load(p, map_location="cpu", weights_only=False)
        if len(D["S"]) < 80000:
            continue
        cls = classify_life_end(D["S"].numpy(), np.asarray(D["ep_returns"], dtype=np.float64))
        nm = short_life_name(bn)
        cfg = config_group(nm)
        if cls != "on_back" and (cls != "level" or cfg in level):
            continue
        err, nu, nco, nc = verify_noise_on_checkpoints(rd, D, zs)
        assert err < 1e-4 and nco == nc and nu > 0, nm
        life = (nm, cfg, D["S"][:100000].reshape(100, 1000, 17).to(DEV).double(),
                D["R"][:100000].reshape(100, 1000).to(DEV).double())
        if cls == "on_back":
            stuck.append(life)
        else:
            level[cfg] = life
    print(f"stuck {len(stuck)} lives, {len({x[1] for x in stuck})} settings; level {len(level)} settings", flush=True)

    global MU, SD
    a = torch.cat([x[2].reshape(-1, 17) for x in stuck + list(level.values())])
    a = torch.cat((a[:, :1], a[:, 1:2].sin(), a[:, 1:2].cos(), a[:, 2:]), 1)
    MU, SD = a.mean(0), a.std(0)

    late = torch.arange(100, device=DEV)[:, None] >= 20
    up = lambda S: S[:, :, 1].cos() >= .5
    groups = {
        "stuck, on the back": (stuck, lambda S: S[:, :, 1].cos() < 0),
        "stuck, upright": (stuck, lambda S: up(S) & (S[:, :, 8] < 1)),
        "level, clumsy upright": (list(level.values()), lambda S: up(S) & (S[:, :, 8] < 1)),
        "level, running": (list(level.values()), lambda S: up(S) & (S[:, :, 8] >= 1.5) & late),
    }
    # Which rows teach the push map for a group: every life's rows in that posture.
    every = stuck + list(level.values())
    clumsy = lambda S: up(S) & (S[:, :, 8] < 1)
    teach = {k: ((every, clumsy) if "upright" in k else groups[k]) for k in groups}
    for frame in ("ground", "trunk"):
        for L in (8, 16):
            print(f"\n== {frame} frame, pay of turns 1..{L - 1} after the push; coefficient (t over settings' own errors) [settings +]")
            for gname, (lives, mk) in groups.items():
                by = defaultdict(list)
                tl, tm = teach[gname]
                maps = fit_maps([rows(S, Z, R, tm(S), 1, frame) for _, _, S, R in tl])
                for nm, cfg, S, R in lives:
                    m = mk(S)
                    if int(m.sum()) < 800:
                        continue
                    by[cfg].append(study(rows(S, Z, R, m, L, frame), maps))
                if not by:
                    print(f"  {gname}: too few rows")
                    continue
                B = np.array([np.mean([x[0] for x in v], 0) for v in by.values()])
                V = np.array([np.sum([x[1] ** 2 for x in v], 0) / len(v) ** 2 for v in by.values()])
                b = (B / V).sum(0) / (1 / V).sum(0)
                se = (1 / V).sum(0) ** -.5
                r2 = np.mean([np.mean([x[2] for x in v], 0) for v in by.values()], 0)
                n = int(np.mean([x[3] for v in by.values() for x in v]))
                txt = "  ".join(f"{k} {b[i]:+7.3f} (t {b[i] / se[i]:+5.1f}) [{int((B[:, i] > 0).sum())}/{len(B)}] R2 {r2[i]:.2f}" for i, k in enumerate(NAMES))
                print(f"  {gname:22s} n {n:6d}  {txt}", flush=True)


if __name__ == "__main__":
    main()
