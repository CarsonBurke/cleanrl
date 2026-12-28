# Can real rows alone say whether a belief's act-slope step is right? Lived rows only; the simulator enters part (4), a check, from moves_slope_matern.py's saved slopes.
# M: "raw, held" of moves_matern.py, frozen at 10,000 rows. e = (what happened) - M, per output, known at every later lived row. Tested row i at z = (place, act), never in M's fit;
# u = gain times miss, the step one write makes in M's act slope there (6 acts, units of spreads). Is u . grad_a e(z) = |u|^2 (step right), or half that (a full step teaches nothing)?
# Rows z_j later than i, weights lam with sum lam_j (z_j - z) = d exactly, d = (0, u): sum lam_j (e(z_j) - e(z)) is u . grad_a e(z) to within L/2 cost, cost = sum |lam_j| |z_j - z|^2, L the Lipschitz constant of grad e.
# |.| in the belief's own lengths, one metric an output. The least cost is a linear programme over ALL later rows: columns are added until none prices in, so the dual proves the optimum; no radius, no neighbour count.
# "reach" = cost/|u|, a length in the belief's own lengths (1 = one length scale): the distance at which rows had to be found.
# Pools: later rows of the same episode (act a function of place there); to the end of the 20 tested episodes; to the end of the kept life.
# Compared with the life's own next move, same length: from the next row itself (reach = that move's length), and with that row left out. Left out, the answer e(next) - e(z) is known, so its error gives
# L >= 2 |error| / (cost + |move|^2): "L seen", per output the 90th percentile over tested rows. No simulator in it.
# Useful, set beforehand: L seen / 2 * cost <= |u|^2 / 2 (else the rows can't tell a right step from a useless one). Act directions count as identified if useful pairs hold half of sum |u|^2, in the pool of the whole life.
# Only then is (3) a reading; otherwise it is printed as unusable. Later rows within 1e-5 spreads of an earlier later row, or of z, are left out; tested rows of a body lying still (no fresh row) are counted and left out.
# Index 1 and under: e has no slope in mean square; u is the difference step at .05 there and the L bound is formal. Outputs over 1 are also read apart.
#   moves_act_rows.py LIFE [CORES]
import sys, os, math, time, numpy as np
from scipy.optimize import linprog
# --- the programme
def least(z, d, tol=1e-7):
    """z: rows less the tested one, scaled; d: displacement, scaled. -> cost, weights, rows used, proven gap, largest weight sum on stand-ins (0 when the rows can make d)"""
    size = np.linalg.norm(d); q = np.einsum("ij,ij->i", z, z); b = z / q[:, None]; want = d / size; m = len(d)  # w = lam |z|^2: least sum |w| with sum w b = d
    have = np.unique(np.concatenate([np.argsort(q)[:100], np.argsort(-np.abs(b @ want))[:100], np.linspace(0, len(z) - 1, min(100, len(z))).astype(int)])); big = 1e5
    for turn in range(400):
        A = b[have].T
        for method in ("highs", "highs-ds", "highs-ipm"):
            r = linprog(np.concatenate([np.ones(2 * len(have)), np.full(2 * m, big)]), A_eq=np.concatenate([A, -A, np.eye(m), -np.eye(m)], 1), b_eq=want, method=method)
            if not r.status: break
        else: raise RuntimeError(r.message)
        price = np.abs(b @ r.eqlin.marginals); worst = price.max()
        if worst <= 1 + tol: break
        new = np.setdiff1d(np.argpartition(-price, min(100, len(price) - 1))[:100], have); new = new[price[new] > 1 + tol / 2]
        if not len(new): break
        have = np.concatenate([have, new])
    k = len(have); w = r.x[:k] - r.x[k : 2 * k]; fake = np.abs(r.x[2 * k :]).sum(); on = w != 0
    return r.fun * size if fake < 1e-9 else np.inf, w[on] / q[have[on]] * size, have[on], 1 - 1 / max(1, worst), turn + 1
# --- rows and misses
if __name__ == "__main__":
    life, cores = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 8; FOLDER = "benchmarks/session_theory_v1/belief/update_price/"; KEEP = f"/var/tmp/oab/leak/act_rows_{life}.npz"; begun = time.time()
    def misses():
        """GPU, in a process of its own: every later row's place and act in spreads, its miss under the frozen belief, lengths, and which rows are not repeats"""
        sys.argv = [sys.argv[0], str(life), "10000", "tilt"]; import torch
        space = {}; exec(open(FOLDER + "moves_matern.py").read().split("\nif again_only:")[0], space); g = space; dev, n, x, y, X = g["dev"], g["n"], g["x"], g["y"], g["rows"].to(g["dev"]); saved = torch.load(g["FORECASTS"], weights_only=False); T = saved["tilt"]
        Z, Y = (X[10000:, :23] - g["mx"]) / g["sx"], (X[10000:, 23:40] - X[10000:, :17] - g["my"]) / g["sy"]; E = torch.zeros_like(Y)
        for k in range(17):
            v, l = T["index"][k], T["logs"][:, k].to(dev).exp(); seen = x[:n] / l; R, out, _ = g["solve"](seen, y[:n, k], v, g["rounding"][k], [0, g["half"], g["mid"], n]); a = out.clone()
            for r in reversed(R): s = slice(r.shape[1] - len(r), r.shape[1]); a[s] = torch.linalg.solve_triangular(r[:, s].T, a[s][:, None], upper=True)[:, 0]; a[: s.start] -= r[:, : s.start].T @ a[s]
            del R; E[:, k] = Y[:, k] - torch.cat([g["Matern"].apply(g["gap2"](q / l, seen), v) @ a for q in Z.split(4000)])
        off = (E[:6000].cpu() - saved["beliefs"]["raw, held"]["miss"]).abs().max().item(); fresh = torch.ones(len(Z), dtype=torch.bool, device=dev)
        for a in range(0, len(Z), 1000):
            near = torch.zeros(1000, dtype=torch.bool, device=dev)
            for b in range(0, a + 1000, 10000):
                q = torch.cdist(Z[a : a + 1000], Z[b : min(b + 10000, a + 1000)], compute_mode="donot_use_mm_for_euclid_dist") <= 1e-5
                if a < b + 10000: q[:, a - b :] = q[:, a - b :].tril(-1)
                near |= q.any(1)
            fresh[a : a + 1000] = ~near
        np.savez(KEEP, Z=Z.cpu().numpy(), E=E.cpu().numpy(), l=T["logs"].exp().numpy(), index=np.array(T["index"]), fresh=fresh.cpu().numpy(), off=off)
    import multiprocessing as mp
    p = mp.get_context("fork").Process(target=misses); p.start(); p.join(); assert p.exitcode == 0
    f = np.load(KEEP); Z, E, l, index, fresh = (f[k] for k in ("Z", "E", "l", "index", "fresh"))
    import torch; torch.set_num_threads(1); S = torch.load(f"/var/tmp/oab/leak/slope_matern_{life}_10000.pt", weights_only=False); at = S["at"].numpy() - 10000; assert (S["index"].numpy() == index).all()
    U = (S["fine_c"] / S["q"][..., None] * S["miss"][..., None]).numpy(); G = (S["J_own"] - S["fine_said"]).numpy(); hold = np.arange(len(at)) % 10 == 5  # the step; the slope's true error; 10 rows an episode
    print(f"life {life}: {len(Z)} later rows, {fresh.sum()} not repeats; misses come back within {f['off']:.1e} of the saved, {np.abs(E[at] - S['miss'].numpy()).max():.1e} of misfit's | {time.time() - begun:.0f} s", flush=True)
    rows = [i for i in np.nonzero(hold)[0] if fresh[at[i]]]; print(f"   tested rows {len(rows)} of {hold.sum()}; the rest repeat an earlier row", flush=True); ENDS = ("episode", "20 episodes", "life")
    def one(job):
        i, k = job; a = at[i]; s = l[:, k]; d = np.concatenate([np.zeros(17), U[i, k]]) / s[:]; out = []; long = np.linalg.norm(d); step = (Z[a + 1] - Z[a]) / s; move = np.linalg.norm(step)
        for end in (a // 1000 * 1000 + 1000, 20000, len(Z)):
            j = a + 1 + np.nonzero(fresh[a + 1 : end])[0]; z = (Z[j] - Z[a]) / s; ok = np.linalg.norm(Z[j] - Z[a], axis=1) > 1e-5; j, z = j[ok], z[ok]
            c, lam, on, gap, turns = least(z, d); r = E[j[on], k] - E[a, k]; out.append((c, lam @ r, np.abs(lam).sum(), gap, len(on), np.abs(z[on]).max() if len(on) else 0, np.linalg.norm((lam[:, None] * z[on]).sum(0) - d), (np.abs(lam) * np.linalg.norm(z[on], axis=1)).sum()))
        ok = j != a + 1; c, lam, on, gap, _ = least(z[ok], step); err = lam @ (E[j[ok][on], k] - E[a, k]) - (E[a + 1, k] - E[a, k])
        return i, k, out, (move, long, c, err, gap)
    jobs = [(i, k) for i in rows for k in range(17)]
    with mp.get_context("fork").Pool(cores) as pool: done = pool.map(one, jobs, chunksize=4)
    A = np.array([q[2] for q in done]).reshape(len(rows), 17, 3, 8); C = np.array([q[3] for q in done]).reshape(len(rows), 17, 5); u = U[rows]; truth = (u * G[rows]).sum(2); u2 = (u ** 2).sum(2); ep = at[rows] // 1000; long = C[..., 1]
    np.savez(KEEP.replace(".npz", "_read.npz"), A=A, C=C, u2=u2, truth=truth, ep=ep, rows=np.array(rows), index=index)
    print(f"   programmes solved {len(jobs) * 4} in {(time.time() - begun) / 60:.0f} min; largest proven gap to the optimum {max(A[..., 3].max(), C[..., 4].max()):.1e}; largest slip of the displacement {np.nanmax(np.where(np.isfinite(A[..., 0]), A[..., 6], np.nan)):.1e}", flush=True)
    q = lambda x: " ".join(f"{v:.2g}" for v in np.quantile(x, [.05, .25, .5, .75, .95], method="nearest")); L = np.quantile(2 * np.abs(C[..., 3]) / (C[..., 2] + C[..., 0] ** 2), .9, axis=0)
    print(f"   reach, 5 25 50 75 95 percent of pairs | life's own next move, by the next row: {q(C[..., 0])}; next row left out, rest of the life: {q(C[..., 2] / C[..., 0])}")
    def ratio(x, keep):
        t = np.array([[x[(ep == e)][keep[ep == e]].sum(), u2[ep == e][keep[ep == e]].sum()] for e in range(20)]); m = t[:, 0].sum() / t[:, 1].sum(); r = t[:, 0] - m * t[:, 1]; return m, math.sqrt(20 / 19 * (r ** 2).sum()) / t[:, 1].sum()
    for g, side in (("all outputs", index > 0), ("index over 1", index > 1), ("index 1 or under", index <= 1)):
        w = u2[:, side].sum(); print(f"   {g} ({side.sum()}): L seen {' '.join(f'{v:.2g}' for v in L[side])}; most surprising tenth of pairs holds {np.sort(u2[:, side].ravel())[-u2[:, side].size // 10 :].sum() / w:.2f} of sum |u|^2")
        for p, name in enumerate(ENDS):
            c = A[:, :, p, 0]; useful = (L / 2 * c <= u2 / 2) & side; finite = np.isfinite(c) & side; share = u2[useful].sum() / w; got = A[:, :, p, 1]; reach = np.where(np.isfinite(c), c, 1e99) / long
            print(f"      acts, {name}: reach {q(reach[:, side])}; finite {finite[:, side].mean():.3f} of pairs, {u2[finite].sum() / w:.3f} of sum |u|^2; useful {useful[:, side].mean():.3f} of pairs, {share:.3f} of sum |u|^2; path length sum |lam||z| over |u| {q((A[:, :, p, 7] / long)[:, side])}; rows used {q(A[:, :, p, 4][:, side])}")
            for part, keep in (("finite", finite), ("useful", useful)):
                if not keep.any(): continue
                m, s = ratio(got, keep); t, ts = ratio(truth, keep); cost = c[keep].sum(); total = u2[keep].sum(); mine = (np.broadcast_to(L, c.shape)[keep] / 2 * c[keep]).sum() / total; miss = got[keep] - truth[keep]
                print(f"         {part}: step ratio {m:.2f} +- {s:.2f} ({'a reading' if share >= .5 else 'NOT usable: act directions unidentified'}); error allowed at L seen +-{mine:.2g}; L that would move it to 1/2: {2 * abs(m - .5) * total / cost:.2g}, to 1: {2 * abs(m - 1) * total / cost:.2g}"
                      f" | simulator's {t:.2f} +- {ts:.2f}; rows against simulator: correlation {np.corrcoef(got[keep], truth[keep])[0, 1]:.2f}, rms error over rms truth {math.sqrt((miss ** 2).mean() / (truth[keep] ** 2).mean()):.2g}, L it implies (90%) {np.quantile(2 * np.abs(miss) / c[keep], .9):.2g}", flush=True)
