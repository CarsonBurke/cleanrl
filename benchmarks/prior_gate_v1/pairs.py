"""Choose cuts, label policies by truth and match bad to better ones. Uses truths and distances only."""
import pickle, time
import numpy as np, torch
from common import *
t0 = time.time(); D = pickle.load(open(HERE / "truth.pkl", "rb")); specs, disc, total, traj = D["specs"], D["disc"], D["total"], D["traj"]
J, U = disc.mean(1), total.mean(1); se = disc.std(1, ddof=1) / disc.shape[1] ** .5; actors, meta = bank(); rng = np.random.default_rng(0)
kind = np.array([s["kind"] for s in specs]); run_of = np.array([s["run"] for s in specs]); step = np.array([s["step"] for s in specs]); ck = kind == "checkpoint"
pool_policies = Policies(actors, specs); groups = []
for run in RUNS:
    own = np.flatnonzero(ck & (run_of == run)); st = step[own]; Js = J[own]
    rise = [(np.interp(s + 1e6, st, Js) - j if 5e5 <= s <= st[-1] - 1e6 else -np.inf) for s, j in zip(st, Js)]
    cuts = [own[np.abs(st - 1e6).argmin()], own[np.abs(st - 2.5e6).argmin()]]; jump = own[int(np.argmax(rise))]
    if all(abs(step[jump] - step[c]) >= 3e5 for c in cuts): cuts.append(jump)
    print(f"\n{run}: U@1M {np.interp(1e6, st, U[own]):.0f} 4M {np.interp(4e6, st, U[own]):.0f} final {U[own[-1]]:.0f}; biggest 1M rise J {max(rise):.0f} at {step[jump]/1e6:.2f}M")
    obs = np.load(f"{run_dir(run)}/obs.npy", mmap_mode="r"); act = np.load(f"{run_dir(run)}/act.npy", mmap_mode="r")
    for c in sorted(cuts, key=lambda i: step[i]):
        rows = specs[c]["row"]; T = rng.integers(1, rows, 100_000); N = rng.integers(0, 16, 100_000)
        ref = torch.as_tensor(np.concatenate((obs[T, N], act[T, N]), 1), device="cuda"); mu, sd = ref.mean(0), ref.std(0); ref = (ref - mu) / sd
        late = torch.as_tensor(obs[rng.integers(int(rows * .9), rows, 2000), rng.integers(0, 16, 2000)], device="cuda")
        dist = np.empty(len(specs)); adiv = np.empty(len(specs)); pdist = np.empty(len(specs))
        with torch.no_grad():
            A = torch.cat([Policies(actors, specs[i:i+64])(late.expand(len(specs[i:i+64]), -1, -1)) for i in range(0, len(specs), 64)]); adiv[:] = (A - A[c]).square().sum(-1).mean(1).sqrt().cpu().numpy()
            knn = lambda z: torch.cdist((z - mu) / sd, ref).topk(5, largest=False).values.mean(1).median().item()
            for i in range(len(specs)):
                dist[i] = knn(torch.as_tensor(traj[i], device="cuda")); pdist[i] = knn(torch.cat((late[:400], A[i, :400]), 1))
        m = np.maximum(.05 * abs(J[c]), 2 * np.hypot(se, se[c])); better = (J > J[c] + m) & (U > U[c]); bad = (J < J[c] - m) & (U < U[c])
        ol = np.flatnonzero(better & ck & (run_of == run) & (step >= step[c] + 2e5)); ol = ol[np.unique(np.linspace(0, len(ol) - 1, 8).round().astype(int))] if len(ol) else ol
        ot = np.flatnonzero(better & ck & (run_of != run)); ot = rng.permutation(ot)[:4]
        B = np.flatnonzero(bad & ~(ck & (run_of == run))); free = set(B.tolist()); count = {}; pairs = []; want = len(ol) + len(ot); cap = max(1, int(np.ceil(want / 3)))
        X = np.log(np.stack((dist, adiv + 1e-3), 1))
        for g in rng.permutation(np.r_[ol, ot]):
            opt = [b for b in free if np.abs(X[b] - X[g]).max() <= .35]
            if not opt: continue
            under = [b for b in opt if count.get(kind[b], 0) < cap] or opt
            b = min(under, key=lambda b: np.square(X[b] - X[g]).sum()); free.discard(b); count[kind[b]] = count.get(kind[b], 0) + 1; pairs.append((int(g), int(b)))
        cal_step = .6 * step[c]; cal = own[(st > cal_step) & (st <= step[c])]; cal = cal[np.unique(np.linspace(0, len(cal) - 1, 8).round().astype(int))]; sub = own[np.abs(st - cal_step).argmin()]
        groups.append(dict(run=run, cut=int(c), step=int(step[c]), jump=bool(c == jump), row=rows, pairs=pairs, cal=[int(i) for i in cal if i != sub], cal_row=specs[sub]["row"], cal_inc=int(sub), dist=dist, pdist=pdist, adiv=adiv))
        g, b = (np.array([p[k] for p in pairs], int) for k in (0, 1))
        print(f"  cut {step[c]/1e6:.2f}M{'*' if c==jump else ' '} J {J[c]:.0f} U {U[c]:.0f} | better {len(ol)}+{len(ot)} matched {len(pairs)} | J {J[g].mean():.0f} vs {J[b].mean():.0f} | dist {np.median(dist[g]):.2f}/{np.median(dist[b]):.2f} (inc {dist[c]:.2f}) | adiv {np.median(adiv[g]):.2f}/{np.median(adiv[b]):.2f} | bad {count} | {time.time()-t0:.0f}s", flush=True)
pickle.dump(groups, open(HERE / "groups.pkl", "wb")); print("groups", len(groups), "pairs", sum(len(g["pairs"]) for g in groups))
