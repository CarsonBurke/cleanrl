"""Tables of WRITES.md. usage (repo root): python benchmarks/whole_life_v1/writes_read.py tune|verdict RUN.pt ... (tune: mean over lives, a line per setting)"""

import sys

import numpy as np
import torch

COLS = ["body 1", "pay 1", "body 10", "pay 10", "body 100", "pay 100", "rest", "worth 10"]


def gm(x, axis=0):
    return np.exp(np.nanmean(np.log(np.asarray(x, dtype=float)), axis))


def load(files):
    """{learner: {(life, setting): run part}}"""
    out = {}
    for f in files:
        x = torch.load(f, map_location="cpu", weights_only=False)
        for k in x["shares"]:
            for a, (life, i) in enumerate(x["names"]):
                far = {t: v[a].numpy() for t, v in x["far"][k].items()}  # (set, look, 18)
                out.setdefault(k, {})[life, (f.split("/")[-1][:-3], i, str(x["settings"][i]))] = dict(shares=x["shares"][k][a].numpy(), far=far)
    return out


def far_curve(far, look, part, where=1):
    at = [t for t in far if t <= (60_000, 200_000)[where]]
    pick = slice(0, 17) if part == "body" else slice(17, 18)
    return np.array(at), np.array([far[t][where][look, pick].mean() for t in at])


def needed(at, e, level):
    """First step at which the error is at or below the level for good, between points by log error; inf if not reached."""
    ok = e <= level
    if not ok[-1]:
        return np.inf
    k = len(e) - 1
    while k > 0 and ok[k - 1]:
        k -= 1
    if k == 0:
        return at[0]
    a, b = np.log(e[k - 1]), np.log(e[k])
    return at[k - 1] + (at[k] - at[k - 1]) * (a - np.log(level)) / (a - b)


def tune(files):
    d = load(files)
    for k in d:
        print(f"\n{k}: next steps, geometric mean over tuning lives and windows of 10k from 10k to 200k; far set at 50k, 100k, 200k (body 1, 10, 100)")
        for s in sorted({key[1] for key in d[k]}):
            runs = [v for key, v in d[k].items() if key[1] == s]
            m = gm([gm(r["shares"][19:399].reshape(19, 20, 8).mean(1)) for r in runs])
            line = " ".join(f"{x:.4f}" for x in m)
            if runs[0]["far"]:
                line += " | " + " ".join(f"{gm([far_curve(r['far'], h, 'body')[1][far_curve(r['far'], h, 'body')[0] == t] for r in runs])[0]:.4f}" for h in range(3) for t in (50000, 100000, 200000))
            print(f"  {line}  {s[0]} {s[2]}")
    print("columns:", ", ".join(COLS))


def by_life(files):
    """{learner: {life: run}}, for files that hold one setting each"""
    return {k: {key[0]: v for key, v in runs.items()} for k, runs in load(files).items()}


def baseline(lives):
    """Rest of the episode foretold as steps left times the mean pay of the last 5 episodes. (life, blocks)"""
    sys.path[:0] = [".", "benchmarks/whole_life_v1"]
    from loops import life

    out = []
    for n in lives:
        pay = life("tape" if n == "tape" else f"whole_life_rec_v1_{n}")["pay"][:200_000].reshape(200, 1000)
        rest, mean = pay[:, ::-1].cumsum(1)[:, ::-1], pay.mean(1)
        e = np.stack([rest[k] - np.arange(1000, 0, -1) * (mean[max(k - 5, 0) : k].mean() if k else 0.0) for k in range(200)])
        out.append((e[:, ::10] ** 2).reshape(400, 50).mean(1)[1:] / rest.var())
    return np.stack(out)


def verdict(files):
    d = by_life(files)
    lives = list(d["plain"])
    names = [k for k in ("plain", "added", "whole", "held", "cut", "kda") if k in d]
    curve = {k: np.stack([d[k][n]["shares"][19:399].reshape(19, 20, 8).mean(1) for n in lives]) for k in names}  # (life, window, column)
    early = {k: np.stack([d[k][n]["shares"][:19] for n in lives]) for k in names}
    base = baseline(lives)
    for c, name in enumerate(COLS):
        print(f"\n{name}: unexplained share of the next steps, geometric mean of {len(lives)} lives, windows of 10k steps")
        at = [0, 1, 2, 3, 5, 7, 9, 12, 15, 18]
        print("  steps (k)  " + f"{'1-10':>8}" + "".join(f"{10 * (w + 1):>8}" for w in at) + "     all | lives below plain, ratio to plain (least, greatest)")
        for k in names:
            g = gm(curve[k][:, :, c])
            whole = gm(curve[k][:, :, c], 1)
            ratio = whole / gm(curve["plain"][:, :, c], 1)
            print(f"  {k:10s} {gm(early[k][:, :, c].mean(1)):8.4f}" + "".join(f"{g[w]:8.4f}" for w in at) + f"{gm(whole):8.4f} | {(ratio < 1).sum()}  {gm(ratio):.2f} ({ratio.min():.2f}, {ratio.max():.2f})")
        if name == "rest":
            b = base[:, 19:399].reshape(len(lives), 19, 20).mean(2)
            print(f"  {'left x pay':10s} {gm(base[:, :19].mean(1)):8.4f}" + "".join(f"{gm(b[:, w]):8.4f}" for w in at) + f"{gm(gm(b, 1)):8.4f}")
    names = [k for k in names if d[k][lives[0]]["far"]]
    for where, title in ((1, "steps 200k to 220k"), (0, "steps 60k to 70k")):
        print(f"\nfar set, {title}, state held: unexplained share, geometric mean of lives")
        for h, look in enumerate((1, 10, 100)):
            for k in names:
                at, _ = far_curve(d[k][lives[0]]["far"], h, "body", where)
                e = gm([far_curve(d[k][n]["far"], h, "body", where)[1] for n in lives])
                show = [i for i, t in enumerate(at) if t in (5000, 10000, 25000, 30000, 40000, 50000, 60000, 80000, 100000, 140000, 200000)]
                print(f"  body {look:3d} {k:8s}" + " ".join(f"{at[i] // 1000}k {e[i]:.3f}" for i in show))
        for level in (50_000, 100_000, 200_000) if where else (30_000, 60_000):
            print(f"  steps needed for the error of plain at {level // 1000}k, over the steps plain needed (median of lives; each life)")
            for part in ("body", "pay"):
                for h, look in enumerate((1, 10, 100)):
                    for k in names:
                        r = []
                        for n in lives:
                            at, e = far_curve(d["plain"][n]["far"], h, part, where)
                            goal = e[list(at).index(level)]
                            own = needed(at, e, goal) if np.isfinite(needed(at, e, goal)) else level
                            r.append(needed(*far_curve(d[k][n]["far"], h, part, where), goal) / min(own, level))
                        if k != "plain":
                            print(f"    {part} {look:3d} {k:8s} {np.median(r):.2f}   " + " ".join(f"{x:.2f}" for x in r))


def split(files):
    """What writes mended, could have mended, and can't, on the 10k steps after each mark. Body, one step."""
    for f in files:
        x = torch.load(f, map_location="cpu", weights_only=False)
        for k, v in x["split"].items():
            t = sorted(v)
            s = torch.stack([v[u] for u in t], 1).numpy()[..., 0]  # (life, mark, held | writing | best map)
            print(f"{f.split('/')[-1]:24s} {k:7s} from (k)  " + " ".join(f"{u // 1000:>6}" for u in t[::3]) + "    all")
            for c, name in enumerate(("held", "writing", "best map")):
                print(f"{'':32s} {name:9s} " + " ".join(f"{a:6.4f}" for a in gm(s[:, ::3, c])) + f"  {gm(gm(s[:, :, c])):6.4f}")


if __name__ == "__main__":
    globals()[sys.argv[1]](sys.argv[2:])
