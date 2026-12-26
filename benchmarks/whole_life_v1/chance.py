"""What tells a beginner where to look, and does practising one want teach others? See CHANCE.md, written before this ran. usage (repo root): python benchmarks/whole_life_v1/chance.py guide|spill|levels"""

import glob
import itertools
import json
import sys
from collections import Counter

import numpy as np
from scipy.stats import rankdata

EVEN = {"v1": "value_v1", "v1_pitchenc": "value_v1_pitchenc", **{n: f"stack_v1_{n}" for n in ("uniform", "uniform_fine", "ten_uniform", "ten_uniform_fine")}}
STACK_CHOSE = {n: f"stack_v1_{n}" for n in ("v11", "v11_fine", "v11_stay", "ten_v11", "ten_v11_fine", "ten_v11_stay", "ten_v11_stay_fine")}
CHOSE = {**{f"{n} alone": f"value_{n}" for n in ("v3_full", "v4", "v5", "v7", "v8", "v11", "v11_fine")}, "fixedshare": "control_v1_fixedshare", **STACK_CHOSE}
LAST = {"v3_full alone": 450, "v7 alone": 350, "v8 alone": 350, "v11 alone": 325, "v5 alone": 500}  # as data.LAST: later the policies break the simulator
LENGTHS, K, PITCH, SPEED = (30, 60, 125, 250, 500), 17, 1, 8


def folder(name):
    return glob.glob(f"runs/HalfCheetah-v4__td7_practice_{({**EVEN, **CHOSE})[name]}__1__*")[0]


class Life:
    """want 0..33 (down from 17 on), 34 pay; bare or on the ray to pay. Steps and time in thousands."""

    def __init__(self, name):
        rows = [json.loads(line) for line in open(f"{folder(name)}/stretches.jsonl")]
        rows = [r for r in rows if r["step"] <= 1000 * LAST.get(name, 1000)]
        get = lambda f, t=float: np.array([f(r) for r in rows], t)
        self.name, self.t, self.steps, self.pay, self.change = name, get(lambda r: r["step"]) / 1000, get(lambda r: r["steps"]) / 1000, get(lambda r: r["pay"]), get(lambda r: r["change"])
        self.bare = get(lambda r: r["ray"] is not None and r["ray"] >= 0, bool)
        self.want = get(lambda r: 2 * K if r["ray"] == -1 else r["coord"] + (K if r["want"][1] < 0 else 0), int)
        self.rate = self.pay / self.steps / 1000
        self.looks = [json.loads(line) for line in open(f"{folder(name)}/selves.jsonl")]
        self.looks = [r for r in self.looks if r["step"] <= 1000 * LAST.get(name, 1000)]

    def practice(self, lo, hi, bare_only=False):
        i = (self.t > lo) & (self.t <= hi) & (self.want < 2 * K) & (self.bare | (not bare_only))
        return np.bincount(self.want[i], self.steps[i], minlength=2 * K)


def seen(look):
    """Own movement and pay less the pay self's, of the 34 bare wants; nan where a self broke the simulator."""
    move, pay = np.array(look["own_change"], float), np.array(look["pay"])
    pay = pay[2::2] - pay[0]
    if "broke" in look:
        broke = np.array(look["broke"]) > 0
        move[broke[2::2]] = np.nan
        pay[broke[2::2] | broke[0]] = np.nan
    return move, pay


# -- 1
def outcome(life):
    """Pay over the last half of own bare practice and over its first quarter, less bare wants near in time; movement per step early; own practice."""
    b = np.flatnonzero(life.bare)
    t, s, r, w = life.t[b], life.steps[b], life.rate[b], life.want[b]
    base = np.array([np.average(r[i], weights=s[i]) for i in (np.abs(t - x) <= 50 for x in t)])
    late, early, moved, own = (np.full(2 * K, np.nan) for _ in range(4))
    toward = life.change[b, w % K] * np.where(w < K, 1, -1)
    for k in range(2 * K):
        i = np.flatnonzero(w == k)
        own[k] = s[i].sum()
        if len(i) < 8:
            continue
        done = np.cumsum(s[i]) / own[k]
        a, z = i[done <= 0.25], i[done > 0.5]
        if not len(a):
            continue
        late[k] = np.average(r[z] - base[z], weights=s[z])
        early[k], moved[k] = np.average(r[a] - base[a], weights=s[a]), toward[a].sum() / s[a].sum()
    return late, early, moved, own


def rho(x, y):
    return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


def signed(b):
    return np.r_[b, -b]


def guide():
    from ladder import slopes, sources
    from rho import extremes

    rng = np.random.default_rng(0)
    phases = sources()["random, 17 phases"]
    b = {L: slopes(phases, L)[0] for L in LENGTHS}
    single = {L: [slopes([p], L)[0] for p in phases] for L in LENGTHS}
    lives = {n: Life(n) for n in EVEN}
    out = {n: outcome(v) for n, v in lives.items()}
    late = {n: o[0] for n, o in out.items()}
    look = {n: np.nanmean([m - np.nanmean(m) for m in (seen(r)[1] for r in v.looks[-2:])], 0) for n, v in lives.items()}
    for n in EVEN:
        print(n, "own bare steps", out[n][3].min().round(1), "to", out[n][3].max().round(1), "; pay less other wants, 34:", late[n].round(1).tolist())

    def read(x, y, sensors, resampled=4000):
        """Mean over lives of the rank correlation, its interval over sensors, and p against shuffled and flipped sensors. x is one guide or one per life."""
        x = x if isinstance(x, dict) else {n: x for n in y}
        stat = lambda i: np.nanmean([rho(x[n][j], y[n][j]) for n in y for j in [np.r_[i, i + K]]])
        draws = [stat(rng.choice(sensors, len(sensors))) for _ in range(resampled)]
        return stat(sensors), np.quantile(draws, (0.025, 0.975))

    def chance(x, y, sensors, times=20000):
        ranks = {n: rankdata(v[np.r_[sensors, sensors + K]]) for n, v in y.items()}
        mean = np.mean([(r - r.mean()) / r.std() for r in ranks.values()], 0) / (2 * len(sensors))
        score = lambda v: (lambda r: ((r - r.mean()) / r.std()) @ mean)(rankdata(signed(v)))
        real = score(x[sensors])
        return np.mean([score(rng.permutation(x[sensors]) * rng.choice([-1, 1], len(sensors))) >= real - 1e-12 for _ in range(times)])

    no_pitch = np.setdiff1d(np.arange(K), [PITCH])
    sets = {"32 wants": no_pitch, "30, no speed": np.setdiff1d(no_pitch, [SPEED])}
    for what, y in (("lived pay", late), ("noiseless looks", {n: np.where(np.isnan(v), np.nanmean(v), v) for n, v in look.items()})):
        for label, sensors in sets.items():
            print(f"\n{what}, {label}")
            for L in LENGTHS:
                r, ci = read(signed(b[L]), y, sensors)
                one = [read(signed(s), y, sensors, 2)[0] for s in single[L]]
                up = np.mean([np.sign(v[sensors] - v[sensors + K]) == np.sign(b[L][sensors]) for v in y.values()], 0)
                m = np.mean(list(y.values()), 0)
                print(f"  slope over {L:3d}: {r:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] p {chance(b[L], y, sensors):.3f}; one phase {np.mean(one):+.2f} (sd {np.std(one):.2f}); "
                      f"up or down right {np.sum(np.sign(m[sensors] - m[sensors + K]) == np.sign(b[L][sensors]))} of {len(sensors)} ({up.mean():.2f} per life)")
            for label2, j in (("own pay, first quarter", 1), ("change reached, first quarter", 2)):
                r, ci = read({n: out[n][j] for n in y}, y, sensors)
                print(f"  {label2}: {r:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
            i = np.r_[sensors, sensors + K]
            pair = {(m, n): rho(y[m][i], y[n][i]) for m, n in itertools.combinations(y, 2)}
            old = lambda n: n.startswith("v1")
            for kind, use in (("all pairs", lambda m, n: True), ("both 1M lives", lambda m, n: old(m) and old(n)), ("1M against stacked", lambda m, n: old(m) != old(n)), ("among stacked", lambda m, n: not old(m) and not old(n))):
                print(f"  ceiling, {kind}: {np.mean([v for (m, n), v in pair.items() if use(m, n)]):+.2f}")
    m, i = np.mean([rankdata(v) for v in late.values()], 0), np.r_[no_pitch, no_pitch + K]
    order, keep = i[np.argsort(-m[i])], i[np.argsort(-signed(b[125])[i])]
    name = lambda k: ("+" if k < K else "-") + str(k % K)
    print("\nwants by mean rank of pay, best first:", [name(k) for k in order])
    print("wants by slope over 125, best first:", [name(k) for k in keep])
    for good in (4, 8):
        print(f"best {good} of 32 among the 8 kept: {len(set(order[:good]) & set(keep[:8]))}, even choice {good / 4:.0f}")

    print("\nlives that chose, 32 wants, slope over 125; known: 2k bare steps or more")
    for n in CHOSE:
        y, _, _, own = outcome(Life(n))
        known = (own >= 2) & ~np.isnan(y)
        lo, hi = extremes(signed(b[125])[i], np.nan_to_num(y)[i], known[i], True)
        print(f"  {n}: known {known[i].sum()}, among them {rho(signed(b[125])[i][known[i]], y[i][known[i]]):+.2f}, bounds {lo:+.2f} to {hi:+.2f}")


# -- 2
def without(rng):
    even, chose = [Life(n) for n in list(EVEN)[2:]], [Life(n) for n in STACK_CHOSE]
    looks = (300, 400, 500)

    def table(lives, which):
        x = np.full((len(lives), 3, 2, K), np.nan)
        for a, v in enumerate(lives):
            for r in v.looks:
                if r["step"] // 1000 in looks:
                    x[a, looks.index(r["step"] // 1000)] = seen(r)[which].reshape(2, K)
        return x.mean(2)  # half the sum of up and down

    done = lambda lives: np.array([[v.practice(0, t).reshape(2, K) for t in looks] for v in lives])
    few = (done(chose) < 0.25 * done(even).mean(0)).all(2)
    print("own steps (k, bare and ray) of the wants without practice:", done(chose).max(2)[few].mean().round(2), "; of the same in even lives:", done(even).mean((0, 2)).mean().round(2), "; cells", few.sum(), "sensors", few.any((0, 1)).sum())
    for which, label in ((0, "movement"), (1, "pay less the pay self's")):
        e, c = table(even, which), table(chose, which)
        w = np.nanvar(e, 0, ddof=1).mean(0)  # noise per sensor

        def terms(ea, ca, sensors):
            top = bottom = 0.0
            mean = np.nanmean(e[ea], 0)
            same = np.array([[i != j for j in ea] for i in ea])
            for l in range(3):
                x = np.nan_to_num(e[ea][:, l])
                ok = ~np.isnan(e[ea][:, l])
                pairs = np.einsum("ik,jk,ij->k", x, x, same) / np.maximum(np.einsum("ik,jk,ij->k", ok * 1.0, ok * 1.0, same), 1)
                use = few[ca][:, l] & ~np.isnan(c[ca][:, l])
                top += (np.where(use, c[ca][:, l], 0) * mean[l] / w)[:, sensors].sum()
                bottom += (use * pairs / w)[:, sensors].sum()
            return top, bottom

        sensors = np.flatnonzero(few.any((0, 1)))
        top, bottom = terms(np.arange(len(even)), np.arange(len(chose)), sensors)
        draws = []
        for _ in range(4000):
            ea = rng.integers(0, len(even), len(even))
            if len(set(ea)) > 1:
                x = terms(ea, rng.integers(0, len(chose), len(chose)), rng.choice(sensors, len(sensors)))
                draws.append(x[0] / x[1])
        z = np.nanmean(e, 1)[:, sensors]
        print(f"{label}: R = {top / bottom:+.2f} [{np.quantile(draws, 0.025):+.2f}, {np.quantile(draws, 0.975):+.2f}]")
        m, se = np.nanmean(e, (0, 1))[sensors], z.std(0, ddof=1) / np.sqrt(len(even))
        x = np.where(few, c, np.nan)[:, :, sensors]
        for k, a, s, q in zip(sensors, m, se, np.nanmean(x, (0, 1))):
            print(f"   sensor {k:2d}: even {a:+9.2f} (se {s:.2f}), without {q:+9.2f}")
        t = (m / np.sqrt(w[sensors])).mean() / ((m / np.sqrt(w[sensors])).std(ddof=1) / np.sqrt(len(sensors)))
        print(f"   even practice against no movement, over sensors: t {t:+.1f}")


def likeness():
    total, steps, all_change, all_steps = np.zeros((2 * K + 1, K)), np.zeros(2 * K + 1), [], []
    for n in list(EVEN)[2:]:
        v = Life(n)
        use = v.bare | (v.want == 2 * K)
        np.add.at(total, v.want[use], v.change[use])
        np.add.at(steps, v.want[use], v.steps[use])
        all_change.append(v.change), all_steps.append(v.steps)
    unit = np.sqrt((np.concatenate(all_change) ** 2).sum(0) / np.concatenate(all_steps).sum())
    x = total / steps[:, None] / unit
    x = x[:-1] - x[-1]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x @ x.T


LIKE, ANY = (0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0), (0, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def worth(rng, C):
    lives = [Life(n) for n in {**EVEN, **CHOSE}]
    cells = [(a, r["step"] // 1000, v.practice(0, r["step"] / 1000), *seen(r)) for a, v in enumerate(lives) for r in v.looks if r["step"] <= 500000]
    wants = np.array([k for k in range(2 * K) if k % K != PITCH])
    life, look = np.repeat([c[0] for c in cells], len(wants)), np.repeat([c[1] for c in cells], len(wants))
    want, N = np.tile(np.arange(len(wants)), len(cells)), np.array([c[2] for c in cells])
    own, others = N[:, wants].ravel(), (N.sum(1)[:, None] - N[:, wants]).ravel()
    effects = np.c_[np.eye(len(wants))[want], np.eye(len(lives))[life], np.eye(5)[look // 100 - 1]]
    alike = lambda C: (N @ (np.maximum(C, 0) * (1 - np.eye(2 * K))))[:, wants].ravel()
    grid = list(itertools.product(range(len(LIKE)), range(len(ANY))))

    def fit(y, S, weight, positive):
        ok = ~np.isnan(y) & (weight > 0)
        D, z, w = effects[ok], y[ok], weight[ok]
        X = np.stack([np.log(0.1 + own[ok] + LIKE[i] * S[ok] + ANY[j] * others[ok]) for i, j in grid], 1)
        G = np.linalg.pinv((D * w[:, None]).T @ D) @ (D * w[:, None]).T
        X, z = X - D @ (G @ X), z - D @ (G @ z)
        xx, xz, zz = (w[:, None] * X**2).sum(0), (w[:, None] * X * z[:, None]).sum(0), (w * z**2).sum()
        b = xz / np.maximum(xx, 1e-9)
        b = np.maximum(b, 0) if positive else b
        gain = (2 * b * xz - b**2 * xx) / zz
        return gain.reshape(len(LIKE), len(ANY)), b.reshape(len(LIKE), len(ANY))

    for which, label, positive in ((3, "movement", True), (4, "pay less the pay self's", False)):
        y = np.array([c[which][wants] for c in cells])
        y = ((y - np.nanmean(y, 0)) / np.nanstd(y, 0)).ravel()
        S, one = alike(C), np.ones(len(own))
        gain, b = fit(y, S, one, positive)
        i, j = np.unravel_index(gain.argmax(), gain.shape)
        print(f"\n{label}: {(~np.isnan(y)).sum()} cells, {len(lives)} lives. Best: s_like {LIKE[i]}, s_any {ANY[j]}, b {b[i, j]:+.3f} spreads per e-fold; share of the rest explained {gain[i, j]:.4f}")
        print(f"   own steps only {gain[0, 0]:.4f} (b {b[0, 0]:+.3f}); s_like alone {gain[:, 0].max():.4f} at {LIKE[gain[:, 0].argmax()]}; s_any alone {gain[0].max():.4f} at {ANY[gain[0].argmax()]}")
        print("   gain by s_like (rows) and s_any:\n", (100 * gain).round(2))
        draws = []
        for _ in range(500):
            u, v = Counter(rng.integers(0, len(lives), len(lives))), Counter(rng.integers(0, K, K))
            weight = np.array([u[a] for a in life]) * np.array([v[wants[k] % K] for k in want]).astype(float)
            g, bb = fit(y, S, weight, positive)
            p, q = np.unravel_index(g.argmax(), g.shape)
            draws.append((LIKE[p], ANY[q], bb[0, 0], bb[p, q]))
        d = np.array(draws)
        print("   95%: s_like", np.quantile(d[:, 0], (0.025, 0.5, 0.975), method="nearest"), "s_any", np.quantile(d[:, 1], (0.025, 0.5, 0.975), method="nearest"), "b own steps only", np.quantile(d[:, 2], (0.025, 0.975)).round(3), "b", np.quantile(d[:, 3], (0.025, 0.975)).round(3))
        print("   share of draws with s_any x 33 at least 1:", (d[:, 1] * 33 >= 1).mean(), "; with s_like above 0:", (d[:, 0] > 0).mean())
        shuffled = []
        for _ in range(300):
            o = rng.permutation(2 * K)
            shuffled.append(fit(y, alike(C[np.ix_(o, o)]), one, positive)[0].max())
        print(f"   fit beats {np.mean(gain.max() > np.array(shuffled)):.2f} of the shuffled likenesses")


def lot(rng, C):
    lives = [Life(n) for n in EVEN]
    wants = np.array([k for k in range(2 * K) if k % K != PITCH])
    like = np.maximum(C, 0) * (1 - np.eye(2 * K))
    for which, label in ((0, "movement"), (1, "pay less the pay self's")):
        for name, span in (("steps since the last look", 100), ("all steps so far", 1000)):
            y, X, k, cell = [], [], [], []
            for a, v in enumerate(lives):
                for r in v.looks:
                    t = r["step"] / 1000
                    n = v.practice(max(t - span, 0), t)
                    y.append(seen(r)[which][wants]), X.append(np.c_[n, n @ like][wants]), k.append(np.arange(len(wants))), cell.append(np.full(len(wants), len(cell)))
            y = np.array(y)
            y, X, k, cell = ((y - np.nanmean(y, 0)) / np.nanstd(y, 0)).ravel(), np.concatenate(X), np.concatenate(k), np.concatenate(cell)
            ok = ~np.isnan(y)
            D = np.c_[np.eye(len(wants))[k], np.eye(cell.max() + 1)[cell]][ok]
            P = D @ np.linalg.pinv(D)
            z, x = y[ok] - P @ y[ok], X[ok] - P @ X[ok]
            G = np.linalg.inv(x.T @ x)
            b, g = G @ x.T @ z, wants[k[ok]] % K
            u = np.stack([np.bincount(g, c, minlength=K) for c in (x * (z - x @ (G @ x.T @ z))[:, None]).T], 1)
            se = np.sqrt(np.diag(G @ (u.T @ u) @ G) * 16 / 15)
            print(f"{label}, {name}: own {b[0]:+.4f} (se {se[0]:.4f}) spreads per 1k steps, like others {b[1]:+.4f} (se {se[1]:.4f}); chance spread of own steps {x[:, 0].std():.2f}k, of like others {x[:, 1].std():.2f}k")


def levels():
    """Not planned: what the noiseless bare wants earn beside the pay self."""
    for label, names in (("even, 1M", list(EVEN)[:2]), ("even, stacked", list(EVEN)[2:]), ("chose, stacked", list(STACK_CHOSE))):
        lives = [Life(n) for n in names]
        for t in range(100, 501, 100):
            rows = []
            for v in lives:
                r = next(r for r in v.looks if r["step"] == 1000 * t)
                pay, broke = np.array(r["pay"]), np.array(r.get("broke", np.zeros(69))) > 0
                bare, rays, whole = (np.where(broke, np.nan, pay)[i] for i in (slice(2, None, 2), slice(1, None, 2), slice(0, 1)))
                rest = np.array([k for k in range(2 * K) if k % K not in (PITCH, SPEED)])
                rows.append((np.nanmean(whole) if not broke[0] else np.nan, np.nanmedian(bare[rest]), np.nanquantile(bare[rest], 0.9), bare[SPEED], np.nanmedian(rays[rest])))
            print(label, f"{t}k: pay self, median and top tenth of 30 bare wants, +speed, median of their halves with pay:", np.nanmean(rows, 0).round(0).tolist())


def spill():
    rng = np.random.default_rng(0)
    print("a. without practice against even practice")
    without(rng)
    C = likeness()
    off = np.maximum(C, 0)[~np.eye(2 * K, dtype=bool)]
    print(f"\nlikeness of two different wants, below 0 as 0: mean {off.mean():.2f}, quartiles {np.quantile(off, (0.25, 0.5, 0.75, 0.95)).round(2)}; k against its opposite {np.mean([C[k, k + K] for k in range(K)]):+.2f}")
    print("\nb. what one step of another want is worth")
    worth(rng, C)
    print("\nc. chance as the judge, even lives")
    lot(rng, C)


if __name__ == "__main__":
    sys.path[:0] = ["benchmarks/whole_life_v1", "benchmarks/practice_memory", "benchmarks/practice_course", "benchmarks/td7_selves", "."]
    {"guide": guide, "spill": spill, "levels": levels}[sys.argv[1]]()
