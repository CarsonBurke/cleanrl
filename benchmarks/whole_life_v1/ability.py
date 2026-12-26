"""Does a memory of what I can do and how it has been moving tell when keeping on beats returning to running? See DESIGN.md. usage (repo root): python benchmarks/whole_life_v1/ability.py"""

import sys

import numpy as np
from scipy.stats import spearmanr

sys.path[:0] = ["benchmarks/practice_memory", "benchmarks/practice_course", "benchmarks/td7_selves", "."]
from forecast import Life  # noqa: E402
from steps import NAME, ORDER, PITCH, data, life_rows  # noqa: E402
from tables import first_pay  # noqa: E402

data.LAST["practice_value_v11_fine"], data.SHORT["practice_value_v11_fine"], NAME["v11_fine"] = 500, "v11_fine", "practice_value_v11_fine"
T, LEAST, SWEEPS = 1000.0, 0.25, 30
TWINS = {"v3": "v3_full", "v3_full": "v3"}


class Lived:
    def __init__(self, short):
        self.short, self.life, d = short, Life(NAME[short]), life_rows(NAME[short])
        self.run = run = np.array([self.life.window(data.PAY, max(t - 20, 0), t)[1] for t in d["t"]])
        self.t, self.want, self.steps, self.gap = d["t"], d["want"], d["steps"], d["rate"] - run
        self.move = d["change"] / d["steps"][:, None]
        self.move = self.move / np.sqrt((d["change"] ** 2).sum(0) / d["steps"].sum())  # units: typical movement per step, whole life
        self.first = first_pay(None, short)
        self.own = [np.flatnonzero(self.want == k) for k in range(34)]
        self.done = [np.r_[0, self.steps[i].cumsum()] for i in self.own]

    def state(self, k, t, like):
        mine = self.own[k][: np.searchsorted(self.t[self.own[k]], t, side="right")]
        n = self.steps[mine].sum()
        back = self.steps[mine][::-1].cumsum()[::-1] <= max(n / 2, 0.1)
        now = np.average(self.move[mine][back], axis=0, weights=self.steps[mine][back]) if back.any() else self.move[mine[-1]]
        now = now / np.linalg.norm(now)
        at = mine
        w = self.steps[mine]
        if like:
            at = np.flatnonzero((self.t <= t) & (self.want != data.PAY))
            v = self.move[at]
            w = self.steps[at] * np.maximum(v @ now / np.linalg.norm(v, axis=1).clip(1e-9), 0) ** 4
        late = w.cumsum() / w.sum() > 0.5
        early = ~late if (w[~late] > 0).any() else late
        along = self.move[at] @ now
        mean = lambda y, m: (y * w)[m].sum() / w[m].sum()  # noqa: E731
        g, m = mean(self.gap[at], late), mean(along, late)
        N = w.sum()
        return np.array([g, g - mean(self.gap[at], early), m, m - mean(along, early), np.log(N), n / (T - t)]), n

    def level(self, t):
        return self.life.window(data.PAY, t - 20, t)[1]

    def after(self, k, n, lo, hi, t=None):
        """Mean gap between lo and hi of own practice, and the life time of hi; None if never reached. With t, the gap is to running as it was at t."""
        S, i = self.done[k], self.own[k]
        if S[-1] < hi:
            return None
        a, b = np.searchsorted(S, [lo, hi])
        a = min(a, b - 1)
        gap = self.gap[i[a:b]]
        if t is not None:
            gap = gap + self.run[i[a:b]] - self.level(t)
        return np.average(gap, weights=self.steps[i[a:b]]), self.t[i[b - 1]]

    def seer(self, k, t, n, frozen, until=np.inf):
        """Realised worth per step of life left of the best stop among the later doublings, for one who knows them; nan if not one is recorded."""
        best, spent, at = np.nan, 0.0, n
        while (cost := self.after(k, n, at, 2 * at, frozen and t or None)) is not None and cost[1] <= until:
            spent += at * cost[0]
            at *= 2
            best = np.fmax(best, (spent + (T - t - (at - n)) * self.after(k, n, 0.875 * at, at, frozen and t or None)[0]) / (T - t))
        return best

    def samples(self, like, frozen):
        """One row per half doubling of own practice of every want: state, cost, state after as much again, truth."""
        out = []
        for k in range(34):
            for n0 in LEAST * 2 ** np.arange(0, 20, 0.5):
                if self.done[k][-1] < 2 * n0:
                    break
                t = self.t[self.own[k][np.searchsorted(self.done[k], n0) - 1]]
                x, n = self.state(k, t, like)
                then = t if frozen else None
                cost, end = self.after(k, n, n, 2 * n, then) or (None, None)
                if end is None:
                    continue
                out.append((k, t, end, n, x, cost, self.state(k, end, like)[0], self.after(k, n, 1.75 * n, 2 * n, then)[0], self.level(end) - self.level(t) if frozen else 0.0))
        return out


class Value:
    """settle and q, linear in the state, by ridge; q by sweeps of its own Bellman equation."""

    def __init__(self, rows, worth=None):
        X, X2 = (np.array([r[i] for r in rows]) for i in (4, 6))
        self.mean, self.sd = X.mean(0), X.std(0) + 1e-6
        A = self.up(X)
        solve = np.linalg.solve(A.T @ A + np.diag([1e-6, *[1.0] * X.shape[1]]), A.T)
        n, t, cost, Z, rose = (np.array([r[i] for r in rows]) for i in (3, 1, 5, 7, 8))  # rose: running's own level over the doubling, as the state after is told from the new one
        L = T - t
        self.s, self.q = solve @ Z, np.zeros(A.shape[1])
        if worth is not None:
            self.q = solve @ worth
            return
        B = self.up(X2)
        for _ in range(SWEEPS):
            self.q = solve @ (n * cost / L + (L - n) / L * np.maximum(np.maximum(B @ self.s, B @ self.q) + rose, 0))

    def up(self, X):
        return np.c_[np.ones(len(X)), np.clip((X - self.mean) / self.sd, -4, 4)]

    def __call__(self, x):
        return (self.up(x[None]) @ self.q)[0], (self.up(x[None]) @ self.s)[0]


def main():
    lives = {n: Lived(n) for n in [*ORDER, "v11_fine"]}
    paid = [n for n in ORDER if lives[n].first]
    print("pays from", {n: lives[n].first for n in lives})
    for frozen, like in ((False, False), (False, True), (True, False), (True, True)):
        rows = {n: lives[n].samples(like, frozen) for n in lives}
        print(f"\n==== GAP TO RUNNING {'AS IT WAS AT THE LOOK' if frozen else 'OF THE DAY'}, {'BY LIKENESS' if like else 'BOOKED PER WANT'}; samples {({n: len(r) for n, r in rows.items()})}")
        full = {n: np.array([lives[n].seer(r[0], r[1], r[3], frozen) for r in rows[n]]) for n in lives}
        looks = {}
        for n, l in lives.items():
            looks[n] = []
            for t in np.arange(40, l.life.last + 0.1, 20):
                for k in range(34):
                    if l.life.own(k, t) >= LEAST:
                        x, own = l.state(k, t, like)
                        z = l.after(k, own, 1.75 * own, 2 * own, t if frozen else None)
                        looks[n].append((t, k, own, x, np.nan if z is None else z[0]))
        if not like:
            sure = {n: [(k, l.seer(k, t, own, frozen)) for t, k, own, *_ in looks[n] if own >= 1 and (k != PITCH or not l.first or t < l.first[0])] for n, l in lives.items()}
            say = lambda v: f"{np.mean(np.array(v) > 0):.2f} of {len(v)}" if v else "-"  # noqa: E731
            pick = lambda n, pitch: [w for k, w in sure[n] if (k == PITCH) == pitch and np.isfinite(w)]  # noqa: E731
            print("   SEER above 0, +pitch before it paid:", ", ".join(f"{n} {say(pick(n, True))}" for n in paid), "\n        wants that never paid:", ", ".join(f"{n} {say(pick(n, False))}" for n in ORDER), "\n        v11_fine +pitch", say(pick("v11_fine", True)))
        for fit, direct in ((f, d) for d in (False, True) for f in ("other lives", "other lives without pitch", "own life")):
            worth = lambda n, rs, until=np.inf: np.array([lives[n].seer(r[0], r[1], r[3], frozen, until) for r in rs]) if direct else None  # noqa: E731
            res = {}
            for n in lives:
                skip = {n, TWINS.get(n), "v11_fine"} | ({"v11"} if n == "v11_fine" else set())
                if fit != "own life":
                    some = {o: [r for r in rows[o] if fit == "other lives" or r[0] != PITCH] for o in lives if o not in skip}
                    v = Value(sum(some.values(), []), np.concatenate([full[o][[fit == "other lives" or r[0] != PITCH for r in rows[o]]] for o in some]) if direct else None)
                res[n] = []
                for t in sorted({q[0] for q in looks[n]}):
                    if fit == "own life":
                        past = [r for r in rows[n] if r[2] <= t]
                        if len(past) < 8:
                            continue
                        v = Value(past, worth(n, past, t))
                    res[n] += [(t, k, own, *v(x), x[0], z) for t_, k, own, x, z in looks[n] if t_ == t]
                res[n] = np.array(res[n])
            print(f"\n-- {'REALISED WORTH' if direct else 'own Bellman error'}, fitted on {fit}\n   R1: rank correlation with the gap after as much again, per life: q / settle / present gap")
            diff, diff2, all_ = {}, {}, []
            for n in ORDER:
                a, c = res[n], []
                for t in np.unique(a[:, 0]):
                    b = a[(a[:, 0] == t) & np.isfinite(a[:, 6])]
                    if len(b) >= 5:
                        c.append([spearmanr(b[:, j], b[:, 6])[0] for j in (3, 4, 5)])
                if c:
                    c = np.nanmean(c, 0)
                    diff[n], diff2[n] = c[0] - c[2], c[1] - c[2]
                    all_.append(f"{n} {c[0]:+.2f}/{c[1]:+.2f}/{c[2]:+.2f}")
            print("   ", "  ".join(all_))
            for label, dd in (("q", diff), ("settle", diff2)):
                one = [np.mean([dd[m] for m in ("v3", "v3_full") if m in dd])] if "v3" in dd or "v3_full" in dd else []
                e = np.array([dd[m] for m in dd if m not in TWINS] + one)
                print(f"    {label} less present gap: {e.mean():+.3f} (se {e.std(ddof=1) / len(e) ** 0.5:.3f}, {len(e)} lives, twins as one)")
            known = {n: np.isfinite(res[n][:, 6]).mean().round(2) for n in ORDER}
            line, wins = [], 0
            for n in paid:
                a = res[n]
                p = a[(a[:, 1] == PITCH) & (a[:, 2] >= 1) & (a[:, 0] < lives[n].first[0])]
                share = (p[:, 3] > 0).mean() if len(p) else np.nan
                wins += share >= 0.7
                line.append(f"{n} {share:.2f} of {len(p)}")
            print("   R2: q > 0 for +pitch before it paid:", ", ".join(line), f"-> {wins} of {len(paid)}")
            for label, names in (("with take-off", paid), ("without", [n for n in ORDER if n not in paid])):
                per = {n: res[n][(res[n][:, 1] != PITCH) if n in paid else slice(None)] for n in names}
                per = {n: a[a[:, 2] >= 1] for n, a in per.items()}
                every = np.concatenate(list(per.values()))
                print(f"       q > 0 at wants that never paid, 1k own steps or more, lives {label}: {(every[:, 3] > 0).mean():.2f} of {len(every)} (", ", ".join(f"{n} {(a[:, 3] > 0).mean():.2f}" for n, a in per.items() if len(a)), ")")
            a = res["v11_fine"]
            p = a[a[:, 1] == PITCH]
            print("   R3: v11_fine, +pitch, q x 1000 at looks:", " ".join(f"{int(t)}k:{1000 * q:+.0f}" for t, q in p[::2, [0, 3]]), f" last {1000 * p[-1, 3]:+.0f}")
            if fit == "other lives":
                print("   share of looks with a known outcome", known)
                print("   weights of q (standardised: g, rise, move, its rise, ln n, n/L), last fit:", v.q.round(2))


if __name__ == "__main__":
    main()
