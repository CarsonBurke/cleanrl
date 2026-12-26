"""The rule of least price on any belief about practice (benchmarks/one_rule/DESIGN.md, "v2, v11's belief ..." and "v3"). numpy only, called at episode ends.

`Price(belief).index(left)` gives for each skill the largest sure pay per episode that a stretch of it is worth giving up, if the stretch may stop at 1, 2, 4, ... practices on what
was seen and then lives by its best saved state. Largest index = least price (`keptPrice` in BamdpPrice.lean). A belief offers
    skills                 how many
    later(skill, more)     draws (draw, len(more)) of pay per episode after `more` further practices of that skill alone; or a tuple of such arrays, pay first, for each signal seen
    noise(skill)           sd of one episode of each signal around its level: a number or an array per draw, a tuple if there are more signals
The draws must be exchangeable (one half fits when to stop, the other values it). Skills that share their draws get equal prices for equal beliefs.
`V11Belief` is v11's PracticeBelief in that form."""
import numpy as np

from cleanrl.td7.selves.td7_practice_value_v11 import PracticeBelief


class Price:
    PER = 4  # points of a course per doubling

    def __init__(self, belief, seed=1):
        self.belief, self.rng, self.luck = belief, np.random.default_rng(seed), None

    def index(self, left):
        """Index per skill, in pay per episode, with `left` episodes to live."""
        looks = 2.0 ** np.arange(int(np.ceil(np.log2(2 * left))) + 1)
        grid = np.concatenate([[0.0, 0.5], np.concatenate([[a * 2 ** (i / self.PER) for i in range(1, self.PER + 1)] for a in looks[:-1]]) if len(looks) > 1 else [], ])
        grid = np.unique(np.concatenate([grid, looks]))
        at = np.searchsorted(grid, looks)
        beta = left / (left + 1)
        # discounted episodes that each piece of the course stands for
        mass = (beta ** grid[:-1] - beta ** grid[1:]) / (1 - beta)
        return np.array([self._index(*self._course(k, grid), grid, at, mass, beta) for k in range(self.belief.skills)])

    def _course(self, skill, grid):
        """Signals (points, draws), pay first, and their noises."""
        level, noise = self.belief.later(skill, grid), self.belief.noise(skill)
        level, noise = (v if isinstance(v, tuple) else (v,) for v in (level, noise))
        return [np.asarray(v, np.float32).T for v in level], noise

    def _index(self, signals, noises, grid, at, mass, beta):
        f = signals[0]
        D, half = f.shape[1], f.shape[1] // 2
        if self.luck is None or self.luck.shape[2] != D or self.luck.shape[0] < len(signals) or self.luck.shape[1] < len(at):
            self.luck = self.rng.standard_normal((len(signals), max(24, len(at)), D), dtype=np.float32)
        H = 1 / (1 - beta)
        mass, off = mass.astype(np.float32)[:, None], (beta ** grid[at]).astype(np.float32)
        lived = np.cumsum(np.concatenate([np.zeros((1, D), np.float32), (f[1:] + f[:-1]) / 2 * mass]), 0)[at]  # discounted pay up to each look
        seen = np.diff(np.concatenate([[0.0], grid[at]]))
        phis, best = [], np.full(D, -np.inf, np.float32)
        for j in range(len(at)):
            cols = []
            for v, noise, luck in zip(signals, noises, self.luck):
                v = v[at[j]] + np.asarray(noise, np.float32) * luck[j] / np.float32(seen[j] ** 0.5)
                lo, mid, hi = np.quantile(v, [0.05, 0.5, 0.95])
                cols.append(np.clip((v - mid) / (hi - lo + 1e-9), -3, 3).astype(np.float32))
            phi = np.stack([np.ones(D, np.float32), *cols, *(u * v for i, u in enumerate(cols) for v in cols[i:])], 1)
            now = self._predict(phi, f[at[j]][:, None], half)[:, 0]
            best = np.maximum(best, now)
            lo, hi = best.min(), best.max()
            b = ((best - lo) / (hi - lo + 1e-9)).astype(np.float32)
            phis.append((np.concatenate([phi, b[:, None], (b * b)[:, None]], 1), best.copy()))
        low, high = f[0].mean(dtype=float) - 10 * abs(f).mean(dtype=float) - 1, float(f.max())
        for _ in range(4):
            m = np.linspace(low, high, 12)
            sure = m.astype(np.float32)
            worth = None
            for j in range(len(at) - 1, -1, -1):
                stop = np.maximum(phis[j][1][:, None], sure) * np.float32(H * off[j])
                if worth is None:
                    worth = stop
                else:
                    go = worth + (lived[j + 1] - lived[j])[:, None]
                    worth = np.where(self._predict(phis[j][0], go, half) > stop, go, stop)
            gain = (worth + lived[0][:, None]).mean(0, dtype=float) - m * H
            last = np.flatnonzero(gain >= 0)
            i = last[-1] if len(last) else 0
            low, high = m[i], m[min(i + 1, len(m) - 1)]
        return low

    @staticmethod
    def _predict(phi, y, half):
        """Least squares fitted on one half of the draws, read on the other."""
        out, phi = np.empty_like(y), phi.astype(float)  # the fit in float64: the few largest draws decide it
        for a, b in ((slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))):
            G = phi[a].T @ phi[a]
            G[np.diag_indices(len(G))] += 1e-6 * half
            out[b] = phi[b] @ np.linalg.solve(G, phi[a].T @ y[a].astype(float))
        return out


class V11Belief(PracticeBelief):
    """v11's belief, a practised goal having all of its own clock."""

    def __init__(self, coords, seed, draws=2048):
        super().__init__(coords, seed, draws)
        rng = np.random.default_rng(seed + 1)
        half = draws // 2  # each half of the draws is a fair sample of the kinds
        self.kind = np.concatenate([(rng.permutation(half) + rng.random(half)) / half for _ in range(2)])
        self.wait, self.fresh_z, self.fresh_pick = rng.random(draws) * 0.999999, rng.standard_normal((6, draws)), rng.random(draws) * 0.999999
        self.draws, self.skills = draws, self.wants + 1
        self.shared, self.told = None, np.zeros((self.wants, 2))

    def record(self, skill, steps, change, pay):
        super().record(-1 if skill == self.wants else skill, steps, change, pay)
        self.shared = None

    def later(self, skill, more):
        *level, pay, move = self.course(skill, more)
        self.last = skill, (pay, move)
        return tuple(v.T for v in level)

    def noise(self, skill):
        """Of the course drawn last: a fit gives both."""
        assert self.last[0] == skill
        return self.last[1]

    # -- what v11's plan computes on the way, kept
    def _course_fit(self, n, length, net, pay, own, late, unit, reached, Ys, z, pick, pick_power):
        """v11's two fits for one skill. Returns the draws of level now, power of growth, pay coefficients, power of pay, noises and the evidence of a sustained change."""
        weight, one = (n / n[-1] if len(n) else n), np.ones_like(n)
        X, prior = np.stack([one, 1 - np.exp(-10 * length), length], 1), np.array([1.0, 1.0, reached])
        noise = self._noise(X, net, weight, prior, 0.25**2)
        fits = [self._fit(X * np.stack([one, one, ((n + late) / unit) ** h], 1), net, weight, noise, prior) for h in self.GROWTH]
        chance = np.array([f[2] for f in fits])
        evidence = np.logaddexp.reduce(chance) - np.log(len(chance)) - self._fit(X[:, :2], net, weight, noise, prior[:2])[2]
        chance = np.exp(chance - np.logaddexp.reduce(chance))
        grown = np.searchsorted(np.cumsum(chance), pick).clip(max=len(chance) - 1)
        A = np.stack([f[0][2] + (f[1] @ z[:3])[2] for f in fits])[grown, np.arange(len(grown))]
        shift = chance @ np.stack([f[0][:2] for f in fits])
        beyond, c, weights, noises = np.maximum(net - X[:, :2] @ shift, 0), [], [], []
        for power in self.POWERS:
            Xp, prior_pay = np.stack([one, length, beyond**power * length ** (1 - power)], 1), np.array([0.1 * Ys, Ys, Ys / reached**power])
            noise_pay = self._noise(Xp, pay, weight, prior_pay, (0.05 * Ys) ** 2)
            m, r, e = self._fit(Xp, pay, weight, noise_pay, prior_pay)
            c.append(m[:, None] + r @ z[3:]), noises.append(noise_pay)
            weights.append(e - 0.5 * (weight.sum() * np.log(noise_pay) + (weight * pay**2).sum() / noise_pay))
        weights = np.exp(np.array(weights) - max(weights))
        chosen = np.searchsorted(np.cumsum(weights / weights.sum()), pick_power).clip(max=len(self.POWERS) - 1)
        c = np.take_along_axis(np.stack(c), chosen[None, None], 0)[0]
        return A, np.array(self.GROWTH)[grown], c, np.array(self.POWERS)[chosen], noise, np.array(noises)[chosen], evidence

    def _growth(self, so_far, ahead, h, of=slice(None)):
        """v11's factor of growth after `ahead` (points, 1) more practices, for the draws `of`."""
        far = np.log((so_far + ahead) / so_far).astype(np.float32)
        out, before = np.zeros((len(far), len(h)), np.float32), np.float32(0)
        for j in range(17):
            until = np.minimum(self.renewed[j + 1, of].astype(np.float32), far)
            out += (h if j == 0 else self.powers[j - 1, of]).astype(np.float32) * (until - before)
            before = until
        return np.exp(out)

    def _all_share(self):
        """What the fits of all skills need: level of pay, its size in ranges, the clock of pay, and the course of a goal nobody has practised."""
        if self.shared is None:
            Y = max(self.pay_level(), self.pay_reach)
            reached, pay_own = Y / self.pay_reach, max(self.own[-1], 1.0)
            fresh = self._course_fit(*np.zeros((0, 4)).T, 0.0, 0.0, pay_own, reached, Y, self.fresh_z, self.fresh_pick, self.pick[0])
            self.shared = Y, reached, pay_own, fresh
        return self.shared

    def course(self, k, ahead):
        """Pay and movement per episode after `ahead` (points) more practices of skill k: (points, draws) each, and their noises. The last skill is the pay self."""
        Y, reached, pay_own, fresh = self._all_share()
        t, own = np.asarray(ahead, dtype=np.float32)[:, None], self.own[k]
        rows = np.array(self.rows[k], dtype=float).reshape(-1, 4).T
        if k == self.wants:
            n, length, _, pay = rows
            A, h, _, _, noise, _, _ = self._course_fit(n, length, pay / self.pay_reach, pay, own, 1.0, own + 1, reached, Y, self.z, self.pick[1], self.pick[0])
            x = np.maximum(A * self._growth(own + 1, t, h), 0).astype(np.float32)
            return x * np.float32(self.pay_reach), x, noise**0.5 * self.pay_reach, noise**0.5
        A, h, c, power, noise, noise_pay, evidence = self._course_fit(*rows, own, 1.0, own + 1, reached, Y, self.z, self.pick[1], self.pick[0])
        odds = self.free[k] / max(1 - self.free[k], 1e-12) * np.exp(np.clip(evidence, -50, 50))
        sustained = odds / (1 + odds)
        later = max(self.free[k] - sustained, 0.0)
        self.told[k] = sustained, later
        A, c, h, power = np.maximum(A, 0).astype(np.float32), c.astype(np.float32), h.astype(np.float32), power.astype(np.float32)
        x = np.broadcast_to(A, (len(t), self.draws)).copy()
        f = c[1] + c[2] * x**power  # confined: as now
        on = np.flatnonzero(self.kind < sustained)
        x[:, on] = A[on] * self._growth(own + 1, t, h[on], on)
        f[:, on] = c[1, on] + c[2, on] * x[:, on] ** power[on]
        on = np.flatnonzero((self.kind >= sustained) & (self.kind < sustained + later))
        begun = np.maximum(t - (own * self.wait / (1 - self.wait))[on], 0).astype(np.float32)
        more = (np.maximum(fresh[0][on] * (begun / pay_own) ** fresh[1][on], 0) * (begun > 0)).astype(np.float32)
        f[:, on] += (fresh[2][2, on] * more ** fresh[3][on]).astype(np.float32)
        x[:, on] += more
        return f, x, np.sqrt(noise_pay), noise**0.5
