"""One law for how pay grows with practice: a skill rests until it starts; then its pay jumps, at a constant rate per unit of ln(practice).

    z = asinh(gain / (UNIT spreads)),  gain = pay above unpractised pay,  spread = sd of unpractised episodes' pay
    a resting skill has z = 0 and starts at hazard START per unit of ln(practice), whatever its past silence
    a started one jumps at RATE per unit of ln(practice); a share DOWN of the jumps lose, never past zero; sizes are Exp(JUMP)

Past UNIT spreads each jump multiplies the gain. Nothing depends on the units of pay or practice. Mean pay grows about as practice ** 0.83 once
started, and every mean is finite because JUMP < 1. Constants: held-out forecasts on 42 Hopper and Walker runs. RESULTS.md has what this does not
know: that some skills never pay, and that the runs rested far longer from their first episode than START says.
"""
import numpy as np

START, RATE, JUMP, DOWN = 1.6, 4.0, 0.2, 0.1
UNIT = 10.0
WOBBLE = 0.1  # pay strays from its level by this share of the gain
RESOLUTION = 0.25  # and by this many spreads
STEP = 0.075
GRID = np.arange(-20, 141) * STEP  # z
ZERO = 20


def jump_kernel(jump, down, grid=GRID):
    """Row-stochastic: from z up by Exp(jump), or with chance `down` lose as much, never past zero. The exact chance of each cell, so that the mean size is right."""
    step, i, zero = grid[1] - grid[0], np.arange(len(grid)), int(np.argmin(abs(grid)))
    beyond = lambda d: np.exp(-np.maximum((d - 0.5) * step, 0) / jump)  # noqa: E731  chance to reach at least d cells away
    d = i[None] - i[:, None]
    up = np.where(d >= 0, beyond(d) - np.where(i[None] < i[-1], beyond(d + 1), 0), 0)
    low = np.where((d <= 0) & (i[None] >= zero), beyond(-d) - np.where(i[None] > zero, beyond(-d + 1), 0), 0)
    low[:zero] = np.eye(len(grid))[:zero]
    return (1 - down) * up + down * low


def clock(practice):
    """ln(practice), from 0 at 1 / e of the first episode."""
    return np.maximum(1 + np.log(np.maximum(practice, 1e-9)), 0)


class PracticeLaw:
    """Beliefs about `skills` courses. floor, spread: mean and sd of unpractised episodes' pay.

    record() after a practice, later() for draws of what more practice brings. Practice is counted in episodes; the clock of a skill
    starts at 1 / e of the first one. All skills share one set of draws, so equal beliefs get equal values.
    State of a skill: practice, rest (chance that it has not started) and belief (weights on GRID if it has, adding up to 1 - rest).
    """

    def __init__(self, floor, spread, skills=1, draws=2048, seed=1, longest=1e5, start=START):
        self.floor, self.spread, self.start = floor, spread, start
        self.practice, self.rest = np.zeros(skills), np.ones(skills)
        self.belief = np.zeros((skills, len(GRID)))
        self.level = UNIT * np.sinh(GRID)
        self.fastest = max(RATE, start)
        n = len(GRID)
        self.move = np.eye(n + 1)  # one event of the fastest clock; the last state is rest
        self.move[:n, :n] += (jump_kernel(JUMP, DOWN) - np.eye(n)) * RATE / self.fastest
        self.move[n, ZERO], self.move[n, n] = start / self.fastest, 1 - start / self.fastest
        rng = np.random.default_rng(seed)
        self.pick, self.jitter = (rng.permutation(draws) + rng.random(draws)) / draws * 0.999999, (rng.random(draws) - 0.5) * STEP
        # Paths of the sum of jumps on a fine grid of ln(practice), and how far each has been below its start.
        self.fine = 0.01
        shape = int((1 + np.log(longest)) / self.fine) + 1, draws
        up, lost = (JUMP * rng.standard_gamma(np.maximum(k, 1e-9)) * (k > 0) for k in (rng.poisson(RATE * p * self.fine, shape) for p in (1 - DOWN, DOWN)))
        self.path = np.concatenate([np.zeros((1, draws)), np.cumsum(up - lost, 0)]).astype(np.float32)
        self.rise = self.path - np.minimum.accumulate(self.path, 0)
        self.wait, self.part = rng.exponential(1 / start, draws), rng.random(draws)

    def record(self, skill, practice, pay, noise):
        """Mean pay `pay` with standard error `noise`, seen at `practice` episodes of the skill's own practice."""
        events = self.fastest * (clock(practice) - clock(self.practice[skill]))
        weight = np.exp(-events)
        term = np.append(self.belief[skill], self.rest[skill])
        belief = term * weight
        for k in range(1, 6 + int(events + 6 * np.sqrt(events))):
            term = term @ self.move
            weight *= events / k
            belief = belief + weight * term
        level = np.append(self.level, 0.0)
        sd = np.sqrt((WOBBLE * level) ** 2 + (noise / self.spread) ** 2 + RESOLUTION**2 + (0.3 * STEP * np.hypot(level, UNIT)) ** 2)
        fit = -0.5 * (((pay - self.floor) / self.spread - level) / sd) ** 2 - np.log(sd)
        belief = belief * (np.exp(fit - fit.max()) + 1e-6)  # a little misfit, so that one odd row cannot rule out every level
        belief /= belief.sum()
        self.belief[skill], self.rest[skill], self.practice[skill] = belief[:-1], belief[-1], practice

    def later(self, skill, more):
        """Draws (draw, len(more)) of the pay level after `more` further episodes of practice."""
        n, more = self.practice[skill], np.asarray(more, dtype=float)
        node = np.searchsorted(np.cumsum(np.append(self.belief[skill], self.rest[skill])), self.pick)
        resting = node >= len(GRID)
        passed = np.maximum((clock(n + more) - clock(n))[:, None] - self.wait * resting, 0) / self.fine
        at = np.minimum((passed + self.part).astype(int), len(self.path) - 1)  # rounded at random, right on average
        at[passed == 0] = 0
        now = np.append(GRID, 0.0)[np.minimum(node, len(GRID))]
        now = (now + self.jitter * (now != 0)).astype(np.float32)
        # Losing stops at zero (or at a level already below it): a path held up at its floor.
        draw = np.arange(len(now))
        z = np.maximum(now + self.path[at, draw], np.minimum(now, 0) + self.rise[at, draw])
        return (self.floor + self.spread * UNIT * np.sinh(np.minimum(z, 20))).T
