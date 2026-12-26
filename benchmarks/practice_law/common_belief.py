"""What 35 skills have in common, inferred within one life: how many change at all, how many of those pay, and how far practice is shared.

Three unknowns, each uniform on [0, 1] beforehand:
    a  share of skills that are live; the others are dead: they rest for ever
    b  share of live skills that pay; the pay of the others rests, or falls by the law's losing jumps alone
    s  practice of a skill = its own + s times that of all others
A live skill rests until it starts, by PracticeLaw; from then on its movement and its pay jump apart. The pay skill is live and paying for certain.

Given s the skills are independent. Given s and the time of its start, so are a skill's movement and pay: a skill is a mixture over a few start times.
Given s the evidence is a polynomial in a and in b of degree < number of skills, so that Gauss nodes integrate both exactly. RESULTS.md has the checks.
"""
import numpy as np
from practice_law import DOWN, JUMP, RATE, RESOLUTION, START, UNIT, WOBBLE, PracticeLaw, jump_kernel
from practice_law import clock as ln_clock

FINE = 0.01  # tick of ln(practice)
STEP = 0.05
UP = np.arange(211) * STEP  # z of what grows; what falls lives on -UP
LEVEL = UNIT * np.sinh(UP)
TICKS = 11  # powers of two of a tick


def _powers(kernel, rate):
    """For a course that jumps by `kernel` at `rate`: its generator per tick, transition matrices over 1, 2, 4, ... ticks, and the levels of one
    that started at zero 0, 1, 2, ... ticks ago."""
    generator = (kernel - np.eye(len(kernel))) * (rate * FINE)
    step, term = np.eye(len(kernel)), np.eye(len(kernel))
    for k in range(1, 8):
        term = term @ generator / k
        step = step + term
    out = [step]
    for _ in range(TICKS - 1):
        out.append(out[-1] @ out[-1])
    young = np.zeros((1300, len(kernel)))
    young[0, 0] = 1
    for t in range(1, len(young)):
        young[t] = young[t - 1] @ step
    return generator, out, young


def _nodes(count):
    x, w = np.polynomial.legendre.leggauss(count)
    return (x + 1) / 2, w / 2


def clock(practice):
    """Ticks of ln(practice), not rounded: late in a life an episode is a fraction of one, and rounding would forbid jumps in some."""
    return ln_clock(practice) / FINE


def _log_sum(x, axis=0):
    top = x.max(axis, keepdims=True)
    return np.log(np.exp(x - top).sum(axis)) + top.squeeze(axis)


class Started:
    """What one skill looks like if it has started, for each of a few start times (first axis) and each s."""

    __slots__ = ("moves", "pays", "sinks", "with_pay", "without")

    def __init__(self, moves, pays, sinks, with_pay, without):
        self.moves, self.pays, self.sinks = moves, pays, sinks  # (time, s, z): levels of movement, of pay if it pays, of pay if it does not
        self.with_pay, self.without = with_pay, without  # (time, s): log chance of that start and of all that was seen since, given live

    def __add__(self, other):
        return Started(*(np.concatenate([getattr(self, k), getattr(other, k)]) for k in self.__slots__))

    def merge(self, limit):
        """Join neighbours in time where least is lost, until `limit` start times are left."""
        while len(self.with_pay) > limit:
            each = np.logaddexp(self.with_pay, self.without)
            share = np.exp(each - _log_sum(each))
            i = int(np.argmin((share[:-1] * share[1:] / (share[:-1] + share[1:] + 1e-300)).sum(1)))
            for name, log in (("moves", each), ("pays", self.with_pay), ("sinks", self.without)):
                first = 1 / (1 + np.exp(np.clip(log[i + 1] - log[i], -700, 700)))[:, None]
                x = getattr(self, name)
                x[i] = first * x[i] + (1 - first) * x[i + 1]
                setattr(self, name, np.delete(x, i + 1, 0))
            for name in ("with_pay", "without"):
                x = getattr(self, name)
                x[i] = np.logaddexp(x[i], x[i + 1])
                setattr(self, name, np.delete(x, i + 1, 0))


class CommonBelief:
    """record() after a practice, later() for draws of pay, common() to look at a, b, s.

    floor, spread: mean and sd of unpractised episodes' pay, one number or one per skill. Movement comes in unpractised spreads already.
    The last skill is the pay skill. sharing: fix s at these nodes instead of inferring it (for tests).
    """

    GROWS, FALLS = 0, 1

    def __init__(self, floor, spread, skills=35, draws=2048, seed=1, share_nodes=40, sharing=None, start=START, start_times=8):
        self.floor, self.spread = np.broadcast_to(floor, skills).astype(float), np.broadcast_to(spread, skills).astype(float)
        self.skills, self.start, self.start_times = skills, start * FINE, start_times  # hazard per tick
        x, w = _nodes(skills // 2 + 1)
        self.a, self.b, self.w_ab = np.repeat(x, len(x)), np.tile(x, len(x)), np.outer(w, w).ravel()
        u, w = _nodes(share_nodes)
        self.s, self.w_s = (u**2, 2 * u * w) if sharing is None else (np.atleast_1d(sharing).astype(float), np.ones(np.size(sharing)) / np.size(sharing))
        law = PracticeLaw(0.0, 1.0, draws=draws, seed=seed)
        self.path, self.rise = law.path, law.rise
        rng = np.random.default_rng([seed, 1])
        count = rng.poisson(RATE * DOWN * FINE, (len(self.path) - 1, draws))
        loss = JUMP * rng.standard_gamma(np.maximum(count, 1e-9)) * (count > 0)
        self.fall = np.concatenate([np.zeros((1, draws)), -np.cumsum(loss, 0)]).astype(np.float32)
        self.jitter = ((rng.random(draws) - 0.5) * STEP).astype(np.float32)
        self.pick = [(rng.permutation(draws) + rng.random(draws)) / draws * 0.999999 for _ in range(3)]  # unknowns, kind of skill, level
        self.part, self.wait = rng.random(draws), rng.exponential(1 / self.start, draws)
        self.step = _powers(jump_kernel(JUMP, DOWN, UP), RATE), _powers(jump_kernel(JUMP, 0.0, UP), RATE * DOWN)

        self.own, self.total = np.zeros(skills), 0.0
        self.seen = np.zeros((skills, len(self.s)))  # tick of the last look
        self.still = np.zeros(skills)  # log likelihood of all that was seen, if the skill never left rest
        self.started = [None] * skills
        self._joint = None

    # -- what an episode shows
    @staticmethod
    def _fit(seen, episodes):
        """Likelihood of a mean over `episodes`, in spreads, at the levels -LEVEL and LEVEL, up to one factor. The same tolerance of odd rows as in PracticeLaw."""
        sd = np.sqrt((WOBBLE * LEVEL) ** 2 + 1 / episodes + RESOLUTION**2 + (0.3 * STEP * np.hypot(LEVEL, UNIT)) ** 2 * (UP > 0))
        ll = np.stack([-0.5 * ((seen + LEVEL) / sd) ** 2, -0.5 * ((seen - LEVEL) / sd) ** 2]) - np.log(sd)
        return np.exp(ll - ll.max()) + 1e-6

    def _pass(self, belief, ticks, kind):
        """(time, s, z) after `ticks` more, one number per s."""
        generator, steps, _ = self.step[kind]
        shape, belief = belief.shape, belief.reshape(-1, len(UP)).copy()
        whole = np.tile(ticks.astype(int), shape[0])
        part = np.tile(ticks - ticks.astype(int), shape[0])[:, None]
        for bit, step in enumerate(steps):
            on = (whole >> bit) & 1 == 1
            if on.any():
                belief[on] = belief[on] @ step
        change = part * (belief @ generator)
        belief += change + 0.5 * part * (change @ generator)
        return belief.reshape(shape)

    def _young(self, ticks, kind):
        young = self.step[kind][2]
        low = np.minimum(ticks.astype(int), len(young) - 2)
        part = (ticks - low)[..., None]
        return (1 - part) * young[low] + part * young[low + 1]

    def _starts(self, before, ticks, still):
        """Starts since the last look, at one moment if little time has passed, else at six."""
        x, w = _nodes(6 if ticks.max() > 10 else 1)
        chance = w[:, None] * np.exp(-self.start * ticks * x[:, None])
        chance = chance / chance.sum(0) * -np.expm1(-self.start * ticks)
        log = np.log(chance + 1e-300) - self.start * before + still
        age = ticks * (1 - x[:, None])
        grown = self._young(age, self.GROWS)
        return Started(grown, grown.copy(), self._young(age, self.FALLS), log, log.copy())

    def record(self, skill, movement, pay, episodes=1.0):
        """Mean movement (signed, in unpractised spreads; nan if there is none) and mean pay of the last `episodes` episodes, all of this skill."""
        self.own[skill] += episodes
        self.total += episodes
        now, before = clock(self.own[skill] + self.s * (self.total - self.own[skill])), self.seen[skill].copy()
        ticks, self.seen[skill] = now - before, now
        new, old = self._starts(before, ticks, self.still[skill]), self.started[skill]
        if old is not None:
            old.moves, old.pays, old.sinks = self._pass(old.moves, ticks, self.GROWS), self._pass(old.pays, ticks, self.GROWS), self._pass(old.sinks, ticks, self.FALLS)
            new = old + new
        fit = self._fit((pay - self.floor[skill]) / self.spread[skill], episodes)
        looks = [("pays", fit[1], ("with_pay",)), ("sinks", fit[0], ("without",))]
        self.still[skill] += np.log(fit[1, 0])
        if np.isfinite(movement):
            fit = self._fit(movement, episodes)
            looks.append(("moves", fit[1], ("with_pay", "without")))
            self.still[skill] += np.log(fit[1, 0])
        for name, fit, logs in looks:
            level = getattr(new, name)
            level *= fit
            total = level.sum(2)
            level /= total[..., None]
            for log in logs:
                getattr(new, log)[...] += np.log(total)
        new.merge(self.start_times)
        self.started[skill] = new
        self._joint = None

    # -- what the skills have in common
    def _infer(self):
        """Weights over (s, a and b), and for each skill and s the likelihood of dead, live without pay, live and paying."""
        if self._joint is None:
            kinds = np.empty((self.skills, len(self.s), 3))
            for k, started in enumerate(self.started):
                rest = self.still[k] - self.start * self.seen[k]
                kinds[k, :, 0], kinds[k, :, 1:] = self.still[k], rest[:, None]
                if started is not None:
                    kinds[k, :, 1] = np.logaddexp(rest, _log_sum(started.without))
                    kinds[k, :, 2] = np.logaddexp(rest, _log_sum(started.with_pay))
            top = kinds.max(-1, keepdims=True)
            self.kinds = np.exp(kinds - top)
            mix = np.stack([1 - self.a, self.a * (1 - self.b), self.a * self.b])
            each = np.log(self.kinds[:-1] @ mix).sum(0) + top[:-1, :, 0].sum(0)[:, None] + kinds[-1, :, 2][:, None]
            joint = np.exp(each - each.max()) * self.w_ab * self.w_s[:, None]
            self._joint, self.mix = joint / joint.sum(), mix
            cell = np.searchsorted(np.cumsum(self._joint), self.pick[0])
            self.at_s, self.at_ab = np.divmod(np.minimum(cell, self._joint.size - 1), len(self.a))
        return self._joint

    def _chances(self):
        """Chance of (s, dead / live without pay / live and paying) for each skill."""
        joint = self._infer()
        share = self.kinds[:, :, :, None] * self.mix
        chance = (share / share.sum(2, keepdims=True) * joint[:, None]).sum(3)
        chance[-1] = np.outer(joint.sum(1), [0, 0, 1])
        return chance

    def common(self):
        """Posterior means, sds and correlations of (a, b, s), and the chance of each skill to be live and to pay."""
        joint = self._infer()
        x = np.stack([np.broadcast_to(v, joint.shape).ravel() for v in (self.a, self.b, self.s[:, None])])
        mean = x @ joint.ravel()
        cov = (x - mean[:, None]) * joint.ravel() @ (x - mean[:, None]).T
        sd = np.sqrt(np.maximum(np.diag(cov), 1e-18))
        chance = self._chances().sum(1)
        return dict(mean=mean, sd=sd, corr=cov / np.outer(sd, sd), live=chance[:, 1:].sum(1), pays=chance[:, 2])

    def _pay_level(self, skill, pays):
        """(s, z and last rest): pay level at the last look, given s and live with or without pay. Without pay the level is minus UP."""
        rest, started = self.still[skill] - self.start * self.seen[skill], self.started[skill]
        if started is None:
            return np.eye(len(UP) + 1)[np.full(len(self.s), -1)]
        log, level = (started.with_pay, started.pays) if pays else (started.without, started.sinks)
        top = np.maximum(log.max(0), rest)
        out = np.concatenate([(np.exp(log - top)[..., None] * level).sum(0), np.exp(rest - top)[:, None]], 1)
        return out / out.sum(1, keepdims=True)

    def state(self, skill):
        """The belief about one skill as states of the law, a and b integrated out. The four chances add up to 1 over everything.

        s (S,): nodes of sharing.  own, others: episodes of practice so far.  seen (S,): its clock 1 + ln(own + s others) at its last episode.
        dead (S,): rests for ever.
        resting (S, 2): live, not started; without pay, paying. The clock is all it has: it starts by clock t with chance 1 - exp(-START (t - seen)).
        sinking (S, Z): started, does not pay; pay is at floor - spread UNIT sinh(z).
        paying (S, Z): started and pays; pay is at floor + spread UNIT sinh(z).  z (Z,): the levels."""
        chance = self._chances()[skill]
        sinks, pays = (self._pay_level(skill, p) * chance[:, k, None] for k, p in ((1, False), (2, True)))
        return dict(s=self.s, own=self.own[skill], others=self.total - self.own[skill], seen=self.seen[skill] * FINE, dead=chance[:, 0],
                    resting=np.stack([sinks[:, -1], pays[:, -1]], 1), sinking=sinks[:, :-1], paying=pays[:, :-1], z=UP)

    def later(self, skill, more, elsewhere=0.0):
        """Draws (draw, len(more)) of the pay level after `more` further episodes of this skill, and `elsewhere` episodes of others (one number or one each).

        Draw i has the same a, b, s, and the same luck, for every skill: equal beliefs get equal values."""
        self._infer()
        more = np.atleast_1d(np.asarray(more, dtype=float))
        own = self.own[skill] + more[:, None]
        ticks = clock(own + self.s * (self.total - self.own[skill] + np.broadcast_to(elsewhere, more.shape)[:, None])) - self.seen[skill]
        if skill == self.skills - 1:
            kind = np.full(len(self.at_s), 2)
        else:
            chance = np.cumsum(self.kinds[skill][self.at_s] * self.mix[:, self.at_ab].T, 1)
            kind = (self.pick[1][:, None] * chance[:, -1:] > chance[:, :2]).sum(1)
        out = np.zeros((len(self.at_s), len(more)), dtype=np.float32)
        for which in (1, 2):
            draw = np.flatnonzero(kind == which)
            if len(draw) == 0:
                continue
            s = self.at_s[draw]
            cdf = np.cumsum(self._pay_level(skill, which == 2), 1)
            cdf = cdf / cdf[:, -1:] + np.arange(len(self.s))[:, None]
            node = np.searchsorted(cdf.ravel(), self.pick[2][draw] + s) - s * cdf.shape[1]
            now = np.append(UP, 0.0)[np.clip(node, 0, len(UP))].astype(np.float32)
            now = np.maximum(now + self.jitter[draw] * (now > 0), 0)
            passed = np.maximum(ticks[:, s] - self.wait[draw] * (node >= len(UP)), 0)
            at = np.minimum((passed + self.part[draw]).astype(int), len(self.path) - 1)  # rounded at random, right on average
            at[passed == 0] = 0
            z = np.maximum(now + self.path[at, draw], self.rise[at, draw]) if which == 2 else self.fall[at, draw] - now
            out[draw] = (UNIT * np.sinh(np.clip(z, -20, 20))).T
        return self.floor[skill] + self.spread[skill] * out
