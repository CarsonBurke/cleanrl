"""Candidate laws for the rest of a course of practice, given its start.

A law is `law(past, lnr, size, rng, **constants) -> (gain, wobble)`.
past: Past(n, gain, se): practice, mean pay above unpractised pay in units of the unpractised spread, and its standard error.
lnr:  increasing ln(later practice / practice so far).
gain: (size, len(lnr)) draws of later gain; wobble: relative sd of the pay around it.
"""
from collections import namedtuple

import numpy as np
from practice_law import GRID, RESOLUTION, STEP, ZERO, jump_kernel

Past = namedtuple("Past", "n gain se")


def spread(gain, se, wobble):
    return np.sqrt((wobble * gain) ** 2 + se**2 + RESOLUTION**2)


def present(past, share=0.2):
    """Mean gain over the last `share` of practice, and slope against practice and ln practice over the last half."""
    late, half = past.n >= (1 - share) * past.n[-1], past.n >= 0.5 * past.n[-1]
    now = past.gain[late].mean()
    slopes = []
    for x in (past.n / past.n[-1], np.log(past.n / past.n[-1])):
        x, g = x[half], past.gain[half]
        slopes.append(((x - x.mean()) * (g - g.mean())).sum() / max(((x - x.mean()) ** 2).sum(), 1e-9) if half.sum() > 1 else 0.0)
    return now, slopes


def _walk(size, lnr, rng):
    return (rng.standard_normal((size, len(lnr))) * np.sqrt(np.diff(lnr, prepend=0.0))).cumsum(1)


# -- dumb baselines -------------------------------------------------------------------------------------------------------------
def stay(past, lnr, size, rng, sd, unit, wobble):
    now, _ = present(past)
    return now + sd * np.hypot(now, unit) * _walk(size, lnr, rng), wobble


def slope(past, lnr, size, rng, sd, unit, wobble):
    now, (rate, _) = present(past)
    return now + rate * np.expm1(lnr) + sd * np.hypot(now, unit) * _walk(size, lnr, rng), wobble


def log_slope(past, lnr, size, rng, sd, unit, wobble):
    now, (_, rate) = present(past)
    return now + rate * lnr + sd * np.hypot(now, unit) * _walk(size, lnr, rng), wobble


# -- Gaussian processes of z = asinh(gain / unit) in ln(practice), by Kalman filter -----------------------------------------------
def _kalman(past, unit, wobble, step, mean, cov):
    z, sd = np.arcsinh(past.gain / unit), spread(past.gain, past.se, wobble) / np.hypot(past.gain, unit)
    t, evidence = np.log(past.n), -np.log(np.hypot(past.gain, unit)).sum()
    for i in range(len(z)):
        F, Q = step(t[i] - t[i - 1] if i else 1.0)
        mean, cov = F @ mean, F @ cov @ F.T + Q
        var = cov[0, 0] + sd[i] ** 2
        evidence -= 0.5 * ((z[i] - mean[0]) ** 2 / var + np.log(var))
        gain = cov[:, 0] / var
        mean, cov = mean + gain * (z[i] - mean[0]), cov - np.outer(gain, cov[0])
    return mean, cov, evidence


def _forward(mean, cov, step, lnr, size, rng, unit, wobble):
    root = lambda m: np.linalg.cholesky(m + 1e-10 * np.eye(len(m)))  # noqa: E731
    x, out = mean + rng.standard_normal((size, len(mean))) @ root(cov).T, []
    for dt in np.diff(lnr, prepend=0.0):
        F, Q = step(dt)
        x = x @ F.T + rng.standard_normal(x.shape) @ root(Q).T
        out.append(unit * np.sinh(np.clip(x[:, 0], -20, 20)))
    return np.stack(out, 1), wobble


UNITS = (1.0, 3.0, 10.0, 30.0, 100.0)


def _units(unit):
    return UNITS if unit is None else (unit,)


def _any_unit(past, lnr, size, rng, wobble, step, mean, cov, units=UNITS):
    """The gain at which silence turns into growth is unknown within a factor of 100: weigh the units by their evidence. mean, step: of the unit."""
    fits = [_kalman(past, u, wobble, step, mean(u), cov) for u in units]
    w = np.exp(np.array([f[2] for f in fits]) - max(f[2] for f in fits))
    counts = rng.multinomial(size, w / w.sum())
    parts = [_forward(m, c, step, lnr, k, rng, u, wobble)[0] for u, (m, c, _), k in zip(units, fits, counts) if k]
    return rng.permutation(np.concatenate(parts)), wobble


def walk(past, lnr, size, rng, unit, drift, sd, wobble):
    """ln gain is a random walk with drift in ln practice: growth as a power of practice, with noise."""
    step = lambda dt: (np.array([[1, drift * dt], [0, 1]]), np.diag([sd**2 * dt, 0]))  # noqa: E731
    return _any_unit(past, lnr, size, rng, wobble, step, lambda u: np.array([0.0, 1.0]), np.zeros((2, 2)), _units(unit))


def trend(past, lnr, size, rng, decay, sd, slope_sd, slope_mean, unit=None, wobble=0.2):
    """ln gain has its own slope, which is remembered for 1 / decay in ln practice."""

    def step(dt):
        k = np.exp(-decay * dt)
        F = np.array([[1, (1 - k) / decay, slope_mean * (dt - (1 - k) / decay)], [0, k, slope_mean * (1 - k)], [0, 0, 1]])
        q = slope_sd**2 * (1 - k * k)
        return F, np.array([[sd**2 * dt + q * dt**2 / 3, q * dt / 2, 0], [q * dt / 2, q, 0], [0, 0, 0]])

    return _any_unit(past, lnr, size, rng, wobble, step, lambda u: np.array([0.0, slope_mean, 1.0]), np.diag([0.0, slope_sd**2, 0.0]), _units(unit))


def ceiling_walk(past, lnr, size, rng, pull, top, top_sd, sd, unit=None, wobble=0.2):
    """ln gain is pulled to the skill's own unknown ceiling, whose prior is N(top, top_sd) in ln spreads: Gompertz growth."""

    def step(dt):
        k = np.exp(-pull * dt)
        return np.array([[k, 1 - k], [0, 1]]), np.diag([sd**2 * (1 - k * k) / (2 * pull), 0])

    return _any_unit(past, lnr, size, rng, wobble, step, lambda u: np.array([0.0, np.arcsinh(np.exp(top) / u)]), np.diag([0.0, top_sd**2]), _units(unit))


# -- jumps in ln(practice) --------------------------------------------------------------------------------------------------------
_kernels = {}


def _filter(past, unit, rate, K, wobble, start=None, clock="row"):
    """Posterior of z on GRID, and last of not having started, at the last row; and log evidence. start: hazard of leaving rest per unit of ln practice.

    clock "row": one unit of ln practice passes before the first row; "episode": practice is counted in episodes and begins at 1 / e of the first."""
    t, size = np.log(past.n), len(GRID)
    fastest = max(rate, start or 0)
    move = np.eye(size + 1)
    move[:size, :size] += (K - np.eye(size)) * rate / fastest
    p = np.zeros(size + 1)
    if start is None:
        p[ZERO] = 1
    else:
        p[-1] = 1
        move[-1, ZERO], move[-1, -1] = start / fastest, 1 - start / fastest
    pay, evidence = np.append(unit * np.sinh(GRID), 0.0), 0.0
    for i, dt in enumerate(np.diff(t, prepend=t[0] - 1 if clock == "row" else min(t[0], -1))):
        weight = np.exp(-fastest * dt)
        term, total = p, p * weight
        for k in range(1, 6 + int(fastest * dt + 6 * np.sqrt(fastest * dt))):
            term = term @ move
            weight *= fastest * dt / k
            total = total + weight * term
        sd = np.sqrt(spread(pay, past.se[i], wobble) ** 2 + (0.3 * STEP * np.hypot(pay, unit)) ** 2)
        ll = -0.5 * ((past.gain[i] - pay) / sd) ** 2 - np.log(sd)
        p = total * (np.exp(ll - ll.max()) + 1e-6)  # a little misfit, so that one odd row cannot rule out every level
        evidence += np.log(p.sum()) + ll.max()
        p /= p.sum()
    return p, evidence


def jumps(past, lnr, size, rng, rate, jump, wobble, unit=None, down=0.0, alike=None, room=None, start=None, clock="row"):
    """z rests, and moves by exponential jumps that come at a constant rate in ln practice.

    unit None: unknown, as in `walk`. alike: each skill has its own rate, Gamma with this shape and mean `rate`; None: all have the same.
    room: a ceiling an Exp(room) step of z above the present level. With that prior on ceilings what is left never depends on the level reached.
    What a stall says about being at the ceiling is left out.
    start, clock: see _filter."""
    key = (jump, down)
    if key not in _kernels:
        _kernels[key] = jump_kernel(jump, down)
    rates, prior = np.array([rate]), np.zeros(1)
    if alike:
        rates = rate * np.array([0.02, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0])
        prior = alike * np.log(rates) - alike * rates / rate + np.log(np.gradient(np.log(rates)))  # Gamma density per ln rate, times the bin
    fits = [(u, r, *_filter(past, u, r, _kernels[key], wobble, start, clock), q) for u in _units(unit) for r, q in zip(rates, prior)]
    w = np.array([f[3] + f[4] for f in fits])
    counts = rng.multinomial(size, np.exp(w - w.max()) / np.exp(w - w.max()).sum())
    unit, rate = (np.repeat([f[k] for f in fits], counts) for k in (0, 1))
    at = np.concatenate([np.searchsorted(np.cumsum(f[2]), rng.random(k) * 0.999999) for f, k in zip(fits, counts)])
    z = np.append(GRID, 0.0)[at]
    waits = np.where(at == len(GRID), rng.exponential(1 / start, size), 0.0) if start else 0.0
    top = z + room * rng.exponential(size=size) if room else 20.0
    out = []
    for past_, now_ in zip(np.r_[0.0, lnr[:-1]], lnr):
        dt = np.maximum(now_ - np.maximum(waits, past_), 0) if start else np.full(size, now_ - past_)
        up = rng.poisson(rate * (1 - down) * dt)
        z = z + jump * rng.standard_gamma(np.maximum(up, 1e-9)) * (up > 0)
        if down:
            lost = rng.poisson(rate * down * dt)
            z = np.where(z > 0, np.maximum(z - jump * rng.standard_gamma(np.maximum(lost, 1e-9)) * (lost > 0), 0), z)
        out.append(unit * np.sinh(np.minimum(z, top)))
    return rng.permutation(np.stack(out, 1)), wobble


# -- curves with a ceiling, by weights on a grid of courses ------------------------------------------------------------------------
def _hill_shapes():
    h, m = np.meshgrid([0.5, 0.75, 1, 1.5, 2, 3, 4, 6], np.arange(-5, 7.01, 0.5), indexing="ij")
    h, m = h.ravel(), m.ravel()
    return m, lambda lnr: 1 / (1 + np.exp(np.clip(-h[:, None] * (lnr - m[:, None]), -60, 60)))


def _growth_shapes():
    """dx/dn = r x^p (1 - x/U), as x/U on a grid of p, time to the half-way point, and height at the first practice."""
    shapes, middle = [], []
    s = np.logspace(-4, 5, 1500)
    for p in (0.5, 1.0, 1.5):
        for x0 in np.exp([-8.0, -6.0, -4.0, -2.0]):
            y = np.linspace(np.log(x0), np.log(1 - 1e-4), 4000)  # time as a function of ln x: dn = dx / (x^p (1-x))
            x = np.exp(y)
            f = x ** (1 - p) / (1 - x)
            time = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(y))])
            half = np.interp(0.5, x, time)
            for m in np.arange(-5, 7.01, 0.5):
                shapes.append((np.log(time[1:] / half) + m, x[1:]))
                middle.append(m)
    return np.array(middle), lambda lnr: np.stack([np.interp(lnr, a, b) for a, b in shapes])


_shapes = {}
HEIGHT = np.arange(-1, 12.01, 0.25)
_cache = {}


def _curve(make, past, lnr, size, rng, wobble, top, top_sd, late):
    if make.__name__ not in _shapes:
        _shapes[make.__name__] = make()
    m, shape = _shapes[make.__name__]
    key = (make.__name__, wobble, past.n.tobytes(), past.gain.tobytes())
    if key not in _cache:
        _cache.clear()
        f = shape(np.log(past.n / past.n[-1])).astype(np.float32)
        ll = np.empty((len(f), len(HEIGHT)))
        for j, c in enumerate(np.exp(HEIGHT)):
            sd = spread(c * f, past.se, wobble)
            ll[:, j] = (-0.5 * ((past.gain - c * f) / sd) ** 2 - np.log(sd)).sum(1)
        _cache[key] = ll
    prior = -late * np.maximum(m, 0)[:, None] - 0.5 * ((HEIGHT - top) / top_sd) ** 2
    w = _cache[key] + prior
    w = np.exp(w - w.max()).ravel()
    pick = np.searchsorted(np.cumsum(w) / w.sum(), rng.random(size) * 0.999999)
    i, j = np.unravel_index(pick, prior.shape)
    return np.exp(HEIGHT[j])[:, None] * shape(lnr)[i], wobble


def hill(past, lnr, size, rng, wobble, top, top_sd, late):
    return _curve(_hill_shapes, past, lnr, size, rng, wobble, top, top_sd, late)


def self_feeding(past, lnr, size, rng, wobble, top, top_sd, late):
    return _curve(_growth_shapes, past, lnr, size, rng, wobble, top, top_sd, late)


# -- the present belief (PracticeBelief of td7_practice_value_v11), told pay only ---------------------------------------------------
def present_belief(past, lnr, size, rng, wobble, noise=0.25):
    """Change grows as practice^h, h uniform on 0, .2, ..., 1 and redrawn at rate 1 in ln practice; pay is change^p, p in 1, 1.5, 2."""
    growth, powers = np.linspace(0, 1, 6), np.array([1.0, 1.5, 2.0])
    h, p = (a.ravel() for a in np.meshgrid(growth, powers, indexing="ij"))
    x = (past.n / past.n[-1]) ** (h * p)[:, None]
    weight, scale = past.n / past.n[-1], np.abs(past.gain).max() + 1.0
    var = np.full(len(h), (noise * scale) ** 2)
    for _ in range(3):
        A = (weight * x * x).sum(1) / var + scale**-2.0
        mean = (weight * x * past.gain).sum(1) / var / A
        var = (4 * (noise * scale) ** 2 + (weight * (past.gain - mean[:, None] * x) ** 2).sum(1)) / (4 + weight.sum())
    ll = 0.5 * mean**2 * A - 0.5 * np.log(A) - 0.5 * weight.sum() * np.log(var) - 0.5 * (weight * past.gain**2).sum() / var
    w = np.exp(ll - ll.max())
    k = np.searchsorted(np.cumsum(w) / w.sum(), rng.random(size) * 0.999999)
    level = np.maximum(mean[k] + rng.standard_normal(size) / np.sqrt(A[k]), 0)
    renewed = np.concatenate([np.zeros((1, size)), np.cumsum(rng.exponential(size=(17, size)), 0)])
    later = np.concatenate([h[k][None], rng.choice(growth, (16, size))])
    spans = np.diff(np.minimum(renewed[:, None], lnr[:, None]), axis=0)
    return (level * np.exp(p[k] * (later[:, None] * spans).sum(0))).T, wobble
