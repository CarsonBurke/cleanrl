"""Does PracticeLaw do what was scored, is it free of units, and what does it cost?

mlq submit --name practice_law_check --max-parallel-runs 12 --cpus 1 --cwd "$PWD" -- .venv/bin/python benchmarks/practice_law/check.py
"""
import time
import warnings

import laws
import numpy as np
from compare import CASES, FOLDER, score, settings
from judge import mean_by_family
from practice_law import DOWN, JUMP, RATE, START, UNIT, WOBBLE, PracticeLaw

warnings.simplefilter("ignore")
EVERY = np.ones(len(CASES), bool)


def by_class(past, lnr, size, rng):
    law = PracticeLaw(0.0, 1.0, draws=size, seed=int(rng.integers(1 << 30)))
    for n, gain, se in zip(*past):
        law.record(0, n, gain, se)
    n = law.practice[0]
    return law.later(0, n * np.expm1(lnr)), WOBBLE


def pad(s):
    out = np.full((4, 5), np.nan)
    out[: len(s) - 1], out[3] = s[:-1], s[-1]
    return out


def whole(name, table):
    each = [mean_by_family(np.nanmean(table[..., k], 1), EVERY)[1] * (1, 100)[k] for k in (0, 1)]
    print(f"{name:34s} log {each[0].mean():.2f}  CRPS {each[1].mean():.1f}")
    return each


def main():
    constants = dict(start=START, unit=UNIT, rate=RATE, jump=JUMP, down=DOWN, wobble=WOBBLE, clock="episode")
    table, sets = np.load(FOLDER / "score_jumps_staged.npy"), settings("jumps_staged")
    print("== in-sample scores on all runs (not held out)")
    whole("the law as scored", table[:, sets.index(constants)])
    whole("the class", np.array([pad(score(c, by_class, {})) for c in CASES]))

    rows = [(n, 40 * n**0.7, 25.0) for n in range(1, 61)]
    a, b = PracticeLaw(0, 20.0), PracticeLaw(-300.0, 140.0)
    for n, pay, noise in rows:
        a.record(0, n, pay, noise), b.record(0, n, 7 * pay - 300, 7 * noise)
    more = np.linspace(0, 940, 25)[1:]
    x, y = a.later(0, more), b.later(0, more)
    print("\nother units of pay: largest relative difference", f"{np.abs((y + 300) / 7 / x - 1).max():.1e}")
    means = [law.later(0, more).mean() for law in map(refill(rows), range(2, 32))]
    print(f"mean over the rest with 2,048 draws, 30 seeds: {np.mean(means):.0f} +- {np.std(means):.0f} ({100 * np.std(means) / np.mean(means):.1f}%), present {rows[-1][1]:.0f}")

    silent = []
    for k in (1, 3, 10, 30, 100):
        law = PracticeLaw(0, 1.0, draws=20000)
        for n in range(1, k + 1):
            law.record(0, n, 0.0, 1.0)
        best = law.later(0, np.linspace(0, 1000 - k, 40)[1:]).max(1)
        silent.append((round((best > 10).mean(), 2), round((best > 30).mean(), 2)))
    print("chance to pass 10 (30) spreads within 1,000 after 1, 3, 10, 30, 100 silent practices", silent)
    law = PracticeLaw(0, 1.0, draws=20000)
    best = law.later(0, np.arange(1.0, 1001)[::25]).max(1)
    print("never practised:", (best > 10).mean().round(2), (best > 30).mean().round(2))

    law, rng = PracticeLaw(0.0, 20.0, skills=35), np.random.default_rng(0)
    for n in range(1, 31):
        for k in range(35):
            law.record(k, n, k * n**0.5 + 20 * rng.standard_normal(), 20.0)
    took = []
    for _ in range(50):
        began = time.perf_counter()
        law.record(3, law.practice[3] + 1, 100.0, 20.0)
        value = [law.later(k, more).mean() for k in range(35)]
        took.append(1000 * (time.perf_counter() - began))
    began = time.perf_counter()
    PracticeLaw(0.0, 20.0, skills=35)
    print(f"one record and 35 skills x 2,048 draws x 24 times: median {np.median(took):.1f} ms, worst {max(took):.1f} ms on one core; building the class once {1000 * (time.perf_counter() - began):.0f} ms", len(value))


def refill(rows):
    def make(seed):
        law = PracticeLaw(0, 20.0, seed=seed)
        for row in rows:
            law.record(0, *row)
        return law

    return make


if __name__ == "__main__":
    main()
