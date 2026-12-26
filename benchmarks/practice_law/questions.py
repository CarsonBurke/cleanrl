"""Take-off after silence, the upper tail, and what each law says about silent skills.

mlq submit --name practice_law_questions --max-parallel-runs 12 --cpus 1 --cwd "$PWD" -- .venv/bin/python benchmarks/practice_law/questions.py
"""
import warnings

import laws
import numpy as np
from compare import CASES, FOLDER, LAWS, settings
from judge import mean_by_family

warnings.simplefilter("ignore")


def courses():
    runs = np.load(FOLDER / "curves.npz")
    for key in runs.files:
        n, y = runs[key]
        gain = (y - y[:50].mean()) / y[:50].std()
        at = np.geomspace(max(n[99], 0.003 * n[-1]), 0.95 * n[-1], 60)
        yield key.split("|")[0], at, np.array([gain[(n > 0.93 * a) & (n < 1.07 * a)].mean() for a in at])


def silence():
    print("== take-off after silence: first time the level passes a bar (in unpractised spreads). Rate per unit of ln practice while silent.")
    for bar in (3, 10, 30):
        events, exposure, spans = [], [], []
        for _, at, level in courses():
            level = np.where(np.isfinite(level), level, -np.inf)
            t = np.log(at / at[0])
            hit = np.argmax(level > bar) if (level > bar).any() else None
            if hit == 0:
                continue
            events.append(hit is not None), exposure.append(t[hit] if hit is not None else t[-1])
        events, exposure = np.array(events, float), np.array(exposure)
        rate = events.sum() / exposure.sum()
        rng = np.random.default_rng(0)
        b = rng.integers(len(events), size=(4000, len(events)))
        lo, hi = np.quantile(events[b].sum(1) / exposure[b].sum(1), [0.05, 0.95])
        for a, z in ((0, 1), (1, 2), (2, 3), (3, 9)):
            time = np.clip(exposure - a, 0, z - a).sum()
            spans.append(f"{(events * (exposure > a) * (exposure <= z)).sum():.0f}/{time:.1f}={(events * (exposure > a) * (exposure <= z)).sum() / max(time, 1e-9):.2f}")
        print(f"bar {bar:2d}: {len(events)} runs silent at first look, {events.sum():.0f} took off, rate {rate:.2f} [{lo:.2f} {hi:.2f}]",
              "chance by x2 x4 x10:", (1 - np.array([2, 4, 10.0]) ** -rate).round(2), "| rate in ln-practice 0-1, 1-2, 2-3, 3+ of silence:", " ".join(spans))


def tails():
    print("\n== recorded (later / present) gain, present gain above 3 spreads, one start per factor of 2 in practice")
    for factor in (2, 4, 10):
        ratios, owner = [], []
        for i, (_, at, level) in enumerate(courses()):
            for a in np.geomspace(at[0], at[-1] / factor, 40)[:: max(1, int(40 * np.log(2) / max(np.log(at[-1] / factor / at[0]), 0.1)))]:
                now, later = np.interp(np.log([a, a * factor]), np.log(at), level)
                if now > 3:
                    ratios.append(later / now), owner.append(i)
        r = np.array(ratios)
        top = np.sort(r)[::-1][: max(len(r) // 10, 5)]
        print(f"x{factor}: {len(r)} from {len(set(owner))} runs, mean {r.mean():.2f}, quantiles .05 .5 .95 1", np.quantile(r, [0.05, 0.5, 0.95, 1]).round(2),
              f"tail index from the top tenth {1 / np.log(top[:-1] / top[-1]).mean():.1f}, sd of ln {np.log(np.maximum(r, 0.05)).std():.2f}")


def fitted(name):
    """Constants chosen by log score on all runs."""
    table = np.load(FOLDER / f"score_{name}.npy")
    return settings(name)[np.argmax(mean_by_family(np.nanmean(table[..., 0], 2), np.ones(len(CASES), bool))[0])]


def call(name, past, lnr, size, rng):
    fn = getattr(laws, name.split("_")[0] if name.startswith(("walk", "jumps")) else name)
    return fn(past, lnr, size, rng, **fitted(name))[0]


def by_law():
    life, silent, size = 1000, (1, 3, 10, 30, 100), 20000
    print(f"\n== chance that a skill silent for {silent} practices still passes 10 (30) spreads within {life}; then a skill at 30 spreads after 100 practices:")
    print("   mean gain per episode left / 30, share of it in the top 1% of draws, relative standard error of the mean with 2,048 draws")
    for name in LAWS:
        rng, low, high = np.random.default_rng(0), [], []
        for k in silent:
            past = laws.Past(np.arange(1.0, k + 1), np.zeros(k), np.ones(k))
            best = call(name, past, np.linspace(0, np.log(life / k), 13)[1:], size, rng).max(1)
            low.append((best > 10).mean()), high.append((best > 30).mean())
        n = np.arange(1.0, 101)
        past = laws.Past(n, 30 * (n / 100) ** 0.7, np.ones(100))
        times = np.linspace(100, life, 25)[1:]
        mean = np.sort(call(name, past, np.log(times / 100), size, rng).mean(1)) / 30
        print(f"{name:15s} {np.round(low, 2)} ({np.round(high, 2)}) | {mean.mean():.2f} {mean[-size // 100:].sum() / mean.sum():.2f} {mean.std() / mean.mean() / 2048**0.5:.3f}")


if __name__ == "__main__":
    silence(), tails(), by_law()
