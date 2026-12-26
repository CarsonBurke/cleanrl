"""The timetable of td7_practice_stack_v3's held arms against the law of RECORDING.md."""

import numpy as np

from cleanrl.td7.fast.td7_practice_stack_v3 import KIN, UNIT, Holds


def lengths(table):
    hold, base = table["stop"] - table["start"], table["start"][1:] - table["stop"][:-1]
    return hold[:-1] // UNIT, base // UNIT  # the last hold is kept back: that it is the last depends on its length


def test_after_n_units_a_hold_is_dropped_with_chance_one_in_n_plus_one():
    tables = [Holds(np.random.default_rng(s), 18, 26000, 200_000_000).table for s in range(8)]
    for kind in zip(*map(lengths, tables)):
        units = np.concatenate(kind)
        assert units.min() == 1
        for n in (1, 2, 3, 4, 7, 15, 31, 100):
            tried = (units >= n).sum()
            dropped, chance = (units == n).sum(), 1 / (n + 1)
            assert abs(dropped - tried * chance) < 4 * np.sqrt(tried * chance * (1 - chance)), (n, dropped, tried)
            assert abs((units >= n).mean() - 1 / n) < 4 * np.sqrt(1 / n / len(units))


def test_half_of_the_holds_vary_an_earlier_one_picked_evenly():
    holds = Holds(np.random.default_rng(5), 18, 26000, 10_000_000)
    t, i = holds.table, np.arange(len(holds.w))
    parent, varied = t["parent"], t["parent"] >= 0
    assert parent[0] == -1 and (parent < i).all()
    assert abs(varied[1:].mean() - 0.5) < 4 * 0.5 / np.sqrt(len(i))
    place = (parent[varied] + 0.5) / i[varied]  # evenly over the earlier ones: uniform on (0, 1)
    assert abs(place.mean() - 0.5) < 4 * np.sqrt(1 / 12 / varied.sum())
    np.testing.assert_allclose(np.linalg.norm(holds.w, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose((holds.w[varied] * holds.w[parent[varied]]).sum(1), t["cosine"][varied], atol=1e-6)
    assert abs(np.median(t["cosine"][varied]) - KIN) < 0.02 and t["cosine"][varied].min() > 0.6
    fresh = holds.w[~varied]
    assert np.abs(fresh.mean(0)).max() < 4 / np.sqrt(18 * len(fresh)) and np.abs((fresh**2).mean(0) - 1 / 18).max() < 0.01
    for j in np.flatnonzero(varied)[:200]:
        chain = [parent[j]]
        while parent[chain[-1]] >= 0:
            chain.append(parent[chain[-1]])
        assert t["root"][j] == chain[-1] and t["line"][j] == sum(t["stop"][c] - t["start"][c] for c in chain)


def test_a_step_is_in_the_hold_the_table_says():
    holds = Holds(np.random.default_rng(1), 18, 26000, 500001)
    at = holds.at(np.arange(500001))
    assert holds.start[0] == 26000 and (at[:26000] == -1).all()
    for i, (a, b) in enumerate(zip(holds.start, holds.stop)):
        assert (at[a:b] == i).all() and at[a - 1] == -1 and (b > 500000 or at[b] == -1)
