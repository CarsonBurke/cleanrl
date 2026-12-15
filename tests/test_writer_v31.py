import numpy as np

from cleanrl.weight_belief.evolved_writer_hc_v31 import CANDIDATES, EPISODES, MONITORS, trial_fitness


def test_final_only_and_pair_layout():
    scores = np.full((EPISODES, 2*CANDIDATES + MONITORS + 2), np.nan)
    expected = np.arange(2*CANDIDATES).reshape(2, CANDIDATES)
    scores[-1, :2*CANDIDATES] = expected.flatten()
    np.testing.assert_array_equal(trial_fitness(scores), expected)
    scores[:-1] = 1e10
    scores[-1, 2*CANDIDATES:] = -1e10
    np.testing.assert_array_equal(trial_fitness(scores), expected)
