import numpy as np
from cleanrl.shared.writer_progress import progress


def test_adjacent_changes_and_paired_uncertainty():
    rows = np.array([[1, 9], [4, 12], [2, 6], [8, 10], [5, 7]], dtype=float)
    for native, group in ((False, "short64"), (True, "native1000")):
        metrics = progress(rows, native=native)
        for i, diff in enumerate([3, -4, 5, -3], 2):
            assert metrics[f"{group}/ep_{i}_minus_previous"] == diff
            if not native:
                assert metrics[f"adaptation/episode_{i}_minus_previous"] == diff
        assert metrics[f"{group}/ep_2_minus_previous_se"] == 0
        np.testing.assert_allclose(metrics[f"{group}/ep_3_minus_previous_se"], 2)
        assert metrics[f"{group}/last_minus_first"] == 1
