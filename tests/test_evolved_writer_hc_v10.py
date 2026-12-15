import numpy as np
import torch

from cleanrl.weight_belief.evolved_writer_hc_v10 import GENES, episode_weights, select


def test_reverse_log_weights():
    w = episode_weights()
    assert w[0] > 0 and (np.diff(w, n=1) > 0).all() and (np.diff(w, n=2) > 0).all()
    np.testing.assert_allclose(w.sum(), 1)
    np.testing.assert_allclose(w[-1] / w[0], np.log(6)/np.log(6/5))


def test_last_episode_wins_without_ignoring_first_or_selecting_from_eval():
    bank = torch.randn(32, GENES, device="cuda")
    scores = np.full((5, 80), -10.)
    scores[0, 1] += 5.
    scores[4, 34] += 2.
    scores[:, 64:] = 1e6
    parents, fitness, indices = select(bank, scores)
    assert indices[:2].tolist() == [2, 1] and fitness[1] > fitness[0]
    torch.testing.assert_close(parents[0], bank[2])
