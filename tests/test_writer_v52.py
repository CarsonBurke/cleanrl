import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v10 import episode_weights
from cleanrl.weight_belief.evolved_writer_hc_v31 import trial_fitness
from cleanrl.weight_belief.evolved_writer_hc_v52 import WeightedPopulation, log_weights


def test_log_selection():
    np.testing.assert_array_equal(log_weights(5),episode_weights())
    for n in range(3,8):
        w = log_weights(n)
        assert np.all(np.diff(w)>0) and w[0]>0
        np.testing.assert_allclose(w.sum(),1.)
        scores = np.random.default_rng(1).normal(size=(n,274))
        scores[:,256:] = np.nan
        expected = sum(c*trial_fitness(row[None]) for c,row in zip(w,scores))
        np.testing.assert_allclose(trial_fitness((w@scores)[None]),expected)


def test_clock_matches_episode_weight():
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    p = WeightedPopulation(16,native=True,visible=True)
    g = p.w.new_zeros(16,p.genes)
    g[:,172] = g[:,160] = 1.
    for count in [3,7,5]:
        p.lengths = (40,)*count
        p.reset(g)
        p.enabled.zero_()
        for value in log_weights(count):
            p.boundary()
            p.step(g.new_zeros(16,18))
            expected = torch.nn.functional.softplus(g.new_tensor(value).tanh()-6.9072552373)
            torch.testing.assert_close(p.stats[:,0],expected.expand(16),atol=1e-8,rtol=1e-5)
