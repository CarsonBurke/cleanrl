from contextlib import closing

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v37 import ClockRollouts
from cleanrl.weight_belief.evolved_writer_hc_v51 import ScheduledPopulation


def test_clock_boundary_pairing_and_graph_replay():
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    torch.manual_seed(1)
    p = ScheduledPopulation(274,visible=True)
    g = torch.randn(p.genes,device="cuda")*.15
    with closing(ClockRollouts(p,128,9,1)) as runner:
        scores = runner.run(g.repeat(128,1),g)
        np.testing.assert_array_equal(scores[:,0],scores[:,127])
        assert p.episode==len(scores)
        assert p.timing[0].tolist()==[runner.lengths[-1]+1,runner.lengths[-1]-1,
                                     sum(runner.lengths[:-1]),sum(runner.lengths)-1,1]
        assert p.stats[:,1].min()>0
