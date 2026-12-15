"""Full-generation CPU thread sweep with exact recurrent-state and score checks."""
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import tyro

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.standard_writer_rollouts import StandardRollouts
from cleanrl.weight_belief.evolved_writer_hc_v12 import Population, reproduce


@torch.no_grad()
def main(checkpoint: Path, threads: tuple[int, ...] = (8, 16, 24, 32)):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    checkpoint = torch.load(checkpoint, weights_only=False, map_location="cuda")
    bank = reproduce(checkpoint["parents"])
    reference = None
    for width in threads:
        model = Population(272, action_head="tanh")
        with closing(StandardRollouts(model, 128, 8, width, 1)) as runner:
            torch.cuda.manual_seed(1)
            start = perf_counter()
            scores = runner.run(bank, checkpoint["center"])
            elapsed = perf_counter() - start
            if reference is None:
                reference = scores, model.w.clone()
            else:
                np.testing.assert_array_equal(scores, reference[0])
                torch.testing.assert_close(model.w, reference[1], rtol=0, atol=0)
            print("threads", width, "s", round(elapsed, 4), "SPS", round(1360000/elapsed),
                  {k: round(v["total_s"], 4) for k, v in runner.timer.summary().items()}, flush=True)


if __name__ == "__main__":
    tyro.cli(main)
