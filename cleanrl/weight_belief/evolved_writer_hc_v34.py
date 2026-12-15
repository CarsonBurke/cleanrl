"""Train the final-only V32 policy over independently varied episode lengths.

One hidden length per episode is shared by all candidates and monitoring lanes.
Training inputs have no clock. Native evaluation still uses five 1000-step
episodes. Episode five supplies all fitness, with no reward rescaling.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.writer_fast_rollouts import FastRollouts
from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main
from cleanrl.weight_belief.evolved_writer_hc_v32 import FusedPopulation


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem


class VariableRollouts(FastRollouts):
    def __init__(self, model, candidates, eval_pairs, seed):
        super().__init__(model, candidates, eval_pairs, seed)
        self.schedule = np.random.default_rng(np.random.SeedSequence([seed, 34]))
        # Exact remainders avoid synchronizing every boundary to the graph length.
        self.chunk = 1
        self.single, = capture_steps([self._steps], optimizers=[], state_tensors=[self.x, self.total])
        self.chunk = self.graph_steps

    @torch.no_grad()
    def run(self, bank, incumbent):
        self.lengths = self.schedule.integers(40, 257, size=len(self.starts))
        self.model.reset(torch.cat((bank, bank, incumbent.expand(2*self.eval_pairs, -1))))
        with self.timer.span("reset", use_cuda=False):
            starts = self._initial_states()
        results, ages = [], []
        with self.timer.span("physics_and_policy"):
            for length, state in zip(self.lengths, starts, strict=True):
                self.env.state.copy_(state)
                self.env.ages.zero_()
                self.x[:, :17].copy_(state[:, 1:18])
                self.x[:, 17].zero_()
                self.model.boundary()
                self.total.zero_()
                chunks, tail = divmod(int(length), self.chunk)
                for _ in range(chunks):
                    self.window.replay(self.graph)
                for _ in range(tail):
                    self.window.replay(self.single)
                self.model.step(self.x)
                results.append(self.total.clone())
                ages.append(self.env.ages.clone())
        scores, self.costs = torch.stack(results, dim=1).cpu().numpy()
        if not (torch.stack(ages).cpu().numpy() == self.lengths[:, None]).all() or not np.isfinite(scores).all():
            raise RuntimeError("Invalid variable-length lifetime")
        return scores


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.resume:
        raise ValueError("Use fresh initialization for variable lengths")
    main(FusedPopulation, VariableRollouts, args=args, version=34)
