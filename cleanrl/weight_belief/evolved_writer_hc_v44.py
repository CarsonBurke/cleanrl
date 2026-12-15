"""Actor-only inheritance. Random V43 writers live for one five-episode trial.

Test whether initial acting weights can retain useful behavior under a fresh
update rule. Share the same writer across candidates for each trial. Only
the 124 actor genes are optimized, mutated and checkpointed.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import tyro

from cleanrl.weight_belief.evolved_writer_hc_v20 import CANDIDATES
from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main
from cleanrl.weight_belief.evolved_writer_hc_v34 import VariableRollouts
from cleanrl.weight_belief.evolved_writer_hc_v43 import PowerPopulation


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem


class ActorBirth(PowerPopulation):
    def __init__(self, n, hidden=4, width=32, *, seed=1, native=False):
        super().__init__(n, hidden, width, seed=seed, native=native)
        self.writer_size = self.genes - self.writable
        self.genes = self.writable
        self.writer_rng = torch.Generator(device=self.w.device).manual_seed(44000 + seed)
        self.width = width
        if native:
            if n % 16:
                raise ValueError("Native evaluations require groups of 16 starts")
            self.rows = torch.arange(n, device=self.w.device) % 16
            self.count = 16
        else:
            if n < 2*CANDIDATES:
                raise ValueError("Expected two complete trials")
            self.count = n - 2*CANDIDATES + 2
            idx = [0]*CANDIDATES + [1]*CANDIDATES + list(range(2, self.count))
            self.rows = torch.tensor(idx, device=self.w.device)

    def reset(self, genomes):
        if genomes.shape != (len(self.w), self.writable):
            raise ValueError("Only initial acting weights may be inherited")
        if self.native:
            self.writer_rng.manual_seed(440000 + self.seed)
        writers = torch.randn(self.count, self.writer_size, device=self.w.device, generator=self.writer_rng)
        cut = self.split - self.writable
        writers[:, :cut] *= self.features ** -.5
        writers[:, cut:] *= self.width ** -.5
        super().reset(torch.cat((genomes, writers.index_select(0, self.rows)), 1))


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.resume or args.carry:
        raise ValueError("V44 inherits birth actors only")
    factory = partial(ActorBirth, seed=args.seed)
    main(factory, VariableRollouts, args=args, native_population=partial(factory, native=True), version=44)
