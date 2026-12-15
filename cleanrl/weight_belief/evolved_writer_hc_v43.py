"""Power Spherical weight noise after a V40 write, deterministic motors.

A learned affine head controls the expected angular spread using current
experience and proposed weights. One joint draw on the birth sphere becomes
the next acting network. The masked control reserves the same genome space.
"""
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import tyro

from cleanrl.shared.hc_rtc_v1 import compile_kernel
from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main
from cleanrl.weight_belief.evolved_writer_hc_v34 import VariableRollouts
from cleanrl.weight_belief.evolved_writer_hc_v35 import LocalPopulation
from cleanrl.weight_belief.evolved_writer_hc_v42 import reset_streams


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem
    power: bool = True
    initial_cosine: float = .995


class PowerPopulation(LocalPopulation):
    def __init__(self, n, hidden=4, width=32, *, power=True, initial_cosine=.995, native=False, seed=1):
        super().__init__(n, hidden, width, local_inputs=True)
        if not 0 < initial_cosine < 1:
            raise ValueError("Expected a cosine between zero and one")
        self.power = power
        self.genes += self.features
        self.head = self.w.new_zeros(n, self.features)
        self.spread = self.w.new_zeros(n)
        self.counter = torch.zeros(n, device=self.w.device, dtype=torch.int64)
        self.native = native
        self.seed = seed
        self.rng = np.random.default_rng([seed, 42])
        log_odds = math.log(initial_cosine/(1-initial_cosine))
        folder = Path(__file__).parents[1] / "shared"
        source = (folder/"writer_rng.h").read_text() + (folder/"writer_power_v43.cu").read_text()
        self.sample = compile_kernel(f"#define LOG_ODDS ({log_odds:.10e}f)\n" + source, "power_write")

    def reset(self, genomes):
        super().reset(genomes[:, :-self.features])
        self.head.copy_(genomes[:, -self.features:])
        self.spread.zero_()
        reset_streams(self.counter, self.rng, self.native, self.seed)

    @torch.no_grad()
    def step(self, x):
        result = super().step(x)
        if self.power:
            self.sample(len(x)*128, x, self.w, self.previous, self.head, self.radius, self.enabled,
                        self.counter, self.spread, block_size=128)
        return result


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.resume:
        raise ValueError("Use fresh initialization for V43")
    factory = partial(PowerPopulation, power=args.power, initial_cosine=args.initial_cosine, seed=args.seed)
    main(factory, VariableRollouts, args=args, native_population=partial(factory, native=True), version=43)
