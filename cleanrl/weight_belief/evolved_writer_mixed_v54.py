"""V54 tests whether local evidence about the rewarded action aids credit assignment.

Weight differences use centi-units to keep small changes visible.
Three shared, writable input rows read lagged source, destination and realized
incoming weight change. The matched control has identical genes and zero inputs.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import tyro

from cleanrl.shared.hc_rtc_v1 import compile_kernel
from cleanrl.weight_belief.evolved_writer_hc_v50 import AdaptivePopulation
from cleanrl.weight_belief.evolved_writer_mixed_v49 import Args as MixedArgs, main


@dataclass
class Args(MixedArgs):
    exp_name: str = Path(__file__).stem
    generations: int = 2000
    history: bool = True
    hc_only: bool = False


class CreditPopulation(AdaptivePopulation):
    def __init__(self, n, *, history=True, native=False, seed=1):
        # Reuse the 44-row layout. V54 dedicates the final three rows to traces.
        super().__init__(n, clocks=True, native=native, seed=seed)
        self.clocks = False
        self.mask[0] = float(history)
        self.history = self.w.new_zeros(n, 3, self.genes)
        self.incoming = torch.zeros_like(self.w)
        folder = Path(__file__).parents[1] / "shared"
        src = (folder / "writer_rng.h").read_text() + (folder / "writer_self_v54.cu").read_text()
        self.launch = compile_kernel(src, "credit_step")

    def reset(self, genomes):
        super().reset(genomes)
        self.incoming.zero_()

    def boundary(self):
        super().boundary()
        # No reward pending at reset. The terminal write still affects the
        # first action of the next episode when weights carry.
        self.history.zero_()

    @torch.no_grad()
    def step(self, x):
        self.launch(len(x)*256, x, self.w, self.previous, self.radius, self.enabled, self.delta,
                    self.counter, self.spread, self.position, self.history, self.incoming,
                    self.mask, self.stats, block_size=256)
        return {"action": self.previous}


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args, population=partial(CreditPopulation, history=args.history), version=54, hc_only=args.hc_only)
