"""One writable network for actions, per-weight updates and PSD concentration.

Query the same four hidden units once globally and once per coefficient.
The birth-rule ablation uses the initial snapshot for the update computation.
Only the current matrix and previous command carry over between decisions.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import tyro

from cleanrl.shared.hc_rtc_v1 import compile_kernel
from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main
from cleanrl.weight_belief.evolved_writer_hc_v34 import VariableRollouts
from cleanrl.weight_belief.evolved_writer_hc_v42 import reset_streams


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem
    birth_rule: bool = False


class SelfPopulation:
    kernel_prefix = ""
    genes = writable = split = 160
    features = 32

    def __init__(self, n, hidden=4, width=32, *, birth_rule=False, native=False, seed=1):
        if (hidden, width) != (4, 32):
            raise ValueError("V45 uses 32 input channels and four hidden units")
        self.birth_rule = birth_rule
        self.native = native
        self.seed = seed
        self.rng = np.random.default_rng([seed, 42])
        self.counter = torch.zeros(n, device="cuda", dtype=torch.int64)
        self.w = torch.zeros(n, 40, 4, device="cuda")
        self.initial = torch.zeros_like(self.w)
        self.delta = torch.zeros_like(self.w)
        self.radius = self.w.new_zeros(n, 1, 1)
        self.enabled = self.w.new_ones(n, 1, 1)
        self.previous = self.w.new_zeros(n, 6)
        self.spread = self.w.new_zeros(n)
        j = torch.arange(160, device="cuda")
        row = j//4
        phase = row*(2*torch.pi/40)
        self.position = torch.stack((phase.sin(), phase.cos(), (j%4)/1.5-1, (row>=32).float()), 1)
        folder = Path(__file__).parents[1]/"shared"
        src = (folder/"writer_rng.h").read_text() + (folder/"writer_self_v45.cu").read_text()
        self.launch = compile_kernel(self.kernel_prefix + src, "self_write")

    def boundary(self):
        self.previous.zero_()

    def reset(self, genomes):
        self.initial.copy_(genomes.view_as(self.initial))
        self.w.copy_(self.initial)
        self.radius.copy_(self.w.norm(dim=(1, 2), keepdim=True))
        self.enabled.fill_(1)
        self.spread.zero_()
        self.boundary()
        reset_streams(self.counter, self.rng, self.native, self.seed)

    @torch.no_grad()
    def step(self, x):
        n = len(self.w)
        if x.shape != (n, 18) or x.dtype != torch.float32:
            raise ValueError("Expected float32 policy inputs")
        rule = self.initial if self.birth_rule else self.w
        self.launch(n*256, x, self.w, rule, self.previous, self.radius, self.enabled,
                    self.delta, self.counter, self.spread, self.position, block_size=256)
        return {"action": self.previous}


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.carry or args.resume:
        raise ValueError("Use fresh reset training for V45")
    factory = partial(SelfPopulation, birth_rule=args.birth_rule, seed=args.seed)
    main(factory, VariableRollouts, args=args, native_population=partial(factory, native=True), version=45)
