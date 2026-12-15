"""V45 birth actor seeded with a streaming parameter-exploration optimizer.

A centered Power Spherical draw supplies an eligibility score. The following
reward updates the policy center along a decaying score trace. Four additional
genes control this rule and a concurrent V45 residual, initially zero. The ES
outer loop still sees only final episode returns.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import tyro

from cleanrl.shared.hc_rtc_v1 import compile_kernel
from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main
from cleanrl.weight_belief.evolved_writer_hc_v34 import VariableRollouts
from cleanrl.weight_belief.evolved_writer_hc_v45 import SelfPopulation


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem
    optimizer_on: bool = True


def founder(seed, device):
    # Reproduce V31's seed draw privately, so control genes can use exact
    # offsets from prescribed initial rates without changing the ES stream.
    rng = torch.Generator(device=device).manual_seed(seed)
    g = torch.randn(164, device=device, generator=rng)
    g[:160] *= .15
    g[160:] *= 32**-.5
    return g


class OptimizerBirth(SelfPopulation):
    genes = 164

    def __init__(self, n, hidden=4, width=32, *, optimizer_on=True, native=False, seed=1):
        super().__init__(n, hidden, width, birth_rule=True, native=native, seed=seed)
        self.optimizer_on = optimizer_on
        self.offset = founder(seed, self.w.device)[160:].clone()
        self.rates = self.w.new_zeros(n, 4)
        self.trace = torch.zeros_like(self.w)
        self.baseline = self.w.new_zeros(n)
        self.valid = self.w.new_zeros(n)
        folder = Path(__file__).parents[1]/"shared"
        src = (folder/"writer_rng.h").read_text() + (folder/"writer_optimizer_v48.cu").read_text()
        self.launch = compile_kernel(src, "optimizer_write")

    def reset(self, genomes):
        super().reset(genomes[:, :160])
        gain, decay, rate, local = (genomes[:, 160:] - self.offset).unbind(1)
        self.rates[:, 0] = .002*(1+gain) if self.optimizer_on else 0.
        self.rates[:, 1] = torch.sigmoid(decay + 2.19722458)
        self.rates[:, 2] = torch.sigmoid(rate - 2.94443898)
        self.rates[:, 3] = local*.001
        self.baseline.zero_()

    def boundary(self):
        super().boundary()
        self.trace.zero_()
        self.valid.zero_()

    @torch.no_grad()
    def step(self, x):
        if x.shape != (len(self.w), 18) or x.dtype != torch.float32:
            raise ValueError("Expected a batch of float32 policy inputs")
        self.launch(len(x)*256, x, self.w, self.initial, self.previous, self.radius,
                    self.rates, self.delta, self.counter, self.spread, self.position,
                    self.trace, self.baseline, self.valid, block_size=256)
        return {"action": self.previous}


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.carry or args.resume:
        raise ValueError("V48 starts fresh with an optimizer birth rule")
    factory = partial(OptimizerBirth, optimizer_on=args.optimizer_on, seed=args.seed)
    main(factory, VariableRollouts, args=args, native_population=partial(factory, native=True), version=48)
