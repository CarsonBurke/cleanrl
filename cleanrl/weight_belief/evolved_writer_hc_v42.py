"""V40 with SepClip Beta actions and actor-only Gaussian noise.

The writer sees local activations and previous commands as before. No new
global sensory channels. Four writable gains control independent hidden
noise. The deterministic control uses the conditional Beta mean. All arms
share initialization, mutation geometry, schedule and reset streams.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import tyro

from cleanrl.shared.hc_rtc_v1 import compile_kernel
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.weight_belief.evolved_writer_hc_v16 import retract
from cleanrl.weight_belief.evolved_writer_hc_v20 import CANDIDATES
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation
from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main
from cleanrl.weight_belief.evolved_writer_hc_v34 import VariableRollouts


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem
    sample_beta: bool = True
    gaussian: bool = True


def reset_streams(counter, rng, native, seed):
    n = len(counter)
    if native:
        # Match draws across checkpoints and native evaluation batch sizes.
        keys = np.random.default_rng([seed, 42, 1]).bit_generator.random_raw(16)
        keys = np.resize(keys, n)
    else:
        if n < 2*CANDIDATES:
            raise ValueError("Training requires two complete trials")
        keys = rng.bit_generator.random_raw(n-2*CANDIDATES+2)
        keys = np.concatenate((keys[:2].repeat(CANDIDATES), keys[2:]))
    counter.copy_(torch.from_numpy(keys.view(np.int64)))


@graph_compile
def normalize_write(w, delta, enabled, radius, rms):
    new = retract(w, delta * enabled, radius)
    rms.copy_((new-w).square().mean((1, 2)).sqrt())
    w.copy_(new)


class BetaPopulation(SquaredPopulation):
    def __init__(self, n, hidden=4, width=32, *, sample_beta=True, gaussian=True, native=False, seed=1):
        if (hidden, width) != (4, 32):
            raise ValueError("Expected hidden=4 and width=32")
        super().__init__(n, hidden, width)
        self.initial = self.w.new_zeros(n, 38, hidden)
        self.w = torch.zeros_like(self.initial)
        self.writable = 38 * hidden
        self.features = 25 + self.writable
        self.split = self.writable + self.features * width
        self.genes = self.split + (4+self.writable)*width
        self.encoder = self.w.new_zeros(n, self.features, width)
        self.readout = self.w.new_zeros(n, 4+self.writable, width)
        self.delta = torch.empty_like(self.w)
        self.shapes = self.w.new_zeros(n, 12)
        self.counter = torch.zeros(n, device=self.w.device, dtype=torch.int64)
        self.native = native
        self.seed = seed
        self.rng = np.random.default_rng([seed, 42])
        prefix = f"#define SAMPLE_BETA {int(sample_beta)}\n#define GAUSSIAN {int(gaussian)}\n"
        source = Path(__file__).parents[1] / "shared" / "writer_beta_v42.cu"
        rng = source.with_name("writer_rng.h").read_text()
        self.launch = compile_kernel(prefix + rng + source.read_text(), "beta_writer")

    def reset(self, genomes):
        super().reset(genomes)
        reset_streams(self.counter, self.rng, self.native, self.seed)

    @torch.no_grad()
    def step(self, x):
        n = len(self.w)
        if x.shape != (n, 18) or x.dtype != torch.float32:
            raise ValueError("Expected a batch of float32 policy inputs")
        self.launch(n*160, x, self.w, self.encoder, self.readout, self.previous,
                    self.delta, self.counter, self.shapes, block_size=160)
        normalize_write(self.w, self.delta, self.enabled, self.radius, self.rms)
        return {"action": self.previous}


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.resume:
        raise ValueError("Use fresh initialization for V42")
    factory = partial(BetaPopulation, sample_beta=args.sample_beta, gaussian=args.gaussian, seed=args.seed)
    main(factory, VariableRollouts, args=args, native_population=partial(factory, native=True), version=42)
