"""One nonlinear update rule shared across all 124 acting coefficients.

Combine global experience and W with the coefficient's value, source and
destination activations, and layer. Local inputs enter before ReLU squared,
so updates need not stay in a fixed 32-direction readout space. Preserve
v34's hidden variable lengths, five episodes, and final-only fitness.
"""
from dataclasses import dataclass
from pathlib import Path

import torch
import tyro

from cleanrl.shared.hc_rtc_v1 import compile_kernel
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation
from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main
from cleanrl.weight_belief.evolved_writer_hc_v32 import apply_write
from cleanrl.weight_belief.evolved_writer_hc_v34 import VariableRollouts


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem


class LocalPopulation(SquaredPopulation):
    def __init__(self, n, hidden=4, width=32, *, identity=None, local_inputs=None):
        if (hidden, width) != (4, 32):
            raise ValueError("Expected hidden=4 and width=32")
        super().__init__(n, hidden, width)
        if local_inputs is not None and identity is not None:
            raise ValueError("Use either learned identities or individual readouts")
        if local_inputs is not None:
            rows = 4 + self.writable
            prefix = f"#define EDGE_READOUT {int(local_inputs)}\n"
        elif identity is not None:
            rows = 5 + self.writable
            prefix = f"#define EDGE_ID {int(identity)}\n"
        else:
            rows, prefix = 5, ""
        self.readout = self.w.new_zeros(n, rows, width)
        self.genes = self.split + rows*width
        self.delta = torch.empty_like(self.w)
        source = Path(__file__).parents[1] / "shared" / "writer_local_v35.cu"
        self.launch = compile_kernel(prefix + source.read_text(), "local_writer")

    @torch.no_grad()
    def step(self, x):
        n = len(self.w)
        if x.shape != (n, 18) or x.dtype != torch.float32:
            raise ValueError("Expected a batch of float32 inputs")
        self.launch(n*128, x, self.w, self.encoder, self.readout, self.previous, self.delta, block_size=128)
        apply_write[(n,)](self.w, self.delta, self.enabled, self.radius, self.rms, num_warps=2)
        return {"action": self.previous}


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.resume:
        raise ValueError("Start a fresh local writer")
    main(LocalPopulation, VariableRollouts, args=args, native_population=LocalPopulation, version=35)
