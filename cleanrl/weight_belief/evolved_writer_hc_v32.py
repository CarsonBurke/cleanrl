"""V31 final-only selection with three specialized FP32 kernels.

Match the reference reduction order on gfx1201. Keep the native evaluator. Only
the standard 4-hidden, 32-wide training population uses the specialization.
"""
from dataclasses import dataclass
from pathlib import Path

import torch
import tyro
import triton
import triton.language as tl
from triton.language.extra import libdevice

from cleanrl.shared.hc_rtc_v1 import compile_kernel
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation
from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem


@triton.jit
def actor(X, W, Previous, N: tl.constexpr, BLOCK: tl.constexpr):
    # One lane per policy, preserving the serial FP32 multiply-add order.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    h0 = tl.full((BLOCK,), 0, tl.float32)
    h1, h2, h3 = h0, h0, h0
    for k in tl.static_range(25):
        if k < 17:
            x = tl.load(X + i*18 + k, valid, 0.)
            if k >= 8:
                x = x * 0.1
        elif k < 23:
            x = tl.load(Previous + i*6 + k-17, valid, 0.)
        elif k == 23:
            x = tl.load(X + i*18 + 17, valid, 0.)
        else:
            x = tl.full((BLOCK,), 1, tl.float32)
        ptr = W + i*124 + k*4
        h0 = tl.fma(x, tl.load(ptr, valid, 0.), h0)
        h1 = tl.fma(x, tl.load(ptr+1, valid, 0.), h1)
        h2 = tl.fma(x, tl.load(ptr+2, valid, 0.), h2)
        h3 = tl.fma(x, tl.load(ptr+3, valid, 0.), h3)
    h0, h1 = libdevice.tanh(h0), libdevice.tanh(h1)
    h2, h3 = libdevice.tanh(h2), libdevice.tanh(h3)
    for j in tl.static_range(6):
        ptr = W + i*124 + 100 + j*4
        z = h0 * tl.load(ptr, valid, 0.)
        z = tl.fma(h1, tl.load(ptr+1, valid, 0.), z)
        z = tl.fma(h2, tl.load(ptr+2, valid, 0.), z)
        z = tl.fma(h3, tl.load(ptr+3, valid, 0.), z)
        tl.store(Previous + i*6 + j, libdevice.tanh(z), valid)


@triton.jit
def apply_write(W, Delta, Enabled, Radius, Rms):
    # Match the two-wave reduction used by the archived 274-lane trainer.
    i = tl.program_id(0)
    j = tl.arange(0, 128)
    idx = i*124+j
    w = tl.load(W+idx, j < 124, 0.)
    d = tl.load(Delta+idx, j < 124, 0.) * tl.load(Enabled+i)
    y = w+d
    length = tl.sqrt_rn(tl.sum(y*y, 0))
    keep = (length == 0) | (tl.max(tl.abs(d), 0) == 0)
    scale = tl.load(Radius+i) / tl.where(keep, 1., length)
    new = tl.where(keep, w, y*scale)
    tl.store(W+idx, new, j < 124)
    tl.store(Rms+i, tl.sqrt_rn(tl.sum((new-w)*(new-w), 0)/124.))


class FusedPopulation(SquaredPopulation):
    def __init__(self, n, hidden=4, width=32):
        if (hidden, width) != (4, 32):
            raise ValueError("Expected hidden=4 and width=32")
        super().__init__(n, hidden, width)
        self.delta = torch.empty_like(self.w)
        source = Path(__file__).parents[1] / "shared" / "writer_fused.cu"
        self.launch = compile_kernel(source.read_text(), "writer")

    @torch.no_grad()
    def step(self, x):
        if x.shape != (len(self.w), 18) or x.dtype != torch.float32:
            raise ValueError("Expected a batch of float32 policy inputs")
        self.launch(len(self.w)*128, x, self.w, self.encoder, self.readout, self.previous,
                    self.delta, block_size=128)
        actor[(triton.cdiv(len(self.w), 32),)](x, self.w, self.previous, len(self.w), 32, num_warps=1)
        apply_write[(len(self.w),)](self.w, self.delta, self.enabled, self.radius, self.rms, num_warps=2)
        return {"action": self.previous}


if __name__ == "__main__":
    main(population=FusedPopulation, args=tyro.cli(Args), version=32)
