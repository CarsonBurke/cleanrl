"""Graph-capturable v12 controller with one fused spherical write per lane.

Draw both gamma variates and the tangent noise with PyTorch's default
generator in v12 order. Keep the 1,250-dimensional projection, retraction
and diagnostic reductions on chip. Reduction order can change low bits.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.weight_belief.evolved_writer_hc_v12 import GENES, Population


@graph_compile
def _forward(w, x, units, previous):
    inputs = torch.cat((x[:, :17] * units, previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
    a, b = w.chunk(2, 1)
    hidden = torch.bmm(torch.cat((inputs[:, None], w), 1), a.mT)
    base = hidden[:, :1].tanh()
    proposals = (hidden[:, 1:] + hidden[:, :1]).tanh() - base
    output = torch.bmm(torch.cat((base, proposals), 1), b.mT)
    head = output[:, 0]
    h = (GENES - 1) / 2
    kappa = (GENES - 1) * F.softplus(head[:, 12:13]).square()
    shapes = torch.stack((kappa + h, torch.full_like(kappa, h)))
    return output, head[:, :6].tanh(), shapes


@triton.jit
def _write(W, Out, Z, Gammas, Shapes, Enabled, Radius, Stats,
           N: tl.constexpr, D: tl.constexpr, Size: tl.constexpr, Midpoint: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, Block)
    valid = cols < Size
    offset = row * Size + cols
    head = row * (Size + D)
    mu = tl.load(Out + head + D + cols, valid, 0.)
    z = tl.load(Z + offset, valid, 0.)
    old = tl.load(W + offset, valid, 0.)
    a = tl.load(Gammas + row)
    b = tl.load(Gammas + N + row)
    radius = tl.load(Radius + row)
    alpha = 0.5 if Midpoint else tl.abs(tl.load(Out + head + 13))
    factor = alpha * tl.load(Enabled + row)

    length = tl.sqrt(tl.sum(mu * mu, 0))
    axis = tl.where(length == 0, (cols == 0).to(tl.float32), mu / length)
    tangent = z - axis * tl.sum(axis * z, 0)
    tangent /= tl.maximum(tl.sqrt(tl.sum(tangent * tangent, 0)), 1.e-12)
    total = a + b
    direction = axis * ((a - b) / total) + tangent * (2 * tl.sqrt((a / total) * (b / total)))
    proposal = old + factor * (radius * direction - old)
    norm = tl.sqrt(tl.sum(proposal * proposal, 0))
    new = tl.where((norm > 0) & (factor != 0), proposal * (radius / norm), old)
    tl.store(W + offset, new, valid)

    # Retain v12's end-of-lifetime stats without materializing another delta.
    delta = new - old
    kappa = tl.load(Shapes + row) - (Size - 1) * .5
    tl.store(Stats + row * 3, kappa / (kappa + Size - 1))
    tl.store(Stats + row * 3 + 1, alpha)
    tl.store(Stats + row * 3 + 2, tl.sqrt(tl.sum(delta * delta, 0) / Size))


class FastPopulation(Population):
    """Optimized tanh path, with v12's original Beta implementation as fallback."""

    def __init__(self, n, device="cuda", action_head="tanh", midpoint=False):
        super().__init__(n, device, action_head, midpoint)

    @torch.no_grad()
    def step(self, x):
        if self.action_head != "tanh":
            return super().step(x)
        output, action, shapes = _forward(self.w, x, self.units, self.previous)
        gammas = torch._standard_gamma(shapes)
        n, _, d = self.w.shape
        z = torch.randn((n, GENES), device=self.w.device, dtype=self.w.dtype)
        _write[(n,)](self.w, output, z, gammas, shapes, self.enabled, self.radius, self.stats,
                     n, d, GENES, self.midpoint, triton.next_power_of_2(GENES), num_warps=4)
        self.previous.copy_(action)
        return {"action": action}
