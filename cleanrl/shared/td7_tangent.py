"""How TD7's critic answers a small change of ANY of its weights, squeezed into a few thousand numbers.

The gradient of Q in a layer's weights is (what the layer reads) x (what it passes back). Random signs and buckets of the two, joined by a cyclic
convolution, are the same as random signs and buckets of their outer product, so the squeeze never forms the hundred thousands of numbers. Inner products are
kept on average with relative spread about sqrt(2 / size). Every weight is counted in units of its prior spread, so the prior of what comes out is one.
First twin of every arm, pay column. Differentiable in the act, second derivatives of the network included.
"""

import torch
import torch.nn.functional as F

LAYERS = ((0, 1), (2, 3, 4), (5, 6), (7, 8))  # places in the critic's views of what one layer's output is made of


def spreads(critic):
    """Per arm and block the root mean square of the weights: (arms, 9)."""
    hidden, out = critic[1].shape[-1], []
    for i, x in enumerate(critic):
        first = x[..., :hidden] if i in (0, 4) else x[0::2]
        out.append((first[..., :1] if i >= 7 else first).square().mean((1, 2)).sqrt())
    return torch.stack(out, 1)


class Tangent:
    def __init__(self, inputs, size, seed=0, device="cuda"):
        """inputs: what the four layers read besides their bias, (state + act + want, (hidden, 2 zs + want), hidden, hidden)"""
        g = torch.Generator(device).manual_seed(seed)
        self.size, self.hash = size, []
        draw = lambda n: (torch.randint(0, size, (n,), device=device, generator=g), torch.randint(0, 2, (n,), device=device, generator=g) * 2.0 - 1)
        for reads, passes in inputs:
            self.hash.append((draw(reads), draw(passes)))

    @staticmethod
    def passes(critic, state, action, zsa, zs, want):
        """Q (arms, batch) and per layer (blocks read, passed back)."""
        hidden = critic[1].shape[-1]
        one = torch.ones_like(state[..., :1])
        x0 = torch.cat([state, action, want], 2)
        y0 = x0 @ critic[0][..., :hidden] + critic[1][0::2]
        size = y0.abs().mean(-1, keepdim=True).clamp(min=1e-8)
        k0, x1 = y0 / size, torch.cat([zsa, zs, want], 2)
        y1 = k0 @ critic[2][0::2] + x1 @ critic[4][..., :hidden] + critic[3][0::2]
        k1 = F.elu(y1)
        y2 = k1 @ critic[5][0::2] + critic[6][0::2]
        k2 = F.elu(y2)
        w = critic[7][0::2, :, :1]
        q = (k2 @ w + critic[8][0::2, :, :1]).squeeze(-1)
        d2 = w.mT * torch.where(y2 > 0, 1.0, k2 + 1)
        d1 = (d2 @ critic[5][0::2].mT) * torch.where(y1 > 0, 1.0, k1 + 1)
        g = d1 @ critic[2][0::2].mT
        d0 = g / size - torch.sign(y0) * (g * k0).mean(-1, keepdim=True) / size
        return q, (((x0, one), d0), ((k0, one, x1), d1), ((k1, one), d2), ((k2, one), one))

    def __call__(self, critic, spread, state, action, zsa, zs, want):
        """Q (arms, batch) and its answers (arms, batch, size)"""
        q, layers = self.passes(critic, state, action, zsa, zs, want)
        total = 0
        for (reads, back), at, ((where, sign), (where2, sign2)) in zip(layers, LAYERS, self.hash):
            x = torch.cat([block * spread[:, i, None, None] for block, i in zip(reads, at)], 2)
            base = x.new_zeros(*x.shape[:2], self.size)
            total = total + torch.fft.rfft(base.index_add(2, where, x * sign)) * torch.fft.rfft(base.index_add(2, where2, back * sign2))
        return q, torch.fft.irfft(total, n=self.size)


def tangent(state, act, want, zs, hidden, size, seed=0, device="cuda"):
    return Tangent(((state + act + want + 1, hidden), (hidden + 1 + 2 * zs + want, hidden), (hidden + 1, hidden), (hidden + 1, 1)), size, seed, device)
