"""Learn pairwise addressing with an MLP on concatenated raw inputs."""

import torch
from torch import nn
from torch.nn import functional as F

from .discovery import Discovery


class Relation(Discovery):
    def __init__(self):
        super().__init__()
        self.combine = nn.Linear(24, 1, bias=False).cuda()
        self.opt = torch.optim.Adam(self.parameters(), lr=.006, fused=True)

    def kernel(self, a, b):
        # Factor the first linear layer across inputs to avoid materializing
        # concatenated pairs. The two halves have independent parameters.
        h = a[..., None, :24] + b[..., None, :, 24:]
        return torch.sigmoid(self.combine(F.silu(h)).squeeze(-1) + self.bias)


def make_agent():
    return Relation()
