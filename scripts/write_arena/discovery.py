"""Can independent query and key maps learn to agree from verified returns?"""

import torch
from torch import nn

from .association import Association


class Discovery(Association):
    def __init__(self, frozen=False):
        super().__init__()
        del self.log_bandwidth
        self.query = nn.Linear(16, 24, bias=False).cuda()
        self.bias = nn.Parameter(torch.tensor(-3., device="cuda"))
        if frozen:
            self.key.requires_grad_(False)
            self.query.requires_grad_(False)
            self.bias.requires_grad_(False)
        self.opt = torch.optim.Adam(self.parameters(), lr=.006, fused=True)

    def reset(self, batch, training):
        super().reset(batch, training)
        self.keys = self.codes.new_empty(batch, 0, 48)

    def encode(self, x):
        return torch.cat((self.query(x), self.key(x)), -1) * 4

    def kernel(self, a, b):
        return torch.sigmoid((a[..., :24] @ b[..., 24:].mT) / 24**.5 + self.bias)

    @torch.no_grad()
    def probe(self, x):
        a = self.encode(x)
        return dict(same=self.kernel(a, a).mean().item(),
                    unrelated=self.kernel(a, a.roll(1, 0)).mean().item())


def make_agent():
    return Discovery()
