"""Counterfactual purchases using an MLP that discovers the addressing rule."""

import torch
from torch import nn
from torch.nn import functional as F

from .counterfactual import Counterfactual


class Hybrid(Counterfactual):
    def __init__(self):
        super().__init__()
        del self.log_temperature
        # Independent random halves of a single MLP on two 16-vectors.
        self.project.reset_parameters()
        self.combine = nn.Linear(16, 1)
        nn.init.constant_(self.combine.bias, -3.)

    def keys(self, slots):
        return self.project(slots * 4)

    def score(self, x):
        return self.combine(F.silu(x)).squeeze(-1).sigmoid()

    def affinity(self, query, keys):
        return self.score(query[..., None, :16] + keys[..., None, :, 16:])

    def strength(self, keys):
        # The hypothetical write must have exactly its actual effect on
        # this query, even while the learned relation is nearly uniform.
        return self.score(keys[..., :16] + keys[..., 16:])

    @torch.no_grad()
    def probe(self, x):
        a = self.keys(x)
        return dict(same=self.strength(a).mean().item(),
                    unrelated=self.affinity(a, a.roll(1, 0)).mean().item())


def make_agent():
    with torch.device("cuda"):
        agent = Hybrid()
    agent.optimizer = torch.optim.Adam(agent.parameters(), lr=.017, fused=True)
    agent.train_loss = agent.loss
    return agent
