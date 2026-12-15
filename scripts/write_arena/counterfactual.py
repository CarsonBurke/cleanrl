"""Counterfactual value of information in a learned additive memory.

The register is an unnormalized kernel expansion. Every item writes a
learned vector. Quiz feedback is an ordinary action/reward embedding.
The decoder predicts both quiz reward and the next observation. Before
purchasing, branch on both possible observations and price their expected
change in continuation value. Fit that value to the realized distribution
of future opportunities by a Bellman backup on the pre-decision reads.
"""

import torch
from torch import nn
from torch.nn import functional as F


class Counterfactual(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(16, 32, bias=False)
        nn.init.orthogonal_(self.project.weight)
        self.log_temperature = nn.Parameter(torch.tensor(2.35))
        self.channel = nn.Parameter(torch.randn(4, 12) * .08)
        self.feedback = nn.Parameter(torch.randn(4, 12) * .08)
        # Columns are a signed quiz preference and four cue predictions.
        self.decode = nn.Parameter(torch.randn(12, 5) * .27)
        self.option = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.constant_(self.option[-1].bias, -1.)

    def keys(self, slots):
        return F.normalize(self.project(slots), dim=-1)

    def kernel(self, similarity):
        return ((similarity - 1) * self.log_temperature.exp()).exp()

    def tokens(self, channel, offer, action, cue, reward):
        # Sign equivariance for noisy observations. No supervised target
        # extracted from quiz feedback; all four token values are learned.
        pair = 2 * action.long() + (reward > .5).long()
        value = torch.where(offer.bool().unsqueeze(-1), cue.unsqueeze(-1) * self.channel[channel],
                            self.feedback[pair])
        return torch.cat((value, offer.unsqueeze(-1)), dim=-1)

    def affinity(self, query, keys):
        return self.kernel(query @ keys.mT)

    def strength(self, keys):
        return 1.0

    def branches(self, readout, channel, write_table, strength):
        memory = readout[..., :-1] @ self.decode
        preference = memory[..., 0]
        prob = memory[..., 1:].gather(-1, channel.unsqueeze(-1)).squeeze(-1).sigmoid()
        change = write_table[channel] * strength
        # Conditional on each hypothetical write, the immediate quiz value
        # is learned from external feedback. Waiting can improve that value.
        z = torch.stack((preference, preference, preference + change, preference - change), -1)
        age = readout[..., -1]
        ages = torch.stack((age, age+strength, age+strength, age+strength), -1)
        accuracy = z.abs().sigmoid()
        features = torch.stack((2 * accuracy - 1, ages / (ages + 1)), -1)
        premium = self.option(features).squeeze(-1).sigmoid()
        value, wait, plus, minus = (accuracy + (1 - accuracy) * premium).unbind(-1)
        buy = torch.lerp(minus, plus, prob)
        return memory, value, wait, buy

    def loss(self, slots, channel, price, offer, action, cue, reward):
        keys = self.keys(slots)
        weights = self.affinity(keys, keys).tril(-1)
        events = self.tokens(channel, offer, action, cue, reward)
        reads = weights @ events
        memory, value, wait, buy = self.branches(reads, channel, self.channel @ self.decode[:, 0], self.strength(keys))
        # Anti-symmetric action logits predict the observed binary reward.
        reward_logits = memory[..., 0] * (2 * action - 1)
        verify = F.binary_cross_entropy_with_logits(reward_logits, reward, reduction="none")
        cue_logits = memory[..., 1:].gather(-1, channel.unsqueeze(-1)).squeeze(-1)
        obs_loss = F.softplus(-cue * cue_logits)
        prediction = ((1 - offer) * verify + .4 * cue.abs() * obs_loss).mean()
        with torch.no_grad():
            backup = torch.where(offer.bool(), torch.maximum(wait, buy - price), reward_logits.abs().sigmoid())
        # Keep the valuation gradient out of the written representation.
        accuracy = memory[..., 0].detach().abs().sigmoid()
        age = reads[..., -1].detach()
        features = torch.stack((2 * accuracy - 1, age / (age + 1)), -1)
        estimate = accuracy + (1 - accuracy) * self.option(features).squeeze(-1).sigmoid()
        return prediction + (estimate - backup).square().mean()

    @torch.no_grad()
    def reset(self, batch, training):
        self.learning = training
        self.history = []
        self.cache_keys = torch.empty(batch, 128, 32, device="cuda")
        self.cache_values = torch.empty(batch, 128, 13, device="cuda")
        self.index = 0
        self.difference = self.channel @ self.decode[:, 0]

    @torch.no_grad()
    def act(self, slot, channel, price, offer):
        key = self.keys(slot)
        if self.index == 0:
            reads = torch.zeros((slot.shape[0], 13), device=slot.device)
        else:
            weights = self.affinity(key.unsqueeze(1), self.cache_keys[:, :self.index])
            reads = (weights @ self.cache_values[:, :self.index]).squeeze(1)
        memory, _, wait, buy = self.branches(reads, channel, self.difference, self.strength(key))
        action = torch.where(offer.bool(), buy - wait > price, memory[:, 0] > 0).float()
        if self.learning:
            # Explore both acquisition branches, including low-confidence cues.
            random = torch.rand_like(price)
            action = torch.where(random < .24, (random < .12).float(), action)
        self.current = slot, channel, price, offer, action
        self.current_key = key
        return action

    @torch.no_grad()
    def observe(self, cue, reward):
        slot, channel, price, offer, action = self.current
        if self.learning:
            self.history.append((*self.current, cue, reward))
        if self.index == self.cache_keys.size(1):
            self.cache_keys = torch.cat((self.cache_keys, torch.empty_like(self.cache_keys)), dim=1)
            self.cache_values = torch.cat((self.cache_values, torch.empty_like(self.cache_values)), dim=1)
        self.cache_keys[:, self.index] = self.current_key
        self.cache_values[:, self.index] = self.tokens(channel, offer, action, cue, reward)
        self.index += 1

    def finish(self):
        if self.learning:
            with torch.enable_grad():
                data = tuple(torch.stack(seq, dim=1) for seq in zip(*self.history))
                for _ in range(3):
                    self.optimizer.zero_grad(set_to_none=True)
                    self.train_loss(*data).backward()
                    self.optimizer.step()


def make_agent():
    with torch.device("cuda"):
        agent = Counterfactual()
    agent.optimizer = torch.optim.Adam(agent.parameters(), lr=.017, fused=True)
    agent.train_loss = torch.compile(agent.loss, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    return agent
