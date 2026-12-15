"""Competitor: learned rank-one fast writes in a Gaussian feature space.

M <- M + phi(key) value(event)^T.  The key projection and kernel bandwidth
are learned.  We apply M exactly in dual form by storing the factors, so
we need neither an explicit feature expansion nor a predefined slot map.
A fresh lifetime trains the entire sequence of writes by attached replay.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Association(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Linear(16, 24, bias=False)
        self.log_bandwidth = nn.Parameter(torch.tensor(2.2))
        self.write = nn.Sequential(
            nn.Linear(15, 48), nn.SiLU(), nn.Linear(48, 24), nn.Tanh()
        )
        self.read = nn.Sequential(
            nn.Linear(24, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 10)
        )
        nn.init.zeros_(self.write[0].bias)
        nn.init.zeros_(self.write[2].bias)
        nn.init.zeros_(self.read[-1].bias)
        self.register_buffer("codes", torch.eye(4))
        self.cuda()
        self.opt = torch.optim.Adam(self.parameters(), lr=.006, fused=True)
        self.iteration = 0

    def reset(self, batch, training):
        self.train(training)
        self.keys = self.codes.new_empty(batch, 0, 24)
        self.values = self.codes.new_empty(batch, 0, 24)
        self.trace = []

    def encode(self, x):
        return F.normalize(self.key(x), dim=-1)

    def kernel(self, a, b):
        return ((a @ b.transpose(-1, -2) - 1) * self.log_bandwidth.exp()).exp()

    @torch.no_grad()
    def act(self, slot, channel, price, offer):
        key = self.encode(slot)[:, None, :]
        if self.keys.shape[1]:
            memory = (self.kernel(key, self.keys) @ self.values).squeeze(1)
        else:
            memory = self.codes.new_zeros(slot.shape[0], 24)
        q = self.read(memory)
        # Two quiz rewards and two future returns per offer channel. The
        # immediate offer charge is known and is paid only by the buy action.
        index = (2 * channel + 2) * offer.long()
        margin = (q.gather(1, (index + 1)[:, None]) - q.gather(1, index[:, None])).squeeze(1)
        action = (margin > price * offer).float()
        if self.training:
            # Separate randomized exploration from the value fit so all
            # conditional action values can be identified from reward.
            exploration = .65 if self.iteration < 48 else .2 if self.iteration < 176 else .08
            action = (torch.rand_like(price) < (1 - exploration) * action + .5 * exploration).float()
        self.current = (slot, key, channel, action, offer, index)
        return action

    @torch.no_grad()
    def observe(self, cue, reward):
        slot, key, channel, action, offer, index = self.current
        # Encode missing observations separately from signed evidence.
        # Quiz actions and payoffs enter as separate inputs. Only a future
        # loss can supervise how a quiz observation should change the memory.
        offered = self.codes[channel] * offer[:, None]
        event = torch.cat((
            offered * cue[:, None], offered * action[:, None], offered * (1-action[:, None]),
            torch.stack((1-offer, (1-offer) * action, (1-offer) * reward), -1),
        ), -1)
        self.keys = torch.cat((self.keys, key), 1)
        self.values = torch.cat((self.values, self.write(event)[:, None, :]), 1)
        if self.training:
            self.trace.append((slot, event, index + action.long(), offer, reward))

    @torch.enable_grad()
    def fit(self):
        slot, event, index, offer, reward = (torch.stack(xs, 1) for xs in zip(*self.trace))
        # A strictly lower triangular read gives exactly the online memory
        # before each decision. The dual representation avoids temporal BPTT.
        key = self.encode(slot)
        influence = self.kernel(key, key).tril(-1)
        memory = influence @ self.write(event)
        chosen = self.read(memory).gather(2, index[..., None]).squeeze(-1)
        quiz_loss = F.binary_cross_entropy_with_logits(chosen, reward * (1-offer), reduction="none")
        # Estimate the future return for this action by assigning payoffs
        # through the same read kernel. Center quizzes at chance. This
        # structural credit proxy is approximate when unrelated keys overlap.
        # Stop gradients on the target to prevent the kernel shrinking its
        # assigned payoff instead of fitting outcomes.
        centered = reward - .5 * (1-offer)
        future = (influence.detach().transpose(1, 2) @ centered[..., None]).squeeze(-1)
        loss = ((1-offer) * quiz_loss + offer * (chosen - future).square()).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), .5)
        self.opt.step()

    def finish(self):
        if self.training:
            self.fit()
            self.iteration += 1
        self.trace.clear()


def make_agent():
    return Association()
