"""Learned signed kernel expansion, trained by verification of every prefix.

A transition writes one new coefficient of a nonparametric logit model.
Querying its old and new predictions at many positions gives a dense training
signal even when the first actual quiz is far away. Acquisition is learned
from the change in predicted accuracy on purchased examples. Neither future
offers nor quiz outcomes are inputs to the policy.
"""
import torch
from torch import nn
import torch.nn.functional as F


class AttentionWriter(nn.Module):
    def __init__(self):
        super().__init__()
        self.address = nn.Linear(16, 32, bias=False, device="cuda")
        nn.init.orthogonal_(self.address.weight)
        self.log_scale = nn.Parameter(torch.tensor(2.4, device="cuda"))
        self.writer = nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 32),
                                    nn.SiLU(), nn.Linear(32, 1)).cuda()
        self.gain = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 16),
                                  nn.SiLU(), nn.Linear(16, 1)).cuda()
        self.register_buffer("channels", torch.eye(4, device="cuda"))
        self.optim = torch.optim.Adam(self.parameters(), lr=.012, fused=True)

    def key(self, x):
        return F.normalize(self.address(x), dim=-1)

    def similarity(self, dot):
        return ((dot - 1) * self.log_scale.exp()).exp()

    def write(self, ch, offer, act, cue, reward):
        # Antisymmetry under relabeling both binary answers. Rewards are
        # invariant under relabeling. The same network learns both sources.
        q = 1 - offer
        context = torch.cat((self.channels[ch] * offer[..., None], q[..., None],
                             ((reward - .5) * q)[..., None]), dim=-1)
        sign = (cue + (act * 2 - 1) * q)[..., None]
        plus = torch.cat((context, sign), dim=-1)
        minus = torch.cat((context, -sign), dim=-1)
        return (self.writer(plus) - self.writer(minus)).squeeze(-1)

    def improvement(self, ch, conf):
        # Remaining uncertainty is the upper bound on attainable improvement.
        features = torch.cat((self.channels[ch], (2 * conf - 1)[..., None]), -1)
        return (1 - conf) * self.gain(features).squeeze(-1)

    @torch.no_grad()
    def reset(self, batch, training):
        self.train(training)
        self.keys = torch.empty(batch, 192, 32, device="cuda")
        self.coef = torch.empty(batch, 192, 1, device="cuda")
        self.t = 0
        self.records = []

    @torch.no_grad()
    def act(self, slot, channel, price, offer):
        key = self.key(slot)
        if self.t:
            dots = torch.bmm(self.keys[:, :self.t], key.unsqueeze(2))
            memory = (self.similarity(dots) * self.coef[:, :self.t]).sum(1).squeeze(-1)
        else:
            memory = torch.zeros_like(price)
        gain = self.improvement(channel, memory.abs().sigmoid())
        if self.training:
            # Keep a random subset of counterfactual evidence available even
            # if the current acquisition model underestimates a channel.
            buy = torch.rand_like(price) < .25 + .5 * ((gain - price) * 30).sigmoid()
            answer = torch.rand_like(price) < memory.sigmoid()
        else:
            buy = gain > price
            answer = memory > 0
        action = torch.where(offer.bool(), buy, answer).float()
        self.keys[:, self.t] = key
        self.current = (slot, channel, offer, action)
        return action

    @torch.no_grad()
    def observe(self, cue, reward):
        slot, channel, offer, action = self.current
        self.coef[:, self.t, 0] = self.write(channel, offer, action, cue, reward)
        if self.training:
            self.records.append((*self.current, cue, reward))
        self.t += 1

    def finish(self):
        if not self.training:
            return
        with torch.enable_grad():
            slot, channel, offer, act, cue, reward = [torch.stack(col, 1) for col in zip(*self.records)]
            key = self.key(slot)
            past = self.similarity(key @ key.mT).tril(-1)
            update = self.write(channel, offer, act, cue, reward)
            before = torch.bmm(past, update.unsqueeze(-1)).squeeze(-1)
            after = before + update
            quiz = 1 - offer
            # Learn the probability of receiving a positive quiz reward for
            # the actual action taken. No conversion into a latent state label.
            direction = 2 * act - 1
            observed = F.binary_cross_entropy_with_logits(before * direction, reward, reduction="none")
            primary = (observed * quiz).sum() / quiz.sum().clamp_min(1)
            # Replay earlier prefixes on subsequent quiz actions, weighted by
            # the agent's own learned affinity. Do not let it suppress targets.
            relevance = past.detach() * quiz[:, :, None]
            logits = direction[:, :, None] * after[:, None, :]
            verification = F.binary_cross_entropy_with_logits(
                logits, reward[:, :, None].expand_as(logits), reduction="none")
            dense = (verification * relevance).sum() / relevance.sum().clamp_min(1)
            confidence = before.detach().abs().sigmoid()
            target = after.detach().abs().sigmoid() - confidence
            belief_gain = self.improvement(channel, confidence)
            paid = offer * act
            purchase = ((belief_gain - target).square() * paid).sum() / paid.sum().clamp_min(1)
            self.optim.zero_grad(set_to_none=True)
            (primary + dense + purchase).backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.)
            self.optim.step()


def make_agent():
    return AttentionWriter()
