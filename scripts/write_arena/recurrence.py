"""Recurrent multiplicative features with prefix verification.

Every later quiz trains the answer predictor on earlier prefixes of the
same lifetime. Its change in confidence under an actual write supplies a
local target for the purchase head. Neither a kernel cutoff nor a dictionary
is used. All recurrence weights are learned through later quiz losses.
"""
import torch
import torch.nn.functional as F
from torch import nn


class Recurrent(nn.Module):
    width = 384
    channels = 8

    def __init__(self):
        super().__init__()
        self.features = nn.Linear(16, 3 * self.width, bias=False)
        self.writer = nn.Sequential(
            nn.Linear(12 + self.channels, 48), nn.Tanh(), nn.Linear(48, self.channels)
        )
        self.verify = nn.Sequential(nn.Linear(self.channels, 24), nn.Tanh(), nn.Linear(24, 2))
        self.acquire = nn.Sequential(
            nn.Linear(4 + 2 * self.channels + 1, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        self.register_buffer("codes", torch.eye(4))
        self.cuda()
        self.optimizer = torch.optim.Adam([
            {"params": self.features.parameters(), "lr": .001},
            {"params": self.writer.parameters()},
            {"params": self.verify.parameters()},
            {"params": self.acquire.parameters()},
        ], lr=.008, fused=True)

    def reset(self, batch, training):
        self.train(training)
        self.memory = self.codes.new_zeros(batch, self.width, self.channels)
        self.records = []

    def act(self, slot, channel, price, offer):
        # Independent learned multiplicative factors make interference small
        # in expectation for unrelated inputs, before learning any task.
        x, y, z = torch.tanh(self.features(slot) * 4).chunk(3, -1)
        key = F.normalize(x * y * z, dim=-1)
        read = torch.bmm(key.unsqueeze(1), self.memory).squeeze(1)
        with torch.no_grad():
            source = self.codes[channel]
            probs = self.verify(read).sigmoid()
            certainty = probs.amax(-1, keepdim=True)
            context = torch.cat((source, read, read.abs(), certainty), -1)
            value = self.acquire(context).squeeze(-1)
            if self.training:
                # Uniform quiz actions keep retrospective labels conditionally
                # unbiased even when the policy changes between prefixes.
                answer = torch.rand_like(price) < .5
                buy = torch.rand_like(price) < .25 + .55 * torch.sigmoid(14 * (value - price))
            else:
                answer = probs[:, 1] > probs[:, 0]
                buy = value > price
            action = torch.where(offer.bool(), buy, answer).float()
        self.pending = key, read, action, offer, source, context
        return action

    def observe(self, cue, reward):
        key, read, action, offer, source, context = self.pending
        data = torch.stack((cue, 2*action-1, reward, offer), -1)
        inputs = torch.cat((source, cue[:, None] * source, data, read), -1)
        # An empty offer has no evidence. Quiz updates depend on a learned
        # nonlinear function of the observed action and scalar feedback.
        evidence = (1-offer) + cue.abs()
        write = self.writer(inputs) * evidence[:, None]
        self.memory = torch.baddbmm(self.memory, key.unsqueeze(2), write.unsqueeze(1))
        if self.training:
            self.records.append((key, read, write, context, action, reward, offer))

    def finish(self):
        if not self.training:
            return
        keys, reads, writes, contexts, actions, rewards, offers = (
            torch.stack(part, 1) for part in zip(*self.records)
        )
        # Evaluate query j after prefix i in parallel, using the actual
        # recurrent writes (including their dependence on preceding state).
        scores = torch.bmm(keys, keys.transpose(1, 2))
        prefix = (scores.unsqueeze(-1) * writes[:, :, None, :]).cumsum(1)
        # Prefixes are strictly earlier than the quiz they predict.
        earlier = torch.ones_like(scores).triu(1)
        valid = earlier * (1-offers[:, None, :])
        logits = self.verify(prefix)
        picked = logits.gather(-1, actions.long()[:, None, :, None].expand_as(logits[..., :1])).squeeze(-1)
        target = rewards[:, None, :].expand_as(picked)
        error = F.binary_cross_entropy_with_logits(picked, target, reduction="none")
        future = (valid * error).sum() / valid.sum().clamp_min(1)
        # Also emphasize the actual prediction immediately before each quiz.
        current = self.verify(reads).gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
        observed = F.binary_cross_entropy_with_logits(current, rewards, reduction="none")
        immediate = (observed * (1-offers)).sum() / (1-offers).sum().clamp_min(1)
        with torch.no_grad():
            before = self.verify(reads).sigmoid().amax(-1)
            after = self.verify(reads + writes).sigmoid().amax(-1)
            improvement = after - before
        bought = offers * actions
        gain = self.acquire(contexts).squeeze(-1)
        cost_loss = ((gain - improvement).square() * bought).sum() / bought.sum().clamp_min(1)
        loss = immediate + future + cost_loss
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), .5)
        self.optimizer.step()
        self.records.clear()


def make_agent():
    return Recurrent()
