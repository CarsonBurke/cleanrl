"""Plain GRU control for recurrence.py.

Use the same supervision from later, uniformly sampled quizzes for both
the current state and earlier prefixes. Predict purchase gains by comparing
verified confidence immediately before and after a write. Memory is one
flat GRU hidden state. The query and memory enter the decoder additively.
"""

import torch
import torch.nn.functional as F
from torch import nn


class Plain(nn.Module):
    width = 192

    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(16 + 12, self.width)
        self.state = nn.Linear(self.width, 48)
        self.query = nn.Linear(16, 48, bias=False)
        self.decoder = nn.Sequential(nn.SiLU(), nn.Linear(48, 8), nn.SiLU())
        self.verify = nn.Linear(8, 2)
        self.acquire = nn.Sequential(nn.Linear(21, 32), nn.SiLU(), nn.Linear(32, 1))
        self.register_buffer("codes", torch.eye(4))
        self.cuda()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=.004, fused=True)

    def reset(self, batch, training):
        self.train(training)
        self.memory = self.codes.new_zeros(batch, self.width)
        self.records = []

    @torch.no_grad()
    def act(self, slot, channel, price, offer):
        source = self.codes[channel]
        inputs = slot * 4
        read = self.decoder(self.state(self.memory) + self.query(inputs))
        probs = self.verify(read).sigmoid()
        context = torch.cat((source, read, read.abs(), probs.amax(-1, keepdim=True)), -1)
        value = self.acquire(context).squeeze(-1)
        if self.training:
            answer = torch.rand_like(price) < .5
            buy = torch.rand_like(price) < .25 + .55 * torch.sigmoid(14 * (value - price))
        else:
            answer = probs[:, 1] > probs[:, 0]
            buy = value > price
        action = torch.where(offer.bool(), buy, answer).float()
        self.pending = inputs, action, offer, source, context
        return action

    def observe(self, cue, reward):
        inputs, action, offer, source, context = self.pending
        feedback = torch.stack((cue, 2 * action - 1, reward, offer), -1)
        event = torch.cat((inputs, source, source * cue[:, None], feedback), -1)
        proposed = self.cell(event, self.memory)
        # As in recurrence.py, unobserved evidence contributes no update.
        evidence = ((1 - offer) + cue.abs())[:, None]
        self.memory = torch.lerp(self.memory, proposed, evidence)
        if self.training:
            self.records.append((self.memory, inputs, context, action, reward, offer))

    def finish(self):
        if not self.training:
            return
        memory, inputs, contexts, actions, rewards, offers = (
            torch.stack(part, 1) for part in zip(*self.records)
        )
        projected = self.state(memory)
        query = self.query(inputs)
        # Supervise all strictly earlier prefixes, regardless of query identity.
        prefix = self.verify(self.decoder(projected[:, :, None, :] + query[:, None, :, :]))
        selected = actions.long().unsqueeze(-1)
        chosen = prefix.gather(-1, selected[:, None].expand_as(prefix[..., :1])).squeeze(-1)
        valid = torch.ones_like(chosen).triu(1) * (1 - offers[:, None])
        loss = F.binary_cross_entropy_with_logits(chosen, rewards[:, None].expand_as(chosen), reduction="none")
        future = (valid * loss).sum() / valid.sum().clamp_min(1)

        before = self.state(torch.cat((torch.zeros_like(memory[:, :1]), memory[:, :-1]), 1))
        current = self.verify(self.decoder(before + query))
        observed = F.binary_cross_entropy_with_logits(
            current.gather(-1, selected).squeeze(-1), rewards, reduction="none"
        )
        immediate = (observed * (1 - offers)).sum() / (1 - offers).sum().clamp_min(1)
        with torch.no_grad():
            after = self.verify(self.decoder(projected + query))
            improvement = after.sigmoid().amax(-1) - current.sigmoid().amax(-1)
        bought = offers * actions
        gain = self.acquire(contexts).squeeze(-1)
        cost_loss = ((gain - improvement).square() * bought).sum() / bought.sum().clamp_min(1)
        self.optimizer.zero_grad(set_to_none=True)
        (immediate + future + cost_loss).backward()
        nn.utils.clip_grad_norm_(self.parameters(), .5)
        self.optimizer.step()
        self.records.clear()


def make_agent():
    return Plain()
