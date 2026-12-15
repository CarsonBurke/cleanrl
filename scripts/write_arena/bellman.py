"""A learned kernel writer and a one-observation Bellman backup.

Fast state is a sum of feature functions. Each observed event writes a
learned vector of coefficients. The output predicts two action rewards and
the next cue for each channel. Before a purchase, reuse the same decoder
after both possible writes. Learn the opportunity cost of waiting by
settled score credit. No simulator labels are used.
"""
import torch
from torch import nn
import torch.nn.functional as F


class Bellman:
    def __init__(self):
        # Two outcomes for each channel and four (action, observed payoff)
        # categories. No label decoding or forced replacement on feedback.
        self.coefficients = nn.Parameter(torch.zeros(12, 6, device="cuda"))
        self.log_precision = nn.Parameter(torch.full((12,), 2., device="cuda"))
        self.reserve = nn.Parameter(torch.full((4,), -3., device="cuda"))
        self.opt = torch.optim.Adam([
            dict(params=[self.coefficients], lr=.12),
            dict(params=[self.log_precision], lr=.035),
            dict(params=[self.reserve], lr=.05),
        ], fused=True)

    def reset(self, batch, training):
        self.training = training
        self.events = []
        self.index = 0
        self.keys = torch.empty(batch, 64, 16, device="cuda")
        self.codes = torch.empty(batch, 64, dtype=torch.long, device="cuda")
        self.bank = F.pad(self.coefficients.detach(), (0, 0, 0, 1))
        self.precision = F.pad(self.log_precision.detach().exp(), (0, 1))

    @staticmethod
    def lookup(scores, code, bank, precision):
        # Continuous similarity; resolution and output of each write learned.
        strength = ((scores - 1.) * precision[code].unsqueeze(1)).exp()
        return strength @ bank[code]

    @torch.no_grad()
    def act(self, slot, channel, price, offer):
        t = self.index
        if t == self.keys.size(1):
            self.keys = torch.cat((self.keys, torch.empty_like(self.keys)), 1)
            self.codes = torch.cat((self.codes, torch.empty_like(self.codes)), 1)
        self.keys[:, t].copy_(slot)
        if t:
            sim = slot[:, None] @ self.keys[:, :t].mT
            h = self.lookup(sim, self.codes[:, :t], self.bank, self.precision).squeeze(1)
        else:
            h = slot.new_zeros(len(slot), 6)

        # Conditional expectation of the optimal answer after the next write.
        # Evaluate the same answer on both outcomes as a calibration control
        # for the no-information value. A write that never changes the optimal
        # answer has zero local information value.
        pos = h[:, 2:].gather(1, channel[:, None]).sigmoid()
        lo = (h[:, :2] + self.bank[2*channel, :2]).sigmoid()
        hi = (h[:, :2] + self.bank[2*channel+1, :2]).sigmoid()
        after = torch.lerp(lo.amax(1), hi.amax(1), pos[:, 0])
        before = torch.lerp(lo, hi, pos).amax(1)
        margin = after - before - price
        cutoff = F.softplus(self.reserve[channel])
        q = h[:, :2].sigmoid()
        forecast = torch.where(offer.bool(), before + (margin-cutoff).relu(), q.amax(1))
        answer = q.argmax(1).float()
        if self.training:
            # Persistent exploration supplies new evidence on the least
            # attractive channels, as well as both terminal actions.
            buy = torch.bernoulli(.08 + .84 * ((margin-cutoff)/.04).sigmoid())
            answer = torch.bernoulli(.16 + .68*answer)
        else:
            buy = (margin > cutoff).float()
        action = torch.where(offer.bool(), buy, answer)
        self.current = channel, offer, action, margin, forecast
        return action

    @torch.no_grad()
    def observe(self, cue, reward):
        channel, offer, action, margin, forecast = self.current
        observed = torch.where(offer.bool(), cue != 0, reward != .5)
        code = torch.where(offer.bool(), 2*channel + (cue > 0).long(),
                           8 + 2*action.long() + (reward > .5).long())
        self.codes[:, self.index].copy_(torch.where(observed, code, 12))
        self.index += 1
        if self.training:
            self.events.append((channel, offer, action, margin, forecast, cue, reward))

    def finish(self):
        if not self.training:
            return
        channel, offer, action, margin, forecast, cue, reward = (
            torch.stack(col, 1) for col in zip(*self.events)
        )
        keys = self.keys[:, :self.index]
        codes = self.codes[:, :self.index]
        # Strict causality. Re-evaluate every prediction with prior writes
        # attached so delayed verification trains the original write vector.
        sim = keys @ keys.mT
        temp = F.pad(self.log_precision.exp(), (0, 1))[codes]
        attention = ((sim-1.) * temp.unsqueeze(1)).exp().tril(-1)
        h = attention @ F.pad(self.coefficients, (0, 0, 0, 1))[codes]
        outcome = h[:, :, :2].gather(2, action.long().unsqueeze(2)).squeeze(2)
        source = h[:, :, 2:].gather(2, channel.unsqueeze(2)).squeeze(2)
        hit_loss = F.binary_cross_entropy_with_logits(outcome, reward*(1-offer), reduction="none")
        cue_loss = F.binary_cross_entropy_with_logits(source, (cue+1)*.5, reduction="none")
        verified = (hit_loss*(1-offer) + cue_loss*cue.abs()).mean()

        # The successor forecast uses the updated memory. Full undiscounted
        # eligibility is evaluated by summing suffix TD errors. At the final
        # step all predicted improvements settle against observed payoffs.
        delta = reward + F.pad(forecast[:, 1:], (0, 1)) - forecast
        credit = delta.flip(1).cumsum(1).flip(1)
        credit = (credit - credit.mean(0)) * (len(credit)/(len(credit)-1))
        probability = .08 + .84*((margin-F.softplus(self.reserve[channel]))/.04).sigmoid()
        neglog = F.binary_cross_entropy(probability, action, reduction="none")
        loss = verified + (neglog*offer*credit).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()


def make_agent():
    return Bellman()
