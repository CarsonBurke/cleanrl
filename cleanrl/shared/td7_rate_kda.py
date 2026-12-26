"""Withdrawn: no gain at 10 and 100 times its own size (job 47877, benchmarks/whole_life_v1/PRINCIPLE_LEARNER.md). Kept for that run.
A review found that it isn't the hope it says it is: stale keys, the present act held fixed, a wrong centre and too small a size; see there.

RateTD7 whose hope is read from the memory's own doubt instead of pushed into the critic by gradient.

The claim wanted is the one with the highest  rate - eta * (squared errors on the record).  With the critic's last hidden layer as keys, q = h . w, the error of
row i is  psi_i . w - r_i + rate,  psi_i = h(s_i, a_i) - h(s_i', the act the policy would take there now),  and the rate that fits best is  mean(r - psi . w).
Put in, the objective is a square in w, and its best claim lies

    dw = - P mean(psi) / (2 eta),     P = (sum of (psi_i - mean psi)(psi_i - mean psi)' + ridge)^-1

from the one that fits best. P is the uncertainty a Kalman write keeps for the keys. So hope is one read of the memory, along what present acts have that lived ones
had not. It fades as rows come in, and it carries what may come later, as psi holds the next state's key. The critic itself is RateTD7's and never sees it: only the
actor climbs q + h . dw.

No number is set but ``hope`` = 1:
  eta     balances the two terms of the theorem's loss, N eta (errors a true claim may have) + 4.5 J / eta, where those errors are about J s^2, J the nats
          learned and s^2 the variance of the critic's present errors: 1 / (2 eta) = s sqrt(N / 18), N the acts lived so far.
  ridge   Bayes' own: s^2 over the mean square of the last layer's weights.
Redone after every copy of the targets, on ``SAMPLE`` rows of the life drawn evenly and counted for all of them, so the cost doesn't grow with the life.
"""

from dataclasses import dataclass

import torch

from cleanrl.shared.td7_rate import RateArm, RateTD7
from cleanrl.shared.td7_stack import actor_net, critic_keys, kind, views, zs_net, zsa_net

SAMPLE = 16384


@dataclass
class KdaArm(RateArm):
    doubt: float = 0.0
    """times the hope that the theorem's balance gives; 0: none"""


class KdaRateTD7(RateTD7):
    def _more_state(self):
        super()._more_state()
        assert all(a.rate or not a.doubt for a in self.arms)
        hidden = self.layouts["critic"][0]["q3.weight"][1][0]
        self.S["lift"] = torch.zeros(2 * self.K, hidden, self.want_dim, device=self.device)  # beside q3.weight; only pay's column is ever filled
        self.facts = []

    def _climbed(self, S, critic):
        return [*critic[:7], critic[7] + S["lift"], *critic[8:]]

    @torch.no_grad()
    def hard_update(self, which):
        super().hard_update(which)
        for k, _ in which:
            if self.arms[k].doubt:
                self._lift(k)

    def _nets(self, name, k):
        """Arm k's own networks, with a leading dimension of one (the twins: two)."""
        parts = views(self.S[name], self.layouts[kind(name)][0], self._members(name))
        return [x[k * (x.shape[0] // self.K) : (k + 1) * (x.shape[0] // self.K)] for x in parts]

    def _lift(self, k):
        s, a, n = self.state_dim, self.action_dim, self.size[k]
        rows = self.rows[k, torch.randint(n, (SAMPLE,), device=self.device, generator=self.rng[k])]
        rows = rows[rows[:, -1] > 0][None]
        state, action, next_state, pay = rows[..., :s], rows[..., s : s + a], rows[..., s + a : 2 * s + a], rows[..., -2]
        actor, encoder, critic = (self._nets(name, k) for name in ("actor", "fixed_encoder", "critic"))
        want = torch.zeros(1, rows.shape[1], self.want_dim, device=self.device)
        want[..., 0] = 1

        def keys(state, action=None):
            zs = zs_net(encoder, state)
            action = actor_net(actor, state, zs, want)[0] if action is None else action
            return critic_keys(critic, state, action, zsa_net(encoder, zs, action), zs, want).double()

        lived, coming, now = keys(state, action), keys(next_state), keys(state)  # (2, rows, hidden)
        w = critic[7][:, :, :1].double()
        psi = lived - coming
        mean = psi.mean(1, keepdim=True)
        psi = psi - mean
        error = (psi @ w)[..., 0] - (pay - pay.mean()).double()
        spread = error.var(1)
        ridge = spread / w.square().mean((1, 2))
        gram = psi.transpose(1, 2) @ psi * (n / psi.shape[1]) + ridge[:, None, None] * torch.eye(psi.shape[2], device=self.device, dtype=torch.float64)
        root = torch.linalg.cholesky(gram)
        step = self.arms[k].doubt * (spread * n / 18).sqrt()
        lift = -torch.cholesky_solve(mean.transpose(1, 2), root) * step[:, None, None]
        self.S["lift"][2 * k : 2 * k + 2, :, 0] = lift[..., 0].float()
        nats = root.diagonal(dim1=1, dim2=2).log().sum(1) - 0.5 * psi.shape[2] * ridge.log()
        self.facts.append((k, n, torch.stack([(now @ lift).mean(), (lived @ lift).mean(), (now @ lift).std(), (now @ w).std(), -(mean @ lift).mean(), spread.mean().sqrt(), nats.mean()])))

    FACTS = ("lift_now", "lift_lived", "lift_spread", "claim_spread", "rate_hoped", "error", "nats")

    def pop_facts(self):
        """[(arm, acts lived, {name: value})] since the last call."""
        facts, self.facts = self.facts, []
        return [(k, n, dict(zip(self.FACTS, x.tolist()))) for k, n, x in facts]
