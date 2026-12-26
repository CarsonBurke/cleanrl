"""StackedTD7 whose actor may climb a critic with its last layer solved over everything the arm has lived.

Everything else is TD7's own: the critic still learns by its gradient (that is where the keys come from), with the same targets, batches and copies.
Every ``solve_every`` updates the hidden layers of the critic and the encoder they read are frozen as they are, all rows of the life are read
through them, and the two last layers are solved at once:

    w_j . h_j(s, a) = r + gamma * w_m . h_m(s', a'),   m the twin with the lower claim at (s', a'), chosen again after each solve
    solve = "today": a' is what the policy does now at s', with TD7's target noise;  "lived": what was done there (rows without a next act are left out)
    form = "instrument": the miss is written along h_j (LSTD);  "error": along the difference of the two keys (least squares of the miss)

The start of both is TD7's own last layer, held with the weight of ``ridge`` rows.
"""

import time
from dataclasses import dataclass

import torch

from cleanrl.shared.td7_stack import LearnerArm, StackedTD7, actor_net, critic_keys, kind, views, zs_net, zsa_net

BLOCK = 2048  # rows whose products are summed in float32 before they join the float64 sums
TOGETHER = 1  # arms solved at once: 2 x 2 x 257 numbers for each row they have lived, and four at once took no less time than one by one


@dataclass
class SolvedArm(LearnerArm):
    solve: str = ""
    """the last layer the actor climbs: "" TD7's own, "today" or "lived" solved over the whole life"""
    solve_every: int = 250
    ridge: float = 100.0
    rounds: int = 2
    form: str = "instrument"


class SolvedTD7(StackedTD7):
    def _more_state(self):
        S = self.S
        S["judge"], S["judge_encoder"] = S["critic"].clone(), S["fixed_encoder"].clone()
        S["solved"] = torch.zeros(self.K, dtype=torch.bool, device=self.device)
        self.any_solved = any(a.solve for a in self.arms)
        self.solve_seconds, self.facts = 0.0, []
        assert all(a.solve in ("", "today", "lived") and a.solve_every % 2 == 0 and a.form in ("instrument", "error") for a in self.arms)

    def _judge(self, S, net, new_critic, state, fixed_zs):
        if not self.any_solved:
            return super()._judge(S, net, new_critic, state, fixed_zs)
        mine = lambda net, solved, own: torch.where(S["solved"][S[net + "_owner"].int()], solved, own)
        encoder = views(mine("encoder", S["judge_encoder"], S["fixed_encoder"]), self.layouts["encoder"][0], self.K)
        return views(mine("critic", S["judge"], new_critic), self.layouts["critic"][0], 2 * self.K), encoder, zs_net(encoder, state)

    def _has_turn(self, k, t):
        return bool(self.arms[k].solve) and t % self.arms[k].solve_every == 0

    def _turn(self, ks):
        torch.cuda.synchronize()
        began, rough = time.perf_counter(), torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False  # ten bits are too few for sums that are to be solved
        alike = [[k for k in ks if self.arms[k].solve == solve] for solve in ("today", "lived")]
        for group in [some[i : i + TOGETHER] for some in alike for i in range(0, len(some), TOGETHER)]:
            w, facts = self.solve(group)
            self.facts.append((group, [self.size[k] for k in group], facts))
            self.adopt(group, w)
        torch.backends.cuda.matmul.allow_tf32 = rough
        torch.cuda.synchronize()
        self.solve_seconds += time.perf_counter() - began

    # ---- one group of arms ----------------------------------------------------------------------------------------------------------------
    def _of(self, net, ks):
        if not torch.is_tensor(ks):
            ks = torch.tensor(ks, device=self.device)
        return [x.view(self.K, -1, *x.shape[1:])[ks].flatten(0, 1) for x in views(self.S[net], self.layouts[kind(net)][0], self._members(net))]

    def own_last_layer(self, ks):
        """TD7's last layer for pay, (arms, 2, hidden + 1), the constant last."""
        q3, bias = self._of("critic", ks)[-2:]
        return torch.cat([q3[..., 0], bias[..., 0]], 1).view(len(ks), 2, -1).double()

    def keys(self, ks, state, action, nets=None):
        """(arms, 2, batch, hidden + 1) at (arms, batch, .) states and acts, through the critic and the encoder as they are now."""
        encoder, critic = nets or (self._of("fixed_encoder", ks), self._of("critic", ks))
        zs, want = zs_net(encoder, state), self.pay(state)
        h = critic_keys(critic, state, action, zsa_net(encoder, zs, action), zs, want)
        return torch.cat([h, torch.ones_like(h[..., :1])], 2).view(len(ks), 2, state.shape[1], -1)

    def pay(self, state):
        want = torch.zeros(*state.shape[:2], self.want_dim, device=self.device)
        want[..., 0] = 1
        return want

    def policy(self, ks, state, nets=None):
        encoder, actor = nets or (self._of("fixed_encoder", ks), self._of("actor", ks))
        return actor_net(actor, state, zs_net(encoder, state), self.pay(state))[0]

    @torch.no_grad()
    def read(self, ks, solve):
        """Every row of the lives of ``ks``: keys, the keys that follow (0 where nothing does), pay; what is no fact is 0 throughout.
        Nothing here waits for the card: where other jobs share it, each wait costs their turn of some 20 ms."""
        s, a = self.state_dim, self.action_dim
        rows = -(-max(self.size[k] for k in ks) // BLOCK) * BLOCK
        size, ks = torch.tensor([[self.size[k] for k in ks], ks], device=self.device)
        encoder, critic, actor = (self._of(net, ks) for net in ("fixed_encoder", "critic", "actor"))
        here, after, pays = [], [], []
        for lo in range(0, rows, 8 * BLOCK):
            hi = min(rows, lo + 8 * BLOCK)
            row = self.rows[ks, lo:hi]
            state, action, state2, pay, goes_on = row[..., :s], row[..., s : s + a], row[..., s + a : 2 * s + a], row[..., -2], row[..., -1]
            place = torch.arange(lo, hi, device=self.device)
            fact = place < size[:, None]
            if solve == "lived":
                then = self.rows[ks, lo + 1 : hi + 1]
                if then.shape[1] < hi - lo:
                    then = torch.cat([then, torch.zeros_like(then[:, :1])], 1)
                action2 = then[..., s : s + a]
                fact = fact & ((goes_on == 0) | ((then[..., :s] == state2).all(-1) & (place + 1 < size[:, None])))
            else:
                noise = (torch.randn_like(action) * self.target_noise).clamp(-self.noise_clip, self.noise_clip)
                action2 = (self.policy(ks, state2, (encoder, actor)) + noise).clamp(-1, 1)
            here.append(self.keys(ks, state, action, (encoder, critic)) * fact[:, None, :, None])
            after.append(self.keys(ks, state2, action2, (encoder, critic)) * (fact * goes_on)[:, None, :, None])
            pays.append(pay * fact)
        return torch.cat(here, 2), torch.cat(after, 2), torch.cat(pays, 1)

    @torch.no_grad()
    def solve(self, ks, solve=None, form=None, ridge=None, rounds=None, read=None):
        """The arms of one call share the first one's rule. -> last layers (arms, 2, hidden + 1) in float64, and per arm: rms of the miss before and after, mean claim before and after, largest claim."""
        first = self.arms[ks[0]]
        solve, form, ridge, rounds = solve or first.solve, form or first.form, first.ridge if ridge is None else ridge, rounds or first.rounds
        here, after, pay = read or self.read(ks, solve)
        A, _, n, d = here.shape
        blocks = lambda x: x.reshape(-1, BLOCK, x.shape[-1])

        def product(x, y):
            """(arms, n, i), (arms, n, j) -> (arms, i, j)"""
            return torch.bmm(blocks(x).mT, blocks(y)).view(A, -1, x.shape[-1], y.shape[-1]).sum(1, dtype=torch.float64)

        own = w = self.own_last_layer(ks)
        claims = lambda keys, w: (keys @ w.float()[..., None]).squeeze(-1)  # (arms, 2, n)
        same = [product(here[:, j], here[:, j]) for j in range(2)]
        paid = [product(here[:, j], pay[..., None])[..., 0] for j in range(2)]
        facts = (here[:, 0, :, -1]).sum(1)
        hold = ridge * torch.stack([x.diagonal(dim1=1, dim2=2).sum(1) for x in same], 1).mean(1) / facts / d
        miss = lambda w: ((claims(here, w) - pay[:, None] - self.gamma * claims(after, w).amin(1, keepdim=True)).square().sum((1, 2)) / (2 * facts)).sqrt()  # noqa: E731
        before = miss(w)
        for _ in range(rounds):
            lower = claims(after, w)
            lower = torch.stack([lower[:, 0] <= lower[:, 1], lower[:, 0] > lower[:, 1]], 1)
            then = [after[:, i] * lower[:, i, :, None] for i in range(2)]
            M, b = torch.zeros(A, 2 * d, 2 * d, dtype=torch.float64, device=self.device), torch.zeros(A, 2 * d, dtype=torch.float64, device=self.device)
            part = [slice(0, d), slice(d, 2 * d)]
            for j in range(2):
                M[:, part[j], part[j]] += same[j]
                b[:, part[j]] += paid[j]
                for i in range(2):
                    cross = self.gamma * product(here[:, j], then[i])
                    M[:, part[j], part[i]] -= cross
                    if form == "error":
                        M[:, part[i], part[j]] -= cross.mT
                if form == "error":
                    M[:, part[j], part[j]] += 2 * self.gamma**2 * product(then[j], then[j])
                    b[:, part[j]] -= 2 * self.gamma * product(then[j], pay[..., None])[..., 0]
            M.diagonal(dim1=1, dim2=2).add_(hold[:, None])
            w = torch.linalg.solve_ex(M, b + hold[:, None] * own.flatten(1))[0].view(A, 2, d)
        said = claims(here, w)
        return w, torch.stack([before, miss(w), claims(here, own).sum((1, 2)) / (2 * facts), said.sum((1, 2)) / (2 * facts), said.amax((1, 2))], 1)

    @torch.no_grad()
    def adopt(self, ks, w):
        """The critic and encoder as they are now, with ``w`` for a last layer, are what the actors of ``ks`` climb from here on."""
        for to, source in (("judge", "critic"), ("judge_encoder", "fixed_encoder")):
            into, at = views(self.S[to], self.layouts[kind(source)][0], self._members(source)), torch.tensor(ks, device=self.device)
            for x, y in zip(into, self._of(source, at)):
                x.view(self.K, -1, *x.shape[1:])[at] = y.view(len(ks), -1, *x.shape[1:])
        q3, bias = (x.view(self.K, 2, *x.shape[1:]) for x in views(self.S["judge"], self.layouts["critic"][0], 2 * self.K)[-2:])
        q3[ks, :, :, 0], bias[ks, :, 0, 0] = w[..., :-1].float(), w[..., -1].float()
        self.S["solved"][ks] = True

    def pop_facts(self):
        """[(arm, rows it had, (miss before, after, mean claim before, after, largest claim))] since the last call."""
        out = [(k, n, row) for ks, sizes, facts in self.facts for k, n, row in zip(ks, sizes, facts.tolist())]
        self.facts = []
        return out

