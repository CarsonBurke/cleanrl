"""StackedTD7 whose actor climbs pay and what its rows go on to teach, as one objective. State: observation, weights and their doubt.

Doubt    C = (n F + p)^-1 over the critic's last weights w, F the information a lived turn brings (psi psi' / v, psi = phi(s,a) - g phi(s', mu(s'))), v the
         mean squared miss times how much the misses of an episode hang together, p from the size of w.
Price    of one more row, over the life still ahead: i(psi) = psi' Omega psi / (v + psi' C psi),  Omega = integral ds C_s W_s C_s,  C_s = (p + (n + s) F)^-1.
         W_s is half the bend, in the critic's weights, of the best the acts can do: H_mm(m, news by then), H the best reply inside the act limits. It is the
         limit of the exact gain H(m, sqrt(b + t^2)) - H(m, sqrt(b)) for a small row, so time, weights and acts all flow: nothing is drawn, no act is
         chosen from a list, and it costs one matrix product a batch.
         The acts of age s climb pay and what is then still to be learnt. So m and K of age s hold the slope and bend of telling with Omega_s, the part of the
         integral after s, and the sweep runs back from the end of life. Today's bend put in at every age instead can turn a hill into a valley (Astra's).
Ahead    a second critic of two outputs learns what the rows after this one teach: T = i(row) + g T(next), R = T - b(s, a), b the price of
         phi(s,a) - g phi(s, mu(s)), which the actor climbs in closed form. The actor climbs Q + b + R.

Held by hand, not derived: g (TD7's), the copy every 250 updates (at which the doubt is read anew), joints of one place re-chosen one by one.
Left out: that the acts of later ages bring other rows (F is held), and the slope of R in the sweep.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from cleanrl.shared.td7_stack import LearnerArm, StackedTD7, actor_net, adam, critic_keys, critic_net, kind, lap_huber, views, zs_net, zsa_net

STEPS, PLACES, EPISODES, EPISODE = 8, 1024, 50, 1000


@dataclass
class WholeArm(LearnerArm):
    tell: bool = True
    """the actor climbs what its rows teach as well as pay"""
    later: bool = True
    """and what the rows after them teach"""


def clock(n, left, steps=STEPS):
    """(middles, lengths) of the stretches of turns ahead, even in log(n + s), in which every direction's worth is smooth."""
    edges = n * np.exp(np.linspace(0, math.log1p(left / n), steps + 1)) - n
    return (edges[1:] + edges[:-1]) / 2, np.diff(edges)


def memories(info, prior, n, s):
    """(nodes, heads, d, d): the doubt s turns ahead if rows go on bringing ``info`` a turn."""
    eye = torch.eye(info.shape[-1], device=info.device, dtype=info.dtype)
    s = torch.as_tensor(s, device=info.device, dtype=info.dtype)[:, None, None, None]
    return torch.cholesky_inverse(torch.linalg.cholesky(prior[:, None, None] * eye + (n + s) * info))


def reply_bend(m, spread, act, bend):
    """Second derivative in m of E max_z (g z - bend z^2 / 2), g ~ N(m, spread^2), z within the act limits. A valley (bend < 0) has its best replies at the
    two limits, and what counts is how likely g is to be where they change places."""
    low, high = -1 - act, 1 - act
    size = torch.where(bend.abs() < 1e-3 * spread, 1e-3 * spread, bend)  # the two forms meet at bend = 0
    hill = (torch.special.ndtr((size * high - m) / spread) - torch.special.ndtr((size * low - m) / spread)) / size
    valley = (high - low) * torch.exp(-0.5 * ((bend * (high + low) / 2 - m) / spread).square()) / (spread * math.sqrt(2 * math.pi))
    return torch.where(size > 0, hill, valley)


def omega(now, ahead, length, info, J, rest, m, act, bend, miss):
    """now (heads, d, d); ahead (steps, heads, d, d), length (steps,); info (heads, d, d) a turn brings; J (heads, places, joints, d) the slopes of the features in the acts, rest
    (heads, places, d) the row that staying brings; m, act, bend (heads, places, joints) of pay; miss (heads,) -> (heads, d, d)
    The news an act is chosen after holds the row being priced: one row's worth is always in the spread, without which a tie would be priced without end."""
    heads, places, joints, d = J.shape
    flat = J.reshape(heads, -1, d)
    noise = (miss[:, None] + ((rest @ now) * rest).sum(-1))[..., None]
    total, held = torch.zeros_like(now), flat @ now
    for C, step in zip(reversed(ahead), reversed(length.tolist())):
        inner = flat @ C
        spread = (((held - inner) * flat).sum(-1).clamp(min=0) + ((inner @ info) * inner).sum(-1)).view(heads, places, joints).clamp(min=1e-20).sqrt()

        def rate(total):  # what an age adds, given what is still ahead of it
            told = (flat @ total).view(heads, places, joints, d)
            slope = m + 2 * (told * rest[:, :, None]).sum(-1) / noise
            left = bend - 2 * (told * J).sum(-1) / noise
            return inner.mT @ (inner * (reply_bend(slope, spread, act, left) / (2 * places)).view(heads, -1, 1))

        total = total + step * rate(total + step / 2 * rate(total))
    return (total + total.mT) / 2


def price(psi, S):
    """(2 * arms, batch, d) rows -> (arms, batch), the mean of the twins"""
    worth = (torch.bmm(psi, S["omega"]) * psi).sum(-1) / (S["miss"][:, None] + (torch.bmm(psi, S["doubt"]) * psi).sum(-1))
    return worth.view(-1, 2, psi.shape[1]).mean(1)


class WholeLife(StackedTD7):
    """All arms live in step, unless none of them tells: then no doubt is read, and each may live and learn as much as it likes. The metrics after ``actor_loss`` hold: price of the rows, b at the actor's acts, R there, loss of the critic of what is ahead,
    and a nought."""

    def __init__(self, arms, inits, *a, life, **k):
        self.life, self.known, self.facts, self.dice = life, False, [], np.random.default_rng(arms[0].seed)
        super().__init__(arms, inits, *a, **k)

    def _members(self, net):
        return 2 * self.K if kind(net) in ("critic", "later") else self.K

    def _more_state(self):
        S, d, f32 = self.S, self.layouts["critic"][0]["q3.weight"][1][0] + 1, dict(device=self.device, dtype=torch.float32)
        assert not self.turns
        self.layouts["later"] = self.layouts["critic"]
        S["later"], S["later_target"], S["later_owner"] = S["critic"].clone(), S["critic"].clone(), S["critic_owner"]
        S["later_m"], S["later_v"] = torch.zeros_like(S["critic"]), torch.zeros_like(S["critic"])
        S["omega"], S["doubt"], S["miss"] = torch.zeros(2 * self.K, d, d, **f32), torch.zeros(2 * self.K, d, d, **f32), torch.ones(2 * self.K, **f32)
        S["running_ahead"], S["most_ahead"] = torch.zeros(self.K, **f32), torch.zeros(self.K, **f32)
        S["tell"] = torch.tensor([float(a.tell) for a in self.arms], **f32)
        S["ahead"] = torch.tensor([float(a.tell and a.later) for a in self.arms], **f32)

    def _nets(self):
        return {name: views(self.S[name], self.layouts[kind(name)][0], self._members(name))
                for name in ("actor", "actor_target", "critic", "critic_target", "later", "later_target", "encoder", "fixed_encoder", "fixed_encoder_target")}

    @staticmethod
    def _keys(critic, encoder, state, zs, action, want):
        return F.pad(critic_keys(critic, state, action, zsa_net(encoder, zs, action), zs, want), (0, 1), value=1.0)

    def _core(self, S, update_actor):
        net, tables = self._nets(), {name: table for name, (table, _) in self.layouts.items()}
        at = lambda x: x.index_select(1, S["slot"]).squeeze(1)
        plan = S["schedule"].index_select(0, S["slot"]).squeeze(0)
        on, encoder_on, actor_on = plan[0] > 0, plan[6] > 0, plan[9] > 0
        s, a, K = self.state_dim, self.action_dim, self.K
        batch = S["batch"]
        state, action, next_state = batch[..., :s], batch[..., s : s + a], batch[..., s + a : 2 * s + a]
        reward, alive, p = batch[..., -2], batch[..., -1], at(S["wants"])[:, 0]

        def encoder_loss(params):
            with torch.no_grad():
                next_zs = zs_net(params, next_state)
            loss = (zsa_net(params, zs_net(params, state), action) - next_zs).square().mean((1, 2))
            return loss.sum(), loss

        grads, (_, encoder_losses) = torch.func.grad_and_value(encoder_loss, has_aux=True)(net["encoder"])
        adam(S["encoder"], S["encoder_m"], S["encoder_v"], grads, S["encoder_owner"], encoder_on, plan[7], plan[8])

        # Pay, as TD7 has it
        seen = net["fixed_encoder_target"]
        zs2 = zs_net(seen, next_state)
        clean2 = actor_net(net["actor_target"], next_state, zs2, p)[0]
        smooth2 = (clean2 + (at(S["noise"]) * self.target_noise).clamp(-self.noise_clip, self.noise_clip)).clamp(-1, 1)
        worth = critic_net(net["critic_target"], next_state, smooth2, zsa_net(seen, zs2, smooth2), zs2, p)[..., 0].amin(1)
        worth = torch.minimum(torch.maximum(worth, S["min_target"][:, None]), S["max_target"][:, None])
        target = reward + alive * self.gamma * worth
        here = net["fixed_encoder"]
        zs = zs_net(here, state)
        zsa = zsa_net(here, zs, action)

        def critic_loss(params):
            value = critic_net(params, state, action, zsa, zs, p)[..., 0]
            td = (value - target[:, None]).abs()
            loss = lap_huber(td, self.min_priority)
            return loss.sum(), (loss, td, value.mean((1, 2)))

        grads, (_, (critic_losses, td, q_mean)) = torch.func.grad_and_value(critic_loss, has_aux=True)(net["critic"])
        new_critic = adam(S["critic"], S["critic_m"], S["critic_v"], grads, S["critic_owner"], on, plan[1], plan[2])
        keep = lambda name, new: S[name].copy_(torch.where(on, new, S[name]))
        priority = td.amax(1).clamp(min=self.min_priority).pow(self.lap_alpha)
        S["priority"].copy_(priority)
        keep("max_priority", torch.maximum(S["max_priority"], priority.amax(1)))
        keep("running_max", torch.maximum(S["running_max"], target.amax(1)))
        keep("running_min", torch.minimum(S["running_min"], target.amin(1)))
        S["on"].copy_(plan[0])

        # What this row and those after it teach
        critic = views(new_critic, tables["critic"], 2 * K)
        now = actor_net(net["actor"], state, zs, p)[0]
        stay = self.gamma * self._keys(critic, here, state, zs, now, p)
        lived = self._keys(critic, here, state, zs, action, p)
        zs_next = zs_net(here, next_state)
        onward = self.gamma * self._keys(critic, here, next_state, zs_next, actor_net(net["actor"], next_state, zs_next, p)[0], p)
        told, stand_in = price(lived - alive.repeat_interleave(2, 0)[..., None] * onward, S), price(lived - stay, S)
        # read as pay is, the lower twin within what targets have held: the actor climbs this too, and climbed the errors of the twins' mean without end
        after = critic_net(net["later_target"], next_state, clean2, zsa_net(seen, zs2, clean2), zs2, p)[..., 0].amin(1)
        after = alive * self.gamma * torch.minimum(after.clamp(min=0), S["most_ahead"][:, None])
        keep("running_ahead", torch.maximum(S["running_ahead"], (told + after).amax(1)))
        ahead = torch.stack([told + after, told + after - stand_in], -1)

        def later_loss(params):
            loss = (critic_net(params, state, action, zsa, zs, p)[..., :2] - ahead[:, None]).square().mean((1, 2, 3))
            return loss.sum(), loss

        grads, (_, later_losses) = torch.func.grad_and_value(later_loss, has_aux=True)(net["later"])
        new_later = adam(S["later"], S["later_m"], S["later_v"], grads, S["later_owner"], on, plan[1], plan[2])
        if not update_actor:
            S["slot"].add_(1)
            return
        later = views(new_later, tables["later"], 2 * K)

        def actor_loss(params):
            act = actor_net(params, state, zs, p)[0]
            zsa = zsa_net(here, zs, act)
            keys = F.pad(critic_keys(critic, state, act, zsa, zs, p), (0, 1), value=1.0)
            pay = (keys @ torch.cat([critic[7], critic[8]], 1)[..., :1]).squeeze(-1).view(K, 2, -1).mean((1, 2))
            b = price(keys - stay, S).mean(1)
            rest = critic_net(later, state, act, zsa, zs, p)[..., 1].mean((1, 2))
            loss = -(pay + S["tell"] * b + S["ahead"] * rest)
            return loss.sum(), (loss, b, rest)

        grads, (_, (actor_losses, b, rest)) = torch.func.grad_and_value(actor_loss, has_aux=True)(net["actor"])
        adam(S["actor"], S["actor_m"], S["actor_v"], grads, S["actor_owner"], actor_on, plan[3], plan[4])
        facts = torch.stack([encoder_losses, critic_losses, q_mean, actor_losses, told.mean(1), b, rest, later_losses, torch.zeros_like(b)], 1)
        S["metrics"].copy_(torch.where(on[:, None], facts, S["metrics"]))
        S["slot"].add_(1)

    def train(self, counts):
        self.telling = any(arm.tell for arm in self.arms)
        assert not self.telling or len(set(self.size)) == 1, "the arms live in step"
        if self.telling and not self.known and any(counts):
            self.refresh_doubt()
            self.known = True
        super().train(counts)

    def hard_update(self, which):
        super().hard_update(which)
        if not self.telling:
            return
        assert len(which) == self.K
        self.S["later_target"].copy_(self.S["later"])
        self.S["most_ahead"].copy_(self.S["running_ahead"])

    def _has_turn(self, k, t):
        """The doubt is read half way between two copies: right after one the critic has not yet learnt on the encoder it is given."""
        return self.telling and t % 250 == 124

    def _turn(self, arms):
        assert len(arms) == self.K
        self.refresh_doubt()

    @torch.no_grad()
    def refresh_doubt(self):
        S, net, K, s, a, n = self.S, self._nets(), self.K, self.state_dim, self.action_dim, self.size[0]
        critic, here, actor = net["critic"], net["fixed_encoder"], net["actor"]
        want = lambda x: torch.eye(self.want_dim, device=self.device)[0].expand(*x.shape[:2], -1)

        def acting(state):
            zs = zs_net(here, state)
            return zs, actor_net(actor, state, zs, want(state))[0]

        w = torch.cat([critic[7], critic[8]], 1)[..., 0]  # (heads, d)
        episodes = self.dice.permutation(n // EPISODE)[:EPISODES]
        info, miss, joint, mean, size, count = 0, 0, 0, 0, 0, len(episodes) * EPISODE
        for few in np.array_split(episodes, -(-len(episodes) // 10)):
            index = torch.from_numpy((few[:, None] * EPISODE + np.arange(EPISODE)).ravel()).to(self.device)
            rows = self.rows[:, index]
            state, action, state2, reward, alive = rows[..., :s], rows[..., s : s + a], rows[..., s + a : 2 * s + a], rows[..., -2], rows[..., -1:]
            zs, (zs2, action2) = zs_net(here, state), acting(state2)
            psi = self._keys(critic, here, state, zs, action, want(state))
            psi = psi - self.gamma * alive.repeat_interleave(2, 0) * self._keys(critic, here, state2, zs2, action2, want(state2))
            error = reward.repeat_interleave(2, 0) - (psi @ w[..., None]).squeeze(-1)
            push = psi * error[..., None]
            info, miss = info + psi.mT @ psi, miss + error.square().sum(1)
            by_life = push.view(2 * K, len(few), EPISODE, -1).sum(2)
            joint, mean, size = joint + by_life.square().sum(1), mean + by_life.sum(1), size + push.square().sum(1)
        each = info.diagonal(dim1=1, dim2=2).clamp(min=1e-9)
        joint = (joint - mean.square() / len(episodes)) * len(episodes) / max(len(episodes) - 1, 1)
        hang = ((joint / each).sum(1) / (size / each).sum(1).clamp(min=1e-30)).clamp(min=1.0)
        miss = (miss / count * hang).clamp(min=1e-12)
        info, prior = (info / count / miss[:, None, None]).double(), 1 / w.square().mean(1).double()
        info = (info + info.mT) / 2
        middle, length = clock(n, max(self.life - n, 1))
        doubt = memories(info, prior, n, np.concatenate([[0.0], middle])).float()

        # slope and bend of pay at lived places, joint by joint
        state = self.rows[:, torch.from_numpy(self.dice.integers(0, n, PLACES)).to(self.device)]
        state = state[..., :s]
        zs, act = acting(state)
        many = lambda x: x.repeat_interleave(a, 1)
        state6, zs6, act6 = many(state), many(zs), many(act)
        each = torch.eye(a, device=self.device).repeat(PLACES, 1).expand(K, -1, -1)
        keys = lambda x: self._keys(critic, here, state6, zs6, x, want(state6))
        slope = lambda x: torch.func.jvp(keys, (x,), (each,))
        (phi, J), (_, J2) = torch.func.jvp(slope, (act6,), (each,))
        shape = (2 * K, PLACES, a)
        m, bend = ((x @ w[..., None]).view(shape) for x in (J, -J2))
        rest = (1 - self.gamma) * phi.view(*shape, -1)[:, :, 0]
        total = omega(doubt[0], doubt[1:], torch.from_numpy(length), info.float(), J.view(*shape, -1), rest, m, act.repeat_interleave(2, 0), bend, miss)
        S["omega"].copy_(total), S["doubt"].copy_(doubt[0]), S["miss"].copy_(miss)
        if self.steps[0] % 5000 < 250:
            J = J.view(*shape, -1)
            spread = ((J @ doubt[0][:, None]) * J).sum(-1).sqrt()
            told = 2 * ((J @ total[:, None]) * J).sum(-1) / miss[:, None, None]
            facts = dict(miss=miss, hang_together=hang, slope_known_over_spread=(m.abs() / spread).flatten(1).median(1)[0], bend_of_pay=bend.mean((1, 2)),
                         valleys_of_pay=(bend < 0).float().mean((1, 2)), bend_of_telling=told.mean((1, 2)), valleys_of_both=(bend < told).float().mean((1, 2)),
                         a_turn_teaches=(info.float() * total).sum((1, 2)))
            self.facts.append((n, list(facts), torch.stack(list(facts.values())).view(len(facts), K, 2).mean(2)))

    def pop_facts(self):
        """[(arm, rows lived, {name: value})] since the last call"""
        out = [(k, n, {name: x[k] for name, x in zip(names, values)}) for n, names, values in ((n, names, v.tolist()) for n, names, v in self.facts) for k in range(self.K)]
        self.facts = []
        return out
