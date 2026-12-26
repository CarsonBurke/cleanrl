"""StackedTD7 whose critic may claim a rate of pay for the whole life, and what each act is worth beside it, instead of a discounted sum.

Rate         q(s, a) = r - rate + v(s'), no discount. The rate is what a claim leaves over on the rows, rate = mean(r + v(s') - q(s, a)) under the copied
             networks, so it is right whatever policy made the rows. The equation leaves the level of q free; ``LEVEL`` holds it at nought and changes no
             order of acts.
Hope         The claim wanted is the one with the highest  rate - eta * (squared Bellman errors on the record)  (belief/bamdp/BamdpSecondHead.lean). With the
             rate put in as above and v(s') summed over the record as v(s), its first term is mean(v(s) - q(s, a)): the claim at the act the actor
             would take now is raised, the one at the act lived is lowered. The errors are a sum over the record, so beside the critic's mean loss
             the term weighs ``hope`` / rows lived. Nothing says how unknown an act is: what the rows pin down stays, the rest rises.
             With a discount the same two lines give the same term.
Second head  not here. It is there to take the chance out of the error when the gradient goes through v(s'); here v(s') is read from copied networks, as in
             TD7, and the chance in it has no gradient.

An arm with gamma < 1, rate = False and hope = 0 is TD7 as StackedTD7 has it (tests/test_td7_rate.py). Wants are pay alone.
"""

from dataclasses import dataclass

import torch

from cleanrl.shared.td7_stack import BETA1, BETA2, EPS, LearnerArm, StackedTD7, actor_net, adam, critic_net, judge, kind, lap_huber, views, zs_net, zsa_net

AVERAGE = 0.005  # one batch's share in the running rate
LEVEL = 0.1  # of the copied critic's mean claim, the share taken out by the next copy


@dataclass
class RateArm(LearnerArm):
    rate: bool = False
    hope: float = 0.0


class RateTD7(StackedTD7):
    """The metrics ``pay_became`` and ``pay_gain`` hold the rate and mean(v(s) - q(s, a))."""

    def _more_state(self):
        S, f32 = self.S, dict(device=self.device, dtype=torch.float32)
        assert not self.turns and not any(a.play for a in self.arms)
        S["by_rate"] = torch.tensor([a.rate for a in self.arms], device=self.device)
        S["gamma"] = torch.tensor([1.0 if a.rate else self.gamma for a in self.arms], **f32)
        S["rate"], S["pull"] = torch.zeros(self.K, **f32), torch.zeros(self.K, **f32)

    def append(self, counts):
        super().append(counts)
        self.S["pull"].copy_(torch.tensor([a.hope / max(n, 1) for a, n in zip(self.arms, self.size)]))

    def _climbed(self, S, critic):
        """The critic the actor climbs."""
        return critic

    def _core(self, S, update_actor):
        tables = {name: table for name, (table, _) in self.layouts.items()}
        net = {name: views(S[name], tables[kind(name)], self._members(name)) for name in ("actor", "actor_target", "critic", "critic_target", "encoder", "fixed_encoder", "fixed_encoder_target")}
        at = lambda x: x.index_select(1, S["slot"]).squeeze(1)
        plan = S["schedule"].index_select(0, S["slot"]).squeeze(0)
        on, encoder_on, actor_on = plan[0] > 0, plan[6] > 0, plan[9] > 0
        s, a, K, n = self.state_dim, self.action_dim, self.K, self.batch_size
        batch = S["batch"]
        state, action, next_state = batch[..., :s], batch[..., s : s + a], batch[..., s + a : 2 * s + a]
        reward, alive = batch[..., -2], batch[..., -1]
        p = at(S["wants"])[:, 0]  # pay, in every row

        def encoder_loss(params):
            with torch.no_grad():
                next_zs = zs_net(params, next_state)
            loss = ((zsa_net(params, zs_net(params, state), action) - next_zs).square() * alive[..., None]).mean((1, 2))
            return loss.sum(), loss

        grads, (_, encoder_losses) = torch.func.grad_and_value(encoder_loss, has_aux=True)(net["encoder"])
        adam(S["encoder"], S["encoder_m"], S["encoder_v"], grads, S["encoder_owner"], encoder_on, plan[7], plan[8])

        # The equation, read from the copied networks
        noise = (at(S["noise"]) * self.target_noise).clamp(-self.noise_clip, self.noise_clip)
        read = lambda x: torch.where(S["mean_target"][:, None], x.mean(1), x.amin(1))
        copied, seen = net["critic_target"], net["fixed_encoder_target"]
        zs2 = zs_net(seen, next_state)
        action2 = (actor_net(net["actor_target"], next_state, zs2, p)[0] + noise).clamp(-1, 1)
        zs1 = zs_net(seen, state)
        both = lambda x, y: torch.cat([x, y], 1)
        zs12, action12 = both(zs2, zs1), both(action2, action)
        claims = read(judge(critic_net(copied, both(next_state, state), action12, zsa_net(seen, zs12, action12), zs12, both(p, p)), both(p, p)))
        worth, before = claims[:, :n], claims[:, n:]
        bounded = lambda x: torch.minimum(torch.maximum(x, S["min_target"][:, None]), S["max_target"][:, None])
        worth, before = bounded(worth), bounded(before)
        # An ended life goes on at nought with a discount; without one, at the worst claim among these rows.
        ahead = torch.where(alive > 0, worth, torch.where(S["by_rate"], worth.amin(1), torch.zeros_like(S["rate"]))[:, None])
        # The rate is read where life goes on: a death lowers the claim of the act that led to it, not the rate of all the others.
        left = ((reward + ahead - (1 - LEVEL) * before) * alive).sum(1) / alive.sum(1).clamp(min=1)
        rate = torch.where(S["by_rate"], S["rate"] + AVERAGE * (left - S["rate"]), torch.zeros_like(left))
        target = reward - rate[:, None] + S["gamma"][:, None] * ahead
        fixed_zs = zs_net(net["fixed_encoder"], state)
        now = actor_net(net["actor"], state, fixed_zs, p)[0]
        lived_and_now, zs_twice = both(action, now), both(fixed_zs, fixed_zs)
        zsa_twice = zsa_net(net["fixed_encoder"], zs_twice, lived_and_now)

        def critic_loss(params):
            value = judge(critic_net(params, both(state, state), lived_and_now, zsa_twice, zs_twice, both(p, p)), both(p, p))  # (arms, 2, 2 * batch)
            lived, best = value[:, :, :n], value[:, :, n:]
            td = (lived - target[:, None]).abs()
            gap = (best - lived).mean((1, 2))
            loss = lap_huber(td, self.min_priority)
            return (loss - 2 * S["pull"] * gap).sum(), (loss, td, lived.mean((1, 2)), gap)  # twice: lap_huber sums the twins

        grads, (_, (critic_losses, td, q_mean, gap)) = torch.func.grad_and_value(critic_loss, has_aux=True)(net["critic"])
        new_critic = adam(S["critic"], S["critic_m"], S["critic_v"], grads, S["critic_owner"], on, plan[1], plan[2])
        keep = lambda name, new: S[name].copy_(torch.where(on, new, S[name]))
        priority = td.amax(1).clamp(min=self.min_priority).pow(self.lap_alpha)
        S["priority"].copy_(priority)
        keep("max_priority", torch.maximum(S["max_priority"], priority.amax(1)))
        keep("running_max", torch.maximum(S["running_max"], target.amax(1)))
        keep("running_min", torch.minimum(S["running_min"], target.amin(1)))
        keep("rate", rate)
        S["on"].copy_(plan[0])
        if not update_actor:
            S["slot"].add_(1)
            return

        eps, alpha = at(S["eps"]), S["log_alpha"].exp()
        critic = self._climbed(S, views(new_critic, tables["critic"], 2 * K))

        def actor_loss(params):
            mu, log_std = actor_net(params, state, fixed_zs, p)
            act = mu + log_std.exp() * eps
            psi = critic_net(critic, state, act, zsa_net(net["fixed_encoder"], fixed_zs, act), fixed_zs, p)
            loss = -judge(psi, p).mean((1, 2)) - alpha * log_std.sum(-1).mean(1)
            return loss.sum(), (loss, log_std)

        grads, (_, (actor_losses, log_std)) = torch.func.grad_and_value(actor_loss, has_aux=True)(net["actor"])
        new_actor = adam(S["actor"], S["actor_m"], S["actor_v"], grads, S["actor_owner"], actor_on, plan[3], plan[4])
        entropy = actor_net(views(new_actor, tables["actor"], K), state, fixed_zs, p)[1].sum(-1)
        g = -(alpha[:, None] * (self.target_entropy - entropy)).mean(1)
        m, v = BETA1 * S["log_alpha_m"] + (1 - BETA1) * g, BETA2 * S["log_alpha_v"] + (1 - BETA2) * g * g
        new = S["log_alpha"] - plan[5] * m / (v.sqrt() / plan[4] + EPS)
        for name, x in (("log_alpha", new), ("log_alpha_m", m), ("log_alpha_v", v)):
            S[name].copy_(torch.where(actor_on, x, S[name]))
        sigma = log_std.exp()
        facts = torch.stack([encoder_losses, critic_losses, q_mean, actor_losses, sigma.mean((1, 2)), sigma.amin((1, 2)), sigma.amax((1, 2)), rate, gap], 1)
        S["metrics"].copy_(torch.where(on[:, None], facts, S["metrics"]))
        S["slot"].add_(1)
