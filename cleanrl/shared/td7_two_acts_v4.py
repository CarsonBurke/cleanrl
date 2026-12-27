"""StackedTD7 with doubt over all of the critic's weights, and two actors: mu, whom the critic judges, and b, who lives.

Why two  The news of a row is counted from the act its critic takes for granted at the next place. With one actor for both (td7_whole_life.py) the actor stood for
         ever at that act, where telling has no slope, however much there was to learn beside it.
mu       is TD7's actor, untouched: it climbs pay, and is what the rows are finally used for.
b        climbs W(s, b), W = r + i(row) + g W(next, b): the pay and the learning of the life it lives, i the price of one more row over the life still ahead. W is
         learnt as TD7 learns pay, from the same rows. The part of i that hangs on the act, i(phi(s,b) - g phi(s,mu(s))), is climbed in closed form and
         the net holds the rest. Without the price b would be one more TD7 actor.
Doubt    C = (1 + n F)^-1 over all weights of the first twin (td7_tangent.py), each in units of the spread of its block's weights; F = psi psi' / v a lived turn,
         v the mean squared miss times how much the misses of an episode hang together. On kept lives it foretold the later movement of the act slopes
         within a factor of 1.7 with nothing fitted (exact_doubt.py).
Price    i(psi) = psi' Omega psi / (v + psi' C psi), Omega by the backward sweep of td7_whole_life.omega. Of Omega the strongest directions are kept, of C random mixtures
         (unbiased): two thin matrices are all that the captured update reads.
v2, after v1's three lives and a review, puts right what the objective is told, not how b is steered: slope and bend of pay are of the twins' mean, which both actors
climb; D is read as the twins' mean, as the A in it is (the lower one, taken at every step, sank it); one lone episode counts as hanging together, without which the
first uncertainty was far too small; every arm has its own dice. b can stand at the act limits though its own objective rates mu's act higher: this is logged, not patched.

v3: what later rows will bring is read from the rows b brings now, its last episode, and no longer from the mean of all rows lived; so are the places where later
acts will be used. b answers to the price, the price to b's rows, and the two settle. On a body small enough to solve (gap_to_best.py) this rule loses 3 to 8
percent more than the Bayes-optimal agent for lives of 10 to 100 turns, where the mean of the past lost up to 50 percent, and more the longer the life; to count
on later acts that follow whatever is learnt explores nothing, since each turn leaves the learning to the next.

v4: v1 to v3 had b climb Q_mu + i + R, with D = A_mu + i + g D(next, b) for what follows. Summed along a life the small errors of A_mu came to -50 to -75 for lives
in which b earned as much as mu, and R's slopes in the act were as large as pay's, the price's a hundredth: b was steered by the error and stood at the act limits for
20,000 turns. Rewards of b's own life correct W; nothing corrected D.

Held by hand: g (TD7's), acts and uncertainty renewed once an episode, the climb of later uses joint by joint near mu.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch

from cleanrl.shared.td7_stack import LearnerArm, StackedTD7, actor_net, adam, critic_net, kind, lap_huber, owners, views, zs_net, zsa_net
from cleanrl.shared.td7_tangent import spreads, tangent
from cleanrl.shared.td7_whole_life import EPISODE, clock, omega

SIZE, KEPT, MIXED, PLACES, EPISODES, NEAR = 4096, 512, 256, 256, 30, 0.03


@dataclass
class TwoActsArm(LearnerArm):
    tell: bool = True
    """the acts lived are b's; else mu's, and the arm is ``pay`` of td7_whole_life_stack"""
    blind: bool = False
    """a control: the price keeps its size on lived rows but its directions among the weights are shuffled, so b goes off as much without knowing where to"""


def inverse_root(A):
    """Lower L with L L' = 1 + A. In doubles only where singles do not get through."""
    A = A.clone()
    A.diagonal(dim1=-2, dim2=-1).add_(1)
    L, bad = torch.linalg.cholesky_ex(A)
    return torch.linalg.cholesky(A.double()).float() if bad.any() else L


class TwoActs(StackedTD7):
    """Arms that tell come last and live in step. Metrics after ``actor_loss``: price of the rows, price at b's acts, share of b's joints
    at the act limits, share of places where mu's act is worth more than b's, distance of b from mu."""

    def __init__(self, arms, inits, *a, life, **k):
        tell = [arm.tell for arm in arms]
        self.life, self.facts, self.known, self.dice, self.first_teller = life, [], False, np.random.default_rng(arms[0].seed), tell.index(True)
        assert tell == sorted(tell)
        self.tellers = len(arms) - self.first_teller
        super().__init__(arms, inits, *a, **k)

    def _members(self, net):
        own = kind(net)
        return dict(critic=2 * self.K, later=2 * self.tellers, doer=self.tellers).get(own, self.K)

    def _tell(self, flat, net):
        """The tellers' part of a net's views"""
        return [x[-(x.shape[0] // self.K) * self.tellers :] for x in views(flat, self.layouts[kind(net)][0], self._members(net))]

    def _more_state(self):
        S, M, f32 = self.S, self.tellers, dict(device=self.device, dtype=torch.float32)
        assert not self.turns
        self.layouts["later"], self.layouts["doer"] = self.layouts["critic"], self.layouts["actor"]
        for name, source in (("later", "critic"), ("doer", "actor")):
            table, size = self.layouts[source]
            S[name] = torch.cat([x.reshape(-1) for x in self._tell(S[source], source)])
            assert len(S[name]) == self._members(name) * size
            S[name + "_target"], S[name + "_owner"] = S[name].clone(), owners(table, self._members(name), M).to(self.device)
            S[name + "_m"], S[name + "_v"] = torch.zeros_like(S[name]), torch.zeros_like(S[name])
        S["price_map"], S["miss"], S["spread"] = torch.zeros(M, SIZE, KEPT + MIXED, **f32), torch.ones(M, **f32), torch.ones(M, 9, **f32)
        for name in ("running_ahead", "most_ahead", "running_behind", "least_ahead"):
            S[name] = torch.zeros(M, **f32)
        S["running_ahead"].fill_(-1e8), S["running_behind"].fill_(1e8)
        self.tangent = tangent(self.state_dim, self.action_dim, self.want_dim, self.layouts["encoder"][0]["zsa3.weight"][1][1], self.layouts["critic"][0]["q2.weight"][1][0], SIZE)
        self.mixing = torch.Generator(self.device).manual_seed(self.arms[0].seed)
        self.shuffle = torch.randperm(SIZE, device=self.device, generator=self.mixing)
        self.mix = torch.randn(SIZE, KEPT, generator=torch.Generator(self.device).manual_seed(1), **f32)

    def _price(self, seen):
        S = self.S
        return seen[..., :KEPT].square().sum(-1) / (S["miss"][:, None] + seen[..., KEPT:].square().sum(-1))

    def _core(self, S, update_actor):
        net = {name: views(S[name], self.layouts[kind(name)][0], self._members(name))
               for name in ("actor", "actor_target", "critic", "critic_target", "encoder", "fixed_encoder", "fixed_encoder_target", "doer", "doer_target", "later", "later_target")}
        at = lambda x: x.index_select(1, S["slot"]).squeeze(1)
        plan = S["schedule"].index_select(0, S["slot"]).squeeze(0)
        on, encoder_on, actor_on = plan[0] > 0, plan[6] > 0, plan[9] > 0
        s, a, F0 = self.state_dim, self.action_dim, self.first_teller
        batch = S["batch"]
        state, action, next_state = batch[..., :s], batch[..., s : s + a], batch[..., s + a : 2 * s + a]
        reward, alive, p = batch[..., -2], batch[..., -1], at(S["wants"])[:, 0]

        # TD7
        def encoder_loss(params):
            with torch.no_grad():
                next_zs = zs_net(params, next_state)
            loss = (zsa_net(params, zs_net(params, state), action) - next_zs).square().mean((1, 2))
            return loss.sum(), loss

        grads, (_, encoder_losses) = torch.func.grad_and_value(encoder_loss, has_aux=True)(net["encoder"])
        adam(S["encoder"], S["encoder_m"], S["encoder_v"], grads, S["encoder_owner"], encoder_on, plan[7], plan[8])
        seen = net["fixed_encoder_target"]
        zs2 = zs_net(seen, next_state)
        smooth2 = (actor_net(net["actor_target"], next_state, zs2, p)[0] + (at(S["noise"]) * self.target_noise).clamp(-self.noise_clip, self.noise_clip)).clamp(-1, 1)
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
        keep = lambda name, new, on=on: S[name].copy_(torch.where(on, new, S[name]))
        priority = td.amax(1).clamp(min=self.min_priority).pow(self.lap_alpha)
        keep("running_max", torch.maximum(S["running_max"], target.amax(1)))
        keep("running_min", torch.minimum(S["running_min"], target.amin(1)))
        S["on"].copy_(plan[0])
        critic = views(new_critic, self.layouts["critic"][0], 2 * self.K)

        # What this row and those after it teach, for the arms that tell
        mine = lambda x: x[F0:]
        judge, eyes, eyes2, mu = self._tell(new_critic, "critic"), [mine(x) for x in here], [mine(x) for x in seen], [mine(x) for x in net["actor"]]
        s1, a1, s2, want, code, code_a, z2 = (mine(x) for x in (state, action, next_state, p, zs, zsa, zs2))
        look = lambda x, act, code, code_a, want: torch.bmm(self.tangent(judge, S["spread"], x, act, code_a, code, want)[1], S["price_map"])
        both = lambda x, y: torch.cat([x, y], 1)
        code2 = zs_net(eyes, s2)
        nows = actor_net(mu, both(s1, s2), both(code, code2), both(want, want))[0]
        now, now2 = nows.chunk(2, 1)
        code_now, code_now2 = zsa_net(eyes, both(code, code2), nows).chunk(2, 1)
        # one pass for the three: what the row's act, mu's act there and mu's act where it led have to do with the weights
        three = look(both(both(s1, s1), s2), both(both(a1, now), now2), both(both(code, code), code2), both(both(code_a, code_now), code_now2), both(both(want, want), want))
        lived, stay, onward = three.chunk(3, 1)
        stay = self.gamma * stay
        told = self._price(lived - mine(alive)[..., None] * self.gamma * onward)
        stand_in = self._price(lived - stay)
        then = (actor_net(net["doer_target"], s2, z2, want)[0] + mine((at(S["noise"]) * self.target_noise).clamp(-self.noise_clip, self.noise_clip))).clamp(-1, 1)
        after = critic_net(net["later_target"], s2, then, zsa_net(eyes2, z2, then), z2, want)[..., 0].amin(1)
        after = torch.minimum(torch.maximum(after, S["least_ahead"][:, None]), S["most_ahead"][:, None])
        worth = mine(reward) + told + mine(alive) * self.gamma * after
        keep("running_ahead", torch.maximum(S["running_ahead"], worth.amax(1)), mine(on))
        keep("running_behind", torch.minimum(S["running_behind"], worth.amin(1)), mine(on))
        ahead = torch.stack([worth, worth - stand_in], -1)

        def later_loss(params):
            miss = (critic_net(params, s1, a1, code_a, code, want)[..., :2] - ahead[:, None]).abs()
            loss = lap_huber(miss[..., 0], self.min_priority) + lap_huber(miss[..., 1], self.min_priority)
            return loss.sum(), miss[..., 0].amax(1)

        grads, (_, missed) = torch.func.grad_and_value(later_loss, has_aux=True)(net["later"])
        new_later = adam(S["later"], S["later_m"], S["later_v"], grads, S["later_owner"], mine(on), plan[1, F0:], plan[2, F0:])
        # both critics learn from these rows: a row is as urgent as the one that misses it more
        priority = torch.cat([priority[:F0], torch.maximum(mine(priority), missed.clamp(min=self.min_priority).pow(self.lap_alpha))])
        S["priority"].copy_(priority)
        keep("max_priority", torch.maximum(S["max_priority"], priority.amax(1)))
        if not update_actor:
            S["slot"].add_(1)
            return
        later = views(new_later, self.layouts["later"][0], 2 * self.tellers)

        def whole(act):
            code_act = zsa_net(eyes, code, act)
            b = self._price(look(s1, act, code, code_act, want) - stay)
            rest = critic_net(later, s1, act, code_act, code, want)[..., 1].mean(1)
            return b + rest, b, rest

        of_mu_now = whole(now)[0]

        def doer_loss(params):
            act = actor_net(params, s1, code, want)[0]
            value, b, rest = whole(act)
            behind = of_mu_now - value.detach()
            return -value.mean(1).sum(), (b.mean(1), rest.mean(1), (act - now).square().mean((1, 2)).sqrt(), (behind > 0).float().mean(1), (act.abs() > 0.99).float().mean((1, 2)))

        grads, (_, (b, rest, apart, behind, corner)) = torch.func.grad_and_value(doer_loss, has_aux=True)(net["doer"])
        adam(S["doer"], S["doer_m"], S["doer_v"], grads, S["doer_owner"], mine(actor_on), plan[3, F0:], plan[4, F0:])

        def actor_loss(params):
            act = actor_net(params, state, zs, p)[0]
            loss = -critic_net(critic, state, act, zsa_net(here, zs, act), zs, p)[..., 0].mean((1, 2))
            return loss.sum(), loss

        grads, (_, actor_losses) = torch.func.grad_and_value(actor_loss, has_aux=True)(net["actor"])
        adam(S["actor"], S["actor_m"], S["actor_v"], grads, S["actor_owner"], actor_on, plan[3], plan[4])
        teach = torch.stack([told.mean(1), b, corner, behind, apart], 1)
        facts = torch.cat([torch.stack([encoder_losses, critic_losses, q_mean, actor_losses], 1), torch.cat([teach.new_zeros(F0, 5), teach])], 1)
        S["metrics"].copy_(torch.where(on[:, None], facts, S["metrics"]))
        S["slot"].add_(1)

    def train(self, counts):
        assert len(set(self.size)) == 1, "the arms live in step"
        if not self.known and any(counts):
            self.refresh_doubt()
            self.known = True
        super().train(counts)

    def hard_update(self, which):
        super().hard_update(which)
        assert len(which) == self.K
        for target, source in (("later_target", "later"), ("doer_target", "doer"), ("most_ahead", "running_ahead"), ("least_ahead", "running_behind")):
            self.S[target].copy_(self.S[source])

    def refresh_policy(self):
        """``policy_np`` acts (b where an arm tells), ``pay_np`` is mu."""
        super().refresh_policy()
        self.pay_np = self.policy_np.copy()
        doer = torch.cat([x.flatten(1) for x in views(self.S["doer"], self.layouts["doer"][0], self.tellers)], 1)
        self._policy_device[self.first_teller :, -doer.shape[1] :] = doer
        self._policy_host.copy_(self._policy_device)

    def _has_turn(self, k, t):
        """Once an episode, half way between two copies: right after one the critic has not yet learnt on the encoder it is given."""
        return t % EPISODE == 124

    def _turn(self, arms):
        self.refresh_doubt()

    @torch.no_grad()
    def refresh_doubt(self):
        S, M, s, a, n = self.S, self.tellers, self.state_dim, self.action_dim, self.size[0]
        critic, eyes, mu = (self._tell(S[name], name) for name in ("critic", "fixed_encoder", "actor"))
        want = lambda x: torch.eye(self.want_dim, device=self.device)[0].expand(*x.shape[:2], -1)
        spread = spreads(critic)
        act = lambda x: actor_net(mu, x, zs_net(eyes, x), want(x))[0]

        def answer(x, u):
            code = zs_net(eyes, x)
            return self.tangent(critic, spread, x, u, zsa_net(eyes, code, u), code, want(x))

        episodes = self.dice.permutation(n // EPISODE)[:EPISODES]
        info = torch.zeros(M, SIZE, SIZE, device=self.device)

        def brings(rows):
            """(psi, miss) of rows"""
            x2 = rows[..., s + a : 2 * s + a]
            (q, phi), (q2, phi2) = answer(rows[..., :s], rows[..., s : s + a]), answer(x2, act(x2))
            return phi - self.gamma * rows[..., -1:] * phi2, rows[..., -2] + self.gamma * rows[..., -1] * q2 - q

        push, square, size = [], 0, 0
        for few in np.array_split(episodes, -(-len(episodes) // 3)):
            index = torch.from_numpy((few[:, None] * EPISODE + np.arange(EPISODE)).ravel()).to(self.device)
            psi, error = brings(self.rows[self.first_teller :, index])
            info.baddbmm_(psi.mT, psi)
            pushed = psi * error[..., None]
            push.append(pushed.view(M, len(few), EPISODE, SIZE).sum(2))
            size, square = size + pushed.square().sum(1), square + error.square().sum(1)
        push, count = torch.cat(push, 1), len(episodes)
        each = info.diagonal(dim1=1, dim2=2).clamp(min=1e-9)
        joint = push.square().sum(1) if count == 1 else (push.square().sum(1) - push.sum(1).square() / count) * count / (count - 1)
        hang = ((joint / each).sum(1) / (size / each).sum(1).clamp(min=1e-30)).clamp(min=1.0)
        miss = (square / (count * EPISODE) * hang).clamp(min=1e-12)
        info = info / (count * EPISODE * miss[:, None, None])
        middle, length = clock(n, max(self.life - n, 1))
        eye = torch.eye(SIZE, device=self.device)
        last = self.rows[self.first_teller :, n - EPISODE : n]
        psi_now = brings(last)[0]
        coming = psi_now.mT @ psi_now / (EPISODE * miss[:, None, None])
        root = inverse_root(n * info)
        doubt = torch.stack([torch.cholesky_inverse(L) for L in [root] + [inverse_root(n * info + t * coming) for t in middle]])

        # slope and bend of pay at lived places, joint by joint
        x = last[:, torch.from_numpy(self.dice.integers(0, EPISODE, PLACES)).to(self.device), :s]
        u = act(x)
        code, both = zs_net(eyes, x), lambda u: critic_net(critic, x, u, zsa_net(eyes, code, u), code, want(x))[..., 0].mean(1)
        phi, q = answer(x, u)[1], both(u)
        J, m, bend = [], [], []
        for e in torch.eye(a, device=self.device):
            (_, f_up), (_, f_down), up, down = answer(x, u + NEAR * e), answer(x, u - NEAR * e), both(u + NEAR * e), both(u - NEAR * e)
            J.append((f_up - f_down) / (2 * NEAR)), m.append((up - down) / (2 * NEAR)), bend.append((2 * q - up - down) / NEAR**2)
        J, m, bend = (torch.stack(y, 2) for y in (J, m, bend))
        total = omega(doubt[0], doubt[1:], torch.from_numpy(length), coming, J, (1 - self.gamma) * phi, m, u, bend, miss)
        basis = torch.linalg.qr(total @ (total @ self.mix) / total.diagonal(dim1=1, dim2=2).sum(1)[:, None, None].clamp(min=1e-30))[0]
        inside = basis.mT @ total @ basis
        values, vectors = torch.linalg.eigh((inside + inside.mT) / 2)
        strongest = basis @ (vectors * values.clamp(min=0).sqrt()[:, None])
        for k, arm in enumerate(self.arms[self.first_teller :]):
            if arm.blind:
                shuffled = strongest[k, self.shuffle]
                strongest[k] = shuffled * ((psi[k] @ strongest[k]).square().sum() / (psi[k] @ shuffled).square().sum().clamp(min=1e-30)).sqrt()
        mixed = torch.linalg.solve_triangular(root.mT, torch.randn(M, SIZE, MIXED, device=self.device, generator=self.mixing), upper=True) / math.sqrt(MIXED)
        old = self._price(psi @ S["price_map"])
        S["price_map"].copy_(torch.cat([strongest, mixed], 2)), S["miss"].copy_(miss), S["spread"].copy_(spread)
        assert torch.isfinite(S["price_map"]).all()
        if n % 5000 == 0:
            flat = J.view(M, -1, SIZE)  # one product: spread over the places, the square matrices would be copied for each
            deviation = ((flat @ doubt[0]) * flat).sum(-1).view(m.shape).sqrt()
            told = 2 * ((flat @ total) * flat).sum(-1).view(m.shape) / miss[:, None, None]
            new = self._price(psi @ S["price_map"])
            stale = torch.stack([torch.corrcoef(torch.stack([old[k], new[k]]))[0, 1] for k in range(M)])
            facts = dict(price_like_last=stale, miss=miss, hang_together=hang, slope_known_over_spread=(m.abs() / deviation).flatten(1).median(1)[0], bend_of_pay=bend.mean((1, 2)), bend_of_telling=told.mean((1, 2)),
                         valleys_of_pay=(bend < 0).float().mean((1, 2)), valleys_of_both=(bend < told).float().mean((1, 2)), rows_bring_now_over_mean=coming.diagonal(dim1=1, dim2=2).sum(1) / info.diagonal(dim1=1, dim2=2).sum(1), a_turn_teaches=(coming * total).sum((1, 2)),
                         kept=values.sum(1) / total.diagonal(dim1=1, dim2=2).sum(1).clamp(min=1e-30))
            self.facts.append((n, list(facts), torch.stack(list(facts.values()))))

    def pop_facts(self):
        """[(arm, rows lived, {name: value})] since the last call"""
        out = [(self.first_teller + k, n, {name: x[k] for name, x in zip(names, values)}) for n, names, values in ((n, names, v.tolist()) for n, names, v in self.facts) for k in range(self.tellers)]
        self.facts = []
        return out
