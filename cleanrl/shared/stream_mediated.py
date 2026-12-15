"""Online likelihood credit for a fixed terminal reward window.

Only the inner learner uses PPO and GAE. The writer is graded on actual
terminal reward. One independent write per vector step can affect the
next action. Accumulate its score and policy derivative in constant space.
"""
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from cleanrl.shared.direct_writer import DirectWriter, propose


class StreamCredit:
    def __init__(self, dim, device):
        self.total = torch.zeros(dim, device=device, dtype=torch.float64)
        self.baseline = torch.zeros_like(self.total)
        self.correction = torch.zeros_like(self.total)

    def tensors(self):
        return self.total, self.baseline, self.correction

    def reset(self):
        for t in self.tensors():
            t.zero_()

    @torch.no_grad()
    def add(self, score, path, before, immediate, slope):
        self.total.add_(score)
        self.baseline.add_(score.double() * before)
        self.correction.add_(slope * (path - score * immediate))

    def gradients(self, terminal):
        raw = terminal * self.total - self.baseline
        return raw.to(terminal.dtype), (raw + self.correction).to(terminal.dtype)


class StreamMediated(DirectWriter):
    """Apply one writer step to a moving PPO minibatch after every interaction."""

    def __init__(self, agent, args, device):
        super().__init__(agent, SimpleNamespace(learning_rate=args.learning_rate,
                         seed=args.seed, lifetime_writes=args.lifetime_steps,
                         learn_rule=args.learn_rule, use_control=args.use_control), device)
        self.agent = agent
        self.actor_keys = {id(p): key for key, p in agent.actor.named_parameters()}
        self.verify = args.verify_steps
        if not 0 < self.verify <= self.length:
            raise ValueError("verification window must fit inside the credit horizon")
        self.gamma = args.gamma
        self.credit = StreamCredit(self.rule.numel(), device)
        self.noise = torch.zeros_like(self.rule)
        self.prior = self.rule.clone()
        self.metrics = self.rule.new_zeros(6)
        self.elapsed = self.lr.new_zeros(())
        self.duration = self.elapsed.clone()
        self.terminal = self.elapsed.clone()
        self.slope = self.elapsed.clone()
        self.regression = self.rule.new_zeros(2)
        self.moments = self.rule.new_zeros(3)
        self.pending_score = torch.zeros_like(self.rule)
        self.n = args.num_envs
        self.width = agent.critic.first[0].gate.in_features
        self.buffer = self.rule.new_zeros(128, self.n, self.width + agent.action_dim + 4)
        self.cursor = torch.zeros(1, device=device, dtype=torch.long)
        self.offset = torch.arange(32, device=device)
        self.discount = (args.gamma * .95) ** self.offset.float()
        self.lanes = torch.arange(self.n, device=device).repeat(10)

    def capture_tensors(self):
        return (*super().capture_tensors(), *self.credit.tensors(), self.noise, self.metrics,
                self.elapsed, self.terminal, self.moments, self.pending_score, self.buffer,
                self.cursor, self.sample, self.reward)

    def state_dict(self):
        return dict(rule=self.rule, prior=self.prior, outer=self.outer.state_dict(),
                    regression=self.regression, m=self.m, v=self.v, age=self.age, last=self.last)

    @torch.no_grad()
    def start_block(self, length):
        if not 1 <= length <= self.length:
            raise ValueError("invalid block length")
        self.duration.fill_(length)
        self.elapsed.zero_()
        self.credit.reset()
        self.moments.zero_()
        self.terminal.zero_()
        self.pending_score.zero_()
        # Fit only on previous verified blocks. Prior slope is one half.
        self.slope.copy_(((self.regression[0] + .005) / (self.regression[1] + .01)).clamp(-1, 1))

    @torch.no_grad()
    def finish_block(self):
        if not torch.equal(self.elapsed, self.duration):
            raise RuntimeError("terminal verification requires a complete block")
        raw, corrected = self.credit.gradients(self.terminal)
        initial = self.rule.clone()
        if self.learn and self.elapsed.item() > 1:
            self.rule.grad = (corrected if self.control else raw).float()
            self.outer.step()
            self.outer.zero_grad(set_to_none=True)
        sx, sxb, sxx = self.moments
        self.regression[0].add_(sx * self.terminal - sxb)
        self.regression[1].add_(sxx)
        return {"stream/terminal": self.terminal.clone(), "stream/raw_gradient": raw.norm(),
                "stream/corrected_gradient": corrected.norm(), "stream/slope": self.slope.clone(),
                "stream/movement": (self.rule - initial).norm(),
                "stream/graded_writes": self.elapsed - 1}

    @torch.enable_grad()
    def _grade_previous(self, obs, native, raw):
        active = self.elapsed > 0
        u = self.sample.detach().requires_grad_()
        flat = self.normalize(propose(self.features, u, self.lr))
        params = {self.actor_keys[id(p)]: torch.where(active, chunk.view_as(p), p.detach())
                  for p, chunk in zip(self.params, flat.split(self.sizes)) if id(p) in self.actor_keys}
        logits = torch.func.functional_call(self.agent.actor, params, (obs,), strict=True)
        alpha, beta = (F.softplus(logits) + 1).chunk(2, dim=-1)
        logp = self.agent.action_logprob(alpha, beta, native)
        path, = torch.autograd.grad((logp * (raw - self.reward)).mean(), u)
        immediate = (raw.mean() - self.reward) * active
        self.credit.add(self.pending_score, path, self.reward, immediate, self.slope)
        self.moments.add_(torch.stack((immediate, immediate * self.reward, immediate.square())))
        return path.norm(), (flat.detach() - self.proposed).abs().max() * active

    @torch.no_grad()
    def _batch(self, obs, native, reward, next_obs, terminated, truncated):
        alpha, beta, value = self.agent.get_policy_and_value(obs)
        logp = self.agent.action_logprob(alpha, beta, native)
        bootstrap = self.agent.get_value(next_obs).flatten()
        delta = reward + self.gamma * (~terminated) * bootstrap - value.flatten()
        row = torch.cat((obs, native, torch.stack((logp, value.flatten(), delta,
                                                   terminated | truncated), dim=1)), dim=1)
        self.buffer.index_copy_(0, self.cursor, row.unsqueeze(0))
        # Ten samples per lane per step, with up to 32 observed TD errors.
        # No unfilled rows or errors after a reset are used.
        available = (self.age + 1).clamp_max(len(self.buffer))
        age = (torch.rand(self.lanes.shape, device=obs.device) * available).long()
        indices = (self.cursor - age) % len(self.buffer)
        sample = self.buffer[indices, self.lanes]
        times = (indices[:, None] + self.offset) % len(self.buffer)
        data = self.buffer[:, :, -2:][times, self.lanes[:, None]]
        errors, done = data.unbind(-1)
        valid = (self.offset <= age[:, None]) & ((done.cumsum(1) - done) == 0)
        advantage = (errors * valid * self.discount).sum(1)
        self.cursor.add_(1).remainder_(len(self.buffer))
        return sample, advantage

    @torch.enable_grad()
    def step(self, obs, native, reward, next_obs, terminated, truncated, raw_reward):
        obs, native, raw_reward = obs.detach(), native.detach(), raw_reward.detach()
        path_norm, replay_error = self._grade_previous(obs, native, raw_reward)
        sample, advantage = self._batch(obs, native, reward, next_obs, terminated, truncated)
        a, b, value = self.agent.get_policy_and_value(sample[:, :self.width])
        logp = self.agent.action_logprob(a, b, sample[:, self.width:-4])
        ratio = (logp - sample[:, -4]).clamp(-12, 12).exp()
        adv = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        loss = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.28) * adv).mean()
        loss = loss + .25 * (value.flatten() - sample[:, -3] - advantage).square().mean()
        grads = torch.autograd.grad(loss, self.params)
        with torch.no_grad():
            for p, g in zip(self.params, grads):
                p.grad = g
            for group in (self.agent.actor, self.agent.critic):
                torch.nn.utils.clip_grad_norm_(group.parameters(), .5, foreach=True)
            self.elapsed.add_(1)
            window = self.duration.clamp_max(self.verify).clamp_min(1)
            self.reward.copy_(raw_reward.mean())
            self.terminal.add_(self.reward * (self.elapsed > self.duration - window) / window)
            self.noise.normal_()
            # The last write cannot affect this terminal reward. Use the
            # fixed prior there, so no sampled write loses its observation.
            active = self.elapsed < self.duration
            self.pending_score.copy_(self.noise * active / self.sigma)
            self.sample.copy_(torch.where(active, self.rule + self.sigma * self.noise, self.prior))
            self.first.fill_(True)
            super().step()
            self.metrics.copy_(torch.stack((loss.detach(), replay_error, self.age, path_norm,
                                            self.pending_score.norm(), self.reward)))
