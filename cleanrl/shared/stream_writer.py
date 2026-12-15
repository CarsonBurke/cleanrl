"""Forward sensitivities for a streaming learned optimizer.

At a vector step, evaluate the parameters written so far on fresh data.
Contract their surviving sensitivity to the writer with the new loss
gradient. Then update the rule and use it for the next parameter write.
Propagate through the residual connection and normalization, freezing
the measured gradient features. This first-order approximation omits
Hessians and derivatives through the optimizer statistics and data.
"""
import torch
from torch import nn
from torch.nn import functional as F


def project(matrix, trace, axis):
    """Normalize directions and propagate each tangent through normalization."""
    norm = matrix.norm(dim=axis, keepdim=True).clamp_min(1e-12)
    unit = matrix / norm
    normal = unit.unsqueeze(-1)
    tangent = trace - normal * (normal * trace).sum(dim=axis, keepdim=True)
    return unit, tangent / norm.unsqueeze(-1)


class StreamWriter:
    """Independent actor and critic rules with a shared feature specification."""

    def __init__(self, agent, args, device):
        self.agent = agent
        self.gamma = args.gamma
        self.learn = args.learn_rule
        obs_dim = agent.critic.first[0].gate.in_features
        self.predictor = nn.Sequential(
            nn.Linear(64 + agent.action_dim, 64), nn.SiLU(), nn.Linear(64, obs_dim + 1)
        ).to(device)
        actor = list(agent.actor.parameters())
        self.params = actor + list(agent.critic.parameters()) + list(self.predictor.parameters())
        self.sizes = [p.numel() for p in self.params]
        self.n_actor = sum(p.numel() for p in actor)
        self.axes = {}
        for trunk in (agent.actor, agent.critic):
            for stage in (trunk.first, trunk.second):
                b = stage[0]
                self.axes.update({b.gate.weight: 1, b.up.weight: 1, b.down.weight: 0})
            self.axes[trunk.head[0].weight] = 1
        self.rule = torch.zeros(2, 8, device=device)
        self.rule[:, 0] = -1
        n = sum(self.sizes)
        self.m = self.rule.new_zeros(n)
        self.v = self.m.clone()
        self.last = self.m.clone()
        self.trace = self.rule.new_zeros(n, 8)
        self.recent = self.trace.clone()
        self.meta_m = torch.zeros_like(self.rule)
        self.meta_v = torch.zeros_like(self.rule)
        self.count = self.rule.new_zeros(())
        self.metrics = self.rule.new_zeros(8)
        self.scale = self.m.new_full((n,), 0.0005)
        self.scale[:self.n_actor] = 0.00015
        self.prediction_loss = self.count.clone()

    def capture_tensors(self):
        return (*self.predictor.parameters(), self.rule, self.m, self.v, self.last,
                self.trace, self.recent, self.meta_m, self.meta_v, self.count,
                self.metrics, self.prediction_loss)

    def state_dict(self):
        return dict(predictor=self.predictor.state_dict(), rule=self.rule, m=self.m,
                    v=self.v, last=self.last, trace=self.trace, recent=self.recent,
                    meta_m=self.meta_m, meta_v=self.meta_v, count=self.count)

    def _contract(self, grad, trace):
        n = self.n_actor
        return torch.stack((grad[:n] @ trace[:n], grad[n:] @ trace[n:]))

    @torch.no_grad()
    def _write(self, grad):
        self.count.add_(1)
        # The first observation has no preceding write to grade.
        credit = self._contract(grad, self.trace)
        latest = self._contract(grad, self.recent)
        self.meta_m.lerp_(credit, .1)
        self.meta_v.lerp_(credit.square(), .001)
        movement = self.meta_m / (self.meta_v.sqrt() + 1e-9) * 1e-4
        if self.learn:
            self.rule.sub_(movement)
        else:
            movement.zero_()

        old = torch.cat([p.flatten() for p in self.params])
        self.m.lerp_(grad, .1)
        self.v.lerp_(grad.square(), .001)
        rms = (self.v / (1 - .999 ** self.count)).sqrt() + 1e-5
        momentum = self.m / (1 - .9 ** self.count) / rms
        instant = (grad / rms).clamp(-5, 5)
        weight = (old * 5).tanh()
        features = torch.stack((momentum, instant, self.last, weight, momentum * weight,
                                instant * momentum.abs(), momentum * instant.abs(),
                                momentum * (rms * 1000).tanh()), 1)
        n = self.n_actor
        logits = torch.cat((features[:n] @ self.rule[0], features[n:] @ self.rule[1]))
        direction = (logits * .5).tanh()
        self.last.copy_(2 * direction)
        new = old + self.scale * self.last
        fresh = (self.scale * (1 - direction.square()))[:, None] * features
        # Project both traces together. Older writes remain eligible while
        # their direct effect survives. Gamma discounts their age.
        carry = self.gamma * self.trace
        jac = torch.cat((carry, fresh), 1)
        values, traces = [], []
        for p, val, j in zip(self.params, new.split(self.sizes), jac.split(self.sizes)):
            if p in self.axes:
                val, j = project(val.view_as(p), j.view(*p.shape, 16), self.axes[p])
            values.append(val.view_as(p))
            traces.append(j.reshape(-1, 16))
        torch._foreach_copy_(self.params, values)
        older, recent = torch.cat(traces).chunk(2, dim=1)
        self.recent.copy_(recent)
        self.trace.copy_(older + recent)
        return movement.norm(), latest[0].norm(), (credit - latest)[0].norm()

    @torch.enable_grad()
    def step(self, obs, native_action, reward, next_obs, terminated, truncated):
        # next_obs is the actual transition endpoint, including timeouts.
        obs, native_action, reward = obs.detach(), native_action.detach(), reward.detach()
        with torch.no_grad():
            bootstrap = self.agent.get_value(next_obs).flatten()
            target = reward + self.gamma * (1 - terminated.float()) * bootstrap
        alpha, beta = (F.softplus(self.agent.actor(obs)) + 1).chunk(2, dim=-1)
        logp = self.agent.action_logprob(alpha, beta, native_action)
        critic = self.agent.critic
        # Same residual trunk as the value network, shared with the predictive head.
        h = F.normalize(critic._stage(critic.first, obs), dim=-1)
        branch = F.normalize(critic._stage(critic.second, 8 * h), dim=-1)
        h = 8 * F.normalize(h + branch, dim=-1)
        value = (critic.readout_gain * critic.head(h)).flatten()
        delta = target - value
        actor_loss = -(logp * delta.detach()).mean()
        prediction = self.predictor(torch.cat((h, 2 * native_action - 1), 1))
        observed = torch.cat((next_obs.detach() - obs, reward[:, None]), 1)
        auxiliary = F.smooth_l1_loss(prediction, observed)
        loss = actor_loss + F.smooth_l1_loss(value, target) + .1 * auxiliary
        grads = torch.autograd.grad(loss, self.params)
        with torch.no_grad():
            flat = torch.cat([g.flatten() for g in grads])
            for part in (flat[:self.n_actor], flat[self.n_actor:]):
                part.mul_((.5 / (part.norm() + 1e-6)).clamp_max(1.))
            movement, latest, delayed = self._write(flat)
            self.prediction_loss.copy_(auxiliary)
            self.metrics.copy_(torch.stack((delta.square().mean().sqrt(), value.mean(), -logp.mean(),
                                            self.rule.norm(), movement, latest, delayed, self.count)))
