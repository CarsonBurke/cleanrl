"""Streaming actor weights and a recursive critic of their marginal value.

A trajectory carries an entire linear policy W. The external action is
tanh(W x(s)). A neural writer uses the transition to retain or replace
each row. Adam trains this rule and the critics, never the acting weights.
Given a fixed external action, the simulator has no access to W. That
allows independent replay interventions on W while holding evidence fixed.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


def features(obs):
    return torch.cat((obs / math.sqrt(obs.shape[-1]), torch.ones_like(obs[:, :1])), dim=1)


def policy(obs, w):
    return (w * features(obs)[:, None, :]).sum(-1).tanh()


def direct_gradient(obs, w, action_gradient):
    """The policy Jacobian transposed times the action-value slope."""
    return ((1 - policy(obs, w).square()) * action_gradient).unsqueeze(-1) * features(obs)[:, None, :]


def grade_target(obs, w, dqda, tail, retention, done, gamma):
    """Fixed-action weight derivative, propagated through exactly one write."""
    return gamma * (~done)[:, None, None] * retention * (direct_gradient(obs, w, dqda) + tail)


def network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(),
                         nn.Linear(256, outputs))


class Writer(nn.Module):
    def __init__(self, obs_dim, act_dim, retention):
        super().__init__()
        self.rule = network(2 * obs_dim + act_dim + 1, act_dim * (obs_dim + 2))
        self.logit = math.log(retention / (1 - retention))

    def forward(self, w, s, action, reward, successor):
        evidence = torch.cat((s, action, reward[:, None], successor), 1)
        row = self.rule(evidence).view(w.shape[0], w.shape[1], w.shape[2] + 1)
        retain = (self.logit + row[..., -1:]).sigmoid()
        candidate = 2 * row[..., :-1].tanh()
        return retain * w + (1 - retain) * candidate, retain


class Critics(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        n = act_dim * (obs_dim + 1)
        inputs = obs_dim + act_dim + n
        self.q1 = network(inputs, 1)
        self.q2 = network(inputs, 1)
        self.tail = network(inputs, n)
        # A held-action dynamics prediction is independent of the intervened
        # weights. Its error is diagnostic and never a synthetic reward.
        self.predict = network(obs_dim + act_dim, obs_dim + 1)

    def forward(self, obs, w, action):
        data = torch.cat((obs, w.flatten(1), action), 1)
        return self.q1(data).flatten(), self.q2(data).flatten(), self.tail(data).view_as(w)


class WeightBellman:
    metric_names = ("q_loss", "gradient_loss", "prediction_error", "retention", "weight_rms",
                    "direct_rms", "recursive_rms", "cosine", "write_rms", "q_value", "updates")

    def __init__(self, obs_dim, act_dim, args, device):
        if not 0 < args.retention < 1 or args.capacity < args.num_envs:
            raise ValueError("Invalid initial retention or replay capacity")
        self.args = args
        self.w = torch.zeros(args.num_envs, act_dim, obs_dim + 1, device=device)
        self.writer = Writer(obs_dim, act_dim, args.retention).to(device)
        self.critic = Critics(obs_dim, act_dim).to(device)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.target_writer = copy.deepcopy(self.writer).requires_grad_(False)
        self.opt_q = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr, fused=True)
        self.opt_w = torch.optim.Adam(self.writer.parameters(), lr=args.writer_lr, fused=True)
        self.optimizers = [self.opt_q, self.opt_w]
        self.live = list(self.critic.parameters()) + list(self.writer.parameters())
        self.slow = list(self.target.parameters()) + list(self.target_writer.parameters())
        self.sizes = [obs_dim, act_dim, 1, obs_dim, 1, act_dim * (obs_dim + 1)]
        self.memory = self.w.new_zeros(args.capacity, sum(self.sizes))
        self.index = torch.arange(args.num_envs, device=device)
        self.count = torch.zeros((), device=device, dtype=torch.long)
        self.metrics = self.w.new_zeros(len(self.metric_names))

    def reset(self):
        self.w.zero_()

    def capture_tensors(self):
        return [self.w, self.memory, self.index, self.count, self.metrics, *self.slow]

    def state_dict(self):
        return dict(w=self.w, writer=self.writer.state_dict(), critic=self.critic.state_dict(),
                    target=self.target.state_dict(), target_writer=self.target_writer.state_dict(),
                    opt_q=self.opt_q.state_dict(), opt_w=self.opt_w.state_dict(), steps=self.count)

    @torch.no_grad()
    def act(self, obs):
        mean = policy(obs, self.w)
        return (mean + self.args.exploration * torch.randn_like(mean)).clamp(-1, 1)

    @torch.no_grad()
    def _experience(self, s, action, reward, successor, terminal, truncated):
        row = torch.cat((s, action, reward[:, None], successor, terminal[:, None], self.w.flatten(1)), 1)
        self.memory.index_copy_(0, self.index, row)
        self.index.add_(self.args.num_envs).remainder_(len(self.memory))
        self.count.add_(1)
        updated, _ = self.writer(self.w, s, action, reward, successor)
        # The physical actor must use the new weights before its next action.
        self.w.copy_(updated.masked_fill((terminal | truncated)[:, None, None], 0.))
        size = (self.count * self.args.num_envs).clamp_max(len(self.memory))
        indices = (torch.rand(self.args.batch_size, device=s.device) * size).long().clamp_max(len(self.memory)-1)
        obs, a, r, nxt, done, w = self.memory.index_select(0, indices).split(self.sizes, 1)
        w = w.view(-1, *self.w.shape[1:])
        # Randomized interventions on one half of replay. Dynamics and reward
        # are still valid conditional on the executed (s,a).
        mask = torch.rand((len(w), 1, 1), device=s.device) < .5
        w = w + mask * .10 * torch.randn_like(w)
        return obs, a, r.flatten(), nxt, done.flatten().bool(), w

    @torch.enable_grad()
    def _continuation(self, obs, w):
        # Differentiate Q at fixed W with respect to the external action only.
        action = policy(obs, w.detach()).requires_grad_()
        q1, q2, h = self.target(obs, w.detach(), action)
        q = torch.minimum(q1, q2)
        da, = torch.autograd.grad(q.sum(), action)
        return q.detach(), da, h.detach()

    @torch.enable_grad()
    def step(self, obs, action, reward, next_obs, terminated, truncated):
        s, a, r, nxt, done, w = self._experience(obs, action, reward, next_obs, terminated, truncated)
        with torch.no_grad():
            future, retain = self.target_writer(w, s, a, r, nxt)
        q_next, da, h_next = self._continuation(nxt, future)
        q_target = r + self.args.gamma * (~done) * q_next
        h_target = grade_target(nxt, future, da, h_next, retain, done, self.args.gamma)
        self.opt_q.zero_grad(set_to_none=False)
        q1, q2, h = self.critic(s, w, a)
        q_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)
        h_loss = F.mse_loss(h, h_target)
        prediction = self.critic.predict(torch.cat((s, a), 1))
        p_loss = F.smooth_l1_loss(prediction, torch.cat((nxt - s, r[:, None]), 1))
        (q_loss + h_loss + p_loss).backward()
        self.opt_q.step()

        # Train the rule on actual updated weights, not on the slow target
        # writer's proposals. There is no backpropagation through earlier steps.
        self.opt_w.zero_grad(set_to_none=False)
        proposal, rho = self.writer(w, s, a, r, nxt)
        _, slope, tail = self._continuation(nxt, proposal)
        local = direct_gradient(nxt, proposal.detach(), slope)
        credit = local + tail if self.args.recursive else local
        objective = ((proposal * credit).sum((1, 2)) * (~done)).mean() * self.args.gamma
        (-objective).backward()
        torch.nn.utils.clip_grad_norm_(self.writer.parameters(), .5, foreach=True)
        self.opt_w.step()
        with torch.no_grad():
            torch._foreach_lerp_(self.slow, self.live, self.args.tau)
            self.metrics.copy_(torch.stack((
                q_loss, h_loss, p_loss, rho.mean(), self.w.square().mean().sqrt(),
                local.square().mean().sqrt(), tail.square().mean().sqrt(),
                F.cosine_similarity(local.flatten(1), tail.flatten(1), dim=1).mean(),
                (proposal - w).square().mean().sqrt(), q1.mean(), self.count.float(),
            )))
