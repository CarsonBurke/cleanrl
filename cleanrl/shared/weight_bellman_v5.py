"""Learn one potential per critic. Fit its fixed-action derivative by Bellman recursion.

The writer receives the total derivative including the next action. A separate
vector prediction could point uphill even around a closed loop in weight space.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from cleanrl.shared.weight_bellman import WeightBellman, Writer, direct_gradient, network, policy


class ScalarCritics(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        n = act_dim * (obs_dim + 1)
        inputs = obs_dim + act_dim + n
        self.q1 = network(inputs, 1)
        self.q2 = network(inputs, 1)
        # A held-action dynamics prediction is independent of the intervened
        # weights. Its error is diagnostic and never a synthetic reward.
        self.predict = network(obs_dim + act_dim, obs_dim + 1)

    def forward(self, obs, w, action):
        data = torch.cat((obs, w.flatten(1), action), 1)
        return self.q1(data).flatten(), self.q2(data).flatten(), None


class ScalarWeightBellman(WeightBellman):
    metric_names = ("q_loss", "gradient_loss", "prediction_error", "retention", "weight_rms",
                    "direct_rms", "recursive_rms", "cosine", "write_rms", "q_value", "updates")

    def __init__(self, obs_dim, act_dim, args, device):
        if not 0 < args.retention < 1 or args.capacity < args.num_envs:
            raise ValueError("Invalid initial retention or replay capacity")
        self.args = args
        self.w = torch.zeros(args.num_envs, act_dim, obs_dim + 1, device=device)
        self.writer = Writer(obs_dim, act_dim, args.retention).to(device)
        self.critic = ScalarCritics(obs_dim, act_dim).to(device)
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

    @torch.enable_grad()
    def _continuation(self, obs, w):
        z = w.detach().requires_grad_()
        action = policy(obs, z)
        q1, q2, _ = self.target(obs, z, action)
        q = torch.minimum(q1, q2)
        total, da = torch.autograd.grad(q.sum(), (z, action))
        return q.detach(), total, direct_gradient(obs, z.detach(), da)

    def _targets(self, s, a, r, nxt, done, w):
        with torch.no_grad():
            future, retain = self.target_writer(w, s, a, r, nxt)
        q_next, gradient, _ = self._continuation(nxt, future)
        discount = self.args.gamma * (~done)
        # At fixed evidence the writer Jacobian is exactly diagonal.
        return future, r + discount * q_next, discount[:, None, None] * retain * gradient

    def _losses(self, s, a, r, nxt, w, q_target, h_target):
        z = w.detach().requires_grad_()
        q1, q2, _ = self.critic(s, z, a.detach())
        q_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)
        h1, = torch.autograd.grad(q1.sum(), z, create_graph=True)
        h2, = torch.autograd.grad(q2.sum(), z, create_graph=True)
        h_loss = ((h1 - h_target).square() + (h2 - h_target).square()).sum((1, 2)).mean()
        prediction = self.critic.predict(torch.cat((s, a), 1))
        p_loss = F.smooth_l1_loss(prediction, torch.cat((nxt - s, r[:, None]), 1))
        return q_loss, h_loss, p_loss, q1.mean()

    @torch.enable_grad()
    def step(self, obs, action, reward, next_obs, terminated, truncated):
        sample = self._experience(obs, action, reward, next_obs, terminated, truncated)
        s, a, r, nxt, done, w = sample
        future, q_target, h_target = self._targets(*sample)
        self.opt_q.zero_grad(set_to_none=False)
        q_loss, h_loss, p_loss, mean_q = self._losses(s, a, r, nxt, w, q_target, h_target)
        (q_loss + self.args.derivative_weight * h_loss + p_loss).backward()
        self.opt_q.step()

        self.opt_w.zero_grad(set_to_none=False)
        proposal, rho = self.writer(w, s, a, r, nxt)
        _, credit, local = self._continuation(nxt, proposal)
        tail = credit - local
        # Limit the desired move relative to the slow writer on the same
        # evidence. Keep its exact zero-gradient fixed point.
        rms = credit.square().mean((1, 2), keepdim=True).sqrt()
        step = self.args.radius * self.args.gamma * credit / rms.clamp_min(.001)
        target = future + step * (self.count > self.args.calibration_steps)
        error = (proposal - target).square().sum((1, 2))
        loss = (error * (~done)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.writer.parameters(), .5, foreach=True)
        self.opt_w.step()
        with torch.no_grad():
            torch._foreach_lerp_(self.slow, self.live, self.args.tau)
            self.metrics.copy_(torch.stack((
                q_loss, h_loss, p_loss, rho.mean(), self.w.square().mean().sqrt(),
                local.square().mean().sqrt(), tail.square().mean().sqrt(),
                F.cosine_similarity(local.flatten(1), tail.flatten(1), dim=1).mean(),
                (proposal - w).square().mean().sqrt(), mean_q, self.count.float(),
            )))
