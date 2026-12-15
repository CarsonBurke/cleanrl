"""Bound the local improvement step around a lagged policy-weight proposal."""
import torch
from torch import nn
from torch.nn import functional as F

from cleanrl.shared.weight_bellman import WeightBellman, direct_gradient, grade_target


class ProximalWeightBellman(WeightBellman):
    def __init__(self, obs_dim, act_dim, args, device):
        super().__init__(obs_dim, act_dim, args, device)
        # A random initial H has 108 independent entries, and overwhelmed
        # the first action gradients in v1. Start with no continuation slope.
        for model in (self.critic, self.target):
            nn.init.zeros_(model.tail[-1].weight)
            nn.init.zeros_(model.tail[-1].bias)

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
                (proposal - w).square().mean().sqrt(), q1.mean(), self.count.float(),
            )))
