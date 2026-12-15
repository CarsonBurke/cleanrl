"""Learn a coordinate-wise optimizer with a critic of its actual proposed weights.

One Gaussian draw of the rule per rollout controls all PPO epochs. A critic
of the first write predicts the block's final reward minus the pre-write
reward. Its path derivative plus a likelihood-ratio correction for the
prediction error estimates the terminal reward gradient. No learner unroll.
"""
import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 16


def propose(features, rule, lr):
    """Residual parameterization of the next weights. All coefficients are learned."""
    skip, hidden, output = rule.split([WIDTH, WIDTH * WIDTH, WIDTH], dim=-1)
    h = F.silu(features @ hidden.reshape(*rule.shape[:-1], WIDTH, WIDTH))
    logits = (features * skip.unsqueeze(-2) + h * output.unsqueeze(-2)).sum(-1)
    return features[..., 0] + (2 * lr) * torch.tanh(logits * 0.5)


class WeightCritic(nn.Module):
    """Pool embeddings of (weight, proposed weight, local state) within each tensor."""

    def __init__(self, sizes):
        super().__init__()
        self.sizes = sizes
        self.local = nn.Sequential(nn.Linear(WIDTH + 2, 16), nn.SiLU(), nn.Linear(16, 8), nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(8 * len(sizes), 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, features, proposed, scale):
        delta = (proposed - features[..., 0]) / scale.clamp_min(1e-8)
        data = torch.cat((features, proposed.unsqueeze(-1), delta.unsqueeze(-1)), -1)
        h = self.local(data)
        pooled = torch.cat([part.mean(-2) for part in h.split(self.sizes, dim=-2)], dim=-1)
        return self.readout(pooled).squeeze(-1)


class DirectWriter:
    """The policy and value network have no external optimizer."""

    def __init__(self, agent, args, device):
        self.params = list(agent.parameters())
        self.sizes = [p.numel() for p in self.params]
        self.axes = {}
        for trunk in (agent.actor, agent.critic):
            for stage in (trunk.first, trunk.second):
                branch = stage[0]
                self.axes.update({branch.gate.weight: 1, branch.up.weight: 1, branch.down.weight: 0})
            self.axes[trunk.head[0].weight] = 1
        self.length = args.lifetime_writes
        if self.length < 1 or args.learning_rate <= 0:
            raise ValueError("Positive horizon and learning rate required")
        self.learn = args.learn_rule
        self.control = args.use_control
        self.rng = torch.Generator(device=device).manual_seed(getattr(args, "seed", 1) + 1)
        self.lr = torch.tensor(float(args.learning_rate), device=device)
        self.initial_lr = args.learning_rate
        self.sigma = 0.012
        self.rule = torch.randn(WIDTH * (WIDTH + 2), device=device) * 0.04
        self.rule[:WIDTH].zero_()
        # Start with a descent direction. The writer can overwrite or reverse it.
        self.rule[2] = -1.0
        self.sample = self.rule.clone()
        self.critic = WeightCritic(self.sizes).to(device)
        self.outer = torch.optim.Adam([self.rule], lr=0.002, maximize=True, fused=True)
        self.fit = torch.optim.Adam(self.critic.parameters(), lr=0.003, fused=True)
        n = sum(self.sizes)
        self.m = self.rule.new_zeros(n)
        self.v = self.m.clone()
        self.last = self.m.clone()
        self.age = self.lr.new_zeros(())
        self.reward = self.age.clone()
        self.first = torch.ones((), dtype=torch.bool, device=device)
        self.features = self.m.new_zeros(n, WIDTH)
        self.proposed = self.m.clone()
        self.history = []
        self.pending = None
        actor_ids = {id(p) for p in agent.actor.parameters()}
        head_ids = {id(p) for t in (agent.actor, agent.critic) for p in t.head.parameters()}
        self.tags = torch.cat([
            self.rule.new_tensor([float(id(p) in actor_ids), float(id(p) in head_ids),
                                  float(p.ndim == 1), i / len(self.params)]).expand(p.numel(), -1)
            for i, p in enumerate(self.params)
        ])

    def capture_tensors(self):
        return self.m, self.v, self.last, self.age, self.first, self.features, self.proposed

    def state_dict(self):
        return dict(rule=self.rule, critic=self.critic.state_dict(), outer=self.outer.state_dict(),
                    fit=self.fit.state_dict(), m=self.m, v=self.v, last=self.last, age=self.age,
                    rng=self.rng.get_state())

    def normalize(self, flat):
        parts = []
        for p, chunk in zip(self.params, flat.split(self.sizes, -1)):
            if p in self.axes:
                mat = chunk.reshape(*flat.shape[:-1], *p.shape)
                chunk = F.normalize(mat, dim=self.axes[p] - 2).flatten(-2)
            parts.append(chunk)
        return torch.cat(parts, -1)

    @torch.no_grad()
    def step(self):
        old = torch.cat([p.flatten() for p in self.params])
        g = torch.cat([p.grad.flatten() for p in self.params])
        self.age.add_(1)
        self.m.lerp_(g, 0.1)
        self.v.lerp_(g.square(), 0.001)
        rms = (self.v / (1 - 0.999 ** self.age)).sqrt() + 1e-5
        momentum = self.m / (1 - 0.9 ** self.age) / rms
        scaled = (g / rms).clamp(-6, 6)
        # Communicate across incoming and outgoing connections of each neuron.
        context = []
        for p, chunk in zip(self.params, scaled.split(self.sizes)):
            mat = chunk.view(p.shape[0], -1)
            context.append(torch.stack((mat.mean(1, keepdim=True).expand_as(mat),
                                        mat.mean(0, keepdim=True).expand_as(mat),
                                        mat.abs().mean().expand_as(mat)), -1).view(-1, 3))
        local = torch.stack((old, scaled, momentum, torch.log1p(1e4 * rms), self.last,
                             old * scaled, scaled * momentum, torch.ones_like(old)), 1)
        shared = torch.stack((self.reward / 10, self.lr / self.initial_lr,
                              scaled.abs().mean())).expand(len(old), -1)
        x = torch.cat((local, torch.cat(context), self.tags, shared[:, :1]), 1)
        # Include global activity and annealing context in the constant channel.
        x[:, 7] = shared[:, 1] + shared[:, 2]
        new = self.normalize(propose(x, self.sample, self.lr))
        self.features.copy_(torch.where(self.first, x, self.features))
        self.proposed.copy_(torch.where(self.first, new, self.proposed))
        self.first.fill_(False)
        self.last.copy_(((new - old) / self.lr.clamp_min(1e-8)).clamp(-6, 6))
        torch._foreach_copy_(self.params, [a.view_as(p) for p, a in zip(self.params, new.split(self.sizes))])

    def observe(self, reward, final=False):
        """Consume the last rollout before sampling any write for the next one."""
        metrics = {}
        if self.pending is not None:
            self.history.append((*self.pending, self.features.clone(), self.proposed.clone()))
            self.pending = None
            if final or len(self.history) == self.length:
                metrics = self._verify(reward.detach())
                self.history.clear()
        if not final:
            self.reward.copy_(reward.detach())
            noise = torch.randn(self.rule.shape, device=self.rule.device, generator=self.rng)
            self.sample.copy_(self.rule + self.sigma * noise)
            self.first.fill_(True)
            self.pending = (self.reward.clone(), noise, self.lr.clone())
        return metrics

    @torch.enable_grad()
    def _verify(self, terminal):
        before, noise, lr, x, actual = [torch.stack(a) for a in zip(*self.history)]
        target = terminal - before
        # Recompute only the first proposal per rollout, holding its history fixed.
        # The critic is evaluated BEFORE fitting any labels from this block.
        rule = self.rule.detach().requires_grad_()
        proposal = self.normalize(propose(x, rule + self.sigma * noise, lr[:, None]))
        prediction = self.critic(x, proposal, lr[:, None])
        path, = torch.autograd.grad(prediction.sum(), rule)
        score = noise / self.sigma
        residual = ((target - prediction.detach())[:, None] * score).sum(0)
        raw = (target[:, None] * score).sum(0)
        gradient = path + residual if self.control else raw
        initial = self.rule.clone()
        if self.learn:
            self.rule.grad = gradient
            self.outer.step()
            self.outer.zero_grad(set_to_none=True)
        for _ in range(3):
            loss = F.mse_loss(self.critic(x, actual, lr[:, None]), target)
            self.fit.zero_grad(set_to_none=True)
            loss.backward()
            self.fit.step()
        self.fit.zero_grad(set_to_none=True)
        return {
            "direct/movement": (self.rule - initial).norm(),
            "direct/gradient": gradient.norm(), "direct/path": path.norm(),
            "direct/residual": residual.norm(), "direct/raw": raw.norm(),
            "direct/terminal": terminal, "direct/prediction_mse": (prediction.detach() - target).square().mean(),
            "direct/zero_mse": target.square().mean(), "direct/replay_error": (proposal.detach() - actual).abs().max(),
            "direct/writes": terminal.new_tensor(len(self.history)),
        }
