"""Persistent one-step Q Epinet, adapted from Osband et al. (2023).

The bsuite setup in https://proceedings.mlr.press/v216/osband23a.html
uses discrete-action maximization. Here a sampled next action evaluates a
continuous policy. The shared Gaussian index is a hypothesis about Q, not an
independent draw for each transition. The fixed prior acts on raw state-action
inputs so its function stays fixed when learned representations change.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from cleanrl.shared.graph_step import ReplayWindow, capture_steps


class IndexedMLP(nn.Module):
    """MLP([x,z]) dot z, projecting the x rows just once for K indices."""

    def __init__(self, width, index_dim=2, hidden=50):
        super().__init__()
        self.features = nn.Linear(width, hidden)
        self.index = nn.Linear(index_dim, hidden, bias=False)
        self.out = nn.Linear(hidden, index_dim)
        for layer in (self.features, self.index, self.out):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x, z, *, paired=False):
        h = self.features(x)
        index = self.index(z)
        if paired:
            return (self.out(F.relu(h + index)) * z).sum(-1)
        return (self.out(F.relu(h.unsqueeze(0) + index[:, None])) * z[:, None]).sum(-1)


class EpinetQ(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.readout = nn.Linear(128, 1)
        self.learned = IndexedMLP(width + 128)
        self.prior = IndexedMLP(width).requires_grad_(False)
        self.register_buffer("prior_mean", torch.zeros(()))
        self.register_buffer("prior_gain", torch.ones(()))
        self.register_buffer("offset", torch.zeros(()))
        nn.init.zeros_(self.learned.out.weight)

    @torch.no_grad()
    def calibrate(self, x, z, scale):
        values = self.prior(x, z)
        self.prior_mean.copy_(values.mean())
        self.prior_gain.copy_(scale / values.std(unbiased=False).clamp_min(1e-7))

    def forward(self, x, z, *, paired=False):
        h = self.trunk(x)
        hidden = torch.cat((x, h.detach()), dim=-1)
        correction = self.learned(hidden, z, paired=paired)
        prior = (self.prior(x, z, paired=paired) - self.prior_mean) * self.prior_gain
        return self.readout(h).squeeze(-1) + correction + prior + self.offset


def state_action(obs, native):
    return torch.cat((obs, 2 * native - 1), dim=-1)


def policy_coordinates(native, alpha, beta):
    """Standardized Beta coordinates, encoded so state_action maps them to unit variance."""
    total = alpha + beta
    return 0.5 + 0.5 * (total * native - alpha) * torch.sqrt((total + 1) / (alpha * beta))


def td_objective(online, target, x, successor, reward, continuation, z, contexts=None):
    with torch.no_grad():
        label = reward + continuation * target(successor, z)
    error = (online(x, z) - label).square()
    if contexts is not None:
        # A transition keeps its own random half-space for its full replay
        # lifetime. A hypothesis sees the same subset on every revisit.
        error = error * (2.0 * (z @ contexts.T > 0))
    return error.mean()


@torch.no_grad()
def indexed_backup(policy, target, next_obs, z):
    """Sample one continuation per transition AND index from the live Beta policy.

    Replay stores environment transitions. Conditional actions must be drawn
    for each hypothesis, even when the original action came from a different z.
    """
    k, n = len(z), len(next_obs)
    states = next_obs.expand(k, n, -1).flatten(0, 1)
    indices = z[:, None, :].expand(k, n, -1).flatten(0, 1)
    alpha, beta = (1 + F.softplus(policy(torch.cat((states, indices), dim=-1)))).chunk(2, dim=1)
    native = torch.distributions.Beta(alpha, beta, validate_args=False).sample().clamp(1e-6, 1 - 1e-6)
    q = target(state_action(states, native), indices, paired=True)
    return q.view(k, n)


class Learner:
    """One optimizer, replay ring and target network for the lifetime of a run."""

    def __init__(self, obs_dim, act_dim, prior_scale=1.0, gamma=0.99, capacity=10000,
                 batch_size=128, num_indices=20, learning_rate=1e-3, tau=0.03, bootstrap=False, policy=None):
        if not (0 <= gamma < 1 and 0 < tau <= 1 and capacity >= batch_size > 0 and num_indices > 0):
            raise ValueError("invalid replay or Bellman settings")
        self.policy = policy
        self.width = obs_dim + act_dim
        self.next_width = self.width if policy is None else obs_dim
        self.online = EpinetQ(self.width).cuda()
        self.target = copy.deepcopy(self.online).requires_grad_(False)
        self.params = [p for p in self.online.parameters() if p.requires_grad]
        self.target_params = [self.target.get_parameter(name) for name, p in self.online.named_parameters()
                              if p.requires_grad]
        self.optimizer = torch.optim.Adam(self.params, lr=learning_rate, weight_decay=1e-6, fused=True)
        self.replay = torch.empty(capacity, self.width + self.next_width + 2, device="cuda")
        self.contexts = torch.empty(capacity, 2, device="cuda") if bootstrap else None
        self.context_rng = torch.Generator(device="cuda").manual_seed(2027)
        self.live = torch.zeros((), device="cuda")
        self.loss = torch.zeros((), device="cuda")
        self.capacity, self.batch_size, self.num_indices = capacity, batch_size, num_indices
        self.gamma, self.tau, self.prior_scale = gamma, tau, prior_scale
        self.position = self.size = self.updates = 0
        self.graph = None
        self.window = ReplayWindow()

    @torch.no_grad()
    def add(self, obs, act, reward, next_obs, terminated, next_act=None):
        """Use the true final observation for timeouts. Only terminals kill continuation."""
        n = len(obs)
        if not 0 < n <= self.capacity:
            raise ValueError("interleave replay insertion and updates in chunks no larger than the ring")
        x = state_action(obs, act)
        if self.size == 0:
            # A constant baseline accelerates propagation in continuing tasks.
            # It is part of both Q evaluations, including on terminal samples.
            z = torch.randn(256, 2, device=x.device)
            self.online.calibrate(x[:256], z, self.prior_scale)
            if not terminated.bool().any():
                self.online.offset.copy_(reward.mean() / (1 - self.gamma))
            self.target.load_state_dict(self.online.state_dict())
        if (next_act is None) != (self.policy is not None):
            raise ValueError("supply replay next actions only for a fixed policy")
        successor = next_obs if self.policy is not None else state_action(next_obs, next_act)
        rows = torch.cat((x, successor, reward[:, None],
                          self.gamma * (~terminated.bool())[:, None]), dim=1)
        first = min(n, self.capacity - self.position)
        self.replay[self.position:self.position + first].copy_(rows[:first])
        if first < n:
            self.replay[:n-first].copy_(rows[first:])
        if self.contexts is not None:
            contexts = torch.randn(n, 2, device=x.device, generator=self.context_rng)
            self.contexts[self.position:self.position + first].copy_(contexts[:first])
            if first < n:
                self.contexts[:n-first].copy_(contexts[first:])
        self.position = (self.position + n) % self.capacity
        self.size = min(self.capacity, self.size + n)
        self.live.fill_(self.size)

    def _step(self):
        indices = (torch.rand(self.batch_size, device="cuda") * self.live).long()
        rows = self.replay.index_select(0, indices)
        z = torch.randn(self.num_indices, 2, device="cuda")
        self.optimizer.zero_grad(set_to_none=False)
        x, successor = rows[:, :self.width], rows[:, self.width:-2]
        reward, continuation = rows[:, -2], rows[:, -1]
        contexts = None if self.contexts is None else self.contexts.index_select(0, indices)
        if self.policy is None:
            loss = td_objective(self.online, self.target, x, successor, reward, continuation, z, contexts)
        else:
            label = reward + continuation * indexed_backup(self.policy, self.target, successor, z)
            error = (self.online(x, z) - label).square()
            if contexts is not None:
                error = error * (2.0 * (z @ contexts.T > 0))
            loss = error.mean()
        loss.backward()
        nn.utils.clip_grad_norm_(self.params, 0.5, foreach=True)
        self.optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(self.target_params, self.params, self.tau)
            self.loss.copy_(loss)

    @torch.enable_grad()
    def train_steps(self, count):
        if self.size < self.batch_size or count <= 0:
            raise ValueError("require a full batch and positive update count")
        if self.graph is None:
            self.graph, = capture_steps([self._step], optimizers=[self.optimizer],
                                        state_tensors=[*self.target_params, self.loss])
        for _ in range(count):
            self.window.replay(self.graph)
        self.updates += count
        return self.loss.clone()

    @torch.no_grad()
    def predict(self, obs, act, z):
        return self.online(state_action(obs, act), z)
