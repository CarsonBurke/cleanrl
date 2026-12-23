"""Two small critics that each see only one half of the environments, for the leak-free hindsight audit.

Fold f trains on transitions of env half f alone, at every rollout. A step formed from fold f on half f's states can
therefore be judged by the other half's returns no matter how much later the critic is, without having seen them."""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from cleanrl.shared.graph_step import capture_steps

FOLDS, TWINS = 2, 2


class PackedMLP(nn.Module):
    """FOLDS x TWINS independent (s, a) -> Q networks, packed [4, in, out]."""

    def __init__(self, inputs, width, generator):
        super().__init__()
        sizes = (inputs, width, width, 1)
        self.w = nn.ParameterList(
            nn.Parameter((2 * torch.rand(FOLDS * TWINS, a, b, generator=generator) - 1) * a**-0.5) for a, b in zip(sizes, sizes[1:])
        )
        self.b = nn.ParameterList(nn.Parameter(torch.zeros(FOLDS * TWINS, 1, b)) for b in sizes[1:])

    def forward(self, x):
        """[4, rows, in] -> [4, rows]."""
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            if i < 2:
                x = F.elu(F.layer_norm(x, x.shape[-1:]))
        return x.squeeze(-1)


class HalfCritics:
    def __init__(self, args, state_dim, action_dim, capacity, device):
        self.args, self.device, self.s_dim, self.a_dim = args, device, state_dim, action_dim
        self.generator = torch.Generator(device=device).manual_seed(args.seed + 50021)
        self.net = PackedMLP(state_dim + action_dim, args.small_width, torch.Generator().manual_seed(args.seed + 50023)).to(device)
        self.target = copy.deepcopy(self.net).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=3e-4, fused=True, capturable=True)
        self.inputs = torch.zeros(capacity, state_dim + action_dim, device=device)
        self.next_inputs = torch.zeros_like(self.inputs)
        self.rewards = torch.zeros(capacity, device=device)
        self.continues = torch.zeros(capacity, device=device)
        self.index = torch.zeros(args.small_updates, FOLDS, args.small_batch, dtype=torch.long, device=device)
        self.cursor = torch.zeros(1, dtype=torch.long, device=device)
        self.loss = torch.zeros((), device=device)
        self.block, self.graph, self.reward_scale, self.ready = 32, None, 1.0, False
        if args.small_updates % self.block:
            raise ValueError("small_updates must be a multiple of 32")

    def _step(self):
        for _ in range(self.block):
            rows = self.index.index_select(0, self.cursor)[0]  # [folds, batch]
            with torch.no_grad():
                bootstrap = self.target(self.next_inputs[rows].repeat_interleave(TWINS, 0)).view(FOLDS, TWINS, -1).amin(1)
                goal = self.rewards[rows] + self.args.gamma * self.continues[rows] * bootstrap
            prediction = self.net(self.inputs[rows].repeat_interleave(TWINS, 0))
            loss = F.smooth_l1_loss(prediction, goal.repeat_interleave(TWINS, 0), reduction="none").mean(1).sum()
            self.optimizer.zero_grad(set_to_none=False)
            loss.backward()
            self.optimizer.step()
            with torch.no_grad():
                for slow, fast in zip(self.target.parameters(), self.net.parameters()):
                    slow.lerp_(fast, 0.005)
                self.cursor.add_(1).remainder_(self.args.small_updates)
                self.loss.copy_(loss.detach())

    def train(self, trainer):
        """One rollout of updates on the main trainer's cached transitions (same states and next-policy laws)."""
        size, envs = trainer.buffer.size, self.args.num_envs
        with torch.no_grad():
            sa = self.s_dim + self.a_dim
            self.inputs[:size] = trainer.cached_oano[:size, :sa].float()
            concentration = torch.stack((trainer.cached_alpha[:size], trainer.cached_beta[:size]), -1)
            native = torch._sample_dirichlet(concentration, generator=self.generator)[..., 0]
            self.next_inputs[:size] = torch.cat((trainer.cached_oano[:size, sa:].float(), 2 * native - 1), -1)
            self.reward_scale = trainer.reward_scales.mean()
            self.rewards[:size] = trainer.cached_rew[:size, 0] / self.reward_scale
            self.continues[:size] = 1 - trainer.cached_term[:size, 0]
            # Rows are (step, env) in env order, so the env half is a residue class of the row index.
            half = envs // 2
            step = torch.randint(size // envs, self.index.shape, device=self.device, generator=self.generator)
            column = torch.randint(half, self.index.shape, device=self.device, generator=self.generator)
            self.index.copy_(step * envs + column + half * torch.arange(FOLDS, device=self.device)[None, :, None])
            self.cursor.zero_()
        if self.graph is None:
            state = [*self.target.parameters(), self.cursor, self.loss]
            self.graph = capture_steps([self._step], optimizers=[self.optimizer], state_tensors=state)[0]
        for _ in range(self.args.small_updates // self.block):
            self.graph.replay()
        self.ready = True

    def q_and_grad(self, states):
        """Adapter for ``expected_action_gradient``: ``states`` are the two halves' rows, fold f reads half f."""
        rows = states.shape[0] // FOLDS

        def evaluate(actions):
            D, N, d = actions.shape
            leaf = actions.detach().requires_grad_(True)
            with torch.enable_grad():
                x = torch.cat((states.expand(D, N, -1), leaf), -1).view(D, FOLDS, rows, -1).movedim(1, 0)
                q = self.net(x.reshape(FOLDS, D * rows, -1).repeat_interleave(TWINS, 0)).view(FOLDS, TWINS, D, rows).mean(1)
                g = torch.autograd.grad(q.sum(), leaf)[0]
            q = q.detach().movedim(0, 1).reshape(D, N, 1)
            return q * self.reward_scale, g[..., None] * self.reward_scale

        return evaluate
