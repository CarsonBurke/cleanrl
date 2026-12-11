"""Streamed Q-SALE actor with a cached, optional subsampled Fisher metric.

The sample is fixed throughout a trust step, including encoder distillation.
The objective, exact KL line search and paired Q check still use all states.
"""

import torch
import torch.nn.functional as F

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    actor_concentrations,
    beta_fisher_product,
    flat_actor,
    split_actor,
)
from cleanrl.ppo_continuous_action_q_sale_stream_v1 import StreamActor
from cleanrl.shared.rollout_graph import graph_compile


def _logit_metric(logits, head, aa, bb, cross):
    """Pull each 2x2 concentration Fisher block back to the two logits."""
    first, second = logits.chunk(2, -1)

    def slope(x):
        return torch.where(x > 20, 1.0, x.sigmoid())

    if head == "softplus":
        a, b = slope(first).double(), slope(second).double()
        return aa * a.square(), bb * b.square(), cross * a * b
    if head != "mode_softplus":
        raise ValueError("unsupported Beta parameterization")
    m, n = first.sigmoid(), (-first).sigmoid()
    p, dp = 2 * F.softplus(second), 2 * slope(second)
    # Separate derivatives match the two independent sigmoid operations near saturation.
    am, bm = (m * (1 - m) * p).double(), (-n * (1 - n) * p).double()
    ap, bp = (m * dp).double(), (n * dp).double()
    fm, gm = aa * am + cross * bm, cross * am + bb * bm
    fp, gp = aa * ap + cross * bp, cross * ap + bb * bp
    return am * fm + bm * gm, ap * fp + bp * gp, am * fp + bm * gp


def tanh_product(weights, observations, joint, hidden, metric, vector):
    """Apply J^T F J with cached tanh activations and logit Fisher blocks."""
    _, _, w2, _, w3, _ = weights
    v1, b1, v2, b2, v3, b3 = split_actor(vector.to(w2.dtype), weights)
    stem = joint[:, : w2.size(0)]
    stem_jac, trunk_jac = 1 - stem.square(), 1 - hidden.square()
    d1 = F.linear(observations, v1, b1) * stem_jac
    d2 = (F.linear(joint, v2, b2) + d1 @ w2[:, : stem.size(1)].T) * trunk_jac
    dx, dy = (F.linear(hidden, v3, b3) + d2 @ w3.T).chunk(2, -1)
    xx, yy, xy = metric
    g3 = torch.cat((xx * dx + xy * dy, xy * dx + yy * dy), -1) / observations.size(0)
    g2 = (g3 @ w3) * trunk_jac
    g1 = (g2 @ w2[:, : stem.size(1)]) * stem_jac
    return flat_actor(
        (
            g1.T @ observations,
            g1.sum(0),
            g2.T @ joint,
            g2.sum(0),
            g3.T @ hidden,
            g3.sum(0),
        )
    ).to(vector.dtype)


class FastActor(StreamActor):
    """Use the v1 actor's guarded full-state acceptance and ROCm replay pacing."""

    def __init__(self, agent, args, device):
        super().__init__(agent, args, device)
        if args.fisher_batch_size < 0:
            raise ValueError("fisher_batch_size must be nonnegative")
        rows = min(args.fisher_batch_size or args.batch_size, args.batch_size)
        self.fisher_generator = torch.Generator(device=device).manual_seed(
            args.seed + 104729
        )
        self.fisher_indices = torch.arange(rows, device=device)
        self.fisher_obs = torch.empty_like(self.observations[:rows])
        self.fisher_zs = torch.empty_like(self.actor_zs[:rows])
        self.tanh = args.actor_arch == "tanh"
        dtype = self.observations.dtype if self.tanh else self.aa.dtype
        self.metric = tuple(
            torch.empty_like(self.aa[:rows], dtype=dtype) for _ in range(3)
        )

        if self.tanh:
            self.hidden = self.fisher_obs.new_empty(rows, args.actor_width)
            self.joint = self.fisher_obs.new_empty(rows, args.actor_width + args.zs_dim)

            def product(vector):
                return tanh_product(
                    self.base_weights,
                    self.fisher_obs,
                    self.joint,
                    self.hidden,
                    self.metric,
                    vector,
                )
        else:

            def concentrations(weights):
                return actor_concentrations(
                    agent.actor, weights, self.fisher_obs, self.fisher_zs
                )

            def product(vector):
                return beta_fisher_product(
                    concentrations, self.base_weights, *self.metric, vector
                )

        def validation_q(obs, action, zs):
            zsa = agent.fixed_encoder.zsa(zs, action)
            return agent.critic(obs, action, zsa, zs).mean(-1)

        self.fisher_product = graph_compile(product) if args.compile else product
        self.validation_q = (
            graph_compile(validation_q) if args.compile else validation_q
        )

    @torch.no_grad()
    def load_rollout(
        self, observations, native_actions, old_logprobs, critic_observations=None
    ):
        n = self.fisher_indices.numel()
        if n < self.args.batch_size:
            order = torch.randperm(
                self.args.batch_size,
                device=self.device,
                generator=self.fisher_generator,
            )
            self.fisher_indices.copy_(order[:n])
        self.fisher_obs.copy_(observations.index_select(0, self.fisher_indices))
        super().load_rollout(
            observations, native_actions, old_logprobs, critic_observations
        )

    @torch.no_grad()
    def _load_fisher_basis(self):
        # Refresh after each distillation step or rollback. Replays reference these
        # buffers by address, including on subsequent rollouts with a new sample.
        super()._load_fisher_basis()
        self.fisher_zs.copy_(self.actor_zs.index_select(0, self.fisher_indices))
        blocks = tuple(
            x.index_select(0, self.fisher_indices)
            for x in (self.aa, self.bb, self.cross)
        )
        if self.tanh:
            actor = self.agent.actor
            self.joint.copy_(
                torch.cat((actor.stem(self.fisher_obs), self.fisher_zs), -1)
            )
            self.hidden.copy_(actor.trunk(self.joint))
            blocks = _logit_metric(actor.head(self.hidden), actor.beta_head, *blocks)
        for cache, value in zip(self.metric, blocks):
            cache.copy_(value)

    @torch.no_grad()
    def expected_q_gain(
        self, reference_alpha, reference_beta, candidate_alpha, candidate_beta, seed
    ):
        # Each of the 2 * draws evaluations uses the same fixed state encoder.
        # Repeat only row indices so memory stays bounded by the validation chunk.
        draws, n = self.args.actor_validation_samples, self.args.batch_size
        size = self.args.actor_validation_batch_size
        obs = self.critic_observations
        zs = self.agent.fixed_encoder.zs(obs)
        indices = torch.arange(n, device=self.device).repeat(draws).split(size)
        values = []
        for alpha, beta in (
            (reference_alpha, reference_beta),
            (candidate_alpha, candidate_beta),
        ):
            self.validation_generator.manual_seed(seed)
            concentration = torch.stack((alpha, beta), -1)[None].expand(
                draws, -1, -1, -1
            )
            native = torch._sample_dirichlet(
                concentration, generator=self.validation_generator
            )[..., 0]
            actions = (2 * native.clamp(1e-6, 1 - 1e-6) - 1).reshape(draws * n, -1)
            q = [
                self.validation_q(
                    obs.index_select(0, idx), action, zs.index_select(0, idx)
                )
                for idx, action in zip(indices, actions.split(size), strict=True)
            ]
            values.append(torch.cat(q).double().view(draws, n))
        paired = values[1] - values[0]
        return paired.mean(), (paired.var(0, unbiased=True).sum() / draws).sqrt() / n
