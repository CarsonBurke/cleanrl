# Direct Bellman v4. A joint expected-SARSA solve evaluates V and the centered
# quadratic advantage in one system. The optional prior transports the previous
# advantage function to the new policy coordinates without replaying samples.
import math
import os
import time
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch
import tyro
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_direct_bellman_adaptive_v2 import beta_system
from cleanrl.ppo_continuous_action_direct_bellman_q_v3 import kron_step, moment_gradient
from cleanrl.ppo_continuous_action_direct_bellman_v1 import features, joint_kl
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    TrackingObsNorm,
    raw_transition_observations,
)
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import get_gae_fn
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler, mode_beta_concentrations
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-3]
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    total_timesteps: int = 8_000_000
    num_steps: int = 512
    num_envs: int = 16
    env_threads: int = 8
    width: int = 96
    gamma: float = 0.99
    gae_lambda: float = 0.86
    q_ridge: float = 0.05
    residual: float = 1.0
    prior: float = 0.0
    hidden_step: float = 0.6
    ridge: float = 0.001
    damping: float = 0.0003
    kl: float = 0.03
    max_grad_norm: float = 0.5
    save_model: bool = False


def pooled_snapshot(mean, scale, device):
    # PooledObsNorm replicates the same statistics across lanes.
    return torch.as_tensor(np.stack((mean[0], scale[0])), device=device)


def moments(logits):
    a, b = mode_beta_concentrations(logits, "softplus")
    total = a + b
    return a / total, ((a / total) * (b / total) / (total + 1)).sqrt()


def action_basis(obs, h):
    return torch.cat((obs, h[:, :16], torch.ones_like(obs[:, :1])), 1)


def transport(coeff, old, new):
    """Rewrite a fixed quadratic under a new standardized action, dropping E_new[A]."""
    shift = (new[0] - old[0]) / old[1]
    scale = new[1] / old[1]
    linear, quad = coeff.chunk(2, 1)
    return torch.cat(((linear + 2 * shift * quad) * scale, quad * scale.square()), 1)


@dataclass
class Prior:
    norm: torch.Tensor
    weights: tuple
    coefficients: torch.Tensor

    def predict(self, obs, norm, current, terms):
        # Undo the input affine transform, then evaluate the old policy. As in
        # the rollout, raw inputs beyond the clipping range are censored.
        x = ((obs * norm[1] + norm[0] - self.norm[0]) / self.norm[1]).clamp(-10, 10)
        w, b, u, c = self.weights
        h = (x @ w.T + b).tanh()
        old = moments(h @ u.T + c)
        coeff = action_basis(x, h) @ self.coefficients.T
        return (terms * transport(coeff, old, current)).sum(1)


def solve_q(x, nxt, design, r, gamma, ridge, q_ridge, prior=0.0, prediction=None):
    """Projected Bellman equation. Expected successor action features vanish."""
    n = len(x)
    delta = x - gamma * nxt
    # Eliminate the unpenalized intercept. Only the V block needs a
    # nonsymmetric cross moment. A prior adds E[d(d'w - A_old)] to A rows.
    xc = x - x.mean(0)
    dc = design - design.mean(0)
    left = torch.cat((xc, dc), 1)
    right = torch.cat((delta - delta.mean(0), dc), 1)
    matrix = left.T @ right / n
    rhs = left.T @ (r - r.mean()) / n
    k = x.size(1)
    if prediction is not None:
        matrix[k:, k:].mul_(1 + prior)
        rhs[k:].add_(dc.T @ prediction, alpha=prior / n)
    matrix.diagonal()[:k].add_(ridge)
    matrix.diagonal()[k:].add_(q_ridge)
    w, info = torch.linalg.solve_ex(matrix, rhs)
    fitted = design @ w[k:]
    intercept = (r - delta @ w[:k] - fitted).mean() / (1 - gamma)
    return x @ w[:k] + intercept, nxt @ w[:k] + intercept, w[k:], fitted, info


def evaluate(
    actor, obs, successor, h, logits, actions, rewards, pairs, args, previous, norm
):
    current = moments(logits)
    z = (actions - current[0]) / current[1]
    terms = torch.cat((z, z.square() - 1), 1)
    basis = action_basis(obs, h)
    design = (terms[:, :, None] * basis[:, None, :]).flatten(1)
    prediction = (
        None if previous is None else previous.predict(obs, norm, current, terms)
    )
    value, next_value, w, fitted, code = solve_q(
        features(obs, h, pairs),
        features(successor, actor[:2](successor), pairs),
        design,
        rewards,
        args.gamma,
        args.ridge,
        args.q_ridge,
        args.prior,
        prediction,
    )
    coefficients = w.view(terms.size(1), -1)
    prior = (
        Prior(norm, tuple(p.detach().clone() for p in actor.parameters()), coefficients)
        if args.prior
        else None
    )
    gradient = moment_gradient(logits, *(basis @ coefficients.T).chunk(2, 1))
    return value, next_value, gradient, fitted, code, prior


def improve(actor, obs, h, logits, actions, advantages, args, gradient, fitted):
    stem, _, head = actor
    x = torch.cat((h, torch.ones_like(h[:, :1])), 1)
    centered = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-6)
    _, fisher, score, metric = beta_system(x, logits, actions, centered)
    scale = advantages.std().clamp_min(1e-6)
    analytic = gradient / scale
    residual = score * (centered - fitted / scale)[:, None]
    logit_grad = analytic + args.residual * residual
    ga = analytic.T @ x
    gr = residual.T @ x
    cosine = (ga * gr).sum() / (ga.norm() * gr.norm()).clamp_min(1e-12)
    ratio = gr.norm() / ga.norm().clamp_min(1e-12)
    diagnostics = (cosine, ratio, ((centered - fitted / scale).square().mean()))
    grad = (logit_grad.T @ x / len(x)).view(2, -1, x.size(1)).transpose(0, 1).flatten(1)
    grad.mul_((args.max_grad_norm / grad.norm().clamp_min(1e-12)).clamp_max(1))
    fisher.diagonal(dim1=1, dim2=2).add_(args.damping)
    direction, info = torch.linalg.solve_ex(fisher, grad.unsqueeze(-1))
    dh, code = kron_step(obs, h, score, logit_grad, head.weight, args)
    code = torch.maximum(info.abs().max(), code)
    change = direction.reshape(-1, 2, x.size(1)).transpose(0, 1).flatten(0, 1)
    z = stem(obs)
    dz = obs @ dh[:, :-1].T + dh[:, -1]

    def norm(delta):
        dm, dp = delta.chunk(2, -1)
        mm, pp, mp = metric
        return (
            (mm * dm.square() + pp * dp.square() + 2 * mp * dm * dp)
            .sum(1)
            .mean()
            .clamp_min(1e-12)
            .sqrt()
        )

    out = x @ change.T
    hidden = (dz * (1 - h.square())) @ head.weight.T
    # Compare both blocks in policy space. An initially zero readout
    # makes the stem irrelevant until the first accepted step.
    ratio = args.hidden_step * (norm(out) / norm(hidden)).clamp_max(10)
    dh.mul_(ratio)
    dz.mul_(ratio)
    scale = math.sqrt(2 * args.kl) / norm(out + ratio * hidden)

    def candidate(t):
        new_h = (z + t * dz).tanh()
        return head(new_h) + t * (new_h @ change[:, :-1].T + change[:, -1])

    initial = joint_kl(logits, candidate(scale))
    scale = scale * (args.kl / initial.clamp_min(1e-12)).sqrt().clamp_max(2).float()
    scales = scale * (0.99 * 0.75 ** torch.arange(5, device=h.device, dtype=h.dtype))
    proposals = candidate(scales[:, None, None])
    measured = joint_kl(logits, proposals)
    gain = ((proposals - logits) * logit_grad).sum((1, 2))
    valid = (gain > 0) & (measured > 0) & (measured <= args.kl) & (code == 0)
    selected = valid & (valid.long().cumsum(0) == 1)
    step = torch.where(selected, scales, 0).sum()
    for layer, delta in ((head, change), (stem, dh)):
        update = torch.where(step > 0, step * delta, 0)
        layer.weight.add_(update[:, :-1])
        layer.bias.add_(update[:, -1])
    return torch.where(selected, measured, 0).sum(), code, step, diagnostics


def train(args, evaluator):
    if (
        args.env_id != "HalfCheetah-v4"
        or not 0 < args.gamma < 1
        or args.num_envs < 2
        or args.num_steps < 1
        or args.max_grad_norm <= 0
        or args.hidden_step < 0
        or args.prior < 0
        or min(args.q_ridge, args.ridge, args.damping, args.kl) <= 0
    ):
        raise ValueError(
            "continuing HalfCheetah with positive ridge, damping and trust region required"
        )
    configure_runtime(
        cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False
    )
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    n, t = args.num_envs, args.num_steps
    with ExitStack() as resources, torch.no_grad():
        writer = SummaryWriter("runs/" + name)
        resources.callback(writer.close)
        writer.add_text("hyperparameters", str(vars(args)))
        env = make_mujoco_vector_env(
            args.env_id, n, backend="native", num_threads=args.env_threads
        )
        resources.callback(env.close)
        step_env = make_rollout_step(env)
        obs_shape = env.single_observation_space.shape
        dim = env.single_action_space.shape[0]
        actor = nn.Sequential(
            nn.Linear(obs_shape[0], args.width),
            nn.Tanh(),
            nn.Linear(args.width, 2 * dim),
        ).to(device)
        actor[0].weight.normal_(0, 1 / math.sqrt(obs_shape[0]))
        actor[0].bias.uniform_(-0.75, 0.75)
        actor[2].weight.zero_()
        actor[2].bias.zero_()
        mirror = make_host_mirror(actor, n)
        mirror.refresh()
        sampler = make_beta_sampler(
            n,
            dim,
            env.single_action_space.low,
            env.single_action_space.high,
            parameterization="mode_softplus",
        )
        transfer = RolloutTransfer(
            t,
            n,
            obs_shape,
            device,
            store_transition_observations=True,
            fields={"obs": obs_shape, "action": (dim,)},
        )
        resources.callback(transfer.close)
        obs_norm = TrackingObsNorm(n, obs_shape)
        reward_norm = VectorRewardNorm(n, args.gamma)
        gae = get_gae_fn(compiled=True, mode="default", explicit_next_values=True)
        pairs = torch.triu_indices(obs_shape[0], obs_shape[0], device=device)
        timer = PhaseTimer()
        start = time.perf_counter()
        horizon = episode_horizon(args.env_id)
        warm = run_phase_warmup(
            env,
            obs_norm=obs_norm,
            rew_norm=reward_norm,
            act_fn=lambda x: sampler(mirror(x), rng)[1],
            horizon=horizon,
            phase_offsets=compute_phase_offsets(n, horizon, args.seed),
            seed=args.seed,
        )
        total, suppress = warm.transitions, warm.suppress_mask
        if args.total_timesteps < total + n * t:
            raise ValueError("Budget must cover phase warmup and one full rollout")
        previous = time.perf_counter()
        prior = None
        for iteration in range((args.total_timesteps - total) // (n * t)):
            mirror.refresh()
            mean = obs_norm.means.astype(np.float32)
            scale = np.sqrt(obs_norm.variances + obs_norm.epsilon).astype(np.float32)
            x = np.clip((obs_norm.raw - mean) / scale, -10, 10)
            for i in range(t):
                with timer.span("rollout", use_cuda=False):
                    native, actions = sampler(mirror(x), rng)
                with timer.span("env", use_cuda=False):
                    raw, r, term, trunc, infos = step_env(actions)
                with timer.span("normalize_transfer", use_cuda=False):
                    successor = raw_transition_observations(raw, term, trunc, infos)
                    obs_norm.normalize_step(raw, term, trunc, infos)
                    # Raw rewards are required for the constant-intercept equation.
                    next_x = np.clip((obs_norm.raw - mean) / scale, -10, 10)
                    final_x = (
                        next_x
                        if successor is raw
                        else np.clip((successor - mean) / scale, -10, 10)
                    )
                    transfer.push(
                        i,
                        r,
                        term,
                        trunc,
                        transition_observations=final_x,
                        obs=x,
                        action=native,
                    )
                    x = next_x
                total += n
                for lane, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[lane]:
                            suppress[lane] = False
                        else:
                            writer.add_scalar(
                                "charts/episodic_return",
                                float(info["episode"]["r"]),
                                total,
                            )
                            writer.add_scalar(
                                "charts/episodic_length",
                                float(info["episode"]["l"]),
                                total,
                            )
            with timer.span("critic"):
                batch = transfer.upload()
                obs = batch.fields["obs"].flatten(0, 1)
                successor = batch.transition_observations.flatten(0, 1)
                h = actor[:2](obs)
                logits = actor[2](h)
                actions = batch.fields["action"].flatten(0, 1)
                norm = pooled_snapshot(mean, scale, device) if args.prior else None
                value, next_value, gradient, fitted, check, prior = evaluator(
                    actor,
                    obs,
                    successor,
                    h,
                    logits,
                    actions,
                    batch.rewards.flatten(),
                    pairs,
                    args,
                    prior,
                    norm,
                )
                advantage, _ = gae(
                    batch.rewards,
                    value.view(t, n),
                    batch.terminations,
                    batch.truncations,
                    next_value.view(t, n),
                    args.gamma,
                    args.gae_lambda,
                )
            with timer.span("update"):
                kl, code, step, diagnostics = improve(
                    actor,
                    obs,
                    h,
                    logits,
                    actions,
                    advantage.flatten(),
                    args,
                    gradient,
                    fitted,
                )
            metrics = torch.stack(
                (
                    kl,
                    step,
                    check,
                    code,
                    value.mean(),
                    advantage.std(),
                    *diagnostics,
                    batch.terminations.sum(),
                )
            ).tolist()
            if (
                not np.isfinite(metrics).all()
                or metrics[2]
                or metrics[3]
                or metrics[-1]
            ):
                raise RuntimeError(
                    f"invalid direct solve or true termination: {metrics}"
                )
            for tag, val in zip(
                (
                    "actor_trust/joint_kl",
                    "actor_trust/scale",
                    "critic/info",
                    "actor_trust/info",
                    "critic/value",
                    "critic/adv_std",
                    "critic/head_grad_cosine",
                    "critic/residual_to_analytic",
                    "critic/relative_mse",
                ),
                metrics,
            ):
                writer.add_scalar(tag, val, total)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], total)
            timer.reset()
            now = time.perf_counter()
            writer.add_scalar("charts/SPS", total / (now - start), total)
            writer.add_scalar("charts/interval_SPS", n * t / (now - previous), total)
            if iteration % 10 == 0:
                print(
                    f"step={total} SPS={total / (now - start):.0f} KL={metrics[0]:.5f}",
                    flush=True,
                )
            previous = now
        if args.save_model:
            torch.save(
                {
                    "actor": actor.state_dict(),
                    "mean": mean,
                    "scale": scale,
                    "args": vars(args),
                },
                writer.log_dir + "/actor.pt",
            )


if __name__ == "__main__":
    train(tyro.cli(Args), evaluate)
