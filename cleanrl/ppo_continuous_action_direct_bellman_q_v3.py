# Direct Bellman v3. Fit Q(lambda) minus V to centered action polynomials.
# Differentiate their exact Beta expectations to integrate out action noise.
# Keep the v2 trust region, value solve and fresh rollout cadence.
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
from cleanrl.ppo_continuous_action_direct_bellman_v1 import bellman, features, joint_kl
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
    residual: float = 0.0
    hidden_step: float = 0.6
    ridge: float = 0.001
    damping: float = 0.0003
    kl: float = 0.03
    max_grad_norm: float = 0.5
    save_model: bool = False


def moment_gradient(logits, linear, quadratic):
    """Derivative of E[linear*z + quadratic*(z²-1)] at the sampling policy.
    z uses fixed rollout mean and standard deviation, even when differentiating.
    """
    a, b = mode_beta_concentrations(logits, "softplus")
    total = a + b
    mean = a / total
    std = (mean * (1 - mean) / (total + 1)).sqrt()
    mode, precision = logits.chunk(2, -1)
    m = mode.sigmoid()
    dp = 2 * precision.sigmoid()
    dmode = (total - 2) * m * (-mode).sigmoid() / total
    dprecision = (m - mean) * dp / total
    weight = linear / std + quadratic * (1 - 2 * mean) / (mean * (1 - mean))
    return torch.cat(
        (weight * dmode, weight * dprecision - quadratic * dp / (total + 1)), 1
    )


def fit_advantage(basis, logits, actions, targets, ridge):
    a, b = mode_beta_concentrations(logits, "softplus")
    mean = a / (a + b)
    std = (mean * (1 - mean) / (a + b + 1)).sqrt()
    z = (actions - mean) / std
    terms = torch.cat((z, z.square() - 1), 1)
    design = (terms[:, :, None] * basis[:, None, :]).flatten(1)
    system = design.T @ design / len(basis)
    system.diagonal().add_(ridge)
    w, info = torch.linalg.solve_ex(system, design.T @ targets / len(basis))
    coefficients = basis @ w.view(terms.size(1), -1).T
    return (
        moment_gradient(logits, *coefficients.chunk(2, 1)),
        targets - design @ w,
        info.abs(),
    )


def kron_step(obs, h, score, logit_grad, weight, args):
    x = torch.cat((obs, torch.ones_like(obs[:, :1])), 1)
    signal = (score @ weight) * (1 - h.square())
    gradient = ((logit_grad @ weight) * (1 - h.square())).T @ x / len(x)
    gradient.mul_((args.max_grad_norm / gradient.norm().clamp_min(1e-12)).clamp_max(1))
    left, right = signal.T @ signal / len(x), x.T @ x / len(x)
    left.diagonal().add_(args.damping)
    right.diagonal().add_(args.damping)
    first, code1 = torch.linalg.solve_ex(left, gradient)
    second, code2 = torch.linalg.solve_ex(right, first.T)
    return second.T, torch.maximum(code1.abs(), code2.abs())


def improve(actor, obs, h, logits, actions, advantages, args):
    stem, _, head = actor
    x = torch.cat((h, torch.ones_like(h[:, :1])), 1)
    centered = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-6)
    _, fisher, score, metric = beta_system(x, logits, actions, centered)
    basis = torch.cat((obs, x[:, :16], x[:, -1:]), 1)
    logit_grad, error, qcode = fit_advantage(
        basis, logits, actions, centered, args.q_ridge
    )
    logit_grad.add_(args.residual * score * error[:, None])
    grad = (logit_grad.T @ x / len(x)).view(2, -1, x.size(1)).transpose(0, 1).flatten(1)
    grad.mul_((args.max_grad_norm / grad.norm().clamp_min(1e-12)).clamp_max(1))
    fisher.diagonal(dim1=1, dim2=2).add_(args.damping)
    direction, info = torch.linalg.solve_ex(fisher, grad.unsqueeze(-1))
    dh, code = kron_step(obs, h, score, logit_grad, head.weight, args)
    code = torch.maximum(info.abs().max(), torch.maximum(qcode, code))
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
    return torch.where(selected, measured, 0).sum(), code, step


def main():
    args = tyro.cli(Args)
    if (
        args.env_id != "HalfCheetah-v4"
        or not 0 < args.gamma < 1
        or args.num_envs < 2
        or args.num_steps < 1
        or args.max_grad_norm <= 0
        or args.hidden_step < 0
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
                value, next_value, check = bellman(
                    features(obs, h, pairs),
                    features(successor, actor[:2](successor), pairs),
                    batch.rewards.flatten(),
                    args.gamma,
                    args.ridge,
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
                kl, code, step = improve(
                    actor,
                    obs,
                    h,
                    actor[2](h),
                    batch.fields["action"].flatten(0, 1),
                    advantage.flatten(),
                    args,
                )
            metrics = torch.stack(
                (
                    kl,
                    step,
                    check,
                    code,
                    value.mean(),
                    advantage.std(),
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
    main()
