# Direct Bellman policy iteration v1. Solve the projected Bellman fixed point
# once per fresh rollout. Project GAE onto the Beta policy's score features
# by exact block Fisher solves. No minibatch optimization or target networks.
# Hypothesis: more policy improvement per second despite a fixed feature map.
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

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    TrackingObsNorm,
    raw_transition_observations,
)
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import get_gae_fn
from cleanrl.shared.q_sale_fast_actor import _logit_metric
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
    num_steps: int = 1024
    num_envs: int = 16
    env_threads: int = 8
    width: int = 96
    gamma: float = 0.99
    gae_lambda: float = 0.86
    ridge: float = 0.001
    damping: float = 0.0003
    kl: float = 0.03
    max_grad_norm: float = 0.5
    save_model: bool = False


def features(obs, h, pairs):
    i, j = pairs
    return torch.cat((obs, h, obs[:, i] * obs[:, j]), dim=1)


def bellman(x, nxt, rewards, gamma, ridge):
    """LSTD(0), eliminating the unpenalized intercept on continuing tasks."""
    # E[x (r - (x - gamma*x')w - (1-gamma)b)] = 0.
    n = len(x)
    centered = x - x.mean(0)
    delta = x - gamma * nxt
    matrix = (centered.T @ (delta - delta.mean(0))) / n
    matrix.diagonal().add_(ridge)
    rhs = centered.T @ (rewards - rewards.mean()) / n
    w, info = torch.linalg.solve_ex(matrix, rhs)
    intercept = (rewards - delta @ w).mean() / (1 - gamma)
    return x @ w + intercept, nxt @ w + intercept, info


def beta_system(h, logits, actions, advantages):
    """Analytic score gradient and all within-action Fisher blocks, ordered (mode, precision)."""
    a, b = mode_beta_concentrations(logits, "softplus")
    ab = a + b
    common = -torch.polygamma(1, ab)
    metric = _logit_metric(
        logits,
        "mode_softplus",
        torch.polygamma(1, a) + common,
        torch.polygamma(1, b) + common,
        common,
    )
    # Distinct action factors have zero cross Fisher in expectation.
    weights = torch.stack(metric).float().transpose(1, 2).reshape(-1, len(h))
    grams = torch.bmm(
        h.T.expand(len(weights), -1, -1), weights.unsqueeze(-1) * h
    ) / len(h)
    mm, pp, mp = grams.chunk(3)
    fisher = torch.cat(
        (torch.cat((mm, mp), 2), torch.cat((mp.transpose(1, 2), pp), 2)), 1
    )
    dig = torch.digamma(ab)
    da = actions.log() - torch.digamma(a) + dig
    db = torch.log1p(-actions) - torch.digamma(b) + dig
    z, s = logits.chunk(2, -1)
    m, n = z.sigmoid(), (-z).sigmoid()
    mode = (a - 1) * n * da - (b - 1) * m * db
    precision = 2 * s.sigmoid() * (m * da + n * db)
    scores = torch.stack((mode, precision), 2)
    grad = (scores.flatten(1).T @ (advantages[:, None] * h)).reshape(
        a.size(1), -1
    ) / len(h)
    return grad, fisher


def joint_kl(logits, candidates):
    a, b = mode_beta_concentrations(logits.double(), "softplus")
    x, y = mode_beta_concentrations(candidates.double(), "softplus")
    common = torch.digamma(a + b)
    normalizer = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
    terms = (
        torch.lgamma(x)
        + torch.lgamma(y)
        - torch.lgamma(x + y)
        - normalizer
        + (a - x) * (torch.digamma(a) - common)
        + (b - y) * (torch.digamma(b) - common)
    )
    return terms.sum(-1).mean(-1)


def improve(head, h, logits, actions, advantages, args):
    x = torch.cat((h, torch.ones_like(h[:, :1])), 1)
    centered = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-6)
    grad, fisher = beta_system(x, logits, actions, centered)
    grad.mul_((args.max_grad_norm / grad.norm().clamp_min(1e-12)).clamp_max(1))
    system = fisher.clone()
    system.diagonal(dim1=1, dim2=2).add_(args.damping)
    direction, info = torch.linalg.solve_ex(system, grad.unsqueeze(-1))
    curvature = (direction * (fisher @ direction)).sum()
    change = direction.reshape(-1, 2, x.size(1)).transpose(0, 1).flatten(0, 1)
    delta = x @ change.T
    scale = (2 * args.kl / curvature.clamp_min(1e-12)).sqrt()
    # Correct the local approximation, then enforce the exact full-state KL.
    initial = joint_kl(logits, logits + scale * delta)
    scale = scale * (args.kl / initial.clamp_min(1e-12)).sqrt().clamp_max(2).float()
    factors = torch.arange(5, device=h.device, dtype=h.dtype)
    scales = scale * (0.997 * 0.75**factors)
    measured = joint_kl(logits, logits + scales[:, None, None] * delta)
    valid = (
        torch.isfinite(measured)
        & (measured <= args.kl)
        & (curvature > 0)
        & (info == 0).all()
    )
    selected = valid & (valid.long().cumsum(0) == 1)
    step = torch.where(selected, scales, 0).sum()
    update = torch.where(step > 0, step * change, 0)
    head.weight.add_(update[:, :-1])
    head.bias.add_(update[:, -1])
    return torch.where(selected, measured, 0).sum(), info.abs().max(), step


def main():
    args = tyro.cli(Args)
    if (
        args.env_id != "HalfCheetah-v4"
        or not 0 < args.gamma < 1
        or args.num_envs < 2
        or args.num_steps < 1
        or args.max_grad_norm <= 0
        or min(args.ridge, args.damping, args.kl) <= 0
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
                    actor[2],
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
