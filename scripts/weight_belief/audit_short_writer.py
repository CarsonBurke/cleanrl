"""Native HalfCheetah validation of five-episode writable controllers.

Each of 64 lifetimes receives five fresh physical starts. All interventions
reuse those starts and the same GPU generator state. Once policies diverge,
state-dependent sampling can produce different draws. SEs use independent
lifetimes as units and are conditional on this checkpoint.
"""

from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.fast_sphere import FastPopulation, _forward
from cleanrl.weight_belief.evolved_writer_hc_v12 import GENES, residual
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v10 import episode_weights
from cleanrl.weight_belief.evolved_writer_hc_v16 import ResidualPopulation
from cleanrl.weight_belief.evolved_writer_hc_v17 import HIDDEN, WriterPopulation
from cleanrl.weight_belief.evolved_writer_hc_v22 import CompactPopulation
from cleanrl.weight_belief.evolved_writer_hc_v23 import INPUTS, SquaredPopulation


MODES = ("live", "erase", "no_writes", "no_reward_input", "freeze_after_one", "axis", "expected_target")
EPISODES = 5
LANES = 64


def deterministic_step(pop, x, expected):
    """Replace only the sampled target before the nonlinear retraction."""
    output, action, shapes = _forward(pop.w, x, pop.units, pop.previous)
    mu = output[:, 1:].flatten(1)
    norm = mu.norm(dim=1, keepdim=True)
    fallback = torch.zeros_like(mu)
    fallback[:, 0] = 1
    target = torch.where(norm > 0, mu / norm.clamp_min(1e-30), fallback)
    if expected:
        kappa = shapes[0] - shapes[1]
        target *= kappa / (kappa + GENES - 1)
    alpha = output[:, 0, 13:14].abs()
    if pop.midpoint:
        alpha = torch.full_like(alpha, 0.5)
    updated = residual(pop.w.flatten(1), target, alpha, pop.radius)
    pop.w.copy_(updated.view_as(pop.w))
    pop.previous.copy_(action)
    return {"action": action}


@torch.no_grad()
def evaluate(obj, key, horizon, starts, modes):
    args = obj["args"]
    hidden = args.get("hidden", HIDDEN)
    if obj["version"] in (23, 24, 25, 26, 27):
        pop = SquaredPopulation(LANES, hidden, args["width"])
    elif obj["version"] == 22:
        pop = CompactPopulation(LANES, hidden)
    elif obj["version"] in (17, 18, 20):
        pop = WriterPopulation(LANES)
    elif obj["version"] == 16:
        pop = ResidualPopulation(LANES)
    elif args["action_head"] != "tanh":
        raise ValueError("Deterministic write controls require the tanh action head")
    else:
        pop = FastPopulation(LANES, action_head=args["action_head"], midpoint=args["midpoint"])
    graph = RolloutStepGraph(pop.step, 1, LANES, (18,), "cuda")
    controls = {
        mode: RolloutStepGraph(lambda x, m=mode: deterministic_step(pop, x, m == "expected_target"),
                               1, LANES, (18,), "cuda")
        for mode in modes if mode in ("axis", "expected_target")
    }
    rng = torch.cuda.get_rng_state()
    genomes = obj[key].expand(LANES, -1)
    returns = np.zeros((EPISODES, len(modes), LANES), dtype=np.float64)
    costs = np.zeros_like(returns)
    inputs = np.empty((LANES, 18), dtype=np.float32)
    initial_obs = np.empty((EPISODES, LANES, 17), dtype=np.float64)
    snapshots = {}
    with closing(make_mujoco_vector_env(
        "HalfCheetah-v4", LANES, num_threads=16, max_episode_steps=1001, copy=False
    )) as env:
        advance = make_rollout_step(env)
        # Record an independent lifetime per lane. Replay only its weights,
        # keeping each recipient's own observations, actions and rewards.
        replay = "donor_sequence" in modes
        if replay:
            donor_starts = np.random.default_rng(obj["args"]["seed"]).integers(
                2_140_000_000, 2_147_483_647, starts.shape)
            donor_w = pop.w.new_empty(EPISODES, horizon, *pop.w.shape)
        for j in range(-int(replay), len(modes)):
            mode = "donor" if j < 0 else modes[j]
            active = controls.get(mode, graph)
            torch.cuda.set_rng_state(rng)
            pop.reset(genomes)
            if mode == "writer_no_experience":
                pop.encoder[:, :INPUTS-1].zero_()
            if mode == "writer_no_weights":
                pop.encoder[:, INPUTS:].zero_()
            if mode == "writer_no_reward":
                pop.encoder[:, INPUTS-2].zero_()
            if mode == "weights_only":
                pop.writer[:, :hidden].zero_()
            if mode == "hidden_only":
                pop.writer[:, hidden:].zero_()
            if mode == "no_writes":
                pop.enabled.zero_()
            for i, seeds in enumerate(donor_starts if j < 0 else starts):
                obs, _ = env.reset(seed=seeds.tolist())
                if mode == "live":
                    initial_obs[i] = obs
                elif j >= 0:
                    np.testing.assert_array_equal(obs, initial_obs[i])
                pop.boundary()
                if mode == "donor_boundary":
                    pop.w.copy_(donor_w[i, 0])
                if i and mode == "erase":
                    pop.w.copy_(pop.initial)
                if i == 1 and mode == "freeze_after_one":
                    frozen = pop.w.clone()
                    pop.enabled.zero_()
                inputs[:, :17] = obs
                inputs[:, 17] = 0
                for t in range(horizon):
                    if mode == "donor":
                        donor_w[i, t].copy_(pop.w)
                    elif mode == "donor_sequence":
                        pop.w.copy_(donor_w[i, t])
                    if mode == "live" and i == 0 and t in (0, 1, 2, 4, 8, 16, 32):
                        snapshots[t] = pop.w.clone()
                    action = active.step(inputs)
                    if not np.isfinite(action).all():
                        raise FloatingPointError("Nonfinite action")
                    obs, raw, term, trunc, _ = advance(action)
                    if term.any() or trunc.any():
                        raise RuntimeError("Unexpected physical reset")
                    if j >= 0:
                        returns[i, j] += raw
                        costs[i, j] += 0.1 * np.square(action).sum(1).astype(np.float64)
                    inputs[:, :17] = obs
                    inputs[:, 17] = 0 if mode == "no_reward_input" else raw
                # Consume the final observation and reward before applying the
                # next episode's intervention. The emitted action is discarded.
                active.step(inputs)
                if mode == "live":
                    snapshots[(i + 1) * horizon] = pop.w.clone()
                if mode == "no_writes":
                    torch.testing.assert_close(pop.w, pop.initial, rtol=0, atol=0)
                if i and mode == "freeze_after_one":
                    torch.testing.assert_close(pop.w, frozen, rtol=0, atol=0)
            if mode in ("erase", "freeze_after_one", "donor_boundary"):
                np.testing.assert_array_equal(returns[0, j], returns[0, 0])
                np.testing.assert_array_equal(costs[0, j], costs[0, 0])
    if not np.isfinite(returns).all():
        raise FloatingPointError("Nonfinite episode return")
    w = torch.stack(list(snapshots.values())).double()
    gram = w.mT @ w
    participation = gram.diagonal(dim1=-2, dim2=-1).sum(-1).square() / gram.square().sum((-1, -2))
    return returns, costs, np.array(list(snapshots)), participation.cpu().numpy()


def summarize(values):
    return values.mean(axis=-1), values.std(axis=-1, ddof=1) / np.sqrt(values.shape[-1])


def report(log, prefix, step, returns, modes):
    for j, name in enumerate(modes):
        scores = returns[:, j]
        mean, se = summarize(scores)
        weighted, weighted_se = summarize(episode_weights() @ scores)
        print(f"{name} episode_mean={mean.round(3)} SE={se.round(3)} "
              f"weighted={weighted:.3f} SE={weighted_se:.3f}")
        for i, (score, error) in enumerate(zip(mean, se, strict=True), 1):
            log.add_scalar(f"{prefix}/{name}/episode_{i}", score, step)
            log.add_scalar(f"{prefix}/{name}/episode_{i}_se", error, step)
        log.add_scalar(f"{prefix}/{name}/weighted", weighted, step)
        log.add_scalar(f"{prefix}/{name}/weighted_se", weighted_se, step)
        if j:
            paired = returns[:, 0] - scores
            mean, se = summarize(paired)
            late, late_se = summarize(paired[1:].mean(axis=0))
            print(f"live minus {name} paired_mean={mean.round(3)} SE={se.round(3)} "
                  f"episodes_2_to_5={late:.3f} SE={late_se:.3f}")
            log.add_scalar(f"{prefix}/live_minus_{name}/episodes_2_to_5", late, step)
            log.add_scalar(f"{prefix}/live_minus_{name}/episodes_2_to_5_se", late_se, step)


def main(checkpoint: Path, horizon: int = 64, selected: bool = False, winner_start: bool = False, live_only: bool = False):
    if not 1 <= horizon <= 1000:
        raise ValueError("Horizon must be between 1 and 1000")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    obj = torch.load(checkpoint, map_location="cuda", weights_only=False)
    if obj["version"] not in (14, 15, 16, 17, 18, 20, 22, 23, 24, 25, 26, 27):
        raise ValueError("Unsupported checkpoint version")
    key = "selected" if selected else "center"
    if winner_start:
        if selected or "winner_start" not in obj:
            raise ValueError("winner_start requires v18 and excludes selected")
        key = "winner_start"
    seed = obj["args"]["seed"]
    torch.manual_seed(seed)
    starts = np.random.default_rng(seed).integers(2_000_000_000, 2_140_000_000, (EPISODES, LANES))
    modes = MODES[:5] if obj["version"] >= 16 else MODES
    if obj["version"] in (23, 24, 25, 26, 27):
        modes += ("writer_no_experience", "writer_no_weights", "writer_no_reward")
        if horizon == 64:
            modes += ("donor_boundary", "donor_sequence")
    elif obj["version"] in (17, 18, 20, 22):
        modes += ("weights_only", "hidden_only")
        if horizon == 64:
            modes += ("donor_boundary", "donor_sequence")
    if live_only:
        modes = ("live",)
    returns, costs, times, participation = evaluate(obj, key, horizon, starts, modes)
    print("Live weight participation by transition", dict(zip(times.tolist(), participation.mean(1).round(4).tolist())))
    audit = "live" if live_only else "controls"
    output = checkpoint.with_suffix(f".{audit}.native{horizon}.{key}.npz")
    np.savez(output, returns=returns, cost=costs, names=modes, starts=starts,
             horizon=horizon, key=key, seed=seed, step=obj["steps"],
             transitions=times, participation=participation)
    print(f"Saved {output} (episode, mode, lifetime)")
    with SummaryWriter(str(checkpoint.parent)) as log:
        for t, value in zip(times, participation.mean(1), strict=True):
            log.add_scalar(f"native{horizon}/{key}/participation_at_{t}", value, obj["steps"])
        report(log, f"native{horizon}/{key}", obj["steps"], returns, modes)


if __name__ == "__main__":
    tyro.cli(main)
