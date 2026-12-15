"""Evolve the v7 fully writable controller over five full HalfCheetah episodes.

A hidden reward direction stays fixed through five independent physical starts.
Only initial genomes survive. Select by raw episode scores with increasing
reverse-log weights. The evaluation incumbent never supplies selection data.
"""
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.timing import PhaseTimer
from cleanrl.weight_belief.evolved_writer_hc_v2 import signed_reward
from cleanrl.weight_belief.evolved_writer_hc_v7 import GENES, Population, reproduce

CANDIDATES = 32
EPISODES = 5
HORIZON = 1000


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    env_threads: int = 8
    generations: int = 125
    eval_pairs: int = 8


def episode_weights():
    raw = -np.log1p(-np.arange(1, EPISODES + 1) / (EPISODES + 1))
    return raw / raw.sum()


def select(bank, scores):
    returns = scores[:, :2*CANDIDATES].reshape(EPISODES, 2, CANDIDATES)
    fitness = episode_weights() @ returns.mean(1)
    indices = np.argsort(-fitness, kind="stable")[:8]
    return bank[torch.as_tensor(indices, device=bank.device)], fitness, indices


def lifetime(env, advance, pop, graph, rng, m, timer):
    n = 2 * (CANDIDATES + m)
    x = np.zeros((n, 18), dtype=np.float32)
    signs = np.concatenate((np.repeat([1., -1.], CANDIDATES), np.repeat([1., -1.], m)))
    scores = np.zeros((EPISODES, n))
    for i in range(EPISODES):
        shared = int(rng.integers(0, 1_000_000_000))
        held = rng.integers(1_000_000_000, 2_000_000_000, size=m).tolist()
        obs, _ = env.reset(seed=[shared] * (2*CANDIDATES) + held * 2)
        pop.boundary()
        x[:, :17] = obs
        x[:, 17] = 0
        for t in range(HORIZON):
            with timer.span("rollout", use_cuda=False):
                action = graph.step(x)
                if not np.isfinite(action).all():
                    raise FloatingPointError("Nonfinite control")
            with timer.span("env", use_cuda=False):
                obs, raw, term, trunc, info = advance(action)
                last = t == HORIZON - 1
                if term.any() or (not trunc.all() if last else trunc.any()):
                    raise RuntimeError("Unexpected physical reset")
                rewards = signed_reward(raw, action, signs)
                scores[i] += rewards
                x[:, :17] = np.stack(info["final_observation"]) if last else obs
                x[:, 17] = rewards
        # Consume the true final transition. The next call starts a new body
        # with the same weights, no preceding action, and zero reward input.
        graph.step(x)
    return scores


@torch.no_grad()
def train(args, env, log):
    m = args.eval_pairs
    n = 2 * (CANDIDATES + m)
    bank = torch.randn(CANDIDATES, GENES, device="cuda") * .15
    incumbent = bank[0].clone()
    pop = Population(n)
    graph = RolloutStepGraph(pop.step, 1, n, (18,), "cuda")
    advance = make_rollout_step(env)
    rng = np.random.default_rng(args.seed)
    timer = PhaseTimer()
    start = time.perf_counter()
    folder = Path(log.log_dir)
    log.add_text("hyperparameters", str(asdict(args)))
    history = []
    for gen in range(1, args.generations + 1):
        pop.reset(torch.cat((bank.repeat(2, 1), incumbent.expand(2*m, -1))))
        scores = lifetime(env, advance, pop, graph, rng, m, timer)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite lifetime reward")
        with timer.span("update", use_cuda=False):
            parents, fitness, indices = select(bank, scores)
            bank = reproduce(parents)
        test = scores[:, -2*m:].reshape(EPISODES, 2, m).mean(2)
        episodes = test.mean(1)
        step = gen * n * EPISODES * HORIZON
        history.append(scores)
        if gen % 10 == 0 or gen == args.generations:
            torch.save(dict(version=10, center=incumbent, selected=parents[0].clone(), parents=parents,
                            steps=step, generation=gen, args=asdict(args)), folder / f"center_{gen}.pt")
            np.save(folder / "scores.npy", history)
        incumbent = parents[0].clone()
        sps = step / (time.perf_counter() - start)
        metrics = {"charts/episodic_return": episodes.mean(), "charts/SPS": sps,
                   "lifetime/weighted": episode_weights() @ episodes,
                   "lifetime/total": episodes.sum(), "evolution/generation": gen,
                   "evolution/selection_mean": fitness.mean(), "evolution/selection_best": fitness.max(),
                   "evolution/children_selected": (indices >= 8).mean()}
        for i, value in enumerate(episodes):
            metrics[f"episode/{i+1}"] = value
            metrics[f"forward/{i+1}"], metrics[f"backward/{i+1}"] = test[i]
        for phase, stats in timer.summary().items():
            metrics[f"timing/{phase}_s"] = stats["total_s"]
        timer.reset()
        for key, value in metrics.items():
            log.add_scalar(key, value, step)
        log.flush()
        print(f"gen={gen} steps={step} episodes={episodes.round(1)} weighted={metrics['lifetime/weighted']:.1f} "
              f"last_directions={test[-1].round(1)} SPS={sps:.0f}", flush=True)


def main():
    args = tyro.cli(Args)
    if args.env_id != "HalfCheetah-v4" or min(args.generations, args.eval_pairs) < 1:
        raise ValueError("Requires HalfCheetah-v4 and positive generations and evaluation count")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    run = f"HiddenDirectionFullHC__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log, closing(
        make_mujoco_vector_env(args.env_id, 2*(CANDIDATES + args.eval_pairs),
                               num_threads=args.env_threads, run_name=run)
    ) as env:
        train(args, env, log)


if __name__ == "__main__":
    main()
