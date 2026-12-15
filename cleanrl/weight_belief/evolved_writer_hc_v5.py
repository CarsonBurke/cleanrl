"""Direct selection on hidden-direction lifetimes with independent breeding groups.

Four populations each retain two of eight initial genomes. Each survivor
has three offspring differing only by Gaussian mutation scale. Every genome
faces both signs on two shared reset sequences. Evaluation never breeds.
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
from cleanrl.weight_belief.evolved_writer_hc_v2 import intervene, signed_reward
from cleanrl.weight_belief.evolved_writer_hc_v3 import GENES, MODES, Population

SCALES = (.002, .008, .024)
GROUPS = 4
PARENTS = 2
COUNT = GROUPS * PARENTS * (1 + len(SCALES))
REPEATS = 2
TRAIN = COUNT * REPEATS * 2


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    env_threads: int = 8
    generations: int = 1000
    eval_pairs: int = 4
    rollouts: int = 4
    horizon: int = 64


def reproduce(parents):
    noise = torch.randn(len(SCALES), *parents.shape, device=parents.device)
    children = parents + noise * parents.new_tensor(SCALES)[:, None, None, None]
    return torch.cat((parents[None], children)).flatten(0, 2)


def select(bank, scores):
    paired = scores[:, :TRAIN].sum(0).reshape(REPEATS, 2, COUNT).mean(1)
    fitness = paired.mean(0)
    groups = np.arange(COUNT).reshape(-1, GROUPS, PARENTS).transpose(1, 0, 2).reshape(GROUPS, -1)
    ranks = np.argsort(-fitness[groups], axis=1, kind="stable")[:, :PARENTS]
    indices = np.take_along_axis(groups, ranks, 1)
    selected = bank[torch.as_tensor(indices, device=bank.device)]
    best = bank[int(fitness.argmax())].clone()
    return selected, best, paired, indices


def lifetime(args, env, advance, pop, graph, rng, timer):
    m = args.eval_pairs
    n = TRAIN + 8*m
    x = np.zeros((n, 18), dtype=np.float32)
    sign = np.concatenate([np.repeat([1., -1.], COUNT)] * REPEATS + [np.repeat([1., -1.], m)] * 4)
    scores = np.zeros((args.rollouts, n))
    for episode in range(args.rollouts):
        seeds = rng.integers(0, 1_000_000_000, size=REPEATS).repeat(2 * COUNT).tolist()
        held = rng.integers(1_000_000_000, 2_000_000_000, size=m).tolist()
        with timer.span("env", use_cuda=False):
            obs, _ = env.reset(seed=seeds + held * 8)
        x[:, :17] = obs
        x[:, 17] = 0
        pop.boundary()
        if episode == args.rollouts - 1:
            intervene(pop, m)
        for _ in range(args.horizon):
            with timer.span("rollout", use_cuda=False):
                action = graph.step(x)
            with timer.span("env", use_cuda=False):
                obs, raw, term, trunc, _ = advance(action)
                if term.any() or trunc.any():
                    raise RuntimeError("Unexpected reset inside a lifetime segment")
                rewards = signed_reward(raw, action, sign)
                scores[episode] += rewards
                x[:, :17] = obs
                x[:, 17] = rewards
                x[-2*m:, 17] = 0
        if episode + 1 < args.rollouts:
            # Incorporate the final reward before discarding physical state.
            graph.step(x)
    return scores


@torch.no_grad()
def train(args, env, log):
    m = args.eval_pairs
    n = TRAIN + 8*m
    bank = torch.randn(COUNT, GENES, device="cuda") * .15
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
        pop.reset(torch.cat((bank.repeat(2*REPEATS, 1), incumbent.expand(8*m, -1))))
        scores = lifetime(args, env, advance, pop, graph, rng, timer)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite lifetime return")
        test = scores[:, TRAIN:].reshape(args.rollouts, 4, 2, m)
        np.testing.assert_allclose(test[:-1, 0], test[:-1, 1], atol=1e-6)
        np.testing.assert_allclose(test[:-1, 0], test[:-1, 2], atol=1e-6)
        step = gen * n * args.rollouts * args.horizon
        with timer.span("update", use_cuda=False):
            parents, best, paired, indices = select(bank, scores)
            bank = reproduce(parents)
        history.append((test, paired, indices))
        if gen % 100 == 0 or gen == args.generations:
            torch.save(dict(center=incumbent, selected=best, parents=parents, args=asdict(args),
                            steps=step, generation=gen), folder / f"center_{gen}.pt")
            tests, fitness, survivors = zip(*history)
            np.savez(folder / "history.npz", test=tests, fitness=fitness, survivors=survivors)
        incumbent = best
        sps = step / (time.perf_counter() - start)
        keep, erase, swap, blind = test[-1].mean((1, 2))
        total = test[:, 0].mean((1, 2)).sum()
        metrics = {"charts/episodic_return": total, "charts/SPS": sps,
                   "transfer/keep_minus_erase": keep - erase, "transfer/keep_minus_swap": keep - swap,
                   "evolution/fitness": paired.mean(), "evolution/generation": gen}
        if gen > 1:
            blocks = paired.reshape(REPEATS, 4, GROUPS * PARENTS)
            for i, sigma in enumerate(SCALES, start=1):
                gain = blocks[:, i] - blocks[:, 0]
                metrics[f"mutation/{sigma}_gain"] = gain.mean()
                metrics[f"mutation/{sigma}_wins_both"] = (gain > 0).all(0).mean()
                metrics[f"mutation/{sigma}_selected"] = (indices // (GROUPS*PARENTS) == i).mean()
        for i, reward in enumerate(test[:, 0].mean((1, 2))):
            metrics[f"rollout/{i+1}"] = reward
        for mode, reward in zip(MODES, test[-1].mean((1, 2))):
            metrics[f"last/{mode}"] = reward
        for phase, stats in timer.summary().items():
            metrics[f"timing/{phase}_s"] = stats["total_s"]
        timer.reset()
        for key, value in metrics.items():
            log.add_scalar(key, value, step)
        if gen % 10 == 0:
            print(f"gen={gen} steps={step} return={total:.2f} first={test[0,0].mean():.2f} "
                  f"keep={keep:.2f} erase={erase:.2f} swap={swap:.2f} blind={blind:.2f} SPS={sps:.0f}")
            log.flush()


def main():
    args = tyro.cli(Args)
    if args.env_id != "HalfCheetah-v4" or args.rollouts < 2 or not 0 < args.horizon < 1000:
        raise ValueError("Require multiple sub-horizon HalfCheetah rollouts")
    if min(args.generations, args.eval_pairs) <= 0:
        raise ValueError("Invalid evolution settings")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    run = f"HiddenDirectionHC__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log, closing(
        make_mujoco_vector_env(args.env_id, TRAIN + 8*args.eval_pairs,
                               num_threads=args.env_threads, run_name=run)
    ) as env:
        train(args, env, log)


if __name__ == "__main__":
    main()
