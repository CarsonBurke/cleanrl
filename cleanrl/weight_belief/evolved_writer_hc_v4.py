"""One parent, 31 Gaussian children. Only the winner's initial genome survives.

Use the v3 writer and the same total number of lifetimes. All candidates
see the same starts in each generation. Selection never uses evaluation data.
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

@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    env_threads: int = 8
    generations: int = 1000
    pairs: int = 16
    eval_pairs: int = 4
    rollouts: int = 4
    horizon: int = 64
    sigma: float = .04


def reproduce(parent, pairs, sigma):
    children = parent + sigma * torch.randn(2 * pairs - 1, GENES, device=parent.device)
    return torch.cat((parent[None], children)).view(2, pairs, GENES)


def select(variants, scores):
    k = variants.shape[1]
    fitness = scores[:, :4*k].sum(0).reshape(2, 2, k).mean(1).flatten()
    winner = int(fitness.argmax())
    return variants.flatten(0, 1)[winner].clone(), fitness, winner


def lifetime(args, env, advance, pop, graph, rng, timer):
    k, m = args.pairs, args.eval_pairs
    n = 4*k + 8*m
    x = np.zeros((n, 18), dtype=np.float32)
    sign = np.concatenate([np.repeat([1., -1.], k)] * 2 + [np.repeat([1., -1.], m)] * 4)
    scores = np.zeros((args.rollouts, n))
    for episode in range(args.rollouts):
        seeds = [int(rng.integers(0, 1_000_000_000))] * k
        held = rng.integers(1_000_000_000, 2_000_000_000, size=m).tolist()
        with timer.span("env", use_cuda=False):
            obs, _ = env.reset(seed=seeds * 4 + held * 8)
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
    k, m = args.pairs, args.eval_pairs
    n = 4*k + 8*m
    center = torch.randn(GENES, device="cuda") * .15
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
        variants = reproduce(center, k, args.sigma)
        pop.reset(torch.cat((variants.repeat(1, 2, 1).flatten(0, 1), center.expand(8*m, -1))))
        scores = lifetime(args, env, advance, pop, graph, rng, timer)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite lifetime return")
        test = scores[:, 4*k:].reshape(args.rollouts, 4, 2, m)
        history.append(test.copy())
        np.testing.assert_allclose(test[:-1, 0], test[:-1, 1], atol=1e-6)
        np.testing.assert_allclose(test[:-1, 0], test[:-1, 2], atol=1e-6)
        step = gen * n * args.rollouts * args.horizon
        if gen % 100 == 0 or gen == args.generations:
            torch.save(dict(center=center, args=asdict(args), generation=gen), folder / f"center_{gen}.pt")
            np.save(folder / "history.npy", history)
        with timer.span("update"):
            center, fitness, winner = select(variants, scores)
        sps = step / (time.perf_counter() - start)
        keep, erase, swap, blind = test[-1].mean((1, 2))
        total = test[:, 0].mean((1, 2)).sum()
        metrics = {"charts/episodic_return": total, "charts/SPS": sps,
                   "transfer/keep_minus_erase": keep - erase, "transfer/keep_minus_swap": keep - swap,
                   "evolution/replaced": float(winner != 0), "evolution/fitness": fitness.mean(), "evolution/generation": gen}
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
    if min(args.generations, args.pairs, args.eval_pairs, args.sigma) <= 0:
        raise ValueError("Invalid evolution settings")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    run = f"HiddenDirectionHC__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log, closing(
        make_mujoco_vector_env(args.env_id, 4*args.pairs + 8*args.eval_pairs,
                               num_threads=args.env_threads, run_name=run)
    ) as env:
        train(args, env, log)


if __name__ == "__main__":
    main()
