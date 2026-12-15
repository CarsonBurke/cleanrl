"""Select on the fifth short episode alone, with the v29 reset writer.

All five episodes still supply observations, actions, rewards and terminal
writes. Early behavior affects selection only through the acting weights it
leaves behind. Keep the historical weighted score as a diagnostic.
"""
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_progress import log_progress, progress
from cleanrl.shared.writer_short_rollouts import EPISODES, HORIZON
from cleanrl.shared.writer_fast_rollouts import FastRollouts, NativeQueue
from cleanrl.weight_belief.evolved_writer_hc_v1 import estimate
from cleanrl.weight_belief.evolved_writer_hc_v10 import episode_weights
from cleanrl.weight_belief.evolved_writer_hc_v20 import PAIRS, MONITORS, CANDIDATES
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    generations: int = 2000
    sigma: float = .06
    lr: float = .035
    resume: str = ""
    carry: bool = False
    hidden: int = 4
    width: int = 32


def trial_fitness(scores):
    """One raw final return per candidate and independent lifetime."""
    return scores[-1, :2*CANDIDATES].reshape(2, CANDIDATES)


def mirrored(center, noise, sigma):
    change = sigma * noise
    offset = center.numel() - noise.shape[1]
    if offset:
        change = torch.nn.functional.pad(change, (offset, 0))
    return torch.cat((center + change, center - change))


@torch.no_grad()
def train(args, log, population=SquaredPopulation, rollouts=FastRollouts, *, native_population=None, version=31):
    # ShortRollouts reserves auxiliary lanes in pairs. The two additional
    # center lifetimes never enter selection or the 16 monitoring scores.
    n = 2*CANDIDATES + MONITORS + 2
    pop = population(n, args.hidden, args.width)
    initial = torch.randn(pop.genes, device="cuda")
    initial[:pop.writable] *= .15
    initial[pop.writable:pop.split] *= pop.features ** -0.5
    initial[pop.split:] *= args.width ** -0.5
    state = initial[:pop.writable].clone()
    params = initial[pop.writable:].clone() if args.carry else initial
    optimizer = torch.optim.Adam([params], lr=args.lr, maximize=True, fused=True)
    log.add_text("hyperparameters", str(asdict(args)))
    folder = Path(log.log_dir)
    history = np.lib.format.open_memmap(folder / "scores.npy", mode="w+", dtype=np.float64,
                                        shape=(args.generations, EPISODES, n))
    pending = []
    with (
        closing(rollouts(pop, CANDIDATES, MONITORS//2 + 1, args.seed)) as runner,
        NativeQueue(asdict(args), log, native_population) as evaluations,
    ):
        offset = 0
        if args.resume:
            if args.carry:
                raise ValueError("Only reset runs can replay historical scores")
            source = Path(args.resume)
            previous = np.load(source / "scores.npy", mmap_mode="r")
            offset = len(previous)
            if offset >= args.generations or offset % 5:
                raise ValueError("Resume a completed run ending on a checkpoint")
            saved = torch.load(source / f"center_{offset}.pt", weights_only=True)
            if version not in (31, 32) or saved["version"] not in (31, 32):
                raise ValueError("Resume a final-only v31 checkpoint")
            for key in ("hidden", "width", "seed", "sigma", "lr", "carry"):
                if saved["args"][key] != getattr(args, key):
                    raise ValueError(key)
            history[:offset] = previous
            # Reconstruct the exact Adam moments, perturbations and reset stream.
            for j, scores in enumerate(previous):
                if j == offset - 1:
                    torch.testing.assert_close(params, saved["center"], rtol=0, atol=0)
                noise = torch.randn(PAIRS, params.numel(), device="cuda")
                fitness = trial_fitness(scores).mean(0)
                plus, minus = torch.as_tensor(fitness, device="cuda", dtype=noise.dtype).chunk(2)
                params.grad = estimate(noise, plus, minus)
                optimizer.step()
                for _ in range(EPISODES):
                    runner.rng.integers(0, 1_000_000_000, size=2)
                    runner.rng.integers(1_000_000_000, 2_000_000_000, size=2*runner.eval_pairs)
            print(f"Recovered generations 1 through {offset}, exact center verified")
        variable = hasattr(runner, "schedule")
        group = "variable" if variable else "short64"
        if variable:
            lengths = np.lib.format.open_memmap(folder / "lengths.npy", mode="w+", dtype=np.int32,
                                                shape=(args.generations, EPISODES))
        step = offset * n * EPISODES * HORIZON
        start = time.perf_counter()
        for gen in range(offset + 1, args.generations + 1):
            center = torch.cat((state, params)) if args.carry else params.clone()
            noise = torch.randn(PAIRS, params.numel(), device="cuda")
            bank = mirrored(center, noise, args.sigma)
            scores = runner.run(bank, center)
            trials = trial_fitness(scores)
            fitness = trials.mean(0)
            test = scores[:, 2*CANDIDATES:-2]
            episodes = test.mean(1)
            if variable:
                lengths[gen - 1] = runner.lengths
                step += n * int(runner.lengths.sum())
            else:
                step += n * EPISODES * HORIZON
            history[gen - 1] = scores
            if gen % 5 == 0 or gen == args.generations:
                torch.save(dict(version=version, center=center, selected=center, steps=step,
                                generation=gen, args=asdict(args)), folder / f"center_{gen}.pt")
                history.flush()
                pending.append(center)
                evaluations.steps.append(step)
                if gen == offset + 25 or len(pending) == 25 or gen == args.generations:
                    evaluations.submit(torch.stack(pending))
                    pending.clear()
            if gen == args.generations:
                evaluations.finish()
            else:
                evaluations.poll()
            with runner.timer.span("update", use_cuda=False):
                plus, minus = torch.as_tensor(fitness, device="cuda", dtype=noise.dtype).chunk(2)
                params.grad = estimate(noise, plus, minus)
                optimizer.step()
                if args.carry:
                    state.copy_(pop.w[-2].flatten())
            sps = (step - offset * n * EPISODES * HORIZON) / (time.perf_counter() - start)
            contrast = trials[:, :PAIRS] - trials[:, PAIRS:]
            metrics = {"fitness/monitor_final": episodes[-1], f"{group}/final_episode_return": episodes[-1],
                       f"{group}/episode_length": runner.lengths[-1] if variable else HORIZON,
                       "charts/SPS": sps, "lifetime/mean": episodes.mean(), "lifetime/total": episodes.sum(),
                       "lifetime/weighted": episode_weights() @ episodes,
                       "evolution/generation": gen, "evolution/selection_mean": fitness.mean(),
                       "evolution/selection_best": fitness.max(),
                       "evolution/contrast_rms": np.sqrt(np.mean(contrast**2)),
                       "evolution/contrast_correlation": np.corrcoef(contrast)[0, 1] if contrast.std(1).min() else 0.}
            for i, value in enumerate(episodes):
                metrics[f"episode/{i+1}"] = value
                metrics[f"cost/{i+1}"] = runner.costs[i, 2*CANDIDATES:-2].mean()
            for phase, stats in runner.timer.summary().items():
                metrics[f"timing/{phase}_s"] = stats["total_s"]
            runner.timer.reset()
            if variable:
                if hasattr(pop, "write_metrics"):
                    metrics.update(pop.write_metrics(runner.lengths))
                if hasattr(pop, "spread"):
                    variance = pop.spread[2*CANDIDATES:-2].mean().item() / (runner.lengths.sum() + EPISODES)
                    metrics["writes/rms_noise_fraction"] = np.sqrt(variance)
                for i, length in enumerate(runner.lengths):
                    metrics[f"variable/length_{i+1}"] = length
                    metrics[f"variable/return_{i+1}"] = episodes[i]
                rates = test / runner.lengths[:, None]
                for key, value in progress(rates).items():
                    metrics[key.replace("short64/", "per_step/")] = value
            else:
                log_progress(log, step, test)
            for key, value in metrics.items():
                log.add_scalar(key, value, step)
            if gen % 5 == 0:
                log.flush()
            print(f"gen={gen} steps={step} {group}={episodes.round(1)} changes={np.diff(episodes).round(1)} "
                  f"fitness={episodes[-1]:.2f} diagnostic_weighted={metrics['lifetime/weighted']:.2f} SPS={sps:.0f}", flush=True)


def main(population=SquaredPopulation, rollouts=FastRollouts, *, args=None, native_population=None, version=31):
    if args is None:
        args = tyro.cli(Args)
    if args.env_id != "HalfCheetah-v4" or min(args.generations, args.sigma, args.lr, args.hidden, args.width) <= 0:
        raise ValueError("Expected HalfCheetah-v4 and positive settings")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    env_label = "HCNewtonVariable" if version in (34, 35, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 50) else "HCNewton64"
    run = f"{env_label}-torch32__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log:
        train(args, log, population, rollouts, native_population=native_population, version=version)


if __name__ == "__main__":
    main()
