"""Extended v26 carry run with paired episode changes at both horizons.

Keep the training population, perturbations, reset sequence and update rule.
Stream scores into fixed storage and batch native assessments across checkpoints.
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
from cleanrl.shared.writer_progress import log_progress
from cleanrl.shared.writer_short_rollouts import ShortRollouts, EPISODES, HORIZON
from cleanrl.weight_belief.evolved_writer_hc_v1 import estimate
from cleanrl.weight_belief.evolved_writer_hc_v10 import episode_weights
from cleanrl.shared.writer_native_eval import evaluate_centers, log_native
from cleanrl.weight_belief.evolved_writer_hc_v20 import PAIRS, MONITORS, CANDIDATES, trial_fitness
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    generations: int = 2000
    sigma: float = .06
    lr: float = .035
    carry: bool = True
    hidden: int = 4
    width: int = 32


def mirrored(center, noise, sigma):
    change = sigma * noise
    offset = center.numel() - noise.shape[1]
    if offset:
        change = torch.nn.functional.pad(change, (offset, 0))
    return torch.cat((center + change, center - change))


@torch.no_grad()
def train(args, log):
    # ShortRollouts reserves auxiliary lanes in pairs. The two additional
    # center lifetimes never enter selection or the 16 monitoring scores.
    n = 2*CANDIDATES + MONITORS + 2
    pop = SquaredPopulation(n, args.hidden, args.width)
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
    pending, eval_steps, native = [], [], []
    with closing(ShortRollouts(pop, CANDIDATES, MONITORS//2 + 1, args.seed)) as runner:
        start = time.perf_counter()
        for gen in range(1, args.generations + 1):
            center = torch.cat((state, params)) if args.carry else params.clone()
            noise = torch.randn(PAIRS, params.numel(), device="cuda")
            bank = mirrored(center, noise, args.sigma)
            scores = runner.run(bank, center)
            trials = trial_fitness(scores)
            fitness = trials.mean(0)
            test = scores[:, 2*CANDIDATES:-2]
            episodes = test.mean(1)
            step = gen * n * EPISODES * HORIZON
            history[gen - 1] = scores
            if gen % 5 == 0 or gen == args.generations:
                torch.save(dict(version=27, center=center, selected=center, steps=step,
                                generation=gen, args=asdict(args)), folder / f"center_{gen}.pt")
                history.flush()
                pending.append(center)
                eval_steps.append(step)
                if gen == 25 or len(pending) == 25 or gen == args.generations:
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        starts, returns = evaluate_centers(asdict(args), torch.stack(pending))
                    for point, rows in zip(eval_steps[-len(pending):], returns.transpose(1, 0, 2), strict=True):
                        log_progress(log, point, rows, native=True)
                    log_native(log, eval_steps[-len(pending):], returns)
                    native.append(returns)
                    np.savez(folder / "native_episodes.npz", starts=starts, steps=eval_steps,
                             returns=np.concatenate(native, axis=1))
                    pending.clear()
            with runner.timer.span("update", use_cuda=False):
                plus, minus = torch.as_tensor(fitness, device="cuda", dtype=noise.dtype).chunk(2)
                params.grad = estimate(noise, plus, minus)
                optimizer.step()
                if args.carry:
                    state.copy_(pop.w[-2].flatten())
            sps = step / (time.perf_counter() - start)
            contrast = trials[:, :PAIRS] - trials[:, PAIRS:]
            metrics = {"short64/final_episode_return": episodes[-1], "short64/episode_length": HORIZON,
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
            log_progress(log, step, test)
            for key, value in metrics.items():
                log.add_scalar(key, value, step)
            if gen % 5 == 0:
                log.flush()
            print(f"gen={gen} steps={step} short64={episodes.round(1)} changes={np.diff(episodes).round(1)} "
                  f"weighted={metrics['lifetime/weighted']:.2f} SPS={sps:.0f}", flush=True)


def main():
    args = tyro.cli(Args)
    if args.env_id != "HalfCheetah-v4" or min(args.generations, args.sigma, args.lr, args.hidden, args.width) <= 0:
        raise ValueError("Expected HalfCheetah-v4 and positive settings")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    run = f"HCNewton64-torch32__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log:
        train(args, log)


if __name__ == "__main__":
    main()
