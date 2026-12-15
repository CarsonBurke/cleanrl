"""V34 with a hidden number of training episodes, sampled once per generation.

Vary both the count (3–7) and lengths (40–256) without exposing any clock.
Keep mean lifetime length, final-only selection, and five native evaluations
per lifetime unchanged. Save trailing zero lengths and NaN scores for padding.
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
from cleanrl.shared.writer_fast_rollouts import NativeQueue
from cleanrl.weight_belief.evolved_writer_hc_v1 import estimate
from cleanrl.weight_belief.evolved_writer_hc_v20 import PAIRS, MONITORS, CANDIDATES
from cleanrl.weight_belief.evolved_writer_hc_v31 import mirrored, trial_fitness
from cleanrl.weight_belief.evolved_writer_hc_v32 import FusedPopulation
from cleanrl.weight_belief.evolved_writer_hc_v34 import VariableRollouts

MIN_COUNT, MAX_COUNT = 3, 7


class CountRollouts(VariableRollouts):
    def __init__(self, model, candidates, eval_pairs, seed):
        super().__init__(model, candidates, eval_pairs, seed)
        self.counts = np.random.default_rng(np.random.SeedSequence([seed, 36]))
        self.storage = torch.empty((MAX_COUNT, *self.starts.shape[1:]), dtype=self.starts.dtype,
                                   pin_memory=True)

    def run(self, bank, incumbent):
        # V34 samples one length and one bank of starts per row in self.starts.
        count = self.counts.integers(MIN_COUNT, MAX_COUNT + 1)
        self.starts = self.storage[:count]
        return super().run(bank, incumbent)


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    generations: int = 2000
    sigma: float = .06
    lr: float = .035
    carry: bool = False
    hidden: int = 4
    width: int = 32


def episode_metrics(test, lengths):
    """Adjacent differences within each lifetime normalized for physical length."""
    rates = test / lengths[:, None]
    gain = rates[-1] - rates[0]
    metrics = {"variable/episode_count": len(lengths), "per_step/last_minus_first": gain.mean(),
               "per_step/final": rates[-1].mean(), "adaptation/improved_fraction": (gain > 0).mean()}
    for i, length in enumerate(lengths, 1):
        metrics[f"variable/length_{i}"] = length
        metrics[f"variable/return_{i}"] = test[i-1].mean()
        metrics[f"per_step/episode_{i}"] = rates[i-1].mean()
        if i > 1:
            delta = rates[i-1] - rates[i-2]
            metrics[f"per_step/ep_{i}_minus_previous"] = delta.mean()
            metrics[f"per_step/ep_{i}_minus_previous_se"] = delta.std(ddof=1) / np.sqrt(len(delta))
            metrics[f"adaptation/episode_{i}_minus_previous"] = delta.mean()
    return metrics


@torch.no_grad()
def train(args, log):
    # ShortRollouts reserves auxiliary lanes in pairs. The two additional
    # center lifetimes never enter selection or the 16 monitoring scores.
    n = 2*CANDIDATES + MONITORS + 2
    pop = FusedPopulation(n, args.hidden, args.width)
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
                                        shape=(args.generations, MAX_COUNT, n))
    pending = []
    with (
        closing(CountRollouts(pop, CANDIDATES, MONITORS//2 + 1, args.seed)) as runner,
        NativeQueue(asdict(args), log) as evaluations,
    ):
        lengths = np.lib.format.open_memmap(folder / "lengths.npy", mode="w+", dtype=np.int32,
                                            shape=(args.generations, MAX_COUNT))
        history.fill(np.nan)
        lengths.fill(0)
        step = 0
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
            count = len(episodes)
            lengths[gen - 1, :count] = runner.lengths
            step += n * int(runner.lengths.sum())
            history[gen - 1, :count] = scores
            if gen % 5 == 0 or gen == args.generations:
                torch.save(dict(version=36, center=center, selected=center, steps=step,
                                generation=gen, args=asdict(args)), folder / f"center_{gen}.pt")
                history.flush()
                lengths.flush()
                pending.append(center)
                evaluations.steps.append(step)
                if gen == 25 or len(pending) == 25 or gen == args.generations:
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
            sps = step / (time.perf_counter() - start)
            contrast = trials[:, :PAIRS] - trials[:, PAIRS:]
            metrics = {"fitness/monitor_final": episodes[-1], "variable/final_episode_return": episodes[-1],
                       "variable/episode_length": runner.lengths[-1],
                       "charts/SPS": sps, "lifetime/mean": episodes.mean(), "lifetime/total": episodes.sum(),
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
            metrics.update(episode_metrics(test, runner.lengths))
            for key, value in metrics.items():
                log.add_scalar(key, value, step)
            if gen % 5 == 0:
                log.flush()
            print(f"gen={gen} steps={step} count={count} lengths={runner.lengths} returns={episodes.round(1)} "
                  f"fitness={episodes[-1]:.2f} SPS={sps:.0f}", flush=True)


def main():
    args = tyro.cli(Args)
    if args.env_id != "HalfCheetah-v4" or min(args.generations, args.sigma, args.lr, args.hidden, args.width) <= 0:
        raise ValueError("Expected HalfCheetah-v4 and positive settings")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    run = f"HCNewtonVariable-torch32__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log:
        train(args, log)


if __name__ == "__main__":
    main()
