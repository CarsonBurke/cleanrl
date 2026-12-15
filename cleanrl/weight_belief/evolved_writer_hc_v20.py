"""Short lifetime mirrored evolution strategies for the v17 writer.

Each perturbation pair shares both five-episode starting sequences. Adam
receives a paired lifetime return estimate only between generations. In
carry mode one additional unperturbed rollout supplies the next acting state
and Adam optimizes the writer alone. Monitoring never feeds reproduction.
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
from cleanrl.shared.writer_short_rollouts import ShortRollouts, EPISODES, HORIZON
from cleanrl.weight_belief.evolved_writer_hc_v1 import estimate
from cleanrl.weight_belief.evolved_writer_hc_v10 import episode_weights
from cleanrl.weight_belief.evolved_writer_hc_v17 import FEATURES, GENES, WRITABLE, WriterPopulation


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    generations: int = 125
    sigma: float = .006
    lr: float = .002
    carry: bool = False


PAIRS, MONITORS = 64, 16
CANDIDATES = 2 * PAIRS


def mirrored(center, noise, sigma, carry):
    change = sigma * noise
    if carry:
        change = torch.nn.functional.pad(change, (WRITABLE, 0))
    return torch.cat((center + change, center - change))


def trial_fitness(scores):
    return np.einsum("i,ijk->jk", episode_weights(),
                     scores[:, :2*CANDIDATES].reshape(EPISODES, 2, CANDIDATES))


@torch.no_grad()
def train(args, log):
    # ShortRollouts reserves auxiliary lanes in pairs. The two additional
    # center lifetimes never enter selection or the 16 monitoring scores.
    n = 2*CANDIDATES + MONITORS + 2
    pop = WriterPopulation(n)
    initial = torch.randn(GENES, device="cuda")
    initial[:WRITABLE] *= .15
    initial[WRITABLE:] *= FEATURES ** -0.5
    state = initial[:WRITABLE].clone()
    params = initial[WRITABLE:].clone() if args.carry else initial
    optimizer = torch.optim.Adam([params], lr=args.lr, maximize=True, fused=True)
    log.add_text("hyperparameters", str(asdict(args)))
    folder = Path(log.log_dir)
    history = []
    with closing(ShortRollouts(pop, CANDIDATES, MONITORS//2 + 1, args.seed)) as runner:
        start = time.perf_counter()
        for gen in range(1, args.generations + 1):
            center = torch.cat((state, params)) if args.carry else params.clone()
            noise = torch.randn(PAIRS, params.numel(), device="cuda")
            bank = mirrored(center, noise, args.sigma, args.carry)
            scores = runner.run(bank, center)
            trials = trial_fitness(scores)
            fitness = trials.mean(0)
            test = scores[:, 2*CANDIDATES:-2]
            episodes = test.mean(1)
            step = gen * n * EPISODES * HORIZON
            history.append(scores)
            if gen % 5 == 0 or gen == args.generations:
                torch.save(dict(version=20, center=center, selected=center, steps=step,
                                generation=gen, args=asdict(args)), folder / f"center_{gen}.pt")
                np.save(folder / "scores.npy", history)
            with runner.timer.span("update", use_cuda=False):
                plus, minus = torch.as_tensor(fitness, device="cuda", dtype=noise.dtype).chunk(2)
                params.grad = estimate(noise, plus, minus)
                optimizer.step()
                if args.carry:
                    state.copy_(pop.w[-2].flatten())
            sps = step / (time.perf_counter() - start)
            contrast = trials[:, :PAIRS] - trials[:, PAIRS:]
            metrics = {"charts/episodic_return": episodes.mean(), "charts/SPS": sps,
                       "lifetime/weighted": episode_weights() @ episodes,
                       "adaptation/last_minus_first": episodes[-1] - episodes[0],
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
            for key, value in metrics.items():
                log.add_scalar(key, value, step)
            if gen % 5 == 0:
                log.flush()
            print(f"gen={gen} steps={step} episodes={episodes.round(1)} "
                  f"weighted={metrics['lifetime/weighted']:.2f} SPS={sps:.0f}", flush=True)


def main():
    args = tyro.cli(Args)
    if args.env_id != "HalfCheetah-v4" or min(args.generations, args.sigma, args.lr) <= 0:
        raise ValueError("Expected HalfCheetah-v4 and positive settings")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    run = f"HCNewton64-torch32__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log:
        train(args, log)


if __name__ == "__main__":
    main()
