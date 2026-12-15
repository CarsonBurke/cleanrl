"""Static v1 policy under v18 selection, at 64 or 1000 steps per episode.

Vary only the horizon between the two arms. Use common initial genomes,
reset sequences and Gaussian perturbations. The last 16 lanes evaluate
the previous winner and are excluded from selection.
"""
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_short_rollouts import ShortRollouts
from cleanrl.shared.writer_torch_env import EPISODES, TorchRollouts
from cleanrl.weight_belief.evolved_writer_hc_v7 import reproduce
from cleanrl.weight_belief.evolved_writer_hc_v10 import episode_weights
from cleanrl.weight_belief.evolved_writer_hc_v12 import select


@graph_compile
def act(w, units, x):
    features = torch.cat((x[:, :17] * units, torch.ones_like(x[:, :1])), 1)
    return ((w * features[:, None]).sum(-1)).tanh()


class StaticPopulation:
    def __init__(self, n):
        self.w = torch.zeros(n, 6, 18, device="cuda")
        self.units = self.w.new_tensor([1.] * 8 + [.1] * 9)

    def reset(self, genomes):
        self.w.copy_(genomes.view_as(self.w))

    def boundary(self):
        pass

    def step(self, x):
        return {"action": act(self.w, self.units, x)}


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    horizon: int = 64
    generations: int = 125


@torch.no_grad()
def train(args, log):
    c, m = 128, 8
    n = 2 * (c + m)
    bank = torch.randn(c, 108, device="cuda") * .15
    incumbent = bank[0].clone()
    log.add_text("hyperparameters", str(asdict(args)))
    folder = Path(log.log_dir)
    history = []
    rollout = ShortRollouts if args.horizon == 64 else TorchRollouts
    size = n * EPISODES * args.horizon
    with closing(rollout(StaticPopulation(n), c, m, args.seed)) as runner:
        start = time.perf_counter()
        for gen in range(1, args.generations + 1):
            scores = runner.run(bank, incumbent)
            with runner.timer.span("update", use_cuda=False):
                parents, fitness, indices = select(bank, scores)
                bank = reproduce(parents)
            episodes = scores[:, 2*c:].mean(1)
            step = gen * size
            history.append(scores)
            if gen % 5 == 0 or gen in (1, round(8_000_000 / size), args.generations):
                torch.save(dict(version=19, horizon=args.horizon, center=incumbent,
                                selected=parents[0].clone(), parents=parents, steps=step,
                                generation=gen, args=asdict(args)), folder / f"center_{gen}.pt")
                np.save(folder / "scores.npy", history)
            incumbent = parents[0].clone()
            sps = step / (time.perf_counter() - start)
            metrics = {"charts/episodic_return": episodes.mean(), "charts/SPS": sps,
                       "lifetime/weighted": episode_weights() @ episodes,
                       "evolution/generation": gen, "evolution/selection_mean": fitness.mean(),
                       "evolution/selection_best": fitness.max(),
                       "evolution/children_selected": (indices >= c//4).mean()}
            for i, value in enumerate(episodes):
                metrics[f"episode/{i+1}"] = value
                metrics[f"cost/{i+1}"] = runner.costs[i, 2*c:].mean()
            for phase, stats in runner.timer.summary().items():
                metrics[f"timing/{phase}_s"] = stats["total_s"]
            runner.timer.reset()
            for key, value in metrics.items():
                log.add_scalar(key, value, step)
            if gen % 5 == 0:
                log.flush()
            print(f"gen={gen} steps={step} weighted={metrics['lifetime/weighted']:.2f} "
                  f"best={fitness.max():.2f} SPS={sps:.0f}", flush=True)


def main():
    args = tyro.cli(Args)
    if args.env_id != "HalfCheetah-v4" or args.horizon not in (64, 1000) or args.generations < 1:
        raise ValueError("Expected HalfCheetah-v4, 64 or 1000 steps and positive generations")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    run = f"HCNewton{args.horizon}-torch32__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log:
        train(args, log)


if __name__ == "__main__":
    main()
