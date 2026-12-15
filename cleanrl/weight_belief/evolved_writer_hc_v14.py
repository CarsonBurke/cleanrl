"""Accelerated standard HalfCheetah lifetimes. Each genome gets two full runs.

torch32 and torch64 keep physics and stochastic writes on the GPU. Native
validation is separate because contact solve details differ. Overlap uses
stock MuJoCo with pipelined GPU actions. All use native seeded initial states.
"""
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Literal

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.standard_writer_rollouts import StandardRollouts, EPISODES, HORIZON
from cleanrl.shared.writer_metrics import gains
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v7 import GENES, reproduce
from cleanrl.weight_belief.evolved_writer_hc_v10 import episode_weights
from cleanrl.weight_belief.evolved_writer_hc_v12 import select
from cleanrl.shared.fast_sphere import FastPopulation
from cleanrl.shared.standard_writer_overlap import OverlapRollouts
from cleanrl.shared.writer_torch_env import TorchRollouts


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    env_threads: int = 16
    backend: Literal["torch32", "torch64", "native", "overlap"] = "torch32"
    generations: int = 125
    candidates: int = 128
    eval_pairs: int = 8
    action_head: Literal["beta", "tanh"] = "tanh"
    midpoint: bool = False


@torch.no_grad()
def train(args, log):

    c, m = args.candidates, args.eval_pairs
    n = 2*(c + m)
    bank = torch.randn(c, GENES, device="cuda") * .15
    incumbent = bank[0].clone()
    pop = FastPopulation(n, action_head=args.action_head, midpoint=args.midpoint)
    log.add_text("hyperparameters", str(asdict(args)))
    folder = Path(log.log_dir)
    history = []
    if args.backend.startswith("torch"):
        dtype = torch.float32 if args.backend == "torch32" else torch.float64
        evaluator = TorchRollouts(pop, c, m, args.seed, dtype)
    else:
        cls = OverlapRollouts if args.backend == "overlap" else StandardRollouts
        evaluator = cls(pop, c, m, args.env_threads, args.seed)
    with closing(evaluator) as runner:
        start = time.perf_counter()
        for gen in range(1, args.generations + 1):
            scores = runner.run(bank, incumbent)
            if not np.isfinite(scores).all():
                raise FloatingPointError("Nonfinite lifetime reward")
            with runner.timer.span("update", use_cuda=False):
                parents, fitness, indices = select(bank, scores)
                bank = reproduce(parents)
            test = scores[:, -2*m:]
            episodes = test.mean(1)
            step = gen * n * EPISODES * HORIZON
            history.append(scores)
            if gen % 5 == 0 or gen == args.generations:
                torch.save(dict(version=14, center=incumbent, selected=parents[0].clone(), parents=parents,
                                steps=step, generation=gen, args=asdict(args)), folder / f"center_{gen}.pt")
                np.save(folder / "scores.npy", history)
            incumbent = parents[0].clone()
            sps = step / (time.perf_counter() - start)
            norms = pop.w.flatten(1).norm(dim=1) / pop.radius.flatten()
            if not ((norms - 1).abs() <= 1e-5).all():
                raise FloatingPointError("Hypersphere norm drift")
            metrics = {"charts/episodic_return": episodes.mean(), "charts/SPS": sps,
                       "lifetime/weighted": episode_weights() @ episodes,
                       "lifetime/total": episodes.sum(), "evolution/generation": gen,
                       "evolution/selection_mean": fitness.mean(), "evolution/selection_best": fitness.max(),
                       "evolution/children_selected": (indices >= c//4).mean(),
                       "writes/end_radius": norms.mean().item()}
            for key, value in zip(("expected_cosine", "alpha", "rms"), pop.stats.mean(0).tolist()):
                metrics["writes/end_" + key] = value
            for i, value in enumerate(episodes):
                metrics[f"episode/{i+1}"] = value
                metrics[f"cost/{i+1}"] = runner.costs[i, -2*m:].mean()
            for group, values in (("adaptation", test), ("population", scores[:, :2*c].reshape(5, 2, c).mean(1))):
                metrics.update({f"{group}/{k}": v for k, v in gains(values).items()})
            w = pop.w[-2*m:].double()
            gram = w.mT @ w
            trace = gram.diagonal(dim1=-2, dim2=-1).sum(1)
            metrics["writes/participation"] = (trace.square() / gram.square().sum((1, 2))).mean().item()
            for phase, stats in runner.timer.summary().items():
                metrics[f"timing/{phase}_s"] = stats["total_s"]
            runner.timer.reset()
            for key, value in metrics.items():
                log.add_scalar(key, value, step)
            log.flush()
            print(f"gen={gen} steps={step} episodes={episodes.round(1)} weighted={metrics['lifetime/weighted']:.1f} "
                  f"gain={episodes[-1]-episodes[0]:.1f} radius={metrics['writes/end_radius']:.3f} "
                  f"write={metrics['writes/end_rms']:.5f} SPS={sps:.0f}", flush=True)


def main():
    args = tyro.cli(Args)
    if (args.env_id != "HalfCheetah-v4" or args.candidates % 4
            or min(args.candidates, args.generations, args.eval_pairs, args.env_threads) < 1):
        raise ValueError("Requires HalfCheetah and positive settings with candidate count divisible by four")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    label = args.env_id if args.backend in ("native", "overlap") else f"HCNewton-{args.backend}"
    run = f"{label}__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log:
        train(args, log)


if __name__ == "__main__":
    main()
