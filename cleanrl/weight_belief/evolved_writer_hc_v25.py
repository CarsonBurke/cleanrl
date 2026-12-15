"""V23 evolution with native 1000-step episode-five returns on the main chart.

Batch five monitoring checkpoints at a time to amortize native evaluation.
Short episodes drive selection and keep their own explicitly named series.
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
from cleanrl.shared.writer_native_eval import evaluate_centers, log_native
from cleanrl.shared.writer_metrics import gains
from cleanrl.shared.writer_short_rollouts import ShortRollouts, EPISODES, HORIZON
from cleanrl.weight_belief.evolved_writer_hc_v7 import reproduce
from cleanrl.weight_belief.evolved_writer_hc_v10 import episode_weights
from cleanrl.weight_belief.evolved_writer_hc_v22 import inherit
from cleanrl.weight_belief.evolved_writer_hc_v23 import Args as V23Args, SquaredPopulation


@dataclass
class Args(V23Args):
    exp_name: str = Path(__file__).stem


@torch.no_grad()
def train(args, log):

    c, m = args.candidates, args.eval_pairs
    n = 2*(c + m)
    pop = SquaredPopulation(n, args.hidden, args.width)
    bank = torch.randn(c, pop.genes, device="cuda")
    bank[:, :pop.writable] *= .15
    bank[:, pop.writable:pop.split] *= pop.features ** -0.5
    bank[:, pop.split:] *= args.width ** -0.5
    incumbent = bank[0].clone()
    log.add_text("hyperparameters", str(asdict(args)))
    folder = Path(log.log_dir)
    history = []
    pending, eval_steps, native = [], [], []
    prior_best = None
    inheritance_rng = np.random.default_rng([args.seed, 18])
    dtype = torch.float32 if args.backend == "torch32" else torch.float64
    with closing(ShortRollouts(pop, c, m, args.seed, dtype)) as runner:
        start = time.perf_counter()
        for gen in range(1, args.generations + 1):
            scores = runner.run(bank, incumbent)
            if not np.isfinite(scores).all():
                raise FloatingPointError("Nonfinite lifetime reward")
            with runner.timer.span("update", use_cuda=False):
                parents, fitness, indices, trials_used, winner_start = inherit(
                    bank, scores, pop.w, inheritance_rng
                )
                bank = reproduce(parents)
            test = scores[:, -2*m:]
            episodes = test.mean(1)
            step = gen * n * EPISODES * HORIZON
            history.append(scores)
            if gen % 5 == 0 or gen == args.generations:
                torch.save(dict(version=25, winner_start=winner_start, inherited_trials=trials_used, horizon=HORIZON, center=incumbent, selected=parents[0].clone(), parents=parents,
                                steps=step, generation=gen, args=asdict(args)), folder / f"center_{gen}.pt")
                np.save(folder / "scores.npy", history)
                pending.append(incumbent)
                eval_steps.append(step)
                if len(pending) == 5 or gen == args.generations:
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        starts, returns = evaluate_centers(asdict(args), torch.stack(pending))
                    log_native(log, eval_steps[-len(pending):], returns)
                    native.append(returns)
                    np.savez(folder / "native_episodes.npz", starts=starts, steps=eval_steps,
                             returns=np.concatenate(native, axis=1))
                    pending.clear()
            incumbent = parents[0].clone()
            sps = step / (time.perf_counter() - start)
            norms = pop.w.flatten(1).norm(dim=1) / pop.radius.flatten()
            if not ((norms - 1).abs() <= 1e-5).all():
                raise FloatingPointError("Hypersphere norm drift")
            metrics = {"short64/final_episode_return": episodes[-1], "short64/episode_length": HORIZON,
                       "charts/SPS": sps, "lifetime/mean": episodes.mean(),
                       "lifetime/weighted": episode_weights() @ episodes,
                       "lifetime/total": episodes.sum(), "evolution/generation": gen,
                       "evolution/selection_mean": fitness.mean(), "evolution/selection_best": fitness.max(),
                       "evolution/children_selected": (indices >= c//4).mean(),
                       "writes/end_radius": norms.mean().item()}
            metrics["writes/end_rms"] = pop.rms.mean().item()
            for i, value in enumerate(episodes):
                metrics[f"episode/{i+1}"] = value
                metrics[f"cost/{i+1}"] = runner.costs[i, -2*m:].mean()
            for group, values in (("adaptation", test), ("population", scores[:, :2*c].reshape(5, 2, c).mean(1))):
                metrics.update({f"{group}/{k}": v for k, v in gains(values).items()})
            trials = np.einsum("i,ijk->jk", episode_weights(), scores[:, :2*c].reshape(5, 2, c))
            ranks = np.argsort(-trials, axis=1)[:, :c//4]
            metrics["evolution/repeat_overlap"] = len(np.intersect1d(*ranks)) / (c//4)
            metrics["evolution/repeat_correlation"] = np.corrcoef(trials)[0, 1] if trials.std(1).min() else 0.
            if prior_best is not None:
                metrics["evolution/pre_minus_inherited"] = prior_best - metrics["lifetime/weighted"]
            prior_best = fitness.max()
            w = pop.w[-2*m:].double()
            gram = w.mT @ w
            trace = gram.diagonal(dim1=-2, dim2=-1).sum(1)
            metrics["writes/participation"] = (trace.square() / gram.square().sum((1, 2))).mean().item()
            for phase, stats in runner.timer.summary().items():
                metrics[f"timing/{phase}_s"] = stats["total_s"]
            runner.timer.reset()
            for key, value in metrics.items():
                log.add_scalar(key, value, step)
            if gen % 5 == 0:
                log.flush()
            print(f"gen={gen} steps={step} short64_final={episodes[-1]:.2f} episodes={episodes.round(1)} weighted={metrics['lifetime/weighted']:.1f} "
                  f"gain={episodes[-1]-episodes[0]:.1f} radius={metrics['writes/end_radius']:.3f} "
                  f"write={metrics['writes/end_rms']:.5f} SPS={sps:.0f}", flush=True)


def main():
    args = tyro.cli(Args)
    if (args.env_id != "HalfCheetah-v4" or args.candidates % 4
            or min(args.candidates, args.generations, args.eval_pairs, args.hidden, args.width) < 1):
        raise ValueError("Requires HalfCheetah and positive settings with candidate count divisible by four")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    label = f"HCNewton64-{args.backend}"
    run = f"{label}__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log:
        train(args, log)


if __name__ == "__main__":
    main()
