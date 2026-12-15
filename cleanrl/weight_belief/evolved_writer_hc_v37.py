"""Controlled clock ablation on V36 variable-count lifetimes.

The writer alone receives normalized episode and control countdowns. In the
masked arm, the same two channels are always zero. Genome layout, scaling,
random streams, native protocol and final-only fitness remain identical.
"""
from functools import partial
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
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.weight_belief.evolved_writer_hc_v16 import retract
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation
from cleanrl.weight_belief.evolved_writer_hc_v36 import Args as BaseArgs, CountRollouts, MAX_COUNT, episode_metrics


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem
    visible: bool = True


@graph_compile
def forward(w, encoder, readout, x, units, previous, radius, enabled, countdown, age, last):
    inputs = torch.cat((x[:, :17] * units, previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
    hidden = (inputs[:, None] @ w[:, :25]).tanh()
    action = (hidden @ w[:, 25:].mT).squeeze(1).tanh()
    # The extra terminal feedback write after the last decision also sees zero.
    time_left = (last - age).clamp_min(0) / last * countdown[:, 1:]
    clocks = torch.cat((countdown[:, :1], time_left), 1)
    features = torch.cat((inputs, w.flatten(1), clocks), 1)
    activated = (features[:, None] @ encoder).relu().square()
    delta = (activated @ readout).view_as(w)
    new = retract(w, delta * enabled, radius)
    return action, new, clocks


class ClockPopulation(SquaredPopulation):
    def __init__(self, n, hidden, width, *, visible):
        super().__init__(n, hidden, width)
        self.features += 2
        self.split = self.writable + self.features * width
        self.genes = self.split + width * self.writable
        self.encoder = self.w.new_zeros(n, self.features, width)
        self.countdown = self.w.new_zeros(n, 2)
        self.countdown[:, 1].fill_(float(visible))
        self.clocks = self.w.new_zeros(n, 2)
        self.visible = visible
        self.age = self.w.new_zeros(1)
        self.last = self.w.new_ones(1)
        self.lengths = (1000,) * 5  # Native evaluators always use this schedule.
        self.episode = -1

    def reset(self, genomes):
        self.episode = -1
        super().reset(genomes)  # Parent invokes boundary before physical resets.

    def boundary(self):
        super().boundary()
        if self.episode >= 0:
            left = 1. - self.episode / (len(self.lengths) - 1)
            self.countdown[:, 0].fill_(left if self.visible else 0.)
            self.last.fill_(float(self.lengths[self.episode] - 1))
        self.age.zero_()
        self.episode += 1

    @torch.no_grad()
    def step(self, x):
        action, new, clocks = forward(self.w, self.encoder, self.readout, x, self.units,
                                      self.previous, self.radius, self.enabled, self.countdown,
                                      self.age, self.last)
        self.age.add_(1.)
        self.w.copy_(new)
        self.previous.copy_(action)
        self.clocks.copy_(clocks)
        return {"action": action}


class ClockRollouts(CountRollouts):
    def _initial_states(self):
        # V34 draws all lengths before this call and before physical boundaries.
        self.model.lengths = self.lengths
        return super()._initial_states()


@torch.no_grad()
def train(args, log, *, factory=None, native_factory=None, version=37, weights_fn=None):
    # ShortRollouts reserves auxiliary lanes in pairs. The two additional
    # center lifetimes never enter selection or the 16 monitoring scores.
    n = 2*CANDIDATES + MONITORS + 2
    if factory is None:
        factory = partial(ClockPopulation, visible=args.visible)
    pop = factory(n, args.hidden, args.width)
    initial = torch.randn(pop.genes, device="cuda")
    initial[:pop.writable] *= .15
    initial[pop.writable:pop.split] *= pop.features ** -0.5
    initial[pop.split:] *= args.width ** -0.5
    if hasattr(pop, "clock_start"):
        initial[pop.clock_start:].zero_()
    state = initial[:pop.writable].clone()
    params = initial[pop.writable:].clone() if args.carry else initial
    optimizer = torch.optim.Adam([params], lr=args.lr, maximize=True, fused=True)
    log.add_text("hyperparameters", str(asdict(args)))
    folder = Path(log.log_dir)
    history = np.lib.format.open_memmap(folder / "scores.npy", mode="w+", dtype=np.float64,
                                        shape=(args.generations, MAX_COUNT, n))
    pending = []
    with (
        closing(ClockRollouts(pop, CANDIDATES, MONITORS//2 + 1, args.seed)) as runner,
        NativeQueue(asdict(args), log, native_factory or factory) as evaluations,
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
            if weights_fn is None:
                trials = trial_fitness(scores)
            else:
                weights = weights_fn(len(scores))
                trials = trial_fitness((weights @ scores)[None])
            fitness = trials.mean(0)
            test = scores[:, 2*CANDIDATES:-2]
            episodes = test.mean(1)
            count = len(episodes)
            lengths[gen - 1, :count] = runner.lengths
            step += n * int(runner.lengths.sum())
            history[gen - 1, :count] = scores
            if gen % 5 == 0 or gen == args.generations:
                torch.save(dict(version=version, center=center, selected=center, steps=step,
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
            objective = episodes[-1] if weights_fn is None else weights @ episodes
            if weights_fn is not None:
                metrics["lifetime/weighted"] = objective
                for i, weight in enumerate(weights, 1):
                    metrics[f"fitness/weight_{i}"] = weight
            for i, value in enumerate(episodes):
                metrics[f"episode/{i+1}"] = value
                metrics[f"cost/{i+1}"] = runner.costs[i, 2*CANDIDATES:-2].mean()
            for phase, stats in runner.timer.summary().items():
                metrics[f"timing/{phase}_s"] = stats["total_s"]
            runner.timer.reset()
            metrics.update(episode_metrics(test, runner.lengths))
            if hasattr(pop, "write_metrics"):
                metrics.update(pop.write_metrics(runner.lengths))
            for key, value in metrics.items():
                log.add_scalar(key, value, step)
            if gen % 5 == 0:
                log.flush()
            print(f"gen={gen} steps={step} count={count} lengths={runner.lengths} returns={episodes.round(1)} "
                  f"fitness={objective:.2f} SPS={sps:.0f}", flush=True)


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
