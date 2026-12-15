"""Self-writing network confined to its inherited global hypersphere.

Six outputs act, a seventh gives signed write size, and the same pair of
layers proposes a change for every parameter row. Project the entire proposed
network in one operation. Relative row and layer sizes remain free.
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
from cleanrl.weight_belief.evolved_writer_hc_v5 import COUNT, MODES, REPEATS, SCALES, TRAIN
from cleanrl.weight_belief.evolved_writer_hc_v7 import (
    D, GENES, Population as BasePopulation, lifetime, reproduce, select,
)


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


def project(w, proposed, radius, enabled):
    norm = torch.linalg.vector_norm(proposed, dim=(1, 2), keepdim=True)
    nonzero = norm > 0
    projected = proposed * (radius / torch.where(nonzero, norm, 1.))
    return torch.where(enabled.bool() & nonzero, projected, w)


class Population(BasePopulation):
    def __init__(self, n, device="cuda"):
        super().__init__(n, device)
        self.radius = torch.zeros(n, 1, 1, device=device)

    def reset(self, genomes):
        super().reset(genomes)
        self.radius.copy_(torch.linalg.vector_norm(self.initial, dim=(1, 2), keepdim=True))

    def step(self, x):
        inputs = torch.cat((x[:, :17] * self.units, self.previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
        a, b = self.w.chunk(2, dim=1)
        rows = torch.cat((inputs[:, None], self.w), dim=1)
        hidden = torch.bmm(rows, a.mT)
        conditioned = torch.cat((hidden[:, :1], hidden[:, 1:] + hidden[:, :1]), 1)
        output = torch.bmm(conditioned.tanh(), b.mT)
        action = output[:, 0, :6].tanh().contiguous()
        proposed = self.w + output[:, :1, 6:7] * output[:, 1:]
        self.w.copy_(project(self.w, proposed, self.radius, self.enabled))
        self.previous.copy_(action)
        return {"action": action}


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
        actual = torch.linalg.vector_norm(pop.w, dim=(1, 2), keepdim=True)
        torch.testing.assert_close(actual, pop.radius, rtol=1e-5, atol=1e-6)
        test = scores[:, TRAIN:].reshape(args.rollouts, 4, 2, m)
        np.testing.assert_allclose(test[:-1, 0], test[:-1, 1], atol=1e-6)
        np.testing.assert_allclose(test[:-1, 0], test[:-1, 2], atol=1e-6)
        step = gen * n * args.rollouts * args.horizon
        with timer.span("update", use_cuda=False):
            parents, paired, indices = select(bank, scores)
            bank = reproduce(parents)
        history.append((test, paired, indices))
        if gen % 100 == 0 or gen == args.generations:
            torch.save(dict(version=8, center=incumbent, selected=parents[0].clone(), parents=parents, args=asdict(args),
                            steps=step, generation=gen), folder / f"center_{gen}.pt")
            tests, fitness, survivors = zip(*history)
            np.savez(folder / "history.npz", test=tests, fitness=fitness, survivors=survivors)
        incumbent = parents[0].clone()
        sps = step / (time.perf_counter() - start)
        keep, erase, swap, blind = test[-1].mean((1, 2))
        total = test[:, 0].mean((1, 2)).sum()
        metrics = {"charts/episodic_return": total, "charts/SPS": sps,
                   "transfer/keep_minus_erase": keep - erase, "transfer/keep_minus_swap": keep - swap,
                   "evolution/fitness": paired.mean(), "evolution/generation": gen}
        if gen > 1:
            blocks = paired.reshape(REPEATS, 4, 8)
            for i, sigma in enumerate(SCALES, start=1):
                gain = blocks[:, i] - blocks[:, 0]
                metrics[f"mutation/{sigma}_gain"] = gain.mean()
                metrics[f"mutation/{sigma}_wins_both"] = (gain > 0).all(0).mean()
                metrics[f"mutation/{sigma}_selected"] = (indices // 8 == i).mean()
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
