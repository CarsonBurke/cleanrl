"""Evolve a additive policy writer over four physical resets with a persistent hidden goal.

Every genome faces both reward directions from matched initial conditions.
Only lifetime reward selects mutations. Opposite-goal weight transplants test
whether past feedback improves control after reset. This is a custom task.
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
from cleanrl.weight_belief.evolved_writer_hc_v1 import estimate
from cleanrl.weight_belief.evolved_writer_hc_v2 import Population as BasePopulation, lifetime

HIDDEN = 8
GENES = 108 + (133 + 108) * HIDDEN + 108 * 4
MODES = ("keep", "erase", "swap", "blind")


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
    lr: float = .012


class Population(BasePopulation):
    """Add a dense context term and a separate local update at each synapse.

    No inheritance pull or clipping. The local path can have rank 108 even
    when the shared context is zero. Reward can modulate each input feature.
    """
    def __init__(self, n, device="cuda"):
        self.genomes = torch.zeros(n, GENES, device=device)
        self.w = torch.zeros(n, 6, 18, device=device)
        self.previous = torch.zeros(n, 6, device=device)
        self.enabled = torch.ones(n, 1, 1, device=device)
        self.units = torch.tensor([1.] * 8 + [.1] * 9, device=device)
        initial, read, write, local = self.genomes.split([108, 133*HIDDEN, 108*HIDDEN, 432], 1)
        self.initial = initial.view(n, 6, 18)
        self.read = read.view(n, 133, HIDDEN)
        self.write = write.view(n, HIDDEN, 108)
        self.local = local.view(n, 4, 6, 18)

    def step(self, x):
        features = torch.cat((x[:, :17] * self.units, torch.ones_like(x[:, :1])), 1)
        evidence = torch.cat((features, self.previous, self.w.flatten(1), x[:, 17:]), 1)
        hidden = torch.bmm(evidence[:, None], self.read).tanh()
        context = torch.bmm(hidden, self.write).view_as(self.w)
        weight, sensor, motor, feedback = self.local.unbind(1)
        local = (weight * self.w + motor * self.previous.unsqueeze(-1)
                 + (sensor + feedback * x[:, None, 17:]) * features[:, None])
        self.w.add_(self.enabled * (context + local), alpha=.02)
        action = (self.w * features[:, None]).sum(-1).tanh()
        self.previous.copy_(action)
        return {"action": action}


@torch.no_grad()
def train(args, env, log):
    k, m = args.pairs, args.eval_pairs
    n = 4*k + 8*m
    center = torch.randn(GENES, device="cuda") * .15
    optimizer = torch.optim.Adam([center], lr=args.lr, fused=True, maximize=True)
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
        noise = torch.randn(k, GENES, device="cuda")
        variants = torch.stack((center + args.sigma*noise, center - args.sigma*noise))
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
            fitness = scores[:, :4*k].sum(0).reshape(2, 2, k).mean(1)
            plus, minus = torch.as_tensor(fitness, dtype=torch.float32, device="cuda")
            center.grad = estimate(noise, plus, minus)
            optimizer.step()
        sps = step / (time.perf_counter() - start)
        keep, erase, swap, blind = test[-1].mean((1, 2))
        total = test[:, 0].mean((1, 2)).sum()
        metrics = {"charts/episodic_return": total, "charts/SPS": sps,
                   "transfer/keep_minus_erase": keep - erase, "transfer/keep_minus_swap": keep - swap,
                   "evolution/fitness": fitness.mean(), "evolution/generation": gen}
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
    if min(args.generations, args.pairs, args.eval_pairs, args.lr, args.sigma) <= 0:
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
