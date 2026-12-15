"""Evolve an acting matrix and a rule that writes into it every step.

Mirrored perturbations share initial states. Only whole-episode raw returns
select inherited parameters. Synchronous resets preserve paired lifetimes.
Three held-out groups test the current center, frozen weights and hidden reward.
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

# Controller matrix, evidence-to-write factors, per-output retention logits.
GENES = 6 * 18 + (18 + 6 + 6 + 1) * (6 + 18 + 6)
HORIZON = 1000


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    total_timesteps: int = 8_000_000
    env_threads: int = 8
    pairs: int = 20
    eval_lanes: int = 8
    sigma: float = .06
    lr: float = .035
    plastic: bool = True


class Population:
    def __init__(self, n, device="cuda"):
        self.genomes = torch.zeros(n, GENES, device=device)
        self.initial = self.genomes[:, :108].view(n, 6, 18)
        self.rule = self.genomes[:, 108:].view(n, 31, 30)
        self.delta = torch.zeros_like(self.initial)
        self.previous = torch.zeros(n, 6, device=device)
        self.enabled = torch.ones(n, 1, 1, device=device)
        # Fixed physical units across both members of every pair. Online
        # centering would erase sustained velocity and add adaptive state.
        self.units = torch.tensor([1.] * 8 + [.1] * 9, device=device)

    def reset(self, genomes):
        self.genomes.copy_(genomes)
        self.delta.zero_()
        self.previous.zero_()
        self.enabled.fill_(1)

    def step(self, x):
        features = torch.cat((x[:, :17] * self.units, torch.ones_like(x[:, :1])), 1)
        read = (self.delta * features[:, None]).sum(-1)
        evidence = torch.cat((features, read.tanh(), self.previous, x[:, 17:] * .2), 1)
        left, right, gate = torch.bmm(evidence[:, None], self.rule).split((6, 18, 6), -1)
        candidate = left.transpose(1, 2).tanh() * right.tanh()
        rate = (gate.transpose(1, 2) - 2).sigmoid()
        self.delta.lerp_(candidate, self.enabled * rate)
        action = ((self.initial + self.delta) * features[:, None]).sum(-1).tanh()
        self.previous.copy_(action)
        return {"action": action}


def estimate(noise, plus, minus):
    # Positive rescaling leaves the raw mirrored direction unchanged.
    contrast = plus - minus
    return (noise.T @ contrast) / (len(noise) * contrast.square().mean().sqrt().clamp_min(1e-8))


@torch.no_grad()
def train(args, env, log):
    k, m = args.pairs, args.eval_lanes
    n = 2 * k + 3 * m
    size = n * HORIZON
    generations = args.total_timesteps // size
    if not generations or args.env_id != "HalfCheetah-v4":
        raise ValueError("Requires at least one complete HalfCheetah generation")
    center = torch.randn(GENES, device="cuda") * .15
    optimizer = torch.optim.Adam([center], lr=args.lr, fused=True, maximize=True)
    pop = Population(n)
    graph = RolloutStepGraph(pop.step, 1, n, (18,), "cuda")
    advance = make_rollout_step(env)
    x = np.zeros((n, 18), dtype=np.float32)
    rng = np.random.default_rng(args.seed)
    timer = PhaseTimer()
    start = time.perf_counter()
    folder = Path(log.log_dir)
    log.add_text("hyperparameters", str(asdict(args)))
    for generation in range(1, generations + 1):
        noise = torch.randn(k, GENES, device="cuda")
        change = args.sigma * noise
        pop.reset(torch.cat((center + change, center - change, center.expand(3 * m, -1))))
        if args.plastic:
            pop.enabled[2*k+m:2*k+2*m].zero_()
        else:
            pop.enabled.zero_()
        seeds = rng.integers(0, 1_000_000_000, size=k).tolist()
        held = rng.integers(1_000_000_000, 2_000_000_000, size=m).tolist()
        obs, _ = env.reset(seed=seeds * 2 + held * 3)
        x[:, :17] = obs
        x[:, 17] = 0
        returns = np.zeros(n, dtype=np.float64)
        for t in range(HORIZON):
            with timer.span("rollout", use_cuda=False):
                action = graph.step(x)
            with timer.span("env", use_cuda=False):
                obs, reward, term, trunc, _ = advance(action)
                returns += reward
                x[:, :17] = obs
                x[:, 17] = reward
                x[-m:, 17] = 0
        if not trunc.all() or term.any() or not np.isfinite(returns).all():
            raise RuntimeError("Expected synchronized finite HalfCheetah lifetimes")
        scores = returns[2*k:].reshape(3, m)
        full, frozen, hidden = scores.mean(1)
        step = generation * size
        if generation % 25 == 0 or generation == generations:
            torch.save(dict(center=center, args=asdict(args), generation=generation, held=held,
                            scores=scores), folder / f"center_{generation}.pt")
        with timer.span("update"):
            plus, minus = torch.as_tensor(returns[:2*k], dtype=torch.float32, device="cuda").chunk(2)
            center.grad = estimate(noise, plus, minus)
            if not args.plastic:
                center.grad[108:].zero_()
            optimizer.step()
        sps = step / (time.perf_counter() - start)
        metrics = {"charts/episodic_return": full, "charts/SPS": sps,
                   "eval/frozen": frozen, "eval/hidden": hidden,
                   "eval/write_gain": full - frozen, "eval/reward_gain": full - hidden,
                   "evolution/mean": returns[:2*k].mean(), "evolution/generation": generation,
                   "evolution/delta_rms": pop.delta[2*k:2*k+m].square().mean().sqrt().item()}
        for phase, stats in timer.summary().items():
            metrics[f"timing/{phase}_s"] = stats["total_s"]
        timer.reset()
        for key, value in metrics.items():
            log.add_scalar(key, value, step)
        print(f"generation={generation} step={step} center={full:.1f} frozen={frozen:.1f} "
              f"hidden={hidden:.1f} SPS={sps:.0f}", flush=True)
        log.flush()


def main():
    args = tyro.cli(Args)
    if min(args.pairs, args.eval_lanes, args.sigma, args.lr) <= 0:
        raise ValueError("Require positive population, evaluation size, sigma and learning rate")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    run = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    n = 2 * args.pairs + 3 * args.eval_lanes
    with SummaryWriter(f"runs/{run}") as log, closing(
        make_mujoco_vector_env(args.env_id, n, num_threads=args.env_threads, run_name=run)
    ) as env:
        train(args, env, log)


if __name__ == "__main__":
    main()
