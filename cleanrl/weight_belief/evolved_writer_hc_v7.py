"""One network acts on observations and on every row of its own parameters.

A and B are the two layers of the controller. The same two layers process
each current weight row conditioned on the evidence, writing both A and B.
Only the original genomes of the global top eight breed. No gradient update.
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
from cleanrl.weight_belief.evolved_writer_hc_v2 import signed_reward

D = 25  # observation, previous action, preceding reward, bias
GENES = 2 * D * D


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


class Population:
    def __init__(self, n, device="cuda"):
        self.initial = torch.zeros(n, 2*D, D, device=device)
        self.w = torch.zeros_like(self.initial)
        self.previous = torch.zeros(n, 6, device=device)
        self.enabled = torch.ones(n, 1, 1, device=device)
        self.units = torch.tensor([1.] * 8 + [.1] * 9, device=device)

    def reset(self, genomes):
        self.initial.copy_(genomes.view_as(self.initial))
        self.w.copy_(self.initial)
        self.enabled.fill_(1)
        self.boundary()

    def boundary(self):
        self.previous.zero_()

    def step(self, x):
        inputs = torch.cat((x[:, :17] * self.units, self.previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
        a, b = self.w.chunk(2, dim=1)
        # The first row emits the action. Every other row emits a dense
        # additive change to the corresponding parameter row. Both are
        # evaluated at W_t, before any parameter is changed.
        rows = torch.cat((inputs[:, None], self.w), dim=1)
        hidden = torch.bmm(rows, a.mT)
        conditioned = torch.cat((hidden[:, :1], hidden[:, 1:] + hidden[:, :1]), 1)
        output = torch.bmm(conditioned.tanh(), b.mT)
        action = output[:, 0, :6].tanh().contiguous()
        # Reusing B to write B can create exponential feedback. Scale by
        # its row norms so larger parameters cannot amplify writes without
        # bound. Each hidden vector has norm at most sqrt(D).
        scale = (1 + b.square().sum(-1)).rsqrt()[:, None]
        self.w.add_(self.enabled * (output[:, 1:] * scale), alpha=.01)
        self.previous.copy_(action)
        return {"action": action}


def reproduce(parents):
    noise = torch.randn(len(SCALES), *parents.shape, device=parents.device)
    children = parents + noise * parents.new_tensor(SCALES)[:, None, None]
    return torch.cat((parents, children.flatten(0, 1)))


def select(bank, scores):
    paired = scores[:, :TRAIN].sum(0).reshape(REPEATS, 2, COUNT).mean(1)
    indices = np.argsort(-paired.mean(0), kind="stable")[:8]
    parents = bank[torch.as_tensor(indices, device=bank.device)]
    return parents, paired, indices


def lifetime(args, env, advance, pop, graph, rng, timer):
    m = args.eval_pairs
    n = TRAIN + 8*m
    x = np.zeros((n, 18), dtype=np.float32)
    sign = np.concatenate([np.repeat([1., -1.], COUNT)] * REPEATS + [np.repeat([1., -1.], m)] * 4)
    scores = np.zeros((args.rollouts, n))
    for episode in range(args.rollouts):
        seeds = rng.integers(0, 1_000_000_000, size=REPEATS).repeat(2 * COUNT).tolist()
        held = rng.integers(1_000_000_000, 2_000_000_000, size=m).tolist()
        with timer.span("env", use_cuda=False):
            obs, _ = env.reset(seed=seeds + held * 8)
        x[:, :17] = obs
        x[:, 17] = 0
        pop.boundary()
        if episode == args.rollouts - 1:
            pop.w[-6*m:-4*m].copy_(pop.initial[-6*m:-4*m])
            swap = pop.w[-4*m:-2*m].view(2, m, 2*D, D)
            swap.copy_(swap.flip(0))
        for _ in range(args.horizon):
            with timer.span("rollout", use_cuda=False):
                action = graph.step(x)
                if not np.isfinite(action).all():
                    raise FloatingPointError("Nonfinite control before physics")
            with timer.span("env", use_cuda=False):
                obs, raw, term, trunc, _ = advance(action)
                if term.any() or trunc.any():
                    raise RuntimeError("Unexpected reset inside a lifetime segment")
                rewards = signed_reward(raw, action, sign)
                scores[episode] += rewards
                x[:, :17] = obs
                x[:, 17] = rewards
                x[-2*m:, 17] = 0
        if episode + 1 < args.rollouts:
            # Incorporate the final reward before discarding physical state.
            graph.step(x)
    return scores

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
        test = scores[:, TRAIN:].reshape(args.rollouts, 4, 2, m)
        np.testing.assert_allclose(test[:-1, 0], test[:-1, 1], atol=1e-6)
        np.testing.assert_allclose(test[:-1, 0], test[:-1, 2], atol=1e-6)
        step = gen * n * args.rollouts * args.horizon
        with timer.span("update", use_cuda=False):
            parents, paired, indices = select(bank, scores)
            bank = reproduce(parents)
        history.append((test, paired, indices))
        if gen % 100 == 0 or gen == args.generations:
            torch.save(dict(center=incumbent, selected=parents[0].clone(), parents=parents, args=asdict(args),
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
