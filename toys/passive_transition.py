"""Track A. A scalar terminal reward omits an observable transition coordinate.

Each learner stays in one world. At every reset the same two hidden rates
produce fresh independent bits. The terminal observation contains both bits.
A fixed, hidden permutation selects which bit pays for each action. No world
parameters or other learners' data are passed to the predictive controller.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import sqrt

import torch

from toys.decision_depth import evaluate


@dataclass(frozen=True)
class Task:
    episodes: int = 50
    worlds: int = 131072
    seed: int = 1


class PassiveTransition:
    def __init__(self, task: Task):
        self.rng = torch.Generator(device="cuda").manual_seed(task.seed)
        self.rates = torch.rand(task.worlds, 2, device="cuda", generator=self.rng)
        self.swap = torch.randint(2, (task.worlds,), device="cuda", generator=self.rng)
        self.start = torch.zeros_like(self.rates)
        self.done = torch.ones_like(self.swap, dtype=torch.bool)

    def step(self, action):
        bits = (torch.rand(self.rates.shape, device="cuda", generator=self.rng) < self.rates).float()
        reward = bits.gather(1, (action ^ self.swap)[:, None]).squeeze(1)
        return bits, reward, self.done


class PredictiveState:
    """Online successor averages plus a learned action/successor interaction.

    Inductive bias: passive features, opposite action contrasts, and no payoff
    preference when both features agree. The readout orientation is learned.
    No feedback on counterfactual rewards is used.
    """

    def __init__(self, worlds):
        self.total = torch.zeros(worlds, 2, device="cuda")
        self.readout = torch.zeros_like(self.total)
        self.n = 0

    def act(self, obs):
        return ((self.total * self.readout).sum(-1) > 0).long()

    def predict(self):
        # Half-count smoothing is used only to score predictive log loss.
        return (self.total + 0.5) / (self.n + 1)

    def update(self, obs, act, rew, next_obs, done):
        self.total.add_(next_obs)
        self.n += 1
        centered = next_obs - next_obs.mean(-1, keepdim=True)
        self.readout.add_(centered * ((2 * act - 1) * (2 * rew - 1))[:, None])


class LearnedTable:
    """Generic learned readout with no assumptions about the reward mapping.

    Fit the 2x4 action-outcome means and project them onto the empirical
    distribution of terminal symbols. Unseen entries start at half reward.
    """

    def __init__(self, worlds):
        self.rows = torch.arange(worlds, device="cuda")
        self.samples = torch.zeros(worlds, 2, 4, device="cuda")
        self.centered = torch.zeros_like(self.samples)

    def act(self, obs):
        payoffs = self.centered / self.samples.clamp_min(1)
        weights = self.samples.sum(1, keepdim=True)
        return (payoffs * weights).sum(-1).argmax(1)

    def update(self, obs, act, rew, next_obs, done):
        symbol = (2 * next_obs[:, 0] + next_obs[:, 1]).long()
        self.samples[self.rows, act, symbol] += 1
        self.centered[self.rows, act, symbol] += rew - 0.5


def optimal_value(episodes):
    """Both arms reveal one bit per round. After t rounds each count is uniform on 0..t."""
    # E[max(S1,S2)] = t - sum_{j=1}^t (j/(t+1))^2. If the permutation
    # is still unknown, every pair has agreed, so both counts are equal.
    return sum((1 + t - t * (2 * t + 1) / (6 * (t + 1))) / (t + 2) for t in range(episodes))


@lru_cache(None)
def scalar_upper_bound(episodes):
    return evaluate(episodes)[0]


@torch.no_grad()
def run(task, learner_cls=PredictiveState):
    env = PassiveTransition(task)
    learner = learner_cls(task.worlds)
    total = torch.zeros_like(env.rates[:, 0])
    nll = torch.zeros_like(total)
    errors = torch.zeros_like(total)
    counts = torch.zeros_like(env.rates)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(task.episodes):
        action = learner.act(env.start)
        # The referee may access the hidden permutation to check every ordering.
        # Before identification the counts tie, so this cannot change optimality.
        chosen = counts.gather(1, (action ^ env.swap)[:, None]).squeeze(1)
        errors.add_(chosen < counts.amax(1))
        bits, reward, done = env.step(action)
        if hasattr(learner, "predict"):
            p = learner.predict()
            nll.sub_(torch.where(bits.bool(), p, 1 - p).log().mean(-1))
        learner.update(env.start, action, reward, bits, done)
        counts.add_(bits)
        total.add_(reward)

    end.record()
    end.synchronize()
    print(f"{learner_cls.__name__} trajectory_ms={start.elapsed_time(end):.2f}")
    v = optimal_value(task.episodes)
    scalar = scalar_upper_bound(task.episodes)
    print(f"H={task.episodes} full_DP={v:.7f} reward_only_DP={scalar:.7f} unavoidable_gap={v-scalar:.7f}")
    print(f"return={total.mean():.6f} se={total.std()/sqrt(task.worlds):.6f} "
          f"ordering_errors={int(errors.sum())} of {task.episodes * task.worlds}")
    if hasattr(learner, "predict"):
        print(f"next_bit_nll={nll.mean()/task.episodes:.6f}")
    if learner_cls is PredictiveState:
        assert not errors.any()


if __name__ == "__main__":
    torch.manual_seed(1)
    for length in (20, 50, 100):
        for learner in (PredictiveState, LearnedTable):
            run(Task(episodes=length), learner)
