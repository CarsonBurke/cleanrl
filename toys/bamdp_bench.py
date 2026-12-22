"""Exact-ground-truth BAMDP bench for policy-gradient learning rules.

Two-armed Bernoulli bandit, independent Beta(1, 1) priors, horizon T. The Bayes-optimal policy and
its value are computed exactly by dynamic programming over the counts (s1, f1, s2, f2). Each learner
is run on N bandits drawn from the prior, in parallel on the GPU, and scored by its *Bayesian
regret gap*: V_bayes(T) - E[sum of rewards]. A Bayes-optimal learner scores 0, so the gap is the
distance to the BAMDP solution, not to some baseline.

Plugins: `--plugins toys.bamdp_learners_neon` appends that module's LEARNERS (run from the repo root
with `-m toys.bamdp_bench`). Add a learner by subclassing Learner (act -> arm indices, update(arms, rewards)). Learners with a
step size are tuned over a grid and the best is reported, so every learner is compared at its best.
"""

import argparse
import importlib
import math

import torch

DEV = torch.device("cuda")


def bayes_optimal_value(T):
    """Exact Bayes-optimal expected total reward for horizon T, plus the greedy-in-belief Q table."""
    n = T + 1
    idx = torch.arange(n, device=DEV, dtype=torch.float64)
    s1, f1, s2, f2 = torch.meshgrid(idx, idx, idx, idx, indexing="ij")
    total = (s1 + f1 + s2 + f2).long()
    p1, p2 = (s1 + 1) / (s1 + f1 + 2), (s2 + 1) / (s2 + f2 + 2)
    V = torch.zeros((n,) * 4, device=DEV, dtype=torch.float64)
    Q = torch.zeros((2,) + (n,) * 4, device=DEV, dtype=torch.float64)
    pad = torch.nn.functional.pad
    for t in range(T - 1, -1, -1):
        layer = total == t
        # Successor values: shift V by one along the incremented count (index clipped; layer masks validity).
        v_s1 = pad(V[1:], (0, 0, 0, 0, 0, 0, 0, 1))
        v_f1 = pad(V[:, 1:], (0, 0, 0, 0, 0, 1))
        v_s2 = pad(V[:, :, 1:], (0, 0, 0, 1))
        v_f2 = pad(V[:, :, :, 1:], (0, 1))
        q1 = p1 * (1 + v_s1) + (1 - p1) * v_f1
        q2 = p2 * (1 + v_s2) + (1 - p2) * v_f2
        Q[0] = torch.where(layer, q1, Q[0])
        Q[1] = torch.where(layer, q2, Q[1])
        V = torch.where(layer, torch.maximum(q1, q2), V)
    return V[0, 0, 0, 0].item(), Q


def argmax_ties(q):
    """Two-arm argmax with uniformly random tie-breaking (mirror priors otherwise bias toward arm 0)."""
    gap = q[..., 1] - q[..., 0]
    coin = torch.rand(gap.shape, device=gap.device) < 0.5
    return torch.where(gap.abs() < 1e-12, coin, gap > 0).long()


class Learner:
    name = "base"
    has_lr = False

    def __init__(self, N, T, lr=None):
        self.N, self.T, self.lr = N, T, lr
        self.counts = torch.zeros(N, 2, 2, device=DEV)  # [arm, (success, failure)] for posterior-aware learners

    def act(self, t):
        raise NotImplementedError

    def update(self, arms, rewards, t):
        pass

    def observe(self, arms, rewards):
        rows = torch.arange(self.N, device=DEV)
        self.counts[rows, arms, 0] += rewards
        self.counts[rows, arms, 1] += 1 - rewards


class BayesOptimal(Learner):
    name = "bayes_optimal(DP)"

    def __init__(self, N, T, lr=None, Q=None):
        super().__init__(N, T)
        self.Q = Q

    def act(self, t):
        c = self.counts.long()
        q = self.Q[:, c[:, 0, 0], c[:, 0, 1], c[:, 1, 0], c[:, 1, 1]]
        return argmax_ties(q.movedim(0, -1))


class Thompson(Learner):
    name = "thompson(Beta)"

    def act(self, t):
        theta = torch.distributions.Beta(self.counts[..., 0] + 1, self.counts[..., 1] + 1).sample()
        return theta.argmax(-1)


class SoftmaxPG(Learner):
    """REINFORCE on arm logits with a running-mean baseline (the 'critic')."""

    name = "pg"
    has_lr = True

    def __init__(self, N, T, lr=None):
        super().__init__(N, T, lr)
        self.z = torch.zeros(N, 2, device=DEV)
        self.baseline = torch.full((N,), 0.5, device=DEV)
        self.seen = torch.zeros(N, device=DEV)

    def act(self, t):
        self.probs = torch.softmax(self.z, -1)
        return torch.multinomial(self.probs, 1).squeeze(-1)

    def weight(self, advantage, logp):
        return torch.ones_like(advantage)

    def update(self, arms, rewards, t):
        rows = torch.arange(self.N, device=DEV)
        logp = torch.log(self.probs[rows, arms])
        advantage = rewards - self.baseline
        grad = -self.probs
        grad[rows, arms] += 1  # d log pi(a) / dz
        self.z += self.lr * (self.weight(advantage, logp) * advantage)[:, None] * grad
        self.seen += 1
        self.baseline += (rewards - self.baseline) / (self.seen + 1)


class DelightPG(SoftmaxPG):
    """Osband's Delightful PG gate: w = sigmoid(U * (-log pi) / eta), eta = 1."""

    name = "delight_pg"

    def weight(self, advantage, logp):
        return torch.sigmoid(advantage * (-logp))


def posterior_means(counts):
    return (counts[..., 0] + 1) / (counts.sum(-1) + 2)


def knowledge_gradient(counts):
    """One-step KG per arm: E[max posterior mean after one pull of the arm] - max posterior mean now."""
    a, b = counts[..., 0] + 1, counts[..., 1] + 1
    mu = a / (a + b)
    up, down = (a + 1) / (a + b + 1), a / (a + b + 1)
    other = mu.flip(-1)  # two arms: the competitor of each arm is the other arm
    best = mu.max(-1, keepdim=True).values
    return mu * torch.maximum(up, other) + (1 - mu) * torch.maximum(down, other) - best


def bayes_adaptive_q(counts, t, T):
    """Frozen-belief value plus one-step information premium: mu_a + (h-1) * E_o[max mu'] (Astra's decomposition, W dropped)."""
    h = T - t
    mu = posterior_means(counts)
    return mu + (h - 1) * (mu.max(-1, keepdim=True).values + knowledge_gradient(counts))


class Greedy(Learner):
    name = "greedy(post. mean)"

    def act(self, t):
        mu = posterior_means(self.counts)
        return argmax_ties(mu)


class OnlineKG(Learner):
    name = "online_kg(index)"

    def act(self, t):
        q = bayes_adaptive_q(self.counts, t, self.T)
        return argmax_ties(q)


class CriticPG(SoftmaxPG):
    """All-actions PG with a posterior critic: z += lr * pi * (Q - pi.Q). No sampled-return noise (anti-gambling)."""

    name = "pg_posterior_critic"

    def critic(self, t):
        return posterior_means(self.counts)

    def update(self, arms, rewards, t):
        self.pending_t = t

    def observe(self, arms, rewards):
        super().observe(arms, rewards)
        q = self.critic(self.pending_t + 1) if self.pending_t + 1 < self.T else posterior_means(self.counts)
        q = q / max(self.T - self.pending_t - 1, 1) if self.normalize else q  # per-step units, baseline-invariant
        pi = torch.softmax(self.z, -1)
        self.z += self.lr * pi * (q - (pi * q).sum(-1, keepdim=True))

    normalize = False


class CriticKGPG(CriticPG):
    """Same PG, critic = Bayes-adaptive Q (frozen-belief value + information premium)."""

    name = "pg_bayes_adaptive_critic"
    normalize = True

    def critic(self, t):
        return bayes_adaptive_q(self.counts, t, self.T)


class CriticKGNPG(CriticKGPG):
    """Natural-gradient actor (policy mirror descent): z += lr * (Q - pi.Q). Integrates critic outputs over time."""

    name = "npg_bayes_adaptive_critic"

    def observe(self, arms, rewards):
        Learner.observe(self, arms, rewards)
        q = self.critic(self.pending_t + 1) if self.pending_t + 1 < self.T else posterior_means(self.counts)
        q = q / max(self.T - self.pending_t - 1, 1)
        pi = torch.softmax(self.z, -1)
        self.z += self.lr * (q - (pi * q).sum(-1, keepdim=True))


class ProjectionActor(CriticKGPG):
    """Memoryless actor: pi = softmax(Q_BA / tau). The policy is a function of the current belief, not an integral."""

    name = "projection_bayes_adaptive"

    def act(self, t):
        q = bayes_adaptive_q(self.counts, t, self.T)
        q = q / max(self.T - t, 1)
        self.probs = torch.softmax(q * self.lr, -1)  # lr plays the role of 1/tau
        return torch.multinomial(self.probs, 1).squeeze(-1)

    def observe(self, arms, rewards):
        Learner.observe(self, arms, rewards)


LEARNERS = [BayesOptimal, Thompson, Greedy, OnlineKG, SoftmaxPG, DelightPG, CriticPG, CriticKGPG, CriticKGNPG, ProjectionActor]


def run(learner, T, gen):
    probs = torch.rand(learner.N, 2, device=DEV, generator=gen)  # bandit drawn from the Beta(1,1) prior
    total = torch.zeros(learner.N, device=DEV)
    rows = torch.arange(learner.N, device=DEV)
    for t in range(T):
        arms = learner.act(t)
        rewards = (torch.rand(learner.N, device=DEV, generator=gen) < probs[rows, arms]).float()
        learner.update(arms, rewards, t)
        learner.observe(arms, rewards)
        total += rewards
    return total.mean().item(), (total.std() / math.sqrt(learner.N)).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizons", default="20,50")
    parser.add_argument("--n", type=int, default=200_000)
    parser.add_argument("--plugins", default="", help="comma-separated toys modules exposing LEARNERS to append")
    parser.add_argument("--only", default="", help="comma-separated learner names to run")
    parser.add_argument("--lrs", default="0.1,0.2,0.5,1,2,4,8,16,32,64")
    args = parser.parse_args()
    lrs = [float(x) for x in args.lrs.split(",")]
    learners = list(LEARNERS)
    for module in filter(None, args.plugins.split(",")):
        learners += importlib.import_module(module).LEARNERS
    if args.only:
        keep = set(args.only.split(","))
        learners = [cls for cls in learners if cls.name in keep or cls is BayesOptimal]
    for T in [int(x) for x in args.horizons.split(",")]:
        v_star, Q = bayes_optimal_value(T)
        print(f"\nT={T}  Bayes-optimal value {v_star:.4f}  (gap = V* - E[return]; lower is better)")
        for cls in learners:
            results = []
            for lr in lrs if cls.has_lr else [None]:
                gen = torch.Generator(device=DEV).manual_seed(1)
                learner = cls(args.n, T, lr, Q=Q) if cls is BayesOptimal else cls(args.n, T, lr)
                mean, se = run(learner, T, gen)
                results.append((v_star - mean, se, lr))
            gap, se, lr = min(results)
            tag = f" best lr={lr}" if lr is not None else ""
            print(f"  {cls.name:<20} gap {gap:+.4f} ± {se:.4f}{tag}")


if __name__ == "__main__":
    main()
