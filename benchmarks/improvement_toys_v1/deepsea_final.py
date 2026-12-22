"""Toy 3: practice episodes for a final evaluation in an MDP with delayed, noisy reward (DeepSea).

L x L grid, L steps per episode, start top-left. Each step moves one row down and left or right; which action index means
"right" is randomized per cell. Right costs 0.01/L; going right on the last row from the right-most column pays 1. Every
reward is observed with N(0, noise^2). Optimal return is 1 - 0.01. Score = true return of the policy committed to after N
practice episodes (regret against optimal).

Agents:
  q_learning     standard TD control, epsilon-greedy practice, commit = greedy Q. Env-time credit by sampled TD.
  psrl           calibrated beliefs (Gaussian per (s,a) reward, known transitions), posterior-sample practice (cumulative
                 objective), commit = plan on the posterior mean. Env-time credit by expected backups inside the model.
  top_two_psrl   same beliefs, best-policy-identification practice.
  improvement    same beliefs; each practice episode is the candidate (commit policy or a posterior-sample policy) with the
                 largest expected one-step improvement of Phi = posterior-mean value of the commit policy, estimated by
                 imagining the episode under the posterior predictive and replanning.
"""
import argparse
import json
from pathlib import Path

import torch

P = argparse.ArgumentParser()
P.add_argument("--sizes", type=int, nargs="+", default=[8, 16])
P.add_argument("--episodes", type=int, default=1000)
P.add_argument("--checkpoints", type=int, nargs="+", default=[50, 100, 200, 500, 1000])
P.add_argument("--noise", type=float, default=1.0)
P.add_argument("--trials", type=int, default=512)
P.add_argument("--candidates", type=int, default=8)
P.add_argument("--imagined", type=int, default=16)
P.add_argument("--agents", nargs="+", default=["q_learning", "psrl", "top_two_psrl", "improvement"])
P.add_argument("--out", default="benchmarks/improvement_toys_v1/results/deepsea_final.json")
ARGS, _ = P.parse_known_args()
DEV = "cuda"


class DeepSea:
    def __init__(self, T, L, gen):
        self.T, self.L = T, L
        self.right_action = torch.randint(0, 2, (T, L, L), device=DEV, generator=gen)
        mean = torch.zeros(T, L, L, 2, device=DEV)
        is_right = torch.stack([self.right_action == 0, self.right_action == 1], -1)
        mean = torch.where(is_right, torch.full_like(mean, -0.01 / L), mean)
        last = mean[:, L - 1, L - 1]
        mean[:, L - 1, L - 1] = torch.where(is_right[:, L - 1, L - 1], last + 1.0, last)
        self.mean = mean  # true mean reward of (row, col, action)

    def next_col(self, col, row, action):
        rows = torch.arange(col.shape[0], device=DEV)
        go_right = self.right_action[rows % self.T, row, col] == action
        return torch.where(go_right, (col + 1).clamp(max=self.L - 1), (col - 1).clamp(min=0))

    def plan(self, R):
        """Finite-horizon value iteration with known transitions. R: (B, L, L, 2), B a multiple of T. Returns greedy policy and V0."""
        B, L = R.shape[0], self.L
        ra = self.right_action.repeat(B // self.T, 1, 1)
        cols = torch.arange(L, device=DEV)
        right = (cols + 1).clamp(max=L - 1)
        left = (cols - 1).clamp(min=0)
        V = torch.zeros(B, L, device=DEV)
        policy = torch.zeros(B, L, L, dtype=torch.long, device=DEV)
        for row in reversed(range(L)):
            v_right, v_left = V[:, right], V[:, left]
            q0 = R[:, row, :, 0] + torch.where(ra[:, row] == 0, v_right, v_left)
            q1 = R[:, row, :, 1] + torch.where(ra[:, row] == 1, v_right, v_left)
            policy[:, row] = (q1 > q0).long()
            V = torch.maximum(q0, q1)
        return policy, V[:, 0]

    def true_return(self, policy):
        col = torch.zeros(self.T, dtype=torch.long, device=DEV)
        rows = torch.arange(self.T, device=DEV)
        total = torch.zeros(self.T, device=DEV)
        for row in range(self.L):
            a = policy[rows, row, col]
            total += self.mean[rows, row, col, a]
            col = self.next_col(col, row, a)
        return total


class Beliefs:
    """Gaussian N(0,1) prior per (row, col, action) mean reward, known observation noise."""

    def __init__(self, T, L, noise):
        self.prec_obs = 1.0 / noise ** 2
        self.n = torch.zeros(T, L, L, 2, device=DEV)
        self.s = torch.zeros(T, L, L, 2, device=DEV)

    @property
    def prec(self):
        return 1.0 + self.n * self.prec_obs

    @property
    def mean(self):
        return self.s * self.prec_obs / self.prec

    def sample(self, k, gen):
        m, sd = self.mean, self.prec.rsqrt()
        return (m[None] + sd[None] * torch.randn((k,) + m.shape, device=DEV, generator=gen)).flatten(0, 1)


def rollout(env, policy, gen, noise, epsilon=0.0):
    T, L = env.T, env.L
    rows = torch.arange(T, device=DEV)
    col = torch.zeros(T, dtype=torch.long, device=DEV)
    path = []
    for row in range(L):
        a = policy[rows, row, col]
        if epsilon:
            a = torch.where(torch.rand(T, device=DEV, generator=gen) < epsilon, torch.randint(0, 2, (T,), device=DEV, generator=gen), a)
        r = env.mean[rows, row, col, a] + noise * torch.randn(T, device=DEV, generator=gen)
        nxt = env.next_col(col, row, a)
        path.append((row, col, a, r, nxt))
        col = nxt
    return path


def observe(b, path):
    T = b.n.shape[0]
    rows = torch.arange(T, device=DEV)
    for row, col, a, r, _ in path:
        b.n[rows, row, col, a] += 1
        b.s[rows, row, col, a] += r


def improvement_choice(env, b, policies, gen, S):
    """Expected one-step improvement of Phi for each candidate policy, by imagined episodes under the posterior predictive."""
    T, L = env.T, env.L
    C = policies.shape[0] // T
    _, phi = env.plan(b.mean)
    R_true = b.sample(S * C, gen)  # (S*C*T, L, L, 2) imagined true means
    pol = policies.repeat(S, 1, 1)  # (S*C*T, L, L)
    B = pol.shape[0]
    rows = torch.arange(B, device=DEV)
    col = torch.zeros(B, dtype=torch.long, device=DEV)
    n = b.n.repeat(S * C, 1, 1, 1)
    s = b.s.repeat(S * C, 1, 1, 1)
    noise = b.prec_obs ** -0.5
    right_action = env.right_action.repeat(S * C, 1, 1)
    for row in range(L):
        a = pol[rows, row, col]
        r = R_true[rows, row, col, a] + noise * torch.randn(B, device=DEV, generator=gen)
        n[rows, row, col, a] += 1
        s[rows, row, col, a] += r
        go_right = right_action[rows, row, col] == a
        col = torch.where(go_right, (col + 1).clamp(max=L - 1), (col - 1).clamp(min=0))
    mean_after = s * b.prec_obs / (1.0 + n * b.prec_obs)
    _, phi_after = env.plan(mean_after)
    gain = phi_after.view(S, C, T).mean(0) - phi[None]  # (C, T)
    return gain.argmax(0)


def run(agent, L, gen):
    T, noise = ARGS.trials, ARGS.noise
    env = DeepSea(T, L, gen)
    rows = torch.arange(T, device=DEV)
    b = Beliefs(T, L, noise)
    Q = torch.zeros(T, L, L, 2, device=DEV)
    found = torch.zeros(T, device=DEV)
    curve = {}
    for ep in range(1, ARGS.episodes + 1):
        if agent == "q_learning":
            policy = (Q[..., 1] > Q[..., 0]).long()
            path = rollout(env, policy, gen, noise, epsilon=0.1)
            for row, col, a, r, nxt in reversed(path):  # backward sweep: fastest TD(0) propagation
                v_next = Q[rows, row + 1, nxt].max(-1).values if row + 1 < L else torch.zeros(T, device=DEV)
                Q[rows, row, col, a] += 0.1 * (r + v_next - Q[rows, row, col, a])
        else:
            if agent == "psrl":
                policy, _ = env.plan(b.sample(1, gen))
            elif agent == "top_two_psrl":
                first, _ = env.plan(b.sample(1, gen))
                second, _ = env.plan(b.sample(1, gen))
                use_second = (torch.rand(T, device=DEV, generator=gen) < 0.5)[:, None, None]
                policy = torch.where(use_second, second, first)
            elif agent == "improvement":
                commit, _ = env.plan(b.mean)
                samples, _ = env.plan(b.sample(ARGS.candidates - 1, gen))
                cands = torch.cat([commit, samples])  # (C*T, L, L), candidate-major
                pick = improvement_choice(env, b, cands, gen, ARGS.imagined)
                policy = cands.view(ARGS.candidates, T, L, L)[pick, rows]
            path = rollout(env, policy, gen, noise)
            observe(b, path)
        found = torch.maximum(found, ((path[-1][1] == L - 1) & (env.right_action[rows, L - 1, L - 1] == path[-1][2])).float())
        if ep in ARGS.checkpoints:
            commit = (Q[..., 1] > Q[..., 0]).long() if agent == "q_learning" else env.plan(b.mean)[0]
            ret = env.true_return(commit)
            curve[ep] = {"regret": (0.99 - ret).mean().item(), "solved": (ret > 0.5).float().mean().item(),
                         "ever_found": found.mean().item()}
            print(f"L={L} {agent:13s} ep {ep:5d} regret {curve[ep]['regret']:.3f} solved {curve[ep]['solved']:.3f} "
                  f"ever_found {curve[ep]['ever_found']:.3f}", flush=True)
    return curve


def main():
    out = {"args": vars(ARGS), "results": {}}
    for L in ARGS.sizes:
        out["results"][L] = {}
        for agent in ARGS.agents:
            gen = torch.Generator(device=DEV).manual_seed(1)
            out["results"][L][agent] = run(agent, L, gen)
    Path(ARGS.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
