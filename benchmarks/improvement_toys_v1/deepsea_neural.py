"""Toy 4: do calibrated beliefs survive function approximation?

DeepSea from toy 3, but the conjugate per-cell Gaussian is replaced by an ensemble of small MLP reward models on cell
coordinates (row, col, moves_right), so beliefs generalize across cells and nothing is tabular. Each member is
"randomize-then-optimize": a fixed random prior network plus a trained network, fit to targets perturbed by member-specific
noise and pulled toward zero by a ridge. In the linear-Gaussian case that yields exact posterior samples.

Credit over environment time stays an expected backup through the learned model (known transitions). Practice: one
ensemble member per episode (PSRL), or greedy on the ensemble mean (no directed exploration). Commit = plan on the mean.
Calibration: E[Phi] (believed value of the commitment) against its true value.
"""
import argparse
import json
from pathlib import Path

import torch

import deepsea_final as ds

P = argparse.ArgumentParser()
P.add_argument("--sizes", type=int, nargs="+", default=[8, 16])
P.add_argument("--episodes", type=int, default=1000)
P.add_argument("--checkpoints", type=int, nargs="+", default=[50, 100, 200, 500, 1000])
P.add_argument("--noise", type=float, default=1.0)
P.add_argument("--trials", type=int, default=256)
P.add_argument("--members", type=int, default=16)
P.add_argument("--hidden", type=int, default=64)
P.add_argument("--prior-scale", type=float, default=1.0)
P.add_argument("--ridge", type=float, default=1.0)
P.add_argument("--steps-per-episode", type=int, default=8)
P.add_argument("--batch", type=int, default=256)
P.add_argument("--agents", nargs="+", default=["neural_psrl", "neural_greedy"])
P.add_argument("--out", default="benchmarks/improvement_toys_v1/results/deepsea_neural.json")
ARGS, _ = P.parse_known_args()
DEV = "cuda"


def init_mlp(B, h, gen):
    def w(i, o):
        return torch.randn(B, i, o, device=DEV, generator=gen) * (2.0 / i) ** 0.5
    return [w(3, h), torch.zeros(B, 1, h, device=DEV), w(h, h), torch.zeros(B, 1, h, device=DEV),
            w(h, 1) * 0.5, torch.zeros(B, 1, 1, device=DEV)]


def mlp(p, x):  # x (B, n, 3)
    h = torch.relu(torch.baddbmm(p[1], x, p[0]))
    h = torch.relu(torch.baddbmm(p[3], h, p[2]))
    return torch.baddbmm(p[5], h, p[4]).squeeze(-1)


class EnsembleBeliefs:
    def __init__(self, env, T, E, L, gen):
        self.T, self.E, self.L, self.B = T, E, L, T * E
        cap = ARGS.episodes * L
        self.x = torch.zeros(T, cap, 3, device=DEV)
        self.r = torch.zeros(T, cap, device=DEV)
        self.z = torch.randn(T, E, cap, device=DEV, generator=gen) * ARGS.noise  # target perturbations
        self.n = 0
        rows = torch.arange(L, device=DEV, dtype=torch.float32)
        rr, cc = torch.meshgrid(rows, rows, indexing="ij")
        moves_right = torch.stack([env.right_action == 0, env.right_action == 1], -1).float()  # (T, L, L, 2)
        grid = torch.stack([rr[None, :, :, None].expand(T, L, L, 2) / (L - 1),
                            cc[None, :, :, None].expand(T, L, L, 2) / (L - 1), moves_right], -1)
        self.grid = grid.view(T, 2 * L * L, 3)  # features of every (row, col, action) cell
        self.prior = init_mlp(self.B, ARGS.hidden, gen)
        out = mlp(self.prior, self.grid.repeat_interleave(E, 0))
        self.prior_gain = ARGS.prior_scale / out.std(1, keepdim=True).clamp(min=1e-3)  # prior sd 1 per member
        self.params = [t.clone().zero_().requires_grad_() if i % 2 or i == 4 else (t.clone() * 0.3).requires_grad_()
                       for i, t in enumerate(init_mlp(self.B, ARGS.hidden, gen))]
        self.opt = torch.optim.Adam(self.params, lr=3e-3)
        self.gen = gen

    def f(self, x):  # x (T, n, 3) -> (T, E, n)
        xb = x.repeat_interleave(self.E, 0)
        with torch.no_grad():
            pr = mlp(self.prior, xb) * self.prior_gain
        return (mlp(self.params, xb) + pr).view(self.T, self.E, -1)

    def add(self, feats, rewards):  # feats (T, L, 3), rewards (T, L)
        k = feats.shape[1]
        self.x[:, self.n:self.n + k] = feats
        self.r[:, self.n:self.n + k] = rewards
        self.n += k
        for _ in range(ARGS.steps_per_episode):
            idx = torch.randint(0, self.n, (ARGS.batch,), device=DEV, generator=self.gen)
            pred = self.f(self.x[:, idx])
            target = self.r[:, None, idx] + self.z[:, :, idx]
            # data term is a sum over the n points; ridge plays the N(0,1)-scaled weight prior
            loss = ((pred - target) ** 2).mean() * self.n / ARGS.noise ** 2
            loss = loss + ARGS.ridge * sum((p ** 2).sum() for p in self.params) / self.B
            self.opt.zero_grad(); loss.backward(); self.opt.step()

    def reward_grids(self):  # (T, E, L, L, 2)
        with torch.no_grad():
            return self.f(self.grid).view(self.T, self.E, self.L, self.L, 2)


def run(agent, L, gen):
    T, E = ARGS.trials, ARGS.members
    env = ds.DeepSea(T, L, gen)
    beliefs = EnsembleBeliefs(env, T, E, L, gen)
    rows = torch.arange(T, device=DEV)
    found = torch.zeros(T, device=DEV)
    curve = {}
    for ep in range(1, ARGS.episodes + 1):
        grids = beliefs.reward_grids()
        if agent == "neural_psrl":
            member = torch.randint(0, E, (T,), device=DEV, generator=gen)
            R = grids[rows, member]
        else:
            R = grids.mean(1)
        policy, _ = env.plan(R)
        path = ds.rollout(env, policy, gen, ARGS.noise)
        feats = torch.stack([beliefs.grid.view(T, L, L, 2, 3)[rows, row, col, a] for row, col, a, _, _ in path], 1)
        beliefs.add(feats, torch.stack([r for _, _, _, r, _ in path], 1))
        found = torch.maximum(found, ((path[-1][1] == L - 1) & (env.right_action[rows, L - 1, L - 1] == path[-1][2])).float())
        if ep in ARGS.checkpoints:
            commit, phi = env.plan(beliefs.reward_grids().mean(1))
            ret = env.true_return(commit)
            curve[ep] = {"regret": (0.99 - ret).mean().item(), "solved": (ret > 0.5).float().mean().item(),
                         "ever_found": found.mean().item(), "E_phi": phi.mean().item(), "E_true_commit": ret.mean().item()}
            print(f"L={L} {agent:13s} ep {ep:5d} " + " ".join(f"{k} {v:.3f}" for k, v in curve[ep].items()), flush=True)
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
