"""Can a scalar future loss teach a useful cross-weight update?

Fresh linear tasks share a covariance, unknown to the learners. Each learner
sees one random design x and one scalar noisy reward r. All start at zero,
so g = x*r is the negative gradient of half the squared prediction error.
Fit the update rule by backpropagating one future scalar prediction error.
No access to latent weights, covariance or query features during adaptation.
"""
import math

import torch
from torch import nn

from cleanrl.shared.runtime import configure_runtime


DIM = 16
NOISE = .25  # observation variance
NAMES = ("Adam", "SGD", "diagonal", "scale_only", "linear_mix", "rank_one", "oracle")


def data(n, rho, direction):
    def normal(width):
        return torch.randn(n, width, device=direction.device)

    theta = math.sqrt(1-rho) * normal(DIM) + math.sqrt(rho) * normal(1) * direction
    x, query = normal(DIM).sign() / math.sqrt(DIM), normal(DIM).sign() / math.sqrt(DIM)
    reward = (x * theta).sum(1, keepdim=True) + math.sqrt(NOISE) * normal(1)
    future = (query * theta).sum(1) + math.sqrt(NOISE) * normal(1).squeeze(1)
    return x, reward, query, future


def gain(x, diagonal, loading):
    px = diagonal * x + (x * loading).sum(-1, keepdim=True) * loading
    return px / ((x * px).sum(-1, keepdim=True) + NOISE)


class Rules(nn.Module):
    """Disjoint parameters, shared minibatches and identical outer loss."""
    def __init__(self):
        super().__init__()
        self.log_adam = nn.Parameter(torch.tensor(-1.5))
        self.log_sgd = nn.Parameter(torch.zeros(()))
        self.log_diag = nn.Parameter(torch.zeros(DIM))
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.scale_axis = nn.Parameter(.05 * torch.randn(DIM))
        self.log_linear = nn.Parameter(torch.zeros(DIM))
        self.linear_axis = nn.Parameter(.05 * torch.randn(DIM))
        self.log_base = nn.Parameter(torch.zeros(DIM))
        self.loading = nn.Parameter(.05 * torch.randn(DIM))

    def forward(self, x, reward):
        g = x * reward
        # Adam at the first step with bias correction. Optimize its LR too.
        adam = self.log_adam.exp() * g / (g.abs() + 1e-8)
        sgd = self.log_sgd.exp() * g
        diagonal = self.log_diag.exp() * g
        # Adaptive scalar only. The best scalar projection of the exact
        # Gaussian gain on x has this form since ||x|| is one.
        signal = self.log_scale.exp() + (x * self.scale_axis).sum(-1, keepdim=True).square()
        scale_only = signal / (signal + NOISE) * g
        # Cross-weight transfer without a data-dependent denominator.
        linear_mix = self.log_linear.exp() * g + (g * self.linear_axis).sum(-1, keepdim=True) * self.linear_axis
        rank_one = gain(x, self.log_base.exp(), self.loading) * reward
        return torch.stack((adam, sgd, diagonal, scale_only, linear_mix, rank_one))


def errors(updates, query, future):
    return ((updates * query).sum(-1) - future).square()


def run(rho):
    torch.manual_seed(1)
    direction = torch.randn(DIM, device="cuda").sign()
    rules = Rules().cuda()
    optimizer = torch.optim.Adam(rules.parameters(), lr=.025, fused=True)
    for iteration in range(1200):
        if iteration == 900:
            optimizer.param_groups[0]["lr"] = .003
        x, reward, query, future = data(4096, rho, direction)
        # Each update depends only on the past. Query and future appear only here.
        loss = errors(rules(x, reward), query, future).mean(1).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        torch.manual_seed(1_001)  # independent test stream within the seed-1 experiment
        blocks = []
        for _ in range(128):
            x, reward, query, future = data(8192, rho, direction)
            learned = rules(x, reward)
            ideal = gain(x, 1-rho, math.sqrt(rho) * direction) * reward
            mse = errors(torch.cat((learned, ideal[None])), query, future)
            blocks.append(mse.mean(1))
        scores = torch.stack(blocks)
        print(f"rho={rho} test_tasks={len(scores)*8192} no_update_expected_mse={1+NOISE:.4f}")
        for name, value in zip(NAMES, scores.mean(0).tolist()):
            print(f"{name} mse={value:.6f}")
        advantage = scores[:, 2] - scores[:, 5]
        print(f"rank_one_over_diag={advantage.mean().item():+.6f} "
              f"paired_se={advantage.std().item()/math.sqrt(len(scores)):.6f} "
              f"reduction={float(advantage.mean()/scores[:, 2].mean()):.2%}")


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    for correlation in (0., .6):
        run(correlation)
