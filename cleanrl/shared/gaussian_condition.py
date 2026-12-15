"""Differentiable Bayesian conditioning for continuous transition observations.

For fixed features x(s, a) and a vector observation y (e.g. standardized
reward and state increments), each column of W has prior N(mean[:, j], cov).
Observation noise is N(0, variance * I) in whitened coordinates. The columns
are independent and share covariance, so the Kalman gain is computed once.
Leading dimensions index independent beliefs or hypothetical outcomes.
"""
import math
from typing import NamedTuple

import torch


class GaussianWeights(NamedTuple):
    mean: torch.Tensor  # [..., features, outputs]
    cov: torch.Tensor  # [..., features, features]

    def predict(self, x, variance):
        """Predictive mean and scalar variance per output. Noise variance must be positive."""
        p = (self.cov @ x.unsqueeze(-1)).squeeze(-1)
        loc = (x.unsqueeze(-2) @ self.mean).squeeze(-2)
        return loc, variance + (x * p).sum(-1)

    def condition(self, x, y, variance):
        """Rank-one update and pre-update log score. Never mutate the input belief."""
        p = (self.cov @ x.unsqueeze(-1)).squeeze(-1)
        residual = y - (x.unsqueeze(-2) @ self.mean).squeeze(-2)
        total = variance + (x * p).sum(-1)
        gain = p / total.unsqueeze(-1)
        mean = self.mean + gain.unsqueeze(-1) * residual.unsqueeze(-2)
        cov = self.cov - gain.unsqueeze(-1) * p.unsqueeze(-2)
        score = -0.5 * (residual.square().sum(-1) / total + y.shape[-1] * (math.log(2 * math.pi) + total.log()))
        return GaussianWeights(mean, cov), score

    def condition_batch(self, x, y, variance):
        """Pool independent rows into one update using a feature-sized precision solve.

        x [..., rows, features], y [..., rows, outputs]. Common positive
        scalar noise variance. Use FP64 for long streams. Each row enters once.
        """
        prior = torch.cholesky_inverse(torch.linalg.cholesky(self.cov))
        precision = prior + x.mT @ x / variance
        factor = torch.linalg.cholesky(precision)
        rhs = x.mT @ (y - x @ self.mean) / variance
        mean = self.mean + torch.cholesky_solve(rhs, factor)
        return GaussianWeights(mean, torch.cholesky_inverse(factor))
