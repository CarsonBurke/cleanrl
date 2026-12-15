"""Fuse the wide Power Spherical transform while retaining PyTorch RNG draws.

Warm up at the rollout shape before capturing a graph. Reduction order can
change the last bits relative to power_write, even under the same RNG state.
"""

import torch
import torch.nn.functional as F

from cleanrl.shared.power_write import _gammas, power_direction as eager_direction, sample_beta
from cleanrl.shared.rollout_graph import graph_compile

__all__ = ["power_direction", "sample_beta"]


@graph_compile
def _project(mu, z, a, b):
    length = torch.linalg.vector_norm(mu, dim=1, keepdim=True)
    zero = length == 0
    axis = mu / length.masked_fill(zero, 1)
    axis[:, :1].add_(zero)
    tangent = z - axis * (axis * z).sum(1, keepdim=True)
    total = a + b
    axial = (a - b) / total
    radius = 2 * torch.sqrt((a / total) * (b / total))
    return axis * axial + F.normalize(tangent, dim=1) * radius


@torch.no_grad()
def power_direction(mu, kappa):
    """Same inputs and distribution as power_write.power_direction."""
    if mu.ndim != 2 or mu.shape[1] <= 2 or kappa.shape != (mu.shape[0], 1):
        return eager_direction(mu, kappa)
    h = (mu.shape[1] - 1) / 2
    a, b = _gammas(kappa + h, torch.full_like(kappa, h))
    return _project(mu, torch.randn_like(mu), a, b)
