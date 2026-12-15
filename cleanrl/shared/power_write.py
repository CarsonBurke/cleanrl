"""Batched Power Spherical writes and native Beta actions for GPU rollout graphs."""

import torch
import torch.nn.functional as F


def _gammas(alpha, beta):
    # One launch for both independent shapes. Use the default generator so
    # graph replays advance its Philox offset rather than repeating a sample.
    return torch._standard_gamma(torch.stack((alpha, beta))).unbind(0)


@torch.no_grad()
def sample_beta(alpha, beta):
    """Draw native actions in (0, 1) from matching arrays of positive shapes."""
    a, b = _gammas(alpha, beta)
    # Round into the representable open interval for downstream log densities.
    info = torch.finfo(a.dtype)
    return (a / (a + b)).clamp_(info.tiny, 1 - info.eps / 2)


@torch.no_grad()
def power_direction(mu, kappa):
    """Draw unit vectors with density proportional to (1 + unit(mu)·x)^kappa.

    mu has shape [batch, d], d >= 2. Zero rows use the first basis vector.
    kappa is nonnegative with shape [batch, 1]. Parameters are supplied by
    the policy, with no device-side validity checks that synchronize the host.
    """
    if mu.ndim != 2 or mu.shape[1] < 2 or kappa.shape != (mu.shape[0], 1):
        raise ValueError("expected mu [batch, d >= 2] and kappa [batch, 1]")
    length = torch.linalg.vector_norm(mu, dim=1, keepdim=True)
    zero = length == 0
    axis = mu / length.masked_fill(zero, 1)
    axis[:, :1].add_(zero)

    # If T is the axial coordinate, (1+T)/2 ~ Beta(kappa + h, h).
    # Use both gamma fractions for the radius: 1 - T² can round to zero
    # at high concentration even when the tangential component is resolvable.
    h = (mu.shape[1] - 1) / 2
    a, b = _gammas(kappa + h, torch.full_like(kappa, h))
    total = a + b
    axial = (a - b) / total
    radius = 2 * torch.sqrt((a / total) * (b / total))
    if mu.shape[1] == 2:
        # The tangent sphere is two equiprobable points. Avoid subtracting
        # nearly parallel vectors when the tangent has just one dimension.
        perpendicular = torch.cat((-axis[:, 1:], axis[:, :1]), dim=1)
        return axis * axial + perpendicular * torch.where(torch.rand_like(radius) < .5, radius, -radius)

    tangent = torch.randn_like(mu)
    tangent.sub_(axis * (axis * tangent).sum(1, keepdim=True))
    return axis * axial + F.normalize(tangent, dim=1) * radius
