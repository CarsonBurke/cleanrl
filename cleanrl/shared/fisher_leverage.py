"""Fisher leverage of a sample under a factorized Beta policy.

The leverage of action ``x`` is ``L(x) = g^T F^{-1} g``, where ``g`` is the score
with respect to the distribution parameters and ``F`` is their Fisher information.
It is the squared Riemannian length of the score: moving ``log pi(x)`` by ``c``
costs at least ``KL(old || new) ~= c^2 / (2 L(x))``. For a softmax it reduces to
``(1 - pi_a) / pi_a``, the inverse-probability factor of Riemannian isometric
clipping (Cai et al., 2026), and unlike a density it is parameterization- and
unit-invariant. ``E_{x ~ pi}[L(x)]`` equals the number of distribution parameters
(``2 * action_dim`` here), which fixes the scale of any budget built on it.

Per dimension the Beta Fisher in ``(alpha, beta)`` is
``[[psi1(a) - psi1(a+b), -psi1(a+b)], [-psi1(a+b), psi1(b) - psi1(a+b)]]``; its
determinant cancels at leading order for concentrated Betas (both terms are
``~1/(a+b)^2``), so the quadratic form is evaluated in float64.
"""

import torch


def beta_fisher_leverage(alpha, beta, native_action):
    """Return ``sum_d g_d^T F_d^{-1} g_d`` over the last axis, in float64.

    ``native_action`` lies strictly inside (0, 1). No gradient is meaningful:
    callers evaluate this once at the behaviour policy.
    """
    a, b, x = alpha.double(), beta.double(), native_action.double()
    digamma_total = torch.digamma(a + b)
    score_a = torch.log(x) - torch.digamma(a) + digamma_total
    score_b = torch.log1p(-x) - torch.digamma(b) + digamma_total
    trigamma_total = torch.polygamma(1, a + b)
    fisher_aa = torch.polygamma(1, a) - trigamma_total
    fisher_bb = torch.polygamma(1, b) - trigamma_total
    determinant = fisher_aa * fisher_bb - trigamma_total.square()
    quadratic = (fisher_bb * score_a.square() + 2.0 * trigamma_total * score_a * score_b
                 + fisher_aa * score_b.square())
    return (quadratic / determinant).sum(-1)
