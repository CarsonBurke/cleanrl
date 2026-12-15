# Direct Bellman v5. Learn a local action-to-successor model in closed form.
# Add the tangent of its predicted next hidden state to the Q features. This
# makes action slopes nonlinear in state while retaining exact Beta integration.
import os
from dataclasses import dataclass

import torch
import tyro

from cleanrl.ppo_continuous_action_direct_bellman_joint_v4 import Args as JointArgs
from cleanrl.ppo_continuous_action_direct_bellman_joint_v4 import (
    action_basis,
    moments,
    solve_q,
    train,
    transport,
)
from cleanrl.ppo_continuous_action_direct_bellman_q_v3 import moment_gradient
from cleanrl.ppo_continuous_action_direct_bellman_v1 import features


@dataclass
class Args(JointArgs):
    exp_name: str = os.path.basename(__file__)[:-3]
    dynamics_ridge: float = 0.01


def fit_dynamics(x, basis, z, successor, ridge):
    effects = (z[:, :, None] * basis[:, None, :]).flatten(1)
    design = torch.cat((x, torch.ones_like(x[:, :1]), effects), 1)
    matrix = design.T @ design / len(x)
    matrix.diagonal().add_(ridge)
    matrix[x.size(1), x.size(1)] -= ridge
    return torch.linalg.solve_ex(matrix, design.T @ successor / len(x))


def tangent(x, basis, model, weight, bias):
    """Jacobian of tanh(W E[s'|s,z] + b) at z = 0, shape [B, action, hidden]."""
    k = x.size(1)
    center = x @ model[:k] + model[k]
    slopes = model[k + 1 :].view(-1, basis.size(1), model.size(1))
    jac = (basis @ slopes.transpose(0, 1).flatten(1)).view(len(x), -1, model.size(1))
    hidden = (center @ weight.T + bias).tanh()
    return (jac @ weight.T) * (1 - hidden.square())[:, None, :]


@dataclass
class Prior:
    norm: torch.Tensor
    weights: tuple
    model: torch.Tensor
    direct: torch.Tensor
    indirect: torch.Tensor
    pairs: torch.Tensor

    def predict(self, obs, norm, current, terms):
        x = ((obs * norm[1] + norm[0] - self.norm[0]) / self.norm[1]).clamp(-10, 10)
        w, b, u, c = self.weights
        h = (x @ w.T + b).tanh()
        old = moments(h @ u.T + c)
        basis = action_basis(x, h)
        jac = tangent(features(x, h, self.pairs), basis, self.model, w, b)
        coeff = basis @ self.direct.T
        coeff[:, : jac.size(1)] += jac @ self.indirect
        return (terms * transport(coeff, old, current)).sum(1)


def evaluate(
    actor, obs, successor, h, logits, actions, rewards, pairs, args, previous, norm
):
    current = moments(logits)
    z = (actions - current[0]) / current[1]
    terms = torch.cat((z, z.square() - 1), 1)
    x = features(obs, h, pairs)
    basis = action_basis(obs, h)
    model, info = fit_dynamics(x, basis, z, successor, args.dynamics_ridge)
    jac = tangent(x, basis, model, actor[0].weight, actor[0].bias)
    effect = (jac * z[:, :, None]).sum(1)
    # Put the predicted hidden changes in comparable units for ridge.
    rms = effect.square().mean(0).clamp_min(1e-10).sqrt()
    direct = (terms[:, :, None] * basis[:, None, :]).flatten(1)
    design = torch.cat((direct, effect / rms), 1)
    prediction = (
        None if previous is None else previous.predict(obs, norm, current, terms)
    )
    v, vn, w, fitted, code = solve_q(
        x,
        features(successor, actor[:2](successor), pairs),
        design,
        rewards,
        args.gamma,
        args.ridge,
        args.q_ridge,
        args.prior,
        prediction,
    )
    weights = w[: direct.size(1)].view(terms.size(1), -1)
    indirect = w[direct.size(1) :] / rms
    linear, quad = (basis @ weights.T).chunk(2, 1)
    gradient = moment_gradient(logits, linear + jac @ indirect, quad)
    prior = (
        Prior(
            norm,
            tuple(p.detach().clone() for p in actor.parameters()),
            model,
            weights,
            indirect,
            pairs,
        )
        if args.prior
        else None
    )
    return v, vn, gradient, fitted, torch.maximum(code.abs(), info.abs()), prior


if __name__ == "__main__":
    args = tyro.cli(Args)
    if not args.dynamics_ridge > 0:
        raise ValueError("dynamics_ridge must be positive")
    train(args, evaluate)
