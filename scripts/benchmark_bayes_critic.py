"""Train a critic for the delayed actuator task on realized terminal payoffs.

Use mlq. Random first commands supply coverage while the terminal policy and
value network learn. Freeze the value network, then improve the first actor
through hypothetical evidence. The discount spans the known idle delay.
"""
import math

import torch
from torch import nn

from cleanrl.shared.gaussian_condition import GaussianWeights
from cleanrl.shared.runtime import configure_runtime
from scripts.benchmark_bayes_decision import examples, optimum


def network():
    return nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)).cuda()


def inputs(m, v, r, c, d):
    return torch.stack(torch.broadcast_tensors(m, v.log(), r.log(), c.log(), d.log()), -1)


def evidence(context, a, innovations, update):
    m, v, r, c, d = context
    prior = GaussianWeights(m[:, None, None], v[:, None, None])
    x = a[:, None]
    loc, variance = prior.predict(x, r)
    y = loc.squeeze(-1) + variance.sqrt() * innovations
    posterior, _ = prior.condition(x, y[..., None], r)
    if update:
        return inputs(posterior.mean[..., 0, 0], posterior.cov[..., 0, 0], r, c, d)
    return inputs(*context).expand(*y.shape, 5)


def forward(net, x):
    # Bound individual GEMM batch sizes on ROCm.
    return torch.cat([net(b) for b in x.reshape(-1, 5).split(16384)]).view(x.shape[:-1])


def realized(context, a, update, repeats):
    m, v, r, c, d = context
    theta = m + v.sqrt() * torch.randn(repeats, len(m), device=m.device)
    y = a * theta + r.sqrt() * torch.randn_like(theta)
    prior = GaussianWeights(m[:, None, None], v[:, None, None])
    posterior, _ = prior.condition(a[:, None], y[..., None], r)
    obs = inputs(posterior.mean[..., 0, 0], posterior.cov[..., 0, 0], r, c, d) if update else inputs(*context)
    return theta, obs


def utility(context, a, critic, update):
    m, v, r, c, d = context
    nodes = a.new_tensor([-math.sqrt(3.), 0., math.sqrt(3.)])[:, None]
    values = forward(critic, evidence(context, a, nodes, update))
    return -c * a.square() + d * (values[0] + 4 * values[1] + values[2]) / 6


def train(update):
    torch.manual_seed(1)
    actor, terminal, critic = network(), network(), network()
    fit = torch.optim.Adam([*terminal.parameters(), *critic.parameters()], lr=.003, fused=True)
    for i in range(2000):
        if i == 1500:
            fit.param_groups[0]["lr"] = .0005
        context = examples(4096)
        theta, obs = realized(context, torch.rand_like(context[0]), update, 1)
        u = forward(terminal, obs)
        reward = 2 * u * theta - u.square()
        loss = (forward(critic, obs) - reward.detach()).square().mean() - reward.mean()
        fit.zero_grad(set_to_none=True)
        loss.backward()
        fit.step()
    critic.requires_grad_(False)
    opt = torch.optim.Adam(actor.parameters(), lr=.004, fused=True)
    for _ in range(1400):
        context = examples(1024)
        a = forward(actor, inputs(*context)).sigmoid()
        objective = utility(context, a, critic, update)
        opt.zero_grad(set_to_none=True)
        (-objective.mean()).backward()
        opt.step()
    return actor, terminal, critic


def check_gradient(critic, update):
    context = examples(8192)
    m, v, r, c, d = context
    a = (.1 + .8 * torch.rand_like(m)).requires_grad_()
    grad, = torch.autograd.grad(utility(context, a, critic, update).sum(), a)
    analytic = -2 * c * a.detach()
    if update:
        analytic += 2 * a.detach() * d * v.square() * r / (r + a.detach().square() * v).square()
    eps = .005
    finite = (utility(context, a.detach()+eps, critic, update) -
              utility(context, a.detach()-eps, critic, update)) / (2 * eps)
    torch.testing.assert_close(grad, finite, atol=.001, rtol=.001)
    print(f"gradient_fd_rmse={float((grad-finite).square().mean().sqrt()):.6f} "
          f"gradient_oracle_rmse={float((grad-analytic).square().mean().sqrt()):.6f} "
          f"sign_agreement={float((grad.sign()==analytic.sign()).float().mean()):.4f}")


@torch.no_grad()
def evaluate(context, models, update, repeats, label):
    actor, terminal, critic = models
    m, v, r, c, d = context
    a = forward(actor, inputs(*context)).sigmoid()
    theta, obs = realized(context, a, update, repeats)
    u = forward(terminal, obs)
    delta = -c * a.square() + d * ((theta - m).square() - (theta - u).square())
    best = optimum(v, r, c, d)
    potential = (-c * best.square() + d * (v.square() * best.square() / (r + best.square() * v))).mean()
    predicted = utility(context, a, critic, update) - utility(context, torch.zeros_like(a), critic, update)
    print(f"{label} action={a.mean().item():.5f} optimal_action={best.mean().item():.5f} "
          f"immediate={(-c*a.square()).mean().item():.6f} predicted_gain={predicted.mean().item():.6f} "
          f"actual_gain={delta.mean().item():.6f} sim_se={float((delta.var(0).mean()/delta.numel()).sqrt()):.6f} "
          f"oracle_gain={potential.item():.6f} fraction={float(delta.mean()/potential):.5f}")


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    for update in (True, False):
        models = train(update)
        print(f"update={update}")
        check_gradient(models[2], update)
        evaluate(examples(32768), models, update, 32, "novel")
        evaluate(tuple(torch.full((4096,), x, device="cuda") for x in (0., 1., .25, .25, .99**100)),
                 models, update, 128, "delay100")
