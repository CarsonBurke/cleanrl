"""Learn an information-gathering decision from discounted reward alone.

A persistent unknown actuator gain theta has prior N(m,v). At cost c*a²
observe y = a*theta + Normal(0,R). After a delay, pick u for payoff
2*u*theta - u². Both commands are learned by backpropagating expected reward through
the observation and posterior update. No direct uncertainty bonus is used.
A second arm holds the belief fixed to isolate the path through conditioning.
"""
import math

import torch
from torch import nn

from cleanrl.shared.gaussian_condition import GaussianWeights
from cleanrl.shared.runtime import configure_runtime


def objective(action, mean, var, noise, cost, discount, *, update, final=None):
    prior = GaussianWeights(mean[..., None, None], var[..., None, None])
    x = action[..., None]
    loc, total = prior.predict(x, noise)
    # Gaussian quadrature gives a pathwise gradient through possible evidence.
    # Evaluate the learned final decision at multiple possible posterior means.
    if final is None:
        nodes = torch.stack((-torch.ones_like(mean), torch.ones_like(mean)))
        masses = .5
    else:
        nodes, masses = final.nodes, final.masses
    outcomes = loc + nodes.unsqueeze(-1) * total.sqrt()[..., None]
    posterior, _ = prior.condition(x, outcomes, noise)
    theta_mean = posterior.mean[..., 0, 0]
    available = theta_mean if update else mean.expand_as(theta_mean)
    u = available if final is None else final(available)
    continuation = (masses * (2 * u * theta_mean - u.square())).sum(0)
    return -cost * action.square() + discount * continuation


class FinalDecision(nn.Module):
    """Learn the second command from the available estimate with no label."""

    def __init__(self):
        super().__init__()
        self.policy = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 1))
        # Standard-normal three-point Gauss-Hermite rule.
        self.register_buffer("nodes", torch.tensor([-math.sqrt(3), 0., math.sqrt(3)])[:, None])
        self.register_buffer("masses", torch.tensor([1., 4., 1.])[:, None] / 6)

    def forward(self, estimate):
        return self.policy(estimate.unsqueeze(-1)).squeeze(-1)


def optimum(var, noise, cost, discount):
    # Evaluation oracle only. The policy never receives this target.
    return ((discount * noise / cost).sqrt() - noise / var).clamp(0, 1).sqrt()


def examples(n):
    z = torch.rand(n, 5, device="cuda")
    mean, var, noise, cost, delay = z.unbind(-1)
    return 2 * mean - 1, 0.1 + 1.9 * var, 0.05 + noise, 0.05 + cost, 0.99 ** (delay * 400).floor()


def features(inputs):
    return torch.stack([v.log() for v in inputs[1:]], -1)


def main():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    evaluation = None
    for update in (True, False):
        torch.manual_seed(1)
        net = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)).cuda()
        final = FinalDecision().cuda()
        optim = torch.optim.Adam([*net.parameters(), *final.parameters()], lr=0.004, fused=True)
        for _ in range(1600):
            inputs = examples(1024)
            a = net(features(inputs)).squeeze(-1).sigmoid()
            optim.zero_grad(set_to_none=True)
            loss = -objective(a, *inputs, update=update, final=final).mean()
            loss.backward()
            optim.step()
        with torch.no_grad():
            inputs = examples(32768)
            a = net(features(inputs)).squeeze(-1).sigmoid()
            optimal = optimum(*inputs[1:])
            # Fresh latent gains and sensor noise test the learned policy without
            # the quadrature or an analytic continuation policy at evaluation.
            m, v, r, c, discount = inputs
            theta = m + v.sqrt() * torch.randn(32, len(m), device=m.device)
            y = a * theta + r.sqrt() * torch.randn_like(theta)
            belief = GaussianWeights(m[:, None, None], v[:, None, None])
            inferred, _ = belief.condition(a[:, None], y[..., None], r)
            estimates = inferred.mean[..., 0, 0] if update else m
            # A single 1M-row linear evaluation disagreed with the explicit
            # scalar formula on ROCm. Bound batch size and verify every row.
            u = torch.cat([final(block) for block in estimates.flatten().split(16384)]).reshape_as(estimates)
            w1, _, w2 = final.policy

            def explicit(t):
                h = torch.nn.functional.silu(t.unsqueeze(-1) * w1.weight[:, 0] + w1.bias)
                return (h * w2.weight[0]).sum(-1) + w2.bias[0]

            torch.testing.assert_close(u, explicit(estimates), atol=1e-5, rtol=1e-5)
            reference = m + a * v / (r + a.square() * v) * (y - a * m)
            print("posterior max error", (reference - inferred.mean[..., 0, 0]).abs().max().item(),
                  "decision rms error", (u - reference).square().mean().sqrt().item())
            torch.testing.assert_close(reference, inferred.mean[..., 0, 0], atol=1e-5, rtol=1e-5)
            delta = -c * a.square() + discount * ((theta - m).square() - (theta - u).square())
            gain = delta.mean()
            simulation_se = (delta.var(0).mean() / delta.numel()).sqrt()
            # Conditional expected gain using only the learned information action.
            # This upper bound excludes any error by the learned final command.
            information_gain = (objective(a, *inputs, update=True) - discount * m.square()).mean()
            possible = (objective(optimal, *inputs, update=True) - discount * m.square()).mean()
            print(f"update={update} gain={float(gain):.6f} simulation_se={float(simulation_se):.6f} "
                  f"oracle_gain={float(possible):.6f} first_decision_fraction={float(information_gain / possible):.6f} "
                  f"fraction={float(gain / possible):.5f} action_mae={float((optimal-a).abs().mean()):.5f}")
            if update:
                evaluation = float(gain / possible)
            elif abs(float(gain / possible)) > 0.01:
                raise RuntimeError("Frozen-belief control differs from no-probe return")
            for delay in (1, 100, 200, 400):
                case = tuple(a.new_full((1,), x) for x in (0., 1., .25, .25, .99**delay))
                act = net(features(case)).flatten().sigmoid()
                net_reward = objective(act, *case, update=update, final=final).item()
                print(f"delay={delay} action={act.item():.4f} immediate={-.25 * act.item()**2:.5f} "
                      f"quadrature_net={net_reward:.5f} optimal_action={optimum(*case[1:]).item():.4f}")
    if not math.isfinite(evaluation) or evaluation < 0.98:
        raise RuntimeError("Failed to recover 98% of the available gain")


if __name__ == "__main__":
    main()
