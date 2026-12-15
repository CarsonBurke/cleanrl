"""Two-decision actor/critic with a non-differentiated belief observation.

Only the environment accesses the persistent gain. Train the last command
by a score-function gradient on observed payoff, then fit a critic to
completed returns from uniform probe actions. The probe actor differentiates
only through that critic. Known sensor likelihood, no simulator gradients.
"""
import torch
from torch import nn

from cleanrl.shared.gaussian_condition import GaussianWeights
from cleanrl.shared.runtime import configure_runtime
from scripts.benchmark_bayes_decision import examples, objective, optimum


def network(width):
    return nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)).cuda()


def step(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def initial(context):
    m, v, noise, cost, discount = context
    return torch.stack((m, v.log(), noise.log(), cost.log(), discount.log()), -1)


@torch.no_grad()
def observe(context, action, update):
    m, v, noise, _, _ = context
    gain = m + v.sqrt() * torch.randn_like(m)
    y = action * gain + noise.sqrt() * torch.randn_like(m)
    prior = GaussianWeights(m[:, None, None], v[:, None, None])
    posterior, _ = prior.condition(action[:, None], y[:, None], noise)
    b = posterior if update else prior
    return torch.stack((b.mean[:, 0, 0], b.cov[:, 0, 0].log()), -1), gain


def run(update):
    torch.manual_seed(1)
    terminal, critic, actor = network(2), network(6), network(5)
    opt_end, opt_q, opt_act = [torch.optim.Adam(net.parameters(), lr=.003, fused=True)
                               for net in (terminal, critic, actor)]
    for epoch in range(1600):
        if epoch == 1200:
            opt_end.param_groups[0]["lr"] = .0003
        context = examples(4096)
        action = torch.rand_like(context[0])
        b, gain = observe(context, action, update)
        # REINFORCE uses a single reward. The hidden gain is available only
        # in the simulator, never in the network input or reward gradient.
        dist = torch.distributions.Normal(terminal(b).squeeze(1), .4, validate_args=False)
        u = dist.sample()
        with torch.no_grad():
            reward = 2 * gain * u - u.square()
        step(opt_end, -(dist.log_prob(u) * reward).mean())

    for i in range(3200):
        context = examples(2048)
        _, _, _, cost, discount = context
        obs = initial(context)
        action = torch.rand_like(cost)
        with torch.no_grad():
            b, gain = observe(context, action, update)
            u = terminal(b).squeeze(1)
            target = -cost * action.square() + discount * (2 * gain * u - u.square())
        estimate = critic(torch.cat((obs, action[:, None]), 1)).squeeze(1)
        step(opt_q, (estimate - target).square().mean())
        if i >= 400:
            critic.requires_grad_(False)
            proposed = actor(obs).sigmoid()
            step(opt_act, -critic(torch.cat((obs, proposed), 1)).mean())
            critic.requires_grad_(True)

    with torch.no_grad():
        torch.manual_seed(12)
        scores = []
        for _ in range(128):
            context = examples(8192)
            m, v, noise, cost, discount = context
            action = actor(initial(context)).squeeze(1).sigmoid()
            b, gain = observe(context, action, update)
            u = terminal(b).squeeze(1)
            net = -cost * action.square() + discount * ((gain - m).square() - (gain - u).square())
            best = optimum(v, noise, cost, discount)
            possible = objective(best, *context, update=True) - discount * m.square()
            scores.append(torch.stack((net.mean(), possible.mean(), (action-best).abs().mean(), action.mean())))
        scores = torch.stack(scores)
        earned, available, error, avg = scores.mean(0).tolist()
        print(f"update={update} net={earned:.6f} se={scores[:,0].std().item()/len(scores)**.5:.6f} "
              f"optimal={available:.6f} fraction={earned/available:.4f} mae={error:.4f} avg_probe={avg:.4f}")
        for d in (1, 100, 200, 400):
            case = tuple(m.new_tensor([z]) for z in (0., 1., .25, .25, .99**d))
            a = actor(initial(case)).sigmoid().item()
            print(f"delay={d} action={a:.4f} optimal={optimum(*case[1:]).item():.4f}")


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    run(True)
    run(False)
