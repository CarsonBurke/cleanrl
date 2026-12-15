"""Does the derivative of future payoff teach a weight to store information?

A paid measurement comes from one of four uncalibrated sources. An
independent nuisance observation arrives at every intermediate step.
Only the final linear-policy response earns reward. Fit a quadratic
continuation value or an affine derivative from randomized interventions.
The writer receives one local gradient at a time, never an unrolled graph.
"""
import json
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime

RATES = (.9, .1, .65, .5)
SIGMA = .25
DELAYS = (0, 4, 16, 64, 128)
WIDTH = len(RATES)


def world(n, generator):
    def uniform(*size):
        return torch.rand(*size, device="cuda", generator=generator)

    source = torch.randint(WIDTH, (n,), device="cuda", generator=generator)
    hidden = uniform(n).lt(.5).float() * 2 - 1
    correct = uniform(n) < hidden.new_tensor(RATES)[source]
    cue = torch.where(correct, hidden, -hidden)
    price = uniform(n) * .8
    return source, hidden, cue, price


def fit(g, n=65536):
    """Training sees intervened policy weights, a sampled action and its payoff.

    Sign symmetry lets us orient the coordinate to the acquired sign.
    Independent weights cover histories the current writer never produces.
    """
    source, hidden, cue, _ = world(n, g)
    w = 2 * torch.rand(n, device="cuda", generator=g) - 1
    noise = torch.randn(n, device="cuda", generator=g)
    action = w + SIGMA * noise
    reward = 1 - (action - hidden).square()
    identity = (source[:, None] == torch.arange(WIDTH, device=w.device)).float()
    evidence = identity * cue[:, None]

    def regress(x, y):
        x = x.double()
        return torch.linalg.solve(x.T @ x, x.T @ y.double()).float()

    # First fit terminal V at fixed observed evidence. Then independently
    # fit G using the sampled policy score, without differentiating payoff.
    v = regress(torch.cat((evidence * w[:, None], w[:, None].square(), torch.ones_like(w[:, None])), 1), reward)
    grad = regress(torch.cat((evidence, w[:, None]), 1), reward * noise / SIGMA)
    blind = regress(w[:, None], reward * noise / SIGMA)
    # The hidden label is revealed AFTER answering, for predictive calibration
    # only. No label enters the value fits, acquisition decision or writer.
    calibration = regress(evidence, hidden)
    return v, grad, blind, calibration


def bellman(retain, distract, terminal, horizon):
    """One-step Bellman targets for independently fitted affine gradients.

    G_h(w,e) = retain * E[G_(h-1)(retain*w + distract*noise, e)].
    For a quadratic V, integrate the affine derivative to get value up to
    a constant. This constant cancels when comparing buy to skip. The
    nuisance has mean zero and unit variance. Only V needs its offset.
    """
    linear, curvature = terminal[:-1], terminal[-1]
    g = linear.expand(horizon + 1, -1).clone()
    k = curvature.expand(horizon + 1).clone()
    # Batched closed form of repeated application of the above linear map.
    powers = retain ** torch.arange(horizon + 1, device=retain.device)
    g.mul_(powers[:, None])
    k.mul_(powers.square())
    offset = torch.cat((k.new_zeros(1), (.5 * k[:-1] * distract.square()).cumsum(0)))
    return g, k, offset


def terminal_gradient(mode, fits):
    v, grad, blind, _ = fits
    if mode == "blind":
        return torch.cat((torch.zeros_like(grad[:-1]), blind))
    if mode == "value":
        return torch.cat((v[:-2], 2 * v[-2:-1]))
    return grad


def train(mode, fits, writer, steps=800, batch=512, *, retention=.94, distraction=.08):
    rng = torch.Generator(device="cuda").manual_seed(17)
    # Coefficients of the learned update, including what to do with noise.
    # w' = w + (retain - 1) w + input_weight[source] cue + distract nuisance
    rule = torch.nn.Parameter(torch.tensor([retention, distraction, .04, .04, .04, .04], device="cuda"))
    optim = torch.optim.Adam([rule], lr=.004)
    terminal = terminal_gradient(mode, fits)
    horizon = max(DELAYS)
    times = torch.arange(horizon + 1, device=rule.device)
    delays = times.new_tensor(DELAYS)
    for step in range(steps):
        with torch.no_grad():
            source, _, cue, _ = world(batch, rng)
            delay = delays[torch.randint(len(delays), (batch,), device=rule.device, generator=rng)]
            if mode == "transfer":
                # Match the entire training budget for the reversed source
                # to long-only. All shorter quizzes concern other sources.
                delay.masked_fill_(source == 1, horizon)
            if mode == "short":
                delay.zero_()
            if mode == "long":
                delay.fill_(horizon)
            a, d = rule[:2]
            linear, curvature, _ = bellman(a, d, terminal, horizon)
            # Sample the state immediately before each local write. The
            # conditional first two moments suffice since the update is
            # affine. No gradients or trajectories link these samples.
            powers = a ** times
            variance = torch.cat((d.new_zeros(1), (d * powers[:-1]).square().cumsum(0)))
            mu = (rule[2:][source] * cue)[:, None] * powers
            w = mu + variance.sqrt() * torch.randn(mu.shape, device=mu.device, generator=rng)
            nuisance = torch.randn(mu.shape, device=mu.device, generator=rng)
            remaining = (delay[:, None] - times - 1).clamp_min(0)
            active = times < delay[:, None]
            # Current write and future slope are evaluated at the same weight.
            continuation = linear[remaining, source[:, None]] * cue[:, None]
            slope = continuation + curvature[remaining] * (a * w + d * nuisance)
            first_slope = linear[delay, source] * cue + curvature[delay] * rule[2:][source] * cue
        first = rule[2:][source] * cue
        next_weight = rule[0] * w + rule[1] * nuisance
        objective = (first * first_slope + (active * slope * next_weight).sum(1)).mean()
        optim.zero_grad(set_to_none=True)
        (-objective).backward()
        optim.step()
        with torch.no_grad():
            # Stable, nonexpansive readout dynamics. Retention can be zero.
            rule[0].clamp_(-1, 1)
            if step % 100 == 0 or step == steps - 1:
                writer.add_scalar(f"{mode}/retention", rule[0], step)
                writer.add_scalar(f"{mode}/nuisance", rule[1], step)
    return rule.detach()


@torch.no_grad()
def evaluate(rule, mode, fits, delay, n=32768):
    rng = torch.Generator(device="cuda").manual_seed(42 + delay)
    source, hidden, cue, price = world(n, rng)
    a, d = rule[:2]
    terminal = terminal_gradient(mode, fits)
    g, k, _ = bellman(a, d, terminal, delay)
    # The constant value of skip cancels. No hidden sign or cue is read
    # before the purchase. Symmetry makes the premium sign-independent.
    b = rule[2:][source]
    premium = g[-1, source] * b + .5 * k[-1] * b.square()
    buy = premium > price
    w = torch.where(buy, b * cue, 0.)
    for _ in range(delay):
        w = a * w + d * torch.randn(n, device=w.device, generator=rng)
    action = w + SIGMA * torch.randn(n, device=w.device, generator=rng)
    net = 1 - (action - hidden).square() - price * buy
    # Oracle and intervention derivatives below are evaluation only.
    mean = 2 * w.new_tensor(RATES) - 1
    oracle = (mean[source].square() - price).relu().mean() - SIGMA**2
    grid = torch.linspace(-1., 1., 101, device=w.device)[:, None]
    predicted = g[-1] + k[-1] * grid
    # Average paired interventions over the hidden sign at fixed positive cue.
    def paid(x):
        response = (a ** delay) * x
        return 1 - (response - 1).square() * (1 + mean)/2 - (response + 1).square() * (1 - mean)/2
    finite = (paid(grid + .001) - paid(grid - .001)) / .002
    # Integrate out the hidden label, exploration and nuisance. Use exactly
    # the same offers as the oracle, so sampling cannot reverse their order.
    retention = a ** delay
    variance = d.square() * (a ** torch.arange(delay, device=w.device)).square().sum()
    mu = retention * b * buy
    expected = (2 * mean[source] * mu - mu.square() - price * buy).mean() - SIGMA**2 - variance
    return {"expected": expected.item(), "regret": (oracle - expected).item(),
            "net": net.mean().item(), "oracle": oracle.item(), "buy": buy.float().mean().item(),
            "decision_error": (buy != (mean[source].square() > price)).float().mean().item(),
            "slope_rmse": (finite - predicted).square().mean().sqrt().item(),
            "belief_mse": (w - mean[source] * cue * buy).square().mean().item(),
            "retention": a.item(), "distractor": d.item(), "inputs": rule[2:].tolist()}


def main():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    folder = Path("runs") / f"Toy__weight_belief_recursive_v1__1__{int(time.time())}"
    fits = fit(torch.Generator(device="cuda").manual_seed(1))
    report = {}
    with SummaryWriter(str(folder)) as log:
        for mode in ("value", "gradient", "blind", "short", "long"):
            rule = train(mode, fits, log)
            report[mode] = {}
            for h in DELAYS:
                metrics = evaluate(rule, mode, fits, h)
                report[mode][h] = metrics
                for key, value in metrics.items():
                    if isinstance(value, float):
                        log.add_scalar(f"{mode}/{key}", value, h)
            print(mode, report[mode][max(DELAYS)], flush=True)
    (folder / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
