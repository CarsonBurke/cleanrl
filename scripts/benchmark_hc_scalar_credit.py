"""One fresh scalar reward error adapts a readout for later HalfCheetah queries.

Run via mlq. Each block is one 1,000-step episode in each of 16 native lanes.
Use blocks 0:4 for input statistics and base models, 4:7 for the update rules,
7 for checkpoint selection, and 8:10 once for evaluation. No pair crosses a
reset. At query time the future state and action are given. Only the support
row enters the update. Each pair starts from the same frozen base model.
"""
import math

import torch
from torch import nn

from cleanrl.shared.runtime import configure_runtime
from scripts.benchmark_bayes_transition import collect

LAGS = (1, 8, 32, 128)
RULES = ("none", "persist", "adam", "sgd", "diag", "scale", "normalized_diag", "rank1", "rank4")


def pair_indices(n_episodes, lag, device):
    # The innermost dimension is lane. A time offset moves by 16 rows.
    rows = torch.arange(n_episodes * 16000, device=device).reshape(n_episodes, 1000, 16)
    return rows[:, :-lag].flatten(), rows[:, lag:].flatten()


def base_models(rows):
    x = rows[..., :23].float()
    y = rows[..., 23].float()
    fit_x = x[:4].flatten(0, 1)
    x = (x - fit_x.mean(0)) / fit_x.std(0).clamp_min(1e-7)
    x = x.flatten(0, 1)
    y = y.flatten()
    end = len(fit_x)
    linear = nn.functional.pad(x, (0, 1), value=1)
    design = linear[:end].double()
    coef = torch.linalg.solve(design.T @ design, design.T @ y[:end].double()).float()
    yield "linear", linear, y - linear @ coef

    net = nn.Sequential(nn.Linear(23, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)).cuda()
    optimizer = torch.optim.Adam(net.parameters(), lr=.003, fused=True)
    for step in range(2500):
        if step == 2000:
            optimizer.param_groups[0]["lr"] = .0005
        index = torch.randint(end, (1024,), device=x.device)
        loss = (net(x[index]).squeeze(-1) - y[index]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        features = torch.cat([net[:-1](block) for block in x.split(8192)])
        pred = torch.cat([net[-1](block) for block in features.split(8192)]).squeeze(-1)
        features = nn.functional.pad(features, (0, 1), value=1)
    yield "mlp", features, y - pred


def normalize(px, x):
    # Residual noise variance sets the unit of prior precision.
    return px / (1 + (x * px).sum(-1, keepdim=True))


def mix(x, diag, loading):
    return x * diag + (x @ loading) @ loading.T


class UpdateRules(nn.Module):
    """Independent parameters and optimizers' moments, trained on matched pairs."""

    def __init__(self, width):
        super().__init__()
        self.persist = nn.Parameter(torch.zeros(()))
        self.log_adam = nn.Parameter(torch.tensor(-3.))
        self.log_sgd = nn.Parameter(torch.tensor(-1.))
        self.log_diag = nn.Parameter(torch.full((width,), -1.))
        self.log_scale = nn.Parameter(torch.tensor(-1.))
        self.scale_axis = nn.Parameter(.05 * torch.randn(width))
        self.log_normalized = nn.Parameter(torch.full((width,), -1.))
        self.log_base = nn.ParameterList(nn.Parameter(torch.full((width,), -1.)) for _ in (1, 4))
        self.loading = nn.ParameterList(nn.Parameter(.05 * torch.randn(width, r)) for r in (1, 4))

    def forward(self, x, error):
        g = x * error[:, None]
        bias = nn.functional.pad((error * self.persist)[:, None], (x.shape[-1] - 1, 0))
        adam = self.log_adam.exp() * g / (g.abs() + 1e-8)
        # Match the adaptive scalar baseline's degrees of freedom to a rank-1 gain axis.
        projection = (x * self.scale_axis).sum(-1, keepdim=True)
        scalar = self.log_scale.exp() + projection.square() / x.square().sum(-1, keepdim=True)
        scale = normalize(x * scalar, x) * error[:, None]
        diag = normalize(x * self.log_normalized.exp(), x) * error[:, None]
        cross = [normalize(mix(x, base.exp(), loading), x) * error[:, None]
                 for base, loading in zip(self.log_base, self.loading)]
        return torch.stack((torch.zeros_like(g), bias, adam, g * self.log_sgd.exp(),
                            g * self.log_diag.exp(), scale, diag, *cross))


def errors(updates, query, actual):
    return ((updates * query).sum(-1) - actual).square()


def prepare(x, residual, start, stop, lag):
    support, future = pair_indices(stop - start, lag, x.device)
    offset = start * 16000
    return x[support + offset], residual[support + offset], x[future + offset], residual[future + offset]


@torch.no_grad()
def evaluate(rules, batch):
    x, error, query, actual = batch
    result = []
    for block in range(0, len(x), 4096):
        part = slice(block, block + 4096)
        delta = rules(x[part], error[part])
        result.append(errors(delta, query[part], actual[part]))
    return torch.cat(result, 1)


@torch.no_grad()
def shuffled_support(rules, batch, method):
    """Exact held-out intervention replacing the entire support with each
    other lane at the same episode age. Keep the future row and model fixed.
    """
    support, error, query, actual = batch
    updates = torch.cat([rules(x, e)[method] for x, e in zip(support.split(4096), error.split(4096))])
    # [episode-time, query lane, evidence lane]
    width = support.shape[-1]
    forecast = query.view(-1, 16, width) @ updates.view(-1, 16, width).mT
    mse = (forecast - actual.view(-1, 16, 1)).square()
    paired = mse.diagonal(dim1=1, dim2=2)
    return ((mse.sum(2) - paired) / 15).flatten()


def run(name, features, residual, lag):
    # Use a fixed bias feature of 1 so the persistence comparator is exact.
    x = features.clone()
    x[:, :-1] /= x[:64000, :-1].square().sum(1).mean().sqrt()
    rms = residual[:64000].square().mean().sqrt()
    target = residual / rms
    train = prepare(x, target, 4, 7, lag)
    valid = prepare(x, target, 7, 8, lag)
    rules = UpdateRules(x.shape[-1]).cuda()
    optimizer = torch.optim.Adam(rules.parameters(), lr=.025, fused=True)
    history, checkpoints = [], []
    for step in range(1001):
        if step % 100 == 0:
            history.append(evaluate(rules, valid).mean(1))
            checkpoints.append({key: param.detach().clone() for key, param in rules.named_parameters()})
        if step == 1000:
            break
        if step == 800:
            optimizer.param_groups[0]["lr"] = .004
        index = torch.randint(len(train[0]), (1024,), device=x.device)
        support, error, query, actual = (v[index] for v in train)
        loss = errors(rules(support, error), query, actual).mean(1).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Select by validation score per method. Evaluate only the selected parameters.
    history = torch.stack(history)
    best = history.argmin(0)
    selected = history.amin(0)
    winner = 1 + int(selected[1:7].argmin())
    cross = 7 + int(selected[7:].argmin())
    groups = {1: ["persist"], 2: ["log_adam"], 3: ["log_sgd"], 4: ["log_diag"],
              5: ["log_scale", "scale_axis"], 6: ["log_normalized"],
              7: ["log_base.0", "loading.0"], 8: ["log_base.1", "loading.1"]}
    state = {}
    for method, names in groups.items():
        checkpoint = checkpoints[int(best[method])]
        state.update({key: checkpoint[key] for key in names})
    rules.load_state_dict(state)
    heldout = prepare(x, target, 8, 10, lag)
    mse = evaluate(rules, heldout) * rms.square()
    # Block the paired difference by episode and lane to avoid treating nearby
    # rewards as independent. This uncertainty is conditional on one training run.
    blocks = mse.view(len(RULES), 2, 1000-lag, 16).mean(2).flatten(1)
    scores = blocks.mean(1)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("nonfinite heldout score")
    shuffled = shuffled_support(rules, heldout, cross) * rms.square()
    print(f"{name} lag={lag} mismatched_support={float(shuffled.mean()):.7g} "
          f"matched={float(scores[cross]):.7g}")
    diff = blocks[winner] - blocks[cross]
    print(f"{name} lag={lag} " + " ".join(f"{key}={v:.7g}" for key, v in zip(RULES, scores.tolist())))
    print(f"selected={RULES[winner]} vs {RULES[cross]} relative_mse_reduction="
          f"{float(diff.mean()/scores[winner]):+.3%} paired_se={float(diff.std()/math.sqrt(32)/scores[winner]):.3%}")


def main():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    rows = collect()
    for name, features, residual in base_models(rows):
        for lag in LAGS:
            run(name, features, residual, lag)


if __name__ == "__main__":
    main()
