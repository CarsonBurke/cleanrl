"""Unknown delay. Can a policy learn *when* to forget a paid cue?

Choose whether to buy and a latent memory timescale before delay is drawn.
Only the delay, terminal match to the cue and payoff reach the marginal
learner. No early/late label, target law, or optimal timescale enters it.
"""
import json
import math
import time
from pathlib import Path

import torch

from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime

METHODS = ("sampled", "marginal", "mirror", "sampled_scaled", "marginal_scaled")
SHORT = (8, 512, 8192)
RATIO = 64
FEE = .1
STEPS, BATCH, REPLICAS = 2048, 64, 32
RATE = .5


def gain(tau, short, early_rho):
    return early_rho * .25 * ((-short / tau).exp() - (-short * RATIO / tau).exp()) - FEE


def best_time(short):
    return short * (RATIO - 1) / math.log(RATIO)


def likelihood_ratio(pi, correlation, aligned):
    # Likelihood of the observed answer in each mode divided by its marginal.
    # The common factor 1/2 cancels. Multiplying by pi gives the posterior.
    likelihood = 1 + (2 * aligned.to(pi.dtype) - 1) * correlation
    return likelihood / (pi * likelihood).sum(-1, keepdim=True)


def learn(logits, buy_logit, pi, mode, correlation, aligned, bought, hit):
    advantage = bought * (hit.to(pi.dtype) - .5 - FEE)
    purchase = (advantage * (1 - buy_logit.sigmoid())).mean(-2, keepdim=True)
    ratio = likelihood_ratio(pi, correlation, aligned)
    sampled = (mode == torch.arange(pi.shape[-1], device=pi.device)).to(pi.dtype) - pi
    marginal = pi * (ratio - 1)
    # Exponentiated ascent in the conditional mixture simplex. The constant
    # -1 is immaterial after softmax. All arms have identical policy classes.
    # At uniform pi the mirror step is exactly K times the marginal logit
    # step. Include both rescaled controls to isolate that initial advantage.
    k = pi.shape[-1]
    direction = torch.stack((sampled[0], marginal[1], ratio[2] - 1,
                             k * sampled[3], k * marginal[4]))
    change = (advantage * direction).mean(-2, keepdim=True)
    return logits + RATE * change, buy_logit + RATE * purchase


@torch.no_grad()
def train():
    opts = {"device": "cuda", "dtype": torch.float64}
    tau = 2. ** torch.arange(21, **opts)
    short = torch.tensor(SHORT, **opts).view(1, -1, 1, 1, 1, 1)
    rho = torch.tensor([.8, -.8], **opts).view(1, 1, -1, 1, 1, 1)
    shape = (len(METHODS), len(SHORT), 2, REPLICAS)
    logits = torch.zeros(*shape, 1, len(tau), **opts)
    buy_logit = torch.zeros(*shape, 1, 1, **opts)
    draw_shape = (*shape, BATCH, 1)
    update = graph_compile(learn)
    payoffs = gain(tau, short, rho)
    optimum = .5 + gain(best_time(short), short, rho).clamp_min(0)
    grid = .5 + payoffs.amax(-1, keepdim=True).clamp_min(0)
    results = []
    for i in range(STEPS + 1):
        pi = logits.softmax(-1)
        buy = buy_logit.sigmoid()
        if i in (0, 64, 256, 1024, STEPS):
            value = .5 + buy * (pi * payoffs).sum(-1, keepdim=True)
            selected = tau[pi.argmax(-1, keepdim=True)]
            summary = torch.cat((value.mean(3), value.std(3), buy.mean(3),
                                 selected.median(3).values, ((grid-value)<.01).double().mean(3)), -1)
            for m, arms in enumerate(summary.squeeze(-2).cpu().tolist()):
                for j, cases in enumerate(arms):
                    for k, stats in enumerate(cases):
                        fields = ("value", "std", "buy", "median_mode", "within_one_percent_point")
                        results.append(dict(step=i, method=METHODS[m], short=SHORT[j], early_rho=(.8, -.8)[k],
                                            **dict(zip(fields, stats))))
        if i == STEPS:
            break
        bought = torch.rand(draw_shape, **opts) < buy
        mode = torch.multinomial(pi.reshape(-1, len(tau)), BATCH, replacement=True).view(draw_shape)
        late = torch.rand(draw_shape, **opts) < .5
        delay = torch.where(late, RATIO*short, short)
        correlation = (-delay / tau).exp()
        # Exact transition of a symmetric binary register after delay steps.
        aligned = torch.rand(draw_shape, **opts) < .5 * (1 + correlation.gather(-1, mode))
        target_matches = torch.rand(draw_shape, **opts) < .5 * (1 + torch.where(late, -rho, rho))
        hit = aligned == target_matches
        logits, buy_logit = update(logits, buy_logit, pi, mode, correlation, aligned, bought, hit)
    root = Path("runs") / f"Toy__marginal_memory_v2__1__{int(time.time())}"
    root.mkdir(parents=True)
    report = dict(seed=1, steps=STEPS, batch=BATCH, replicas=REPLICAS, fee=FEE, rate=RATE,
                  continuous_optimum=optimum.flatten().tolist(), grid_optimum=grid.flatten().tolist(),
                  results=results)
    (root / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(root, report["continuous_optimum"], report["grid_optimum"])
    for row in results:
        if row["step"] == STEPS:
            print("{method:16} H={short:5} rho={early_rho:4.1f} R={value:.5f} sd={std:.4f} "
                  "buy={buy:.3f} tau={median_mode:.0f} success={within_one_percent_point:.2f}".format(**row))


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    train()
