# Can marginalization solve delayed credit?

These toys separate noisy estimates from weak dependence of behavior on
parameters. Both use a binary register. They test a restricted writer with
known transition structure and trainable probabilities. Neither establishes
a solution for an unrestricted self-modifying network.

## One known delay

[Experiment](../scripts/benchmark_marginal_memory_v1.py) · [Exhaustive checks](../tests/test_marginal_memory_v1.py)

Skipping pays 0.5. Buying a fair sign costs 0.1. At the end the register
answers a binary question for 1 if correct and 0 otherwise. The target
matches the original sign with probability (1 + ρ)/2. The agent learns
only from the hit and the fee. Each internal step retains the sign with
probability p, otherwise it flips. The number K of stays is binomial.
The probability q that the final register equals the cue after H steps is

    q = (1 + (2p − 1)^H) / 2
    expected payoff = 0.5 + buy × [ρ (q − 0.5) − 0.1]

All three arms sample the same type of register. They differ in the
quantity optimized. For θ = logit(p), let d = H p (1−p) (2p−1)^(H−1).

| Method | Score on purchase |
|---|---|
| Sampled | K − Hp |
| Marginal | d/q if the answer matches the cue, otherwise −d/(1−q) |
| Endpoint | 1[answer matches cue] − q, for the parameter logit(q) |

The terminal multiplier is hit − 0.5. The purchase gradient includes the
fee. The first two scores estimate the same derivative. The third changes
coordinates and uses the inverse p = (1 + signed_root(2q − 1, H))/2.
Odd delays give a unique inverse and let a reliably flipping register
implement an inverted answer. This assumes the delay is known before
writing. A tiny change near q = 0.5 can move p sharply.

At p = 0.5 with H > 1, d = 0. The marginalized score is exactly zero.
The sampled gradient still has variance buy × H/16. In contrast, the
derivative of payoff with respect to logit(q) is buy × ρ × q × (1−q).
This is a different parameterization of the same external policies.

## Unknown delay and useful forgetting

[Experiment](../scripts/benchmark_marginal_memory_v2.py) · [Checks](../tests/test_marginal_memory_v2.py)

Before the delay is drawn, the agent decides whether to buy and, on
purchase, chooses one of 21 timescales τ = 1, 2, 4, …, 2^20. A symmetric
binary register stays with probability (1 + exp(−1/τ))/2 on each step.
We sample the exact terminal transition without simulating intervening
flips. The agent learns the distribution over these timescales. The delay
is revealed at readout only.

The two equally likely delays are S and 64S. When the cue is useful early,
the target agrees with it 90% of the time at S and 10% at 64S. Reverse
these probabilities for the control. With early correlation ρ, expected
advantage over skipping for any one mode is

    gain(τ) = ρ/4 × [exp(−S/τ) − exp(−64S/τ)] − 0.1

The payoff is linear in the mixture probabilities. For positive ρ the
continuous optimum is τ = 63S / log(64). For negative ρ every mode loses
to skipping. This is optimal within the given policy family. An agent
allowed to invert its answer after seeing the delay could do better.

Given the observed alignment between cue and answer, define L_i as the
likelihood of this alignment in mode i divided by its mixture probability.
For mixture weights π, the sampled score is one_hot(mode) − π and the
marginal score is π × (L − 1), elementwise. The mirror update instead
adds the observed advantage times (L − 1) to the logits. Its expected
direction, conditional on purchase, is each mode's expected reward
minus the mixture average. This corresponds to exponentiated ascent on
the simplex. The two scaled controls multiply the original logit steps
by 21 to match the initial scale of the mirror step at uniform π.

## Measurements

Single seed 1, 32 independently sampled replicas per condition in one
CUDA run. Each case and method trains separately. Both use minibatches of
64. Evaluation uses the exact expected payoff of each trained policy.
Training uses sampled outcomes. The variance check compares scores on
identical enumerated paths. Training arms have separate random draws.

**Known delay.** Job 927 used 1,024 updates at step size 0.25. At H = 511,
ρ = 0.8, initial buy probability 0.5 and p = 0.99, the exact gradient is
0.00006783. Its single-episode standard deviation drops from 0.79521 to
0.00009888 by marginalizing. The first two learners still stop buying.
Their mean final payoffs were 0.4952 and 0.4951. Endpoint optimization
reached 0.7905 out of 0.8, including from p = 0.5. It also reached
0.7905 on the inverted cue at H = 511 and about 0.495 with an independent
cue where skipping pays 0.5. It failed with H = 1, negative correlation
and p = 0.99, scoring 0.4958. Buying became rare before the learner could
reverse its strong initial preference.

**Unknown delay.** Job 929 used 2,048 updates at step size 0.5, with the
two scaled controls applying a 21-fold larger step to the mixture alone.
The best payoff on the timescale grid is 0.584219. The continuous
family reaches 0.584298. Each column is a separate pair of possible delays
with positive early correlation.

| Mixture update | 8 or 512 | 512 or 32,768 | 8,192 or 524,288 |
|---|---:|---:|---:|
| Sampled mode | 0.50112 | 0.50306 | 0.50149 |
| Marginal | 0.50173 | 0.50303 | 0.49985 |
| Sampled mode × 21 | 0.57657 | 0.57620 | 0.57511 |
| Marginal × 21 | 0.58306 | 0.58306 | 0.58306 |
| Mirror | 0.58306 | 0.58307 | 0.58307 |

The median most probable timescales for the mirror update were 128, 8192
and 131072, the grid optima. With the early/late correlations reversed,
it bought the cue about 1% of the time and scored approximately 0.499
out of 0.5. The rescaled marginal control tied the mirror update here.
The comparison does not establish a unique advantage from mirror ascent.
It also does not test transfer to unseen delays. Both toys sample exact
terminal laws, so the longest delay does not represent half a million
neural network evaluations.

## Reproduce

From the repository root, jobs 927 and 929 ran the benchmarks and jobs
928 and 930 ran the 12 tests. All declared parallel limit 1. Job 929
was retried successfully after correcting a console formatting error.
Results are saved under `runs/Toy__marginal_memory_v*__1__*/results.json`.

```bash
for version in v1 v2; do
    mlq submit --name "toy_marginal_memory_$version" --max-parallel-runs 1 --time-limit 6m \
        --cwd "$PWD" --env OMP_NUM_THREADS=1 --env TORCHINDUCTOR_COMPILE_THREADS=1 -- \
        .venv/bin/python -u -m "scripts.benchmark_marginal_memory_$version"
    mlq submit --name "toy_marginal_memory_tests_$version" --max-parallel-runs 1 --time-limit 3m \
        --cwd "$PWD" --env OMP_NUM_THREADS=1 -- \
        .venv/bin/python -m pytest -q "tests/test_marginal_memory_$version.py"
done
```
