# Natural-score credit for the self-reading explorers

Keep v4's conditional post-update-return objective, architecture, latent
sampling, inner PPO, interaction protocol and seed. Correct the outer update
geometry. The objective and original protocol are described in
`docs/sepclip-learning-aware-v4.md`.

## Why change the outer update

V4's raw score gradients were heavily clipped. A Gaussian-quadrature null
test found a nonzero expected scale gradient when feedback was independent
of the sampled latent. Positive constant feedback spuriously reduced
variance. Raw score unbiasedness did not survive the optimizer path.

A constant score-unit correction is preserved as the unrun v5 candidate.
It suppresses clipping but leaves Adam's coordinate normalization. For the
first update under positive constant feedback with negligible Adam epsilon, the scale score has
`E[sign(epsilon^2 - 1)] ≈ -0.365`, despite its zero mean. V6 uses a
sample-independent natural-gradient preconditioner and plain SGD for the
outer parameters. Inner PPO retains its original Adam and clipping.

## Current-context Gaussian natural gradient

For fixed saved learner context and current explorer parameters:

```text
functional_parameters = [mu, log_sigma]
J = d(functional_parameters) / d(explorer_parameters)
advantage = (fresh_return - pre-sampling_baseline) / horizon
epsilon = (sampled_latent - mu) / sigma
desired_descent = -advantage * [(sampled_latent - mu),
                               0.5 * (epsilon^2 - 1)]
parameter_gradient = J.T * solve(J * J.T, desired_descent)
```

The full Jacobian includes the explorer reading its own parameters. The
linear solve is only eight by eight for four latent dimensions. Its
preconditioner depends on context and current parameters, not on the sampled
latent or return. It lifts the Gaussian natural direction into the minimum
norm parameter direction. This is the Fisher geometry at the current
context, not an average over the learning-state distribution.

Outer SGD uses an initial functional learning rate of 0.1, annealed with the
same interaction fraction. This gives mean-coordinate steps of about 0.005
for advantage 0.05 and unit standardized noise. The 0.5 outer clipping budget
remains; it should activate rarely in these units. Tests must include its
actual null-feedback effect rather than checking only the raw estimator.

Finite parameter steps through the self-reading network can have nonlinear
effects. The zero-expectation claim concerns the local update. This version
does not claim the optimizer artifact explains all of v4's return deficit.

## Runs and persistence

Compare learned explorers using current versus initial body-weight context.
Do not restart the cancelled v4 comparisons. The existing frozen-explorer
data is a partial reference only. Both v6 runs request 8M interactions,
including all assessment and warmup, seed 1, priority 100 and maximum
concurrency 1 through `mlq`. The base SepClip control is not rerun.

The v6 source is
`cleanrl/weight_aware/ppo_continuous_action_sepclip_learning_aware_natural_score_v6.py`.
Round-boundary checkpoints and meta histories are saved periodically and
published atomically so culling preserves the preceding complete artifact.

| Job | Purpose | Priority | Maximum concurrent jobs |
|---|---|---:|---:|
| 19373 | v4 clipped-score quadrature audit | 100 | 1 |
| 19377 | v6 CUDA contracts | 100 | 1 |
| 19378 | Natural-score update, current learner weights | 100 | 1 |
| 19379 | Natural-score update, initial learner-weight context | 100 | 1 |

The quadrature audit succeeded. Contracts depend on that audit, and both
training jobs depend on the contracts. V5's scalar-unit candidate was not
submitted; it remains a preserved comparison of the simpler correction.

All five v6 CUDA contracts passed in 21.32 seconds. They check exact v4
initialization/inner-update parity, full self-reading Jacobians, minimum-norm
lift identities, clipped null-feedback quadrature, analytic useful-reward
credit, compiled natural gradients and isolated SGD updates, and atomic
checkpoint publication. Independent source review found no blocking issue.

## Observed results

Both corrected runs were culled for sustained underperformance under the
existing reference rules. Current context logged assessment returns through
5,504,896 transitions; initial context through 6,249,728. They did not
complete their requested 8M budgets. Periodic checkpoints and histories
were preserved in both run directories.

Matched-step assessment returns:

| Arm | 3M | 4M |
|---|---:|---:|
| Existing SepClip reference | 5934 | 6773 |
| V4 current-context meta | 4492 | 5342 |
| V6 current-context meta | 4547 | 5008 |
| V6 initial-context meta | 4440 | 4884 |

These are single-seed observations. At 3M each method's window contains 48
episodes from three assessment batches. Episode intervals do not measure
variation across trained seeds. No reliable benefit from current learner
weights, and no benchmark gain over the reference, has been demonstrated.

The optimizer correction did work numerically. Neither actor nor critic
outer gradient exceeded 0.5 in either v6 run. Current-context maximum norms
were 0.151/0.179; initial-context maxima were 0.170/0.177. All recorded
solver status codes were zero. Lift residuals remained below 1.5e-15.
This removes the observed clipping artifact, but it did not produce a
benchmark improvement. Clipping therefore cannot be treated as an
established explanation of v4's return deficit.

The conditional one-update objective is now implemented and validated.
Whether a scalar return after one probe update supplies useful enough
credit to learn functional weight introspection remains unresolved. This
version supplies only a few hundred global feedback observations and
restricts choices to four persistent perturbation directions per network.
Those are limitations to test, not diagnosed causes of the deficit.

Reduced TensorBoard statistics and run provenance are stored in
`benchmarks/sepclip_learning_aware_v6/results.json`.
