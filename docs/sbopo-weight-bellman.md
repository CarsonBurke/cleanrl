# Weight Bellman v1

The experiment compares sampled critic readouts with their conditional posterior means. Both use one conditioned actor, identical initial prior draws, the same staggered warmup and initial rollout, and the same update counts. The mean control zeros the conditioning after that rollout. No lane has a separate policy objective.

## What is inferred

A TD7-style auxiliary loss trains the critic features and supplies an empirical TD RMS, σ. Each refit freezes those features, including the normalization snapshot, over the eight-rollout window. For each twin separately, φ contains 256 hidden activations and a bias feature. The previous actor for draw k supplies the successor action. With terminal discount zero and time limits bootstrapped, the regression is

    Dₖ = φ(s,a) − discount · φ(s′, πₖ(s′))
    r = Dₖ wₖ + ε
    λ = σ² / τ²
    Aₖ = Dₖᵀ Dₖ + λI
    wₖ = solve(Aₖ, Dₖᵀ(r + σzₖ) + λτuₖ)

Here τ defaults to 1/16. The independent standard Gaussian inputs u and z index readout coefficients and replay rows respectively. Each row retains its perturbation until eviction. Refit from the current window once, so optimization passes do not multiply the evidence. The conditional mean uses zero perturbations. For fixed design independent of the random inputs, the covariance is σ² Aₖ⁻¹ because the randomized right side has covariance σ² Aₖ.

The actor maximizes the smaller of the two sampled readouts. Its conditioning preserves slope differences and the relative twin bias. A shared offset to both twins cannot change the maximizing action. The same readout weights occur on both sides of each linear constraint. The auxiliary TD loss separately uses target networks.

## Interpretation

The fit evaluates a lagged policy. The actor update approximates policy improvement. Neither step establishes a fixed point of the optimal Bellman operator. The actor and features depend on past draws, replay is temporally correlated, and the empirical TD scale includes approximation error. In stochastic environments successor features can correlate with the regression error. The Gaussian calculation describes a conditional model with these limitations.

Use matched-step training returns as the primary comparison. Action disagreement measures cross-draw standard deviation on identical observations. Own-draw gain averages the difference between scoring each action with its matching draw and scoring it with all draws. Positive gain indicates preference matching within the learned model. It cannot establish improved environment return or posterior calibration.

## HalfCheetah comparison

Jobs 816 and 817 use seed 1, 16 environments, two physics threads, an 8M-step budget and a parallelism limit of three. Job 817 sets `--no-sample-weights`. The seven contracts in `tests/test_sbopo_weight_bellman_v1.py` passed in job 820, including the host mirror and captured GPU replay after four readout replacements.

```bash
.venv/bin/python scripts/score_runs.py sbopo_weight_bellman_v1 --at 500k,1M,2M
.venv/bin/python scripts/compare_sbopo_runs.py sbopo_weight_bellman_v1_sampled sbopo_weight_bellman_v1_mean --at 1M
```
