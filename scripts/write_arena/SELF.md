# A writer that can change its own update

The environment is the 24-step [delayed sign task](DELAY.md). Each lifetime has 64 offers followed by 24 drain steps. Buying a sign costs 0.30, skipping gives a zero input, and prediction earns 1 − squared error at the due time. The ceiling is 0.70 per offer. All models see a purchased sign or zero, without a key or a position input. The v4 writer additionally sees the previous payoff. Training uses the prediction error provided by this differentiable toy.

## What changes

There is one matrix W per lifetime. The outer optimizer learns its initial value W0. Training differentiates through the entire 88-step lifetime. The inner update is always W ← W + ΔW. No inner Adam state or separately trained writer persists outside W. At evaluation the weights start from W0 again for each independent sequence.

The matrix contains a 48 × 48 transition, an input projection, a bias vector, readout and purchase weights, and coefficients for computing the writes. In v3 it has 55 rows and 50 columns. In v4 it has 57 rows and 50 columns. Each of the first 48 columns in a row holds an ordinary coefficient. The other two hold a mixing coefficient and an update logit. Both of those are writable. The activation functions, the order in which these operations run, and the row roles are architectural choices. There is no arbitrary code generation.

For row i, let w_i be its ordinary coefficients and h the current bias row. In v3 and v4 the update computes

    features_i = w_i + mix_i h
    proposal_i = tanh(features_i @ matrix(W) + inputs(W, observation))
    rate_i = sigmoid(logit_i)
    Δw_i = rate_i (proposal_i[:48] − w_i)
    Δmix_i = rate_i proposal_i[48]
    Δlogit_i = rate_i proposal_i[49]

The matrix used in that computation is itself assembled from writable rows. This permits dense changes to the transition in one step. The ordinary coefficients interpolate toward bounded targets. Initial logits favor faster bias writes than other writes. Those choices supply structure and leave the network free to change every coefficient. The bias can act as a conventional recurrent state, which motivates the evaluation interventions.

## Training and interpretation

The purchase action is sampled from the current matrix before revealing a sign. Each prediction uses the matrix after that step's write. The outer loss uses differentiable prediction error and a score gradient for buying. The baseline subtracts returns from other independent lanes. The v4 value head is part of the matrix and predicts the discounted sum with discount one. Its TD errors telescope because the terminal value is zero.

    δ_t = r_t + V(W_next) − V(W_t)
    sum of δ from t through termination = realized return from t − V(W_t)

The policy gradient treats the credit as detached. A separate regression term trains the value prediction on settled targets. The writer still receives full BPTT. This experiment tests whether useful self-modification can be learned under the full-gradient reference. It leaves open whether a cheap Bellman derivative approximation can replace BPTT in this nonlinear model.

CUDA, seed 1, 1,200 updates of 128 lifetimes each. Scores are final greedy policy results on 1,024 held-out lifetimes. The earlier linear reference used a different architecture, a separate acquisition estimator, and a larger training batch. It is a useful scale reference and does not isolate the causal effect of writable dynamics.

## Initial experiments

| Version | Net reward | Mechanism |
|---|---:|---|
| v1 | .1285 | Additive residual updates to all rows |
| v2 | −.0002 | Interpolate both weights and logits toward tanh targets |
| v3 | .6476 | Separate writable outputs for additive logit and mixing changes |

In v2 the initial fast bias logit is 5. The first write replaces over 99% of that logit with a value in [−1,1], destroying the initial fast timescale. The v3 architecture removes this coupling. Initialization and controller parameterization also change, so the comparison alone cannot establish why v2 failed.

For v3, freezing the first 48 rows reduced net reward to .6070. Allowing only the bias row to change gave .6135 and freezing all writes gave −.3000. All four bought every offer. These interventions hold training fixed, so they measure the fitted model's dependence on self-modification. A separately trained fixed-transition agent might do better.

## Which writes carry information?

Job 971 intervened on v3 during 2,048 additional lifetimes. Every one of the 2,750 coordinates changed in floating point on at least one step in at least one lane. The average Euclidean change in the next bias update when restoring just the dynamics rows at fixed experience was .01368. This includes the bias row's two control scalars. Neither measurement establishes that every coordinate is necessary.

| Intervention | Net score | Change from intact |
|---|---:|---:|
| Intact | .647752 | 0 |
| Hold dynamics rows at initialization | .607965 | −.039787 |
| Replace dynamics rows with another lifetime's rows at the same time | .647761 | +.000010 |
| Replace dynamics rows with their across-lifetime mean at the same time | .647762 | +.000010 |
| Replace all rows except the bias with another lifetime's rows | .610818 | −.036934 |

The swap always takes values from a separate, unmodified rollout. Replacing the dynamics rows includes their mix and update logits. The negligible swap effect and substantial freeze effect indicate a shared time-dependent transformation. Freezing alone would have overstated the evidence for learning an experience-specific transition. Some trajectory-specific dependence exists beyond the bias row. The last intervention replaces input, readout, purchase, offset and controller rows together, including the readout used for that very prediction. It cannot locate the dependence more precisely.

The single-row donor test in job 977 isolated the largest effect. Substituting the MIX row alone reduced v3 to .608835. Substituting RATE alone gave .647736. MIX computes changes to each row's mixing coefficient. The bias has its own mixing coefficient, so changes in MIX can alter how much of that bias is fed back into the next update. The measured loss includes interactions with all the other rows. It is evidence of dependence on the writer's trajectory rather than evidence that a retrained agent must use this mechanism.

## Feedback and numerical stability

The v4 run gave −.1810 with no detectable improvement from steps 400 through 1,200. On a fresh batch its checkpoint produced a gradient norm of 1.205 × 10²⁴ when accumulated in float64. Detaching only the previous reward at the same checkpoint in v5 left the forward outputs unchanged and gave 1.224 × 10²⁴. The standard float32 norm overflowed when squaring these gradients, causing a zero clipping factor for finite gradients. The v5 run stopped on a nonfinite norm. The v6 control keeps the v4 model and calculates the clipping multiplier in float64. It changes the outer trainer alone.

All jobs used mlq with parallel limit one. Job 965 failed during the graph-enabled attempt with signal 11. Jobs 966, 967 and 969 ran v1 through v3 with ordinary CUDA execution. Job 971 ran donor interventions, 972 ran v4, 973 passed four tests, 976 ran v5, 977 ran the row and gradient diagnostics, and 978 ran v6.

From the repository root, replace self_v3 with the appropriate version to rerun.

```bash
mlq submit --name toy_self_v3_d24 --max-parallel-runs 1 --time-limit 6m \
  --cwd "$PWD" --env OMP_NUM_THREADS=1 -- \
  .venv/bin/python -u -m scripts.write_arena.self_v3 --delay 24
mlq submit --name toy_self_tests --max-parallel-runs 1 --time-limit 2m \
  --cwd "$PWD" --env OMP_NUM_THREADS=1 -- \
  .venv/bin/python -m pytest -q tests/test_self_writable.py
```

The self_intervention module takes the path to a v3 start.pt. The self_diagnosis module takes the v3 and v4 run directories, respectively. All three model versions used in the diagnostics have separate versioned files to preserve their executed definitions.

With the corrected norm, v6 completed with finite checkpoint norms and a final score of −.0000702. It skipped every offer in greedy evaluation. Resolving the numerical issue did not recover useful learning. The .6476 result belongs to v3, which uses full BPTT and settled purchases without an online payoff input or a learned value head.
