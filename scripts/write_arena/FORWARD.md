# Forward credit through a nonlinear self-writing matrix

## What is exact and what is compressed?

The [rotation writer](rotation_v1.py) updates every entry of a 55 × 50 matrix W. Its first 48 rows contain a dense transformation. The fast bias row contains 48 recurrent coefficients, an angle and an update logit. Remaining rows implement reading, buying and writing. These roles and the separation of initial update rates are architectural assumptions.

A full real-time derivative of W with respect to W0 has 2,750² entries per trajectory. The [forward trace](forward_v1.py) keeps the 50 rows corresponding to the fast bias, with all 2,750 input columns. It uses the identity for the other rows' derivatives. This approximates a change in a slow coefficient by its initial perturbation. The actual coefficient continues to change at every step.

    S = derivative of current fast row with respect to W0
    A = local derivative of next fast row with respect to current fast row
    B = direct derivative of next fast row with respect to current slow rows
    S_next = A S + B

B is embedded in the corresponding columns of W0. Both local derivatives are evaluated analytically at the actual current weights. The approximation omits feedback paths through changes in the slow rows. Even after many steps the trace has 137,500 float32 entries per lane, 55 times fewer than the dense derivative. At batch size 128 this is about 67 MiB for S alone. The trace remains large and the update requires matrix multiplication each step. This does not establish a speed advantage over BPTT.

## Action credit

Training maximizes actual reward, so for gradient descent the trace accumulates derivatives of negative log probabilities. For each new purchase decision, add (buy_probability − action) times the logit derivative to the eligibility. Multiply the accumulated eligibility by the current reward centered using other independent lanes. Reordering the sum is equivalent to using the return from each decision onward. Prediction derivatives add the pathwise derivative of squared error. The toy supplies the true error when a prediction is scored. A black-box reward environment would need another way to estimate that derivative.

The model samples purchases, and the environment supplies random signs. No weight perturbation or alternative action trajectory is sampled for the derivative calculation. The forced-purchase audit fixes every action to isolate write credit. The sampled audit includes the policy term. Both compare paired data against BPTT.

## Audit on the existing full-BPTT checkpoint

Four batches of 128 lifetimes per condition, same observations and action draws for both estimators. Mean error is the relative L2 difference between the paired empirical mean gradients. Lane cosine averages individual paired gradient cosines. The short control resets the sensitivity to identity at eight-step boundaries, keeping the same forward state and full purchase eligibility.

| Checkpoint and purchases | Trace mean cosine | Mean error | Lane cosine | Eight-step mean cosine |
|---|---:|---:|---:|---:|
| Initial, forced | .99960 | .0296 | .99959 | .524 |
| Initial, sampled | .99957 | .0311 | .99960 | .628 |
| Trained, forced | .99785 | .0826 | .99784 | .312 |
| Trained, sampled | .99786 | .0818 | .99781 | .307 |

In the last condition variance was 1.081 times the full estimator's variance. Compression improves temporal reach over truncation. It does not by itself remove action or outcome noise.

## Separately tested continuation approximation

[Forward tail](forward_tail.py) computes sampled eight-step blocks with the compressed trace. For each block it adds the next predicted negative-return gradient pulled back through the sensitivity, plus the accumulated negative-log-probability derivative times the next predicted return. It fits the same boundary regressions as the [earlier audit](CREDIT.md) with independent held-out trajectories. BPTT supplies only the comparison. The multi-block fits use stored data. They are offline diagnostics, outside the training loop.

| Checkpoint | Mean cosine | Relative error | Within-history variance / full | Cosine after removing common direction |
|---|---:|---:|---:|---:|
| Initial | .943 | .338 | .034 | .802 |
| Full BPTT | .994 | .121 | .071 | .871 |
| Constant-rate forward fit | .999 | .141 | .088 | .752 |
| Annealed forward fit | −.083 | 4.714 | .011 | .388 |

The annealed model is the most important exception. Job 1117 repeated the fitted Bellman audit with exact eight-write BPTT inside each block. Cosine remained −.082 with relative error 4.568. The squared conditional signal divided by variance was only .01185. Low estimator variance masked large bias. This failure persists with exact block derivatives. The full trace audit at W0 compares paired sample gradients and the continuation audit at W8 compares means conditional on prefixes. Their cosines refer to different questions.

At the constant-rate forward checkpoint the history-specific relative error was .673. The common direction hides substantial conditional error. A biased gradient predictor with lower variance is not automatically a better training rule.

## Training results

The forward trainers execute under torch.no_grad(). Adam consumes the manually assembled trace gradient after each batch of 128 whole lifetimes. The outer parameter is the starting matrix W0. Within the lifetime only the model changes W. Both forward runs trained from scratch for 1,200 updates on seed 1 with identical inputs. The first uses the original constant learning rate of .002. In the second the rate follows a cosine down to zero after update 400. The BPTT comparison uses the earlier constant-rate checkpoint. The schedule was chosen after observing the constant-rate run.

| Final model | Fresh net reward | First 64 on stream | Last 64 on stream |
|---|---:|---:|---:|
| BPTT | .68251 | .68069 | −.29845 |
| Constant-rate forward | .61852 | .61511 | −.29809 |
| Annealed forward | .68407 | .68198 | −.30082 |

The [paired evaluation](forward_check.py) uses 8,192 fresh 64-offer lifetimes. The expected optimum is .70. For these fits the annealed model's difference from BPTT was +.00156 with paired evaluation SE .000048. Training variance is unknown. This comparison cannot attribute the difference to the gradient method. The long test uses 512 lanes with 1,024 offers, no resets, and extra offers while scoring the last 24 predictions. All three fail on the extended stream.

In the final annealed checkpoint, sampled mean gradient cosine was .99926, relative error .0721 and individual-trajectory cosine .99735. The eight-step control's mean cosine was .0696. The streaming trace's variance was 1.073 times BPTT. With purchases forced, its mean cosine was .99942. The constant-rate forward fit maintained .99951 mean cosine even as performance fell between updates 800 and 1,200. The outer optimization and the credit approximation are distinct issues.

## Reproduction

All jobs ran at mlq limit one. 1107 ran the original gradient audit. 1108 trained the constant-rate fit. 1109 exposed mixed float32 action labels in the double-precision reference, corrected by casting labels to the input dtype. 1110 evaluated the fitted tail. 1111 evaluated the constant-rate stream. 1112 passed six tests, including a one-write Jacobian and an exact slow-identity control. 1113 audited intermediate checkpoints. 1114 trained the annealed fit and 1115 performed the paired comparison. 1116 evaluated the annealed fit's continuation.

```bash
mlq submit --name toy_train_forward_v2 --max-parallel-runs 1 --time-limit 6m \
  --cwd "$PWD" --env OMP_NUM_THREADS=1 -- .venv/bin/python -u -m scripts.write_arena.train_forward_v2
mlq submit --name toy_forward_checks --max-parallel-runs 1 --time-limit 2m \
  --cwd "$PWD" --env OMP_NUM_THREADS=1 -- .venv/bin/python -m pytest -q \
  tests/test_write_forward.py tests/test_write_rethink.py tests/test_write_credit.py
```

The forward_v1 and forward_tail modules accept a rotation checkpoint. The forward_check module takes checkpoint paths in comparison order, with the first used as reference. The trained forward checkpoints are named step_1200.pt in the respective run directories.
