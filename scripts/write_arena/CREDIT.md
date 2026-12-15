# How much delayed credit survives a short backward pass?

The [self-writing v3 model](SELF.md) changes all 2,750 coordinates. This experiment freezes its trained initialization, samples eight steps, and asks for the expected gradient of negative remaining reward with respect to that entire updated matrix. A second condition starts from the untrained initialization. No writer parameters are optimized during this audit. The original v3 fit used outer Adam and BPTT.

## Design

Each cohort has 16 independently drawn histories, each with 512 independently sampled continuations. Unobserved skipped signs in the prefix are resampled across continuations. The target is conditional on the visible history. Predictions first earn rewards at step 25. At the chosen boundary there are 80 steps left and the next eight offer no prediction feedback. Buying has a known immediate cost.

The full reference differentiates through every nonlinear write, adding the purchase score gradient with realized suffix return minus an independently estimated time baseline. It averages out unobserved independent skipped signs. If x is the observed sign or zero and z the prediction, expected gross reward conditional on those observations is 2xz − z². This integration is valid because the v3 writer receives no reward input. It reduced variance by about 13% on the first trained cohort relative to using sampled hidden signs.

A backward regression fits the expected return and the derivative of negative return at each eight-step boundary. Each target combines an eight-step exact gradient with the next fitted continuation pulled back through the eight writes. The regression uses linear and quadratic features of the bias row to predict all 2,750 derivatives. The 4,096 fitting histories are independent of the audit data. Adjacent regressions reuse the fitting histories. Values and derivatives have separate outputs. They need not be consistent with a single scalar potential.

## Myopia and noise

Job 1000, trained writer. Alignment is the cosine of the concatenated per-history sample means against full BPTT. Relative error is their L2 difference divided by the reference norm. Variance is the sum of coordinate variances within histories, averaged over histories and normalized to the full reference.

| Estimator | Alignment | Relative error | Variance |
|---|---:|---:|---:|
| Eight steps | .045 | 1.000 | <.001 |
| Eight steps with continuation | .901 | .572 | .123 |
| 24 steps | .359 | .979 | .003 |
| 24 steps with continuation | .910 | .573 | .305 |
| 40 steps | .905 | .818 | .055 |
| 40 steps with continuation | .935 | .526 | .435 |

The untrained case was unstable. In three further cohorts the largest single trajectory accounted for 73% to almost 100% of squared gradient mass. The variance-corrected signal estimate fluctuated around zero. The uncalibrated bootstrap amplified outliers. Gradient alignment at initialization was unresolved. The trained reference had estimated squared signal divided by noise variance around .31, or an RMS signal-to-noise ratio around .56 per trajectory.

## Correcting the bias

Let F be the full sample gradient, B a cheap estimate, p a strictly positive probability computed before choosing the audit, and I the Bernoulli audit indicator. Use

    corrected = B + I (F − B) / p

Its expected value over the coin is F for every trajectory. The additional trace variance is the expectation of (1/p − 1) × ||F − B||². This includes all residual noise even when the expected gradients agree. A constant p of 1/8 with the eight-step bootstrap raised variance to 7.72 times full BPTT in job 1000. Even the optimistic backward-step cost ratio of 17/80 left the variance times work ratio at 1.64.

The follow-ups fit log residual norm from forward statistics of predictions, actions, rewards, bias activations and write controls. Selection probabilities are proportional to predicted residual norm with a 1% floor, capped at one and scaled to the budget. The test trajectories never supply their gradients to this predictor. The comparison includes setting B to zero, which spends the entire backward budget on selected complete trajectories.

Job 1004, mean of three cohorts. A ratio below one uses less backward work at equal expected squared sampling error. These are analytic variance estimates over audit coins with empirical trajectory moments. The cohorts are reused across the selection studies.

| Predictor before correction | 17 backward steps on average | 44 backward steps on average |
|---|---:|---:|
| Zero, selection alone | .638 | .695 |
| Bellman regression at the current boundary | .671 | .747 |
| Direct fit to 1,024 exact sample gradients | .677 | .756 |
| Eight steps and Bellman continuation | 1.120 | .799 |

The regression models were calibrated on separate trajectories. At inference the zero and regression-only controls need no backward pass on unselected trajectories. The cost for the eight-step method assumes one combined weighted backward pass per selected trajectory. The actual comparison computes full gradients for everyone to measure estimator errors.

## Timing

Job 1006 actually replayed only selected lanes. Both arms performed a tape-free rollout followed by replay. Selected gradients agreed with their full-batch counterparts. Order rotated across cohorts. Mean times include rollout, selection and replay. The roughly 0.99 s setup cost is excluded. This is a frozen-checkpoint comparison against full replay. A fused trainer or a trainer retaining its original forward graph can have different costs.

| Target replay fraction | Seconds per cohort | Variance relative to full | Variance × time relative to full |
|---|---:|---:|---:|
| 100% | 1.680 | 1.00 | 1.000 |
| 55% | 1.161 | 1.26 | .873 |
| 21.25% | .707 | 3.00 | 1.262 |

The 55% policy won on all three cohorts before setup cost. Recalibration frequency under a changing writer remains unknown. There is no measured training-return gain.

## Reproduction

All CUDA jobs used seed 1 and mlq limit one. Job 998 stopped when a negative finite-sample estimate of squared signal produced a nonfinite SNR. Version 2 reports the signed estimate and fixes the unseen prefix and baseline sampling. Use modules credit_v2, credit_v3, credit_v4 and credit_timing for jobs 1000, 1003, 1004 and 1006 respectively. Job 1005 passed the six credit and self-writer checks.

```bash
mlq submit --name toy_credit_v4 --max-parallel-runs 1 --time-limit 6m --cwd "$PWD" \
  --env OMP_NUM_THREADS=1 -- .venv/bin/python -u -m scripts.write_arena.credit_v4 \
  runs/Toy__self_v3_d24__1__1797045157/start.pt
mlq submit --name toy_credit_tests --max-parallel-runs 1 --time-limit 2m --cwd "$PWD" \
  --env OMP_NUM_THREADS=1 -- .venv/bin/python -m pytest -q \
  tests/test_write_credit.py tests/test_self_writable.py
```
