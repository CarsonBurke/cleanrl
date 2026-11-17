# SepClip persistent per-parameter scale v1

Status: rejected for this transplant. The SepClip control stays the default.

HalfCheetah-v4, 8M steps, seed 1, job 16221. Source
`cleanrl/ppo_continuous_action_sepclip_persistent_scale_v1.py`; tests
`tests/test_sepclip_persistent_scale_v1.py` (7 passed, job 16215).

## What changed

One thing: the denominator of the Adam update.

- Control: `theta -= lr * m_hat / (sqrt(v_hat) + eps)`, `v = EMA(g^2)`.
- Variant: `theta -= lr * m_hat / (u + eps)`, `u = max(0.999 * u, |m_hat|)`.

This replaces Adam's scale estimate, and so changes the preconditioning. It adds no second
normalizer. A shadow `v` is logged and never enters the update; a test corrupts it and checks
the update does not move. Actor, critic, objective, observations, batching, clip, lr schedule,
`beta1` and `eps=1e-5` match the control. A test matches the author's `BoundedOptimizer` to
1e-12 relative over 600 steps with heavy-tailed gradients.

Persistence is not what separates the arms. Adam's `v` already survives episode and rollout
boundaries, with a memory of 1000 updates, or 1.6M transitions. The arms differ in the statistic
(decaying peak of the update against RMS of the gradient) and in the hard limit of `lr` per
coordinate per step.

| Reference | Statistic | Signal | Memory | Reset | Here |
|---|---|---|---|---|---|
| streaming-drl `StreamingOptimizer` | decaying peak | `delta * trace` | 0.99995 per env step | trace only, `max_v` persists | not transplanted literally |
| streaming-drl `BoundedOptimizer` | decaying peak | bias-corrected EMA of gradient | 0.999 per update | never | transplanted exactly |
| memorax `stream_ac` `adaptive=True` | RMS, bias-corrected, per env | `delta * z` | 0.999 per update | trace only | not tested: already Adam's statistic, plus an ObGD bound |
| memorax `stream_ac` `adaptive=False` | `v` is updated but unused | | | | not tested: no scale normalization |
| Control Adam | RMS | gradient | 0.999 per update | never | comparator |

Why not `beta=0.99995`: PPO takes 4870 updates here, so it would retain 78% of a peak across the
whole run. The control's critic gradient norm falls from 0.44 to about 0.007 within 40 iterations,
so `u` would stay near its first values and shrink critic steps by up to about 60x for the whole
run. Matching by environment samples instead gives a memory of 12 updates, about one rollout,
which is no longer persistent. `beta=0.999` is the author's batch default and the control's own
memory, so it adds no horizon change.

## Comparators

Same-revision baseline: `sepclip_control_head_619441fc`, job 16257, run 1793586151, the frozen
control script at HEAD 619441fc with a clean `cleanrl/shared`, the variant's revision. Argv and
environment match the variant's except for script and run name. This is the matched comparator.

It reproduced `rtu_rtrl_v1_true_control` (job 15835, run 1793483959) exactly: all 7964 episodic
returns and every `losses/*` and `grad/*` scalar are bit-equal over 8M steps. So commit f4edc193,
which landed between those two runs, changed nothing on this path, and the two runs are one sample.

Supporting checks:
- Source: f4edc193 only adds functions and bindings to `host_kernel.c` and `host_graph.py`.
- Host kernel: the compiled `cleanrl_host_forward` differs between builds with and without that
  commit, but logits and sampled actions hash identically over 65,536 rows of real actors
  (job 16252, `scripts/audit_host_kernel_parity.py`).
- Same-seed prefix: variant and baseline agree bitwise on iteration-1 explained variance (-5.9608307)
  and the first logged episode (-259.00003), then diverge at step 33008, right after the first
  update. Initialization, environments, sampler, normalization and host kernel therefore match
  up to the first update. Past that point the scripts differ only in the optimizer, logging and
  checkpoints, and an independent audit of the diff found no RNG draws in the additions.

`sepclip_microscopy_v12_adam_control` (8454) is not a matched comparator, and earlier versions of
this note were wrong to call it the frozen control script. It is a different file,
`ppo_continuous_action_sepclip_transition_microscopy_v12.py`, matching on defaults, and its returns
are bit-identical to `sepclip_control_8M`, which did use the control script. It differs from the baseline before any
update (first episode -244.005 against -259.000). The audit found 61 earlier runs splitting into
those two first-episode values in alternating blocks of 47, 3, 12 and 38, with the second the only
one since 10-22, and no cause was identified. Treat it as one earlier replicate that gives a rough one-pair noise estimate
of 469 on last 20. The perturbation behind it is still unexplained.

## Results

| Arm | @1M | @2M | @4M | @6M | Last 20 | Last 100 | Mean all episodes |
|---|---|---|---|---|---|---|---|
| same-revision control (bit-equal to true control) | 2457 | 4626 | 6773 | 8309 | 8923 | 8784 | 6062 |
| earlier replicate, v12 | 2910 | 4770 | 6620 | 7669 | 8454 | 8281 | 5889 |
| peak scale | 2201 | 3735 | 4998 | 6043 | 6501 | 6520 | 4580 |

The variant is 27% below the matched control on last 20, and 23% below the earlier replicate. The
matched gap is 2422, about 5x the 469 separating the two control numerics states. It trails at every checkpoint. Its curve is smooth, with last 100
above last 20 by only 19, but still rising slowly when the lr reaches zero.

Learning per second: against the matched control, under similar conditions, the variant took 110 s
to the control's 94 s, with `update` 11 s against 9 s and `env` 69 s against 62 s. It reaches a lower
return in more wall time. Only the 2 s `update` difference is plausibly the optimizer. The rest may be
logging, checkpoints or load, and these are single timings.

Confidence: high that this variant lost to the control on this seed and task, since the comparison
is now same-revision and same-seed, with only the optimizer changed in the learning path. Moderate
that the rule is worse in general: one seed, one task, and a known unexplained numerics perturbation of
about 469 on the control. The gap is 5x that but the estimate comes from one pair. Low on mechanism.

## What the update did

Logged over the run (11-iteration means). "Step" is mean `|delta theta| / lr`.

| | 0.43M | 1.0M | 2.0M | 3.0M | 4.0M | 6.0M | 7.0M |
|---|---|---|---|---|---|---|---|
| Actor step, ours | 0.155 | 0.081 | 0.101 | 0.143 | 0.191 | 0.253 | 0.273 |
| Actor step, Adam on same state | 0.281 | 0.119 | 0.112 | 0.109 | 0.109 | 0.138 | 0.177 |
| Critic step, ours | 0.056 | 0.013 | 0.019 | 0.020 | 0.047 | 0.071 | 0.052 |
| Critic step, Adam on same state | 0.127 | 0.025 | 0.036 | 0.027 | 0.046 | 0.048 | 0.033 |
| Actor update cosine to Adam | 0.90 | 0.89 | 0.87 | 0.90 | 0.91 | 0.95 | 0.95 |
| Critic update cosine to Adam | 0.81 | 0.75 | 0.80 | 0.77 | 0.80 | 0.84 | 0.87 |

Against the matched control: approx KL 0.025 vs 0.016 at 3M, entropy -1.83 vs -3.24 at 3M,
explained variance 0.76 vs 0.86 at 3M and 0.87 vs 0.91 at 4M. Value loss was not worse.

Confirmed by these logs: the statistic changes the scale by phase. Early steps are about half of
Adam's on the same state, and by 4-7M actor steps run up to 1.8x larger. The direction also
differs, cosine 0.75-0.95. Note the "Adam" rows are computed on the variant's trajectory, not on
the control's.

Hypotheses, none isolated:
1. The peak of `m_hat` has no noise floor. A noisy coordinate's `|m_hat|` is small and so is its
   peak, so it still reaches a full-size step, where Adam damps it by `|m_hat| / rms(g)`. Losing
   that signal-to-noise damping fits later actor steps being larger with entropy falling more slowly.
2. Early undersized steps, especially in the critic, delay the rise in returns.

A single lr rescale would not align the arms, because the step ratio runs from about 0.55x to
1.8x over the run. That argues against reading this as a plain lr mismatch, but no lr test was run.

## Limits

One seed each. No same-seed replicate of the variant was run, so its own reproducibility is untested. This tests `BoundedOptimizer`'s rule, not every peak statistic: peak of `|g|`
(AdaMax), and `StreamingOptimizer` itself with its trace, are untested. Hopper and Walker were not
run. No further variant is proposed: a peak of `|g|` would restore the noise floor, but nothing
here shows it would beat Adam, and it is close to AdaMax.

## Artifacts

`runs/HalfCheetah-v4__sepclip_persistent_scale_v1__1__1793583215/` (12 MB of checkpoints):
`config.json`, `source.py` (SHA-256 prefix cda577e81c714630, same as the repo file),
`checkpoints/step_{1015424,2014848,4013696,6012544,7995008}.pt` with learner, optimizer, normalizers,
RNGs and the last rollout. Load with `weights_only=False`. MuJoCo state is not saved, so these support
analysis and update replay, not exact resumption.

## Actual cost

Queue jobs: variant 110 s of training, matched control 94 s, contract tests 18 s, kernel parity 4 s.
Three independent reviews (implementation, assay, comparison) outside the queue.
