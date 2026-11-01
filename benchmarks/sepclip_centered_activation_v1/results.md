# SepClip centered activation v1

Status: rejected. The established SepClip control stays the default.

HalfCheetah-v4, 8M steps, seed 1, identical hyperparameters. Job 15827 against the
existing control `sepclip_microscopy_v12_adam_control`, whose return curve matches
`sepclip_control_8M` and `sepclip_mechanisms_adam_reference`.

Correction: the closest comparator is `rtu_rtrl_v1_true_control` (run 1793483959), run
minutes before the variant on current code. Its last-20 return is 8923, so the deficit is
21.1%, not the 16.7% against 8454 in the table below. This also disproves the earlier
assumption that shared-code changes left the control's trajectory intact: same settings and
seed moved it by 469, for a cause not yet identified. That gap is one rough sample of
numerics-driven variation. The variant's deficit is 3-4x larger, which supports the
rejection but is not a calibrated noise floor.

| Arm | @1M | @2M | @4M | @6M | @8M | Last 20 | Last 100 |
|---|---|---|---|---|---|---|---|
| Control | 2910 | 4770 | 6620 | 7669 | 8399 | 8454 | 8281 |
| Eq. 9 shift | 2351 | 4251 | 5391 | 6049 | 7085 | 7040 | 6924 |

Verdict: rejected for this control. The variant trailed at every checkpoint from 500k,
so the paper's early-loss, late-gain reversal did not appear. Largest drawdown of the
20-episode mean was 1007 against 886.

Sharpness did not fall across runs. At the end of training the variant's unshifted
down-layer proxy was 24.0 (actor first) and 122 (critic second), against 5.9 and 67 for
the control's 8M snapshot. Removing the mean within a frozen state lowers it by only a
few percent.

Control audit (`control_bias_audit.json`): |bias|/RMS is at most 0.17, its sign varies
by stage, removed energy is 0.011-0.040 against a 1/43 = 0.023 i.i.d. reference, and
neuron-mean RMS exceeds |bias| by 3-30x in the larger cases, so the uniform-mean
assumption of the paper's proof fails. That does not refute Eq. 9, which needs no such
assumption.

Limitations: one seed and no calibrated noise floor. The mechanism behind the loss is not
established. Timing is not comparable because env time alone was 3.9x the control's under
different load.

## Frozen-state discriminator

Job 15888, `scripts/audit_sepclip_centering_discriminator.py`, output
`centering_discriminator.json`. On the control's 4M and 8M snapshots, each arm removes one
direction from the SiTU product: all-ones (Eq. 9), or a random unit direction per branch
(8 same-rank nulls). The decision rules are in the script docstring and were fixed before
the run. Checks: the ones arm matches the shipped variant to 1e-5, and replaying the control
update reproduces the saved model (error 2e-4 on a 1e-2 step at 4M, 2e-7 on 1e-4 at 8M).

| Readout, ones (random range) | 4M | 8M |
|---|---|---|
| Policy KL from control | 0.78 (0.22-1.13) | 1.63 (0.40-3.15) |
| Value shift / returns std | 0.108 (0.133-0.589) | 0.115 (0.138-0.611) |
| Value loss reduction, one update | 0.070 (0.050-0.579) | 0.027 (0.0002-0.230) |
| Gain per sqrt KL, one update | invalid | 0.0059 (0.0044-0.0067) |
| Actor gradient cosine to control | 0.45 (0.34-0.77) | -0.20 (0.03-0.73) |

Outcome under the fixed rules: on update efficiency, all-ones sits inside the random range,
so control states show no all-ones-specific cause. The follow-up ablation was not triggered.

What this settles about the proposed mechanisms, on control states only:
- Normalization blow-up is not supported. Eq. 9 changes branch direction by cosine at least
  0.987, and the 1st-percentile projected norm stays above 2.3 against medians near 5.
- Inert-DC drift is small. The DC share of the one-update down-matrix change is 0.4-3.4%, and
  usually lower than the control's 1.1-4.7%, so Adam's coordinate scaling is not a large
  effect over one update.
- The change is sensitive and sits in the actor's first stage. Shifting only that stage
  accounts for nearly all the policy KL (0.71 of 0.78, 1.62 of 1.63); the second stage gives
  0.04-0.07. A random direction has a similar effect, so this is high policy sensitivity to
  small rotations rather than something special about all-ones.

What it does not settle:
- These are states the control reached. No variant checkpoints exist, so a deficit that only
  arises along the variant's own trajectory is invisible here.
- The 4M actor efficiency is invalid. The arm's starting policy has moved away from the
  actions in the batch, and off-support ratios explode (ones KL about 1e6). The 8M update
  has a learning rate near zero, so its readouts are small.
- The 8M actor gradient cosine is outside the random range, but it reflects a shifted policy
  being pulled back towards its data, and it is one point. It was not a decision readout.
- Actor-only and critic-only effects on returns are untested, because this measures one
  update, not learning.

Decision: stop here. No further training, because no readout points to a fixable cause or an
upside.
