# SepClip centered activation v1

HalfCheetah-v4, 8M steps, seed 1, identical hyperparameters. Job 15827 against the
existing control `sepclip_microscopy_v12_adam_control`, whose return curve matches
`sepclip_control_8M` and `sepclip_mechanisms_adam_reference`.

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
by stage, removed energy is 0.011-0.040 against a 1/43 = 0.023 width floor, and
neuron-mean RMS exceeds |bias| by 3-30x in the larger cases, so the paper's uniform
mean assumption fails.

Limitations: one seed and no chaos floor, and no replay proving the current plumbing
reproduces the control. The mechanism behind the loss is not established. Timing is
not comparable because env time alone was 3.9x the control's under different load.
