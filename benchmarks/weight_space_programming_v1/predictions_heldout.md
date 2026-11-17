# Held-out predictions (written before the held-out jobs ran)

Selection was made on dev only (rounds 1-3). Held-out seeds 50000-51999 (2 blocks of
1000 episodes), never used for selection. mpc fits on the trainer's 8M rollout batch.

Primary: mpc:5 under the benchmark protocol (sampled Beta actions).
- sample: +800..+1000 vs control; fail rate (<5000) not above control's.
- mode: within about -120..+20 of control (dev -86).
- mean: about +100..+170 (dev +150).
Secondary: zscale:3 (12 scalars): sample +650..+800; mode -100..-250; more fails than mpc:5.
Neutral controls gain_jitter:0.2:1 and random_head:3:2: |sample delta| < 300.

Generalization test (4M snapshot of the same run, its own norm stats and rollout batch,
same recipes, no re-tuning): the 4M policy is noisier, so the sample-vs-mode gap is
larger and both edits should gain more in absolute terms; mpc:5 > zscale:3 in sample.
Falsifier: either edit losing at 4M under sampling.

# Confirmation split (seeds 200000+, written before running; NOT RUN: cancelled by coordinator 2026-11-02 as low-information, jobs 16610/16611 and 16676/16677)

Post-hoc observation from held-out (unpaired): mpc:5 under the Beta-mean rule beat the
control's best deterministic rule (mode) by +48 (8M) and +115 (4M). Hypothesis: the
deterministic optimum lies between the original mean and mode (mpc:5's mean is
(A + 0.2)/(A + B + 0.4) in softplus units, a slightly de-saturated mode; dev zscale:0.75
mode +58 points the same way). Test, paired on identical seeds:
- 8M: mpc:5[mean] - control[mode] = +20..+100, 95% CI above 0.
- 4M: mpc:5[mean] - control[mode] = +50..+180, 95% CI above 0.
Falsifier: either CI including 0 or negative.
