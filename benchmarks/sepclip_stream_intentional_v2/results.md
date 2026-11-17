# SepClip Stream Intentional v2, HalfCheetah-v4, seed 1

One learning curve across four segments, same rule throughout. Training return is flat from 11M to 14M (+3 +- 117 per million) and trails the control at 8M, but the policy underneath is still improving: exploration noise is hiding about 1300 of return. Don't run a c4 of this rule; fix the noise first.

| Job | Segment | Resume | End step |
|---|---|---|---|
| 16374 | v1 | fresh | 2.844M |
| 16385 | v2_c1 | v1 boundary (new episode) | 7.304M |
| 16432 | v2_c2 | exact | 10.579M |
| 16454 | v2_c3 | exact | about 13.98M |

Latest checkpoint: `runs/HalfCheetah-v4__sepclip_stream_intentional_v2_c3__1__1793647489/final_state.pt`.

## Score

Trailing-20 at matched steps, against `rtuaudit_A_off` (16 envs, a different update regime):

| Step | Intentional | Control |
|---|---|---|
| 1M | 3035 | 2457 |
| 2M | 4455 | 4626 |
| 5M | 6893 | 7787 |
| 7M | 8340 | 8429 |
| 8M | 8438 | about 8915 |

Mean return per million steps after 8M:

| Million | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|
| Mean | 8382 | 8799 | 8845-9081 (split across c2 and c3) | 9149 | 9275 | 9155 |

Last 100 episodes at 13.98M: mean 9288, best single episode in c3 10540. Episode p10 was 8558-8996 across the 10M-12M bins, then 7450 for 13M, so low-return episodes became more common at the end. One seed, so none of these gaps is significant on its own.

## Cost per step

Profile with exclusive GPU access (16455, from c2's checkpoint), p50:

| Graph prefix | Cumulative us | Kernels |
|---|---|---|
| Copy only | 4.8 | 0 |
| TD forward | 18.4 | 12 |
| VJP | 46.7 | 42 |
| Plan | 65.3 | 50 |
| Commit | 79.2 | 66 |
| Retract | 82.6 | 66 |
| Two forwards | 111.5 | 91 |
| Metric row | 124.5 | 97 |
| Whole captured step | 129.0 | not recorded |

The whole loop took 207-216 us per step on average (p50 about 170), of which env is about 26 and sync 124. No single phase dominates, at about 1.3 us per kernel. Dropping the metric row would save about 6% of the loop, and removing a quarter of the kernels perhaps 15%. Neither changes the score at a fixed step budget, so the trainer stays as it is.

Under load the same graph gives very different numbers: 16433 ran beside c2 and saw an empty graph at p50 251 us against 4.8 here (`results/profile_c1_contended_with_c2.json`). Interval SPS fell from about 5300 in c1 to about 4000 in c2 and c3. c2 shared the box with that profile. c3 had no profile beside it, so its load is unattributed. Run the profile alone.

Diagnostics went from every 131072 to every 262144 steps in c2 and c3. A fresh-process comparison (16391) found them bitwise neutral to training.

## Resume exactness

A resume test run in 16431 passes bitwise across a cut, with 110 of 110 tests in the file passing.

Saving `qacc_warmstart` is necessary. Zeroing it changed the state at 13 of 143 sampled states (`results/warmstart_probe.json`): by up to 3.6e-13 after one frame and up to 5.9 after 200. At the other 130 states Newton reached the same bits. The earlier sentinel cut at one point, step 700, and detected nothing, which is why 16384 and 16401 failed even though the restore was correct. `test_restored_env_continues_bitwise_at_every_cut_and_needs_the_warmstart` now scans cuts through the real save and restore functions.

## What limits the score

Frozen checkpoints, 256 paired episodes per cell, from each checkpoint's fixed normalizer (jobs 16531 and 16548; `results/frozen_tail.json`, `results/frozen_concentration.json`):

| Step | Noise 1 | Noise .5 | Noise 0 | k=2 | k=4 | k=8 | Under 7000 at noise 1 |
|---|---|---|---|---|---|---|---|
| 7.30M | 8556 | 9823 | 10185 | 9588 | 10010 | 10179 | 2.7% |
| 10.58M | 9257 | 10422 | 10675 | | | | 3.5% |
| 13.98M | 9765 | 10843 | 11046 | 10764 | 11135 | 11261 | 4.3% |

Noise is the largest cost measured: amplitude 1 against 0 is -1281 +- 171 at 13.98M, and the low tail is gone at amplitude .5. The noise-free return rises about 110-150 per million, so training's flat stretch does not mean the policy stopped improving. Noise amplitude itself is not trainable as written, so k is the sampleable version: alpha = 1 + k softplus(y), likewise beta, a Beta the rule can score on-policy. Its k=4 gain against k=1 is +1370 +- 175 at 13.98M.

k=8 beats the noise-free mean action at 13.98M (11261 against 11046), which suggests the Beta's mode acts better than its mean, since the mean moves toward the original mode as k grows.

Frozen noise 1 runs about 200-480 above training at each checkpoint, and its tail is about half training's 8%. That points at a second, smaller cost from updates during an episode, but it compares different episodes, so it is weaker evidence.

None of this shows the policy can still learn on quieter data, and the earliest curve is what quieter data puts at risk. `sepclip_stream_intentional_v3` tested that, fresh, at k=4, and was ended by user decision before 8M as outside the current research focus. Trailing-20 was 4578 / 5919 / 6872 at 1M / 2M / 3M (16606), and 8689 when 16608 was cancelled at 6.79M. That cancelled segment left no `final_state.pt`, so the 8M comparison was never made.
