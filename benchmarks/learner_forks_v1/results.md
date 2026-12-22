# learner_forks_v1: oracle learner-time forks on HalfCheetah-v4 (first readout)

Script: `learner_forks_v1.py`, which runs the sepclip control with sin/cos pitch encoding. Analysis: `analyze_v1.py`.
- Base run: mlq job 30196. It used the 8M LR schedule and stopped at 4.29M. Checkpoints at 0.5M, 1M, 2M and 4M had deterministic J of 1434, 3430, 4881 and 5911.
- Forks: mlq jobs 30265 (1M checkpoint) and 30266 (2M checkpoint). Each job ran 12 candidates × 3 post-fork RNG streams in one process, at a horizon of h=15 iterations (246k steps).
- J is the deterministic Beta-mean return averaged over a fixed bank of 32 reset seeds.
- Candidates:
  - actor_rand* and critic_rand are random directions orthogonal to u0. They replace u0's actor or critic step, matched to it in KL or in rms dV.
  - critic_* candidates keep u0's actor part, so J_{i+1} is identical to u0's.
  - All candidates share the post-u0 Adam state.
- Save and restore is exact. The (u0, stream 0) fork reproduces the base run's parameters bit for bit (max diff 0.0 at h=15).
- Total compute was about 8 minutes.

## Table

## checkpoint 1015424 (iteration 62, J_ck=3430, streams=[0, 1, 2], u0 identical across streams: True)
KL(u0)=0.0229  rms dV(u0)=0.0117
determinism (u0, stream 0) max |param - base run|: {'15': 0.0}
| candidate | KL | rmsdV | dJ1 | dJ@15 (mean±sd) |
|---|---|---|---|---|
| u0 | 0.0229 | 0.012 | +51 | +604 ± 43 |
| u0x0.5 | 0.0057 | 0.006 | +21 | +598 ± 41 |
| u0x2 | 0.0912 | 0.023 | +87 | +640 ± 83 |
| actor_rand0 | 0.0229 | 0.012 | -30 | +601 ± 13 |
| actor_rand1 | 0.0229 | 0.012 | +1 | +574 ± 56 |
| actor_rand2 | 0.0229 | 0.012 | -41 | +592 ± 25 |
| actor_rand3 | 0.0229 | 0.012 | -18 | +596 ± 19 |
| critic_zero | 0.0229 | 0.000 | +54 | +590 ± 31 |
| critic_x2 | 0.0229 | 0.023 | +54 | +585 ± 53 |
| critic_rand | 0.0229 | 0.012 | +54 | +602 ± 19 |
| critic_mc | 0.0229 | 0.024 | +54 | +600 ± 34 |
| null | -0.0000 | 0.000 | +0 | +567 ± 25 |

### h=15 iterations (0.25M steps)
fork noise SD (single fork, pooled within-candidate): 41;  SE of a 3-stream mean: 24
Spearman(dJ1, dJ@h): all 12 candidates +0.35; actor-differing 8 +0.52; per-stream mean (actor-differing) +0.06
  u0x0.5       - u0 =     -6  (paired SE   24, unpaired SE   34)
  u0x2         - u0 =    +36  (paired SE   61, unpaired SE   34)
  actor_rand0  - u0 =     -3  (paired SE   18, unpaired SE   34)
  actor_rand1  - u0 =    -30  (paired SE   52, unpaired SE   34)
  actor_rand2  - u0 =    -13  (paired SE   25, unpaired SE   34)
  actor_rand3  - u0 =     -8  (paired SE   16, unpaired SE   34)
  critic_zero  - u0 =    -14  (paired SE   38, unpaired SE   34)
  critic_x2    - u0 =    -19  (paired SE   10, unpaired SE   34)
  critic_rand  - u0 =     -2  (paired SE   15, unpaired SE   34)
  critic_mc    - u0 =     -5  (paired SE   19, unpaired SE   34)
  null         - u0 =    -37  (paired SE   27, unpaired SE   34)
critic-only |effect| vs u0: mean 10, max 19; in units of unpaired SE: 0.30

## checkpoint 2014848 (iteration 123, J_ck=4881, streams=[0, 1, 2], u0 identical across streams: True)
KL(u0)=0.0240  rms dV(u0)=0.0072
determinism (u0, stream 0) max |param - base run|: {'15': 0.0}
| candidate | KL | rmsdV | dJ1 | dJ@15 (mean±sd) |
|---|---|---|---|---|
| u0 | 0.0240 | 0.007 | +35 | +170 ± 6 |
| u0x0.5 | 0.0060 | 0.004 | +16 | +111 ± 27 |
| u0x2 | 0.0950 | 0.014 | +55 | +145 ± 3 |
| actor_rand0 | 0.0240 | 0.007 | +43 | +134 ± 15 |
| actor_rand1 | 0.0240 | 0.007 | -26 | +123 ± 15 |
| actor_rand2 | 0.0240 | 0.007 | +8 | +126 ± 32 |
| actor_rand3 | 0.0240 | 0.007 | +2 | +131 ± 17 |
| critic_zero | 0.0240 | 0.000 | +32 | +143 ± 15 |
| critic_x2 | 0.0240 | 0.014 | +32 | +144 ± 19 |
| critic_rand | 0.0240 | 0.007 | +32 | +132 ± 9 |
| critic_mc | 0.0240 | 0.020 | +32 | +80 ± 95 |
| null | -0.0000 | 0.000 | +0 | +118 ± 13 |

### h=15 iterations (0.25M steps)
fork noise SD (single fork, pooled within-candidate): 32;  SE of a 3-stream mean: 18
Spearman(dJ1, dJ@h): all 12 candidates +0.67; actor-differing 8 +0.64; per-stream mean (actor-differing) +0.48
  u0x0.5       - u0 =    -60  (paired SE   16, unpaired SE   26) (<-2SE)
  u0x2         - u0 =    -25  (paired SE    4, unpaired SE   26)
  actor_rand0  - u0 =    -36  (paired SE   11, unpaired SE   26)
  actor_rand1  - u0 =    -47  (paired SE   12, unpaired SE   26)
  actor_rand2  - u0 =    -44  (paired SE   19, unpaired SE   26)
  actor_rand3  - u0 =    -39  (paired SE   13, unpaired SE   26)
  critic_zero  - u0 =    -27  (paired SE    9, unpaired SE   26)
  critic_x2    - u0 =    -26  (paired SE   14, unpaired SE   26)
  critic_rand  - u0 =    -38  (paired SE    9, unpaired SE   26)
  critic_mc    - u0 =    -90  (paired SE   58, unpaired SE   26)
  null         - u0 =    -52  (paired SE    6, unpaired SE   26)
critic-only |effect| vs u0: mean 45, max 90; in units of unpaired SE: 1.73

## Reading
- **1M:** after 250k steps every candidate, including null, lands within about 1 SE of u0 (fork SD 41, SE of a difference about 34). The learner contracts per-update differences: the +590 of learning to come swamps any single-update effect. Rank agreement between one-step and long-horizon dJ is weak, and the per-stream Spearman is +0.06.
- **2M:**
  - u0 is the best of all 12 candidates. Nothing beats it, at either checkpoint.
  - Null loses 52 at h=15 against a one-step deficit of 35, so the loss persists rather than washing out.
  - KL-matched random actor directions lose 36 to 47.
  - Critic-only changes have exactly zero one-step effect, yet lose 26 to 38. That is 2 to 4 paired SE, but only about 1 to 1.5 unpaired SE. critic_mc loses 90, but with high variance.
  - One-step and long-horizon dJ agree moderately (Spearman +0.64 over the actor-differing candidates).
- **Implication:**
  - No measured candidate beats u0 by more than 2 SE, so this family of single-update perturbations shows no oracle headroom.
  - At 2M there is a hint that W ≠ J matters through the critic: the critic channel is about the same size as the one-step actor effect.
  - At 1M, any R contribution is below the noise.
- **Caveats:**
  - Only 3 streams, so the paired SEs have 2 degrees of freedom.
  - Only one horizon was run (250k steps).
  - The candidates are generic perturbations, not optimized ones. An oracle W could still find better directions than this family.

# Readout 2: 2M checkpoint, 8 streams, h=15 (`learner_forks_v2.py`, `analyze_v2.py`)

- Jobs: mlq 30275 (streams 0-3) and 30276 (streams 4-7). Total compute was about 9 minutes.
- Changes from v1: the random-actor candidates are dropped. New candidates that could plausibly win long-term were added: actor_wide, critic_2xepochs, adv_lambda1, adv_gamma995 and actor_halflr.

## checkpoint 2014848 (iteration 123, J_ck=4881, streams=[0, 1, 2, 3, 4, 5, 6, 7], u0 identical across streams: True)
KL(u0)=0.0240  rms dV(u0)=0.0072
determinism (u0, stream 0) max |param - base run|: {'15': 0.0}
| candidate | KL | rmsdV | dJ1 | dJ@15 (mean±sd) |
|---|---|---|---|---|
| u0 | 0.0240 | 0.007 | +35 | +151 ± 23 |
| actor_wide | 0.0239 | 0.007 | +37 | +142 ± 20 |
| critic_2xepochs | 0.0240 | 0.012 | +32 | +141 ± 14 |
| adv_lambda1 | 0.0410 | 0.007 | +6 | +128 ± 24 |
| adv_gamma995 | 0.1125 | 0.007 | +39 | +152 ± 17 |
| actor_halflr | 0.0183 | 0.007 | +30 | +141 ± 28 |
| critic_zero | 0.0240 | 0.000 | +32 | +142 ± 11 |
| critic_x2 | 0.0240 | 0.014 | +32 | +144 ± 16 |
| critic_rand | 0.0240 | 0.007 | +32 | +135 ± 22 |
| critic_mc | 0.0240 | 0.020 | +32 | +128 ± 65 |
| null | -0.0000 | 0.000 | +0 | +123 ± 24 |

### h=15 iterations (0.25M steps)
fork noise SD (single fork, pooled within-candidate): 28;  SE of a 8-stream mean: 10
Spearman(dJ1, dJ@h): all 11 candidates +0.85; actor-differing 6 +0.94; per-stream mean (actor-differing) +0.34
  actor_wide   - u0 =     -9  (paired SE    8, unpaired SE   14)
  critic_2xepochs - u0 =    -10  (paired SE    7, unpaired SE   14)
  adv_lambda1  - u0 =    -23  (paired SE   12, unpaired SE   14)
  adv_gamma995 - u0 =     +1  (paired SE   11, unpaired SE   14)
  actor_halflr - u0 =    -10  (paired SE   13, unpaired SE   14)
  critic_zero  - u0 =     -9  (paired SE    8, unpaired SE   14)
  critic_x2    - u0 =     -7  (paired SE   10, unpaired SE   14)
  critic_rand  - u0 =    -16  (paired SE   14, unpaired SE   14)
  critic_mc    - u0 =    -23  (paired SE   28, unpaired SE   14)
  null         - u0 =    -28  (paired SE   11, unpaired SE   14) (<-2SE)
critic-only |effect| vs u0: mean 13, max 23; in units of unpaired SE: 0.92

## Reading (supersedes the 2M part of readout 1)
- With 8 streams, the critic channel shrinks to between -7 and -16. Every value is ≤ 1.1 paired SE (SE 8 to 14). Readout 1's 2 to 4 SE critic signal was an artifact of having only 3 streams; its u0 stream SD of 6 was luck, against 23 here.
- No candidate beats u0. adv_gamma995 ties it (+1 ± 11), despite moving the policy 4.7x further in KL.
- Only null is outside 2 SE (-28 ± 11). Its one-step deficit of 35 persists rather than growing.
- Rank agreement between one-step dJ and dJ at 250k is high: Spearman +0.85 over all candidates and +0.94 over the actor-differing ones. Within one stream it is only +0.34, because noise dominates.
- actor_wide does not test the spread idea. u0 barely changes the Beta concentration at 2M (mean log-concentration shift +0.001), so actor_wide is effectively u0.
- Implication: at this checkpoint, and within this candidate family, W ≈ J + constant. The one-step ΔJ ranks candidates about as well as the 250k outcome. No measurable credit lives in the critic weights (|effect| < ~15, i.e. under about 0.4 of u0's one-step gain). No candidate shows oracle headroom.
