# tPC-RTRL on PPO: verdict (A9)

HalfCheetah-v4, 8M steps, seed 1, 16 envs x 1024, 10 full-batch Adam steps per rollout, last-20 return.
Trainer: `cleanrl/ppo_continuous_action_sepclip_rglru_tpc_v1.py`. Contract tests: 16009 (37 passed), 16018 (5 passed).

**Verdict, superseded in part by tpc_v2 below: v1's joint inference was slow and its live arms scored below BP at seed 1. tpc_v2 corrects inference for this topology: frozen-energy PC reproduces BP exactly at 1.04x update cost, and live PC runs at 1.15x with returns on both sides of BP. No evidence that PC beats BP, and no arm is promoted.**
The paper's K, beta and alpha were used with nudge 1.0, which the cosine protocol picked on one batch (16010).

## Arms

| Arm | Job | Rule | Return | CI95 | 1M | 2M | 4M | 6M | Median update s |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| A | 16003 | existing SepClip | 8923 | 113 | | | | | |
| B | 16047 (rerun 16177: 6776) | spatial BP + exact RTRL | 8077 | 114 | 3058 | 4549 | 6062 | 7270 | 0.049 |
| E | 16091 | spatial BP, one-step trace | 7432 | 133 | 2746 | 4333 | 5598 | 6767 | 0.042 |
| F | 16092 | tPC-RTRL K1 | 5975 | 44 | 2357 | 4167 | 5087 | 5655 | 0.075 |
| H | 16049 | fixed-prediction PC K2 | 5726 | 482 | 2692 | 4206 | 5082 | 5647 | 0.152 |
| C | 16048 | tPC-RTRL K2, beta .9 | 5439 | 467 | 1034 | 3219 | 4747 | 5233 | 0.117 |
| D | 16090 | tPC, one-step trace, K2 | 1269 | 113 | 338 | 632 | 1018 | 1253 | 0.072 |
| G | 16093 | tPC-RTRL K3 | -22 | 42 | 1 | 70 | 80 | 47 | 0.093 |

B, C, H ran together; D, E, F, G ran together. Update times are comparable within a batch, and across batches only loosely.
All arms replay one captured CUDA graph, not Inductor, so the pairs compare credit rules. Median update time excludes audits.

## Cost and time to return

First time the trailing 20 episodes reach a return, as steps (M) and seconds:

| Return | B | C | F | H |
|---:|---|---|---|---|
| 3000 | 0.96, 19 s | 1.86, 44 s | 1.25, 31 s | 1.11, 22 s |
| 5000 | 2.31, 45 s | 4.77, 109 s | 3.75, 87 s | 3.49, 83 s |
| 5439 | 2.75, 53 s | 6.30, 142 s | 5.11, 116 s | 4.84, 127 s |
| 5900 | 3.49, 67 s | never | 7.10, 157 s | 7.13, 193 s |

- Update cost relative to B: C 2.4x, H 3.1x. Whole-run interval SPS: B 53.5k, C 43.5k, H 35.5k.
- Peak driver memory: B 1704, C 1872, H 1848 MiB. PC peaks include the audit's eager reverse pass.
- Traces are stored per transition for replay under both rules, so PC saves no storage here. The paper's 52x is not speed evidence
  and the paper claims no speedup. tPC replaces dL/dz only, so traces and scans stay, and inference is added.

## Gradient alignment

Median cosine to the reverse pass over audits on the last epoch of each 16th rollout:

| Arm | actor `first` | actor `second` | actor `input` | critic `first` | critic `second` | critic readout |
|---|---:|---:|---:|---:|---:|---:|
| H | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| F | 0.62 | 1.00 | 0.00 | 0.95 | 1.00 | 1.00 |
| C | 0.86 | 0.90 | 1.00 | 0.31 | 0.41 | 0.12 |
| G | -0.23 | -0.12 | 0.98 | -0.08 | 0.20 | -0.37 |

The cell's input block stays near 1 at K2 and K3. The trunk carries the deviation, as `ppo_derivation.md` derives for moved parents.
K3 fails at this nudge, with negative trunk and readout cosines; on one batch it also looked poor (16010).

## What this does and does not show

- **H against B: no difference in applied updates was found; amplification of rounding is the supported explanation, not proven as the whole gap.** Evidence, measured:
  - Fixed real batch (16165, `update_parity.py`): at the same parameters, PC and the reverse pass differ by at most 1.1e-15 in float64 and 5.4e-7 in float32 at every one of 320 steps, and captured replay equals eager exactly for both rules. With no environment, the two trajectories still separate: parameter gap grows about 15% per step in float64 and 34% in float32, then gradients jump to a 30-100% difference while parameters differ by under 1%.
  - Whole training, every update (16168 on H's trajectory, 16169 on B's; `--parity-shadow`, 4880 updates): no clip decision differs, and the accumulated update difference stays at most 4e-6 (H) and 1.3e-5 (B) of parameter travel, without growing in proportion to travel.
  - Determinism: 16168 reproduces solo H in all 7964 returns. 16169 and a plain rerun 16177 agree with each other at 6776 and differ from solo B 16047 at 8077, from the second episode. So the BP rule, same seed and same flags, gave 8077 and 6776. First-update values differ only in the 8th digit. 16047's first update also took 5.8 s against 0.56 s for H, so a cold compile is a candidate for the bit difference; that is inferred and untested.
  - Reading: H (5726) is 1050 below B's rerun and 2351 below the original. This is one same-rule pair, so it gives no general noise floor or threshold. Whether H's rule lowers the distribution of outcomes is not measured, but no mechanism for it survives the update-level checks.
- **Mechanisms with direct evidence, none of which explains H:** moved-parent contamination of the finite-K trunk (C critic cosines .31, .41, .12), negative
  K3 gradients, and update cost of 2.4x (C) and 3.1x (H). H has neither of the first two at any update, so they do not account for H against B.
- **Time to return** favors B. Update cost is measured directly and does not depend on returns.
- History credit: D is 4170 below C under PC, and E is 645 below B under BP, at seed 1. Why it would matter more under PC is unexplained.
- F has no recurrent credit and is not below C or H, so nothing here shows the cell's learned recurrence helping under PC.

## Reproduction (A3, 16019-16022)

Copy task, one per rule, K=1, direct linear readout, RG-LRU substituted for the paper's dense tanh RNN:

| Rule | Validation loss | Accuracy | Seconds | Recurrent cosine to exact RTRL at init |
|---|---:|---:|---:|---:|
| Exact RTRL + BP | 1.419 | 0.463 | 143 | |
| tPC-RTRL | 1.422 | 0.461 | 183 | 1.00 |
| Spatial BP | 1.766 | 0.353 | 73 | -0.20 |
| tPC | 1.816 | 0.344 | 191 | -0.20 |

The paper's separation reproduces: tPC-RTRL tracks the full-history reference and tPC tracks spatial BP. The paper's 99.99% accuracy does not,
even for the reference, so the task setup differs in capacity or training; I did not chase this. This is separate evidence from PPO.

## Deviations from the paper

Unit-weight energies, not 1/H, 1/R, 1/C; skip trunk; SiTU-GLU readout; 32 units; nudge selected on one batch; PPO objective derived in
`ppo_derivation.md`, not a likelihood. Results judge this application, not the paper's supervised claim.

## tpc_v2: scheduled inference (16179 tests, 16184 parity)

`cleanrl/ppo_continuous_action_sepclip_rglru_tpc_v2.py` moves each latent once, children before parents, with one VJP per node. All-step parity on one fixed real rollout, 200 steps, nudge 1, float32 and float64:

| Rule | Same-parameter gap to reverse pass | Replay vs eager | Median replay vs BP, float32 |
|---|---|---|---|
| Frozen energy | 0.0, bit-identical | 0.0 | 2.37 ms vs 2.26 ms, 1.05x |
| Live, non-first parameters | 0.0, bit-identical | 0.0 | 2.65 ms vs 2.25 ms, 1.18x |
| Live, first-stage parameters | up to 37x the gradient norm | 0.0 | as above |

v1's fixed-prediction update cost 3.1x BP in the trainer, a different measure. Replay time excludes clipping and Adam. At nudge 1 the first-stage force is far from the linear regime, measured here for the first time, so nudge 1 is not BP-equivalent even without topology contamination. Learning arms test this; they run on one seed.

### Learning arms (16187-16190, concurrent, HalfCheetah 8M, seed 1)

| Arm | Job | Return | CI95 | 1M | 2M | 4M | 6M | Median update s | Interval SPS | Actor, critic `first` cosine to BP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| BP | 16187 | 6776 | 776 | 2677 | 4156 | 5663 | 6612 | 0.027 | 56.8k | |
| PC frozen energy | 16188 | 6776 | 776 | 2677 | 4156 | 5663 | 6612 | 0.028 | 56.4k | not audited, parity bit-identical |
| PC live, nudge 1e-3 | 16189 | 5462 | 180 | 2124 | 3783 | 4657 | 5206 | 0.031 | 56.8k | .995, 1.00 |
| PC live, nudge 1 | 16190 | 7955 | 104 | 2830 | 4798 | 6302 | 7007 | 0.031 | 56.6k | .97, .34 |

- **Correct implementation holds over training.** Frozen-energy PC matches BP in all 7964 episode returns, and also v1's BP rerun. So tPC can reproduce exact-RTRL BP learning here, at 1.04x update cost against 3.1x for v1's fixed-prediction arm (different batch).
- **Live PC cost is 1.15x BP,** with no SPS difference to the run's resolution. The audit is excluded from the median.
- **Returns do not rank the rules here.** Nudge 1e-3 is close to BP in gradient and scored 1314 below it; nudge 1 is further away and scored 1179 above it. BP has also produced 8077 and 6776. These runs do not show nudge 1 helps, or that nudge 1e-3 hurts.
- Nudge 1 moves actor h by 1.21 on average, more than its unit norm. Its critic first-stage cosine of .34 shows that this arm is a different update from BP, though it did not learn worse on this seed.
- v1's return deficit does not recur as a general property of PC. PC here gives 5462 to 7955 against BP's 6776 and 8077, at about BP cost.
- No Hopper or Walker2d promotion: no rule has been shown to beat BP.
