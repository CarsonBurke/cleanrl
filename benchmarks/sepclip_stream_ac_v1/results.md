# SepClip Stream AC v1 results, HalfCheetah-v4, seed 1

Design: `docs/sepclip-stream-matched-design-20261101.md`. Reviews: `docs/sepclip-stream-design-review-20261101.md`, `docs/sepclip-stream-impl-review-20261101.md`. Tests: 98 passed (16281). Mutations: 26 caught (16296).

Jobs, both succeeded through the 870 s wall limit: S0 `sepclip_stream_ac_v1_off` 16300, 4.93M steps. S1 `sepclip_stream_ac_v1_rtrl` 16301, 2.98M steps. Neither reached 8M. They did not overlap, because 16301 was queued behind another job until 16300 had finished, so box load is not matched.

## Trailing-20 return at step <= S

| Step | S0 | S1 | `rtuaudit_A_off` control | `rtuaudit_A_rtu` |
|---|---|---|---|---|
| 250k | -63 | -48 | 28 | 88 |
| 500k | -18 | -9 | 595 | 823 |
| 1M | 319 | 310 | 2460 | 3053 |
| 1.5M | 1055 | 1002 | 3592 | 3950 |
| 2M | 1209 | 1232 | 4693 | 4615 |
| 2.5M | 1403 | 1323 | 5384 | 4861 |
| 2.97M | 1451 | 1391 | 5903 | 5287 |
| 3.5M | 1590 | -- | 6524 | 5581 |
| 4M | 1544 | -- | 6917 | 5460 |
| 4.5M | 1502 | -- | 7345 | 6207 |
| 4.93M | 1454 | -- | 7753 | 6207 |

## Measured

- S0 trails the control at every step read. S0's trailing-20 stops rising after 3.5M, within this seed and window.
- S1 and S0 stay close through 2.97M. The RTU branch is partly engaged: `rtu/actor_branch_share` .09 and critic .04 at the end of S1.
- ObGD was clipped at every logged point on both heads (`unclipped_frac` 0), so kappa set the step and alpha was inert.
- E p99 at S0's last read: critic 1.5, actor 17.4. The entry bound's assumption does not hold for the actor on this network. Measured xi stays near first order (p99 .02 at the end), and sign flips are 0.
- Per-update policy change is small: KL p50 about 1e-6 to 2e-6, p99 about 3e-4 to 5e-4 at S0's later reads.
- S0 concentration rose slowly: alpha p50 1.7 to 4.6, beta p50 1.6 to 2.2, entropy 3.4 to -1.3. Actor gain rose 1.0 to 1.43; no collapse.
- S0 |delta| p50 fell to about .026; `stream/value_mean` stayed near 2.3 from 2.4M; reward std in raw return-normalized units about .016.
- Compile 5.1 s S0, 18.4 s S1. Mean SPS 5700 S0, 3500 S1, single loads, unmatched.

## What this can and cannot say

S0 against the control measures the whole package: no replay, no ratio clip, ObGD, lambda .8, kappa transplant, one env, normalizer scale, execution differences. It does not say which caused the gap, and says nothing about 8M or streaming in general. S1 against S0 says the RTU branch under this rule did not visibly change return by 2.97M on this seed; it does not establish the value of memory.

**Hypotheses, unmeasured:** kappa from the paper stack gives a step too small for this network, given permanent clipping and KL near 1e-6; or one stream's correlated gradient directions limit progress; or the normalizer scale reduces delta and so the step. These runs don't separate them.
