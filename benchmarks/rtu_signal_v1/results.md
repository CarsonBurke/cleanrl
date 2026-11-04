# What limits recurrent memory on masked HalfCheetah, seed 1

Under PPO+RTRL, memory earns about 100 points with velocities masked, where an explicit position difference earns about 2250 (v3 `rtrl` 4837, masked `off` 4730, differences 6979). These probes take RL and RTRL out. A fixed, untrained recurrence and the real SepClip trunk clone an unmasked expert (the Intentional v2 checkpoint at 13.98M). Only the way memory reaches the trunk differs between arms.

**Result: with dense expert labels, the information and its delivery are enough.** With DAgger, z fused at the input (v3's topology) reaches the return of the differences arm. Both sit within about 150 of the expert, though, so this probe cannot see a deficit smaller than that ceiling allows; open loop and at round 0, z does trail differences (.927 vs .942, 10196 vs 10635).

## Closed loop (job 16699, `closed_loop_probe.py`)

DAgger, 4 rounds, with the learner acting on its center. Each cell is the mean return over 64 episodes. The expert's center scores 11056.

| Arm | Round 0 (BC) | Round 3 | Held-out BC R^2 at round 3 |
|---|---|---|---|
| `masked` | -97 | 1631 +- 175 | .826 |
| `full_obs` | 10981 | 10993 +- 43 | .975 |
| `differences` | 10635 | 10895 +- 35 | .945 |
| `z_cat` (v3 input fusion) | 10196 | 10916 +- 19 | .941 |
| `late` (gated branch after the trunk, v4's readout on a position-fed cell) | 9600 | 10739 +- 27 | .932 |

## Open loop (job 16669, `extraction_probe.py`)

BC R^2 on held-out envs after 8000 steps:

| `masked` | `residual` | `late` | `z_cat` | `z_std_cat` | `differences` | `full_obs` |
|---|---|---|---|---|---|---|
| .833 | .894 | .920 | .927 | .930 | .942 | .971 |

The ordering is already in place at 250 steps, so z is not slow to learn from. `residual`, made of whitened components of z after regressing out the observation and keeping 77% of the residual variance, is worse than raw z. It was my proposed fix and is dropped. The ridge columns of this job are invalid, because the penalty used `fit.sum()` on an index tensor; this is fixed in the script but was not rerun. The BC numbers do not use that code.

## What this rules in and out

- Ruled out under dense labels: missing information in z, and a trunk that cannot extract it, including the unit-row conditioning hypothesis in `docs/sepclip-rtu-rtrl-results.md`. Under a weak advantage signal, the small open-loop gap could still matter.
- Left, on the RL side: RTRL moving the cell, so the trunk sees a drifting input; the running observation normalizer drifting z's input, while the probe used the expert's fixed statistics; or PPO's advantage signal being too weak to find a use for fused memory.
- Caveats: the targets are a 13.98M expert's actions; one seed and one random draw of the cell, so the +- values are standard errors within that draw. The probe cell projects the 8 positions with an isometry, while v3's projects all 17 masked inputs, which shrinks one direction; I judge this minor but did not test it.

## PPO with the cell frozen (job 16754, `ppo_continuous_action_sepclip_rtu_rtrl_v5.py --history frozen`)

The same masked regime-A PPO run as v3's 15873, with the cell frozen at initialization and no traces. Tests 16753 passed 33 of 33.

| Arm | @2M | @4M | @6M | Last 20 |
|---|---|---|---|---|
| v2 `off` + differences | 3932 | 5809 | 6624 | 6979 |
| v3 `rtrl` | 3152 | 4393 | 4604 | 4837 |
| v5 `frozen` | 3074 | 4165 | 4575 | 4772 |
| v2 `off`, masked | 3175 | 4221 | 4591 | 4730 |

Training the cell is not the cause, because the frozen cell scores the same as no memory. Inside the run, z decodes joint velocity at a median R^2 of .93-.94 throughout. The first stage's weight share on z columns stays at its random-init value (.79 at the start, .81 at the end, with 64 of 81 inputs being z). So PPO never concentrates the trunk on the part of z that carries velocity, though behavior cloning finds it with a similar number of optimizer steps.

That leaves PPO's signal, with normalizer drift less likely now: it affects the differences arm's inputs too. The working hypothesis is that a noisy advantage gradient cannot find an 8-direction readout spread over 64 correlated inputs, while the same information delivered axis-aligned in 8 slots is found.

## Dimension (job 16757): not the bottleneck

The frozen run with 8 units (z of 16 dimensions) scored 4168 last-20 (2764 / 3564 / 3942 at 2M / 4M / 6M), below the 64-dimension cell and masked `off`; the gap is under the noise floor. Its z still decodes joint velocity at a median R^2 of .78 at the end, against .93 for the 64-dimension cell. The weight share on z stayed at its init value of .48-.50. A smaller memory is not found more easily, so PPO did not use z at either width, and the readout search rather than its size is the open problem.

## A self-supervised readout (v6, job 16763): no gain

Memory reaches the trunk only through c_t = D [z_t; 1], a ridge fit after every update to the next position change, standardized and written into the masked velocity slots. The trunk has the differences arm's layout and width, and the cell is frozen. Tests 16762 passed 46 of 46; the first test job, 16760, failed on dynamo's recompile limit across the suite, fixed by a per-test reset.

| Arm | @2M | @4M | @6M | Last 20 |
|---|---|---|---|---|
| v2 `off` + differences | 3932 | 5809 | 6624 | 6979 |
| v6 predictive, frozen cell | 2988 | 4082 | 4619 | 4772 |
| v5 fused, frozen cell | 3074 | 4165 | 4575 | 4772 |
| v2 `off`, masked | 3175 | 4221 | 4591 | 4730 |

The fit R^2 rises from .47 to .92, the slots decode joint velocity at a median R^2 of .80 (forward .35), and the trunk keeps .42 of its first-stage row energy on them, so the information is delivered, aligned, and weighted. PPO still gains nothing. Readout search was not the whole problem.

Seven masked arms with memory or without it, across v1-v6 and very different delivery, all land within 4720-4840 at 8M. That tightness, against the seed SD of about 410 measured on the unmasked control, suggests a common plateau that only the differences arm escapes.

What still separates v6 from the differences arm: v6's channel meaning moves every rollout, and its slots are zero for the first rollout and then jump to unit scale. A difference means the same thing all run.

## A stationary readout (v7, job 16766): no clear gain

`--readout-fit-iterations 16`: D fitted after each of the first 16 updates, then fixed. Tests 16765 passed 48 of 48. Last-20 4935 (3468 / 4411 / 4618 at 2M / 4M / 6M), inside the noise of the masked plateau. The frozen D's fit R^2 was only .47, and the slots decode joint velocity at .67, so this tested stationarity with a weaker readout, not with v6's.

## The change that just happened (v8, job 16769): no gain, despite a near-exact readout

`--readout-target backward`: D recovers p_t - p_{t-1} from z_t, refit every update. Tests 16768 passed 50 of 50. The fit R^2 is .95 at the first fit and .985-.987 from mid-run, so the slots carry very nearly the differences arm's own input, at the same unit scale, with .44 of first-stage weight on them. Last-20 4902 (3477 / 4378 / 4745 at 2M / 4M / 6M), on the plateau.

This makes the input explanation implausible. Two arms that feed nearly the same numbers into the same slots should not differ by 2000 unless something else differs. Candidates: the v2 file the differences arm ran in against the v3 lineage; the frozen unit's z still reaching the critic and bootstrap through the same readout; or a 6979 that does not reproduce.

## The differences arm in v8 (job 16771): reproduces exactly

`--history off --mask-velocities --position-differences` in v8 gives the v2 curve bit for bit: last-20 6979, 3932 / 5809 / 6624 at 2M / 4M / 6M. So the 2000-point gap between v8's backward readout and explicit differences is within one file, with identical trunk, layout and PPO. The backward readout's slots decode joint velocity at a median R^2 of .85 against .92 for two raw frames: it is a smoothed difference, because a diagonal linear recurrence with these eigenvalues cannot form an exact one-step lag.

## An exact difference through the memory pipeline (v9, job 16777): the gap closes

`--readout-observed` lets the readout use [z_t, p_t, p_{t-1}, 1]. Tests 16776 passed 57 of 57. The fit reaches R^2 .9995 to p_t - p_{t-1}, and everything else is v8's memory pipeline: device readout, host mirror, refit and scale.

| Arm (v8/v9, masked, frozen cell where present) | Readout R^2 to the difference | @2M | @4M | @6M | Last 20 |
|---|---|---|---|---|---|
| Explicit differences, no memory | exact | 3932 | 5809 | 6624 | 6979 |
| v9 readout with p_t, p_{t-1} | .9995 | 3938 | 5446 | 6418 | 6462 +- 653 |
| v8 readout from z alone | .985-.987 | 3477 | 4378 | 4745 | 4902 |
| No memory | | 3175 | 4221 | 4591 | 4730 |

The pipeline is sound, so the 1560-point gap between v9 and v8 comes from the input's precision: about 1.3% unexplained variance in the delivered difference costs most of what the difference is worth. Velocity is a high-frequency signal, and a diagonal recurrence with decaying modes cannot form an exact one-step lag: a finite sum of geometric sequences that is zero at every lag of 2 or more is zero at lag 1 too. So its readout is a smoothed difference, and the error sits where the velocity information is.

One seed; v9's last-20 has a wide interval, but its matched-step curve tracks the differences arm to 6M.

## What this means for RTRL/TPC on masked HalfCheetah

- Nothing in v1-v8 tested whether RTRL credit helps memory. Every memory arm sat behind a representational limit that no training signal could remove at these eigenvalues: memory median 2.5-4 steps, unmoved by RTRL in every arm.
- Under dense labels (behavior cloning) the smoothed difference was enough. PPO is the one that needs the precise lag, so open-loop decodability and cloning are not proxies for PPO usefulness here.
- The correct cell for this task has an exact short lag plus decaying modes for longer context: for example, the RTU's state extended by the previous projected input x_{t-1}, whose influence trace is trivial. Then RTRL and a prediction signal can be compared on what lies beyond one lag, such as accelerations, contact timing and the unobserved forward velocity. That is where memory could beat the differences arm, which is a memoryless reference, not a ceiling.

## Forward velocity as an oracle input (v10): a diagnostic, not an RTRL result

The differences arm still misses one channel: HalfCheetah observes no root x, so forward velocity, the rewarded quantity, has no difference to compute. `--forward-velocity` writes the last step's x velocity into the spare masked slot 2p, on top of the differences. It hands the networks the reward-relevant signal directly, with `--history off`: no recurrent unit, no memory, no RTRL credit. **However well an arm scores, it is not a new RTRL success and says nothing about RTRL's credit.**

An earlier version of this note and the trainer's header said this arm "bounds what memory could earn" because the velocity "must be inferred from history". Neither holds. Memory may be unable to infer this channel, and memory may hold other things, such as contact timing. The channel also needs no inference: on HalfCheetah, x velocity = r_{t-1} + 0.1 |a_{t-1}|^2, one step of reward and action, which the current cell does not receive.

### What failed in the first attempt (job 16872)

Jobs 16872-16873 never produced a result. The KeyError came from the real env, not a fake: no backend (native, threaded, sync) has a top-level `x_velocity` on a step where every env ends, because each env's value moves to its `final_info` (job 17101). The test hit that with 2 unstaggered envs. The production layout, 16 staggered envs, never does: over 3000 steps, 48 partial crossings and no full ones. It had a silent fault instead: all 48 finished envs read 0 from the column. Their final observations, which only truncation bootstraps read, carried a false velocity, and those zeros entered the normalizer. `forward_velocities` now reads each env's real value and raises if one is missing; a test checks it against the reward-implied velocity on all three backends.

A reset observation still reads 0 in the slot, because no step has happened. The slot is centered, so that reads as running-mean speed, on about one sample in a thousand. The slot is now normalized with `VectorObsNorm`, like the observation slot it stands in for, instead of by a scale alone, which would leave speed as a near constant plus a small variation. The two normalizations were not compared.

### Comparison, declared before the runs

| Arm | Job | Role | @2M | @4M | @6M | Last 20 |
|---|---|---|---|---|---|---|
| v8 `off`, masked + differences | 16771 (bit-identical to v2 15854) | **Control, reused, not rerun** | 3932 | 5809 | 6624 | 6979 |
| Sepclip control, unmasked | 15835 | Upper reference only | 4626 | 6773 | 8309 | 8923 |
| v10 + forward velocity, both heads | 17130 | Oracle value | 4016 | 4631 | 5042 | 5108 |
| v10 + forward velocity, actor only | 17131 | Control-feedback route | 3221 | 5040 | 6184 | 6696 |
| v10 + forward velocity, critic only | 17132 | Credit route: baseline changes, policy input does not | 3756 | 4604 | 5040 | 5195 |

Job 16771 matches on env, 16 envs, 8M steps, seed 1, lr 0.0024, `--no-norm-adv --no-clip-vloss --clip-coef-upper 0.2`, compile mode, env threads and thread environment. Only `--forward-velocity` and the probes it turns on differ, and the trainer file is v10 rather than v8. A short bitwise test pins v10's control path to v8's, with compile off, 2 envs and no warmup. v10 has not been run to 8M without the oracle, so full-length equality is inferred from that test and the gated diff, not measured. The control has no probes, so decodes exist only on oracle-driven policies.

The endpoint is 7,995,008 steps in every arm, what `--total-timesteps 8000000` reaches, with the 15-minute limit. Job 16771 took about 120 s at 68k SPS, about 7x inside the limit. The primary score is the last 20 episodes, which span only about 1.2 rollouts; the last 320 are a secondary check, where the control has 7015 and the unmasked control 8717. A primary result that the secondary contradicts is unresolved.

### How to read it

The noise floor from the synthesis note: gaps under about 1200 at 8M or about 2000 mid-curve are unresolved. It comes from unmasked control seeds on another schedule, no masked arm has a seed spread, and this is one seed, so it is a heuristic. It limits what this comparison can show:

- The whole deficit to the unmasked control is 1944 at 8M, so a gain under about 60% of it cannot be seen.
- The deficit is under 2000 at 2M, 4M and 6M, so those columns describe the curve and resolve nothing.

Both heads against the control's 6979:

- **At least 8180:** a resolved gain. Read the split arms and the decode below.
- **5780 to 8180:** unresolved. This does not show the channel is worthless.
- **Below 5780:** a resolved loss from adding the input. This run does not identify why.

Split arms, read only after a resolved gain. A route is named only from a contrast:

- **Actor route:** actor arm at least 8180 and at least 1200 above the critic arm.
- **Credit route:** critic arm at least 8180 and at least 1200 above the actor arm, and `losses/explained_variance` over the last 20 iterations above the control's .647. This is a better baseline, not recurrent credit.
- **Anything else,** including both high or a split arm high while both heads are unresolved: no route is named.

Position decode, from the both-heads arm, as the median of the last 8 probes (about the last 2M steps). The thresholds are judgment calls fixed now:

- `probe/forward_slot_forward_r2` is the positive control. Under .5, the decode is not read. It sits below 1 by design, because its target is instantaneous velocity and the slot is the step's mean.
- **History helps** when `history_32` minus `two_frames` is at least .2 and `history_32` is at least .5. An absolute value alone could come from one frame.

The forward probe has swung widely before (.45 to -1.29 within five probes in v3), and a gait's periodicity may inflate it. It is linear, sees positions only, and comes from this arm's own policy. A low value does not exclude nonlinear inference, and a high one promises no score: joint differences read from z at R^2 .987 earned nothing under PPO.

| Score | Decode | Next step |
|---|---|---|
| Resolved gain | Any | First add r_{t-1} and a_{t-1} as inputs, without the oracle. If that recovers the gain, the deficit was a missing input and not memory. |
| Resolved gain, not recovered that way | History helps | Position memory has a target. Test RTRL on a cell with an exact lag, by how much of the gap it recovers. |
| Resolved gain, not recovered that way | Otherwise | No linear position-memory route is shown. Do not call it a memory target. |
| Unresolved or loss | Any | No support for this channel as memory's target. Study RTRL where memory pays. |

No outcome here measures memory or RTRL directly.

### Result

All three arms reached 7,995,008 steps, one seed each.

- **Primary:** both heads scored 5108 last-20 against the control's 6979, under the 5780 line, so this is a resolved loss from adding the input. The run does not identify why. The last-320 score of 5193 against 7015 agrees.
- **Routes:** the split arms are read only after a resolved gain, so no route is named.
- **Decode:** the positive control passes at .869. `history_32` is .561 and `two_frames` .458, a difference of .103 under the required .2, so history does not count as helping.
- **Next step, from the table:** no support for this channel as memory's target. Study RTRL where memory pays.

Outside the declared rule, as a hypothesis only: the actor arm (6696, last-320 6719) stays within the noise floor of the control, while both arms that give the critic the slot sit near 5100-5200 with explained variance of .95 and .85 over the last 20 iterations, above the control's .647. That pattern would fit the critic's input hurting the policy, but it is one seed, and v10 without the oracle has still not been run to 8M, so the loss is not separated from the trainer file.

## Seed follow-up to v10, reading fixed 2026-11-03 before any job ran

This adds to the one-seed result above, which stays recorded as read. **v10 with forward velocity stays an oracle diagnostic: nothing here measures memory or says anything about RTRL credit, whichever way it comes out.**

### Runs

Same flags as jobs 17130-17132, same trainer at commit 6dfa9ead, no code change. No existing run matches exactly: the only no-oracle masked runs are v2 and v8 at seed 1, and neither is this trainer.

| Arm | Seed 1 | Seeds 2, 3 |
|---|---|---|
| No oracle (`--forward-velocity` dropped) | new | new |
| Both heads | 17130 | new |
| Actor only | 17131 | new |
| Critic only | 17132 | new |

The score is the mean of the last 20 episodes, as before, with the last 320 as the secondary check.

### A: is the 8M no-oracle path the v8 control?

The seed 1 no-oracle run passes if `charts/episodic_return` and the logged `losses/policy_loss`, `losses/value_loss`, `grad/actor_preclip_norm` and `grad/critic_preclip_norm` are exactly equal to run `rtu_rtrl_v8_maskd_off` (job 16771) at every logged step. Scoring 6979 with other values underneath is a fail. On a fail, the comparison of the v10 arms to 16771 is suspect and is withdrawn, and only v10's own no-oracle arm serves as control. All of B uses that arm either way.

### B: does "critic input hurts" replicate?

The four arms are a 2x2: the actor sees the slot or not, and the critic sees it or not. The spread is measured, not assumed:

- **s_p,** the pooled seed SD: the square root of the mean of the four arms' sample variances over seeds 1-3, with 8 degrees of freedom. This assumes the arms share a variance, so each arm's own SD and range are reported too. The no-oracle arm's SD is the first masked seed spread.
- **Critic effect:** E_c = (mean(both) + mean(critic) - mean(no oracle) - mean(actor)) / 2. It is computed over all three seeds and for each seed alone. E_a is the same with actor and critic swapped.
- **Effect threshold:** 2.306 * s_p / sqrt(3) = 1.33 s_p, the 95% two-sided t bound for a main effect over 6 runs per side.
- **Single-pair threshold:** 2.306 * s_p * sqrt(2/3) = 1.88 s_p, for one arm's mean against another's.

The critic-input pattern came from seed 1, so seed 1 cannot confirm it alone. **Replicated** requires all of:

1. E_c is negative and at least 1.33 s_p in size, on last-20.
2. Each of seeds 2 and 3 has a negative E_c on its own.
3. Both heads and critic-only are each below the no-oracle arm by at least 1.88 s_p.
4. Last-320 gives conditions 1 and 3 the same way, using s_p computed from last-320 scores.

**Not replicated** means E_c is positive overall, or seed 2 or 3 has a positive E_c. Anything else is **unresolved**, and the report gives the smallest effect these seeds could detect, 1.33 s_p, so a null is not read as no effect. The actor-only arm's gap to the no-oracle arm is read with the 1.88 s_p threshold, and a gap under it is unresolved, not "harmless".

Also reported, not part of the verdict: the E_a effect, the interaction, explained variance over the last 20 iterations per arm, and the position decode per seed by the earlier rule. A replicated effect would show that this input to the critic lowers the score in this trainer. It would not establish why. The earlier 1200-point floor stays as the reading for the one-seed verdict; these thresholds apply only to this section.

Three seeds are few, and the three pairs and one main effect are not corrected for multiple comparisons. Conditions 1-4 must hold together to limit that, and any verdict here is still a small-sample one.
