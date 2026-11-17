# Independent review: tPC v2 and critic-only RTU dispositions

Read-only review. The only job run was 16321, a scalar and JSON analysis through mlq with no training. Its output is the source of every number marked "16321". "Inferred" marks claims that the evidence supports but does not establish.

## Verdicts

- **tPC v2 disposition: right.** No promotion, and returns do not rank the rules. The text should still change, because its cost baseline, its comparison pair and part of its mechanism story are wrong.
- **Frozen energy is BP on a different schedule.** The nudge cancels algebraically, so matching all 7964 returns is an implementation check. It is not evidence about predictive coding.
- **Live v2 is BP plus one lookahead term on the first stage.** All other blocks match BP. It is one sweep of the paper's energy, not the paper's iterative inference.
- **Critic memory: "implicated, not proven" is right for explained variance only.** Nothing shows better value accuracy or better advantages. EV is partly self-referential here, so it cannot settle that.

## Ranked findings

### Verified defects

**D1. High: the 8077 and 6776 BP pair is not "same rule, same code". The BP path probably differed too.** `benchmarks/tpc_rtrl_v1/results.md:23,60`

Measured:

- The v1 file was last modified at 16:26:43. Job 16047 started at 12:36:31, so it ran earlier contents. 16177 started at 17:20:18. The file is untracked, so the old source is gone.
- 16047 is the only job checked whose stderr holds the Inductor `compile_fx.py` warning. Its concurrent PC arms 16048 and 16049, and later 16177, 16187 and 16190, have none.
- Update time differs at the same environment load (16321):

| Job | Median update s | p10 to p90 | Median env s |
|---|---:|---:|---:|
| 16047 | .0493 | .032 to .078 | .135 |
| 16177 | .0240 | .0235 to .0253 | .134 |

- `results.md:60` offers 16047's 5.8 s first update as a cold-compile clue. That does not discriminate: captured-graph runs show 5.75 s (16187), 5.77 s (16190) and 10.12 s (16177).

Inferred: 16047's BP arm ran through Inductor, while later BP arms replay a captured graph. That contradicts "all arms replay one captured CUDA graph" at `results.md:23`. One thing limits this inference: `value_step` is also compiled and yet produced no warning in the later runs, and I did not explain why.

Consequences:

- The current code gives 6776 deterministically: 16177, 16187 and 16188 match in all 7964 returns. 8077 is not reproducible from it.
- The pair still shows sensitivity to a numerical perturbation of the same mathematical rule, but it is one draw and should be described that way.
- The 2.4x and 3.1x costs (`results.md:36,62,108`) use .049 as the baseline, so they should not be cited as PC against BP.

**D2. Medium: the header misdescribes the paper's K=2.** `cleanrl/ppo_continuous_action_sepclip_rglru_tpc_v2.py:5`, and `ppo_derivation.md:30`

Working Eq. 48-53 with alpha 1, beta .9 and the forward-update errors of Appendix B, on the paper's chain, with g0 the output force at feedforward values and o1 the readout after step one:

- The recurrent error at K=2 is exactly -J^T g0, as v2 has it.
- The readout error at K=2 is -(.9 g0 + g(o1)). It carries about 1.9x magnitude and a moved-point term. In v2 the readout is exactly BP.

So v2 on the paper's chain would be BP at any nudge, and its only finite-nudge effect exists because of the skip connection. The nudge arms do not test the paper's non-BP behaviour.

**D3. Medium: displacement is misused as the sign of nonlinearity.** `results.md:111`

Displacement does not predict departure from BP (16321, phase medians from 0 to 8M):

| Arm and trunk | `moved_h` | Cosine of `first` to BP | Norm ratio of `first` |
|---|---|---|---|
| Frozen actor, exact BP | .57 to 1.54 | exact by parity | exact by parity |
| Nudge 1 actor | .74 to 2.04 | .86 to .98 | .87 to .97 |
| Nudge 1 critic | .39 to 1.07 | **.07 to .37** | **5.6 to 8.3** |

The frozen arm reports over unit movement while equal to BP. Those moves are bookkeeping and are never read. The critic, with the smallest movement, departs most. Curvature matters, not distance.

**D4. Low: the cost figure is slightly low.** `results.md:6,109`

- From exact medians (16321), nudge 1 is 1.162x and nudge 1e-3 is 1.166x, against the claimed 1.15x from three-digit rounding. Frozen at 1.045x is confirmed.
- See "Cost" below for what the figure covers.

**D5. Low: the parity harness does not start its arms at identical parameters.** `benchmarks/tpc_rtrl_v1/update_parity_v2.py:59-60`, `update_parity.py` `Arm.__init__`

- `traj_params` is 8.8e-17 at step 0 for frozen float64, despite bit-identical same-parameter gradients. It reaches .0034 in float64 and .0100 in float32 by step 199.
- Inferred cause: the deep copy goes through `normalize_matrices` a second time.
- This does not affect the same-parameter claim, and the trainer equality is separate evidence. `results.md` does not report the gap.
- It is useful data: rounding-level separation stays near 1e-7 through step 20 in float32 and reaches .0027 by step 50 on a fixed batch.

**D6. Low: test coverage.** `tests/test_sepclip_rglru_tpc_v2.py`

- `:108-115` asserts only that `actor.cell.Lambda` differs, though its docstring claims more. v2 has no trace derivative test.
- v1's finite-difference test (`tests/test_sepclip_rglru_tpc_v1.py:70`) covers a nearly identical class. The diff of that class between versions is 5 lines, which I did not inspect.
- Nothing pins the value of h's live force, or whether inference lowers the energy.

### Checked, no defect

- **Temporal credit table** (`v2:8-9`). I derived the Eq. 27 immediate terms for Lambda, W_a, b_a, W_z, b_z, W_in and b_in by hand against `track` (`v2:320-345`), and they match. Readout, gate, trunk and head have no path through time, because the cell reads raw observations. The update form matches Eq. 28 without the 1/H weight, a declared deviation. Predictive rollout is respected: z is never replaced by an inferred value.
- **Only `first` differs** (`v2:5-6`). All other blocks log cosine and norm ratio of 1.00 throughout 16189 and 16190.
- **Clip coupling**, my own hypothesis, is refuted. I expected the inflated `first` gradient to scale the trunk's other blocks through the shared clip group (`v2:942-946`). Epoch-mean critic norm exceeds .5 in only .6% of rollouts at nudge 1, and never for the actor. Epoch means could hide an individual clipped step.
- **Forward-update convention.** Errors against unmoved parents and the head credit at feedforward values match Appendix B.

## Is v2 a correct tPC?

**Frozen energy: no independent content.** `error_b = -n dE/db`, `error_h = -n (J^T dE/db + dE/dh)`, and each parameter is credited with `-error / n` (`v2:637-670`). The nudge n cancels, and what remains is reverse-mode differentiation with detached nodes. It does match Proposition 1's fixed-prediction equilibrium, because that system is triangular and one sweep solves it. `results.md:108` should read "the implementation is correct", not "tPC can reproduce BP learning". `test_frozen_energy_is_exact_at_any_nudge` holds by construction once the signs are right. Retire this arm once its check has passed.

**Live: a legitimate member of the family, but not the paper's operating point.**

- It is one reverse Gauss-Seidel sweep with step 1 on the same F. There is no iteration or momentum, the weights are unit, and there is no convergence.
- The header's Z-IL label is from outside the paper, and I did not check it against Song et al.
- Filtering (Section 4.5), one of the paper's practical reasons for keeping inference, is not available here.

## What the nudge means

Because h, b and gate*r enter only through their sum d (`v2:380-382`), dE/dh = dE/db = G(d) and dE/dr = gate * G(d). The live direct force is therefore:

`direct_h = G(d - n (1 + gate^2) G(d))`

That is, h's direct force is read after one explicit descent step on the output loss in direction space (derived from the code). The nudge is that step size per sample, and it does nothing else. Its effect is extragradient-like for the first stage only: to first order the force is G - n' H G, where n' = n(1 + gate^2) and H is the Hessian with respect to d.

- **Nudge is not dimensionless.** E is in normalized value or advantage units and is per-sample, so a fixed n means different things by trunk and by training phase.
- **Critic.** The Gauss-Newton part of H gives a residual factor of about (1 - n vf_coef kappa), where kappa = |dV/dd|^2 (kappa is not logged). The critic's direction-space sensitivity is high, so n = 1 likely overshoots per sample (inferred). `moved_critic_b` is only about .08 and yet the `first` norm rises 6 to 8x. Consistently, b's displacement and the value loss imply a residual of the logged order under a kappa of about 14.
- **Simple scalar overshoot does not fit the whole picture.** A uniform factor of about -6 would make the cosine negative, while it is +.07 to +.37. Sample-varying factors breaking the batch's cancellation may explain this. That is a hypothesis, not a measurement.
- **Nudge 1e-3 is the BP limit for the critic only.** Critic `first` cosine is 1.00 and actor `first` is .983 to .997. Mean displacement is about 3e-4, so an angle near 0.1 rad is surprising for a smooth loss. The clip kink, noted at `ppo_derivation.md:43-44`, or heavy-tailed Beta scores are candidates, neither measured.

## Cost

- **What it covers.** `timing/update_s` spans all 10 replays, clipping, Adam and `normalize_matrices`, with a CUDA synchronize (`v2:1121`, `timing.py:69`). So the ratio does cover the full update step, and 1.05x and 1.18x replay-only figures agree with it.
- **What it leaves out.** Traces are the same for both rules. PC saves none of them, as `results.md:38` already says.
- **Whole loop (16321).** Live PC adds about .0043 s per rollout, about 1.5% of the sum of phase medians. Interval SPS differs by .3%, about the same as the env-time differences between the concurrent runs.
- **Means.** Update-time means are 1.09x and 1.10x for the live arms, because a first update of about 5.8 s is common to all arms.
- **Audits** add about .003 s on audit rollouts. These median-level figures align rollouts by index, so they are approximate.
- Each ratio comes from one concurrent run.

## Reading of 16187 to 16190

| Arm | Last-20 | T160 median | T160 mean | Falls after 6M | Mean over all episodes |
|---|---:|---:|---:|---:|---:|
| BP, Inductor (inferred), 16047 | 8077 | 8118 | 8046 | 10 | 5607 |
| BP, 16187, and frozen, 16188 | 6776 | 7289 | 7002 | 107 | 5033 |
| Nudge 1e-3, 16189 | 5462 | 5517 | 5461 | 7 | 4144 |
| Nudge 1, 16190 | 7955 | 7904 | 7695 | 56 | 5579 |

- **Last-20 overstates the gaps.** The BP pair is 1301 apart on last-20 and 829 on T160 median, since 6776 is pulled down by falls. The reported CI95 of 776 is within-window spread, not seed noise.
- **Nudge 1 lies inside the BP pair** on every column, so it gives no evidence of a gain.
- **Nudge 1e-3 is about 1770 below the lower BP run on T160 median.** The gap exceeds the only same-rule pair, but one pair sets no threshold, so `results.md:110` stands.
- **The arm that changes least shows how far arm-level metrics can move.** Nudge 1e-3 has critic gradients at cosine 1.00 to BP and yet EV of .84 to .93 at 2-8M against BP's .98. Value loss is lower at the same time, .0012 against .0036 to .0044. So EV moved through the trajectory and target variance, not the credit rule. This also bears on Review 2.
- **Context:** the control SepClip arm A scores 8923 (`results.md:13`), above every RG-LRU arm here, on one seed each.

## Critic memory

The comparison that `diagnostics.md:116` set out in advance was not reported in the result section, so I ran it.

| 16321 | Critic with memory, C | Control, O | No memory, N | Both recurrent, R |
|---|---:|---:|---:|---:|
| Clean-rollout 1-EV, 1-4M | .064 | .138 | .153 | .148 |
| Clean-rollout 1-EV, 4-8M | .048 | .074 | .078 | .080 |
| Median 1-EV by fifth | .080 .026 .019 .018 .017 | .120 .052 .032 .028 .040 | .164 .020 .025 .031 .032 | .227 .057 .063 .074 .073 |
| T160 median | 9660 | 9326 | 8861 | 9149 |
| T160 mean | 9138 | 9149 | 8746 | 8999 |
| Falls after 6M | 88 | 52 | 50 | 12 |

My C, O and R values reproduce the doc's fall counts and its clean-rollout figures. Clean rollouts are a minority: 41 of 183 for N at 1-4M, and 50 of 244 for C at 4-8M.

**What supports "implicated":** clean-rollout 1-EV returns to the control's level without memory, in both phases. At matched return, clean 1-EV for N sits nearer O at 8000-9000 (.078 and .066, against O .097 and .069, C .059 and .048). At 5000-6000 it sits nearer C (.100 and .089, against C .089 and .038, O .163 and .126). Bands hold 7 to 57 rollouts.

**What weakens the wider reading:**

1. **The doc's summary depends on means** (D7). `diagnostics.md:134` says 1-EV returns to control from the third fifth. Those figures are means; by medians N is below O in fifths 2, 3 and 5, and lowest of all in fifth 2.
2. **Part of the early effect is not memory.** T160 median at 1M, 2M and 3.2M: C 2795, 5223, 6808; N 2661, 5056, 6343; O 2481, 4799, 6213. N falls behind O only by 4M.
3. **Falls do not follow memory.** R has the same recurrent critic branch and only 12 falls. `diagnostics.md:134` credits recurrent links with the rise in falls, which holds at most in combination with a Markov actor.
4. **The linear probe sees nothing memory-specific.** `critic_return_r2_hidden_z` minus `_hidden` from 1M onward is about 0 to .004 for C and .003 to .012 for N. It is linear and noisy, so this is weak.
5. **EV is partly self-referential** (derived). R - V is the GAE advantage, built from the critic's own values. A slowly varying value error e contributes about -(1 - gamma) / (1 - gamma lambda) e = -.17 e, so EV barely sees it. Memory can add exactly such slow components, though with p50 about 2.9 and max about 46 steps this may be small. EV also depends on Var(R), which falls change.

**D7. Low: the pre-registered comparison was skipped.** `diagnostics.md:116` against `:128-134`. Findings 1 to 3 above should be added.

**Judgment:** keep "implicated, not proven", and narrow it to "memory is associated with lower clean-rollout 1-EV in one triad; value accuracy and advantage quality are unmeasured".

## Next actions

### tPC: one paired-fork mechanism audit, same seed

Separates nudge 1 from BP on identical states, so no return pair is involved.

New script `benchmarks/tpc_rtrl_v1/rule_fork_v1.py`, importing the v2 trainer. One 8M HalfCheetah job, seed 1, with the driver on BP.

**Fork.** Every 8th rollout, about 60 forks, copy parameters, Adam state, traces, anchors and batch. Run one full 10-epoch update for each of BP, frozen, nudge 1e-3 and nudge 1. Discard the forks; the driver continues. One rollout is the right horizon: at 20 steps rounding separation is about 1e-7 in float32, against .07 for nudge 1 in `update_parity_v2.json`. By 50 steps it reaches .0027.

**Measure before the update, per trunk, per sample:**

- Transfer: sum G(d') . G(d) / sum |G(d)|^2, and the fraction of samples with negative dot product.
- Overshoot: fraction with E(d') > E(d), and fraction where the energy F rises after the sweep. A rise means the step is not inference at that nudge.
- Actor: fraction of samples crossing the clip boundary between d and d', with displacement quantiles.

**Measure after the update, on the next driver rollout, held out from every fork:**

- Value error against the reward-only target defined under Review 2's action.
- Each fork's actor: one rollout with common seeds, mean reward per step, about .2 s per arm.

**Controls and decision.** Frozen must equal BP exactly, or the harness is broken. Using a 16-rollout moving-block bootstrap on paired log ratios and differences:

- If neither held-out critic error nor actor reward separates from BP in nudge 1's favour, close the nudge line and record the mechanism.
- If it separates, name it for what it is, a first-stage lookahead, and write a version that applies it deliberately with a dimensionless step. The fork sets that step's scale from the kappa it measures.
- If the 1e-3 arm's actor crossing fraction is high, that explains its non-BP cosine.

Before that, correct `results.md` per D1 to D4.

### Critic: one shadow-critic run

Best single diagnostic. It removes trajectory divergence, which is the flaw in every comparison so far.

New file `cleanrl/ppo_continuous_action_sepclip_rtu_critic_probe_v1.py`, from v4, one job at `--max-parallel-runs 1`. Models need not be saved, and v4 rejects saving recurrent models anyway (`v4:1181`).

**Setup.** O's exact configuration drives the Markov actor and collects the data, using its own Markov critic. Two shadow critics train in the same process on the same rollouts, with the same minibatch indices: S, the branch with links cut, and Z, the branch with memory. Each has its own Adam, clip groups, traces, bootstraps and GAE targets. Shadow values never reach the actor.

Log per rollout for each critic, on the fresh rollout **before** any update on it:

1. **Reward-only target.** G_t = sum over k < 512 of gamma^k r_{t+k}, in the run's normalized rewards, for windows holding no end of episode. Error e_t = V_t - gamma^512 V_{t+512} - G_t. gamma^512 is about .006, so self-reference is minimal.
2. **Value error.** FVU = mean e^2 / Var(G), split into between-env and within-env parts to separate slow gait errors from fast ones. Also the distance of GAE targets from the same reward-only target.
3. **Advantages,** all using the actor's score on the same samples: std and lag-1 autocorrelation; cosine of each critic's policy gradient between two 8-env halves; cosine to the driver's gradient; cosine to the gradient using G - V as advantage.
4. **Use of memory.** Var(V(x, z) - V(x, z shuffled across envs)) / Var(G), for Z only. Also Var(R), pre-update residual and EV, so the EV result can be compared directly.

**Decision,** by moving-block bootstrap of paired log ratios over 1-8M:

- Memory improves targets only if Z's FVU is below both S's and the driver's.
- Memory improves advantages only if the gradient cosines also rise.
- If Z's EV improves and FVU does not, the EV gain is self-reference or target variance, and it gives a streaming critic no support.
- Limit: O's data excludes any feedback through C's actor. If memory shows no gain, only then repeat once with Z driving.

## Not checked

- The pre-edit v1 source, so D1's path difference stays inferred. The unexplained absence of the warning from `value_step` also limits it.
- Live values of kappa, the transfer ratio and kink crossings. These were derived or inferred, and no model exists to measure them.
- Z-IL against Song et al., and whether full paper figures add anything beyond their captions. I read all prose, equations, tables and appendices except the reference list and the final part of G.6.
- `ablation/`, `diag_snr/` and `diag_kl/` claims in `diagnostics.md`, beyond the items reproduced above.
- Hopper and Walker2d, and any effect on seeds other than 1.
- No separate red-team subagent reviewed this document.

Side effect: job 16321 used the repository's scalar reader, which may write its gitignored `.cache/tfevents_scalars`.
