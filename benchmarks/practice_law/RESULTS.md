# A law for how pay grows with practice

## Criteria, written before any curve was looked at (only tag names and point counts had been read)

**Evidence.** Recorded `charts/episodic_return` of Hopper-v4 and Walker2d-v4 runs. No other task in `runs/` has usable learning curves
(bandits have 11 points, the synthetic streams do not learn). HalfCheetah, or any run whose task is not certain, is left out.
A run counts if it is a training run with at least 1,000 episodes and 1M steps. Timing tests and exports are dropped by name.
*Changed after the inventory, before any curve:* 300k steps instead of 1M, which had dropped the only off-policy runs (`xenv`).

**Task.** Practice is environment steps. From the first 1%, 3%, 10%, 30% of a run, forecast the mean return in a window of +-5% around 2, 4, 10
times that practice, where it lies inside the run; and the mean return over the whole rest of the run, which is what a choice of practice needs.
A law sees the past as at most 40 rows of (practice, mean pay, standard error).

**Scores.** Two, both proper: CRPS in pay divided by one constant per task (median final return), and log score in nats.
Also coverage of the central 50% and 90% intervals. Scores are averaged within a run, then within a family of related methods, then over families.

**Fitting.** Each law may have at most 4 constants, chosen on a coarse grid by the mean log score of the fitting runs.
1. Held-out families: fit on all other families, both tasks.
2. Held-out task and family: fit on Hopper, test on Walker without the families in common, and the reverse.

**Decision.** A law is clearly beaten if the 90% bootstrap interval (over families) of its paired difference to another excludes zero on one
of the scores and the other does not favour it. Take the simplest law not clearly beaten which is scale-free, has finite expected value over a
life, allows late starts and needs no switch by kind of skill. If no law clearly beats staying put, that is the answer.

**Expected.** Staying put is hard to beat at 2 times. At 10 times from early starts laws win by 20 to 30% of CRPS. A random walk with a
damped trend in log practice does best on log score; a single Hill curve is overconfident, since policies stall and take off again. The present
belief is too wide above and beats staying put only from early starts. Constants carry over between the tasks at a cost under 10%. The log of
later over present pay is about normal with sd 1 at 10 times: finite mean, settled by 2,048 draws. The ceiling needs a prior early, not late.
These curves hardly ever show silence, so the take-off rate will be the weakest answer.

## Result

**Yes: a law beats the dumb baselines on held-out runs, by 23% of CRPS against the best of them, and by 0.85 nats per forecast.** 42 runs, 11 families, 164 starts.
CRPS in % of a task's final pay, mean of 2, 4, 10 times and the rest of the run. Brackets: 90% interval of the gap to the best baseline (slope in ln practice).

| Law | Log score, new family | CRPS, new family | Log score, new task and family | CRPS, new task and family |
|---|---|---|---|---|
| **jumps that may lose (chosen)** | **-4.96** [+.67 +1.1] | **17.7** [-6.7 -3.6] | -5.33 [+.80 +1.1] | 23.7 [-5.9 -2.6] |
| the same, with a ceiling | -5.12 | 18.1 | -5.14 | 22.3 |
| jumps, never lose | -5.15 | 17.6 | -5.27 | 25.5 |
| jumps, each skill its own rate | -5.37 | 20.6 | -5.37 | 20.3 |
| random walk with drift | -5.09 | 18.9 | -5.50 | 26.9 |
| walk pulled to an unknown ceiling | -5.08 | 18.3 | -5.59 | 28.1 |
| walk with a remembered slope | -5.16 | 19.5 | -5.48 | 25.4 |
| Hill curve | -5.69 | 26.6 | -5.94 | 31.7 |
| self-feeding growth | -6.19 | 28.6 | -6.42 | 35.5 |
| present belief, told pay only | -5.51 | 38.0 | -5.56 | 38.0 |
| stays where it is | -5.97 | 24.7 | -6.31 | 30.0 |
| slope in practice | -5.89 | 37.5 | -6.06 | 39.5 |
| slope in ln practice | -5.81 | 22.9 | -6.26 | 28.1 |

- For the rest of the run alone, the gain on a new task is gone: CRPS 40.9 against 40.0 for the slope in ln practice (new family: 26.4 against 35.0).
- Coverage of the 50% and 90% intervals: 48% and 87% on new families, 40% and 84% on a new task.
- **Curves with a ceiling fail.** Hill and self-feeding growth do no better than staying put on CRPS. Policies stall and take off again; one curve cannot.
- **The slope just seen says nothing about the next** (regression on 1,221 pairs). That is why independent jumps suffice, and why the slope baselines are poor.

## The law

(Superseded: see the correction at the end.)

`z = asinh(gain / 10 spreads)`, gain and spread measured from unpractised pay. z rests and jumps at rate 4 per unit of ln practice; a tenth of the jumps
lose, never past zero; sizes are exponential with mean 0.2. Code: `practice_law.py`. 4.0 ms for one record and 35 skills x 2,048 draws x 24 times on one core.
It gives the scores of the tested version (-4.95, 18.7 against -4.96, 18.6, constants fitted on all runs). Other units of pay change nothing.

## The three questions

1. **Take-off after silence.** All 42 runs passed 10 spreads in the end, so these data hold no dud. While silent the rate is 0.54 [.47 .63] per unit of ln practice:
   31%, 52%, 71% by 2, 4, 10 times the practice so far. It rises with silence (.24, .50, 1.20, 1.81 per successive unit), which fits runs that are known to work, not duds.
2. **Upper tail.** Recorded later / present gain at 10 times: mean 6.2, median 4.3, 95% 18, largest 65. Tail index about 2 (105 pairs, crude): the mean is finite, the variance
   doubtful. In the law the index is 5. The mean over the rest settles to 3.3% with 2,048 draws. Letting the unit be unknown within a factor of 100 brings the bad tail back.
3. **Ceiling.** Pay seen bounds it from below only. A ceiling with its own exponential prior wins on a new task (log score +.04 to +.41), loses on new families (-.24 to -.10),
   and takes the weakest value on the grid. So none is in the law. The price: without one, mean forecasts run high, see below.

## Silent skills, and fast or slow

Chance that a take-off is still to come within 1,000 episodes, past 10 spreads (30 in brackets). Constants fitted on all runs. Not used for choosing.
Lean, new family: truth less mean forecast in % of final pay at 10 times / over the rest (minus: too fast), and ln(truth / median forecast) over the rest (plus: too slow).

| Law | 1 | 3 | 10 | 30 | 100 | lean of mean | of median |
|---|---|---|---|---|---|---|---|
| **chosen** | 1.00 (.98) | 1.00 (.95) | .99 (.86) | .95 (.66) | .78 (.33) | -15 / -42 | +.04 |
| with a ceiling | .81 (.63) | .81 (.62) | .80 (.58) | .77 (.49) | .69 (.30) | -14 / -26 | +.20 |
| jumps, never lose | 1.00 (.99) | 1.00 (.97) | .99 (.89) | .95 (.72) | .78 (.40) | -42 / -110 | -.09 |
| own rates | .96 (.89) | .88 (.70) | .72 (.45) | .54 (.26) | .35 (.12) | -33 / -88 | +.57 |
| walk | 1.00 (.97) | .99 (.94) | .98 (.84) | .94 (.66) | .80 (.31) | -5 / -19 | +.06 |
| walk to a ceiling | 1.00 (.99) | 1.00 (.98) | 1.00 (.94) | .98 (.83) | .91 (.57) | -15 / -18 | +.09 |
| remembered slope | .99 (.94) | .98 (.90) | .96 (.81) | .90 (.65) | .78 (.36) | -11 / -31 | +.07 |
| Hill | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (.99) | .95 (.91) | -50 / -6 | +.12 |
| self-feeding | 1.00 (.84) | 1.00 (.85) | .98 (.83) | .94 (.76) | .76 (.61) | -10 / +23 | +.56 |
| present belief | .29 (.21) | .21 (.13) | .09 (.05) | .02 (.00) | .00 (.00) | -72 / -239 | -.10 |
| stays | .79 (.69) | .79 (.68) | .79 (.66) | .77 (.63) | .76 (.58) | +37 / +48 | +1.29 |
| slope | .77 (.62) | .77 (.60) | .76 (.59) | .74 (.53) | .72 (.47) | -25 / -62 | -.11 |
| slope in ln practice | .76 (.59) | .75 (.56) | .75 (.54) | .73 (.49) | .70 (.41) | +24 / +30 | +.82 |

**The chosen law leans fast in the mean**: by 42% of final pay over the rest on new families, by 102% on a new task. Its median is about right (+.04, -.17).

## Limits

- **The structure was chosen in three rounds on these same runs.** Only the constants are truly held out. The jump law and the unit of 10 spreads were suggested by both tasks.
- These are whole policies, not skills, and all learn. A share of skills that never pay must come from elsewhere; the law itself hardly gives up on silence.
- 11 families are at most 11 independent cases, many share PPO code and seed 1. Two tasks are one test of transfer each way.
- `unit` does not carry over well: alone fitted on one task, it is picked 3 times off. Three times too large: CRPS 25.6 instead of 18.6. Three times too small: 18.3.
- The clock starts with the run. Skills that inherit ability from shared networks start later than their own count says; not tested.
- Practice was steps here and episodes in the class. Practice in very noisy single episodes was not tested: rows were means of many.
- *Changed after seeing scores:* wider grids for the baselines (they had sat at the edge), CRPS with constants chosen by CRPS (log score alone inflated all CRPS, the baselines' most),
  and a unit fixed for all, after an unknown one had failed.

Jobs: 47312, 47313 curves, 47314 first look, 47319 to 47322 rounds 1 and 2, 47328 round 3, 47332 last round, 47334 questions, 47335 check.
Order: `curves.py`, `compare.py`, `judge.py`, `questions.py`, `check.py`. Tables in `/var/tmp/practice_law`.

# CommonBelief: duds and sharing inferred within a life

35 skills under the law above, its constants untouched, with three unknowns common to all, each uniform on [0, 1]: `a` the share of live skills,
`b` the share of live skills that pay, `s` how much practice elsewhere counts. Practice of a skill is its own plus `s` times all other.

## Criteria, written before the class was run

Lives of 300 episodes, practice spread unevenly: shares of the 35 skills drawn from a Dirichlet with weight 0.3 each, in stretches of 1 to 10 episodes.
Looks at 10, 30, 100, 300 episodes.

1. **Calibration**, 200 lives drawn from the model. The 50% and 90% intervals of a, b, s hold 40 to 60% and 84 to 96% of truths (3 standard errors), mean place .44 to .56.
   For `later()` at 10, 100 and 700 more practices over all skills, places being randomised where draws tie: within 5 points, mean place .47 to .53.
2. **Honest integration.** Twice the nodes for s move no posterior mean by more than .02.
3. **The trap.** World outside the model: the pay of all skills rises with total episodes whoever practises, no skill gains by its own practice, nothing moves.
   Own credit = forecast after 100 more practices of a skill, less the forecast for it after 100 episodes elsewhere. Truth 0. It must fall below a quarter of what
   the same belief with s held at 0 credits, by episode 100. The same in lives from the model with s above .5: credit within a factor 1.5 of the truth.
4. **Lean**, 1 of 34 skills pays: forecast over truth of the mean gain over the rest of 1,000 episodes, summed over the 34 skills, for independent laws and for this belief.
   Twice: courses from the law, and the two paying courses taken from recorded Hopper and Walker runs. Aim: within a factor 2.
5. **Silence.** Chance to pay and expected gain of an untouched skill after 5, 10, 30 duds in a row, with 3 or 10 practices each, still or moving without pay. Reported, no bar.
6. **Told apart.** Two unknowns are not told apart at 300 episodes if their posterior correlation is beyond .7 either way in the median life, or if the median posterior
   sd of one is above .22 (prior: .29).
7. Other broken worlds, reported without a bar: sharing within groups of 5 only; skills that forget when left alone; take-off only after 20 own practices, then smooth.
8. One record and 35 calls of `later()` at 24 times under 50 ms on one core.

**Expected.** a is learned best, b only as well as there are live skills, s poorly unless left skills come back changed. Learning a and b removes most of the lean that comes
from duds, none of the lean of a paying course. The trap is passed late, since at 10 episodes s is a guess.

## Results of CommonBelief

(Of the one-stage class, superseded by the correction at the end.) `common_belief.py`, frozen (sha256 `27deca10...`), checked by `check_common.py`. **It is right about its own model and wrong about late starters: a skill that shows nothing for 5 practices
is taken for dead (chance to pay below .0001).** Gains are in unpractised spreads.

**1, 2. Calibration and integration: pass**, after two faults of the first version were mended (the grid made jumps a fifth too large, which `PracticeLaw.record` did until the correction below;
rounding ln practice to .01 forbade jumps late in a life). Intervals of a, b, s at all four looks: 50% hold 44 to 55%, 90% hold 88 to 92%, mean place .45 to .51.
`later()`: 51 to 52%, 90 to 92%, .50 to .51. Twice the nodes for s: no change in three decimals.

**3. The trap: passed by the letter, not in spirit.** Gain credited to 100 own practices after 10 / 30 / 100 / 300 episodes:

| World | truth | belief | with s held at 0 | posterior mean of s |
|---|---|---|---|---|
| pay of all rises, nothing moves | 0 | 149 / 163 / 214 / 223 | 321 / 473 / 1,165 / 2,195 | .47 / .51 / .42 / .34 |
| pay and movement of all rise | 0 | 108 / 92 / 86 / 66 | 333 / 464 / 890 / 2,206 | .60 / .71 / .74 / .76 |
| the model, s above .5 (240 lives) | 57 / 55 / 93 / 57 | 88 / 73 / 68 / 63 | 238 / 309 / 616 / 1,318 | .56 / .66 / .70 / .72 |

In the first world s goes the wrong way: a skill that pays must be live, so its still movement argues for little practice. In the model the bar of 1.5 is missed at 10 episodes (1.55).

**4. Lean, 1 of 34 pays: fail.** Forecast over truth, summed over the 34, at 10 / 30 / 100 / 300 episodes:
- Courses from the law: independent laws 39 / 37 / 32 / 26, common belief **6.8 / 4.8 / 3.1 / 2.3**.
- Recorded paying courses: 1,169 / 1,088 / 905 / 703 against 198 / 132 / 76 / 47. The truth is a small difference here (payer +181, the falling others -123).
- What is left sits in the 33 that do not pay. The recorded payer alone: 1.8 / 1.2 / .9 / .8 times the truth, against 10.5 / 9.7 / 8.7 / 6.9 with independent laws.

**5. Silence.** Chance to pay (expected gain) of an untouched skill: .25 (416) at first. After 5 / 10 / 30 duds with 3 practices each:
still .072 / .042 / .016 (127 / 80 / 31), moving without pay .127 / .079 / .032 (202 / 120 / 47). With 10 practices each nearly the same.

**6. Told apart: yes in the median life**, posterior correlations are 0 and median sds at 300 episodes .10, .14, .15 (prior .29).
Not where few skills are live (a below .2, 48 lives): b .24 and s .23, so b and s stay near their prior there, each by itself, not mixed up with each other.

**7. Broken worlds** (60 lives each).
- Sharing in groups of five: s settles at .12, forecasts stay calibrated.
- Forgetting: s goes to 0, forecasts run 2.4 to 4.5 times too high at 300 episodes.
- Take-off after 20 practices, then smooth to a ceiling: a is put at .11 to .25 instead of .5, forecasts for 700 practices 11 to 24 times too high.

**One skill of 34 pays and is silent for 10 practices, then takes off** (30 spreads at 20). 40 lives each; 0, 5 or 15 others given up before, after 3 or 10 practices.
- Chance that it pays after 5 and after 10 silent practices: **below .0001 in every case**, against .17 / .06 / .03 for an untouched skill. A rule that follows the belief leaves it.
- If practised on regardless: .84 to .93 at 12 practices, 1.00 at 15.
- One that starts at once: 1.00 from 5 practices on.
- Why: at 4 jumps per unit of ln practice, two signals and 5 silent practices, a live skill is that still with a chance near e^-19. The law was scored on runs that all work, where no
  rival explanation of silence existed. The recorded runs passed 10 spreads at a rate of only .54 per unit of ln practice of silence. Next to a dead alternative this rate decides.

**8. Cost: 13 ms at worst** for one record and 35 x 2,048 draws x 24 times on one core.

Jobs 47347, 47348, 47357, 47362 (versions before the freeze), 47368, 47378, 47388 (frozen class). 47368 took 5 minutes, not one.
`later(skill, more, elsewhere=0)` also takes practice of other skills, which the trap needs.

# Correction: a law in two stages

A live skill rests until it starts, at a constant hazard `h` per unit of ln practice; then it jumps as before. One start for movement and pay.

## Criteria, written before any fit

- **At most 4 constants: h, rate, jump, down.** Fixed: unit 10 and wobble .1. (The law reported above had 5 fitted ones, against my own rule of 4.) The rival is the old law fitted
  on the same terms: rate, jump, down.
- **Clock.** `h` depends on when practice begins, so both laws count practice in unpractised episodes, as the class does: steps over the mean length of the first episodes.
  Before, the filter let one unit of ln practice pass before the first row, whatever came before it. The first rows stand at 5 to 700 episodes.
- **h is read from the time to leave rest**: resting is a state of the filter, whose rows carry the noise of the early episodes. Next to the value chosen by forecasts, h is
  also estimated by the likelihood of the whole courses.
- **Decision.** The same held-out folds, scores and bootstrap. If the old law clearly beats it on either fold by the rule at the top, stop. Else it replaces the old law.
- **Selection.** h again with each course's likelihood divided by the chance to have started within the run: what h would be if runs that did not start had been thrown away.
  Reported, not used.
- **Checks of CommonBelief** as before, constants a, b, s uniform. No bar for the late starter: frozen whatever comes out.

**Expected.** h of .1 to .3 on this clock. No clear difference in scores, since few forecasts start in silence. Late starters keep a chance of the order of an untouched skill's.

## Results of the correction

**The two-stage law is no worse, so it replaces the old law: start 1.6, rate 4, jump .2, down .1.** Constants chosen by held-out forecasts, as before. But the time at rest
in the recorded runs gives a hazard of .15, ten times lower, and that version is clearly worse. The two readings of the same runs conflict.

| Law | new family: log | CRPS | new task: log | CRPS |
|---|---|---|---|---|
| old law, 3 constants | -5.11 | 18.0 | -5.22 | 20.2 |
| **two-stage, h by forecasts (1.6)** | -5.05 | 18.1 | -5.16 | 20.4 |
| two-stage, h by time at rest (.15) | -5.10 | 18.5 | -5.30 | 20.6 |
| best simple baseline (`log_slope`) | -5.81 | 22.9 | -6.26 | 28.1 |

Minus the old law, 90% intervals over families (log: higher is better; CRPS: lower is better):
- h 1.6: family log [+.01, +.14], CRPS [-.04, +.39]; task log [-.02, +.15], CRPS [-.28, +.70].
- h .15: family log [-.17, +.23], CRPS [+.08, +1.1]; task log [-.15, -.01], CRPS [-.17, +.88].

For h 1.6, 50% intervals hold .50 (family) and .44 (task), 90% intervals .86 and .83. The mean over the rest of a run is 38 and 100 points of final pay too low.
Few forecasts test the start: 30 of 164 (22 runs) begin within 3 spreads of the floor. On those 1.6 is best too (log -4.63, old -4.65, h .1 -4.89).

**h by likelihood of whole courses: .15** [.11, .18], the same for both tasks, with any family left out and with other jump constants. Counting ln practice from one unit before
the first row gives .31, so the value depends on when practice is said to begin. Time at rest per course: median 7.1 units of ln practice, about 450 episodes; none started
before about 130.
**Why they conflict.** The hazard is not constant in ln practice in these runs: near 0 early, high late. Forecasts begin after thousands of episodes, where a start is near;
the likelihood also counts the long early rest. With 1.6, a chance of about e^-11 is given to the median recorded rest, so next to a dead alternative this class would give up on the typical
recorded run.

**Selection.** All recorded runs took off. If runs were kept only because they had started, h by likelihood is .02, the lowest value tried. If 10 / 25 / 50 / 75% of all runs never
started and were lost: .11 / .09 / .05 / .02. Not corrected for.

**The kernel repair** (jumps a fifth too large) changes practically nothing. The old law with 4 constants: new family -4.96, 17.7 before and after; new task -5.33, 23.7 to -5.32, 24.2.
Same constants. The other jump laws in the first table were not rerun with the repaired kernel.

### CommonBelief under the two-stage law

**Calibration: pass**, 200 lives. Intervals of a, b, s: 50% hold 47 to 57%, 90% hold 88 to 94%, mean place .46 to .51. `later()`: 49 to 52%, 90 to 91%, .50 to .51.
Twice the nodes for s and 20 start times instead of 8: no change in three decimals.

**Late starter** (silent for 10 practices). Chance that it pays after 5 / 10 silent practices, next to an untouched skill's after 5. The others were given up after 3 practices:

| Given up before | class (h 1.6) | untouched | h .15, not the class | untouched |
|---|---|---|---|---|
| 0 | .014 / .005 | .17 | .21 / .19 | .24 |
| 5 | .0008 / .0003 | .065 | .13 / .13 | .17 |
| 15 | .0001 / .0001 | .028 | .054 / .052 | .081 |

Below .0001 everywhere with the one-stage class. So with 1.6 it is still dropped: its gain forecast is 1.2% of an untouched skill's after 5 practices with none given up,
.1% or less after others were. With .15 the chance stays near an untouched skill's, but the gain forecast is only 3 to 13% of it, because the start is expected late.
If practised on regardless, .98 or more at 12 practices with either.

**Lean, 1 of 34 pays: still fails.** Forecast over truth at 10 / 30 / 100 / 300 episodes:
- Courses from the law: 6.7 / 4.8 / 3.1 / 2.0 (one-stage 6.8 / 4.8 / 3.1 / 2.3); independent laws 36 / 34 / 29 / 23.
- Recorded courses: 105 / 72 / 39 / 25 (one-stage 198 / 132 / 76 / 47); independent laws 619 / 574 / 472 / 384. The truth is a small difference here.
- The payer alone is now forecast too low on courses from the law: .22 / .24 / .35 / .43 of the truth.

**Silence.** Chance to pay of an untouched skill, .25 at first, after 5 / 10 / 30 duds with 3 practices each: still .075 / .043 / .016, moving .139 / .090 / .037.
Its gain: 269 at first, then 81 / 46 / 19 and 138 / 93 / 34. The first dud itself: .008 / .004 / .001 and .042 / .025 / .010.

**The trap**, gain credited to 100 own practices at 10 / 30 / 100 / 300 episodes, truth 0: 90 / 79 / 103 / 124 when nothing moves, 69 / 53 / 39 / 33 when movement rises too.

**Cost:** median 14.5 ms, worst 24 ms for one record and 35 x `later()`. The broken worlds of point 7 were not rerun.

### State, for an exact price

`CommonBelief.state(skill)`, a and b integrated out, one row per sharing node `s`. The four chances add up to 1 over everything (checked, as were `common()` and `later()` against it).
- `dead (S,)`: rests for ever.
- `resting (S, 2)`: live, not started; without pay, paying. Its clock is all it has: started by clock t with chance 1 - exp(-START (t - seen)).
- `sinking (S, Z)`: started, does not pay, pay at floor - spread UNIT sinh(z).
- `paying (S, Z)`: started and pays, pay at floor + spread UNIT sinh(z).
- `seen (S,)`: the clock at the skill's own last episode, 0 if it had none. The state holds as of then. The clock now is max(0, 1 + ln(own + s others)), later if others were practised since.

### Freeze

`common_belief.py` sha256 `a4815c95...`, `practice_law.py` `69e224ec...`. These supersede the constants and the hash given above for the first law and class.
Jobs 47400, 47409, 47410, 47414, 47416, 47417 (scores, h), 47423 (class against the law), 47428, 47431, 47450 (cost), 47434 (calibration, starter; 8 minutes),
47444 (lean, silence, trap; 11 minutes), 47452 (state).
