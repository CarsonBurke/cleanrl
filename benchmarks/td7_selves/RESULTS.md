# Practice: TD7 that spends steps on skills it chooses itself

HalfCheetah-v4, seed 1, one run each, 1M steps. Files `cleanrl/td7/selves/td7_practice_value_v1.py`, `_v2.py`, `_v3.py`. About half the steps go to practice.

| job | run | 200k | 300k | 500k | 1M |
|---|---|---|---|---|---|
| earlier | td7_selves_v1_control | 13,064 | 16,176 | 16,704 | 17,486 |
| 46331 | v1 | 12,192 | 13,972 | 15,485 | 17,310 |
| 46332 | v1, pitch encoded | 12,759 | 13,657 | 15,102 | 17,001 |
| 46353 | v3, cancelled at 310k | 11,554 | 12,596 | | |
| 46369 | v3, same code run to the end | 11,600 | 12,600 | 27,600 | 4,190 |

v2 was never run: v3 contains its detector.

- The gap to the control is a third to a half of what wasted practice steps would cost, so practice helps the main policy a little and pays for less than it uses.
- The value used to choose practice does not predict later improvement better than shuffled choices, at lags of 10k to 100k steps. The test could only have seen a correlation
  above about 0.22 to 0.27, and says nothing about payoffs later than 100k steps.
- No clear harm to the critic from practice data. Two weak signs of worse action ranking at 500k in one run.
- v1 put 98% of practice into running backwards. With pitch encoded it learned to roll 32 turns, then stopped practising it.
- v3 found forward pitch unaided at 165k to 175k. At 300k its best practised policy made 129 turns and scored 12,718, level with its running policy at 12,733.
  It was cancelled for trailing the control at 300k. That was a bad reason: two earlier runs that later reached 26k to 30k also trailed then (13,989 and 13,779).
- Run to the end, v3 moved its paid policy from running to rolling between 330k and 400k, without being told that rolling exists. It logged 27,600 at 500k and up to 30,700
  at 560k, then collapsed to 1,500 by 650k.
- The collapse starts when MuJoCo reports unstable physics (560k to 600k). The largest critic target goes from 4,170 at 500k to 24,900 at 560k and 16.5 million at 600k.
  The likely cause is a few transitions with an absurd reward from a simulation that broke and was reset. That was read off the metrics, not isolated by an experiment.

## Scores at finer physics steps
Mean of 5 episodes, same policy, integrator step divided by 1, 2, 4, 8. Only the policies of v3 turn over.

| job | policy | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| 46356 | practice v1, 1M steps | 17,341 | 9,007 | 7,951 | 7,684 |
| 46370 | TD7 control (td7_infogain_v1_control), 300k | 14,770 | 8,912 | 8,593 | 8,366 |
| 46371 | same run, 600k | 16,217 | 9,380 | 8,659 | 8,605 |
| 46426 | practice v3, 400k, 184 turns | 22,312 | 17,457 | 13,133 | 11,486 |
| 46427 | practice v3, 500k, 216 turns | 25,579 | 19,640 | 13,209 | 11,646 |
| 46428 | practice v3, 600k, 301 turns | 45,467 | 19,819 | 13,479 | 11,516 |

- The rolling policy of v3 beats the control at every step size, by 35% at the finest. One seed. Its gains after 400k exist only at the coarse steps.
- At 600k the score of 45,467 is not physical: the body gains 9 times the energy its motors supply, and episodes range from 26,555 to 89,786.

- Ordinary running loses about half its score too, so the drop is not special to rolling or to practice.
- From 300k to 600k the control gained 1,447 at the standard step and 239 at an eighth of it.
- Two explanations are not separated: gaits that use integrator error, and policies failing because the dynamics differ from training. Training at the finer step would
  separate them. The benchmark score stays the one at the standard step; report the finer one beside it.

## v4: the break fix, and v3's success did not repeat (job 46435)
v4 ends the episode with no pay when the simulator breaks, and is otherwise v3. No step broke during its training, so it ran as v3 throughout, at the same seed.
Training on the GPU does not repeat exactly.

| run | 200k | 300k | 400k | 500k | 1M |
|---|---|---|---|---|---|
| v4 (46435) | 12,220 | 13,202 | 14,064 | 14,592 | 16,690 |
| v3 (46369) | 11,524 | 13,741 | 21,949 | 25,385 | 2,350 |

- **One run in two rolled.** v3's 25k to 30k is something the method can do, not what it usually does. v4 ended below the TD7 control (about 17,500).
- v4 learned pitch by 100k, then the plan cut it to about 1% of practice from 88k on, because a flat spell of 3k steps was forecast to last for ever.
- Finer steps (jobs 46481 to 46484, integrator step divided by 1, 2, 4, 8): 400k 13,418 / 8,932 / 7,839 / 7,897; 600k 15,503 / 9,468 / 8,426 / 8,150;
  800k 14,993 / 8,107 / 6,748 / 7,004; 1M 17,222 / 10,200 / 8,972 / 8,377. That is ordinary running, level with the control.

**How the simulator breaks** (v3's saved policies with exploration noise, jobs 46431, 46433). Episodes with a break: 0 of 300 at 400k, 2 of 300 at 500k. At 600k,
25 and 37 of 100 for the paid policy. MuJoCo's reset pays -12,600 to -30,000 in one step. The step before it gives no warning and can pay up to 19 million either
way. v4 reads a break from the energy balance; that rule flagged nothing up to 400k and flagged every 600k break 1 to 5 steps before the warning. That these
steps caused the collapse fits in time and size, but is still inferred. The fix is untested in training.

**What slowed v3 down.** Pitch was held to 8 to 20% of practice from 105k to 200k. Rolling came to pay as much as running at about 270k, and the paid policy
took it up between 270k and 340k. At 300k, starting from rest, rolling with half its weight on pitch earned 16.3k against 12.9k for the paid policy, for two reasons
(job 46444, 40 starts):
- From rest, rolling is truly worth 134 less at a discount of 0.99, because spinning up costs pay first. At 0.995 it is worth 102 more. The benchmark counts all
  1,000 steps equally.
- From running, the critic rates rolling 413 lower when it is really 152 higher. That is a critic error, and a longer horizon does not address it.

**v5** (job 46449) changes one thing: a flat spell is forecast to last about as long again as it already has. Its predictions are in the file header.

### v5 to 1M steps (job 46449)
The paid policy turned to rolling between 400k and 440k. Evaluations at the standard step: 13.4k at 400k, 23.1k at 520k, 26.9k at 580k with no simulator break in any of them.
Of the runs that find pitch without being told of it, v3 and v5 rolled and v4 did not.

Mean of 5 episodes, integrator step divided by 1, 2, 4, 8 (jobs 46498 to 46500, 46522, 46523). Broken: episodes out of 200 in which the simulator broke at the standard
step (jobs 46506, 46508, 46524; 100 for the practised policy).

| policy | 1 | 2 | 4 | 8 | broken |
|---|---|---|---|---|---|
| paid, 400k | 13,329 | 8,130 | 7,233 | 6,847 | not counted |
| best practised, 400k, 145 turns | 15,176 | 11,471 | 10,206 | 9,385 | 0 |
| **paid, 500k, 170 turns** | **23,064** | **18,444** | **14,305** | **12,643** | **0** |
| paid, 600k | not a score | 20,311 | 14,882 | 11,994 | 34 |
| paid, 1M | not a score | 19,593 | 14,002 | 11,099 | 145 |

- **Best policy: the paid one at 500k**, 22,904 over 200 episodes with none broken. Checkpoints exist only every 100k. v3's at 400k is next (22,075, 0 of 100 broken); at 500k v3 broke 4 of 100.
- At 500k it beats the control's 600k policy at every step size, by 47% at the finest (12,643 against 8,605). v3 had 11,646 there. One run of v5.
- After 500k nothing is gained at the finest step. From 590k its evaluations break the simulator, and scores between -7,790 and 52,656 are not usable.
- The critic did not run away: the largest target was 8,969 at the end, with 131 broken episodes in training. v3 reached 16.5 million by 600k. That agrees with the
  idea that broken steps caused v3's collapse. It is one run, not a controlled comparison.
- **Both header predictions held.** Pitch was sustained from 256k and never fell below 20% of practice before 500k. The paid policy turned over within 200k steps: 171 turns at
  the 500k check, and 83% of its own longer stretches rolled at 420k to 440k. Turns were not logged between 400k and 500k.
- **They do not show that v5's change helped.** Replayed on this same life, v4's rule gives pitch as much practice or more (0.90 against 0.76 at 260k, 0.41 against 0.12 at 230k;
  jobs 46525, 46526). This life had no flat spell for the change to act on.

**Breaking pays, so a longer horizon would not stop it** (`break_price.py`, noiseless paid policy, 200 episodes from rest)

| policy | break chance per step, after step 200 | pay per step | worth at 0.99 | 0.995 | 0.998 | 0.999 | episode if ended at the break | raw score |
|---|---|---|---|---|---|---|---|---|
| 500k | 0 | 25.6 | 2,564 | 5,128 | 12,820 | 25,640 | 22,904 | 22,904 ± 35 |
| 600k | 2.2e-4 | 32.6 | 3,191 | 6,246 | 14,681 | 26,700 | 27,820 | 26,968 ± 533 |
| 700k | 7.0e-4 | 41.8 | 3,914 | 7,351 | 15,530 | 24,688 | 30,638 | 27,533 ± 1,121 |
| 800k | 11.1e-4 | 49.5 | 4,464 | 8,116 | 15,943 | 23,497 | 31,770 | 23,027 ± 1,615 |

- A break does not end the benchmark's episode. MuJoCo puts the body back at the start, which takes back the distance covered so far, and the episode goes on.
- Even if a break ended the episode, the faster policies would earn more. Only an unending horizon near 0.999 stops rewarding it, and only after 600k.

### v7 (job 46527, to 1M) and v8 (job 46538, stopped at about 750k)
v7's critic learns toward the mean of its two copies instead of the lower one. v8 also renews the target networks every 50 updates instead of 250. Both rolled.

Best policy of each run that did not break in 200 fresh noiseless episodes. Finer steps are means of 5 episodes.

| policy | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| **v8, 350k** | **24,525 ± 71** | 18,427 | 12,622 | 10,833 |
| v7, 375k | 24,228 ± 79 | 18,774 | 12,872 | 10,987 |
| v5, 500k | 22,904 ± 35 | 18,444 | 14,305 | 12,643 |

- One run each, seed 1. Checkpoints were chosen by whether they broke. v8's own pick on 50 episodes (375k, 24,980) broke once in 200, so the choice moved to 350k. The v5 and v7 numbers were confirmed independently, see below; v8 was not part of that check.
- The newer policies are better at the standard step and worse at the finest ones, so part of their lead is integration error.
- **From 400k on every checkpoint tried in either run broke in at least one episode.** Later training added nothing that counts.

| run | pitch sustained | pays as much as running | paid policy rolls | critic error, rolling minus running | predicted |
|---|---|---|---|---|---|
| v5 | 256k | 370k | 400k | -421 at 400k | |
| v7 | 157k | 190k | 200k | -355 at 200k | -450 to -250 |
| v8 | 165k | 230k | 230k | +79 at 300k | -150 to +150 |

Both predictions held and neither test was sharp. v5's error also lies in v7's band, and by 300k v8's paid policy was already rolling, so there was little left to compare.

**What the wait consists of** (`fork.py`). Learners restarted from v5's 300k networks lived 60k more steps with one change, two seeds each. Two seeds can detect about 2,100.

| change | pay of pitch-and-pay mixtures against no change |
|---|---|
| mean of twins | +2,488 |
| two updates per step | +2,115 |
| only practice | +1,569 |
| v8's critic | +1,547 |
| practice only at mixtures | +37 |
| no new data | -1,623 |
| pitch held to 30% of practice | -2,459 |

Slow learning from data already collected and the lower-twin critic explain more of the wait than which mixtures are practised.

**The proved target rule was not built as v10** (`ratio_rule.py`, `want_grid.py`). Replayed on six recorded lives, it gives pitch 0 to 6% of practice before pitch pays, under each of the five reference pays tried. The lives
that rolled gave it about 90%. The rule prices a skill by what it gives up now. It does not count what the price will be after practice, and it spends equally on wants that lead nowhere.

**v9** (a horizon of 500 steps) passes its test on frozen policies but was not run. At that horizon breaking still pays.

### Independent check of the practice claim, and two new controls
Done by an agent that did not write the trainer, with its own evaluator on the unmodified `gym.make("HalfCheetah-v4")`, 200 fresh starts (job 46591).

| policy | mean ± 95% | episodes with a simulator warning |
|---|---|---|
| v5, 500k | 22,994 ± 78 | 0 |
| v7, 300k | 23,181 ± 123 | 0 |
| v7, best unbroken | 24,115 ± 151 | 0 |
| v5, 1M | not a score | 112 |

New controls in `td7_practice_control_v1.py`, 5 evaluation episodes each:

| arm | job | 300k | 500k | 1M | paid policy rolls |
|---|---|---|---|---|---|
| v5 without practice | 46592 | 15.8k | 16.8k | 17.8k | no |
| practice in fixed shares, no plan | 46593 | 12.8k | 13.9k | 16.8k | no |

- Same code without practice does not roll, so encoding, network and break rule are not the cause, as far as one run can show.
- Practice without the plan learned to roll as a practised skill (149 turns at 1M) and the paid policy never took it up. Concentrating practice seems to matter. v4 had the plan and did not roll either.
- No bug was found that raises the score. The life never restores or branches the simulator. Evaluation steps feed nothing back into learning, by reading the code, but they are not in the step axis: by 500k about 255k for
  the curve and 345k for the sweeps, and from v7 on 50k more every 25k steps from 300k.

**What may be claimed.** In 4 of 5 single runs of successive versions with the plan, the paid policy moved to rolling. The best sound checkpoints score 23k to 24.5k, against 16k to 18k for controls. They were chosen on scores, and later
checkpoints break the simulator. The five runs are different versions at one seed, so 4 of 5 is not a success rate.

**The design was not blind to rolling.** No line of the default code names pitch, but the method was shaped after an oracle that practised pitch had rolled. The choices that could favour it most, in the reviewer's judgement:
- Wants are changes of observed coordinates, and pitch is the only observed one without a limit.
- The rule for "free" coordinates came after v1 dropped pitch. It gives pitch 49% of practice at the first plan, against 6% if uniform.
- The belief about growth came after pitch had been dropped at 32 turns.

So these runs do not show that the learner would find an unknown skill that nobody had seen.

**Defects, none affecting the runs above:**
- `--no-plan` draws by "free" while updates stay uniform.
- A broken step is stored with its next state equal to its state, which teaches the encoder a false transition.
- `life/mixed_return` includes the pay of the broken step.
- The backup lets the paid self continue as another self at every step, while the evaluated policy never switches, so its critic values a different policy.

### Breaks: charging for them does not work (v10, written and not launched)
**What a break costs.** In 30 recorded broken episodes the step in which MuJoCo puts the body back takes back all forward pay so far (-23,022 against 22,696 collected, for example). Breaks that only the energy rule catches take nothing back.
Even with a perfect forecast this price accepts some breaks: from v8's 375k to its 400k policy pay rises 5% for 4% broken episodes.

**The danger can be seen.** A head that predicts the chance of a break, trained on regenerated lives, ranks states out of sample with an AUC of mostly 0.8 to 0.96, and policies with a rank correlation of 0.85 to 0.96 once it has 11 breaks. Pay per step alone gives
0.96, so it mostly learns that faster is riskier.

**Training the actor against that head blinds it** (`fork_price.py`, from v8's networks, 60k more steps, two or three seeds, share of 100 episodes broken).

| learner | from 425k | from 500k | head's chance / true chance |
|---|---|---|---|
| no charge | 0.47 | 0.56 | not measured |
| charge (v10) | 0.44 | 0.55 | 0.0006 to 0.0024 / 0.06 |
| charge, no switching in the backup | 0.51 | 0.58 | 0.0008 to 0.0017 / 0.06 to 0.07 |
| charge, head fed by a danger estimate from the state only | 0.55 | 0.51 | 0.0005 to 0.0008 / 0.06 |
| four times the price, one seed | 0.48 | 0.29 | not measured |

Heads that the actor never trained against still see the danger. The likely cause is that a break comes every 4k to 8k steps, with thousands of actor updates in between. A veto by such a head is untested.
Switching in the backup explains neither late adoption nor breaking.

### Pay gained after 300k is mostly integration error
v8's paid policy, 20 episodes per cell, physics step divided by:

| checkpoint | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| 300k | 21,322 | 16,138 | 12,410 | 10,116 |
| 350k | 24,478 | 18,431 | 12,595 | 10,738 |
| 400k | 25,924 | 17,687 | 12,963 | 10,789 |
| 450k | breaks | 18,241 | 14,081 | 11,479 |
| 500k | breaks | 16,182 | 10,905 | 10,082 |
| 700k | breaks | 16,114 | 10,816 | 9,556 |

At the finest step the score stays between 9.5k and 11.5k from 300k on. Going for a higher standard score from here is mostly learning to use the coarse step, and that same step is what breaks. The controls score 7.4k to 8.6k there, so
rolling is really better, by much less than the standard score says. Best policy that counts: v8 at 350k, 24,480 on a second set of 200 episodes, none broken.

**Decision.** No more work on breaks. The benchmark score stays the reported number, always with the finest step beside it. The aim returns to how fast a life learns and what it earns while learning.

### Pay earned while learning: v7 passes the controls at 400k (`life_pay.py`)
All pay collected in the life, practice included, in millions, up to the given step. Episodes that broke count as 0. (Corrected: breaks are logged at every episode's end, so the totals are exact. An earlier version also dropped the sound episodes next to a break.)

| run | 100k | 200k | 300k | 400k | 500k | 700k | 1M |
|---|---|---|---|---|---|---|---|
| four controls | 0.49 to 0.55 | 1.67 to 1.72 | 3.07 to 3.10 | 4.56 to 4.69 | 6.12 to 6.33 | 9.29 to 9.68 | 14.1 to 14.8 |
| practice in fixed shares | 0.26 | 0.91 | 1.71 | 2.64 | 3.65 | 5.75 | 9.36 |
| v5 | 0.30 | 0.94 | 1.70 | 2.82 | 4.65 | 8.95 | 14.4 |
| v7 | 0.21 | 0.96 | 2.67 | **4.80** | **6.68** | **10.7** | **15.4** |
| v8 | 0.28 | 0.95 | 2.31 | 4.38 | **6.54** | **10.5** | |

- v7 passes all four controls at 400k, before any break, and stays ahead to 1M with every broken episode counted as 0: 15.4 against 14.1 to 14.8. v8 is ahead from 500k. Part of the pay after 300k is integration error.
- So one life with practice earned about 4% more than the best control, at one seed. That is not yet clear evidence. Total return over a life is the measure the whole effort is about.
- The debt is made in the first 200k steps, about 0.7M, when half of life is practice that does not pay. Each version repaid it sooner. One run each.
- A policy frozen before the breaks begin would collect the gain later. v8's 350k policy earns about 24.5k per episode against 16k to 18k for the controls. That is arithmetic, not a run.

### v11: v8 with two updates per step, against its own control (jobs 46741, 46742, to 500k)
**It learns to roll much sooner than v8. It has not been shown to earn more over its life than its control.** One seed each. Life pay in millions:

| run | 200k | 250k | 300k | 400k | 500k |
|---|---|---|---|---|---|
| v11, broken episodes as 0 | 1.54 | 2.62 | 3.61 | 5.65 | 7.91 |
| v11, also no episode above 26k counted | 1.54 | 2.62 | 3.41 | 3.90 | 4.05 |
| control v2 (two updates, no practice) | 1.93 | 2.68 | 3.50 | 5.17 | 6.85 |
| v8 (one update), broken as 0 | 0.95 | 1.49 | 2.31 | 4.38 | 6.54 |

- **Broken as 0 is not strict enough.** The detector sees outright failures of the simulator only. After 400k the episodes it calls sound pay 37,000 on average and up to 55,831, where the best policy that scored without breaks pays 24,480 and v11's finest-step score is 10,933. That pay
  is integration error. So the lead at 400k and 500k says nothing about learning. The limit of 26k was chosen after seeing these numbers and is only there to show how much hangs on them. The first broken episode is at 292,782, so the
  comparison is clean up to about 270k, where the two are level.
- The same doubt holds, less strongly, for v7 and v8 after 400k in the section above (13 and 12 episodes above 26k per 50k steps).
- Pitch was sustained at 114k and paid as much as running at 150k, as predicted beforehand. The control never rolled.
- Up to 292k none of the three fixes can have acted, so the 1.3M over v8 at 300k is the second update, plus luck. The control gained 0.4M from it.
- Scores, 200 episodes: v11 at 200k 21,655 ± 39, none broken, 9,433 at the finest step; control 14,155 and 7,809 at 200k, 17,313 and 7,295 at 300k. v11 at 300k breaks in 91 of 200. v11 at 250k was not saved.
- The control's pay is also mostly integration error: it keeps 42% of its 300k score at the finest step, v11's 200k policy 44%. A limit of 26k can only clip v11. So the coarse totals before 270k are not clean either; they are inflated about equally.
- **Where the debt of v7 and v8 comes from** (25k to 200k, `debt.py`): 0.73M and 0.74M in all; 0.23M and 0.29M pay given up while practising, 0.37M and 0.22M a pay self worse than the control's, 0.13M and 0.22M pay stretches that fall below the pay self's own score (counted over all steps, so part of it is really a cost of practice, see `recover.py`). 151k and
  187k went to wants that never paid, half of that to wants the belief already gave less than 10%.

### The same pair in fine physics: the life with practice earned 36% less (jobs 46864, 46865, to 500k)
**A diagnostic, not a benchmark score.** One seed each. `td7_practice_value_v11_fine` and `td7_practice_control_v2_fine` are v11 and control v2 with the physics step divided by 8 and frame_skip times 8 in every environment. An action still lasts 0.05 s, and pay and episode length are
unchanged. In the fine environment, saved policies of the coarse pair score within 0.3% of their known finest-step scores.

**Fixed beforehand, in the headers.** On life pay at 500k, v11 leads if it is ahead by 15% of the control's or more, trails if behind by as much, and anything between is undecided. The result is not read if the final policies lose more than 15% at a step divided by 16. They lose less than 1%, so it is read: **v11 trails.**

| life pay, millions | 200k | 300k | 400k | 500k |
|---|---|---|---|---|
| v11 fine | 0.98 | 1.74 | 2.55 | 3.44 |
| predicted | 0.4 to 1.2 | 1.0 to 2.4 | 1.7 to 3.8 | 2.4 to 5.3 |
| control fine | 1.70 | 2.90 | 4.13 | 5.36 |
| predicted | 0.8 to 1.5 | 1.4 to 2.6 | 2.1 to 3.8 | 2.8 to 5.0 |

| pay self, per episode, none broken | step /1 (benchmark) | /4 | /8 (trained in) | /16 | /32 |
|---|---|---|---|---|---|
| v11 fine, 500k | 7,314 | 11,712 | 11,623 | 11,597 | 11,595 |
| control fine, 500k | 5,722 | 12,520 | 12,746 | 12,789 | 12,801 |

- **It learned to roll, and rolling paid less than running up to 500k.** Pitch was sustained at 215k. At 500k the bare +pitch self turned 119 times per episode and paid 9,775 (9,216 at /32), against 11,623 for the pay self, which did not turn. Rolling had paid 8,253 at 450k, so it was still rising. Whether it would
  pass running with more training is not known.
- **What the predictions missed.** The control earned more than its range at all four points, and its pay self reached 12.7k where 8 to 11k was expected. The detector marked one lived break in it, at 262,000, where none was expected. That was the first step after a reset, so it cost one step, and it may well be a false alarm. The pay self was given an even chance of taking up the roll and did not.
  "Trails" had a chance of 0.25. Right were v11's life pay, the time at which pitch was sustained, no break in v11, and a control that does not roll.
- **Where the 1.91M between 25k and 500k went** (`debt.py`, `recover.py`): about 1.26M is what practice steps earn less than the pay self would have in their place, 0.44M is pay stretches that earn less than v11's own evaluation, over and above the same gap in the control, and 0.23M is a pay self worse than the control's.
- **What this does not say.** The benchmark is the standard step, and there the roll does raise the score: v11's 200k policy scores 21,655 without a break, control v2's 14,155. This pair says that in these two lives, at this budget and with physics solved finely, practice cost more than it brought back. It does not say
  that practice cannot pay in fine physics, nor that another way of dividing the life would trail too. Two single runs cannot show how much such a gap varies between seeds.

### Why pay stretches earn less than the evaluation: practice leaves the body slow, tilted or on its back (`recover.py`)
From logs alone. Each stretch logs its net change in every coordinate, so the pose and speed at its start can be summed up from the reset. Stretches end at random, 1% per step, so pay against age needs no correction for length. Pay is given as a share of the run's own noiseless evaluation; the control's is 1.03 once it is up
to speed. Coarse lives are read only up to where no episode pays above 26k.

| steps since pay took over | 0 to 10 | 20 to 40 | 40 to 80 | 80 to 160 | 160 to 320 | above 320 |
|---|---|---|---|---|---|---|
| fine control, from the reset | 0.03 | 0.38 | 0.67 | 0.93 | 1.03 | 1.03 |
| v11 fine, after practice (26k to 500k) | 0.49 | 0.61 | 0.73 | 0.91 | 0.95 | 1.01 |
| found upright (within 45 degrees) | 0.68 | 0.81 | 0.87 | 1.00 | 1.03 | 1.03 |
| found tilted | 0.37 | 0.49 | 0.78 | 0.90 | 1.04 | 1.03 |
| found on its back (beyond 135 degrees) | 0.13 | 0.15 | 0.44 | 0.65 | 0.69 | 0.96 |
| v11 coarse, after practice (100k to 270k) | 0.87 | 0.97 | 0.97 | 0.97 | 1.06 | 1.05 |
| v8 coarse, after practice (100k to 400k) | 0.85 | 0.92 | 0.88 | 1.02 | 1.03 | 1.09 |

- **They recover, in about 160 steps:** 80 if found upright, 160 if tilted, more than 320 if on the back. Pay changes hands about 5 times per episode and only 36% of pay steps are older than 160. Exploration noise and a policy behind its evaluation are not the reason: old stretches earn what the control's do.
- **In coarse physics the loss after practice is small**, because the pay self rolls there and a rolling body needs no particular pose. What counts there is speed: found slow, it needs about 80 to 160 steps; found fast, it loses nothing.
- **Whole episodes would save the 0.44M in pay steps and lose about as much in practice steps.** Practice that takes over from running coasts on its speed. From the reset it earns 0.33 of the evaluation, as lived 0.49.

| estimated change in life pay, millions (90% interval) | v11 fine, 26k to 500k | v11 coarse, 100k to 270k | v8 coarse, 100k to 400k |
|---|---|---|---|
| whole episodes of one kind | +0.02 (-0.17 to 0.23) | +0.23 (-0.05 to 0.45) | -0.08 (-0.49 to 0.17) |
| 500 steps of pay, then 500 of practice | **+0.31 (0.23 to 0.38)** | +0.05 (-0.04 to 0.14) | +0.09 (-0.01 to 0.18) |
| 500 of practice, then 500 of pay | -0.13 (-0.27 to 0.03) | +0.05 (-0.09 to 0.14) | -0.02 (-0.20 to 0.11) |

Limits. These layouts were not run. The estimate keeps the number of steps of each kind, takes the course of a stretch to depend only on its age and on whether it began at the reset or in the other kind, and takes learning as unchanged, though practice that begins from running gives other data than practice from rest. Even the
best of the three would leave the fine life about 1.6M behind its control: most of the shortfall is the amount of practice, not its layout.

### Can the roll pay more than running when physics is solved finely? Once, unconfirmed (`roll_fork.py`, `roll_read.py`)
**A diagnostic.** Three arms from one restored v11_fine at 500k, 100k steps each, two updates per step, physics /8. back: the pay self goes on, pay only. graft: the pay self starts with the actor of +pitch, pay only. bare: half of life and of the batches on bare +pitch. Readings and predictions were
fixed in the script's header. Jobs 47105 (start), 47106 to 47108, 47169 and 47170; 47171 was stopped at 50k steps.

**The replay is rebuilt.** Only weights had been saved. The 26k random steps are repeated exactly; after them the saved policies lived the recorded schedule again, and for the 74k steps up to 100k the 100k policy stood in. Then 10k steps of v11's own learning. The start passed its checks: pay self 11,662, +pitch 10,416 with 125 turns.

| arm, /8, mean of 80k, 90k, 100k | pay per episode | turns | life pay over 100k, practice included |
|---|---|---|---|
| back, pay self (two runs) | 12,336 and 12,329 | 0 and 7 | 1.181M and 1.176M |
| graft, pay self (two runs) | 12,325 and 12,166 | 23 and 0 | 1.175M and 1.175M |
| bare, ray at 30 degrees from pay to +pitch (one run) | **13,775** | 134 | 1.141M |
| bare, +pitch | 12,931 | 144 | same life |
| bare, pay self | 11,713 | 5 | same life |

- **bare: a rolling self was 11.7% above the pay self that only went on running**, past the 5% fixed beforehand. It is one run and the best of seven selves, and the lead (1,439) is just under twice the noise between runs in `practice_price` (729). A second run meant to test that one self was stopped at 50k, when
  it was still behind (11,443 against 11,982), as the first had been at 50k (11,758 against 12,254). So this is a sign, not a finding. +pitch itself was 4.8% above, under the limit.
- **graft: this learner does not hold the roll.** In both runs the pay self ran again within 10k steps. In run 1 some of its episodes rolled again at 100k. No verdict on the roll's worth.
- **The pay self of bare did not take up the roll** and ended 5% below back's.
- **Life pay: practice still cost more than it brought**, 0.04M or 3% over the 100k steps. In the last 40k the life with practice earned slightly more than back, 0.493M against 0.480M.
- No simulator breaks, in life or in evaluation. Wrong in the predictions: life pay of graft and bare, both higher than expected.
