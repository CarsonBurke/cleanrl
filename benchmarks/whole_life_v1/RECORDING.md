# One recording: commitment without a chooser

**Why.** Recorded lives can't say how often a thing that works goes on working at twice the length, since a rule decided when to stop (`DESIGN.md`, `ability.py`). Here chance decides, and never pay. It is also the smallest learner of the kind: TD7 with a scale-free habit of keeping on, no value of practice, no list, no stopping rule. Any later rule has to beat it.

**One job, ten arms, 500k steps, seed 1**, stacked trainer (`cleanrl/td7/fast/`), own batch streams.
- **3 arms control**: `control_v2` as it is.
- **3 arms `held acts`**: `a = clip(pi(s) + f_w(s))`, `f_w` a fixed smooth random function of the normalised state with the held vector `w` as its last layer, size like the usual exploration noise, which it adds to. Nothing else changes; TD7 learns off policy from what comes.
- **4 arms `held practice`**: v11's want-conditioned actor and critic, but the want `w` is a random unit vector over pay and all changes of the body, each in units of its own spread over the random steps. Batches as v11, with the present `w` for the goal.
- **The law of keeping on, both kinds**: a held `w` is dropped with chance `1 / (n + 1)` per unit after `n` units, a unit being 100 steps. A new `w` is with chance 1/2 fresh, else a variation of an earlier one picked evenly (mix it with a fresh one, cosine about .9). Between holds the arm lives by plain pay for a length from the same law, so every hold has a base level near it.
- `w`, the hold's start and end, and whether and of which it is a variation are logged for every step.

**Readings, fixed now.**
1. *The ladder.* For holds that got to length `tau` and outpaid the base next to them by more than its noise: how often do they outpay it over `tau` to `2 tau`, with those that chance ended at `tau` left out? By doubling, from 100 steps, with 95% intervals. And the same for a variation of a hold that paid against a fresh draw. **The ladder has legs** if a variation of what paid pays at twice the length with chance above 8% and clearly more often than a fresh draw, at every doubling that has 20 or more tries. It is refuted at a doubling if the upper end of the interval is below 8%.
2. *As learners.* `L` (life pay, breaks 0, capped at 26k) and `S` (standard score at 200k and 500k), as in `benchmarks/one_rule/DESIGN.md`. A kind is better than the control if its mean is above it with permutation p at most .1.
3. *Take-offs.* Does any random want come to outpay running, and at what practice?

4. *Early or late* (added before any data, after `SCALES.md`). What a hold costs, pay of the base next to it less its own, against the time it began, by length; and pay of the same `w` or its variations later on. **Early is cheaper** if the cost per step of holds of 1,600 steps and more rises with the time they began, slope above 0 by 2 standard errors over arms. **Early is worth more** if wants held for 5k steps or more in all before 100k pay more in later holds than wants first held after 100k at like practice, p at most .1.

**What it can't say.** About 110 tries of 2k steps, 22 of 10k and 4 of 50k in all arms together (the designer's count, for nine arms holding; fewer here). So the last rungs, where forward pitch needed 11k to 51k steps, stay open.
**My forecast.** `Held acts` within 10% of the control in `L`, .7. `Held practice` below the control in `L`, .75; a take-off in at least one of its four arms, .35. Ladder with legs up to 1,600 steps, .35.

**Expected of reading 1 after `SCALES.md`:** the older lives show no rung. 0 of 613 windows of practice outpaid the learner's recent level, and all 6 practices that came to pay were below it at a half, a quarter and an eighth of the way. So I now give legs up to 1,600 steps .15. The recording stays worth its 25 minutes as the baseline without a chooser, for take-offs of wants that mix coordinates, and for reading 4.

## Changed before launch, before any data of the run
- **Reading 1 is dropped.** On made-up streams (`ladder_read.py`, job 47559) it can't tell 0 from 8% beyond the doubling 100 to 200 steps, and there only if a payer is worth about +2 per step. A schedule that could tell at one length (hold, repeat, vary at twice the length) exists but is a hand-written experiment on a line the older lives already speak against. Its numbers may be shown, as description only.
- **Reading 3 counts a want only if it outpays running in two separate holds**, the second begun later. One call alone comes up in .12 to .14 of made-up recordings without any payer.
- **Reading 5, loops** (`VISION.md`, last section). Every arm keeps all its steps (state, act, pay, episode end). With the measure as fixed in `LOOPS.md` from older lives: does the pay of the best loop in an arm's record at 100k and 200k go with the arm's later pay, beyond what its pay at that time tells? Ten arms, so only a strong relation can show: rank correlation above .56 has one-sided p about .05. And do `held acts` arms close better loops than the control by 100k?
- Forecast for 5: relation shows, .25. `Held acts` closes better loops by 100k, .4.

## Choices made while building
Trainer `cleanrl/td7/fast/td7_practice_stack_v3.py`, arms `benchmarks/td7_fast/whole_life_rec_v1.json`.

**Mended in the spec**
- *Same seed, same holds.* With seed 1 everywhere all held arms would have drawn the same `w` and lengths, and wouldn't have been separate tries. The holds come from the arm's own `stream`, as the batches do.
- *Rays from pay to `w`.* v11's rays assume that a want holds no pay. A random `w` does, so what lies between is brought back to length 1.
- *Units.* v11 rescales the changes at every upload. Here the scale is taken from the random steps and stays.

**Left open, plainest choice**
- The chance to drop is first asked after one unit (at `n = 0` it would be 1), so a hold reaches `n` units with chance `1 / n`. Units run on through ends of episodes and breaks. A break ends no hold.
- The first hold begins with the first step after the random ones (26,000), then base and holds in turn. The timetable of the whole life is drawn at that moment, so nothing lived can touch it.
- `w` is of length 1, evenly over directions. A variation is `.9 w + sqrt(.19) fresh`, brought back to length 1; "an earlier one" is any earlier hold of the arm, variations too.
- `Held acts`: `f` is a sum of 256 cosines (the networks' width) of the normalised state, `w` their last layer (256 x 6). Directions have variance 1 / 25 per number, phases are even. Its mean square over draws of `w` is .1^2 in every state, .1 being the target of the usual noise. Mean and spread of the state are those of the random steps. Each arm has its own cosines.
- `Held practice`: update `i` of a burst belongs to lived step `i // 2` of the episode just over, and its goal is the `w` held at that step. So a `w` gets two updates per step held. Where nothing was held all of the batch is pay, as `one_rule_v3` does when it practises pay. For changes the spread is the root mean square, not centred, as in v11. No turns of selves within a hold.

**What is saved, per arm, in `runs/HalfCheetah-v4__whole_life_rec_v1_<arm>__1__<time>/`**
- `steps.npy` (`np.load(..., mmap_mode="r")`), one row per lived step, all ten arms:
  - `obs`: the 17 raw numbers of the environment before the act, **not normalised** (the learner reads sines and cosines of the first 8, and no other normaliser). `change`: raw next state less `obs`, so `obs + change` is the next state, at ends of episodes too.
  - `action` as executed, after clipping. `pay` raw. `hold`: row of `holds.npz`, -1 for none. `episode` from 1, `place` in the episode from 0.
  - `broke` is "terminated"; "truncated" is `place == 999` without `broke`. At a broken step pay and change are 0, as the learner is told.
  - Rows with `episode == 0` were never lived. An episode that the end of life cuts short is not in it.
- `holds.npz` (held arms): `w`, `start`, `stop` (exclusive; the last may lie past the end), `parent` (the hold it varies, -1 if fresh), `root` (the fresh one of its line), `line` (steps its ancestors were held before it), `cosine` with the parent, `begin`. For `held practice` also `pay_spread` and `change_spread`; the want of a step is `w[hold]`, or plain pay at -1. For `held acts` the cosines, `scale`, `state_mean` and `state_spread` (`f = scale * cos((state - mean) / spread @ features_in + features_bias) @ w`).
- `episodes.jsonl`, `pay_<step>.cleanrl_model` every 25k steps. Tables: `scores.py whole_life_rec_v1`; check of a recording: `check_recording.py`.
- **Reading 5 is dropped** while the job runs and before its data were opened: loops are refuted as a principle in `LOOPS.md`. The run now serves as three more controls and as steps to try `PRINCIPLE.md` on.

## Results (job 47637, 18.6 min; scores 47655, readings 47660, check of the recording 47656)

No arm failed and no episode broke. The recorded acts of all ten arms come out again from the logged `w` and the saved weights (18 episodes per arm, to 1e-4 of an act, 6e-4 in practice_308).

**2. As learners.** Means of the arms; sd between them; one-sided p against the control.

| | L | S at 200k | S at 500k |
|---|---|---|---|
| control, 3 | 6.83 (.10) | 15,623 (347) | 17,322 (136) |
| held acts, 3 | 6.53 (.20), p .95 | 15,684 (944), p .45 | 17,215 (136), p .85 |
| held practice, 4 | 3.56 (1.69), p 1.00 | 13,481 (1,492), p 1.00 | 15,448 (1,664), p 1.00 |

Neither kind is better than the control. `L` per arm: control 6.94, 6.75, 6.79; acts 6.76, 6.41, 6.43; practice 4.92, 1.24, 3.37, 4.70. practice_308 held something in .87 of its life.

**3. Take-offs: none.** A want would have to outpay running in two holds of one line. That happened once in seven arms, in acts_305, and its second hold is 100 steps long. The same timetables laid over the control arms, where nothing was
held, give 0 to 3 such pairs per arm. Held arms have fewer holds above their base than that placebo has (0 to 7 against 2 to 22).

**4. Early or late: not shown, either part.** *Cheaper early:* the cost per step of holds of 1,600 steps or more rises by +.14 per 100k steps in held acts (se .11, 3 arms), +1.11 in held practice (.68, 4 arms) and +.69
over all seven (.42). None reaches 2 standard errors. On the controls the same timetables give -.06 and +.12. *Worth more early:* held practice +2.9 per step for 4 early lines against 5 late ones, p .21; held acts -.3 for 2
against 2, p .67. Most lines count one or two holds, so 4b couldn't have shown much.

**Against my forecast** *(the coordinator's)*: acts within 10% of the control in `L`, right (-4%); practice below it, right; a take-off in a practice arm, no.
