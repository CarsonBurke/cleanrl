# Does what a life can do equal the best loop its record holds?

An attempt to refute the last section of `VISION.md`, on recorded steps. Scripts: `loops.py` (lives, metrics, solver), `loops_check.py`, `loops_read.py`, `loops_bridge.py`; updates on frozen data with `practice_updates/second.py`.

## Written before any reading (25 December, 16:21)

**Seen before.** `practice_updates/RESULTS.md` with the six rows of its ring table. The lived pay per episode of all lives used here. That the second relived life never gets from its back to its feet. No loop of any running life, no gap of the three sets that were not reached, no network trained on the second life.
Looked at while writing the scripts, before the forecasts: pay by episode of the plain life, both relived ones, v11_fine and the ten recorded for 60k steps, and where in the first two lives the body passes .4 to .95 of a turn (that is how the 177 bridging steps were picked). When sections 1 to 3 were written no job had started; when section 4 was added `loops_check` was running and its output had not been opened.

### Definitions
- **Record**: lived steps (state `s`, state reached `z`, pay `r`). **Join** from step `i` to step `j`: allowed if `s_j` lies within a *reach* `R` of `z_i`. A step's own successor is at distance 0.
- **Two metrics.** *Raw*: the 17 numbers, each over its spread in the random phase, pitch as a point on a circle. *Code*: the learner's own state code, by the last encoder in force at that time. In both the unit is the median length of a lived step in that record.
- **Near enough, set without looking at what was learnt**: the critic smooths its targets over actions moved by noise (sd .2, cut at .5). Two states closer than what that noise does to the next state are the same to it. `loops_check.py` measures this width, one number per metric, median over three lives; that is `R`. My guess: .3. (Measured before any reading, job 47588: raw .17, code .16, the same in all three lives; so `R` = .17 and .16. The six known gaps of the ring are .16 to .24, so `R` can't lie above all that was learnt, and the second half of the forecast in 1a is wrong before it is tested.) Everything is also shown at `R/2`, `2R` and 1.
- **Pay of a loop**: sum of pay / (steps + sum of join widths). A join costs the time it would take to walk it, unpaid. Undoing a step by a join therefore costs as much time as the step.
- **What joins give for free**: position is in no metric, so gained ground is counted from recorded steps only. Free speed or height is not: the mechanical energy of the state jumped to less that of the state left, summed over the loop. *Honest pay* is an upper bound on what loops pay whose joins give no energy on net (energy priced, least over the price).
- **L(t)**: pay of the best loop in the first `t` steps, main metric raw. Found with a proven upper bound; where the two differ by more than 5% both are given.
- **S_n(t)**: the best mean pay of `n` successive lived steps so far, 10, 30 and 100. No joins. **If S does what L does, loops add nothing**, since any curve of a best-so-far rises with pay.
- **P**: lived pay of an episode / 1000, noise of acting included.

### 1. Forward pitch
**1a. Ring.** `ring.py` unchanged for the three sets not reached and for the second life. It *tells the sets apart* if the largest gap of the seven learnt is below the smallest of the three not learnt. It is *right without fitting* if also `R` of the code metric lies between. The same with my graph in the raw metric.
Little can be learnt here: that the three never get from the back to the feet was known, and it nearly implies a wide gap. Backward pitch is the harder case: gap .91 in data from which it was not learnt, so it has to lie above `R`.
*Forecast*: told apart .93; `R` between .85; gaps of the three about 2.5 (1.2 to 5).

**1b. The second life, frozen, 100k updates.** Forward pitch, median over 32 starts, 1000 steps, in ranges. *Survives*: under 3 at every point. *Refuted for pitch*: above 10 at any point from 10k on. *Forecast*: under 3 at every point .75 (it stood in `RESULTS.md`).

**1c. The bridge.** The same life and learner with 177 steps of the first life added, those of its three passages from the back to the feet (`bridge`), or 177 others of the same episodes (`others`). First the gap of each set, then the updates. *Survives*: bridge above 10 at two or more of the seven points from 10k on, others under 3 at all. *Refuted (a)*: the bridge closes the ring within `R` and forward pitch stays under 3; or `others` leaves the ring open and moves above 10. One seed each, so a middle result says nothing.
*Forecast*: bridge moves .5, others stay .9, the bridge closes the ring within `R` .6.

**1d. Pay on frozen data.** The same principle has to hold for pay. For the ten sets and the second life: the pay self after up to 160k frozen updates, best and median over the checkpoints from 10k on, against `L` of that set. *Refuted*: the pay self beats `L` (by more than its bound) in any set. *Weak*: it stays more than a third below `L` in most sets, for then a loop in the record is not what the learner gets out of it.
*Forecast*: never above `L` .75; more than a third below in most .45.

### 2. Running in the plain life
Prefixes every 1k steps from 26k to 60k, every 5k to 200k, then 300k, 500k, 1M; and 1k, 2k, 5k, 10k, 15k, 20k in the random phase.
- **2a. When.** First `t` with `L(t)` of at least 1, 2, ... , 17 per step, against the first episode with `P` that high. *Refuted*: `L` comes later than `P` at a fifth or more of the levels. *Long after*: `P` needs more than twice the steps that `L` needed, at half of the levels or more.
- **2b. Was the loop there before?** Every episode from 26k to 300k that beats all before it by any amount: is `L` of the record *before that episode* at least its pay? Holds if in 90% or more, refuted if in under 75%. The same is asked of S. If S_30 passes as well, 2b is no evidence for joins.
- **2c. Does it foresee?** Over the lives (plain, two relived, ten recorded for 60k steps, of which three are plain; they share the body, and the ten one random phase): pay in the 10k steps from `t + 10k` on, given pay in the last 5k. Partial rank correlation of `L(t)` and of S_30(t), at `t` = 30, 35, 40, 45k. *Supports*: L above S by .2 on average. Within the plain life: the growth of pay over the next 10% of the life against `L - P` and `S_30 - P`.
- **2d. Is it stitched?** Number of episodes the best loop is made of, its joins, how old its steps are. If it is one stride of one recent episode, the record's best loop is just the learner's best stride, and following it isn't joining.
- **2e. Where do later loops come from?** Share of the steps in the best-paid tenth of episodes at 100k (and 300k) that have a step of the first 26k, 50k, 75k within `R`, and within 1. *Against the principle in the strong form* (what a life can do is in its record): under 10% within 1 of the 50k record while pay doubles after it.

*Forecast.* L of at least 1 exists within the random phase .9, about 2 at 26k; 7 at 50k, 12.5 at 100k, 19 at 1M. 2a: not refuted .75, not long after .6. 2b: L holds in 75% of the new best episodes, 90% or more with chance .3; S_30 within 10 points of L .7. 2c: L no better than S .75. 2d: from 50k on the best loop lies in one or two episodes in most cases .7. 2e: under 10% .75.
So I expect: not refuted by timing, but not distinguished from "the learner's best stride so far leads its mean", and most of what a life learns to do is not in its earlier record.

### 3. Foresight from 26k, 50k, 75k steps
Joins up to `R` as before; wider ones up to 1.5 (raw) allowed as *gaps*, each for 10 more steps of time, so that good loops have few. The best loop; then its places are taken out (every step that starts within 1 of it) and the best of the rest is sought, up to 20 loops. For each: pay per step of its recorded steps, gaps, turns, pose.
What later paid: the steps of the best-paid tenth of episodes in the 100k steps after. Each loop's *part in it*: share of those steps within 1.5 of the loop. Lives: plain, both relived, and the rebuilt v11_fine, in which rolling came to pay.
- **3a.** Does the loops' pay rank them by their part in what later paid? Rank correlation over the loops, per life and prefix.
- **3b.** Is the loop with the greatest later part among the best three? How many of the others pay at least 90% of what it does?
- **3c.** Forward roll against backward roll against what doesn't turn: the best gapped loop of each kind. Forward rolling came to pay in most lives with practice, backward never. Does forward stand out before it is lived?

*Expected by chance*: of 20 unrelated loops, about 8 (4 to 14) will pay at least 90% of the one that counts later, at every prefix. *Stands out* only if at most 2 do. *Forecast*: stands out in fewer than a quarter of the cases .8; rank correlation in 3a below .3 on average .65; forward roll pays at least 20% more than backward at 75k in both lives where it later paid .35.

### 4. Is a closed loop enough? Wants trained on every step (asked for by the coordinator, added 16:22)
The even-practice lives of `CHANCE.md` kept networks and stretch summaries, **no steps**, so their record can't be searched. The nearest case that has both: the first relived life, its 100k steps, and the networks trained on it with even batches, every want on every step, for up to 160k updates (`practice_updates`, arm `even`).
**What such a want asks for.** "Change of sensor `k`" adds up to zero round any closed loop, except pitch. So no loop gains anything for it, and in that literal sense the record can't hold one. But the critic discounts, and a discounted sum of changes is the discounted *level* of `k` times 1/100 per step, less where it began. So these wants ask to get to a high level and stay, and what they need is a loop on which `k` stays high. Pay isn't what they ask for: that they earn nothing would not count against loops by itself.
- For each of the 32 wants without pitch: `L_k`, the best loop's mean level of `k` in the wanted direction (from 0, the pose at reset; same joins, same price), and that loop's pay.
- Reached: mean level over steps 100 to 500 of the want's own noiseless self from 8 resets, best of the even networks from 40k updates on. In units of the spread of `k` in the random phase.
- *Loops aren't enough* if in a third or more of the wants whose `L_k` is above 1 spread the self reaches less than half of `L_k`. *Loops could be the reason* they earn nothing if the best loops for them pay under 1 per step, forward speed apart.
- **The sharp case is forward speed**: its loop is running, which the pay self learns from these same steps. If the `+8` self doesn't run, a closed loop in the record and training on every step are together not enough.
*Seen before*: `RESULTS.md` says that `+8`, `+4` and height didn't move with more updates, starting from a running body. *Forecast*: not enough .7; the `+8` self reaches under half of `L_8` .65; loops of the other wants pay under 1 in at least three quarters .7.

### 5. Do like states stay alike along the loop? (from `BamdpLoops`, `one_time_round`; asked for by the coordinator, added 16:25, before any ring, set or curve output was opened)
A loop recorded once is of use only if a state beside it stays beside it, or if other steps lead back. Loops: for each pitch set, the best forward-turning loop at the least reach at which it has one; for the 100k set also the backward one, and the best loop for pay, which *is* learnt from these data, as the control. Both metrics.
- **Growth `G` per step**: recorded steps that start within 1 of a loop's step, off the loop, with acts within .5 (rms over the six). Distance to the loop's step after, over distance before, with the average effect of the difference in acts (linear fit over the record) taken out. Geometric mean over the neighbours of each step, then along the loop. Over a loop of `n` steps: `G^n`. In the raw metric also with a linear map fitted to the 200 nearest steps at each step of the loop, multiplied once round: its spectral radius.
- **Way back**: share of the loop's steps that have at least one recorded step starting beside the loop (`R` to 1 from it), after which the life is within half that distance of the loop within 5 steps. And the least such share over the quarters of the loop.
- *Tells the sets apart* if the least of the seven learnt sets lies on the right side of all three others, and then also of the second life and of the backward loop. It does **better than the gap** only if it gets those two right where the gap doesn't. *A small gap isn't enough* if there is a loop within the learnt gaps (.24) with `G^n` above 10, no way back in some quarter, and nothing learnt.
- Beware: at a wide gap there are no steps on either side, so a missing way back partly repeats the gap. And the ten sets are nested: 4 to 21% of arbitrary readings told them apart.
- *Forecast*: `G` 1.1 to 1.5 per step, so `G^n` far above 10 for every loop, learnt or not (.8), and `G` doesn't tell them apart (.8). The way back tells the ten apart .35, and gets the backward loop right as well .2.

### 6. How wide would joins have to be? (added after seeing `L(t)` of the plain life up to 40k and the ring rows of the sets not learnt)
Seen: with joins up to `R` the first loop that pays closes at 38k, when an episode already paid 4.3. That hangs on `R`, so the question is turned round. For every episode of a plain life that beats all before it: the least reach at which the record *before it* holds a loop that pays as much, joins priced, and joins for free (the kindest reading). Plain life, three recorded controls, three with held acts, to 60k. A single reach has to do for running and for pitch: at least what running needs, and below what backward pitch and the sets not learnt have (backward .55 raw, .91 code). *If running needs more than that, no choice of "near enough" saves the principle.* No forecast; what was seen says about .3 to 1 with price.

**Repeats of 1b and 1c** (added after their first runs were read: `second` passed 10 at 50k and 80k, `others` did not, `bridge` did sooner). Seeds 2 and 3 of the batches for all three, same reading. 1b counts as refuted for good if at least two of three seeds pass 10 at some point.

### What would settle it
- The principle is **refuted as stated** if 1b or 1c refutes, or 1d, or 2a or 2b.
- It is **empty for running** if 2b to 2d come out the same for S as for L.
- Loops are **not enough** if 4 says so, or 1c's bridge closes and doesn't move. The word "best loop its steps contain" is then wrong as a forecast of what is learnt and holds at most as a ceiling.
- It **survives as a condition** (needed, not enough) if 1b, 1c hold and nothing in 2 refutes, whatever 3 says. As a guide for exploring it needs 3.

---
# Results
Jobs 47588, 47604 (solver and reach), 47592 to 47594, 47628 to 47634, 47609 (updates on frozen data and their scores), 47605, 47606, 47610 (sets), 47607, 47618, 47619, 47626, 47627 (curves), 47621, 47643 (needed reach), 47611, 47613 (wants), 47623, 47624, 47644 (foresight, later states). One seed per life; 3 seeds of the batches where said. The solver agrees with brute force to four decimals in four trials. Bounds on `L` are within .05 wherever `L` is quoted.

**In short.** The principle is refuted as stated, twice. Forward pitch was learnt from a frozen record without a ring, in two of three seeds. And in running, pay comes before its loop is in the record, not after. What survives is weaker: a join that is in the record makes learning sooner and surer, and on frozen data the pay self ends at about the record's best stretch. For that last part loops say nothing that the best 30 successive steps don't.

## 1. Forward pitch
**Gaps** (least reach at which a loop turns on and on, in lived steps; `ring.py` / my graph in code / in raw state)

| record | forwards | backwards | forward pitch learnt? |
|---|---|---|---|
| the seven sets, `noturns` apart | .16 to .20 / .12 / .12 to .13 | .91 to .97 / .74 to .79 / .55 to .58 | yes; backwards no |
| noturns | .24 / .25 / .26 | .97 / .81 / .55 | yes; backwards no |
| 75k | 1.66 / 1.48 / .65 | 1.69 / 1.52 / .65 | no |
| 50k | 1.78 / 1.55 / .69 | 1.78 / 1.60 / .73 | no |
| 75kother | 1.06 / 1.01 / .60 | 1.06 / 1.01 / .60 | no |
| **second life** | **1.06 / 1.20 / .58** | 1.06 / 1.20 / .58 | **yes, 2 of 3 seeds** |
| the same and 177 bridging steps | - / .58 / .54 | - / .61 / .54 | yes, 3 of 3, sooner |
| the same and 177 others | - / 1.20 / .58 | - / 1.20 / .58 | 1 of 3 past 10 ranges |

**1a.** The gap tells the ten sets apart, as forecast (.93). `R` (.16) does not lie between, against the forecast (.85): `noturns` has a gap of .24 and was learnt.

**1b, 1c. Frozen updates.** Forward pitch in ranges, median over 32 starts:

| record, seed | 0 | 10k | 20k | 25k | 40k | 50k | 80k | 100k |
|---|---|---|---|---|---|---|---|---|
| second life, 1 | 0 | 1 | 1 | 0 | 7 | **13** | **31** | 9 |
| 2 | 0 | 1 | 0 | 1 | 4 | 0 | 1 | 1 |
| 3 | 0 | 1 | 1 | 9 | **22** | **18** | 4 | 5 |
| with bridge, 1 | 0 | 2 | **16** | **30** | 0 | 8 | **16** | **27** |
| 2 | 0 | 0 | **33** | **48** | 1 | **14** | **22** | **14** |
| 3 | 0 | 2 | **21** | **37** | **19** | 9 | **11** | **15** |
| with others, 1 | 0 | 1 | 1 | 6 | 1 | 0 | 1 | 1 |
| 2 | 0 | 1 | 1 | 6 | **14** | 4 | 9 | 0 |
| 3 | 0 | 0 | 7 | 8 | 7 | 1 | 5 | 9 |

- **The forecast was wrong** (.75 for under 3 everywhere, here and in `practice_updates`). By the rule fixed there the candidate is dead: a ring isn't needed. The second life has no recorded state at all between .65 and .85 of a turn, a hole of 70 degrees, and its policy still learns to go round 7 to 30 times in 1000 steps.
- **No other reach saves it.** In the same metric the second life's forward gap (1.20 code, .58 raw) is wider than the backward gap of the first life (.74, .55), from which nothing was learnt in 160k updates, and than 75kother's in code (1.01).
- **The join does help.** All three bridged runs pass 10 by 20k updates, and average 14 to 19 ranges from 10k on. The six without it pass 10 never before 40k, three of them not at all, and average 1 to 9. No overlap; that alone has chance 1 in 84. So 177 steps in 100k are worth more than doubling the updates. They don't close the ring within `R` (against .6): they halve its gap in code and hardly change it in raw state.
- That 75k and 50k never moved in 160k updates, and this life did by 40k with a gap hardly narrower than 75k's, is not explained by gaps.

**1d. Pay on frozen data.** Pay self per step, over checkpoints from 10k updates on, with the best loop (`R`, raw; code within .3) and the best 30 successive steps of the same record:

| record | pay self, median / best | `L` | S_30 | best episode |
|---|---|---|---|---|
| 50k | 6.1 / 6.3 | 6.1 | 6.4 | 4.8 |
| 75k | 7.4 / 8.0 | 9.5 | 9.6 | 8.0 |
| 75kother | 5.1 / 8.2 | 9.5 | 9.6 | 8.0 |
| 75kturns | 8.0 / 8.5 | 9.5 | 10.2 | 8.0 |
| the six sets of 100k | 8.7 to 9.5 / 9.2 to 10.2 | 11.0 | 11.2 | 8.0 to 8.5 |
| second life | 9.8 / 10.3 | 10.8 | 10.8 | 9.1 |

Never a third below, and above only once, by .2 with the best checkpoint of 50k. By the letter that breaks the rule "never above"; the margin is within the noise between checkpoints, so I don't count it. **As a ceiling for frozen data it holds.** S_30 does the same, with a correlation of .99 to `L`.

## 2. Running
Plain life, `L` in raw state. First time in thousand steps:

| level per step | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `L`, joins to `R` | 38 | 38 | 38 | 38 | 41 | 42 | 49 | 65 | 95 | 135 | 300 |
| joins to 2`R` | 33 | 34 | 35 | 37 | 38 | 39 | 49 | 59 | 95 | 125 | 300 |
| S_30 | 10 | 33 | 34 | 36 | 38 | 39 | 49 | 59 | 95 | 125 | 300 |
| an episode pays it | 33 | 35 | 36 | 37 | 41 | 44 | 59 | 82 | 115 | 198 | 352 |

- **2a: refuted by its rule**, though narrowly. In the random phase no loop closes within `R`. The first one that gains ground closes at 38k, inside an episode that pays 4.3. At 4 of 17 levels `L` comes after the pay (24%, the mark was a fifth); in the code metric at 5. These are the first four, that is, where running begins. From 5 per step on `L` leads, by 0 to 50% of the steps, never twice. Forecast (not refuted .75): wrong.
- **2b: refuted.** 125 episodes that beat all before them, in seven lives without practice of wants. The record before held a loop that pays as much in 67% (raw) and 42% (code); the line was 75%. While pay is under 5 per step, in 9% and 0%. S_30: 89%. With joins up to a whole lived step 91% and 87%, no better than S_30, which joins nothing.
- **How wide would joins have to be** (section 6)? For the 32 episodes that pay under 5: with joins for free .52 at the median and up to .77 (raw), .59 and up to .88 (code). With joins priced, 11 and 14 of them have no such loop at any width up to 2. The *first* running needs .38 to .77 (raw) and .41 to .66 (code). That is about the backward ring's gap, which stayed useless.
- **2c: no foresight beyond pay itself.** 13 lives, partial rank correlation with pay 10k to 20k steps later, given present pay, mean of four times: `L` .00, `L` with joins up to 1 .28, S_30 .34. Standard error about .3 at each time and the times are not independent, so none is told from 0. Inside the plain life, headroom `L - P` against the growth that follows: -.11; `S_30 - P`: .10.
- **2d: not stitched.** From 50k on, in 208 records, the best loop lies in one single episode in 96%, closes with one join in three quarters, and is 32 steps long at the median. It is the learner's best stride of late. Its joins give nothing away: with energy charged the pay is the same to .03.
- **2e.** Of the states of the best episodes near 100k, 2% lie within 1 of the random phase and 62 to 67% within 1 of the first 50k steps (raw state; three lives). At 300k in the plain life 8% (raw), 13% (code), while pay went from 7 to 15. So early running is made of new states close to old ones, and later running of new states altogether. In the plain life the code finds 96% even of the random phase "within 1" at 100k, but none within `R`: that encoder hardly tells them apart yet.

**What this looks like.** Pay rises first, by the policy acting beyond what was recorded, and a few thousand steps later its own strides close the loop. The record's best loop follows from what was learnt more than it limits what will be.

## 3. Foresight
- **3a, 3b.** The loops' pay does rank them by their part in what later paid: correlation .54 on average over 12 records (.24 to .80). In 11 of 12 the loop with the largest later part is among the first two and at most one other pays 90% of it. **Both forecasts wrong** (I expected 8 as good).
- **But it's no foresight.** From 50k on that loop has no gap: it is the running already lived. At 26k the best loop does have gaps (1 to 3) and stands out in all four lives, .65 to .70 per step against .1 to .2 for the next; but it holds only 3 to 12% of the later states, near what the other loops hold (0 to 7%), and it is also the longest, which raises its part. It says .7 where 7 to 12 per step came.
- Nothing with a gap was ever shown to pay more than what was already closed. So the worth of a gap, "pay if closed less pay now", was 0 at 50k and 75k in every life, also in v11_fine, where rolling later came to pay: no turning loop is among its 20 best.
- **3c.** At 26k the best gapped loop that turns forwards pays .48 to .66, backwards -.07 to .09, in all four lives. That is the right order. But the plain life has it as well, and rolling never came to pay there. At 50k and 75k my way of asking fails: a loop that may be long can run a hundred steps and roll once, so "the best loop that turns" isn't defined without a rate of turning. Not known.

## 4. Are closed loops enough? For wants, mostly yes
Raw metric, networks trained evenly on the frozen first life.
- 17 of the 32 wants have a loop that holds their sensor above 1 spread. In 14 the self reaches at least half of it (best of seven networks; 13 with the median one). **The 12 joint wants reach 82 to 117% of the loop's level.** The three that don't are height up, falling speed and forward pitch rate. The last two are loops of one step, which a join turns into falling or tipping for ever: artefacts.
- The joint speeds have no loop (level under .55 spreads) and reach 0. No body can keep a joint turning, so that is right but cheap.
- Forward speed: loop 15.4 spreads, its self 9.9 at best, 7.2 at the median, pay self 13. It does run.
- **So why do they earn nothing?** Their loops pay nothing: at most 1 per step in 27 of 31, mostly about -.4, a posture held. That fits: the wants got what they asked for, and it isn't pay. "Not enough" (.7) and "speed under half" (.65) were wrong forecasts.
- *Limit*: these are the first life's steps and networks, not the even-practice lives themselves, whose steps weren't kept. There the answer is an analogy.
