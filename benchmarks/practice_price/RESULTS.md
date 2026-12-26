# Would the price of a stretch of practice have found rolling?

A replay on recorded practice lives of TD7 on HalfCheetah (seed 1, first 500k steps). The price is the least expected loss per practice over a stretch that may stop early (`BamdpPractice`). One practice is 1000 own steps of one of
34 wants. Pay follows level + size (1 - exp(-(n - onset) / tau)), onset and tau log-uniform on 1 to 1000 practices, size with mean 0, and one fitted chance that a want is live. The course model was fixed before any forecast was looked at; a small
correction for the speed at the start of a stretch came after the first results. Jobs 46696, 46776, 46784; 46739 is discarded.

**Decision: no trainer is built on this rule.** It leaves dead ends cheaply, but usually leaves forward pitch too.

- **It commits late.** Taking over a life at 100k or 200k with the belief of that time, under three priors, it soon gave forward pitch 10 more practices only in v7 (6 of 6 cases), and in v3_full, v5 and v8 in 0 of 18. From 300k v3_full and v5 go to it at
  once; in v7 and v8 it already paid about as much as running by then.
- **Dead ends cost little in this replay**: 0 to 3% of the remaining life with the main prior, at most 8%, but up to 48% of the first 100 practices. Part of this is assumed, since those wants were held flat.
- **The forecasts are far too narrow and too low.** 90% intervals held 55%, 43% and 41% of outcomes 1, 3 and 10 practices ahead. The rise was +3.3 where +1.0 was forecast, 10 ahead.
- **Which want comes first is mostly the prior.** Other priors name the same best want 34 to 94% of the time.

**Wants improve while they are not practised.** Pay in stretches of the other wants after 100k, with the speed at entry held fixed:

| life | per 100k steps of life | per own practice |
|---|---|---|
| v1 | +0.35 | -0.03 |
| v3_full | +2.19 | -0.53 |
| v4 | +0.26 | -0.01 |
| v5 | +1.42 | -0.28 |
| v7 | +3.14 | -0.71 |
| v8 | +2.17 | -0.78 |

The interval of the life term is above 0 in all six, and own practice shows no gain in any. It is a regression, not an experiment. One shared network and shared data would produce it. It does not show that forward pitch needs no practice of its own:
where it got little (v1, v4) it stayed low. The theorems about independent skills therefore do not apply here; `BamdpPracticeLinked` allows links.

**Not confirmed by the forks below.** There, in noiseless runs from normal resets over 100-140k, the 31 wants not singled out rose neither in change nor in pay, whatever was practised. The rise in the table is pay in lived stretches, which begin in whatever the
self before was doing, and most of these lives were longer. It may be better starts and not better skills.

**Two controls, scored late** (200 episodes): without practice 15,799 at 300k, 16,768 at 500k, 17,806 at 1M; fixed shares 12,874, 13,927, 16,781. Neither rolled. With the physics step divided by 1, 2, 4, 8 the first scores 16,808, 10,228, 7,952,
7,506 at 500k, and 17,798, 9,148, 8,050, 7,675 at 1M.

Limits. A replay cannot show what practice that was not lived would have led to. Forward pitch's further course comes from lives that practised it densely. Single runs with one seed that share their first 26k steps.
The 40-ranges threshold for "sustained" is used for reading only.

# What does a want's own practice do that shared growth does not?

A labelled diagnostic, not a method. Forks of one life of `td7_practice_value_v8` at 100k steps, before forward pitch is sustained. Scripts: `own_fork.py` (learner), `own_measure.py` (measurement), `own_read.py`.

## Written before running

**The past** is lived anew with v8's own learner and v8's recorded schedule of wants (`stretches.jsonl`, 26k random steps, then 74k), so networks, targets, optimizer moments, priorities and replay are the real ones of a life at 100k. It is a close
copy of v8, not v8: action noise and batches differ. Every arm starts from that same state and lives 40k more steps, one update per step, normal resets only.

**Two things are called practice** in the trainers: living as a want (data), and training that want in the batches (updates). They are varied apart. Life: half pay, half bare wants, changed with chance 1% per step, as in v8. Batches: half pay, a quarter bare,
a quarter on rays, as in v8.

| arm | lived practice | wants in the batches |
|---|---|---|
| a | none, pay only | all 34 evenly |
| e | none, pay only | pay only |
| d | all 34 evenly | all 34 evenly |
| b, m, x | one want: +pitch, -pitch, X | all 34 evenly |
| b1, m1, x1 | that want | that want |
| b0, m0, x0 | none, pay only | that want |
| bs, ms, xs | the other 33 evenly | that want |

X is fixed by rule from the fork state, before any arm runs: of the 32 wants not about pitch, the one furthest behind the best that any other self reaches on its coordinate in its direction. It has moved little and is known to be able to move.
Pitch is chosen because it later paid, -pitch because it is the only other want that is as free to keep changing.

**Measured** every 10k steps for the pay self and all 34 wants, 8 noiseless episodes each from normal resets, the same resets for every arm: net change of the want's own coordinate in its direction, in ranges under random acting (N); the
mean discounted change, which is what a want is trained for and is not empty for a confined coordinate (O); pay per step. Also, for the forecast question, each want's critic outputs beside what then came.

**Readings.** Gain of an arm = its mean over 20k, 30k and 40k. For a want w with batches on w: own = life w minus life pay; others = life of the other 33 minus life pay. Both lives hold 20k practice steps, so others / own is also the ratio per 1000 steps.
Noise is the sd between two runs of an arm. First one run of every arm and a second of a, d and e; a second of the rest if a contrast is under twice its noise.

- own is above twice its noise, others / own at most 1/4: **own practice counts**; its cost cannot be shared.
- others / own at least 3/4: **data from others will do**; a few varied streams are enough for that want.
- in between: partly shared.
- own is under twice its noise, but life pay with batches on w rose by more than that from the fork: **updates, not data**.
- nothing rose: 40k is too short, no answer.
- Does it matter which other want is practised: over the wants not practised, the variance of the change between arms b, m, x and d against the variance between two runs of one arm. At least twice: it matters.

**Added after the first arms had finished training, before any arm was measured** (seen by then: step counts, run times, noise temperature, and the fork state itself).

- *Rates.* own and others above are both net of life pay, so others / own is not the ratio `BamdpIncumbent` needs. There a skill moves c1 per own practice, c2 per practice of another, c0 per 1000 steps of plain earning, and finding one of K costs
  K Z / (c1 + (K-1) c2). With batches on w: c0 = rise from the fork under life pay (b0, m0, x0) per 1000 steps. A practice life is about half pay, so c1 = (rise under life w - c0 x its pay steps) / its own steps, and c2 likewise from the life of the other
  33, all with the steps actually lived. c0 holds whatever updates alone do. Reported: c1, c2, c0, c2 / c1 with their noise, beside the planned ratio, whose readings stay. This takes rises as linear in steps, which a take-off is not; the course is shown too.
- *One past.* The pay self of the copy earns 9,496 (v8 8,824), but its +pitch is at 0.8 ranges where v8's is at 5.8. All results are therefore conditional on one past in which +pitch had barely begun. Two more pasts (seeds 2 and 3) were started and
  dropped before any of their arms ran, because the rule here is seed 1 only, not because of anything they showed. The spread between pasts is unknown; the copies differ. Noise is the sd between two runs from this fork.
- *X is +8*, forward velocity, by the rule: 1.06 ranges against 1.82 for the best other self. The rule picks it on v8's own networks too. Most of the other wants are about confined coordinates and have little room to move in N, so N says little about them.

**Guess.** +pitch: own counts (others / own under 1/4), and b1 above b. -pitch: partly shared. X: data from others will do. Most of the rise of the other wants comes from updates: a close to d, and e behind both.

## Results

Jobs 46815 (past), 46853-46857 and 46935-46938 (arms), 46918 and 46939 (measurement; 46903 failed on memory and its finished files were kept). Two runs of every arm, all from one fork: a, d, e as planned, the rest because contrasts were under twice their noise.
`own_read.py`, `own_matrix.py`, `own_rates.py`; data in `/var/tmp/infogain/own/`.

**Is the copy sound?** No fault found that explains 0.8 against 5.8 ranges. Lived pay, Q values, targets, noise and lived +pitch change per 1000 steps are close to v8's log up to 100k. v8's own sweep at 100k says 2.8, not 5.8, so the number depends on the start states.
9 of 12 recorded lives have +pitch under 1 range at 100k: v8 is the unusual one. One slip: the copy resets the body twice at the start, so its start states are shifted by one episode.

### +pitch: own practice is much faster, the data of others is not worthless

Net change of +pitch in ranges (fork: 0.8), the two runs of each arm:

| lived practice | batches on | 10k | 20k | 30k | 40k |
|---|---|---|---|---|---|
| +pitch | +pitch (b1) | 69, 71 | 96, 82 | 100, 99 | 104, 98 |
| other 33 | +pitch (bs) | 21, 4 | 26, 1 | 40, 69 | 69, 60 |
| none | +pitch (b0) | 4, 20 | 6, 3 | 29, 8 | 27, 20 |
| +pitch | all 34 (b) | 72, 44 | 19, 27 | 24, 80 | 66, 76 |
| all 34 | all 34 (d) | 1, 10 | 1, 30 | 18, 2 | 2, 20 |
| none | all 34 (a) | 5, 1 | 10, 1 | 1, 3 | 51, 1 |
| none | pay only (e) | 2, 0 | 0, 4 | 0, 1 | 0, 0 |

- **By the planned reading: partly shared.** Own +81, others +29 (noise 8.7), others / own 0.36; 0.31 and 0.40 in the two runs. The limit to "own practice counts" was 0.25, and the noise reaches down to it.
- **Rates per 1000 steps:** c1 6.5, c2 2.6, c0 0.5; c2 / c1 0.40 (5 to 95%: 0.23 to 0.59).
- **That ratio is not a constant.** It is 0.08 at 10k, 0.12 at 20k, 0.50 at 30k, 0.58 at 40k (looked at afterwards), because own practice levels off near 100 ranges and the rest catches up. What stays: with own practice +pitch passed 60 ranges within 10k steps of life, about 4.5k own steps;
  with the practice of others it took 30k to 40k.
- **Sharing was seen only with every batch on +pitch.** With batches over all 34, as in a real search, others gave +2 where own practice gave +38 (others = m, x, d; looked at afterwards; c2 / c1 0.17, -0.10 to 0.42). Practice spread over all 34 (d) did no better than none (a): +0.9.
- **Pay follows own practice only**, as far as this shows: own +1,834 per episode, others -227, noise 510. At 40k +pitch pays 2,500 to 3,700 with its own practice, against about 10,000 for the pay self.

### -pitch: no answer

Nothing rose. After 18k own steps with every batch on it, it is at 0.7 and 3.0 ranges. So 4.5k steps wake one of the two opposite pitch wants and 18k do not wake the other, from the same state.

### +8, forward velocity: updates, not data

By the planned reading, with own practice just under twice its noise: own +0.30, others +0.25, noise 0.16, while updates alone gave +0.54. With batches on it, it reaches its ceiling of about 1.9 to 2.0 ranges with any data, own data at 10k, no practice data at 40k.
With even batches own data matters: +0.66, reaching 1.7 to 1.9 at 40k; without it 0.3 to 0.4. This want is close to pay, whose data every arm has.

### Which other want is practised

No sign that it matters. Over the 31 wants not singled out, the variance between arms b, m, x, d is 1.2 (change), 0.9 (discounted change) and 1.2 (pay) times that between two runs; the limit was 2. This is weak: those wants hardly moved in any arm (mean rise -0.04 to 0.00 ranges).

### Guesses

+pitch under 1/4: wrong by the letter, right for the first 20k. b1 above b: right. -pitch partly shared: no answer. +8 by data from others: it was updates. Rise of the other wants from updates: they did not rise.

### What this says for `BamdpIncumbent`

- c2 is not zero, but 0.40 must not go into K Z / (c1 + (K-1) c2) for a search over 34 wants. It was measured with all practice batches on the one want whose rise is counted, and that cannot be so for 34 at once. The number for a shared search is the one with even batches, and it is not told apart from 0.
- Practising all 34 in turn, thinly, is waste here. The reason is not that others' data does the same job; it is that neither data nor updates are concentrated enough to move anything.
- What a concentrated trial shows, it shows early: +pitch was unmistakable after about 4.5k own steps. A want that has not moved by then is not shown to be dead; only one such want (-pitch) was tried for longer.

### Limits

One past, in which +pitch had barely begun; the spread between pasts is unknown, and the copies differ. Two runs per arm. Three wants, one of which moved far. The rates take rises as linear, which +pitch's is not. Noise is pooled over arms, but arms that take off are noisier.
Simulator breaks were watched in lived steps (none) and not in the noiseless runs; peak joint speeds there stayed under 41.

# What turns a movement that is there into pay?

A labelled diagnostic, not a method. Scripts: `pay_fork.py` (learner), `pay_measure.py`, `pay_read.py`; looked at afterwards: `pay_course.py`, `pay_critic.py`. Data in `/var/tmp/infogain/pay/`.

## Written before running

**Start.** b1's end state was saved without optimizer and replay. b1 and e (no practice, batches pay only) are lived again from the same fork at 100k and saved whole at 140k. The relived b1 counts as a start if +pitch moves at least 60 ranges and pays 2,000 to 4,500 (b1: 98 to 104, 2,500 to 3,700).
Every arm then lives 60k steps, one update per step, seed 1, normal resets, only what it lives itself goes into replay.

| arm | life | batches |
|---|---|---|
| on | half pay, half bare +pitch | half pay, a quarter bare, a quarter on the rays (b1 unchanged) |
| back | pay only | pay only |
| bare | half pay, half bare +pitch | half pay, half bare |
| rays | half pay, half on the rays | half pay, half on the rays |
| graft | as back, but the pay self starts with the actor of +pitch, critic kept | pay only |
| control | from e: pay only | pay only |

A ray is a want between pay and +pitch, its angle uniform. on, bare and rays differ only in where between the movement and pay the training lies. In v8 lived practice is half bare and half rays; on and rays stand on either side of that.
Graft: one network serves all selves and the want enters it linearly, so the weights (and their moments) read from "pay" are set to those read from "+pitch", in the actor and its target. The pay self then acts exactly as +pitch did.

**Measured** every 10k, 10 noiseless episodes from the same normal resets, for pay, +pitch and five rays (15 to 75 degrees): pay per episode at the standard step and with the step divided by 8, change of pitch, episodes in which the simulator broke. Life pay, practice included.
**Which episodes count.** An episode counts unless the simulator broke in it or it pays above 26k at the standard step (the bound used in `td7_selves/RESULTS.md`). *Counted pay* sets the others to 0; plain pay is reported beside it.
The *used self* of an arm is the one with the highest counted standard pay at that checkpoint. It *rolls* if it changes pitch by 40 ranges or more.

**Readings** (rewritten after the two starts were relived, before anything was measured or any arm was started: the target is the standard benchmark score, so pay at the finer step is no stop by itself). On the mean of 50k and 60k, for the used self if it rolls, against the pay self of the
control. "Ahead" is by more than twice the noise, the sd between two runs of an arm (second runs of control and back first; of others only where a contrast is under twice the noise).

| counted pay, standard step | step divided by 8 | meaning |
|---|---|---|
| ahead | ahead | **a gain in learning** |
| ahead | not ahead | **counts for the benchmark, depends on the integrator**, and is always labelled so |
| not ahead, but plain pay ahead | either | **does not count: stop** |
| neither ahead | either | not turned into pay within 60k; no verdict |

All three are reported for every arm. How soon: the first checkpoint from which the used self is ahead and stays so. These selves learn at the coarse step; the finer step tests what they learned, not what a learner could reach there. For that see the `_fine` runs.

**Guess.** back: the pay self does not take over the roll (chance 0.8). graft: falls back to running or stays under it for 60k (0.7). rays: the only arm with a used self that rolls and is ahead at the standard step by 60k (0.5); at the finer step not ahead (0.7). Life pay: control best by far.

## Results (starts 46983, 46984; arms 47000 to 47003, 47079, 47080; measured in 46997, 47004, 47081; critic 47118)

**If half of life and half of the batches stay with the movement, it becomes pay by itself 40k to 60k steps after b1's end, in all six runs, and the pay self takes the roll over. The gain is at the standard step only.** One past, seed 1, two runs per arm.

The relived b1 qualifies: +pitch turns 115 ranges and pays 3,797, its pay self 10,449. The control starts from 10,627.

Second runs were made of every arm, because bare, rays and on needed a noise estimate of their own. With all of them the noise is 1,076 (standard) and 729 (step / 8), so "ahead" means more than 2,152 and 1,458. The control's pay self has 12,741 and 7,565 on the mean of 50k and 60k.

| arm | standard, against control (each run) | step / 8, against control | pitch of the used self | reading |
|---|---|---|---|---|
| on | **+4,523** (4,347, 4,698) | -79 | 230, 240 | counts for the benchmark, depends on the integrator |
| bare | **+3,185** (4,958, 1,412) | -775 | 237, 215 | the same, but run 2 alone would not be ahead |
| rays | **+2,791** (3,183, 2,399) | -320 | 209, 202 | the same |
| back | -748 | -620 | 0, 1 | neither: not turned into pay, no verdict |
| graft | -426 | +391 | 0, 0 | neither: not turned into pay, no verdict |

- **Pays in both:** no arm. **Pays at the standard step only:** on, bare, rays. **Pays only through broken or above-26k episodes:** no arm. No lived or measured episode broke, and the highest measured one paid 20,350.
- The differences between on, bare and rays are at most 1.6 times the noise. They are not ranked.
- Not ahead at / 8 is not the same as shown equal: the noise there is 729 on about 7,600.

**How soon** (steps after b1's end; add 140k for the age of the life)

| arm | the best rolling self has reached the control's pay self | the pay self rolls | used self ahead and stays so | score of the used self at 60k (control 12,734, 12,990) |
|---|---|---|---|---|
| on | 40k, 40k | 40k, 40k | 50k, 50k | 19,025, 18,452 |
| bare | 40k, 50k | 50k, 60k | 40k, not by 60k | 18,454, 14,560 |
| rays | 50k, 50k | 40k, 40k | 60k, 60k | 17,185, 16,784 |

All were still rising at 60k.

**Life pay, practice included.** The control earned 0.71M and 0.72M in the 60k. back 0.66M twice; graft 0.66M, 0.65M; on 0.59M, 0.62M; bare 0.62M, 0.55M; rays 0.62M, 0.59M. With the 40k before (b1 0.20M, control 0.40M) on, bare and rays are 0.29M to 0.36M behind at 200k, and none has repaid it.
In the last 10k they earned more than the control per episode: on 2,699 and 3,808, bare 3,760 and 168, rays 2,634 and 646. At those rates on needs another 80k to 120k steps to break even; for bare run 2 the rate says nothing useful.

### Looked at afterwards

- **What turns the movement into pay is more turning, and more turning comes from more practice.** The pay of the +pitch self in on, bare and rays, by ranges turned per episode (`pay_course.py`):

| ranges turned | 100-130 | 130-160 | 160-190 | 190-220 | 220-270 |
|---|---|---|---|---|---|
| pay, standard step | 3,877 | 6,589 | 9,654 | 13,248 | 16,319 |
| pay at step / 8 | 2,881 | 3,947 | 5,479 | 6,738 | 6,646 |
| ranges turned at step / 8 | 109 | 120 | 130 | 144 | 148 |

  The rows differ in training time as well as in turning, so this is a course, not a proof of cause. At / 8 the same selves turn less and their pay levels off below the control's 7,565.
- **The pay critic was right to refuse the roll at first** (`pay_critic.py`; 16 states, discount .99, two runs of bare). At b1's end, going on from the middle of a roll, the pay self's running brings 847 and rolling on 396. That explains back, and why graft fell back to running within 10k: the copied movement was still worth half.
  The two are level at 40k in bare run 1 and at 60k in run 2, and each time the pay self begins to roll within the next 10k or at that point. The critic sees the action only one step ahead, where it finds almost no difference between the two, so the policy can only go over once rolling pays from where it stands.
- **back keeps the movement but does not improve it enough.** Its +pitch turned 88 to 125 ranges throughout and paid 5,362 and 4,670 at 60k.

### Guesses

back does not take over (0.8): right. graft falls back or stays under (0.7): right. rays the only arm that rolls and is ahead (0.5): wrong, on and bare do too. Not ahead at the finer step (0.7): right. Life pay, control best by far: right.

### The shortest recipe these numbers support

1. **On what:** one want that moves, not all 34. Spread evenly, practice did no better than none (second part).
2. **When:** from the start of practice. Whether 100k is the best age was not tested.
3. **How:** b1's setting without a change of phase: half of life on the bare want; half of the batches on pay, a quarter bare, a quarter on the rays. It is the arm with the largest gain and the closest pair of runs, though not provably better than bare or rays.
4. **Give up or go on:** within 10k steps of life the want should be moving (+pitch passed 60 ranges by then, -pitch did not move after 18k own steps).
5. **How long:** until the pay self rolls. That took 80k to 100k steps from the start of concentration, so at age 180k to 200k.
6. **When to turn to pay:** not before the movement pays as much as the pay self (back), and not by copying the actor (graft). Afterwards practice has probably done its work, but stopping it then was not tested.

**What it does not give.**
- *Which* want to choose. +pitch was known here from earlier runs. Trying wants one after the other for 10k each would cost up to 340k steps, more than the recipe saves.
- A repaid debt: 0.3M is open at 200k.
- A gain that survives a finer step.
- Evidence that it beats the learners that exist. v8 adopted the roll at about 230k with one update per step. v11, with two updates and its own choice of want, had it paying as much as running at 150k and scored 21,655 at 200k; on scored 19,025 and 18,452 there. Those are single lives, and such milestones differ by a factor of about 1.7 between runs.
- The spread between pasts, which is unknown. Copies of one past already differ: bare's two runs are 3,546 apart.
