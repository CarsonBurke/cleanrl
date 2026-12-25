# Is a want short of updates or short of data?

A labelled diagnostic, not a method. The wait for forward pitch is learning time, not search (`benchmarks/practice_critic`). v8 makes one update per lived step. Here the data are frozen and the updates go on. `benchmarks/practice_price` (own_fork.py) does the other half: living against batches.
Scripts: `learn.py`, `turns.py`, `batches.py` (learners), `measure.py` and `starts.py` (measurement), `rolls.py` (turns in the data), `read.py`.

## Written before running

**The data** are the 100k steps of v8's life as relived by `own_fork.py`, in the order lived, so they can be cut at any time. **The learner** is v8's own, with its own batches: priorities, half pay, a quarter bare wants, a quarter rays, shares of the wants as the life had them when it was frozen.

| arm | data | updates so far, then further |
|---|---|---|
| fork | all 100k, from the saved networks, targets, optimizer moments and priorities | 74k, then up to 160k |
| 100k | the same data, learner run anew over the life's own schedule of data and updates | 74k, then up to 100k |
| 75k, 50k | the life up to there; run anew, since `past_50/75.pt` lack targets, moments, priorities and the learning encoder | 49k and 24k, then up to 160k |
| half, quarter, none | 100k, but only that part of the steps lived for forward pitch (5.8k, bare and mixed; whole stretches, drawn anew for each seed) was ever in the replay | 74k, then up to 100k |

Three seeds of the batches per arm. Saved after 0, 10k, 20k, 25k, 40k, 50k, 80k, 100k, 160k further updates.

**Measured** for forward and backward pitch, height up and down, +8 (the X of the fork test), +4 (the confined want with the largest overclaim at 100k), the pay self, and forward pitch mixed with pay at 45 degrees. All noiseless, from normal resets only:
- **M**: 24 episodes, the pay self for 50 to 500 steps, then the want for 400: change along the want in ranges under random acting, and pay per step;
- **N, O, pay** as in the fork test, same 8 resets, 1000 steps.

**For scale.** v8's recorded life has M = 5.9 for forward pitch at 100k and 54.7 at 200k, there with 174k updates and 200k steps of data. The relived life has 1.5 at 100k.

**Readings** for forward pitch, on M. Noise is the sd between seeds of an arm.
1. *Updates or data?* Rise of fork at +100k (174k updates in all, as the life at 200k) over the life's own rise from 100k to 200k (53). At least 3/4: **short of updates**. At most 1/4: **short of data**. Between: both.
2. *Learnt from half the life?* 50k or 75k counts as enough if M reaches 27 (half the life's value at 200k) at some point in all three seeds. Then that part of the wait was updates. At equal updates (74k), 50k against 100k of data says what the second half of the data gave.
3. *Do further updates harm?* M of forward pitch, or pay of the pay self, falls from its best by more than twice the noise and by a quarter. Suspects, each compared between the best point and the end:
   overclaim (claim minus what came, discounted) more than doubles; the twins' disagreement more than doubles; dormant units rise by 10 points or the rank of the last hidden layer falls by a quarter; the states it reaches lie a quarter further from the data, or its actions a quarter further from those taken near there.
   A suspect is not a cause: they may all move with time.
4. *Own data at equal updates.* M of half, quarter and none against 100k, averaged over +40k to +100k. If quarter keeps three quarters, own data is not what is short. If none keeps three quarters, the others' data would do.
   If the 100k arm itself stays under 5 ranges, reading 4 says nothing.

**Guess.** Between the two on reading 1, nearer to data: a rise of about a quarter to a half of the life's. 50k is not enough in any seed. Harm shows by +160k, as overclaim and actions away from the data, not as dead units. Half the own data does little, none loses most.

**Limits known beforehand.** Frozen data is harder than a life that goes on: nothing corrects a wrong claim. So "updates help here" would carry over, "updates do not help here" would not. One body, one relived life, one schedule of wants. The data was lived by one learner; those run anew learn from it without having acted.

**Changed while running, after the first tables of the fork arm.** Asked to stay with seed 1, I stopped seeds 2 and 3 of the batches. The fork arm had all three by then, and its spread is the noise used everywhere. The other arms have one run each, so "in all three seeds" in reading 2 becomes "in the one run".
Also learnt then: in the relived past forward pitch moves 0.8 ranges in 1000 steps at 100k, against 5.8 in v8 itself. The copy was since checked (`practice_price`) and no sign of a fault was found; see the limits at the end.

**A second test, written after the first tables and before it ran.** From 75k of data forward pitch did not move however many updates followed; from 100k it moved in every arm, also with a quarter of its own steps. So something lived between 75k and 100k matters that is not its own practice. In the data the body had been
upside down for 3,600 steps by 75k without ever getting back on its feet. It did so in two episodes only, 95 (lived as height up) and 99 (lived as pay when it passed the point). `turns.py`:

| arm | data | then |
|---|---|---|
| 75kturns | 75k and the 2k steps of episodes 95 and 99 | 100k updates from the learner at 75k |
| 75kother | 75k and two other episodes, drawn at random from those of 75 to 99 without a full turn | the same |
| noturns | 100k without episodes 95 and 99, learner run anew | 74k, then 100k |
| noother | 100k without the same two others | the same |

If the first full turns are what was missing: 75kturns and noother move, 75kother and noturns do not (under 3 ranges at every point). I expect that, with chance 0.7. Fresh start states are measured as well: 32 that are the same at every checkpoint, with the spread over them.

**A third test, written after the fork test's networks were measured and before it ran.** Read-only from its files, N of forward pitch at 10/20/30/40k further steps: life pay with even batches 5, 10, 1, 51 and 1, 1, 3, 1; life of all wants with even batches 1, 1, 18, 2 and 10, 30, 2, 20. Frozen data here gives 50, 56 and 32 already
at 10k. So living on seems to do *less* for it than not living. But the batches differ: mine keep the life's last plan, in which forward pitch has a share of 15% (height up 18, height down 12, backward pitch 19); theirs are even, 3% each. `batches.py` gives the frozen fork their batches, 40k updates, saved every 5k:

| arm | data | wants in the batches | beside |
|---|---|---|---|
| even | frozen at 100k | all 34 evenly | a, d |
| own | frozen at 100k | forward pitch only | b0 (lives pay), b1 (lives the want) |

Mean N over all points. even above 25 (a and d lie at 2 to 17 per run): new data of other selves holds the want back at equal updates, presumably by thinning out the old rows. even under 17: it was the batches. own near b1 (90): own data adds nothing once the updates are its own. own near b0 (15): it is own data that counts there.
Guess, before any network of it existed: even above 25 with chance 0.4; own about 40, between the two.

**Added after the third test was read and before this ran.** even did not move at any point, fork did by 10k. That can be the number of updates on the want: 40k at a share of 3% are 1,200, 10k at 15% are 1,500. Or the share itself: a want that is a small part of the batches is drowned by the others.
`batches.py 1 long` goes on with even batches to 160k (4,700 on the want). If N is above 10 at two of the points from 60k on, the count decides and more updates of any mix would do; if not, the share does. Guess: it moves, chance 0.6.

## Results

Units: ranges under random acting. N: 1000 steps from the fork test's 8 resets, as there. M: 400 steps after the pay self has run. Forward pitch only, unless said. Full tables: `read.py`.

**In short.** Both, one after the other. First forward pitch is short of an event in the data: from what was lived by 75k no number of updates teaches it. Once that is there it is short of updates *on itself*, about 1,500 to 3,000. After those, more updates add nothing and it is short of its own living.

**Frozen data, further updates** (N; fork: three seeds of the batches, the others one)

| arm | 0 | 10k | 20k | 40k | 80k | 100k | 160k |
|---|---|---|---|---|---|---|---|
| fork | 1 | 50 / 56 / 32 | 21 / 21 / 23 | 35 / 57 / 31 | 62 / 70 / 42 | 13 / 47 / 21 | 53 / 39 / 60 |
| 100k, learner anew | 51 | 15 | 54 | 43 | 65 | 67 | |
| 75k | 1 | 0 | 1 | 1 | 1 | 1 | 1 |
| 50k | 0 | 0 | 1 | 0 | 1 | 1 | 1 |
| own data 1/2 | 4 | 48 | 70 | 49 | 72 | 31 | |
| own data 1/4 | 1 | 10 | 15 | 49 | 75 | 67 | |
| own data none | 28 | 63 | 59 | 24 | 56 | 36 | |

v8 has 7 at 100k and 135 at 200k; v11 0 and 266.

**The same 32 start states at every checkpoint.** Within a checkpoint the spread over starts is small, sd 7 on average. Between checkpoints of one learner it is 18, between seeds of the batches 14. Fork, seed 1, median (quarter to three quarters): 0: 0.8 (0.8 to 0.8), 10k: 50 (45 to 55), 20k: 22 (20 to 24), 40k: 40 (26 to 53), 80k: 63 (57 to 66), 100k: 14 (7 to 17), 160k: 51 (48 to 52).
So what a reading depends on is above all *which* checkpoint is read, not where it starts. v8's own network at 100k is an exception, just at take-off: 4.3 (2.8 to 7.4), half of the starts above 5.

**The four readings**
1. *Updates or data.* M rises by 12.8 at +100k, 0.24 of the life's rise: **short of data**, but just under the line (0.25) and with a noise of 8. The rise is there after 10k; from +10-40k to +50-160k it grows by 5 to 16 on the 32 starts, within the noise between checkpoints.
2. *Learnt from half the life?* **No**, neither from 50k nor from 75k: at most 1.2 and 2.5, over 160k updates. The mark (27) was too strict, no frozen arm reaches it; the difference between 1 and 20 does not hang on it.
3. *Harm.* See below.
4. *Own data at equal updates.* half 0.97, quarter 1.03, none 0.76 of the 100k arm. Own data lived *before* the want could move is not what is short, and hardly even needed.

**Second test: were the first full turns missing?** Partly foreseen, partly wrong. `rolls.py`: before episode 75 the body never turned further forwards than 0.59, that is, it fell on its back and stayed there. N at 10/20/25/40/50/80/100k:

| arm | N |
|---|---|
| 75k and the two episodes with a full turn | 6, 1, 6, 2, 5, 27, 12 |
| 75k and two other episodes | 1, 1, 0, 1, 1, 1, 1 |
| 100k without the two | 77, 6, 25, 68, 16, 34, 12 |
| 100k without two others | 2, 13, 14, 6, 22, 19, 18 |

Two episodes in 77 are enough to set it going, slowly. But they are not needed: without them it moves as well. So the expectation about noturns failed. Between 75k and 95k there are 86 steps past 0.6 turns, which may do the same; which rows matter is not settled. Neither of the two turning episodes was lived for forward pitch when it turned.

**Third test: the batches.** Mean N over 10 to 40k. The rows on living are the fork test's networks, read only, both runs.

| after the fork | wants even (3% on it) | the life's plan (15% on it) | that want only |
|---|---|---|---|
| nothing lived | 2 | 31 / 41 / 27 | 24 |
| pay lived | 17 / 2 (a) | | 17 / 13 (b0) |
| all wants lived | 6 / 15 (d) | | |
| that want lived, half the time | 46 / 57 (b) | | **92 / 88** (b1) |

- even lies under 17: it was the batches, not living, that made the frozen fork look better than arm a.
- With even batches it does move in the end: 4, 1, 2, 1, 17, 23, 20, 22 at 20k to 160k. So it is mainly the *count* on the want, not its share: 1,500 at 15% by 10k, 2,400 to 2,900 at 3%, at most 5,000 alone (saved no earlier). Count here is updates times the want's share among the wants; in every batch half the rows are for pay besides.
- own is nearer to b0 than to b1: with 40k updates all on the want, frozen data stays at 24 and swings between 0 and 68, against about 90 when it is lived. At equal updates on it, its own living is worth about four times. That is not at odds with reading 4: there the own steps were from a self that did not roll yet, here from one that begins to.

**Harm**
- *Forward pitch itself*: none that lasts. It swings by a factor of five between checkpoints, and comes back.
- *Pay self*: 9,530 to 9,110 / 8,670 / 9,410 at +160k. Under the mark of a quarter, but after 40k steps the fork test's arms that live pay or all wants (a, d, e) are at 10,900 to 12,100, frozen ones at 9,000 to 9,600.
- *Forward pitch mixed with pay*: pay falls from 9,450 to 7,360 / 740 / 8,900, over the mark in one seed clearly. That self starts to roll, which costs pay here.

| suspect | from the fork to +160k | meets its mark? |
|---|---|---|
| overclaim of pay, pay self | 44 to 185 / 205 / 131 (what came: 940) | yes |
| the same, mixed self | 36 to 187 / 205 / 100 (what came falls from 670 to 600 / 250 / 660) | yes |
| overclaim of forward pitch by its own self | 0.2 to -0.8 / 0.1 / -1.0 | no |
| states and actions away from the data, pay self | 0.73 to 1.3; 0.59 to 1.35 | yes |
| twins, forward pitch | 0.008 to 0.03; tiny against the claim | yes, but hardly matters |
| dormant units and rank, pay self | 6% to 6%; 223 to 220 | no |
| the same, last hidden layers, forward pitch | actor 54% to 69%, 90 to 64; critic 54% to 69%, 103 to 69 | yes |

The pay side is what goes wrong, and there it is overclaim on actions outside the data; that is what fresh living corrects. For forward pitch the last layers do shrink, but it still learns late (even batches: from 100k on), so it does not stop learning here. In v8 and v11 the actor's last layer for it widens again as it is lived. These move together with time; no one of them is shown to be the cause.

**The other wants.** Backward pitch, height up and down, +8 and +4 do not move with updates: |M| stays below 1 (+8: from -0.7 to about -1.2). One exception, backward pitch 2.1 in one seed at +160k. More updates cure +4's overclaim (16 to 3) without its moving. Backward pitch is as free as forward pitch and has the largest share of all, 19%: for it the event is still missing. v8 and v11 also do not have it at 100k.

**What v12 should do per step**
- *Updates.* One per step is enough by count: what matters is how many fall on the want. Keep its share at 15% or more once it can move: 10k steps, against about 100k with even batches. A second update per step halves the first wait at most and cannot replace living. That v11 (two per step) is ahead at 200k is one run, and is not explained by this.
- *Data.* As soon as a want begins to move, live it for about half of the time and put the batches on it (b1). Before that, its own practice is worth little; what is missing is a rare event that any self may bring, so vary the selves.
- *Not told here*: the best number of updates per *lived* step. All living arms have one, all frozen ones have no life. The test that would tell is b1 with 2 and 4 updates per step from this same fork. Nor is it told how to know the moment "it begins to move" other than by watching it; one reading is not enough, since checkpoints differ by a factor of five.

**Limits.** Frozen data is harder than a life that goes on: "updates helped" carries over, "updates stopped helping" need not. One body, one relived life, one fork; seed 1. Only the fork arm has three seeds of the batches, all others one run, and with swings this large differences under a factor of two between single runs mean nothing. The learners made anew learn from what another learner lived.
The relived life is a copy of v8. It was checked, no sign of a fault was found, and its state is the usual one (9 of 12 recorded lives are below 1 range at 100k; v8's own log says 2.8, not 5.8). One slip: it resets the environment twice at the start, so its start states are one episode off. In the arms with own data cut, the scale of the changes was still that of the whole data.
The second and third test were thought of after seeing tables. The table of the third sets my runs beside another agent's: same fork, learner and resets, but 8 checkpoints (even, own) or 10, 20, 25, 40k (plan) against 10, 20, 30, 40k. "Count, not share" rests on one run at each share.

# How many updates per lived step, and what is the event?

## Written before running

**A fourth test: b1 with 1, 2 and 4 updates per lived step** (`rate.py`). From the same fork at 100k, seed 1, 40k steps: life half pay, half forward pitch; batches half pay, the other half forward pitch and the rays from it to pay. The learner trains after each episode, as in the fork test, so the acting networks change once per 1000 lived steps in every arm.
Everything counted in updates (target copies, encoder, noise temperature) runs as much faster. Saved every 5k. No 1-update network of this kind exists at 5, 15, 25, 35k, so that arm is run here; the fork test's two b1 runs (b1_1, b1_2; 10, 20, 30, 40k) are scored again on the same 32 starts and give the noise between runs.

Read for each arm, over the eight checkpoints, median over the 32 starts at each:
- *Forward pitch*, mean over checkpoints. A gap to the 1-update arm of **25 ranges** counts. Reason: 18 between checkpoints gives about 6 on a mean of eight and 9 on a difference, if they were independent, and two runs of b1 lie about 5 apart. Under 25: not told apart.
- *Its pay*, mean over 25 to 40k, in units of 1000 per episode: a gap of 1.5 counts. Two runs of b1 differ by 0.8 there.
- *Speed*: first checkpoint from which the median stays above 60 ranges. Only a difference of two checkpoints counts.
- *Pay self*, mean over checkpoints: a gap of 600 counts (sd between checkpoints about 400).
- *Overclaim of pay by the pay self*, claim less what came (`measure.py`), mean over checkpoints. If the pay self is lower by 600 and its overclaim at least twice that of the 1-update arm: more updates pull it down **by overclaim**. Lower without that: pulled down by something else.
- *At equal updates*: 2 updates at 5 to 20k beside 1 at 10 to 40k. If they agree within 25 the count of updates is what drives it, if the latter is ahead by 25 it is the living.

More updates are worth it only if forward pitch or its pay gains by its mark and the pay self doesn't lose by its own.
Guess: 2 and 4 are not told apart from 1 in forward pitch (chance 0.65 each), since b1 is at 70 by 10k already; the pay self loses 600 at 4 updates (0.4), at 2 (0.15); if it does, by overclaim (0.7).

**Added after the first run of each arm was read.** 2 updates came out 31 ranges behind 1, 4 updates 24 ahead and far ahead in pay. That order makes no sense as an effect of the rate alone, so the spread between runs at 2 and 4 is needed and not only that at 1. Each gets a second run with the same seed; the GPU's rounding makes it another run (rate1 and b1_1 share all seeds and lie 14 apart at 10k).
What counts now: an arm is ahead or behind only if both its runs lie outside the three runs at 1 update, on forward pitch over all checkpoints and on its pay from 25k.

**A fifth test: what is the event?** (`event.py`; reading only.) Ten different sets of data: forward pitch was learnt from seven (100k, which is also the fork's; half, quarter, none, 75kturns, noturns, noother) and not from three (75k, 50k, 75kother). A candidate tells them apart if its value is higher in every one of the seven than in every one of the three. No threshold is set by hand, so each has one free number.

Eighteen candidates, fixed now, before any was scored:
- *turning*: furthest forward turn, and largest forward swing, in an episode; largest forward change in 10, 30, 100 and 300 steps; fastest forward step; largest discounted forward change to come;
- *from the back*: furthest forwards within 50 steps from upside down; times from the back to the feet within 100 steps, forwards, and either way;
- *a closed chain*: the turn is cut into 16 phases; in the rarest or weakest of them, the number of forward steps, the fastest forward step, the best 10 steps;
- *the critic* of the learner at 75k, forward pitch's claim: largest one-step error, largest one-step rise, most that came above it, and the 99.9% point of that.

**Chance.** The ten sets are nested and differ in little more than episodes 95 and 99, two others, and the rest from 75k on. To tell them apart it's enough to have a record in 95 or 99, another in the other 21 episodes after 75k, and none in episodes 85 and 86 or before. So the same test is put to arbitrary readings, the top of each recorded column and of 3000 random mixtures of them, over 1, 10 and 30 steps.
If a share p of those pass, 18 p candidates are expected to pass by chance. Survivors count as a finding only if p is under 1%; otherwise they are candidates for a test on another life, no more.
Guess: something about getting off the back passes (0.7), p is a few per cent, and nothing is settled by these ten sets.

## Results of the fourth and fifth test
