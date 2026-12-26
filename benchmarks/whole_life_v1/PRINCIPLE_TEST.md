# Does finding out emerge in one life? (and what was planned against the hope loss)

**The hope loss was withdrawn before any of its tests ran.** Nothing was in the queue, so there is no outcome: of its section below only "By hand" stands. The recurrent learner's tests come first; the last of them, "The principle itself", diverged and settles nothing.

# One latent, one life
Script: `one_life.py`. About "One latent, one objective" and "Not TD7 with changes" in `PRINCIPLE.md`, open point 1.

## Written before any run (25 December)

**World.** An episode is a corridor of 4 places, one act at each. Act 0 is safe and pays `s`. Of the three others one pays 1 at that place and two pay 0. Which one, at each of the four places, is the *unknown* (81 settings). It holds for `E` episodes, then another is drawn and a mark is seen once. The body sees its place, its last act and pay, and the mark. So each place is met once an episode, and what was found out there is of use only in later episodes, to one who remembers. Without memory across episodes nobody earns more than the greater of `s` and 1/3 an act where unknowns come and go.
**Bayes** is exact: the four places are independent, each a choice among three with one good. For `E` = 8 it tries until found.

**Learner.** One layer of gated linear attention over the whole life: a matrix state, each step fades it by a learnt, input-dependent gate and writes key times value; act and worth are read from it by a small network. (KDA less its erase, so that a stretch can be read in parallel.) It is never reset. Learning: every 8 acts, 8 stretches of 128 acts of its own life are read again in order, from the state it had there, half from the last 4,096 acts and half from all; loss is policy gradient on the claim's surprise plus the squared surprise, corrected for acts drawn by older weights (V-trace), discount .97. Acts are sampled from its own policy. No bonus, no entropy term, no target network, no noise. Weights start fresh in every life and see no other life.
**Twins.** *Cut*: state emptied at every episode start, in life and in re-reading. *None*: no state at all. *Shuffled*: only in the frozen test, the state is swapped at each episode start with that of a life branch that met another unknown.
8 lives a cell, two learning rates (1e-3, 3e-3), each twin gets its better one. 64k acts a life, so 2,048 unknowns at `E` = 8.

**Lives.**
- (a) `E` = 8, unknowns drawn from 61 settings, `s` = .2 (trying blindly costs nothing) and `s` = .4 (trying blindly costs 1/15 an act, finding out pays).
- (a, fewer kinds) `s` = .2, the same number of changes, but drawn from only 1, 4 or 16 settings.
- (a, rarer) `s` = .2, `E` = 32 and 128: 512 and 128 unknowns in a life of the same length.
- (b) `s` = .4, one unknown for the whole life.

**Frozen test**, at 16, 64, 256, 1,024 and all of the changes (and same acts in b): weights fixed, state as it is; a setting out of the 20 *never met* comes in with the mark, for 8 episodes, 64 branches. Also the same change without the mark. Measured:
- score = (pay - max(s, 1/3)) / (Bayes - max(s, 1/3)), over the 8 episodes;
- pay in each of the 8 episodes: does it rise?
- **does what was found out change the act at the same place one episode later**: chance to repeat an act there after it paid 1, and after it paid 0;
- the same with the state shuffled.

**Kill mark.** (a) is lost if at the end of life the learner isn't ahead of its cut twin by .1 of the score, in the frozen test on settings never met, with `s` = .4. With `s` = .2 only, it is a condition and not a success: then finding out emerges only where it is free.

**Forecast.**
- `s` = .2: score .6 at the end; ahead of the cut twin first at 256 to 1,024 unknowns. Repeats after 1: over .8, after 0: under .15.
- `s` = .4: ahead by .1 in .45 of my expectation; the danger is that it settles on the safe act first and then never sees finding out pay. I expect some lives to do one and some the other.
- Kinds: from 1 setting nothing on new ones (0 or below), from 4 below .1, from 16 about .3.
- Rarer: what counts is the number of unknowns met, so 512 about like the main life at 512, 128 nothing.
- (b): no change of act from the state alone (repeat after 1 minus repeat after 0 under .1). In life the weights find the good act at some places and settle on safe at the others.
- Shuffled falls to the cut twin or below.

## Result of the pay-alone learner (job 47657, 3 min, seed 1)
Score in the frozen test, settings never met, mean of 8 lives (standard error about .11 where lives differ, .04 in the twins). Better learning rate at the end for each.

| life | unknowns met | whole, at 32k acts | whole, at the end | cut twin | shuffled | repeats after 1 / after 0 |
|---|---|---|---|---|---|---|
| `s` .2, `E` 8 | 2,048 | .16 | **.37** | .00 | .01 | .96 / .53 |
| `s` .4, `E` 8 | 2,048 | .04 | **.31** | -.07 | .02 | .97 / .47 |
| `s` .2, `E` 32 | 512 | .36 | **.71** | .09 | .05 | .97 / .15 |
| `s` .2, `E` 128 | 128 | .13 | **.31** | .02 | .03 | .90 / .46 |
| 16 settings | 2,048 | .06 | .18 | .03 | .00 | .91 / .66 |
| 4 settings | 2,048 | -.04 | .01 | -.04 | .00 | .98 / .97 |
| 1 setting | 2,048 | .01 | .01 | -.03 | .01 | 1.00 / 1.00 |
| (b) one unknown | 1 | -.09 | -.09 | -.11 | -.09 | 1.00 / 1.00 |

- **Kill mark: not hit.** At `s` = .4 the learner ends .38 ahead of its cut twin (standard error .14), mark .1. Lives split: four of eight at .21, .64, .74, .90, four at 0 or below, settled on the safe act. 24 new lives at 1e-3 in the later jobs: .14 ± .06 against -.09 ± .03 for a cut twin, so it holds, smaller. At `s` = .2 16 new lives gave .50 ± .08.
- So yes: weights trained on one life by pay alone make the state find out and use a setting they never met, with no gradient step. Pay in the 8 episodes rises from .33 to .57 (`s` = .2) and to .84 (`E` = 32). With the state shuffled it doesn't rise.
- It comes late: nothing in any cell by 8,192 acts (at most .07), first signs at 32,768. Bayes is 1; the best cell's lives are at .56 to .95, but one at -.09.
- **Forecast against outcome.** `s` = .2: .6 forecast, .37 came; repeats after 0 under .15 forecast, .53 came. `s` = .4 as forecast, split lives. Kinds right for 1 and 4 settings, 16 lower than forecast (.18 for .3). (b) right. **Rarer was wrong**: I said the count of unknowns decides. 512 long ones gave more than 2,048 short ones, 128 nearly as much. What went before looks more like acts lived than unknowns met, as long as they differ: 2,048 changes among 4 settings gave nothing.
- The learning rate matters and no single one is best: at `s` = .4 1e-3 gave -.01 and 3e-3 .31; at `E` = 32 .71 and .49. Taking the better of two flatters a little.

## A second learner: weights trained by foresight
Script: `one_life_foresight.py`. **Written after the results of the pay-alone learner (job 47657, below) were seen, and before any run of this one.** So the pay-alone numbers guide these forecasts.

**Belief.** At the start of each episode the state is asked, for each of the 16 pairs of place and act, what that act will pay there in the coming episode. A learnt key per pair reads the state, a small network turns what it reads into a number. Error: squared, against what the episode then paid, for the acts really done. Between two episodes the belief is written over; if the belief is right, that write can't be foreseen (`foreseen`). I train on the outcomes and not on "the write can't be foreseen": a state that never writes passes the second perfectly.

**Learners**, all with the same state, body and re-reading:
- *pay*: weights trained by pay alone. The belief is a probe: it learns to read the state, its gradient doesn't enter the state.
- *both*: the state's weights are trained by pay and by foresight, each gradient clipped by itself so neither drowns the other.
- *foresight*: the state's weights (what is written, where, how long kept) are trained by foresight alone, act and worth read from it are trained by pay.
- *both, cut*: *both* with the state emptied at each episode start.

**Four things measured apart**, weights frozen, settings never met:
1. *Knows*: risky acts are forced at random for 8 episodes; squared correlation of belief with truth over the 12 risky pairs, after 2 and after 8 episodes, against exact Bayes with the same history.
2. *Uses*: after those 8 forced episodes it acts for itself for one: score of its pay there, 1 = always the good act.
3. *Explores*: nobody forces it. Score over 8 episodes as before, and the share of places where it ever did the good act.
4. *Foreseeable part of its writes* in its own life, last 4,096 acts: how much of the variance of the write from one episode to the next a linear fit on the belief predicts out of sample, pairs across a change left out (there the question itself changes); beside it the size of the writes, since no writes also can't be foreseen.

**Forecast.**
- `s` = .2: *foresight* and *both* know at least half of what Bayes knows after 256 unknowns, *pay* under .1 of it until its acts improve. Acts .1 ahead of the cut twin at 256 unknowns, a quarter of what *pay* needs; .6 at the end.
- `s` = .4: lives still split. End score .35, no more than .2 above *pay*. Lives settled on the safe act see no outcomes, so their knowing decays as well.
- Kinds: from 4 settings knowing .2 of Bayes and acts below .1; from 16, .3 in acts.
- Foreseeable part: over .2 early, under .05 at the end, and it falls before the acts improve. Across lives it says little about the acts.
- (b): knows nothing about a new setting.

**Marks.** Foresight earns its place over pay alone if at `s` = .4 it ends .2 ahead of *pay*, or at `s` = .2 gets .1 ahead of the cut twin with a quarter of the unknowns; better learning rate for each. The finding "it foresees and doesn't explore" is there in any cell, or any clear group of lives, with knows at least half of Bayes, uses at least .5 and explores under .1.

### A third look: is it the state or the acts?
**Written after jobs 47663 and 47664 (result below) and before this run.** Those showed states that know far sooner than the acts improve. Two gaps: whether the state holds enough to act on, and a foreseeable part that couldn't be measured where the writes are rare, as weights drift in life. Learning rate 1e-3, fresh lives, *pay*, *both*, *foresight*. No change to any learner. Added to the frozen test:
- *Acts by belief*: at each place the act with the highest believed pay for the coming episode, for the same 8 free episodes, and for the one episode after 8 forced ones. By hand, with an exact belief this scores 1 at `s` = .2 (what is unknown is worth 1/3, more than .2) and 0 at `s` = .4 (1/3 is less than .4, so it never tries).
- *Foreseeable part, weights frozen*: writes within the 8 forced episodes, fit on half the branches, tested on the other half.

**Forecast.** *Foresight* acting by belief: `s` = .2 .35 at 8k acts and .75 at the end; `s` = .4 explores under .1 always, yet uses over .6 at the end. Foreseeable part under .1 for *foresight* and also for *pay*, which knows far less.

### A fourth look: what makes belief dare at `s` = .4?
**Written after job 47675 and before this run.** One forecast there failed badly: acts by belief do explore at `s` = .4, though an exact belief never would. An untried act is worth 1/3, so a small error upward, or a find left over from before the change, is enough for a first try (after one miss the rest are worth 1/2 and the tries go on). At `s` = .6 small errors aren't enough, not even after a miss, while Bayes still tries. So lives at `s` = .4 and .6, `E` = 8 and 32, same three learners. Added: in the episode of the mark, the share of places where the belief dares, the mean believed pay of the act it dares, and how often that act is the one that was good before the change (1/3 by chance).

**Forecast.** `s` = .6: nobody explores, neither by policy nor by belief (all under .1). `s` = .4: the belief dares at over half of the places, believing .4 to .5, and less than half of those acts are old finds.

### Result (jobs 47663, 47664: 10 min each; 47675, 47681: 3 and 4 min; seed 1)
No single foresight learner reached either mark. All numbers below: learning rate 1e-3, no picking, lives of all four jobs pooled (16 to 24 a cell, 8 for 16 and 4 settings and `s` = .6), ± standard error. Lives of different jobs differ in their worlds and draws, but some starting weights may be shared.

At the end of life; *knows* and *uses* after 8 forced episodes:

| life | learner | knows, at 8k acts | knows | uses | explores | by belief, at 8k | by belief |
|---|---|---|---|---|---|---|---|
| `s` .2, `E` 8 | pay | .02 | .35 ± .06 | .40 | .50 ± .08 | .12 | .45 |
| | both | .12 | .50 ± .07 | .41 | .47 ± .10 | .26 | .62 |
| | foresight | .38 | .86 ± .03 | .64 | .72 ± .05 | .53 | .90 |
| `s` .4, `E` 8 | pay | .01 | .09 ± .03 | .07 | .14 ± .06 | -.02 | .08 |
| | both | .10 | .29 ± .06 | .18 | .21 ± .08 | .08 | .35 |
| | foresight | .20 | .47 ± .07 | .20 | .27 ± .06 | .26 | .49 |
| `s` .2, `E` 32 | pay | .02 | .41 ± .05 | .52 | .62 ± .07 | .09 | .74 |
| | both | .21 | .77 ± .05 | .75 | .81 ± .04 | .36 | .89 |
| | foresight | .29 | .88 ± .03 | .54 | .56 ± .05 | .48 | .94 |
| `s` .4, `E` 32 | pay | .01 | .18 ± .05 | .22 | .28 ± .07 | -.09 | .21 |
| | both | .13 | .46 ± .07 | .37 | .44 ± .07 | .11 | .45 |
| | foresight | .15 | .54 ± .07 | .25 | .30 ± .05 | .18 | .50 |
| `s` .2, `E` 128 | pay | .01 | .25 ± .04 | .30 | .32 ± .08 | .05 | .49 |
| | both | .05 | .54 ± .07 | .40 | .43 ± .07 | .16 | .65 |
| | foresight | .11 | .77 ± .03 | .29 | .30 ± .03 | .22 | .83 |
| 16 settings | pay | .01 | .18 ± .07 | .16 | .20 ± .09 | | |
| | both | .15 | .41 ± .07 | .32 | .35 ± .10 | | |
| | foresight | .22 | .45 ± .05 | .15 | .20 ± .04 | | |
| 4 settings | all three | .00 to .07 | .01 to .07 | 0 | 0 to .06 | | |
| (b) one unknown | all three | 0 | 0 | below 0 | below 0 | | |
| `s` .6, `E` 8, 32 | all three | 0 to .09 | .03 to .11 | 0 | 0 | -.28 to -.50 | -.13 to -.28 |

*Both* with the state cut: knows .01 to .04, explores -.09 to .08 everywhere. Bayes: 1 in every column but "by belief", which by hand is 1 at .2 and 0 at .4 and .6.

**1. How many unknowns until the state learns a new one without a gradient step.** Knowing over a quarter of what Bayes knows: *foresight* by 256 unknowns at `E` = 8 (8k acts), 64 at `E` = 32 (8k), 64 at `E` = 128 (32k). *Pay*: between 1,024 and 2,048, 256 and 512, and about 128. So an eighth to a half of the life that pay alone needs. Over the six varied lives foresight knows .42 ± .03 more than pay at the end, *both* .25 ± .03 more.

**2. The acts gain much less.** Explores, over the same six: *both* +.11 ± .05 over pay at the end, +.12 ± .03 at half the life; *foresight* +.05 ± .04 and +.10 ± .02. At 8k acts *foresight* already knows .11 to .38 and its acts are at -.02 to .08.

**3. Where it is lost: between the state and the act.** Of 96 *foresight* lives, 69 know at least half; 37 of those use less than half of it even right after being shown (*both*: 45 and 7). The same states, asked for the best believed act, give .90 instead of .72, .94 for .56, .83 for .30. That test is about the frozen weights; nobody lived by it, and it isn't a method.

**4. The finding asked for: foresight without exploring.** As I had defined it (knows at least .5, uses at least .5, explores under .1) it is in none of the lives. Knows at least .5 and explores under .1: 7 of 288 at half the life, 1 at the end (five cells up to `s` = .4). What separates is dearer trying. At `s` = .6 a first try costs .27 and Bayes still makes it (.875 an act against .6). There **no learner explores**: of 48 lives one ends at .11, the others at 0 or below, 44 of them never dare. Foresight doesn't help, and doesn't get good there either, since nothing risky is seen: knows .03 to .11.
And the belief isn't cautious there but wrong: in the episode of the mark it dares at .25 to .59 of the places, believing .7 to .9 of acts worth 1/3, and acting by it pays less than the safe act. At `s` = .4 it dares at .66 to .81 of the places, believing .5 to .6. So the exploring by belief at .4 comes from errors upward that nothing in the life has corrected, not from the worth of finding out. By hand: an exact belief would never try, so perfect foresight would take that exploring away.

**5. The foreseeable part of the writes.** In its own life, `E` = 8 and `s` = .2: the median is -.55 to -.05 at 8k acts and -.02 to .07 at the end, for pay alone as for foresight, though they know .02 to .9. In lives settled on the safe act it jumps between below 0 and .66, as next to nothing is written. For longer unknowns the fit fails (far below 0): writes are few and the weights drift. So one life can hardly read it this way (a linear fit on the belief; what else the state holds wasn't tried).
With the weights frozen and acts forced it can be read: at the end .08 to .30 for *pay*, .02 to .16 for *both*, -.01 to .13 for *foresight*, and .11 to .16 for *foresight* at `s` = .6. Across lives it falls as knowing rises (rank correlation -.7 to -.9) and as exploring rises (-.6 to -.9). But that needs forced acts, that is, seeing what the life avoids. A life that settled is seldom surprised and has nothing foreseeable to mend.

**Forecast against outcome.** Right: the split at `s` = .4, (b), 4 settings, nobody exploring at .6 by policy. Too low: how early the state knows and what acts by belief give at `s` = .2 (.35 forecast at 8k, .53 came). Wrong: acts follow the state at 256 unknowns (they didn't); foreseeable part over .2 early in life (never seen); it is small for *pay* too with weights frozen (it isn't); acts by belief don't try at .4 (they do, by error); that the errors are small (.4 to .5 forecast, .5 to .6 came).

**Not checked.** Other sizes of network, more layers, learning rates beyond two (3e-3 was worse for the foresight learners at `E` = 8, about the same for *foresight* at longer `E`), noise in pay, unknowns that change without a mark, a body with more to it than a corridor. How much of point 3 is slow credit from pay and how much is the act's small network not reading a state it doesn't shape: *both*, where pay shapes the state too, knows less and uses more of it, which speaks for the second. HalfCheetah is another matter: this says what such weights can do when like unknowns come back 128 to 2,048 times in a life, and that they do nothing from one, or from 4 kinds.

# The principle itself: one latent, one claim, no policy
Script: `one_life_claim.py`. **Written before any run of it**, after everything above.

**Learner.** The same memory, one state over the whole life. At every act the memory is asked at a learnt key for each of the four acts here, and once more by what is seen now. One small net turns each answer into foretellings for that act: *the pay over the life that is left* (the claim), the pay of this act, the next place, the next mark. It does the act with the highest claim. No policy, no noise, no discount, no bonus, no target net. The acts left are seen in every token, and also stand in the claim's last key as they are (claim = net + acts left x one weight, shared by all acts): without that a steady pay can't be held.
**Error.** Differences of successive claims against pay, `r + best next claim - claim`, added up along the stretch as long as the acts done are still the ones it would choose (else only the one). The other foretellings by their squared error. The two are clipped each by itself, as in *both*, and the weight on the acts left by itself too, as its gradient is thousands of times larger.
**Starts.** *Mean*: (1 + `s`)/4 an act, what acting blindly earns. *High*: 1.2 an act; no act pays over 1. Only that one weight differs.
**Lives.** `s` = .2, .4, .6, `E` = 8, 32, 8 lives a cell. The learner is told of 69,632 acts and watched for 65,536, so that at the last look there is still a life ahead (4,096 acts). Learning rate 1e-3, and once more 3e-3.

**By hand.** Without discount a first try is worth 1 - `s` more than the safe act as long as three episodes are left: .8, .6, .4, the same after one or two misses. So Bayes tries at `s` = .6. The claims' common level is 2,000 to 60,000, the difference to be learnt .4.

**Measured**, weights frozen, never-met settings, acts left as they really are:
- knows, uses, explores as before (knowing now read from the foretold pay of each act when the body is there).
- In 8 episodes of forced risky acts: the claim of an act less the claim of the safe act there, beside its true worth, for acts untried after 0, 1 and 2 misses there, tried and bad, tried and good.
- *Tells*: at one place in one episode, how often an untried act is claimed higher than one that was tried and failed. .5 = can't tell. The same for the foretold pay.
- *Own worth of a try*: 8 episodes of its own play after a first episode of tries, less the same after a first episode of safe acts, for each place.
- Sizes: the level of the claims, their spread between acts, the root mean square of the error learnt from.

**Mark (kept and sharpened).** At `s` = .6, explores at least .25 at the end in at least 8 of the 16 lives (`E` = 8 and 32) of one start at one learning rate, **and** where these lives make a first try they foretell less than `s` for it, else they dare by a wrong belief, as above. If it fails, in this order: *can't tell* if tells is under .6 in most lives; *worth is wrong* if it is .6 or more but the claim puts an untried act below the safe one; *too late* if lives over .25 are too few but at least 3 more than at half the life.

**Forecast.** The mark is hit with chance .1. Mean start at .6: nobody. High start at .6: 2 of 16. `s` = .4: high .3, mean .1; `s` = .2: .5 with both, about like *both*. Tells over .7 at .2 and .4. The reason at .6 will be a wrong worth, not that it can't tell. The error learnt from is about 5, over ten times the difference between acts.

## Result: the claims run away, so nothing is learnt about exploring (job 47708, 7.5 min on a shared card, seed 1, 96 lives, learning rate 1e-3)
**Undiscounted claims corrected by gradient steps on their own next claim diverge.** They do so at every `s`, both `E` and both starts. **The write along the doubt, which the principle asks for, was not in this test**: the state was written by learnt gates and the weights by Adam. So this is no verdict on the principle, and the mark (no life reached .25) and its three reasons for failing can't be read.

Differences between the four claims at one place, median over 48 lives; the true differences are .4 to .8:

| acts lived | weight updates | mean start | lives over 100 | high start | lives over 100 | common level (mean / high start) |
|---|---|---|---|---|---|---|
| 2,048 | 225 | 760,000 | 48 | 4,800 | 41 | 38,000 / 67,000 |
| 8,192 | 993 | 5.7e8 | 48 | 520,000 | 40 | 82,000 / 27,000 |
| 32,768 | 4,065 | 1.2e11 | 48 | 7.8e7 | 32 | 160,000 / 100,000 |
| 65,536 | 8,161 | 4.9e8 | 29 | 7e8 | 30 | 23,000 / 14,000 |

- **Where in life.** At the very start. By the first look, 2,048 acts or 3% of the life, all lives from the mean start had run away and 41 of 48 from the high start. Updates begin at act 256, so it happens within the first 225 of them. Closer than that I can't say: sizes weren't kept between looks. The high start is slower, not safer: 47 of its 48 lives were over 100 at some look.
- **At the end** 37 of 96 lives claim exactly the same for every act and always do the safe one: the net is dead, which is not calm.
- **The level didn't drown the differences; the differences outgrew the level.** At 2,048 acts they were 20 times the level (mean start) and .07 of it (high start), later thousands of times both. The error learnt from grew with them (median 320,000 and 3,700 at 2,048 acts).
- **All else went with it.** Pay of an act is foretold from the same state, and that knew nothing at any look (at most .05 in any life; *foresight* knew .38 by 8,192 acts). One runaway claim spoils the whole latent, though the two errors were clipped apart.

**Why, as I read it (not tested).** The goal is the best of four next claims, which lies above the claim mended by whatever noise is between them. The step that lifts the one lifts the other, as they share weights, and with no discount nothing pulls back. What I can't tell apart: the missing discount, taking the best of the next claims, mending only the earlier of the two claims, and the sizes this net allows (acts left as a key, a state that sums up). No run with a discount or a held next claim was made beside it.

**Not run.** The repeat at 3e-3 (47711), and a version whose error goes into both claims, as an observation of their difference (47729, 47730), were cancelled before they started; there is no result for them. For that version by hand only (one place, exact table, random acts, `E` = 8, squares minimised): it is bounded but punishes news, since a claim that jumps when something is found out is itself an error. A first try is then worth .73, .53, .33 at `s` = .2, .4, .6 where the truth is .8, .6, .4. That is from the truth on; from claims at 0 it stops at .37, .28, .19, and after one miss it settles below the safe act (-.9 at `s` = .6).

# Withdrawn: trying to break the one loss

About the hope loss in `PRINCIPLE.md`. Tests 1 to 4 were planned and **not run**; the script was removed.

## Written before any run (25 December)

### By hand
1. **The identity can't tell too little from too much.** The sum telescopes to `F_N(m_0) - pay`, whatever happens on the way. So the two terms are `V* - F_0` and `F_0 - pay`, fixed by the claim at birth and by the pay. Any `F` may be put in, also one the learner never uses. All that is optimistic at birth loses "by claiming too much". What can be told apart is *where* the claims are taken back; I split the second term by it (at tries, elsewhere).
2. **The two halves of the loss have different units.** `f(now)` is pay, the other half with `lambda = 1 / (2 var)` is nats. Pay counted in cents changes the behaviour. For a linear class the best `f` stands above the fit by the *variance* of the claim, not by its spread. An exchange rate, pay per nat, is missing, and in the proofs of Liu and others it is set from horizon and dimension.
   A form without it: **the highest claim that costs at most `log(acts left)` nats more than the best fit** (GOLF's set; the claim then has a chance of about one in the acts left). I test both: *sum* (as written, 1 pay per nat) and *set*.
3. **`lambda` can't be read from the misfit of the hopeful `f`.** With the variance put in at its own best value the evidence is `(n / 2) log(misfit)`. That grows like a logarithm of the claim, the claim itself linearly: there is no highest one. It has to be read from a second critic without hope. And in a world without noise that one's misfit is 0 if the class holds the truth: `lambda` is infinite and all hope left is what the class leaves open.
4. **Where nothing is recorded the loss says nothing**, so there is no highest claim unless the class is bounded. The number of tries is then a matter of the class. The loss needs a third part, how unlikely a claim is before any record.
5. **TD's half gradient can't carry hope.** Raising `f(now)` misfits the step at `now`. That is mended by lowering `f(now)` or by raising `f(next)`; TD with a frozen target only does the first. So hope can't travel to the end of the known, but by likeness. The gradient has to go through the target too.
6. **Practice.** A critic without the count of practice sees the same act pay badly `k` times. It gives up after about `2 log(N) var / gap^2` tries, whatever the way needs; with the variance read (0) after the first. A critic with the count in its memory is at a new state each time. Nothing speaks against it, but likeness to earlier counts, and it never gives up.

### Test 1: exact worlds
Worlds, scale, rivals and code as in `LOOP_LEARNER.md`. The class: untried and tried acts at one place are alike to a degree `rho`; the claim of each is a part shared by the place and a part of its own, Gaussian with spread `A` around the value of staying home, and never above a pay of 3 for ever. `rho` = 0 is a table with a prior. Known steps fit exactly and a tried act has to agree with the claim at home it leads back to, so claims rise together, as the loss asks. Noise allowed to a tried act: `sigma`, read (0) or given (3, 10, 30).
Grid: `rho` 0, .5, .9, .99, .999; `A` 10, 30, 100; *sum* and *set*; *sum* also with pay counted ten times and a tenth.
Seven worlds: 3 gaps with 100 acts that lead nowhere; 3 gaps with a false loop of 64; 2 gaps of 32 acts, `q` .3; one false loop of 256 acts and nothing else; 1,000 cheap acts beside home with 2 gaps; dark pay among 30 acts at the hub; dark pay among 100 cheap acts.

**Kill mark.** One setting for all worlds, no knob per world, with at least .5 in the five worlds where Bayes gains more than 5%, and at most .2 lost in the other two. If no setting on the grid does it, the loss doesn't solve what bonus, E3 and loops failed at. If one does, it must do so for more than a single point of the grid, else it is tuned.
**Forecast.** The mark is met by no setting of *sum*, .8; by some setting of *set*, .45, by several .2. Tries are all or few: with part of its own to each act the hope never ends, without it ends within 10 tries whatever the life. *Sum* changes its mind with the unit of pay in most worlds. With `rho` = 0, `A` = 100 it is E3.

### Test 2: practice
An act that pays 0 until done `n` times, then 2 for ever; staying home pays 1. Life 5,000. Half of the ways never open, else `n` is as likely in every doubling from 1 to 4,096. Bayes knows this. Learners: *set* without the count (`sigma` 0, 1, 3, 10, 30); *set* with the count, claims at counts `j`, `k` alike as `rho + (1 - rho) exp(-|j - k| / l)`, `l` 10, 100, 1000; E3.
**Forecast.** Bayes stops after 200 to 800. Without the count: `sigma` 0 stops after 1 or 2, no life-dependent answer, right only at one `sigma` (10 or so). With the count: never stops, score below 0, in at least two thirds of the settings.
**Mark.** The loss passes if some setting that is *read* or fixed in test 1 stops between half and twice Bayes' count.

### Test 3: `lambda` read
In test 1, score with `sigma` = 0 (what is read) against the best of 0, 3, 10, 30 per world, for the best setting of *set*. **Reading works** if it is within .1 in all worlds. *Forecast*: works in test 1 (.6), since the misfit is truly 0 there; fails in test 2.

### Test 4: networks
Ring, `now` a quarter ring from each of: a wall with all its steps recorded, and a stretch 8 steps wide that nothing is known of. Pay `.5 (1 - |act|)`, so resting is the best that is known, worth 10 at discount .95. 20k steps recorded, 20k updates, TD7's networks. Loss: TD7's critic loss - `eta f(now)`, `eta` 0, .01, .1, 1; with TD's half gradient, or with the gradient through the target too. `lambda = 1 / (eta n)`.
Read, as lift over `eta` = 0 from the same first weights: at `now`; on the way to the unknown and into it; on the way to the wall and into it; far side of the ring. And where the greedy act at `now` goes.
**Works** if at some `eta` the lift into the unknown is at least twice that into the wall and `now` goes to the unknown, for both first weights. **Fails** if the lift into the wall is more than half of it at every `eta`.
**Forecast.** Half gradient fails, .8. Full gradient works .4. At `eta` = 1 all claims rise together to the bound in both.
