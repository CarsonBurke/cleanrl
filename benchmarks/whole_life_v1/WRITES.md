# Does a life teach its own state how to learn?

Written before any learner here was run or scored. Known from others at that time: `principle_writes.py` (job 47661) had written a memory over *fixed random* keys on `control_301`, and I had read its table. So that life is not used for the verdict.

## The claim
A write is the error of what was believed. If the weights are trained so that later corrections of the state can't be foreseen from the state now, every later step of one life teaches every earlier state how it should have learnt, and the model learns far more per lived step than gradient learning on replayed steps.

## Lives
- *Tuning*: `control_301`, `practice_307`. Every choice of size, rate or form is made on these, and may be made after seeing their scores.
- *Verdict*: `tape`, `control_302`, `control_303`, `acts_304`, `acts_305`, `acts_306`, `practice_308`, `practice_309`, `practice_310`. Run once, after the choices are frozen below.
- All eleven share their first 26,000 steps (random acts), so before 26k there is one life, seen in tuning. One body, one seed. Nine lives aren't nine bodies.

## The measure
A life is cut in blocks of 500 steps. Before block `n` a learner has seen the steps before `t = 500 n` and nothing else: weights, scales and memory. It foretells the block. Learners with a state go on writing within the block, each forecast from the steps before it. Then it gets its gradient updates, the same number and the same rows for all.
- **Next.** From step `t`, given the state of the body and the acts that were then taken: the change of the body after `h` steps (17 numbers) and the mean pay of these `h` steps, `h` = 1, 10, 100. `h` = 1 at every step, else at every 10th, never across the end of an episode.
- **Rest.** Pay of the rest of the episode, at every 10th step, acts not given.
- **Error**: squared error over the variance of that number over the first 200k steps of that life, mean over the 17. 1 is as good as knowing the life's mean. The divisor is the same for all learners. Curves over windows of 10k steps.
- **Far.** Errors on *next* move with the behaviour, so they can't say how many steps a learner needs. For that: a fixed set the learner hasn't come to, steps 200k to 220k, foretold at every point of the life from what was known then, state held. A second set is 60k to 70k, asked up to 60k.
- **Steps needed.** For the error that the plain network has on the far set at 100k (and at 50k, 200k): the first step at which a learner is at or below it for good, interpolated in log error. Ratio to the plain network's own step. If not reached by 200k, "over 200k".
- **Compute**: floating point operations of all gradient work and of all reading of the life, and seconds.

Long looks are made by one-step foresight applied again and again to the acts that were taken, trained on looks of 100 steps, the gradient running through 10 at a time (through all 100 it blew up in the first timing run). No acts are chosen in it, so it isn't planning.

## Learners
All share the network from (body, act) to features, the rows per update, the optimiser and the averaging of weights.
- **(a) plain.** Batches of steps drawn from the whole record, rolled 100 steps. Its width, rate, decay, averaging, recency and depth are tuned first. Also at three times the updates, to see whether compute holds it back.
- **(b) whole.** Forecast = (slow map + `D`) · features. `D` is the memory of the whole life: one write per step, erase the error along the key, write it along the doubt, `P φ / (v + φ·P φ)` (`BamdpWriteRule.only_rule`), old steps fading with half-life `H`, since what doesn't fit moves with the behaviour. After each round of updates the life is read again under the new weights.
  *Training.* A stretch of 250 steps is drawn anywhere in the life, with the state that knew only steps **before** it. One Cholesky factor of the stretch gives the error at every step `j` as foretold from the state after every earlier step `i`: `e(j|i) = sum over m in (i, j] of L_jm w_m`, `w` the unforeseen parts. The loss is the mean over all these pairs, and 100-step looks from states within the stretch. The gradient runs through the writes. A state is thus corrected by up to 250 steps directly, and by anything later in the life where an older state is handed to the stretch.
- **(c) cut.** The same, but `D` and `P` go back to the start at every episode.
- **(d) usual KDA.** `KimiDeltaLayer` of `ppo_continuous_action_lifetime_q_v1` (2 layers, 8 heads of 32, its own first rates), reading state, last act and pay. Its hidden numbers go into the features' network. Trained on the same stretches, through the state, read again like (b), once a block, under the averaged weights.
- **(e) control: plain training, memory added after.** (a)'s weights, with the memory of (b) over its features at reading time. If (e) does what (b) does, the gain is least squares on the last layer, not the training by later errors that the claim speaks of.
- **Worth** has its own small network, trained beside. (a), (d), (e)'s weights: squared error to the pay that came. (b), (c): memory written with the error in the *change* of worth over `n` steps (claim now, less pay, less claim then), known after `n` steps; which `n`, or the whole sum to the end of the episode (`n` = 1000), is chosen on the tuning lives on its merits. Shown for comparison: remaining steps times the mean pay of the last 5 episodes. Also shown: the error in the change of worth over 10 acts, read at the states really met, against its own spread.
- **Cheaper doubt** (asked by the coordinator): with (b)'s weights frozen and the state going on: `P` in full, `P` in 8 heads of 32 keys, `P` as one number per key, and no `P` (along the key, size .3 and 1).

- **Size of the write from the error** (allowed by the coordinator's correction: `P φ / (v + φ·P φ)` is the only right rule among those whose step is fixed before the error is seen). Tried on the tuning lives: the noise `v` of a row is learnt from its key and from how wrong the slow map was there, both known when it is written.

- **Size from the errors still made** (asked by the coordinator): on frozen weights again, half-lives from 300 steps to for ever, and at each block the half-life whose errors over the last 5k steps are least. Against the plain rule (all steps count) and one fixed fading.

## What a write could mend
Known (47661, fixed random keys): at 100k to 200k steps a write mends 3e-4 of its own error, as all past steps count. The coordinator's reading: the memory thinks it is sure while it still errs, and what is left is misfit of the keys. To test it, at every 10k steps, for `h` = 1, under the weights of that moment, on the next 10k steps:
*held*, error of the state as it is; *writing*, of the state that writes on; *best map*, of the best linear map on the present keys, fitted on every other block of 500 of these very steps and read on the rest, so it uses the future. Held less writing is what writes did mend, writing less best map what they still could, best map what no write along these keys can. A best map lower in (b) than in (a) means that training by later errors made better keys; that is the only part that is not the memory's.
Forecast: the best map is over .7 of (b)'s error writing (.6), under .5 of (a)'s error (.6). (b)'s best map is below (a)'s by 10% (.4).

## Freezing
Weights frozen at 25k, 50k, 100k. Four curves on the later steps: (b) going on whole; (b) weights frozen, state writing; (b) both frozen; (a) frozen. Also (c), (d), (e) with the state writing.
**Share learnt in the state** at `t` after a freeze: (both frozen - writing) / (both frozen - going on), from errors of the same steps.

## The foreseeable part
The write at step `t` is its error along a known direction, so what can be foreseen of it is what can be foretold of the one-step error. Probes know what the learner knew: body, act, its forecast, its errors at the last 8 steps, the size of the doubt.
- **Near**: ridge, and a small network, fitted on the errors of the 10k steps before a window, read on the next 2k. *Foreseeable share* = 1 - (error left) / (error), at least 0 not enforced.
- **Lasting**: the mean error over the next 500 steps at like keys: the correction summed over a block, foretold from that of the block before by one factor fitted on the past; share as above.
For (a) the errors are treated as if they were writes.
**Mechanism shown** if (1) the share is smaller in (b) than in (a), (d) and (e) in at least 7 of 9 lives, and (2) over windows and lives, within the same learner pair, a larger drop in share goes with a larger drop in error (rank correlation above .3).

## Readings, fixed
1. **Learns faster**: median over the 9 lives of steps(b) / steps(a) on the far set, at (a)'s 100k error, at most .5 at both `h` = 1 and `h` = 10.
2. **By the claim's own road**: (b) needs at most .8 of the steps of (e), and the mechanism is shown.
3. **The whole life matters**: (b) below (c) by 10% or more at `h` = 1 in 7 of 9 lives.
4. **The state learns**: share learnt in the state at least .5 over the 50k steps after the freeze at 50k, median of lives, and its error falls against (a) frozen.

**Kill mark.** The claim is refuted for one life of this body, in the best form I could give it, if (b) needs more than .8 of the steps of (a) at both `h` = 1 and `h` = 10. It is also refuted *as a claim about training by later errors* if (e) needs no more than 1.1 times the steps of (b).
Between .5 and .8: helps, isn't "far more".

**The empty answer.** A state that never changes foresees nothing and is never corrected. So nothing is scored on the state's own numbers: all errors are of body and pay. A small foreseeable share with a larger error counts against.

## Forecasts (mine, before any run)
| | |
|---|---|
| steps(b) / steps(a), `h` = 1 | .6; at most .5 with chance .3 |
| same, `h` = 10 / 100 | .75 / .95 |
| reading 1 holds | .2 |
| kill mark, first part | .35 |
| (e) within 1.1 of (b), second part of the kill mark | .5 |
| (b) below (c) at `h` = 1 by 10% | .75 |
| (d) better than (a) at `h` = 1 | .2 |
| (b) best at *rest*; (b) below remaining steps times recent pay | .5; .6 |
| state writing below both frozen, freeze at 25k, by 40% | .7 |
| share learnt in the state after 50k at least .5 | .55 |
| (a) frozen below (b) both frozen | .4 |
| foreseeable share smaller in (b) than in (a) | .7; than in (e): .35 |
| mechanism shown, both parts | .2 |
| cheaper doubt: heads of 32 cost under 10% error; one number per key over 30%; along the key over 50% | .5; .6; .6 |

My reason: the memory settles the last layer at once, which gradient steps do slowly, and gives it the present behaviour. But what is hard in this body is contacts, which sit in the features, and these are learnt by the same gradient in all learners.

*Changed before any score was seen, on word from the coordinator:* everything is scored against its own spread (the change of worth had been planned in units of the highest pay); the target of worth is chosen on its merits; a learnt size of write is among the forms tried.

## State of the work: stopped in tuning
Stopped on the coordinator's word after the first tuning rounds. **Everything below is from the two tuning lives (`control_301`, `practice_307`), with settings picked on the same scores. The nine verdict lives are unrun, no choices were frozen, and none of the readings or the kill mark has been decided.** Also never run: (c), the freezing test, the foreseeable-part probes, the cheaper doubts, compute in operations.

Jobs: plain 47753, 47773, 47774; whole 47754; usual KDA 47717. Plain had 12 settings in two rounds, whole 6 in one, KDA 3. So plain is favoured by the tuning.

Unexplained share of the next steps, geometric mean of both lives and of windows from 10k to 200k:

| | body 1 | body 10 | body 100 | pay 1 | pay 10 | pay 100 | rest |
|---|---|---|---|---|---|---|---|
| (a) plain, first setting | .0151 | .0479 | .0772 | .0015 | .0015 | .0055 | .036 |
| (a) plain, best (last 20k steps favoured) | .0139 | .0453 | .0713 | .0012 | .0013 | .0043 | .025 |
| (e) the same weights, memory added after | .0124 | .0459 | .0830 | .0010 | .0010 | .0043 | .055 |
| (b) whole, first setting | .0168 | .0565 | .0861 | .0016 | .0025 | .0083 | .030 |
| (b) whole, older states in 3 of 10 stretches | .0155 | .0502 | .0802 | .0010 | .0018 | .0062 | .029 |
| (b) whole, long looks weighed .3 | .0130 | .0551 | .0919 | .0009 | .0016 | .0071 | .158 |
| (d) usual KDA, best | .0197 | .0611 | .0957 | .0028 | .0029 | .0103 | .038 |

- **At the same first settings (b) is worse than (a)**: by 11% at 1 step, 18% at 10, 12% at 100.
- **(b) with long looks weighed .3 is 6% better than the best (a) at 1 step** (both lives; 28 of 38 windows), and 22% worse at 10, 29% at 100. The gain is early: 17% at 10k to 50k, 9% at 50k to 100k, none after 100k. Plain was not run with that weight (47783 cancelled), so the gain can be the weight's and not the state's.
- **Pay of the next step** is the other early win: half of plain's error at 10k to 50k, none after 100k. (e) has a third less there. Pay over 10 steps: 36% less early, 61% more after 100k.
- **(e) is better than every (b) at 1 step** (.0124 against .0130), 38 of 38 windows below (a). So a memory put on afterwards gives what the state gives, without training by later errors.
- **Far set** (200k to 220k, state held), steps needed over those of the best (a), at its error at 100k: (b) with long looks weighed .3: 1.02 and .98 at 1 step, 1.23 and .95 at 10. At its error at 50k: .85 and .79 at 1 step, .87 and .71 at 10, .94 and 2.11 at 100. (e) at 100k: .95 and .99 at 1 step.
- **Keys**: the best map fitted afterwards on the steps to come leaves .0135 on (a)'s features, .0137 on those of the best (b), .016 to .022 on the other (b). Training through the writes did not make better keys. (The *writing* column of that split is left out for (b): it came out above *held* in five of six settings, which wasn't explained; the split writes 10k steps on without fading.)
- **Writing within the block of 500 steps** lowers (b)'s own error by 2% to 5% at 1 step against holding.
- **(d)** is 41% worse than (a) at 1 step, and behind at every length.
- **Worth**: on the rest of the episode (b) is below (a) at the first settings (.030 against .036) and above the best (a) (.028 at best against .022). The change of worth over 10 acts is read worse than its own spread by every (a) and every (b).

**What this doesn't reach.** In these runs a later error corrects only the writes of the 250 steps before it, not all of the life. Three forms that go further were written. One, with the sums over the life held for 50 updates and their gradient in closed form, blew up (47772: gradient above 1e6 by 5k steps, then not a number). The other two make the state from 2,000 drawn past steps under the very weights being trained (`past`, `later` in `writes.py`), were cancelled in the queue (47777, 47781) and have never been executed. So the claim in its strong form is untested, not refuted.
