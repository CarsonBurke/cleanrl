# Does the record of an early life already determine what a later movement pays?

The question of the last section of `VISION.md`. Policy evaluation only: no planning, no search for policies, nobody learns to act from a fitted law. Scripts: `record_law.py` (records, forms, fitting), `record_select.py` (choice of the form), `record_truth.py` (what the movements really pay), `record_foretell.py` (forecasts), `record_add.py` (which steps are missing). Scratch: `/var/tmp/record_knows`.

## Written before any law was fitted (25 December)

**Seen before.** `VISION.md`, `LOOP_LEARNER.md`, `LOOPS.md`, `practice_updates` and `practice_price`, so the lived and noiseless pay of most movements used here. Lived pay by episode of the plain life, the relived ones and the ten lives of `whole_life_rec_v1` up to 266k, and in which of them the body turns. That the plain life and `whole_life_rec_v1` share the 26k random steps and the relived life doesn't. No law of the body, no forecast.

### Definitions
- **Record**: the first `t` steps of one life. *Plain*: `td7_encoder_tape_v1`, `t` = 26k, 50k, 100k, 200k. *Relived*: `/var/tmp/infogain/own`, 26k, 50k, 100k, and 140k (`pay/start_b1.full`, the same 100k and 40k more, half of them practised forward pitch, which then rolls for little pay). A second plain life for the spread between lives: `whole_life_rec_v1_control_301`, same `t`.
- **Law**: state (17 raw numbers, pitch entering as sine and cosine) and act give the change of state and the pay. Two forms: *flat*, a network that gives the 17 changes and the pay; *stepped*, a network that gives the change of the nine velocities over a fifth of a step and is applied five times, positions following from velocities, pay = mean forward velocity over the five less .1 x act². The second uses what is known of any body (positions integrate velocities, pay is ground gained), nothing of this one. Each trained on *single* steps or on *several* steps in a row.
- **Choice of the form**: fitted on the first three quarters of the episodes of a prefix, judged on the last quarter: rms error of the mean pay over 100 steps, driven by the recorded acts, over the error of the persistence guess below; geometric mean over the prefixes. Within 5% the simpler one wins. Sizes, rates and decay in the same way. Nothing after `t` is looked at.
- **Final law**: the chosen form fitted on nine of ten episodes of the prefix (every tenth is kept out), five first weights. The forecast is the mean over the five, their sd is its error bar.
- **Bounds**: in a foretold run each number except pitch is held within twice the widest value of the record, so that a law that runs away gives a number and not infinity. The share of runs that touch the bound is reported.
- **Movement**: a saved policy with one want, without noise. **Truth**: 10 episodes of 1000 steps from normal resets in the simulator at the standard step. *This is a labelled measurement; no law sees it.*
- It is a **roll** if it turns 10 times or more per episode, either way.

### Forecasts are set beside
- **the present**: mean lived pay of the last five episodes of the prefix;
- **persistence**: forward velocity at the start goes on, less .1 x act². Without it, a start in full run makes any law look wise: at 17 per step the body still runs 10 steps later;
- **the same law inside its own prefix**: the episodes kept out, and the learner's own saved policy at `t`.

### Readings
1. **Driven by recorded acts**, 10, 30, 100, 300 steps, 512 starts each: plain life at 290k to 310k and 980k to 1M; rolling of the relived life's successors. Bias, sd of the error, rank correlation over starts. The law has to beat persistence to count.
2. **Closed loop.** (a) From normal resets, 300 steps (main) and 1000: these starts are in every record, so this is what somebody at `t` could have asked. (b) From states along the true run, 10 to 300 steps.
3. **Does the record know movement `m` at `t`?** From resets, 300 steps:
   - **size**: foretold pay within 20% of the true pay (for true pay above 3 per step);
   - **sign**: foretold pay on the right side of the present. Movements within 1 per step of the present are left out.
   - *The record knows a kind of movement* if size holds in at least two thirds of its movements and sign in 90%, **and** the law tells better from worse: over all movements lived later, share right among the truly better and share right among the truly worse, each at least .8. A law that is hopeful or fearful about everything gets 1 and 0.
   - *It knows only the direction* if sign and both shares hold and size doesn't. Otherwise *it doesn't know*.
   - Movements that come from one learner are not independent. Errors by bootstrap over learners (a saved life or arm), beside the sd over first weights.
4. **Movements** (all wants without noise): the plain life's policies at 100k to 1M; the second plain life's; the relived life's at 50k, 75k, 100k and its 34 wants at 100k and 140k; its successors 10k to 60k later (`on`, `bare`, `rays`, `back`, `control`: pay and forward pitch), some of which come to pay by rolling; v11's at 100k to 500k, pay and forward pitch, which rolls. *Lived later* in the strict sense are only those of the record's own life; those of other lives are movements this life never lived, and are listed apart.
5. **Worse ones**: the wants (height, joints, backwards, ...) of the relived life pay mostly near 0 or below. From 50k on the learner is well above them.
6. **Why it fails**, where it fails: error over 1 and 10 steps along the true run against (i) distance of (state, act) to the nearest step of the record, each number in units of its spread in the random phase; (ii) contacts, counted by the simulator, feet and other parts; (iii) step of the way: does error begin where the distance does?
7. **What is missing**: add `n` = 300, 1k, 3k, 10k, 30k later steps to the record and fit again: drawn evenly from the life after `t`, those farthest from the record, or those nearest to the movement's true run (which nobody at `t` could pick; it says how few would do). Added in pieces of ten steps. The least `n` that brings the size within 20% in at least four of five fits. How rare: share of the life after `t` that lies as far out as the added ones, and when the first was lived.

### What a "no" would mean
A no holds for laws of these forms. The body *is* a rigid one with some fifty unknown numbers, and somebody who knew that form could read them off a few thousand steps. So a yes is strong (even a form that knows next to nothing gets it out), a no is weaker: "not without more knowledge of the body than that positions integrate velocities".

### My forecasts
| | chance |
|---|---|
| several steps beat single ones by more than 5% in the choice | .75 |
| stepped beats flat by more than 5% | .7 |
| plain, running at 300k, size within 20%: from 26k / 50k / 100k / 200k | .02 / .2 / .5 / .85 |
| plain, running at 1M, the same | .02 / .1 / .35 / .7 |
| sign of running at 1M right: from 50k / 100k / 200k | .7 / .7 / .7 |
| paid rolling (above 12 per step), size: from relived 100k / 140k; from plain 100k / 200k | .07 / .3; .03 / .05 |
| paid rolling foretold as better than the present (relived 100k / 140k) | .35 / .6 |
| 80% of the truly worse foretold as worse, from 50k / 100k / 200k | .8 / .9 / .95 |
| driven by acts, 100 steps, running at 1M: law from 100k beats persistence in sd of the error | .4 |
| where it fails, distance to the record explains more than contacts | .7 |
| 3k of the farthest later steps mend running at 1M from 50k | .5 |

By hand: the life triples its speed between 50k and 200k, and what a foot does at 17 is not what it does at 5. But flight, joints and most of a stride are the same, and errors of a closed loop are partly put right by the policy. For rolling at 5 turns a second nothing like it is in the record: the spin itself is outside. I expect laws to break by running away or by falling over, hence too low more often than too high.

---
