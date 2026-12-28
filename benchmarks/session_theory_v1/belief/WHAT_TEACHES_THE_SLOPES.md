# What teaches the slopes the actor climbs?

The actor moves along the slope, in the act, of the learnt body's forecast. These are measurements on saved lives of the every-step neural agent (v3 at episodes 5 and 10, v1 arm B at episode 5). The true slopes come from the simulator, at places lived after the rows the body was trained on. The simulator is used for measuring only.

**A good forecast is not a good slope.** The body of v3 at episode 5 was trained further on the very rows lived at the judged places. Its landing miss fell from .45 to .10 of a standard deviation. The error of its slopes stayed at .66 of their size, from .67.

**More fitting and more varied acts did little.** 2,000 more steps on the old rows changed nothing. 1,000 new rows at real places gave the same slopes to within .02, whether the act departed by 0, .1, .3 or 1.0 from the one issued. The issued acts already carried noise of .1, so this says nothing about having none at all.

**The mean of many bodies has better slopes than one body.** Nets with separate starts were fitted to the same rows. The entries are the cosine with the true slope of pay plus h, over 300 places:

| rows | one net | mean of 4 | mean of 16 |
|---|---|---|---|
| v3, 6,000 | .58 | .65 | .69 |
| v3, 11,000 | .75 | .80 | .82 |
| B, 6,000 | .77 | .82 | .82 |

The gain is in the direction that matters to the actor. The slopes of the 18 outputs taken together hardly improve on v3 (.81 to .79 and .49 to .47). Averaging the weights along one net's path gives nothing, and a body affine in the act is no better.

**The yardstick matters.** The true slope over ±.05 differs from the one over ±.3 by .53 and .38 of its size on v3. That is what kinks at contacts would do, though the box also makes some of these steps one-sided. A net's slope at a point is compared here with a true slope over a finite step, so part of the error is this mismatch. Kinks are not beyond learning: one law of the weights can still tie a kink's place and direction to the rows (Astra).

**What the belief over the last layer knows.** With its level set by earlier misses, it ranks places by their true slope error with correlation .75 to .83 when the judged rows were mostly upright, .46 and .10 when they were nearly all on the back, and .75 in the mixed case B at episode 10. It is overconfident about slopes by factors of 2.5 to 52. Writing 500 new rows exactly into the last layer made later slopes worse in all six cases.

Limits: one seed, few checkpoints, one-step slopes. None of this shows by itself that the agent earns more. Scripts: `bamdp/hc_belief_slopes.py`, `hc_rows_or_fit.py`, `hc_mean_slopes.py`.

## Whole lives: one short life ranks nothing, and all of these creep

The rules of v3 were moved to a faster engine (`cleanrl/one_life_neural_v4.py`, K=1; its value and actor slopes match v3's formulas to about 1e-6). With other random draws the same agent earned 14,378 over 20,000 turns, where v3 had earned 29,217. The earlier rankings of A, B, v2 and v3 by single 20,000-turn lives therefore show nothing. Lives of 100,000 turns are used from here on, with seed 1. They too are one life each.

Mean return per 1,000 turns, over successive blocks of 10,000 turns:

| agent | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one body, act noise .1 | 126 | 1,312 | 2,385 | 3,237 | 3,772 | 4,066 | 4,480 | 4,645 | 4,815 | 4,901 | 337,378 |
| one body, no act noise | 247 | 1,912 | 3,041 | 3,774 | 4,548 | 4,937 | 4,420 | 4,983 | 5,022 | 5,147 | 380,326 |
| mean of 4 bodies, no noise (stopped) | 1,902 | 2,114 | 3,198 | 3,671 | 4,090 | | | | | | |
| TD7, evaluation without noise | −11 | −11 | −31 | 4,032 | 6,798 | 8,126 | 8,834 | 9,022 | 9,211 | 9,954 | |

- The act noise set by hand is not needed for learning in this life.
- The mean of 4 bodies was at best level with one body from turn 20,000 on, so its better slopes at episodes 5 and 10 did not turn into faster progress. It was stopped.
- TD7 spends its first 25,000 turns on random acts and passes all of these soon after. What limits ours is not the start.

## The term our row leaves out (Astra)

Let b(s,a) = r̂(s,a) + h(f̂(s,a)), and let a bar denote the mean over the acts the rule would issue now. Write the worth of an act as Q = h + (b − b̄) + (R − R̄), with R(s,a) free. Then Q̄ = h, and the exact mean-pay equation for a lived row is

    rho + h(s) + R(s,a) − R̄(s) = r + h(s') + b̄(s) − b(s,a).

The right side is the row used by v1 to v4. They set R = 0: every error of the body and of h at the landing goes into the level h, and none into the slope the actor climbs. With b = 0 the row is a value plus an advantage learnt from lived pay alone. With both, the lived rows can correct the slope, and no weight between the two has to be chosen. This is a change of variables, not a promise: a row says nothing about R in a direction no lived act took.

## Why no mean forecast is enough (Astra; checked by hand)

One place is met twice. An act u in [0, 1] pays y = −u + 3θu² + ξu(1−u), with θ = ±1 fair and ξ uniform on [−1, 1], both fixed at birth. The mean forecast is −u, so an agent climbing any mean, however exact, rests at u = 0. Nothing it sees there ever changes its belief, and when θ = 1 it forgoes 2 a turn for ever. The best agent's first act is worth

    −u + min(1, 3u/(1−u)),

whose slope at rest is +2 and whose peak is .75 at u = 1/4. The second term is later pay, earned because the later act uses what the first one showed. It is not a bonus. A value learnt for a rule that will go on resting cannot contain it.
