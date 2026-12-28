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

**Part of the error can't be learnt.** The true slope over ±.05 differs from the one over ±.3 by .53 and .38 of its size on v3. Contacts put kinks in the body.

**What the belief over the last layer knows.** With its level set by earlier misses, it ranks places by their true slope error with correlation .75 to .83 when the judged rows were mostly upright, .46 and .10 when they were nearly all on the back, and .75 in the mixed case B at episode 10. It is overconfident about slopes by factors of 2.5 to 52. Writing 500 new rows exactly into the last layer made later slopes worse in all six cases.

Limits: one seed, few checkpoints, one-step slopes. None of this shows by itself that the agent earns more. Scripts: `bamdp/hc_belief_slopes.py`, `hc_rows_or_fit.py`, `hc_mean_slopes.py`.
