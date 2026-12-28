# Why the one-life agent stalls

Measurements on the 100,000-turn lives of v4 (body plus h) and v5 (one net q(s,a), act noise .1), seed 1, one life each. TD7 reaches about 10,000 a thousand turns in the same number of turns; these reach 4,000 to 5,100. The simulator is used for measuring only.

**1. It knows places, not acts.** On the path of the frozen v5 rule, q(s, m(s)) follows the true later pay with correlation .86 to .92, though 1.2 to 8 times too small. For acts it knows nothing near its habit. At 160 recent places one joint was moved by ±.1 for one turn, and the frozen rule then went on. The model's word on that change has correlation −.10 to +.08 with the true change of pay, at every horizon from 1 to 200 turns, and the sign agrees in 45 to 52 of 100 cases (`bamdp/hc_act_worth.py`). For v4 without noise at episode 49 the correlation lies between −.27 and +.10 and the sign agrees in 26 to 50 of 100. The actor has already climbed q, so what is left of q's slope is expected to be small. The true slope there is not small.

**2. For v5 its own direction of improvement brings nothing; for v4 it does bring something.** One write of .05 rms along q's slope changes a 250-turn return of v5 by −5 ± 7 at episode 29 and −0.3 ± 3.6 at episode 49. Random writes of the same size change it by 10 to 25 either way (`bamdp/hc_stall.py`). For v4 Neon measured the average pay over 1,000 turns: at episodes 39 and 49 its slope correlates .46 and .51 with the true effect of lasting changes, and a step along it gains about twice what a random one does. So a worthless contrast for single acts (point 1) can go with a useful slope for lasting changes, and what holds v4 back is not a blind slope.

**3. Slow learning of the worth is not the cause.** Solving the last layer exactly, on today's features and rule over all lived rows, gives the same worth of places and no better direction.

**4. More learning on the same rows ruins it.** The life was stopped at 30,000 rows and the agent went on learning from them with no new turn. The return of its rule fell from 3,685 to 665 (v5) and from 2,984 to 313 (v4) in 20,000 learning turns (`bamdp/hc_unused_rows.py`). The actor climbs errors of its model. In the life itself only fresh rows undo that, and the slow climb is what remains of the two.

**5. A changed act matters more the longer one looks.** The true effect of ±.1 on one joint has rms .02 after 1 turn, .4 after 10, 1.5 after 20, 6 after 50, 15 after 100 and 44 after 200 turns. The effect after 20 turns says nothing about the one after 200 (correlation about 0). The noise-free walk scrambles small changes. Point 5a averages over later act noise.

**5a. With later act noise averaged out, skill depends on the size of the change** (Neon, jobs 49191, 49193 to 49195; 16 draws; the correlation is corrected for the sampling error of the truth).

| agent, change of one joint | true effect after 20 / 50 turns (rms) | agreement with the model at 20 / 50 |
|---|---|---|
| v5, ±.1 | .43 / 1.23 | −.03 / +.09 |
| v5, ±.5 | 1.46 / 4.43 | +.47 / +.47 |
| v4, ±.1 | .66 / 1.87 | +.08 / −.00 |
| v4 without noise, ±.1 | .56 / 1.68 | +.45 / +.41 |

So v5 is not blind to acts, as point 1 reads. It misses small changes around its own act and sees part of large ones. Averaging cuts the effect of ±.1 after 200 turns from 76 to about 6 in v5, and that 6 is itself mostly unresolved (9% of the measured variance). A noise-free walk greatly overstates how much one small act matters.

**6. It always claims more than it earns.** rho is the agent's word on the average pay of its rule. Claim minus real pay, over blocks of 10,000 turns:

| agent | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| v4 | 1.32 | .81 | .67 | .39 | .25 | .29 | .26 | .29 | .33 | .33 |
| v4, no noise | 1.08 | .48 | .40 | .52 | .46 | .38 | .96 | .44 | .44 | .37 |
| v5 | .47 | 1.10 | .71 | .41 | .51 | .68 | .47 | .54 | .36 | .42 |
| v6 | .20 | 1.69 | .86 | .49 | .85 | 1.28 | 2.01 | .88 | 4.24 | 5.58 |
| v6, no noise | .35 | .46 | .32 | .37 | .32 | 1.34 | .68 | .60 | .86 | 1.60 |

For any h, claim minus real pay is, up to the ends of the walk, minus the mean row miss along the walk. An honest belief's innovations have mean zero, but only if the landing is judged by the updated belief about the same rule; the rule's own changes add terms of either sign. So the same sign in all 50 blocks is troubling and does not prove the cause. An actor that picks acts by an estimate and then believes the estimate would produce it. The rows are fitted evenly over the whole life, so the walk of today is outvoted.

**7. Two ways to fail.** v4 settles: its rule moves by .5 rms per 1,000 turns early in life and by .06 to .10 late, while the claim stays above the pay. v6 (`cleanrl/one_life_neural_v6.py`, with a learnt correction of the act contrast) keeps moving and went higher, to 6,700 in its best episode, then swung between good episodes and falls, with a claim near 7 and an income near 1.5. Totals: v6 367,547, without noise 332,964. v4 without noise earned 380,326.

**8. A discount is not the main thing missing.** v5 with a discount of .99, run as a measurement, reached 5,900 late in life and claimed about what it earned. That is better than v5 (4,000) and far below TD7 (10,000).

## What this says about the goal

An agent can fall short of the best one for a whole life in two ways: by not using what its rows say, and by not taking acts that would tell it what is worth knowing. These versions fail at least at the first. They follow a point estimate of a contrast as if it were known.

This doesn't say what an honest belief would hold. The rows may carry a real answer that the nets misread, or they may say almost nothing. A correlation of 0 between a net's contrast and the truth, on one body, fits both (Astra). Nor is the size 44 a measure of uncertainty. Telling the two cases apart is the next question: only in the second does the worth of a lesson have to carry the agent.

## Does the objective itself prefer a lasting change of the rule? (Astra; the best size checked by hand)

Let g be the lasting slope of mean pay along one given change of the rule, with variance v left after what ordinary rows will teach. Let W be the later uses of g over their bend, c the cost and i the information of a unit profile of changes over turns. Then the best squared size of that profile is

    (sqrt(W i / c) − 1/v)₊ / i,

zero when g is well known or has few later uses. Whether a lasting change informs more than fresh changes each turn depends on the body's response:

- If the effect fades as λ^j and the readings carry fresh noise, a lasting change of the same size gives (1+λ)/(1−λ) times the information per turn. For negative λ that is less, not more.
- If the noise runs through the same fading filter, both give exactly the same.

So the scrambling of single acts does not by itself favour lasting changes, and no trial length should be built in.

One life of each agent, few checkpoints. The horizons are for a rule without noise.
