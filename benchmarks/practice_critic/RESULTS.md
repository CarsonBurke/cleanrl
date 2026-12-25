# Does a want's critic know what it could reach before the want is practised?

`practice_course` found that the change reached by a want's own practice tells forward pitch apart, and that before a want has moved nothing in the recorded pay and change does.
But all wants learn from all data, so each want's critic already predicts how much of its change it would get. Does that prediction point at forward pitch sooner?

## Written before any critic was opened

I knew the recorded pay, change and shares of these lives, not one number out of a critic.

**What is on disk.** Networks every 100k life steps (actor, encoder, critic, scale of the changes). The critic gives, for a state, an action and a want, the discounted future pay and the discounted future change of all 17
coordinates (discount 0.99). No replay of a practice life was saved, so nothing between 26k and 100k can be read from them. One plain life, without practice, is taped in full (`td7_encoder_tape_v1`).

**Lives.** At 100k: v1, v1_pitchenc, v3, v3_full, v3_pitchenc, v4, v5, v7, v8, v11, fixedshare (11; the three v3 differ only by encoding or GPU noise). At 200k and 300k the same without v3_pitchenc. In v1, v1_pitchenc and v4 forward pitch
moved and never paid. The two controls without practice never trained a want's critic and are left out.

**States.** 25 fresh episodes of noisy acting with the saved policy and the life's own mixture of wants at that time stand in for the replay that was not saved. 2,000 states of these.

**Quantities**, per want k (coordinate i, up or down), mean of the twin critics, in ranges of the coordinate under random acting:
- *claim*: predicted discounted change along k under k's own policy, mean over the states;
- *gap*: claim minus the predicted change along k under the pay self. **This is the main one.** Where the body now is in its range cancels out of it;
- *edge*: the claim at the 5% of states where coordinate i is already furthest along k. A coordinate with limits has nowhere left to go, a free one has.

Each also in the critic's own unit (step size of the change), as a check. That makes 6; the verdict rests on the gap in ranges.

**Rank** of forward pitch among the 34 at 100k, 200k and 300k, against three things the agent has without any critic: the change reached by own practice (last 1k own steps, as in `practice_course`), the share its plan
gives, and the measure of freedom from the random steps.

**It tells forward pitch apart sooner** if at 100k the gap ranks it first in all but one life, with at least 3 times the next want's gap, and more often than the change reached does. Short of that, it **helps** if its mean rank at
100k is better than that of the change reached and of the freedom from random steps, since wants would be tried in that order.

**Null: a high claim means little data.** Per life at 100k, over the 34 wants:
- rank correlation of gap with own steps (bare and mixed);
- *truth*: from 24 fresh episodes per want, the pay self for 50 to 500 steps and then the want without noise for 400, the discounted change really made, minus the same for the pay self. Overclaim is gap minus truth. Its rank correlation with own steps;
- rank of forward pitch by the disagreement of the twins alone, and by the gap left after a line in log own steps is taken out.
The truth is a yardstick for me. Neither it nor any reset of the simulator is part of a method.

**Before 100k.** The same agent (v7's code) is fitted offline to the first 26k, 50k, 100k and 200k steps of the taped plain life, 50k updates each, with updates spread evenly over the 34 wants. No want was ever lived there, so this is the
question in its pure form. Same quantities, same truth.

**Guess.** The gap does not rank forward pitch first at 100k in most lives, but puts it in the first ten in most. A discount of 0.99 sees 100 steps, in which a coordinate with limits can cross its whole range while a roll
only begins, so the unit "ranges" does not favour pitch. The edge should do better than the gap. Overclaim falls with own steps. In the plain life the claims are spread by noise and forward pitch is not first at any time.

**Added before any critic was opened, after a regression in `practice_price` found that wants improve while others are practised.** The truth is measured at 100k, 200k and 300k, so for every want I also give how far its true change moved between two of them, against its
own steps (bare and mixed) in between. If wants with almost no own steps move as much as practised ones, a rising claim can be right without own practice, and "moved" must not be read as "practised".

Also added then: `benchmarks/practice_price/own_fork.py` relives v8's recorded life with learning and keeps what it lived and its networks at 50k, 75k and 100k. The same quantities and the same truth are taken from those, with states from that replay. This is a
practising life before 100k, which I had thought was lost.

## Results

Jobs: critics of the lives 46801 to 46811, offline fits 46812 and 46839, relived life 46840 and 46841, random acting 46817. Then `score.py` and `units.py`. The range of pitch found here equals the one implied by the runs' own logs, and what the wants reach
in my episodes agrees with the runs' own trials wherever both roll (v4 at 100k: 92 ranges in 1000 steps there, 36.5 in 400 here).

### 1. By the rule written beforehand: no

Rank of forward pitch among the 34 at 100k life steps (own practice of it by then 1.0k to 10.1k steps, bare and mixed):

| | v3_pitchenc | v3 | v3_full | v5 | v7 | v8 | v11 | fixedshare | v1 | v1_pitchenc | v4 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gap, in ranges (the test) | 11 | 18 | 9 | 14 | 14 | 27 | 7 | 7 | 6 | 6 | 2 | 11.0 |
| edge, in ranges | 7 | 17 | 6 | 22 | 12 | 23 | 9 | 18 | 2 | 4 | 1 | 11.0 |
| change reached by own practice | 6 | 12 | 2 | 13 | 2 | 21 | 1 | 4 | 7 | 23 | 1 | 8.4 |
| free in the random steps | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 |
| what it really reaches (yardstick) | 1 | 16 | 1 | 2 | 1 | 1 | 1 | 1 | 14 | 2 | 1 | 3.7 |

The gap is first in 0 of 11 and on average worse than both rivals, so it neither tells apart nor helps. At 200k its mean rank is 5.0 against 1.1 for the change reached. It is no better in the lives that never paid, nor in the relived life at 50k, 75k and 100k (13, 23, 25).

**Why: critics overclaim on joints.** The first places go to wants like +4, +2 and -2 with claims of 1.2 to 23 ranges of a coordinate that in truth moves about half a range.

### 2. Is a high claim little data?

Partly. At 100k overclaim falls with own steps in 8 of 11 lives (rank correlation -0.53 to -0.20; +0.04 to +0.43 in the other three), and the twins disagree more on little practised wants in 10 of 11. The claim itself has no steady relation to own steps (-0.53 to +0.40). Taking own steps out
leaves forward pitch at a mean rank of 7.8. Over the 32 wants that are not pitch, the claims order the truth weakly (mean rank correlation 0.34 at 100k, 0.20 at 200k, 0.14 at 300k), the change lived better (0.48, 0.57, 0.53).

### 3. What does point at pitch, and from where

- **In the critic's own unit forward pitch is first in 11 of 11 at 100k** by gap and by claim. This was one of the checks. Most of it is the unit, not the critic: that unit divides by the usual step of a coordinate, and pitch has the longest range per step, 1.3 to 2.0 times the next coordinate's. The unit alone, without any critic,
  puts forward and backward pitch level at the top. In the relived life it is first at 50k and second at 75k and 100k.
- **The random steps say it already.** The trainers' own measure of freedom (does displacement keep growing with lag?) puts pitch first of 17 in 20 of 20 seeds of random acting, 0.72 to 0.87 against 0.33 to 0.74 for height and under 0.07 for all others. `practice_course` left this out, so its "before a want has moved nothing tells it
  apart" holds for recorded pay and change only. All lives but v1 and v1_pitchenc began with half their practice on pitch, up and down, for this reason, and v4 to v11 and fixedshare left some wants under 0.1k steps up to 100k. They did not pay for moving all 34.
- **What the critic adds is the direction.** Freedom and the unit cannot tell forward from backward. At 100k the gap is larger forward in 11 of 11 lives, the change lived in 9 of 11. It is larger forward at 50k, 75k and 100k in the relived life, and in the offline fits to 26k, 50k and 100k steps in which no want was ever lived
  (1.8 against 0.8, 1.3 against 0.1, 3.1 against 0.8 ranges), not in the fit to 200k (0.63 against 0.65). Those fits hardly move it: 0.2 to 0.7 ranges in truth. All this is one fact about one body, seen many times, not eleven facts.
- After the fact: claim divided by the disagreement of the twins, which has no unit, is first in 11 of 11 at 100k, 8 of 10 at 200k and 7 of 10 at 300k; gap divided by it in 9, 6 and 4. It never leads clearly at 100k (at most 1.7 times the next by gap). I chose it after seeing the tables. It needs lives it was not chosen on.
- After the fact: **one long noiseless trial finds it sooner than the lived stretches.** At 100k a single 400-step run of each want, begun from the running body, puts forward pitch first in most tries in 7 of 11 lives. Lived stretches are noisy and last 100 steps on average, and put it first in 2 of 11.

### 4. Do wants move on others' data?

Forward pitch does, in both directions. What it moves in 400 steps went from 36 to 23 ranges (v4, 100k to 200k, 0.1k own steps), then to 31 (0.8k), and from 1.2 to 25 to 4.6 in v1_pitchenc (1.8k and 2.2k). The other wants do not: those with under 1k own steps between two checkpoints changed by -0.05 to +0.08 ranges on average,
those with more by -0.2 to +0.3, apart from lives whose pay self had come to roll. So the gains in pay reported in `practice_price` are not gains in the wanted change.

## What it means for the agent

Start from the freedom seen in random steps, which leaves pitch and height, up and down: 4 wants, not 34. The critic may be asked which of the two directions to try first. The change reached decides after that. Raw claims should not steer practice.
What is left of the wait is not search. In the lives that start this way forward pitch already had about 6k own steps at 100k, and it paid at 200k to 390k, in fixedshare at 895k.

**Limits.** One body, one seed for the lives, all sharing their first 26k steps. Critics exist only every 100k steps, except in the relived life. States for the lives come from fresh episodes of the saved policy, not from the replay. A coordinate without limits is easy to spot here because only pitch has none;
where nothing can turn freely, freedom says nothing. That a want is free does not say that it pays: height scores second.

**To settle the direction and the claim over disagreement**, the next practice run should write, once per episode for all 34 wants on the same 512 replay states: claim, claim under the pay self, disagreement of the twins, all raw, with the scale of the changes. That is one forward pass and about 1 kB. It should also keep its replay (75 numbers a step, 0.3 GB
per million) and full networks every 10k steps up to 200k (6 MB each).
