# Does the drag of a movement shrink before the movement pays?

Recorded steps only, no planner, seed 1, one body. Script: `drag.py`.

## Written before any number of this file

**Seen already:** speed gained per pitch is about -1.0 in runners (30 to 100k) and -.02 to +.17 in rolling windows of saved policies; all pay curves; when pitch moves and pays in each life.

**Drag** `D`: change of speed for one range of change of the wanted coordinate, both in ranges under random acting, less than 0 if speed is lost. Speed at the start held fixed.
- *Stretches* (12 lives): over a self's stretches of 30 steps or more in its last 3k own steps, at every 1k own steps. +pitch self: bare and on rays to pay. Pay self: last 3k steps too. Width: the larger of the memory's and the one by episode.
- *Steps*: windows of 30 steps in blocks of 5k life steps, all other changes held fixed. Relived v8 to 100k (two pasts), then b1 (half its life +pitch, takes off) and e (pay only) to 140k.

**Times in a life.** *Gone*: `D` above -.5 at two looks in a row, after having been below. *Moves*: 20 ranges per 1k steps in the last 1k own steps, two looks in a row. *Pays*: 0.9 of the pay self's best level over 20k steps. *Takers*: v3, v3_full, v5, v7, v8, v11, fixedshare. *Others*: v1, v1_pitchenc, v3_pitchenc, v4, and v11_fine (moves, doesn't outpay).

**Readings**
1. *It leads* if gone comes before moves in at least 6 of 7 takers, by a median of 2k own steps or more, and in at most 1 of the 5 others. A coin gives 6 of 7 with chance .06, so this alone is weak; the lives also share body, code and random phase. In steps: `D` in b1 is above -.5 at least one block before pitch moves, and in e it stays under it.
2. *It forecasts* if `F = b c* + 8 D c*` (`b` 3.7 and 8 pay from random acting and the runners, `c*` 2.46, all from WANT.md and V12.md) has a lower error for the +pitch self's pay 25k and 50k later (mean over 10k) than both the last value and the claim without drag, in 9 of 12 lives, looking every 10k from 50k on. Beside it, with weights fitted on the other lives: does `D` lower the error once the last pay and change are in?
3. *Reach*: at 50k, 75k, 100k, per want with 0.5k own steps or more: mean change in its last 3k own steps plus 2 standard errors, against the same for pay, the mean change alone, freedom, and `b0 f`. Movers: wants that don't move yet and do later. It helps if movers rank higher than by each of the others. **Chance:** a want ranks first of 34 with chance .03. If all movers are +pitch, that is one want seen in many lives, so .03 is the least any number of lives can show.
4. *Event*: `D` in the block with episodes 95 to 99 differs by 2 widths from 50 to 75k, and no longer does without episodes 95 and 99.

**For BamdpSigns:** progress = `-D` shrinking, slope = pay per unit of `D`. Numbers sent whichever way it goes: steps per look, noise of a look, slope, lead.

**Guess.** 1: doesn't lead (.75), since the drag vanishes *by* rolling. 2: no (.85). 3: not better than `b0 f` (.8). 4: no change that can be told (.7).

## Results (jobs 47104, 47109)

**No on all four as written.** Drag is not a progress sign that shows before the pay does. In the lives that take off it is gone before pitch moves, but it is gone just as often for wants that never move, and it says nothing about later pay.

**1. Earlier than movement, but not a sign.** Life time in thousands of steps:

| | v3 | v3_full | v5 | v7 | v8 | v11 | fixedshare | v1 | v11_fine | v1_pitchenc | v4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| drag gone | 123 | 103 | 133 | 111 | 131 | 104 | 106 | 753 | 170 | - | - |
| moves | 168 | 116 | 216 | 156 | 170 | 114 | 124 | 852 | 214 | 224 | 83 |
| pays | 290 | 290 | 390 | 200 | 240 | 165 | 895 | - | - | - | - |

- Gone comes first in 7 of 7 takers, by 2.1k to 5.6k own steps (median 3.3k). It fails on the others: v1 and v11_fine lose the drag as well, start to move, and don't pay. v3_pitchenc never moves and never loses it.
- **58 of 103 other wants "lose" their drag too, and none of them ever moves.** At that rate 7 of 7 has chance .02 for a sign that carries nothing.
- *Against a small change reached (after the fact, 11 lives where pitch moves).* It is not earlier at equal false alarms:

| sign, two looks in a row | before pitch moves | median lead, life steps | false, of 103 still wants |
|---|---|---|---|
| drag gone / by 1 width / by 2 widths | 9 / 8 / 4 | 44k / 16k / 18k | .56 / .17 / .04 |
| change of 1 / 3 / 5 / 10 ranges per 1k steps | 10 / 8 / 6 / 2 | 52k / 14k / 2k / 0 | .56 / .25 / .06 / .00 |

- *Freedom* is known at 26k and needs no practice, so nothing here is earlier than that.
- *The pay self's* drag is too noisy to follow before the roll (widths .3 to 7) and near 0 after it.
- *In steps* the drag goes as pitch starts to move, in the same 5k steps. b1: about -1 up to 95k, +.45 (.42) at 95 to 100k, -.24 (.05) at 100 to 105k with 43% of windows pitching forward. e, which doesn't take off, also has blocks above -.5 (+.84 (.64), -.36 (.23)).

Once a body rolls, its pitch varies by rolling and not by stumbling, so the slope is measured on other movements. The drag shrinks *because* the roll is there. My sentence in WANT.md, that practice mostly changes the drag, describes the end and not the way.

**2. It doesn't forecast.** Error for the +pitch self's pay per step, mean over lives:

| | 25k later (12 lives) | 50k later (10 lives) |
|---|---|---|
| last value | **1.90** | 3.33 |
| claim with drag | 7.17 | 6.81 |
| claim without drag | 6.47 | 6.16 |
| fitted on the other lives: last pay and change; the same and drag | 1.82; 1.81 | **2.73**; 2.76 |

With drag the claim beats the last value in 0 of 12 and 1 of 10 lives. It beats the claim without drag in 8 of 12 and 7 of 10, but not on average. In the fit, drag helps in 6 of 12 and 4 of 10: a coin. The fit on last pay and change beats holding the last value 50k ahead in 6 of the 7 takers and in none of the 3 others. My claim `b0 x Q x` is no forecast of pay at any given time; it is off by 6 per step. It can only rank.

**3. Optimism in reach doesn't help either.** All movers are +pitch, in every life. Mean rank (chance in the last column):

| | reach + 2 se | mean change | drag + 2 widths | pay + 2 se | freedom | `b0 f` | chance |
|---|---|---|---|---|---|---|---|
| 75k | 1.6 | 1.4 | 5.4 | 4.0 | 1.5 | 1.0 | 3.4 |
| 100k | 2.7 | 2.3 | 8.1 | 6.7 | 1.4 | 1.0 | 5.1 |

Reach ranks far better than pay, but its width makes it worse than the plain mean, and what random acting tells (`b0 f`) is best. Optimism in drag is worse than chance. This is **one want seen many times**: the least chance it can show is .03 (one of 34), whatever the number of lives.

**4. The event doesn't show.** `D` is -1.37 (.17) at 50 to 75k, -.82 (.11) at 75 to 95k and +.45 (.42) at 95 to 100k. But it is +.09 (.38) without episodes 95 and 99 as well, so those two aren't what moves it. In blocks of 2.5k it is -.21 (.21) from 95k and back at -1.14 (.31) from 97.5k. A passing change, not an event.

**For BamdpSigns.** Progress = shrinking drag, from about -1 to 0.
- *Noise of a look* (3k own steps, a new one every 1k): width .13 for +pitch before it moves; for the other wants .35, and looks scatter by .36.
- *False alarms* .56, or .17 with a margin of one width.
- *Slope*, later rise of pay per step for one unit of drag: median over 9 lives +.2 at 25k and +1.8 at 50k, positive in 7 and 5 of 9, from -7.9 to +5.0. Not told apart from 0.
- *Lead*: before movement 3.3k own steps; before pay 61k to 789k life steps.

So the condition "progress promises pay" is **not met by drag** here. Change reached is the better candidate, and it speaks late: at 5 ranges per 1k steps with .06 false alarms, about when the want moves.

**How strong.** The noes on forecast and event are plain. The no on the sign is as strong as 103 still wants make it, though they are the same 31 wants in 12 lives. That *nothing* foresees the roll isn't shown: these are the signs I tried. The width of `D` at step level is too small (e's blocks scatter by more). Second table, false alarms and drag's rank were thought of after the first tables. No second reader.

**Guesses:** 1 doesn't lead: right by the reading, though I didn't expect 7 of 7. 2, 3, 4: as guessed.
