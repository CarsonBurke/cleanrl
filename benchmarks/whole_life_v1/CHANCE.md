# The chance that a try is good: two measurements on recorded lives

`BamdpGrowth` leaves one number that decides most: `p`, the chance that a try is good. Two things could raise it inside one life. What pays a beginner may say where to look, and practising one way may teach others.
Everything down to "Results" was written before the first number. Script: `chance.py`. Nothing is trained or simulated.

## What there is
- **Wants**: 34, each "keep changing sensor `k`" up or down, for 17 sensors. "Bare" is that alone, "ray" is a mixture with pay.
- **Lives with even practice**: `v1` and `v1_pitchenc` (1M steps, 5 to 15k bare steps per want; the plan was mostly even), and four arms of the stacked trainer, `uniform`, `uniform_fine`, `ten_uniform`, `ten_uniform_fine` (500k steps, 2 to 5k per want). The four share one random phase and one order of practice, so they are four learners but one schedule.
- **Lives that chose**: `v3` to `v11`, `fixedshare` and seven stacked arms with v11's plan. Two to five wants got nearly all practice, most of the others 0.1 to 1k steps.
- **Did wants without practice get batches?** In every version that chose (v3, v4, v5, v7, v8, v11, their stacked arms, and fixedshare) no: the wants of a batch are drawn by the same shares as the practice. So a want without practice was also hardly ever trained on the others' steps, and could change only through the shared weights. In the even lives every want got 1/68 of the batch rows as a bare want and as much as a ray, drawn over *all* steps lived. So those lives hold spillover by shared data, and the others only spillover by shared weights. **No recorded life has the case that matters most for a design: little practice, full training.**
- **Hopper and Walker**: only learning curves and logs of whole runs are kept. There is no step-by-step record, no random phase and no practice of single wants. So the first measurement can't be repeated on another body.

## Seen before
The slopes of pay in random acting for all 17 sensors at 30 and 500 steps (`SCALES.md`), and that the wants which paid above the other bare wants early on were mostly `+8`, forward speed, which nearly is pay, and also `-6`, `-3` and `+1`. The slope points to `+6` and `+3`. My forecast uses that. That `+1`, forward pitch, came first by slope and by pay is known. It is one good way in one body and is left out of every reading, with `-1`.

## 1. The beginner's guide
- **Guide**: the slope of pay on the net change of sensor `k` over `L` steps of random acting, start held, per usual size of that change (`ladder.slopes`). For "down" the sign turns. Lengths 30, 60, 125, 250, 500; the reading is at **125**, the middle one. From all 17 random phases (442k steps), and from one phase of 26k at a time, which is what a life has.
- **Outcome**: pay per step of want `k` over the last half of its bare practice, less that of all bare wants in the 100k steps of life around each stretch. Never against running. Second outcome: the noiseless evaluation of the bare want at the last two looks, less the mean of the bare wants.
- **Compared with**: the change reached in the first quarter of own practice, own pay in that quarter (same baseline), and even choice (0).
- **Score**: rank correlation over 32 wants (without pitch), within each life, averaged over the six even lives. Also over 30, without forward speed. Whether the better of up and down is told, over 16 pairs.
- **Chance**: the sensors are the sample, not the lives, which share a body. So the sensors' slopes are shuffled among sensors and their signs flipped, 20,000 times. Interval by resampling sensors.
- **Ceiling**: how well the ranking of one even life tells that of another.
- **Lives that chose**: wants with 2k bare steps or more count as known. The others are filled in both ways, for the least and greatest possible correlation.

**Readings.**
- **The guide holds** if the mean correlation over 32 is above 0 with p at most .05, *and* still over 30.
- **Refuted as a guide worth having** if the 95% interval over 32 ends below .4. A correlation of .4 is about what makes good ways twice as frequent among the quarter that is kept (table in the results).
- Otherwise not known. If the ceiling is below .3, the ranking itself is mostly noise, and I say so instead.

**Forecast.** Correlation at 125 over 32: .15 (sd .25); over 30: .05. Holds .15; refuted .5; not known .35. Up or down told in 9 of 16. One phase alone about two thirds of all 17. Change reached -.05, early own pay .45, ceiling .5.

## 2. Spillover
- **Movement of a want**: its own net change over a noiseless episode at each look (every 100k steps). A policy that doesn't listen to the want moves the same for `+k` and `-k`, so the two cancel. Half their sum is what the want itself does, free of running.
- **Pay of a want**: its bare pay less that of the pay self at the same look, so without the growth of running. A policy that doesn't listen gets 0 here too. So this is how far wanting takes it away from running, and not something good.
- Selves that broke the simulator are left out.

**a. How far does a want get without practice?** Stacked arms only, same code, same looks: seven arms that chose against four even ones, over the sensors where both `+k` and `-k` had less than a quarter of the even lives' practice at that look. `R` = the movement without practice as a share of the movement with even practice, over sensors, each in units of its noise. The even arms are multiplied in pairs, so that noise doesn't shrink `R`. Looks at 300, 400 and 500k together. Interval by resampling sensors and arms.
**b. What is one step of another want worth?** All lives, all looks up to 500k. Movement of want `k`, in units of its own spread, = a constant per want, per life and per look + `b log(0.1 + own + s_like * sum of others' steps x likeness + s_any * sum of others' steps)`, in thousands of steps. `own` counts bare and ray steps of `k`. `s_like` and `s_any` are the answers: steps of `k` that one step of another is worth. Likeness is the cosine between what the two wants do per step beyond the pay self (17 changes, measured in the even stacked arms; below 0 counts as 0). `±pitch` counts as practice of others, but not as an outcome, since it would decide the fit alone. Best fit over a grid, intervals by resampling lives and sensors. Check: likeness shuffled among the other wants. The same with pay less that of the pay self.
**c. Chance as the judge.** In the even lives the order of practice was drawn by lot. Does a want that happened to get more steps, or whose like did, move more at the next look? Same formula with only those six lives, linear, constants per want and per life and look.

**Readings.**
- **Much** if `R` is at least .7 with its interval above .4; **little** if at most .3 with its interval below .6. Otherwise in between. If even practice itself doesn't move wants (its movement is within 2 standard errors of 0 over sensors), there is nothing to spill and I say that.
- **Like helps like** if the 95% interval of `s_like` is above 0 and the fit beats 95% of the shuffles.
- **Breadth is cheap** (one step serves many) if `s_any` times 33 is at least 1, that is, all others' steps together are worth as much as own ones.
- Whatever comes out holds for spillover by weights in the lives that chose. For shared data only c speaks.

**Forecast.** `R` .35 (much .15, little .4). `s_like` .03, like helps like .25. `s_any` below .01, breadth cheap .15. Part c can't tell, .75.

---
# Results
Jobs 47570 and 47587 (`guide`), 47571 (`spill`), 47586 (`levels`, not planned, added after the rest). 47570 stopped in its last table on a want with no early stretch. That was fixed, the ceiling over all pairs was added, and the other numbers are the same in 47587.

## 1. The guide: nothing to be seen, and little there to see
Rank correlation with pay, six even lives, slope over 125 steps. In brackets the 95% interval over sensors.

| | lived pay, last half | noiseless looks |
|---|---|---|
| 32 wants | +.08 [-.23, +.37], p .28 | +.21 [-.14, +.52], p .07 |
| 30, no forward speed | -.06 [-.30, +.14], p .70 | +.05 [-.20, +.30], p .32 |
| own pay in the first quarter (32) | +.07 [-.13, +.26] | +.10 [-.10, +.28] |
| change reached in the first quarter (32) | -.14 [-.37, +.06] | -.34 [-.55, -.10] |
| ceiling, one life against another (32 / 30) | .27 / .18 | .30 / .18 |

- **It doesn't hold.** The other lengths give -.01 to +.10 (lived) and +.11 to +.22 (looks), and without speed never more than +.08. Up or down is told in 6 of 16 pairs. The best 8 of 32 among the 8 kept by slope: 2, which is even choice. One phase of 26k steps does as well as 17 (+.08).
- **But the test had little to find.** The ceiling is .27 for lived pay, below my mark of .3, so by the reading the ranking is mostly noise. Between the 1M lives and the stacked ones, which don't share a schedule, it is +.03 for lived pay. The .55 among the stacked arms is partly their shared schedule. The interval ends below .4, which was my mark for "refuted", but a correlation this diluted by noise can't exclude a true .4. So: **not known**.
- **Why.** Only forward speed stands out (+3.7 to +6.1 per step above the average want, in all six lives). The others lie within 3.6 of the average and change places from life to life. Beside pitch, this body's list has one want that pays, and that one nearly is pay. The recordings can't say more about `p` than that.
- **Lives that chose** say nothing: 2 to 16 wants known, and bounds from about -.4 at the narrowest to +.6.

How much a correlation is worth if the quarter that looks best is kept (normal ranks): chance of a good one times

| correlation | .1 | .2 | .3 | .4 | .5 | .6 |
|---|---|---|---|---|---|---|
| best 3% are good | 1.3 | 1.7 | 2.0 | 2.4 | 2.8 | 3.2 |
| best 12% are good | 1.2 | 1.5 | 1.7 | 2.0 | 2.3 | 2.6 |

## 2. Spillover: no exchange rate, because own steps have no visible worth either
**a. Without practice against even practice** (0.75k against 5.5k steps, 12 sensors).
- Movement: `R` = .38 [-.56, 1.87]. Even practice against no movement: t 1.9 over sensors, so by the reading there is no spillover to measure. The four joint angles do obey after even practice (.21 to .28 ranges, se .03 to .04); without it they get -.11, .12, .03 and .29. The eight speeds obey nowhere. My measure is poor for them: the net change of a speed over an episode is just its last value.
- Pay less the pay self's: `R` = 1.49 [1.08, 2.14]. The gap is larger in the lives that chose since their pay self earns more, and the wants don't follow it.

**b. Worth of a step: not identified.**
- Own steps alone explain 0.02% of what is left in movement; `b` = .025 spreads per e-fold, at most .14. Ten times the practice is worth at most a third of a spread.
- With no measurable worth of an own step, "worth how many own steps" has no answer. `s_like` runs from 0 to 1 and `s_any` too. The likeness fit beats 84% of the shuffles, not 95%.
- For pay the best fit is `s_any` = 1. That is a flaw of my formula, not a finding: own and others' steps then add up to the same total for every want, and the term only describes lives and looks.
- My likeness hardly tells wants apart. Beyond the pay self any two are .85 alike, and `+k` and `-k` .79. What bare wants have in common is that they don't run.

**c. Chance as the judge**, even lives. 1k own steps more since the last look: -.20 spreads (se .10); like others' -.21 (se .09). All steps so far: -.005 (se .010) and -.013 (se .008). No sign that own steps or like others' help. At 2 se, 5k more own steps are worth less than .1 spread.

**Not planned: what the bare wants earn** (noiseless looks, median of the 30 without pitch and speed).

| k steps | even, stacked: pay self | bare | half want, half pay | chose, stacked: pay self | bare | half want, half pay |
|---|---|---|---|---|---|---|
| 100 | 10,400 | -300 | 10,600 | 10,200 | 100 | 10,000 |
| 200 | 12,300 | 0 | 12,300 | 13,700 | 2,800 | 13,600 |
| 300 | 13,000 | 100 | 13,000 | 21,300 | 9,200 | 20,100 |
| 500 | 14,600 | 500 | 14,500 | 27,000 | 2,600 | 31,600 |

- **Bare wants that are trained don't inherit running.** They earn about nothing at every look, while the pay self goes from 10k to 15k. The halves with pay inherit all of it, and earn what it earns.
- **Without batches a bare want drifts with whatever the network does most**, up to 9k at 300k and back to 2k at 400k. That is what sharing weights does here: it carries the common way of moving over, not a skill of its own.
- So pay hardly tells one bare want from another here, and the rankings of part 1 are taken among ways that nearly all earn nothing.

## Against the forecast
Right: the guide weak (.15 forecast, .08 found), nothing without speed, `R` near .35, part c without a verdict. Wrong: the ceiling (.5 forecast, .27 found) and the worth of early own pay (.45 forecast, .07 found). I also hadn't foreseen that own steps would show no effect, which leaves the main question of part 2 open.

## What would answer it
Both need what no life has: wants trained in full batches on others' steps with hardly any of their own, and movement measured by the step rather than by the end of an episode. In the first, `R` is spillover by shared data.
