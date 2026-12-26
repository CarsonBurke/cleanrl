# Is what becoming surer is worth one function over scales?

The refutation test of `VISION.md`, on recorded lives (`scales.py`). No training, no simulator.

## Written before the first number

**What I had seen.** These lives, many times: which movement paid and when, that bare wants gain while others are practised, and `DESIGN.md` here up to `write.py`. No table of this test.

**Lives.** Ten with practice, a row per stretch (5 to 880 steps, half of them under 63): v3_full, v5, v7, v8, v11, v11_fine, v1, v1_pitchenc, v4, fixedshare, each cut before its policies break the simulator. v3 is a twin of v3_full and v3_pitchenc ends at 92k; both left out. Forward pitch came to pay in the first six and, late, in fixedshare. Two lives step by step, in pieces of 25 steps: the plain TD7 life without practice and the rebuilt v11_fine. Only these two reach down to 100 steps. All share one body and one random phase, so ten lives are fewer than ten.

**An event** is a behaviour `q`, a time `t` and a window `W`: the window is `(t - W, t]`, the outcome lies in `(t, t + W]`. Behaviours are points of a continuum with a Gaussian kernel around them; which points are asked about comes from covering what was lived in the window, not from a list. Two ways to say what a behaviour is:
- *moved* (the main one): the net change of the 17 sensors in units of what random acting does in as many steps, `z / sqrt(68 + |z|^2)`, kernel width .35;
- *meant* (beside it): the want it was lived for, a unit vector over pay and the 17 changes, kernel width .25. It has less noise but the lives only hold single coordinates mixed with pay. Not for the two step-by-step lives.

`N`, `n`: steps lived near `q` before and in the window. `S`: spread of pay near `q` over eight parts of the window, drawn towards the median over the behaviours of that window.
What the function reads, nothing with a unit of time or pay:
1. how unsure: `-ln((N + .05 W) / W)`
2. how much the width shrank: `ln((N + n + .05 W) / (N + .05 W))`
3. how far it moved: `ln(1 + distance)` between the mean movement near `q` in the window and before it
4. how surprising pay was: `asinh` of (pay near `q` in the window less pay near `q` before) over `S`

Outcome: `asinh` of (pay near `q` after the window less pay in it) over `S`.
**Life left** can't be fitted: windows under 3k early in life only ever have more than 300 windows left. In the exact solution it multiplies what is gained per step. It is the same for all behaviours at one `t`, so it changes no ranking and is left out.

**Learning apart from trend.** Pay rises in every life, also for behaviours not practised. So everything, features and outcome, is taken less its mean over the behaviours of the same life, window and time. What is asked is which behaviour will gain more than the others did. And the function has to beat itself without 1 and 2: if surprise and movement alone do as well, becoming surer isn't what is worth something. What this can't separate: a behaviour visited because it was about to get better.

**Fit.** One quadratic in the four (14 terms), ridge of 1% of the weight, on windows of 100, 300, 1k and 3k with the outcome before 100k. Each life and window counts the same. At long windows inputs are held to the range of the fit (1 to 99%). *Main*: the life under test isn't in the fit (v11_fine: neither form of it). *Beside*: fitted on the same life's early short windows only, as the vision says it.
**Test.** Windows of 30k and 100k (10k shown), at all times. Score: rank correlation of forecast and outcome over the behaviours at one `t`, averaged over `t`, then over lives, with the standard error over lives.

**Against it:** no change (score 0, and squared error); the pay trend within the window, second half less first over `S`, as it is and fitted in the same way; the change reached so far, `ln(1 + |movement|)`, as it is and fitted; the same function fitted at the long window itself on the other lives (*ceiling*).
**Before the take-off:** in lives where pitch paid, windows that end in the 100k before that: the place of +pitch among the behaviours by each score, 1 highest.

**Can the test see it if it is so?** The same lives, but pay replaced by a law without a scale: near each want pay is `a (own steps)^.5`, `a` drawn per want, a third of them 0, with noise as large as recorded. Run first. If the function doesn't pass there, the test can't confirm anything, only fail to.

**Readings**
- *Holds*: at both 30k and 100k the function scores above 0 by 2 standard errors, above the best of the four baselines and above itself without 1 and 2 (mean paired difference over lives by 2 standard errors), at half the ceiling or more; and it places +pitch higher before the take-off than every baseline does.
- *Refuted*: the ceiling is above 0 by 2 standard errors at 30k or 100k, and at every such window the function isn't above 0 by 2 standard errors, or its mean isn't above the best baseline's.
- *Nothing to find*: no ceiling above 0. Then these data don't show that what is lived tells which behaviour will gain at long windows, by these inputs. That is no support for the bet either.
- Anything else is *open*, and I say which part failed. The verdict is by *moved*; if *meant* reads differently, I say that the answer hangs on what a behaviour is, and don't call it refuted.
No other features, kernels, windows or function classes will be tried after the first table.

**Forecast.** Holds .05, refuted .6, nothing to find .15, open .2. Score of the function .08 at 30k and .03 at 100k, of the best baseline .15 (the change reached or a fall back after a high window), ceiling .3. I expect most of what is learnt at short windows to be the fall back of pay after a lucky stretch, and that has no counterpart at 30k. The made-up law passes (.7).

---

# The ladder: does what paid at one length still pay at twice the length?

Asked after `BamdpScales`; it now decides, and the test above comes second. **Written before any number of either.** (The test above had been submitted once; it stopped on a missing key before computing anything.) Code: `ladder.py`.

There are two ladders, and they don't mean the same. Within an episode "kept up" is *doing it for longer*; above 1,000 steps it is *practising it for longer*, in separate stretches. The rung from 500 to 1,000 steps is measured both ways.

**1a. Doing it for longer, 30 to 1,000 steps** (step by step: 17 random phases of 26k steps; the plain TD7 life; the rebuilt v11_fine; the lives cut at 100k and 300k).
- Windows A and B of `tau` steps, one after the other. *Level*: pay in the same steps of the last 5 episodes. `e` is pay per step less that, `s` its spread over all windows.
- *Paid*: `e_A > s`. *The change*: the net change of the 17 sensors in A less that of the last 5 episodes in the same steps, each in units of its spread; its direction. *Kept up*: B goes on along that direction by at least half as much. A joint can't do this for long, a turn, height or a speed can.
- *Still pays*: `e_B > 0`; *pays more*: `e_B > e_A`. B is fresh, so the luck in A isn't in it. If changes that don't pay look good in half of the cases, `p` is at least `2 share - 1`. That is the number set against .08. Beside it the same for changes that paid and weren't kept up, and for all windows.
- Unknown: paid and not kept up. Filled both ways, over all that paid.
- Interval: 90%, by resampling blocks of 10 episodes.

**1b. Practising it for longer, 250 to 32,000 own steps** (ten lives, 34 bare wants).
- `e`: pay per step over the own practice from `tau / 2` to `tau`, less the level; standard error from the stretches. *Paid*: over 2 standard errors. At `2 tau` the same over own steps `tau` to `2 tau`: *still pays* (over 2), *turned* (under -2), *unclear*. Known only if the want got to `2 tau`.
- Level (a), the main one: everything lived in the 20k steps before the end of that window. Level (b): the other bare wants in the same time, which asks if this change is better than other changes and not if it is already worth living.
- `p` for known ones, counting unclear as no and as yes, with 90% intervals (Wilson); and over all that paid with the unknown ones filled both ways.

**2. b.** Every want in every life that came to pay (.9 of the pay self over 20k steps, on 1k own steps, the rule used before), with `n` own steps then. What it showed at `n / 2`, `n / 4`, `n / 8` against (a) and (b): paid, nothing (within 2 standard errors), or less than the level.
**Forward pitch by length.** Slope of pay over `L` steps on the net change of pitch (random units), other 16 changes and the start state held, standard error over episodes, `L` = 10 to 500, in the random phases, and later in the two step-by-step lives; then the practised want's `e` by own practice.

**3. delta / s.** `w`: mean of `e_B` over `s` for changes that paid and were kept up. Difference between neighbouring lengths, with standard error.

**Readings.** Per doubling: *ladder stands* if the low end of the interval of `p`, unclear as no, is over .08; *broken* if the high end, unclear as yes and unknown ones filled as yes, is under .08; else *not known*. For the whole ladder the last three doublings before pitch paid count (own practice of about 4k to 32k), against level (a).

**Forecasts.**
| | |
|---|---|
| 1a, random phases: still pays, kept up | .75 at 30, .7 at 60, .6 at 125, .55 at 250; at 500 under 10 cases |
| 1a, `p` over .08 at 30 to 125 / at 250 and 500 | .8 / .3 |
| 1b (a): cases that paid at 250 to 2,000 own steps; still pay | about a tenth of the wants; .3, mostly speed left over from the stretch before |
| 1b (a), last three doublings | under 10 cases, nearly all pitch; not known .6, stands .35, broken .05 |
| 1b (b), last three doublings | stands .6 |
| b: pitch had shown nothing or less at 1/2, 1/4, 1/8 of the way, against (a) | 4, 6, 6 of 7; against (b) 1, 4, 5 |
| the sign for pitch | plus up to 250 steps in the random phases, about 0 at 500; as a practised want minus from the first 250 own steps until shortly before it pays: turns once and turns back once |
| `delta / s` | .1 to .3 per doubling, standard errors .03 to .1, so no agreement to .01 can be shown |

---

# Results

## The ladder (jobs 47531, 47532)

**Against the learner's own level there was no rung to stand on.** Of 613 windows of practice (250 to 16,000 own steps, 34 wants, ten lives) none paid more than what was lived lately. So `p` has no cases at any length, at the last three doublings either. By the reading: *not known*.

**b = 6 of 6.** Six of the ten lives have a want that came to pay, always forward pitch. At a half, a quarter and an eighth of its own practice then, it paid *less* than the level in all six, by 2.5 to 5.4 per step; at a sixteenth in five, unclear in one. Over all lives pitch is 2 to 5 per step under the level from 500 to 32k own steps.

**Against the other bare wants** (is it better than other practice, not worth living yet):

| own steps | paid | known at twice: still, unclear, turned | `p`, unclear as no | over all that paid, unknown as no |
|---|---|---|---|---|
| 500 to 1k | 10 | 4, 3, 1 | .50 [.25, .75] | .40 [.19, .65] |
| 1k to 2k | 15 | 6, 5, 0 | .55 [.32, .76] | .40 [.22, .61] |
| 2k to 4k | 8 | 4, 0, 1 | .80 [.44, .95] | .50 [.25, .75] |
| 4k to 8k | 9 | 2, 2, 0 | .50 [.18, .82] | .22 [.08, .50] |
| 8k to 16k | 4 | 2, 0, 0 | 1.0 [.42, 1] | .50 [.18, .82] |
| 16k to 32k | 7 | 4, 3, 0 | .57 [.29, .81] | .57 [.29, .81] |

*Stands* by the reading at every doubling from 500 on, but it is worth little: up to 4k it is nearly only "more speed", from 8k only forward pitch, the same want in lives that share body and random phase. And having paid before wasn't needed: of the wants that did not pay at 8k, 5 of 12 did at 16k.
By this level pitch had shown something at a half in 3 of 6 lives, a quarter in 3, an eighth in 1, a sixteenth in 0.

**Doing it for longer, within an episode: not known.** By the definition set beforehand almost nothing is kept up: 1 of 3,193 paid windows in random acting, 0 to 6% later, so the filled bounds run from 0 to 1. Where it was kept up it nearly always still paid. But so did windows whose change was *not* kept up (random acting .70 at 30 steps to .53 at 250; the trained lives .62 to 1). What carries pay on is speed that is already there, not the change.

**The sign for forward pitch turns with learning, not with length.** Pay per step for one spread of its net change, other changes and start held:

| steps | 10 | 30 | 125 | 250 | 500 |
|---|---|---|---|---|---|
| random acting | +.098 (.002) | +.098 (.003) | +.074 (.004) | +.064 (.005) | +.041 (.006) |
| practising life, 26k to 100k | +.04 (.01) | +.05 (.01) | +.18 (.06) | +.24 (.13) | +.47 (.16) |
| 100k to 300k | -.02 (.01) | -.04 (.02) | -.11 (.04) | -.23 (.10) | -.47 (.12) |
| 300k to 510k | -.64 (.04) | -.57 (.05) | -.84 (.07) | -1.23 (.10) | -1.04 (.12) |

In random acting it pays at all lengths up to 500 steps and is first of 34 from 125 on. Once there is a running self to lose it costs at all lengths, the short ones too. This is one life (rolling paid less than running in it); in the plain life the sign goes from plus to about 0. Within an episode there is no length at which it turns. As a practised want it is under the level from the first 250 own steps to 32k; against other wants about 0 up to 2k, plus from 4k to 8k on.

**delta / s.** Where at least ten windows were kept up on both sides, `w` moves by .09 to 1.0 per doubling, standard errors .09 to .6. Agreement to .01 can't be shown.

**Forecasts.** Wrong: that a tenth of the wants would beat the level early (none); that pitch would beat it at half the way in three lives (none); that its sign fades with length in random acting (plus at 500, t 7); that much would be kept up. Right: the last doublings not known against (a), standing against (b); no agreement to .01.

## The ranking test (jobs 47539 to 47542)

**The check first.** In a made-up world where the claim is true the test sees it only in part. *Moved*, 30k: the function scores .29 (.07), but no better than without the two inputs for becoming surer (-.03, se .02); at 100k .13 (.12). *Meant* fails outright (-.31 at 100k). So it can't confirm the bet, *meant* can't refute it either, and 100k says nothing. What is left is *moved* at 30k.

| recorded lives, *moved* | 30k | 100k |
|---|---|---|
| the function, fitted on short windows and early | .07 (.07) | .09 (.07) |
| without the inputs for becoming surer | .09 (.06) | .07 (.07) |
| best baseline: change reached, as it is | .11 (.04) | |
| best baseline: change reached, fitted | .07 (.02) | .09 (.06) |
| the same function fitted at that length (ceiling) | .32 (.03) | .04 (.05) |

By the reading *refuted*: at 30k there is something to know (ceiling .32) and what short windows teach isn't above 0, nor above the change reached. In the made-up world it got .29 there. *Meant* reads the same (.10, se .06, ceiling .29), with the reservation above. One length, one body, so I'd call it evidence and not proof.
- The function learnt on short windows is nearly only "a lucky window falls back" (-.97 per spread of surprise; less than .08 for each of the others). At 30k this still helps in the four lives of 1M steps (.24 to .33), and points the wrong way in five of the six others.
- At 30k becoming surer adds -.02 (.004) for *moved*, +.10 (.02) for *meant*. Unsettled.
- "Change reached" places forward pitch first by construction in *moved*, since the point asked about is pure pitch. Its place before the take-off therefore decides nothing.
