# Can the want fall out of the memory?

Recorded steps only, seed 1, one body. Script: `want.py`.

## Written before any number of this file

**Known already:** `b0` of +pitch is +3.8 (.35) at 26k, ten times any other, and -0.2 to -2.6 at 100k. Pitch and height are the only free coordinates. So "+pitch comes first" can't surprise and isn't counted as a success.

**Setup.** Window of 30 steps. `x`: change of all 17 coordinates (speed included, no exception made for it), 100 ranges per 1k steps. Start state held fixed. `m`, `P`: the exact Gaussian write. Body: `x' A^-1 x <= 1`, `A = F S F`, `S` the covariance of `x`, `F` the freedom. Pick: `x* = argmax m.x + beta sqrt(x'Px)`.

**What follows without data.**
- (a) `x* = A t / sqrt(t'At)`, `t` the coefficients in the ellipsoid of width `beta` around `m` for which `t'At` is largest. As a *reward* the want is `t`, as a *movement* `x*`.
- (b) The pick doesn't depend on the scale of `A`; only the price does.
- (c) If `A = S` (no stretch) then `P` is about `s^2/n S^-1`. Every movement on the edge has the same width, and `x*` is about the plain covariance of change with pay. So **the width only speaks where the body is assumed able to do more than it has shown**, that is through `F`.
- (d) The width of `x` and `-x` is the same. If `m` has the wrong sign, no `beta` picks the right one; only seeing the wrong one fail does.
- (e) A want that is practised and doesn't move writes `x = 0`. Its width stays, and it is picked again for ever.

**Readings.**
1. *Stable*: over the 20 phases at `beta` 1, mean cosine between picks .9 or more, least .7. *Mostly +pitch*: at least .8 of the squared length in 18 of 20. *Better*: over the lives, stretches from 100k to 270k, pay of the tenth with the largest `t.x`, against the same for +pitch alone: ahead by 2 standard errors over lives. Within that the mixture adds nothing.
2. *Richer x*: `x` times (1, start speed), (1, 17 start levels), (1, 8 main directions of the network's state code). Holds if at 50k, 75k and 100k in all three streams the coefficient of +pitch, at the states of the random phase, is 2 widths above 0, the pick has cosine .8 with that of 26k, and in rolling windows of the saved policies pay has slope .5 to 2 on the forecast.
3. *beta*: holds if one `beta` gives +pitch (cosine .7) in 18 of 20 phases **and**, when `m` is noise (pay of another episode), finds +pitch within 15 picks in 15 of 20. After each pick the memory is given the 33 recorded windows of the other phases that go furthest along the pick, with their true pay: the best that practice could show.
4. Counted by hand: every number that has to be chosen, the window and features included.

**The idea holds** if 1 is stable, 2 has one `x` that passes, and 3 has a `beta`. If only 1 and 3 hold it is a way to pick the first want, not a memory across the life.

**Guess.** 1: stable (.85), mostly +pitch (.8), better than +pitch (.15). 2: none passes (.85). 3: a `beta` exists (.4).

## Results (jobs 47077, 47087)

**As written: no, reading 2 fails, so V12.md stands.** The direction is a stable way to name the first want, no better than +pitch alone. But reading 2 failed on size and not on sign, and the known failure turned out to be ours: **the coefficient turns negative only if the change of speed is left out of `x`.**

**1. Stable, and nearly pure +pitch.** `beta` 1: cosine between phases .99 (least .97), +pitch .95 of the squared length and above .8 in 20 of 20, the rest is height up.
- -pitch claims less than nothing (-.10 against +.12 per step at the edge of the body), +height .03, -height -.02. Speed drops out by itself because it is not free.
- *Freedom does the work.* Without `F` the pick is mostly "speed up" (.58) and pitch is .12. With the covariance of change over 400 steps in place of `F S F`, freedom comes out by itself, less cleanly: +pitch .71, cosine .7 or more in 19 of 20.
- *Later pay.* `t` beats +pitch by .60 per step (se .28; 10 lives). That passes as written, but I don't count it: the lead comes from the stretches' own rise of speed, which is pay already. Without speed it is .10 (.06). In 5 of the 10 lives the stretches that pitch furthest pay *less* than average.

**2. Richer x: products don't help, the missing coordinate does.** All 17 changes, all data so far, nothing frozen; coefficient of +pitch at 26k / 50k / 75k / 100k:

| | plain `x` | times start speed | times 17 levels | times state code |
|---|---|---|---|---|
| tape | 3.8 3.0 2.9 3.1 | 3.8 2.4 2.6 2.7 | 3.1 2.8 2.7 3.0 | 3.7 3.3 3.3 3.2 |
| past 1 | 3.3 2.4 2.3 2.5 | 3.3 1.9 2.3 2.0 | 3.8 3.0 2.9 2.2 | 4.0 4.1 3.5 2.5 |
| past 2 | 3.3 2.1 2.2 2.1 | 3.3 2.1 2.1 1.6 | 1.9 *.9 .9 .9* | 1.9 2.5 1.4 *1.2* |
| slope in rolling windows .5 to 2 | not v8 200k | not v8 200k, nor at 50k | none | not v8 200k, others mixed |

*Italic*: under 2 widths. Plain and speed keep the sign and the pick (cosine .95 or more) at every cut. What fails them is v8 at 200k, whose own faster turns don't pay more either.

*Why (after the fact).* I had left speed out because its change is nearly pay. A runner that pitches forward loses speed: -1.0 (tape), -.8, -1.0 for one of pitch, at 8 pay each. Without speed in `x` that loss is booked on pitch: +4.0 - 8.4 = -4.9 in the tape at 30 to 100k. With it, data from 30 to 100k *alone* say +4.0 (.7), +2.5 (.4), +1.8 (.4), and forecasts become honest: 69 to 72% within one width and 90 to 94% within two, before 59 to 63% and 83 to 88%.
In rolling windows of the saved policies pitch costs no speed (-.02 to +.17). So **what changes with practice is mostly what a movement drags along, not what it pays.**

*What this doesn't show.*
- The coefficient now means "pitching that costs no speed". For a runner the whole effect is negative, and the memory can't tell whether the loss can be unlearned. That is a hope, which rolling happened to fulfil.
- It doesn't last. In the plain life it is +.6 (.5) at 100 to 200k and -.5 (.5) at 200 to 300k. Freezing is still the safer choice.
- It needs windows inside the steps. From the lives' own stretches it is above 0 in 4 of 11 at 100k, never beyond 2 widths.
- Within rolling policies the coefficient is about 0 in three of four. It names the way there and not the pay on arrival, which is about twice what it promises.

**3. `beta` hardly matters.** With the real memory +pitch is picked in 20 of 20 for `beta` 0 to 16 and 13 of 20 at 100, where height takes over. With a noise memory it is found within 15 picks in 19 or 20 of 20 for `beta` 0 to 32, median 2 to 3 picks. The reading passes, for a poor reason: `beta` 0 passes too. Only two axes are free, so there are four things to try. **No direction that random acting shows as unfree was ever picked first by the width**; without `F` +pitch was never found (0 of 20 at every `beta`).
- *No floor comes back.* The width asks "what would it pay", never "can the body do it". The silent want is silent in `F`.
- From (d) and (e): a wrong sign is tried first, and a want that doesn't move is picked for ever. The clock of V12.md (`M0`) stays necessary.
- The test was kind: each pick was shown the best recorded windows, as if practice always worked.

**4. Numbers.**

| go | come |
|---|---|
| list of 34 signed coordinates | `beta` |
| rule that sets the paid coordinate apart (half of the variance) | when two directions are the same want, for its clock `n` |
| with the 400-step covariance: freedom's second lag and its clipping | how the body's set grows with practice, and over which steps it is taken |

Four go and four come. All others of V12.md stay (`alpha`, `C`, `N`, spread, random phase, window, batches, switch to rays, layout of episodes), and so do the hidden ones: the prior width, what is held fixed at the start, and the choice of coordinates to measure change in.

**What I'd have concluded blind.** That one direction stands out, pitching forward with a little height, because it is free and moves with pay. That it isn't worth practising by what was shown: about 120 per episode at the edge of the body. Only the guess `Q`, how far practice stretches a body, makes it worth a try. And that everything unfree stays unknown. I would not have foreseen 20,000 per episode.

**One memory across rollouts?** Half. "What pays" carried over from random acting to a runner for 75k steps. "What the body can do" did not, and it is the part that learning is about. A step further would need a second memory, of what each movement drags along, with its own width: the want is then a movement that would pay without its drag, and practice is judged by whether the drag shrinks. The drag can be measured before any pay comes. Read since (`DRAG.md`): it is gone before a roll pays, but for wants that never move as well, so it is no sign of progress.
The coordinator's sketch puts all optimism into pay; here it is needed in the set.

**Guesses against results:** stable, yes; mostly +pitch, yes; not better, yes in substance; none passes, yes, but I expected the sign to fail and it held; a `beta` exists, yes (I gave .4). Not checked by a second reader. One body; the 20 phases vary the noise only.
