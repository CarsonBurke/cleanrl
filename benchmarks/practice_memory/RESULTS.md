# Is the pay to come linear in what a practising learner knows of itself?

`BamdpLifeList` lets one linear memory choose among any set of wants for a whole life. All of it rests on `V = psi . theta`: the pay to come of staying with a want is linear in features of the want and the learner's state, with small jumps.
This tests that on eleven recorded practice lives of TD7 on HalfCheetah. No training run, and nothing here shows a gain: what practice that was not lived would have paid is not known.

## Written before any fit

**What I had seen.** The tables of `practice_course`, `practice_critic` and `practice_price`: forward pitch is the want that pays, change and freedom rank it first, wants gain while others are practised, pay goes from -1 to about 20 per step. I had also counted
the stretches and their steps. So the choice of features is informed by this body. The prior's centres are not, its scale is (below).

**Data.** Bare stretches of 34 wants (coordinate i, up or down) and of the pay self, cut before the policies break the simulator (`practice_course/data.py`; v11 at 325k). Mixed stretches count as other practice only. Pay is raw pay per step; practice and life time are in 1000 steps.

**State of want k at time t**, all known to the learner: `y` its own pay and `c` its change (ranges per 1000 steps, in hundreds), both over its last 1k own steps; `n` own practice; `t` life time (other practice is `t` less `n`); `L` pay of the pay self over the last 20k steps;
`f` its freedom under random acting; from 100k on, in one variant only, `q` the critic's claim over the twins' disagreement at the last saved network. A want never practised takes for `y` the mean of all wants over the last 10k steps. The direction `w` in 17 dimensions enters as `w` and `w^2`.

**Pay of `s` steps that begin `j` own steps after the state was read**, linear in theta:

    y + entry + [1, f, c, L] + l [1, f, c, y, L] + m [1, f, c, y, L] + [w, w^2] + l [w, w^2]

`l` doublings of own practice since then, `m` doublings of life time, `entry` the speed carried over from the stretch before, fading over 50 steps. The pay self has its own level and growth in place of the direction. `psi` for the rest of the life is the sum of these over the steps left, with the state held and only the clocks running.
So growth and what drives it are coordinates of theta, as the theorem asks, and what the clocks do is known.

**Prior.** Centre: a want goes on paying what it pays (`y` and `entry` have coefficient 1, all else 0). That is known before any practice. Spread: 0.3 on `y`, 0.5 on `entry`, 1 pay per step on each level coordinate and per doubling on each growth coordinate, 0.5 on those of the direction. Noise: inverse gamma around 1, a
stretch of `s` thousand steps has weight `s / (s + 0.5)`. The unit of 1 pay per step, the 100 ranges for `c` and the 0.5 come from having seen these lives; I could not avoid that. A learner could take the first from its random steps only within a factor of ten.

**Write.** A stretch that begins at state now and is read by that state says nothing about growth. So each stretch is written on the state its want had at the last doubling of its own practice (0, 0.25, 0.5, 1, 2, ... thousand steps). This is one row per stretch, and within a doubling the state does not jump.

**Compared**, all online and in order:
- *held*: `y`. For one stretch its spread is learned from past errors over all wants. To the end of the life its spread is that of the same forecast made at half the practising life so far.
- *separate*: the same features without `f` and direction, one memory for each want.
- *shared* (the main one), and the same without change, without freedom, with neither ("pay alone"), and with the claim.

**Forecasts scored.** Each stretch from the state just before it. To the end: every 10k steps from 40k on, for each want with 0.5k own steps behind and 1k ahead, its mean pay over all its stretches left, told how much and when it gets practice. Log density, absolute error, share within 1 and 2 widths. Averaged within a life, then over lives.

**Readings.**
- R1 *It forecasts*: to the end, shared beats held and separate by 0.1 nats, each in at least 8 of 11 lives, with no larger absolute error.
- R2 *Honest widths*: 60 to 76% within 1 and 90 to 98% within 2 widths for one stretch; 55 to 80% and 88 to 99% to the end.
- R3 *It would have turned*: in the replay, claims at one width (`beta = 1`), forward pitch has the largest claim of all 34 for good before it pays, in 5 of the 6 lives where it comes to pay first; and in 8 of 11 lives the wants that never pay are under the pay self's claim for good by half the life.
- R4 *Better than either alone*: 50k steps before it pays, forward pitch ranks at least as high by the shared claim as by pay alone and by freedom alone in all six, and better than each in some.
- *Go* needs all four. If R1 and R2 hold and R3 or R4 fail: the memory forecasts but does not choose. If R1 or R2 fail: no go for this memory.
- *The bound*: with theta fitted afterwards on the whole life, I give jumps, eta, zeta in pay per step and put them into `life_rate`. It is empty if it exceeds what the best want could pay over the life.
- *Wall*: change makes the life linear if, in forward pitch, pay has the same slope on change before and after take-off, and the coefficient of change is known from other wants before pitch pays. If it is only learned from pitch itself, the life is a wall for this memory whatever the features.

**Guess.** R1 holds against separate, not clearly against held. Widths are too narrow to the end. R3 fails, since the coefficient on change cannot be learned before the one want that shows it. The bound is empty by more than ten times, through growth over many doublings and beta.

**What it can say.** One body, one learner seed, lives that share their first 26k steps, three of them nearly the same life. Agreement over lives is about the same fact seen again. A failure here is informative; a success is a reason to try, no more.


## Results

**No go for a trainer in which this memory chooses the wants.** Its widths are honest one stretch ahead and far too narrow to the end of a life. It ranks forward pitch below the change already reached, which needs no memory.
With forgetting, tried after the first tables, it does forecast the rest of a life better than the last value. It still does not choose.

| reading | asked | came | |
|---|---|---|---|
| R1 to the end, shared less held | +0.1 nats, 8 of 11 lives | -14.2, 1 of 11 (abs. error 2.81 against 3.64) | fails |
| R1 to the end, shared less separate | +0.1 nats, 8 of 11 | -8.0, 1 of 11 (2.81 against 2.98) | fails |
| R2 one stretch, share within 1 / 2 widths | 60-76% / 90-98% | 74% / 93% | holds |
| R2 to the end | 55-80% / 88-99% | 23% / 43% | fails |
| R3 pitch on top for good before it pays | 5 of 6 lives | 1 of 7 (v3) | fails |
| R3 wants that never pay given up by half the life | 8 of 11 | 3 of 11 (v3, v8, v1) | fails |
| R4 pitch at least as high as by pay alone and by freedom, 50k before it pays | all | above pay alone in 6 of 7, below freedom in 6 of 7 | fails |

Seven lives come to pay first with pitch, not six: I had missed v11.

**A mistake, corrected.** The first run left the speed carried over from the stretch before out of the forecasts to the end. An independent reader of the code found it. Now a want is taken to be handed the mean speed of the last 10k steps. Before: shared -26.6 nats against held, error 4.03. The verdicts are the same in both; the sentence "larger error than held" was wrong. The replay claims unbroken practice and does not change.

### Forecasts

The 34 wants, means over 11 lives:

| | one stretch: nats | 1 / 2 widths | abs. error | to the end: nats | 1 / 2 widths | abs. error |
|---|---|---|---|---|---|---|
| held | -3.00 | .59 / .90 | 3.84 | -4.24 | .37 / .62 | 3.64 |
| separate | -2.38 | .72 / .92 | 1.69 | -10.35 | .27 / .51 | 2.98 |
| shared | -2.36 | .74 / .93 | 1.59 | -18.38 | .23 / .43 | 2.81 |
| shared, no change | -2.36 | .74 / .93 | 1.59 | -24.56 | .23 / .42 | 2.86 |
| shared, no freedom | -2.36 | .74 / .93 | 1.59 | -18.95 | .22 / .42 | 2.80 |
| shared, pay alone | -2.36 | .74 / .93 | 1.59 | -25.47 | .22 / .42 | 2.86 |
| shared, with claim | -2.37 | .74 / .93 | 1.61 | -13.66 | .25 / .45 | 2.85 |

- One stretch ahead most of the gain over held is the carried-over speed (held with it: -2.53, error 1.75). Sharing adds 0.03 nats over separate memories (6 of 11 lives), 0.10 for pitch (9 of 11), and costs the pay self 0.09. Change, freedom and claim add nothing.
- To the end every forecast is too low, by 2.0 (shared) to 3.4 (held) pay per step: growth that comes later is not foreseen.

**With forgetting (after the fact).** The prior's spread is given back `drift` times per doubling of life time, also over the time ahead. I chose the values after seeing the failure, on the same lives.

| drift | shared less held | 1 / 2 widths | abs. error | shared less separate, same drift | less pay alone, same drift |
|---|---|---|---|---|---|
| 0 | -14.15 (1/11) | .23 / .43 | 2.81 | -8.04 (1/11) | +7.08 |
| 1 | +0.24 (8/11) | .57 / .76 | 2.85 | +0.32 (8/11) | +0.43 (7/11) |
| 3 | +1.22 (10/11) | .69 / .86 | 2.90 | +0.34 (10/11) | +0.14 (6/11) |

At drift 3 R1 would hold and R2 nearly. So the failure of R1 lies in a theta taken as fixed, which is what the theorem assumes too. One memory is then somewhat better than separate ones; change and freedom add 0.14 nats, not reliably. The ranks below do not improve.

### Replay: not evidence of gain

What the claims would have said in the lives as lived. Had the rule chosen, the lives would have been others.

Shared, claims at one width, life time in k:

| | v3 | v3_full | v5 | v7 | v8 | v11 | fixedshare | v3_pitchenc | v1 | v1_pitchenc | v4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pitch first on top and above the pay self | 250 | 260 | 315 | 185 | 215 | 130 | - | - | - | - | - |
| pitch on top for good | 235 | 445 | 495 | - | - | 315 | - | - | - | - | - |
| pitch pays (0.9 of the pay self's best) | 290 | 290 | 390 | 200 | 240 | 165 | 895 | never | never | never | never |
| all other wants under the pay self for good | 165 | 440 | - | 310 | 120 | 315 | - | - | 400 | 980 | 875 |

- It would have turned to pitch 15 to 75k steps before pitch paid, in six of seven lives, when pitch had already been moving for long.
- At one width only 0 to 5 of the 33 other wants stand above the pay self on average. At the theorem's beta (7 to 17) 27 to 34 of all 34 do, so with proven widths it gives up almost nothing.

Rank of pitch among the 34, 50k before it pays:

| | v3 | v3_full | v5 | v7 | v8 | v11 | fixedshare |
|---|---|---|---|---|---|---|---|
| shared, one width | 1 | 3 | 2 | 12 | 3 | 4 | 14 |
| shared, mean | 1 | 2 | 1 | 4 | 3 | 2 | 13 |
| pay alone, one width | 3 | 11 | 18 | 8 | 8 | 14 | 17 |
| separate, one width | 6 | 5 | 4 | 18 | 18 | 23 | 16 |
| pay so far | 1 | 1 | 1 | 2 | 5 | 3 | 2 |
| freedom | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 |
| change so far | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

One memory with shared features is better than a memory of pay alone and worse than freedom or change alone. Freedom ties pitch forward with pitch backward; change separates them. That change ranks first was known from `practice_course`, and only pitch has no limits on this body.

### The wall

- **Pay is linear in change** once pitch moves: over blocks of 1k own steps the correlation is .95 to .99 in the lives that pay, and above 20 ranges per 1k steps the slope is 6 to 8 pay per 100 ranges in all seven. Below 20 there are at most a few blocks, so whether the slope is the same before take-off is not measurable. Mean pay there is 0 to 1.
- **The coefficient is learned only from pitch itself.** It stays at 0 within its width until pitch takes off (v3: +0.3 +- 0.4 at 200k, +1.4 +- 0.3 at 240k, pays at 290k). Fitted without pitch's rows, the coefficients of change at the end of a life are between -1.3 and 0, about as wide as the prior: the other 33 wants never show it.
- So change as part of the state makes the present pay linear, not the pay to come. By the reading above, one life is a wall for this memory.
- Fitted directly to the pay to the end on other lives of the same body (after the fact), these features have error 2.30, for pitch 2.10; held has 3.64 and 4.31. Without pitch in those lives 4.21 and 8.96. The linear form can carry it, but only as a prior that already knows what change pays. That is remembering the answer unless the coefficient comes from other bodies or from the reward's form.

### Jumps, luck and the bound, for the record

theta fitted on the whole life, pay per step. `beta` from the theorem at 5% failure; an episode is 1000 steps; jumps are read at each doubling of own practice.

| life | best want or self at the end | eta rms / max | zeta med / max | beta | own-path term, without bias / with | 2 beta widths of jumps | luck | unlucky | root of sum luck^2 |
|---|---|---|---|---|---|---|---|---|---|
| v3 | 11.6 | 0.7 / 2.0 | 1.5 / 6.5 | 11.5 | 74 / 178 | 1029 | 208 | 0.2 | 36 |
| v3_full | 24.1 | 1.7 / 5.2 | 5.1 / 17.7 | 12.1 | 201 / 651 | 2469 | 459 | 6 | 72 |
| v3_pitchenc | 8.9 | 0.3 / 0.8 | 1.6 / 4.6 | 7.4 | 44 / 69 | 158 | 55 | 0 | 14 |
| v5 | 20.8 | 1.6 / 4.4 | 3.5 / 28.0 | 12.2 | 167 / 549 | 2486 | 473 | 1.5 | 72 |
| v7 | 25.2 | 1.1 / 2.9 | 3.9 / 10.1 | 12.4 | 251 / 559 | 1991 | 362 | 19 | 65 |
| v8 | 23.4 | 1.0 / 3.8 | 2.8 / 6.4 | 12.2 | 197 / 470 | 1608 | 336 | 2 | 56 |
| v11 | 43.0 | 1.5 / 5.5 | 6.1 / 14.3 | 11.2 | 890 / 1856 | 3156 | 538 | 37 | 99 |
| fixedshare | 18.3 | 0.7 / 2.3 | 3.2 / 11.3 | 13.5 | 97 / 273 | 2257 | 350 | 7 | 54 |
| v1 | 16.3 | 0.9 / 4.3 | 3.0 / 5.5 | 17.0 | 152 / 418 | 7429 | 940 | 8 | 101 |
| v1_pitchenc | 15.7 | 0.7 / 3.6 | 3.5 / 6.2 | 14.8 | 124 / 339 | 6336 | 882 | 20 | 102 |
| v4 | 14.9 | 0.8 / 2.8 | 3.1 / 11.8 | 15.9 | 116 / 320 | 4164 | 585 | 11 | 81 |

- **The bound is empty.** The largest term is the widths of the jumps, 18 to 460 times the best pay. The own-path term alone is 5 to 21 times it, with bias 8 to 43 times. One jump at the median is worth 0.2 to 1.8 pay per step of the whole life, the largest 2.3 to 21.
- **`life_luck` makes the jump term 3 to 8 times smaller, still 6 to 58 times the best pay.** And its surprises do not have mean zero here: at the theorem's beta 80 to 96% of the jumps lower the claim. Most of that is the write, not the world: reading the state anew sets the clocks back and takes away the width of the growth promised.
  That part alone is 63 to 1245. The rest, the state against its promise, is negative in all lives (-8 to -306): wants got better than promised. Were the surprises of mean zero, chance alone would be of the size of the last column, 1.5 to 7 times the best pay.
- At beta = 1: widths 21 to 438, luck -28 to 130, unlucky 2 to 80.
- With the widths that really came in place of the potential, the own-path term is 4 to 16 pay per step, a quarter to a half of the best pay. So its proof is loose there, by 9 times or more; the jumps' term is not saved by that, since it already uses real widths.

### M: practice until a want pays

Own bare practice from the start until a want's last 1k own steps, and its next 1k, pay more than the pay self over its last 20k steps. In brackets with mixed stretches that this want leads, counted in full.

| | v11 | v7 | v8 | v3_full | v5 | v3 | fixedshare |
|---|---|---|---|---|---|---|---|
| forward pitch, own k steps | 10.6 (23) | 13.2 (26) | 21.1 (41) | 29.7 (62) | 32.3 (67) | 34.0 (69) | 51.3 (99) |
| at life time | 148 | 193 | 234 | 288 | 375 | 288 | 883 |
| without the speed carried over | 12.3 | 13.3 | 27.1 | not by the end | 38.9 | not by the end | not by the end |
| half of the pay self's pay | 6.3 | 6.8 | 10.2 | 13.7 | 11.7 | 19.1 | 13.0 |

- **M is 11 to 51k own steps, median 30k, for the one want that ever did it.** No other want did so lastingly; height up did once for a moment in v11, after pitch paid (4.5k). At 0.9 of the pay self: 9 to 51k, median 23k.
- **The other 367 cases had not after a median of 0.7k steps.** Pitch itself had not in v3_pitchenc, v1, v1_pitchenc and v4 after 2, 7, 6 and 6k, less than in any life where it came. So these say nothing against it.
- Practised over 10k and still not: height up and down, pitch backward (10 to 74k: v3_full, v5, fixedshare, v4), and a few others at 11 to 15k (v1, v1_pitchenc, v4). In fixedshare and v4 those first three had 21 to 74k, about what pitch needed, and that says no. For nearly all other wants nothing is known.
- What this means for a bound: 34 wants at 30k each are 1.0M bare steps. Bare wants got a quarter of the steps in the long lives, so about 4M steps of life, against 1M lived; at v11's 10.6k, 1.4M. In v1 and v1_pitchenc, which spread practice evenly, each want had about 7k after 1M steps.
- M is not a constant of a want. It was reached between 148k and 883k of life with other practice in between, the pay self rises meanwhile, and only lives that gave pitch much practice show it at all. The seven are practice rules of one body and one want.

### Go or no go

No go. What would have to be different:
- The memory needs to know beforehand what change pays. Within a life only the paying want teaches it. From one body that cannot be tested without remembering the answer; it takes a second body, or a coefficient derived from the reward.
- If a linear memory is used for forecasts only: this write, pay and carried-over speed with doublings of own and life time, forgetting of about 3 prior spreads per doubling. The value 3 needs a test on lives not used here. Cost is no matter: 86 coordinates, one rank-one write per stretch; all eleven lives ran in seconds.
- For choosing, freedom for the shortlist and change reached for the pick rank better here and cost nothing. That too is one body on which only pitch has no limits.

**What this allows to say.** One body, one learner seed; the lives share their first 26k steps, and v3, v3_full and v3_pitchenc are nearly one life. Counts over lives are not independent. The features were chosen by someone who had seen these lives, which favours the memory, so its failure to choose is the firmer result. The relived life was not used: it repeats v8's first 100k steps, before anything pays.
An independent reader rederived the memory's updates, the time at which states are read and M; jumps, luck and the bound had no second reader.

### Running it

`memory.py OUT.pkl` runs the lives (needs the claims in `/var/tmp/practice_critic`), then `tables.py OUT.pkl` (forecasts, replay, bound), `after.py OUT.pkl` (forgetting, direct fits, wall) and `moved.py OUT.pkl` (luck, M). Through `mlq`, about a minute each. Jobs: 46959 (run), 46964 (tables), 46965 (luck and M), 46966 (after); 46912, 46915, 46919 before the correction.

# Second part: does the single step teach what change pays?

The memory above lacked the coefficient on change, and only the paying want taught it. It saw one number per stretch. The stream has pay and 17 changes at every step, from the first random one. This is a regression of pay on what happened: no model of moves, no play-outs.

## Written before any of these fits

**Seen by now.** All eleven lives and that pitch pays 6 to 8 per 100 ranges once it rolls. I had looked at the layout of the files, the ranges of the coordinates and the freedom (forward and backward pitch 0.86, height 0.68, all others under 0.06). Not one regression at step level.

**Data.** Three streams, whose random phases are independent of each other: *tape* (plain life, random for 25k, no practice), *past 1* and *past 2* (v8's life relived with two seeds, random for 26k, then practice of 34 wants; pitch had barely begun to move and never paid).
Cut at 26k, 50k, 75k, 100k. To see how often 26k random steps give the right sign I also draw 20 random phases (`practice_critic/claims.py`'s, nothing learned). Own stretches of the eleven lives (pay, 17 changes, speed at the start) for a coefficient learned within each life.
For turns: 25 noisy episodes with the saved policies of v7 and v8 at 100k, 200k and 300k.

**Units.** Pay per step for 100 ranges of change per 1000 steps, as before.

**Regression.** Windows of w = 1, 3, 10, 30, 100 steps without overlap inside an episode; y is mean pay, x the net change of each coordinate over the window. The main one is w = 30.
- *plain*: y on all changes together.
- *fixed start* (main): the same with the state at the start of the window (17 levels, their squares, sine and cosine of pitch) held fixed. So speed that was there before the window explains nothing of the coefficient.
- *alone*: fixed start, one coordinate at a time, so what comes along with it counts.
- *caused*: random phase only, w = 3 and 10. Changes predicted from the uniform random actions of the window alone, first stage fitted on the other half of the episodes. Nothing but acting can cause these.
- *after*: fixed start and speed at the end of the window fixed; pay over the next w steps. And the sum over [0, 4w], to see whether a lunge is paid back.
- *up and down*: |change| added for pitch, so that forward and backward have their own coefficient.

Prior: coefficient 0, spread one standard deviation of pay for one of the change; the write is along P phi (it is the exact Gaussian update). Width: the larger of the memory's own and the one from episodes as units (sandwich). "Beyond" is 2 widths.

**The paid coordinate.** Forward speed is pay up to the cost of acting. A learner sees it: at w = 1 the level of one coordinate explains nearly all of pay. The rule: a coordinate whose level explains over half of the variance of one-step pay is *paid*. Its change is no regressor for the others, since it is the outcome itself, its two wants are not ranked, and the ranks are out of 32. I report its own coefficient and product apart.

**Worth** of want k: coefficient b (fixed start, w = 30, all together, sign of the want) times
- *freedom* f, or
- *change reached* c over its last 1k own steps, from 50k on in the lives, with b from the life's own stretches so far.

With freedom only pitch and height have any room, so the product is first by chance in about one case of four or more. Three streams that agree are weak evidence; the widths carry it.

**Readings.**
- Q1 *The step teaches it*: +pitch beyond 2 widths above 0 at 26k in all three streams and staying so at every later cut; the same sign at three or more of w = 3, 10, 30, 100; same sign in *caused* and *alone*; -pitch negative in *up and down*. Size within a factor of 2 of 6 to 8 is asked for "it is the same coefficient", else only the sign counts.
- Q2 *It ranks*: b f puts +pitch first of 32 in all three streams from 50k on, and in at least 18 of 20 random phases. It *helps against change reached* if b c has a lower mean rank than c alone over the lives at 50k, 75k and 100k.
- Q3 *Traps*: +pitch outside the middle 95% of 200 shuffles (changes of one episode with the pay of another) and of 200 sign flips by episode; *after* not negative beyond 2 widths and the sum over [0, 4w] at least half of the coefficient; within rolling windows of the saved policies the coefficient fitted before 100k predicts pay with slope 0.5 to 2.
- Widths honest: forecast of the next 1k steps' windows from all before, 60 to 76% within 1 and 90 to 98% within 2 widths; coefficients of disjoint 5k blocks scatter by 0.7 to 1.4 of their widths.
- Q4 is run only if +pitch passes the sign part of Q1. The forecast comparison again, with b as prior mean, rest unchanged: *growing* (main), the coefficient of a doubling of own practice on change, since a want whose change grows with its practice gains b c per doubling; *level*, the coefficient of change itself. It helps if it beats the shared memory by 0.1 nats to the end in 8 of 11 lives and ranks pitch at one width at least as high as before in all seven, 100k and 50k before it pays.
- *Yes to the third source* needs Q1, Q2 and Q3. If the sign holds and the size or the turns fail: it gives a direction, not a coefficient. If the sign fails: no.

**Guess.** The size at 26k is far below 6 to 8. A body that lunges stays where it is; one that rolls goes on. The sign I would put at 60% positive. If positive it ranks first, because freedom has done the work already.

A success here is a hypothesis for the next life, not a confirmation: these lives have been seen.

## Results of the second part

**By the readings written beforehand: no.** The coefficient is there in the random phase and is lost, then reversed, once the learner runs. **What is left is a hypothesis for the next life:** taken from the random phase alone and frozen, it names forward pitch before any practice, with the right sign and about half the size.

| reading | came | |
|---|---|---|
| Q1 +pitch beyond 2 widths at 26k, all three streams | +4.1 (0.3), +3.6 (0.4), +3.7 (0.3); also in 20 of 20 random phases | holds |
| Q1 stays so at 50k, 75k, 100k | beyond only in the tape at 50k; at 100k -0.2 (0.9), -2.3 (0.6), -2.6 (0.8) | **fails** |
| Q1 same sign over windows, at 26k | above 0 at every w from 1 to 100, in all three | holds |
| Q1 *alone*; -pitch negative, at 26k | +3.4 to +4.0; -2.0 (0.9), -4.3 (0.7), -4.6 (0.8) | holds |
| Q1 *caused* by the actions | w 3: pitch alone -0.9 to -1.1, beyond 2 widths; the rest is noise | **fails** |
| Q1 size, factor 2 of 6 to 8 | 3.6 to 4.1 at w 30 (20 phases: 3.8); 5.6 at w 100 | holds, at the edge |
| Q2 b f, first in 18 of 20 random phases | 20 of 20 | holds |
| Q2 b f, first in all three streams from 50k on | first at 50k in all three; last at 75k in two, at 100k in all | **fails** |
| Q2 b c, b from the life's own stretches, against c alone | mean rank 29 to 31 against 5 to 8 | **fails** |
| Q3 nulls at 26k | real +3.7 to +4.0; shuffled within -1.0 to +1.2, flipped within -2.3 to +2.3 | holds |
| Q3 not paid back, at 26k | next window +0.2 to +0.4; sum to 4w 4.0 to 5.1 | holds |
| Q3 turns foreseen by the fit at 100k | slope -3.8 to 0.1 for the two pasts, up to -40 for the tape | **fails** |
| widths, 26k: forecast | 58 to 71% / 92 to 97% within 1 / 2 | nearly |
| widths, 26k: 5k blocks | pitch scatters by 1.4, 1.4, 1.8 widths; over the 20 phases by 1.06 | somewhat narrow within a life |
| widths, 30 to 100k: forecast | 59 to 63% / 83 to 88% | too narrow |

The tape's random phase is, step for step, the one all eleven lives share (seed 1). The two pasts use the same random actions as random phases 1 and 2 but soon differ in states, so "three streams" is less than three. The 20 seeds are the better evidence: mean +3.78, scatter 0.35, mean width 0.33.

**1. When.** One random phase of 26k is enough at every window (at w = 30 it is 12 widths). Of all 16 unpaid coordinates pitch has the largest coefficient in 20 of 20 phases, so b alone, without freedom, already puts +pitch first. Height is second at about a tenth (+0.4, beyond its width in 5 of 20).

**2. Ranks.** Freedom alone ties +pitch with -pitch; b f breaks the tie the right way in 20 of 20. That needs no own practice at all, while the change reached has nothing to say before practice.
Once wants are practised, b adds little to freedom. After the fact, with b0 = the lives' own random phase, frozen (mean rank of +pitch of 32, times first):

| life time | change c | f c | b0 c | sign of b0 x f c |
|---|---|---|---|---|
| 50k | 5.3 (0 of 11) | 1.4 (10) | 1.5 (10) | 1.2 (10) |
| 75k | 7.2 (1 of 11) | 1.7 (8) | 1.4 (10) | 1.3 (10) |
| 100k | 7.7 (4 of 10) | 2.3 (7) | 2.0 (8) | 1.5 (8) |
| 150k | 1.2 (9 of 10) | 1.0 (10) | 1.0 (10) | 1.0 (10) |

So b0 is worth its sign, in the first 26k to 100k steps. All of this is about one want.

*The paid coordinate* is speed by the rule (85% of one-step pay; next 8 to 9%). Its own coefficient is +2.0 to 2.8 at 26k and +7 at 100k: a rise of speed within a window is pay by construction. It has no room, freedom 0.02 to 0.04, so its b f is 0.05 to 0.08 against 3.0 to 3.6 for +pitch. By b0 c it would stand above +pitch in 2 of 11 lives at 50k and in 1 of 10 at 100k, from passing changes of speed. It has to stay apart, or be multiplied by freedom.

**3. Traps.**
- *Common cause.* In the simulator, start state and actions decide the window. After the fact, on 520k random steps, I took from pay and changes what a network foretells from the start state. What the actions then cause is +3.4 (0.1) at w = 30 and +5.5 (0.2) at w = 100. Speed that was there before is not the reason.
- *Short windows mislead.* Over 1 to 3 steps, an action that pitches forward pushes the body back: -0.6 to -0.9 (0.04) for pitch alone. With the actions times the start state as instruments the sign turns at w = 10 (+0.3 (0.1) alone, +1.3 (0.2) with the others). Use 30 steps or more.
- *Not settled:* the same actions may push forward and pitch forward. The regression says they come together under random acting, not that pitching carries the body.
- *Lunges and turns.* Random acting never holds more than 8 ranges per 1k steps over 100 steps; rolls reach 100 to 300. With b0 the pay of the saved policies' turning windows is foreseen as 7.6 for 13.1 (v7 200k), 12.1 for 22.3 (v7 300k), 10.4 for 20.1 (v8 300k): slopes 1.7 to 2.1. In v8 at 200k (4.3 for 6.3) faster turns do not pay more, slope 0. So the size is about half and the straight line does not always hold.
- *Why it turns over.* From 26k on a window in which the runner pitches forward is a stumble. The coefficient is -4 to -13 where a window starts at over 3 per step. But it is not +3.8 at low speed either (-3.4 to +0.6), so holding speed fixed does not save it. It depends on who acts. The lives' own stretches give -3 to -27 in 31 of 32 readings up to 100k, and still below 0 in six of seven lives 20k before pitch pays: **a learner that keeps updating this coefficient from its own stream is told that the paying want costs.**

**4. As prior mean (after the fact).** Q1's sign part failed, so by the plan this should not have run. I ran it with b0, frozen at 26k, which a learner would have before practice. To the end, against the same memory without it:

| | 34 wants | pitch | error, pitch | rank of +pitch at one width, 100k / 50k before it pays (v3, v3_full, v5, v7, v8, v11, fixedshare) |
|---|---|---|---|---|
| no prior | - | - | 2.81, 3.64 | 19 12 3 33 10 4 15 / 1 3 2 12 3 5 16 |
| growing | +1.12 nats (8 of 11) | +2.96 (7 of 11) | 2.63, 3.14 | 3 7 1 32 2 4 4 / 1 1 1 2 1 1 14 |
| level | +0.39 (8 of 11) | +0.24 (7 of 11) | 2.77, 3.62 | 12 11 3 33 7 4 15 / 1 3 2 4 2 2 16 |
| no prior, drift 3 | - | - | 2.90, 3.73 | 34 31 1 33 17 5 15 / 3 21 4 18 6 20 18 |
| growing, drift 3 | +0.04 (9 of 11) | +0.13 (9 of 11) | 2.77, 3.30 | 20 22 1 32 3 4 4 / 2 2 1 3 1 2 17 |

- *Growing* meets both parts of the reading written for it. The pay to come is nearer to linear with it, and pitch comes first 50k before it pays in five of seven lives instead of one.
- It still loses to the value held without forgetting (-13.0 nats, 1 of 11), and its widths to the end stay at 23% / 44%. With forgetting the gain in nats all but vanishes.
- Change reached alone is first in seven of seven at 50k before. So the memory with this prior still does not choose better than change and freedom, and the no go for it stands.

**What to take to the next life.** From random steps only, windows of 30 to 100 steps, start state held fixed: b of every unpaid coordinate, then frozen. Rank wants by b f before any practice; that is where it says something nothing else does. Prediction: +pitch first at 26k. Then f c, or its sign with f c.
Not to take: its size as a promise of pay, updates of it from the later stream, or windows under 10 steps.

**What this allows to say.** One body and one reward. The lives had been seen, and freezing at 26k, b0 and the numbers of part 4 were chosen after the plan's version failed; only the 26k rows of Q1 to Q3 are as planned. The 20 seeds vary the noise, not the body: 20 of 20 says that this body shows it reliably, not that bodies do. No second reader has checked this part; I recomputed the main coefficient by a separate plain least squares (+4.0 against +4.1).

Run `streams.py STREAMS.pkl`, `steps.py STREAMS.pkl OUT.pkl`, `steps_after.py STREAMS.pkl OUT_OF_MEMORY.pkl`, `steps_ranks.py STREAMS.pkl`. Jobs 46978, 46981, 46986, 46989.
