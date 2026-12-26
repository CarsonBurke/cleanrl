# One rule for a whole life: td7_one_rule_v1

Written before the first run. HalfCheetah-v4, seed 1, 500 episodes, standard physics. Rule and memory: `Memory` and `Rule` in `cleanrl/td7/one_rule/td7_one_rule_v1.py` (the same text in `rule.py`, for `rule_check.py`).

**Goal `z`.** A direction `u` (unit, 18 numbers: pay, change of each sensor), which is what the networks take, and how far the learner has gone in it. `S` sums `u u'` over the episodes lived, so `n = u'Su` episodes have gone into *any* goal. Random acting counts as practice of no goal more than another: `S = 26/18 I`.
**Become `z`:** `z = sqrt(n) u`. Pay of the pay self over root practice is about level in recorded lives (1,000 to 1,500 from 14 to 220 episodes, `look.py`), so a linear memory of `z` can foretell a course and not only a level.
**Time to get there:** by this definition, episodes. Nothing to learn.
**phi = z, y = pay of the episode** above random acting. Sensors decide nothing; what each episode felt is logged.
**Memory.** One row per episode, then `P += q I`, never reset. Prior size and `q` from its own past forecasts, level of doubt from its last 100 errors (`memory_honesty`, write W).
**Value.** The index `m(u)`: the largest sure pay per episode that `b` more episodes for `u`, followed by the better of `m` and what `u` then pays, is worth giving up for the rest of the life. `E max` in closed form, bisection in `m`, all `b` up to the end.
**Argmax.** Random ascent on the sphere from 548 goals, 24 rounds; decided anew after every episode. Before any goal was lived all tie, and pay is taken.
**The best self so far** is a goal with `b = 0`: frozen weights, worth the mean pay of its own episodes. It is left if it pays less than it did at first. While it lives nothing is trained.

## By hand
| what | why the rule can't give it |
|---|---|
| root of practice | no course is seen before it is lived. Read off this body's pay self (one body, seed 1), not off a movement |
| half of the batches on the goal lived now, half on goals lived before | the rule prices episodes; updates cost none |
| grids for prior and `q`, last 100 errors | taken over from `memory_honesty` |
| 26 random episodes, two updates per step, all network settings | the control's |

No floor, no share, no phase, no hold, no `beta`. Knowledge of which movement pays is in none of them. But pitch is the only sensor without a stop, so a mixture that holds a little of it is mostly a goal about pitch: the choice of sensors as goals favours it, as in v3 to v11.

## Checks on the CPU (`rule_check.py`, a made-up body with one hidden movement that pays as pitch did)
Tried and dropped before this version:
- *Optimism `mean + beta widths` times episodes left, one row per commitment* (`rule_payonly.py`): 62 to 71 choices per life, always pay with a changing tilt, hidden movement never lived in 12 of 12 lives, 65 to 73% of the pay of running only.
- *Two reads, practice to movement and movement to pay, with windows as rows*: stays with bare pay for ever, or loses 1 to 7%. What random acting shows of the body is a thirtieth of what practice can make of it, so the width never reaches that far.
- *The index* (job 47201, 6 lives): 26 to 47 turns of the goal beyond 25 degrees, nearly all early, 43 to 58 episodes lived by a saved self, 62 to 69% of forecasts within one width. **The hidden movement is found in 0 of 6 lives, and life pay is 79 to 85% of running only.** So the check predicts that it loses to the control. It is run all the same: the made-up body knows nothing of what practice of mixtures does to real networks, and that is the open question.

## Predictions
| | guess |
|---|---|
| goals tried in the first 30 episodes after random acting | most of the 17 directions, a few episodes each |
| forecasts within one width | 55 to 80% |
| life pay at 100k / 300k / 500k | 0.4M / 2.8M / 5.6M (control v2: 0.62M / 3.50M / 6.85M) |
| lives by the roll by 300k | chance .15. The memory is linear, and what practice of a movement pays bends upwards only after 15 to 20 own episodes |
| dithers (goal turns by more than 25 degrees in over half of the episodes) before 100k | chance .5 |

## What makes me drop it
- **100k:** life pay under half of the control's, *and* forecasts worse than the last pay of the same goal's neighbourhood (squared error above that of holding the last episode's pay). Then the memory knows nothing and the choice is noise.
- **100k:** over half of the episodes from 60k to 100k turn the goal by more than 25 degrees. Then the index doesn't commit. Said, not mended.
- **300k:** life pay under 3.0M (15% behind) and best self under the control's 17.3k. The rule is then worse than no rule on both counts.
- **Good enough to go on:** at 300k best self above 20k over 100 unbroken episodes, or life pay level with the control's.
One run each. Milestones of like runs differ by a factor of 1.7, so a lead or lag under 0.6M at 500k is undecided.

# Next rule, on paper only: spend evenly

Written after v1 had ended. `L` = sum over practised episodes of (pay of the best self less what the episode paid, not below 0) `z z'`; next goal = the direction with the smallest `z'Lz`; half of the life goes to practice, as in v11 (the one number set by hand). **Not run: `spend_check.py` says it can't build a movement** (200 lives of the made-up body per line, felt sizes as logged in v1; no change at a fifth of that size).

| goals from | a goal is kept | goals | own episodes of the hidden movement at 240k (best tenth) | at 500k | outpays running by 500k |
|---|---|---|---|---|---|
| pay and sensors | one episode | 237 | 2.9 (4) | 6.5 (8) | 0% |
| | until as much was spent on it as on the most expensive direction | 5 | 0.4 (8) | 0.6 (13) | 0% |
| | until as much was spent on it as on all goals before | 4 | 0.5 (8) | 0.9 (11) | 0% |
| sensors only | one episode | 237 | 3.1 (4) | 6.9 (8) | 0% |
| | as the most expensive | 180 | 3.1 (4) | 7.0 (9) | 0% |
| | as all before | 12 | 2.3 (8) | 5.0 (17) | 1% |

v11 had given forward pitch 3.4 own episodes by 100k, 16 by 150k and 47 by 240k (steps times its squared share of the goal).

- **Does the direction change every episode?** Yes, once each has had its turn. "Until it has caught up" cures that for one round only: from then on all are level and it changes every episode or few again. Only "as much as all before" keeps committing (stays double), and then a life holds a dozen goals, with nothing that says which of them deserves the long stay.
- **With pay among the coordinates the rule has a hole:** a goal the networks answer by running costs nothing, so nothing is ever booked on it and it stays the cheapest for ever. v1 shows that such goals are common: from a pay part of about .2 up they ran and paid what the pay self paid.
- **The sign is free:** `z'Lz` is the same for `z` and `-z`.
- **What v11 has and this rule doesn't: it looks at whether the goal moves.** Its belief about the change reached took forward pitch from 15% of practice before 100k to 67% and 88% after. Spending is blind to that, and charges a movement most while it is being built.

# v2, "outrun your own past": criteria, written before the replay and the body were run

`x` = change of each sensor over an episode, in units of its root mean square over a random episode. `L = I + sum x x'` over the life. One memory, a row per episode, `(z+, z-) -> (x, pay)`, `P += q I`. Next goal: largest `E log(1 + x' L^-1 x) / E max(best pay - pay, 0)`. Half of life is practice, as v11.
`E log` is taken as the log of the expectation: `log(1 + m' L^-1 m + tr(L^-1 V))`, `V` the forecast variance of `x`, noise included.

**On paper, before any number.** If a movement grows like `n^a` with own practice, its past is `sum = n^(2a+1) / (2a+1)` and its gain is about `(2a+1) / n`. One with a stop has `1 / n`. So growth does *not* keep the gain up: with `a` = 1/2 it is worth a factor 2, and only exponential growth holds it. Settled, the rule gives each goal practice in proportion to `(2a+1) / loss`. I expect it to spread, but for the take-off itself, when `x` jumps from 1 to 100 within a few episodes.

**Known already:** forward pitch took off and paid in v5, v7, v8, v11, and when. So a pass is weak evidence, a fail is strong.

**Replay** (`grow_replay.py`; v5, v7, v8, v11, each up to where forward pitch paid as much as running: 370k, 190k, 230k, 150k; the memory gets what was lived, not what the rule would have lived). Passes if, in at least 3 of the 4 lives, among the 34 signed bare goals
1. forward pitch is first at some point before it was sustained in that life (256k, 157k, 165k, 114k), and
2. it is first at half or more of the choices from there to the point where it paid.
Also shown: what else comes first, and whether over the whole continuum a goal that is answered by running beats it (forecast pay above 90% of the best).

**Made-up body** (`grow_body.py`): running; six movements with a stop; one that grows and never pays; one that grows and pays as pitch did; the rest dead; names and signs shuffled. Passes if the paying one outpays running by 240k in at least half of the lives, and if with the useless one alone life pay is at least 90% of that with neither.

Launch only if both pass.

**Outcome: the replay fails in 4 of 4 lives, so no run.** Forward pitch is never first at any choice (median rank 28 to 34 of 34). `grow_body.py` was not written, since the replay failed first.
Splitting the gain (after the fact) shows why: the doubt part `tr(L^-1 V)` decides the ranking, and it is largest for what was least tried. On the mean part alone forward pitch is first among the bare goals in .42 to .55 of choices before it was sustained and .80 to 1.00 after. That is not a pass: it was looked at after the failure, that memory forecasts about nothing for what it never tried, and over the whole continuum goals with a pay part of .85 to .97 still beat forward pitch by 1.4 to 3.3 times.

# v2, v11's belief with the rule of least price: written before any price was computed

**The rule.** Every episode, live the skill of least price. Skills: the 34 signed bare goals and the pay self. Price = least expected loss per episode over a stretch that may stop on what it sees and then lives by the best saved state (`keptPrice`, `BamdpPrice.lean`), `N` = episodes left, discount `N / (N + 1)`. Losses are compared between skills only, so I compute the same thing in pay: `index` = the largest sure pay that the stretch is worth giving up; least price = largest index. It replaces v11's half of life for pay, half of practice on the ray and shares by E[value+].

**What the belief gives** (`cleanrl/td7/one_rule/price.py`; v11's fits, priors and draws, 2048 draws for 256). Per goal and draw: pay per episode after `n` more own practices. v11 let the clock run at a quarter of life; here a practised goal has all of it. Each draw is one of three kinds, with v11's chances:
- sustained: v11's course, level now times growth;
- free but not begun (`later`): starts after a wait `T` with chance `n / (n + own)` of being over, v11's own form, then v11's course of a goal nobody has practised;
- confined: pay stays where it is now.

The pay self goes through the same fit with pay as its coordinate, so it is expected to grow too. v11 held it flat.

**Stopping.** Looks after 1, 2, 4, ... practices up to 2 `N`. At a look the agent sees pay and movement of a stretch with the belief's noise. It stops when a quadratic regression of what is still to come on (pay, movement, best saved) says so. Fitted on half the draws, valued on the other half.

**Approximated:** looks at doublings instead of every episode (so a dead goal costs up to twice the practice needed to see it; prices too high, never too low, but for sampling error); regression instead of the exact posterior; saved pay = its expected value given what was seen; powers extrapolated to the end of life; goals independent.

**Set by hand, new:** doublings, 2048 draws, the quadratic. None is a share. Everything in v11's belief is inherited, among it the `later` form and the one episode of head start.

**Known already:** that forward pitch paid, when, and that `free`, read from random acting, is largest for the two pitch goals (.86; x .68; the rest under .07). A fail is again stronger evidence than a pass. An earlier price rule with another belief (`practice_price/RESULTS.md`) left forward pitch too early in 18 of 24 cases.

**Replay criteria** (`price_replay.py`; v5, v7, v8, v11).
- *A, recorded belief.* What has the least price at each recorded choice. In at least 3 of 4 lives: forward pitch is first at some choice before it was sustained (256, 157, 165, 114k), and among the 34 goals and pay it is first at half or more of the choices from there to where it paid (370, 190, 230, 150k).
- *B, the rule's own life.* The rule chooses; it gets the next recorded episode of the chosen goal, on that goal's own clock (kept flat when the record is over). In at least 3 of 4 lives: forward pitch gets the own practice it had when it paid (32, 13, 20, 11 episodes) before the recorded life got there, and the 33 others get no more than they got by then (57, 29, 34, 21).
- Reported beside: practice of each other goal before it is left, share of pay, and the forecast of the next stretch against what came, by time since the goal was last practised (is one episode of head start enough?).

**Forecast.** A passes .35, B passes .3, both .25. Likeliest failure: pitch is tried early because it is free, then left at 3 to 8 own episodes, while its pay is still far below running. Pay gets under a fifth of the first 100 episodes (.6), since everything promises more than an untrained pay self.

**Made-up body** (`price_body.py`, only if A and B pass): pay grows as the root of its own practice; of 34 goals one grows and pays as pitch did, one grows and never pays, six stop, the rest are dead. Passes if the paying one outpays running by 240k in at least half of the lives, and if life pay with the useless one alone is at least 90% of that with neither.

**Run** (only if all pass): written before launch.

**Outcome (jobs 47268 to 47271, 47283 to 47302, 47308): A passes in 4 of 4 lives, B fails in 4 of 4. No made-up body, no run.** In B forward pitch gets its practice earlier than in the recorded life (at 155, 87, 112, 76k), but the 33 others get 87, 39, 59, 33 episodes first, over the limit of 57, 29, 34, 21. The pay self gets 7 to 11.
- *Added after the first result:* giving goals other than +1 no episode from later than the present (generous to +1): others 134, 95, 80, 74. Horizon 400: +1 arrives in 2 of 4 lives, others 65 and 22 (limits 57, 21). Horizon 100: arrives only in v11 (65k, others 21), the one pass.
- *The belief* (`belief_check.py`): too slow. Practices needed, predicted / actual, to pay nine tenths of the pay self: median 62 by half of the draws, 16 by the mean course; under 8 own practices mostly never. A growth power of at most 1 can't make a take-off. Pay of goals that stalled is forecast too low as well (95% of cases above the interval 10 practices ahead).
- *The price* hangs on the other end of the belief: pay grows as (n^h)^p without a ceiling, so half of what the first goal promises above the pay self comes from .05 to .35% of the draws until pitch is sustained. Indices are 1e5 to 1e8 where 1e4 is lived. Two sets of draws name the same first goal in .42 to .69 of choices.

# v3, the same price rule on a belief written without these lives: criteria, written before I read the class or its results

What I was told of it, nothing more: pay rests, then jumps at a constant rate per unit of ln(own practice); it reads movement in the skill's own direction and pay, one row per episode; it is to learn within the life the share of skills that ever change, the share of those that ever pay, and how far practice of one skill practises the others. I send its author nothing about these lives and change nothing in it. The price rule stays: looks at doublings, discount `N / (N + 1)`, all episodes left.

**Replay** (v5, v7, v8, v11). Passes only if all three hold.
- *A, recorded belief*, in at least 3 of 4 lives: forward pitch has the least price at some choice before it was sustained (256, 157, 165, 114k), and at half or more of the choices from there to where it paid (370, 190, 230, 150k).
- *B, the rule's own life*, in at least 3 of 4: forward pitch gets the own practice it had when it paid (32, 13, 20, 11 episodes) before the recorded life got there, and the 33 others get no more than 57, 29, 34, 21 episodes by then. Same clocks as before; the variant without later episodes is reported beside it and doesn't decide.
- *C, the ranking doesn't hang on the draws*: over the choices of A in the four lives together, two independent sets of draws name the same first skill in at least 95%. The number of draws is set by this and by nothing else, before A and B are read. If no affordable number does it, C fails and I give the cost per episode end.

**Reported, not deciding:** share of choices with the pay self first, episodes per other goal before it is left, the simplest rule beside it, and the arithmetic floor on the others below. If the floor is above a limit, that is said; the limits stay.

**What the replay cannot show.**
- B answers early choices with later episodes: a goal's second practice may come from 300k, when the shared networks were better. So its pay is too high early, a goal can look alive that wasn't, and life pay in B is not a result. The variant without later episodes repeats old ones instead, so there nothing but pitch and pay can progress.
- Own practice there came with half of life on pay and practice on the rays; the rule would live neither. Whether pitch takes off at the same own practice is assumed.
- Rows are made of stretches of about 100 steps entered from other selves, not whole episodes from a reset. Their pay carries the speed of the self before, and net movements of many short stretches add up like a walk.
- How far practice of one skill helps the others is seen only under v11's own mixture.
- Three facts are known to me and not to the belief's author: which goal paid, when, and what the last belief got wrong.

**Made-up body**: as for v2 above, only if the replay passes. **Forecast**, not having seen the class: A .5, B .15, C .6.

**The floor on the others** (`floor.py`, job 47342; arithmetic, after the criteria above, before the class was run on any life). A goal stands out when 1000 of its steps beat 99.9% of such episodes put together from other goals with under one own practice, and again in the next 1000. If all 34 start alike, pitch is equally likely to be at any place in the order, and whoever is before it has had as many practices as it needs, `m`. So any rule spends 16.5 `m` on average.

| life | limit | pay only: `m`, mean, chance within the limit | pay and movement |
|---|---|---|---|
| v5 | 57 | 12, 198, .15 | 4, 66, .44 |
| v7 | 29 | 6, 99, .15 | 2, 33, .44 |
| v8 | 34 | 5, 82, .21 | 3, 50, .35 |
| v11 | 21 | 5, 82, .15 | 2, 33, .32 |

**The mean floor is above the limit in all four lives, for both.** Within it in 3 of 4 lives, if the orders were independent: at most .02 and .17 (.05 and .22 at 99%). At 99% instead of 99.9% the means are 82, 82, 66, 50 and 66, 33, 33, 33. The limits stay as they are.
The floor counts practice of others as no help to pitch, beyond what the recorded lives already hold.

**Draws.** The price code now takes any belief with `skills`, `later`, `noise`; for v11's the indices are as before to 2e-6. v11's belief: same first skill in .66 (2,048) and .71 (16,384 draws) of 32 choices. The new law as it stood (pay only), in 8 states made up by hand: .83 and 1.00.

## Change of the gate for v3, made on the floor alone and before the new belief was run on any life

The limits on the 33 others in B can't be met by evidence alone, so failing them says nothing about a belief. They were what v11 spent with a hint from random acting that the new belief isn't given. This loosens the test after v2 failed it, so v2's fail stays a fail, and a run of v3 can't be called one that passed the first criteria.

- **Deciding before the run:** A and C as written, and the made-up body.
- **B is reported, not deciding.** Its forecast stands (.15 against the old limits). Beside it: the others' episodes against the mean floor with pay and movement (66, 33, 50, 33). Its bias from later episodes is as large as what it should measure, and a real run costs about 17 minutes.
- **The run decides.** Seed 1, 500k steps, against v11 (job and score already recorded) and the control v2: clean standard score at 200k, pay over the whole life. What makes me drop it is written before launch and covers the whole run.
- If the run fails, the belief isn't adjusted to these lives and tried again. The reason is looked for first.

## v3 made ready: price, body, trainer, and what makes me drop the run. Written before the final belief was run on a life or in the body

**The price is solved on the law's own grid** (`exact_price.py`), without draws or regression. Same looks, discount and horizon. A skill is dead, live and not yet started, or started with its movement and its pay at levels of their own.
- Two steps. A stopping rule is solved for backwards; it acts on what is seen: at rest and never moved, at rest but has moved or paid, paying at a level, fallen; and the best level so far. Then what this rule is worth is computed forwards with nothing forgotten: that is the index. The level solved for in the first step alone promises too much, by up to 1/8 for skills that matter and up to 1/4 for written-off ones, because it averages over courses the rule would have left.
- Simplified: a look shows the level itself, without noise.
- Check (`exact_check.py`, job 47429; 8 states made by hand, 37 skills, 800,000 lives of the law for each of the three kinds of skill): lives that follow the rule are worth the index. The misses average -.14 standard errors with an sd of 1.14; for nearly written-off skills that is within 1 or 2%. "Up to 4 times too high for written-off skills", as this section said before, came from the check: jackpots too rare for plain draws, and a wrong row for skills that had gone back to rest.
- About .2 s per choice, 1.0 GB held, the same after 60 choices (job 47435). **C holds by construction**: nothing is drawn, except which of several skills with equal histories goes first.
- **The regression it replaces was wrong where it mattered.** In the same kind of states it put skills that rarely pay 4 to 8 times too low. v2's replay used it, so v2's prices for untried and silent goals were probably too low as well. v2's A and B haven't been computed again; its fail stays as it is.
- Ties are broken at random by the seed. In list order forward pitch would come second among 34 equals, a hint. In A a goal among `n` equals counts `1/n`, and is first "at some choice" only when it is first alone.

**The rule** (`least_price.py`; the same code in replay, body and both trainers). A saved state is what lived an episode of practice. Its level is the belief's posterior after that episode; episodes it is lived again go through the belief's own likelihood and count as no practice.

**Movement** is told less its mean in random acting, in spreads of the 26 random episodes, as pay is. In A whole episodes are put together from stretches, so a joint pushed to its stop in every stretch seems to travel far. That favours goals that never pay over untried ones, against passing. A with pay alone is reported beside it.

**Made-up body** (`price_body.py`), what the criteria above left open: judged on lives with seeds 0 to 11, of 1,000 episodes, lived to 500. "Outpays running" = at 240k the paying goal pays more than running would after being practised from the start (16.8k, 40 own episodes), not only more than the running that was practised. The second part is total life pay to 500k over the same 12 seeds.

To see that the code runs I lived one life with the class as it stood on 25 December, 13:18, unfinished, seed 99, useless goal only (job 47377): 427 episodes of running, 1 of the useless goal, 46 of the others, 6.64M against 7.79M for running only. Nothing was changed after it.

**Trainer** (`td7_one_rule_v3.py`). Networks, losses and schedule are v11's. **Set by hand, and not from the rule:** what a practice trains on. v11 drew the goals of a batch by its shares; here the only goal is the present one: half pay, a quarter the bare goal, a quarter between. When the pay skill is practised all of it is pay. Goals not practised get no training and may fade, which the belief doesn't know.

Changed after a review, before any run of it:
- The training that belongs to a practice comes before it is lived, on its goal. Every practice to 500k has one burst (474 if no saved state is lived again and no episode breaks), as many as v11.
- A broken episode is told to the belief as unpractised pay. 0 is more than that, so a break looked like a success. In life pay it still counts 0.
- Everything but the training is in `least_price.OneRule`, which holds no networks. The stacked trainer uses it too.
- `read_v3.py` computes `L` and `S` as defined below, and the comparison in the last section.

**What makes me drop it.** Two numbers, each over what it names and nothing shorter:
- `L`, life pay from step 0 to 500k. A broken episode counts 0, one above 26k counts 26k. **v11 6.75M, control 6.85M, v1 6.31M.** (Uncapped v11 has 7.91M; 104 of its episodes were above 26k.)
- `S`, standard score at 200k of the saved state the rule itself holds best then: 200 episodes without noise, broken ones and those above 26k counted as 0. **v11 21,655, control 14,155** (their pay selves, none broken).

| | reading |
|---|---|
| `L` under 6.25M | **dropped**, whatever `S` is |
| `S` under 14,155 and `L` under 7.45M | **dropped**: no gain anywhere |
| `L` from 7.45M | better than both over a life |
| `S` from 21,655 and `L` from 6.25M | as good as v11 without its shares and hint |
| anything else | undecided; one seed, and .6M is within the luck of a run |

Stopped early only if it is ill (NaN, stalled), or if 26k in every episode left could no longer bring `L` to 6.25M. No other look before 500k decides anything.

**Reported beside, to find the reason, not to change the verdict:** practice of the pay skill; goals tried and in which order; pay less the belief's forecast; the pay self in evaluation against what the rule believes of pay (if practice of a goal lifts the pay self, the rule only learns it by living pay); goals taken up again against the level they were left at.

**Forecast:** `L` under 6.25M .6, from 7.45M .1; `S` from 21,655 .15.

## Change of the comparison for v3, made before any run of it: arms side by side

The limits above set one run of v3 against one recorded run each of v11 and the control. v11 alone gave 10.40, 8.76 and 7.96M in summed pay to 500k (8.93, 8.05, 7.36M with episodes capped at 26k, before broken ones are counted as 0) in three runs at seed 1 that differ in the random numbers of the batches (jobs 47307, 47350 and the recorded run; the last from the old trainer). Eight control runs to 200k differ by 3 to 4% (sd). So .6M is within v11's luck, and v11's 21,655 at 200k is one draw too.

- **One job, ten arms of the stacked trainer, all seed 1:** four of v3, three of v11, three of the control. This is one run in time, about 25 minutes, and not a sweep over seeds.
- `L` and `S` as defined above, for each arm. All ten values are reported.
- **v3 is better over a life** if its mean `L` is above both other means, with p at most .1 by permutation against each (at most 3 of the 35 splits). **As good as v11** if its mean `L` is no more than 5% below v11's and its mean `S` is not below v11's.
- **Dropped** if its mean `L` is below the control's and its mean `S` is not above it. Otherwise undecided, and said so.
- The old limits no longer decide. Forecasts stand: worse than the control in `L` .6.

## v3's gate with the frozen belief: forecast, written before the first result

One pass. `common_belief.py` a4815c95, `practice_law.py` 69e224ec, `exact_price.py` 83d26861, `least_price.py` 5fa95ce2, `price_replay_v3.py` bd3f1c84, `price_body.py` d890b31b; every job checks these before it starts and stops if one differs. A failed A fails the gate. The body is run whatever A says, as asked, though the criteria above would have skipped it then.

I had read the author's RESULTS: late starters are dropped after about 5 silent practices, the gain of skills together is forecast 2 to 7 times too high, that of a lone payer 2 to 4 times too low.

| | chance to pass |
|---|---|
| A, 3 of 4 lives | .35 |
| body part 1, the paying goal outpays running by 240k in half of the lives | .15 |
| body part 2, the useless goal costs at most a tenth | .85 |
| C, the same choices with other draws | .99 |
| the whole gate | .08 |
| B, against the old limits, reported only | .15, as before |

Likeliest failure in the body: most goals are left after one or two silent practices, the paying one among them, since it shows movement from about the third and pay from the fifth; the dead ones before it lower what is expected of the rest. Likeliest failure in A: movement without pay for 4 to 8 practices reads as a goal that never pays, so pitch falls behind running before its pay starts.

**Order of equal skills in the ten arms** (written before the gate has a result). Before any practice all skills tie, and with seed 1 the four v3 arms drew the same order. Each now has its own `tie_seed` (201 to 204); bodies, networks and policy noise stay at seed 1. `score.py` leaves broken and capped episodes out, so `S` is read with `read_v3.py`'s definition, where they count 0.

### Stopped before the end

Stopped by the coordinator, because the approach is being left and the forecast to pass was .08. There is no verdict on the gate as a whole. What has results:

- **A: 0 of 4 lives, 3 needed** (jobs 47456 to 47459). Forward pitch is first at .00, .00, .00 and .03 of the choices between being sustained and paying; it is never first alone before it was sustained, but for one choice in v11 (110k). Told pay only (47460 to 47463): the same, 0 of 4.
- **B, reported:** forward pitch doesn't reach its count of own practice in any life; the others get 465 to 470 of 474 episodes, the pay skill 2 to 7, no saved state is lived again.
- **Made-up body, 16 of 36 lives** (47464 to 47479): the paying goal outpays running by 240k in 4 of 6 lives (bar one half; its own practice 105, 101, 2, 118, 33, 113). Life pay 11.6M there, against 7.79M for running only. The useless goal costs nothing: 1.00 of life pay without it, 5 lives (bar .90). Without a paying goal life pay is 6.0M, 22% under running only.
- **C:** job cancelled, not confirmed.

**Why A came out so** (job 47506, forecasts of the belief as recorded). My forecast named another reason, and that was wrong: pitch isn't taken for a goal that never pays. The first whole episode of nearly every practised goal in these lives already pays 5 to 84 spreads above random acting, because the networks are shared, half of a batch is pay, and stretches are entered at the speed of the self before. So the belief finds that .83 to .93 of all skills are live and that as many of these pay, and gives a goal never tried a chance of .69 to .86 to pay. There were 22 to 30 such goals. The law has no ceiling: after 100 more practices .64 to .67 of what an untried goal is expected to pay lies above 26k. Its index is 1.6 to 1.9M per episode, that of pitch .3 to 1.9M, of running .06 to .3M, where running paid 7k to 12k. The least known goal wins, whatever pitch does.
In the made-up body a goal pays nothing at first, and there the same rule did find the paying one in most lives.
