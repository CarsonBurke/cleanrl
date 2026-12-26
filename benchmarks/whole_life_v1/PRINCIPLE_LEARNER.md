# One state, one write, one error: the learner as it stands

## First: the practice that pays for itself (`cleanrl/td7/fast/td7_practice_stack_v6.py`, `_v7.py`)
HalfCheetah at an eighth of the benchmark's step, 500k acts, everything the life earned while it learnt, practice included. Wants taken from what the life's own past episodes did (`lived_apart`) earn more than plain TD7 that never practises. No earlier practice did.

| 500k acts, millions | lives | life pay |
|---|---|---|
| plain | 5 | 5.06, 5.22, 5.24, 5.39, 5.60 |
| **wants as lived** | 5 | 5.51, 5.96, 6.34, 6.69, 6.82 |
| v11, list of 34 wants and a plan | 2 | 4.79, 4.79 |
| wants drawn at random | 5 | 3.43, 3.75, 4.06, 4.20, 4.22 |
| list of 34, evenly | 2 | 3.73, 3.74 |

- **Against plain with the same start** (three pairs): +22%, +21%, +11%. Up to 200k acts the practising life is behind, at worst by .3 to .4M; its total passes plain's at 228k, 278k and 341k acts. A life shorter than that loses by it.
- **Only in fine physics.** At the benchmark's step the same rule gave worse policies than drawn wants in all six comparisons (section on v6 below).

### Told, and practice ended at 250k (v7, job 47834, limit 2; scores 47839 and 47841)
`plain`, `told` (forward pitch given by hand, else as `apart`; a reference) and `ended` (`lived_apart`, life and batches all for pay from 250k on; a measurement). Nothing broke in life. The `ended` lives equal their v6 twins to the byte for the first 250,000 acts, so what comes after is the ending's doing, plus the chance it sets off.

| stream | plain | lived (v6) | told | ended | ended over lived |
|---|---|---|---|---|---|
| life pay 14 | 5.60 | 6.82 | 5.95 | 7.00 | +2.7% |
| 16 | 5.24 | 6.34 | 6.23 | 6.58 | +3.8% |
| 21 | not run | 5.51 | not run | 5.84 | +6.1% |
| 22 | 5.39 | 5.96 | 6.42 | 6.10 | +2.3% |
| rolling from 14, 16, 21, 22 | never | 100, 150, 225, 150k | 200, 125, -, 125k | as lived | |

The pay self at 500k, 100 episodes, thousands. S is the mean, except plain 14: 36 of 100 broken, S 2.9.

| stream | benchmark mean: plain / lived / told / ended | step / 8, the physics it learnt in |
|---|---|---|
| 14 | 3.7 / 16.1 / 18.1 / 15.9 | 13.1 / 19.2 / 18.9 / 19.3 |
| 16 | 2.6 / 15.2 / 17.2 / 15.7 | 12.2 / 18.8 / 18.8 / 18.9 |
| 21 | - / 16.7 / - / 14.3 | - / 18.3 / - / 18.6 |
| 22 | 4.9 / 14.0 / 16.1 / 14.2 | 12.9 / 17.4 / 18.6 / 17.5 |

- **Finding the want costs nothing these pairs can show.** Told over lived: -13%, -2%, +8% in life pay. Told rolled later in one of three, 25k earlier in two.
- **After 250k practice taught nothing more.** The ended lives are as good or better in their own physics at 300k and at 500k. Of the .14 to .33M they gain in life pay, about .09 to .15M is that practised acts pay .7 to 1.2k less per 1000; the rest is a pay self a little better from then on.
- **Forecasts.** Plain within 4% of 5.1M: 1 of 3 (+3, +6, +10%; coordinator .8, mine .65 for all three). Told ahead of lived in the median: no, 2% behind (.6, .6). Ending raises life pay by 3 to 10%: yes in the median, 3.3%, but two of four are below 3 (.5, .65). Level at 500k within .7k: yes, all four within .4k (.5, .55).

### What the records say of practice and gain (`after_practice_read.py` 47835, `after_practice_sign.py` 47838, 47840)
- **Before the pay self rolls** its gain over the next 100k acts goes with the forward practice lived in them, +.06k per 1000 acts (90% over lives .045 to .071; 18 fine lives). Most of that contrast is between rules, not within a life. **After:** +.007 (-.008 to +.024; 13 lives). At equal level, twice the practice gave the same gain. The ended lives show the same by experiment.
- **No sign in the critic's pay.** How often and by how much its backup would rather go on as the other self is the same in lives that never roll.
- **A sign there is: the pay self already does the want.** Turns per 1000 acts, pay self over practised self, go from about 0 to .9 or more within some 50 to 200k acts in lived lives and stay there. Below .5 practice went with gain; from .5 on no effect shows. At 250k the ended lives stood at .82 to .95. Part of the ratio is momentum taken over from the practised stretch before: counted since a reset only it is .4 to .9 late.
- **A second one: the want itself stops growing.** What the practised self does along it grew by 3 to 22% in the 50k acts before 250k, after that by 5% or less per 50k in all but one window.
- **Does a share follow from that?** For wants as lived, one can be written without a number to set: practise in proportion to how much further along the want the practised self moves than the pay self. It would have fallen by itself from half of life to a twentieth or less by 350k acts. Three things stand against calling it an answer:
  - It says that the want is taken over, not that it was worth it. In lives with drawn wants the backward ones are never taken over (practised 0 to .4 along them, pay self -1.3), so the share would stay open for good on what pays least. It works for lived wants because those all come to point one way.
  - Once practice is rare the gap is no longer measured. The critic holds each self's totals of all changes and could give it without living it. Whether its gap follows the lived one hasn't been looked at.
  - All these signs, the level and the time move together. The ratio was chosen after seeing the lives. 250k is the only end that was tried, so how early practice could stop is open.
- **Not checked.** A longer life, another body, ending in coarse physics, the share as a rule.

## The solved learner
25 December. The learner of this section and the next hasn't been trained; what is measured was measured on recorded lives. First the design, then the one comparison that decides whether it is built, then the answers asked for with their numbers, then every forecast with what came of it. Job numbers are `mlq` jobs. Code: `principle_writes.py`, `memory_write.py`, `solved_offline.py`, `cleanrl/shared/td7_solved.py`.

## The design
State: `M` (what is believed for each key) and `P` (the doubt of the keys). A step of life at place `o` with `n` acts left:

    read     k = key(o, a);  z = [k M, 1, P k]                          first reading: what comes next here, and how sure
    claim    q = key'(o, a, n, z) M'                                     pay of the life that is left
    act      a = the act with the highest q
    write    g = P k / (v + k P k);  M += g (what came - k M);  P -= g (P k)      and the same rule for M', P'

The second row's key is the difference `key'(here) - key'(next, best act now)`, what came is the pay, and the noise sits on each claim, not on each pay. That is a Kalman temporal difference. No discount.

An update: take stretches of the life; rebuild the states at their starts from the raw rows under today's weights and today's acts; read each stretch through in one pass (one Cholesky, `memory_write.stretch`), which gives the error of every later step as foretold from every earlier state; the weights of the keys go down the gradient of those errors. The policy's weights go up `q`.

| part | what the objective loses without it | shown? |
|---|---|---|
| `M`, `P`, the write | nothing lived changes an act before a gradient step does | the write is the exact one (47666). That a life gains by it: no |
| pay as a thing foretold | the objective itself | yes, by definition |
| the body as a thing foretold | not shown to be needed: with pay alone the state learnt and used what was new (47657). **By the rule it should go out** until a life shows a loss | no |
| difference of two claims | the claim would stop at the stretch's end | algebra |
| noise on the claim | with noise on each pay the fit goes for the chance in the next key: unexplained 65 against .78 late (47689) | yes |
| the next act read again as of today | all rows as lived judge older policies: .82 against .049 late (47727) | yes, random keys, one life |
| `z` in the claim's key | the claim can't follow what the state learns | proved for toys (`key_must_know`), not measured here |
| `n` in the claim's key | a steady pay can't be held without a discount | algebra. That a network makes the product `n x pay per act` by itself: random keys don't (4.9 to 9.5 unexplained, 47694) |
| weights of the keys, trained | everything hangs on them | **open, and the numbers below are against it** |

Dropped: high start, hope at untried acts, firmness, drift, fading, traces, rate and rest, living and learning, two outputs, any discount in the learner.

**One state isn't all.** The raw rows have to be kept as well. Which act follows changes with every policy, so neither `M'` nor `P'` nor any running sum can be corrected; they are made anew from the rows. Then the online write of the claim only bridges the acts since the last rebuild.

**Where I think it is weakest**
1. *The solve isn't what TD7 lacks.* Under TD7's own keys and discount the last layer solved over the whole life foretells no better than TD7's (.27 .14 .36 .13 .06 against .23 .15 .34 .14 .06; 47741). So the gain would have to come from other keys or from acts chosen by the solved claim.
2. *Keys.* Undiscounted, 256 random keys give .144 / .128 / .049 early, middle, late, TD7's .919 / .394 / .225. The plain guess "acts left x last episode's pay per act" gives .044 / .058 / .059. So the claim, with all rows read again, is worse than that guess for the first 200k acts.
3. *Tried and untried.* The doubt at a random act over that at the act lived is 1.3 / 1.9 / 3.3 at 100k / 200k / 400k with random keys, 1.7 / 3.9 / 8.3 with trained ones. Trained keys do keep them apart better, but at 100k acts hardly at all. An act never tried is then believed by its likeness to those lived.

## The comparison that decides (`cleanrl/td7/fast/td7_solved_claim_stack_v1.py`)
**Cancelled at about 30k acts, no result** (jobs 47756, 47757): it tested the wrong equation.

Written before it started. It measures a claim, not the learner above: is anything gained on the way to 100k acts by solving over the whole life?

| arm | lives | what differs |
|---|---|---|
| `td7` | 5 | `td7_practice_control_v2`: two updates an act |
| `critic4` | 5 | four times the critic's updates; encoder and actor as many as in `td7` |
| `all4` | 5 | four times all updates |
| `solved_today` | 5 | `td7`, but the actor climbs the critic with its last layer solved over every row lived, each next act read again from today's policy |
| `solved_lived` | 2 | the same, next acts as lived. Only two lives: 47741 has already shown it to foretell 8 to 300 times worse |

- Same weights, body and random acts at the start (seed 1), discount .99 as in TD7. Lives differ in their batches (streams 401 to 405, the same in every arm). So this speaks of one start.
- The critic's own gradient goes on as in TD7 in all arms, as that is where the keys come from. The solved layer is used by the actor alone. Its hidden layers are frozen with it, so it is never read through keys it wasn't solved for.
- **How often it is solved:** every 250 updates, eight times an episode, as often as TD7 copies its targets. Running sums can't be kept, since the keys of all rows and the next acts change each time; it goes over all rows. That costs 40 ms at 26k rows and 69 ms at 100k (47748, card shared). The 2.3 s I gave before were 42 waits for the card, each losing a turn to other jobs; the work was 39 ms.
- Solved as TD7 aims: the lower twin at the next act, the same noise on it. Held at TD7's own last layer with the weight of 100 rows; chosen offline, as with 1 row it now and then blew up (.65 at 75k). TD7's clipping of targets is left out.
- Read: pay of 10 evaluation episodes at 25k, 50k, 75k, 100k; pay lived in the ten episodes before; seconds; size of the claims against the pay that came.
- **Mark:** mean of `solved_today` above the better of `critic4` and `all4` at 50k *and* at 100k, by more than the spread between lives (standard deviation within arms, those two arms pooled). Otherwise "faster than replay" is dead. No tuning afterwards to rescue it.
- Without a discount: not a further arm at no risk. It needs the acts left in the keys, which changes how the keys are learnt, and under TD7's keys the undiscounted claim fails even offline (.92 at 50k).

**Forecast.** Earlier controls had 6.0 to 6.4k at 50k and 10.0 to 11.4k at 100k as lived.
- `solved_today` less `td7`: within 500 either way at 50k and at 100k. It fails the mark; I give it 5%.
- `all4` less `td7`: +500 at 50k, +300 at 100k. `critic4`: +200 and 0. So early speed is held back a little by fitting, not much: going from one update an act to two gained about 460 at 50k and nothing at 100k in the two stacks that had both.
- `solved_lived`: below 60% of `td7` at 100k, as its claims are wrong.
- No runaway in `solved_today`: its mean claim stays within 1.3 times TD7's. If anything fails it is by single solves with a large last layer.

## The questions asked, with their numbers
Unless said otherwise: unexplained share of the pay that came, over 26k to 100k | 100k to 200k | 200k to 500k acts, one recorded life (`whole_life_rec_v1_control_301`), 256 fixed random keys.

**How later pay becomes a gradient on the weights.** Three really different ways:
1. *Writes are errors (my pick).* Every later step of a stretch corrects every earlier state, through the write itself. A gradient at every step with a direction, no sampling of acts, one pass. It teaches what to believe, not which acts are worth learning from.
2. *The claim cut into living and learning, or rate and rest.* Looked at only. The learning part's jitter from episode to episode, times the acts left, is, at 100k, 200k and 400k, 4.1, 1.1 and .17 times an episode's pay with a half-life of 10 episodes, .62, .08 and .01 with all counted (47677). Per act its spread is 22 | 4.8 | .6 times that of pay (47683). For a linear claim it is the living error times a known vector, so it holds nothing new, and for a right belief its mean is 0.
3. *Score function or V-trace through the state.* Earlier trainers here: spread of later credit 193 to 238 against 11 to 13 within the episode, signal over noise -.04 to .4 against 1.5 to 2.6. Out.

**Does the act part need credit over episodes?** By the claim it has it: a claim of the whole life left counts what later episodes earn. What it can't have from one life is evidence that an act which teaches is worth its price; that is an error of second order in the doubt, and way 2 shows how it drowns.

**Does the target collapse?** Not towards itself: what is foretold is the raw body and the pay. The claim's row has the learner's own claim on both sides, and there a flat claim is refuted by the pay. Not tested in training.

**What makes a write large when the state still errs?**
- Counting all rows, a write mends 1.2e-3 | 3.4e-4 | 8.1e-5 of its own error, whatever the noise from 1 to 1e-5 (47661). It is about keys over rows seen. The 1e-6 found earlier is the same thing measured on the next key's width.
- Fading does make it large (half-life 10 episodes: 6e-3 | 4e-3 | 3e-3) and foretells the body better, .070 | .036 | .017 against .12 | .08 | .03. In an unchanging world that isn't age; it is 256 keys not being able to hold it all, and new keys through the weights are the answer that lasts.
- For the claim small writes don't matter: it is made anew from the rows. Read again with today's act that takes away 95% (random keys) or 71% (TD7's) of what counting all rows as lived had lost against the best recent rows, late in life.

**Old stretches, and stale states.** Facts stay facts, only the next act ages. States one episode old err 5% more early in life, 10 episodes old twice, 25 old 3.5 to 5 times; late nearly nothing. So they are rebuilt from the rows, not stored: 33 ms for 500 episode starts.

**Cost** (RTX 5090, not compiled, card shared): an update over 16 stretches of 256 acts, all pairs, 4.6 ms (one layer, 47666), 5.2 ms with the claim's layer on a smaller reading (47696). The full reading wasn't timed: I cancelled 47728, as the comparison comes first. At one such update per 8 acts about .7 ms an act with rebuilding and living, against TD7's 1.4 alone and .22 for each arm in a stack of ten. Then every row is read about as often as by TD7's batches.

**Chance in the next act.** The next key less the one today's policy would give, over a step of the key, in squares: rows of the last 25 episodes .23 at 50k, .06 at 100k, .01 from 200k; the first 25 episodes (random acts) .35 to .4, with TD7's keys .8 to 1.0 (47727).

**The four open points, and the smallest measurement that would show each failing**
1. *One life teaches the state nothing the weights don't hold.* The state's errors against those of a blank state on the same later stretch. In `session_belief_v2` .03 to .06 nats, and against another life's state about 0. In toys nothing was learnt from one unknown a life (47657). The likeliest to fail, and it isn't cured by anything here.
2. *Old stretches.* Errors from rebuilt states against stored ones: done above; it holds.
3. *Credit over episodes.* Correlation of the claim's rise over an episode with the pay of the ten episodes after. Not measured; the numbers under 2. above say one life can't show it per act.
4. *Cost.* Done above; it holds.

**What earlier KDA trainers showed.** `session_belief_v2` 8.7k against 8.0 to 8.2k for its one-episode control; v1 5.9k against 7.5k. `lifetime_q_v1` 3.7k at .9999 and 5.7k at .99 against 7.1k without. The gate's half-lives stayed where they began. No variant showed that carrying the state over episodes paid.

## Tables not in the text
- Worth at .99 (47689). All rows: noise on the pay 7.8 | 31.6 | 65, on the claim .201 | .806 | .779, worth itself .198 | .780 | .726. Half-life 3 episodes: 2.36 | 3.95 | 2.47; .071 | .186 | .108; .102 | .187 | .101.
- No discount, pay to the episode's end (47692): all rows as lived 1.72 | 1.46 | .74, half-life 3 .160 | .113 | .011, "as last time" .226 | .184 | .059.
- What the last episode showed as a key: cancels in the difference unless multiplied by hand with the acts left; then .183 | .018 middle and late, blown up early (47693).
- Next act read again (47727; five episodes after 50, 75k | 100 to 175k | 200 to 475k; "as last time" .044 | .058 | .059), noise on the claim, all rows:

| keys | as lived | of today | half-life 3, as lived |
|---|---|---|---|
| 256 random | 2.97, 1.71, .82 | .144, .128, .049 | .048, .030, .008 |
| 1,024 random | 2.93, 1.68, .79 | .473, .196, .056 | .056, .029, .008 |
| TD7's | 2.91, 1.65, .76 | .919, .394, .225 | .049, .033, .009 |

- The same with a discount of .99, along the key, unheld: fails throughout as the level runs off (1.2 to 4.4 with all rows). Held at TD7's own layer it doesn't (47741, 47748).
- Birth claim left at lived and at never tried acts: the same everywhere (47703).

## Not checked
One recorded life behind most tables; fixed or TD7's keys, never keys trained by the errors above; the next act read again only with that life's own policies, never with acts chosen by the solved claim; "today" is up to five episodes old there.

## Forecasts, written before `principle_writes.py` ran (25 December)
Recorded stream of `whole_life_rec_v1_control_301`, 500k steps, fixed random keys as in `write.py`. No training of any weights, no acting.
- Exact Gaussian write with noise 1: a write mends .002 of its own error at 100k to 200k steps. Its errors can be foreseen: correlation of one error with the next .5.
- The noise that foretells best is 1e-3 of the prior or less, and then a write mends .1 or more of its own error.
- Whole error along the key (size 1) foretells worse than size .1 to .3, because the keys overlap.
- Letting old steps fade helps the body a little (best half-life 30 to 100 episodes) and worth much more (best 3 to 10 episodes), since worth changes with the policy.
- What an episode teaches: errors of an episode foretold from the state 1 episode old against 10 and 100 old: 3% and 20% larger.
- Cost: one update over 16 stretches of 512 steps, all pairs of steps, 5 ms; rebuilding the states at the starts of 500 episodes .3 s.

**Came:** share mended 3.4e-4, and the noise makes no difference to anything; both wrong. Correlation of successive errors -.12 to -.17, not +.5. Size .1 to .3 best: right. Fading helps the body by half, more than "a little". States 1, 10, 25 episodes old: 5%, 100%, 250 to 400% worse early; far more than forecast. Cost 13.7 ms at 16 x 512, not 5; rebuilding 33 ms, not 300.

Added after the numbers on the body and on worth were seen, before those of worth fitted by its change (`principle_writes.py change`): same keys, same record, `F(j) - .99 F(j+1) = r` solved for `F` with the next act as lived.
- Unexplained share of the pay to come, from the state at the episode's start, best noise and half-life: .3 at 100k to 200k, .15 at 200k to 500k (fitted on worth itself: .19 and .09).
- All of the life without fading: .8, as before, since the acts were those of older policies.

**Came:** .8 to 65 for every setting. Wrong by far.

Added after fitting worth by its change had failed (unexplained .8 to 65 where worth fitted on itself left .09 to .19), before the next numbers (`principle_writes.py trace`, `rate`):
- The same equation with the key itself as instrument (LSTD) and traces of length `lam`: at `lam` 0 still over 1, at .97 within 1.5 times of the fit on worth itself, at 1 equal to it.
- `rate` believed at a half-life of 10 episodes, times the acts left: its jitter from episode to episode is 1 to 3 times the pay of an episode at 100k steps; its true rise about .5 of an episode's pay. Per act, the jitter is over 10 times the spread of pay.

**Came:** traces of 0 at a half-life of 3 .11 | .22 | .11, better than forecast; the longest equal to the fit on worth: right. Jitter 4.1 at 100k, 1.1 at 200k: near. Its true rise 2.1, not .5.

Added before `principle_writes.py pieces` (claim = acts left x rate + rest, no discount; rate and rest solved together, the key of a row being `[k - k', 1]`):
- Rest, read against the pay to the end of the episode less rate: unexplained .8 or more (at discount .99: .09 to .19).
- Spread of the living piece over that of pay within the episode: .5. Of the learning piece of rest: under .01. Of the learning piece of rate, times the acts left: 3 at 100k with all steps counted, 20 with a half-life of 10 episodes.

**Came:** it blows up by hundreds to thousands early in life. The forecast had assumed a fit that doesn't exist.

Added before `principle_writes.py claims` (same one write along the doubt, key = difference of successive keys, but the noise sits on each claim and not on each pay, so neighbouring rows share it):
- Discount .99: as good as the fit on worth itself (.06 / .18 / .09), where noise on each pay gave 1.4 / 2.0 / .8.
- No discount: rest unexplained .6 to 1.0 in all three blocks, no blow-up as in `pieces`.
- Learning piece times the acts left, over the spread of pay: 3 with all steps counted, 20 at a half-life of 10 episodes, at 100k.

**Came:** no blow-up: right. 22 and 33, not 3 and 20.

Added before `principle_writes.py split`. (`claims` and `pieces` divide by the spread inside an episode, the tables before them by that of a whole block, so they can't be set side by side. This one gives both for all forms.) Discount .99, all rows counted against rows of a half-life of 3 episodes; key as before, or holding also what the learner did in the episode before (mean pay, mean squared act):
- Of the failure of the plain difference form, most is the chance in the next key: noise on the claims takes away over 80% of the error with all rows counted, and with recent rows it ends within 1.3 times of the direct fit.
- What then stays with all rows counted is older policies: recent rows take away over 80% of it.
- Keys that show the last episode take away half of what fading does (extrapolation: today is always new).

**Came:** 97% to 99% by the noise on the claim: right. Older policies: 65%, 77%, 86%: about right. Keys that show the last episode: 40% to 80%: about right.

Added before `principle_writes.py life` (no discount, one claim whose key holds the acts left, noise on the claims, all rows counted or half-life 3; read: pay to the end of the episode from its first 700 steps, set beside steps left x mean pay of the episode before):
- With the last episode in the key and all rows counted: worse than that yardstick up to 200k, within 1.2 times of it after. Inside episodes over 1 before 200k.

**Came:** .74 against .059 late: wrong. The key cancels in the difference.

Added before `principle_writes.py slow`: what stays the same from step to step cancels in the difference of keys, so without a discount it can enter the claim only times the acts left. Key `[k, n h]`, `h` 32 random features of the last episode alone. Forecast: with all rows counted the unexplained share falls from 1.7 / 1.4 / .74 to under .5 / .3 / .1.

**Came:** blown up / .183 / .018. Right but for the first part of life.

Added before `principle_writes.py left`, `tried` and `design`:
- *left*: acts left as one more input of the random keys (no product by hand), all rows counted: as bad as without (1.4 / .7) unless the first doubt is made very wide; with it, within 2 times of `n h`; with keys rounded to single precision before the difference, worse again.
- *tried*: doubt at the lived act against a random act at the same body state: 5 times larger for the random one at 100k and later.
- *design*: two layers, both written in one pass, 16 stretches of 256: 7 ms an update; states rebuilt for 500 episodes with every read as it was at its step: .25 s.

**Came:** *left* 4.9 to 9.5 whatever the first doubt: worse than forecast. *tried* 1.15 to 3.5 times, not 5. *design* 5.2 ms with a smaller reading; the full one wasn't run.

Added before `principle_writes.py hope` (what is left of the claim the state was born with, at 25k, 100k, 200k; it follows from the keys alone, whatever was paid): at random acts, never tried, under 5% is left at 25k and under 1% at 100k, about as at lived acts; written over differences without a discount more is left than when written directly, as a level claimed everywhere alike is never contradicted by a difference.

**Came:** right at both (0 to 2% direct, 11% to 29% over differences).

Added before `principle_writes.py reread` (the coordinator's thought: a lived link stays a fact, only the next act in it goes out of date; so read every link again with the act of today's policy at the next place, count all rows alike, no fading). Policy: the run's own saved weights, every 25k steps from 50k on, its mean act. Read on the five episodes after each, same measure as `life`, all forms on the same episodes. Keys: 256 random, 1,024 random, and TD7's own trained ones of that moment (its encoder of state and act, unit length).
- 256 random keys: reading again takes away under half of the gap between all rows as lived and a half-life of 3 episodes (.7 to .4 late), since the misfit of rows far from today's way stays. Coordinator's forecast: most of it.
- 1,024 random keys: more than half. Trained keys: over 80%, and as lived they are already better than random ones.
- Best with the noise on the pay, not on the claim, as neighbouring rows no longer share a claim.
- The next key differs from the one foretold by today's policy by a tenth of what a step moves the key, in squares, for rows of the last episodes; by more than half for old rows.
- Trained keys tell lived from random acts better than random keys: doubt at random acts over that at lived ones 20 against 3 at 400k.

**Came:** 95% of the gap with 256 random keys (I said under half; the coordinator had said most of it), 94% with 1,024, 71% with TD7's (I said over 80%, and better than random ones as lived; they are the same as lived and clearly worse when read again). Noise on the claim is better, not on the pay. Doubt ratio with TD7's keys at 400k 8.3 against 3.3, not 20 against 3.

## The learner over the history, offline (`cleanrl/whole_life/history_claims_v1.py`, `history_offline.py`, job 47769)
Two recorded lives (301, 302) of 100k acts, three ways of reading the memory (a: before and after the act, b: before on both sides, c: today's on both), two first weights each. Next act as lived; the policy didn't act or enter the claim. No acting loop has been written, so nothing here is about pay.

| after 6,000 updates | |
|---|---|
| claim at 100k over the pay that came to 200k | 0.00 in all 12 |
| fall of the claim over an episode, which paid about 11,500 | -23 to 2, spread between episodes 85 to 392 |
| slopes of the claim along the act, two first weights | cosine .11 to .16 |
| the same, a against b, same first weights | .29 to .32 |

- The undiscounted equation doesn't hold the level, as `any_policy` says, and which act it advises is mostly the chance of the first weights. Two first weights differ more than a and b do, so runs of a, b and c couldn't have told them apart.
- Cost, 12 lives stacked, card shared: 68 ms an update with the policy, 42 ms without; reading all rows again every 250 acts 597 ms; 6.9 GiB.

## The mean of what comes over the next m acts, S(h, a, m), offline (`mean_ahead.py`, `way_ahead.py`, `n_look.py`)
Same memory. Jobs 47792 to 47794 (six plain lives, 100k, 200k, 300k), 47804, 47806, 47807 (with and without the way of acting), 47784 (the zeros above). Two first weights each. All lives share a start, so few lives count for less than their number.
- **The zeros above were no plain bug.** The column "acts left" alone gives a claim of .45 to .47 of the pay to come. The network's claim, of two million units, would have to be even over states to about one part in 4,000, and it wasn't after 2,000 updates.
- **By halving** (S(i+j) from S(i) and S(j)): worse than "as now" at every age and length. 47785 used the log of the error, which let long lengths agree at 0; its numbers for that form don't count.
- **Trained on the pay that came:** 100k ahead better than "as now" at 100k, 150k and 200k, not at 300k. At 1k and 10k mixed.
- **Single links of totals**, chains of 250 acts, last layer solved: S falls to about the mean pay of the whole life so far, the same for every way and length. Probably my error's doing: one unit of noise on a total, at any length, asks for evenness above all.
- **Pay through the foretold changes:** far worse than direct. The mean change over m is where the body ends less where it began, over m; only turning adds up.
- **For the way practised** (S trained on the pay that came, 100k ahead, way read): b1 at 100k says 5.2, "as now" .9 to 2.0, the way then paid 2.6 over the 40k that were lived. 308 at 150k says 1.1 to 2.0, now .0, then -.1. b1 at 140k says 6.0 to 6.3, now 3.4 to 4.2; later it did pay, 8 to 17 noiseless. So S says more each time, right once in three.

## Drawn wants in real lives (`cleanrl/td7/fast/td7_practice_stack_v4.py`, `_v5.py`; `want_spread.py`, `drawn_starts_scores.py`, `drawn_backward.py`)
v11 without its list of 34 wants and without its plan. S here is an episode's summed change, T its acts, C one act's second moment: m ~ N(0, C^-1 (sum S S' / sum T) C^-1) over the 17 changes, anew after every episode. `apart`: m / |m| where v11 has a signed coordinate (half bare, half mixed with pay). `beside`: w = (1, m), pay over its own sd. The pay self keeps half of life and batches.
- **Pay can't be drawn with the changes.** It adds up 12 to 50 times as far, so 94 to 99 of 100 draws want pay (recorded steps, 25k to 100k acts; 47813, 47814).
- **v4** (47816, scores 47817): 8 of 8 lives rolled by 300k, but all had the same random acts and timetable.
- **v5** (47818, scores 47824, 47825): first weights, random acts, timetable and all other draws of each life's own; only the start poses are shared. `told`: forward or backward pitch given by hand, half each, else as `apart`; a reference, not a method.

**Coarse physics.** Rolling: first saved pay self (every 25k acts) with 50 turns an episode. Mean: the benchmark's number, 100 episodes, broken ones as paid. S: broken or above 26,000 counts 0. Step / 8: the same policy at finer physics, a diagnostic. Thousands, in the order of the lives.

| lives | rolling from | mean 300k | mean 500k | broken of 100 at 500k | S 300k | S 500k | step / 8 at 500k |
|---|---|---|---|---|---|---|---|
| `apart` v5, own starts | 200, 125, 150 | 26.5, 36.8, 29.5 | 27.8, 38.9, 31.0 | 63, 39, 43 | 10.6, 0, 1.3 | 0, 0, .2 | 8.9, 10.4, 9.3 |
| `apart` v4 | 175, 200, 150, 200 | 26.9, 23.7, 26.6, 23.3 | 26.8, 31.0, 22.0, 32.5 | 67, 39, 65, 5 | 3.7, 23.7, 4.9, 23.3 | 0, 0, 0, 0 | 10.7, 9.7, 10.2, 9.1 |
| `beside` v4 | 300, 200, 250, 250 | 17.9, 24.6, 21.8, 19.5 | 26.5, 29.0, 33.5, 31.2 | 1, 51, 0, 1 | 17.9, 24.1, 21.8, 19.5 | 8.3, .2, 0, .2 | 10.9, 12.3, 10.4, 9.8 |
| `told` v5, own starts | 150, 225 | 37.2, 22.0 | 47.8, 32.3 | 15, 11 | 0, 22.0 | 0, 0 | 9.3, 10.1 |
| v11, plan (last two without "become") | 200, 225, 175, 200 | 24.1, 23.5, 26.9, 25.9 | 24.3, 23.8, 24.1, 25.5 | 63, 65, 64, 61 | 10.4, 22.1, 6.9, 4.5 | 0, 0, 0, 0 | 10.3, 10.2, 10.3, 9.0 |
| uniform list | never | 14.1, 14.0 | 16.7, 16.9 | 0 | as mean | as mean | 7.9, 8.4 |
| control (last with its own start) | never | 16.3, 16.7, 16.4 | 17.5, 17.5, 17.0 | 0 | as mean | as mean | 7.6, 7.7, 7.8 |

**Lived and learnt in fine physics** (step / 8), where the coarse step doesn't pay for rolling. Nothing broke. S is the mean.

| lives | rolling from | mean 300k | mean 500k | own physics 300k | own physics 500k |
|---|---|---|---|---|---|
| `apart` v5, own starts | 275, 225, 475 | 12.7, 11.1, 7.5 | 13.9, 13.7, 13.4 | 14.2, 13.2, 11.7 | 17.7, 17.4, 15.1 |
| `beside` v5, own start | 275 | 12.9 | 15.5 | 13.8 | 17.5 |
| v11, plan (last without "become") | 250, 250, 350 | 12.0, 13.2, 7.4 | 14.9, 16.1, 13.7 | 13.9, 14.4, 10.8 | 17.2, 17.4, 16.9 |
| uniform list | never | 6.6, 7.0 | 8.3, 7.5 | 12.1, 11.9 | 12.4, 12.1 |
| control | never | 5.2, 6.1 | 4.4, 4.0 | 12.1, 11.7 | 12.1, 12.1 |

- **Forecasts.** At least 2 of 3 coarse roll by 300k: came, 3 of 3 (coordinator .75, mine .85). At least 3 of 4 fine above 14k at 500k: came, 4 of 4 (.55, .6). `told` 25k or more earlier than drawn: did not come (.5, .4). Control with its own start within 1.5k of the others: came (.8).
- **The plan mostly found the direction.** Without it the drawn wants roll about as early as v11 and end about as high, in both physics.
- **Drawing cost nothing that two `told` lives can show.** `told_1` has the highest mean of all; two lives don't settle whether that is chance.
- **The backward half.** By 300k it had 66k to 72k acts in the v5 lives, as many as forward. In coarse lives bare backward stretches still turned forward on balance once the life rolled (up to 120 turns per 1000 acts late in `apart` lives), so they mostly live off the rolling they interrupt; in three of four fine lives they did turn backward, 5 to 51 per 1000. Under backward wants a life earned 2k to 7k less per 1000 acts than under forward ones. What was lived tells the two apart early: pay under bare backward wants stays below that under forward ones (t of 2 or more, all stretches so far) from 75k to 125k acts in all 9 v5 lives that practise, 125k to 175k in five of v4's eight, later in three `beside` ones.
- **Not checked.** Other bodies. `beside` in coarse physics with its own start. How the t above would do as a rule within a life: it was read afterwards. The 100 episodes don't start from the same poses for every policy. Breaking is as in v11: the coarse `apart` lives mostly end with 40 to 65 of 100 broken.

## Wants from what past episodes did (`cleanrl/td7/fast/td7_practice_stack_v6.py`, rule `lived_apart`; `lived_wants_check.py`, `_scores.py`, `_gain.py`)
m = C^-1 S_e for one past unbroken episode e, picked with chance in proportion to |m|^2; everything else as `apart`. It has the second moment of the drawn want, up to scale, and keeps its sign. Jobs: check 47828, run 47829 (10 lives), scores 47832, 47833. Paired by stream: same first weights, random acts, noises and timetable until an episode breaks.
- **Check.** v6's `drawn_apart` draws exactly what v5's does, in all 500 episodes of a v5 life; `lived_apart` keeps the timetable; its second moment is G over its trace to 1e-7.

| stream | life pay, millions, drawn / lived | gain | broken in life | rolling from | mean 300k, thousands | mean 500k | step / 8, 300k | step / 8, 500k |
|---|---|---|---|---|---|---|---|---|
| fine 14 | 4.20 / 6.82 | +62% | 0 / 0 | 275 / 100k | 12.7 / 14.8 | 14.0 / 16.1 | 14.2 / 17.7 | 17.7 / 19.2 |
| fine 15 | 4.06 / 6.69 | +65% | 0 / 0 | 225 / 150k | 11.1 / 16.6 | 13.6 / 17.6 | 13.2 / 17.2 | 17.5 / 19.8 |
| fine 16 | 3.43 / 6.34 | +85% | 0 / 0 | 475 / 150k | 7.5 / 14.7 | 13.3 / 15.2 | 11.7 / 17.1 | 15.1 / 18.8 |
| fine 21 | 4.22 / 5.51 | +31% | 0 / 0 | 225 / 225k | 13.2 / 13.2 | 15.5 / 16.7 | 14.7 / 16.5 | 17.9 / 18.3 |
| fine 22 | 3.75 / 5.96 | +59% | 0 / 0 | 400 / 150k | 9.4 / 13.8 | 15.4 / 14.0 | 11.2 / 16.0 | 16.2 / 17.4 |
| coarse 11 | 7.27 / 13.78 as paid; 5.73 / 6.59 counted | +90%; +15% | 56 / 212 | 200 / 100k | 25.2 / 24.8 | 25.7 / 21.8 | 8.0 / 9.9 | 9.0 / 9.3 |
| coarse 12 | 9.93 / 11.88; 8.04 / 6.82 | +20%; -15% | 20 / 151 | 125 / 125k | 37.1 / 21.5 | 37.9 / 25.3 | 10.6 / 8.6 | 10.4 / 8.8 |
| coarse 13 | 8.43 / 11.51; 7.45 / 6.30 | +37%; -15% | 19 / 161 | 150 / 125k | 28.9 / 22.6 | 29.0 / 26.8 | 11.8 / 10.3 | 9.2 / 9.2 |

Counted: a broken episode is 0 and none counts above 26,000. The fine lives learnt in step / 8, so for them step / 8 is their own physics and the mean is a transfer to the coarse step.
- **Forecasts.** Ahead in at least 4 of 5 fine pairs: came, 5 of 5 (coordinator .6, mine .75). Median gain 62%, where the coordinator said 5 to 10% and I said 10 to 15%. Stream 16 rolls before 400k: came, 150k (.65, .7). Coarse ahead in 2 of 3: as paid 3 of 3, counted 1 of 3 (.6, .65).
- **Not noise of the machine.** Fine arms run twice with the same seeds ended 0 and 3% apart in life pay, coarse ones 2 to 12%.
- **Where the fine gain comes from.** About two thirds from the drawn half itself, which no longer turns back, and one third from the pay self, which rolls and improves sooner.
- **Coarse lives are worse as policies.** The lived rule's mean is below the drawn one's in all six comparisons. It gets into the range where the simulator breaks sooner: 47 to 65 of 100 episodes broken at 300k against 0 to 3.
- **What the wants become.** One movement, not one episode. By 100k acts all wants point the same way (directions that count 1.00), forward pitch with some leg joints (.79 to .91 of the unit length is pitch), and by 400k bare pitch (.99). The episodes that count grow to 320 to 410 in fine lives, evenly over the life. So late in life the rule is `told`, forward only. No loss shows in the fine pay up to 500k. But the bare self then earns less than the pay self (stream 21: 14.6k against 18.2k; stream 22: 15.0k against 17.4k), so a quarter of life goes on a want with little left to teach, and nothing else is ever tried.
- **Not checked.** Whether practice could stop once the pay self does the movement (since checked in fine physics, see the top). A body for which the side it tumbles to is not the side that pays.

## No discount, and hope (`cleanrl/td7/fast/td7_rate_stack_v1.py`, `_v2.py`; `cleanrl/shared/td7_rate.py`, `td7_rate_kda.py`; jobs 47874, 47877; 26 December)
TD7 with `q = r - rate + v(next)`: no discount, the rate read off the rows. HalfCheetah-v4, 200k acts, one start pose and one set of first weights for all lives; lives differ in their batches.

| pay of 10 evaluation episodes at 200k, one number a life | v1 | v2 |
|---|---|---|
| TD7, discount .99 | 16.5k, 16.0k | |
| rate, lower twin | 16.7k, 16.0k | 16.7k, 16.0k, 15.4k, 15.3k (the first two are the same lives again) |
| rate, mean of twins | 15.3k, 15.0k | |
| hope pushed into the critic by gradient, with or without a discount, 1,000 or 10,000 / rows | -600 in all 6 lives | |
| hope read from the last layer's uncertainty, 10 times the theorem's size | | 15.5k, 15.5k, 14.7k, 15.5k |
| the same, 100 times | | 14.8k, 15.4k, 16.1k, 15.4k |

- **A discount isn't needed here**: level with TD7, nothing gained. Two TD7 lives, so a difference under about 1k can't be seen. The offline trouble above (the claim's level doesn't hold) was of claims on the total pay to come; a claim beside a rate has a level that is free, and holds.
- **Hope is out of the learner, but it wasn't tested fairly.** By gradient it ruins every life: a copied `v(next)` lets all claims rise at no charge, and Adam makes full steps of the smallest push.
  Read in closed form it showed no gain: life pay 1.88 to 1.95M (x10) and 1.69 to 1.90M (x100) against 1.85 to 1.99M without. A review (`/var/tmp/rate_review/measure.py`, job 47878; one young learner) found that this read isn't the objective's hope:
  - it goes stale: 248 updates after a solve its order of acts correlates -.68 with a fresh solve, as the critic's keys move on;
  - the present act is held fixed, where the theorem takes the best act of each claim. So it doesn't seek unknown acts: within a state it correlates -.08 to -.37 with the keys' uncertainty at the act;
  - it is measured from the last layer's best fit but added to the gradient's critic, and those two lie 50 to 100 times further apart than the read is large;
  - its size was not the theorem's, which is probably tens of times larger (targets' size, not the errors', and the whole life's N). "Under 1% at the theorem's size", as v2's header has it, is wrong.
  So 47877 shows that this read is useless, not that hope is. It stays out because nothing shows that the learner needs it.
- Forecasts: v1 gave `hope` .45 to be ahead (it was ruined) and `rate` .5 to be within 15% at 100k (it was). v2 gave each hope .1 to be ahead (none was) and no life lost in doubt10 .85 (none in the end; one fell to -364 at 80k and came back).
