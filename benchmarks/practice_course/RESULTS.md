# What can be forecast about a skill that is being practised?

The price rules of `BamdpPractice` and `BamdpPracticeCampaign` need a belief about how a skill's pay will develop under further practice, including the
chance that it leads nowhere. This asks what an exact Bayes update gets from ten recorded practice lives of TD7 on HalfCheetah, and from which evidence.

## Written before any model was scored

I had looked at windowed means of pay and change for five wants in every life, and at the noiseless sweeps. The guess below is therefore informed.

**Data.** Bare stretches of 34 wants ("keep changing observed coordinate i, up or down"), ten lives, each cut before its policies begin to break the
simulator. The two runs of v3 count as one life when lives are left out. Practice is counted in 1000 own steps, pay is raw pay per step.

**Forecast.** At life time t, for each want with at least 0.5k own steps: its mean pay per step in the last min(h, 10k) steps before t + h, for h = 5k, 20k, 50k. It counts if
the want got at least 0.3k steps there. How much practice the want got in between is given to every model, since a price asks about a course under practice.

**Models.** All are exact conjugate updates (Gaussian weights, one unknown noise level, Student forecasts), refitted at each t on what had been lived by t.

| name | what it is |
|---|---|
| no change | last 1k own steps carried forward, spread learned from past errors of all wants |
| own curve | per want, pay = a + b log(1 + practice), nothing shared |
| shared curve | the same with shared features of practice and life time, plus a deviation per want |
| shared step | one regression across wants: the change of pay, on squares and products of pay so far, change reached, their trends, practice, further practice, life time, level of the pay self |
| course model | the belief of the price replay (`price_replay2.py`), as it is |

"Shared step" is run with four sets of evidence (pay and change, pay only, change only, neither) and three priors: a fixed wide one, one fitted on the other lives at a tenth of
their weight, and that one with forward pitch removed from the other lives.

**Scores.** Mean log density, share of outcomes inside the central 80%, absolute error. Averaged within a life, then over lives.

**Usable** means: better than "no change" by 0.1 nats at 20k and 50k, in at least 7 of 10 lives, with 70 to 90% inside the 80% interval, for all wants and also for forward pitch alone.

**Does it tell apart?** A want comes to pay when its own pay over 20k life steps, on at least 1k own steps, reaches 0.9 of the best level the pay self had so far. For each such first want, and each time before, wants are ranked by the
chance the belief gives them of reaching that level after 20k more own steps. It separates if, 50k life steps before the want pays, that want is ranked first in all but one of the lives and has at least three
times the chance of the next. The same ranking by pay so far, change so far, and practice so far alone says where the evidence comes from.

**Guess.** Change separates early, pay late, and before a want has moved nothing does. Only one want ever pays, so whatever is learned across lives about "large change leads to pay" rests on one example.

## Results

Jobs 46749 (`forecast.py`), 46778 (`chain.py`), then `report.py` and `came_true.py`. 46721 failed on saving. 46729 had a fault, found after I had seen its tables: overlapping forecasts were
discounted as if they were noisier, but counted in full when the noise was estimated, so "no change" and the shared steps looked far too sure. The rule for "usable" was not touched. An independent reader then found
no fault in `forecast.py`, and one in the exploratory `chain.py` (noise of the change left out), fixed in 46778.

### 1. What can be forecast

Mean gain in nats over "no change" (lives better), share inside the 80% interval, mean absolute error in pay per step.

| all wants | 5k | 20k | 50k |
|---|---|---|---|
| no change | 0, .74, 1.48 | 0, .74, 1.46 | 0, .67, 2.08 |
| own curve | -0.20 (3/10), .70, 1.70 | -0.27 (2/10), .74, 1.65 | -0.48 (2/9), .67, 2.21 |
| shared curve | -0.21 (1/10), .64, 1.58 | -0.26 (2/10), .69, 1.53 | -0.58 (2/9), .64, 1.99 |
| shared step, pay and change, wide prior | +0.08 (8/10), .76, 1.38 | **+0.11 (9/10), .81, 1.41** | **+0.30 (9/9), .81, 1.98** |
| the same, prior from other lives | +0.06 (7/10), .85, 1.29 | +0.07 (8/10), .87, 1.33 | +0.30 (9/9), .85, 1.67 |
| the same, forward pitch taken out of the prior | +0.04 (7/10), .84, 1.33 | +0.04 (8/10), .87, 1.38 | +0.21 (9/9), .84, 1.95 |
| course model of the replay | -0.11 (5/10), .67, 1.42 | -0.68 (0/9), .53, 1.61 | -1.03 (0/9), .52, 2.02 |

| forward pitch | 5k | 20k | 50k |
|---|---|---|---|
| no change | 0, .73, 1.29 | 0, .67, 1.42 | 0, .52, 2.53 |
| own curve | -0.31 (1/10), .72, 1.63 | -0.38 (2/9), .65, 1.84 | -0.58 (2/8), .50, 2.60 |
| shared step, pay and change, wide prior | -0.07 (3/10), .71, 1.38 | **+0.16 (7/9), .78, 1.44** | **+0.76 (7/8), .78, 2.49** |
| the same, prior from other lives | +0.04 (7/10), .87, 1.19 | +0.30 (7/9), .88, 1.21 | +1.03 (7/8), .86, 1.60 |
| the same, forward pitch taken out of the prior | -0.04 (4/10), .84, 1.29 | +0.16 (7/9), .86, 1.37 | +0.76 (7/8), .85, 2.36 |

- **One of the twelve shared steps is usable by the rule above: pay and change, wide prior.** It passes narrowly (0.11 against 0.1; 7 lives against 7), and it is one of twelve.
- **It knows how unsure to be; it does not foresee the rise.** For forward pitch its error at 50k is 2.49, against 2.53 for "no change". For all other wants together its gain at 50k is 0.00.
  Without any features of pay or change the same step already gains 0.24 of the 0.30.
- Foresight in the mean came only with a prior from lives in which forward pitch had already paid (1.60). With forward pitch taken out of those lives it is gone (2.36). That is remembering the skill, not knowing how skills go.
- Curves per want, shared or not, are worse than "no change". They carry a line on through a course that is flat and then turns up.

### 2. Does the belief tell the wants apart before they pay?

**By the rule written beforehand, no.** One want ever comes to pay by itself first, forward pitch, in six of ten lives. 50k life steps before it pays, the usable step ranks it 1, 3, 4, 12, 23 and 26 of 34, with never
more than 1.2 times the next want's chance. With the prior from other lives: 1, 1, 2, 5, 21, 23.

Rank of forward pitch among the 34, at 100k / 50k / 20k life steps before it pays:

| | v3 | v3_full | v5 | v7 | v8 | fixedshare |
|---|---|---|---|---|---|---|
| change reached so far | 1/1/1 | 1/1/1 | 1/1/1 | 2/1/1 | 1/1/1 | 1/1/1 |
| pay so far | 14/1/1 | 5/1/1 | 1/1/1 | 10/2/1 | 7/5/1 | 2/2/2 |
| chance, usable step | 32/1/1 | 32/3/1 | 5/4/1 | 34/12/1 | 31/23/1 | 9/26/4 |

- **The change reached tells them apart, long before pay.** By change, forward pitch is first for good from 2.4k to 6.5k own steps on, in the six lives where it pays. Pay does that from 10.6k to 20.7k own steps (51k in fixedshare).
  `td7_selves/debt.py`, with another measure of take-off, puts it at 1.4k to 7.9k own steps in eight lives.
- **The change says which want moves, not whether it will pay.** In v1, v1_pitchenc and v4 forward pitch is first by change as well (from 0.9k to 3.7k own steps). It got only 5.5k to 6.7k own steps there and never paid. Nobody can say from
  these data whether it would have. No want in them reached a large change, was practised for long and still did not pay, so "large change, then pay" is never put to a test it could fail.
- **Before a want has moved, nothing tells it apart**, and moving takes 2k to 7k own steps. For 34 wants that is about 70k to 240k steps to learn it of all.
  Later correction: this holds for recorded pay and change only. How free a coordinate looks under random acting puts pitch first before any practice, in 20 of 20 seeds, so no life has to move all 34 (`benchmarks/practice_critic/RESULTS.md`, part 3).
- **The chances are wrong just before the rise.** The usable step gave forward pitch a chance of 0.003 to 0.14 at its lowest, at 3.7k to 12k own steps, in the very lives where it then paid. Where a want did get 20k more own steps, chances
  under 0.1 came true in 7% of cases (said: 2%), chances of 0.1 to 0.3 in 48% (said: 18%). Nearly all these cases that came true are forward pitch, and neighbouring times are not independent.
- **The barely tried wants fill the top.** At 100k life steps wants with less than 1k own steps get 0.2 to 0.3, the ones with 2k or more get 0.10 to 0.20. The order comes from the prior, not from evidence.
- Among the 4 to 11 wants with at least 2k own steps the usable step ranks forward pitch 1, 1, 1, 1, 2 and 3 at 50k before it pays. This field was chosen afterwards, and change alone gives 1 in all six.

**Looked for afterwards** (`chain.py`; not a test). Two updates per want, change as a function of practice, then pay as a function of change, older practice counting less, nothing shared. 50k before it pays forward pitch is
first in five of six lives and second in the sixth, with 0.9 to 5.6 times the next chance; among the wants with at least 2k own steps it is first in all six, with 3.1 times or more. So the route over change is the better one. But it forecasts all wants no better than "no change" at
20k (+0.03), covers 61% for forward pitch at 50k, and gave forward pitch 0.01 to 0.04 at its lowest too. In fixedshare it was too sure the other way: chances of 0.7 to 0.9 came true in 51%.

### 3. What this means for the price

- The spread of the usable step can go into a price. Its chance that a want leads somewhere cannot: before the want moves that number is the prior, and shortly before the rise it is too low.
- So the price of an unmoved want must rest on the prior, and a first small stretch of practice should be paid for by the prior alone. What to look at afterwards is the change reached, not the pay.
- `BamdpPracticeForecast.lean` says how much this matters. An error in the mean loss of the next practice costs itself. An error in the chance of what it shows costs `N` times as much, `N` the number of practices in the life.
  A chance of `1 / N` per practice that the forecast leaves out halves the price and does not show in `n` practices with chance at least `1 - n / N` (`half_price`). The scores here cannot rule out errors of that size.

### Limits

- One paying want, one task, one seed. The versions differ, and the two runs of v3 are one life. Six lives with the same want are not six independent cases.
- All models were told how much practice each want would get. The plan that handed it out favoured wants that moved, so practice, change and pay are tied together by the plan.
- One network serves all wants. After forward pitch pays, others start to roll, so "practice of one skill leaves the others as they are" fails here.
- Well-practised dead ends exist in two lives only: height up and down and backward pitch in v4 and fixedshare, 21k to 74k own steps each.
- The course model was scored at every fourth time, and it corrects for carry-over from the stretch before, which these outcomes do not. Its scores are no verdict on the replay.
- "Change only" and "neither" still start from the present pay, as every shared step forecasts the change of pay. They are not evidence without pay.
- In the shared steps a past forecast counts 5k / horizon on top of the tenth for other lives, since forecasts 5k apart share their outcomes. This was not written down beforehand.
