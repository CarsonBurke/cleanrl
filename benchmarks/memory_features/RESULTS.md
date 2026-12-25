# Can a linear memory sit on features that a network keeps training?

`BamdpLeak.lean` says which write keeps the claims of one linear memory honest: along `P phi`, with the width of that write. It holds for features that stay. Here the features are layers of TD7 networks that go on learning.
This measures how far they move, and compares four ways to keep the memory going. No training run, and nothing here shows a gain in return.

## Written before any network was compared

**What was known.** `encoder_doubt`: on one plain life the last hidden layer of the encoder can be renewed every 10 to 20 episodes, with P rebuilt from the whole life, at almost no rise of doubt and no loss of fit. Not measured there: how far the readout
moves, what a linear map saves, the critic's layer, wants, whether widths are honest on later data.

**Data.** One body (HalfCheetah-v4), one seed.
- *tape*: the plain life of `encoder_doubt`, all 1M steps in order, networks every 100k. Critic trained on pay.
- *v7, v8*: practice lives. Networks every 100k, from 300k on every 25k. Their steps were not saved; `td7_selves/lives.py` lived 25k steps again with each saved policy. Main reading up to 350k, where the policies do not yet break the simulator. Critic trained on pay and on the change of 17 coordinates, for every want.
- *relived*: v8's first 100k steps lived again with learning, networks at 50k, 75k, 100k.
- For the moves alone also the saved networks of v1, v1_pitchenc, v3, v3_full, v4, v5, v11, fixedshare (v3_pitchenc has only one).

**1. Moves.** 20,000 fixed triples (state, action, want) from v7 and v8 up to 350k, for the tape 20,000 of its own steps. Between networks 100k apart, for the state code `zs`, the action code `zsa` and the last hidden layer of each twin critic, means taken off:
- *moved*: squared change over the variance of the new features;
- *rest*: what a linear map from the old features leaves of the new ones, fitted on half of the episodes, read on the other half. Also from new to old, and from the networks 100k to all later ones;
- *null*: the same rest when the map starts from an untrained network of the same shape, or from the raw input. If that is as small, "linear map" says only that both are smooth functions of the same state;
- *rest in widths*: the readout of the new features times the rest, over the median width of the memory's claim (one step outcomes, whole life stored so far).
A fixed random projection does not move at all, so it is the zero of this table and only its fit counts, in part 2.

Reading: a layer *can be carried* if the rest is at most 5% and at most one width.

**2. Ways.** Each stretch between two saved networks is forecast by the network saved at its start and a memory of everything before, in order, episode by episode, each written after it is forecast. Scored from the first swap on.
Outcomes: *step*, reward and change of all coordinates in one step (tape); *ahead*, mean pay per step over the next 20 steps (tape), and with it the mean change of 17 coordinates (v7, v8, relived; windows in which the want stays). Each outcome in its own standard deviation over the first stretch.
Memory `(lambda I + sum x x')^-1`, features scaled to root mean square length 1, `lambda` by evidence on the first stretch, then fixed. Noise: mean squared error of the stretch before.
- *(a)* random: cosines of random projections of state, action, want, 256 and 1024; bandwidth by evidence on the first stretch.
- *(b)* learned, rebuilt at each swap from all steps, or from 10% of them drawn evenly.
- *(c)* learned, carried. Evidence through the map, `G -> A G A'`, `c -> A c`, with A from 2,000 stored steps, bare or with evidence divided by `1 + kappa`, `kappa = (N / S) tr Cov(rest) / lambda`; and the literal version, map from new to old, `P -> B'P B + rho I`, `rho` the share of the rest of the prior. Also A from all steps.
- *(d)* all learned layers together (1024), projected to d = 32, 64, 128, 256 at random or by principal components, rebuilt.
- Marks: *first* network kept for ever; *nothing done* at a swap.

Scores: squared error over the variance of the outcome in that stretch; share within 1 and 2 widths of the forecast (68 and 95% if right); share of episode means within 1 and 2 widths of their claim, which looks at P and not only at the noise. Errors in a row are correlated, so this last one is read between ways, not against 68.
Cost: one write, one read, one swap, on the GPU.

**Which wins.** Among ways with 60 to 76% within 1 and 90 to 98% within 2 widths in most data sets, the smallest error, mean over data sets of the ratio to the rebuilt critic layer. Within 2% counts as equal and the cheaper wins. If none is honest, that is the result.

**Check with a planted truth.** Outcomes made by a fixed readout of the last network plus noise, carried through all swaps. There the real error of each claim is known, and `kappa` can be tested.

**Guess.** The critic's layer moves by more than its own variance in 100k steps and leaves 10 to 30% after a linear map, the encoder 5 to 10%, the untrained null 20 to 50%. Carrying is good for one swap and bad after several, too sure without `kappa`. Rebuilding from a million steps costs less than a second, so carrying
saves nothing that matters as long as the steps are stored. All layers projected to 128 lose less than 5%. Random features are best for one step ahead and clearly worse for 20 steps. Widths of learned features are too narrow on later stretches, since the policy moves too.

## Results

Jobs: moves 46921; ways 46924 (tape_ahead), 46925 (v7), 46926 (v8), 46928 (tape_step), 46946 (relived); added later 46947 to 46950 (`ways.py ... later`), 46995 and 46996 (`held.py`); cost 46969. The tape_step job took 17 minutes, far over the minute that was asked for; thin its steps before running it again.
`lambda` was tried down to 1e-6 after a first look showed one memory at the edge of 1e-4. Everything marked *later* was chosen after seeing the first table.

### 1. Moves

Squared change and rest after a linear map, as shares of the variance of the new features, between networks 100k steps apart. Range over the practice lives, and means over the tape.

| layer | practice lives: moved | rest | tape: moved | rest | rest in widths of the claim (tape) |
|---|---|---|---|---|---|
| state code `zs` | .06 to .43 | .003 to .032 | .05 | .001 | 6 to 12 |
| action code `zsa` | .08 to .48 | .010 to .052 | .06 | .003 | 13 to 22 |
| critics' last layer | .11 to .64 | .008 to .041 | .04, .03 | .006, .008 | 17 to 36 |
| fixed random projection | 0 | 0 | 0 | 0 | 0 |

- Nearly all of the move is linear. The null, a map from an untrained network or the raw input, leaves .08 to .37, 5 to 40 times more. So this is not only smoothness.
- From the network at 100k to all later ones the rest is .03 to .16 on the practice lives; on the tape at 1M it is .02 to .05, with .5 to .74 moved. Early networks move most: .14 to .27 in the first 100k steps of the tape that were compared, .01 to .05 later.
- Relived life, 25k to 50k steps apart: `zs` .17 moved and .007 rest, `zsa` .25 and .020, critics .34 and .033.
- The encoder does not hold still. Trained on the next state it keeps a smaller rest than the critic, trained on pay, but by a factor of 1 to 8, and `zsa` is not better than the critics on the practice lives.
- By the reading set before, **no layer can be carried bare**: the rest is at most 5% almost everywhere, but it is 6 to 36 widths. A memory of many thousand steps is far surer than the network is still.

### 2. Ways

Error as a ratio to the rebuilt critic layer, one number per data set. Networks 100k apart (v7 and v8 also 25k, relived one swap).

| way | v7 | v8 | relived | tape, 20 ahead | tape, one step | mean |
|---|---|---|---|---|---|---|
| **d all four layers, 1024, rebuilt** | .76 | .78 | .88 | .58 | .12 | **.62** |
| a random 1024 | .78 | .75 | .96 | .82 | .16 | .70 |
| d all layers, 256 main directions | .76 | .76 | .88 | .89 | .23 | .70 |
| d all layers, 256 random directions | .78 | .77 | .89 | 1.08 | .28 | .76 |
| d 128 / 64 / 32 main directions | .78 / .84 / 1.01 | .77 / .84 / .96 | .89 / .90 / .97 | 1.29 / 1.69 / 2.21 | .33 / .53 / 1.02 | .81 / .96 / 1.23 |
| a random 256 | .82 | .77 | 1.04 | 1.20 | .35 | .84 |
| b critic, rebuilt | 1 | 1 | 1 | 1 | 1 | 1 |
| b critic, rebuilt from a tenth | 1.01 | 1.02 | 1.06 | .86 | .84 | .96 |
| b `zsa`, rebuilt | .89 | .90 | 1.02 | 1.66 | .48 | .99 |
| c critic, map from all steps | 1.01 | 1.01 | 1.01 | 1.04 | 1.29 | 1.07 |
| c critic, map from 2,000 | 1.01 | 1.01 | 1.01 | 1.21 | 1.51 | 1.15 |
| c critic, map from 2,000, wider | 1.00 | 1.00 | 1.01 | .69 | .92 | .92 |
| c critic, back map plus rest | 1.04 | 1.03 | 1.04 | .85 | 1.10 | 1.01 |
| critic, first network for ever | .99 | .99 | .98 | 2.77 | .73 | 1.29 |
| critic, nothing done | 1.07 | 1.14 | 1.21 | 2.15 | 1.82 | 1.48 |
| *later:* 256 main, from the last stretch only | .76 | .75 | .88 | .64 | not run | |
| *later:* 256 main, from a tenth | .80 | .76 | .93 | .80 | not run | |
| *later:* critic, from the last stretch only | 1.00 | 1.02 | 1.00 | 1.17 | not run | |

**By the rule set before, (d) wins, without the projection: all four layers, rebuilt at each swap.** Without the tape's one step outcomes, which weigh much in the mean, it still leads (.75 against .82 and .83), and the 256 main directions rebuilt from the last stretch come within 2% of it (.76), a way found after the fact.
- What helps is more layers, more than any care at the swap. On the practice lives rebuilding and carrying the same layer differ by 1 to 3%.
- Random features of size 1024 are as good on the practice lives, where 18 outcomes are averaged. On pay alone they are worse there: error .037, .039, .050 against .022, .021, .015 for all layers at 1024; with a wider bandwidth, tried later, v7 gives .025 and the others stay. On the tape they are worse 20 steps ahead (.0044 against .0031) and better one step ahead (.0004 against .0009).
- 128 directions cost 2 to 3% on the practice lives and much more on the tape.

**Honest share of outcomes.** Within 1 and 2 widths: .67 to .72 and .92 to .94 on v7, v8 and relived for nearly all ways, "nothing done" included. .73 to .88 and .95 to .98 on the tape, where the noise falls through the life. The test I set does not tell the ways apart, because the noise makes up most of the width. No way passes or fails by it alone.

**Honest share of episode means**, which looks at P: .6 to .8 and .9 on the practice lives; on the tape .03 to .43 within one width. That is so for fixed random features (.19) and for rebuilds (.07 to .33) too. So on a long life P is far too sure **without any move**. P counts every step as new evidence, and that is wrong in at least two ways that I did not separate: a miss of the features that is the same from step to step, and errors that go together within an episode.
*Later:* one number per outcome that multiplies P, fitted so that the episode means of the stretch before had the right size, brings the tape (20 ahead) to .62 to .83 within one and .98 to 1.00 within two. The number is 37 to 800 there, 1 to 3.4 on the other three.

### Planted truth

Here the features do carry the outcomes, so only the move can spoil a width. Squared error of the memory in its own units, per direction; 1 is right.

| at a swap | v7, v8, relived | tape, 20 ahead: critic, `zsa` | tape, one step: critic, `zsa` |
|---|---|---|---|
| rebuild, or from a tenth | 1.0 | 1.0 | 1.0 |
| map from all steps | 1.01 to 1.02 | 1.7, 4.8 | 22, 80 |
| map from 2,000 | 1.03 to 1.12 | 13, 18 | 452, 406 |
| map from 2,000, wider by `kappa` | .83 to 1.05 | up to 2.3 | .92, .65 |
| back map plus rest | 55 and more | up to 1727 | 2597, 796 |
| nothing done | 9 and more | up to 2945 | 17607, 58811 |

The literal version, `P -> B'P B + rho I`, is not honest. The rest that the back map leaves is added to every variance but not to the readout, which is where the error sits.

*Later (`held.py`):* why a map from **all** steps still goes wrong after several swaps. It was fitted from the last network's features, and after the first swap the memory holds those of no network. Fitted from what the memory holds, the amount to add falls to zero, as `BamdpDrift.miss_best` says. Total squared error in units of the width, 257 being right; "move" is the part due to the features:

| | tape critic | tape `zsa` | v7 critic | v7 `zsa` |
|---|---|---|---|---|
| rebuild | 263 | 260 | 257 | 250 |
| map from the last network's features | 391, move 144 | 890, move 636 | 258, move .3 | 252, move 1.6 |
| map from what is held | 261, move 0 | 256, move 0 | 259, move 0 | 251, move 0 |

But that map needs the held features of every stored step, and whoever has the steps can rebuild. An amount computed without the readout is safe and far too large: 37,820 from the tables and the readout's length, where 144 was needed. Even with the readout known, the whole rest over the stored steps gives 3,957. `kappa` gives a usable width from a sample, by measurement and not by proof.

**What a move gives back.** log det of the evidence, critic's layer, rebuilt at each swap, `lambda` .01, 20 steps ahead. Tape: 653 learned over the life, against 648 with one network throughout; most swaps take a little and give nothing back. v7: 397 against 274, so the moves of the first 300k steps cost about 1.4 times the bits, 1.2 times in the rate. The bound of `life_moves`, `J + 1` times the room, is about 24,000 for the tape.

### Cost

Milliseconds on the GPU, shared with other jobs: median, and the least in brackets.

| | |
|---|---|
| one write, d = 256 / 1024, float32 | .29 (.15) / 4.6 (1.2) |
| 1000 steps at once, d = 256 / 1024 | 1.3 / 6.0 |
| 256 claims with widths, d = 256 / 1024 | .35 (.20) / 2.5 (2.4) |
| rebuild from 100k steps: critic layer, all to 256, all 1024 | 59, 65, 472 |
| rebuild from 1M steps | 464, 552, 3922 |
| carry by a map from 2,000 / 100k steps | 17 / 116 |

Sizes below 256 measured slower than 256 in this run, so the small numbers show who else was on the card more than the size. Every 100k steps, a rebuild of all 1024 costs at most 40 microseconds per step.

### Which guesses were wrong

- The critic's layer moves by less than its variance between networks 100k apart and leaves 1 to 4%, not 10 to 30%.
- Random features were not the best for one step ahead over all outcomes, only on pay; 20 steps ahead they were clearly worse on pay and on the tape, and not on the other outcomes.
- 128 directions lose more than 5% on the tape.
- Carrying saves nothing: right. Too sure without `kappa` after several swaps: right.
- Widths too narrow on later stretches: right on the tape, but it happens with fixed features too, so the move of the features is not the main cause. A policy that moves to new states is not excluded.

### Limits

One body, one seed. v7 and v8 are steps lived again with saved policies, 25k per network, so their memories are small (125k steps at most) and the tests of many swaps rest on the tape alone, whose critic is trained on pay for no want. Forecasts along the recorded life: whether a memory with these widths chooses better actions is not touched. Errors within an episode are correlated.
The multiplier for P was found on these data and needs a life it has not seen.
