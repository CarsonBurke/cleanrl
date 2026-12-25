# How much doubt comes back when TD7 changes its encoder?

`BamdpLearned.lean` charges every rise of log det P at an encoder change as information that must be bought again, and `fads_loss` shows
a case where only those rises cost a constant loss per episode. This measures the rises on a real TD7 encoder on HalfCheetah.

## Written before the run

**What is measured.** phi is the last hidden layer of the fixed encoder plus a constant (257 numbers), as in `td7_infogain_v1`. P is rebuilt
from the whole stored life. "Fall" is how far log det P is below the prior. At each encoder change both encoders see the same stored life, so
new data can't hide a rise. Rises are summed; drops at a change are reported but, as in the proof, never credited.

**Scale.** For each encoder, phi is divided by its root mean square length over the life stored at its own change, and p/v = 100 throughout
(the middle of `info/snr` in `td7_infogain_v1_control`). So the prior doubt about an average lived step is always log(101), and multiplying
all features by a number changes nothing. Checks with other choices: p/v of 10 and 1000; mean removed before scaling, with
the constant kept at its own weight; features whitened on the
25,000 random first steps (removes nearly any linear change of features); one scale fixed at the first network; p/v refitted to the held-out
error; every phi at length one.

**Main case.** A belief that takes the newest encoder once per episode, from the first trained encoder on.

**Thresholds.** R = summed rises / total fall at the end of the life. The same ratio is taken for the doubt log(1 + phi'P phi / v) about
uniformly random actions on lived states: summed mean rises / (prior doubt - final doubt).

| R | reading |
|---|---|
| at most 0.1, both | harmless: the learning term of the bound grows by less than 5% |
| 1 or more, either | encoder changes give back as much as the whole life taught; an encoder-based belief needs gating |
| between | a real cost, not decided by this run |

If R is below 1 but rises still outrun new data in the second half of the life, that is reported as "not settled", since R then grows with
the length of the life.

**Guess.** R above 1. Late in `td7_infogain_v1_control` one episode taught 0.1 to 0.4 nats, while the total moved by tens between logs.

## Result

Run `runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259` (mlq 46469, 1M steps, seed 1; 17.6k at 1M, the control it was cut from
16.6k), measured by `measure.py` (mlq 46472). Tape: 3,896 encoders and the whole life, 5.1 GB in the run folder. All numbers in `doubt.npz`.

**By the thresholds: between, and not settled.** With a change after every episode R = 0.30 for log det P and 0.007 for uniformly random
actions. The guess of R above 1 was wrong. In the second half of the life rises still outrun new data 4.7 to 1 (370 against 79 nats).

| a change every | total fall | by data | rises | drops | R | second half: rises / data
|---|---|---|---|---|---|---|
| 250 updates | 2602 | | 3269 | 4558 | 1.26 | |
| episode (main case) | 2602 | 836 | 779 | 1182 | **0.30** | 4.7 |
| 2 episodes | 2601 | 833 | 327 | 732 | 0.13 | 1.9 |
| 5 episodes | 2599 | 828 | 82 | 490 | 0.031 | 0.43 |
| 10 episodes | 2599 | 804 | 32 | 464 | 0.012 | 0.15 |
| 20 episodes | 2597 | 776 | 12 | 470 | 0.005 | 0.01 |
| 50 or 100 episodes | 2600, 2585 | 715, 646 | 0.0 | 522, 575 | 0.000 | 0.00 |

Nats, main scale. The total also holds the 1363 nats already there at the first change counted.

- **The rises are mostly jitter.** From 270k steps on, one change moves log det P by 1.7 nats in the mean, up about as often as down, and neighbouring
  changes are correlated at -0.5, which is what a steady level with fresh noise on every encoder gives. The sum of rises therefore counts changes. It
  hardly depends on how much is known.
- **R grows with the life.** 0.06 at 125k steps, 0.17 at 514k, 0.30 at 1M; it passed 0.1 at 240k. If the second half's pace held
  (0.76 nats per episode), it would reach 1 near 3.5M steps. That is an extrapolation.
- **In the bound.** A whole life can hold 3308 nats at this scale. 779 on top raises the square root of the learning term by 11%; with a change
  every 5 episodes 1%.
- **The scale of the features hardly matters.** R in the main case is 0.24 to 0.39 for the six other choices with a fixed p/v, and 0.02 to 0.06 with a
  change every 5 episodes.
- **Refitting the noise does more harm than changing the encoder.** With p/v taken from the last five held-out errors, as `td7_infogain_v1` does,
  R is 3.1 for a change every episode and still 1.3 every 5 episodes. That estimate runs between 27 and 314 (5% to 95% of single episodes),
  and each move shifts all 257 directions at once. The proofs have a fixed v, so this is outside them.

### Actions the policy did not take

Second half of the life, a change after every episode; doubt = log(1 + phi'P phi / v), prior about 4.6.

| pairs | doubt | data takes away | rises | drops | rises / data |
|---|---|---|---|---|---|
| taken | median 0.0002, 99% 0.0020 | 0.00011 | 0.0026 | 0.0027 | 23 |
| uniformly random | median 0.0012, 99% 0.0045 | 0.00040 | 0.0111 | 0.0110 | 28 |
| random corners | median 0.0020, 99% 0.0071 | 0.00064 | 0.0169 | 0.0167 | 26 |

- **No sign of the `fads_loss` pattern.** Of 8 million uniform pairs none went from below 0.05 to above it at a change, of 8 million corners two did. The
  doubt of a pair doubled in 2 of 10,000 cases. A change lifts the doubt of an average pair by about 1.5% of its level, and the next one takes it back.
- **R = 0.007 says little here, and the threshold for it was badly chosen.** 97% of the fall of this doubt had happened by the first change, so the ratio
  was bound to be small. Rises / data is the telling number, and it is large.
- **A small part stays.** For random actions rises exceed drops by 0.00011 in the second half, about a quarter of what data took away. A one-seed
  difference of two sums a hundred times larger, so weak evidence.

### Is an older encoder worse?

Changing less often is only free if older features still fit. `staleness.py` (mlq 46636, planned after the result above, its 5% limit written
before it ran) fits a ridge readout on the whole life with the encoder of L episodes ago and predicts the next episode. 88 tests from 127k steps on. Error over the newest encoder's:

| age in episodes | state change | reward | reward, second half |
|---|---|---|---|
| 5 | 1.002 | 1.002 | 0.999 |
| 10 | 0.998 | 1.018 | 1.007 |
| 20 | 0.996 | 1.020 | 0.994 |
| 50 | 0.994 | 1.069 | 0.984 |
| 100 | 1.006 | 1.222 | 0.982 |

Standard errors are 0.002 to 0.009 for the state change and 0.005 to 0.007 for the reward up to age 20 (0.04 at age 100). Up to 20 episodes nothing is lost.
Older encoders lose on reward early in the life only.

## What follows

Give the belief its own copy of the encoder, renew it every 10 to 20 episodes, rebuild P then, and keep p/v fixed. That brings R to 0.012 or
less on the main scale and to 0.02 or less on every scale with a fixed p/v, at no measurable loss of fit. No test of each new encoder is needed for this. A belief that follows TD7's own changes
(every 250 updates) and refits the noise, as `td7_infogain_v1` does, has R near 4.

## Limits

- One task, one seed, one life of 1M steps, one feature layer. The intervals were read off the same run they are recommended for.
- The policy did not use the belief. A bonus would send it where doubt is high, and `fads_loss` needs exactly that feedback, so the absence of marked
  actions here doesn't rule it out for an exploring agent.
- `swell` in the proof is a mean over lives; this is one life.
- Only log det P was measured, not how far the readout moves at a change (`jolt`), which the proof charges as well.
- The proof needs features whose best readout is exact up to a charged misfit. The reward's 0.3% and the state's 2% unexplained share are not
  converted into that charge.
- Rows with long intervals end up to 73 episodes before the end of the life.
- Random actions were taken on lived states only, not on states the policy never reached.
