# Why is a linear memory too sure on a long life, and which write is not?

`memory_features` found it: on the 1M-step life P is far too small with features that never move. A factor on P, fitted afterwards, hid it. Here the cause is looked for, and a write that removes it.
Recorded lives only, HalfCheetah-v4, seed 1. No training run.

## Written before any number was seen

**Terms.** The memory is written every step (or every 20-step window) with noise `s²`. It is then held fixed for a block of episodes. `r_e` is the mean error of episode `e` of the block, over `n` windows.
Mean square of `r_e`, in five parts:
- *white*: `s²/n`, with `s²` from differences of neighbouring errors, which a slow error does not enter.
- *known doubt*: `s² x̄ L⁻¹ x̄'`, what P claims, between two episodes of the block.
- *together, new*: what the episodes of a block do not share, less white. Errors that go together within an episode.
- *together, old*: the same kind of error in the episodes already written makes the estimate worse than P says. From the scores of whole episodes (`x̄ L⁻¹ (∑ s_e s_e') L⁻¹ x̄'`, `s_e = ∑ x r` over an episode, block mean of `r` taken off) less the known doubt.
- *lasting*: mean of `r_e r_e'` over pairs in a block, less both doubts. An error that stays from episode to episode and that whole episodes of evidence do not explain: misfit seen from a moving policy, or a readout that really changes.
The *excess* is what P and white do not claim: together (new + old) + lasting. The shares of the two causes are shares of the excess.

**Data.** Used before: *ahead* (tape, mean pay of the next 20 steps, windows of 20), *one* (tape, reward and change of all coordinates in one step, every 20th step), *v7*, *v8* (to 350k), *relived*. In *one* the physics never changes, so a lasting error can only be misfit; in *ahead* the outcome also hangs on the policy to come.
Features never move: 1024 random ones, bandwidth and `lambda` by evidence on the first tenth. Blocks of 10 episodes, on the tape also 50.

**Planted, on the real states of *ahead***, noise of one window 1, readouts drawn from the prior:
- *plain*: exactly linear, white noise.
- *together*: plain, and one draw for each episode with variance 0.3; and a second kind, errors with correlation length 10 windows.
- *misfit*: another random function of the state, bandwidth half of the memory's, white noise; beside it, in the same memory, a pay that is exactly linear.
- *moving*: linear, the readout moves with a half-life of 100 episodes.
The test is trusted only if *plain* has an excess under 10% of the mean square, *together* gives at least 80% of the excess to together, *misfit* and *moving* at least 80% to lasting, and the linear pay beside the misfit stays plain.

**Reading.** At least 80% of the excess on one side: that is the cause. Else both, with shares. If together is the cause, one write per episode must be honest (60 to 76% within one width, 90 to 98% within two) for means of 1, 10 and 50 episodes, and in each third of the life. If lasting, it must fail at 50 and fail more in the last third.

**Writes.** All online: what is chosen, is chosen from the past alone.
- S: every step. F: S with a factor on P per outcome, fitted on the last 100 episodes.
- R: S, with the doubt from the scores of whole episodes, and noise from whole episodes.
- E: one write per episode, mean features and mean outcome, noise from the errors of the last 100 episodes.
- M: E, and the readout forgets: covariance between the readouts of episodes `i` and `j` is `2^(-|i-j|/h)` of the prior. `h` (3 to 1000 episodes, or never) and the prior's size by the likelihood of the forecasts so far, per outcome.
- C: M written in fifths of an episode, with a share of the noise common to the episode, also chosen by likelihood.
- H: the last episode's value, width from past changes. HM: no features, only a level that forgets, as in M.

Scores from the first tenth on: shares within 1 and 2 widths for means of 1 and 10 episodes (50 on long lives), squared error over that of H, and log loss.

**Choice and test.** On the lives above, among writes honest at 1 and 10 episodes in most data sets, the one with the least log loss. Then frozen, grids and all, and read once on lives I have not opened: *ppo* (`stream_record_v1`, another learner, 4 bodies side by side, 2M steps, about 1,900 episodes; 20-step windows, pay), *v7 late* (375k to 1M, 26 policies with 25 episodes each, pay and 17 changes per want) and *relived 2* (another 100k steps with learning).
The test is passed if it is honest there at 1 and 10 episodes, and at 50 on *ppo*, and its error is below H.

**Guess.** *ahead*: both, about half each. *one*: mostly lasting. Practice lives: together. E is honest for one episode everywhere, since its noise is read from whole errors, and too sure at 50. M is honest and wins, with `h` around 100. Linear features cannot do without forgetting on a long life.

## Second round, written after the lives used before were read and before a new one was opened

What the first round showed (jobs 47063 to 47076). On *ahead* 90% of the excess of S is lasting, yet E, one write per episode, is honest at 1, 10 and 50 episodes and has an eighth of the squared error of S. The likelihood never chose to forget there. So the lasting error is not a readout that moves, and my reading "lasting, then E must fail" was wrong. R, which keeps the estimate of S and widens it for errors that go together, is not honest.
And the planted *misfit* did not behave as I demanded: only 11% of its excess is lasting. A misfit differs from episode to episode with the states met, so it looks like errors that go together. By my own rule the split cannot tell those two apart. It can tell both from errors that last.

**New guess at the cause of the lasting part.** Inside an episode the outcome follows the state in one way, between episodes in another: the policy is not in the features, and it moves state and outcome together. Steps are 50 times as many as episodes, so the inner relation wins the estimate, and it is wrong for whole episodes. No width repairs that; leaving the inner differences out does.
Tests:
- *context*, planted: linear, and in addition a second readout, of the same size, on the episode's mean features. It should copy *ahead*: S lasting (over 80%), R and C not honest, E honest.
- Every write on every planted case. *moving* should break E at 50 episodes and not M.
- Readouts fitted on the differences inside episodes alone and on episode means alone, each asked for both. If the guess is right, on *ahead* the inner readout has a larger error on episode means than S, and the readout of means a larger one on inner differences than the mean.
- Horizon: mean pay of the next 1, 5, 20 and 50 steps, from the same states. With 1 step the physics decides alone and the policy to come plays no part. If the policy is the hidden thing, the lasting share grows with the horizon from near zero.

**Frozen for the new lives**: M, `writes.py` as it is (1024 random features, bandwidth and `lambda` on the first tenth, `h` and prior size by past likelihood from the grids there, noise from 100 episodes). By the rule set above it is honest on 4 of 5 sets (*ahead*, *one*, *v7*, *v8*; *relived* has .88 within two), E on 2, F on 1, all others on none. All writes are shown for comparison.
Practice lives have a few episodes with errors of many widths, where the simulator is close to breaking; I expect them to spoil the log loss on *v7 late*, not the shares.

## Third round, written after the test on new lives and before the runs below

The test was not passed. M has .61 / .89 on means of 10 episodes and .50 / .86 on means of 50 on *ppo*, and .64 / .86 on single episodes on *relived 2*. Its errors are far below H and below S. The mean square of its errors on *ppo* is 1.0, 1.5 and 2.2 times the claim at 1, 10 and 50 episodes: something is left that neighbouring episodes have in common. (On *ppo* four bodies live side by side under one policy.)
Everything from here on is after the test and proves nothing about new lives.

**Question.** Is what is left short, so that a write per longer stretch repairs it, or does it last?
`after.py`: forecast errors of E, each block of 50 episodes with the memory held. *Growth* at `g`: `g` times the mean square of means of `g` neighbouring errors, over the mean square of single ones; 1 for white errors. And one write per `g` episodes, for `g` = 1, 2, 5, 10, 25, 50, each asked for means of 50.
**Reading.** Growth that levels off at some length, and writes at least that long honest at 50 (size, mean square over claim, within 0.6 to 1.5, as there are only about 36 blocks): errors that go together over episodes. Growth that still rises at 50, or no write honest: lasting.
**Planted on the states of *ppo***: *plain*; *neighbours*, plain with 30% of the noise of whole episodes in a part with correlation length 10 episodes; *misfit* as before.
**Guess.** Levels off near 20 to 30 episodes; the write per 25 or 50 is honest.

## Fourth round: one write, written before it was run

Narrowed to one question: is there a single write whose width is honest over a whole life. The runs of the third round were dropped before any of them started.

**What the theory asks for** (`BamdpTogether.lean`): one row for each error that is on its own, and after each row the doubt that the readout's move adds, `P += q I`. If the noise and `q` are not below the truth the claims cover it for ever, with no factor (`moving_honest`). M could not say this: its forgetting ties the size of a move to the size of the prior (`q` about 1e5 / h), so with the large prior that the data wants the smallest move on offer was far too large, and it chose none.
**W**: one row per episode, mean features and mean pay. Covariance between episodes `i` and `j`: `x_i x_j (size + q min(i, j))`, noise 1, all times a level from the last 100 whitened errors. `size` 1 to 1e5, `q` 0 or 1e-6 to 10 in decades, by the likelihood of the past forecasts, one episode ahead. Nothing is fitted to widths of longer means.
Asked for means of the next 1, 10, 50 and 200 episodes with the memory held.
**Honest**: 60 to 76% within one width and 90 to 98% within two; where there are fewer than 100 blocks instead a mean square over claim of 0.5 to 1.7.
**Plan.** Tried on *ahead* and *ppo*, both seen. Then frozen and read once on *log*: `prior_gate_log_v1_base`, a recorded life of 8M steps, 16 bodies, about 8,000 episodes, never opened by me. Passed if honest at all four lengths with an error below that of the last value.
**Guess.** W chooses `q` above 0 and is honest at 50 on *ppo*. At 200 I do not know: 16 bodies share a policy, so neighbours go together, which a readout that only wanders holds in part.

Frozen after *ppo* and *ahead* (jobs 47188, 47189), before *log* was opened: `whole.py`, sha256 49b01a56204faeab. On *ppo* W is honest at 1 and 10 episodes, and at 50 (36 blocks) and 200 (8 blocks) by the mean square; on *ahead* too, but for 200, where there are only 3 blocks.

# Results

One body, one seed. Shares within one and two widths; *size* is the mean square of the errors over the claim, 1 is right.

**Why P was too sure.** Not a readout that moves, and only in part errors that go together. On *ahead* 90% of what S does not claim lasts from episode to episode, but one row per episode is honest there with an eighth of the squared error. A readout fitted inside episodes has over 100 times the squared error, on episode means, of one fitted on means (.0171 against .0001). The lasting share of the excess grows with the horizon of the pay: .11, .19, .90, .97 at 1, 5, 20 and 50 steps. So: the policy to come moves state and pay and is not in the features, the relation inside an episode is not the one between episodes, and 50 times as many rows make the wrong one win. (Jobs 47063 to 47076, 47094 to 47101.)
In the one-step outcomes, where physics decides alone, only 7% of the excess lasts. That part looks like errors that go together.

**What the planted cases could tell apart.** *plain*, *together* and *moving* came out as demanded. *misfit* did not (11% lasting, 80% demanded): a misfit looks like errors that go together. *context* did not copy *ahead* in the split (4% lasting), but did in the writes: S too sure, one row per episode honest.

**Widening does not repair it.** On *ahead*, means of 10 episodes, within one and two widths: S .00 .00, factor per outcome .07 .71, widths from whole episodes .00 .08, one row per episode .66 .97. Letting the evidence of S halve every `h` episodes (47126): the best `h` for the error (30) has 5 times that of one row per episode; the best for the widths (1) 24 times.

**First test on new lives (47128 to 47131): not passed.** One row per episode, with forgetting tied to the prior: *ppo* .68 .95 at 1 episode, .61 .89 at 10, .50 .86 at 50. *v7 late* .71 .94 and .69 .94. *relived 2* .64 .86 and .67 .90. It never chose to forget, as the smallest move on offer was too large.

**W: one row per episode, and a move after each row.** Blocks in brackets.

| life | write | 1 episode | 10 | 50 | 200 |
|---|---|---|---|---|---|
| *ahead*, seen | W | .73 .95, size .94 (880) | .66 .95, 1.02 (88) | .53 1.00, 1.17 (17) | .00 1.00, 2.38 (3) |
| | no moves | .74 .95, .93 | .66 .97, 1.05 | .53 .94, 1.45 | .00 .67, 3.26 |
| *ppo*, seen | W | .69 .96, 1.04 (1772) | .65 .96, 1.10 (178) | .83 .97, .88 (36) | .62 .88, 1.28 (8) |
| | no moves | .69 .95, 1.03 | .60 .89, 1.53 | .56 .81, 2.49 | .25 .50, 5.07 |
| ***log*, new** | **W** | **.69 .95, 1.02 (7148)** | **.68 .95, 1.02 (715)** | **.83 .99, .54 (143)** | **.92 1.00, .27 (36)** |
| | no moves | .69 .95, 1.02 | .62 .90, 1.37 | .59 .84, 2.00 | .44 .67, 4.09 |

(47188, 47189, 47196.) On *log*, 8M steps, W had `q` = .001 (.01 early on) at every point looked at from a quarter of the life on. Size in the thirds of the life, one episode: 1.01, 1.03, 1.02. Squared error over that of the last value: .0004, .0002, .0002, .0008; below that of the write without moves at each length.

**By the rule set beforehand the test on *log* is not passed**: honest at 1 and 10, too wide at 50 (1.4 times) and 200 (1.9 times). It is never too sure there, which the write without moves is from 10 episodes on. In the sense of the theorem, true mean square not above the claim, it holds within chance at all four lengths (1.02 at 1 and 10). A readout that wanders freely goes further in 200 episodes than this one did; one that is pulled back would claim less. That is a guess and was not tried, as *log* is now seen.

**Limits.** The forecast is given the mean features of the episodes it is asked about, so it is no claim made before they are lived. All widths are in units of a noise level read from the last 100 errors. `size` and `q` are found by likelihood; the theorem takes them as given. 1,024 random features of state and action; the learner's own were not used. The last value is a weak yardstick here. Practice lives have about 100 to 650 episodes with rare huge errors; W was not run there.
