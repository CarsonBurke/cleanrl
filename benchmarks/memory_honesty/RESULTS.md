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
