# Direction v1: do measured effects of whole-policy pushes tell us which policy to try next?

Saved actors from one recorded PPO life (seed 1), pushed along 8 random directions and 8 directions of its own path, each push held for whole ordinary
episodes. `effects.py` (jobs 46314, 46316) measures returns, `choose.py` (job 46317) picks a new policy from them and scores it on 64 fresh
episodes.

## Measured effects (6 updates, size 0.15)
- Slopes repeat between halves of the episodes with r 0.69 to 0.94 in 9 of 12 cells (the others 0.05, 0.34, 0.52), and between updates 5 to 20 apart at
  about 0.4 to 0.9.
- Almost no push helps. Of 192 pushed policies, 1 beats the unpushed one by more than two standard errors. In 94 of 96 directions both signs lose.
- Losses are partly collapses: at late updates the mean change is -1,300 to -1,650, the median -900 to -1,150, the lowest tenth -2,500 to -3,200.

## Choosing a policy (gain over the unpushed policy, mean of 6 updates)
| 8 random | 8 path | all 16 | all 16, half | all 16, double | shuffled | opposite |
|---|---|---|---|---|---|---|
| -263 | +76 | -184 | +17 | -1,207 | -560 | -2,799 |

- Path directions gain +452, +103 and +174 at updates 60 to 80, and lose 40 to 121 at updates 240 to 260.
- The reverse step is far worse than a shuffled one, so the slopes do carry the sign.

## Reading
The trained policy sits near a local top along these 16 directions. Slopes mostly say which side falls off faster. A learner that jumps to
the top of a fitted parabola is not supported late in life. One seed, one learner that ends near 7.8k, 16 directions of about 0.15 relative size: this does not
say what larger or structured changes would do.
