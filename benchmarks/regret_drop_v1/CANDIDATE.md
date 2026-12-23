# Candidate (unproven)

1. Belief is trained only to be honest: from what it had written by time t, the network predicts what happens next (reward and next state).
   Each moment of one life is a training example, with the gradient flowing back through the writes.
2. To act, it imagines: samples outcomes from its own predictions, writes them into a temporary copy of its weights, and acts as that later self.
   No bonus, no value output. The spread of imagined selves is the covariance the user described.
3. Regret = difference between what the imagined (or later real) self does and what the current self would do.

Exact beliefs, imagining k = share * pulls-left outcomes of EVERY arm, then acting greedily (future_self_v1.py):
two arms H=60: share 1.0 2.054, 0.5 1.965, 0.25 1.867, 0.1 1.737, 0.03 1.626. Known arm 0.6, H=60: 1.703, 1.638, 1.565, 1.449, 1.430.
Known weak points: share is a free setting; in the limit of long imagination this is Thompson sampling (predictive resampling);
step 1 may just be a sequence model plus model-based RL; whether hindsight labels train step 1 any better than raw outcomes is unknown.
