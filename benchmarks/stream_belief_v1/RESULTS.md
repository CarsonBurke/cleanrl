# Is a KDA-style belief over long-term value honest on a real HalfCheetah stream?

One run (`stream_record_v1`, job 46259, seed 1, base v5 plus recording). Belief from the last 60 updates before t0 on four lanes, 1,024 fixed random
features, key phi(s,a) - 0.99 E phi(s', pi_k). Tested on the discounted outcome of policies the run really played 0 to 100 updates later.
Only five values of t0, so treat small differences as noise. `calibrate.py` is superseded by `calibrate_v2.py`.

- **Stated uncertainty is wrong by a factor of about 500 to 950.** Every transition counts as independent evidence, and the model error is shared by all of them.
- **One fitted scale does not rescue it.** From start states its log loss is no better than a constant (6.45 against 6.41, Bayes mean); along the path slightly better (6.47 against 6.61).
- **Measuring the error from whole episodes fixes the size** (errors 2 to 3 stated deviations from start states) but does not clearly beat a constant either.
- **Policy distance (KL) ranks the errors best** (rank correlation 0.47 to 0.68). With a fitted floor it wins by about 1 nat at t0 = 60 and 120 around the recent
  average outcome, then loses badly at 380, where the outcomes fell short by more than Gaussian noise fitted on earlier times allows.
- **The mean barely predicts improvement.** After t0 = 120 the error from start states is 84.5, against 89.9 for repeating the recent average.
- The first version suggested LSTD could predict policies 100 updates ahead. That did not survive: it depended on the feature width, and evidence under
  independent noise picks a near-singular setting.

Verdict: this belief should not drive exploration. The planning rule needs a belief whose evidence is whole episodes and whose doubt grows with
distance in behaviour, with noise that allows occasional failed episodes.

## Independent review (corrects the verdicts above)
Scored against a fresh replay of all 487 recorded policies, 32 ordinary episodes each. One training run, so intervals do not cover other seeds.
Scripts are in `/var/tmp/redteam_stream/` and are not part of the repo.
- **The ridge caused much of the LSTD failure.** `calibrate_v2.py` picked it by marginal likelihood for a different estimator. Picked on held-out lanes,
  start-value rmse 10 updates ahead is 17.1 (477 with the old rule, 28.9 for a recent average, 17.7 for a time curve). At 30 ahead: 38.2, 1196, 47.8, 26.7.
  Its errors are still about 2 stated deviations.
- **`episodes.py` could not answer its question.** After update 60 the policies' true mean rewards do not measurably differ around a smooth trend, so
  "knowing the policy adds little over time" was not a test of the belief.
- **Policies the learner never produced:** an importance-weighted advantage, clustered by episode, predicts a cut in action noise well (+0.70 against a true
  +0.77, n = 20). It fails for much more noise (-1.21 against -2.96).
- **Nothing ranks unfamiliar directions of equal size** (within-update r between -0.06 and -0.17, where truth noise would allow 0.7 to 0.8). Directed exploration
  needs exactly this.
- **Data that trained a policy overstates its gain:** +0.46 predicted against +0.006 true; +0.03 with that rollout left out.
