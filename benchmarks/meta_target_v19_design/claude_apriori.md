# v19 a-priori design (Claude)

## What most limits the students

Information per update, not the rule. At matched KL and update count, the fixed rule reaches 9k with 16384 samples per update but 5.2k with 2048. That gap is gradient quality alone (actor direction, critic advantages, or both). v18 fits each 2048-sample rollout from scratch, with no momentum and no data reuse, so every update spends its 0.002 KL on one noisy estimate. As returns rise, the true gradient shrinks while noise stays roughly constant, so late in life a fixed KL mostly random-walks. That would explain why the teacher's +800 fades by ~1500 updates: per-sample credit cannot recover signal the batch lacks. Confident in this; less so in the actor/critic split.

## Size and shape of each update

- **Shape:** the teacher's credit, fitted over a replay of the last R rollouts, not just one. The teacher reads each sample's age and log(pi_theta / pi_behaviour), so it learns its own off-policy correction. At 0.002 KL per update, data 4-8 updates old is nearly on-policy.
- **Size:** set by evidence ("move only what is optimal"). Split the batch into env halves A and B. gA^T F^-1 gB is an unbiased estimate of the signal |g|^2 in the Fisher metric; its ratio to gA^T F^-1 gA estimates SNR. Shrink the step by it per direction in the 10-dim CG Krylov basis (Bayes-optimal for a noisy quadratic), so insignificant directions don't move. One global scale stands in for the return's curvature; the teacher learns it.
- The 40x KL inflation is short-horizon bias (Wu et al. 2018): over 20 updates, bigger steps always look better. Fix the horizon, don't cap the step.

## Credit over hundreds of updates

Delayed, discounted cotangent: start window w's reverse sweep from G_w = sum over j = 0..H of mu^j g_{w+j}, not just g_w, the meta-critic policy gradient at window end. An update earns credit when it aligns with the true return's future ascent directions, so collapsing concentration or plasticity gets penalized. This is exact within windows and treats the cross-window Jacobian as identity, which is reasonable at small KL. Cost: store ~10 windows of segment inputs and sweep each one H windows late; the sweep count is unchanged. True return only; no ES or bootstrapping. It cannot capture data-mediated exploration value, since rollouts aren't differentiated.

## Build first

Fixed-rule replay plus SNR-scaled step, without meta-training: tests the main hypothesis cheaply, strengthens the baseline either way. Then the teacher on replay with delayed credit.

## Cheapest discriminating experiments

Single student, 1953 updates, fixed rule unless noted.

1. Replay R = 1/4/8 with truncated IS, and momentum beta = 0.9, at KL 0.002. R = 8 at >= ~7.5k means noise is the limit; ~5.2k points to staleness or the critic.
2. Critic on 16384 samples with actor on 2048, and the reverse. Assigns the 5.2k-vs-9k gap.
3. Offline on v18 checkpoints: SNR over age from two independent rollouts. SNR near 0 by ~1500 updates explains the fade.
4. KL 0.001/0.004/0.008 at R = 1 vs SNR-scaled at matched mean KL.
5. Meta: H = 0 vs H = 10 with a free step size. Prediction: requested KL stays flat and late-age gains appear. If KL still inflates, the identity approximation is too weak; next try longer exact windows.

## Uncertainties

- Replay may be critic-bound.
- At H = 10 the cotangent sums ten noisy gradients, which may swamp the alignment signal; mu needs tuning.
- SNR shrinkage may be too timid early, when bold steps pay; the learned global scale should absorb that.
