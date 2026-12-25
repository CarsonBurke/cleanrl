# Kernel measure v1: written before any gradient was computed

Known beforehand: only that logged streams contain an upright and an inverted (on-its-back, low-return) mode in some runs.

**Theory under test.** change in log p(x) = eta * sum_y K(x,y) A(y), K = tangent kernel of whole-rollout log-probability,
A = rollout return minus mean. A valley is a good x whose right side is negative because rollouts like it did badly.

**Unit of analysis**: a rollout (1,000-step episode); updates use 16 rollouts, as the trainers do. Intervals resample rollouts and batches.
**Cleaning**: each update's changes over held-out rollouts are residualised on [1, surprise(x)], surprise = sum_t log pi + entropy,
which removes the common normalisation shift and any concentration/entropy change.
**Good** = top quartile of return, bad = bottom quartile.

Counts AGAINST the theory:
1a. Tangent with the real displacement: held-out rollout correlation with the actual change < 0.8, or sign agreement < 80%, at the full update.
1b. The formula itself (rollout K and rollout A): correlation with the actual change < 0.3, or an interval touching 0.
2a. Suppression is not real if good held-out rollouts fall no less and no more often than under advantages shuffled across rollouts,
    or if changes of the same good rollout under disjoint halves of the updates are uncorrelated (no persistent valley).
    Persistent valley = good rollouts whose mean change over other batches is negative at 10% false discovery rate, more than under shuffling.
2b. "Caused by look-alikes" fails if negative contributions to suppressed good rollouts come from the most state-similar quartile
    no more than from any other, or if similarity-weighted neighbour advantage does not predict the change.
3.  Kernel structure is irrelevant to gaits if root-mean-square cosine is the same within and across modes.
4.  Context does not shape K if own context gives the same similarity structure as another stream's context.
5.  Preconditioning does not help if held-out P(fall | good) and corr(change, return) do not improve over the plain gradient and Adam.

## Amendment, after seeing the memoryless results (post hoc)
The full update on g97 showed good rollouts falling 72% of the time with corr(change, return) = -0.47. The regression on
surprise does not remove the per-rollout expected change, which is exactly -KL(old||new) summed over that rollout's states
and differs between rollouts. Added a second reading that adds that KL back, and a full update with shuffled advantages.
Both readings are reported; the thresholds above are unchanged. `measure_v1_frozen.py` is the script as first run.
