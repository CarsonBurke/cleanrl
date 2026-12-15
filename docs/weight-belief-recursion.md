# Recursive value of a write

Can an agent learn to pay for information whose first benefit comes much later? In a controlled binary task, training the writer on short-delay questions about *other sources* changed the payoff from a source queried only after 128 steps. This effect came from a shared retention coefficient.

## Task and information available

A hidden sign is equally likely to be positive or negative. Before seeing a clue, the agent is offered a source and a price uniform on [0, 0.8]. The four sources tell the truth with probability 0.90, 0.10, 0.65 or 0.50. A purchase costs the price immediately. It gives a sign, which the writer can encode in the single mutable coefficient of a Gaussian response policy. Each intervening observation is independent standard Gaussian noise. The terminal action has mean w and standard deviation 0.25. Reward is 1 − (action − hidden sign)². All scores include the purchase cost. There is no internal fee for storing or retaining anything.

A purchased sign is multiplied by a learned coefficient for its source. Each subsequent write produces a w + d noise, where a and d are learned and |a| ≤ 1. The same a and d apply across all sources. The optimal response mean given a purchased sign is the sign times 2p − 1. The optimal gross premium is (2p − 1)². It is 0.64 even for the actively misleading source. The acquisition policy compares the fitted expected improvement against the price before seeing the clue.

## Gradient contract

[Training code](../scripts/weight_belief/recursive_v1.py) fits the terminal boundary from 65,536 independent trials with randomized response weights and noisy actions. The value fit regresses payoff on a quadratic basis in w at fixed observed evidence. Its analytic derivative supplies one estimator. The direct gradient fit regresses payoff multiplied by the Gaussian action score on an affine basis. Neither uses the hidden sign as a critic input. A separate source-calibration measurement uses revealed signs as a diagnostic only.

At a remaining delay h, the marginal value obeys

    G_h(w,e) = a E[G_(h−1)(a w + d noise, e)]

The implementation evaluates the analytic powers of this one-step map. It does not learn the recursion from scratch. The writer gets local derivatives of each write multiplied by the corresponding detached G. Adam trains its six coefficients. No PPO, online gradient descent on w, or backpropagation through a lifetime is used in training. The training simulator supplies conditional weight samples for every position, including free access to informative training examples. The agent faces real purchase choices at evaluation. The critic has the recorded source and clue for training and computing expected offer values. The policy at the quiz uses only w.

At w = 0.25 with perfect retention and a positive clue, the needed gradients for the truthful and reversed sources are +1.1 and −2.1. A critic given only this intervened weight cannot choose both correctly. This distinction matters when calling a weight a belief. During interventions the weight can disagree with the evidence. [Four tests](../tests/test_weight_belief_recursive_v1.py) check this ambiguity and compare local credit with exact differentiation through all nuisance outcomes for small horizons.

## Results

Job 979 ran the main comparison. Job 980 ran the [matched diagnostics](../scripts/weight_belief/diagnose_v1.py). Job 981 ran the tests. Job 982 ran [transfer](../scripts/weight_belief/transfer_v1.py). All four used GPU, seed 1 and mlq limit 1. Expected net rewards integrate out action noise, nuisance and the hidden sign on 32,768 matched offers. This avoids mistaking a favorable draw of terminal noise for an advantage over the oracle.

| Writer training, initial a = 0.94 | Expected net at 128 | Purchase disagreement with oracle |
|---|---:|---:|
| Oracle with the same response noise | 0.066756 | 0% |
| Mixed delays, derivative of V | 0.066718 | 0.455% |
| Mixed delays, directly fitted G | 0.066747 | 0.284% |
| No evidence in the gradient fit | −0.062500 | 42.709% |
| Immediate quizzes only | −0.117483 | 42.673% |
| Delay 128 only | −0.062506 | 42.709% |

Mixed writer training used delays 0, 4, 16, 64 and 128. For transfer, the reversed source always used delay 128. The other sources used either the same long delay or the mixed schedule. Training used identical source draws and terminal fits. The table reports gross payoff gain from buying the reversed source, before price.

| Initial retention | All sources long | Other sources mixed |
|---|---:|---:|
| 0.8 | 0.0000 | 0.6400 |
| 0.94 | 0.0000 | 0.6400 |
| 0.995 | 0.6400 | 0.6400 |

The terminal sensitivity multiplier is a^128. At 0.94 it is roughly 0.00036. At 0.995 it is about 0.526. The long-only failure depended on initialization. The mixed schedule allowed shared retention to be learned on shorter tasks. A separate retention coefficient for each source would remove that particular transfer path.

This is a structured single-weight demonstration. It does not establish that a neural agent will discover such sharing, infer a sufficient posterior from arbitrary histories, or learn useful gradients from only on-policy observations. The terminal critic is trained for all sources including the reversed one. The transfer restriction applies to the writer's delay schedule.
