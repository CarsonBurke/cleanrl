# Does the successor agent's value teach the current agent to remember?

Let x include the physical state or sufficient belief, mutable agent weights and any remaining budget. Hold the rule that generates actions and weight changes fixed while evaluating it. For a finite lifetime with a terminal boundary, or a bounded discounted task with γ < 1, the expected return satisfies

    V(x) = E[r + γ V(x') | x].

Changing the mutable weights changes x'. All valuations still use the same return units. If different agents can redefine success without reference to actual reward, matching their predictions has no such interpretation.

## Evaluation, improvement and verification

A rule that always forgets and a rule that always remembers can both have zero expected Bellman error under their own value functions. A squared sample residual also includes noise. Minimizing that noise can favor predictable failure. A learning rule needs a separate reason to prefer better returns.

At an internal write decision, let h contain the evidence available immediately before the write, and let w be a proposed update. The relevant counterfactual quantity is the expected return given h and *intervening* to choose w, with subsequent decisions following the current rule. Merely knowing the average return of agents that happen to have a particular memory after the write may be insufficient. The two can differ when compressing the history discards what makes the write correct.

One possible implementation learns a conditional write policy p(w | h). Sample a write and save its local score, the derivative of its log probability. Reinforce it using later reward minus a baseline independent of this sampled write conditional on h. A running sum of scores needs no graph through the history. For a fixed rule and undiscounted terminal return, the expectation of that return times the accumulated score gives the policy-gradient contribution of the sampled writes. This assumes all relevant parameter dependence enters through the sampled choices, or that other derivative terms are handled separately. It does not justify detaching arbitrary deterministic recurrent dynamics. Variance can grow with time.

## Two tests

Both tests use γ = 1, a single fixed terminal reward and real decisions that can change the answer. They provide the memory register and structure of its update. They test credit assignment, not the discovery of memory architecture. They use no neural critic and do not establish behavior for unrestricted self-modifying neural networks.

**Overwrite task.** A fair bit is shown once. Write it with probability p, otherwise retain a random bit. Each of H independent distractors overwrites memory with a fresh fair bit unless the agent retains memory with probability q. The answer is the final stored bit. Success has expectation

    J = 1/2 + p q^H / 2.

At any fixed time, conditioning on whether the stored bit is zero or one gives the same expected terminal reward J. The representation-only value is constant across all visited steps. It has no expected one-step TD signal to reinforce a correct write. Yet changing p or q changes J. The write-logit derivative is p(1−p)q^H / 2. With p = q = 1/2 and H = 512 that derivative is about 9.3e−156.

The [forward-score experiment](../scripts/benchmark_writer_credit.py) compares the same 600 training updates under several delay distributions. Each independent replica sees 1,024 episodes per update. Long-only examples receive more simulated steps. Short training stops at 32 distractors. A curriculum progresses from 1 to 512. The terminal objective never directly tells the optimizer which writes were correct. The held-out scores use the analytic expectation at the fitted probabilities. During training a single fallback bit suffices because the final overwrite is independent of the choices. The simulator draws every retention decision. [Contracts](../tests/test_writer_credit.py) check the sampled gradient against the analytic result.

**Toggle task.** An initially displayed sign is multiplied by H random signs. A register must be flipped or retained according to each sign. With write accuracy p and per-toggle accuracy q, expected terminal success is

    J = 1/2 + (p − 1/2)(2q − 1)^H.

A [tabular critic](../scripts/benchmark_belief_horizon.py) uses either the register alone or a training-only reconstruction of the correct sign from the terminal reward, final answer and recorded toggles. One synchronous sweep propagates one edge. A separate score update improves the policy using estimated action consequences. [Contracts](../tests/test_benchmark_belief_horizon.py) differentiate the closed form only as an independent check.

At p = q = 1/2 every positive length has zero gradient in both logits. Randomly mixing positive lengths alone cannot fix this symmetry in expectation. An immediate test can teach the write. A one-toggle test can then teach the adjustment. For H ≥ 2 alone the adjustment derivative at chance is still zero, even after learning to write. The roles of coverage, prerequisite skills and usable verification are distinct from the horizon of the nominal objective.

## Results, seed 1

All jobs used the AMD GPU through mlq with limit six. Job 870 evaluated the overwrite rule using exact success probabilities averaged over eight independently trained replicas. Job 872 passed both gradient and retention contracts.

| Training delays | Accuracy at 512 | Accuracy at 1,024 |
|---|---:|---:|
| 512 only | 50.00% | 50.00% |
| 1 to 32, then 32 | 98.48% | 97.08% |
| 1 to 512 in powers of two | 99.68% | 99.44% |
| Same progression, score trace decay 0.95 | 97.38% | 95.10% |

Job 873 tested the toggle policy on 32,768 held-out episodes per setting. Job 874 passed four timing and gradient contracts. With the reconstructed state and the local policy improvement step, results depended strongly on initial toggle reliability. The initial write probability was 0.5 in every arm.

| Toggles | Initially 97% reliable | Initially 99.5% reliable |
|---|---:|---:|
| 1 | 99.28% | 99.37% |
| 8 | 99.12% | 99.46% |
| 32 | 99.26% | 99.30% |
| 100 | 49.91% | 99.61% |
| 256 | 50.35% | 99.73% |

At 256 toggles, the first nonzero write-logit gradient was 3.30e−8 versus 0.0191. The local update used 4H + 256 synchronous sweeps, so the signal had time to arrive in both arms. A critic with access only to the current register failed at both reliabilities. The TD-only control never changes the policy by construction. It illustrates the distinction between prediction and improvement, and is not a test of every possible shared-parameter TD architecture.

These tasks establish a counterexample to the sufficiency of the prediction equation and a constructive example of transfer without backpropagation through time. They leave open how to discover useful intermediate tests and a suitable state representation on an unfamiliar task.

## Where the small gradient comes from

[Job 882](../scripts/benchmark_horizon_optimizer.py) reran the 256-toggle test with unit-step ascent and Adam (learning rate 0.03, epsilon 1e−8), both for 1,280 updates. At p = 0.5 and q = 0.97, the exact initial write-logit gradient was 3.301190071e−8. The first nonzero TD estimate after 257 zero updates was 3.301190068e−8. The terminal score estimator with 256 trajectories had initial standard error 0.015625.

| Signal | Unit-step ascent | Adam |
|---|---:|---:|
| Analytic gradient | 50.00% | 99.89% |
| Reconstructed-state TD with improvement | 50.00% | ~100% |
| Terminal scores, replicas reaching 95% | 7/16 | 2/16 |

Success probabilities use the learned logits. The analytic and TD arms use highly informative gradient estimators. The comparisons equalize update counts, not sample budgets or tuning. Both analytic and TD arms stayed at chance when both initial probabilities were 0.5. The tiny gradient at q = 0.97 is real but the earlier failure of fixed ascent is optimizer-dependent.

## Costly memory

[Job 885](../scripts/benchmark_persistent_writer.py) tests the terminal objective directly. A write costs 0.1 now. Each distinct distractor type has a hidden binary retention rule. A single incorrect retention decision erases the useful evidence. One successful final answer pays one. The expected return is

    0.5 + p (0.5 × probability of surviving all distractors − 0.1).

Independent decisions with per-type success qᵢ survive with probability (∏ᵢ qᵢ)^B, where B is the number of repetitions per type. A single rule drawn per episode survives with probability ∏ᵢ qᵢ. This changes the joint distribution of decisions. Both use the same objective and optimizer. Simulation uses exact binomial counts and the independent final fallback bit. Repetitions of a persistent rule have identical effect, so a single sample per type suffices. This task deliberately has no further hazards after choosing the right rule.

| Types | Independent, 512 decisions | Rule sampled once per episode |
|---|---:|---:|
| 1 | 0.4998 | 0.8989 |
| 4 | 0.4998 | 0.8986 |
| 16 | 0.4998 | 0.4998 |
| 16, staged subsets | 0.4998 | 0.8870 |

The staged arm uses random subsets of 1, 2, 4, 8 and then 16 types over 600 updates. It supplies easier training tasks and uses the same terminal feedback, with no labels for individual decisions. Numbers are analytic expected returns averaged over 16 trained replicas. At a fee of 0.6 or with an uninformative cue, the single persistent rule learned to skip writing. [Two gradient checks](../tests/test_persistent_writer.py) and the six original checks passed together in job 886. Jobs 882, 885 and 886 used limit six.

## Removing the fee and separating the causal effects

Let each wrong retention choice erase the cue with probability h. A write succeeds only if the evidence survives. Given independent retention decisions, write probability p, retention probability q, delay H and fee c,

    S = (1 − h (1 − q))^H
    J = 1/2 + p (S/2 − c)
    dJ/d(write logit) = p(1 − p) (S/2 − c).

The fee is an artificial intervention. The natural terminal-only case uses c = 0. The exact gradient at p = q = 1/2 and H = 512 follows.

| Erasure probability h conditional on a mistake | Free write | Fee 0.1 |
|---|---:|---:|
| 0 | +0.125 | +0.100 |
| 0.01 | +0.00960 | −0.01540 |
| 0.10 | +4.91e−13 | −0.0250 |
| 1 | +9.32e−156 | −0.0250 |

A cost can create an incentive to avoid writing, while a succession of destructive updates makes the positive gradient undetectable even for free writes. A pure delay with safe storage has no attenuation in the undiscounted objective. In the earlier toggle task there was never a fee. Independent errors in the intervening decisions made the final answer almost independent of the first write. Neither toy establishes that actual neural weight updates have the same survival law.

## A reward-grounded update for the writer

At a write opportunity, h_t denotes the information available just before the write, including any evidence already observed. Sample w_t from Uφ(. | h_t). For a fixed rule during the rollout let g_t be the local derivative of log Uφ(w_t | h_t). The exogenous task score R is observed **after** the final write. At a budget T, maximize J(φ) = E[R]. With no additional parameter dependence the exact score identity is

    ∇J = E[R Σ_t g_t].

The stochastic state transitions after the write enter through their realized consequences. No derivative through the sequence of internal states is required. This estimates the expected return of the sampled writer and is not automatically a derivative for a deterministic write map.

Let B_t denote any scalar estimate computed before write t. Use its identical stored value wherever the terms below meet. Set B_T = R. A forward implementation needs only an accumulating score and consecutive value predictions.

    e_t = e_(t−1) + g_t
    update_estimate = Σ_t e_t (B_(t+1) − B_t)
                    = Σ_t g_t (R − B_t).

The equality holds path by path. The baseline term vanishes in expectation since E[g_t | h_t] = 0. Detach the differences from the gradient graph and freeze φ during sampling. The scalar forecasts may be inaccurate or change after writes. A self-induced increase that fails to improve realized reward is cancelled by later corrections. Reward received before a write is sunk at that decision. For intervening rewards after writes, add the appropriate reward to each difference and set the final baseline to zero if the final reward has already been counted.

This is a policy gradient for internal choices. It is not the gradient of the squared TD loss. A decayed or truncated trace generally loses the exact cancellation. If the same trainable parameters also directly choose external actions, include their likelihood scores or other valid derivatives. An optimizer that changes shared parameters through a separate prediction loss can still change behavior. The identity gives neither a low-variance guarantee nor a guarantee that useful counterfactuals have been sampled.

## Matched ablation results

[Job 893](../scripts/benchmark_write_cost.py) paired 16 independent learners per setting with shared random draws across conditions, 512 steps, 600 Adam updates, 512 episodes per learner per update. Accuracy is the expected match rate of each fitted stochastic policy, averaged across learners. It excludes the fee so both columns measure the same outcome.

| Erasure probability given a retention mistake | Free write | Fee 0.1 |
|---|---:|---:|
| 0 | 99.905% | 99.904% |
| 1% | 99.134% | 62.057% |
| 10% | 53.046% | 50.000% |
| 100% | 50.000% | 50.000% |

The rerun of the original single-rule binomial simulator also gave 50% accuracy with either fee under independent decisions. The free policy wrote 51.865% of the time versus 0.232% with the fee. Those frequencies are sensitive to sampling noise when the cue is almost surely erased.

[Job 894](../tests/test_write_objective.py) enumerated all eight outcomes of three internal decisions. The middle decision modifies the forecast by −50, 0 or +50 with no effect on reward. All three tests matched the exact return gradient with the verified trace, including zero expected credit for the forecast-only decision. Both jobs ran via mlq with parallelism limit six.

## HalfCheetah verification over eight writes

The [writer](../cleanrl/ppo_continuous_action_verified_writer_v1.py) samples three adjustments for each of four parameter groups after each PPO update. They change step size, direction and retention of Adam's first moment. Only the sampled adjustments enter the learner. The writer has 39 parameters shared across groups. PPO, its optimizer state and the environments continue across verification boundaries.

Let r₀ be raw reward averaged over the rollout preceding the first write and rⱼ the mean after write j. With gⱼ the score of that write, the update before Adam is the sum of gⱼ × (r₈ − rⱼ₋₁). The [immediate control](../cleanrl/ppo_continuous_action_verified_writer_myopic_v1.py) uses gⱼ × (rⱼ − rⱼ₋₁) on the same schedule. The frozen control still samples adjustments with zero latent means. None of the conditions charges for writes or erases memory.

Each full block spans 8,192 steps per environment. Only the first write has all eight rollouts ahead of it. The last write has one. In particular, changing the retained momentum alone can first affect behavior after the next PPO update. Its immediate score therefore has zero expected reward signal conditional on the history and independent sampling. This gives a concrete reason to test delayed credit. Even a positive return difference would require a separate intervention to attribute it to momentum.

The estimator targets final rollout reward conditional on the state entering each block. It omits consequences across block boundaries. The last writer update is measured but has no opportunity to affect training rewards.

### Seed 1 results

All five mlq jobs used limit 6. Contracts passed in jobs 902 (eight tests) and 905 (one test). The three HalfCheetah-v4 runs used 16 environments and two environment threads. Raw rollout means matched through rollout nine and first differed on rollout ten. The writer moved at every completed boundary in both learning arms and never moved in the frozen arm.

The common endpoint is step 5,930,624, after 45 full blocks. The terminal column averages the 45 raw verification rewards scaled by 1,000. The episode column averages completed episodes in the million steps up to this endpoint. The final column uses the last 20 episodes of completed 8M runs only.

| Writer | Job | Mean terminal × 1,000 | Episode mean | Final 20 |
|---|---:|---:|---:|---:|
| Eight-write | 903 | 3,944 | 5,287 | — |
| Frozen | 904 | 4,303 | 5,651 | 6,079 |
| Immediate | 906 | 4,893 | 7,056 | 8,381 |

Autocull stopped 903 at about 6M after it fell below 80% of the historical lifetime_writer_frozen_v2 reference at the 3M and 4M checkpoints. Job 904 was the matched control. Jobs 904 and 906 finished 60 full blocks plus six writes.

On the immediate arm's first 45 blocks the mean cosine between immediate and full gradients before Adam was 0.554. One dot product was negative. The median ratio of the delayed component's norm to the immediate gradient norm was 1.17. This measures disagreement along the immediate trajectory. It cannot distinguish noise from genuine delayed effects. A single seed and an eight-write objective give limited evidence about optimizing the entire training run.

## Direct optimizer and critic of proposed weights

[Direct writer v1](../cleanrl/ppo_continuous_action_direct_writer_v1.py) replaces the external optimizer on both PPO networks. The [shared rule](../cleanrl/shared/direct_writer.py) reads each parameter, its gradient history, the last applied change, row and column context, parameter identity features and rollout information. A 288-parameter network shared across coordinates predicts a bounded residual for every weight, bias and gain. The initialization favors the bias-corrected first moment divided by the RMS gradient. The writer can learn to change or reverse that direction. The step scale, moment features and unit-norm matrix constraints are still designed in advance.

A single Gaussian perturbation of the rule controls ten successive full-batch PPO epochs. Write u = φ + σ ε, where ε is standard normal and σ is 0.012. For each rollout store the input and actual output of its first weight change. Let C(u) be the critic's prediction of subsequent improvement from this pair, and Y the observed terminal rollout mean less the pre-write mean. The gradient contribution is

    dC(u)/dφ + (Y − C(u)) ε / σ

The derivative holds the incoming state fixed. Gaussian integration by parts makes its expectation cancel the subtracted critic score in the correction. The remaining expectation is the gradient of the sampled rule's block objective. This relies on the critic being fixed before observing labels from the current block. Recompute just the first proposal to differentiate C. The other nine epochs affect Y but have no explicit input to C. Fit C on actual proposals after computing the gradient. Gradients do not flow through the learner's history.

The [path-only ablation](../cleanrl/ppo_continuous_action_direct_writer_path_v2.py) keeps just dC/dφ. It trades the correction for reliance on learned slopes. A good predictor of Y can still have poor slopes, especially when most predictable variation comes from the training stage. The raw arm keeps Y ε / σ. The frozen control executes the same algorithm without modifying φ. Adam trains the rule and critic only. All four runs use the same seed, model initialization and rollout noise scheme.

### What the direct comparison identifies

Jobs 914 and 918 (limit 6) checked the writer on GPU, first five tests then all seven, including reconstructing the outer gradient vector from the optimizer's first moment. Job 919 (limit 1) checked graph capture against ordinary compiled execution. All tests passed. All four trainers produced identical rollout reward means for nine rollouts. The tenth follows the first possible change to the writer. The frozen rule still changes every learner parameter and still samples noise.

The critic receives 486 examples but only 61 distinct verification endpoints. All eight examples in a full block share a terminal observation. The critic sees the first proposal per rollout and has no explicit input counting how many writes remain. Even an accurate forecast of overall learning progress would not establish the marginal effect of changing one weight. In job 915 the mean squared error of predicting improvement was 0.06867 versus 0.06995 for predicting zero. The RMS norm of the corrected gradient was 99.0% of the uncorrected gradient on those same trajectories. This is a second-moment comparison, not an estimate of the variance at a fixed learner state.

The score for each rule draw has 288 components. With standard deviation 0.012, unit Gaussian noise gives a score with RMS Euclidean norm sqrt(288)/0.012 ≈ 1,414. A scalar residual multiplies every component. Noise in directions unrelated to performance can dominate. The aggregate norm alone cannot establish that cause. Replicated counterfactual continuations from identical learner states would distinguish useful slopes from incidental correlations.

All four HalfCheetah-v4 jobs finished the 8M budget with seed 1, limit 1, 16 environments and eight environment threads. The 4M column uses a ±50k window. The final column averages the last 20 episodes.

| Run | Job | 4M | Final |
|---|---:|---:|---:|
| direct_writer_v1_frozen | 916 | 6,987 | 8,598 |
| direct_writer_v1_raw | 917 | 5,353 | 6,300 |
| direct_writer_v1_learned | 915 | 5,256 | 6,057 |
| direct_writer_path_v2 | 920 | 3,549 | 4,480 |

Learning the rule hurt on this seed across all three estimators. The direct derivative alone was weakest. This comparison leaves the reliability of local weight slopes and sensitivity to the initial rule unresolved.

## Credit through observed behavior

[Job 921](../scripts/benchmark_write_mediation.py), limit 1, asks when terminal credit can be assigned through a single weight write. Let u be a randomized write, A the next batch of responses, R the eventual payoff, and F(A) a predictor fitted on separate completed histories. With history fixed, assume the only dependence of F on u is through A. Then

    E[F(A) × score(u)] = E[F(A) × gradient_u log p(A | u)]

for a location-family Gaussian write u = φ + σ ε. This follows by differentiating E[F(A)] first by the write distribution and then by reparameterizing that same draw. The full rule adds (R − F(A)) × score(u) to the response gradient. Each response score may subtract a baseline independent of that response conditional on u. The independent Bernoulli probes here allow leaving out one answer at a time. In a sequential rollout future states depend on actions. The corresponding likelihood must cover every affected action, and a future-dependent leave-one-out baseline can be biased.

One response predicts an immediate success that is detrimental to final payoff. A second helps. An optional third coordinate is used only for a later read. This synthetic payoff is deliberately linear in response rates and there are no intervening learner updates. The predictor sees 8,192 training histories. Evaluation uses 65,536 other histories, 288 write coordinates and 128 responses per active coordinate.

At σ = 0.012 the correct third gradient is 0.08333 when the hidden read matters. Response-only credit gives exactly zero there. The corrected estimate was 0.08217 (standard error 0.00481). Mean squared Euclidean gradient error fell from 1,319 to 438 per draw. At σ = 0.25 it fell from 8.78 to 2.94. The first coordinate received negative credit in both settings. The remaining error is large. Two of three additive effects were fully observable by construction. These tests check the identity and its blind spot, not the fraction of real learning mediated by next-rollout behavior.

## HalfCheetah with credit through observed behavior

The [mediated writer](../cleanrl/ppo_continuous_action_mediated_writer_v1.py) uses the fixed initial neural optimizer for nine full-batch PPO epochs. A stochastic learned rule makes the tenth update to every actor and value parameter. Its incoming state is therefore independent of that rollout's fresh perturbation. This changes how often the learned rule acts relative to direct_writer_v1. Only comparisons within this new family isolate the estimator.

For each write, let X be next rollout mean reward minus the preceding rollout mean and Y be the same difference using the final rollout of the block. The forecast F = c X uses a slope per remaining horizon estimated on completed blocks by least squares through the origin, shrunk toward a pooled slope and bounded to [−1, 1]. In the last slot X equals Y, so c is exactly one. That slot is a useful test of the response-gradient implementation but gives a guaranteed reduction in residual error. Report the other slots separately.

The response contribution is c times the derivative of the next policy's log probability of each observed action, weighted by the sum of rewards from that action onward in its lane, centered by the pre-write mean and divided by the total sample count. This works because the environment and observation normalization operate separately per lane, with policy weights held fixed throughout collection. The derivative recomputes exactly one weight update. The correction is the write score times Y − c X. It preserves the signal from effects outside the next rollout, including changes to value weights that do not immediately alter behavior. Host Beta draws are clamped, so using the continuous log density on boundary samples is approximate.

Every run logs both gradient norms on the same trajectories. Compare their root mean squares before Adam. The across-block second moment mixes gradient signal and noise as training progresses. It does not isolate variance at a fixed state. The same caution applies to using forecast error to infer usefulness. X and Y share the pre-write baseline, which can produce correlation even without a causal effect of X on Y.

### Mediated writer results

All three HalfCheetah-v4 runs finished the 8M budget, seed 1, 16 environments, eight threads, parallelism limit 1. Jobs 922 and 926 (limit 1) passed the initial four and expanded five GPU tests respectively. The final-slot test independently accumulates policy scores forward and checks the entire writer gradient. Each arm matched through rollout nine, diverged at rollout ten, and reproduced all 486 final writes exactly. About four per million native action components were at the clamp thresholds.

| Variant | Job | 4M ±50k | Last 1,000 episodes | Last 20 episodes |
|---|---:|---:|---:|---:|
| mediated_writer_v1_learned | 923 | 7,418 | 9,261 | 9,448 |
| mediated_writer_v1_raw | 924 | 6,962 | 8,570 | 8,840 |
| mediated_writer_v1_frozen | 925 | 6,947 | 8,533 | 8,534 |

Relative to the raw estimator the corrected gradient RMS was 0.852, 0.852 and 0.858 respectively on the three trajectories. For 923, forecast squared error fell 21.7% relative to predicting zero improvement over the first seven slots of all 60 complete blocks. The action gradient RMS was 0.69% of the residual gradient RMS. This result cannot isolate whether the derivative itself helped versus subtracting the forecast. The comparison is one seed. Updates to the rule remain sparse, with 61 boundaries and only 60 subsequent opportunities to use a revised rule.

## Streaming updates

[Streaming v1](../cleanrl/ppo_continuous_action_stream_writer_v1.py) updates the actor, critic and a predictor of reward and normalized observation changes before drawing the next action. Each synchronous step contains 256 lanes. An 8M budget includes 256,000 transitions for stochastic phase warmup and allows 30,250 updates. The first step has no earlier write to grade. The frozen version keeps writing learner parameters using the initial rule.

The [streaming rule](../cleanrl/shared/stream_writer.py) has eight learned coefficients shared across actor weights and another eight shared across value and predictor weights. Each coordinate reads its own gradient, moments, previous change and value. On the next transition the actor receives a policy gradient weighted by a one-step TD error. The critic receives a bootstrap prediction loss and an auxiliary observation and reward loss. These are distinct objectives. The auxiliary prediction task is a design choice, without a guarantee of improving return.

For write f, the running sensitivity propagates the derivative of f with respect to its rule, plus gamma times the surviving sensitivity of the incoming weights. Matrix normalization projects both terms onto the tangent space. The contraction with a fresh loss gradient gives an online approximation to credit. This drops derivatives through measured gradients, optimizer statistics, and previous data. It is a different estimator from the block-terminal likelihood correction. At gamma 0.99 a direct sensitivity surviving unchanged for 100 steps carries a factor of approximately 0.366 before normalization. A large trace norm does not imply that its direction is useful.

[Delayed v2](../cleanrl/ppo_continuous_action_stream_writer_delayed_v2.py) keeps a rolling 32-step buffer. The predictive head gets immediate feedback. Starting at step 32, each step trains the actor and value network on the oldest action once with GAE and a clipped ratio to its behavior policy. The last 31 actions do not mature before stopping. The advantage uses estimates made at collection time and stops at episode boundaries. The policy and value networks drift during that window. The clipped update approximates an on-policy gradient. This variant also changes advantage normalization and clipping, so differences cannot be attributed solely to delay.

All streaming jobs used seed 1 and parallelism limit 1. Jobs 931, 932 and 935 passed five rule tests, one graph integration test and two delayed-window tests respectively. At 2M steps, job 933 (stream_writer_v1_learned) scored 774, 934 (stream_writer_v1_frozen) 245, and 936 (stream_writer_delayed_v2_learned) 1,417. The earlier mediated writer scored 5,370 at the same point with a different learner. Job 933 was culled after a plateau at 3.95M. Jobs 934 and 936 were stopped for weak matched-step returns at 2.31M and 2.48M, respectively. The latter was still improving. No final-score extrapolation is warranted.

## Streaming the terminal objective

[Streaming mediated v1](../cleanrl/ppo_continuous_action_stream_mediated_v1.py) separates when evidence arrives from when the terminal label exists. The inner optimizer changes actor and value weights after each vector step using ten PPO samples per lane drawn from a 128-step moving window. GAE uses up to 32 already observed errors and respects resets. The outer rule receives only the raw average over the last 1,024 transitions per lane in an 8,192-step block. Its learning signal is independent of the inner learner's GAE formula. A shorter last block uses the same final window when possible.

For each write let b be the immediately preceding raw mean, X the next raw mean minus b, s the sampled rule score, p the derivative of the next action log density times centered reward averaged over lanes, and c a coefficient fitted on previous blocks. The [streaming accumulator](../cleanrl/shared/stream_mediated.py) keeps three vectors:

    A += s
    B += s b
    D += c (p − s X)

On observing the terminal mean R the gradient is R A − B + D. This equals the sum of all individual contributions using the same observations. It uses constant space for terminal credit. The moving PPO window is separate. Last-step writes use the fixed prior because the new action would fall outside the objective. No writes or past gradients are replayed at verification. Only the preceding proposal is reconstructed to evaluate its action derivative. The rule parameters are held fixed within the block. This preserves a conditional finite-horizon objective and leaves credit beyond the block unmeasured.

The 128-lane run has 61,500 online vector steps, seven complete blocks and a final 4,156-step block under the 8M budget. This reduces the number of statistically distinct terminal verifications compared with 16 lanes. Job 968 (limit 1) passed four [GPU contracts](../tests/test_stream_mediated_v1.py), including the gradient identity, a two-write exact expectation, raw terminal reward timing and replay across block boundaries.

### Updating the writer between terminal observations

[Streaming mediated v2](../cleanrl/ppo_continuous_action_stream_mediated_v2.py) uses the same learner and schedule as v1. Let φ be the rule at the start of a block. Each sampled rule is u = φ + d(history) + σ ε. After each response accumulate the sum and sum of squares of c p per coordinate, where p is evaluated at the actual sampled u. The new d is a bounded, normalized step in the accumulated response direction. It can change the next write immediately. Each component is bounded by the outer learning rate (0.002).

Holding the realized past writes, actions and rewards fixed, d has no additional dependence on φ. In particular it never receives ε, the write score, or a difference from φ as input. Therefore the conditional log density derivative remains ε / σ. Effects of early writes on later adaptation enter through the earlier score terms. The terminal update starts from the saved φ and replaces the provisional change, without undoing changes to the actor, value network or environment state. It estimates the gradient of the adaptive rule's terminal reward conditional on the state entering that block. The estimate does not include consequences beyond the block.

The first transition in a block has no outstanding sampled write. The last transition grades its predecessor but has no further sampled write in that block on which to use the provisional change. Count logged provisional changes separately from the number that can influence actions.

Job 970 (stream_mediated_v1_learned, limit 1, seed 1) scored 5,152 at 2M, 6,314 at 4M and 6,979 at 6M versus 5,370, 7,418 and 8,806 for job 923. It was stopped at 6.95M. All six block verifications matched the independently logged raw reward within 0.000005. The RMS gradient ratio was 1.00025 across those blocks. The corrected estimate showed no practical reduction in that second moment. The first block contributed most of the squared norm. Each sampled rule affects a single update, and its immediate reward measurement contains one time step per lane. Those differences from the rollout experiment prevent a clean causal comparison.

Job 974 (limit 1) passed both provisional update tests. Job 975 (limit 1, seed 1) scored 2,969 at 1M and 5,086 at 2M. Both full blocks recorded 8,191 provisional changes, zero logged replay mismatch and raw terminal means within 0.000008 of the independent host calculation. The second block ended at 5.435 mean raw reward versus 5.504 for v1. I stopped the comparison at 2.44M because the early advantage had disappeared and neither streaming variant led the rollout reference. This is a matched early comparison on one seed.
