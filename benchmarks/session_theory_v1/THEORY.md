# Near-optimal Bayes-adaptive control: what is proved, measured and open

N episodes in one fixed unknown world. V*_N is the best expected total return of any history-dependent policy.
Delta bounds the per-episode loss. d is the dimension of the unknown.

## Machine-checked
All files compile with no sorry and only propext, Classical.choice, Quot.sound.

| Statement | Where |
|---|---|
| Linear noiseless returns: optimism is within d Delta of V*_N, for every N and prior | `bamdp/Bamdp.lean` `optimism_near_bayes_optimal` |
| Thompson sampling gets d Delta only with the range taken ACROSS worlds; false with the within-world range | `bamdp/Bamdp.lean` `thompson_near_bayes_optimal`, `thompson_within_world_range_fails` |
| Deterministic dynamics s' = W phi(s,a): at most d suboptimal episodes for any horizon; within d Delta of V*_N against all within-episode adaptive policies (near-optimal planner: plus delta) | `neon/mdp/MDPTheory.lean` `linear_mdp_suboptimal_and_regret`, `bamdp_additive_bound_finite` |
| Value-only version, no model or planning: at most sum_h d_h suboptimal episodes, needs exactly realizable Q* | `neon/mdp/MDPTheory.lean` `ocp_card_suboptimal_le` |
| d Delta is tight, even for the Bayes-adaptive optimum against the clairvoyant | `neon/adversary/Needle.lean`, `SafeArm.lean` |
| Trying d spanning behaviors and committing earns the same constant | `neon/adversary/Core.lean` `spanner_then_commit` |
| Bounded regret in a fully KNOWN linear-feature world already solves SAT; a planner stuck at gap g loses gN | `neon/adversary/Planning.lean`, `Core.lean` |
| Exact consistency can become infeasible, or arbitrarily wrong, under any model error eps | `neon/robust/MisspecifiedLinear.lean` |
| Model error, no noise: fixed cost (2d+1)^2 S^2 L^2 Delta/(d eps^2) plus (2 + sqrt(8d)) eps per episode | same, `misspecified_linear_regret_asymptotic_sqrt_d` |
| Noise plus model error: sqrt(N)-type bound, GIVEN that the truth stays in the confidence region | `neon/robust/NoisyOFUL.lean` |
| Nonlinear classes: the same with eluder dimension, given the confidence diameter | `neon/robust/EluderRobust.lean` |

## Paper only
- The self-normalized concentration bound that supplies the confidence region (Abbasi-Yadkori et al. 2011).
- No polynomial-time agent can guarantee d Delta regret unless P = NP (follows from the SAT theorem).

## Measured
One training seed each. The simulator was used as a diagnostic only.
- Good gaits are chaotic: a 1e-8 state error reaches 0.1 in a median of about 34 steps. Fitted linear one-step models
  predict at most about 15 of 1000 steps (median).
- Return-linear d near one good gait: at least 352 for 1% RMS error, still nearly doubling with sample size.
- Bound for N = 8000 (`practical_8000.py`, formulas not independently checked): average loss under 0.25 Delta needs
  d <= 42 at 2% return noise and d <= 18 at 5%, with eps = 0.
- Real PPO updates: good rollouts lose probability no more often than under shuffled advantages (after removing KL cost).
  The kernel "valley" account is not supported at these checkpoints.
- Sessions of 4 rollouts: 8687 against 8033 for single rollouts and 7468 for PPO. Another stream's memory works as well as
  a stream's own. All streams share a world and policy, so this cannot separate warm-up from knowledge common to all.

## Which memory is enough (`latent/`)
Bar for a result: compared with V*_N, explicit policy, no hidden oracle, and able to sink a design.

| Result | Meets the bar? |
|---|---|
| `Probe.lean` `gap_unbounded`: any rule that only plays actions optimal in SOME world (optimism, posterior sampling, over values or models) can be worse than an available policy by (K-1)/2 - 1, for every K | Yes. Rules out a guarantee against V*_N for such rules on every problem. Says nothing about how they do on HalfCheetah: the instance needs a revealing action that is never itself optimal |
| `Latent.lean` `memory_near_optimal`: a recurrent memory that predicts the next reward and observation within (eps, delta) after EVERY history, planned in greedily, loses at most 2(eps + delta B) per step | No. Known result; assumes accuracy off the visited path and exact planning |
| `Latent.lean` `bayes_loss_le_own_errors`: Bayes loss is at most the TD errors met on the agent's own path | No. A telescoping identity with optimism assumed. Useful as a diagnostic only |
| `Latent.lean` `bayes_value`: posterior-predictive process = drawing a world and living in it | Definition check, so that `opt` really is V*_N |
| `Latent.lean` `optimal_V_does_not_determine_action` | Trivial, but settles V against Q in a known world |

Reading: a distribution over ordinary Q functions does not record what an action would reveal, so something else must. A
value on the memory, Q(memory, s, a), over the rest of the lifetime is one way; an observation model is another.

## One life, one world (`latent/OneLife.lean`, `latent/Tolerance.lean`; compile with `latent/check.sh`)
`near_bayes_optimal`: a deterministic unknown world, one life of n steps, no resets. Hypothesis i is a rate rho_i (slow)
and a value q_i(h, a) in [0, S] (fast). The agent keeps the transitions that contradicted the hypothesis in use, picks the
highest-rate hypothesis within eps of all of them, and acts greedily. Only an error above omega counts as a contradiction.
For every prior and against every
history-dependent policy, so against V*_N, its expected loss is at most `n (eps + omega) + d (S + M) + 2 S`.
- d (`SurpriseDim`) is the longest possible list of surprises. It does not count states, and no state need repeat.
- `surpriseDim_linear`: if errors are linear in k features of the transition and eps = omega = 0, then d <= k.
- `equal_thresholds_never_end`: with omega = eps > 0, one bounded feature already allows arbitrarily many surprises. The first
  version of this theorem used one threshold, so for eps > 0 it said almost nothing.
- `near_bayes_optimal_tolerant`: the repair. With errors linear in k bounded features and omega = eps sqrt(a), a > k, d is
  finite and independent of n and of the number of states. With parameter norm B, feature norm L and B L / eps = 1000:

  | k | omega at a = 8k | d below |
  |---|---|---|
  | 1 | 2.8 eps | 79 |
  | 10 | 8.9 eps | 693 |
  | 100 | 28 eps | 6,838 |
  | 352 | 53 eps | 24,043 |

  The per-step loss therefore grows like eps sqrt(k). Whether another agent avoids the sqrt(k) here is not settled.
- `example_bound`: a satisfied instance for K worlds, loss at most 2K + 2 for every n.

Derived, not assumed: optimism. Not needed: resets, revisits, a world model, lookahead. Exact fit is not needed either, at the sqrt(k) price above.
Where the difficulty sits:
- Some hypothesis must solve its world's optimality equation within eps at EVERY state and action. The planning is inside
  the hypothesis class, and `pick` searches that class exactly. This is where the SAT hardness goes.
- d can be huge without linear structure. That the errors are linear in few features is an assumption, and the max over next
  actions inside the error makes it a strong one.
- 18k to 30k on HalfCheetah is 12 reward per step. At k = 352 and a = 8k the error term alone uses that up unless eps < 0.22
  reward per step, uniformly over states and actions. No such representation has been shown to exist.
- Every q_i has range S, which excludes irreversible mistakes.
- Rewards and next states must be deterministic, so randomized HalfCheetah resets are not covered.
- The loss bound is against a policy that knows the world, so it does not show the agent finds revealing actions; `Probe.lean`
  still applies to it. d (S + M) can be far above the Bayes loss.

## Charging only for broken promises (`latent/Promise.lean`)
A hypothesis is judged on stretches of life, by the signed sum of its errors. Followed greedily, that sum is promised rate times time
minus pay, up to two end values (`total_own`), so no step of the world has to be predicted. The world may depend on the whole past
and carry a random seed, so noise and an agent that gets better with practice are covered.
- `near_bayes_optimal`: expected loss at most `n kappa eps + d (S + M + kappa c) + S + kappa c + B + n M delta`. eps is an average error
  over a stretch, c absorbs luck, delta is the chance of bad luck, d counts broken promises.
- `breakDim_linear`: d is finite when stretch totals are linear in k summaries of the stretch.
- Measured (`benchmarks/surprise_v1/RESULTS.md`): averaging removes about nine tenths of the error, and the price is still 50 times too large.

## What an independent review showed (`critique/Critique.lean`)
- `class_contains_answer`: in `OneLife.lean` the correct hypothesis already holds a near-optimal controller for its world. The same holds for `Promise.lean`.
- The agents never use the prior. These are regret bounds against a policy that knows the world, which imply a Bayes bound but are not about one.
- `surpriseDim_card`: d is at most the number of hypotheses with no structure at all. Linearity only matters for very large classes.
- "Near the Bayes-adaptive optimum" says nothing until a prior is declared. Which generalization makes an untried behaviour worth
  trying is the open problem, and none of the theorems here address it.

## What is worth trying (`information/`, `leap/`)
- `Pad.one_step_information_fails`: any rule that scores one episode at a time by return and information can lose (K-1)/2 - 2 to a policy that
  probes twice. Two probes can be worthless alone and decisive together. Attempts have to be valued whole.
- `Info.probe_then_commit_near_bayes_optimal`: learning costs are paid once; afterwards the loss is an average, eps + Delta times the
  entropy left about which behaviour to use. The plan that does the learning is assumed.
- `Winding.rate_objective_collapse`: "make f keep rising" can only pay for ever along directions in which the state is unbounded. If the state is a
  bounded cell repeated by m symmetries, all such objectives reduce to m winding counts. HalfCheetah has x and pitch.
- `Winding.no_agent_beats_running`, `commit_beats_running`: an attempt is worth making when prior chance times later gain exceeds its cost. On the
  logged runs the threshold is a few percent, so with two pitch directions the decision hardly depends on the exact prior.
- Two assumptions fail in practice (`benchmarks/surprise_v1/RESULTS.md`). Going back to running is not free: a PPO agent that practised rolling did not
  recover it. And whether rolling can be learned depends on the learner: PPO stays at 25 to 38 turns where TD7 passed 120.

## The memory chain (`belief/`, each folder has a `check.sh`)
World: observations are linear in bounded features of (state, action), Gaussian noise of known size, a declared Gaussian prior on
the weights, known map from observation to next physical state, finitely many actions. Policies: any, randomized, whole history.

| Statement | Where |
|---|---|
| Belief times likelihood = prediction times belief after one KDA write, as normalized densities; the write gain is read from the state | `Gauss.lean` `conjugate` |
| Bellman's equation on the KDA state attains the maximum Bayes return over all policies | `bamdp/BamdpGauss.lean` `bayes_optimal`, `discounted_optimal` |
| Greedy in ANY Q loses at most (its Bellman errors on its own path) minus (those on the competitor's path) | `bamdp/BamdpFinal.lean` `greedy_loss` |
| Planning inside a wrong predictive model loses at most a sum of two sqrt(2 x return spread x accumulated log loss), one per policy | `budget/Budget.lean` `plan_in_memory` |
| That bound is attained, for lives of any length; the planner's loss on its OWN data can be zero while it loses every step | `floor/Tight.lean` `additive_tight`, `long_life_tight` |
| Log loss of a memory-based model = information the memory forgot + misfit | `floor/Forget.lean` `budget_split` |
| Forgotten information may cost nothing or half the range | `floor/Relevant.lean` `echo_idle`, `echo_guess` |
| Exact Bellman solution on a lossy memory can earn eps where another agent with the same memory earns 1 | `frontier/Aliasing.lean` |
| S, diag P, the spectrum, visit totals and the top part of P together can miss which direction is untested, at a cost linear in remaining life | `necessity/Instances.lean` `cheap_memories_fail` |
| Dropping R from P costs at most a term in sqrt(sum of x.R x); variance far below noise/(remaining life) is droppable | `necessity/Coverage.lean` `truncation_loss` |
| A write along its own key is the Bayes write iff the key is an eigenvector of P: erase along k, write along P k | `necessity/Gates.lean` `kda_eq_bayes_iff` |
| With Bayes gains, total expected squared movement of an old skill's readout never exceeds its variance when practice stopped | `necessity/Forget.lean` `bayes_movement_budget` |

What this does not give: that Q can be learned cheaply; anything when the prior or the noise level is wrong; learned features.
The competitor's error term is measured on data the agent does not collect. `cheap_memories_fail` uses histories with exactly
equal S, which have probability zero under continuous rewards, and needs many more directions than remaining steps.
`necessity/` is about a bandit over behaviours, not a full MDP.

## Conclusion
The idealized problem has a guarantee, given a perfect planner. HalfCheetah does not satisfy its conditions: exact long-horizon
prediction fails near good gaits, and the noisy worst-case bound is only informative for a few dozen unknown directions.
These limit what the bounds certify, not what an agent can learn.

## Open
1. Is there a representation, learnable from ordinary episodes, in which a few dozen directions carry most of the
   achievable return improvement? Random feature or constant noise did not: 0 of 16 conditions gave a clear top-10% gain.
2. Short-horizon prediction corrected by observed states: a bound that does not need open-loop accuracy.
3. Planning: every bound here assumes a global (or gap-bounded) optimizer.
4. When does the value of information generalize within one lifetime in one world? Non-repeating memory states are not an
   obstacle in themselves: continuous states do not repeat either. What is needed is shared structure, so that learning
   one thing informs how much learning the next is worth. Which structure suffices, and does the real stream have it?
   (An earlier version called this impossible. That was wrong.)

## A cheap rule with a loss bound against any policy (`belief/bamdp/BamdpRate.lean`)
World: one step is one episode. An action is one of finitely many behaviours with known features `x a`. The outcome is linear in the features with
Gaussian noise of variance v and a Gaussian prior; pay is one coordinate of the outcome. Memory: the exact KDA state (S, P).
Rule: maximise `x·S + (t/2) x·Px`, or replan over any finite family of plans that contains this rule.
- `variance_bonus_near_bayes_optimal`: over N episodes the rule loses at most `N (log|A| + 1)/t + (t/2)(v + b) R` to any policy, the Bayes optimum
  included. b bounds the prior variance of a behaviour's pay, `R = log det P0 + d log((tr P0^-1 + N L/v)/d)`.
- `variance_bonus_rate`: with the balancing t, at most `sqrt(2 N (log|A| + 1)(v + b) R)`. `rate_vanishes`: that over N tends to 0.
- `priced_loss`: any rule whose expected shortfall in each episode is at most `c + lam log(1 + variance probed / v)` loses at most `N c + lam R`.
  The inequality is asked for at every reachable memory. A review proved that a diagonal memory cannot meet it, because its readout errs in
  proportion to an unbounded outcome. An earlier version of this file said lossy memories were covered.

Limits:
- Nothing inside an episode is modelled, and behaviours have known linear features. HalfCheetah is not shown to be such a world.
- The comparison goes through "knows the best behaviour from the start", so this is a regret bound. It does not measure the gap to the Bayes
  optimum. In exact two-arm cases that gap is 0.07 to 0.62 where the bound says 25 to 760, and about 97% of the rule's loss is also paid by the optimum.
- For a fixed prior the rule explores too much on long lives: loss 20, 50, 132 at N = 1e4, 1e5, 1e6, against 27, 46, 74 for a bonus proportional to
  the standard deviation. Simulation, not proof.
- The bound beats "never learn" only after roughly 6 to 95 episodes per direction.
- The single rule is close to known results: Russo & Van Roy 2014 (Prop. 5) for the setting and rate, O'Donoghue's K-learning for the same index and key
  lemma, Atsidakou et al. 2023 for polylogarithmic rates with a fixed prior. The chain from the exact optimum to the KDA state to
  replanning is what is checked here.
- (v + b) is loose when the prior is wide compared with the noise.

### Capped bonus (`belief/bamdp/BamdpSharp.lean`)
Same world and competitors. Rule: maximise `x·S + min(t s/2 + log|A|/t, sqrt(2 a s))`, with s = `x·Px` and `a = log|A| + log(1 + t sqrt b) + 1`.
- `capped_bonus_near_bayes_optimal`: loss at most `N (log|A| + 1)/t + t v R + sqrt(2 a) price R`, with
  `price = max(sqrt v / log 2, sqrt b / log(1 + b/v))`. The prior's width now enters only through the last term, which grows like log N up to log factors.
- Example (noise sd 100, prior sd 5,000, 1,000 behaviours, d = 20, N = 8,000): 3,700 per episode before, about 105 + 119 now. These are illustrative
  inputs, not measured on HalfCheetah.
- The limits listed above for the world and the comparison still apply.

## One fixed world, wrong prior, lossy memory (`belief/bamdp/BamdpWorld.lean`)
World: each episode the agent picks a feature vector x from a set X of any size. Pay is x·w plus noise with mean zero and variance at most v given the past.
Nothing is averaged over a prior: w is one unknown vector, or one per episode.
Tracked quantity: E = (w - S)ᵀP⁻¹(w - S), how surprising the truth is to the memory. The exact KDA write changes E by an identity. The squared
misprediction enters with a minus sign, and noise adds at most log(1 + s/v), the drop of log det P.
- `Life.surprise`: for every rule, mean E plus all squared mispredictions, each divided by (v + s), stay below
  `G = E0 + R + (volume given back) + (drift cost) + N ζ²/v`. ζ is how far pay may be from linear.
- `Life.prediction`: so the squared errors of the memory's own predictions add up to at most (v + b) G, however behaviours are chosen.
- `Scene.agent_loss`: the variance-bonus rule loses at most `N δ + N G/(2t) + (t/2)(v + b) R' + sqrt(N (v + b) G)` against any sequence of rivals from X.
  δ is the maximiser's error, averaged over the memories the agent really meets, and R' = R plus the volume given back. The number of behaviours does not
  appear.
- `Scene.exact` and `Scene.drifting` are two families of worlds that meet every hypothesis; the second lets the weights move along any path. A
  review also built concrete worlds with random noise and an actual argmax rule (scratch, not in the repo).
- Lossy memories: after an exact write, P may be replaced by any larger matrix. The truth never becomes more surprising (`energy_anti`), and the price is the
  log det handed back. `BamdpLossy` shows the opposite side: a diagonal P claims certainty it doesn't have and can lose linearly for ever.
- Drift by d is covered by adding any D to P, at the price dᵀD⁻¹d (`energy_add_le`).

Limits:
- Nothing inside an episode is modelled. Features and the noise bound are known.
- It is a regret bound of order d sqrt(N) up to logs, on average over the noise, not a gap to the Bayes optimum. It holds for any prior but grows with
  E0, the prior's surprise at the true world, times sqrt(N).
- A steady miss ζ makes `Life.loss_rate` useless (a term N^(3/2) ζ²/v). Published methods get an error of order ζ sqrt(d) per episode without knowing ζ.
- A steady drift or a compression with a fixed cost also gives a useless bound. Published drift rates are better than ours.
- Only the coverage may be lossy. The readout is exact.
- In simulations (d = 2, 8, 32, N up to 10,000, right and wrong priors, heavy-tailed noise) the loss was 1% to 13% of the bound, with no violation. At
  d = 32 and N = 10,000 the bound is still above the largest possible loss.
- The surprise account is close to classical stochastic regression (Lai & Wei 1982, Wei 1987), and the rate is known. The review found no
  earlier statement for plain ridge regression with bounded variance only, and did not search widely.
- Compression that gives volume back at a steady rate costs a steady loss. In a simulation (d = 32, 200 behaviours, 4,000 episodes, `belief/bamdp/slots.py`), keeping 4 to 16
  directions and resetting the rest to the prior lost 2,600 to 11,200, the diagonal 750 to 1,500, the exact memory 440 to 500. Being
  safe in this sense is not enough to be good. An exact P with d in the hundreds costs about as much as one dense layer.

## Decisions inside episodes (`belief/bamdp/BamdpEpisodic.lean`, `BamdpEpisodicGauss.lean`)
World: y = W φ(s, a) + noise, next state and pay known functions of y, W with a Gaussian prior, m outputs, d features, N episodes of H steps.
Rule: replan every step to the end of the episode inside the memory, with a bonus `lam log(1 + φᵀPφ/v)` per step, the information bought.
- `episodic_rate_unit`: with pay in [0, 1], loss at most `H (sqrt(1.08 N m d J) + 2 J)` against any policy, J at least the room of the whole life.
- `Cart.cart_loss`: a concrete world with unknown 2x2 dynamics that meets every hypothesis.

Limits:
- Averaged over a right prior. The plan is an integral over future memories; nothing says how to compute it, only that an error of at most ε per step, at every memory, costs N H ε.
- At H = 1,000, d = 100, m = 18, N = 8,000 and unit prior the bound as stated is about 17 times the most a life can pay, and falls below it after about 3.4 million
  episodes. With the constants optimised it is 13 times and 1.7 million.

## A rule within log² N of the Bayes optimum (`belief/bamdp/BamdpPolylog.lean`)
World of `BamdpRate`: one step is one episode, finitely many behaviours with known features, right Gaussian prior, exact KDA memory.
Rule: maximise predicted pay plus a multiple of its standard deviation, the multiple growing like sqrt(log of the episodes left).
- `log_bonus_polylog`: for a fixed prior there is one constant K with loss at most `K log(N + 1)²` against every policy, for every length of life. The Bayes optimum
  is one of those policies, so the gap to it per episode falls like log² N / N.
- `log_bonus_worst_case`: for priors chosen after N, the same rule still loses only sqrt(N log N) times the number of behaviours.
- `capped_polylog`: the capped rule of `BamdpSharp` does as well once its cap level is log(N + 1).

Limits:
- K depends on the prior, the features, the noise and the number of behaviours, and can be large. It is not computed here.
- Nothing inside an episode, and no wrong prior. The fixed-world result of `BamdpWorld` is for the variance bonus and has the sqrt(N) rate.

## What a lossy memory costs (`belief/bamdp/BamdpLossy.lean`)
World of `BamdpRate`. After each exact write the coverage is replaced by a cheaper one, and the rule reads only that.
- `owed_loss`: the price of an error may depend on the memory. The loss is at most the errors summed along the agent's own path, plus lam times the room.
- `lossy_loss`: this covers every measurable compression. Without more structure the sum is only known to be at most linear in N.
- Diagonal coverage, by how much behaviours share features:
  - nothing shared: about sqrt(N) log N (`diagonal_loss`)
  - small overlap: at most N^((1 + κ)/2) log N, with κ set by the overlap (`mostly_own_rate`)
  - heavy sharing: linear in N for every bonus weight (`diagonal_loses_linearly`). Three behaviours on two features are enough.
- `low_rank_loses_linearly`: keeping only one direction can also lose linearly.

Limits:
- Independent-feature prior, known noise, one step per episode, memory exact at the start. Only the index rule is covered, not a replanner containing it.
- κ < 1 needs far more own features than shared ones: at least 129 to 1 in the worked example. Learned features that all behaviours share are not
  in that range, so nothing here supports a diagonal memory for HalfCheetah.
- The range between small overlap and the counterexample is open.

## Planning only a stretch ahead (`belief/bamdp/BamdpShaping.lean`)
- `bayesShaped_optimal_iff`: adding the change of any potential over memories to the pay leaves the optimal policies unchanged.
- `bayes_loss_le_episodes`: replanning every L steps with an end value off by at most ε costs at most 2ε per replanning. `two_leaf_errors_sharp`: the 2 is exact
  when replanning every step.
- `settling_leaf_loses_all`: valuing the end of the plan as "stop learning there" can lose almost everything, for any fixed planning length. So the end
  value must include what is still worth learning.

## How far simple rules are from the Bayes optimum (`BamdpFixedPrior.lean`, `BamdpLower.lean`, `BamdpProbe.lean`)
World of `BamdpRate`. Loss is against full knowledge unless "to Bayes" is written.
- `every_policy_loses`: for every N there is a prior for which every policy, the Bayes optimum included, loses at least about 0.225 d sqrt(N v). So the sqrt(N) of the
  upper bounds can't be improved for priors chosen after N.
- `V_ge_best`: for a fixed prior the Bayes optimum itself loses at most K log² N.
- `variance_bonus_loses_sqrt`: the variance bonus, weight of order sqrt(N), loses at least a constant times sqrt(N) to Bayes on a fixed prior.
- `capped_bonus_loses`: the capped bonus of `BamdpSharp` loses at least N^α to Bayes for every α < 1/2 - v/(2s), prior variance s > v.
- `optimism_loses`, `log_bonus_loses`: when features and prior may depend on N, any rule that never gives up more than β standard deviations of predicted pay loses order
  sqrt(N) to Bayes, the log² rule included. In the example a third behaviour surely pays less but reveals which of the other two is better.
  Replanning over "try one behaviour, then settle" beats every such rule there.

Exact dynamic programme, one known and one N(0, 1) behaviour, v = 1, loss against full knowledge:

| N | Bayes | variance bonus | capped | log² rule |
|---|---|---|---|---|
| 100 | 2.34 | 2.96 | 3.27 | 6.58 |
| 10,000 | 8.40 | 25.6 | 13.0 | 26.6 |
| 1,000,000 | 20.6 | 251 | 30.6 | 62.8 |

Replanning over {the rule, try m times then settle}: at N = 100 capped 3.27 -> 2.49 and variance 2.96 -> 2.39; at N = 10,000 capped 13.0 -> 11.3 and variance 25.6 -> 15.6.

Limits:
- At lives of realistic length the capped rule beats the log² rule. Its proved failure shows only from about N = 1e12. The rates alone are a poor guide.
- The next section gives one rule that is good on both kinds of prior.

## A fixed factor of the Bayes optimum (`BamdpBalance`, `BamdpTape`, `BamdpRatio`, `BamdpShare`, `BamdpTight`, `BamdpCombined`)
One decision per episode, `|A|` behaviours, shared Gaussian memory. Loss is reward lost against full knowledge.

**The rule.** Draw each behaviour with chance proportional to 1 / (its predicted loss). It reads only the memory: no counts, no horizon, no constant to tune.

- `share_ratio_card`: it loses at most `|A|` times what any policy loses, the Bayes optimum included, for every Gaussian prior, noise level and N. No logarithm.
- `lookahead_ratio`: the same factor without randomness, by one step of lookahead over the value of the drawing rule. That value is an exact nested average, so this is
  not a cheap rule.
- `two_needed`: for two behaviours no rule whose chances depend on the memory alone has a factor below 2. `fixed_choice_unbounded`: a memory-only rule that never
  draws has no finite factor.
- `Kit.bounds`: replanning over the bonus rules, "try then settle" and the drawing rule gives one agent with log² N on a fixed prior, order √N up to a log in the worst case,
  and the factor `|A|`, together.

**Why it holds.** Let the rule and a competitor read the same tape of outcomes. While the rule has steps left, some behaviour is tried more often by the
competitor, and outcomes the rule has already seen settle which. The rule spends the same expected loss on every behaviour, so a step costs at most `|A|` times what
goes to that one, and the competitor pays that part too.

**Measured** (exact programs, small worlds). On an ordinary prior (one known, one unknown behaviour, N = 100) the ratios to Bayes are: drawing 1.70, lookahead 1.00, combined 1.01,
capped bonus 1.40, log bonus 2.64, greedy 3.15. Over about 1,070 random and searched worlds with N up to 200 the worst were: combined 1.45, lookahead 1.79, drawing 3.65
(proved bound 4), capped bonus 1,164, log bonus 488, greedy 78. So the drawing rule is not the best on ordinary priors. What it has is a worst case.
Ratios from an earlier, coarser integration were wrong where a single try tells much more than the prior, and should not be used.

**Prior work.** Guha and Munagala (COLT 2014) treat Thompson sampling as an approximation to the best Bayes policy. They count plays of behaviours that are not the best instead of
reward lost, with independent arms. They prove a factor 2 for two arms and for arms settled by one play, and conjecture it for any number of arms. The question and the
factor 2 are theirs in kind. I found no earlier statement for reward lost with correlated Gaussian behaviours, after a short search, so that is not evidence of novelty.

Limits. The state never affects pay, so this covers bandits, not episodes; the next section treats those. The unbounded ratios of the capped, greedy and information-directed rules are numerical. Statements reviewed independently except `BamdpTight`.

## Within a polynomial factor of the Bayes optimum, inside episodes (`BamdpTarget`, `BamdpLocal`, `BamdpCover`, `BamdpFeature`, `BamdpTargetSharp`)
Episodes of `T` steps with `S` states and `A` actions. First state, transitions and pay are all unknown, with any prior over worlds. Loss is reward lost against knowing the world.

**The rule.** A target is one (step, state, action), a place where something can be learned. The first state is one more target. At the start of each episode, from the belief alone:
1. For each target find the plan with the least expected (loss of the plan) / (chance that it reaches the target).
2. Draw a target with chance proportional to 1 / (predicted loss of its plan), and follow that plan for the whole episode. Targets for which every plan has infinite expected price are left out.

- `mdp_ratio`: the rule loses at most `(1 + T S A)²` times what any agent loses that chooses a plan per episode, for every prior and every number of episodes. That includes the best such
  agent, whose plans may react within the episode through a finite memory. For plans by step and state the factor is `(1 + T S A)(1 + T S)` (`markov_ratio`).
- `lookahead_ratio`: the same factor without randomness, for an agent that looks ahead over the value of this rule.

**Why it holds.** While the rule has played fewer episodes than the competitor will, the competitor makes some visit the rule has not matched. Take the first one, to target `b`. What the
competitor had seen by then the rule has seen too, so `b` is settled. The rule spends as much on `b` as on any other target. If its episode misses `b`, it still
owes the same price, and planning again with the new belief can only lower that. When it reaches `b`, the competitor has paid for that visit too.

**What cannot replace it** (`BamdpLocal`). Drawing each action by its own predicted loss never takes a probe that costs a little and pays off only through a later choice. It loses at
least `n/4` times what one probe costs, over `n` episodes. The same holds for every rule that never probes. In that example that includes drawing one world per episode (Thompson) and
taking the best expected pay. So whole plans have to be priced by what they reach.

**Features instead of behaviours** (`BamdpFeature`, one decision per episode). With pay linear in `d` features the factor is `4 d² (log₂ N + 1)`, however many behaviours there are. Two
costs: one draw is `d²` tries, fixed before the first outcome, and the rule needs `N` to within a factor 2.

**Measured.** In the probing example with 1,000 episodes: this rule 4.00 times the Bayes loss, the best agent that never probes 496, one world drawn per episode 500.

Limits.
- This bounds loss, not computation. Step 1 is a search over all plans, because the ratio averages over worlds and is not one dynamic programme.
- `S`, `A` and `T` are finite and the factor grows with them, so it gives no number for HalfCheetah. Features and episodes are not yet combined.
- The plan is fixed at the start of the episode, for the rule and for the competitor, up to a finite episode memory.
- With infinitely many outcomes a finite memory only approaches the Bayes optimum.
- `(1 + T S A)²` is large (2.5e7 for `T = 100`, `S = 10`, `A = 5`), and for this rule much of it is needed, see below.

**Review.** An independent reviewer found no false theorem and no violated bound. It did find two faults in the definition, now fixed in Lean: the plan could not read
the whole first outcome, and targets with infinite price got a share of the draw under any plan at all. In 12 worlds searched to be bad for the old rule, leaving those targets out lowers the mean ratio from
10.1 to 7.3. Two small cases are kept in `belief/bamdp/review/`. The reviewer's other results are computed, not proved:
- Largest ratio found with `T = S = A = 2`: 13.5, bound 81.

**How much of the factor is needed** (`BamdpTargetSharp`, proved). It holds for every choice among best plans and any finite plan memory, with pay at most 1.
- `targets_needed`: for all sizes with at least 4 actions the ratio comes as close to `1 + T S A` as wanted. One probe settles everything, and the rule spends equally on targets that settle nothing.
- `square_needed`: with `log₂ S + 3` steps or more it reaches `(1 + T S A) S / 9`. With 4 actions and that many steps the square is right up to a logarithm (`square_needed_sizes`). The clue comes as rows of bits and
  only complete rows say anything. The other agent collects a row in one episode. The best plan for a single bit digs for that bit alone, so the rule collects rows bit by bit and most stay incomplete.
- This refutes an earlier guess, `1 + T S A` times a logarithm. For long episodes or many actions the second factor is still between `S` and `T S A`.

**What a rule can do without knowing `N`** (`anytime`, `mdp_anytime`, proved). Some rule that reads the prior and the history, but not `N`, loses at most 4 times what any agent loses, for every `N` at once and whatever the
sizes. It follows the Bayes-optimal agent for one horizon, starts again with a longer one, and so on, which is the usual doubling argument. It needs Bayes-optimal planning and in effect counts episodes. So the target rule
is not valuable for its factor, but for reading only the current belief and never planning over future beliefs. The next section shows that a rule which reads only
the belief, but plans over future ones, can get within a polylogarithm, and that none has a constant.

**Prior work.** The parts are known; the reviewer's search found no bound of this form for episodes with unknown transitions, which does not show there is none.
- Sellke and Valiant (arXiv 2607.12389, July 2026): Thompson sampling makes at most twice the mistakes of any policy, for every horizon and any prior with independent arms. This proves a conjecture of Guha and
  Munagala (2014). It counts plays of a wrong arm, not pay lost. The arms here are not independent, and `BamdpLocal` shows that drawing one world per episode has no fixed factor once a probe is needed.
- Foster, Kakade, Qian and Rakhlin (arXiv 2112.13487): their PC-IGW is close to this rule. For each step, state and action it finds a plan by chance of reaching it against pay given up, then draws plans
  by inverse gap. It works on one estimated world and bounds worst-case regret. (Checked in the paper by the proof's author, not by me.)

## Rules that read only the belief (`belief/bamdp/BamdpBeliefOnly.lean`, `BamdpBeliefOnlyRate.lean`)
Such a rule is not told the history, the number of past episodes or `N`. It may plan as much as it likes.

- `belief_only_ratio`, `mdp_belief_only`: one rule loses at most `6 (⌊log₂ N⌋ + 1)(⌊log₂ N⌋ + 2)` times what any agent loses, for every prior and every `N`. `T`, `S` and `A` do not enter, and moves may be unknown.
  If `N < 2^K` is known the factor is `6 K` (`belief_only_range`).
- `better`: with other shares for the time scales the factor is `6 (l + 1)(m + 1)(m + 2)`, where `l = ⌊log₂ N⌋` and `m = ⌊log₂ (l + 1)⌋`. That is about `log N (log log N)²`. The scales `k` with `2^j ≤ k + 1 < 2^(j+1)` get
  `1 / ((j + 1)(j + 2))` together, split evenly. **Use these shares.** The bound is smaller for every `N` from `2^41`, and in the reviewer's tests on ladders the loss is already smaller at 4 places.
- `greedy`: playing the plan of least expected loss, which also reads only the belief, has factor `N`. So `belief_only_ratio` says more than that only from about a thousand episodes on.
- `belief_only_unbounded`: no constant is enough. For each `C` there is a bandit on which every such rule loses more than `C` times what some agent loses, so the factor must grow at least like `log log N / 20`. The belief can stand still, and
  then does not say how long a campaign is due. The bandits have ever more arms, and the prior is chosen after the rule. Seeing the history gives 4 (`anytime`).

**The rule.** For each `k`, take the first plan of the campaign that is best at discount `1 - 2^-k`. A campaign is a plan for many episodes that reacts to what it sees. Draw among these plans with chance proportional to
share / (expected loss of the plan in this episode), so each time scale gets a fixed share of what is lost. This is the target rule with time scales in place of targets, which is why the sizes drop out.

**Why it holds.** The least discounted loss, as a function of the belief, does not rise on average whatever is played, because what is learned can be ignored. The first plan of a campaign lowers it by what that plan costs. So
everything spent on one time scale is at most the least loss at the start.

**Replacing the planning** (`campaign_ratio`). The Bayes-optimal campaigns can be replaced by any set of campaigns that contains the rest of each one it holds. The bound is then against the best member's discounted loss.
To hold against each member's loss over `N` episodes, the set must also hold every switch from one member to another (`campaign_N`). Without switches it can fail: every discount may prefer always resting although another member
looks once and then does well for `N` episodes. The theorem does not say how to search the set or how good its best member is.

**Computed** (jobs 46677 to 46681, 46715 to 46720, 46738; `bamdp_reference_v1/belief_only_*.py`). Worst ratio to the Bayes loss for `N` up to 16,384, on the rows of clues that defeat the target rule:

| clues in the row | equal shares, told `N < 2^15` | shares of `belief_only_ratio` | shares of `better` | random horizon, `1/x` tail |
|---|---|---|---|---|
| 1 | 2.8 | 6.0 | 3.4 | 2.2 |
| 4 | 2.1 | 7.3 | 3.8 | 4.5 |
| 16 | 2.2 | 8.9 | 4.1 | 13.2 |
| 32 | 2.5 | 9.8 | 4.2 | 20.6 |

Corrected (job 46751): an earlier table gave 9.0 to 20.8 for the first shares and called them as bad as the candidate that was dropped. That run left out the scales above 14 and so inflated the numbers. Here scales above 14 play as 14, whose first plan is the same. The lowest numbers still belong to a rule that is told a range for `N`.

**On other small worlds the rule does badly** (`benchmarks/bamdp_toys_v1/RESULTS.md`, jobs 46954, 46955; percent of the optimum, 16 instances). Where a skill must be practised several times before it shows anything, it gets 18 with equal shares and about 0 with the others. The plans are right but are not followed: a new time scale is drawn every episode. One scale kept for life scores 87.
The factor is not broken by this, it just says little: never learning is itself within 7.2 there. Of all rules tried only two passed the criteria set beforehand in every world, planning every campaign for the whole life and planning three episodes exactly, and the second gets 0 when the first sign takes four practices. **No cheap rule passed.**

On ladders with two block
lengths the reviewer found, for 4, 8, 16 and 32 places, 24, 43, 91 and 187 with the first shares and 6.9, 7.9, 9.0 and 10.0 with the shares of `better`. In a search over about 1.8 million small worlds no bound was broken; equal
shares reached 4.35 and the first shares 16.7.

Limits. The full rule is as hard to compute as Bayes-optimal planning, for about `log₂ N` discounts. The right growth, between `log log N` and
`log N (log log N)²`, is open, and so is the case of one fixed prior. Pay is bounded, plans finite, outcomes countable, and the other agent's plans use the same memory within an episode. A belief can act as a clock when episodes also
show something irrelevant. Recompiled by me. An independent reviewer found no broken theorem, proved `better`, `campaign_N`, `greedy` and `both`, and corrected the claims above. No claim of novelty: drawing by share / cost is the
Harmonic rule of memoryless online algorithms, and Chiplunkar and Vishwanathan (2013) use widely separated weights for their lower bound.

## A learned value in place of planning over beliefs (`belief/bamdp/BamdpCritic.lean`)
The rule above needs the least discounted loss as a function of the belief. Here any bounded function `V` of what was seen takes its place, with any campaign plan `S`, for a horizon `2^k` with `2^k ≤ N ≤ 2^(k+1)`. `κ` is the share of loss spent on `S`.

- `critic_loss`: loss ≤ `(6·(loss of any agent) + 6 b + 3 e' + d + 2 e + x) / κ`, each error a mean summed over the life.
  - `d`, on the rule's path: `S` does not pay for itself. Its loss is more than the fall of `V`: `V` claims too little now or too much after.
  - `e`, on the rule's path: a plan raises `V` on average. `x`: `S` got less than its share.
  - `b`, on the other agent's path: `V` claims more loss now, or less after, than that agent would have. `e'`: its plans raise `V`.
- Errors where neither agent goes are free. The rule can work out `d`, `e` and `x` under its own belief, but never sees a loss against knowing the world. `b` and `e'` need the other agent's path, so a learner has to keep `V` from claiming too much loss by construction, which is what optimism does.
- `memory_errors`: a compressed memory is enough if it predicts two things, the loss of each plan and the mean of `V` at the next memory. It need not predict what will be seen.
- `cells_charge`: a memory of expected losses alone fails. When two clues only count together, the first changes no expected loss, so a value that reads only expected losses does not see the progress, unless it claims so much loss that `b` pays.

**Computed** (jobs 46713, 46714; `bamdp_reference_v1/critic_grid.py`, `critic_memory.py`). With the value on a coarse grid of beliefs the loss follows `d`, not the largest error of `V`: errors of 0.68 and 0.72 give 7 and 16 times the Bayes loss,
where the exact value gives 1.65. Coarse values get worse with `N`. For one unknown arm a value that reads the mean without the count gives 3.8 to 29.8 times the Bayes loss, and the count to within a factor of 2 is enough (1.49).
The bounds held and are loose, 56 times the optimum for the exact value.

Limits. It does not say how to get such a `V`. In one life no belief comes back, so `V` cannot simply be fitted on earlier visits to the same belief. Recompiled by me. A second reader found no wrong or empty theorem and no violation in 60,000 small random cases. No claim of novelty; approximate
information states (Subramanian et al. 2022) ask for much the same two predictions.

## A bonus as the critic, and playing out a short list of rules (`belief/bamdp/BamdpBonusCritic.lean`)
Can the value above be one that a learner computes: the loss still expected if nothing more were learned, less a bonus for doubt?

- **The bonus moves every charge onto the rule's own path** (`own_loss`, `bonus_loss`): loss ≤ `(4 · loss of any agent + sum of (bonus of S + B/h) + x) / κ`, with `B` what the value claims above the least loss. **It does not give a factor.** The sum of bonuses
  grows with `N` and is no multiple of the least loss. If the squared bonus is at most `Γ` times the fall of a doubt `Φ`, the sum is `2 sqrt(N Γ Φ)` (`toll_root`).
- **What the value must read.** The total doubt (`total_blind`), and a bonus that is 0 where one step changes nothing (`one_step_stuck`, loses `N/2`), both fail when clues only count together. In worlds of rows of bits the number of open
  cells in the row nearest to done is enough, without error (`rows_critic`). In words: the doubt that stands between the agent and one particular plan, for the plan where it is least. For Gaussian beliefs that is a guess.
- **The repair: keep a short list of rules and follow the one with the least expected loss to come** (`follow_loss`, `best_of`). Then only errors on the rule's own path count, plus the claim made at the start. Neither the other rules' paths nor optimism
  is needed.
- `rate_and_factor`, `best_rate`: for known `N`, from every history that can come up, the loss over `N` more episodes is at most `8 ρ` times that of any agent if one rule on the list is within `ρ` of the least, and at most `2 f(2N)` if one has the concave rate `f`.
  So greedy, bonus rules and probing rules can stand on one list, and the result is about as good as the one that suits the world.

**Computed** (jobs 46746, 46774, 46779; `bamdp_reference_v1/bonus_{critic,scale,best_of}.py`). One unknown arm against a sure 0.6, `N` = 1024: no bonus 29.8 times the Bayes loss, Lai's with `κ` = 16 1.06. With a probe in the world and `N` = 4096:
greedy 209, Lai 19.7, best probing campaign 1.30, the list 1.12. Estimates off by random factors of about 30% leave the list at 1.06 to 1.11, factors of size 1 give 1.9 to 7.2.

Limits. What a list lacks it never finds: with clues chained 10 deep a list of fixed campaigns was 102 times worse than Bayes. The computed list plays its rules out in worlds drawn from the exact belief, which no learner on HalfCheetah has. An unknown `N` is not covered.
Recompiled by me, main statements read. A second reader saw the first version; `toll_root`, `line_ever` and `best_rate` came later. Playing out rules and taking the best of several is old (Bertsekas and Castanon 1999; Chang, Givan and Chong 2004).

## Skills that must be practised before they pay (`belief/bamdp/BamdpPractice.lean`)
On HalfCheetah rolling pays badly for tens of thousands of steps and then pays more than running. Here a skill has a course: practice number `k` shows an outcome and loses pay by a law that depends on the world, the skill
and `k`. It moves only when practised. One skill per episode. Loss is measured against the best pay of any skill at any stage in that world, so unavoidable practice counts as loss for everyone, the Bayes optimum included.

- **The price of a skill is the least expected loss per practice over a whole stretch of practice**, both discounted, where the stretch may stop on what it sees. This is the Gittins index written for loss. A skill that
  costs 1 for `M` practices and is free afterwards has price at most `1 - β^M`, near 0 in a long life, although its next practice loses 1 (`investment_price`).
- `cheapest_optimal`: for independent skills, with a discount and no last episode, always practising the skill of least price is Bayes-optimal. (Gittins's theorem; the proof follows Weber.)
- `practice_const`: with `N` episodes, independent skills, and practice that never makes a skill worse, the same rule with discount `N / (N + 1)` loses at most `1 + (1 + 1/N)^(N-1) < 1 + e` times what any agent
  loses, however many skills there are.
- `forecast_needed`: a rule whose look-ahead is fixed in advance has no factor below the number of skills `K`, even if every course is certain and `N` is known. A look-ahead that grows with `N` is not
  excluded, and the lives in the proof are very long. `practice_ratio` gives the upper bound `K` for drawing by 1 / (loss of the next practice), for any prior. That this rule belongs to the first class is not formalised.
  The replay on HalfCheetah, 0 to 6% for pitch, is an analogy and not a consequence.
- `drawn_unbounded`: Thompson sampling has no fixed factor for pay lost in one episode with two independent skills. The range of the loss grows with the factor. Its factor 2 counts mistakes.

**Computed** (jobs 46629 to 46634, 46641; `bamdp_reference_v1/practice_index.py`, `practice_sim.py`). With practice that never harms, the reviewer's search over about 1.4 billion cases found a
worst ratio of 2.000 and never more. 2 is reached for every `N` (`at_least_two`, proved), so the true constant lies between 2 and `1 + e`. When practice may harm, ratios of `N + 1` occur, so that assumption is needed. In a toy with 34 skills, each with
chance .05 of leading anywhere, which shows after 10 practices, and paying only from practice 50 on, the mean loss over 150 lives of 3,000 episodes was
348 for the price rule, 827 for Thompson sampling, 2,480 for never practising and 2,682 for the 1/loss rule.

Limits.
- Skills must be independent under the prior, and practising one must leave the others as they are. A network shared by all skills breaks both. If one probe tells which of two others is good, the price rule never takes it (by hand, when the probe itself never pays).
- The rule needs a forecast of each skill's whole course, with the chance that it leads nowhere. Nothing here says how to get one, and on HalfCheetah that is probably the hard part.
- The factor is on loss against a level that may lie beyond reach within `N`. When the practice needed is comparable to `N`, the bound allows a rule that earns nothing where another agent earns `N/e` (`no_pay`, proved). It is
  useful when practice takes a small part of the life.
- "Practice never harms" is meant for the mean loss given the skill's type. Realised noisy pay never satisfies it.
- "Practice never harms" is doubtful for a learner that forgets, and after 400k steps later training broke the simulator.
- Recompiled by me. An independent reviewer found no broken theorem and corrected the claims above; its proofs are in `belief/bamdp/review/Rev.lean` and `Told.lean`.
- Closest prior work, per the reviewer: Farias and Gutin (Optimistic Gittins Indices) bound the regret over `T` episodes of the index rule with discount `1 - 1/T` by 4 times its regret over a random horizon, which is the first half of
  `practice_const` for ordinary bandits. No paper with a loss factor at fixed `N` for improving skills was found in a short search.

## Practice with rough forecasts and harm (`BamdpPracticeRough`, `BamdpPracticeForecast`, `BamdpPracticeCampaign`)
**Rough prices** (`BamdpPracticeRough`).
- `rough_const`: a rule that starts a stretch priced within a factor `ρ` and an amount `ε` of the least, and finishes it, keeps its factor plus about `e ε` per episode. A factor error also costs about `e (ρ - 1)` times the
  least loss of the world, per episode. That term is real (`floor_needed`, `BamdpRoughInstance`), so loss should be measured from the best level that can be reached, if that is known.
- `hopping`: a rule that looks at its estimates afresh every episode can lose nearly `K` times the optimum, for any `ρ > 1` however near 1, though all skills are equal and fully known. It goes round and finishes nothing. What
  cures it is not to rank anew on changing errors. Finishing the stretch is the proved cure. In the reviewer's tests keeping one error per skill, or switching only if another skill looks better by `ρ²`, gave ratio 1.00 as well. Fresh independent noise cost 1.05 to 1.27
  for `ρ` = 1.1 and 1.4 to 2.4 for 1.5; the worst case 3.25 to 12 and 3.9 to 15.9.
- `harm_const`, `harm_needed`: if later practices of a skill lose at most `c` times what an earlier one lost, the factor is between `1 + c` and `e + c`.
- `coupled_ratio`, `help_unseen`: if practice of one skill changes the loss of others, equal spending keeps the factor `K`. The least-price rule keeps none: it does not see that practising one skill makes another free.

**From errors in a forecast to errors in a price** (`BamdpPracticeForecast`). `e` is the error in the mean loss of the next practice, `η` the error in the law of what it shows, both after every history.
- `price_forecast`, `forecast_const`: the price is off by at most `e + β η B / (1 - β)`, and over `N` episodes the charge per episode in `rough_const` grows by `2 (e + η N B)`. The agent may fit its forecasts anew at the start of a stretch, not inside one.
- `half_price`: the factor `N` on `η` is real. A forecast that leaves out a break-through of chance `1/N` per practice gives twice the true price or more, and `n` practices show nothing against it with chance at least `1 - n/N`. **So for a
  skill that has not moved yet the price is the prior, whatever the forecaster.**
- Measured on ten recorded HalfCheetah lives (`practice_course/RESULTS.md`): exact linear-Gaussian updates knew how unsure to be but did not foresee a rise in pay. 50k steps before forward pitch paid, the belief ranked it 1 to 26 of 34. The change
  a want has reached ranks it first after 2k to 7k own steps, much earlier than pay does, but that shows which want moves, not that it will pay. One paying want, one task.
- Recompiled by me, statements read, no second reader.

**Campaigns** (`BamdpPracticeCampaign`). A campaign says after every history which skill to practise or to stop, across skills. Its price is expected loss / chance that it still runs at episode `N`. The agent runs a campaign of least price until it stops.
- `campaign_four`: at most 4 times the loss of any agent, for any prior, any ties between skills and any number of skills, also when practice harms. `campaign_ratio` gives `4 ρ` for a library that holds the replays
  of the other agent. That library also holds its whole-life plan (`whole_life`), so the factor gains nothing there. `campaign_median` (`BamdpCampaignMedian`) needs only replays that stop in up to about half of the cases.
- The loss of a skill's next practice must be a function of that skill's own past outcomes (`foreseen_iff`). So skills may be tied in what practice shows later, not in the next loss. `campaign_mean` allows a mean loss within a factor and an amount of such a
  forecast. `campaign_seen_four` (`BamdpCampaignLoss`) allows losses seen only afterwards, for the largest loss of each skill once more.
- `BamdpCampaignDrift`: a factor `l` more if practice of others raises a skill's loss at most `l`-fold. `wreck`: without such a limit no constant, and the loss grows with `N`.
- In exact tests the rule was at most 1.22 times the Bayes loss on tied problems, and `1 + J/4` on the family of `foreseen_needed` for `J` up to 5.
- `foreseen_needed`: without that there is no constant for finite libraries. The factor can reach a quarter of the logarithm of 1 / (chance of the large loss). Rare large losses that nothing announces are the weak point.
- Loss counts from 0 here, not from the best practice. With all campaigns allowed, playing the best whole-life plan has factor 1.

Limit of both files: what a practice shows may depend only on how often that skill was practised. A shared network breaks that. The next file removes this limit.

## When every practice may change every skill (`BamdpPracticeLinked`)
Here what a practice shows and loses may depend on the whole history, as with one network for all skills. The learner's state, such as its weights, is moved by every practice. The rule runs campaigns of least price, exact up to a factor `ρ`.

- `no_way_back`: without structure there is no bound. With two episodes, two actions and every loss known, the rule loses at least `1 + R/2` where another agent loses 3, for any `R`.
- **`restart`, `reset_button`: being able to put the first weights back is enough.** If that costs a fee `e`, the rule loses at most `4 ρ (loss of any agent + e)`, however the skills act on each other. The fee counts once, however often it
  starts over. Only the learner's own weights go back, not the simulator or the world.
- `restart_seen` (`BamdpPracticeSeen`): the same if losses are not known beforehand but only seen, and are at most `b`: `4 ρ (loss of any agent + e + b)`, each once. All that affects learning has to go back: weights, optimiser, normaliser, buffers, critic.
- `never_back`: without a way back, `4 ρ (l · loss of any agent + N d)` if practice never lowers the learner in some order of its states, and a higher state loses at most `l` times as much plus `d`. A network that forgets breaks this.
- `rollout`: from a library of whole-life agents, play each episode the one with the least expected loss to the end of the life. This loses at most what any agent in the library loses, for any process, also with rare losses that
  nothing announces. (The usual rollout argument.)
- `table_log`: a rule that sees only the outcome chances and expected loss of single practices cannot avoid a logarithm of the size of such a rare loss, whatever it does with them. `cap_fails`: capping losses at the budget is worse still.
- `restart_floor`, `floor_log`: measured against the best practice of the world, the bound holds if that level is known up to `s` (plus `N s`). If it is not known, rules that read single practices and draw no lots have no constant.

**What this means for the choice of rule (my reading, not a theorem).** For the same library and exact values `rollout` has the better guarantee, factor 1, and needs no way back. That is not so in every problem. Take ten
gambles that each work with chance 1/2 and a safe skill at 0.3 per episode, for 100 episodes: whole-life plans of the kind "stay with this one" lose 30, campaigns that give up lose 2. **So plans that give up and fall back have to be on the list.** Both need forecasts to the end of the life.
What is missing is a small library that surely holds a good agent, and forecasts for it whose errors do not add up over the life.

Limits. In `restart` and `never_back` the rule searches all campaigns, which is as hard as Bayes-optimal planning; `linked_ratio` and `follow_ratio` need only a library that holds the replays of the other agent. The mean loss must be known from
the learner's state, except in `rollout`. The first weights must come back exactly. The mean loss needs to depend on the lower state only through a fixed reading of the higher state's outcomes, which leaves out "a better state
succeeds more often". Recompiled by me. An independent reviewer found no false theorem and no violated bound in several thousand small exact problems (`belief/bamdp/review/practice/`); it skimmed the middle of the proofs of `table_log` and `floor_log`. Its own proofs
(`BamdpCampaign*`, `BamdpRoughInstance`, `BamdpPracticeSeen`) have no second reader. No claim of novelty.

## Choosing among whole-life plans: with wrong forecasts, and with none (`BamdpRollout`)
**With forecasts.** The rule follows the plan with the least forecast loss to the end of the life.
- `margin_rollout`: if forecasts are off by at most `e`, and the rule changes plan only when another looks better by `2e`, it loses at most `2e` more than any plan on the list, however long the life. Without the margin the errors add up to `2eN`, and nearly that
  can happen (`no_margin`, `every_episode`). `ratio_rollout`: the same for forecasts right up to a factor `ρ`, with factor `ρ²`. `start_charge`: `2e` at the start cannot be avoided.
- `e` must bound the worst error on the list where the rule changes plan, not a typical one: it changes exactly where a forecast looks low.
- `rough_rollout`: only forecasts at the start and at changes of plan count, on the rule's own path.
- `fallback_fails`: plans of the kind "try one skill, else fall back" on the list are not enough. Rollout with exact values can lose nearly `2N/3` where trying the skills in turn loses 1. The plan that tries in turn has to be on the list itself.

**Without forecasts.** `K` skills, each with its own weights, no practice loses more than `b`. These hold in every world, so for every prior.
- **`least_lost`: always practise the skill that has lost least so far.** Loss at most `K (loss of any agent + b)`, the Bayes optimum included. Practice may do harm. No forecast, no `N`, no logarithm.
- **`signals`: if skills show a sign before they pay, keep two piles, those that have shown it and those that have not, spend equally on both, and equally within each.** Loss at most `2K(m + b) + 2F(loss of any agent + b) + 3b`, where the skills that agent uses show
  the sign within a loss `m`, and `F` skills ever show it, rightly or not. The rule knows none of these numbers. If the sign means nothing it costs at most a factor of about 4 (`signals_safe`).
- **No rule without lots can do much better** (`signals_needed`; the sharper form with the `+ 1` by hand). If one skill pays after `M` practices, some world costs at least `min(N, LB)`, `LB = (K - F)(m + 1) + F (M + 1) - 1`. The proved bound of `signals` is about `2 LB` when few skills
  show the sign, and up to about `4 LB` otherwise. In 13 settings the rule itself lost at most `2.0 LB`.
- **A known prior does not change this by itself** (`BamdpShared`, `signals_prior`): with all these worlds equally likely every rule, the Bayes optimum and rules with lots included, loses at least `min(N, LB) / 2` on average. A prior helps if it says which skill is good.
- **Skills that act on each other** (`Coupled`): without any limit on that, every rule can lose all `N` where staying with one skill loses 1 (`no_factor`). If the loss after `n` own practices stays between `l(n)` and `ρ l(n) + d` whatever else was practised, `least_lost` keeps `K (ρ · loss of
  any agent + d + b)`. The same for `signals` is not proved.
- **Noisy signs**: one wrong reading puts a skill in the shown pile for good, and at 1% wrong readings the loss computed goes from 379 to 2,149 (equal practice: 2,009). `signals_test`: the bound holds for the verdict of any test on the skill's own record. With a majority of the last 45
  readings the loss is 600 up to 25% wrong readings (job 46876, `belief/bamdp/review/library/piles.py`).
- `skill_budget`: with only the first weights to go back to, shares over skills and budgets `2^j` cost a further `log N` and compare only with the best single skill and budget.

**Computed** (jobs 46813, 46814; `bamdp_reference_v1/shares.py`, `rollrough.py`): no violation. With 10 skills, sign after 10, pay after 200 and no false signs the two piles lost at most 381, equal practice 2,009, the lower bound is 299. With signs that say nothing the piles lose
3,999 against 2,009.

**Limits, all of which matter on HalfCheetah.**
- Loss counts from 0, so the best pay has to be known. Where every skill keeps losing something, the factors say little. The next section measures from the present earner instead.
- What a practice shows may depend only on that skill's own practice, up to `ρ` and `d` above. One network for all skills breaks this, and the recorded lives suggest that skills do grow on each other's data.
- On HalfCheetah the sign would be the change a want has reached. That it promises pay rests on one skill.
- Recompiled by me. An independent reviewer read the proofs of the part without forecasts and found nothing false, corrected the factor given here, and proved the four points above. The part with forecasts was read later, nothing false found. No claim of novelty (policy switching: Chang, Givan and Chong 2004; shares over budgets: Luby, Sinclair and Zuckerman 1993).

## How long the list must be (`BamdpLibrary`)
- **With a known prior one agent does**, the Bayes agent, and for independent skills that practice does not harm an index rule (`practice_const`). Without a prior one agent does too, if a factor `K` and `(K - 1) b` are acceptable (`one_for_all_priors`, the same as `least_lost`).
- **One list that is good for every prior grows exponentially** (`Keys.many`, `Keys.many_exp`, `Signs.many`), also with lots and without harm. `Keys` says nothing at real sizes (it needs lives of `(6C + 1)^(2h)`). `Signs` does: with two skills, one of which shows one of `8n` labels whose
  meaning is not known, a factor 9/8 needs `(5/4)^n` agents. What keeps the list short is knowing what the outcomes mean.
- Lists that do not react to what happens are bad: rollout over "stay with one skill" was up to 23 times the Bayes loss (`K` = 2, `N` = 24), though 1% on average over random cases.
- If practice can harm without limit, a finite factor needs all `C(N + K - 1, K - 1)` plans (`harm_needs_all`). With known courses and weights that can be put back `K N` plans hold an optimal one (`restore`).

So the list has to be made from the belief, or be a continuum with shared features. See `BamdpLifeList` below. Written by the reviewer, recompiled by me, no second reader.

## Practice beside a self that already earns (`BamdpIncumbent`)
The best pay is not known, but what the present earner makes is. An episode earns or practises one skill. Every statement holds in each single world, without prior or forecast.

**The rule.** The debt grows with each practice by (the most the earner may still come to, or the best pay found) less what the practice paid. Practise while the debt is at most `α` times the sure pay of the episodes left, plus an amount `C`. It stops by itself as life runs out.
- **Safe** (`never_much_worse`): the earner left alone makes at most `(1 + α)` times the agent's pay, plus `C`, whatever practice does, if a skill that was found stays found. The improvement the earner misses is counted.
- **Finds** (`taken_up`, `practises`, `signs`): once a practice has paid `G`, at least what the earner may still come to, `G` times the episodes left is at most `(1 + α)` times the agent's pay, plus `C`. With two piles that takes at most `2K(m + 1) + 2F(M + 1) + 4` practices, if the
  allowance reaches so far.
- **The trade-off cannot be avoided** (`share_spent`, `price_of_care`, `signs_needed`): with `C = 0` a safe agent practises at most a share `α / (1 + α)` of a life in which nothing pays. If that is less than about `(K - F) m + F M`, some world has a skill it never finds, however much it
  would pay. So finding is a matter of a threshold, and below it no factor against the best agent is left. The rule reaches the threshold to within about 2 if few skills show the sign, about 4 otherwise.
- `too_late`: a rise by less than `1 + α` does not pay for a full search that earned nothing. `α` is the one choice, and it cannot be derived.
- **Shared growth** (`shared_found`, `missed`, `looks`): if a skill moves `c₁` per own practice and `c₂` per practice of another, the way to go `Z` takes about `K Z / (c₁ + (K - 1) c₂)` practices, and no choice does better in the worst case. For `K = 34` that is 34, 3.7, 1.3 and 1 times
  `Z / c₁` at `c₂ / c₁` = 0, 1/4, 3/4 and 1. If earning itself moves the skills, looking now and then is enough.

**Computed** (job 46866, `bamdp_reference_v1/incumbent.py`): no violation in 20,000 random lives.

**With lots, lost skills, and progress seen** (`BamdpIncumbentLots`, by the reviewer).
- `price_with_lots`: an agent that may draw lots and is safe on average misses some skill with a chance of at least 1 less (allowance / practices of a full search). So for such agents the threshold becomes a ratio, and "no factor is left" holds only without lots. Seeing how far each skill has come changes
  nothing as long as it looks the same in all these worlds (`shown_kind`). Progress that tells *which* skill will pay is a sign.
- `never_much_worse` counts a found skill at its best pay for ever. If a skill can be lost again it says nothing about true pay (instance: 5,000 booked, 5 made). `Kept.never_much_worse` repairs this: each use is charged like a practice with what it pays now, and pay already made counts towards the
  allowance. **This is the test to use.**

**HalfCheetah.** An earlier version of this section said that 1M steps would do to try all 34 wants. That does not follow, for two reasons.
- 2,000 to 7,000 own steps are the time to a sign. The rule also needs its factor of about 2 and the practice until a want pays more than the earner may still come to. `M` was measured later (`benchmarks/practice_memory`): forward pitch took 10,600 to 51,300 own bare steps, median 30,000, in the seven lives in which it came to pay. No other want ever did, but most had
  under 1,000 own steps, which says nothing against them. By the formulas, for `M` between 10,000 and 50,000 (job 46907): 230,000 to 854,000
  practice steps for 34 wants, 76,000 to 367,000 as the lower bound, 50,000 to 374,000 for the four free wants.
- A third of the life at `α` = 1/2 is for an earner that already earns. For one that starts at nothing the share is 5 to 20% with the first test, 20 to 32% with that of `Kept` if the final level is known (job 46906).

So at 1M steps no guarantee here reaches HalfCheetah. The lives did find the roll by 114,000 steps, helped by a prior on what can move.

**Shared growth, measured** (`benchmarks/practice_price/RESULTS.md`; one past at 100,000 steps, one seed, two runs per arm). Forward pitch moves by 6.5 per 1,000 own steps, 2.6 per 1,000 steps of other wants and 0.5 per 1,000 of earning, in ranges, **if all practice batches train it**. With batches spread over all 34, as a search would have them, the
effect of others' practice can't be told from none. So 0.40 must not be put into the formula for 34 wants. With life and batches both on it, forward pitch passed 60 ranges within 10,000 steps. Practising all 34 evenly did no better than not practising. The rates are not constant: own practice levels off near 100 ranges.

**What a want is short of changes with time** (`benchmarks/practice_updates/RESULTS.md`; frozen data, one relived life, seed 1, mostly one run per arm, and one learner's checkpoints scatter by 18 ranges). (1) First a rare event: from the 75,000 steps lived so far no number of updates up to 160,000 moves forward pitch, from 100,000 steps all arms move it. Two episodes with a full turn, added to the
75,000, are enough but not needed. (2) Then updates on the want itself, about 1,500 to 3,000. (3) Then its own living. So growth that rises with own practice from the first episode, as `BamdpIncumbent` has it, is not the shape seen here: practice before the event was worth little (without any own steps 0.76 of the full arm), and any self may bring the event.

**Limits.** Pay is seen without noise and a skill found keeps its best pay. The course of the earner needs an upper estimate that holds. For an earner that starts at nothing, as on HalfCheetah, see the next section. `signs_needed` is for agents
without lots. `N` is known. An independent reviewer found no false theorem and wrote the repairs above. The promise against a known earner is that of conservative bandits (Wu et al. 2016).

## Progress seen, an earner that starts at nothing, saved weights (`BamdpCourse`, `BamdpBegin`, `BamdpKept`)
**Progress seen.** Practice shows how far a skill has come. A class of courses says what is thought possible; `tested` is the number of practices until the class rules out that the skill still pays by practice number `M`.
- The price is `∑ tested` in place of `K M`, and no agent without lots does better by more than `M + 1` in the worst world that looks the same (`optimism_finds`, `tested_needed`). An assumption helps exactly as far as skills that fail break it early.
- **If the level at which pay begins is not known, a skill that still moves is never ruled out** (`unknown_alive`). Only standing still rules out, and only if courses slow down (`unknown_still`).
- **A rule that expects courses to slow down can throw out a late breakthrough for good** (`thrown_out`). Half the practice in turn limits that to `2K(M + 1)`, for a factor 2 (`hedge`).
- **A prior on what can move**: factors `a` for the favoured skills and `b` for the others need `1/a + 1/b ≤ 1` (`prior_price`). With 4 of 34 wants favoured at half the practice: `8 M` if the prior is right, `60 M` if wrong, `34 M` without one.

**When practice begins.**
- Earning first has no value in itself (`practise_first`). It only shows how much can be risked. This is for skills that do not move by earning.
- `thirds` (from `N` = 60): earn, practise and use the best find in equal shares from the start. Never practising makes at most 12 times as much, for an earner that rises by less and less. If the find takes at most `N / 12` practices, its pay for the whole life is at most 5 times what the rule makes. No knowledge of courses or `N`.
- `safe`, `begins`, `one_rule`: with `N` known, never practising makes at most `(1 + α)` times as much, and practice begins by itself after about `3 / α` episodes.
- Some assumption on the earner is needed (`late_earner`), and next to an earner on a straight line keeping `1 / c` leaves a share of about `1 - 1 / √c` for practice (`rising_price`).

**Saved weights.** A safe agent finds a skill that needs `n` practices after `n` episodes if weights can be put back, after about `n (1 + α) / α` if everything can be lost at any time, and after `N / (1 + α) + n` if practice may spoil the earner for good (`safe_always`, `pace_always`, `wait`). A find that lasts
`ℓ` uses and cannot be saved is worth at most `G ℓ / (ℓ + n)` per episode (`lost_again`). `noisy_safe`: bounds that fail with chance `δ` cost `δ` times the pay of never practising.

**Computed** (job 46884, `bamdp_reference_v1/course.py`): no violation. `safe`, `begins` and `one_rule` were not simulated.

**For HalfCheetah (judgement).** The roll is a late break at a level not known beforehand. So extrapolated progress should not decide alone. The free coordinates get a large share, the rest a real one, and weights of the earner and of finds are kept.

**Limits.** Skills move by their own practice only, progress is seen without noise, no lots. The constants 12 and 5 are crude, and they need finds that take a small share of the life. The noise results are for an earner that stays as it is. Recompiled by me, headers and main statements read, no second reader.

## The same list on one real life, without play-outs (`BamdpOwnStream`)
The learner has no worlds to play rules out in, only a claim for each rule of what it would still earn. It follows the largest claim. No prior and no model enter.
- **What is charged** (`identity`, `stream`, `shortfall`): pay is at least the claim for any rule at the start, less the drops of the claims followed. This is bookkeeping and guarantees nothing: the drops are what was promised less what was earned, plus the gains at the
  switches. So "only errors on the own path count" is true and says little by itself.
- **What guarantees a small loss is how the claims of the rules not followed are updated** (`ledger`, `price_of_others`, `free_updates`, `signed`, `saved`). Holding or lowering them is free while the best rule's claim keeps the claim followed at or above its true pay. After that each episode costs.
  Raises without evidence cost when they are followed. A shift common to all claims costs nothing.
- **The claims at the start** (`low_start`, `price`, `saved_const`): a rule claimed too low, whose claim moves only on its own evidence, is never followed. Every learner, random or not, that would lose at most `ε` wherever one other version is better by `g` pays at least
  `(K - 1) c (1 - ε / (g N))` where none is. A high start costs at most `(K - 1) B`, with `B` the excess summed over a version's own episodes.
- **`N` unknown** (`balance`): rules that go on learning, each from its own episodes, and state how far they may be behind a level. If one of them states the truth, the learner is behind by at most the sum of all statements, plus one episode each.

**Computed** (jobs 46816, 46826, 46863; `bamdp_reference_v1/own_*.py`). Ten versions, one better by 0.2, `N` = 30,000, largest possible loss 6,000. Claims held: 201. Claims of the others fading to 0 at 0.0001, 0.001 and 0.01 per episode: 102, 1,460 and 5,220. A share 0.1, 0.3 and
1.0 of each change leaking to all other claims, as in one network: 209, 3,347 and 5,340. For 3, 10 and 30 versions the break came at a leak times (K - 1) between 1 and 4.

**Limits.** That the claims are high enough, or not too high, is assumed at all times and cannot be checked on the stream. In `saved` and `price` what a version earns must be fixed, in `balance` it may depend on its own episodes only. Recompiled by me. The author's own reader found
nothing false. `balance` is known in substance (Cutkosky, Das and Purohit 2020; Abbasi-Yadkori, Pacchiano and Phan 2020; Pacchiano et al. 2020), from search summaries.

## Any set of wants, one KDA memory for the whole life (`BamdpLifeList`)
**The rule.** Wants form any set, finite or not. One memory (mean and covariance, the KDA with writes along the uncertainty of the key) learns one `θ`. The pay to come, if want `a` is practised from now on, is `ψ·θ`, with features `ψ` of the want, the learner's state and the episodes left. The
pay of an episode is `φ·θ`. Follow the want with the largest mean plus `β` widths. The copy of the memory that ranks the wants is renewed only when the log determinant of the covariance has fallen by `ℓ`. The memory needs the pay of each episode and no returns.

**What it loses** (`life`, `life_rate`, `life_likely`). Against staying with any one want, with chance `1 - δ` for all wants at once in a fixed world:
`error of the features at the start + noise on the own path + 2 β √(N e^ℓ (v + X) room) + jumps + (room / ℓ) · broken promises`, `room` about `d log N`. **The number of wants is in no term.** It can hide in `d` (wants that share no features need `d = K`) and in the largest
difference `c`. Only the main term is of order `√N d log N`. The broken promises grew like about `N^0.7` in static worlds with noise (job 46899). For wants that stay as they are `life_still` (`BamdpLifeNoise`) removes them.
- **The last term is needed** (`wall`): a gamble shows nothing for `M` practices and then pays for ever or never. Every rule without lots loses `M / 2` in one of the two worlds, though everything is exactly linear and without noise. With lots it is `M / 3` (`wall_lots`). There the prior alone decides, and what it costs is paid once
  per direction of the features that stays silent, not once per want (by hand and in runs: 8 bad investments of 50 cost 204 with a direction each, 26 with one in common).
- **Giving up needs no rule** (`gives_up`, `tries_le`): a want that pays `q` beside one that pays `q0` is practised at most `4 β² v e^ℓ / (q0 - q)² + 1` times. Wants with the same features are given up together.
- **What must be linear** is the pay to come in `θ`, not the pay in the want. Growth of wants that are not practised is then no error, if the state is in the features.

**Computed** (jobs 46848, 46862, 46875; `bamdp_reference_v1/life_list_*.py`). Loss with 10, 100, 1,000 and 4,000 wants: 24, 32, 26, 27 (standard errors 9 to 11). With shared growth 18 when the state is in the features, 58 when it is left out. On ten gambles: 5.3, 0.97 when claims are capped
at the largest pay that is possible, 30 to 300 without optimism. The cap is not in the theorem.

**Measured on eleven recorded HalfCheetah lives: the assumption does not hold, and the memory does not choose well** (`benchmarks/practice_memory/RESULTS.md`; one body, one seed, readings written beforehand).
- One stretch ahead its widths are honest (74% and 93% within 1 and 2). To the end of the life they are far too narrow (23% and 43%), and it forecasts worse than holding the last value in 10 of 11 lives. `θ` is not fixed. Forgetting, tried afterwards on the same lives, repairs the forecast but not the choice.
- 50,000 steps before forward pitch pays, the change reached so far ranks it first in all seven lives in which it ever does, and freedom ties it for first. The memory ranks it 1 to 14.
- Within one life this is a `wall`: pay is linear in the change once pitch moves (correlation .95 to .99), but until then nothing teaches the memory that change will pay, and the other 33 wants never do.
- The bound is empty: the widths of the jumps alone are 18 to 460 times the pay of the best want.
- **What change pays can be read from the random steps, and not later.** Regressing pay on the changes of the coordinates over 30 steps gives +3.6 to +4.1 for forward pitch after the 26,000 random steps (pay per step for 100 ranges per 1,000 steps; widths 0.3 to 0.4), the largest of 16 unpaid coordinates in 20 of 20 fresh random phases. By 100,000 steps it is
  -0.2 to -2.6, because pitching forward then is a stumble of a runner. The planned reading (from the whole stream) failed. Frozen at 26,000, a choice made afterwards, times the room to move, it puts forward pitch first before any practice. That is a hypothesis for the next life.
- **The coefficient reversed because a feature was missing** (`benchmarks/td7_selves/WANT.md`; same lives, readings written beforehand, no second reader). The change of speed itself was left out. A runner that pitches forward loses speed, and that loss was booked on pitch. With speed among the features the plain linear memory keeps the sign to 100,000 steps in all three streams without freezing, and its widths become honest.
  The strict reading still fails in the rolling windows of one life at 200,000, and in the life without practice the coefficient fades to about 0.
- **What a movement pays carries over from random acting to the runner; what it costs in speed does not** (about -1.0 per range of pitch in runners, about 0 in policies that roll). So what is unknown here seems to be what the body can do, not what pays. Letting the memory propose the direction (the most optimistic pay among reachable changes) gave forward pitch again, .95 of it, and no better than the single coordinate; width on pay never tries a movement that the body is assumed unable to make.
- **The speed a movement costs is not an early sign that practice works** (`benchmarks/td7_selves/DRAG.md`, all four readings no). It is gone before pitch moves in 7 of 7 lives that take off, but also for 58 of 103 other wants, none of which ever moved. It helps no forecast (error 6.8 to 7.2 per step against 1.9 to 3.3 for holding the last pay), and optimism about what the body can do ranks forward pitch no better than the plain mean. The best sign that is left is the change reached, and that comes only once the want moves.

**Limits.** That a real learner has features that make the pay to come linear is the assumption everything rests on. An error in the features costs `N` times its size, and features that a network changes count as an error. A learner whose growth has surprises pays for them in `jumps`, and that alone can
exceed the life's pay (0.9 to 2.6 `N c` in job 46908). `life_luck` replaces it by a sum linear in the surprises plus what each phase lost by bad luck. **At `d` = 16 and `N` = 1,000 the bound says nothing**, unless the prior knows pay to about a tenth of the range between wants (job 46898). It
compares with staying with one want. Harm that lasts is not covered. All hypotheses hold together with noise for finitely many wants (`noisy_lived`,
`noisy_instance` in `belief/bamdp/review/NoiseExists.lean`). For a continuum the exact maximum is assumed. An independent reviewer found no false theorem and wrote `BamdpLifeNoise`. Known in its
parts (linear bandits with rare switching, Ville's inequality, Bellman-residual regression).

## Which memory write to use (`BamdpLeak`)
One memory holds the claims of all versions or wants, so what one of them earns moves the claims of all that overlap with it. The rule that follows the largest claim needs that the claim followed is never below what the best one pays.
- **It is the width that must be honest, not the direction of the write** (`within_write`): any write keeps every claim within its width, at any overlap, if the width is the one that belongs to that write.
- **The write along the uncertainty of the key, `P φ`, has the least honest width** for all features at once (`least_width`). With exact pay the loss is at most `rank · 2 β √X`, `X` the largest squared width at the start, for any number of versions, episodes and any overlap (`loss_exact`). A write along the key can be made honest, but at the full
  rate its width never falls below the noise (`key_width_floor`).
- **What must be true of the prior** (`within_iff`): the distance of the true `θ` from the memory at the start, in units of the prior covariance, is at most `β`. That every claim starts above its pay is not enough: a prior that calls versions alike which are not loses `N / 2` with the Bayes write too
  (`start_not_enough`), and `β²` must grow as `1 / (1 - ρ)` for near copies that differ (`alike_needs`).
- **Without a width** the write along the key can lose the best version for good (`key_lost`; `tried_iff`: exactly if `(1 - η ρ)^n ≤ q`, for one order of ties).
- **Errors in the features** cost about `e √R` per episode, `R` about `d log N`, for a rule that knows `e` and `N` (`loss_rough`). On extrapolation they grow without limit if the versions seen are close (`stretch`, `tilt`).
- **Cheap covariances.** Too large is safe (`forget_wider`), too small is not: a direction without width is never learned (`dropped`, `stuck`). The diagonal of `P` is too small by a factor up to `d`, the diagonal of the precision without limit (`diagonal`, `diagonal_precision`).

**The write**, `O(d² + d m)` for `m` outputs, and `O(d²)` for each width read:
`g = P φ / (v + φᵀ P φ);  W ← W + g (y - Wᵀ φ)ᵀ;  P ← P - g (P φ)ᵀ;  claim = Wᵀ φ + β √(φᵀ P φ)`

**Computed** (jobs 46880 to 46883, 46904, 46905; `bamdp_reference_v1/leak_*.py`), mean loss at `N` = 5,000 with coin noise:

| versions, overlap | SGD | along the key, width by own count | along the key, honest width | along `P φ` |
|---|---|---|---|---|
| 10, 0 | 344 | 101 | 101 | 101 |
| 10, 0.3 | 318 | 102 | 81 | 87 |
| 10, 0.8 | 292 | 256 | 95 | 69 |
| 10, 0.95 | 372 | 901 | 155 | 63 |
| 30, 0.95 | 875 | 1,363 | 240 | 138 |

With `d` = 3 the last write lost 69, 92 and 94 for 100, 1,000 and 8,000 versions. The break at a leak times (K - 1) between 1 and 4 in `BamdpOwnStream` was for a set share and does not carry over to real overlap. Keeping 3 of 11 directions of `P` cost about 940 against 87, a prior 10 times too narrow 1,060 against 151, widening for an
error of 0.1 in the features 746 against 142.

**Limits.** Each write with an error `ξ` in the outcome raises the allowance by `ξ² / v` (`within_write`); only exact pay keeps it. Features stay fixed; for features that move see `BamdpDrift` below. The bad cases of the key write with a width by own count are computed, not proved. Recompiled by me; the author's reader saw all but the last edits. The rule is that of linear bandits (Abbasi-Yadkori, Pál and Szepesvári 2011), the width for any write the
Joseph form of the Kalman filter.

## Features that move while a network trains (`BamdpDrift`)
A network goes on learning and the linear memory sits on its layers. After a swap the stored steps have new features. Carry the memory through a map, or rebuild it from the stored steps?

- **Rebuild** (`rebuilt_width`): with the same prior, a carry with the least squares map claims at least the width of a rebuild from the same steps. It loses evidence and gains nothing.
- **What a move costs in honesty** (`honest`): the widths hold with the allowance `(√b + √a + √q)²`: noise and misfit, size of the readout, the move. `q = 0` after a rebuild, or for a map fitted on all stored steps from the features the memory **holds** (`miss_best`). A map fitted from the last network's features leaves earlier errors in place (`chain`).
- **Over a life** (`moves_rate`): `J` swaps cost at most a factor `J + 1` under the root. Loose: about 24,000 against 653 measured.

**Measured** (`benchmarks/memory_features/RESULTS.md`; one body, one seed). Between networks 100k steps apart a linear map leaves 0.1 to 5% of the new features' variance. That is little as a share and still 6 to 36 widths of the memory, so by the reading written beforehand no layer can be carried. Best of the ways tried: all four layers together, rebuilt at each swap (mean error 0.62 of the
rebuilt last critic layer; fixed random features 0.70; nothing done at a swap 1.48). All 1,024 features take 0.5 s to rebuild from 100k steps and 3.9 s from 1M.

**What stands in the way is not the moving.** On the 1M-step life 3 to 43% of episode means fall within one width, for features that never move as well. `P` counts every step as new evidence. Whether the cause is misfit or errors that go together within an episode is not separated.

**Limits.** `a` and `b` are assumed for every network in use, not proved, and `b` holds the misfit. A network fitted to the pays has seen their noise. Nothing here tests whether these widths choose better actions. Recompiled by me; a second reader found no false theorem, but has not seen the last text.

## One agent for one life (`BamdpOneLife`)
One rule that has the parts above together: one KDA memory over all wants, beside an earner that starts at any pay, a floor, and saved finds. Time away from the earner is charged at the most the earner could have made of it, less what it paid. The charge must be covered by `C`, by the share `α` of the pay so far and by the share `α` of what the
earner still makes for sure. Explore if there is room, else use the best find if it pays at least what the earner can still reach, else earn. Every `b`-th explored episode goes to `K` wants in turn, the others to the memory's pick.

**`one_life`, one theorem**, for pay that is never negative and an earner that rises by less and less:
- **(i) Safe.** Never practising makes at most `(1 + α)` times as much, plus `C`. Nothing is assumed about the memory.
- **(ii) Memory right** (pay to come linear in fixed features, estimate within `β` widths, allowance covers what is open): within `lost` of staying with any want for the memory's episodes, with no number of wants in `lost`. For wants that stay as they are there is no broken-promise term, and against all `N` episodes the floor's share `1 / b` and the first episodes are lost too.
- **(iii) Memory wrong in any way**, finds can be had again: with `m = b K (M + 1)` and `4 (1 + α)(m + 1) ≤ α N`, a want of the floor that pays `h` after `M` practices is found within `m` explored episodes, and the life makes `h (N / 2 - m)`, up to `1 + α` and `C`.

`together`: for wants that stay as they are, without noise, all hypotheses hold at once for every prior and every life that is long enough.

**Finding silent wants has a price** (`floor_needed`, with lots): whoever finds each silent want with chance `q` loses at least `q K (M + 1)` episodes in the world where they stay silent. An earlier version said that this rules out having (ii) and (iii) at once. It does not: `together` has both, and the price sits in the separate term `N / b`. They conflict only when the price is above the loss that (ii) allows.

**What the independent review added** (`BamdpOneLifeChecks`, `BamdpLifeTame`, `BamdpOneLifeNoise`; no false theorem found, recompiled by me).
- **`Covers` nearly forces (ii)** (`covers_near_all`). Where the allowance covers all that is open, no agent at all, told the world or not, makes more than about `1 + α` times as much. So up to that factor `one_want` is not needed (by hand: integrate over the prior). But `Covers` is very strong: the want compared with must pay nearly the largest pay there is.
- (ii) and (iii) are different regimes. Under `Covers` the rule explores to the end, and never earns again nor uses a find. Nothing is said about a memory that is right when the allowance runs out.
- **For wants that practice changes, (ii) is only as good as the bound `D` on broken promises, which is assumed.** `right_exists` is an empty instance: with its `D` any course of wants does as well (`any_course`).
- In `together` the memory's rule was chosen after the world. Repaired for wants that stay as they are (`one_rule_still`): one function of what was seen, for all worlds within the prior's width.
- **Noise with a floor** (`noisy_life_bounded`, `noisy_life_normal`, `noisy_growth`): (i) and (ii) hold with high chance, the floor's episodes included, if finds are used with a margin `κ` for lucky pays, and for normal noise with `C` of order `√N` (what the proof needs; not shown necessary). **(iii) fails for strongly noisy pay**; it would need repeated looks. The earner has no noise in all of these.
- The rule reads the earner's next pay before it is earned (`reach`, also the test in `BamdpBegin`). The repair, one episode later at a cost of about one episode, is by hand.
- With noise of variance 0.25, `α` = 0.5 and an earner at half the best pay, `Covers` holds only from about `N` = 1.6 · 10⁵ for 2 features and 4 · 10⁶ for 10 (job 47085).

**How far from the Bayes optimum.** `bayes` gives nearness to it for one class of worlds: in every world one single want, practised throughout, pays nearly what an agent makes that was told the world; the pay to come is linear in features fixed beforehand; no want is silent for longer than the allowance covers. **The first assumption carries the claim, and it is an
assumption** (`one_want`), not a result. It fails where the best plan changes wants on the way or one skill prepares another. Outside that class only (i) and (iii) are left. `BamdpPlans` below says when it holds, and drops it at a price. So this is not a solution of BAMDPs in general.

**Size.** At noise variance 0.1 the learning term is below the whole life from about `N` = 700 for 1 feature, 9,000 for 4 and `2 · 10⁵` for 16. The allowance covers it with `C = 0` only from `4 · 10⁴`, `6 · 10⁵` and `10⁷` (job 46972). On HalfCheetah (ii) says nothing, and the pay to come was not linear there (see `BamdpLifeList`).

**Computed** (job 46920): no violation in 30,000 lives for (i), 16,794 cases for (iii), 1,509 lives for (ii). The least pay in (iii) was 0.56 `h N`.

**Limits.** The agent knows `N`. An earner untouched by practice is assumed throughout. `bayes` needs one set of numbers (`β`, `p`, the allowance) for all worlds but a small share. Recompiled by me and read by an independent reviewer.

## Plans that change wants (`BamdpPlans`)
`OneLife.bayes` rests on `one_want`. This file says when that holds, and what to put in its place. A plan is any sequence of wants. In a known world it changes wants for one reason only: practice of one want changes what another pays.

**When one want is enough.**
- **Not when practice merely does no harm** (`prepares_all`). Gains add up, nothing is ever lowered, skills are kept: still every single want makes 0, and a plan with one change makes `N / 4`. The trouble is help from other wants, not harm.
- **When own practice is nearly the best practice** (`own_best`): own practice never lowers a want's pay, and after `n` episodes of anything no want pays more than `r` times what some want pays after `n` of itself. Then every plan is within `r (1 + log(p N / (r B)))` of the best single want. The logarithm is needed (`stairs_log`).
- If others' practice adds at most `e` to a want's pay, one want is within `N e` (`apart`).
- With only "own practice never lowers pay", one last change is enough up to a logarithm, after any preparation (`prepare_stay`).
- `r` is a largest value over all records. Lives that were run can show that it is large, not that it is small, unless a structure such as added gains is assumed (`gains`).

**HalfCheetah** (recorded lives, seed 1, one run each). Own practice nearly never lowers pay (2 to 3% below its best so far). `r` is about 1 at 140,000 steps and about 1.5 or more at 350,000 (24,649 after pitch practice and rolling, against 14,591 to 16,214 for pay only). 24,649 is the best of several lives, the others ended at 13,794 to 20,422; over the whole 350,000 steps
the pay policy's level was only 5% higher, and half of that life was practice. No life practised a fixed mixture of roll and pay from the start, so whether some single want would do there is not known.

**With physics that is solved finely, practice did not pay** (jobs 46864, 46865; steps 8 times finer throughout training; seed 1, one life each; criteria written beforehand). Pay over 500,000 steps: 3.44M with practice against 5.36M without, 36% less, and the gap grew at every 50,000 steps. The pay policy was also worse at the end (11,623 against 12,746). The roll was found (sustained from 215,000 steps)
and is real, but paid 9,775 where running paid 11,600, so the pay policy never took it up. It was still rising. In the standard physics, which is the benchmark, the roll does raise the score. So **what practice was worth there hangs on the coarse integration**, and nothing measured here shows that practice pays in general.
Of the 1.91M shortfall about 1.26M is the practice itself, 0.44M pay stretches that start from wherever practice left the body (recovery takes about 160 steps, over 320 from its back) and 0.23M a worse pay policy. Whole episodes for practice would save almost nothing net (estimate, not run), because practice that takes over from running coasts on its speed. So the amount of practice is what costs, not its layout.

**All plans at once, without `one_want`.** The best plan is found by a recursion over the learner's state (`best`). The state must be known; the record of what was practised always is.
- `plans`, `plans_rate`: pay of an episode linear in features of state and want. The loss to the best plan of all has the terms of `life_rate`: the learning term and the broken promises. Neither the number of plans nor of changes is in it.
- `gain_features`: if gains add up, `K + K²` features serve plans with any number of changes. `features_needed`: if an order of `S` wants counts only as a whole, at least `K^S`.
- Without noise, any finite class of worlds, saved weights, any learner (`exact_plans`): the loss is at most `p` times **the time of the last surprise**, and there are at most `d` surprises. By itself that says nothing if a surprise comes late. Only if each comes within `M` episodes is it `p d M` (`surprises_rate`), and that is assumed.

**Unknown orders** of `S` steps, each one of `K` wants practised `M` times, pay after the last:

| What a wrong practice does | What is seen | Episodes needed |
|---|---|---|
| nothing | nothing, or a sign after each finished step | exactly `K M S` |
| nothing | a sign after each practice | exactly `(M + K - 1) S` |
| undoes all (`M = 1`) | nothing until the end | for some order the chance after `T` is at most `T / K^S`, saved weights and lots included |

A sign that comes only when a step is finished is worth nothing here. One after each practice turns a product into a sum.

**Saved weights** make a wrong episode cost one episode, whatever practice does to the learner (`saves_delay`), and can be worth the whole life (`spoilt`). They do not make one want enough, and they do not find an order without signs.

**Distance to the Bayes optimum.** `bayes_plans` is `bayes` without `one_want`. It takes nearness to the best plan as a hypothesis, from `plans`. What carries the claim now: pay linear in few known features, estimate within its widths, and broken promises few and short. **The last is no small thing.** With 2 wants, noise 0.1 and `N` from 10 to 80, that term was 8 to 14 times all that the best plan makes,
though the rule itself made 51 to 76% of the best plan (job 46992, 6 lives per `N`). The learning term with `K + K²` features is below the whole life only from about `N = 2 · 10⁴` for 2 wants, `3 · 10⁵` for 4 and `2 · 10⁹` for 34 (job 47022). For 34 wants and a thousand episodes the theorem with noise says nothing.

**Limits.** With noise, the chance that the estimate is within its widths is not proved for this rule. The maximum over plans has about `N^K` states with added gains, so it cannot be computed for many wants. Without noise the rule lost up to 16 episodes where 8 cannot be avoided (`K = 3`, `M = 2`, `S = 2`). Recompiled by me, statements read against the header, no independent reader yet.
Scripts: `plans.py`, `plans_noise_free.py`.

## The target rule with approximations (`BamdpNear`, `BamdpNearSplit`, `BamdpPlan`, `BamdpPlanSearch`, `BamdpPath`, `BamdpDesign`)
The rule above needs the exact best plan for each target and exact expected losses. These files say what is lost without them. `|J|` is the number of targets, `r` the most one plan can visit.

| theorem | what may be inexact | factor to any other agent |
|---|---|---|
| `near_ratio` | plans within a factor `c` of the least price | `c ρ r`, with `ρ` how uneven the draw is |
| `split_learned` | also predictions, off by up to `e` per episode | `2 c |J| r` on its loss, plus `4 N e` |
| `search_ratio` | moves known, pay unknown; plans found by a bonus search | `c (1 + T S A)(1 + T S)` |
| `split_known` | the same with estimated returns | `4 c |J| r` on its loss, plus `4 N e` |
| `nominal_ratio` | moves known to a factor `k` | `k⁶ c ρ r` |

- **With known moves the rule is nearly ordinary planning.** Pay a bonus for visiting the target in the average world and raise it until the best plan earns the *hope*, the expected pay once the world is known. Each
  trial is one planning problem (`one_problem`). The hope itself is an average of best returns over worlds. If the next bonus is (hope - return) / reach of the plan just found, there are at most as many
  updates as different positive chances of a visit (`quotient_search`, for exact planning).
- **With unknown moves that search fails.** It replaces the average of loss / reach by average loss / average reach. A plan that can never reach the target in the likeliest world then looks cheap. Computed, not in
  Lean: 492 times the loss of the other agent where `|J| r` is 204, and 3,042 where it is 444. The exact rule gives 103 and 232.
- **Prediction error costs `N e`, and some such cost is unavoidable** (`error_costs`): two worlds with the same predictions, where every agent loses `N e` in one of them. To pay it only about once, the rule must play any
  plan whose predicted loss is at most `3 e` and draw only otherwise. Without that switch the error is multiplied by about `3 (|J| - 1)` in one example (`tax_needed`), as in the older `learned_ratio` and `rough_ratio`.
- `near_ratio`, `learned_ratio` and `nominal_ratio` assume that the old plan for a target is kept unless the new one is at least as good. Whether that is needed is open.

**Features inside episodes** (`design_ratio`). If moves are known and involve no chance, the factor is `4 M (⌈log₂ N⌉ + 1)` with `M` about `d log₂(d T)`: no states, no actions. `M` is 306 for `T = 1000` and 16 features (`path_ratio` had
`T d²` = 256,000). The rule fixes `M` episodes in advance, needs `N` to within a factor 2, and
neither agent reacts within an episode. With chance in the moves, expected features are not enough: a behaviour that rarely meets a strong feature teaches far more than one that always meets its average. That example is by
hand, and a bound in `d` and `T` alone is open there.

**These bounds say nothing at HalfCheetah's size.** With `T = N = 1000` and only 2 states and 2 actions the factor is about 7·10⁷. Always playing the plan that looks best has factor `N = 1000` (`greedy_near`), the best proved bound of this
kind there. In small worlds the rules do far better than their bounds: the worst found was 6.8 times the best loss, at most 13% of the bound for the exact rules and 50% for `split_known`. That is a search over tiny worlds, not a proof.

**HalfCheetah is the reverse case.** Its pay is a known function of the motion, and its moves are what is unknown. `BamdpPlan`, `BamdpPath` and `BamdpDesign` assume known moves, and with known moves and known mean pay there is nothing to learn
(`nothing_to_learn`). `near_ratio` and `split_learned` allow unknown moves, but need a belief over whole worlds. The closest published setting the reviewer found is Wen and Van Roy (2013): unknown moves without chance, a class of values that contains the true
one, and a number of bad episodes bounded by the eluder dimension of that class.

Further limits: finite states and actions, plans by step and state for the search. Recompiled by me. An independent reviewer found no false theorem, tested the bounds on small worlds (jobs 46753 to 46777; `belief/bamdp/review/`) and
proved `design_ratio`, `split_learned`, `split_known`, `greedy_near`, `quotient_search` and `tax_needed`. A second reader found the statements right, and one wrong figure in the header of `BamdpDesign`, now corrected. No claim of novelty.

## A rule that can be computed, inside episodes (`belief/bamdp/BamdpFrozen.lean`)
World: y = W φ(s, a) + Gaussian noise, m outputs. The next state and the pay are known functions of s, a and y. Each step pays at least 0, an episode at most C.
Every episode has H steps and the same start. W is one fixed unknown matrix.
Rule: freeze the memory (P, S) at the start of each episode. Act greedily for a value function of the single world N(Sᵀφ, v), whose target is
pay + κ φᵀPφ/(2v) + own next value, clipped to what the episode can still pay. Write every step to the live memory; swap it in when the episode ends.
It needs no integral over future memories.
- `kda_loss`, `kda_rate`: expected loss at most `C (sqrt(12 slack N β J) + J/ℓ) + visited` against any history-dependent policy, in every world with
  |W - S0|² + m J <= β, distance in units of P0, also when the prior is wrong. J ~ d log(N H). H enters only through C and the logarithm.
- `kda_rate_path`, `kda_rate_best_path`: the critic may be wrong anywhere. `visited` charges its over-claims, twice, only where the agent goes, and its
  under-claims only along the path a best plan of the true world would take through the world the frozen memory predicts. A bonus that is too small, or computed from
  a lossy memory, is such an under-claim.
- `Cart.frozen_cart`: a world with an action cost that meets every hypothesis, exact critic included. In a simulation (H = 10, 20,000 episodes, grid of 41 points) the
  tuned rule lost 0.000 to 0.005 per episode where a rule without bonus lost 0.7 to 2.3. The bound there is 9.17.

Limits:
- It is a loss against knowing the world, not a gap to Bayes, and a mean over the noise.
- Size, for P0 = I, feature norm² = v, |W - S0|² = m d, m = 18, H = 1,000, 8,000 episodes: 24 (d = 10) or 201 (d = 100) times the most a life can pay with
  ℓ = 1/2, and 17 or 145 with the best ℓ. With the best ℓ it becomes informative after 4.6 million or 570 million episodes. Most of β is m J.
- The factor m came from the proof. `BamdpValue` below removes it and has a lower bound.
- Critic errors add up. ε here is the error of one Bellman step, not of the value. With 1/3 at every step, both ways, the charge is up to 3 ε H per episode, and with pay in [0, 1] and H = 1,000 the bound is empty. A value that is wrong by the same
  ε everywhere costs only about 2 ε per episode, one that alternates up to about 6 ε H. The charge for under-claims can exceed what an episode pays (55 against 10 in `Cart`). The best plan's path is unknown to the agent, so under-claims cannot be
  checked while learning. Whether a trained critic is accurate enough is open.
- The tuned κ is about 40 to 50 times C. It is a constant of the analysis, not a setting to use.
- Pay must lie in a fixed range for every y. HalfCheetah's pay is linear in the predicted speed, which is Gaussian here, so it is unbounded both ways, and a shift does not repair that. Pay has to be clipped, and the bound is then about clipped pay.
  Early termination is not covered.
- At the proved size of κ, about 37 C for ℓ = 1/2, the bonus alone reaches the cap for roughly the first 18 visits along a direction, and until then the critic cannot rank actions.
- Known features and noise level, exact writes, finite actions, critic fixed during an episode.
- Not new in kind: PlanEx (arXiv 2301.03142) also freezes a point estimate and plans with a covariance bonus, and horizon-free rates exist for linear mixture MDPs.
  The split of critic error and the proof without confidence sets were not found in a short search.

## The rate of the computable rule cannot be improved, up to logs (`belief/bamdp/BamdpValue.lean`)
World and rule of `BamdpFrozen`. The rule only gets another constant κ.
- `value_rate`: the number of outputs m is now added, not multiplied. Expected loss at most C (sqrt(12 slack N β J) + J/ℓ) plus critic errors, in each fixed world, with
  β >= (far + 2 m log((1+s)/s) + J) / (1 - s²), `far` the squared distance |W - S0|² in the worst direction, s free in (0, 1).
- `value_rate_mean`: averaged over a right prior, β needs d log(1/(1-θ)) in place of far + J.
- `Gate.bracket`: one family of worlds, m = 1, |W|² <= 6, N >= 4 d². The rule with an exact critic loses at most (H-1)(3.6 sqrt(N (6 + J) J) + 2 J) in all of them,
  J = d log(1 + N H/d). Every policy loses at least (H-1) d sqrt(N)/36 in some of them. So d, sqrt(N) and the pay of an episode are all needed.
- `not_linear`, `not_mixture`: regression on the next value alone cannot represent this world with finitely many features.
- `weighted_bayes`, `weighted_rate`: with known uneven noise, a KDA write weighted by 1/variance is Bayes' rule and keeps the rate.

Limits:
- Worst case against knowing the world. For one fixed prior the Bayes optimum loses far less than sqrt(N) (`BamdpFixedPrior`), and nothing here says this rule follows it.
- Upper and lower bound differ by logs and by a constant of about 130 before the logs. Whether the added m is needed is open.
- Bound over total pay at 8,000 episodes, H = 1,000, m = 18, ℓ = 1/2, unit prior: 7.6 (d = 10) and 51 (d = 100), was 24 and 200. It falls below 1 after 0.7 and
  61 million episodes. For m = 1 the bound of `BamdpFrozen` is the smaller one.
- Known features and noise, exact writes. Critic errors are added as they are met, with no bound on their size.

## Taking up the live memory inside an episode (`belief/bamdp/BamdpRefreeze.lean`)
Rule: as `BamdpFrozen`, and plan again with the live memory whenever log det P has fallen by r since the last time.
- `refreeze_rate`: for every r >= ℓ the bound of `value_rate`, unchanged but for how critic errors are charged. `sticks_rate`: the same for any agent that follows the episode's
  first critic until log det P has fallen by ℓ, whatever it does in the rest of that episode.
- Measured gain: `benchmarks/bamdp_reference_v1/RESULTS.md`. Refreezing at r = 0.5 removes most of the gap to Bayes in long episodes.

Limits: planning again at every step (r = 0) is not covered. That refreezing earns more is measured, not proved. The review of the late change found it correct. There is no version that
charges critic errors only along the path, as `BamdpFrozen` has.

## A bonus in standard deviations of the next value (`belief/bamdp/BamdpEpisodicPolylog.lean`)
The frozen rule adds a bonus proportional to the variance of a prediction. With a scale that serves all worlds, that loses a multiple of √N to Bayes on a fixed prior. Here the critic's target is

  mean of `F` + `√(exp(β φᵀPφ / v) - 1)` × standard deviation of `F`,  with `F = pay + V(next)` as the memory predicts it,

clipped to what the rest of the episode can pay, and planned again when log det P has fallen by `r`. One rule then has both rates:

- `rate_every`: in every world β allows for, the loss against full knowledge is at most `C (7.3 √(slack β N J) + 2 J / ℓ + 1)`, so of order √N.
- `rate_gap`: if every action is best or worse by at least Δ, it is at most a constant plus a multiple of `β C² J / Δ`, a power of log N.
- `rate_prior`, `rate_bayes`: if small gaps are rare under the prior, the mean loss is of order log³ N, and no policy, the Bayes optimum included, beats the rule by more in the mean. `rate_bayes` needs an exact
  critic; the others add its errors where the agent goes.
- `Push.both`: one world where all hypotheses hold, with both bounds in numbers.

A normal critic can learn it: one more output for the second moment of `pay + V(next)`, and φᵀPφ from the memory. Charging each step in units of its own next value is what avoids the extra factor in `H`.

Limits. The constants are loose: in `Push` the log bound is the smaller one only from about N = 10⁹. The gap condition usually fails with infinitely many states, and then only √N remains. The multiple the proof
needs measures worse than smaller ones, and the best measured form, with `log(1 + steps left × φᵀPφ/v)` in place of β, is not proved. Known features, noise, pay and N. The bonus shape and the gap
argument are known from the literature (Azar et al. 2017, LC3, Simchowitz and Jamieson 2019, He et al. 2021). Like every optimistic rule it passes over a probe that is known to pay less, so the previous section's
factor does not hold for it.

## A bonus that shrinks as life runs out, and one agent with two guarantees (`BamdpEpisodicLai`, `BamdpEpisodicCombined`)
- `lai_bayes`: allow a squared error of `2 log(1 + n·width/κ)` times the predictive variance, `n` the steps left in life. On the mean over a Gaussian prior the loss beyond any policy grows like `log³ N` for one output and
  `(log N)^(3 + m/2)` for `m`. It needs small gaps to be rare, known features, known steps left, and it says nothing about one fixed world. In the worked case the bound beats the trivial one only from about 1.7e8 episodes, so it
  shows a rate and no more. The form `0.7 log` that measured best is not covered, and on a one-armed bandit it drifts up to 1.76 at `N = 1e7`.
- Measured in that world: fixed scale 3.7 to 6.0 times the Bayes loss, Thompson 2.1 to 5.3, `κ` = 1, 16, 32, 64: 2.0 to 2.9, 1.15 to 1.51, 1.04 to 1.33, 1.03 to 1.24. The best `κ` depends on the world.
- `mdp_both`: one agent that compares plans of the target rule and of an optimistic rule before each episode keeps the factor `(1 + T S A)²` and a rate `log N`, on the mean over the prior, for finitely many worlds. On a small problem it
  lost 1.00 to 1.14 times the Bayes loss with exact comparison. With 100 simulated lives per move it was worse (4.5) than the target rule alone.
- **The toy worlds contradict a bonus in standard deviations of the next value as a general answer** (`bamdp_toys_v1/RESULTS.md`): a step that only informs does not change the value of the current plan, so its bonus is 0 and the clue is
  never fetched. The theorems still hold. Their worlds or their size of `N` do not show this.

## Features that a network learns (`belief/bamdp/BamdpLearned.lean`)

The frozen rule, run on features `φ_ϑ` that need not fit, with a trainer that may change the network between episodes. Three costs join the bound:

* **Misfit on two paths only.** `misfit_rate`: the squared misfit `D`, summed along the agent's own steps and along one best plan's path, adds
  `3.3 C √(N D / v)`. Nothing is asked of the features elsewhere. If the misfit per episode does not shrink, this grows like `N`.
* **Reading old data through new features.** With an exact replay of the life through the new network (`replay_rate`), the network may have been
  fitted to the noise its memory is rebuilt from. That costs four times its description length under weights fixed in advance. Carrying `(P, S)`
  over instead (`carry_rate`) is only safe while the readout moves very little over the whole life, which a trainer cannot check.
* **Doubt that comes back.** Every rise of `log det P` at a network change is charged as if that information had to be bought again. `swell_replay`
  bounds the rise by how far the features of the stored steps move.

Two examples show these terms are needed. `twins_loss`: two actions share a feature vector, so the misfit on the agent's own path is zero and stays
zero, and it loses at least `7/20` per episode for ever. Low prediction error on collected data is therefore no evidence that the features are good
enough. `fads_loss`: every network fits exactly and the replay is exact, but each new network makes an untried action look new, and the loss
is at least `2/5` per episode.

For a trainer: rebuild the memory from stored data after changing the encoder, record the rise of `log det P` at each change, and change the encoder
rarely when that rise is large. These follow from an upper bound and two built examples. None has been shown to help on HalfCheetah.

**Measured on HalfCheetah** (`encoder_doubt/RESULTS.md`, one TD7 run to 1M, thresholds fixed before the run). R is the summed rises of log det P over its total fall. It is 1.26 with a change every 250 updates, 0.30 at one change per episode,
0.012 at one per 10 episodes and 0.005 at one per 20. Below 0.1 was called harmless, above 1 in need of gating. Encoders up to 20 episodes old predict the next episode at most 2% worse. So a belief with its own copy of the encoder,
renewed every 10 to 20 episodes, avoids most of the cost. Estimating the noise anew from recent errors is worse than changing the encoder (R = 3.1). The policy did not act on this belief, so an agent that seeks doubt could still meet the
`fads_loss` pattern.

Limits. At HalfCheetah's size the bound says nothing: it is 182 times the total pay at `d = 64`. The networks form a countable set, and the
description length of real network weights would be enormous. `κ` is tuned with quantities the agent cannot see. In 20 small numerical settings the loss
stayed below the bound, but the bound was too loose there for that to test anything. The proof has not had an independent review.
