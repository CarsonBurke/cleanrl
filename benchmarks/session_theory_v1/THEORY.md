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
