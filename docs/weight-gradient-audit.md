# Is the writer following a value gradient?

[Paired HalfCheetah forks](../scripts/weight_belief/audit_hc.py) test two different requirements. A value gradient should be locally consistent with a scalar objective. Following it should also improve expected return for sufficiently small interventions. The second property depends on whether the learned scalar objective captures the physics.

## What is being measured

At fixed state s, the target critics define V(s,W) = min Qᵢ(s,W,π(s,W)). Automatic differentiation gives the full derivative of this scalar. The writer uses the same action derivative but replaces the fixed-action partial derivative Q_W with a separately bootstrapped head H. The two gradients agree only if H recovers that derivative. This is a comparison at realized learner weights. Minibatch training also uses randomized interventions and the proximal variant limits changes relative to a lagged writer.

A [second calculation](../scripts/weight_belief/check_field.py) differentiates all 108 components of the writer signal in float64. A twice differentiable scalar has a symmetric Hessian wherever the active critic is smooth. The test measures the Frobenius norm of (J − Jᵀ)/2 relative to the norm of J, where J is the Jacobian of the signal. Differentiating the scalar twice supplies an independent numerical check. A nonzero skew component rules out an exact local scalar potential. It does not by itself measure the error in the direction of an approximate gradient.

## Simulation protocol

- Reproduce jobs 985 and 988 through 3,072 training updates and save five early checkpoints per variant. The original jobs were stopped before final model saving. All 264 comparable training scalars matched exactly for each variant.
- Select 96 lanes per checkpoint with enough time before reset for a 512-step continuation. Restore identical integration state, observed input and per-lane normalization statistics for both signs. Let normalization evolve identically in procedure and independently in outcome.
- Perturb W by ±0.01 or ±0.05 in Euclidean norm along the normalized signal. Evaluate the deterministic target policy and let its frozen target writer change the live W after each observation. Do not train during the fork. These probes are in unconstrained weight space, so a saturated writer may be unable to realize them.
- Record discounted rewards at 1, 8, 32, 128 and 512 steps with gamma 0.99. Compare positive against negative perturbations. The held-action test fixes the first action and feeds that same action into the writer. The direct-only test changes the first policy action but supplies the original W to the first write.
- Initial paired-lane jobs 996 and 997 failed a zero-perturbation assertion. Their training checkpoints were retained. Jobs 999 and 1001 repeated the physics comparisons through identical lane slots after resetting simulator data, with a 512-step zero intervention check at every checkpoint. All jobs used mlq limit 1.

A 512-step contrast is a finite difference in a contact simulator. It can be sensitive to size and dynamics, and it is not the exact derivative of an infinite-horizon expected return. Checkpoints share a training trajectory. Lane counts are descriptive, not independent training seeds.

## Findings

At each checkpoint the table counts how many of 96 states favored moving along the estimated full gradient over moving against it. Q compares critic predictions under the two perturbed policies. The physics columns use discounted normalized reward over 512 steps. The scalar column uses the total derivative of the scalar critic as the direction. The last column is the median relative skew of the learned field, computed in job 1002. All diagnostic jobs used limit 1.

| Version | Updates | Q favors G | Physics favors G | Physics favors G at 5× radius | Physics favors scalar derivative | Median skew |
|---|---:|---:|---:|---:|---:|---:|
| Original | 32 | 58 | 50 | 52 | 52 | .698 |
| Original | 128 | 44 | 47 | 43 | 40 | .699 |
| Original | 512 | 58 | 38 | 52 | 46 | .676 |
| Original | 1,536 | 80 | 50 | 59 | 43 | .561 |
| Original | 3,072 | 39 | 57 | 45 | 52 | .694 |
| Stabilized | 32 | 96 | 50 | 40 | 49 | .213 |
| Stabilized | 128 | 96 | 45 | 52 | 43 | .323 |
| Stabilized | 512 | 96 | 11 | 7 | 15 | .695 |
| Stabilized | 1,536 | 96 | 0 | 0 | 65 | .677 |
| Stabilized | 3,072 | 93 | 0 | 2 | 2 | .687 |

At 1,536 updates in the stabilized trainer, the ratio of mean continuation-gradient norm to mean action-gradient norm was 38.96. Perturbing along the action component alone won 95 pairs. Perturbing along H while holding the first action fixed lost all 96. The full direction lost all 96 on raw reward too. The median normalized return difference between the two full-gradient branches was only −0.00045 at radius 0.01. The consistent sign is clearer than the effect size. At 3,072 updates the direct component also failed in 80 pairs. The late collapsed states have correlated behavior and should not be read as 96 independent failures of training.

The skew of the scalar Hessian was below 5e−16 for all samples. The separately estimated field violates the symmetry condition by a large margin. Using only the derivative of the scalar critic would enforce symmetry but did not reliably improve actual returns. A future candidate should be checked against both the gradient consistency and held-state payoff tests before expensive training.

Data paths under runs/ are Audit__hc_weight_slope_v1__1__1797046844 and Audit__hc_weight_slope_v2__1__1797046864. Each contains state snapshots, directional contrasts by lane and horizon, and results.json. The arrays store the paired difference divided by twice the radius. The audit can be run with python -m scripts.weight_belief.audit_hc --version 1 or 2 through mlq. Pass --resume with the matching folder to reuse snapshots.

## Scalar derivative experiment (v5)

The writer uses the total derivative of min(Q1,Q2) through the policy and the explicit weight input. At fixed replay action, the derivative target is gamma times row retention times the next total derivative, masked at termination. This follows from the diagonal Jacobian of the gated write at fixed evidence. Each scalar critic fits the TD target. The slope condition adds the squared Euclidean error of its weight derivative to this loss, summed over weight coordinates. The value control gives that error zero weight. Both use identical proximal writer training. No physics labels enter training.

HalfCheetah-v4, seed 1, 256 lanes. Jobs 1008 and 1009 scored −506.3 and −395.3 at 1M transitions respectively (last 20 episodes). Both were stopped after the third snapshot. Jobs 1010 and 1011 ran scripts.weight_belief.audit_scalar against the corresponding run folders. Contract jobs 1007 and 1012 passed six tests each. All jobs used parallel limit 1.

Counts below are wins out of 96 matched pairs for positive versus negative displacements of radius .01. Each horizon reports cumulative discounted normalized reward. Held fixes the first action and perturbs along the fixed-action derivative for 512 steps. Large uses the full gradient at radius .05 for 512 steps.

| Training | Updates | Q | 1 | 8 | 32 | 128 | 512 | Held | Large | Random |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Slope | 512 | 96 | 96 | 77 | 16 | 14 | 14 | 19 | 14 | 52 |
| Slope | 1536 | 96 | 2 | 8 | 1 | 1 | 1 | 1 | 1 | 55 |
| Slope | 3072 | 96 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 42 |
| Value | 512 | 96 | 96 | 73 | 39 | 33 | 33 | 38 | 39 | 41 |
| Value | 1536 | 96 | 1 | 11 | 3 | 3 | 3 | 5 | 4 | 50 |
| Value | 3072 | 96 | 1 | 2 | 3 | 3 | 3 | 2 | 2 | 54 |

At 3072 updates the slope critic predicted a mean gain of .00393. The realized mean difference was −.000154 normalized and −.00328 raw across 512 steps (reported central differences multiplied by .02). Zero perturbations produced identical paths by the reward checks. The sign failure persisted at five times the radius. The small magnitudes and shared training seed limit inference.

The forks test local directions under a frozen target writer with deterministic actions. They do not measure the realized change made by a shared writer training step. States differ across training conditions. The early reversal demonstrates short-term benefit followed by cumulative losses on many states. Later, even immediate reward usually moves downhill. Scalar consistency alone leaves the slope poorly calibrated. The recursive label inherits the target critic's action derivative, and the replay perturbations at fixed action provide no independent measurement of future payoff.

Files are under runs/HalfCheetah-v4__weight_bellman_hc_v5_slope__1__1797047177 and runs/HalfCheetah-v4__weight_bellman_hc_v5_value__1__1797047195. Pass each directory as --folder to scripts.weight_belief.audit_scalar via mlq. These two runs used default discount and retention. Subsequent snapshots store trainer arguments.
