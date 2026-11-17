# Energy Gibbs v2: red-team review

Read-only inspection; no runs or tests executed. Independent review corroborated the findings. References to **trainer** mean `cleanrl/ppo_continuous_action_sepclip_energy_gibbs_v2.py`.

**1. High: PL is not guaranteed return ascent, even with perfect mixing.** [trainer:280](../../cleanrl/ppo_continuous_action_sepclip_energy_gibbs_v2.py#L280), [trainer:295](../../cleanrl/ppo_continuous_action_sepclip_energy_gibbs_v2.py#L295).

The header's “biased when K sweeps do not mix” understates the problem. Stationary pseudolikelihood scores are generally not joint policy scores. Counterexample: binary x,y in {−1,+1}, `p_theta ∝ exp(theta(x+xy))`, evaluated at theta=0. The true score is `x+xy`; the summed PL score is `x+2xy`. With exact advantage `A=2x−1.5xy`, the true return gradient is **0.5**, while PL gives **−1**: its ascent step decreases return. Shared actor parameters can couple unary and pair outputs this way.

Non-mixing adds another defect: for executed endpoint law mu_K, generally `E_mu_K[sum_i grad log q_i] != 0`. Therefore even subtracting an action-independent state baseline changes the expected update; critic error leaks directly into actor learning. Your TV measurements establish potentially severe endpoint mismatch for that random head, not its size in learned policies. Increasing K cannot repair the stationary counterexample.

**Fix:** use trajectory likelihood for policy gradients; label PL a heuristic local objective. Before trusting PL, compare its gradient with the exact trajectory gradient on identical rollout data, including gradient inner products and baseline-shift sensitivity.

**2. High: PL clipping/KL does not control executed-policy change.** [trainer:11](../../cleanrl/ppo_continuous_action_sepclip_energy_gibbs_v2.py#L11), [trainer:287](../../cleanrl/ppo_continuous_action_sepclip_energy_gibbs_v2.py#L287).

Shapes and reductions are consistent: advantage broadcasts across cells, surrogate sums cells, clipfrac averages cells. But non-mixed endpoints do not follow the scored full conditionals, so neither reported KL expression estimates behavior KL. Under stationarity, expected conditional KL sums still differ from joint KL. Small conditional changes can conceal large redistribution between metastable modes. PPO clipping is not an “exact local trust region,” even for true likelihoods.

**Fix:** rename PL metrics as conditional discrepancy and cell clipfrac; use path likelihood ratios/KL to assess actual sampler change. Report final post-update metrics, including matrix normalization. `pl_nocoupling` retains per-cell clipping, so it is not equivalent to the reference's joint-ratio PPO control. Distinguish optimizer effects from coupling effects.

**3. Medium: exact trajectory scoring pays for discarded randomness.** [energy_gibbs.py:119](../../cleanrl/shared/energy_gibbs.py#L119), [energy_gibbs.py:134](../../cleanrl/shared/energy_gibbs.py#L134).

The path likelihood is valid for any K, but longer paths can consume clipping/KL budget without changing useful actions. With coupling disabled, earlier draws are independent of the final executed draw: their reward-weighted scores have zero expectation and add variance. Path KL upper-bounds endpoint KL; it may be much larger.

**Fix:** analytically marginalize overwritten draws in the uncoupled case, recovering the final-action likelihood. For coupled chains, use draw-specific continuation-value baselines independent of the draw being scored, and report score variance/clipfrac versus K. Do not interpret trajectory underperformance as evidence against symmetric energies.

**4. Low: entropy and changed-cell diagnostics are mislabeled or contaminated.** [energy_gibbs.py:135](../../cleanrl/shared/energy_gibbs.py#L135), [trainer:543](../../cleanrl/ppo_continuous_action_sepclip_energy_gibbs_v2.py#L543).

Trajectory entropy sums only final-sweep draw entropies: neither complete-path nor endpoint entropy. Currently diagnostic-only because `ent_coef=0`. Warmup also accumulates `changed`, but the first denominator counts only rollout actions, potentially producing a rate above one.

**Fix:** name entropy as final-sweep conditional entropy; sum every draw if path entropy is intended. Reset `changed` after phase warmup. The inherited width metric at `energy_gibbs.py:170` still includes marginal mean displacement and cannot isolate noise width.

**Checks passed by inspection; remaining coverage gaps.** [energy_gibbs.c:127](../../cleanrl/shared/energy_gibbs.c#L127) agrees with device transposes. [energy_gibbs.py:130](../../cleanrl/shared/energy_gibbs.py#L130) correctly uses current-sweep earlier cells and previous-sweep later cells. Parameter-independent bin/scale shifts cancel in ratios. No concrete compile hazard found: loss paths have static tensor shapes. However, [test_energy_gibbs.py:36](../../tests/test_energy_gibbs.py#L36) validates only the last host cell; add every-cell inverse-CDF replay and compiled/eager loss-gradient parity for both modes when authorized. Existing eager tests do not establish compiled correctness.

V1's 8270 full versus 8097 shape-only remains unresolved relative to supplied variability; those results do not yet establish a coupling benefit.
