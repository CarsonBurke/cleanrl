# Energy sweep v1: critique and next experiments

Evidence checked 2026-11-13: jobs **20016–20019 remain queued**, each declaring concurrency limit 6; `score_runs.py energy_sweep_v1 ...` found no runs. Nothing below is an observed v1 learning result. The reference independently reads **8923 last-20 return at 7,995,008 steps**, with matched-step returns 2457/4626/6773 at 1M/2M/4M. The supplied ~470 run variability is more relevant to improvement claims than its episode-level confidence interval. No experiments were launched.

## 1. Ranked critique

**1. The tractable likelihood discards the principal CRAM mechanism.** [energy_sweep.py:111](../../cleanrl/shared/energy_sweep.py#L111), [energy_sweep.c:42](../../cleanrl/shared/energy_sweep.c#L42).

Writing each conditional numerator as exp(f_i), the implemented joint is

`log q(c|s) = sum_i f_i(c_i,c_<i,s) − sum_i log Z_i(c_<i,s)`.

It is not the Boltzmann joint proportional to `exp(sum_i f_i)`. Prefix-dependent normalizers introduce additional interactions; future compatibility never revises earlier choices. At fixed base/unary heads, joint zero's marginal cannot change through M. PPO's likelihood is valid, but CRAM's symmetric constraint propagation, relaxation and energy-descent argument do not transfer. The hypothesis being tested is a restricted autoregressive policy, with arbitrary joint-order bias. Reversing order is a meaningful structural ablation; adding more sweeps would require a new likelihood derivation.

**2. Most pair parameters have worse signal than the stated second-order argument suggests.** [energy_sweep.py:106](../../cleanrl/shared/energy_sweep.py#L106), [energy_sweep.py:119](../../cleanrl/shared/energy_sweep.py#L119), [ppo_continuous_action_sepclip_energy_sweep_v1.py:259](../../cleanrl/ppo_continuous_action_sepclip_energy_sweep_v1.py#L259).

For a direct pair-head output,

`d log q / d M_ij = psi_j(c_j) outer [psi_i(c_i) − E_qi psi_i]`.

Near independence, with locally smooth Q and approximately symmetric bases, psi1 is odd and psi2 even. Their four products first detect **quadratic, cubic, cubic and quartic** action effects, respectively: signal scales like `sigma_i sigma_j`, `sigma_i sigma_j²`, `sigma_i² sigma_j`, and `sigma_i² sigma_j²`. Thus 45 of HalfCheetah's 60 pair outputs target higher-order structure, while linear advantage fluctuations still contribute estimator variance. Skewness and contacts can invalidate this expansion; measure rather than assume useful signal.

Ten epochs on one rollout do not supply ten independent estimates. Mean changes move the *joint* ratio past clipping thresholds, suppressing the same samples needed by the weak pair scores. Shared actor norm clipping is another interaction, although Adam can largely cancel uniform gradient rescaling. Only 487 fresh batches arrive while learning rate approaches zero: delayed discovery of useful shape leaves little adaptation budget. Report independent-trajectory gradient agreement by feature block and epoch, not just field RMS or gain.

**3. The ablations and width metric cannot identify coordination.** [energy_sweep.py:103](../../cleanrl/shared/energy_sweep.py#L103), [energy_sweep.py:162](../../cleanrl/shared/energy_sweep.py#L162), [ppo_continuous_action_sepclip_energy_sweep_v1.py:508](../../cleanrl/ppo_continuous_action_sepclip_energy_sweep_v1.py#L508).

Base centering does not imply `E_q psi_j=0` once upstream marginals change. Decomposing psi_j into its current mean and centered remainder makes `M_ijᵀ E_q psi_j` an effective unary field. “Coupling” therefore buys additional marginal shape as well as dependence.

Moreover, even with fresh prefixes the width numerator equals `Var_q(U_i) + (E_q U_i − mean_base,i)²`: mean motion alone registers as widening. Here diagnostics use **updated heads with old prefixes**, adding distribution mismatch. Entropy's chain-rule estimate is likewise unbiased only under its own prefix distribution. These are diagnostic limitations, not likelihood bugs; entropy has zero loss weight. Keep the useful factorial design, but compare against a fresh-sample marginal-matched independent policy before attributing gains to coordination.

**4. Torque multimodality is not gait exploration.** [energy_sweep.c:97](../../cleanrl/shared/energy_sweep.c#L97), [energy_sweep.c:115](../../cleanrl/shared/energy_sweep.c#L115), [energy_sweep.py:177](../../cleanrl/shared/energy_sweep.py#L177).

Mode choices are redrawn every timestep. Conditional histogram peaks establish neither persistent gait trials nor temporal diversity. Instantaneous covariance could help HalfCheetah, but repeatedly switching torque modes may destabilize Hopper/Walker. Also, fixed-bin jitter imposes physical standard deviation at least `2/(64 sqrt(12)) = 0.0090`; within-bin return variation cannot train the actor. The both-off arm tests this representational change, not merely sampler overhead. Log occupied bins and standard deviation relative to bin width before blaming failed learning on coupling.

## 2. What CRAM contributed that remains unused

The [paper](../../../reading-list/markdown/2026-hoover-cram-classical-energies-reasoning/paper.md), §3 and Appendix D.1, learns from **labeled complete solutions**, contrasting every single-cell replacement through pseudolikelihood. PPO already avoids BPTT through sampled actions; v1 inherits no training-speed advantage from removing it. Cloning successful torques locally supplies neither counterfactual returns nor proof of good coordination. A return-trained action critic could provide local comparisons, but its errors would become optimization targets.

Focused relaxation and multiple chains search a shared compatibility landscape; v1 has neither. They become plausible for contact recovery or short trajectory plans, especially Hopper/Walker, only after learning an energy predictive of return. Raw policy energy cannot certify action quality: state-dependent additive constants preserve the policy but change thresholds. Prefer predicted improvement or uncertainty to absolute-energy stopping, and measure return diversity across chains rather than minimum energy alone.

Appendix F's hidden solution is `z*=(mI−A)^−1 e_goal`, where `m>4`. Its Neumann series accumulates discounted graph walks: successor-like, not automatically a control value function. MuJoCo lacks the supplied maze adjacency and goal boundary. A directed transition model would instead yield `v=(I−gamma P_pi)^−1 r`; forcing symmetric mechanics would erase dynamics. This is an interesting critic direction, but learning a faithful state abstraction is likely more expensive and uncertain than repairing credit assignment. Temporal cells offer a more direct test of sustained exploration.

## 3. Next versions, ranked by expected gain per compute

### First: v2, local credit with an explicit joint trust constraint

Keep the distribution unchanged. Fit cross-fitted prefix baselines `b_i(s,c_<i) = V(s) + sum_{j<i} w_ij(s) dot psi_j(c_j)` to the existing return targets G, splitting by environment trajectories. Keep baseline gradients separate from the actor. Define

`A_i = stopgrad(G − b_i)`; `r_i = q_theta,i(c_i|prefix)/q_old,i(c_i|prefix)`;

`L_local = E_old sum_i min(r_i A_i, clip(r_i,0.8,1.2) A_i)`.

At the old policy this preserves the expected unclipped gradient of the existing GAE estimator; prefix baselines have zero expected score contribution. It targets prefix-predictable return noise and removes joint-ratio masking. Finite updates deliberately change PPO's surrogate.

Constrain `K = E_old sum_i KL(q_old,i(.|prefix) || q_theta,i(.|prefix)) <= delta`. Enumerating bins is exact per prefix; the outer expectation remains sampled. Match delta to control update KL. Enforce after matrix normalization, backtracking/rejecting candidate updates. Preserve gradient norm 0.5 and annealing initially.

Create `cleanrl/ppo_continuous_action_sepclip_energy_local_credit_v2.py`; add prefix baseline heads, cached old conditional probabilities and the new loss there. Put any distribution API additions in a new `cleanrl/shared/energy_local_credit_v2.py`; leave v1 frozen.

**Confirm/refute:** held-out trajectory agreement of pair gradients, per-cell clipping, final joint KL, and return against v1 at matched KL. **Failure:** prefix baselines cannot remove current-cell mean noise; local clipping introduces baseline-dependent finite-step bias, and average KL misses rare prefixes. Reject if gradient agreement fails despite better baseline prediction.

### Second: v3, a global energy over persistent motor programs

Make cells temporal choices rather than individual joints. Two four-valued latent cells give only 16 configurations:

`q(z|s) = exp(−u1(s,z1)−u2(s,z2)−K(s,z1,z2))/Z(s)`.

Enumerate Z exactly. Hold z for eight steps; use continuous Beta logits `h(s_t)+D(s_t,age)e_z`. Initialize small distinct balanced decoder perturbations so modes have something to select. This preserves feedback while making exploration temporally coherent. An unrestricted K is equivalent to a 16-way categorical: any gain establishes a temporal-mixture advantage, not an energy-model advantage.

Create `cleanrl/ppo_continuous_action_sepclip_program_energy_v3.py`; extend its actor/host mirror and store z/start/age. Use option-start PPO for q with segment advantage `sum_{j<h} gamma^j r_j + gamma^h V_boundary(s_h) − V_boundary(s_0)`, and per-step PPO for the decoder with `V(s,z,age)`. Set continuation to zero at genuine termination; at renewal use `V_boundary(s)=E_q V(s,z,0)`; inside unfinished options bootstrap the continuing conditional value. Credit q once per initiation. Latent likelihood is observed and exact; do not score the action marginal as a single Beta or reuse a one-step advantage for the program.

**Confirm/refute:** compare eight-step persistence against one-step resampling with matched action marginals; measure segment-return separation and torque autocorrelation. Highest upside is coherent HalfCheetah gait discovery. **Failure:** mode collapse, decoder compensation, or commitments that prevent balance recovery in Hopper/Walker. This tests a missing temporal mechanism rather than spending more compute sampling v1.
