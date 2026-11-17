# Learned update aggregation: design and evidence

Design only. Nothing here has been implemented or run. Labels: **[paper]** a claim made by a paper, **[measured]** read from this repo's logs or code, **[derived]** arithmetic or reasoning of mine from those, **[hypothesis]** untested.

Paper line numbers refer to `~/Documents/repositories/reading-list/markdown/<paper>/paper.md`. Short names: Elsayed (`2024-elsayed-streaming-deep-rl-finally-works`, 2410.14606v2), Gogianu (`2026-gogianu-revisiting-adam-streaming-rl`, 2605.06764v1), Sharifnassab (`2026-sharifnassab-intentional-updates-streaming-rl`, 2604.19033v1), Elelimy (`2025-elelimy-gradient-eligibility-traces`, 2507.09087v2), Farr (`2026-farr-streaming-rl-partial-observability-rtrl`, 2605.24709v2). Repo shorthand: S0 is `sepclip_stream_ac_v1_off`, job 16300. The control is `rtuaudit_A_off`, not rerun. STREAM is `cleanrl/ppo_continuous_action_sepclip_stream_ac_v1.py`. RESULTS is `benchmarks/sepclip_stream_ac_v1/results.md`.

## Summary

- A learned aggregator is an open and legitimate idea, but the evidence does not yet justify building one. The gap between S0 and the control is measured. Its cause is not. Job 16332 (`mechanism_diagnostic.md`) had started but had no results when this was written.
- The cheapest serious alternative has not been tried here. S0's ObGD is clipped at every logged point, so it acts as an L1-normalized step of |delta|/kappa (RESULTS:27). Intentional updates replace that step with a dimensionally motivated one at about the same cost, and report much faster early HalfCheetah learning on their own stack.
- **Recommended first experiment:** Intentional updates on S0's network and single stream (design O1), run against S0 alongside S0 with lambda 0. That sets the baseline any learned model must beat. It also moves step control out of the way so the coverage question can be read.
- The hard part of a learned model is its training signal. No signal I considered is unbiased for policy improvement, free of BPTT, and low enough in variance to use online. The best-founded learned candidate is the one that avoids meta-learning altogether: a regression head for the conditional mean of delta (L2). It is my proposal, and no paper tests it as an actor signal.

## 1. Mental model

Four functions are easy to conflate.

| Function | Question it answers | Control as run | S0 |
|---|---|---|---|
| Temporal credit | Which past outputs does this outcome credit? | Forward GAE, lambda .95, gamma lambda about .94, about 17 steps, computed once per rollout | Backward trace, lambda .8, gamma lambda .79, about 5 steps; one-step delta at current weights (STREAM:492, 535; trace at 507-510) |
| Variance and coverage | How many independent situations inform one parameter move? | 16 phase-staggered envs, 16384 samples, batch mean | One stream, one correlated trajectory. No batch mean. The weights themselves integrate steps over time |
| Sample reuse | How often does each sample produce an update? | 10 full-batch epochs; values are not recomputed between epochs | None. One gradient evaluation per sample, then gone |
| Update control | How far does the function move per update? | Adam per-entry scaling, per-group norm clip .5, ratio clip (V4:773-777, 1474), annealed lr .0024 | ObGD budget: L1 step |delta|/kappa on the clipped branch (STREAM:422-427), retraction after the step (STREAM:512-518) |
| Normalizers | What scale does everything operate in? | Observation and reward normalizers, no advantage normalization | Same normalizers. Reward scale acts as step size on the clipped branch (design D16) |

V4 is `cleanrl/ppo_continuous_action_sepclip_rtu_rtrl_v4.py`. Control flags are in `docs/sepclip-stream-matched-design-20261101.md:19-27`. GAE is in `cleanrl/shared/ppo_loop.py:63-75`.

**Adam moments** span two rows. They scale entries (control) and their first moment is a time average over at most a few rollouts (coverage). Adam's averages are of loss gradients. A trace averages output gradients ahead of the error that scales them (Gogianu l226-230).

### What ablating each one means

- **Removing ObGD replaces step control. It does not remove learning.** Something must still set the step. Elsayed's no-ObGD arm never learns on HalfCheetah. Its text says only "well-tuned Adam" (l677). The settings given are for classic AC(lambda): lr 1e-7, betas .9/.999, eps 1e-4 (l1892). [paper] That the ablation arm used similar settings is my inference. Either way this tests ObGD against one tuned Adam, not against every alternative.
- **Removing traces gives one-step TD.** Elsayed Fig 8 (l679-690, my figure read): HalfCheetah with lambda 0 reaches about 1750 at 2M against about 3600 with lambda .8. [paper] That is a large cost, but learning continues. Gogianu's C51 and DQN results are TD(0) with Adam, though their headline AQ(lambda) uses traces (l32, l505). Sharifnassab uses lambda .8.

### Corrections to the framing

1. **"ObGD and traces do the heavy lifting" is only partly supported.**
   - Elsayed Fig 7 (l666-677, read with the legend) has, on HalfCheetah at 2M: full about 3600, no SparseInit about 2800, no LayerNorm about 1400, no observation/reward normalization about 0, no ObGD about -100, classic AC about -200. [paper] The normalization ablation is nearly as bad as the ObGD ablation, and LayerNorm costs more than half. These are single-removal results on one interacting stack, so they do not add up to a ranking of contributions.
   - ObGD has been beaten or bypassed. Sharifnassab replaces it and reports a tie or better (§7, Table 1). Elelimy's QRC(lambda) uses plain SGD on MinAtar (App D). Gogianu's C51 and AQ(lambda) use variance scaling on Atari. [paper] None of these is S0's stack, and only Sharifnassab is continuous control.
   - Gogianu's AQ(lambda) still clips delta. Removing that clip crashed many runs (l455-458). Something must do the job, but it need not be ObGD. [paper]
2. **In S0, ObGD is not doing what its name says.** It never left the clipped branch, and alpha is inert (RESULTS:27). The predicted first-order overshoot has a p99 of .02-.05 against a bound of 1 (`bound/xi_first_order_p99`), with no sign flips. [measured] Here the rule is a normalized step whose size is set by kappa and |delta|. It is not an overshoot guard that fires occasionally. This is one reason for trying a replacement first.
3. **Traces and ObGD are not aggregators in the coverage sense.** A trace is a discounted sum of one stream's correlated gradients; it does not average independent samples (`docs/stream-ac-reference-audit-20261101.md:200`). No reference implementation we audited aggregates, apart from a Memorax mean over parallel envs (audit:201). ObGD is per-sample scaling. So "improving hand-designed aggregation" conflates two things: the trace (credit) and the absent coverage mechanism.
4. **Streaming does aggregate, through the weights.** At constant step size and frozen parameters, W streaming steps sum to the same displacement as a batch step (design l124-128). [derived in that doc] What differs from a batch:
   - *Order of operations.* ObGD normalizes each sample, then the weights sum them. Adam and the norm clip sum first, then normalize. Noise cancels before a batch step is sized, but a streaming step is sized before any cancellation. [derived]
   - *Sample-dependent weights.* The coefficient `sum_{t>=k} s_t (gamma lambda)^(t-k) delta_t` is reweighted by s_t (design l124-128).
   - *Independence and staleness.* Samples are correlated along one stream, and the parameters move during the sum.
5. **The gap to the control cannot be assigned to aggregation yet.** S0 differs from the control in credit horizon, coverage, reuse and step control all at once. RESULTS:36 calls this a package comparison. S0 also has no LayerNorm or sparse init, as D14 records. S0's 1209 at 2M is near Elsayed's no-LayerNorm arm at about 1400. That is suggestive at most: the stacks differ in several ways. Sharifnassab's no-LayerNorm HalfCheetah is about 2690, against about 2670 for StreamAC, so their rule did not rescue that ablation, though it did rescue no-SparseInit (4513 against 2959). S0 lacks both, and 2691 is still well above S0's 1454 (Table 1, l724-821). [paper] **The hypothesis that part of the deficit is the network, not the update, stays live.** Elsayed and Sharifnassab both pass 4500 on HalfCheetah on their own stacks within 5M (audit:188-192; Sharifnassab Table 1), so streaming as such does not imply a ceiling near S0's 1454. [paper, across different stacks]

### A displacement estimate

[derived, order of magnitude] Per-update L1 movement is about |delta|/kappa, and with roughly 13k entries (design l185) the mean entry moves about 1e-6 per update. Over one 16384-sample rollout at 1M, a straight line gives about 2e-2, and a random walk about 1e-4. The control's realized displacement is about 2-3e-3 RMS per rollout in the actor groups I read (`diag_adam/actor_first_net_per_step_lr` about .15, `actor_head` about .11, 10 steps, lr .0021; per-group, V4:989). [measured inputs]

So S0 can cover the control's distance only if its steps are substantially coherent. Neither magnitude nor coherence is exonerated by this estimate. It sets an all-entries mean absolute move against per-group RMS, and L1 concentrating on a few entries would change the comparison. Displacement is not progress either. M1 measures this directly.

Control KL per rollout (.013-.035, `approx_kl`) and S0 KL per update (p50 about 1e-6, RESULTS:29) cannot be compared by multiplication, since KL is quadratic in displacement.

### What the two new papers claim

**Gogianu, Adam.** Discrete control only: MinAtar 5 games, 9 seeds; Atari 55 games, 7 seeds, 50M steps. Target networks and replay removed; StreamQ wrappers, sparse init, LayerNorm and normalization retained.
- C51 with Adam betas .999 and eps .01 is competitive with StreamQ. DQN stays below StreamQ on Atari but well above DQN(1).
- AQ(lambda) (l498-517): `z = gamma lambda z + g`, `v = gamma lambda v + (1 - gamma lambda) g^2`, `w += eta clip(delta,-1,1) z/(sqrt v + eps)`.
- The eps-as-SNR-filter account rests on grid and toy evidence, so read it as a hypothesis.
- Limits: no continuous control, no actor-critic. The second moment is of the output gradient, not of delta z. Alg 1's v decay is short (gamma lambda), though the text stresses long history.
- Inconsistency: the abstract says mean score "approaches double" human, while l551 says about three times. I did not resolve it.

**Sharifnassab, Intentional.** Continuous and discrete. MuJoCo at 5M, 30 seeds, one setting per family. A step size is derived so that an update moves the output by a target fraction, using RMSProp scaling and a trace-aware normalization. It does not aggregate gradients.
- HalfCheetah 5064 +- 288 against StreamAC 4830 +- 128 at 5M (Table 1). The larger difference is early: Fig 1 reads about 4500 at 1M against about 2800, then flat. SAC reads about 14000, so it is far from the ceiling. Walker2d ties.
- Ablation (Fig 6, read): removing RMSProp or sigma mostly slows early learning. Removing delta clip barely matters on HalfCheetah.
- Limits: fidelity was measured at lambda 0 only, with no HalfCheetah row (Table 2). Trace fidelity rests on a Cauchy-Schwarz argument. Action-dependent normalization biases the update (App B), with cosine to the unbiased update reaching means from .59 on Ant to .93 on Humanoid (Table 4, also lambda 0, no HalfCheetah row). A cross-sample collateral effect exists and their guard did not help (App C). Gaussian policy, LayerNorm and sparse init. Nothing on Beta, SiTU, or unit-norm retraction. I did not inspect their code.

Neither paper demonstrates a solution for this setup, as you suspected. Both supply mechanisms and baselines.

## 2. Designs, cheap to ambitious

Notation. Per sample, `g` is an output gradient (V or log pi), `z = gamma lambda z + g`, and `u = delta z`. N is the entry count, about 13k. S0 already computes `g` per sample by hand VJP, so per-step terms below are **added** cost. Every design keeps retraction after the step. Costs are arithmetic estimates, none measured.

### Hand-designed baselines

**H1. Per-entry peak scaling (reference v3).** The streaming optimizer from the reference repo (audit:31-35, 153-159).
- State: `max_v`, N floats.
- Update: `max_v = max(beta max_v, |u|)`, `w += lr u/(max_v + eps)`.
- Cost: O(N) per step, memory N.
- May fix: L1 starvation, the possibility that the scalar L1 budget favors a few entries or starves others (design l185).
- Falsified if: entry-scaled S0 learns no faster, or if M2 shows scaling does not improve direction quality and it also shows no gain in return.

**H2. Per-entry variance scaling (AQ form or RMS of u).**
- State: `v`, N floats.
- Update: AQ form as above, or `v = beta v + (1 - beta) u^2`, `w += lr u/sqrt(v + eps)`.
- Cost: O(N), memory N.
- May fix: same as H1, plus attenuates entries whose update is mostly noise, if the eps-as-SNR account carries over.
- Note: the choice between the second moment of g (AQ) and of u (the diagnostic addendum) is a real difference. Moment of g does not respond to delta.
- Falsified if: no gain over S0 at equal samples.

**H3. Sum then normalize (block accumulation).** Not learned, and directly tests the order-of-operations point.
- State: per-stream z (16N for 16 streams), accumulator A (N).
- Update: `A += sum_i delta_i z_i`, parameters frozen for W samples. Then step `w += step_control(A)` and reset A.
- Cost: O(N) per sample. W is a design axis, not something to sweep at first: W=1 is stepwise, and W=16384 with 16 streams is one-epoch A2C with backward traces, i.e. the control with no reuse.
- May fix: noise inside the step sizing, and coverage with multiple streams.
- Falsified if: return does not rise with block size at fixed interaction.

### Output-space intended updates

**O1. Intentional AC on the S0 stack.** Sharifnassab §6, Algs 1 and 3, Eq 12.
- State: `nu` (N), `sigma_bar`, trace z and delta RMS per network; `Abar` for the actor.
- Update: `nu = EMA(g^2)`, `rho = 1/(sqrt nu + 1e-8)`, `sigma = <rho g, g>`, `alpha = eta / sqrt(sigma_bar <rho z, z>)`, with sigma_bar the running average of sigma (Alg 1; Eq 11 writes a sum, which differs by about 2.2x at gamma lambda .79, so follow the algorithm). Critic (Alg 1): `w += alpha clip(delta) rho z`, eta .5. Actor (Alg 3): `w += alpha A_tilde rho z`, `A_tilde = clip(delta)/Abar`, eta .05, the intended roughly 5 percent probability change.
- Cost: about 3 extra O(N) operations and N extra memory per network. Their count is 46N FLOPs per update in total.
- May fix: dimensional starvation, because the output-space step does not shrink with N as the L1 budget does [derived]; reward-scale dependence (D16), which disappears when the step targets a fraction of delta.
- Adaptation for this stack, requiring its own derivation: g is the Beta log-prob gradient through hand VJP, retraction changes the realized output movement, and SiTU's mean output may have different fidelity at the larger steps. The current xi measured-versus-first-order agreement (`bound/xi_measured_p99` against `bound/xi_first_order_p99`) was obtained at very small steps and says nothing about larger ones. Log realized fractional output change against intended, and KL.
- Falsified if: S0's early curve does not rise. Then step control is not the limit, or the network is limiting what any step can do.

**O2. Learned output budget.** Keep O1's normalization and make eta an output: `eta_t = eta_0 exp(f(c_t))`. Sharifnassab §9 suggests meta step-size adaptation (IDBD, MetaOptimize) as future work. [paper]
- State: small summary c_t. Cost: negligible beyond O1 plus the training signal of §3.
- May fix: a fixed eta too small early or too large late.
- Falsified if: f stays near zero, or a fixed schedule ties it.

### Learned, no recurrence

**L1. Scalar gate on u, per sample or per block.**
- State: gate parameters phi (small), running mean of raw gate.
- Update: `c_t = softplus(f_phi(x_t)) / EMA(softplus(f_phi(x_t)))`, `w += s_t c_t u_t`. Per-block variant has one c per parameter block, and uses block statistics.
- Features x_t for the actor must be measurable **before a_t**: state summaries and past provenance, not a_t or delta_t or the current ||z|| (which contains the current g). Action-dependent weights bias the update (Sharifnassab App B). [paper] By the same logic S0's existing `1/||z||_1` weight is action-dependent. [derived]
- A state-dependent gate reweights the state distribution of the policy gradient, even when action-independent. This is a new bias and has to pay for itself.
- Cost: small MLP forward per step, plus signal cost.
- May fix: uninformative or harmful samples dominating the integrated direction.
- Falsified if: an online gate does not beat S0 or the O1 base, or if the diagnostic's oracle, which is given the answer, shows no held-out gain. That oracle is linear and at one state only, so it can only demote this design, not eliminate it.

**L2. Conditional-mean head: learned aggregation across states.** [hypothesis, my proposal]
- State: head parameters theta. Plain regression without a trace is my simplification; the published backward h update uses one (Elelimy Eq 26).
- Update: `h(x_t) ≈ E[delta_t | x_t]`, with squared-error regression to delta_t. For the critic, x is the state, as with TDRC's `h(s)`. For the actor, x includes a_t, which makes h an advantage-like estimator, and the update replaces or blends delta with h: `w += alpha (b delta_t + (1-b) h(x_t)) z_t`.
- Cost: one small head forward and gradient per step. Sharing no weights with the critic avoids disturbing it.
- May fix: per-sample delta noise, by pooling across similar states and actions rather than along a trajectory. It aggregates experience through generalization with no meta-gradient. Precedent: h is learned from delta without BPTT in Gradient PPO (MuJoCo, batch, Elelimy §5) and QRC(lambda) (streaming, MinAtar, §7), both as a gradient correction. [paper] Replacing delta with h in the actor is untested there.
- Limits: regression target tracks a moving value function, so h lags. A head with error biases the actor. It adds a second critic-like model, which the queue asks to avoid where unnecessary.
- Falsified if: h's held-out variance explained does not exceed a mean predictor, or the blended update has no return gain or direction gain over raw delta.

### Learned recurrent summaries over updates

**L3. Summary of successive updates.** Directly compressing u (N dimensions) per step is the cost trap. Three cheap inputs:
1. Per-block statistics: log norm, sign agreement of u with the running mean, delta quantiles.
2. Sketch: `p_t = P u_t` for a fixed sparse P with k dims (say tens), O(nnz) per step.
3. Cosines between u_t and a running accumulator A_t, O(N).

- State: `c_t` (k floats), and optionally A_t (N floats). The summary is a learning-only signal, never entering the actor.
- Update: `c_t = RTU(c_{t-1}, stats_t)` or a fixed multi-timescale EMA bank. `A_t = b_t A_{t-1} + (1 - b_t) u_t`, `w += s_t A_t`, `b_t = sigmoid(f_phi(c_t))`, or gating per L1.
- No BPTT: either a fixed bank with a learned readout, or an RTU with RTRL at cost linear in its small size (Farr). Comparing the two shows what a recurrent cell adds.
- This is not ordinary momentum only if b_t uses information momentum lacks. If b_t settles near a constant, it **is** momentum, and fixed-b momentum is the mandatory control (the queue excludes "ordinary optimizer momentum" as the idea, l294).
- May fix: step direction changes of sign or regime, with the model detecting when the integrated direction is stale.
- Falsified if: EMA bank plus linear readout ties it, or fixed b ties it, or held-out prediction of next-window alignment is no better from `c_t` than from a current-window cosine.

### Source-aware recurrence

**S1. Same-env across updates. S2. Across envs within an update.** Understood separately in §5, combined only after that.

Tokens, per stream i at step t: `tau_{i,t} = (block stats or sketch of u_{i,t}, log within-episode time, episode-boundary flag, update age since parameter version k, relative stream marker)`.

- S1: `c_{i,t} = R(c_{i,t-1}, tau_{i,t})`, one summary per stream. Reset policy at episode boundaries is itself a design decision: the update statistics may be meaningful across episodes, but the physical state is not.
- S2: `c_t = R(c_{t-1}, Pool_i phi(tau_{i,t}))`, where Pool is a permutation-invariant set function (mean plus max, or attention with very small heads), with `w += (1/16) sum_i gate(c_t, tau_{i,t}) s_{i,t} u_{i,t}`.
- **Physical hidden states stay separate.** Any RTU hidden state `h_i` and its RTRL sensitivity are per-env and receive no write from c. Summary c reads only update statistics. Traces stay per-stream.
- **Stream ID.** An absolute ID generalizes only within that stream (`mechanism_diagnostic.md:46`), and stream 7 has no meaning. Prefer relative provenance: same stream or not, age, within-episode time, and episode phase. Include absolute ID only as a named ablation, since it can capture only persistent per-stream phase.
- **Deployment.** Learning-only, so nothing here is required at evaluation.
- Cost: 16-stream stepwise needs 16 forward-backward passes per env-step tick. The matched design estimates 10-20k SPS, unverified (design l232-237). Traces 16N. Tokens O(16 k). Memory is small, and compute is mostly the multi-stream gradient, which S1 alone does not need.
- May fix: S2 could weight streams by cross-stream agreement rather than taking a mean. S1 could learn what one stream's history predicts about its own update quality.
- Falsified if: S2 does not beat its plain unweighted mean (`mean_i s_i delta_i z_i`). S1 is falsified if it does not beat L3.

### Retained online state or replayed samples

| | Retained state (z, nu, A, c) | Replayed samples (buffer, reused epochs) |
|---|---|---|
| Content | Past contributions, already computed at past parameters | Raw transitions, re-evaluable at current parameters |
| Staleness | Fixed at creation; decays only by the state's own forgetting | Gradient can be fresh; data still comes from an older policy, needing off-policy care |
| Cost | O(state) per step, no extra gradient evaluation | One gradient evaluation per reuse, memory O(samples) |
| Information | Lossy, fixed compression chosen at write time | Lossless, but a reused sample contains no new interaction |
| Accounting | One gradient evaluation per sample | Must count evaluations per sample and age |

The control is replay in this sense, with 10 evaluations per sample within one rollout. Every design above except H3-with-reuse is retained state. Retained state cannot revise an old contribution at new parameters, which is the price for its low cost. A learned gate cannot undo an update that has already been integrated into w or A, and can only weight the next.

## 3. The aggregator's training signal

Common issue: **the output changes both data and target**. A gate alters w, which alters the policy, data, value and delta. Any signal measured after a gated update is a function of the gate. Fitting online, the problem is nonstationary by construction, and a target that looks learnable may just be measuring autocorrelation.

| Signal | Form | Status | Derivatives needed | Main failure |
|---|---|---|---|---|
| Future TD reduction | `|delta_t| - |delta_t+k|`, or on a held sample | **Proxy.** E[delta^2] contains transition noise (double sampling) and bootstraps on a moving target | First order | Policy improvement raises TD error, so it penalizes learning. Rewards freezing the actor, gating toward critic-only |
| Next-window alignment | `<u_t, u_bar_{t+gap}>` | **Proxy.** For a true objective, `<grad J(w_{t+1}), u_t>` is the one-step hypergradient of the step s (times s for log s). Semi-gradient TD and advantage-based PG have no such J, so it is a heuristic for the critic | First order | Autocorrelation: traces correlate over about 5 steps (STREAM decay .79), states much longer. Requires gap beyond trace horizon, and cross-episode or cross-stream windows reduce it but do not remove it |
| Split-stream agreement | `<d_a, d_b>` for independent streams | **Unbiased for <E d_a, E d_b>** given frozen parameters and independent streams, which is ||E d||^2 only if they are identically distributed. Staggered phases weaken that, and moving parameters make it approximate. **Proxy** for usefulness: shared bias of the critic passes straight through and looks like signal | First order | Rewards large coherent updates, including wrong ones. Needs at least 2 streams, so unavailable to one-stream S0 without splitting along a stream, where independence fails |
| One-step online hypergradient (IDBD-like) | `phi += b <delta_{t+1} z_{t+1}, ∂(c_t u_t)/∂phi>` | First-order truncation, **biased** by ignoring curvature and all future effect. Short-horizon bias is well known in meta-optimization [background, not read for this doc] | First order if truncated | Noise-driven drift of gate, and tends to shrink steps; Sharifnassab §9 names this family as future work only |
| Multi-step meta-gradient through updates | Differentiate J(w_t+k) through k updates | Least biased form of this family | **Second derivatives or BPTT: excluded** | Excluded by constraint |
| Returns | Episodic return, or held-out return differences | **Unbiased for the objective only in frozen A/B comparison**, as in M3 | None | Delayed, extremely noisy, one value per 1000 env steps, credit spread over thousands of updates. Use it to evaluate, not to train a gate |
| Conditional-delta regression (L2) | `(h(x_t) - delta_t)^2` | **Unbiased target** for E[delta|x] at fixed policy and value, then moving as they move. Trains a predictor; does not train "what improves the policy" | First order, one head | Lag, generalization error, no direct collapse to zero. Replacing delta with h has unproved effects on the actor |
| Fixed non-learned rule | none | Not applicable | none | Cannot adapt, but cannot collapse. Mandatory baseline |

### Practical issues

- **Parameter staleness.** The signal for u_t arrives at t+gap, after up to `gap` further updates. With S0's tiny steps this is small relative to noise. With O1's larger steps it will not be. Storing all u over a gap costs gap x N; storing sketches costs gap x k.
- **Generalization across states and phases.** A gate fitted late is a gate for late states. Episode time and phase features can produce gate variance that merely encodes gait phase. The diagnostic's fit is at one state only and says nothing here. Evaluate online at multiple training stages.
- **Collapse.** All first-order signals can favor shrinkage, and a critic-only signal can freeze the actor. Guards: normalize gate to unit running mean so it can only **redistribute** a fixed budget, floor it, log effective sample size `(sum c)^2 / sum c^2`. Mean-preserving normalization also keeps gate and step control separately ablatable. A learned step **size** (O2) has no such guard, which is why it comes later.
- **Self-fitting.** Cross-fit: stream a's gate target comes from stream b. In one stream, use nonoverlapping windows with a gap, accepting that this is weaker.
- **Is the meta-learner cheap?** Scalar or block gates: yes, a few extra dots. Per-sample gates need per-sample credit against a future vector, so they need a sketch ring or batched delayed evaluation. If that becomes substantial, per-block is the only form meeting the constraint.

### Judgment

Learned gating is **not justified yet**. Three facts need to be established first, and none is:
1. Direction quality limits this rule (branch in §4).
2. A hand rule with correct scaling has been tried on this stack.
3. Something causally predicts update quality online, without a reference.

If gating proceeds: **split-stream agreement as the training signal, with held-out next-window alignment and return as evaluation only, and a mean-preserving gate.** Its estimand is clear and sits closest to the coverage question, even though it is signal power, not improvement. Returns measure the objective but are too sparse to train on, and L2's target answers a different question. If there is one stream only, L2's regression is the only learned option here with a defined target.

## 4. Minimal fair comparisons

### Budget accounting

Every arm reports these columns, read at matched distinct environment samples: distinct samples, gradient evaluations per sample, update age (parameters behind the gradient, data behind the update), retained memory, wall-clock SPS. Comparisons read at common interaction up to the shortest arm (about 4.93M for S0's speed), including the early curve, where the largest gap opens (RESULTS:9-21). Use `scripts/_runs.py`, per design §5.

Comparing a one-evaluation stream with a ten-evaluation batch at equal samples gives the control ten times the gradient evaluations. This is legitimate as an interaction comparison, and it is not a compute match. Report which one is claimed. S0's CPU per-step cost and the control's GPU batches are not directly comparable either.

### Bases

- **S0:** job 16300 as run, one stream, lambda .8.
- **S0-lambda0:** `--trace-lambda 0`. New run. I saw no validation rejecting it in `validate_args` (STREAM:100-108), but have not checked further.
- **Control as run:** `rtuaudit_A_off`, from logs, not rerun.

### Comparisons

Forecasts are directional, single-seed, and held loosely. Each decision is a judgment on the curve and the mechanism metrics, not a threshold.

| ID | Arm | Base | Removes or adds | Forecast | Decision |
|---|---|---|---|---|---|
| E0 | Job 16332 (already queued) | S0 final state | Frozen-state direction quality | Authors' forecast: coherence/SNR primary. Applies to a plateau only | Sets branch below |
| E1 | O1, lambda .8 | S0 | Replaces step control only | Faster early, plateau well above S0. Still below control. Sharifnassab's LayerNorm result warns the gain may be capped on this network | Rises substantially: O1 becomes the base all learned arms must beat. Does not rise: step control exonerated; look at network and coverage before any aggregator |
| E2 | S0-lambda0 | S0 | Removes temporal credit | Below S0, but learning continues, as in Elsayed Fig 8. Tests the "traces" half of the premise on this stack | Tie: traces are not limiting here, so credit-based aggregator ideas drop. Large loss: temporal credit is doing real work, and traces stay in every arm |
| E3 | Control with `--update-epochs 1 --num-minibatches 10` | Control | Removes reuse; keeps update count and lr; each update sees 1638 samples | Somewhat below control, far above S0 | Near control: reuse is not the gap, so coverage or step control is. Well below: reuse may matter, which would count against retained-state designs without proving they cannot substitute. Confound: noisier minibatches change Adam's m/sqrt(v) and the .5 clip, so equal lr does not mean equal displacement; read `diag_adam/*_net_per_step_lr` with it |
| E4 | H3 16-stream, block sum, on the E1 winner's step control | Same one-stream rule | Adds coverage, sum then normalize | Rises with coverage if M2 shows it | Rises: hand aggregation is a real lever, and L1/S2 now have a base. Flat: coverage not limiting |
| E5 | Offline probe on `mechanism_diagnostic_records.npz` | Hand statistics, mean predictor | Can provenance features predict held-out update quality at one state? | Weak; mostly phase and delta magnitude | Only predictive and no feedback, so it can only reject. Positive result unlocks one online gate; it is not evidence of return gain |
| E6 | L2 on best hand base | That base | Regression denoising of delta | Critic-side little change; actor-side uncertain | Variance explained and return. Failure closes the "no meta-learning" branch |
| E7 | L1 gate, split-stream signal, mean-preserving, on E4's base | E4 with fixed uniform gate | Learned redistribution | Small gain at most; more likely tie | Tie after these prerequisites: learned scalar gating is not worth pursuing |
| E8 | L3 EMA bank vs RTU vs fixed-b momentum | E7's base | Recurrence over updates | Ties fixed b unless E5 or E7 showed real predictability | Recurrent beats fixed and EMA: proceed to §5. Otherwise stop |

### Order, with diagnostic branches

Default: **E0 reads first, then E1 and E2 together.** E2 needs no code and E1 needs one new version file. E3 needs no code and can run with them when queue capacity allows. Then E4, then learned arms in numerical order, with each conditional on the previous decision.

Job 16332 changes this as follows. All are branches, since results are not known.

| Result | Reading | Change |
|---|---|---|
| 16-stream cosine clearly above one-stream | Stream correlation matters | E4 first, using existing ObGD to change one thing, then E1. S2 gains standing |
| High one-stream cosine at 16384 **and** M3 gains at larger scale | Magnitude limits | E1 first, exactly the "derived per-sample step budget" in the decision rule (`mechanism_diagnostic.md:16`). Learned models wait |
| One- and 16-stream noisy, single directions gain nothing, **pooled reference direction gains** | Noise, and averaging helps | H3 with larger block ahead of E1, then L2. This is the strongest case for learned aggregation |
| Directions noisy, **pooled reference also gains nothing** | Bias, critic, or state | No aggregator can fix this at this state. Critic-target fix first (a route the decision rule names); no learned arm until that changes |
| Lambda 0 direction quality near lambda .8 | Traces not limiting at this state | Lowers E2's expected loss, keep E2 because the plateau state does not inform early learning |
| Per-entry scaling improves direction quality against both references | Scaling is direct leverage | Prefer H2 alongside E1. O1 includes RMS scaling, so reading both separates scaling from output targeting |
| Oracle per-sample gate shows little held-out gain | Linear per-sample weighting has little headroom at this state | Demote L1 per-sample, keep per-block as a low priority. Not a verdict on early states or nonlinear gates |
| Oracle shows substantial held-out gain | Weighting has headroom **given a reference** | E5 becomes necessary: can anything without a reference predict it? |
| Job fails, or results are mixed | State it plainly | Proceed with the default |

**Limit on all branches.** M1-M4 are one state on a plateau at 4.93M, one seed. The early gap (500k: -18 against 595; 1M: 319 against 2460, RESULTS:9-21) is untouched by them. No saved early state exists, so an early-state version would need a checkpoint from a rerun.

## 5. Relationship to the two source-aware ideas

From `docs/research-queue-20261101.md:292-311`. That stage is blocked until the base is sound (l294, l315). The designs above do not unblock it. E1 to E4 could.

**Idea 1, same env across updates (S1).** What already carries across updates: weights, trace, normalizer statistics, nu, and any RTU hidden state. What is new is an explicit learned summary of *update statistics*, not of observations. Retained state, so no extra interaction or gradient evaluation. It works with one stream, so it can be tested without coverage. Mechanism question: can a stream's own update history predict the quality of its next update? L3 is the same question without provenance. So S1 must beat L3 to show provenance itself matters.

**Idea 2, other envs in the same update (S2).** New information: independent evidence at the same parameters, which no one-stream design can obtain. The original batch size (16384) is an information budget reference, not a window. H3 is S2 minus learning, so S2's control is **unweighted mean, then sum then normalize**. The mechanism question: does learned cross-stream weighting beat an average? Forecast: averaging captures most of the coverage value, because a mean is near-optimal for roughly exchangeable streams. Learned weighting would need to exploit non-exchangeable phases. [hypothesis]

**Keeping them separately understandable.**
- Separate arms, each against its own non-learned control: S1 vs L3, S2 vs H3.
- Separate state: S1's c_i is per stream, S2's c is shared, and neither writes to physical hidden state.
- A combined arm needs both individual results first. If neither alone helps, combination gets no run. If either alone explains the gain, combination must beat that arm.
- Coverage (idea 2) is measured by M2's 16-stream arm, and idea 1 has no equivalent yet. E5 is a weak stand-in.

Queue constraints check: neither idea requires BPTT, as RTRL or fixed banks suffice. S1 is cheap. S2's compute is dominated by 16-stream gradients, which H3 pays first, so its marginal cost is small but its absolute cost relative to S0 is not. The comparison must state that.

## 6. Limits of this document

- Job 16332 had produced no results. All branch content is conditional.
- Figure values are my reads from plots (Elsayed Figs 7 and 8; Sharifnassab Figs 1 and 6), approximate.
- Sharifnassab's and Gogianu's code was not inspected. Formulas come from the papers' text and algorithms.
- All stack transfer is hypothesis. Every paper result here uses LayerNorm and sparse init, on Gaussian or discrete policies. None tests SiTU-GLU, Beta, or SepClip retraction.
- Cost figures are arithmetic, and the 16-stream SPS estimate is the design doc's.
- Single seed, as the project standard requires: an arm's outcome here is one observation, not an effect size.
