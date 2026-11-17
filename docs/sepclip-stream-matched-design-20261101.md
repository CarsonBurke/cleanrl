# Stream AC and RTU versions of the SepClip control: matched design, 2026-11-01

**Changelog, 2026-11-01.** Revised to resolve `docs/sepclip-stream-design-review-20261101.md`. The learning rule now uses the paper's constants (lambda .8, tau .01, kappa_v 2, kappa_pi 3), and the derived kappa rule and bound-measurement job are gone. One env and no warmup are now listed as decisions. Autocull is dry-run. The RTU difference-in-differences is removed. The frozen-parameter identity and test 8 are corrected, and tests are added. Difference numbers were reassigned, so older references to D5-D16 no longer apply.

**Changelog, implementation review, 2026-11-01.** Applied `docs/sepclip-stream-impl-review-20261101.md`: the truncation bootstrap departure is in D16; the readout goes through `scripts/_runs.py`; compile agreement is "to rounding"; S1's parameter count is in D12; S1's xi linearization is labelled; autocull is `--ref rtuaudit_A_off`, dry-run, to a file; S0 and S1 run concurrently, not chained; reach is marked unmeasured either way. V level, signed delta, per-update policy change, compile time and final saved state were added to the logs, and the diagnostic interval is 131072.

Design only. Nothing here has been implemented or run. It replaces `ppo_continuous_action_rtu_stream_ac_v1.py` as the base for Stream AC work; that file's stack is not scored against SepClip.

**The design:** keep SepClip's observations, network, activation, normalization, action distribution and execution settings, and replace PPO-Adam with the papers' AC(lambda)-ObGD rule at the papers' constants, updating after each step of one environment. Two arms: no recurrence, and V4's RTU branch on both networks. The control is `rtuaudit_A_off`, not rerun.

**This cap allows only an early-curve read.** Reach in 15 minutes is unmeasured either way. Section 6 estimates 1.5-3.1M steps for S0 and 1.1-2.4M for S1. The review infers about 4.8M and 3.0M from graph replay on an idle box with no real env. Neither reaches 8M by these figures, and the control at 3M is 5758 of its final 8923, so no 8M verdict is possible from these arms.

Evidence labels: [code], [run] (hyperparameters or scalars from a run), [snapshot] (arithmetic on saved control tensors; no forward pass), [paper], [derived], [inferred], [estimate], [review] (from the review's run, not re-run here), [synthetic] (the review's numbers at initialization on fake inputs: scale and like-for-like ratio only).

`V4` = `cleanrl/ppo_continuous_action_sepclip_rtu_rtrl_v4.py`. `HA` = `cleanrl/shared/host_actor.py`. `VN` = `cleanrl/shared/vector_norm.py`. `SD` = streaming-drl.

## 0. What the control actually is

The control is V4 with these flags, not V4's defaults (job 16003, `rtuaudit_A_off`) [code, run]:

`--history off --no-norm-adv --no-clip-vloss --clip-coef-upper 0.2 --num-steps 1024 --num-minibatches 1 --update-epochs 10 --learning-rate 0.0024`

- V4's defaults differ: `history=rtrl`, `norm_adv=True`, `clip_vloss=True`, `clip_coef_upper=0.28` (V4:93-99, 125).
- Despite the name, the control's ratio clip is symmetric at 0.2. It has no value clip and no advantage normalization.
- `rtuaudit_B_off`, named in the brief, is **not** this control. It has `num_minibatches=4`, so 40 Adam steps per rollout instead of 10. It is the control for regime B only.
- `rtu_rtrl_v1_true_control` and `rtuaudit_A_off` have the same settings and agree on last-20 (8923) and on all seven checkpoints read from 250k to 3.4M.
- `sepclip_microscopy_v12_adam_control` has the same settings but ended differently (last-20 8454, numerics, cause unidentified). It is used below only because it has saved snapshots.

## 1. Contract table

| Contract | SepClip value | Source | Stream arm |
|---|---|---|---|
| Observations | Full 17-d, no mask | V4:137 | Exact |
| Obs normalization | `VectorObsNorm`, one row per env, cumulative Welford, eps 1e-8, clip 10; final obs normalized before reset obs | V4:1318, 1372; VN:392, 460 | Same code and order. One row instead of 16 (D9), no warmup (D10) |
| Reward normalization | `VectorRewardNorm`, gamma .99, return keyed on `terminated` only, clip 10 | V4:1319, 1371; VN:509, 520 | Same code. One row (D9, D16) |
| Network | Separate actor and critic, `ResidualMLP`: `first`, unit `h`, `second(8h)`, unit `b`, unit `d = (h+b)/\|h+b\|`, `y = g * head(8d)`; width 64, gated width 43; no shared parameters | V4:448-470, 698-699; HA:144 | Exact |
| Activation | SiTU-GLU: `4 tanh(g/4) sigmoid(g) * 25 tanh(u/25)` | HA:121-125, 150-151 | Exact |
| Unit residuals, init | `init_situglu_branch`; head orthogonal; matrices then forced to unit L2: gate and up rows, down columns, head rows. This overwrites the head's 0.01 and 1.0 init scale. Learned `readout_gain` starts at 1 | HA:154-172; V4:459-460, 710-720, 1259 | Exact, bit-identical init (test 1). Retraction after every parameter update, as V4:1476 does after every optimizer step |
| Action distribution | Per-dimension Beta, `alpha, beta = 1 + softplus(y)`, sampled by the host `make_beta_sampler`, native clamp 1e-6, physical action in bounds without clipping | V4:42, 739, 742-744, 1298, 1308 | Exact; same sampler with `num_envs=1`, generator `default_rng(seed)` |
| Action bounds | `low + scale * native`, `log_action_scale` constant in log-prob | V4:692-697, 744 | Exact |
| Reward handling | gamma .99, no reward scaling beyond the normalizer | V4:85, 1371 | Exact |
| Termination | No bootstrap | V4:1423-1426 | Exact: `delta = r - V(x)` |
| Truncation | Bootstrap from normalized final obs; credit trace cut | V4:1372, 1379, 1423-1426; `cleanrl/shared/ppo_loop.py:63-75` via V4:1291 | Exact: `delta` uses `transition_obs`; `z` cleared after that update |
| Recurrent reset (RTU arm) | State and influence cleared when the env ended at t-1, truncation included | V4:244-247, 622-624 | Exact |
| Evaluation signal | Training-episode return under the stochastic policy | V4:1387-1389 | Exact |
| Device, precision | CUDA required; FP32; `matmul highest`, no TF32, deterministic | V4:1189-1190, 1225-1226 | Exact |
| Compile | `--compile --compile-mode reduce-overhead` | V4:115-117, 1283-1290 | Same flags, one captured step graph (section 4). Execution differs; arithmetic agrees to rounding (FP32 eager against captured logits differ by 6e-7 at step 1 and 5e-6 at step 1000 [review]) |
| Threads | `--env-threads 2`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` | V4:113; queue CPU contract | Same flags. Effective physics threads become 1 as a consequence of one env (D9), because V4:1216 takes `min(env_threads, num_envs)` |
| Env spin | Job 16003 ran with `CLEANRL_ENV_SPIN=5000` (`attempts/12779/command.json`), `maxParallelRuns` 6 | Job record | **Execution difference (D13):** no spin, per the queue's CPU contract. Timing only is an inference, not tested |
| Seed | 1 | V4:51, 1227-1229 | Exact |
| Credit horizon | GAE lambda .95 | V4:87 | **Changed, part of the rule:** trace lambda .8 (D7) |
| Entropy | `ent_coef=0.0`, no term in the update | V4:101, 787 | **Changed, part of the rule:** tau .01 (D8) |
| Advantage and value clip | None in the control | Section 0 | None, so neither is a difference |

## 2. The intended change: learning rule and temporal credit

### 2.1 Gradients on SepClip's network

Forward pass, with phi the SiTU-GLU product and no biases before the head:

```
s1 = D1 phi(G1 x, U1 x)        h = s1/|s1|
s2 = D2 phi(G2 8h, U2 8h)      b = s2/|s2|
m  = h + b                     d = m/|m|
y  = g * (H 8d + c)
```

Vector-Jacobian product for an output cotangent q (`*` is elementwise, `o` is outer product):

```
dg = q * (H 8d + c)     dc = q * g     dH = (q*g) o 8d
p_d  = 8 H^T (q*g)
p_m  = (I - d d^T) p_d / |m|
p_s2 = (I - b b^T) p_m / |s2|
dD2  = p_s2 o phi2                 r2 = D2^T p_s2
dG2  = (r2 * phi_g2) o 8h          dU2 = (r2 * phi_u2) o 8h
p_h  = p_m + 8 (G2^T (r2*phi_g2) + U2^T (r2*phi_u2))
p_s1 = (I - h h^T) p_h / |s1|
dD1  = p_s1 o phi1                 r1 = D1^T p_s1
dG1  = (r1 * phi_g1) o x           dU1 = (r1 * phi_u1) o x
```

`phi_g` and `phi_u` are the partial derivatives of phi in its gate and up arguments, including the sech^2 terms of both caps.

**Critic.** Cotangent q = 1.

**Actor.** The log-density per dimension, with native sample u, is

`log p = (a-1) ln u + (b-1) ln(1-u) - ln B(a,b) - log_action_scale`

and `da/dy_a = sigmoid(y_a)`, so the cotangents are

```
q_a = sigmoid(y_a) * (ln u     - psi(a) + psi(a+b))
q_b = sigmoid(y_b) * (ln(1-u)  - psi(b) + psi(a+b))
```

The scale term has no gradient. `psi` is digamma. Actor and critic share no parameters, so the two VJPs are independent.

### 2.2 Update

With w critic and theta actor parameters, for one transition:

```
delta   = r + gamma (1-terminated) V(x_next_transition; w) - V(x; w)
z_w     = gamma lambda z_w     + grad_w V(x; w)
z_theta = gamma lambda z_theta + grad_theta log pi(u | x; theta)
M       = alpha kappa max(|delta|, 1) ||z||_1
step    = alpha / max(M, 1)                 per network
w      += step delta z_w,  theta += step delta z_theta
retract matrix blocks to unit L2 (the same rule as normalize_matrices)
if terminated or truncated: z = 0
```

If tau is nonzero, the actor's trace gains the paper's entropy term (Elsayed's stream AC algorithm, `tau sign(delta) H`), with delta from this same step:

```
z_theta = gamma lambda z_theta + grad_theta (log pi(u | x; theta) + tau sign(delta) H(x; theta))
dH/da   = -(a-1) psi1(a) + (a+b-2) psi1(a+b)      dH/db likewise
```

Both enter through the cotangents, multiplied by `sigmoid(y)`. `psi1` is trigamma. Constants are alpha = 1, gamma = .99, **lambda = .8, tau = .01, kappa_v = 2, kappa_pi = 3** (`SD origin/2024:stream_ac_continuous.py` l146-150 and Elsayed F.4). Farr's Table 4 keeps lambda and tau and uses kappa 1.5/1 on masked tasks. These arms are unmasked, and using 3/2 in both keeps S1 vs S0 from also being a kappa contrast.

**What the trace does and does not reproduce.** With constant step and frozen parameters, `sum_t delta_t z_theta,t = sum_t A_t(lambda) grad log pi_t`, with A_t the GAE at the same lambda and the same cuts at episode ends, and likewise for the critic (entropy aside) [derived; the review reproduced it to 1e-15]. This identity is for the constant-step rule only. The rule actually taken has `s_t = alpha / max(M_t, 1)`, so the coefficient of the gradient at k is

`sum_{t>=k} s_t (gamma lambda)^(t-k) delta_t`

which is a reweighted advantage, not A_k. Parameters also move at every step. At init on synthetic inputs the review found cosine 1.000 to the forward view, with `||z||_1` within about 7% of its median except at the episode start, where steps are up to 6x larger as the trace fills [synthetic]. Trained weights are unmeasured. So this design makes no claim that the arm follows any GAE gradient on the real path.

**Entropy on Beta.** `sign(delta)` matches `delta` only at the step it entered; the term then decays through the trace and meets later deltas of either sign. dH/da is -.012 at a = b = 20, -.077 at a = b = 2, and zero at a = b = 1, against cotangent rms about .24 [review, snapshot]. At high concentration tau .01 is therefore nearly inert. **It is kept for fidelity to the rule and is not entropy control.** Concentration is logged (section 2.5).

### 2.3 Does ObGD's bound carry? Not by construction

Elsayed's Eq. 3 bounds first-order effective step size by `|xi| <= alpha ||z||_1 E`, where `E = ||gamma grad v' - grad v||_inf`. It **assumes E <= 1** and motivates this by Lipschitz continuity and nearby states. The paper writes xi with the opposite sign because its Eq. 2 subtracts the update. With this document's `w += step delta z`, `xi = (delta - delta+)/delta = step z^T (grad v - gamma grad v')`. With ObGD's clipped step, `|xi| <= E / (kappa max(|delta|,1))`.

| Assumption | SepClip + Beta | Carries? |
|---|---|---|
| Hölder over any z | Holds for any trace, so lambda does not affect it | Yes |
| Same scalar delta on both sides | Unchanged for the critic | Yes |
| E <= 1 | No structural bound. Head entries are `8 g (gamma d'_j - d_j)` with g about .94 at 4M and 8M [snapshot]. First-stage entries scale with `x_j` (up to 6.7 in saved batches), with phi_g (carrying the 25-capped up term) and with `1/|s1|`, which has no floor beyond 1e-12 | **Does not hold, here or on paper-like stacks.** The proxy on the v1 paper-like stack has median .61-.69, p90 1.12-1.58, max 2.85-5.61 over runs that learned at fixed kappa [review, run]. Like-for-like critic E p99 at init: Elsayed-shaped 3.73, Farr-shaped 3.17, SepClip 5.20 [synthetic]. So kappa is empirical on every stack, and SepClip's numbers on trained weights are unmeasured |
| Local linearity | SiTU and unit normalization are curved. Median \|delta\| is .014-.015 in control batches, so the L1 budget per step is small. Spikes are not: p99.9 is .26-.32 and max .75-.95 [snapshot] | Likely in the common case, untested in the tail. Measured by delta+ sign flips |
| Unconstrained parameters | Retraction changes first order to `xi = step z^T P (grad v - gamma grad v')` with P the row or column tangent projector. Logged E uses `P(...)`, since Hölder applies there. Retraction's second-order error is about `\|u_row\|^2 / 2`, small at this budget | Yes, once E is defined this way |
| delta scale | No \|delta\| above 1 in either control batch, so `delta_bar = 1` there and L1 step = \|delta\|/kappa [snapshot, 4M and 8M only; earlier training unmeasured] | Same form |
| Bound applies to the actor | **It does not, in either paper.** delta does not depend on theta, so there is no overshoot quantity. kappa_pi is an empirical budget | Never did |

What the actor's budget means here: per-sample `|d log pi| <= E_pi |delta| / kappa_pi` to first order, with `E_pi = ||P grad log pi||_inf`. This differs from Gaussian in two ways [derived; numbers snapshot]:

- **Score scale.** The Gaussian score is noise/std and grows as std falls. Beta cotangents here are small and bounded in practice: median .064-.075, rms about .24, max 2.75-3.69. The hard limit is `|ln u| <= 13.8` from the clamp. So `||z_theta||` carries less magnitude, but on the clipped branch only its direction survives.
- **Stiffening.** The Fisher diagonal in alpha is `psi1(a) - psi1(a+b)`, about .026 at a = b = 20 (control alpha p90 is 16-21). The magnitude depends on direction: at a = b = 20, about .0013 along equal change in a and b, and about .10 along opposite change. In all these directions Fisher falls as concentration rises, so a fixed L1 step moves KL less, the opposite of a Gaussian's score growth. Whether this restrains or stalls a learner with no ratio clip is open.

Two further facts about the rule:

- **Radial charge.** Raw gradients have components that retraction removes, and `||z||_1` still charges for them. This matches the control's raw-gradient-then-retract order, so it is preserved, and the block share is logged. It makes steps smaller, never larger.
- **alpha is inert for the critic, under a condition.** Trace cancellation can shrink `||z_H||_1`, but the bias entry cannot cancel while the gain keeps its sign: `|z_c| >= |g|`. So `M > 1` whenever `|g| > 1/kappa_v` [derived]; g is about .94 at 4M and 8M [snapshot], and the paper stack was clipped at every logged point. Then **kappa is the effective step size** and alpha = 1 cancels. The actor may occasionally be unclipped when its cotangents are small; this is logged.

### 2.4 Optimizer choice: Elsayed v2 ObGD (stated choice)

- ObGD is what Farr states for the RTU rule, so both arms use one optimizer under both papers. Nothing shows Farr used `StreamingOptimizer`.
- v3's `lr` of 1e-4 / 2e-4 per element was calibrated on another stack, and v3 is a later rule than either paper's RTU evidence.
- Against this choice: v3's per-element leaky max needs no E assumption and is closer in spirit to Adam's per-coordinate step. If ObGD's single L1 budget turns out to be the limit, v3 is the natural next version. That would be a new version, not a sweep.

### 2.5 kappa and diagnostics

kappa 3/2 was picked on LayerNorm, sparse-init, Gaussian stacks, and since kappa is the effective step size, it transplants a step size. It is used anyway, because it is the rule under test and no stack that runs ObGD anchors a correction: E exceeds 1 on paper-like stacks too. **No E-based correction is applied, and kappa does not change after seeing returns.** A poor result leaves kappa's transplant as a live explanation.

Logged, none feeding back into the update:

| Log | Purpose |
|---|---|
| Signed `xi = step z^T P(grad v - gamma grad v')`, measured `(delta - delta+)/delta`, E_v, E_pi (p50, p99, max per sampled window) | xi above 1 is overshoot, below 0 means the update raised the TD error. Sustained xi above 1 would be evidence for a later version |
| \|delta\| quantiles, reward std | On the clipped branch the L1 step is `|delta|/kappa`, so reward scale acts as step size (D16) |
| Critic and actor `readout_gain` and head bias; alpha, beta quantiles; entropy | Collapse and starvation, below |
| L1 share by block, unclipped fraction per network | Budget use, including radial charge |
| S1: `gate`, `branch_share` | Whether RTU engaged at all |
| V level (mean, min, max of `V(x_t)`), signed delta (mean, std) | Separates a converged critic from a flat one: small \|delta\| alone can be either |
| Per-update policy change in diagnostic windows: `\|d log pi(u\|x_t)\|`, the same signed by delta, and `KL(old \|\| new)` at x_t, summed over action dims | The only KL evidence for D1. The update is the step's own, applied to the actor and undone. It is exact on S0 (test) and uses S1's linearization (below) |
| `timing/compile_s` | Normalizer compile plus graph build and capture |

Diagnostic windows are 256 steps every 131072. `xi` and policy change run outside the graph, cost about 5-9 ms per measured step [review], and so take about 6% of wall time [derived from the review's 11-12% at 65536]. `final_state.pt` in the run directory holds final actor and critic weights and normalizer state, on the wall-limit exit too, so analysis of trained weights needs no re-run. It does not hold traces, recurrent state or sampler state, so a run cannot be resumed from it.

**S1's `xi` and policy change are linearized, and that is a limitation.** A streaming learner has no state history under moved weights, so S1's `xi_measured` and policy change evaluate z as `z_t + S_t dpsi` plus one-step encoder credit. This leaves out state curvature, and the next real step uses committed z anyway. So on S1 they measure the rule's first-order credit model under its retraction and network curvature, neither true overshoot nor the next real delta. S0's are exact.

**Concentration can fail two ways.** With no ratio clip and a nearly inert tau, it may collapse: the control's entropy falls from 3.40 at 32k to about -4.4 with its clip in place [run].

**Hypothesis, not measured:** it may instead be starved. The control's actor reaches gains of 1.9-2.6 (from 1) and biases of .2-.6 by 4M [snapshot], and concentrations near 20 need y near 20, which unit head rows reach only through gain growth. Adam gives these scalars per-coordinate steps. Under one L1 budget they are a few entries among about 13k; the review puts the critic's bias entry near 2e-4 of `||z||_1` at lambda .95 at init [synthetic]. If so, the actor could not grow concentration on this budget.

### 2.6 RTU credit (RTU arm only)

Same placement and form as V4's residual arms, per step rather than scanned:

- `d = unit(h + b + gate * read(z))`, gate initialized to 0 (V4:298, 469).
- `x_r = sqrt(16) unit(project(h))`, then `z_t = lambda_c live z_{t-1} + gamma_c W x_r` with `gamma_c = sqrt(1-r^2)` (V4:332, 341-347). 32 complex units, input 16.
- Influence recursions as V4:376-395 at T = 1, carried across steps: Q, nu and omega with `d_gamma` (V4:379). `project` gets one-step credit (V4:413). `read` and gate get direct gradients. Reset on end (V4:244-247).
- Retraction includes readout, `project` and complex `inject` rows (V4:721-733).
- Truncation bootstrap advances one step from committed z (V4:1417-1420).
- `first` feeds the branch through `h`; credit into `first` via z is one-step, as V4's phantom does.

The single L1 budget here against V4's per-group clip is difference D12 in section 3.

## 3. Differences

### A. Unavoidable given the rule

| # | Difference | Why unavoidable | What it confounds |
|---|---|---|---|
| D1 | No ratio clip, no old policy | Streaming keeps no old policy | Per-sample policy-change limit. No KL control except kappa_pi |
| D2 | One use per sample vs 10 epochs | Defining property of no-replay learning | Sample reuse. At matched steps this alone can favour the control |
| D3 | Adam, its moments, per-coordinate scale and lr .0024 vs one L1-normalized step | The rule under test | Inseparable from D1, D2 and D4 in these arms |
| D4 | 16384 updates per 16384 samples vs 10 | Rule under test | Update count, policy freshness. Value targets are online semi-gradient, not 10-epoch regression to fixed returns |
| D5 | Traces hold gradients from older parameters, and z is not transported across retraction | Backward view under moving weights | Departure from the constant-step identity in 2.2 |
| D6 | No gradient-norm clip | No analogue; ObGD takes the role | Probably little. Control's mean pre-clip norms: critic .44 at 32k and .24 at 500k, actor .11 and .07, none above the .5 limit through 3M [review, run], and .005-.06 at 1M, 4M and 7.9M [run]. These are means over updates; per-update maxima were not logged, so early clipping is not excluded |

### B. Rule constants that differ from the control

These are in the intended change, not preserved, and they widen what S0 vs control packages.

| # | Control | Stream | What it confounds |
|---|---|---|---|
| D7 | GAE lambda .95, gamma lambda .94, about 17 steps | Trace lambda .8, gamma lambda .79, about 5 steps | Credit horizon and its bias and variance, in both actor and critic. A gap cannot be split between this and the update form, and the shorter horizon also leans more on a critic learning online |
| D8 | `ent_coef` 0 | tau .01, nearly inert at high concentration (2.2). .01 was picked on Gaussian, where `dH/dlog_std` is constant | Small early effect possible where a, b are low. Not an explanation for concentration either way unless logs show low a, b |

### C. Removable, kept by decision

| # | Decision | Reason | Consequence and what it confounds |
|---|---|---|---|
| D9 | **One env**, not 16 | The paper's choice: Elsayed runs one env, and streaming's defining claim is no batch. A 16-env stepwise arm could remove this, and is held below | Data correlation: one trajectory vs 16 staggered phases. Normalizer: one row with S samples vs 16 rows with S/16, both cumulative, and no spread of 16 normalizations of one state [derived; effect unmeasured]. Effective physics threads 1. Not separable from D1-D4 |
| D10 | **No warmup** | The paper learns from step 1. A 16000-step normalizer warmup with stochastic actions and no updates is possible and would match the control's learning start; V4:1231 gates staggering, not warmup in principle | Stream learns from step 1 on volatile statistics. Its step 16000 has 16000 updates; the control's has none (V4:1342) |
| D11 | **No lr anneal**; control's lr at S is `.0024 (1 - S/8M)` | ObGD has no lr to anneal, and the 8M horizon is out of reach. Trajectories then do not depend on `total_timesteps`, so a capped run is the same trajectory | Control's factor is .75 at 2M, so small and growing with S |
| D12 | **One L1 budget per network** (Farr's rule) vs V4's separate clip budget per recurrent group (V4:1264-1268). S1 only | A per-group ObGD budget is not the paper's rule, and V4's group clips are limits, not step sizes | Long-trace RTU credit can take L1 share from the trunk, carried in any S1 vs S0 gap. S1 has 46536 parameters in total against S0's 25798 [review], so about 1.8x as many entries share each L1 budget. Block shares are logged |
| D13 | **No env spin**, vs 5000 in job 16003 | Queue CPU contract | Timing, so the 330 us env figure below is a spin-on number. Effect on returns is inferred none, not tested |

**16-env stepwise arm, weighed.** One update per vector step, per-env traces, and per-env ObGD steps averaged: `mean_i(s_i delta_i z_i)`, the form in `memorax/stream_ac.py` l196-215.

- *Cost.* From control timing, env about 330 us per vector step, spin on [run]. Estimate 800-1550 us per vector step including a batched graph, so 10-20k SPS and 8M inside the cap, possibly marginal under load and no spin [estimate].
- *What it would give.* It removes D9 and D10's mismatch and allows the full 8M match. It separates "one correlated stream" from "the update rule".
- *What it wouldn't.* It is not the paper's rule. Elsayed is one env; Memorax's mean exists but is not shown to be what Farr ran. It reintroduces spatial gradient averaging, the thing streaming removes. Eq. 3 covers each env's own term, not the effect of other envs' steps on it. It would not remove D1-D8.
- *Decision.* Held, because the request is for the paper's rule. It is the single named discriminator if S0 trails the control.

### D. Paper stack departures, made to preserve SepClip

These are not differences from the control, and they limit what the arms say about the papers.

| # | Paper | Here | Consequence |
|---|---|---|---|
| D14 | LayerNorm, sparse init, tanh or LeakyReLU | SepClip network | Elsayed's Fig. 7 ablation finds removing LayerNorm hurts and sparse init slows learning. **A poor result may be specific to unit-residual SiTU-GLU under single-sample updates.** It cannot be read as Stream AC failing on its own stack |
| D15 | Gaussian, state-independent in Farr | Beta | Section 2.3 |
| D16 | Elsayed's sample-stats normalizers, reward trace reset at truncation (SD v2 `normalization_wrappers.py` l79-80), time feature | Project normalizers, whose reward trace never resets on HalfCheetah; no time feature | **Also, a departure from the paper rule:** Elsayed v2 treats truncation as done, with no bootstrap (SD `origin/2024:stream_ac_continuous.py` l78, l84, l124), and its time feature is what makes that workable. These arms bootstrap from the final observation, as SepClip does; v3 also bootstraps. **Effect not established.** On the clipped branch `\|\|z\|\|_1` cancels and \|delta\| does not, so reward scale is step size here, unlike under Adam. Cumulative variance also depends on the learner's own return history, so a slower learner may see larger normalized rewards [inferred]. Normalizer stays preserved; \|delta\| and reward std are logged and S0 is read with them |
| D17 | Farr: RTU **inserted** between input and output blocks, 192 hidden, tanh form per Memorax candidate; Taylor correction in some of its results | V4's zero-gated **residual branch**, 32 complex, linear with gamma scale, no Taylor correction (also absent from the Memorax candidate). V4 has `--topology insert`, not used, since residual preserves SepClip and matches `rtuaudit_A_rtu` | **S1 is "RTU branch on SepClip", not Farr's RTU.** Fewer slow units. Farr attributes higher sensitivity staleness to ObGD's large steps (`paper.md` l428-436), which applies to this rule with no correction here. S1 starts identical to S0 apart from L1 dilution, so a gate that barely opens means RTU was not engaged, not that RTU adds nothing |

## 4. Arms

Control, not rerun: **`rtuaudit_A_off`** (job 16003, `runs/HalfCheetah-v4__rtuaudit_A_off__1__1793559535`).

- Matched: V4 network, Beta, normalizers, flags in section 0, seed 1, FP32, compile flags.
- Not matched: D1-D13 by design. Its load and timing are incomparable, so it is used for returns only.

RTU batched counterpart, not rerun: `rtuaudit_A_rtu` (job 16004).

| Arm | `--exp-name` | Flags | Question |
|---|---|---|---|
| S0 | `sepclip_stream_ac_v1_off` | `--history off` | What the papers' streaming rule does on SepClip's contract |
| S1 | `sepclip_stream_ac_v1_rtrl` | `--history rtrl --recurrent-heads both` | What V4's RTU branch and credit do under this rule |

Two arms is the smallest set: S0 is the paper rule on the control's contract, and S1 adds the RTU branch with S0 as its within-rule control. No matched-constant arm (lambda .95, tau 0) is added, as that would become a sweep. A critic-only arm is held (section 8).

**Files.**

- Trainer: `cleanrl/ppo_continuous_action_sepclip_stream_ac_v1.py`. New and single-file; network and RTU are copied from V4, not imported, with parity tests against V4. Not based on `rtu_stream_ac_v1`.
- Tests: `tests/test_sepclip_stream_ac_v1.py`.
- `Args` with `tyro.cli`, default `env_id` HalfCheetah-v4, header comment per CLAUDE.md. Defaults hold lambda .8, tau .01, kappa 3/2.
- `num_envs` is fixed at 1 and validated, so the file cannot silently become the 16-env arm.

**Step structure.** One compiled graph, one launch and one read per env step:

1. Host reads logits and samples u with `make_beta_sampler`.
2. Env step, normalize, stage (x', x_transition, u, r, terminated, done) to pinned memory.
3. Graph: delta; VJP for the staged tape and u; traces; ObGD; retraction; clear on done; forward at x' for both networks, storing tapes and logits.

Gradients are hand-derived, as eager autograd per step is too costly and the graph-based design beat its 1.05-1.83 ms estimate in v1. Hand VJPs are pinned to autograd by test 3. The Triton codegen has no digamma entry (grep), so the graph uses shift-then-asymptotic digamma and trigamma, valid since a, b >= 1, pinned to `torch.digamma` and `torch.polygamma`. Sampled diagnostics take extra forwards and a VJP at x', outside the step graph, with no side effects (test 12).

**CLAUDE.md standards.**

| Standard | Status |
|---|---|
| `configure_runtime`, `make_mujoco_vector_env`, `VectorObsNorm`, `VectorRewardNorm`, `make_beta_sampler`, `PhaseTimer`, no `.item()` in the hot path | Apply |
| `num_threads=2` | Flag kept; 1 is effective at one env |
| `staggered_envs` | No: phases need more than one env. V4:1231 gates it off the same way |
| `make_host_mirror` | No: the actor changes every step, so a mirror would need a full parameter read per step. The graph's forward replaces it; logits are the one read |
| `RolloutTransfer`, `ppo_loop` GAE, minibatches, batched old log-probs | No: no rollout. Pinned one-step staging instead |
| Autocull `--enforce all --yes` | Departure, see section 8 |

**Submission,** S0 and S1 concurrently at `--max-parallel-runs 2`, so that their box load matches, after tests. No chaining. S1 is the same command with `--name` and `--exp-name` `sepclip_stream_ac_v1_rtrl` and `--history rtrl --recurrent-heads both`:

```bash
mlq submit --name sepclip_stream_ac_v1_off --max-parallel-runs 2 --time-limit 15m --cwd "$PWD" \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- \
  .venv/bin/python -u cleanrl/ppo_continuous_action_sepclip_stream_ac_v1.py \
  --env-id HalfCheetah-v4 --exp-name sepclip_stream_ac_v1_off --total-timesteps 8000000 \
  --wall-limit-s 870 --seed 1 --env-threads 2 --compile --compile-mode reduce-overhead \
  --history off
```

`--wall-limit-s` saves final state, closes logs and exits 0, so the job does not end as failed the way 16198 and 16199 did. It counts compile. No `CLEANRL_ENV_SPIN`.

## 5. What each comparison can conclude (seed 1)

**This is an early-curve read.** Nothing here speaks to 8M, where the control does most of its remaining growth.

Readout: the last 20 `charts/episodic_return` episodes at step <= S, read for both runs through `scripts/_runs.py` (`load_run(run_dir).series("charts/episodic_return")`). Do not use `score_runs --at`: it is a centered window mean, not comparable with the numbers here. Read at 500k, 1M, 1.5M and each 500k up to the last step the compared arms share, plus the whole curve. Control trailing-20: 595, 2460, 3592, 4693 at 500k, 1M, 1.5M, 2M; 5758 at 3M. These are a comparison, not targets. Read gaps by persistence along the curve with the logs in 2.5. No thresholds and no noise floors: one pair sets no bound. As context only, the same-settings v12 run differs from A_off by +387, +491, +469, +155, +139 at those steps [review, run].

Trailing-20 covers 20k samples for both, but about 2-3 policy snapshots for the control and 20k for the stream.

| Comparison | Can say | Cannot say |
|---|---|---|
| S0 vs A_off | How the whole package D1-D13 changes return at matched steps on this seed, and whether the gap persists along the early curve | Which part caused it: no replay, no clip, ObGD, lambda, kappa's transplant, one env or normalizer scale. That streaming is better or worse in general. Anything at 8M. Anything about Stream AC on its own stack (D14) |
| S1 vs S0 | Whether V4's RTU branch and credit under this rule change return at matched steps on this seed, read with gate, `branch_share` and block shares. A barely open gate is reported as "not engaged" | Value of memory alone (state and credit change together, on a nearly Markov task). RTU's general worth. Separation from L1 sharing (D12). Anything about Farr's RTU (D17) |
| S1 vs A_off | The same package read as S0 vs A_off, with the RTU branch added | Anything S0 vs A_off cannot, plus S1 vs S0's limits. It adds no information about RTU beyond S1 vs S0 |
| S1 vs `rtuaudit_A_rtu` | Shown side by side as curves at matched steps. How both rules look with the same RTU branch and residual placement | Anything causal. No difference-in-differences: the batched RTU gap flips sign inside the reachable window (+593 at 1M, -461 at 3M), and through 1.5M is comparable to same-settings variation [review, run]. No link to the 8M deficit |
| Any arm vs `rtu_stream_ac_v1` S1-S3 | Nothing | Not scored against it |
| Any arm vs Elsayed or Farr returns | Nothing beyond context | Different network, policy, task details |
| Wall time | Stream cost on this box, as a cost figure. S0 and S1 share a load by running concurrently; the control does not | A learning-per-second claim against the control, from different loads |

No claim about Hopper or Walker2d. Promotion is not considered until S0 and S1 are read.

## 6. Cost

Requirement for 8M in 870 s: 9200 SPS, or 109 us per step. **One env will not reach it.** The paper stack, with a smaller graph, measured about 200 us per step (4600-5400 SPS, 16196, 100k steps) and about 261 us over full runs with two jobs running (about 3830 SPS: 3.45M steps at the 900 s limit, 16198, 16199). CPU would not reach it either (130 us at 7500-7700 SPS), and CPU is excluded.

Estimate, not a measurement. **Real reach is unmeasured either way.** The review infers about 4.8M steps for S0 and about 3.0M for S1 in 870 s, above the table below, from 107 and 202 us graph replays, 10 us host and about 12% diagnostics on an idle box with synthetic data and no real env, using the design's 37 us env figure. That was before the diagnostic interval doubled and before S0 and S1 were set to share the box. Update these numbers after the runs.

- v1 GPU share: about 150-212 us (200-261 total minus 37 env, minus 12 host). The planned one-job load may sit at the fast end.
- SepClip adds the two SiTU stages' elementwise derivatives, three unit-normalization VJPs, 7 matrices per network against about 6, a retraction per step (7 matrix normalizes per network), a critic peek through 7 matmuls, and digamma plus trigamma on 12 outputs. Also 12.5-13.3k parameters vs 7.8k.
- From these, a graph multiplier of 1.5-2.5 for S0, and 2-3.5 for S1. **The multiplier is judgment, not a measured ratio.** It is applied to a share that includes fixed launch and read latency, which likely biases it pessimistic, and v1's S3 ended at 6488 SPS. Nothing is decided by it.

| Arm | us per step (estimate) | SPS (estimate) | Steps by 870 s, before compile time |
|---|---|---|---|
| S0 | 280-578 | 1730-3570 | 1.5-3.1M |
| S1 | 355-791 | 1260-2800 | 1.1-2.4M |

**No separate timing job.** The runs are their own bounded measurement: their first logged intervals give the real rate, and with no anneal, stopping early does not alter the trajectory. S0's reached step plus S1's defines the matched comparison, which is at most that common step. Load will move these. Compile start-up is unmeasured for this graph.

Under the CPU contract: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, no `CLEANRL_ENV_SPIN`, `--env-threads 2`, `--time-limit 15m`, S0 and S1 concurrent at `--max-parallel-runs 2`. Total: one test job and about 15 minutes for the pair.

## 7. Contract tests before any submission

All run through `mlq` with the CPU contract. **All must pass before any arm.**

1. Init: after `normalize_matrices`, actor and critic parameters are bit-identical to V4 `Agent` at seed 1, for both `history off` and RTU (V4 builds RTU after trunks).
2. Forward: outputs match V4 `ResidualMLP` and `forward_step` on random x, FP32 tolerance, and across a recurrent sequence.
3. VJP: hand gradients match autograd per block, actor and critic, at varied x including tiny `|s1|` and saturated caps.
4. Score: `q_a`, `q_b` match autograd through V4's `action_logprob`, including clamped u. Graph digamma matches `torch.digamma` over a, a+b from 1 to 1e4.
5. Sampler: same stream gives bit-identical native and physical actions as `make_beta_sampler`; physical actions always in bounds.
6. Retraction: bit-identical to V4's `normalize_matrices`, including RTU blocks and complex rows, after every update.
7. ObGD: both branches, L1 not L2, `||raw step||_1 <= |delta| / (kappa delta_bar)` before retraction; z holds unprojected gradients.
8. Temporal credit, two separate assertions, on a recorded sequence with a truncation and a termination, at frozen parameters and tau 0. (a) Constant step, on a dedicated path: accumulated updates equal `sum A_t grad log pi_t` and `sum A_t grad V_t`, with A_t from V4's `gae_fn` at lambda .8. (b) The trainer's real ObGD step, with its parameter updates recorded and not applied: the coefficient of each gradient equals `sum_{t>=k} s_t (gamma lambda)^(t-k) delta_t`, with `s_t` from that step's M.
9. Boundaries: termination does not bootstrap; truncation uses normalized final obs, not autoreset obs; z, state and S clear after that step's update, not before; reward norm is keyed on `terminated` only.
10. Normalizers: on a recorded trace, one-row outputs equal `VectorObsNorm` and `VectorRewardNorm` called in V4's order.
11. Bound diagnostics: signed first-order xi, with P included, matches actual `(delta - delta+)/delta` as step size shrinks. E logged matches direct computation.
12. No side effects: a run with diagnostics on and off is bitwise identical over a test window, same device, same mode.
13. Compile: compiled and eager agree in FP64. In FP32, divergence growth is expected (results.md), so assert only FP64.
14. RTU credit: per-step S matches finite differences through time for W, nu and omega across a reset, and matches V4's `track` traces at frozen parameters. `project` is one-step. With gate 0, the RTU arm's first output equals the off arm's.
15. Configuration: Args defaults pin lambda .8, tau .01, kappa_v 2, kappa_pi 3, alpha 1, gamma .99, plus activation and normalizer clips; `num_envs != 1` is rejected; `--wall-limit-s` exits 0 with logs flushed; nonfinite parameters raise.
16. Entropy: hand dH/da, dH/db and graph trigamma match autograd of `Beta.entropy`, through `sigmoid(y)`, and the trace term uses `sign(delta)` from the same step, computed before the trace update. Graph trigamma matches `torch.polygamma(1, .)` over the same range as test 4.
17. Trainer order: one integration test on recorded transitions asserts delta uses `V(x_t; w_t)` and `V(x_transition; w_t)`, the next tape is built under the updated weights, and the logits used for sampling come from the updated actor.

## 8. Open decisions

Each is decided, with a reason, and can be overturned. Anything that departs from SepClip is in section 3.

- **Autocull: dry-run, a stated departure from CLAUDE.md.** Run `scripts/autocull.py --ref rtuaudit_A_off --only sepclip_stream_ac_v1 --enforce all --watch 600 > benchmarks/sepclip_stream_ac_v1/autocull_dry_run.log 2>&1` **without `--yes`**, so verdicts on both arms are recorded in that file and nothing is cancelled (create the directory first). CLAUDE.md requires `--enforce all --yes`. Why not here:
  - With `--ref` on a finished control, neither arm is protected, so both get verdicts. A `--ref` on S0 would protect it and give it none (`scripts/autocull.py:865-867`, 1034-1035).
  - The default stall limit, 900 s (l1001), equals the job cap, so it cannot fire first in practice.
  - `plateau` is enforced in every mode (l704), and its .75 of reference progress is an arbitrary result threshold of the kind barred for this work. It could cut the curve the arm exists to produce. `dead` and `behind` under `--enforce all` have the same problem.
  - The 15-minute cap bounds each run, and the trainer raises on nonfinite parameters.
- **Critic-only RTU arm: held.** The batched lead (`rtuaudit_B_critic`) is regime B, not this control, and adds a third 15-minute job before S1 has been read. Run only if S1 vs S0 and block shares make it informative.
- **16-env stepwise arm: held, not rejected.** It is one discriminator rather than an env-count sweep. Ask for it only if S0 trails persistently. Its multi-env ObGD form needs its own analysis first.
- **Paper-constant departures: none added.** A later arm at other lambda, tau or kappa would need sustained log evidence (for example xi above 1) and its own version.
- **Chaining jobs to reach 8M: rejected.** Checkpoint and resume across 15-minute jobs goes around the cap's purpose, and 3-4 consecutive GPU slots per arm is not a cheap read. Revisit only if the user wants 8M streaming numbers.
- **Control is not rerun.** A_off comes from V4 itself and reproduces v1's trajectory. A rerun would add a sample of numerics variation, not a better match.
- **No other tasks yet.** CLAUDE.md's default HalfCheetah applies.

## Not established

- E and xi on this network on its own trajectory. Only synthetic init values exist, from the review; nothing here uses them to set a constant.
- Stream trainer's actual step cost and reach on a real env. Section 6 is estimate, and so is the review's inference. Compile time is logged as `timing/compile_s` once the arms run.
- Whether Inductor can capture `torch.digamma`. The control's backward path includes it and ran [inferred, not inspected], and the design avoids it either way.
- Farr's exact code and config (per the reference audit, the commit is unknown).
- Paper-stack xi, so how much Hölder slack differs between stacks.
- Whether `delta_bar` stays 1 earlier than 4M. Saved batches are 4M and 8M from a learner in a different regime.
- Effect of normalizers, spin and one env on returns.
- Whether concentration collapses or is starved (2.5).
- The cause of the 469-point gap between same-settings control runs.
