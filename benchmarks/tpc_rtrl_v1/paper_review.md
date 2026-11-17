# Independent review: tPC-RTRL (Potter and Rhodes, arXiv 2602.18131v2) applied to Beta PPO

Verdict: "comparable learning" is a reasonable prediction relative to BP-RTRL if inference is configured to reproduce BP. "Much faster" has no support in the paper and is arithmetically unlikely on this GPU. Evidence labels: PAPER = stated or shown there. DERIVED = my algebra, checked on a toy where noted. REPO = measured here. MEMORY = recalled from papers I did not open (Qi 2025 and Song 2024 are not in the reading list). No training was run. The paper states no code link, so implementation details below are limited to its text.

## 1. The algorithm

**Free energy (Eq 25, PAPER).** F_t = (1/2H)||x - mu_x||^2 + (1/2R)||o - relu(W_r x + b_r)||^2 + (1/C) CE(W_l o + b_l, y). Eq 47 replaces the output term with (1/2C)||W_l o + b_l - y||^2 on the nanodrone. Yet G.5 says the terms there are "weighted equally". That is ambiguous and I cannot resolve it.

**Inference (Eqs 48-53).** Initialise at feedforward values: x = mu_x, o = relu(W_r mu_x + b_r). All errors therefore start at zero except the output. Heavy-ball descent: v = beta v + dF/dlatent, latent = latent - alpha v. "Jointly" implies simultaneous updates. I assume this; sequential updates would change the K counts below.

| Task | Readout | K | alpha | beta | Optimiser, seeds |
|---|---|---|---|---|---|
| Copy (tanh RNN, H=128) | linear | 1 | 1.0 | not stated | Adam 1e-3; 5 seeds |
| WikiText-103 (H=512, R=1024, C=256) | ReLU + linear | 2 | 1.0 | 0.9 | Adam 1e-3, clip 1.0; 5 seeds |
| Translation (H=1024, R=1024, C=10000) | ReLU + linear | 2 | 1.0 | 0.9 | AdamW 1e-3, clip 2.0; 1 run |
| Nanodrone (H=128, R=128, C=9) | ReLU + linear | 3 | 1.0 | 0.9 | Adam 1e-3; 5 seeds |
| Test-time filtering (G.6) | same | 100 | 1.0 | not stated | no training |
| Inferred propagation (Fig 10) | same | 10 | 1.0 | 0.9 | Fig 9 sweeps K in {1,3,10,20,50} |

**Forward update (App B).** Inference is unchanged. M-step errors and derivatives are evaluated at feedforward values, not inferred inputs: eps_y = y - g(x^(t,0)) (Eq 43). Only this output example is written. My reading for an intermediate layer is target = inferred latent, prediction and Jacobian = g at the feedforward input. Qi et al's procedure may differ, so check it before claiming fidelity. For the recurrent layer eps = x_hat - mu is already anchored.

**Recurrent update (Eqs 28, 56).** theta += eta (1/H) sum_t eps_x^(t) dot M^(t), with eps_x = x_hat - mu. In loss form that is descent on -(1/H) eps.detach() dot phantom_z. M^(t) already contains the immediate term. Eq 15 is the same quantity: -(1/H) eps^(t) [immediate + J M^(t-1)] = -(1/H) eps^(t) M^(t). The rule accumulates over the sequence and applies once. Non-recurrent parameters use plain local gradients (Eq 18).

**Predictive rollout (Eq 13).** Inference never touches the propagated state, so M is exact RTRL on the feedforward trajectory. Inferred propagation made training MSE about 0.04 but open-loop validation about 1.0, against 0.10 and 0.135 for predictive rollout (Fig 10, read from the plot).

**Selection (Sec 5.3, App E).** K and beta were hand-tuned to maximise cosine to BPTT on one batch of untrained data. Fig 8 (WikiText) dips to about 0.96 very early, peaks near 0.997, then decays to about 0.987 at 400k steps. It is flattened over all parameters per App E, whereas Sec 5.3 attributes it to recurrent parameters. These conflict, and a global cosine can be dominated by the head. Treat recurrent alignment as weakly evidenced.

**Proved vs measured.** Proposition 1 proves equality with BPTT under converged inference, the fixed-prediction assumption (FPA), and predictive rollout, for squared error with unit-weight energies (Eqs 59-60). It does not cover CE, the 1/H, 1/R, 1/C weights, or a trainable encoder before the recurrence. The authors say experiments deliberately do not enforce these conditions. Everything else is measured: BPC 1.865 vs 1.864, BLEU 20.23 vs 20.29, position error 0.506 vs 0.505 m. One-step tPC tracks spatial BP.

**What the operating point really is (DERIVED).** The experiments are not near equilibrium: with alpha=1 and weight 1/H, eps_x relaxes at about 1/H per step, so K=2 is far from convergence. K equals the hop count from output to x:
- Copy: x_hat - mu = -alpha dl/dx exactly, after one step. Table 1's match is close to an identity, not evidence about PC.
- WikiText: o moves on step 1 and x on step 2, using Jacobians at values not yet moved. So eps_x = -(alpha^2/(R C)) W_r^T (mask * W_l^T (yhat - y)): exactly BP up to a constant. Beta cannot affect x yet.

So the paper's results run a single message pass, similar to Z-IL in Song 2020 (MEMORY). Selecting by cosine to BPTT then finding a match with BPTT is largely by construction. This is my main disagreement with reading the results as evidence for PC dynamics. It also implies recurrent magnitude about 1/(H R C) at the output, roughly 7.5e-9 on WikiText. PAPER notes layer magnitudes fall toward the input and relies on Adam to absorb them.

## 2. Speed, sample efficiency, memory

**The paper claims no speed result.** Sec 5.2: the memory comparison "does not include compute time, inference iterations". Sec 5.4: no energy, FLOP or deployment measurements. Sec 5.3: "Our results do not make any claim" beyond equivalence. Fig 4 shows tPC-RTRL overlaying BPTT, not beating it, so sample efficiency is equal, on supervised data. The motivation is locality for neuromorphic hardware. BP-RTRL is not an arm in the paper, though it is gradient-equal to BPTT for a single element-wise layer.

**Memory is analytic only.** 180,000 stored values (703 KB) vs 3,456 (13.5 KB), 52x at T=200, recurrent credit only. It excludes the readout, inference latents and optimiser. The benefit needs online use with only the latest M. PPO replays a rollout for 10 epochs, so this repo stores M per transition: q alone is 2 x 16384 x 32 x 16 floats, about 67 MB per network. That is about 13x BPTT's z-plus-x storage for the same rollout. Here RTRL costs more memory than reverse-mode over a stored rollout. Those traces account for about 155 MB of the measured +540 MiB (DERIVED vs REPO); the remainder is unattributed. tPC replaces only dL/dz, so traces, scan time and VRAM all stay.

**Cost per optimiser update (DERIVED; B about 1-2 F is an assumption).** With autograd each iteration needs a forward and a vjp through the downstream stack.

| Method | F, B equivalents | Multiple of BP |
|---|---|---|
| BP-RTRL | F + B | 1 |
| tPC, frozen-Jacobian single sweep | F + B (messages) + B (local grads) | about 1.5-1.7 |
| tPC, K iterations re-evaluated, upper bound | (K+1)(F + B) | 4 at K=3, 6 at K=5 |

Hop counts: z needs K=3 in `residual` and K=2 in `insert`. Trunk layer h needs K=5 and K=4 when credit passes through z. The update also runs 10 times per rollout, and inference must rerun each epoch because ratios change.

**Wall-clock applied to REPO spans** (v1 `rtrl`: 0.242 s per rollout, of which update 0.015 s, traces 0.011 s; single-run medians):

| Scenario | Per rollout | Change |
|---|---|---|
| Update costing nothing, impossible bound | 0.227 s | -6% |
| Single sweep | about 0.25 s | about +4% |
| K=3 upper bound | about 0.287 s | +19% |
| K=5 upper bound | about 0.317 s | +31% |

GPU parallelism does not rescue this: per-layer work is already vectorised, and K serial iterations are still needed for depth. Faster wall-clock is ruled out except through fewer samples to a score, which the paper does not show. The largest cost reductions available are elsewhere: most of the 0.242 s is env and host stepping, and the traces could be replaced.

## 3. Faithful application to PPO

**Output energy (DERIVED).** Autograd of the batch-mean loss gives 1/B of each sample's force, which would make inference vanish. Use per-sample loss l_i, equal to B times that gradient, then average local parameter gradients over the batch.
- **Critic:** l_i = vf_coef * 0.5 (V_i - R_i)^2 with detached returns is genuine regression and needs no reinterpretation beyond the bootstrapped target.
- **Actor:** there is no target. l_i = max(-A r, -A clamp(r)) is a differentiable, bounded energy, in the spirit of Pinchetti 2022's non-Gaussian outputs, but outside Proposition 1. The proof extends if the output force is frozen: E_out = g.detach() dot o, g = dl_i/do at feedforward. That is my extension, not the paper's. Re-evaluating l_i during inference adds a non-smooth clip boundary. End-of-run clipfrac is about 0.001 (REPO, end only), so this may matter more early.
- **Regressing to a target Beta** would be a different algorithm (AWR-like), not PPO. Keep it separate.

**Force is noise-dominated (inference).** A * score is zero-mean per sample under the old policy; the signal appears only after averaging over 16384 samples. A per-sample "desired activity" is therefore mostly sampling noise. Harmless at first order; suspect for any benefit claimed from nonlinear inference.

**Scale.** Latents here are unit-norm, and the head has gain 8 x readout_gain. A unit-weight alpha=1 step likely moves d by more than its own norm unless |A| * ||score|| is small (unmeasured). The paper stays linear only through 1/C and 1/R. Options: freeze Jacobians, or nudge by small lambda and divide errors by lambda. Log ||x_hat - mu|| / ||mu|| per latent either way.

**Normalised energies are dangerous here (REPO + DERIVED).** Adam eps is 1e-5. End-of-run RTU preclip norms are 0.022 (actor) and 0.0033 (critic) over about 10.3k parameters, so per-parameter RMS is about 2e-4 and 3e-5. Paper-style 1/(C R H) = 1/(12 x 64 x 64), about 2e-5, puts these far below eps, so Adam cannot absorb the scale and recurrent learning freezes silently. Per-group clipping at 0.5 is also recalibrated. Use unit weights or rescale per group, and report it as a deviation.

**Structure.**
- **Actor and critic** are separate networks, so F decomposes and inference runs separately (alpha, K per head). Acting and GAE stay on the predictive path; the host mirror is unchanged. Filtering has no analogue without an observation target.
- **SiTU-GLU:** treat each block as one local function with one output latent and a block-internal vjp. Inner gate and up latents add hops and bilinear Jacobian drift, so test those only as a later arm.
- **F.normalize** is a prediction function; its Jacobian removes the radial component, as BP does. Inferred latents may leave the sphere.
- **Unit-L2 rows:** projection stays post-step, outside F. Compare gradients before projection.
- **Gate:** starts at 0, so the recurrent path receives zero credit at init in BP and PC alike (REPO test). The paper's untrained-batch selection is undefined here. Calibrate at a checkpoint with a non-zero gate, and re-measure during training.
- **Skip paths (DERIVED, toy).** The paper only runs chains; this net is a DAG. On a linear frozen-Jacobian toy with the residual topology and width 16:

| Config | z (single path) | h (multi-path) |
|---|---|---|
| unit, alpha 1, beta 0 | exact at K=3 | exact at K=5, scale 1 |
| unit, alpha 1, beta 0.9 | sign flips by K=8 | cosine 0.84 at K=3, -0.03 at K=8 |
| weights 1/64, alpha 1, beta 0.9 | cosine 1, scale 3.8e-6 at K=3 | cosine 0.73 through K=8, 1.0 only at K=200 |

Single-path layers keep direction trivially, which also flatters the paper's chain models. Trunk layers are the exposed ones. Stability with momentum depends on Jacobian norms, so these values are illustrative.

**Ablation arms.** All use `--learning-rate 0.0024 --no-norm-adv --no-clip-vloss --clip-coef-upper 0.2`; the script defaults differ. Expectations are my predictions, not results.

| Arm | Isolates | Existing score | Expectation |
|---|---|---|---|
| Control, no recurrence | reference | 8923 | |
| PC on control trunk, no recurrence | PC alone | none | about 8923 if exact sweep; cheapest test of the claim |
| BP with PC's layer scales | magnitude only | none | shows whether Adam absorbs scale |
| Spatial BP (`onestep`) | no history | 8086 (v1) | |
| tPC (PC + one-step) | PC vs spatial BP | none | about 8086 |
| BP-RTRL, both | exact history | 7052 (v1) | |
| tPC-RTRL, both | PC vs BP-RTRL | none | about 7052 |
| BP-RTRL critic / tPC-RTRL critic | regression case | 8635 / none | about 8635 |
| Insert-topology BP / tPC-RTRL | chain closest to paper | 7625 / none | about 7625 |

The fair comparator for the claim is BP-RTRL with identical topology and code path. Beating 8923 would be a new effect not predicted by the paper. BP-equivalence cannot recover the known deficit: `nomem` already loses 1389, and `onestep` outscored `rtrl`, so history credit has not paid here on this near-Markov task (one seed). The paper's main separation may simply be absent. Decide equivalence from gradient tests; seed=1 scores cannot resolve a few hundred points. Report score, samples to fixed returns, per-rollout spans, and VRAM.

## 4. Failure modes and tests

| Trap | Test that catches it |
|---|---|
| Equivalence broken generally | Double precision, FPA, frozen force, unit weights, alpha=1, beta=0, K=longest path: every parameter group matches autograd BP-RTRL to about 1e-8. Include residual and insert, actor and critic. |
| Convergence claim untrue for chosen settings | Same setup with alpha<1, large K: converges to the same result. Assert rate, not only endpoint. |
| Trace timing: eps^(t) with M^(t-1), or double-counted immediate term | Compare Eq 28 with stored index t against the explicit two-term Eq 15, against BPTT reference. Wrong index must fail on an injected off-by-one fixture. |
| Sign error | One small step lowers the true loss; flipped sign raises it. |
| Complex pairing of q_re, q_im, W | Build the update via autograd on the phantom; check against `unrolled` BPTT with arbitrary eps. |
| Forward-update bookkeeping | Each local energy's input and target detached: assert only that layer's parameters receive grad. Head gradient equals BP exactly. Mutant using inferred inputs must differ once nudges are large. |
| Gradient leaking through inference | x_hat has no grad history; gradient unchanged if inference is wrapped in no_grad. |
| Resets | Link cut at t: M^(t) has only the immediate term; matches reference with `live` zeros, including rollout boundaries. Reuse the existing test fixture. |
| Inference altering rollout | z, values, logprobs, GAE and host actions identical bitwise with PC on and off for the same parameters. |
| Batch-mean scaling | Rescaling B leaves eps unchanged. Sample permutation permutes eps and leaves gradients unchanged. |
| Epoch staleness | Forces recomputed each epoch; ratio is exactly 1 and force is -A score on epoch 1, different later. |
| Clip boundary | Samples beyond the clip have zero force and unchanged latents. Finite-difference check near the boundary with frozen force. |
| Gate-dead calibration | Cosine reported per group, at gate 0 and non-zero, at several checkpoints; undefined cosines must error or be excluded. |
| Adam eps, clip recalibration | Log per-group RMS / eps and preclip norms against BP on the same batch. Fail when recurrent ratio is under 10. |
| Compiled path | Unrolled inference under torch.compile, with buffers swapped between replays, matches eager, as in `test_compiled_replays_see_retracked_traces`. |
| Default-flag drift | `off` mode bitwise equals control under the control flags. |

## 5. Beyond BP-equivalence

**Paper evidence.** None for RL. Direct evidence is only: no measurable difference from BPTT, and test-time filtering using an observation target, halving final position error at k=10 and fading to marginal at k=100. Sec 5.3 explicitly does not claim benefits beyond equivalence and names this as future work.

**Other literature, as cited by the paper; not independently verified here.**
- Song 2024: improved sample efficiency and online-setting benefits from prospective configuration. MEMORY: it includes small RL tasks, with converged-style inference rather than one sweep.
- Mali 2024: higher-order optimisation aspects.
- Alonso 2024: optimiser and implicit-step effects (MEMORY).
- Pinchetti 2024, Qi 2025: performance sensitive to implementation, and depth-related trouble.
- Millidge 2024: Kalman-like tracking in the linear case.

**My inference.**
- Non-BP benefits cannot coexist with the BP-matching operating point; the same K and alpha cannot give both. Any benefit needs a separate near-converged arm, at high cost and with force scales unmeasured.
- Plausible help: critic regression under non-stationary targets, and an implicit-step-like damping of large-advantage samples at a high LR. Both are speculative.
- Plausible harm: actor force is score noise; re-evaluated clip boundaries; magnitude distortion across samples, which reweights the policy gradient; truncated inference skewing multi-path trunk credit; beta 0.9 instability at unit weights.
- The usual PC advantage regime (online, small batch) is not this one: full batch of 16384 with Adam.

**Uncertainties.** Simultaneous update order; intermediate-layer forward update; G.5 weighting; Fig 8's scope; Qi and Song content; B/F ratio; per-sample force magnitudes; end-of-run gradient values may not reflect early training; all REPO scores are one seed.
