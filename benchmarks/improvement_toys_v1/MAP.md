# Research map: the improvement objective

This is the working reference for the user and the lead. Update it whenever a result lands. Every thread must answer
"what does this tell us about W/L?" If it doesn't, it's drift.

## Goal (user)
We want a simple, elegant meta-objective for RL that is far from current ML and ideally astronomically sample efficient.
- **Setting:** one lifetime. Only the final policy's J(θ_N) matters, as for a child or a game player.
- **Behaviour that must EMERGE, not be built:**
  - beliefs are predicted, followed ambitiously, evaluated, reconsidered and regressed;
  - grounding reaches as far as possible without losing signal;
  - weights carry credit.
- **Central object:**
  - W(learner state) = E[J(θ_N) | state] = J + L, where L is the learning potential;
  - credit is ΔW = W(θ_{i+1}) − W(θ_i), a "one-step, emergently infinite horizon".
- **Eventual testbed:** streaming MuJoCo (HalfCheetah).

## Priors audit (2026-11-29; the user asked for a rethink)
1. **R is not an add-on.** W is over the actor AND critic weights. The critic is the learner's stored evidence (its
   optimizer state), and R = the critic's undelivered knowledge. V^π has R ≡ 0 by its target, not its form (result 1).
2. **Self-consistent W was tested (Toys 2, 7, 8), and the lessons are binding:**
   - Toy 2: W learned from IMAGINED lifetimes under the learner's own belief dynamics removes myopia and matches the best
     policy.
   - Toys 7–8: W learned in-lifetime from the single realized trajectory fails:
     - one future has no level variation, so R is anti-calibrated (corr −0.1 to −0.35);
     - before the first discovery there is nothing to forecast;
     - a self-predicted W off the commit path telescopes only critic drift.
   - Toy 1: an improvement objective on uncalibrated beliefs rewards self-deception (winner's curse).
   - Meaning: W needs MANY futures. One lifetime gives one, so they must come from the learner's own model of itself (Toy 2) or
     from pooling across states. This is the crux.
3. **The barrier traps are a suspect testbed.** Nothing escapes them, they may be parameterization artifacts, and P1 at
   its tuned lr is unstable.
4. **Escape is the wrong target.** The behaviours the user wants are about learning EFFICIENCY (faster improvement), not
   escaping traps.
5. **The martingale prior is too strong.** The envelope/martingale result holds for an exact posterior. A learned W has
   learnable drift.

### Derivation round 3 (independent theorist; codex pending)
- **A. Learning efficiency can't earn credit without a time preference.**
  - With no horizon, any learner that keeps exploring reaches J*, so W is flat and only permanent traps earn credit.
  - A constant hazard gives W = discounted cumulative commit-value, with λ ≈ 1/N, which is a forbidden horizon knob.
  - Within one network, "final" differs from cumulative only through the committed-vs-practice split (mean vs spread).
- **Reference gap:** Toy 2's gain over REINFORCE (0.220 → 0.097) is captured by Thompson (0.099), a CUMULATIVE learner. So
  it is evidence for calibrated beliefs, not for final-J credit.
- **B. Resampled own-data futures (bootstrap) carry no new information.** Only predictive draws from a calibrated epistemic
  belief give R information value. Deep-net beliefs have failed at this (Toys 9–10).
- **F1 (one-step imagined successors from the belief, bootstrapped R):** it reduces to actor-critic when the epistemic variance
  is 0. Promise: bandit low-moderate, HalfCheetah low. The bottleneck is the belief, not W.

- **Codex (independent) agrees.**
  - The W target must be the terminal policy's posterior expected return in futures simulated from a posterior over
    ENVIRONMENTS, never W's own forecast.
  - Hard limit: a stationary W of the weights can't be exact with a finite budget unless the state is sufficient. In the
    conjugate bandit, posterior precision encodes the evidence count; deep weights are not shown to be sufficient.
  - One lifetime can't tell apart futures that agree on all observed data, without coverage or a prior.
  - Binding failure: a critic that predicts familiar transitions well but misranks the futures in which the policy improves.
- **Synthesis:** the bottleneck is the critic's EPISTEMICS (a calibrated belief over unseen outcomes), not the form of W.
  R's real content is the belief's undelivered knowledge plus its uncertainty.

## The user's framework (canonical; build in THIS frame)
- One-step learner-time advantage W(θ_{i+1}) − W(θ_i), where W is over the policy AND critic weights.
- W approximates J(θ_N) − b at a fraction of the cost: "one-step, emergently infinite horizon".
- We want W's slope, ⟨∇W(θ_i), u_i⟩.
- W = J + R, where R is the expected improvement to go, a function of the learner state U (recent actions, weights,
  optimizer stats, TD error, learning rate, advantages).
- PG estimates ΔJ but has no R. We also need ΔL/R.
- Q/pathwise gradients are unlikely to be needed.
- "We basically want momentum", the way an optimizer's momentum escapes local minima:
  - velocity in POLICY space;
  - the Fisher metric as mass;
  - the natural gradient as force.

## Process (revised after Toys 13–14)
- Before building anything, check every candidate against results.md for prior tests. KG/VOI was nearly re-proposed.
- Derive on paper first and get a codex red-team. Only run an idea rated HIGH promise, with a stated effect-size prediction.
- Ideation runs as independent parallel rounds (codex plus a fresh agent), not lead-only.
- Prefer tests where some learner is known to beat PG, and score a candidate as the fraction of that gap it closes. Barrier
  traps that nothing escapes give 0 for everything and carry no information.

## Current design thread (user, 2026-11-29): the target is the return of the policy the learner ENDS UP with
- **User direction:** one lifetime is feasible; HalfCheetah is the testbed, since there is always more to gain; no cheap
  toy tests.
- **Estimand:** Q^{π_N}(s,a) = r + γ E V^{π_N}(s'). The actor ascends E_{a~π} Q^{π_N}. This is policy improvement toward
  one's FUTURE self.
- **Spectrum:** Q^π (PG/AC) → Q^{π_N} (calibrated ambition) → Q* (Q-learning/TD3, overestimates). Versions differ only in
  the predictor π̂_N.
- **Candidate predictors:**
  - (A) coasting on the optimizer's stored displacement: the momentum term, knob-free;
  - (B) the absorbed-critic-knowledge policy, with its horizon set by grounding;
  - (C) a self-predicted end policy learned by learner-time bootstrapping.
- **Red-team verdict:**
  - The fixed point is unchanged: π̂ = π gives Q^π, so only the transient changes.
  - Extrapolating π̂ climbs Q-hat, which is maximization bias.
  - Q^{π̂} needs an off-policy Q (GAE gives only Q^π). The V-coast variant is incoherent, just Nesterov on the critic.
  - (A) is about 9 steps, negligible (extragradient/OGDA). (C) is unidentifiable (π̂ = π is trivial), BMG-like.
  - (B) is MPO's E-step, the KL-soft backup, κ-PI or high actor UTD: KNOWN.
  - The repo bar is about 17–18k (TD7/SALE, mb_sale_beta 18.8k at 8M), not PPO.
- **Lead synthesis:** any π̂ computed from the CURRENT weights is some improvement operator on the current Q̂, a known family.
  The only non-redundant content of π_N is what FUTURE data will teach, i.e. E_belief[future greedy] ≥ greedy(E belief)
  (Jensen = value of learnable uncertainty). The two lines converge on epistemics.

## Candidate: R = evolvability (lead, 2026-11-29). RED-TEAMED: mostly known and degenerate
- **Known:** ∇J + ∇ρ = the one-step MAML/lookahead meta-gradient. ρ is McCandlish's noise-scale expansion. ρ over σ is
  progress-rate theory/CMA-ES. Ascending S is Evolvability-ES.
- **Degenerate:**
  - plug-in S pays the critic to be biased or noisy;
  - a self-measured H_eff = 1/(2ηκ) puts each mode's coefficient exactly at 0, so W is flat in the basin (envelope again);
    H_eff > 1 sandbags stiff modes;
  - it fights implicit gradient regularization.
- **What survives (+0–10% over PPO, below the bar):** σ progress-rate, and the critic as a score-weighted variance reducer.
- **Bottom line:** every LOCAL expansion of R is flat inside a basin, so all of W's credit is between basins, which only
  non-local knowledge (belief) can see.
- **Original statement:**
- HalfCheetah never converges, so R = Σ_future ρ(U_k), where ρ is the learner's own expected one-step improvement.
- For an NG/trust-region learner, ρ = η·S − (curvature-weighted noise).
  - S = ĝᵀF⁻¹ĝ is the selectable variation; in the tabular case it is Var_π(A), Fisher's fundamental theorem.
  - The noise comes from samples, critic error and entropy.
- Credit: ⟨∇W,u⟩ = ⟨∇J,u⟩ + H_eff⟨∇ρ,u⟩, where H_eff is the learner-time persistence of ρ (from signal, not N−t).
- The critic is credited for reducing the actor's future gradient noise; the policy for keeping selectable variation.
- Predicted to emerge with no added terms: entropy kept where advantages are selectable, plasticity, a decision-aware
  critic, and curvature-aware acceleration (the momentum term: d|g|²/dt = 2gᵀHθ̇).
- The costate view: ∇W is the Pontryagin costate, i.e. the momentum conjugate to θ, and ⟨∇W,u⟩ is the Hamiltonian.

## Ideation loop (2026-11-29), running until there is an elegant, very promising solution
- **Round 1:** four lenses (dual/attention, learner-time Bellman, human learning, markets). No mechanism above 4/10.
  The insights are in /tmp/wbrief/round1.md:
  - momentum = the conserved costate p = ∇W (a geodesic, a martingale over evidence);
  - credit within a basin = the Jensen gap ε(E‖p‖ − ‖Ep‖), which works as a filter;
  - per-state sub-learners converge (many futures);
  - deterministic acting in deterministic MuJoCo makes belief error identifiable (the toy negatives were confounded by
    noise);
  - the weights already hold a posterior;
  - R = PVGO.
- **Round 2:**
  - **End-self: KILLED.**
    - K1: deterministic acting at f(s) leaves ∇_aQ unidentified off the excited directions.
    - K2: the mean end-self is greedy-Q̂, and its excursion along ĝ has zero Jensen value.
    - The survivor is per-episode Thompson from a residual-calibrated GN posterior (known; refinement only).
    - It can't discover untouched basins: identical data give identical ν. Discovery needs state-coverage pressure or a
      prior. In a deterministic env, novelty = first-visit residual is a clean signal.
  - **Reach: no-go for traceless basins** (L1 support, L2 Q^π gait-blind, L3 unimodal GN posterior, L4 tail
    unlearnable).
    - The irreducible prior is κ (tail mass at the frontier).
    - **Revised for solver exploits:** these likely leave RECURRING precursors (v_x spikes). In a deterministic env the
      standardized δ/σ̂ right tail is pure belief error, so recurrence makes κ estimable.
    - The carrier is the end-self critic Q̃ = Q̂ + L, with L = learner-time TD on the realized ⟨∇_w Q̂, u_w⟩. It spreads value
      into valley states, so reach compounds over env time.
    - Testable precursor signature: a z-tail and L > 0 at spike states BEFORE J jumps. Rated 4/10.
  - **Synthesis:** the zero-noise evidence filter (found once, kept), rated 4/10.
- **Exploit research:** no documented 30–50k HalfCheetah result. Every reported exploit (flip/back-running) scores LOWER.
  30k+ would require ~30 m/s (simulator failure). Asked the user for a source.
- **Round 3:** the "evidence learner".
  - The builder collapsed it into ONE posterior over the critic weights. The end-action belief is N(ā+A⁻¹ĝ, A⁻¹Σ_gA⁻¹),
    the backup is Q̂max + G with G = ½tr(A⁻¹Σ_g) (the Jensen gap), and the mean part of L is 0 (a martingale). Rated 4/10.
  - The adversary rated it 3/10. Its best fix (per-episode draw + deterministic act) is RLSVI + KTD, rated 5/10.
- **Process diagnosis:** three rounds converged on Bayesian posterior sampling, probably because my briefs anchor agents
  (the wall, the dead list). **Round 4:** UNANCHORED briefs carrying only the user's priors (two fresh agents + codex).
  Filter the results afterwards.
- **User:** engine exploits give 30–50k+ on HalfCheetah, and a good algorithm should discover them from scratch. Judge
  candidates by discovery, not refinement.
- **Round 4 results (unanchored):**
  - Fresh-A: mostly reconstructs dead ideas (R = c⟨∇_aQ, Δa⟩, Nesterov lookahead, a κ-hypergradient). The one new piece is a
    per-state learner-time TD that grounds the critic's action-gradient along realized updates.
  - Fresh-B: coasting-point learning. W = J(θ + d), where d = κ(βv + g). The envs act deterministically at θ + λd for
    λ ∈ {−1, 0, 1, 2}, a quadratic fit to the returns gives the line search, conviction grows geometrically when confirmed,
    and the critic's slope along d is calibrated to the measured return slope.
  - Codex: compile the learner's dynamics into an operator M over ψ(z); W = wᵀM^Lψ, trained on imagined lifetimes.
  - Convergence: both Claude agents independently landed on the same three pieces: a deterministic actor, acting out the
    predicted future self, and grounding the critic's directional derivative in real returns. Both flagged the same flaw:
    probing only along d has zero Jensen value (K2).
- **Round 5 result:** the sigma-point learner, rated 5/10 by the builder and 3/10 by the adversary (5/10 with its fix).
  - Design: a deterministic actor acts at the sigma points of its own update posterior, θ̄ ± a_v·v. Each probe size is
    a_v = s_v/|ĥ_v|, the posterior spread of the argmax. Returns grade the probes (via the performance-difference lemma),
    the critic is calibrated to those grades, and the line search is derived from the measured curvature.
  - The adversary's objections:
    - the per-iteration slope SNR is below 0.5;
    - the per-minibatch gradient covariance measures state heterogeneity, not uncertainty;
    - the λ grid plus line search is hand-built machinery;
    - it is essentially guided ES or ARS plus DDPG;
    - it discovers nothing new.
  - The adversary's fix: per-state action spread from the critic's epistemic covariance of ∇_aQ, perpendicular to the
    mean, graded by TD residuals. That is posterior sampling again, the fourth round to land there.
  - Codex: choose probes by expected value of sample information on final J, with a* = (9s²/(2τ₃²))^(1/6). Discovery
    requires probes that reach an alternative gait AND a prior that gives it support, e.g. coherent multi-stride
    actuation-phase probes.
  - Conclusion: all reviewers agree that local credit or W is refinement only. The open problem is DISCOVERY (reach plus
    prior).
- **Round 6 result (discovery):**
  - **B (proof, 6/10):** a deterministic learner's run depends only on rewards at visited states, so reaching a far
    basin is purely a property of the prior.
    - Chaos is SGD noise (homogenization), which is annealed Langevin: reach is about 13·T in 8M steps.
    - ∇_aQ is identified only in the span U of the learner's own past displacements.
    - The minimal prior is optimism on U⊥ (deterministic UCB). Failure: U⊥ ≈ all of θ, which degenerates into
      R-max-style coverage.
  - **A (crisis intermittency, 4/10):** the return gradient pushes a gait to its stability edge, where it escapes
    deterministically at a rate it sets itself (this matches 09's 3–5% crash share at any noise level).
    - Reach along the unstable manifold is logarithmic in distance, and exploits are where the step map expands.
    - Failure: the adjacent basin (the back) is worse and absorbing.
  - **Codex (4/10):** Bayes-adaptive planning with a structured dynamics model and feedback-corridor reachability. The
    hard limit is n/K when entrances can't be told apart.
- **Round 7 result:** the builder rated it 5/10 and codex 3/10.
  - The builder's design, expanding-subspace optimism (ESO):
    - Eckmann–Ruelle Jacobians from recurrent neighbours, Benettin finite-time Lyapunov vectors, and feedback-gain
      probes in U⊥.
    - The optimism is placed in the critic's null space at displaced frontier states, sized
      b = sqrt(2c·d·ln(N_rem/n)), and retired by ordinary TD.
    - Batch-UCB over the arms, with no noise.
    - The builder's own verdict: "this is UCB with a Lyapunov kernel". The prior still can't value needles, and contact
      saltation corrupts the Jacobians.
  - Codex: expanding, controllable and valuable are three different directions. The missing action-to-state map is
    unidentified from 16 envs.
  - **Diagnosis:** seven theory rounds cap at about 5–6/10, and every one ends at "discovery = prior". The binding
    unknown is now WHAT the high-return regions of HalfCheetah-v4 physically are. Without that, no prior can be judged.
- **CEILING MEASURED (benchmarks/hc_ceiling_v1/results.md).** The user's claim holds, and then some.
  - A true-simulator MPPI run (H=40, N=1024, σ=0.4, seed 1) scores **944,646**, validated in gym HalfCheetah-v4.
  - The route:
    - a forward somersault "wheel" that rolls up to 20 rad/s and vx 88 m/s; by t=688 it has 16.2k and is already
      gaining more mechanical energy than its actuators put in;
    - then, while airborne, a joint-limit constraint blow-up (2,106 rad/s, torso 10.7 m below the floor) launches it
      ballistically at about 4,600 m/s.
  - An exploit-rejecting planner (worst of dt and dt/2) still somersaults and gets 10.8k (weak budget).
  - **Meaning:** the high-return region is the ROLLING/SOMERSAULT basin. It is adjacent to the flip (the "back" basin
    is its first half-rotation), it is energy-pumping, and its return grows with time spent in it.
  - Discovery = reaching sustained rotation once. Value is then steeply upward, so "found once, kept" applies.
  - A planner on a model found it in one episode, which is the existence proof that search in imagination discovers it.
- **Reach versus value (demo-seeded best learner; jobs 30118 and 30119):** reach is NOT the only bottleneck.
  - Return falls with demos: at 1.5M, A gets 7.5k versus the baseline's 13.5k at 1M; B gets about −300 and was culled.
  - Neither arm sustains rotation.
  - The critic DOES value the demo states, 2.3x the on-policy states. But in the hold test from mid-roll states, the
    policy gets 1.1 reward per step (the demo gets 11.3) and falls out after 1.6–3 rotations. Its Q in the roll is
    overestimated and never corrected, because the policy never visits those states.
  - **A representation barrier:** the raw pitch angle is unbounded while rolling and hits the ±10 obs-norm clip
    (5.4% of demo inputs), so rotation phase is invisible to the networks.
  - B's 7.7e5 Q values swamp the actor's Q scale (150x).
- **Next:**
  - (C) sin/cos pitch encoding, de novo: does the representation alone unlock rotation?
  - (D) sin/cos plus 4 of 16 env resets from physical mid-roll states: does on-policy experience in the roll let the
    learner hold and climb? Run a true-simulator planner (state-reset CEM/MPPI) on HalfCheetah-v4 to find the
  attainable 1000-step return and characterise the behaviour that achieves it. That tells us what prior or reach a
  learner would need, and checks the user's 30–50k claim.

## Binding constraints (user)
- Runs: ONE vectorised GPU job per question (arms batched, compiled, no host syncs), under ~1 min wall time. Seed 1 only.
- No explicit behavioural machinery: no test/commit/undo rules, windows, snapshots, lags, horizon or N−t terms, or stopping rules.
  This includes the same things disguised as estimator hyperparameters.
- No perturbation beyond the policy's own action sampling. Colored/correlated action noise is irrelevant (dropped).
- Don't anchor on a trainer's knobs (v2/v3, k, τ) or on evaluation artifacts.
- Don't present any idea as THE answer. Give failure modes.
- Humans prove that specific, high-signal per-experience credit is possible in one lifetime. Low SNR is a property of OUR
  learners, not a law.

## What we know about W/L (evidence → meaning)
1. **ΔW with one critic and one TD error is ordinary online actor-critic.**
   - Evidence: `moving_critic_credit.py`. The extra term is δ × critic step × kernel, an artifact; no gain in the toy.
   - Meaning: W must be built from something richer than V(s).
2. **The learning-potential part of an on-policy value is useless as credit.**
   - The leading part is state-independent and cancels in advantages. The state-dependent part is real and grows with
     horizon, but is orthogonal to ∇J (`learner_value_state_term.py`).
   - Meaning: an ordinary learner's future CHANGE is noise-driven, so its L is unreadable from its own value.
3. **The best rule for retaining evidence is the posterior mean, i.e. natural gradient** (`surviving_update_rule.py`).
   - No horizon schedule is needed. Known result (Amari, Ollivier).
   - Meaning: the W-optimal learner holds a belief (a posterior).
4. **Per-sample realized credit is noise; the costate ceiling is small; per-action VOI fails in continuous control.**
   - Envelope theorem: the first-order, advantage-like part of ΔW is a zero-mean martingale. The decision-relevant signal is
     second order.
5. **Momentum assigns no credit.** Heavy-ball is a trace whose TD error is always 1, so it is pure step geometry. A trace of
   scores × ΔW does credit, but it reduces to learner-time REINFORCE (low SNR).
6. **Integrator toy, a=0.99.**
   - Discovery is easy (91%). Retention failed only because the baseline was under-stepped.
   - Momentum ≈ a matched learning rate (69% vs 71%).
   - CONFIRMED (job 29689, 10 forks): exact true-gradient Adam ascent over all actor parameters keeps the far peak in
     0% of forks, because J(θ) has a valley.
   - The learner's credit is adequate: cosine with the true gradient is about 0.3 for every arm.
   - lr×10 and momentum keep the far peak via about 10× larger steps that are uncorrelated with the gradient early on
     and cross the valley. After that, the critic's far-vs-near gap holds the policy there.
   - Figures are in `figures/integrator_explainer.html`.
   - Meaning: here ∇W ≠ ∇J. Exact ascent on J is the WRONG direction for the final score, and only noise × step crosses
     it. That noise is a crude, undirected stand-in for L. The open question is what directed version W implies.

7. **Escape study (Toy 12; `optimizer_escape.py`).**
   - **Barrier traps:** no optimizer dynamic escapes, not even on the EXACT supervised gradient. This covers SGD, Adam,
     heavy-ball/Nesterov, Lion, NG, Muon and Langevin.
   - **Plateau traps:** escaped by magnitude-invariant updates (Lion .99, NG .95 under PG). They work by STORING
     information about the alternative: Lion's sign memory, and NG's logits acting as running per-arm advantage sums
     (a value table).
   - **Self-imitation from a top-K memory escapes BOTH:** P1 .99, P2 .98, P3 .88.
   - A Q-function that remembers the far peak (DDPG) fails, because Q is flat in the valley.
   - PG self-annealing is real: gradient-noise trace 1.4e-2 → 7.5e-7 within 100 steps.
   - Meaning (corrected by the user): remembering alternatives is a BEHAVIOUR that should EMERGE from an objective that
     cares about the future. It is not the base mechanism.
   - The barrier and plateau traps are the test bed for W: a W-optimal learner should escape them.
8. **Kill criterion 1 FAILED** (job 29713):
   - SGHMC/Fisher velocity kept the far peak .26 vs lr×10 .71, and paid J (+31 vs −111). Noise-matched friction is ~0.
   - Velocity smears credit: per-action SNR 2e-5 vs 0.1 for the plain advantage, which also fails criterion 2.
   - The posterior-velocity reading of momentum is dead.

9. **Policy-space heavy-ball (Toy 13; `w_momentum.py`).** Fisher mass, NG force, beta in {0,.9,.99,.999}, with param and
   energy-preserving transport. Every arm is matched to NG at eta/(1-beta) on the same lifetimes.
   - **Barriers (P1, P3):** escape is 0 for every arm. Each arm equals its matched-step NG, and J paid rises with beta.
   - **Plateau (P2):** momentum never beats tuned NG (.950). HB .9/.99/.999 give .948/.935/.884. It moves the escape window to
     larger steps by low-pass filtering PG noise (realized KL about 25x smaller at the same drift). That is step geometry
     again, not crossing.
   - **Fork test (P1, matched first-step KL):** carrying v instead of damping it is a lower-now / higher-later reversal in
     11.7+-0.5% of forks. But the gain is 1e-3 J of near-basin convergence and no fork escapes.
   - Meaning: the momentum part of R exists, but on these traps it carries no escape signal. Kinetic energy is not where L
     lives here.
   - Stability: every HB arm and both fork bases sit inside the far-peak limit (NG-coordinate curvature <= .77). Only tuned
     plain NG on P1 (lr_eff 3.16 > 2.6) is confounded with step-size instability.
   - Stage 2 (learned R over learner features) was cancelled by the user as explicitizing.

## Live thread: optimizers ↔ PG ↔ L (user's intuition)
**Status:** superseded by 7–8. What survives is the lesson that escape = stored information about alternatives, used
non-locally.
- **The claim:** optimizers escape holes and PG can't, and "we want to add momentum to PG".
- **Why it matters for W:** PG has no state that can pay current J for a later gain, so L has nowhere to live. In heavy-ball,
  kinetic energy is exactly that capacity. The energy identity: J_final − J_now = ΔK + energy dissipated.
- **Open questions:**
  - What is PG's true "momentum"? Fisher/policy-space velocity is the exact analogue (codex).
  - When is it not just step size?
    - turns in the gradient (a transverse component);
    - barriers;
    - velocity shaping the data (RL-only).
  - SGHMC reading: momentum + intrinsic gradient noise + friction samples a posterior. That would join this thread with
    result 3: velocity = belief being followed; noise and friction = reconsideration.
    What sets PG's temperature: return variance, or entropy?
- **Auditor (drift b):** a bake-off over which optimizer escapes says nothing about L, so it is FROZEN. Only the
  posterior/velocity link serves W.
- **Kill criteria, tied to W:**
  1. In the integrator valley, where ∇W ≠ ∇J is known, the directed posterior-following velocity (SGHMC/Fisher)
     crosses with no less retention and no less J paid than undirected noise at matched temperature. If it doesn't, it
     adds nothing over noise.
  2. With learner state = (posterior, velocity), ΔW yields state- or action-specific credit with higher SNR than the
     advantage. If not, the velocity is step geometry, not L.

10. **Iterated learner-time W, P1** (`learner_time_pi.py`; each stage took 8–20 s):
    - At the tuned lr, the far peak is not an attractor even under exact ascent (lr × curvature ≈ 28).
    - Learners trained to ascend the previous learner's W (k=1..3) do not beat PG: .90/.985/.984 vs 1.000.
    - Caveat: confounded by lr. Closed as low signal.

## Live thread: noise-free RL (user, current)
- **The user's view:**
  - CE/SSL and optimizers have entropy and error with no noise in sampling;
  - at the optimum, true noise is very unlikely to be best;
  - humans do little noise sampling.
- **Supporting theory:**
  - The Bayes-optimal (W-optimal) policy of a Bayes-adaptive MDP is deterministic given the belief. Uncertainty belongs
    in the belief, not in the behaviour.
  - PG conflates the two, because σ is both the sampling width and the update metric (1/σ²).
- **Candidate (motion credit, `motion_credit.py`, in flight):**
  - deterministic actions;
  - the "sample" is the learner's own belief revision Δμ(s);
  - the error is the old critic's δ (exact by the performance-difference lemma);
  - σ is kept only as belief uncertainty in the metric, as with Adam's second moment.
- **Codex red-team:**
  - At σ=0, with Gram-pseudoinverse normalisation, the estimator is a directional secant E[δ]d/‖d‖², i.e. ∇_aQ projected
    on the motion.
  - Its TD-noise variance is ∝ 1/‖d‖², and a fixed-KL step forces d → 0.
  - Diversity needs excitation or shared structure. In a single-state bandit, a line search cannot tell slopes
    perpendicular to its line apart.
  - It estimates DJ[v], the local slope of R_v. It does NOT see whether carrying the motion improves later evidence or the
    final J.
- **Result (Toy 14, `motion_credit.py`, job 29820, 652 s, too slow):**
  - Nothing escapes P1/P3 at any σ.
  - With the learned critic, σ→0 drifts on critic error (P4 J .55, credit cosine .03).
  - With the EXACT old critic, small σ plus motion escapes P4 in 13% of runs vs 0 for std/HB, and σ=0 collapses to rank 1.09.
  - The belief-σ arm fails: motion dies out and the rank goes to 1.
  - Integrator: within 1 SE.
  - Meaning: motion only measures ⟨∇J,v⟩, which is O(lr) in size, so the critic's error dominates. Motion cannot replace
    sampling. Critic accuracy is the binding factor.
- **Key risk:** CE's label reveals the full counterfactual vector, but bandit feedback reveals one direction per state.
  Do direction diversity / rank come from state diversity and generalisation, or do they collapse?

## Other open hypotheses (each must say how it yields W/L)
- **Lifelong posterior sample (θ = m + L z, z fixed):** commitment and regression are theorems. It risks being weight
  perturbation.
- **Critic market (Kelly-wealth heads + information subsidy):** calibration comes from incentives, and a richer predictor
  makes W representable. Risk: bubbles.
- **Friction metric (long-run gradient correlation):** this is an optimizer, so the link to L is weak.

## Rejected (don't revisit without new evidence)
- target/behaviour split;
- per-action VOI credit;
- Fisher-sketch commitment with a stopping rule;
- colored noise;
- v3 concentration/k;
- W(θ,v) = J + c⟨∇J,v⟩ (circular Nesterov);
- policy-conditioned critic (unidentifiable);
- W = J + ½vᵀFv as an objective: it is heavy-ball's Lyapunov certificate, not credit. It is sign-blind, unbounded in v, and
  ΔW = −friction + noise work (= SGHMC). The F and v solves were verified correct.
- CE toward the critic argmax over a past-action buffer (Greedy-AC-like). The user rejected it outright: Q plus built-in
  memory machinery.
- Dual averaging / mirror descent as W (Φ = ⟨π,S⟩ + τH). The user rejected it: those methods optimize CUMULATIVE evidence
  (regret) and never pay J now for a final-J gain, so Φ is not W. What survives is only the testbed point that barrier traps
  may be artifacts of the Gaussian parameterization, not tests of W.
- R as a learned regressor over hand-picked learner features (kinetic energy, force norm, alignment, entropy, TD stats,
  step size, remaining budget). The user rejected it as inelegant explicitizing, and remaining budget is an N−t term.

## Current test (w_momentum.py): Stage 1 only = policy-space heavy-ball (Fisher mass, NG force) on the Toy 12 traps. The learned-R Stage 2 was dropped.
Open candidate (not built): the momentum term in R is structural, not learned. In accelerated methods the Lyapunov
function E = f + ½vᵀMv is part of the state (Wilson–Recht–Jordan). By analogy W = J + ½vᵀFv, and the gap between them
is friction.

## Earlier test of emergence (tangential per the user)
`emergent_final_objective.py` meta-learns a generic recurrent update rule (no buffer, no top-K) under two objectives:
- A = E[J(θ_N)];
- B = cumulative J.

It is evaluated on held-out deceptive problems. If A escapes where B does not, and A's state encodes the alternative,
then memory is emergent from the objective. If A ≈ B, the final-score objective does not create it in this setting.

## In flight
| Test | Owner | Decides |
|---|---|---|
| deceptive-bandit escape study (Adam, momentum, Lion, Muon, NG, Langevin, generalizing critic, look-ahead Nesterov) | escape agent | dynamics vs information |
| directed (SGHMC/Fisher velocity) vs undirected noise in the integrator valley (queued) | escape agent | kill criterion 1 |
| integrator explainer figures + oracle | integrator agent | optimizer vs credit (prelim: temperature) |
| SGHMC/PG stationary distribution derivation | codex peer | what sets PG's temperature |
| policy-space heavy-ball (Toy 13, Stage 1) | escape agent | DONE (jobs 29780/29781/29800): = matched-step NG; no escape; see result 9 |

## Drift checklist (auditor flags)
- (a) machinery creep;
- (b) a sub-problem not serving J(θ_N);
- (c) rediscovery under a new name;
- (d) toy wins that won't transfer;
- (e) single-toy overreach;
- (f) benchmark anchoring;
- (g) premature closure;
- (h) building in a behaviour that should emerge from the objective (a recurring mistake).

## Round 8 (2026-11-28): search in imagination as R
- **Pitch-phase runs C and D at 2M:** sin/cos pitch gives 16.6k against the baseline's 15.1k (+10%, one seed).
  - Neither arm rotates.
  - Started mid-roll, the policy now earns 13–14 reward/step (the old encoding gave 1.1) by leaving the roll.
  - The physical somersault is not a better basin; the critic values it the same as the normal gait.
- **Builder, "Committed Selves" (5/10, median about 17k):**
  - Selves are μ + C·P·φ(s): a 48-dim, closed-loop modulation in the output layer.
  - The model is an ensemble with a support weight S_t based on ε².
  - The acquisition is expected improvement over (κ·m, σ). R = α − max(m, 0) falls out of it, with no R model.
  - 16 CEMs (one per env start state) choose which self each env commits to.
  - Distillation is exact (W_out += C·P), and only real data trains the weights.
  - Its own verdict: expert iteration in weight space plus BO acquisition.
- **Codex (4/10, predicts 0–10%):**
  - The closest work is BAMCP.
  - Distilling what the search already knows earns zero ΔW, the martingale property again.
  - Learned-model search fails by erasing or inventing contact sequences, and stronger search exploits those errors
    harder.
  - Its audit: rank identical proposals in the learned model and the true sim.
- **Open question:** is the physical headroom in final return at all? The robust planner only reached 7.5–10.8k, on a
  weak budget. A strong physical-ceiling planner is running (hc_ceiling agent, mppi_dtrobust_v3).

## Round 9, learned optimizer (user's chosen direction, 2026-11-29)
- The lead's per-state drift critic (benchmarks/learned_optimizer_v1/derivation.md) was RED-TEAMED to 3/10:
  - a TD critic's error is predictable (lag, contraction), so ρ learns critic catch-up;
  - ρ has no fixed point while J keeps improving, which forces a horizon knob;
  - on HalfCheetah, ρ is about potential shaping, i.e. ≈ a baseline;
  - it is λ-/κ-PI or BMG.
- The three learned-optimizer variants reduce to known work and score 2–4/10:
  - meta-critic on realized ΔJ = Zhou 2020;
  - critic-curvature Newton = GAC/NAF;
  - self-prediction jump = Anderson TD/BMG.
- General finding: any realized per-state label "did update i help at s" is just more policy-evaluation data.
- Nothing reaches 7/10. Not pitched.
- **Lead decision:** stop generating designs blind. Measure the premise on HalfCheetah itself with ORACLE learner-time
  forks: from checkpoints of a fast base, compare candidate actor AND critic updates by their long-horizon J (common
  random numbers) versus their one-step J. That gives the true ⟨∇W,u⟩ against ⟨∇J,u⟩, the critic's R channel directly,
  and an upper bound on what any W can buy (benchmarks/learner_forks_v1).
- **Pitch-phase runs final (8M, one seed):**
  - Baseline: about 17.8k.
  - C (sin/cos): about 17.9k. It is faster early (+1.5k at 2M) and ties from 4M.
  - D (C + roll-start envs): about 16.6k.
  - Verdict: the clipped pitch blocked recovery from a roll, not discovery of one. It doesn't change the ceiling, and the
    physical somersault isn't a better basin. The ~18k plateau is not a rolling-discovery problem.
- **Physical ceiling, corrected (v3A: H40, N2048, 3 iterations):** 19,322 validated, above the learners' 18.8k, via an
  airborne SOMERSAULT.
  - Motion: 72.6 rotations, 44% inverted, feet on the ground about 7% of steps, vx 19.6 m/s.
  - Physical checks: energy stays below actuator work (0.16), joint speed ≤ 50 rad/s, but 310 steps hit penetration
    > 3 cm, and the worst 40-step window keeps only 49% of its return at dt/2.
  - Not saturated: the return rose from 10.8k to 19.3k with more budget.
  - So "rolling isn't a better basin" is too strong. The learner's critic doesn't value it more, but the somersault may
    genuinely beat running.
- **ORACLE FORKS (benchmarks/learner_forks_v1; fast PPO base with sin/cos pitch; jobs 30196, 30265, 30266, 30275, 30276):**
  - At 2M, with 8 common-random-number streams and a 250k horizon, NO candidate update beats u0. Candidates tried:
    critic ×2, critic epochs ×2, critic MC, critic random, critic zero, λ=1, γ=.995, actor lr ×0.5, wider actor.
  - Spearman between one-step and 250k is +0.85 overall and +0.94 among actor-changing candidates.
  - The critic-only channel from the first readout was a 3-stream artifact: all critic effects are within 1.1 SE.
  - Fork-noise SD is 28. Only null is outside 2 SE: it gives up 35 one-step and stays about that far behind.
  - **Meaning:**
    - on dense HalfCheetah, PER-UPDATE W ≈ J + const, so PG's one-step credit is adequate per update;
    - any value in W must come from SYSTEMATIC effects accumulated over many updates (rule level), which single-update
      forks cannot resolve: one update ≈ 1/250 of the horizon's learning;
    - or from regimes these candidates don't probe: late training, basin changes, the somersault.
  - Caveat: a weak base (5.9k at 4M) and one checkpoint.
