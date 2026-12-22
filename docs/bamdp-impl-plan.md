# Implementation plan: Bayes-adaptive learner

## ELEGANT CORE (supersedes the patch list below; the patches were fixes for a free latent)
One objective: max E_{world~prior} E[Σ_lifetime Σ_envs r]. Three objects:
1. **World latent ω** = last-layer weights over learned features φ(s,a) that predict (Δs, r).
   - The belief b = (μ, low-rank Σ) is updated by the exact conjugate rule on real data.
   - φ is trained by prequential marginal likelihood, so each chunk is scored before it is absorbed.
2. **Imagination.**
   - Sample ω ~ b, then roll out all envs under it.
   - In imagination, b is updated by the SAME exact rule on the imagined data.
   - This gives automatically: joint sampling, coherence, a non-inert b, and perturbed beliefs for
     the critic (the outcome draws spread b').
3. **Actor and critic on (s, b, t_remaining)**, trained on imagined summed returns. Information value
   is never computed. It is priced by W because b moves.

Everything else in the earlier draft was a patch for failures of a free latent, and is unnecessary
here.
- Learning lives in ONE place (φ). The belief algebra and its updates are exact.
- The remaining design choice is the policy's noise family (± probe vs Gaussian).

**Known limits of the core.**
- **Shape of the uncertainty.** Uncertainty is Gaussian and unimodal in ω given φ. Multimodal
  uncertainty ("which gait family works") must be absorbed by the features, or needs ω mixtures.
- **Overconfidence.** Features fit on the very data the posterior conditions on make that data look
  predictable. Prequential training is the counter, and calibration on new chunks is the check.

**Prediction to test (ablation: Σ ≡ 0, same everything else).** In HC most of any gain over PPO should
come from imagination (compute substituting for samples). The epistemic term should matter mainly at
the frontier, i.e. faster gaits in unvisited state regions. If the ablation matches the full run, the
belief is not earning its cost on HC.

---

## Objective (the only one)
max E_{world~prior} E[Σ_lifetime r]. Everything below is a way to optimize it from one real life.

## Why imagination can be latent
Condition 3 (control through one's own learning) needs the agent's update applied to data it did not
get. Nothing requires that data to be explicit observations. It is enough to have a latent transition
(s, b, a) → (r, s', b') that:
1. **Calibration.** Reproduces the agent's real update on real data, predicting the reward and the
   next latent before seeing them.
2. **Coherence.** On average expects no change in its own predictions. A martingale term enforces
   this.

The belief b is then whatever latent is useful. No means, kernels or heads.

## Components (one file: cleanrl/ppo_continuous_action_latent_bayes_v1.py)
- **Belief b** ∈ R^m (m≈128), global per world (all envs share one world). It is updated by a learned
  U(b, transition-chunk embedding).
- **Predictive model** P(r, s'_latent | s, a, b), with heteroscedastic Gaussian or mixture heads.
  It is trained PREQUENTIALLY: each new real chunk is scored before it is absorbed into b. This is
  the only signal that calibrates uncertainty on newly visited regions.
- **Coherence loss.** This applies ONLY to fixed observable queries (e.g. the predicted reward at fixed (s,a)) under the same
  intervention and the same frozen weights. Replanned W and on-policy returns are not martingales, so they are never
  constrained.
- **Critic W(s, b)** and **actor π(a | s, b)** are trained in LATENT IMAGINATION.
  - Rollouts start from real states with the current b and run H≈15 steps. Each step updates b by U
    on the imagined transition and bootstraps from W at the horizon.
  - Information value is never computed. It emerges because b' changes, and W(s, b') prices that
    change (the heat-residual theorem says this is exactly the right quantity).
- **Real acting.** Use π(a | s, b_now), with real rollouts done by the standard 16-env PPO
  machinery (shared modules).

## What the theory dictates in the details
- Critic targets are on imagined returns under b, so the critic computes E_b[return], never a
  point-world value (v3 refutation).
- The horizon H must exceed the shortest probe-and-harvest maneuver, or W must already price b
  (Neon's payback theorem). Imagined sweeps are compute only.
- (Deleted: "head-0 safety". Two bad predictions can reverse any contrast, so incumbent subtraction is only a
  baseline. Imagined returns estimate the LEARNED MODEL's value, nothing more.)
- Policy noise: a learned covariance is trained by the same objective. Symmetric saddles escape
  slowly (Neon's 4th-order result), so this is a known risk to watch.

## Open decisions (for discussion)
1. **Real-data loop.**
   - (a) Keep PPO's on-policy update as a regularizer, with the actor trained by both PPO and
     imagination.
   - (b) Imagination only, with real rollouts used for data. Recommendation: (b). PPO's own update
     carries no belief and would fight the objective.
2. **Actor gradient in imagination.** Pathwise through the differentiable latent model (low variance,
   chaos risk over long H) vs likelihood-ratio. Recommendation: pathwise with short H and the critic
   bootstrap, as dictated by Astra's bootstrap condition.
3. **Where the "prior" comes from with one world.** Only prequential scoring of new regions. If the
   model becomes overconfident on unvisited regions, b carries no uncertainty and exploration dies
   silently. Diagnostic: calibration (PIT coverage) on each new chunk BEFORE absorbing it.
4. **Compute.** Model + U + imagination is several times PPO's update cost. Run with limit 1 until
   characterized.

## Diagnostics logged
- Prequential NLL and coverage on new chunks.
- ‖b' − b‖ per real chunk.
- Imagined-vs-real return gap.
- Policy dependence on b (∂π/∂b norm).
- env/rollout/update phase times.

## Red-team (Astra), with fixes adopted
- **Failure.** P's weights can hold the whole running predictive state, with U(b,o)=b. Forecasts are
  unchanged, coherence is exactly 0, and imagination freezes learning. b becomes inert.
- **Fix: an explicit update boundary.**
  - Freeze model weights across each context→future block, so that ALL within-block adaptation goes
    through U.
  - Train U by unrolling it on a real prefix and scoring LATER real observations.
  - Weights learn slowly across blocks, as the "how to learn" layer. b is the fast, within-block
    belief.
- **Ablation, always logged.** Same frozen weights, with b reset at the boundary. The score gain
  equals I(future; prefix | inputs), which demonstrates useful memory, NOT Bayes calibration.
- **Targets.** Score observables (r, s') in fixed units, because trainable latent targets can collapse
  to a constant. Imagination still rolls out in latent space. Observables are only the scoring targets.
- **Honesty about the prior.** A single-world score cannot supply the prior. What it supplies is an
  empirical prior over "what newly visited regions are like", learned from the sequence of the
  agent's own discoveries. Do not claim more than that.
- **Actor gradient (Astra).** A short H gives no gradient guarantee: a critic within η in sup norm can
  have derivative error 1/η, so value accuracy does not imply gradient accuracy. Adopted:
  - Freeze the model, U and critic weights during actor steps. Keep gradients through the sampled
    observations (reparameterized), through U, and through the bootstrap inputs (s_H, b_H).
  - Imagination uses the SAME U interface and timing as the real update (chunk size, block boundary).
  - Mixture heads use a continuous reparameterization, or include score terms for the component
    choice. Detached categorical draws drop the gradient of the component probabilities.
  - Gradient check (diagnostic): compare paired ±probe imagined return differences against longer
    rollouts and, where available, against held-out randomized real probes.
  - "Pathwise" is a choice, not something the theory dictates. Keep a likelihood-ratio estimator as a
    fallback for comparison.
- **Belief clock (Astra (i)), adopted.**
  - One b is shared by all envs and updated by U once per VECTOR STEP (16 transitions). It persists
    across episode resets.
  - Imagination uses the same clock: all imagined envs run under one b, which updates each imagined
    step. An H=15 rollout therefore contains 15 belief updates, so the information path exists
    inside the horizon.
  - Actor and critic take the remaining lifetime (1 − t/T_total) as an input, because the value of
    information depends on how long there is left to exploit it.
- **Shared-world joint sampling (Astra, the most important fix), adopted.**
  - Drawing the 16 imagined transitions independently from P(·|b) is wrong, even with exact
    marginals: two identical probes of a hidden sign must agree.
  - Fix, the de Finetti form: sample a world latent ω ~ q(ω | b) once per imagined chunk, then make
    all envs' transitions conditionally independent given ω, P(o | s, a, ω). This is parallel, with
    no sequential conditioning.
  - U(b, chunk) is trained so that q(ω | U(b, chunk)) is the posterior implied by q(ω|b)·P(chunk|ω),
    through a variational bound scored on later REAL data.
  - Updates are exposed to the actor only on the real-data clock.
- **The objective is the SUM over envs** (one agent, 16 bodies, one world). One env's probe can pay
  off in another. The actor loss is Σ_envs imagined returns, with gradients through the shared b, and
  W is bootstrapped over the whole active state set (Σ_i W(s_i, b, t_rem); additivity holds given b).
- If the actor sees raw s', imagination must produce s' with the same information content, decoded
  from the latent at the scoring heads.

## Red-team (Neon), with dispositions
- **Inert b.** This is the same failure as Astra's, and Neon proposes a different fix: make the world
  latent ω = the last-layer weights over learned features φ_ψ(s,a), with b = (μ, low-rank Σ) updated
  by the exact conjugate rank-1 rule. Features φ are trained by prequential marginal likelihood.
  - Coherence then holds identically, b cannot be inert, and q(ω|b) is exact.
  - This IS the de Finetti ω form with P linear in ω, the minimal exactly-coherent instance.
  - DECISION FOR THE USER: conjugate latent (exact and cheap, linear in ω given features) or free
    learned latent (more expressive, with coherence and non-inertness only trained).
- **Critic neighbourhood. Adopted.** Train W on PERTURBED beliefs (imagined probe outcomes and
  off-policy probe actions), so ∇_b W is supervised across the tangent neighbourhood of b_now.
- **Horizons. Adopted.** The actor's pathwise horizon is short (H_actor ≈ 3–5). The critic's
  imagined backups are longer, since that is compute only.
- **W = E_b V* − R. Rejected.** Neon's own earlier proof shows the first term is affine in b and
  contributes no Σ-gradient. The perturbed-belief training above is the fix for the cold start.
- **Certificate wording. Already deleted** (it was a baseline, not a certificate).
- **Policy noise. Adopted as v1 option.** a = μ(s,b) + ξ·u(s,b), with ξ ∈ {±1} and a learned u: a
  directional symmetric probe with a positive second derivative at the saddle. Log Gaussian vs probe.
- **Targets. Adopted.** Predict the normalized physical Δs (17-D) and r directly. There is no free
  latent target.
