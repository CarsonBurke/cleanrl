# Actor + critic as a learned optimizer over themselves: lead derivation (v1)

## 1. The learner MDP and its shaping identity
The learner MDP is defined as follows:
- **State:** z_i = (θ_i, φ_i).
- **Action:** the update u_i.
- **Terminal payoff:** J(θ_N).

Shape it with the potential Φ = J, so the learner-time reward is r_i = J(z_{i+1}) − J(z_i). This telescopes to J_N − J_0. Then:
- W(z) = J(z) + R(z), with R(z_i) = E[Σ_{k≥i} r_k] = E[J_N | z_i] − J(z_i).
- Learner-time Bellman: R(z_i) = E[r_i + R(z_{i+1})].
- The advantage of an update: A_i = r_i + R(z_{i+1}) − R(z_i) = W(z_{i+1}) − W(z_i).

This is the user's framework, exactly. The one-lifetime problem is that R(z) has ONE trajectory of labels, and Toys 7–8 found an in-lifetime R anti-calibrated.

## 2. Decompose by state: per-state labels at every update
J = E_{s0}[V(s0)], so R decomposes per state as R(z) = E_s[ρ_i(s)], where ρ_i(s) = E[V_N(s) − V_i(s) | z_i] is this state's improvement to go. Per-state learner-time TD:

  ρ_i(s) ← (V_{i+1}(s) − V_i(s)) + ρ_{i+1}(s)

Every visited state supplies a label at every update, about 2k states × 4k updates. That gives a dense signal instead of one label per lifetime. The same holds per (s, a): ρ_i(s, a) targets Q_N(s, a) − Q_i(s, a).

## 3. Martingale split: what ρ can learn
The change in the critic splits into a drift and a noise term:

  ΔQ_i(s,a) = [Q^{π_{i+1}} − Q^{π_i}](s,a)  (drift: policy improvement downstream, predictable)
            + [estimation-error change]     (noise: unpredictable if the critic is calibrated)

Consequences:
- ρ learns only the predictable drift, which is the value of FUTURE policy improvement at the successor states.
- Q + ρ ≈ Q^{π_N}, the value of acting now and having the END self take over.
- The critic is a learned optimizer over ITSELF: it predicts where its own learning is going and makes that prediction usable now.

## 4. What the actor does with it
The actor ascends Q + ρ, i.e. A^{π_N} (or, for PPO, GAE with V + ρ).

Effect: states where the current policy is poor but the learner is improving get valued at the end self's competence. "Learnable" regions attract the policy. That is emergent, noise-free direction toward where the learner WILL be good, not optimism about everything uncertain (Q*) and not myopia (Q^{π_i}).

## 5. Known overlap (red-team targets)
- Q^{π_N} thread, A/B: MPO/κ-PI-like.
- The K2 objection: the mean end-self has zero Jensen value inside a basin.
- Learning-progress curiosity (Oudeyer), which uses prediction-error decrease rather than value rise.
- Bootstrapping across learner time resembles TD(λ) acceleration / Nesterov extrapolation of the critic.

## 6. Lead's doubt
In HalfCheetah, π_N is better almost uniformly along the gait, so ρ ≈ an additive constant, which leaves the actor gradient unchanged. The gain then concentrates at transitions: recovery states, high-speed states, gait-switch states. Is that enough for a large gain, or is it a refinement?
