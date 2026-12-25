import Mathlib.Analysis.Normed.Operator.BoundedLinearMaps
import Mathlib.Tactic

/-!
# Counterexamples and Separation Results

Machine-checked counterexamples identifying missing hypotheses and a false/ambiguous claim in
`PROBLEM.md`, plus a clean model-based vs. value-based realizability separation:

1. `unconstrained_mdp_no_maximizer`: With unconstrained linear dynamics `W ∈ ℝ`, `|A| = 1`,
   `H = 2`, and smooth bounded reward `r(s) = 1 - 1 / (1 + s^2) ∈ [0, 1)`, no exact optimistic
   maximizer exists. Thus exact optimism requires a compact model class `W₀` (or near-maximizers).
2. `unconstrained_bandit_unbounded_optimistic`: With unconstrained linear bandit parameter
   `θ ∈ ℝ`, the optimistic value `sup_{consistent θ} ⟨θ, φ(x)⟩` is `+∞` whenever `φ(x) ≠ 0`,
   even after observing `φ(x_0) = 0`.
3. `thompson_exceeds_d_Delta_world`: Counterexample to `PROBLEM.md`'s Thompson sampling bound
   `≤ d * Δ` under the per-world range interpretation `Δ = sup_θ (max_x R_θ - min_x R_θ)`.
   For `d = 1`, `φ(false) = 0`, `φ(true) = 1`, `θ ∈ {-1, +1}` with `P(θ = +1) = p`,
   every world has `max_x R_θ - min_x R_θ = 1`, yet exact Bayesian Thompson sampling has
   expected regret `2(1 - p)(1 - (1 - p)^N)`, which equals `525 / 512 > 1 = d * Δ` at
   `p = 1/4, N = 4`, and approaches `2 = 2 * d * Δ` as `p → 0, N → ∞`.
4. `linear_dynamics_nonlinear_QStar`: A 1-dimensional linear deterministic MDP (`s' = W φ(s, a)`,
   `d = 1`) with linear per-step rewards whose optimal `Q*_0(s, a) = |φ(s, a)|` is NOT linear in `φ`.
-/

namespace SessionTheoryCounterexamples

/-! ## Counterexample 1: Non-Existence of Exact Maximizer for Unconstrained Linear Dynamics -/

/-- Smooth bounded reward `r(s) = 1 - 1 / (1 + s^2) ∈ [0, 1)`. -/
noncomputable def boundedSmoothReward (s : ℝ) : ℝ :=
  1 - 1 / (1 + s ^ 2)

/-- Episode return for `H = 2`, `s_0 = 0`, `φ(s, a) = 1`, dynamics `s' = W * 1 = W`,
with `r(s_0) + r(s_1) = 0 + boundedSmoothReward W`. -/
noncomputable def unconstrainedMdpReturn (W : ℝ) : ℝ :=
  boundedSmoothReward 0 + boundedSmoothReward W

lemma boundedSmoothReward_mem_Ico (s : ℝ) :
    0 ≤ boundedSmoothReward s ∧ boundedSmoothReward s < 1 := by
  unfold boundedSmoothReward
  have hpos : (0 : ℝ) < 1 + s ^ 2 := by positivity
  have hle : (1 : ℝ) ≤ 1 + s ^ 2 := by nlinarith [sq_nonneg s]
  constructor
  · have hdiv : 1 / (1 + s ^ 2) ≤ 1 := (div_le_one hpos).mpr hle
    linarith
  · have hdiv : 0 < 1 / (1 + s ^ 2) := div_pos one_pos hpos
    linarith

/-- For unconstrained `W ∈ ℝ`, EVERY `W` is strictly beaten by `W' = |W| + 1`, so no exact
optimistic maximizing model exists despite bounded smooth rewards, `|A| = 1`, `H = 2`, `d = 1`. -/
theorem unconstrained_mdp_no_maximizer :
    ¬ ∃ WStar : ℝ, ∀ W : ℝ, unconstrainedMdpReturn W ≤ unconstrainedMdpReturn WStar := by
  rintro ⟨WStar, hmax⟩
  let W' : ℝ := |WStar| + 1
  have hsq : WStar ^ 2 < W' ^ 2 := by
    have h1 : |WStar| < W' := by simp [W']
    have h2 : 0 ≤ |WStar| := abs_nonneg WStar
    have h3 : |WStar| ^ 2 = WStar ^ 2 := sq_abs WStar
    nlinarith
  have hpos1 : (0 : ℝ) < 1 + WStar ^ 2 := by positivity
  have hpos2 : (0 : ℝ) < 1 + W' ^ 2 := by positivity
  have hdiv : 1 / (1 + W' ^ 2) < 1 / (1 + WStar ^ 2) := by
    exact one_div_lt_one_div_of_lt hpos1 (by linarith)
  have hgt : unconstrainedMdpReturn WStar < unconstrainedMdpReturn W' := by
    unfold unconstrainedMdpReturn boundedSmoothReward
    linarith
  linarith [hmax W']

/-! ## Counterexample 2: Unbounded Optimistic Value in Unconstrained Linear Bandits -/

/-- With `d = 1`, `φ(false) = 0`, `φ(true) = 1`, and unconstrained `θ ∈ ℝ`, observing
`R_θ(false) = 0` eliminates NO `θ ∈ ℝ`, so the optimistic value at `true` is unbounded above. -/
theorem unconstrained_bandit_unbounded_optimistic :
    ∀ M : ℝ, ∃ θ : ℝ, θ * (0 : ℝ) = 0 ∧ M < θ * (1 : ℝ) := by
  intro M
  exact ⟨M + 1, by ring, by linarith⟩

/-! ## Counterexample 3: Thompson Sampling Exceeds `d * Δ_world` in `PROBLEM.md` -/

/-- Linear bandit instance: `d = 1`, `φ(false) = 0`, `φ(true) = 1`, `R_θ(x) = θ * φ(x)`. -/
def banditPhi (x : Bool) : ℝ := if x then 1 else 0

def banditR (θ : ℝ) (x : Bool) : ℝ := θ * banditPhi x

/-- Observing `x = false` reveals `0` under BOTH `θ = +1` and `θ = -1`, so Bayes' rule leaves
the posterior completely unchanged whenever only `false` has been played. -/
lemma banditR_false_uninformative : banditR 1 false = banditR (-1) false := by
  simp [banditR, banditPhi]

/-- Optimal arm and per-world range `max_x R_θ(x) - min_x R_θ(x) = 1` for BOTH `θ ∈ {-1, +1}`. -/
lemma banditR_world_range :
    (max (banditR 1 false) (banditR 1 true) - min (banditR 1 false) (banditR 1 true) = 1) ∧
    (max (banditR (-1) false) (banditR (-1) true) - min (banditR (-1) false) (banditR (-1) true) = 1) := by
  simp [banditR, banditPhi]

/-- Exact Thompson sampling expected regret conditioned on `θ = +1` (starting from unknown state)
over `N` episodes, where `p = P(θ = +1)`:
- With prob `p`, draws `θ' = +1`, plays `true` (regret `0`), identifies `θ` (`0` future regret).
- With prob `1 - p`, draws `θ' = -1`, plays `false` (regret `1`), posterior unchanged! -/
def tsRegretPos (p : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => p * 0 + (1 - p) * (1 + tsRegretPos p n)

/-- Exact Thompson sampling expected regret conditioned on `θ = -1` (starting from unknown state)
over `N` episodes:
- With prob `p`, draws `θ' = +1`, plays `true` (regret `1`), identifies `θ` (`0` future regret).
- With prob `1 - p`, draws `θ' = -1`, plays `false` (regret `0`), posterior unchanged! -/
def tsRegretNeg (p : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => p * 1 + (1 - p) * (0 + tsRegretNeg p n)

/-- Exact prior-averaged Bayesian expected regret of Thompson sampling over `N` episodes. -/
def tsBayesRegret (p : ℝ) (N : ℕ) : ℝ :=
  p * tsRegretPos p N + (1 - p) * tsRegretNeg p N

lemma tsRegretPos_closed_form (p : ℝ) (N : ℕ) :
    p * tsRegretPos p N = (1 - p) * (1 - (1 - p) ^ N) := by
  induction N with
  | zero => simp [tsRegretPos]
  | succ n ih =>
    simp only [tsRegretPos, mul_zero, zero_add]
    calc p * ((1 - p) * (1 + tsRegretPos p n))
        = (1 - p) * (p + p * tsRegretPos p n) := by ring
      _ = (1 - p) * (p + (1 - p) * (1 - (1 - p) ^ n)) := by rw [ih]
      _ = (1 - p) * (1 - (1 - p) ^ (n + 1)) := by ring

lemma tsRegretNeg_closed_form (p : ℝ) (N : ℕ) :
    tsRegretNeg p N = 1 - (1 - p) ^ N := by
  induction N with
  | zero => simp [tsRegretNeg]
  | succ n ih =>
    simp only [tsRegretNeg, mul_one, zero_add, ih]
    ring

/-- **Exact Closed Form**: For any `p : ℝ` and any `N : ℕ`, Bayesian expected regret of
Thompson sampling equals `2(1 - p)(1 - (1 - p)^N)`. -/
theorem tsBayesRegret_closed_form (p : ℝ) (N : ℕ) :
    tsBayesRegret p N = 2 * (1 - p) * (1 - (1 - p) ^ N) := by
  unfold tsBayesRegret
  rw [tsRegretPos_closed_form p N, tsRegretNeg_closed_form p N]
  ring

/-- **Explicit Concrete Counterexample (`d = 1`, `Δ_world = 1`, `p = 1/4`, `N = 4`)**:
Thompson sampling suffers Bayesian expected regret `525 / 512 > 1 = d * Δ_world`!
(Meanwhile, Optimism plays `true` at `t = 0`, achieving Bayesian regret `1 - p = 3/4 < 1`
and worst-case regret `1 = d * Δ_world`.) -/
theorem thompson_exceeds_d_Delta_world :
    tsBayesRegret (1 / 4 : ℝ) 4 = 525 / 512 ∧ (1 : ℝ) < tsBayesRegret (1 / 4 : ℝ) 4 := by
  rw [tsBayesRegret_closed_form]
  constructor <;> norm_num

/-- **Asymptotic Sharpness (`→ 2 * d * Δ_world`)**:
For any `ε > 0`, there exist `p ∈ (0, 1)` and `N : ℕ` with `tsBayesRegret p N > 2 - ε`,
showing the factor of `2` in `2 * d * Δ_world` cannot be improved. -/
theorem thompson_approaches_two_d_Delta_world {ε : ℝ} (hε : 0 < ε) :
    ∃ p : ℝ, 0 < p ∧ p < 1 ∧ ∃ N : ℕ, 2 - ε < tsBayesRegret p N := by
  -- Choose `p = min (1/2) (ε / 4)` and `N` large enough that `(1 - p)^N < ε / 4`
  let p : ℝ := min (1 / 2) (ε / 4)
  have hp_pos : 0 < p := lt_min (by norm_num) (by linarith)
  have hp_le_half : p ≤ 1 / 2 := min_le_left _ _
  have hp_lt_one : p < 1 := by linarith
  have hp_le_eps : p ≤ ε / 4 := min_le_right _ _
  have hq_nonneg : 0 ≤ 1 - p := by linarith
  have hq_lt_one : 1 - p < 1 := by linarith
  rcases exists_pow_lt_of_lt_one (show 0 < ε / 4 by linarith) hq_lt_one with ⟨N, hN⟩
  refine ⟨p, hp_pos, hp_lt_one, N, ?_⟩
  rw [tsBayesRegret_closed_form]
  have h1 : 1 - ε / 4 < 1 - (1 - p) ^ N := by linarith
  have h2 : 1 - ε / 4 ≤ 1 - p := by linarith
  have h3 : 0 ≤ 1 - (1 - p) ^ N := by
    have : (1 - p) ^ N ≤ 1 := pow_le_one₀ hq_nonneg (le_of_lt hq_lt_one)
    linarith
  nlinarith

/-! ## Counterexample 4: Linear Dynamics Does Not Imply Linear `Q*` -/

/-- Simple 1D linear-dynamics MDP (`d = 1`):
`φ(s, a) = s + (if a then 1 else -1)`, `s' = 1 * φ(s, a)`, `r_0 = 0`,
`r_1(s, a) = if a then s else -s` (linear in `s` for each action `a`).
Then `V*_1(s) = max s (-s) = |s|`, so `Q*_0(s, a) = |φ(s, a)|`. -/
def sepPhi (z : ℝ × Bool) : ℝ := z.1 + if z.2 then 1 else -1

def sepQStar0 (z : ℝ × Bool) : ℝ := max (sepPhi z) (-(sepPhi z))

/-- `Q*_0(s, a) = |φ(s, a)|` CANNOT be represented as any linear function `θ (φ(s, a))`,
even though the dynamics `s' = W φ(s, a)` is 1-dimensional linear (`d = 1`) and the
stage-1 reward is linear in `s` for each action. -/
theorem linear_dynamics_nonlinear_QStar :
    ¬ ∃ θ : ℝ →ₗ[ℝ] ℝ, ∀ z : ℝ × Bool, sepQStar0 z = θ (sepPhi z) := by
  rintro ⟨θ, hθ⟩
  have h1 := hθ (0, true)
  have h2 := hθ (0, false)
  simp only [sepQStar0, sepPhi, ↓reduceIte, zero_add, Bool.false_eq_true] at h1 h2
  have hneg : θ (-1) = -θ 1 := map_neg θ 1
  have hv1 : max (1 : ℝ) (-1) = 1 := by norm_num
  have hv2 : max (-1 : ℝ) (-(-1)) = 1 := by norm_num
  rw [hv1] at h1
  rw [hv2, hneg] at h2
  linarith

/-! ## Counterexample 5: Endogenous (Non-Resetting) Start States Break Constant Regret -/

/-- A 2-state deterministic MDP (`Bool`: `false` = safe state, `true` = absorbing trap)
with `H = 1`, `A = Bool` (`false` = stay, `true` = explore):
- Staying in `false` yields reward `1` and stays in `false`.
- Exploring from `false` transitions to `true` (trap!) with reward `0` under true model `f*`,
  whereas an optimistic consistent model guesses reward `2` (or transition to a reward-2 state).
- From the absorbing trap `true`, every action stays in `true` with reward `0`.
If episode `t + 1` starts at the terminal state of episode `t` (endogenous, non-resetting),
a single exploratory episode at `t = 0` traps the agent at `true` forever, giving return `0`
over all `N` episodes versus return `N` for staying in `false` — regret `N`, not constant! -/
def trapDynamics (s a : Bool) : Bool :=
  if s then true else a

def trapReward (s a : Bool) : ℝ :=
  if s then 0 else if a then 0 else 1

/-- Endogenous state after `t` episodes if episode `0` explores (`a = true`) from `false`
and all subsequent episodes pick any actions `a_t`. -/
def trappedState (act : ℕ → Bool) : ℕ → Bool
  | 0 => false
  | t + 1 => trapDynamics (trappedState act t) (act t)

lemma trapped_forever (act : ℕ → Bool) (h0 : act 0 = true) :
    ∀ t ≥ 1, trappedState act t = true := by
  intro t ht
  induction t with
  | zero => omega
  | succ k ih =>
    by_cases hk : k = 0
    · subst hk
      simp [trappedState, trapDynamics, h0]
    · have hk1 : k ≥ 1 := by omega
      simp [trappedState, trapDynamics, ih hk1]

/-- With endogenous (non-resetting) start states, exploring once at `t = 0` yields total return `0`
over all `N` episodes, whereas staying in `false` yields total return `N` (regret `= N`). -/
theorem endogenous_start_linear_regret (act : ℕ → Bool) (h0 : act 0 = true) (N : ℕ) :
    (∑ t ∈ Finset.range N, trapReward (trappedState act t) (act t)) = 0 ∧
    (∑ t ∈ Finset.range N, trapReward (trappedState (fun _ => false) t) false) = (N : ℝ) := by
  constructor
  · refine Finset.sum_eq_zero fun t _ => ?_
    by_cases ht : t = 0
    · subst ht
      simp [trappedState, trapReward, h0]
    · rw [trapped_forever act h0 t (by omega)]
      simp [trapReward]
  · have hsafe : ∀ t, trappedState (fun _ => false) t = false := by
      intro t
      induction t with
      | zero => rfl
      | succ k ih => simp [trappedState, trapDynamics, ih]
    simp [hsafe, trapReward]

end SessionTheoryCounterexamples

#print axioms SessionTheoryCounterexamples.unconstrained_mdp_no_maximizer
#print axioms SessionTheoryCounterexamples.unconstrained_bandit_unbounded_optimistic
#print axioms SessionTheoryCounterexamples.thompson_exceeds_d_Delta_world
#print axioms SessionTheoryCounterexamples.thompson_approaches_two_d_Delta_world
#print axioms SessionTheoryCounterexamples.linear_dynamics_nonlinear_QStar
#print axioms SessionTheoryCounterexamples.endogenous_start_linear_regret
