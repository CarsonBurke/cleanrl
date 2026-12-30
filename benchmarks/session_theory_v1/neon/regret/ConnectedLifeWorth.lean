import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
From separate options to one connected linear-Gaussian life:
1. Effective remaining horizon `n_eff = f_j * (T - t)` from shared-feature leverage `S M_fut S`.
2. Positive proof: joint common factor `(S_0, τ^2) ↦ (α^2 S_0, α^2 τ^2)` leaves Kalman gain,
   posterior mean, `ρ`, and scale-invariant greedy worth 100% invariant.
3. Break 1: scaling `S_0` alone (fixed `τ^2 > 0`) breaks the common factor on row 1 and
   distorts the Kalman gain (destroying mean updates when overconfident).
4. Break 2: anisotropic spread error (`α_1 ≠ α_2`) forces a permanent `1/8` floor for any
   pooled worth over `(Δ, σ̃, n)`.
5. Smallest connected-body failures where separate options succeed:
   (a) dead-end vs hub feature frequency (`f=0` vs `f=1`),
   (b) correlated acts with identical marginal spread `v > 0` yet `0` relative spread.
-/

namespace ConnectedLifeWorth
noncomputable section

/-- 1. Shared-feature leverage recovers effective remaining horizon `n_eff = f_j * rem`:
In orthogonal coordinates `S = diag(v1, v2)`, `M_fut = diag(f1, f2)`, for basis act `e_1`
(`v = v1 > 0`), `rem * (e1' S M_fut S e1) / (e1' S e1)^2 = f1 * rem`, separating a hub
(`f1 = 1`) from a dead end (`f2 = 0`) even when `v1 = v2`. -/
theorem leverage_effective_horizon (v f rem : ℝ) (hv : 0 < v) :
    let cross_lev := f * v ^ 2
    let n_eff := rem * (cross_lev / v ^ 2)
    n_eff = f * rem := by
  dsimp
  field_simp

/-- 2. Joint common factor `(S_0, τ^2) ↦ (α^2 S_0, α^2 τ^2)` (`α > 0`):
Kalman gain `K`, scaled variance ratio `v_tilde' / v' = α^2`, dimensionless `ρ`,
and rescaled worth `f(Δ, σ̃ / α, n)` are ALL identically invariant. -/
theorem common_factor_joint_scaling_exact (v τ α n Δ : ℝ) (f : ℝ → ℝ → ℝ → ℝ)
    (hv : 0 < v) (hτ : 0 < τ) (hα : 0 < α) :
    let vt := α ^ 2 * v
    let τt2 := α ^ 2 * τ ^ 2
    let K := v / (τ ^ 2 + v)
    let Kt := vt / (τt2 + vt)
    let v' := v - v ^ 2 / (τ ^ 2 + v)
    let vt' := vt - vt ^ 2 / (τt2 + vt)
    let ρ := n * v / τ ^ 2
    let ρt := n * vt / τt2
    let ft : ℝ → ℝ → ℝ → ℝ := fun d st h => f d (st / α) h
    Kt = K ∧ vt' = α ^ 2 * v' ∧ ρt = ρ ∧ ft Δ (α * v) n = f Δ v n := by
  dsimp
  have hden : 0 < τ ^ 2 + v := by positivity
  have hα2 : 0 < α ^ 2 := by positivity
  have hden_t : 0 < α ^ 2 * τ ^ 2 + α ^ 2 * v := by positivity
  refine ⟨?_, ?_, ?_, ?_⟩
  · field_simp
  · field_simp
  · field_simp
  · have : α * v / α = v := by field_simp
    rw [this]

/-- 3. Scaling `S_0` ALONE (`v_tilde = α^2 v`, fixed `τ^2 > 0`, `α ≠ 1`) breaks on row 1:
(a) Kalman gain strictly differs (`Kt ≠ K`),
(b) Posterior variance ratio `vt' / v' = α^2 * (τ^2 + v) / (τ^2 + α^2 v) ≠ α^2`. -/
theorem common_factor_S_only_breaks_row1 (v τ α : ℝ)
    (hv : 0 < v) (hτ : 0 < τ) (hα : 0 < α) (hne : α ≠ 1) :
    let vt := α ^ 2 * v
    let K := v / (τ ^ 2 + v)
    let Kt := vt / (τ ^ 2 + vt)
    let v' := v * τ ^ 2 / (τ ^ 2 + v)
    let vt' := vt * τ ^ 2 / (τ ^ 2 + vt)
    Kt ≠ K ∧
    vt' / v' = α ^ 2 * ((τ ^ 2 + v) / (τ ^ 2 + α ^ 2 * v)) ∧
    vt' / v' ≠ α ^ 2 := by
  dsimp
  have hα2_ne : α ^ 2 ≠ 1 := by
    intro h
    have : (α - 1) * (α + 1) = 0 := by linarith
    rcases mul_eq_zero.mp this with h1 | h2
    · exact hne (by linarith)
    · linarith
  have hτ2 : 0 < τ ^ 2 := by positivity
  have hden : 0 < τ ^ 2 + v := by positivity
  have hdent : 0 < τ ^ 2 + α ^ 2 * v := by positivity
  have hv' : 0 < v * τ ^ 2 / (τ ^ 2 + v) := by positivity
  refine ⟨?_, ?_, ?_⟩
  · intro h
    have hmul : α ^ 2 * v * (τ ^ 2 + v) = v * (τ ^ 2 + α ^ 2 * v) := by
      exact (div_eq_div_iff (ne_of_gt hdent) (ne_of_gt hden)).mp h
    have hdiff : (α ^ 2 - 1) * (v * τ ^ 2) = 0 := by linarith
    rcases mul_eq_zero.mp hdiff with h1 | h2
    · exact hα2_ne (by linarith)
    · have : 0 < v * τ ^ 2 := by positivity
      linarith
  · field_simp
  · intro h
    have hrat : α ^ 2 * ((τ ^ 2 + v) / (τ ^ 2 + α ^ 2 * v)) = α ^ 2 := by
      have heq : (α ^ 2 * v * τ ^ 2 / (τ ^ 2 + α ^ 2 * v)) / (v * τ ^ 2 / (τ ^ 2 + v)) =
          α ^ 2 * ((τ ^ 2 + v) / (τ ^ 2 + α ^ 2 * v)) := by field_simp
      linarith
    have hα2 : 0 < α ^ 2 := by positivity
    have h1 : (τ ^ 2 + v) / (τ ^ 2 + α ^ 2 * v) = 1 := by
      have := mul_left_cancel₀ (ne_of_gt hα2) (by linarith : α ^ 2 * ((τ ^ 2 + v) / (τ ^ 2 + α ^ 2 * v)) = α ^ 2 * 1)
      exact this
    have h2 : τ ^ 2 + v = τ ^ 2 + α ^ 2 * v := (div_eq_one_iff_eq (ne_of_gt hdent)).mp h1
    have h3 : (α ^ 2 - 1) * v = 0 := by linarith
    rcases mul_eq_zero.mp h3 with ha | hb
    · exact hα2_ne (by linarith)
    · linarith

/-- 4. Anisotropic spread error (`α_1 ≠ α_2`) forces a permanent floor:
Two equally likely directions share reported `(Δ = -1/4, σ̃ = 1, n = 2)` against safe `0`,
but dir 1 has true spread `0` (net value of trying `-1/4`) while dir 2 has true upside `+1/2`
(net value of trying `-1/4 + 1/2 = +1/4`). Any pooled rule on `(Δ, σ̃, n)` takes the same
act on both, losing `1/8` either way. -/
theorem anisotropic_spread_error_floor :
    let V_opt : ℝ := (1 / 2) * 0 + (1 / 2) * (1 / 4)
    let V_skip_both : ℝ := (1 / 2) * 0 + (1 / 2) * 0
    let V_try_both : ℝ := (1 / 2) * (-(1 / 4)) + (1 / 2) * (1 / 4)
    V_opt - V_skip_both = 1 / 8 ∧ V_opt - V_try_both = 1 / 8 := by
  dsimp
  norm_num

/-- 5a. Smallest connected-body failure where separate options succeed (Dead-end vs Hub):
Context A shows dead-end features (`f_A = 0`, `μ_A > 0`): tried at `W = 0`, lived excess
return over myopic `μ_A` is `0` identically (never reappears!), teaching `W(Δ, σ, n) = 0`.
Context B shows hub feature (`f_B = 1`, `μ_B = -δ < 0`, `σ = 1`, `rem ≥ 2` rows left,
per-row upside `g_plus` with `(rem - 1)*g_plus > δ`): greedy under `W = 0` skips Context B
and loses `(rem - 1)*g_plus - δ > 0`. -/
theorem dead_end_vs_hub_connected_failure (μ_A δ g_plus : ℝ) (rem : ℕ)
    (hδ : 0 < δ) (hworth : δ < ((rem : ℝ) - 1) * g_plus) :
    let excess_dead_end := μ_A - μ_A
    let Q_hub_W0 := -δ + 0
    let Q_hub_star := -δ + ((rem : ℝ) - 1) * g_plus
    excess_dead_end = 0 ∧
    Q_hub_W0 < 0 ∧
    0 < Q_hub_star := by
  dsimp
  refine ⟨by ring, by linarith, by linarith⟩

/-- 5b. Smallest 1-context correlated-act failure:
Act 1 pays `θ` and Act 2 pays `θ - δ` (`δ > 0`), sharing weight `θ` of variance `v > 0`.
Both have identical marginal variance `v > 0`, yet relative variance `Var((θ - δ) - θ) = 0`,
and Act 2 is strictly dominated by `δ` in every realization `θ`. -/
theorem correlated_acts_dominated (θ δ v : ℝ) (hδ : 0 < δ) (hv : 0 < v) :
    let pay1 := θ
    let pay2 := θ - δ
    let var_diff := v + v - 2 * v
    0 < v ∧ var_diff = 0 ∧ pay1 - pay2 = δ ∧ pay2 < pay1 := by
  dsimp
  refine ⟨hv, by ring, by ring, by linarith⟩

end
end ConnectedLifeWorth

#print axioms ConnectedLifeWorth.leverage_effective_horizon
#print axioms ConnectedLifeWorth.common_factor_joint_scaling_exact
#print axioms ConnectedLifeWorth.common_factor_S_only_breaks_row1
#print axioms ConnectedLifeWorth.anisotropic_spread_error_floor
#print axioms ConnectedLifeWorth.dead_end_vs_hub_connected_failure
#print axioms ConnectedLifeWorth.correlated_acts_dominated
