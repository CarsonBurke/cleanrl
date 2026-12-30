import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Audit of 508's precision-room KKT rule, per-row water-filling, and factored-writer traps (`b57a1f8c`):
1. `scalar_508_kkt_waterfilling_exact`: Exact global optimality of the zero-rate thresholded
   water-filling step on `L(j) = h^2 / j + (ν - ℓ) * j` over `j ∈ [1, jbar]`:
   keep `jbar` when worth `h^2/jbar^2 + ℓ ≥ ν` (or `ℓ ≥ ν`), drop to `1` when `h^2 + ℓ ≤ ν`,
   and take interior `j*` with `h^2/(j*)^2 + ℓ = ν` otherwise.
2. `net_future_worth_fixes_507_trap`: In 508's KKT backward recursion `M_t = V_t + G_t Λ_{t+1} G_tᵀ`,
   a direction whose later worth `m_next ≤ ν_next` has `Λ_{t+1} = max(m_next - ν_next, 0) = 0`,
   sending ZERO future worth back to step `t` (preventing 507's wasted-slot trap!).
3. `factored_W_stuck_where_J_descends`: Exact `2 × 2` witness (`f(Δ) = 1/(1+Δ_1) + 4/(1+Δ_2)`,
   `Δ_1 + Δ_2 ≤ 1`): at `W = diag(1, 0)`, the Lagrangian `W`-gradient is IDENTICALLY ZERO
   (strict saddle!), while `f(1, 0) = 9/2 > 3 = f(0, 1)` and `Δ(t) = (1 - t, t)` strictly
   descends immediately for all `t ∈ (0, 1]` (slope `-15/4 < 0`).
4. `parallel_sum_nonconcave_in_W`: Even in 1D, `g(w) = (1 + w^2)/(2 + w^2)` is STRICTLY CONVEX
   near `w = 0` (`(g(1/2) + g(-1/2))/2 = 5/9 > 1/2 = g(0)`), breaking concavity of the multi-step
   constraint in factored `W`, whereas `φ(1 + Δ) = (1 + Δ)/(2 + Δ)` IS strictly concave in `Δ`
   (`(φ(1) + φ(2))/2 = 7/12 < 3/5 = φ(3/2)`).
5. `convex_J_exact_writer_realization`: Any diagonal `Δ_i = w_i^2 ≥ 0` realizes `J_i = P_i + w_i^2`
   and room `∑ X_i Δ_i` using only the active subset `{i | Δ_i > 0}` (zero terms drop out cleanly).
-/

namespace PrecisionRoomRuleAudit
open Finset
noncomputable section

/-- 1. Exact global optimality of 508's zero-rate water-filling step on `[1, jbar]`:
For `L(j) = h^2 / j + (ν - ℓ) * j` (`1 ≤ jbar`, `0 < ν`):
- (a) Upper boundary (`h^2 / jbar^2 + ℓ ≥ ν`, including `ℓ ≥ ν`): `j* = jbar` minimizes `L`.
- (b) Lower boundary (`h^2 + ℓ ≤ ν`): `j* = 1` minimizes `L`.
- (c) Interior (`s ∈ [1, jbar]` with `h^2 / s^2 + ℓ = ν`): `j* = s` minimizes `L`. -/
theorem scalar_508_kkt_waterfilling_exact
    (h ℓ ν jbar j s : ℝ) (hjbar : 1 ≤ jbar) (hj1 : 1 ≤ j) (hj2 : j ≤ jbar)
    (hs1 : 1 ≤ s) :
    let L (x : ℝ) : ℝ := h ^ 2 / x + (ν - ℓ) * x
    -- (a) Keep all available precision when worth at ceiling ≥ ν
    ((ν ≤ h ^ 2 / jbar ^ 2 + ℓ) → L jbar ≤ L j) ∧
    -- (b) Drop completely to prior precision 1 when worth at prior ≤ ν
    ((h ^ 2 + ℓ ≤ ν) → L 1 ≤ L j) ∧
    -- (c) Exact interior water-filling when h^2 / s^2 + ℓ = ν
    ((h ^ 2 / s ^ 2 + ℓ = ν) → L s ≤ L j) := by
  dsimp
  have hjpos : 0 < j := by linarith
  have hjbpos : 0 < jbar := by linarith
  have hspos : 0 < s := by linarith
  refine ⟨?_, ?_, ?_⟩
  · intro hhi
    -- L j - L jbar = (jbar - j) * (h^2 / (j * jbar) - (ν - ℓ))
    have hdiff : h ^ 2 / j + (ν - ℓ) * j - (h ^ 2 / jbar + (ν - ℓ) * jbar) =
        (jbar - j) * (h ^ 2 / (j * jbar) - (ν - ℓ)) := by
      field_simp; ring
    have hcomp : h ^ 2 / jbar ^ 2 ≤ h ^ 2 / (j * jbar) := by
      have hden : j * jbar ≤ jbar ^ 2 := by nlinarith
      exact div_le_div_of_nonneg_left (sq_nonneg h) (by positivity) hden
    have hfac : 0 ≤ h ^ 2 / (j * jbar) - (ν - ℓ) := by linarith
    have hge : 0 ≤ (jbar - j) * (h ^ 2 / (j * jbar) - (ν - ℓ)) :=
      mul_nonneg (by linarith) hfac
    linarith
  · intro hlo
    have hdiff : h ^ 2 / j + (ν - ℓ) * j - (h ^ 2 / 1 + (ν - ℓ) * 1) =
        (j - 1) * ((ν - ℓ) - h ^ 2 / j) := by
      field_simp; ring
    have hcomp : h ^ 2 / j ≤ h ^ 2 := by
      have := div_le_div_of_nonneg_left (sq_nonneg h) (by norm_num : (0 : ℝ) < 1) hj1
      simpa using this
    have hfac : 0 ≤ (ν - ℓ) - h ^ 2 / j := by linarith
    have hge : 0 ≤ (j - 1) * ((ν - ℓ) - h ^ 2 / j) := mul_nonneg (by linarith) hfac
    linarith
  · intro heq
    have hν : ν - ℓ = h ^ 2 / s ^ 2 := by linarith
    rw [hν]
    have hdiff : h ^ 2 / j + h ^ 2 / s ^ 2 * j - (h ^ 2 / s + h ^ 2 / s ^ 2 * s) =
        h ^ 2 * (j - s) ^ 2 / (j * s ^ 2) := by
      field_simp; ring
    have hnonneg : 0 ≤ h ^ 2 * (j - s) ^ 2 / (j * s ^ 2) := by positivity
    linarith

/-- 2. Net-of-room future multiplier `Λ_{t+1} = max(m_next - ν_next, 0)` fixes 507's trap:
When a direction's step-2 worth `m_next ≤ ν_next`, `Λ_{t+1} = 0`, so `G * Λ_{t+1} * G = 0`
sends zero future worth back to step `t` (unlike raw `m_next > 0`). -/
theorem net_future_worth_fixes_507_trap (m_next ν_next G : ℝ) (hle : m_next ≤ ν_next) :
    let Λ_next := max (m_next - ν_next) 0
    Λ_next = 0 ∧ G * Λ_next * G = 0 := by
  dsimp
  have h0 : m_next - ν_next ≤ 0 := by linarith
  rw [max_eq_right h0]
  exact ⟨rfl, by ring⟩

/-- 3. Factored `W` gets stuck at a zero-gradient saddle where convex `J` (`Δ`) descends immediately:
`f(Δ_1, Δ_2) = 1/(1 + Δ_1) + 4/(1 + Δ_2)` on `Δ_1 + Δ_2 ≤ 1`.
At `W = (1, 0)` (`Δ = (1, 0)`), Lagrange multiplier `ν = 1/4`:
- Both `W`-Lagrangian partial derivatives are IDENTICALLY ZERO (`2 * W_i * (∂f/∂Δ_i + ν) = 0`).
- Yet `f(1, 0) = 9/2 > 3 = f(0, 1)`, and moving `Δ(t) = (1 - t, t)` strictly lowers `f` for
  EVERY `t ∈ (0, 1]` (initial slope `-15/4 < 0`). -/
theorem factored_W_stuck_where_J_descends (t : ℝ) (ht0 : 0 < t) (ht1 : t ≤ 1) :
    let f (d1 d2 : ℝ) : ℝ := 1 / (1 + d1) + 4 / (1 + d2)
    let df1 : ℝ := -(1 / (1 + 1) ^ 2)
    let df2 : ℝ := -(4 / (1 + 0) ^ 2)
    let ν : ℝ := 1 / 4
    -- Zero W-gradient at W = (1, 0)
    (2 * (1 : ℝ) * (df1 + ν) = 0 ∧ 2 * (0 : ℝ) * (df2 + ν) = 0) ∧
    -- Strict suboptimality of (1, 0) vs (0, 1)
    (f 1 0 = 9 / 2 ∧ f 0 1 = 3 ∧ f 0 1 < f 1 0) ∧
    -- Immediate negative slope (-15/4) and strict descent in Δ(t) = (1 - t, t) for all t ∈ (0, 1]
    ((df2 - df1) = -(15 / 4) ∧ f (1 - t) t < f 1 0) := by
  dsimp
  refine ⟨⟨by norm_num, by norm_num⟩, ⟨by norm_num, by norm_num, by norm_num⟩, by norm_num, ?_⟩
  have h1 : 0 < 2 - t := by linarith
  have h2 : 0 < 1 + t := by linarith
  have hdiff : (1 / (1 + 1) + 4 / (1 + 0) : ℝ) - (1 / (1 + (1 - t)) + 4 / (1 + t)) =
      t * (15 - 9 * t) / (2 * (2 - t) * (1 + t)) := by
    field_simp; ring
  have hpos : 0 < t * (15 - 9 * t) / (2 * (2 - t) * (1 + t)) := by
    have hnum : 0 < t * (15 - 9 * t) := by nlinarith
    have hden : 0 < 2 * (2 - t) * (1 + t) := by positivity
    exact div_pos hnum hden
  linarith

/-- 4. Parallel sum `φ(1 + Δ) = (1 + Δ)/(2 + Δ)` is strictly concave in `Δ`, yet `g(w) = φ(1 + w^2)`
is STRICTLY CONVEX near `w = 0`, making multi-step factored constraints non-convex in `W`! -/
theorem parallel_sum_nonconcave_in_W :
    let φ (x : ℝ) : ℝ := x / (1 + x)
    let g (w : ℝ) : ℝ := φ (1 + w ^ 2)
    -- Strict convexity of g in w near 0: midpoint average exceeds g(0)
    g 0 < (1 / 2 : ℝ) * (g (1 / 2) + g (-(1 / 2))) ∧
    -- Strict concavity of φ in Δ: midpoint average lies below φ(midpoint)
    (1 / 2 : ℝ) * (φ 1 + φ 2) < φ (3 / 2) := by
  dsimp
  norm_num

/-- 5. Exact active-subspace realization:
Dropping zero-increment directions (`Δ_i = 0`) leaves room `∑ X_i Δ_i` unchanged, so only
`k_eff = #{i | Δ_i > 0}` noisy memory channels `z_i = w_i b_i + η_i` need to be carried. -/
theorem convex_J_exact_writer_realization
    {D : Type*} [Fintype D] [DecidableEq D]
    (X Δ : D → ℝ) (hΔ : ∀ i, 0 ≤ Δ i) :
    ∑ i : D, X i * Δ i = ∑ i ∈ univ.filter (fun i => 0 < Δ i), X i * Δ i := by
  symm
  refine sum_subset (filter_subset _ _) ?_
  intro i _ hi
  have hle : Δ i ≤ 0 := by
    by_contra h
    exact hi (mem_filter.mpr ⟨mem_univ i, lt_of_not_ge h⟩)
  have heq : Δ i = 0 := le_antisymm hle (hΔ i)
  rw [heq, mul_zero]

end
end PrecisionRoomRuleAudit

#print axioms PrecisionRoomRuleAudit.scalar_508_kkt_waterfilling_exact
#print axioms PrecisionRoomRuleAudit.net_future_worth_fixes_507_trap
#print axioms PrecisionRoomRuleAudit.factored_W_stuck_where_J_descends
#print axioms PrecisionRoomRuleAudit.parallel_sum_nonconcave_in_W
#print axioms PrecisionRoomRuleAudit.convex_J_exact_writer_realization
