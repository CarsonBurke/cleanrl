import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Audit of Astra's convex ALP-in-one-scalar objective
  `J(Q) = mean(Q) + mean(h) * max_i (TQ_i - Q_i)`
on belief space, untried acts, and small-memory drops:
1. Soundness of the ceiling `U = Q + h*b(Q) ≥ TU`.
2. Sample-max lucky-find distortion: `J_hat(q) = q + h * max 0 (Y_max - q)` (`h ≥ 2`) has
   unique minimizer `q = Y_max`, inflating Q by `Y_max - E[Y]` (never shrinking with `n`).
3. Signed OLS regression weights break convexity of `TQ`, whereas nonnegative weights preserve it.
4. Untried acts with free weights are pushed `≤ q_lived` (never high; cold start unchanged);
   shared convex-hull features inherit `U ≥ Q*`.
5. Small-memory drops: 463's per-world write operator `T_B` is strictly non-convex, and 463's
   Lloyd trap (`0.73 < 0.776`) has exact zero Bellman residual under `J` on its lived rows.
-/

namespace ConvexCeilingAudit
open Finset
noncomputable section

/-- 1. Soundness of the ceiling `U = Q + h * b`:
If `r + Q_next - Q ≤ b` and `h_next = h - 1`, then `r + (Q_next + h_next * b) ≤ Q + h * b`. -/
theorem alp_ceiling_soundness (Q Q_next r h b : ℝ)
    (hres : r + Q_next - Q ≤ b) :
    r + (Q_next + (h - 1) * b) ≤ Q + h * b := by
  linarith

/-- 2. Sample-max distortion on `J_hat(q) = q + h * max 0 (Y_max - q)` (`h ≥ 2`):
The unique global minimizer is `q = Y_max` (`J_hat(Y_max) = Y_max < J_hat(q)` for all `q ≠ Y_max`),
so one-sample belief landings inflate `Q` to the luckiest find `Y_max`. -/
theorem sample_max_minimizer_equals_ymax (h Y_max q : ℝ) (hh : 2 ≤ h) :
    let Jhat : ℝ → ℝ := fun x => x + h * max 0 (Y_max - x)
    Jhat Y_max = Y_max ∧ Jhat Y_max ≤ Jhat q ∧ (q ≠ Y_max → Jhat Y_max < Jhat q) := by
  dsimp
  have h0 : Y_max + h * max 0 (Y_max - Y_max) = Y_max := by simp
  rw [h0]
  rcases lt_trichotomy q Y_max with hlt | heq | hgt
  · have hm : max 0 (Y_max - q) = Y_max - q := max_eq_right (by linarith)
    rw [hm]
    refine ⟨rfl, by nlinarith, fun _ => by nlinarith⟩
  · subst heq
    have hm : max (0 : ℝ) (q - q) = 0 := by simp
    rw [hm]
    exact ⟨rfl, by linarith, fun hne => absurd rfl hne⟩
  · have hm : max 0 (Y_max - q) = 0 := max_eq_left (by linarith)
    rw [hm]
    refine ⟨rfl, by linarith, fun _ => by linarith⟩

/-- 3a. Nonnegative regression weights preserve convexity of `max` backups:
If `w_j ≥ 0` and each `f_j` is midpoint-convex, then `∑ w_j f_j` is midpoint-convex. -/
theorem nonneg_weights_preserve_convexity {ι : Type*} (s : Finset ι)
    (w f1 f2 fmid : ι → ℝ)
    (hw : ∀ j ∈ s, 0 ≤ w j)
    (hconv : ∀ j ∈ s, fmid j ≤ (f1 j + f2 j) / 2) :
    ∑ j ∈ s, w j * fmid j ≤ ((∑ j ∈ s, w j * f1 j) + (∑ j ∈ s, w j * f2 j)) / 2 := by
  have hpt : ∀ j ∈ s, w j * fmid j ≤ w j * ((f1 j + f2 j) / 2) :=
    fun j hj => mul_le_mul_of_nonneg_left (hconv j hj) (hw j hj)
  have hsum := sum_le_sum hpt
  have hrhs : ∑ j ∈ s, w j * ((f1 j + f2 j) / 2) =
      ((∑ j ∈ s, w j * f1 j) + (∑ j ∈ s, w j * f2 j)) / 2 := by
    have h1 : ∑ j ∈ s, w j * ((f1 j + f2 j) / 2) =
        (1 / 2) * ∑ j ∈ s, (w j * f1 j + w j * f2 j) := by
      rw [mul_sum]
      refine sum_congr rfl (fun j _ => by ring)
    rw [h1, sum_add_distrib]
    ring
  linarith

/-- 3b. Signed OLS weight (`w = -1`) strictly breaks convexity of `max`:
At `Q1 = (0, 2)`, `Q2 = (2, 0)`, midpoint `Qbar = (1, 1)`, `-max` gives
`-1 > -2 = (-2 + -2)/2`. -/
theorem signed_ols_breaks_convexity :
    let f1 : ℝ := -(max 0 2)
    let f2 : ℝ := -(max 2 0)
    let fmid : ℝ := -(max 1 1)
    (f1 + f2) / 2 < fmid := by
  dsimp
  norm_num

/-- 4a. Untried act with a free value `q_un` at a lived landing:
Lowering `q_un` arbitrarily far below `q_lived` leaves `max q_lived q_un = q_lived` unchanged,
while raising `q_un` above `q_lived` strictly increases `max q_lived q_un` (hence `J`).
Thus `J` never pushes untried free acts up, and `U(a_un)` can sit arbitrarily below `Q*(a_un)`. -/
theorem untried_act_pushed_down (q_lived q_un : ℝ) :
    (q_un ≤ q_lived → max q_lived q_un = q_lived) ∧
    (q_lived < q_un → q_lived < max q_lived q_un) := by
  exact ⟨fun h => max_eq_left h, fun h => by rw [max_eq_right (le_of_lt h)]; exact h⟩

/-- 4b. Shared convex-hull ceiling validity:
If `Q(a_un) = ∑ λ_i Q_i` and `Q*(a_un) = ∑ λ_i Q*_i` with `λ_i ≥ 0, ∑ λ_i = 1`
and common steps-left `h`, then `Q_i + h*b ≥ Q*_i` on lived rows implies
`Q(a_un) + h*b ≥ Q*(a_un)`. -/
theorem shared_convex_hull_ceiling_valid {ι : Type*} (s : Finset ι)
    (lam Q Qstar : ι → ℝ) (h b : ℝ)
    (hlam : ∀ i ∈ s, 0 ≤ lam i)
    (hsum : ∑ i ∈ s, lam i = 1)
    (hceil : ∀ i ∈ s, Qstar i ≤ Q i + h * b) :
    ∑ i ∈ s, lam i * Qstar i ≤ (∑ i ∈ s, lam i * Q i) + h * b := by
  have h1 := sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (hceil i hi) (hlam i hi))
  have hrhs : ∑ i ∈ s, lam i * (Q i + h * b) = (∑ i ∈ s, lam i * Q i) + h * b := by
    have hsp : ∑ i ∈ s, lam i * (Q i + h * b) = ∑ i ∈ s, (lam i * Q i + (h * b) * lam i) :=
      sum_congr rfl (fun i _ => by ring)
    rw [hsp, sum_add_distrib, ← mul_sum, hsum, mul_one]
  linarith

/-- 5a. 463's per-world write operator `T_B` is strictly NON-CONVEX in `V`:
2 worlds `ω ∈ {0, 1}`, `b_pre = (1/2, 1/2)`, 2 candidate writes `β1, β2`:
- `V1`: `β1 = (6, 0)` (avg 3), `β2 = (0, 4)` (avg 2) -> picks `β1`, so `(T_B V1)(1) = 0`.
- `V2`: `β1 = (0, 4)` (avg 2), `β2 = (6, 0)` (avg 3) -> picks `β2`, so `(T_B V2)(1) = 0`.
- Midpoint `Vbar = (V1 + V2)/2`: both `β1, β2` equal `(3, 2)` (avg 2.5), so
  `(T_B Vbar)(1) = 2 > 0 = ((T_B V1)(1) + (T_B V2)(1)) / 2`! -/
theorem scheme_i_operator_nonconvex :
    let v1_b1_0 : ℝ := 6; let v1_b1_1 : ℝ := 0
    let v1_b2_0 : ℝ := 0; let v1_b2_1 : ℝ := 4
    let v2_b1_0 : ℝ := 0; let v2_b1_1 : ℝ := 4
    let v2_b2_0 : ℝ := 6; let v2_b2_1 : ℝ := 0
    -- Weighted averages under b_pre = (1/2, 1/2)
    (v1_b2_0 + v1_b2_1) / 2 < (v1_b1_0 + v1_b1_1) / 2 ∧
    (v2_b1_0 + v2_b1_1) / 2 < (v2_b2_0 + v2_b2_1) / 2 ∧
    -- Chosen ω=1 entries at V1 and V2 are both 0, while midpoint gives 2 > 0
    (v1_b1_1 + v2_b2_1) / 2 < (v1_b1_1 + v2_b1_1) / 2 ∧
    (v1_b1_1 + v2_b2_1) / 2 < (v1_b2_1 + v2_b2_1) / 2 := by
  dsimp
  norm_num

/-- 5b. 463's Lloyd trap persists under `J`:
On the lived rows of `π_bad` (`{0}` with `β0 = 0`, `{1, 2}` with `β1 = 0.70`),
`Q_bad` achieves EXACT ZERO Bellman residual at both codes and all 3 write rows
(`b(Q_bad) = 0`), attaining `J(Q_bad) = 0.73` against optimal 1-bit `0.776`. -/
theorem lloyd_trap_zero_residual_under_J :
    let am : ℝ := 68 / 100
    let beta0 : ℝ := 0
    let beta1 : ℝ := 7 / 10
    -- Exact code values under π_bad
    let V0 := max (1 - beta0) (max am beta0)
    let V1 := max (1 - beta1) (max am beta1)
    -- Write values under V_bad(·; code0) = (1, 0), V_bad(·; code1) = (0, 1)
    let W_y0 := max (1 - (0 : ℝ)) 0
    let W_y1 := max (1 - (55 / 100 : ℝ)) (55 / 100)
    let W_y2 := max (1 - (1 : ℝ)) 1
    -- All Bellman residuals are identically 0, and mean pay is 0.73 < 0.776
    V0 = 1 ∧ V1 = 7 / 10 ∧
    W_y0 - 1 = 0 ∧ W_y1 - 55 / 100 = 0 ∧ W_y2 - 1 = 0 ∧
    (1 / 10 : ℝ) * W_y0 + (6 / 10) * W_y1 + (3 / 10) * W_y2 = 73 / 100 ∧
    (73 / 100 : ℝ) < 776 / 1000 := by
  dsimp
  norm_num

end
end ConvexCeilingAudit

#print axioms ConvexCeilingAudit.alp_ceiling_soundness
#print axioms ConvexCeilingAudit.sample_max_minimizer_equals_ymax
#print axioms ConvexCeilingAudit.nonneg_weights_preserve_convexity
#print axioms ConvexCeilingAudit.signed_ols_breaks_convexity
#print axioms ConvexCeilingAudit.untried_act_pushed_down
#print axioms ConvexCeilingAudit.shared_convex_hull_ceiling_valid
#print axioms ConvexCeilingAudit.scheme_i_operator_nonconvex
#print axioms ConvexCeilingAudit.lloyd_trap_zero_residual_under_J
