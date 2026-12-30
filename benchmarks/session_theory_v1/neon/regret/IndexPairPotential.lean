import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# A symmetric potential for two posterior masses

Item 311. For positive masses x and y use x g(y/x). The supporting
line bounds its expectation after a posterior update. When the larger
index is held and the smaller is omitted, the two possible likelihood
factors give a quantitative decrease. All logarithms are natural.
-/

namespace IndexPairPotential
noncomputable section
open Real Set

def g (z : ℝ) : ℝ := if z ≤ 1 then z * (2 - log z) else 2 + log z

def slope (z : ℝ) : ℝ := if z ≤ 1 then 1 - log z else 1 / z

/-- Decrease per unit of smaller mass at a tie. -/
def h (ρ : ℝ) : ℝ := (2 * ρ - log (1 + ρ) + (1 - ρ) * log (1 - ρ)) / 2

theorem g_of_le_one {z : ℝ} (hz : z ≤ 1) : g z = z * (2 - log z) := by simp [g, hz]

@[simp] theorem g_one : g 1 = 2 := by simp [g]

theorem g_of_one_le {z : ℝ} (hz : 1 ≤ z) : g z = 2 + log z := by
  rcases hz.eq_or_lt with rfl | hz
  · simp
  simp [g, hz.not_ge]

theorem g_symm {z : ℝ} (hz : 0 < z) : g z = z * g (1 / z) := by
  rcases le_total z 1 with h | h
  · have hi : 1 ≤ 1 / z := (le_div_iff₀ hz).mpr (by simpa)
    rw [g_of_le_one h, g_of_one_le hi, one_div, log_inv]
    ring
  have hi : 1 / z ≤ 1 := (div_le_iff₀ hz).mpr (by simpa)
  rw [g_of_one_le h, g_of_le_one hi, one_div, log_inv]
  field_simp
  ring

theorem g_ratio_symm {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    x * g (y / x) = y * g (x / y) := by
  rw [g_symm (div_pos hy hx), one_div, inv_div, ← mul_assoc, mul_div_cancel₀ _ hx.ne']

theorem g_nonneg {z : ℝ} (hz : 0 < z) : 0 ≤ g z := by
  rcases le_total z 1 with h | h
  · rw [g_of_le_one h]
    exact mul_nonneg hz.le (by linarith [log_nonpos hz.le h])
  rw [g_of_one_le h]
  linarith [log_nonneg h]

private theorem tangent_left {z x : ℝ} (hz : 0 < z) (hx : 0 < x)
    (hz' : z ≤ 1) (hx' : x ≤ 1) : g x ≤ g z + (1 - log z) * (x - z) := by
  rw [g_of_le_one hx', g_of_le_one hz']
  have b := log_le_sub_one_of_pos (div_pos hz hx)
  rw [log_div hz.ne' hx.ne', le_sub_iff_add_le, le_div_iff₀ hx] at b
  linarith only [b]

private theorem tangent_right {z x : ℝ} (hz : 1 ≤ z) (hx : 1 ≤ x) :
    g x ≤ g z + 1 / z * (x - z) := by
  have hz' := zero_lt_one.trans_le hz
  have hx' := zero_lt_one.trans_le hx
  rw [g_of_one_le hx, g_of_one_le hz, div_mul_eq_mul_div, one_mul,
    sub_div, div_self hz'.ne']
  have b := log_le_sub_one_of_pos (div_pos hx' hz')
  rw [log_div hx'.ne' hz'.ne'] at b
  linarith only [b]

/-- The two branches share the same supporting line at one.
For a crossing pair, join the two bounds there. -/
theorem g_le_tangent {z x : ℝ} (hz : 0 < z) (hx : 0 < x) :
    g x ≤ g z + slope z * (x - z) := by
  unfold slope
  split_ifs with h
  · rcases le_total x 1 with hx' | hx'
    · exact tangent_left hz hx h hx'
    have h₁ := tangent_left hz zero_lt_one h le_rfl
    have h₂ := tangent_right le_rfl hx'
    linarith only [h₁, h₂, mul_nonpos_of_nonpos_of_nonneg (log_nonpos hz.le h)
      (sub_nonneg.mpr hx')]
  have hz' := le_of_not_ge h
  rcases le_total 1 x with hx' | hx'
  · exact tangent_right hz' hx'
  have h₁ := tangent_right hz' le_rfl
  have h₂ := tangent_left zero_lt_one hx le_rfl hx'
  have hi : 1 / z ≤ 1 := (div_le_iff₀ hz).mpr (by simpa)
  rw [log_one] at h₂
  linarith only [h₁, h₂, mul_le_mul_of_nonpos_right hi (sub_nonpos.mpr hx')]

private def remainder (x : ℝ) : ℝ := x * (2 - log x) - log x

private theorem remainder_deriv {x : ℝ} (hx : 0 < x) :
    HasDerivAt remainder (1 - log x - 1 / x) x := by
  have hl := Real.hasDerivAt_log hx.ne'
  unfold remainder
  convert ((hasDerivAt_id' x).mul (hl.const_sub 2)).sub hl using 1
  field_simp
  ring

private theorem remainder_antitone : AntitoneOn remainder (Ioi 0) := by
  apply antitoneOn_of_deriv_nonpos (convex_Ioi 0)
  · exact fun _ hx => (remainder_deriv hx).continuousAt.continuousWithinAt
  · exact fun _ hx =>
      (remainder_deriv (interior_subset hx)).differentiableAt.differentiableWithinAt
  intro x hx
  have hx' : 0 < x := interior_subset hx
  rw [(remainder_deriv hx').deriv]
  have b := log_le_sub_one_of_pos (inv_pos.mpr hx')
  rw [log_inv, ← one_div] at b
  linarith only [b]

private theorem remainder_min (x : ℝ) : g x - log x = remainder (min x 1) := by
  rcases le_total x 1 with hx | hx
  · rw [min_eq_left hx, g_of_le_one hx]
    rfl
  rw [min_eq_right hx, g_of_one_le hx]
  simp [remainder]

/-- A multiplicative increase of the argument increases g by at most
the logarithm of the factor, with equality on the upper branch. -/
theorem g_mul_le {z x : ℝ} (hz : 1 ≤ z) (hx : 0 < x) :
    g (z * x) ≤ g x + log z := by
  have hz' := zero_lt_one.trans_le hz
  have b := remainder_antitone (show min x 1 ∈ Ioi (0 : ℝ) from lt_min hx zero_lt_one)
    (show min (z * x) 1 ∈ Ioi (0 : ℝ) from lt_min (mul_pos hz' hx) zero_lt_one)
    (min_le_min_right 1 (le_mul_of_one_le_left hx.le hz))
  rw [← remainder_min, ← remainder_min, log_mul hz'.ne' hx.ne'] at b
  linarith only [b]

/-- When only the more likely member of the pair is held, the two-outcome
decrease per unit of smaller posterior mass is smallest at a tie. -/
theorem pair_gap {ρ z : ℝ} (hρ : 0 < ρ) (hr : ρ < 1) (hz : 1 ≤ z) :
    h ρ ≤ g z - (g (z * (1 + ρ)) + g (z * (1 - ρ))) / 2 := by
  have hz' := zero_lt_one.trans_le hz
  have hp : 1 ≤ z * (1 + ρ) := by linarith [mul_pos hz' hρ]
  have b := g_mul_le hz (sub_pos.mpr hr)
  rw [g_of_le_one (by linarith : 1 - ρ ≤ 1)] at b
  rw [g_of_one_le hz, g_of_one_le hp,
    log_mul hz'.ne' (show 1 + ρ ≠ 0 by positivity)]
  unfold h
  linarith only [b]

theorem pair_gap_one {ρ : ℝ} (hρ : 0 < ρ) :
    g 1 - (g (1 + ρ) + g (1 - ρ)) / 2 = h ρ := by
  rw [g_one, g_of_one_le (by linarith : 1 ≤ 1 + ρ), g_of_le_one (by linarith : 1 - ρ ≤ 1)]
  unfold h
  ring

/- A quartic lower bound gives a numerical constant for the total bill.
Work with twice the difference to keep the derivatives simple. -/
private def error (x : ℝ) := 2 * h x - x ^ 2 + x ^ 3 / 6 - x ^ 4 / 4

private def first (x : ℝ) :=
  1 - 1 / (1 + x) - log (1 - x) - 2 * x + x ^ 2 / 2 - x ^ 3

private theorem error_deriv {x : ℝ} (hx : x ∈ Ico (0 : ℝ) 1) :
    HasDerivAt error (first x) x := by
  have hp : 1 + x ≠ 0 := by linarith [hx.1]
  have hm : 1 - x ≠ 0 := by linarith [hx.2]
  have i := hasDerivAt_id' x
  have p := i.const_add (1 : ℝ)
  have m := i.const_sub (1 : ℝ)
  have dh := (((i.const_mul 2).sub (p.log hp)).add (m.mul (m.log hm))).div_const 2
  unfold error h first
  convert ((((dh.const_mul 2).sub (i.pow 2)).add ((i.pow 3).div_const 6)).sub
    ((i.pow 4).div_const 4)) using 1
  simp only [Nat.cast_ofNat, Nat.reduceSub, pow_one]
  field_simp
  ring

private theorem first_deriv {x : ℝ} (hx : x ∈ Ico (0 : ℝ) 1) :
    HasDerivAt first
      (x ^ 2 * ((1 - x) ^ 2 + x ^ 2 + 3 * x ^ 3) / ((1 + x) ^ 2 * (1 - x))) x := by
  have hp : 1 + x ≠ 0 := by linarith [hx.1]
  have hm : 1 - x ≠ 0 := by linarith [hx.2]
  have i := hasDerivAt_id' x
  have p := i.const_add (1 : ℝ)
  have m := i.const_sub (1 : ℝ)
  have a := ((hasDerivAt_const x (1 : ℝ)).div p hp).const_sub 1
  unfold first
  convert ((((a.sub (m.log hm)).sub (i.const_mul 2)).add ((i.pow 2).div_const 2)).sub
    (i.pow 3)) using 1
  simp only [Nat.cast_ofNat, Nat.reduceSub, pow_one]
  field_simp
  ring

private theorem nonneg_from_deriv {f f' : ℝ → ℝ} (hf : f 0 = 0)
    (hd : ∀ x ∈ Ico (0 : ℝ) 1, HasDerivAt f (f' x) x)
    (hn : ∀ x ∈ Ico (0 : ℝ) 1, 0 ≤ f' x) (x : ℝ) (hx : x ∈ Ico (0 : ℝ) 1) :
    0 ≤ f x := by
  have m : MonotoneOn f (Ico (0 : ℝ) 1) :=
    monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ico 0 1)
      (fun t ht => (hd t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hd t (interior_subset ht)).hasDerivWithinAt)
      (fun t ht => hn t (interior_subset ht))
  simpa only [hf] using m (left_mem_Ico.mpr zero_lt_one) hx hx.1

theorem quartic_le_h {ρ : ℝ} (hρ : 0 < ρ) (hr : ρ < 1) :
    ρ ^ 2 / 2 - ρ ^ 3 / 12 + ρ ^ 4 / 8 ≤ h ρ := by
  have m : ∀ x ∈ Ico (0 : ℝ) 1, 0 ≤ first x := by
    apply nonneg_from_deriv (by simp [first]) (fun _ hx => first_deriv hx)
    intro x hx
    have hx₀ := hx.1
    have hx₁ := sub_pos.mpr hx.2
    positivity
  have b := nonneg_from_deriv (f := error) (by simp [error, h])
    (fun _ hx => error_deriv hx) m ρ ⟨hρ.le, hr⟩
  unfold error at b
  linarith only [b]

/-- A uniform comparison, so the multiplier ρ²/(2h) is at most 36/35. -/
theorem quadratic_le_h {ρ : ℝ} (hρ : 0 < ρ) (hr : ρ < 1) :
    35 / 72 * ρ ^ 2 ≤ h ρ := by
  linarith only [quartic_le_h hρ hr, sq_nonneg (ρ * (3 * ρ - 1))]

theorem h_pos {ρ : ℝ} (hρ : 0 < ρ) (hr : ρ < 1) : 0 < h ρ :=
  lt_of_lt_of_le (by positivity) (quadratic_le_h hρ hr)

theorem ratio_le {ρ : ℝ} (hρ : 0 < ρ) (hr : ρ < 1) :
    ρ ^ 2 / (2 * h ρ) ≤ 36 / 35 := by
  rw [div_le_iff₀ (mul_pos (by norm_num) (h_pos hρ hr))]
  linarith only [quadratic_le_h hρ hr]

end
end IndexPairPotential

#print axioms IndexPairPotential.g_one
#print axioms IndexPairPotential.g_symm
#print axioms IndexPairPotential.g_ratio_symm
#print axioms IndexPairPotential.g_nonneg
#print axioms IndexPairPotential.g_le_tangent
#print axioms IndexPairPotential.pair_gap
#print axioms IndexPairPotential.pair_gap_one
#print axioms IndexPairPotential.quadratic_le_h
#print axioms IndexPairPotential.h_pos
#print axioms IndexPairPotential.ratio_le
