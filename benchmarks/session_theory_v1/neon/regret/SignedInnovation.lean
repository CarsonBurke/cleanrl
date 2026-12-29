import Mathlib.Tactic

/-!
# What zero conditional mean buys for value and regret

For the two innovations in SelectionNews, the first-order term left in
regret is the projection of the covariance of the physical reply with
the change in the chance that a supplied program is best.

The second part treats a continuous contact exactly. Centered scalar
errors at a kink require more care than a Taylor estimate. A pooled
second moment and the distribution of contact distances give a sharp
bound even if large errors occur preferentially near the kink.
-/

open Finset

namespace SignedInnovation
noncomputable section
variable {I D : Type*} [Fintype I] [Fintype D]

/-- At one prefix, w is the law of the reply, p is a centered change
    of probability, y is the centered physical reply, and v the new pay
    forecast. The expansion about c can have a different remainder at
    each reply. Neither c nor the old forecast u need be fitted. -/
theorem linear_part (w p v err : I → ℝ) (y : I → D → ℝ) (g : D → ℝ)
    (u c : ℝ) (hw : ∀ i, 0 ≤ w i) (hp : ∑ i, w i * p i = 0)
    (h : ∀ i, |v i - c - ∑ j, g j * y i j| ≤ err i) :
    |(∑ i, w i * p i * (v i - u)) - ∑ j, g j * ∑ i, w i * p i * y i j| ≤
      ∑ i, w i * |p i| * err i := by
  have he : (∑ i, w i * p i * (v i - u)) - ∑ j, g j * ∑ i, w i * p i * y i j =
      ∑ i, w i * p i * (v i - c - ∑ j, g j * y i j) := by
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, hp, zero_mul, sub_zero]
    congr 1
    simp_rw [mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  rw [he]
  apply (abs_sum_le_sum_abs _ _).trans
  refine sum_le_sum fun i _ => ?_
  rw [abs_mul, abs_mul, abs_of_nonneg (hw i)]
  exact mul_le_mul_of_nonneg_left (h i) (mul_nonneg (hw i) (abs_nonneg _))

/-- The same linearization for the signed error of one fixed supplied
    program. Only this scalar expectation loses its linear term just
    from ordinary centering of y. -/
theorem forward (w v err : I → ℝ) (y : I → D → ℝ) (g : D → ℝ) (c : ℝ)
    (hw : ∀ i, 0 ≤ w i) (hy : ∀ j, ∑ i, w i * y i j = 0)
    (h : ∀ i, |v i - c - ∑ j, g j * y i j| ≤ err i) :
    |∑ i, w i * (v i - c)| ≤ ∑ i, w i * err i := by
  have he : (∑ i, w i * (v i - c)) = ∑ i, w i * (v i - c - ∑ j, g j * y i j) := by
    simp only [mul_sub, sum_sub_distrib]
    suffices (∑ i, w i * ∑ j, g j * y i j) = 0 by rw [this, sub_zero]
    simp_rw [mul_sum]
    rw [sum_comm]
    refine sum_eq_zero fun j _ => ?_
    simp_rw [mul_left_comm (w _) (g j), ← mul_sum, hy, mul_zero]
  rw [he]
  apply (abs_sum_le_sum_abs _ _).trans
  refine sum_le_sum fun i _ => ?_
  rw [abs_mul, abs_of_nonneg (hw i)]
  exact mul_le_mul_of_nonneg_left (h i) (hw i)

def hinge (z : ℝ) : ℝ := max z 0

theorem hinge_eq (z : ℝ) : 2 * hinge z = |z| + z := by
  unfold hinge
  rcases le_total 0 z with h | h
  · rw [max_eq_left h, abs_of_nonneg h]; ring
  · rw [max_eq_right h, abs_of_nonpos h]; ring

/-- The slope of the quadratic upper envelope at the predictive mean. -/
def slope (a d : ℝ) : ℝ := (1 + d / max a |d|) / 2

def remainder (a d z : ℝ) : ℝ := hinge (d+z) - hinge d - slope a d * z

/-- Exact slack before replacing the local scale by a common scale. -/
theorem slack (a d z : ℝ) (ha : 0 < a) :
    4 * max a |d| * remainder a d z =
    z^2 + (hinge (a - |d|))^2 - (|d+z| - max a |d|)^2 := by
  have ht : 0 < max a |d| := lt_of_lt_of_le ha (le_max_left _ _)
  have hpos : hinge (a - |d|) = max a |d| - |d| := by
    unfold hinge
    rw [← max_sub_sub_right, sub_self]
  rw [hpos, remainder, slope]
  have hh : ∀ u, hinge u = (|u| + u) / 2 := fun u => by linarith [hinge_eq u]
  rw [hh, hh]
  field_simp
  nlinarith only [sq_abs d, sq_abs (d+z)]

/-- Pointwise, so it also holds along an adaptively selected tape.
    The slope times the realized error is retained in the remainder. -/
theorem envelope (a d z : ℝ) (ha : 0 < a) :
    4 * a * remainder a d z ≤ z^2 + (hinge (a - |d|))^2 := by
  rcases le_total 0 (remainder a d z) with hr | hr
  · refine (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
      (le_max_left a |d|) (by norm_num : (0:ℝ) ≤ 4)) hr).trans ?_
    rw [slack a d z ha]
    exact sub_le_self _ (sq_nonneg _)
  · exact (mul_nonpos_of_nonneg_of_nonpos (by positivity) hr).trans (by positivity)

/-- Sharp upper bound from one common second moment. When a is fixed
    before the errors and they are conditionally centered given d, the
    zero weighted linear term follows. On a realized tape that term must
    instead be kept, even when the underlying forecast is honest. -/
theorem pooled (w d z : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (a : ℝ) (ha : 0 < a)
    (hcenter : ∑ i, w i * (slope a (d i) * z i) = 0) :
    (∑ i, w i * (hinge (d i + z i) - hinge (d i))) ≤
      ((∑ i, w i * (z i)^2) + ∑ i, w i * (hinge (a - |d i|))^2) / (4*a) := by
  rw [le_div_iff₀ (by positivity : 0 < 4*a)]
  have he := sum_le_sum (s := univ) (fun i _ =>
    mul_le_mul_of_nonneg_left (envelope a (d i) (z i) ha) (hw i))
  have hid :
      (∑ i, w i * (4 * a * remainder a (d i) (z i))) =
      (∑ i, w i * (hinge (d i + z i) - hinge (d i))) * (4*a) := by
    conv_rhs => rw [← sub_zero (∑ i, _), ← hcenter, ← sum_sub_distrib, sum_mul]
    exact sum_congr rfl fun i _ => by unfold remainder; ring
  rwa [hid, show (∑ i, w i * ((z i)^2 + (hinge (a - |d i|))^2)) =
    (∑ i, w i * (z i)^2) + ∑ i, w i * (hinge (a - |d i|))^2 by
      simp only [mul_add, sum_add_distrib]] at he

/-- Inside the band, send the landing to one endpoint or the other
    with the unique probabilities preserving its conditional mean.
    Outside the band leave the landing at its mean. -/
theorem attain_inner (a d : ℝ) (ha : 0 < a) (hd : |d| ≤ a) :
    let p := (a+d)/(2*a)
    let z := a-d
    let u := -a-d
    0 ≤ p ∧ p ≤ 1 ∧ p*z + (1-p)*u = 0 ∧
    p*z^2 + (1-p)*u^2 = a^2-d^2 ∧
    p*hinge (d+z) + (1-p)*hinge (d+u) - hinge d = (a-|d|)/2 ∧
    4*a*(p*hinge (d+z) + (1-p)*hinge (d+u) - hinge d) =
      p*z^2 + (1-p)*u^2 + (hinge (a - |d|))^2 := by
  dsimp only
  have hh := abs_le.mp hd
  have h₁ : hinge (d + (a - d)) = a := by
    unfold hinge
    rw [add_sub_cancel, max_eq_left ha.le]
  have h₂ : hinge (d + (-a - d)) = 0 := by
    unfold hinge
    rw [add_sub_cancel, max_eq_right (by linarith)]
  have h₃ : hinge (a - |d|) = a - |d| := max_eq_left (sub_nonneg.mpr hd)
  rw [h₁, h₂, h₃]
  refine ⟨div_nonneg (by linarith) (by positivity), (div_le_one (by positivity)).mpr
    (by linarith), ?_, ?_, ?_, ?_⟩
  · field_simp; ring
  · field_simp; ring
  · field_simp; nlinarith [hinge_eq d]
  · have h₄ := hinge_eq d
    field_simp
    linear_combination -4 * a^2 * h₄ - 2 * a * sq_abs d

theorem attain_outer (a d : ℝ) (hd : a ≤ |d|) :
    4*a*(hinge (d+0) - hinge d) = (0:ℝ)^2 + (hinge (a - |d|))^2 := by
  simp [hinge, max_eq_right (sub_nonpos.mpr hd)]

#print axioms linear_part
#print axioms forward
#print axioms pooled
#print axioms attain_inner
#print axioms attain_outer

end
end SignedInnovation
