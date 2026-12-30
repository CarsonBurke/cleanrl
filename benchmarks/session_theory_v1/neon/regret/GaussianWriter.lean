import SmallMemoryPay

/-! Variance saved after optimizing both reads and the second write. -/
namespace GaussianWriter

/-- x is the squared coefficient of V in the first unit memory.
B and C are squared loadings of V and Z in the final report. -/
noncomputable def gain (B C x : ℝ) : ℝ :=
  1 - x + max (B * (2*x)/(1+x)) C

theorem localPeak {B C x : ℝ} (hC : 0 < C) (hx : 0 < x)
    (h : 2*B*x < C) : gain B C x < gain B C 0 := by
  have H : B * (2*x)/(1+x) ≤ C := by
    rw [div_le_iff₀ (by linarith : 0 < 1+x)]
    nlinarith
  unfold gain
  rw [max_eq_right H]
  simp only [mul_zero, zero_div, max_eq_right hC.le]
  linarith

theorem best {B C x : ℝ} (hB : 2 < B) (hC : 1+C < B)
    (hx : 0 ≤ x) (hlt : x < 1) : gain B C x < gain B C 1 := by
  have he : B * (2*1)/(1+1) = B := by ring
  unfold gain
  rw [he, max_eq_left (show C ≤ B by linarith), sub_self, zero_add]
  rw [← lt_sub_iff_add_lt', max_lt_iff]
  refine ⟨?_, by linarith⟩
  rw [div_lt_iff₀ (by linarith : 0 < 1+x)]
  linarith [mul_pos (sub_pos.mpr hlt) (show 0 < B - (1+x) by linarith)]

/-- Setting B=3 and C=4, leaving the next memory unrestricted and
requiring a second one-dimensional cut give opposite strict optima. -/
theorem futureCut {x : ℝ} (lo : 0 ≤ x) (hi : x ≤ 1) :
    (x < 1 → 1-x + 6*x/(1+x) + 4 < (7 : ℝ)) ∧
    (0 < x → gain 3 4 x < gain 3 4 0) := by
  have hp : 0 < 1+x := by linarith
  constructor
  · intro h
    have hq : 6*x/(1+x) < 2+x := by
      rw [div_lt_iff₀ hp]
      linarith [mul_pos (sub_pos.mpr h) (show 0 < 2-x by linarith)]
    linarith
  · intro h
    have hq : 3*(2*x)/(1+x) ≤ 4 := by rw [div_le_iff₀ hp]; linarith
    unfold gain
    rw [max_eq_right hq]
    simp only [mul_zero, zero_div, max_eq_right (show (0:ℝ) ≤ 4 by norm_num)]
    linarith

/-- Explicit separation of the two lobes in the scalar AR(2) example. -/
noncomputable def saved (a : ℝ) :=
  (1-a^2) * (1/4+a/2)^2 / ((1-a/8-a^2/2)*(1+3*a/8+a^2/2))

theorem worse {a : ℝ} (lo : -1 ≤ a) (hi : a ≤ -(1/2)) :
    saved a ≤ 3/25 ∧ 3/25 < saved (1/2) := by
  have L : 5/8 ≤ 1-a/8-a^2/2 := by nlinarith
  have R : 5/8 ≤ 1+3*a/8+a^2/2 := by nlinarith
  have H := mul_le_mul L R (by norm_num) (by linarith)
  have U : (1-a^2) * (1/4+a/2)^2 ≤ (3/4)*(1/16) :=
    mul_le_mul (by nlinarith) (by nlinarith) (sq_nonneg _) (by norm_num)
  unfold saved
  constructor
  · rw [div_le_iff₀ (by linarith : 0 < (1-a/8-a^2/2)*(1+3*a/8+a^2/2))]
    linarith
  · norm_num

end GaussianWriter
#print axioms GaussianWriter.localPeak
#print axioms GaussianWriter.best
#print axioms GaussianWriter.futureCut
#print axioms GaussianWriter.worse
