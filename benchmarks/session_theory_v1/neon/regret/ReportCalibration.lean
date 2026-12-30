import SmallMemoryPay

/-! One conditional step. The exact law and the carried law can be
different. Each joint mass is on old states and the report. The cost
functions can be the old and new squared Mahalanobis errors. -/
namespace ReportCalibration
open Finset

theorem drift {S Y : Type*} [Fintype S] [Fintype Y]
    (p g : S → Y → ℝ) (old : S → ℝ) (new : S → Y → ℝ)
    (matched : (∑ s, ∑ y, g s y * new s y) = ∑ s, ∑ y, g s y * old s) :
    (∑ s, ∑ y, p s y * new s y) - (∑ s, ∑ y, p s y * old s) =
      ∑ s, ∑ y, (p s y - g s y) * (new s y - old s) := by
  simp_rw [sub_mul, mul_sub, sum_sub_distrib]
  rw [matched]
  ring

/-- Scalar standardized weight. a is E[XY], b is the Gaussian
reader's corresponding moment. Both signs get variance 1-b². -/
theorem signed (a b : ℝ) (lt : b^2 < 1) :
    (1 - 2*b*a + b^2) / (1-b^2) - 1 = 2*b*(b-a)/(1-b^2) := by
  have h := sub_pos.mpr lt
  field_simp
  ring

/-- A repeated sign. The true half-normal has second moment one
and first moment c. The approximation has mean m and sd s. -/
theorem missed_tail (c m s : ℝ) (hs : 0 < s) :
    (1-c^2)*(m/s)^2 ≤ (1 - 2*c*m + m^2)/s^2 := by
  field_simp
  linarith only [sq_nonneg (1-c*m)]

/-- If the increase is at least a decreasing function of the
current statistic then the terminal increment bound pays for the
entire age. In the sign example d is the normal density. -/
theorem age (k d : ℕ → ℝ) (init : k 0 = 0)
    (step : ∀ n, k n + d n ≤ k (n+1)) (dec : ∀ n, d (n+1) ≤ d n) (t : ℕ) :
    t * d t ≤ k t := by
  induction t with
  | zero => simp [init]
  | succ n ih =>
    push_cast
    linarith only [step n, ih, dec n, mul_le_mul_of_nonneg_left (dec n) (Nat.cast_nonneg (α:=ℝ) n)]

end ReportCalibration
#print axioms ReportCalibration.drift
#print axioms ReportCalibration.signed
#print axioms ReportCalibration.missed_tail
#print axioms ReportCalibration.age
