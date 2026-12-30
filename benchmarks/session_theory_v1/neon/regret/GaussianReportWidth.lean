import SmallMemoryPay

/-! Finite algebra of the Gaussian report test in NOTES_RULE (274)–(277).
The Gaussian integral and the monotonicity of the interval curvature
are proved by hand. All moments below are raw unless specified. -/
namespace GaussianReportWidth
open Finset

/-- Of two selections with equal mass and first moment, the one
filling an interval first has smaller second moment. Partial mass
at its endpoints need not be specified. The sign condition is for
the competitor's mass less the interval's mass at each atom. -/
theorem interval {ι : Type*} [Fintype ι] (x w : ι → ℝ) (a b : ℝ)
    (mass : ∑ i, w i = 0) (first : ∑ i, w i * x i = 0)
    (inside : ∀ i, (x i - a) * (x i - b) < 0 → w i ≤ 0)
    (outside : ∀ i, 0 < (x i - a) * (x i - b) → 0 ≤ w i) :
    0 ≤ ∑ i, w i * x i ^ 2 := by
  have h : 0 ≤ ∑ i, w i * ((x i - a) * (x i - b)) := by
    refine sum_nonneg fun i _ => ?_
    rcases lt_trichotomy ((x i - a) * (x i - b)) 0 with l | e | g
    · exact mul_nonneg_of_nonpos_of_nonpos (inside i l) l.le
    · rw [e, mul_zero]
    · exact mul_nonneg (outside i g) g.le
  have eq : ∀ i, w i * ((x i - a) * (x i - b)) =
      w i * x i ^ 2 - (w i * x i) * (a + b) + w i * (a * b) := by
    intro i; ring
  simp_rw [eq] at h
  rw [sum_add_distrib, sum_sub_distrib, ← sum_mul, ← sum_mul, first, mass] at h
  simpa using h

/-- Directional second moment lower bound, extended to any affine
function. Applied to all unit directions this is the augmented
moment matrix test, including the leading constant coordinate. -/
theorem affine (L m s a b : ℝ) (lt : L < 1)
    (width : m^2 ≤ (1-L)*(s-L)) :
    L*(a^2+b^2) ≤ a^2 + 2*a*b*m + b^2*s := by
  apply le_of_mul_le_mul_left _ (sub_pos.mpr lt)
  linarith only [sq_nonneg ((1-L)*a+b*m),
    mul_le_mul_of_nonneg_left width (sq_nonneg b)]

/-- The largest admissible common fraction must obey this inequality
for every report, and obeying each inequality suffices. Here e is the
least eigenvalue of that report's proposed augmented raw moment. -/
theorem fraction (L e t : ℝ) (he : e < 1) :
    L ≤ (1-t) + t*e ↔ t ≤ (1-L)/(1-e) := by
  rw [le_div_iff₀ (sub_pos.mpr he)]
  constructor <;> intro h <;> linarith

/-- Retaining a common fraction of the contrast preserves the whole
unconditional move, one entry of the raw moment matrix at a time. -/
theorem balance {ι : Type*} [Fintype ι] (p x : ι → ℝ) (base t : ℝ)
    (one : ∑ i, p i = 1) (mean : ∑ i, p i * x i = base) :
    ∑ i, p i * ((1-t)*base + t*x i) = base := by
  simp_rw [mul_add, mul_left_comm (p _) t]
  rw [sum_add_distrib, ← sum_mul, ← mul_sum, one, mean]
  ring


/-- The four-point counterexample. In units of 1/sqrt(5/2), the
points are ±(2,1), ±(-1,2). Integrate each pair first. a and b are
the binary conditional mean scores on the positive-U members. -/
theorem spurious (a b : ℝ) (ha : a = 3/5) (hb : b = 15/17) :
    1 - (2*a-b)^2/10 = 71521/72250 ∧
    ((2*a-b)^2+(a+2*b)^2)/10 < (3/5:ℝ) := by
  subst a; subst b; norm_num

/-- Both outcomes move the mean by the same magnitude and shrink the
irrelevant static variance by the same factor, on every tape. -/
theorem idle (v : ℕ → ℝ) (m : ℕ → ℝ)
    (move : ∀ n, m n ^ 2 = (729:ℝ)/72250 * v n)
    (write : ∀ n, v (n+1) + m n ^ 2 = v n) (t : ℕ) :
    v t = v 0 * ((71521:ℝ)/72250)^t := by
  induction t with
  | zero => simp
  | succ n ih =>
    rw [pow_succ, ← mul_assoc, ← ih]
    linarith [move n, write n]

end GaussianReportWidth
#print axioms GaussianReportWidth.interval
#print axioms GaussianReportWidth.affine
#print axioms GaussianReportWidth.fraction
#print axioms GaussianReportWidth.balance
#print axioms GaussianReportWidth.spurious
#print axioms GaussianReportWidth.idle
