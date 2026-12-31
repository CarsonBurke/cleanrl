import SmallMemoryPay

namespace PrecisionTrade

/-- Holding v fixed, f and g are the costs at a feasible lift of v
for the two precisions. The mixed optimum has a common minimizer z
for the mixed cost, not necessarily for either endpoint. -/
theorem parallel {D : Type*} (f g : D → ℝ) (p q a : ℝ)
    (hp : ∀ z, p ≤ f z) (hq : ∀ z, q ≤ g z)
    (ha : 0 ≤ a) (hb : a ≤ 1) (z : D) :
    a*p+(1-a)*q ≤ a*f z+(1-a)*g z :=
  add_le_add (mul_le_mul_of_nonneg_left (hp z) ha)
    (mul_le_mul_of_nonneg_left (hq z) (sub_nonneg.mpr hb))

/-- At positive precision j, j + r^2/j ≥ 2r. -/
theorem tangent (j r : ℝ) (hj : 0 < j) : 2*r-j ≤ r^2/j := by
  rw [le_div_iff₀ hj]
  nlinarith [sq_nonneg (r-j)]

/-- Lower bound at the trace cap, x and y the diagonal precisions.
A cross term can only increase the corresponding inverse diagonals. -/
theorem tracePrice (x y t : ℝ) (hx : 0 < x) (hy : 0 < y)
    (h : x+y ≤ t^3+t) :
    t^3+t ≤ (t^3)^2/x + t^2/y := by
  linarith [tangent x (t^3) hx, tangent y t hy]

/-- At determinant cap t^4 the two coordinates together cost at least 2t².
Off-diagonal precision c is allowed. -/
theorem bitPrice (x y c t : ℝ) (hx : 0 < x) (hd : 0 < x*y-c^2)
    (h : x*y-c^2 ≤ t^4) :
    2*t^2 ≤ (t^6*y+t^2*x)/(x*y-c^2) := by
  rw [le_div_iff₀ hd]
  have aux : 2*(x*y-c^2) ≤ t^4*y+x := by
    apply le_of_mul_le_mul_left _ hx
    linarith [sq_nonneg (x-(x*y-c^2)), mul_le_mul_of_nonneg_left h hd.le,
      mul_nonneg (show 0 ≤ t^4 by positivity) (sq_nonneg c)]
  linarith [mul_le_mul_of_nonneg_left aux (sq_nonneg t)]

/-- Whitened scalar information ratio before taking the log. -/
theorem ratio (j b : ℝ) (hj : 1 ≤ j) (hb : j < b) :
    (1 - 1/b)/(1/j - 1/b) = j*(b-1)/(b-j) := by
  have h₀ : j ≠ 0 := by linarith
  have hb₀ : b ≠ 0 := by linarith
  have hd : b-j ≠ 0 := by linarith
  have hi : 1/j - 1/b ≠ 0 := by
    rw [sub_ne_zero]
    intro eq
    field_simp at eq
    linarith
  rw [div_eq_div_iff hi hd]
  field_simp

end PrecisionTrade
#print axioms PrecisionTrade.parallel
#print axioms PrecisionTrade.tracePrice
#print axioms PrecisionTrade.bitPrice
#print axioms PrecisionTrade.ratio
