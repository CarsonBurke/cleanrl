import SmallMemoryPay

/-! Switches in a two-row projected evaluation. Divide the first
normal equation by epsilon cubed before taking its limit. -/
namespace FlipRoot

theorem eliminate (a b d e n t u v : ℝ)
    (h1 : a*(u-1) + b*(v-1) = t*u/n)
    (h2 : e^3*b*(u-1) + d*(v-1) = -(e^3)*(t*u/n))
    (hn : n ≠ 0) (hd : a*d-e^3*b^2 ≠ 0) :
    u = 1 + ((d+e^3*b)/(n*(a*d-e^3*b^2)))*t*u ∧
    v = 1 - (e^3*(a+b)/(n*(a*d-e^3*b^2)))*t*u := by
  field_simp at h1 h2
  constructor
  · have hp : n * (a*d-e^3*b^2) ≠ 0 := mul_ne_zero hn hd
    rw [div_mul_eq_mul_div, div_mul_eq_mul_div]
    generalize hz : n * (a*d-e^3*b^2) = z at *
    field_simp
    rw [← hz]
    linarith only [congrArg (fun z : ℝ => d*z) h1, congrArg (fun z : ℝ => b*z) h2]
  · have hp : n * (a*d-e^3*b^2) ≠ 0 := mul_ne_zero hn hd
    rw [div_mul_eq_mul_div, div_mul_eq_mul_div]
    generalize hz : n * (a*d-e^3*b^2) = z at *
    field_simp
    rw [← hz]
    linarith only [congrArg (fun z : ℝ => a*z) h2,
      congrArg (fun z : ℝ => (e^3*b)*z) h1]

theorem wrong (k l e t u v : ℝ)
    (hu : u = 1 + k*t*u) (hv : v = 1 - l*t*u)
    (hk : 6 ≤ k) (hl : 0 ≤ l) (ht : 1/2 ≤ t)
    (he : 0 < e) :
    u < 0 ∧ 0 < e*(u+v) ∧ 0 < v := by
  have hkt : 3 ≤ k*t := by nlinarith
  have hneg : u < 0 := by
    by_contra! hh
    nlinarith [mul_nonneg (sub_nonneg.mpr hkt) hh]
  have hpos : 1 ≤ v := by
    have := mul_nonpos_of_nonneg_of_nonpos
      (mul_nonneg hl (show 0 ≤ t by linarith)) hneg.le
    linarith
  have hbound : -1/2 ≤ u := by
    nlinarith [mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr hkt) hneg.le]
  exact ⟨hneg, mul_pos he (by linarith), by linarith⟩

end FlipRoot

#print axioms FlipRoot.eliminate
#print axioms FlipRoot.wrong
