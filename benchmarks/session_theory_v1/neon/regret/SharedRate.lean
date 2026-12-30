import SmallMemoryPay

/-!
Scalar common-filter energy identities, one tangent obstruction,
and the empirical average-pay cycle after 359.
-/
namespace SharedRate
noncomputable section

theorem square_step (g z noise : ℝ) :
    ((1-g)*z+g*noise)^2-z^2 =
      -(2*g-g^2)*z^2 + g^2*noise^2 + 2*g*(1-g)*z*noise := by ring

theorem variance_step (k u v : ℝ) (hp : 0 < k) (hg : 0 < k+u) (hv : 0 ≤ v)
    (z noise : ℝ) :
    ((1-(k+u))*z+(k+u)*noise)^2/(k+u+v) - (1-k)/k*z^2 ≤
      noise^2-(1-k)*(noise-z)^2+u*(noise-z)^2-u*z^2/(k*(k+u)) := by
  apply le_trans (b := ((1-(k+u))*z+(k+u)*noise)^2/(k+u) - (1-k)/k*z^2)
  · exact sub_le_sub (div_le_div_of_nonneg_left (sq_nonneg _) hg (le_add_of_nonneg_right hv)) le_rfl
  · apply le_of_eq
    field_simp
    ring

theorem correction (C Z q d : ℝ) :
    C^2-C*Z+q*d-d/2+(1/2-2*q)*(-C^2+q*d)-(1/2+2*q)*(-2*C*Z+C^2) =
       4*q*C*Z+d*((3/2-2*q)*q-1/2) := by ring

theorem negative (q : ℝ) :
    (3/2-2*q)*q-1/2 = -7/32-2*(q-3/8)^2 := by ring

theorem static_gap (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    a/(1+a)-b/(1+b) = (a-b)/((1+a)*(1+b)) := by
  have pa : 0 < 1+a := by linarith
  have pb : 0 < 1+b := by linarith
  field_simp
  ring

theorem tangent_error (d : ℝ) (hd : 0 ≤ d) :
    d-d/(1+d) = d^2/(1+d) := by
  have hp : 0 < 1+d := by linarith
  field_simp
  ring

theorem return_crossing (P : ℝ) (hp : 0 < P) :
    (5/4-2*P/(P+1/4))/(1+P+1/4) =
      (5/12-P)*(3/4)/((P+1/4)*(1+P+1/4)) := by
  have a : 0 < P+1/4 := by linarith
  have b : 0 < 1+P+1/4 := by linarith
  field_simp
  ring

theorem return_pay :
    (1:ℝ)/4 + (1/3)/2 = 5/12 ∧
    -(5/12:ℝ)/(5/4+5/12) = -1/4 ∧
    -(1/4:ℝ)/(5/4+1/4) - (-1/4) = 1/12 := by norm_num


/-- Two opposite records have zero derivative of the mean at zero
but opposite conditional means at every positive rate. -/
theorem two_answers (d sign : ℝ) (hd : 0 < d) :
    let v := d/(1+d)
    let k := (v+d)/(1+v+d)
    (-2*sign + 2*sign = 0) ∧
      (1-k)*(v*(-2*sign))+k*sign = sign*d^2/(1+3*d+d^2) := by
  dsimp only
  have ha : 0 < 1+d := by linarith
  have hb : 0 < 1+3*d+d^2 := by nlinarith [sq_nonneg d]
  have hc : 0 < 1+d/(1+d)+d :=
    add_pos (add_pos zero_lt_one (div_pos hd ha)) hd
  constructor
  · ring
  · field_simp
    ring

/-- One new answer adds a common shift to every old suffix
and contributes a singleton suffix. -/
theorem suffix {I : Type*} [Fintype I] (s : I → ℝ) (y : ℝ) :
    (∑ i, (s i + y)^2) + y^2 =
    (∑ i, (s i)^2) + 2*y*(∑ i, s i) + (Fintype.card I + 1 : ℝ)*y^2 := by
  have h : ∀ i, (s i+y)^2 = (s i)^2 + 2*y*s i + y^2 := fun i => by ring
  simp only [h, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const,
    Finset.card_univ, nsmul_eq_mul]
  ring

end
end SharedRate
