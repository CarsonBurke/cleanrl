import SmallMemoryPay

/-! Finite identities for the controlled recurring-posterior read.
The stochastic comparisons and regular-prefix events are separate. -/
namespace RecurringWorth
open Finset
noncomputable section
variable {I : Type*} [Fintype I]

/-- Evaluate the new empirical equation on the old fitted vector.
p is the old successor average times that vector, v the new row's
successor answer in the same normalization. -/
theorem one_more (r p h y v n : ℝ) (old : h = r+p) (hn : 0 ≤ n) :
    (n*r+y)/(n+1) + (n*p+v)/(n+1) - h = (y+v-h)/(n+1) := by
  have pos : 0 < n+1 := by linarith
  rw [old]
  field_simp
  ring

/-- An issued row at an old context is bounded by that context's
best answer, even at a newly fitted worth. -/
theorem historical (w best chosen : I → ℝ) (h T err : ℝ)
    (pw : ∀ i, 0 ≤ w i) (wins : ∀ i, chosen i ≤ best i)
    (fit : h ≤ (∑ i, w i*chosen i) + err)
    (context : (∑ i, w i*best i) ≤ T + err) :
    -2*err ≤ T-h := by
  have avg : (∑ i, w i*chosen i) ≤ ∑ i, w i*best i :=
    sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (wins i) (pw i)
  linarith only [avg, fit, context]

/-- z is the predictable nonnegative inverse-column coefficient,
w the lower diagonal charge, f the true optimality residual, y the
conditional mean of the actual new residual. -/
theorem drift (z w f y err : ℝ) (w0 : 0 ≤ w) (diag : w ≤ z)
    (ep : 0 ≤ err) (hist : -err ≤ f) (fresh : f-err ≤ y) :
    w*max 0 f - 2*z*err ≤ z*y := by
  have pos : 0 ≤ z := w0.trans diag
  rcases le_total 0 f with h | h
  · rw [max_eq_right h]
    linarith only [mul_le_mul_of_nonneg_right diag h,
      mul_le_mul_of_nonneg_left fresh pos, mul_le_mul_of_nonneg_left hist pos,
      mul_nonneg pos ep]
  · rw [max_eq_left h]
    linarith only [mul_le_mul_of_nonneg_left fresh pos, mul_le_mul_of_nonneg_left hist pos]

/-- Follow the maximally deficient coordinate at the END of the
interval. The lower bound uses the one-sided control throughout. -/
theorem residual (q start finish b here best Th Tbest : ℝ)
    (arrival : here ≤ best-finish+b) (fix : Tbest = best)
    (control : Tbest-Th ≤ q*(start+b)) (hb : 0 ≤ b) (hq : q ≤ 1) :
    finish-q*start-2*b ≤ Th-here := by
  linarith only [arrival, fix, control, mul_le_mul_of_nonneg_right hq hb]

theorem interval (w f : I → ℝ) (a q start finish b : ℝ)
    (apos : 0 ≤ a) (pos : ∀ i, 0 ≤ w i) (mass : a ≤ ∑ i, w i)
    (res : ∀ i, finish-q*start-2*b ≤ f i)
    (motion : (∑ i, w i*max 0 (f i)) ≤ start-finish+b) :
    a*(finish-q*start-2*b) ≤ start-finish+b := by
  let k := finish-q*start-2*b
  have avg : (∑ i, w i)*max 0 k ≤ ∑ i, w i*max 0 (f i) := by
    rw [sum_mul]
    exact sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (max_le_max le_rfl (res i)) (pos i)
  by_cases hk : 0 ≤ k
  · rw [max_eq_right hk] at avg
    exact (mul_le_mul_of_nonneg_right mass hk).trans (avg.trans motion)
  · have nonneg : 0 ≤ ∑ i, w i*max 0 (f i) :=
      sum_nonneg fun i _ => mul_nonneg (pos i) (le_max_left _ _)
    exact (mul_nonpos_of_nonneg_of_nonpos apos (le_of_not_ge hk)).trans (nonneg.trans motion)

theorem contraction (a l start finish b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (charge : a*(finish-(1-l)*start-2*b) ≤ start-finish+b) :
    finish ≤ (1-a*l/(1+a))*start+2*b := by
  have hp : 0 < 1+a := by linarith
  field_simp
  linarith only [charge, hb]

/-- At each fresh context the act gap is zero or at most twice
the error. The weight of contexts allowing such a loss is linear
in this bound. Integrating gives a quadratic conditional loss. -/
theorem small_margin (w gap hit : I → ℝ) (b L : ℝ)
    (hb : 0 ≤ b) (pos : ∀ i, 0 ≤ w i)
    (err : ∀ i, gap i ≤ 2*b*hit i)
    (rare : ∑ i, w i*hit i ≤ L*(2*b)) :
    ∑ i, w i*gap i ≤ 4*L*b^2 := by
  have cmp : (∑ i, w i*gap i) ≤ 2*b*∑ i, w i*hit i := by
    rw [mul_sum]
    refine sum_le_sum fun i _ => ?_
    linarith only [mul_le_mul_of_nonneg_left (err i) (pos i)]
  linarith only [cmp, mul_le_mul_of_nonneg_left rare (mul_nonneg (by norm_num : (0:ℝ) ≤ 2) hb)]

/-- Under the near-tie assumption the small linear coefficient in
the L2 recursion closes against the inverse square-root envelope.
inc n is the envelope, mass n its prefix sum bound. -/
theorem rate (u inc : ℕ → ℝ) (C k : ℝ)
    (pos : ∀ n, 0 ≤ inc n) (cp : 0 ≤ C) (kp : 0 ≤ k) (small : 8*k ≤ 1)
    (init : u 0 ≤ 2*C*inc 0)
    (mass : ∀ n : ℕ, (∑ i ∈ range (n+1), inc i) ≤ 4*((n:ℝ)+1)*inc (n+1))
    (step : ∀ n : ℕ, ((n:ℝ)+1)*u (n+1) ≤
      ((n:ℝ)+1)*C*inc (n+1)+k*(∑ i ∈ range (n+1), u i)) :
    ∀ n, u n ≤ 2*C*inc n := by
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    cases n with
    | zero => exact init
    | succ n =>
      have mn : 0 < (n:ℝ)+1 := by positivity
      have cmp : (∑ i ∈ range (n+1), u i) ≤ 2*C*(∑ i ∈ range (n+1), inc i) := by
        rw [mul_sum]
        exact sum_le_sum fun i hi => ih i (mem_range.mp hi)
      apply le_of_mul_le_mul_left _ mn
      have nn := mul_nonneg (mul_nonneg mn.le cp) (pos (n+1))
      have kc : 0 ≤ k*(2*C) := by positivity
      linarith only [step n, mul_le_mul_of_nonneg_left cmp kp,
        mul_le_mul_of_nonneg_left (mass n) kc,
        mul_le_mul_of_nonneg_right small nn]

/-- Proper squared score on the same predictable continuation target. -/
theorem mean_score (w y : I → ℝ) (m f : ℝ)
    (mass : ∑ i, w i = 1) (center : ∑ i, w i*(y i-m) = 0) :
    (∑ i, w i*(y i-f)^2) - (∑ i, w i*(y i-m)^2) = (m-f)^2 := by
  have eq (i : I) : w i*(y i-f)^2 =
      w i*(y i-m)^2 + (w i*(y i-m))*(2*(m-f)) + w i*(m-f)^2 := by ring
  simp only [eq, sum_add_distrib, ← sum_mul, center, mass]
  ring

end
end RecurringWorth
