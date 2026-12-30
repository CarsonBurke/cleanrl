import SmallMemoryPay

/-! Algebra for endogenous exposure. Concentration and the Poisson
equation giving the visit discrepancy are separate. -/
namespace PresentExposure
open Finset
noncomputable section
variable {I : Type*} [Fintype I]

/-- The inverse applied to the tail of a one-step improvement. -/
theorem improve (p residual : I → ℝ) (b C : ℝ)
    (pos : ∀ i, 0 ≤ p i) (sum : ∑ i, p i = C)
    (lo : ∀ i, -b ≤ residual i) :
    -C*b ≤ ∑ i, p i*residual i := by
  have h : (∑ i, p i*(-b)) ≤ ∑ i, p i*residual i :=
    sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (lo i) (pos i)
  rw [← sum_mul, sum] at h
  linarith

theorem step (q old move y best greedy penalty : ℝ)
    (eval : greedy-penalty ≤ y)
    (lip : best-greedy ≤ q*(old+move)) :
    best-y ≤ q*old + q*move + penalty := by linarith

theorem tracking (e err : ℕ → ℝ) (l : ℝ) (n : ℕ)
    (nn : 0 ≤ e n)
    (step : ∀ i < n, e (i+1) ≤ (1-l)*e i+err i) :
    l*(∑ i ∈ range n, e i) ≤ e 0 + ∑ i ∈ range n, err i := by
  have h : (∑ i ∈ range n, (e (i+1)-e i)) ≤
      ∑ i ∈ range n, (err i-l*e i) := by
    refine sum_le_sum fun i hi => ?_
    linarith only [step i (mem_range.mp hi)]
  rw [sum_range_sub, sum_sub_distrib, ← mul_sum] at h
  linarith only [h, nn]

/-- If missing flags persist, the stationary mass they require must
be paid for by observed increments, variation or fluctuations. -/
theorem traffic (mass actual : I → ℝ) (c total var noise : ℝ)
    (floor : ∀ i, c ≤ mass i) (cap : ∑ i, actual i ≤ total)
    (estimate : (∑ i, mass i)-(∑ i, actual i) ≤ var+noise) :
    (Fintype.card I : ℝ)*c ≤ total+var+noise := by
  have h : (∑ _i : I, c) ≤ ∑ i, mass i :=
    sum_le_sum fun i _ => floor i
  simp only [sum_const, card_univ, nsmul_eq_mul] at h
  linarith only [h, cap, estimate]

/-- Pass is free at known labels. Discounting is absent. -/
theorem take_unknown (k mu d g : ℝ) (pk : 0 < k)
    (opt : mu-g/k ≤ d) (price : g ≤ d/2) :
    2*k*mu/(1+2*k) ≤ d := by
  have pp : 0 < 1+2*k := by linarith
  apply (div_le_iff₀ pp).mpr
  have h := (le_div_iff₀ pk).mp (show mu-d ≤ g/k by linarith)
  linarith only [h, price]

theorem take_known (b d value g mu : ℝ) (pb : 0 ≤ b)
    (pos : 0 ≤ g) (right : d+b*value = mu+b*g) (cap : value ≤ d) :
    mu/(1+b) ≤ d := by
  apply (div_le_iff₀ (show 0 < 1+b by linarith)).mpr
  linarith only [right, mul_nonneg pb pos, mul_le_mul_of_nonneg_left cap pb]

theorem known_equation (k j h d g mu val b : ℝ)
    (diff : j-k = b*k) (known : g+k*h = val) (adv : d = mu-(j-k)*h) :
    d+b*val = mu+b*g := by
  rw [adv, diff, ← known]
  ring

end
end PresentExposure
