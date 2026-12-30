import SmallMemoryPay

/-!
Pay curvature and the response to a new record. These are finite
algebra results given the balance and regularity premises in NOTES_RULE.
-/
namespace ActorResponse
open Finset
noncomputable section
variable {I : Type*} [Fintype I]

/-- Test the derivative of arrival flow j on the bias derivative i.
The two movement terms in the Hessian use the two orders of this lemma. -/
theorem movement (dd dP h Ph Q : I → ℝ) (g : ℝ)
    (zero : ∑ i, dd i = 0)
    (forward : ∀ i, h i - Ph i = Q i - g)
    (balance : (∑ i, dd i*(h i-Ph i)) = ∑ i, dP i*h i) :
    (∑ i, dd i*Q i) = ∑ i, dP i*h i := by
  simpa only [forward, mul_sub, sum_sub_distrib, ← sum_mul, zero,
    zero_mul, sub_zero] using balance

def form (K : I → I → ℝ) (x y : I → ℝ) : ℝ := ∑ i, ∑ j, x i*K i j*y j

def improvement (K : I → I → ℝ) (g x : I → ℝ) : ℝ :=
  (∑ i, x i*g i) - form K x x / 2

/-- In identifiable coordinates the loss relative to the stationary
step is exactly half the curvature on the error of the step. -/
theorem square (K : I → I → ℝ) (g h x : I → ℝ)
    (symm : ∀ i j, K i j = K j i)
    (solve : ∀ i, ∑ j, K i j*h j = g i) :
    improvement K g h - improvement K g x =
      form K (fun i => x i-h i) (fun i => x i-h i) / 2 := by
  have pair (z : I → ℝ) : (∑ i, z i*g i) = form K z h := by
    unfold form
    simp only [← solve, mul_sum, mul_assoc]
  have flip : form K h x = form K x h := by
    unfold form
    rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    refine sum_congr rfl fun j _ => ?_
    rw [symm j i]
    ring
  unfold improvement
  rw [pair h, pair x]
  unfold form at flip ⊢
  simp only [sub_mul, mul_sub, sum_sub_distrib]
  linarith only [flip]

theorem maximal (K : I → I → ℝ) (g h x : I → ℝ)
    (symm : ∀ i j, K i j = K j i)
    (solve : ∀ i, ∑ j, K i j*h j = g i)
    (psd : ∀ z, 0 ≤ form K z z) :
    improvement K g x ≤ improvement K g h := by
  apply sub_nonneg.mp
  rw [square K g h x symm solve]
  exact div_nonneg (psd _) (by norm_num)

/-- V is expected optimized pay, old is expected new pay at the old
optimizer, and shift is the expected squared displacement. -/
theorem speed (n : ℕ) (V old shift : ℕ → ℝ) (m : ℝ)
    (tower : ∀ t < n, old t = V t)
    (growth : ∀ t < n, m*shift t/2 ≤ V (t+1)-old t) :
    m*(∑ t ∈ range n, shift t)/2 ≤ V n-V 0 := by
  induction n with
  | zero => simp
  | succ n ih =>
    have prev := ih (fun t ht => tower t (Nat.lt_succ_of_lt ht))
      (fun t ht => growth t (Nat.lt_succ_of_lt ht))
    rw [sum_range_succ]
    linarith only [prev, tower n (Nat.lt_succ_self n), growth n (Nat.lt_succ_self n)]

/-- The local Newton recurrence gives a deterministic tracking bound. -/
theorem follow (n : ℕ) (e d : ℕ → ℝ)
    (nonneg : ∀ t, 0 ≤ e t)
    (step : ∀ t < n, e (t+1) ≤ (e t+d t)/2) :
    (∑ t ∈ range n, (e (t+1))^2) + (e n)^2 ≤
      (e 0)^2 + ∑ t ∈ range n, (d t)^2 := by
  induction n with
  | zero => simp
  | succ n ih =>
    have prev := ih fun t ht => step t (Nat.lt_succ_of_lt ht)
    have bound := pow_le_pow_left₀ (nonneg (n+1)) (step n (Nat.lt_succ_self n)) 2
    rw [sum_range_succ, sum_range_succ]
    linarith only [prev, bound, sq_nonneg (e n-d n)]

/-- The numerator of the true rate derivative in 361. -/
theorem landing_change (p : ℝ) (hp : 0 < p) :
    5/4-2*p/(p+1/4)+(p+1/4)*(5/4+p)*(-1/2)/(p+1/4)^2 = -5/4 := by
  have h : 0 < p+1/4 := by linarith
  field_simp
  ring

theorem gain_bit (x y z : ℝ) (hx : 0 ≤ x) :
    1/(1+x)*x*(-1/15)+x/(3*(1+x))*y*(3/5)
      +2*x/(3*(1+x))*z*(-2/5) = x/(15*(1+x))*(-1+3*y-4*z) := by
  have h : 0 < 1+x := by linarith
  field_simp
  ring

def slope (p a : ℝ) := a*p*(1-p)
def curvature (p a : ℝ) := a^2*p*(1-p)*(1-2*p)

/-- Product and quotient rules evaluated at the full-support base. -/
theorem interior :
    let x : ℝ := 1/2
    let y : ℝ := 1/24
    let z : ℝ := 1/32
    let q := x/(1+x)
    let q' := slope x 29/(1+x)^2
    let q'' := curvature x 29/(1+x)^2 - 2*(slope x 29)^2/(1+x)^3
    let f := -1+3*y-4*z
    let f' := 3*slope y 16-4*slope z (-64)
    let f'' := 3*curvature y 16-4*curvature z (-64)
    q*f/15 = -1/45 ∧ (q'*f+q*f')/15 = 0 ∧
      (q''*f+2*q'*f'+q*f'')/15 = -1409/405 ∧
      1/15-q*f/15 = 4/45 := by
  norm_num [slope, curvature]

end
end ActorResponse
