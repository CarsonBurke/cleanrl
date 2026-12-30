import SmallMemoryPay

/-!
When a distinction can reopen. The gain and frequency identities on the
common fine states are premises. The serial example tests unilateral changes.
-/
namespace ReopenPrice
open Finset
noncomputable section
variable {I : Type*} [Fintype I]

/-- p, q and d denote old, new and reference frequencies. M is the best
advantage and A the advantage of the realized replacement. -/
theorem step (p q d M A : I → ℝ) (g g' α β K L E : ℝ)
    (ha : 0 ≤ α) (hb : 0 ≤ β)
    (top : ∀ i, 0 ≤ M i) (best : ∀ i, A i ≤ M i)
    (cover : ∀ i, 0 < M i → β*d i ≤ q i)
    (overlap : ∀ i, A i < M i → q i ≤ K*p i)
    (refGap : g ≤ ∑ i, d i*M i)
    (improve : g-g' = α * ∑ i, q i*A i)
    (loss : L+E = ∑ i, p i*(M i-A i)) :
    g' ≤ (1-α*β)*g + α*K*(L+E) := by
  have lower : β*g ≤ ∑ i, q i*M i := by
    refine le_trans (mul_le_mul_of_nonneg_left refGap hb) ?_
    rw [mul_sum]
    refine sum_le_sum fun i _ => ?_
    rcases (top i).eq_or_lt with h | h
    · simp [← h]
    · rw [← mul_assoc]
      exact mul_le_mul_of_nonneg_right (cover i h) (top i)
  have upper : (∑ i, q i*(M i-A i)) ≤ K*(L+E) := by
    rw [loss, mul_sum]
    refine sum_le_sum fun i _ => ?_
    rcases (best i).eq_or_lt with h | h
    · simp [h]
    · rw [← mul_assoc]
      exact mul_le_mul_of_nonneg_right (overlap i h) (sub_nonneg.mpr (best i))
  simp only [mul_sub, sum_sub_distrib] at upper
  have bound : β*g - K*(L+E) ≤ ∑ i, q i*A i := by linarith only [lower, upper]
  linarith only [mul_le_mul_of_nonneg_left bound ha, improve]

/-- Keep the end gap to avoid any infinite-series hypothesis. -/
theorem total (n : ℕ) (g L E : ℕ → ℝ) (α β K : ℝ)
    (progress : ∀ t < n, g (t+1) ≤ (1-α*β)*g t + α*K*(L t+E t)) :
    α*β*(∑ t ∈ range n, g t) + g n ≤
      g 0 + α*K*∑ t ∈ range n, (L t+E t) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have prev := ih fun t ht => progress t (Nat.lt_succ_of_lt ht)
    rw [sum_range_succ, sum_range_succ]
    linarith only [prev, progress n (Nat.lt_succ_self n)]

/-- Take wait t j to be the indicator of a delayed distinction j at t.
This also covers fractional charges and repeated delays. -/
theorem delays (n : ℕ) (L : ℕ → ℝ) (B : I → ℝ) (wait : ℕ → I → ℝ)
    (bound : ∀ t < n, L t ≤ ∑ j, B j*wait t j) :
    (∑ t ∈ range n, L t) ≤ ∑ j, B j*(∑ t ∈ range n, wait t j) := by
  simp only [mul_sum]
  rw [sum_comm (s := (univ : Finset I))]
  exact sum_le_sum fun t ht => bound t (mem_range.mp ht)

/-- gap i j is the loss at i of using the best act at j. The symmetric
sum of these losses is bounded by the oscillation of the row difference. -/
theorem contrasts (w : I → ℝ) (gap osc : I → I → ℝ) (L : ℝ)
    (pos : ∀ i, 0 ≤ w i)
    (cell : L ≤ ∑ i, ∑ j, w i*w j*gap i j)
    (contrast : ∀ i j, gap i j + gap j i ≤ osc i j) :
    2*L ≤ ∑ i, ∑ j, w i*w j*osc i j := by
  have flip : (∑ i, ∑ j, w i*w j*gap j i) =
      ∑ i, ∑ j, w i*w j*gap i j := by
    rw [sum_comm]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  have bound : (∑ i, ∑ j, w i*w j*(gap i j + gap j i)) ≤
      ∑ i, ∑ j, w i*w j*osc i j :=
    sum_le_sum fun i _ => sum_le_sum fun j _ =>
      mul_le_mul_of_nonneg_left (contrast i j) (mul_nonneg (pos i) (pos j))
  simp only [mul_add, sum_add_distrib] at bound
  linarith only [cell, bound, flip]

/-- g is the indicator of G. A decision that misses does not enter G,
and G always exits. The potential is half the G indicator. -/
theorem decision_bill (n : ℕ) (g miss r : ℕ → ℝ)
    (flow : ∀ t < n, g (t+1) = 1 - g t - miss t)
    (pay : ∀ t < n, g t*r t = r t) :
    (∑ t ∈ range n, (1/2-r t)) =
    (∑ t ∈ range n, (miss t/2+g t*(1-r t))) + (g n-g 0)/2 := by
  induction n with
  | zero => simp
  | succ n ih =>
    have prev := ih (fun t ht => flow t (Nat.lt_succ_of_lt ht))
      (fun t ht => pay t (Nat.lt_succ_of_lt ht))
    rw [sum_range_succ, sum_range_succ]
    linarith only [prev, flow n (Nat.lt_succ_self n), pay n (Nat.lt_succ_self n)]

/-- With U fixed, one sign in the product WV is missing. Average over it
and over the visible sign. The best read has to give U for both signs. -/
theorem unilateral (D c u a b : ℝ) (hc : 0 < c)
    (ha : u*a ≤ 1) (hb : u*b ≤ 1)
    (keep : c ≤ (a*(c*u+D)+a*(c*u-D)+b*(c*u-D)+b*(c*u+D))/4) :
    u*a = 1 ∧ u*b = 1 := by
  have h : 1+1 ≤ u*a+u*b := by
    apply le_of_mul_le_mul_left _ hc
    linarith only [keep]
  constructor <;> linarith only [h, ha, hb]

/-- The two signs of U times WV. -/
theorem joint (D c : ℝ) (hc : c < D) :
    (D+c+(D-c))/2 = D ∧ c < (D+c+(D-c))/2 := by
  constructor <;> linarith only [hc]

/-- Conditional squared loss of a scalar difference of slopes. -/
theorem spread (p e : I → ℝ) (m : ℝ) (mass : ∑ i, p i = 1)
    (mean : ∑ i, p i*e i = m) :
    (∑ i, p i*(e i)^2) = m^2 + ∑ i, p i*(e i-m)^2 := by
  have eq (i : I) : p i*(e i-m)^2 =
      p i*(e i)^2 - (p i*e i)*(2*m) + p i*m^2 := by ring
  simp only [eq, sum_add_distrib, sum_sub_distrib, ← sum_mul, mass, mean]
  ring

/-- After source and score centering, the same scalar cancels on the
whole prefix, even when computed from the prefix itself. -/
theorem centered (v z r : I → ℝ) (c : ℝ)
    (hv : ∑ i, v i = 0) (hz : ∑ i, z i = 0) :
    (∑ i, (v i+z i)*(r i-c)) = ∑ i, (v i+z i)*r i := by
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, sum_add_distrib, hv, hz,
    add_zero, zero_mul, sub_zero]

/-- k is the current total credit and r the fitted residual. dz is a
change in incoming credit and dh a change in source minus arrival worth.
The two orthogonalities follow from the forward and transpose equations. -/
theorem prefix_product (k r dz dh : I → ℝ)
    (forward : ∑ i, dz i*r i = 0) (adjoint : ∑ i, k i*dh i = 0) :
    (∑ i, (k i+dz i)*(r i-dh i)) - (∑ i, k i*r i) = -(∑ i, dz i*dh i) := by
  simp only [mul_sub, add_mul, sum_add_distrib, sum_sub_distrib, forward, adjoint]
  ring

/-- Scalar version of the centered prefix statistic. -/
def fit (base M b c w a : ℝ) := base + a*b + c*w - a*M*w

theorem product (base M b c w a f g : ℝ)
    (forward : M*w = b) (adjoint : M*a = c) :
    fit base M b c (w+f) (a+g) - fit base M b c w a = -g*M*f := by
  rw [← forward, ← adjoint]
  unfold fit
  ring

end
end ReopenPrice
