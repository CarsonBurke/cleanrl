import SmallMemoryPay

/-! Lived terminal counts at the wrong rest, and the finite weighted
inequality for Bellman residual spans under interpolation. -/
namespace SpanRest
open Finset

theorem persist (p w : ℝ) (hp : 0 ≤ p) (hrare : p ≤ 1/8)
    (root : 1 + w + 4*p*w = 0) :
    -1 ≤ w ∧ w ≤ -2/3 ∧ 1 + 2*w < 0 := by
  have hw : w ≤ -2/3 := by
    by_contra! h
    nlinarith [mul_pos (show 0 < 1+4*p by linarith) (show 0 < w+2/3 by linarith)]
  exact ⟨by nlinarith [mul_nonpos_of_nonneg_of_nonpos hp (show w ≤ 0 by linarith)],
    hw, by linarith⟩

/-- a is the old span, b the comparison span, c the interpolated span.
H is the sum of old and comparison spans remaining. -/
theorem weighted (a b c H : ℕ → ℝ) (t : ℝ) (n : ℕ)
    (tail : ∀ i < n, H i = a i + b i + H (i+1))
    (step : ∀ i < n, c i ≤ (1-t)*a i + t*b i + t*H (i+1)) :
    (∑ i ∈ range n, (2:ℝ)^i * (c i - a i - 2*t*b i)) ≤
      t * (2^n * H n - H 0) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have prev := ih (fun i hi => tail i (Nat.lt_succ_of_lt hi))
      (fun i hi => step i (Nat.lt_succ_of_lt hi))
    have hs := mul_le_mul_of_nonneg_left (step n (Nat.lt_succ_self n))
      (show 0 ≤ (2:ℝ)^n by positivity)
    have he := congrArg (fun x : ℝ => t * 2^n * x) (tail n (Nat.lt_succ_self n))
    rw [sum_range_succ, pow_succ]
    linarith only [prev, hs, he]

end SpanRest
#print axioms SpanRest.persist
#print axioms SpanRest.weighted
