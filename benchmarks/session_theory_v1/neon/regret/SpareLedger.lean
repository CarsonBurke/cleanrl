import SmallMemoryPay

/-! 495 at the level of expectations. Cell weights may be unnormalized.
A maximizing index is supplied at each of the finitely many posteriors. -/
namespace SpareLedger
open Finset

theorem ledger (m : ℕ) (full : ℝ) (pre post pay : ℕ → ℝ)
    (terminal : pre m = 0) :
    full - ∑ t ∈ range m, pay t =
      (full - pre 0) +
      (∑ t ∈ range m, (pre t - post t)) +
      ∑ t ∈ range m, (post t - pay t - pre (t+1)) := by
  have tel (n : ℕ) :
      (∑ t ∈ range n, (pre t - post t)) +
        (∑ t ∈ range n, (post t - pay t - pre (t+1))) =
      pre 0 - pre n - ∑ t ∈ range n, pay t := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ, sum_range_succ, sum_range_succ]
      linarith only [ih]
  linarith only [tel m, terminal]

/-- The Jensen gap in one merged cell is exactly the mean price of
using the same continuation at all its finer beliefs. -/
theorem maxCell {I W K : Type*} [Fintype I] [Fintype W]
    (p : I → ℝ) (b : I → W → ℝ) (alpha : K → W → ℝ)
    (fine : I → K) (coarse : K) (hp : ∀ i, 0 ≤ p i)
    (hf : ∀ i k, ∑ w, b i w * alpha k w ≤ ∑ w, b i w * alpha (fine i) w)
    (hc : ∀ k, ∑ w, (∑ i, p i * b i w) * alpha k w ≤
      ∑ w, (∑ i, p i * b i w) * alpha coarse w) :
    let gap := (∑ i, p i * ∑ w, b i w * alpha (fine i) w) -
      ∑ w, (∑ i, p i * b i w) * alpha coarse w
    0 ≤ gap ∧ gap = ∑ i, p i * ∑ w, b i w * (alpha (fine i) w - alpha coarse w) ∧
    ∀ k, gap ≤ ∑ i, p i * ∑ w, b i w * (alpha (fine i) w - alpha k w) := by
  have mean (k : K) :
      (∑ w, (∑ i, p i * b i w) * alpha k w) =
      ∑ i, p i * ∑ w, b i w * alpha k w := by
    simp_rw [sum_mul, mul_sum, mul_assoc]
    rw [sum_comm]
  have eq (k : K) :
      (∑ i, p i * ∑ w, b i w * (alpha (fine i) w - alpha k w)) =
      (∑ i, p i * ∑ w, b i w * alpha (fine i) w) -
        ∑ w, (∑ i, p i * b i w) * alpha k w := by
    simp only [mul_sub, sum_sub_distrib, mean k]
  dsimp only
  refine ⟨?_, (eq coarse).symm, ?_⟩
  · rw [mean coarse]
    exact sub_nonneg.mpr (sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hf i coarse) (hp i))
  · intro k
    rw [eq k]
    exact sub_le_sub_left (hc k) _

end SpareLedger
#print axioms SpareLedger.ledger
#print axioms SpareLedger.maxCell
