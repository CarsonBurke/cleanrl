import SmallMemoryPay

/-! Fractional Hamming distance and the coupled loss bound.
Packing, averaging over labels and coupling are handled separately. -/
namespace HammingWorth
open Finset
noncomputable section

variable {I : Type*} [Fintype I]

def dot (x y : I → ℝ) := ∑ i, x i * y i

def dist (x y : I → ℝ) := ∑ i, (1 - x i * y i) / 2

def sign (x : I → ℝ) := ∀ i, x i = 1 ∨ x i = -1

theorem linear (x y : I → ℝ) :
    dist x y = ((Fintype.card I : ℝ) - dot x y) / 2 := by
  unfold dist dot
  simp only [div_eq_mul_inv, ← sum_mul, sum_sub_distrib]
  simp

theorem self (x : I → ℝ) (hx : sign x) : dist x x = 0 := by
  apply sum_eq_zero
  intro i _
  rcases hx i with h | h <;> rw [h] <;> norm_num

theorem triangle (x y j : I → ℝ) (hx : sign x) (hy : sign y) (hj : sign j) :
    dist x j ≤ dist x y + dist y j := by
  unfold dist
  rw [← sum_add_distrib]
  apply sum_le_sum
  intro i _
  rcases hx i with a | a <;> rcases hy i with b | b <;> rcases hj i with c | c <;>
    rw [a,b,c] <;> norm_num

/-- At most half the labels have been reached in expectation each
row through u. paid t is pay averaged over the hidden location. -/
theorem early (u : ℕ) (paid seen : ℕ → ℝ) (opt : ℝ)
    (best : (u : ℝ) - 1 ≤ opt)
    (coupled : ∀ t ∈ range u, paid t ≤ seen t + (1-seen t)*(3/4))
    (few : ∀ t ∈ range u, seen t ≤ 1/2) :
    (u : ℝ)/8 - 1 ≤ opt - ∑ t ∈ range u, paid t := by
  have h : ∑ t ∈ range u, paid t ≤ ∑ _t ∈ range u, (7/8 : ℝ) := by
    exact sum_le_sum fun t ht => by linarith [few t ht, coupled t ht]
  simp only [sum_const, card_range, nsmul_eq_mul] at h
  linarith

end
end HammingWorth
#print axioms HammingWorth.linear
#print axioms HammingWorth.self
#print axioms HammingWorth.triangle
#print axioms HammingWorth.early
