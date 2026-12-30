import SmallMemoryPay

/-! Transferring upper bounds between beliefs at the same decision problem.
The coefficients need not sum to one. The result applies to each common
contingent policy and hence to the supremum over such policies. -/
namespace ConvexCeiling
open Finset
noncomputable section

variable {Θ I : Type*} [Fintype Θ] [Fintype I]

def value (p g : Θ → ℝ) := ∑ x, p x * g x
def excess (p q : Θ → ℝ) := ∑ x, max (p x - q x) 0
def mix (a : I → ℝ) (q : I → Θ → ℝ) := fun x => ∑ i, a i * q i x

theorem transfer (p q g : Θ → ℝ) (B : ℝ)
    (lo : ∀ x, 0 ≤ g x) (hi : ∀ x, g x ≤ B) :
    value p g ≤ value q g + B * excess p q := by
  unfold value excess
  rw [mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun x _ => ?_
  have h := mul_le_mul_of_nonneg_right (le_max_left (p x - q x) 0) (lo x)
  have k := mul_le_mul_of_nonneg_left (hi x) (le_max_right (p x - q x) 0)
  linarith

theorem cover (p q g : Θ → ℝ) (b c : I → Θ → ℝ) (a U : I → ℝ) (B : ℝ)
    (lo : ∀ x, 0 ≤ g x) (hi : ∀ x, g x ≤ B)
    (ha : ∀ i, 0 ≤ a i) (cap : ∀ i, value (b i) g ≤ U i) :
    value p g ≤ (∑ i, a i * (U i + B * excess (c i) (b i))) +
      B * excess q (mix a c) + B * excess p q := by
  have m : value (mix a c) g = ∑ i, a i * value (c i) g := by
    simp only [value, mix, sum_mul, mul_sum, mul_assoc]
    rw [sum_comm]
  refine (transfer p q g B lo hi).trans (add_le_add ?_ le_rfl)
  refine (transfer q (mix a c) g B lo hi).trans (add_le_add ?_ le_rfl)
  rw [m]
  refine sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (ha i)
  exact (transfer (c i) (b i) g B lo hi).trans (add_le_add (cap i) le_rfl)

end
end ConvexCeiling

#print axioms ConvexCeiling.cover
