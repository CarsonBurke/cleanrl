import FactSlope

/-! One actual report changes pay q by k*b and landing P by k*z'.
For A = I-P and y = A^{-1} k, verify the updated worth directly. -/
namespace WorthPush
open Finset
noncomputable section
variable {I : Type*} [Fintype I]

theorem push (A : I → I → ℝ) (k q w y z : I → ℝ) (b : ℝ)
    (base : ∀ i, ∑ j, A i j * w j = q i)
    (solve : ∀ i, ∑ j, A i j * y j = k i)
    (ok : 1 - ∑ j, z j * y j ≠ 0) (i : I) :
    let t := (b + ∑ j, z j * w j) / (1 - ∑ j, z j * y j)
    ∑ j, (A i j - k i * z j) * (w j + t*y j) = q i + k i * b := by
  intro t
  have h : t * (1 - ∑ j, z j * y j) = b + ∑ j, z j * w j :=
    div_mul_cancel₀ _ ok
  calc
    _ = (∑ j, A i j*w j) + t*(∑ j, A i j*y j)
        - k i*((∑ j, z j*w j) + t*(∑ j, z j*y j)) := by
      simp only [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
      apply sum_congr rfl
      intro j _
      ring
    _ = _ := by
      rw [base, solve]
      linarith only [congrArg (fun a : ℝ => k i*a) h]

omit [Fintype I] in
/-- Normalizing each conditional law leaves all body probabilities
unchanged, even for a many-valued choice of worth given the body. -/
theorem preserve {J : Type*} [Fintype J] (p : I → ℝ) (w : I → J → ℝ)
    (prob : ∀ i, ∑ j, w i j = 1) (i : I) :
    ∑ j, p i * w i j = p i := by
  rw [← mul_sum, prob, mul_one]

end
end WorthPush
#print axioms WorthPush.push
#print axioms WorthPush.preserve
#print axioms FactSlope.covariance
