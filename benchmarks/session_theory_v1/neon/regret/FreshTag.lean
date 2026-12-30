import SmallMemoryPay

/-! Exchange of two untouched items leaves the prefix fixed.
Multiplying by any function of the tag includes conditioning on it. -/
namespace FreshTag
open Finset

theorem same {Ω C Y : Type*} [Fintype Ω]
    (p : Ω → ℝ) (code : Ω → C) (x y : Ω → Y)
    (swap : Equiv.Perm Ω) (mass : ∀ i, p (swap i) = p i)
    (past : ∀ i, code (swap i) = code i) (fresh : ∀ i, x (swap i) = y i)
    (score : C → Y → ℝ) :
    ∑ i, p i * score (code i) (x i) =
      ∑ i, p i * score (code i) (y i) := by
  calc
    _ = ∑ i, p (swap i) * score (code (swap i)) (x (swap i)) :=
      (Equiv.sum_comp swap (fun i => p i * score (code i) (x i))).symm
    _ = _ := by simp_rw [mass, past, fresh]

/-- Equality after symmetrizing at each histogram suffices for every
law whose mass per string depends only on that histogram. -/
theorem hist {Ω C : Type*} [Fintype Ω] [Fintype C] [DecidableEq C]
    (tag : Ω → C) (p : C → ℝ) (f g : Ω → ℝ)
    (agree : ∀ c, ∑ i, (if tag i = c then f i else 0) =
      ∑ i, (if tag i = c then g i else 0)) :
    ∑ i, p (tag i) * f i = ∑ i, p (tag i) * g i := by
  have split (h : Ω → ℝ) :
      ∑ c, p c * ∑ i, (if tag i = c then h i else 0) =
      ∑ i, p (tag i) * h i := by
    simp_rw [mul_sum, mul_ite, mul_zero]
    rw [sum_comm]
    simp
  rw [← split f, ← split g]
  exact sum_congr rfl fun c _ => by rw [agree c]

end FreshTag
#print axioms FreshTag.same
#print axioms FreshTag.hist
