import Mathlib.Tactic

/-!
# Paying for a reading with a delayed drop in squared error

The comparison error can be extended by zero past the horizon in the
proof. The sum bound itself allows any nonnegative decreasing extension.
-/

namespace ForceDisclosure
open Finset

/-- The old row sees only the component removed by the later projection. -/
theorem row {D J : Type*} [Fintype D] [Fintype J]
    (A : (D → ℝ) →ₗ[ℝ] (J → ℝ)) (e f : D → ℝ) {L : ℝ}
    (horth : f ⬝ᵥ (e - f) = 0) (hzero : A f = 0)
    (hbound : ∀ x, ∑ j, (A x j) ^ 2 ≤ L * ∑ i, (x i) ^ 2) :
    ∑ j, (A e j) ^ 2 ≤ L * ((∑ i, (e i) ^ 2) - ∑ i, (f i) ^ 2) := by
  have hpy : ∑ i, ((e - f) i) ^ 2 = (∑ i, (e i) ^ 2) - ∑ i, (f i) ^ 2 := by
    simp only [sq]
    change (e - f) ⬝ᵥ (e - f) = e ⬝ᵥ e - f ⬝ᵥ f
    rw [sub_dotProduct, horth, sub_zero, dotProduct_sub, dotProduct_comm e f]
    rw [dotProduct_sub, sub_eq_zero] at horth
    rw [horth]
  have h := hbound (e - f)
  rwa [map_sub, hzero, sub_zero, hpy] at h

/-- In the sum of the delayed drops only the first and last d terms remain. -/
theorem delayed {T d : ℕ} (energy bill : ℕ → ℝ) {L : ℝ}
    (hL : 0 ≤ L) (hmono : Antitone energy) (hnn : ∀ t, 0 ≤ energy t)
    (hrow : ∀ t < T, bill t ≤ L * (energy t - energy (t+d))) :
    ∑ t ∈ Finset.range T, bill t ≤ (d : ℝ) * L * energy 0 := by
  have hshift := sum_range_add energy d T
  rw [Nat.add_comm d T, sum_range_add energy T d] at hshift
  simp_rw [Nat.add_comm d] at hshift
  have hfirst : ∑ t ∈ range d, energy t ≤ (d : ℝ) * energy 0 := by
    simpa using sum_le_sum (s := range d) (fun t _ => hmono (Nat.zero_le t))
  have hlast : 0 ≤ ∑ t ∈ range d, energy (T + t) := sum_nonneg fun _ _ => hnn _
  refine (sum_le_sum (s := range T) (fun t ht => hrow t (mem_range.mp ht))).trans ?_
  rw [← mul_sum, sum_sub_distrib, mul_comm (d : ℝ) L, mul_assoc]
  exact mul_le_mul_of_nonneg_left (by linarith only [hshift, hfirst, hlast]) hL

#print axioms row
#print axioms delayed

end ForceDisclosure
