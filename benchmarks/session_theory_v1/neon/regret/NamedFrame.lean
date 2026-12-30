import SmallMemoryPay

/-! A cap on hidden contents limits the probabilities of distinct period words.
For each law, bound its *whole* string using one of the possible alignments,
then take the mixture. Different laws may have different bad alignments. -/
namespace NamedFrame
open Finset
noncomputable section

variable {S R H : Type*} [Fintype S] [Fintype R]

/-- p i r is the probability of rotation r from state i. A posterior over
states cannot beat the best starting state for that rotation. -/
theorem weak_rotation (p : S → R → ℝ)
    (nn : ∀ i r, 0 ≤ p i r) (mass : ∀ i, ∑ r, p i r ≤ 1)
    [Nonempty R] :
    ∃ r, ∀ i, p i r ≤ (Fintype.card S : ℝ) / Fintype.card R := by
  have total : ∑ r, ∑ i, p i r ≤ (Fintype.card S : ℝ) := by
    rw [sum_comm]
    exact (sum_le_sum (s := univ) (fun i _ => mass i)).trans (by simp)
  have pos : (0 : ℝ) < Fintype.card R := by
    exact_mod_cast Fintype.card_pos
  have small : ∃ r, ∑ i, p i r ≤ (Fintype.card S : ℝ) / Fintype.card R := by
    by_contra h
    have large (r : R) : (Fintype.card S : ℝ) / Fintype.card R < ∑ i, p i r :=
      lt_of_not_ge (fun le => h ⟨r, le⟩)
    have bad := sum_lt_sum_of_nonempty univ_nonempty (fun r _ => large r)
    rw [sum_const, card_univ, nsmul_eq_mul, mul_div_cancel₀ _ pos.ne'] at bad
    exact (not_lt_of_ge total) bad
  obtain ⟨r, hr⟩ := small
  exact ⟨r, fun i => (single_le_sum (f := fun k => p k r)
    (fun k _ => nn k r) (mem_univ i)).trans hr⟩

/-- Use one rotation repeatedly on disjoint blocks under each fixed law.
The alignment hypothesis only requires the indicated number of complete
copies. The mixture need not itself be a finite-state process. -/
theorem mixture [Nonempty R] [Fintype H] (p : H → S → R → ℝ)
    (nn : ∀ h i r, 0 ≤ p h i r) (mass : ∀ h i, ∑ r, p h i r ≤ 1)
    (w likelihood : H → ℝ) (wp : ∀ h, 0 ≤ w h) (wt : ∑ h, w h = 1)
    (n : ℕ) (align : ∀ h r (b : ℝ), 0 ≤ b → (∀ i, p h i r ≤ b) →
      likelihood h ≤ b^n) :
    (∑ h, w h * likelihood h) ≤ ((Fintype.card S : ℝ) / Fintype.card R)^n := by
  let b := (Fintype.card S : ℝ) / Fintype.card R
  have each (h : H) : likelihood h ≤ b^n := by
    obtain ⟨r, hr⟩ := weak_rotation (p h) (nn h) (mass h)
    exact align h r b (by unfold b; positivity) hr
  have bound := sum_le_sum (s := univ) (fun h _ => mul_le_mul_of_nonneg_left (each h) (wp h))
  rwa [← sum_mul, wt, one_mul] at bound

#print axioms mixture
end
end NamedFrame
