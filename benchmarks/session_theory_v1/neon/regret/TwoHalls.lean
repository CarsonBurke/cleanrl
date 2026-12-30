import SmallMemoryPay

/-! Two halls. The one-step comparison is scaled by j to clear the
denominator. The calendar argument takes the coupled probability and
stopped-pay estimates as hypotheses. -/
namespace TwoHalls
open Finset
noncomputable section

def advance (k j b : ℝ) := -(2*k+1)*b*j + 2*k*(k+1)*b

theorem contact (j b : ℝ) : advance j j b = j*b := by unfold advance; ring

/-- For the higher indices it suffices that g_j ≥ 2k(k+1)g_k. -/
theorem other (k j b a : ℝ) (hk : 0 < k) (hj : 1 ≤ j) (hb : 0 < b) (ha : 0 < a)
    (sep : k+1 ≤ j ∨ (j < k ∧ 2*k*(k+1)*b ≤ a)) :
    advance k j b < j*a := by
  unfold advance
  have h : 0 < (2*k+1)*b := by positivity
  rcases sep with h1 | h1
  · have h2 := mul_le_mul_of_nonneg_left h1 h.le
    have h3 : 0 < (k+1)*b := by positivity
    have h4 : 0 < j*a := by positivity
    linarith
  · have h2 := mul_le_mul_of_nonneg_right hj ha.le
    have h3 : 0 < (2*k+1)*b*j := by positivity
    linarith [h1.2]

/-- A high miss rate costs the corresponding body. Otherwise the
alternating arrivals cost the null body. All quantities are expectations. -/
theorem calendar (n : ℕ) (hn : 8 ≤ (n : ℝ)) (early miss regret : ℕ → ℝ)
    (changes base : ℝ)
    (he : ∀ j ∈ range n, early j ≤ 1/64)
    (hr : ∀ j ∈ range n, (n : ℝ) * miss j - 1 ≤ regret j)
    (hc : (n : ℝ) - 1 - 2 * ∑ j ∈ range n, (early j + miss j) ≤ changes)
    (hp : changes / 4 ≤ base) :
    (n : ℝ)/16 ≤ base ∨ ∃ j ∈ range n, (n : ℝ)/16 ≤ regret j := by
  by_cases h : ∃ j ∈ range n, (1:ℝ)/4 ≤ miss j
  · obtain ⟨j, hj, hm⟩ := h
    have h' := mul_le_mul_of_nonneg_left hm (Nat.cast_nonneg (α := ℝ) n)
    exact Or.inr ⟨j, hj, by linarith [hr j hj]⟩
  have small : ∑ j ∈ range n, (early j + miss j) ≤
      ∑ _j ∈ range n, ((1:ℝ)/64 + 1/4) := by
    apply sum_le_sum
    intro j hj
    have hm : miss j < 1/4 := lt_of_not_ge fun hg => h ⟨j, hj, hg⟩
    exact add_le_add (he j hj) hm.le
  simp only [sum_const, card_range, nsmul_eq_mul] at small
  exact Or.inl (by linarith)

end
end TwoHalls

#print axioms TwoHalls.contact
#print axioms TwoHalls.other
#print axioms TwoHalls.calendar

namespace TwoHalls

/-- A row supporting a surviving point u in the anchor's cell.
da and dz are conditional increments of the two fixed biases.
nu and na include the gain subtraction but exclude immediate pay. -/
theorem row_bound (pay ga gz optimum da dz nu err width : ℝ)
    (anchor : optimum ≤ ga) (center : gz - err ≤ ga)
    (tilt : 2*width - 6*err ≤ (da-ga)-(dz-gz))
    (close : -width ≤ (da-ga)-nu) (tight : -2*err ≤ pay + nu) :
    -(3*da-dz)/2 - 11*err/2 ≤ pay - optimum := by
  linarith

end TwoHalls

#print axioms TwoHalls.row_bound
