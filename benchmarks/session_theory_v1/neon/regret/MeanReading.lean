import SmallMemoryPay

/-! A common two-place prior and a moving maximum of martingale gains.
The information restriction and the geometric covering are by hand. -/
namespace MeanReading

/-- For at least one row left after entry, a poor leaf returns immediately.
An entry on the last row is dominated by staying. -/
noncomputable def entry (T k : ℝ) : ℝ :=
  k / 2 + ((T-k-1) + (T-k-2)/2) / 2

theorem fair (T : ℝ) (hT : 4 ≤ T) :
    (1 + (-1/2) : ℝ)/2 < 1/2 ∧
    T/2 ≤ entry T 0 ∧
    (∀ k : ℝ, 0 ≤ k → entry T k = entry T 0 - k/4 ∧ entry T k ≤ entry T 0) ∧
    entry T 0 - T/2 = T/4 - 1 ∧ ((T-1) + T/2)/2 - entry T 0 = 1/2 := by
  unfold entry
  refine ⟨by norm_num, by linarith, ?_, by ring, by ring⟩
  intro k hk
  exact ⟨by ring, by linarith⟩

/-- For two possible rich leaves, the same two pairs survive every
hub pay c below one. Both mean entry scores can be made strictly worse. -/
theorem two_leaves (p : ℝ) (hp : 0 < p) (hp' : p < 1) :
    ∃ c : ℝ, 0 < c ∧ c < 1 ∧ p - (1-p) < c ∧ 1-p-p < c := by
  refine ⟨max p (1-p), lt_of_lt_of_le hp (le_max_left _ _), max_lt hp' ?_,
    lt_of_lt_of_le ?_ (le_max_left _ _), lt_of_lt_of_le ?_ (le_max_right _ _)⟩ <;>
    linarith

/-- oldNext is the conditional mean of the next maximum before exclusions.
L is a scalar dual weight. The row error e and comparator error e' are
separate. Neither maximizing witness needs to persist to the next row. -/
theorem potential (L H gain oracle alt bias other pay nextBias
    oldNext newNext drop e e' : ℝ)
    (pos : 0 < L)
    (near : oracle - e' ≤ alt)
    (support : L*alt + other ≤ L*gain + bias)
    (width : bias-other ≤ H)
    (tight : gain - e ≤ pay + nextBias - bias)
    (mart : L*gain + nextBias ≤ oldNext)
    (removed : oldNext ≤ newNext + drop) :
    oracle-pay ≤ newNext - (L*gain+bias) + drop + H/L + e + e' := by
  have gap : alt-gain ≤ H/L := (le_div_iff₀ pos).2 (by linarith)
  linarith

end MeanReading

#print axioms MeanReading.fair
#print axioms MeanReading.two_leaves
#print axioms MeanReading.potential
