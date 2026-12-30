import SmallMemoryPay

/-! A final row type can expose any earlier row at the unique best fit. -/
namespace PrefixRest

noncomputable def row (a e w : ℝ) := 1 - a^2/2 + e + a*w

noncomputable def last (a w : ℝ) := 1 + a^2/2 + a - w

/-- The chosen line still wins over every other old line at its crossing.
The mesh is h, the two intercepts need only one-sided bounds. -/
theorem crossing (a b e f h t : ℝ) (ha : 0 < a) (hb : 0 ≤ b)
    (hh : 0 < h) (hd : h^2 ≤ (a-b)^2)
    (he : 0 ≤ e) (hf : f ≤ h^2/8)
    (ht : (1+a)*t = e) :
    row a e (a-t) = last a (a-t) ∧ row b f (a-t) < row a e (a-t) := by
  have ht0 : 0 ≤ t := by
    by_contra! hneg
    linarith [mul_neg_of_pos_of_neg (show 0 < 1+a by linarith) hneg]
  unfold row last
  constructor
  · linarith
  · nlinarith [mul_nonneg hb ht0,
      sq_pos_of_pos hh]

/-- At the crossing, two supporting lines certify the unique minimum.
For the range take k=0 and use the zero row. For the centred maximum
subtract the affine mean with slope k. -/
theorem unique (a e k u w best now : ℝ)
    (hl : -1 < k) (hr : k < a) (hne : w ≠ u)
    (h₁ : best = row a e u - k*u) (h₂ : best = last a u - k*u)
    (h₃ : row a e w - k*w ≤ now) (h₄ : last a w - k*w ≤ now) :
    best < now := by
  unfold row last at *
  rcases lt_or_gt_of_ne hne with h | h
  · linarith [mul_pos (sub_pos.mpr hl) (sub_pos.mpr h)]
  · linarith [mul_pos (sub_pos.mpr hr) (sub_pos.mpr h)]

end PrefixRest
#print axioms PrefixRest.crossing
#print axioms PrefixRest.unique
