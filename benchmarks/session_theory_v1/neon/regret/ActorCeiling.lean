import SmallMemoryPay

/-! One hidden choice in a saddle for the Bellman upper score. -/
namespace ActorCeiling

noncomputable def score (w p : ℝ) : ℝ :=
  2/3 + 4/3 * max (p*(1+w) + (1-p)*(-w) - 1) (max (-w) w)

theorem badSaddle (w p : ℝ) (hp : p ≤ 1) :
    score 0 p = score 0 0 ∧ score 0 0 ≤ score w 0 := by
  have eq (q : ℝ) (hq : q ≤ 1) : score 0 q = 2/3 := by
    simp only [score, add_zero, neg_zero, mul_zero, mul_one, max_self]
    rw [max_eq_right (sub_nonpos.mpr hq)]
    ring
  rw [eq p hp, eq 0 (by norm_num)]
  refine ⟨rfl, ?_⟩
  have hn : 0 ≤ max (-w) w := by linarith [le_max_left (-w) w, le_max_right (-w) w]
  unfold score
  exact le_add_of_nonneg_right (mul_nonneg (by norm_num) (hn.trans (le_max_right _ _)))

/-- An increase at a current state also weakly raises all next targets. -/
theorem current (base now later b b' H : ℝ) (h : now < later)
    (hb : b ≤ b') (hp : 0 ≤ H) :
    base + now + 2*H*b < base + later + 2*H*b' := by
  linarith [mul_le_mul_of_nonneg_left hb hp]

/-- L is the slope of the mean score, H the mean remaining time.
The inequalities on b come from the two exit acts. -/
theorem long (w L H e b : ℝ)
    (hb : 0 ≤ b) (hc : e*(1-w) ≤ b)
    (hp : 0 < H) (hl : 0 < L) (hh : L < H*e)
    (beats : L*(w-1) + H*b ≤ 0) : w = 1 := by
  have hw : w ≤ 1 := by
    by_contra! h
    linarith [mul_pos hl (sub_pos.mpr h), mul_nonneg hp.le hb]
  by_contra h
  linarith [mul_lt_mul_of_pos_right hh (sub_pos.mpr (lt_of_le_of_ne hw h)),
    mul_le_mul_of_nonneg_left hc hp.le]

end ActorCeiling
#print axioms ActorCeiling.badSaddle
#print axioms ActorCeiling.current
#print axioms ActorCeiling.long

namespace ActorCeiling

/-- Fixed-actor minimization and exact greediness imply joint optimality.
The mean over rows controls every excess because each row has mass. -/
theorem rest {I : Type*} [Fintype I] (p excess : I → ℝ)
    (pos : ∀ i, 0 < p i) (upper : ∀ i, 0 ≤ excess i)
    (base achieved atTruth : ℝ)
    (greedy : base + ∑ i, p i * excess i ≤ achieved)
    (minimizes : achieved ≤ atTruth)
    (comparison : atTruth ≤ base) : ∀ i, excess i = 0 := by
  intro i
  have h := Finset.single_le_sum
    (f := fun j => p j * excess j)
    (fun j _ => mul_nonneg (pos j).le (upper j)) (Finset.mem_univ i)
  by_contra hn
  have hi := mul_pos (pos i) (lt_of_le_of_ne (upper i) (Ne.symm hn))
  linarith

/-- A state table with nonnegative total excess s bounds the score
error by s plus the residual. The actor term can lose at most one
residual on the left and gain one fit error on the right. -/
theorem place (s residual score actor e : ℝ)
    (approx : score ≤ residual + s)
    (greedy : -residual ≤ actor)
    (comparison : s + 2*residual + actor ≤ 3*e) :
    score ≤ 3*e := by linarith

end ActorCeiling
#print axioms ActorCeiling.rest
#print axioms ActorCeiling.place
