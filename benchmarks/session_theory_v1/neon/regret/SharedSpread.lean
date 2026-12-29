import Mathlib.Tactic

/-!
# When a Gaussian score abandons its shortest lesson

One shared weight w gives Q₁ = 3w/2 and Q₂ = w. At the only place, pay
has mean zero and variance v > 0. The first target is pay, the second
is pay + 3y/2, with y a copy of w. The true values both correspond to w = 0.

The two population Gaussian scores are added. For each reach separately,
its variance is set to the current mean squared miss. Gradients hold the
target fixed. No sampling errors, Adam or momentum are needed here.
-/

namespace SharedSpread
noncomputable section

def first (v w : ℝ) := v + (3*w/2)^2

def second (v w y : ℝ) := v + (w-3*y/2)^2

def grad (v w y : ℝ) := (9*w/4) / first v w + (w-3*y/2) / second v w y

/-- With the same weights on both reaches, the two terms have restoring sum. -/
theorem raw (w : ℝ) : 9*w/4 + (w-3*w/2) = 7*w/4 := by ring

/-- Exact reversal threshold when the copy equals the weight. -/
theorem reversal {v w : ℝ} (hv : 0 < v) (hw : 0 < w) :
    grad v w w < 0 ↔ 28*v < 9*w^2 := by
  have ha : 0 < first v w := by unfold first; positivity
  have hb : 0 < second v w w := by unfold second; positivity
  have he : grad v w w * (16 * first v w * second v w w) = w*(28*v-9*w^2) := by
    unfold grad
    field_simp
    unfold first second
    ring
  have hp : 0 < 16 * first v w * second v w w := by positivity
  constructor
  · intro h
    by_contra! hs
    linarith only [he, mul_neg_of_neg_of_pos h hp, mul_nonneg hw.le (sub_nonneg.mpr hs)]
  · intro h
    by_contra! hs
    linarith only [he, mul_neg_of_pos_of_neg hw (sub_neg.mpr h), mul_nonneg hs hp.le]

/-- A slow copy may stay in this region for the entire divergent trajectory. -/
def Region (v η α w y : ℝ) : Prop :=
  0 < w ∧ 16*v ≤ w^2 ∧ 20*η ≤ α*w^2 ∧ 5*w/6 ≤ y ∧ y ≤ w

private theorem drift {v η α w y : ℝ} (hv : 0 < v) (h : Region v η α w y) :
    -4 ≤ w * grad v w y ∧ w * grad v w y ≤ -3/5 := by
  obtain ⟨hw,hv',_,hl,hu⟩ := h
  have ha : 0 < first v w := by unfold first; positivity
  have hb : 0 < second v w y := by unfold second; positivity
  let z := 3*y/2-w
  have l : w/4 ≤ z := by unfold z; linarith
  have u : z ≤ w/2 := by unfold z; linarith
  have a0 : 0 ≤ w*(9*w/4) / first v w := by positivity
  have a1 : w*(9*w/4) / first v w ≤ 1 := by
    rw [div_le_iff₀ ha]; unfold first; nlinarith
  have b0 : 8/5 ≤ w*z / second v w y := by
    rw [le_div_iff₀ hb, show second v w y = v + z^2 by unfold second z; ring]
    nlinarith only [hv', mul_nonneg (sub_nonneg.mpr l) (sub_nonneg.mpr u),
      mul_le_mul_of_nonneg_left u hw.le, sq_nonneg w]
  have b1 : w*z / second v w y ≤ 4 := by
    rw [div_le_iff₀ hb, show second v w y = v + z^2 by unfold second z; ring]
    have hz : 0 ≤ z := by linarith
    nlinarith only [hv, mul_le_mul_of_nonneg_right l hz]
  rw [show w*grad v w y = w*(9*w/4)/first v w - w*z/second v w y by
    unfold grad z; ring]
  constructor <;> linarith

/-- Every fixed positive copy share admits starts with monotone growth.
The step uses the same population score at every iteration. -/
theorem outward {v η α w y : ℝ} (hv : 0 < v) (hη : 0 < η)
    (ha : 0 < α) (ha' : α ≤ 1) (h : Region v η α w y) :
    let w' := w-η*grad v w y
    let y' := (1-α)*y + α*w'
    Region v η α w' y' ∧ w^2 + 6*η/5 ≤ w'^2 := by
  obtain ⟨lo, hi⟩ := drift hv h
  obtain ⟨hw,hv',haη,hl,hu⟩ := h
  let Δ := -η*grad v w y
  have hΔ : 3*η/5 ≤ w*Δ := by
    unfold Δ
    linarith only [mul_le_mul_of_nonneg_left hi hη.le]
  have hpos : 0 < Δ :=
    pos_of_mul_pos_right (lt_of_lt_of_le (by positivity) hΔ) hw.le
  have hbound : 5*Δ ≤ α*w := by
    apply le_of_mul_le_mul_left _ hw
    unfold Δ
    linarith only [haη, mul_le_mul_of_nonneg_left lo hη.le]
  have wg : w-η*grad v w y = w+Δ := by unfold Δ; ring
  dsimp only
  rw [wg]
  have grow : w^2 + 6*η/5 ≤ (w+Δ)^2 := by nlinarith only [hΔ,sq_nonneg Δ]
  refine ⟨⟨by positivity, by linarith, haη.trans
    (mul_le_mul_of_nonneg_left (by linarith) ha.le), ?_, ?_⟩, grow⟩
  · linarith only [hbound, mul_nonneg ha.le hpos.le,
      mul_le_mul_of_nonneg_left hl (sub_nonneg.mpr ha')]
  · linarith only [mul_le_mul_of_nonneg_left hu (sub_nonneg.mpr ha'),
      mul_nonneg (sub_nonneg.mpr ha') hpos.le]

theorem grows {v η α : ℝ} (hv : 0 < v) (hη : 0 < η)
    (ha : 0 < α) (ha' : α ≤ 1) (w y : ℕ → ℝ)
    (start : Region v η α (w 0) (y 0))
    (step : ∀ n, w (n+1) = w n-η*grad v (w n) (y n))
    (copy : ∀ n, y (n+1) = (1-α)*y n+α*w (n+1)) (n : ℕ) :
    Region v η α (w n) (y n) ∧ (w 0)^2 + n*(6*η/5) ≤ (w n)^2 := by
  induction n with
  | zero => simpa using start
  | succ n ih =>
    have hx := outward hv hη ha ha' ih.1
    dsimp only at hx
    rw [← step n, ← copy n] at hx
    refine ⟨hx.1, ?_⟩
    push_cast
    linarith only [hx.2, ih.2]

end
end SharedSpread

#print axioms SharedSpread.reversal
#print axioms SharedSpread.outward
#print axioms SharedSpread.grows
