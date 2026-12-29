import OneBitUse

/-!
# How much the incoming bit changes the fact that is retained

The sign of the dependence on the old bit matters. A scalar affine memory
with nonnegative carry and token-dependent intercept, followed by monotone
quantization, always preserves the order of its two possible inputs. Here
this constraint applies only when the two fresh signs are encoded. There
is no such restriction on the update from feedback or on the reader.

The bound applies to a fixed one-bit channel. It says nothing about a
vector delta layer, extra paths around the state, mutable parameters
outside the bit, or training dynamics. A current-row reader is allowed
any summary of that row independent of the incoming bit.
-/

namespace OneBitUse
open Finset
noncomputable section

/-- Difference of the two vectors of retained correlations. -/
def change (b c : Code) := |b.x - c.x| + |b.y - c.y|

theorem change_comm (b c : Code) : change b c = change c b := by
  unfold change
  rw [abs_sub_comm b.x, abs_sub_comm b.y]

/-- Monotonicity in the incoming bit limits the change to one. Each table
gives the conditional signed bit means at ++, +−, −+, −− respectively. -/
theorem of_monotone {a b c d u v w z : ℝ}
    (ha : |a| ≤ 1) (hb : |b| ≤ 1) (hc : |c| ≤ 1) (hd : |d| ≤ 1)
    (hu : |u| ≤ 1) (hv : |v| ≤ 1) (hw : |w| ≤ 1) (hz : |z| ≤ 1)
    (h₁ : u ≤ a) (h₂ : v ≤ b) (h₃ : w ≤ c) (h₄ : z ≤ d) :
    change (fromTable a b c d ha hb hc hd) (fromTable u v w z hu hv hw hz) ≤ 1 := by
  simp only [change, fromTable]
  rw [abs_le] at ha hb hc hd hu hv hw hz
  rw [abs_eq_max_neg, abs_eq_max_neg, ← max_add_add_right,
    ← max_add_add_left, ← max_add_add_left]
  apply max_le <;> apply max_le <;> linarith

/-- Such a table arises whenever the old register enters affinely with
nonnegative carry and the quantizer's conditional mean is monotone. -/
theorem carry_order {k t : ℝ} (hk : 0 ≤ k) {quant : ℝ → ℝ} (hq : Monotone quant) :
    quant (k*(-1) + t) ≤ quant (k*1 + t) :=
  hq (by linarith)

private theorem midpoint (p q u v : ℝ) :
    |mix p u v| ≤ |mix ((p+q)/2) u v| + |p-q| * |u-v|/2 := by
  rw [show mix p u v = mix ((p+q)/2) u v + (p-q)*(u-v)/2 by unfold mix; ring]
  refine (abs_add_le _ _).trans ?_
  rw [abs_div, abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 2)]

theorem mixed_limit (w : Laws) (d : Trial) :
    |(lawA w d).x| + |(lawB w d).y| ≤ 1 + sep w*change d.pos d.neg / 2 := by
  have hr : (w.p+w.q)/2 ∈ Set.Icc (0:ℝ) 1 := by
    constructor <;> linarith [w.hp.1, w.hp.2, w.hq.1, w.hq.2]
  have both := (mixCode _ hr d.pos d.neg).hxy
  have h₁ := midpoint w.p w.q d.pos.x d.neg.x
  have h₂ := midpoint w.q w.p d.pos.y d.neg.y
  rw [add_comm w.q w.p, abs_sub_comm w.q] at h₂
  simp only [lawA, lawB, mixCode, sep, change] at both ⊢
  linarith

theorem pay_limit (w : Laws) (d : Trial) :
    earn w d 1 ≤ 1/4 * (1 + sep w*change d.pos d.neg/2) := by
  unfold earn
  apply mul_le_mul_of_nonneg_left _ (by norm_num : (0:ℝ) ≤ 1/4)
  refine le_trans ?_ (mixed_limit w d)
  apply add_le_add
  · exact (le_abs_self _).trans (by
      rw [abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg _) d.hx)
  · exact (le_abs_self _).trans (by
      rw [abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg _) d.hy)

/-- The attained advantage over an arbitrary summary independent of the
incoming bit, in the reliable case. -/
def premium (T : ℕ) := (T : ℝ)/12 - (1 - (1/4 : ℝ)^T)/9

theorem premium_sum (T : ℕ) : premium T = ∑ t ∈ range T, bound 1 t / 4 := by
  induction T with
  | zero => simp [premium]
  | succ T ih =>
    rw [sum_range_succ, ← ih]
    unfold premium bound
    rw [Nat.cast_succ, pow_succ]
    ring

theorem premium_step (t : ℕ) :
    earn (attained t) pass 1 = (1 + bound 1 t)/4 := by
  simp only [earn, lawA, lawB, mixCode, pass, fromTable, mix, attained]
  ring

theorem pass_switches : change pass.pos pass.neg = 2 := by
  norm_num [change, pass, fromTable]

/-- A changing program pays only for the deficit at turns where there
is an actual change of meaning to exploit. -/
theorem separation (p : ℕ → Laws) (f : ℕ → Trial)
    (start : (p 0).p = (p 0).q) (T : ℕ)
    (transition : ∀ t < T, legal (p t) (f t) 1 (p (t+1)))
    {c : ℝ} (lim : ∀ t < T, change (f t).pos (f t).neg ≤ c) :
    (1-c/2) * premium T ≤
      ∑ t ∈ range T, (earn (attained t) pass 1 - earn (p t) (f t) 1) := by
  have hsep : ∀ t ≤ T, sep (p t) ≤ bound 1 t := by
    intro t
    induction t with
    | zero => intro; simp [sep, start, bound]
    | succ t ih =>
      intro ht
      have h := ih (by omega)
      refine (sharp_step (p t) (f t) le_rfl
        (h.trans (bound_range (by norm_num : (0:ℝ) ≤ 1) t).2)
        (transition t ht)).trans ?_
      rw [bound_next]
      linarith
  rw [premium_sum, mul_sum]
  refine sum_le_sum fun t ht => ?_
  have h := mem_range.mp ht
  have hm := mul_le_mul (hsep t h.le) (lim t h)
    (by unfold change; positivity) (bound_range (by norm_num : (0:ℝ) ≤ 1) t).1
  rw [premium_step]
  linarith [pay_limit (p t) (f t)]

/-- Every monotone table satisfies the hypothesis by of_monotone. -/
theorem monotone_loss (p : ℕ → Laws) (f : ℕ → Trial)
    (start : (p 0).p = (p 0).q) (T : ℕ)
    (transition : ∀ t < T, legal (p t) (f t) 1 (p (t+1)))
    (lim : ∀ t < T, change (f t).pos (f t).neg ≤ 1) :
    (T : ℝ)/24 - (1-(1/4 : ℝ)^T)/18 ≤
      ∑ t ∈ range T, (earn (attained t) pass 1 - earn (p t) (f t) 1) := by
  refine le_trans (le_of_eq ?_) (separation p f start T transition lim)
  unfold premium
  ring

theorem current_only_loss (p : ℕ → Laws) (f : ℕ → Trial)
    (start : (p 0).p = (p 0).q) (T : ℕ)
    (transition : ∀ t < T, legal (p t) (f t) 1 (p (t+1)))
    (restart : ∀ t < T, (f t).pos = (f t).neg) :
    (T : ℝ)/12 - (1-(1/4 : ℝ)^T)/9 ≤
      ∑ t ∈ range T, (earn (attained t) pass 1 - earn (p t) (f t) 1) := by
  have h : ∀ t < T, change (f t).pos (f t).neg ≤ 0 := by
    intro t ht
    simp [change, restart t ht]
  simpa [premium] using separation p f start T transition h

end
end OneBitUse

#print axioms OneBitUse.of_monotone
#print axioms OneBitUse.pay_limit
#print axioms OneBitUse.premium_sum
#print axioms OneBitUse.pass_switches
#print axioms OneBitUse.monotone_loss
#print axioms OneBitUse.current_only_loss
