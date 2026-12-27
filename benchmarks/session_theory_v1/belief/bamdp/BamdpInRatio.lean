import BamdpOffTheEdge

/-!
# What is moved in ratio stays off the edge; what is moved in plain steps can run in

`BamdpOffTheEdge` has one way to look and one use. Here the news of one way is used in many parts, `g k`, each with its own cost `b k` of an error and its own weight `w k`.

* `kept_off`: spread moved by its slope in `log u`, `r` times as fast as use by its own. If looking pays when told on in full (`a < ∑ b w`) and every use begins between 0 and 1, then always `u ≥ e^{-(r/4) ∑ w} m`, `m` the lesser of where `u` began and `(∑ b w - a) / (2 ∑ b w)`. `slope` gives the slope in `u`; that in `log u` is `u` times it.
* `runs_in`: the same agent, one use, but its spread `s` moved by its slope in `s`, with `u = s²`. If `c + (b / (r a)) s²` begins below `a / (4 b)`, what is shown dies off at least as fast as `e^{-2 r a t}` and use never gets past `a / (4 b)`. This holds however much looking would pay, but the more it would, the shyer the start must be.

**Why.** Per unit of what is shown, use closes its gap at a set pace. In `log u` the cost too bites in measure of what is shown, so as spread falls both slow down together and use still catches up: `log u - (r/4) ∑ w (1 - g)²` can only rise when `u` is small. In `s` the cost goes on biting while the news dries up, and the news left to come is finite.

**Reading.** The same objective and the same slope, but what the step is measured in decides whether an agent that starts out shy ever learns to look. This is the measure in which a step from a small spread changes the law of the acts as much as the like step from a large one. So it needn't be picked for the sake of looking.

## Limits

* One way at a time. Ways that share no use and no price come apart into this. With a use shared by ways it can FAIL: way one sets the use where it suits, too little for way two, whose spread then only costs and dies, though both would gain by more (the reader's case, in THEORY.md).
* The idealised loss, exact slopes, a flow. Noise in the slope is `BamdpNoisySlope`; not here are steps whose size doesn't go with the slope (Adam's).
* `runs_in` is for a shy start only: `s² < r a² / (4 b²)` from no use at all.
-/

namespace Bamdp
namespace InRatio

open Finset

variable {K : Type*} [Fintype K]

/-- One way to look, told on in many ways: `b k` what an error in part `k` costs, `w k` how much of the way lies in it, `g k` the use there. -/
noncomputable def lost (a : ℝ) (b w : K → ℝ) (u : ℝ) (g : K → ℝ) : ℝ := a * u + ∑ k, b k * w k * ((1 - g k * u) ^ 2 + g k ^ 2 * u)

theorem slope (a : ℝ) (b w : K → ℝ) (u : ℝ) (g : K → ℝ) :
    HasDerivAt (fun x => lost a b w x g) (a + ∑ k, b k * w k * (g k ^ 2 * (1 + 2 * u) - 2 * g k)) u := by
  unfold lost
  refine HasDerivAt.add (hasDerivAt_const_mul a) (HasDerivAt.fun_sum fun k _ => ?_)
  have h := (OffTheEdge.slopes 0 1 u (g k)).1.const_mul (b k * w k)
  unfold TrapAtEdge.lost at h
  convert h using 1
  · funext x; ring
  · ring

/-- **In ratio, never into the edge**, however many uses. -/
theorem kept_off {a r : ℝ} {b w : K → ℝ} (b0 : ∀ k, 0 ≤ b k) (w0 : ∀ k, 0 ≤ w k) (r0 : 0 ≤ r) {l : ℝ → ℝ} {g : K → ℝ → ℝ}
    (dl : ∀ t, 0 ≤ t → HasDerivAt l (-(r * (Real.exp (l t) * (a + ∑ k, b k * w k * (g k t ^ 2 * (1 + 2 * Real.exp (l t)) - 2 * g k t))))) t)
    (dg : ∀ k t, 0 ≤ t → HasDerivAt (g k) (2 * b k * Real.exp (l t) * (1 - g k t * (1 + Real.exp (l t)))) t)
    (g0 : ∀ k, 0 ≤ g k 0) (g1 : ∀ k, g k 0 ≤ 1) {m : ℝ} (hm : m ≤ l 0) (small : 2 * (∑ k, b k * w k) * Real.exp m ≤ ∑ k, b k * w k - a) {t : ℝ} (t0 : 0 ≤ t) :
    Real.exp (m - r / 4 * ∑ k, w k) ≤ Real.exp (l t) := by
  have lo : ∀ k s, 0 ≤ s → 0 ≤ g k s := fun k s hs => OffTheEdge.stays (dg k) (g0 k) (fun x _ h => by
    have p := Real.exp_pos (l x)
    have q : 0 ≤ 1 - g k x * (1 + Real.exp (l x)) := by nlinarith
    exact mul_nonneg (mul_nonneg (by linarith [b0 k]) p.le) q) hs
  have hi : ∀ k s, 0 ≤ s → g k s ≤ 1 := fun k s hs => by
    have := OffTheEdge.stays (f := fun x => -g k x) (m := -1) (fun x hx => (dg k x hx).neg) (by simpa using g1 k) (fun x _ h => by
      have p := Real.exp_pos (l x)
      have h' : 1 < g k x := by simpa using h
      have q : 0 ≤ g k x * (1 + Real.exp (l x)) - 1 := by nlinarith
      have := mul_nonneg (mul_nonneg (show 0 ≤ 2 * b k by linarith [b0 k]) p.le) q
      linarith) hs
    simpa using this
  have S0 : ∀ s, 0 ≤ ∑ k, w k * (1 - g k s) ^ 2 := fun s => sum_nonneg fun k _ => mul_nonneg (w0 k) (sq_nonneg _)
  have S1 : ∀ s, 0 ≤ s → ∑ k, w k * (1 - g k s) ^ 2 ≤ ∑ k, w k := fun s hs => sum_le_sum fun k _ => by
    have : (1 - g k s) ^ 2 ≤ 1 := by nlinarith [lo k s hs, hi k s hs]
    simpa using mul_le_mul_of_nonneg_left this (w0 k)
  have dS : ∀ x, 0 ≤ x → HasDerivAt (fun s => l s - r / 4 * ∑ k, w k * (1 - g k s) ^ 2) (r * Real.exp (l x) * (∑ k, b k * w k - a - Real.exp (l x) * ∑ k, b k * w k * (g k x ^ 2 + g k x))) x := fun x hx => by
    have h := (dl x hx).sub ((HasDerivAt.fun_sum fun k (_ : k ∈ univ) => (((dg k x hx).const_sub 1).pow 2).const_mul (w k)).const_mul (r / 4))
    convert h using 1
    simp only [mul_add, mul_sum, sub_eq_add_neg, neg_add, ← sum_neg_distrib]
    rw [add_right_comm, ← sum_add_distrib, add_comm (-(r * (Real.exp (l x) * a))), add_assoc, add_comm (-(r * (Real.exp (l x) * a))), ← add_assoc, ← sum_add_distrib]
    congr 1
    · refine sum_congr rfl fun k _ => ?_
      norm_num; ring
    · ring
  have h := OffTheEdge.stays dS (m := m - r / 4 * ∑ k, w k) (by have := mul_le_mul_of_nonneg_left (S1 0 le_rfl) (show 0 ≤ r / 4 by positivity); linarith) (fun x hx h => by
    have p := Real.exp_pos (l x)
    have s1 := mul_le_mul_of_nonneg_left (S1 x hx) (show 0 ≤ r / 4 by positivity)
    have e := Real.exp_le_exp.2 (show l x ≤ m by linarith)
    have V0 : 0 ≤ ∑ k, b k * w k := sum_nonneg fun k _ => mul_nonneg (b0 k) (w0 k)
    have two : ∑ k, b k * w k * (g k x ^ 2 + g k x) ≤ 2 * ∑ k, b k * w k := by
      rw [mul_sum]
      refine sum_le_sum fun k _ => ?_
      have : g k x ^ 2 + g k x ≤ 2 := by nlinarith [lo k x hx, hi k x hx]
      have := mul_le_mul_of_nonneg_left this (mul_nonneg (b0 k) (w0 k))
      linarith
    have k1 := mul_le_mul_of_nonneg_left two p.le
    have k2 := mul_le_mul_of_nonneg_right e (show 0 ≤ 2 * ∑ k, b k * w k by linarith)
    refine mul_nonneg (mul_nonneg r0 p.le) ?_
    linarith) t0
  refine Real.exp_le_exp.2 (h.trans ?_)
  have := mul_nonneg (show 0 ≤ r / 4 by positivity) (S0 t)
  linarith

open Set in
/-- `OffTheEdge.stays`, asked for only close below `m`. -/
theorem stays {f f' : ℝ → ℝ} {v m : ℝ} (vm : v < m) (d : ∀ t, 0 ≤ t → HasDerivAt f (f' t) t) (start : m ≤ f 0) (up : ∀ t, 0 ≤ t → v < f t → f t < m → 0 ≤ f' t) {t : ℝ} (t0 : 0 ≤ t) : m ≤ f t := by
  by_contra! low
  obtain ⟨w, vw, wm, tw⟩ : ∃ w, v < w ∧ w < m ∧ f t ≤ w := ⟨max (f t) ((v + m) / 2), lt_max_of_lt_right (by linarith), max_lt low (by linarith), le_max_left _ _⟩
  have cont : ContinuousOn f (Icc 0 t) := fun s hs => (d s hs.1).continuousAt.continuousWithinAt
  have c1 : IsCompact (Icc 0 t ∩ f ⁻¹' Iic w) := isCompact_Icc.of_isClosed_subset (cont.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Iic) inter_subset_left
  obtain ⟨q, ⟨hq, qw⟩, first⟩ := c1.exists_isLeast ⟨t, ⟨t0, le_rfl⟩, tw⟩
  have contq := cont.mono (Icc_subset_Icc_right hq.2)
  have c2 : IsCompact (Icc 0 q ∩ f ⁻¹' Ici m) := isCompact_Icc.of_isClosed_subset (contq.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici) inter_subset_left
  obtain ⟨s, ⟨hs, ms⟩, last⟩ := c2.exists_isGreatest ⟨0, ⟨le_rfl, hq.1⟩, start⟩
  have mono : MonotoneOn f (Icc s q) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc s q) (contq.mono (Icc_subset_Icc_left hs.1)) (f' := f') (fun x hx => ?_) (fun x hx => ?_)
    · rw [interior_Icc] at hx
      exact (d x (hs.1.trans hx.1.le)).hasDerivWithinAt
    · rw [interior_Icc] at hx
      have x0 := hs.1.trans hx.1.le
      refine up x x0 ?_ ?_
      · by_contra! h
        exact absurd (first ⟨⟨x0, hx.2.le.trans hq.2⟩, h.trans vw.le⟩) (not_le.2 hx.2)
      · by_contra! h
        exact absurd (last ⟨⟨x0, hx.2.le⟩, h⟩) (not_le.2 hx.1)
  have h1 := mono (left_mem_Icc.2 hs.2) (right_mem_Icc.2 hs.2) hs.2
  exact absurd (le_trans ms (h1.trans qw)) (not_le.2 wm)

/-- **In plain steps of the spread, into it.** `s` is the spread, `s²` what is shown. -/
theorem runs_in {a b r : ℝ} (a0 : 0 < a) (b0 : 0 < b) (r0 : 0 < r) {s c : ℝ → ℝ}
    (ds : ∀ t, 0 ≤ t → HasDerivAt s (-(r * (2 * s t * (a + b * (c t ^ 2 * (1 + 2 * s t ^ 2) - 2 * c t))))) t)
    (dc : ∀ t, 0 ≤ t → HasDerivAt c (2 * b * s t ^ 2 * (1 - c t * (1 + s t ^ 2))) t)
    (c0 : 0 ≤ c 0) (start : c 0 + b / (r * a) * s 0 ^ 2 < a / (4 * b)) {t : ℝ} (t0 : 0 ≤ t) :
    s t ^ 2 ≤ s 0 ^ 2 * Real.exp (-(2 * r * a * t)) ∧ c t ≤ a / (4 * b) := by
  have lo : ∀ x, 0 ≤ x → 0 ≤ c x := fun x hx => OffTheEdge.stays dc c0 (fun y _ h => by
    have q : 0 ≤ 1 - c y * (1 + s y ^ 2) := by nlinarith [sq_nonneg (s y)]
    positivity) hx
  have du : ∀ x, 0 ≤ x → HasDerivAt (fun y => s y ^ 2) (-(4 * r * s x ^ 2 * (a + b * (c x ^ 2 * (1 + 2 * s x ^ 2) - 2 * c x)))) x := fun x hx => by
    convert (ds x hx).pow 2 using 1
    norm_num; ring
  have q0 : 0 < b / (r * a) := by positivity
  have fall : ∀ x, c x ≤ a / (4 * b) → 4 * r * s x ^ 2 * (a / 2) ≤ 4 * r * s x ^ 2 * (a + b * (c x ^ 2 * (1 + 2 * s x ^ 2) - 2 * c x)) := fun x h => by
    rw [le_div_iff₀ (by positivity)] at h
    have : 0 ≤ b * (c x ^ 2 * (1 + 2 * s x ^ 2)) := by positivity
    exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  -- the sum of use and what spread is left never rises past where it began
  have sum : ∀ x, 0 ≤ x → c x + b / (r * a) * s x ^ 2 ≤ a / (4 * b) := fun x hx => by
    have dT : ∀ y, 0 ≤ y → HasDerivAt (fun z => c z + b / (r * a) * s z ^ 2) (2 * b * s y ^ 2 * (1 - c y * (1 + s y ^ 2)) + b / (r * a) * -(4 * r * s y ^ 2 * (a + b * (c y ^ 2 * (1 + 2 * s y ^ 2) - 2 * c y)))) y := fun y hy => (dc y hy).add ((du y hy).const_mul _)
    have := stays (f := fun z => -(c z + b / (r * a) * s z ^ 2)) (v := -(a / (4 * b))) (m := -(c 0 + b / (r * a) * s 0 ^ 2)) (by linarith) (fun y hy => (dT y hy).neg) le_rfl (fun y hy near _ => by
      have e : 0 ≤ b / (r * a) * s y ^ 2 := by positivity
      have f := mul_le_mul_of_nonneg_left (fall y (by linarith)) q0.le
      have e1 : b / (r * a) * (4 * r * s y ^ 2 * (a / 2)) = 2 * b * s y ^ 2 := by field_simp; ring
      have e2 : 0 ≤ 2 * b * s y ^ 2 * (c y * (1 + s y ^ 2)) := by have := lo y hy; positivity
      rw [e1] at f
      linarith) hx
    linarith
  have hc : ∀ x, 0 ≤ x → c x ≤ a / (4 * b) := fun x hx => by
    have := sum x hx
    have : 0 ≤ b / (r * a) * s x ^ 2 := by positivity
    linarith [sum x hx]
  refine ⟨?_, hc t t0⟩
  have h := OffTheEdge.stays (f := fun x => -(s x ^ 2 * Real.exp (2 * r * a * x))) (m := -(s 0 ^ 2)) (fun x hx => ((du x hx).mul (((hasDerivAt_id x).const_mul (2 * r * a)).exp)).neg) (by simp) (fun x hx _ => by
    have f := fall x (hc x hx)
    have p := Real.exp_pos (2 * r * a * x)
    have := mul_le_mul_of_nonneg_right f p.le
    simp only [id_eq, mul_one]
    linarith) t0
  have h' : s t ^ 2 * Real.exp (2 * r * a * t) ≤ s 0 ^ 2 := by linarith
  rw [Real.exp_neg, ← div_eq_mul_inv, le_div_iff₀ (Real.exp_pos _)]
  exact h'

end InRatio
end Bamdp
#print axioms Bamdp.InRatio.slope
#print axioms Bamdp.InRatio.kept_off
#print axioms Bamdp.InRatio.runs_in
