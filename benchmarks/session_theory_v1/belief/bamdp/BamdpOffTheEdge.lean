import BamdpTrapAtEdge
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue

/-!
# Following the slope doesn't run into the edge

`BamdpTrapAtEdge`: where nothing is shown there is no slope toward looking. Can an agent that starts with some spread be driven there by the slope itself, while its use of news is still poor and departures only cost?

One way to look, `u` how much is shown (the square of the spread), `c` the use, `lost = a u + b ((1 - c u)² + c² u)`. The use follows its slope (`slopes`), and the spread follows its slope in `l = log u`, `r` times as fast.

* `kept_off`: if looking pays at all (`a < b`) and use begins between 0 and 1, then at all times `u ≥ e^{-r} m`, with `m` the lesser of where `u` began and `(b - a) / (4 b)`.

**Why.** What spread is lost to cost is the same spread that teaches the use. (`BamdpInRatio.kept_off` has this for many uses and with the far better `e^{-r/4}` and `(b - a) / (2 b)`.) Below `m`, `log u + r c` can only rise, and `c` is between 0 and 1, so all the spread can lose before the use has caught up is a factor `e^r`.

**Reading.** No floor on spread is called for here, nor a bonus for it: the slope of the return keeps the agent off the edge, given that it moves its spread in ratio. The exact slope in log spread does; an estimate of it from draws may not (`BamdpNoisySlope`). If the spread moved in plain steps nothing here holds, and it can reach nought.

## Limits

* In numbers (4000 draws of `a`, `r` and the start) the bound was never broken, and came within a tenth of being met, where `r` was small; 95% ended within 1% of the best `u`, 2% were still under a tenth of it. In plain steps from `c = 0`, 69% reached nought.
* One way, the idealised loss, one linear use, exact slopes and steps so small they are a flow. Noise in the slopes can carry the log spread down, and isn't here.
* `r` is how fast `log u` moves beside the use, in units where what is hidden has spread 1. For a head in log standard deviation with equal steps it is 4, since `u` goes as the square. For a use slow beside the spread `e^{-r}` is tiny: kept off, but the way back may be very long.
* Without the use beginning in 0 to 1 it fails: from `c = -2` far less was left. Decay on the use breaks it too: in the reader's run use then died away and spread kept falling.
* It says the edge isn't reached, not that the best is.
-/

namespace Bamdp
namespace OffTheEdge

open Set

/-- What rises whenever it is below `m` never gets below `m`. -/
theorem stays {f f' : ℝ → ℝ} {m : ℝ} (d : ∀ t, 0 ≤ t → HasDerivAt f (f' t) t) (start : m ≤ f 0) (up : ∀ t, 0 ≤ t → f t < m → 0 ≤ f' t) {t : ℝ} (t0 : 0 ≤ t) : m ≤ f t := by
  by_contra! low
  have cont : ContinuousOn f (Icc 0 t) := fun s hs => (d s hs.1).continuousAt.continuousWithinAt
  have closed : IsClosed (Icc 0 t ∩ f ⁻¹' Ici m) := cont.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici
  have comp : IsCompact (Icc 0 t ∩ f ⁻¹' Ici m) := isCompact_Icc.of_isClosed_subset closed inter_subset_left
  obtain ⟨s, ⟨hs, ms⟩, last⟩ := comp.exists_isGreatest ⟨0, ⟨le_rfl, t0⟩, start⟩
  have mono : MonotoneOn f (Icc s t) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc s t) (cont.mono (Icc_subset_Icc_left hs.1)) (f' := f') (fun x hx => ?_) (fun x hx => ?_)
    · rw [interior_Icc] at hx
      exact (d x (hs.1.trans hx.1.le)).hasDerivWithinAt
    · rw [interior_Icc] at hx
      refine up x (hs.1.trans hx.1.le) ?_
      by_contra! h
      exact absurd (last ⟨⟨hs.1.trans hx.1.le, hx.2.le⟩, h⟩) (not_le.2 hx.1)
  have := mono (left_mem_Icc.2 hs.2) (right_mem_Icc.2 hs.2) hs.2
  exact absurd (le_trans ms this) (not_le.2 low)

/-- The slopes of `lost`. -/
theorem slopes (a b u c : ℝ) : HasDerivAt (fun x => TrapAtEdge.lost a b x c) (a + b * (c ^ 2 * (1 + 2 * u) - 2 * c)) u ∧ HasDerivAt (fun x => TrapAtEdge.lost a b u x) (-(2 * b * u * (1 - c * (1 + u)))) c := by
  unfold TrapAtEdge.lost
  constructor
  · have h := ((hasDerivAt_id u).const_mul a).add (((((hasDerivAt_id u).const_mul c).const_sub 1).pow 2).add ((hasDerivAt_id u).const_mul (c ^ 2)) |>.const_mul b)
    convert h using 1
    · funext x; simp
    · simp only [id_eq, Nat.cast_ofNat]; ring
  · have h := (((((hasDerivAt_id c).mul_const u).const_sub 1).pow 2).add (((hasDerivAt_id c).pow 2).mul_const u) |>.const_mul b).const_add (a * u)
    convert h using 1
    · funext x; simp
    · simp only [id_eq, Nat.cast_ofNat]; ring

/-- **Never into the edge.** -/
theorem kept_off {a b r : ℝ} (b0 : 0 < b) (r0 : 0 ≤ r) {l c : ℝ → ℝ}
    (dl : ∀ t, 0 ≤ t → HasDerivAt l (-(r * (Real.exp (l t) * (a + b * (c t ^ 2 * (1 + 2 * Real.exp (l t)) - 2 * c t))))) t)
    (dc : ∀ t, 0 ≤ t → HasDerivAt c (2 * b * Real.exp (l t) * (1 - c t * (1 + Real.exp (l t)))) t)
    (c0 : 0 ≤ c 0) (c1 : c 0 ≤ 1) {m : ℝ} (hm : m ≤ l 0) (small : 4 * b * Real.exp m ≤ b - a) {t : ℝ} (t0 : 0 ≤ t) :
    Real.exp (m - r) ≤ Real.exp (l t) := by
  have lo : ∀ s, 0 ≤ s → 0 ≤ c s := fun s hs => stays dc c0 (fun x _ h => by
    have := Real.exp_pos (l x)
    have : 0 ≤ 1 - c x * (1 + Real.exp (l x)) := by nlinarith
    positivity) hs
  have hi : ∀ s, 0 ≤ s → c s ≤ 1 := fun s hs => by
    have := stays (f := fun x => -c x) (m := -1) (fun x hx => (dc x hx).neg) (by simpa using c1) (fun x _ h => by
      have p := Real.exp_pos (l x)
      have h' : 1 < c x := by simpa using h
      have q : 0 ≤ c x * (1 + Real.exp (l x)) - 1 := by nlinarith
      have : 0 ≤ 2 * b * Real.exp (l x) * (c x * (1 + Real.exp (l x)) - 1) := by positivity
      linarith) hs
    simpa using this
  have h := stays (f := fun x => l x + r * c x) (m := m) (fun x hx => (dl x hx).add ((dc x hx).const_mul r)) (by nlinarith [mul_nonneg r0 c0]) (fun x hx h => by
    have p := Real.exp_pos (l x)
    have k0 := lo x hx
    have k1 := hi x hx
    have lt : l x ≤ m := by nlinarith [mul_nonneg r0 k0]
    have e := Real.exp_le_exp.2 lt
    have sq : c x ^ 2 ≤ 1 := by nlinarith
    have big : 0 ≤ 2 * b - a - b * c x ^ 2 - 2 * b * Real.exp (l x) * (c x ^ 2 + c x) := by
      have h1 : 2 * b * Real.exp (l x) * (c x ^ 2 + c x) ≤ 2 * b * Real.exp (l x) * 2 := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      have h2 : b * c x ^ 2 ≤ b * 1 := mul_le_mul_of_nonneg_left sq b0.le
      have h3 : b * Real.exp (l x) ≤ b * Real.exp m := mul_le_mul_of_nonneg_left e b0.le
      linarith
    have := mul_nonneg (mul_nonneg r0 p.le) big
    linarith) t0
  have := hi t t0
  refine Real.exp_le_exp.2 ?_
  have : r * c t ≤ r * 1 := mul_le_mul_of_nonneg_left this r0
  linarith

end OffTheEdge
end Bamdp
#print axioms Bamdp.OffTheEdge.stays
#print axioms Bamdp.OffTheEdge.slopes
#print axioms Bamdp.OffTheEdge.kept_off
