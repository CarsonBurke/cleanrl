import BamdpBend
import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.Analysis.Convex.Function

/-!
# The price at first sight with corners, in any number of directions

An agent lives `N` episodes with moves known. The best pay `top` is a sup of lines in what is hidden, `v`, so it is convex, also where ways are finitely many or acts are bounded. The price at first sight: what one more telling takes off an episode's certainty loss with the mean held still, by the episodes. For a normal belief of spread `C` it is `½ C B C`, `B` the bend of `top` in the mean over the belief. Asked: can `B` stand for the bend `D` in `near_bayes` and `by_done`, so that their `κ` goes?

**In short.** Half of it can. In any body, where no telling is worth its cost by this price, living by the mean loses no more than twice the cost of all that is known (`rest`). But that isn't near the best: **no factor free of the number of ways holds** (`no_constant`). With enough ways alike there is a belief at which nothing is worth its price at first sight, nothing is left undone, and another agent still loses less by as great a factor as one likes.

**1. The certainty loss, by one step of convexity.**
* `held_share`: for any convex `top` and any belief, whether normal or not: if the belief shrinks toward its mean by `r`, the hope falls by `1 - r` of the certainty loss at least.
* `loss_slope`: so the certainty loss is at most twice the slope of that, for the telling of `t` times all that is known. For the normal belief that is `tr (C B)` (`trace` in `review/untilwrong/UntilWrongBentBelief.lean`). `by_keys`: also at most the mean of `(best way's key at v) · (v - m)`, which is the same number (by parts, by hand).
* `loss_bend`: in one number with `B` written out, for a line, a smooth bend and corners. `ways_loss`: for many ways, by the density of each where the best of the others lies; `ways_same`: just that where the means are alike.
* `rest`, `ways_rest`: at rest.

**2. Today's bend, held** (`held`, for ways whose worths are apart; by hand for any normal belief). On a fixed schedule the price at a later time is, in the mean over the answers, today's bend held, with the spread of that time on both sides. So `Σ_t ½ C_t B C_t` is right as the mean of the prices to come.
* It isn't what the schedule is worth. `lost_later`: what is still lost then is the certainty loss now less that of the mean's own move, so a schedule is worth the bend at the narrow spread by which the mean will have moved. Off a corner that is next to nothing, and an agent that weighs whole schedules by it never asks (`stuck` in `UntilWrongAdapting`). The price held doesn't fall into that hole: it takes the bend at today's full spread. That is about whether to ask, not how much: with asks of three times what is known it fails at far means (`far_fails` in `UntilWrongBend`).
* It has a hole of its own, on the corner. There the narrow spread has the greater bend: a lump is worth more than its slope says, as the root of its size.

**3. No constant** (`no_constant`). `d` ways, each worth a number of its own, 0 in the mean and 1 wide; `a` for a telling is what it is worth at first sight over all `N` episodes.
* Any agent whose asks are each worth their price (`Sighted`) asks nothing and stays (`stays`). That is so whether it counts episodes done, left, or left less what living shows, and however much it would ask at a time.
* The rival asks a little of all ways, and then much of those that came out high. The first costs a small share of the loss at rest, and the second next to nothing as those are few. It loses `32 e` times as much at most, for any `e` once `d` is great enough.
* What breaks: each way's price is its own share, `1 / d` of the loss, and it holds the mean still. Which few ways matter can be found out for much less than all of them together.
* These keys are bounded and the ways finitely many. In one number with one corner it can't happen: there, where the rule asks nothing, it is within 134 of any agent at every mean (`rest_within` in `review/untilwrong/UntilWrongBend`).

Computed, long lives, the wait between ask and use not counted. The best over the two asks (47956, `bent_ways`), and over one ask, made at once, of a share of the ways, no answers used (from the formula). The loss at rest over the rival's:

    ways d              2     4     16    64    256   1024  16384  2^20  2^30  2^40
    two asks            1.50  1.55  1.75  2.05  2.41  2.80  3.61   4.85  6.90  8.89
    one ask, of some    1.50  1.50  1.53  1.69  1.91  2.15  2.65   3.4   4.7   5.9
    one ask, of all     1.50  1.50  1.50  1.50  1.50  1.50  1.50   1.50  1.50  1.50

The last three of the second row are at 10^6, 10^9 and 10^12. So it grows slowly; for few ways it is small. Already a schedule that singles out some of the ways does it. By hand: `d ^ (1 - δ)` ways asked fully cost a share `d ^ (-δ)`, and leave `1 - √(1 - δ)` of the loss.

**So** the two ways of weighing fail at two places: the price held on a corner with many ways, whole schedules off a corner. By hand the better of the two isn't within a constant either: at this belief a schedule fixed ahead stays about `ln ln d` behind an agent that goes by its answers.

What it does not say.
* Nothing here on the factor from above. At rest, for ways alike and apart, it is at most `C (1 + log d)` (`within_log` in `review/untilwrong/UntilWrongBentBelief.lean`); for any top it is a constant of the number of directions (`BamdpCornersByDirection`). `rest` bounds the loss by a cost, not by what a rival loses.
* `no_constant` is at a belief where the rule asks nothing from the first. How much is lost that way in a life that starts wide isn't shown; at the end of such a life the ways aren't alike any more.
* The small model: a telling is bought beside the life, living tells nothing, a way's worth is hidden apart from the others'. It isn't a `Body` of `PricedEpisodes`.
* `rest` takes the slope as given (`HasDerivWithinAt`) and the hope as finite at every width; with bounded keys both are always so (`slope_closed`, same review).
* The moves are known. Nothing on how `B` is computed.

Not new in kind. That a slope can miss the worth of a lump is known of the value of information (from memory: Radner and Stiglitz; knowledge gradients), as is finding the best of many by halving. No claim that any step is new.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal NNReal
namespace Bamdp
namespace BentBelief
universe u
open Adapting (int_id int_abs moves K K_low K_high)

/-! ### Any body, any number of directions: the best pay is convex -/

section Convex
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [MeasurableSpace E] {top : E → ℝ} {μ : Measure E} [IsProbabilityMeasure μ]

/-- **What a telling takes off with the mean held still is no less than its share of the whole certainty loss.** `r` is by what the widths shrink, the same in every direction. `top` is any convex best pay: a sup of lines, with corners, a bend or both. `μ` is any belief. -/
theorem held_share (hc : ConvexOn ℝ Set.univ top) (m : E) {r : ℝ} (h0 : 0 ≤ r) (h1 : r ≤ 1) (i : Integrable top μ) (ir : Integrable (fun v => top (m + r • (v - m))) μ) :
    (1 - r) * (∫ v, top v ∂μ - top m) ≤ ∫ v, top v ∂μ - ∫ v, top (m + r • (v - m)) ∂μ := by
  have h : ∫ v, top (m + r • (v - m)) ∂μ ≤ ∫ v, ((1 - r) * top m + r * top v) ∂μ := integral_mono ir ((integrable_const _).add (i.const_mul r)) fun v => by
    have := hc.2 (Set.mem_univ m) (Set.mem_univ v) (sub_nonneg.2 h1) h0 (by ring)
    simp only [smul_eq_mul] at this
    refine le_trans (le_of_eq ?_) this
    congr 1; module
  rw [integral_add (integrable_const _) (i.const_mul r), integral_const_mul r] at h
  simp only [integral_const, probReal_univ, one_smul] at h; linarith

/-- **The certainty loss is no more than twice the slope of that**, for the telling of `t` times all that is known, at `t = 0`: the widths shrink by `1 / √(1 + t)`. For the normal belief that slope is `½ tr (C B)`. -/
theorem loss_slope (hc : ConvexOn ℝ Set.univ top) (m : E) (i : ∀ r : ℝ, 0 ≤ r → r ≤ 1 → Integrable (fun v => top (m + r • (v - m))) μ) {S : ℝ}
    (hS : HasDerivWithinAt (fun t : ℝ => ∫ v, top v ∂μ - ∫ v, top (m + (√(1 + t))⁻¹ • (v - m)) ∂μ) S (Set.Ici 0) 0) : ∫ v, top v ∂μ - top m ≤ 2 * S := by
  set c := ∫ v, top v ∂μ - top m
  have i1 : Integrable top μ := by simpa using i 1 zero_le_one le_rfl
  have d1 : HasDerivAt (fun t : ℝ => (1 - (√(1 + t))⁻¹) * c) (1 / 2 * c) 0 := by
    have h1 : HasDerivAt (fun t : ℝ => 1 + t) 1 0 := (hasDerivAt_id (0 : ℝ)).const_add 1
    have h2 := ((h1.sqrt (by norm_num)).inv (by norm_num)).const_sub 1 |>.mul_const c
    refine h2.congr_deriv ?_; norm_num
  have d := hS.sub d1.hasDerivWithinAt
  have nn : 0 ≤ S - 1 / 2 * c := by
    rw [hasDerivWithinAt_iff_tendsto_slope] at d
    have e : (Set.Ici (0 : ℝ)) \ {0} = Set.Ioi 0 := by ext x; simp [lt_iff_le_and_ne, eq_comm]
    rw [e] at d
    refine ge_of_tendsto d (eventually_mem_nhdsWithin.mono fun t (ht : 0 < t) => ?_)
    have r1 : (1 : ℝ) ≤ √(1 + t) := Real.one_le_sqrt.2 (by linarith)
    have h := held_share hc m (r := (√(1 + t))⁻¹) (by positivity) (inv_le_one_of_one_le₀ r1) i1 (i (√(1 + t))⁻¹ (by positivity) (inv_le_one_of_one_le₀ r1))
    simp only [slope_def_field, Pi.sub_apply, add_zero, Real.sqrt_one, inv_one, one_smul, add_sub_cancel, sub_self, zero_mul, sub_zero]
    exact div_nonneg (by linarith) ht.le
  linarith

/-- **At rest, in any body**: if to be told all that is known once more isn't worth its cost `e` by the price at first sight, with `n` episodes left, then living them by the mean loses `2 e` at most. -/
theorem rest (hc : ConvexOn ℝ Set.univ top) (m : E) (i : ∀ r : ℝ, 0 ≤ r → r ≤ 1 → Integrable (fun v => top (m + r • (v - m))) μ) {S e : ℝ}
    (hS : HasDerivWithinAt (fun t : ℝ => ∫ v, top v ∂μ - ∫ v, top (m + (√(1 + t))⁻¹ • (v - m)) ∂μ) S (Set.Ici 0) 0) (n : ℕ) (h : n * S ≤ e) :
    n * (∫ v, top v ∂μ - top m) ≤ 2 * e := by
  have := mul_le_mul_of_nonneg_left (loss_slope hc m i hS) (Nat.cast_nonneg (α := ℝ) n); linarith

/-- By the keys of the best way in each world, `s v`: the certainty loss is no more than the mean of `s v · (v - m)`. -/
theorem by_keys (m : E) (s : E → E →L[ℝ] ℝ) (hs : ∀ v, top v + s v (m - v) ≤ top m) (i : Integrable top μ) (is : Integrable (fun v => s v (v - m)) μ) :
    ∫ v, top v ∂μ - top m ≤ ∫ v, s v (v - m) ∂μ := by
  have h : ∫ v, (top v - s v (v - m)) ∂μ ≤ ∫ _, top m ∂μ := integral_mono (i.sub is) (integrable_const _) fun v => by
    have := hs v
    rw [show m - v = -(v - m) by abel, map_neg] at this; simp only; linarith
  rw [integral_sub i is] at h; simp only [integral_const, probReal_univ, one_smul] at h; linarith

end Convex

/-- In one number, with the bend written out: a line, a smooth bend `D` and any corners. -/
theorem loss_bend {κ : Type*} [Fintype κ] (α β m : ℝ) {D : ℝ} (hD : 0 ≤ D) {j : κ → ℝ} (hj : ∀ k, 0 ≤ j k) (c : κ → ℝ) {w : ℝ≥0} (hw : w ≠ 0) :
    ∫ v, (α + β * v + D / 2 * v ^ 2 + ∑ k, j k / 2 * |v - c k|) ∂gaussianReal m w - (α + β * m + D / 2 * m ^ 2 + ∑ k, j k / 2 * |m - c k|) ≤ w * (D + ∑ k, j k * gaussianPDFReal m w (c k)) := by
  have sh : ∀ k, ∫ v, |v - c k| ∂gaussianReal m w = ∫ y, |y| ∂gaussianReal (m - c k) w := fun k => by
    rw [← gaussianReal_map_sub_const (c k), integral_map (by fun_prop) (by fun_prop)]
  have i1 := int_id m w
  have i2 := (Adapting.int_sq m w).const_mul (D / 2)
  have i3 : ∀ k ∈ (univ : Finset κ), Integrable (fun v => j k / 2 * |v - c k|) (gaussianReal m w) := fun k _ => ((i1.sub (integrable_const _)).abs).const_mul _
  have i4 : Integrable (fun v => α + β * v) (gaussianReal m w) := (integrable_const _).add (i1.const_mul β)
  have i6 : Integrable (fun v => α + β * v + D / 2 * v ^ 2) (gaussianReal m w) := i4.add i2
  rw [integral_add i6 (integrable_finsetSum _ i3), integral_add i4 i2, integral_add (integrable_const _) (i1.const_mul β), integral_const_mul, integral_const_mul, integral_finsetSum _ i3, Adapting.second, integral_id_gaussianReal]
  simp only [integral_const_mul, sh]
  have h : ∑ k, j k / 2 * ∫ y, |y| ∂gaussianReal (m - c k) w ≤ ∑ k, (j k / 2 * |m - c k| + w * (j k * gaussianPDFReal m w (c k))) := sum_le_sum fun k _ => by
    have d := Bend.cert_density (m - c k) hw
    have e : gaussianPDFReal (m - c k) w 0 = gaussianPDFReal m w (c k) := by simp [gaussianPDFReal_def]
    rw [e, Adapting.cert] at d
    nlinarith [mul_le_mul_of_nonneg_left d (half_pos (zero_lt_one (α := ℝ))).le, mul_le_mul_of_nonneg_left d (div_nonneg (hj k) zero_le_two)]
  rw [sum_add_distrib, ← mul_sum] at h
  have w0 : (0 : ℝ) ≤ w := w.2
  simp only [integral_const, probReal_univ, one_smul]
  nlinarith [mul_nonneg w0 hD]

/-! ### Many ways, each worth a number of its own -/

section Ways
variable {ι : Type u} [Fintype ι] [DecidableEq ι] [Nontrivial ι]

/-- The belief: the ways' worths are apart, each normal. -/
noncomputable def law (m : ι → ℝ) (w : ι → ℝ≥0) : Measure (ι → ℝ) := Measure.pi fun i => gaussianReal (m i) (w i)
instance (m : ι → ℝ) (w : ι → ℝ≥0) : IsProbabilityMeasure (law m w) := by unfold law; infer_instance

/-- The best pay, and the best of the others. -/
noncomputable def best (y : ι → ℝ) : ℝ := univ.sup' univ_nonempty y
lemma other (i : ι) : (univ.erase i).Nonempty := (exists_ne i).imp fun j h => mem_erase.2 ⟨h, mem_univ j⟩
noncomputable def others (i : ι) (y : ι → ℝ) : ℝ := (univ.erase i).sup' (other i) y

lemma best_meas : Measurable (best (ι := ι)) := (Continuous.finset_sup'_apply _ fun i _ => continuous_apply i).measurable
lemma others_meas (i : ι) : Measurable (others i) := (Continuous.finset_sup'_apply _ fun i _ => continuous_apply i).measurable
lemma le_best (y : ι → ℝ) (i) : y i ≤ best y := le_sup' y (mem_univ i)
lemma best_is (y : ι → ℝ) : ∃ i, best y = y i := by obtain ⟨i, _, h⟩ := exists_mem_eq_sup' univ_nonempty y; exact ⟨i, h⟩
lemma le_others (y : ι → ℝ) {i j} (h : j ≠ i) : y j ≤ others i y := le_sup' y (mem_erase.2 ⟨h, mem_univ j⟩)
lemma others_same (i : ι) (y : ι → ℝ) (t) : others i (Function.update y i t) = others i y :=
  sup'_congr _ rfl fun _ hj => Function.update_of_ne (ne_of_mem_erase hj) _ _

lemma int_coord (m : ι → ℝ) (w) (i : ι) : Integrable (fun y => y i) (law m w) := integrable_comp_eval (μ := fun i => gaussianReal (m i) (w i)) (int_id (m i) (w i))
lemma best_abs (y : ι → ℝ) : |best y| ≤ ∑ i, |y i| := by
  obtain ⟨i, h⟩ := best_is y; rw [h]; exact single_le_sum (f := fun i => |y i|) (fun _ _ => abs_nonneg _) (mem_univ i)
lemma int_best (m : ι → ℝ) (w) : Integrable best (law m w) :=
  (integrable_finsetSum univ fun i _ => (int_coord m w i).abs).mono' best_meas.aestronglyMeasurable (.of_forall fun y => best_abs y)

/-- One way's worth may be drawn anew. -/
lemma anew (m : ι → ℝ) (w) (i : ι) : ((law m w).prod (gaussianReal (m i) (w i))).map (fun q => Function.update q.1 i q.2) = law m w := by
  have mu : Measurable fun q : (ι → ℝ) × ℝ => Function.update q.1 i q.2 := measurable_pi_iff.2 fun j => by
    rcases eq_or_ne j i with rfl | h
    · simpa using measurable_snd
    · simp only [Function.update_of_ne h]; exact (measurable_pi_apply j).comp measurable_fst
  refine (Measure.pi_eq fun s hs => ?_).symm
  rw [Measure.map_apply mu (.univ_pi hs)]
  have e : (fun q : (ι → ℝ) × ℝ => Function.update q.1 i q.2) ⁻¹' Set.univ.pi s = (Set.univ.pi (Function.update s i Set.univ)) ×ˢ s i := by
    ext q; simp only [Set.mem_preimage, Set.mem_univ_pi, Set.mem_prod]
    constructor
    · refine fun h => ⟨fun j => ?_, by simpa using h i⟩
      rcases eq_or_ne j i with rfl | hj
      · simp
      · simpa [Function.update_of_ne hj] using h j
    · rintro ⟨h, h'⟩ j
      rcases eq_or_ne j i with rfl | hj
      · simpa using h'
      · simpa [Function.update_of_ne hj] using h j
  rw [e, Measure.prod_prod, law, Measure.pi_pi, ← mul_prod_erase univ _ (mem_univ i), ← mul_prod_erase univ (fun i => gaussianReal (m i) (w i) (s i)) (mem_univ i)]
  simp only [Function.update_self, measure_univ, one_mul]
  rw [mul_comm]; congr 1
  exact prod_congr rfl fun j hj => by rw [Function.update_of_ne (ne_of_mem_erase hj)]

lemma anew_meas (i : ι) : Measurable fun q : (ι → ℝ) × ℝ => Function.update q.1 i q.2 := measurable_pi_iff.2 fun j => by
    rcases eq_or_ne j i with rfl | h
    · simpa using measurable_snd
    · simp only [Function.update_of_ne h]; exact (measurable_pi_apply j).comp measurable_fst

/-- Two ways are never alike. -/
lemma no_ties (m : ι → ℝ) {w : ι → ℝ≥0} (hw : ∀ i, w i ≠ 0) (i : ι) : ∀ᵐ y ∂law m w, y i ≠ others i y := by
  have ms : MeasurableSet {y : ι → ℝ | y i = others i y} := measurableSet_eq_fun (measurable_pi_apply i) (others_meas i)
  rw [ae_iff]; simp only [ne_eq, not_not]
  rw [← anew m w i, Measure.map_apply (anew_meas i) ms, Measure.prod_apply (anew_meas i ms), lintegral_eq_zero_iff (measurable_measure_prodMk_left (anew_meas i ms))]
  refine .of_forall fun y => ?_
  have := nullSingletonClass_gaussianReal (μ := m i) (hw i)
  have e : Prod.mk y ⁻¹' ((fun q : (ι → ℝ) × ℝ => Function.update q.1 i q.2) ⁻¹' {y | y i = others i y}) = {others i y} := by
    ext t; simp [others_same]
  change gaussianReal (m i) (w i) (Prod.mk y ⁻¹' _) = 0
  rw [e]; exact measure_singleton _

lemma above (m c : ℝ) {w : ℝ≥0} (hw : w ≠ 0) : ∫ t, (if c < t then t - m else 0) ∂gaussianReal m w = w * gaussianPDFReal m w c := by
  have i : Integrable (fun t => t - m) (gaussianReal m w) := (int_id m w).sub (integrable_const m)
  have b := Bend.below m c hw
  have z : ∫ t, (t - m) ∂gaussianReal m w = 0 := by rw [integral_sub (int_id m w) (integrable_const m), integral_id_gaussianReal]; simp
  have e : ∀ t, (if c < t then t - m else 0) = (t - m) + (Set.Iic c).indicator (fun t => m - t) t := fun t => by
    by_cases h : t ≤ c
    · rw [Set.indicator_of_mem (by exact h), ite_eq_right (not_lt.2 h)]; ring
    · rw [Set.indicator_of_notMem (by exact h), ite_eq_left (not_le.1 h)]; ring
  simp_rw [e]
  have i5 : Integrable ((Set.Iic c).indicator (fun t => m - t)) (gaussianReal m w) := (show Integrable (fun t => m - t) (gaussianReal m w) from (integrable_const m).sub (int_id m w)).indicator measurableSet_Iic
  rw [integral_add i i5, z, integral_indicator measurableSet_Iic, b, zero_add]

/-- The way `i`'s own part of the mean pay: its width by its density where the best of the others lies. -/
lemma part (m : ι → ℝ) {w : ι → ℝ≥0} (hw : ∀ i, w i ≠ 0) (i : ι) :
    Integrable (fun y => if others i y < y i then y i - m i else 0) (law m w) ∧ ∫ y, (if others i y < y i then y i - m i else 0) ∂law m w = w i * ∫ y, gaussianPDFReal (m i) (w i) (others i y) ∂law m w := by
  have mf : Measurable fun y : ι → ℝ => if others i y < y i then y i - m i else 0 :=
    Measurable.ite (measurableSet_lt (others_meas i) (measurable_pi_apply i)) ((measurable_pi_apply i).sub_const _) measurable_const
  have it : Integrable (fun y => if others i y < y i then y i - m i else 0) (law m w) :=
    ((int_coord m w i).sub (integrable_const (m i))).abs.mono' mf.aestronglyMeasurable (.of_forall fun y => by
      by_cases h : others i y < y i
      · simp [h]
      · simp [h])
  refine ⟨it, ?_⟩
  have it' := it; rw [← anew m w i, integrable_map_measure mf.aestronglyMeasurable (anew_meas i).aemeasurable] at it'
  nth_rw 1 [← anew m w i]
  rw [integral_map (anew_meas i).aemeasurable mf.aestronglyMeasurable]
  refine (integral_prod _ it').trans ?_
  rw [← integral_const_mul]
  refine integral_congr_ae (.of_forall fun y => ?_)
  simp only [Function.comp, others_same, Function.update_self]; exact above _ _ (hw i)

/-- The certainty loss. -/
noncomputable def cert (m : ι → ℝ) (w : ι → ℝ≥0) : ℝ := ∫ y, best y ∂law m w - best m

lemma parts (m : ι → ℝ) {w : ι → ℝ≥0} (hw : ∀ i, w i ≠ 0) : ∀ᵐ y ∂law m w, ∃ j, best y = y j ∧ ∑ i, (if others i y < y i then y i - m i else 0) = y j - m j := by
  filter_upwards [ae_all_iff.2 (no_ties m hw)] with y hy
  obtain ⟨j, hj⟩ := best_is y
  refine ⟨j, hj, ?_⟩
  rw [sum_eq_single j]
  · refine ite_eq_left (lt_of_le_of_ne ?_ (hy j).symm)
    rw [← hj]; exact sup'_le _ _ fun k _ => le_best y k
  · intro i _ hij
    refine ite_eq_right (not_lt.2 ?_)
    exact ((le_best y i).trans hj.le).trans (le_others y hij.symm)
  · simp

/-- **Many ways, any means and widths**: the certainty loss is no more than the sum over the ways of the width squared by the density where the best of the others lies. -/
theorem ways_loss (m : ι → ℝ) {w : ι → ℝ≥0} (hw : ∀ i, w i ≠ 0) : cert m w ≤ ∑ i, w i * ∫ y, gaussianPDFReal (m i) (w i) (others i y) ∂law m w := by
  rw [← sum_congr rfl fun i _ => (part m hw i).2, ← integral_finsetSum _ fun i _ => (part m hw i).1]
  have : ∫ y, (best y - best m) ∂law m w = cert m w := by rw [integral_sub (int_best m w) (integrable_const _)]; simp [cert]
  rw [← this]
  refine integral_mono_ae ((int_best m w).sub (integrable_const _)) (integrable_finsetSum _ fun i _ => (part m hw i).1) ?_
  filter_upwards [parts m hw] with y hy
  obtain ⟨j, h1, h2⟩ := hy
  simp only [h2, h1]; linarith [le_best m j]

/-- With one mean for all it is just that. -/
theorem ways_same (c : ℝ) {w : ι → ℝ≥0} (hw : ∀ i, w i ≠ 0) : cert (fun _ : ι => c) w = ∑ i, w i * ∫ y, gaussianPDFReal c (w i) (others i y) ∂law (fun _ => c) w := by
  have p := part (fun _ : ι => c) hw
  rw [← sum_congr rfl fun i _ => (p i).2, ← integral_finsetSum _ fun i _ => (p i).1]
  have b : best (fun _ : ι => c) = c := by obtain ⟨i, h⟩ := best_is fun _ : ι => c; exact h
  have : ∫ y, (best y - c) ∂law (fun _ : ι => c) w = cert (fun _ : ι => c) w := by rw [integral_sub (int_best _ w) (integrable_const _)]; simp [cert, b]
  rw [← this]
  refine integral_congr_ae ?_
  filter_upwards [parts (fun _ : ι => c) hw] with y hy
  obtain ⟨j, h1, h2⟩ := hy
  simp only [h2, h1]


/-! ### To be told twice -/

lemma law_shift (x : ι → ℝ) (v : ι → ℝ≥0) : law x v = (law 0 v).map (x + ·) := by
  have h := Measure.pi_map_pi (μ := fun i => gaussianReal ((0 : ι → ℝ) i) (v i)) (f := fun i y => x i + y) (fun i => by fun_prop)
  have e : ∀ i, (gaussianReal ((0 : ι → ℝ) i) (v i)).map (fun y => x i + y) = gaussianReal (x i) (v i) := fun i => by rw [gaussianReal_map_const_add]; simp
  simp only [e] at h; exact h.symm

lemma law_twice (m : ι → ℝ) (w v : ι → ℝ≥0) : ((law m w).prod (law 0 v)).map (fun q => q.1 + q.2) = law m (w + v) := by
  have h := measurePreserving_arrowProdEquivProdArrow ℝ ℝ ι (fun i => gaussianReal (m i) (w i)) (fun i => gaussianReal ((0 : ι → ℝ) i) (v i))
  have g := Measure.pi_map_pi (μ := fun i => (gaussianReal (m i) (w i)).prod (gaussianReal ((0 : ι → ℝ) i) (v i))) (f := fun _ q => q.1 + q.2) (fun i => by fun_prop)
  have e : ∀ i, ((gaussianReal (m i) (w i)).prod (gaussianReal ((0 : ι → ℝ) i) (v i))).map (fun q => q.1 + q.2) = gaussianReal (m i) ((w + v) i) := fun i => by
    have := gaussianReal_conv_gaussianReal (m₁ := m i) (m₂ := (0 : ι → ℝ) i) (v₁ := w i) (v₂ := v i)
    rw [Measure.conv] at this; rw [this]; simp
  simp only [e] at g
  rw [law, law, ← h.map_eq, Measure.map_map (by fun_prop) h.measurable, law, ← g]; rfl

lemma add_meas : Measurable fun q : (ι → ℝ) × (ι → ℝ) => q.1 + q.2 := measurable_fst.add measurable_snd

lemma step_meas {f : (ι → ℝ) → ℝ≥0∞} (hf : Measurable f) (v : ι → ℝ≥0) : Measurable fun x => ∫⁻ y, f y ∂law x v := by
  have e : ∀ x, ∫⁻ y, f y ∂law x v = ∫⁻ y, f (x + y) ∂law 0 v := fun x => by rw [law_shift, lintegral_map hf (by fun_prop)]
  simp_rw [e]; exact (hf.comp add_meas).lintegral_prod_right'

lemma flow {f : (ι → ℝ) → ℝ≥0∞} (hf : Measurable f) (m : ι → ℝ) (w v : ι → ℝ≥0) : ∫⁻ x, ∫⁻ y, f y ∂law x v ∂law m w = ∫⁻ y, f y ∂law m (w + v) := by
  rw [← law_twice, lintegral_map hf add_meas, lintegral_prod (fun q : (ι → ℝ) × (ι → ℝ) => f (q.1 + q.2)) (hf.comp add_meas).aemeasurable]
  exact lintegral_congr fun x => by rw [law_shift, lintegral_map hf (by fun_prop)]

/-- What is hoped of the best pay. -/
noncomputable def hope (m : ι → ℝ) (w : ι → ℝ≥0) : ℝ := ∫ y, best y ∂law m w

lemma hope_twice (m : ι → ℝ) (w v : ι → ℝ≥0) : Integrable (fun x => hope x v) (law m w) ∧ ∫ x, hope x v ∂law m w = hope m (w + v) := by
  have i := int_best m (w + v)
  rw [← law_twice, integrable_map_measure best_meas.aestronglyMeasurable add_meas.aemeasurable] at i
  have e : ∀ x, hope x v = ∫ y, best (x + y) ∂law 0 v := fun x => by rw [hope, law_shift, integral_map (by fun_prop) best_meas.aestronglyMeasurable]
  constructor
  · simp_rw [e]; exact i.integral_prod_left
  · simp_rw [e]
    rw [hope, ← law_twice, integral_map add_meas.aemeasurable best_meas.aestronglyMeasurable]
    exact (integral_prod _ i).symm

/-- **The price to come is today's, with today's bend held.** On a schedule that is fixed, let `v` be what isn't known at some later time, `u` what the mean will have moved by then, so `u + v` is what isn't known today. What a telling `x` then takes off with the mean held still is, in the mean over all answers till then, what `x` takes off today with the mean held still. -/
theorem held (m : ι → ℝ) (u v x : ι → ℝ≥0) (h : x ≤ v) : ∫ y, (hope y v - hope y (v - x)) ∂law m u = hope m (u + v) - hope m (u + v - x) := by
  rw [integral_sub (hope_twice m u v).1 (hope_twice m u (v - x)).1, (hope_twice m u v).2, (hope_twice m u (v - x)).2, show u + (v - x) = u + v - x from funext fun i => (add_tsub_assoc_of_le (h i) _).symm]

/-- **But what is still lost at that time** is, in the mean, by how far the mean will have moved: so a schedule is worth what `u` alone brings, and not what the held prices sum to. -/
theorem lost_later (m : ι → ℝ) (u v : ι → ℝ≥0) : ∫ y, cert y v ∂law m u = cert m (u + v) - cert m u := by
  have e : ∀ y, cert y v = hope y v - best y := fun _ => rfl
  simp_rw [e]
  rw [integral_sub (hope_twice m u v).1 (int_best m u), (hope_twice m u v).2]; simp only [cert, hope]; ring

/-! ### Agents, and the price at first sight -/

/-- What an agent does in `n` episodes: how much it asks of each way in this one, and then what, by the means it then has. -/
def Plan (ι : Type u) : ℕ → Type u
  | 0 => PUnit
  | n + 1 => (ι → ℝ≥0) × ((ι → ℝ) → Plan ι n)

/-- How far the means move when `s` is told and `p` was known. -/
noncomputable def mv (p s : ι → ℝ≥0) : ι → ℝ≥0 := p⁻¹ - (p + s)⁻¹

/-- What it loses in the mean over the belief: `a i` for a telling of one of the way `i`, and each episode the certainty loss of its morning. -/
noncomputable def lose (a : ι → ℝ) : ∀ n, Plan ι n → (ι → ℝ) → (ι → ℝ≥0) → ℝ≥0∞
  | 0, _, _, _ => 0
  | n + 1, s, m, p => ENNReal.ofReal (∑ i, a i * s.1 i + cert m p⁻¹) + ∫⁻ y, lose a n (s.2 y) y (p + s.1) ∂law m (mv p s.1)

/-- **The price at first sight of the way `i`**: what one more telling takes off the certainty loss of an episode, with the mean held still. -/
noncomputable def worth (m : ι → ℝ) (p : ι → ℝ≥0) (i : ι) : ℝ := (((p i)⁻¹ : ℝ≥0) : ℝ) ^ 2 * ∫ y, 1 / 2 * gaussianPDFReal (m i) (p i)⁻¹ (others i y) ∂law m p⁻¹

/-- An agent that at no record asks what isn't worth its price, even were it to serve all of `N` episodes. How much it asks, and whether it counts those done, those left or less, is free. -/
def Sighted (a : ι → ℝ) (N : ℕ) : ∀ n, Plan ι n → (ι → ℝ) → (ι → ℝ≥0) → Prop
  | 0, _, _, _ => True
  | n + 1, s, m, p => (∀ i, s.1 i ≠ 0 → a i < N * worth m p i) ∧ ∀ y, Sighted a N n (s.2 y) y (p + s.1)

lemma cert_nonneg (m : ι → ℝ) (w : ι → ℝ≥0) : 0 ≤ cert m w := by
  obtain ⟨i, hi⟩ := best_is m
  have h : ∫ y, y i ∂law m w ≤ ∫ y, best y ∂law m w := integral_mono (int_coord m w i) (int_best m w) fun y => le_best y i
  have e : ∫ y, y i ∂law m w = m i := by
    have := integral_comp_eval (μ := fun i => gaussianReal (m i) (w i)) (i := i) (f := fun x : ℝ => x) (by fun_prop)
    exact this.trans integral_id_gaussianReal
  rw [cert, hi]; linarith

lemma untold (m : ι → ℝ) (f : (ι → ℝ) → ℝ≥0∞) : ∫⁻ y, f y ∂law m 0 = f m := by
  have h : ∀ᵐ y ∂law m 0, y = m := by
    have : ∀ i, ∀ᵐ y ∂law m 0, y i = m i := fun i => by
      refine (Measure.tendsto_eval_ae_ae (μ := fun i => gaussianReal (m i) ((0 : ι → ℝ≥0) i)) (i := i)).eventually (p := fun x => x = m i) ?_
      simp only [Pi.zero_apply, gaussianReal_zero_var]; exact (ae_dirac_iff (measurableSet_singleton _)).2 rfl
    exact (ae_all_iff.2 this).mono fun y hy => funext hy
  rw [lintegral_congr_ae (g := fun _ => f m) (h.mono fun y hy => by simp only [hy]), lintegral_const, measure_univ, mul_one]

lemma asks_none (a : ι → ℝ) {n : ℕ} (s : Plan ι (n + 1)) (h : s.1 = 0) (m p) : lose a (n + 1) s m p = ENNReal.ofReal (cert m p⁻¹) + lose a n (s.2 m) m p := by
  rw [lose, h, show mv p 0 = 0 from funext fun i => by simp [mv], untold]; simp

/-- **Where no way is worth its price at first sight, such an agent asks nothing, learns nothing and stays.** -/
theorem stays {a : ι → ℝ} {N : ℕ} {m : ι → ℝ} {p : ι → ℝ≥0} (h : ∀ i, N * worth m p i ≤ a i) : ∀ n (s : Plan ι n), Sighted a N n s m p → lose a n s m p = n * ENNReal.ofReal (cert m p⁻¹)
  | 0, _, _ => by simp [lose]
  | n + 1, s, hs => by
    have z : s.1 = 0 := funext fun i => by_contra fun hi => absurd (hs.1 i hi) (not_lt.2 (h i))
    have hs2 := hs.2 m
    rw [z, add_zero] at hs2
    rw [asks_none a s z, stays h n _ hs2]; push_cast; ring

/-- **At rest, many ways**: then living by the mean loses at most twice the price of all that is known. -/
theorem ways_rest {a : ι → ℝ} (n : ℕ) (m : ι → ℝ) {p : ι → ℝ≥0} (hp : ∀ i, p i ≠ 0) (h : ∀ i, n * worth m p i ≤ a i) : n * cert m p⁻¹ ≤ 2 * ∑ i, a i * p i := by
  refine (mul_le_mul_of_nonneg_left (ways_loss (w := p⁻¹) m fun i => inv_ne_zero (hp i)) (Nat.cast_nonneg _)).trans ?_
  rw [mul_sum, mul_sum]
  refine sum_le_sum fun i _ => ?_
  have p0 : (0 : ℝ) < p i := by exact_mod_cast pos_iff_ne_zero.2 (hp i)
  have := mul_le_mul_of_nonneg_right (h i) p0.le
  rw [worth, integral_const_mul] at this
  refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left this zero_le_two)
  rw [show (p⁻¹ : ι → ℝ≥0) i = (p i)⁻¹ from rfl]
  generalize ∫ y, gaussianPDFReal (m i) (p i)⁻¹ (others i y) ∂law m p⁻¹ = I
  rw [NNReal.coe_inv]; field_simp

/-! ### A rival that goes by its answers -/

def never : ∀ n, Plan ι n
  | 0 => PUnit.unit
  | n + 1 => (0, fun _ => never n)

lemma never_loses (a : ι → ℝ) (m p) : ∀ n, lose a n (never n) m p = n * ENNReal.ofReal (cert m p⁻¹)
  | 0 => by simp [lose]
  | n + 1 => by rw [asks_none a (never (n + 1)) rfl, show (never (n + 1) : Plan ι (n + 1)).2 m = never n from rfl, never_loses a m p n]; push_cast; ring

/-- Of all ways a little, till `q` is known; then only of those whose mean came out at `τ` or more, till `r` is known; then live by the mean. -/
noncomputable def rival (q r : ℝ≥0) (τ : ℝ) (n : ℕ) : Plan ι (n + 2) := (fun _ => q - 1, fun y => (fun i => if τ ≤ y i then r - q else 0, fun _ => never n))

/-- Something above 0 whose mean only grows. -/
noncomputable def lift (i₀ : ι) (v : ι → ℝ) : ℝ≥0∞ := ENNReal.ofReal (best v + |v i₀|)
lemma lift_meas (i₀ : ι) : Measurable (lift i₀) := (best_meas.add (continuous_abs.measurable.comp (measurable_pi_apply i₀))).ennreal_ofReal

lemma mean_abs (i₀ : ι) (x : ι → ℝ) (w) : ∫ v, |v i₀| ∂law x w = ∫ y, |y| ∂gaussianReal (x i₀) (w i₀) :=
  integral_comp_eval (μ := fun i => gaussianReal (x i) (w i)) (i := i₀) (f := fun x : ℝ => |x|) (by fun_prop)

lemma lift_ge (i₀ : ι) (x : ι → ℝ) (w) : ENNReal.ofReal (cert x w + (best x + |x i₀|)) ≤ ∫⁻ v, lift i₀ v ∂law x w := by
  have i1 := int_best x w
  have i2 := (int_coord x w i₀).abs
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) ((ENNReal.ofReal_le_ofReal (le_refl (∫ v, (best v + |v i₀|) ∂law x w))).trans ?_)
  · rw [integral_add i1 i2, mean_abs, cert]; have := Adapting.cert_nonneg (x i₀) (w i₀); rw [Adapting.cert] at this; linarith
  · have i3 : Integrable (fun v : ι → ℝ => best v + |v i₀|) (law x w) := i1.add i2
    have nn : ∀ v : ι → ℝ, 0 ≤ best v + |v i₀| := fun v => by linarith [le_best v i₀, neg_abs_le (v i₀)]
    rw [ofReal_integral_eq_lintegral_ofReal i3 (.of_forall nn)]; exact le_rfl

lemma lift_all (i₀ : ι) : ∫⁻ v, lift i₀ v ∂law 0 1 ≤ ENNReal.ofReal (cert (0 : ι → ℝ) 1 + 1) := by
  have i1 := int_best (0 : ι → ℝ) 1
  have i2 := (int_coord (0 : ι → ℝ) 1 i₀).abs
  have i3 : Integrable (fun v : ι → ℝ => best v + |v i₀|) (law 0 1) := i1.add i2
  have nn : ∀ v : ι → ℝ, 0 ≤ best v + |v i₀| := fun v => by linarith [le_best v i₀, neg_abs_le (v i₀)]
  have b : best (0 : ι → ℝ) = 0 := by obtain ⟨i, h⟩ := best_is (0 : ι → ℝ); exact h
  unfold lift
  rw [← ofReal_integral_eq_lintegral_ofReal i3 (.of_forall nn), integral_add i1 i2, mean_abs, cert, b]
  refine ENNReal.ofReal_le_ofReal ?_
  have := K_high; rw [K] at this; simp only [Pi.zero_apply, Pi.one_apply]; linarith

lemma lift_low {i₀ : ι} (l : ℝ) (x : ι → ℝ) (w) : ENNReal.ofReal (cert x w) + ENNReal.ofReal l ≤ ∫⁻ v, lift i₀ v ∂law x w + {x : ι → ℝ | ∀ i, x i < l}.indicator (fun _ => ENNReal.ofReal l) x := by
  have nn : 0 ≤ best x + |x i₀| := by linarith [le_best x i₀, neg_abs_le (x i₀)]
  have c := cert_nonneg x w
  by_cases h : ∀ i, x i < l
  · rw [Set.indicator_of_mem (by exact h)]
    exact add_le_add ((ENNReal.ofReal_le_ofReal (by linarith)).trans (lift_ge i₀ x w)) le_rfl
  · rw [Set.indicator_of_notMem (by exact h), add_zero]
    rcases le_or_gt l 0 with l0 | l0
    · rw [ENNReal.ofReal_of_nonpos l0, add_zero]; exact (ENNReal.ofReal_le_ofReal (by linarith)).trans (lift_ge i₀ x w)
    · obtain ⟨i, hi⟩ := not_forall.1 h
      rw [← ENNReal.ofReal_add c l0.le]
      exact (ENNReal.ofReal_le_ofReal (by linarith [le_best x i, not_lt.1 hi, abs_nonneg (x i₀)])).trans (lift_ge i₀ x w)

lemma none_high (τ l : ℝ) (u : ι → ℝ≥0) (u₂ : ℝ≥0) (y : ι → ℝ) (hu : ∀ i, τ ≤ y i → u i = u₂) :
    law y u {x | ∀ i, x i < l} ≤ law 0 (fun _ => u₂) {g | ∀ i, ¬ (τ ≤ y i ∧ l - τ ≤ g i)} := by
  have e1 : {x : ι → ℝ | ∀ i, x i < l} = Set.univ.pi fun _ => Set.Iio l := by ext; simp
  have e2 : {g : ι → ℝ | ∀ i, ¬ (τ ≤ y i ∧ l - τ ≤ g i)} = Set.univ.pi fun i => {g | ¬ (τ ≤ y i ∧ l - τ ≤ g)} := by ext; simp
  rw [e1, e2, law, law, Measure.pi_pi, Measure.pi_pi]
  refine prod_le_prod fun i _ => ?_
  by_cases h : τ ≤ y i
  · rw [hu i h, show gaussianReal (y i) u₂ = (gaussianReal 0 u₂).map (y i + ·) by rw [gaussianReal_map_const_add, zero_add], Measure.map_apply (by fun_prop) measurableSet_Iio]
    refine measure_mono fun g (hg : y i + g < l) => ?_
    simp only [Set.mem_ofPred_eq, h, true_and, not_le]; linarith
  · have : {g : ℝ | ¬ (τ ≤ y i ∧ l - τ ≤ g)} = Set.univ := by ext; simp [h]
    rw [this, measure_univ]; exact prob_le_one

/-- The chance that no way comes out high both times. -/
lemma none_twice (τ l : ℝ) (u₁ u₂ : ℝ≥0) {P : ℝ} (hP : ENNReal.ofReal P ≤ gaussianReal 0 u₁ (Set.Ici τ) * gaussianReal 0 u₂ (Set.Ici (l - τ))) :
    Measurable (fun y : ι → ℝ => law 0 (fun _ => u₂) {g : ι → ℝ | ∀ i, ¬ (τ ≤ y i ∧ l - τ ≤ g i)}) ∧
    ∫⁻ y, law 0 (fun _ => u₂) {g : ι → ℝ | ∀ i, ¬ (τ ≤ y i ∧ l - τ ≤ g i)} ∂law (0 : ι → ℝ) (fun _ => u₁) ≤ ENNReal.ofReal (Real.exp (-(Fintype.card ι * P))) := by
  have ms : MeasurableSet {q : (ι → ℝ) × (ι → ℝ) | ∀ i, ¬ (τ ≤ q.1 i ∧ l - τ ≤ q.2 i)} := by
    refine measurableSet_setOfPred.2 (Measurable.forall fun i => ?_)
    refine Measurable.not (Measurable.and ?_ ?_)
    · exact measurableSet_setOfPred.1 (measurableSet_le measurable_const ((measurable_pi_apply i).comp measurable_fst))
    · exact measurableSet_setOfPred.1 (measurableSet_le measurable_const ((measurable_pi_apply i).comp measurable_snd))
  refine ⟨measurable_measure_prodMk_left ms, ?_⟩
  have e := (Measure.prod_apply (μ := law (0 : ι → ℝ) (fun _ => u₁)) (ν := law (0 : ι → ℝ) (fun _ => u₂)) ms).symm
  refine (le_of_eq e).trans ?_
  have h := measurePreserving_arrowProdEquivProdArrow ℝ ℝ ι (fun i => gaussianReal ((0 : ι → ℝ) i) u₁) (fun i => gaussianReal ((0 : ι → ℝ) i) u₂)
  rw [law, law, ← h.map_eq, Measure.map_apply h.measurable ms]
  have e2 : (MeasurableEquiv.arrowProdEquivProdArrow ℝ ℝ ι) ⁻¹' {q : (ι → ℝ) × (ι → ℝ) | ∀ i, ¬ (τ ≤ q.1 i ∧ l - τ ≤ q.2 i)} = Set.univ.pi fun _ => (Set.Ici τ ×ˢ Set.Ici (l - τ))ᶜ := by
    ext z; simp only [Set.mem_preimage, Set.mem_ofPred_eq, Set.mem_univ_pi, Set.mem_compl_iff, Set.mem_prod, Set.mem_Ici]; rfl
  rw [e2, Measure.pi_pi]
  simp only [Pi.zero_apply]
  rw [prod_const, prob_compl_eq_one_sub (measurableSet_Ici.prod measurableSet_Ici), Measure.prod_prod, card_univ]
  have h1 : 1 - gaussianReal 0 u₁ (Set.Ici τ) * gaussianReal 0 u₂ (Set.Ici (l - τ)) ≤ ENNReal.ofReal (Real.exp (-P)) := by
    refine (tsub_le_tsub_left hP 1).trans ?_
    rcases le_or_gt P 0 with h | h
    · refine tsub_le_self.trans ?_
      rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (Real.one_le_exp (by linarith))
    · rw [← ENNReal.ofReal_one, ← ENNReal.ofReal_sub _ h.le]
      exact ENNReal.ofReal_le_ofReal (by linarith [Real.add_one_le_exp (-P)])
  refine (pow_le_pow_left₀ zero_le h1 _).trans (le_of_eq ?_)
  rw [← ENNReal.ofReal_pow (Real.exp_pos _).le, ← Real.exp_natCast_mul]; congr 2; ring

/-- **What the rival loses**, and `n l` with it. `q` and `r` are known after its two asks, `P₁` the chance that a way is asked a second time. -/
lemma rival_loses {a : ι → ℝ} (ha : ∀ i, 0 ≤ a i) {q r : ℝ≥0} (hq : 1 ≤ q) (hr : q ≤ r) (τ l : ℝ) {P P₁ : ℝ} (P0 : 0 ≤ P₁) (n : ℕ)
    (h1 : gaussianReal 0 (1 - q⁻¹) (Set.Ici τ) ≤ ENNReal.ofReal P₁) (hP : ENNReal.ofReal P ≤ gaussianReal 0 (1 - q⁻¹) (Set.Ici τ) * gaussianReal 0 (q⁻¹ - r⁻¹) (Set.Ici (l - τ))) :
    lose a (n + 2) (rival q r τ n) (0 : ι → ℝ) 1 + n * ENNReal.ofReal l ≤
      ENNReal.ofReal ((∑ i, a i) * (q - 1) + cert (0 : ι → ℝ) 1) + ENNReal.ofReal ((∑ i, a i) * r * P₁) + (n + 1) * ENNReal.ofReal (cert (0 : ι → ℝ) 1 + 1) + n * (ENNReal.ofReal l * ENNReal.ofReal (Real.exp (-(Fintype.card ι * P)))) := by
  obtain ⟨i₀⟩ : Nonempty ι := inferInstance
  have q0 : 0 < q := one_pos.trans_le hq
  have r0 : 0 < r := q0.trans_le hr
  set t : (ι → ℝ) → ι → ℝ≥0 := fun y i => if τ ≤ y i then r - q else 0 with ht
  set Q : ι → ℝ≥0 := fun _ => q with hQ
  have eQ : (1 : ι → ℝ≥0) + (fun _ => q - 1) = Q := by ext i; simp [hQ, add_tsub_cancel_of_le hq]
  have eu : mv (1 : ι → ℝ≥0) (fun _ => q - 1) = fun _ => 1 - q⁻¹ := by rw [mv, eQ]; ext i; simp [hQ]
  have back : ∀ y, mv Q (t y) + (Q + t y)⁻¹ = Q⁻¹ := fun y => by
    ext i; simp only [mv, Pi.add_apply, Pi.sub_apply, Pi.inv_apply]
    rw [tsub_add_cancel_of_le (inv_anti₀ q0 (le_add_of_nonneg_right zero_le))]
  have eone : (fun _ : ι => 1 - q⁻¹) + Q⁻¹ = 1 := by ext i; simp only [Pi.add_apply, Pi.inv_apply, hQ]; rw [tsub_add_cancel_of_le (inv_le_one_of_one_le₀ hq)]; rfl
  set G : (ι → ℝ) → ℝ≥0∞ := fun y => ∫⁻ v, lift i₀ v ∂law y Q⁻¹ with hG
  have Gm : Measurable G := step_meas (lift_meas i₀) _
  set Z : (ι → ℝ) → ℝ≥0∞ := fun y => law 0 (fun _ => q⁻¹ - r⁻¹) {g : ι → ℝ | ∀ i, ¬ (τ ≤ y i ∧ l - τ ≤ g i)} with hZ
  obtain ⟨Zm, Zi⟩ := none_twice (ι := ι) τ l (1 - q⁻¹) (q⁻¹ - r⁻¹) hP
  -- the episodes after both asks
  have late : ∀ y, ∫⁻ x, (n : ℝ≥0∞) * ENNReal.ofReal (cert x (Q + t y)⁻¹) ∂law y (mv Q (t y)) + n * ENNReal.ofReal l ≤ n * (G y + ENNReal.ofReal l * Z y) := fun y => by
    have c : (n : ℝ≥0∞) * ENNReal.ofReal l = ∫⁻ _, n * ENNReal.ofReal l ∂law y (mv Q (t y)) := by simp
    rw [c, ← lintegral_add_right _ measurable_const]
    have ms : MeasurableSet {x : ι → ℝ | ∀ i, x i < l} := by
      refine measurableSet_setOfPred.2 (Measurable.forall fun i => measurableSet_setOfPred.1 (measurableSet_lt (measurable_pi_apply i) measurable_const))
    calc _ ≤ ∫⁻ x, n * (∫⁻ v, lift i₀ v ∂law x (Q + t y)⁻¹ + {x : ι → ℝ | ∀ i, x i < l}.indicator (fun _ => ENNReal.ofReal l) x) ∂law y (mv Q (t y)) :=
          lintegral_mono fun x => by simp only [← mul_add]; exact mul_le_mul' le_rfl (lift_low l x _)
      _ = n * (G y + ENNReal.ofReal l * law y (mv Q (t y)) {x | ∀ i, x i < l}) := by
          have m1 : Measurable fun x => ∫⁻ v, lift i₀ v ∂law x (Q + t y)⁻¹ := step_meas (lift_meas i₀) _
          have m2 : Measurable ({x : ι → ℝ | ∀ i, x i < l}.indicator fun _ => ENNReal.ofReal l) := measurable_const.indicator ms
          rw [lintegral_const_mul (f := fun x => ∫⁻ v, lift i₀ v ∂law x (Q + t y)⁻¹ + {x : ι → ℝ | ∀ i, x i < l}.indicator (fun _ => ENNReal.ofReal l) x) _ (m1.add m2), lintegral_add_left m1, flow (lift_meas i₀), back, lintegral_indicator_const ms]
      _ ≤ _ := by
          refine mul_le_mul' le_rfl (add_le_add le_rfl (mul_le_mul' le_rfl (none_high τ l _ _ y fun i hi => ?_)))
          simp only [mv, ht, hQ, Pi.sub_apply, Pi.inv_apply, Pi.add_apply, ite_eq_left hi, add_tsub_cancel_of_le hr]
  -- what is asked the second time
  have asked : ∫⁻ y, ENNReal.ofReal (∑ i, a i * t y i) ∂law (0 : ι → ℝ) (fun _ => 1 - q⁻¹) ≤ ENNReal.ofReal ((∑ i, a i) * r * P₁) := by
    have e : ∀ y, ENNReal.ofReal (∑ i, a i * t y i) = ∑ i, (Set.Ici τ).indicator (fun _ => ENNReal.ofReal (a i * (r - q : ℝ≥0))) (y i) := fun y => by
      rw [ENNReal.ofReal_sum_of_nonneg fun i _ => mul_nonneg (ha i) (NNReal.coe_nonneg (t y i))]
      refine sum_congr rfl fun i _ => ?_
      by_cases hi : τ ≤ y i
      · rw [Set.indicator_of_mem (by exact hi)]; simp only [ht, ite_eq_left hi]
      · rw [Set.indicator_of_notMem (by exact hi)]; simp only [ht, ite_eq_right hi]; simp
    simp_rw [e]
    have mi : ∀ i, Measurable fun y : ι → ℝ => (Set.Ici τ).indicator (fun _ => ENNReal.ofReal (a i * (r - q : ℝ≥0))) (y i) := fun i => (measurable_const.indicator measurableSet_Ici).comp (measurable_pi_apply i)
    rw [lintegral_finsetSum _ fun i _ => mi i]
    calc _ ≤ ∑ i, ENNReal.ofReal (a i * r * P₁) := sum_le_sum fun i _ => by
          have pr := measurePreserving_eval (fun _ : ι => gaussianReal 0 (1 - q⁻¹)) i
          have := pr.lintegral_comp (f := (Set.Ici τ).indicator (fun _ => ENNReal.ofReal (a i * (r - q : ℝ≥0)))) (measurable_const.indicator measurableSet_Ici)
          refine (le_of_eq this).trans ?_
          rw [lintegral_indicator_const measurableSet_Ici, ENNReal.ofReal_mul (mul_nonneg (ha i) (NNReal.coe_nonneg r))]
          refine mul_le_mul' (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left ?_ (ha i))) h1
          exact_mod_cast tsub_le_self
      _ = _ := by rw [← ENNReal.ofReal_sum_of_nonneg fun i _ => mul_nonneg (mul_nonneg (ha i) (NNReal.coe_nonneg r)) P0, ← sum_mul, ← sum_mul]
  have all : ∫⁻ y, G y ∂law (0 : ι → ℝ) (fun _ => 1 - q⁻¹) ≤ ENNReal.ofReal (cert (0 : ι → ℝ) 1 + 1) := by
    rw [hG, flow (lift_meas i₀), eone]; exact lift_all i₀
  have tm : Measurable fun y => ENNReal.ofReal (∑ i, a i * t y i) := by
    refine (Finset.measurable_sum _ fun i _ => ?_).ennreal_ofReal
    refine Measurable.const_mul ?_ _
    exact (Measurable.ite (measurableSet_le measurable_const (measurable_pi_apply i)) measurable_const measurable_const).coe_nnreal_real
  have second : ∫⁻ y, lose a (n + 1) (t y, fun _ => never n) y Q ∂law (0 : ι → ℝ) (fun _ => 1 - q⁻¹) + n * ENNReal.ofReal l ≤
      ENNReal.ofReal ((∑ i, a i) * r * P₁) + (n + 1) * ENNReal.ofReal (cert (0 : ι → ℝ) 1 + 1) + n * (ENNReal.ofReal l * ENNReal.ofReal (Real.exp (-(Fintype.card ι * P)))) := by
    have c : (n : ℝ≥0∞) * ENNReal.ofReal l = ∫⁻ _, n * ENNReal.ofReal l ∂law (0 : ι → ℝ) (fun _ => 1 - q⁻¹) := by simp
    nth_rw 1 [c]
    rw [← lintegral_add_right _ measurable_const]
    calc _ ≤ ∫⁻ y, (ENNReal.ofReal (∑ i, a i * t y i) + ((n + 1) * G y + n * (ENNReal.ofReal l * Z y))) ∂law (0 : ι → ℝ) (fun _ => 1 - q⁻¹) := lintegral_mono fun y => by
          simp only [lose, never_loses]
          have nn : 0 ≤ ∑ i, a i * (t y i : ℝ) := sum_nonneg fun i _ => mul_nonneg (ha i) (NNReal.coe_nonneg (t y i))
          have g : ENNReal.ofReal (cert y Q⁻¹) ≤ G y := (ENNReal.ofReal_le_ofReal (by linarith [le_best y i₀, neg_abs_le (y i₀)])).trans (lift_ge i₀ y _)
          rw [ENNReal.ofReal_add nn (cert_nonneg _ _), add_assoc, add_assoc]
          refine add_le_add le_rfl ((add_le_add g (late y)).trans (le_of_eq (by ring)))
      _ = ∫⁻ y, ENNReal.ofReal (∑ i, a i * t y i) ∂law (0 : ι → ℝ) (fun _ => 1 - q⁻¹) + ((n + 1) * ∫⁻ y, G y ∂law (0 : ι → ℝ) (fun _ => 1 - q⁻¹) + n * (ENNReal.ofReal l * ∫⁻ y, Z y ∂law (0 : ι → ℝ) (fun _ => 1 - q⁻¹))) := by
          rw [lintegral_add_left tm, lintegral_add_left (Gm.const_mul _), lintegral_const_mul _ Gm, lintegral_const_mul _ (Zm.const_mul _), lintegral_const_mul _ Zm]
      _ ≤ _ := by rw [add_assoc]; gcongr
  have e : lose a (n + 2) (rival q r τ n) (0 : ι → ℝ) 1 = ENNReal.ofReal ((∑ i, a i) * (q - 1) + cert (0 : ι → ℝ) 1) + ∫⁻ y, lose a (n + 1) (t y, fun _ => never n) y Q ∂law (0 : ι → ℝ) (fun _ => 1 - q⁻¹) := by
    have : lose a (n + 2) (rival q r τ n) (0 : ι → ℝ) 1 = ENNReal.ofReal (∑ i, a i * ((q - 1 : ℝ≥0) : ℝ) + cert (0 : ι → ℝ) 1⁻¹) + ∫⁻ y, lose a (n + 1) (t y, fun _ => never n) y (1 + fun _ => q - 1) ∂law (0 : ι → ℝ) (mv 1 fun _ => q - 1) := rfl
    rw [this, eQ, eu, ← sum_mul, NNReal.coe_sub hq, inv_one]; rfl
  rw [e, add_assoc]
  refine (add_le_add le_rfl second).trans (le_of_eq (by ring))

/-! ### No constant -/

lemma tail_low {u : ℝ≥0} (hu : u ≠ 0) {x : ℝ} (hx : 0 ≤ x) : ENNReal.ofReal ((√(2 * Real.pi))⁻¹ * Real.exp (-((x / √u + 1) ^ 2 / 2))) ≤ gaussianReal 0 u (Set.Ici x) := by
  have u0 : (0 : ℝ) < u := by exact_mod_cast pos_iff_ne_zero.2 hu
  have s0 : 0 < √(u : ℝ) := Real.sqrt_pos.2 u0
  have ss : √(u : ℝ) ^ 2 = u := Real.sq_sqrt u0.le
  set c := (√(2 * Real.pi * u))⁻¹ * Real.exp (-(x + √u) ^ 2 / (2 * u)) with hc
  have c0 : 0 ≤ c := by positivity
  have e : (√(2 * Real.pi))⁻¹ * Real.exp (-((x / √u + 1) ^ 2 / 2)) = c * √u := by
    have z : x / √u + 1 = (x + √u) / √u := by field_simp
    have z2 : -((x / √u + 1) ^ 2 / 2) = -(x + √u) ^ 2 / (2 * u) := by rw [z, div_pow, ss]; field_simp
    rw [hc, Real.sqrt_mul (show 0 ≤ 2 * Real.pi by positivity) (u : ℝ), z2]
    have : 0 < √(2 * Real.pi) := by positivity
    field_simp
  rw [e, gaussianReal_apply 0 hu]
  calc _ = ∫⁻ _ in Set.Icc x (x + √u), ENNReal.ofReal c := by rw [setLIntegral_const, Real.volume_Icc, ← ENNReal.ofReal_mul c0]; congr 1; ring
    _ ≤ ∫⁻ y in Set.Icc x (x + √u), gaussianPDF 0 u y := setLIntegral_mono (measurable_gaussianPDF 0 u) fun y hy => ENNReal.ofReal_le_ofReal (by
        rw [gaussianPDFReal_def, hc]; simp only [sub_zero]
        have : y ^ 2 ≤ (x + √u) ^ 2 := pow_le_pow_left₀ (hx.trans hy.1) hy.2 2
        gcongr)
    _ ≤ _ := lintegral_mono_set fun y hy => hy.1

lemma tail_up {u : ℝ≥0} (hu : u ≠ 0) {x : ℝ} (hx : 0 ≤ x) : gaussianReal 0 u (Set.Ici x) ≤ ENNReal.ofReal (Real.exp (-(x ^ 2 / (2 * u)))) := by
  have u0 : (0 : ℝ) < u := by exact_mod_cast pos_iff_ne_zero.2 hu
  set l : ℝ := x / u with hl
  have l0 : 0 ≤ l := by positivity
  have mg : ∫ y, Real.exp (l * y) ∂gaussianReal 0 u = Real.exp (u * l ^ 2 / 2) := by
    have := congrFun (mgf_id_gaussianReal (μ := 0) (v := u)) l
    simp only [mgf, id] at this; rw [this]; congr 1; ring
  have i : Integrable (fun y => Real.exp (-(l * x)) * Real.exp (l * y)) (gaussianReal 0 u) := (integrable_exp_mul_gaussianReal _).const_mul _
  calc gaussianReal 0 u (Set.Ici x) = ∫⁻ y, (Set.Ici x).indicator (fun _ => 1) y ∂gaussianReal 0 u := by rw [lintegral_indicator_const measurableSet_Ici, one_mul]
    _ ≤ ∫⁻ y, ENNReal.ofReal (Real.exp (-(l * x)) * Real.exp (l * y)) ∂gaussianReal 0 u := lintegral_mono fun y => by
        by_cases hy : y ∈ Set.Ici x
        · rw [Set.indicator_of_mem hy, ← ENNReal.ofReal_one, ← Real.exp_add]
          exact ENNReal.ofReal_le_ofReal (Real.one_le_exp (by nlinarith [mul_le_mul_of_nonneg_left (Set.mem_Ici.1 hy) l0]))
        · rw [Set.indicator_of_notMem hy]; exact zero_le
    _ = _ := by
        rw [← ofReal_integral_eq_lintegral_ofReal i (.of_forall fun _ => by positivity), integral_const_mul, mg, ← Real.exp_add]
        congr 2; rw [hl]; field_simp; ring

/-- The best of `d` is no more, in the mean, than the root of twice the log of `d`, and 1. -/
lemma best_high {h : ℝ} (h0 : 0 ≤ h) (hd : Real.exp (h ^ 2 / 2) = Fintype.card ι) : cert (0 : ι → ℝ) 1 ≤ h + 1 := by
  have b : best (0 : ι → ℝ) = 0 := by obtain ⟨i, h⟩ := best_is (0 : ι → ℝ); exact h
  set f : ℝ → ℝ := fun t => if h < t then t - 0 else 0 with hf
  have fi : Integrable f (gaussianReal 0 1) := by
    refine (int_id 0 1).abs.mono' (Measurable.ite measurableSet_Ioi (measurable_id.sub_const 0) measurable_const).aestronglyMeasurable (.of_forall fun t => ?_)
    by_cases ht : h < t
    · simp [hf, ht]
    · simp [hf, ht]
  have fv : ∫ t, f t ∂gaussianReal 0 1 = gaussianPDFReal 0 1 h := by have := above 0 h (w := 1) one_ne_zero; simpa [hf] using this
  have ci : ∀ i, Integrable (fun y : ι → ℝ => f (y i)) (law 0 1) := fun i => integrable_comp_eval (μ := fun i => gaussianReal ((0 : ι → ℝ) i) ((1 : ι → ℝ≥0) i)) (i := i) (f := f) fi
  have cv : ∀ i, ∫ y : ι → ℝ, f (y i) ∂law 0 1 = gaussianPDFReal 0 1 h := fun i =>
    (integral_comp_eval (μ := fun i => gaussianReal ((0 : ι → ℝ) i) ((1 : ι → ℝ≥0) i)) (i := i) (f := f) fi.1).trans fv
  have f0 : ∀ t, 0 ≤ f t := fun t => by
    by_cases ht : h < t
    · simp only [hf, ite_eq_left ht]; linarith
    · simp only [hf, ite_eq_right ht]; exact le_rfl
  have le : ∫ y, best y ∂law (0 : ι → ℝ) 1 ≤ ∫ y, (h + ∑ i, f (y i)) ∂law (0 : ι → ℝ) 1 := integral_mono (int_best _ _) ((integrable_const h).add (integrable_finsetSum _ fun i _ => ci i)) fun y => by
    obtain ⟨j, hj⟩ := best_is y
    have := single_le_sum (f := fun i => f (y i)) (fun i _ => f0 (y i)) (mem_univ j)
    simp only at this ⊢; rw [hj]; refine le_trans ?_ (add_le_add le_rfl this)
    by_cases ht : h < y j
    · simp only [hf, ite_eq_left ht]; linarith
    · linarith [f0 (y j)]
  rw [integral_add (integrable_const h) (integrable_finsetSum _ fun i _ => ci i), integral_finsetSum _ fun i _ => ci i] at le
  simp only [cv, sum_const, card_univ, nsmul_eq_mul, integral_const, probReal_univ, one_smul] at le
  rw [cert, b, sub_zero]; refine le.trans (add_le_add le_rfl ?_)
  rw [← hd, gaussianPDFReal_def]; simp only [NNReal.coe_one, mul_one, sub_zero]
  have pi : (√(2 * Real.pi))⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (Real.one_le_sqrt.2 (by linarith [Real.pi_gt_three]))
  rw [mul_left_comm, ← Real.exp_add, show h ^ 2 / 2 + -h ^ 2 / 2 = 0 by ring, Real.exp_zero, mul_one]; exact pi

lemma worth_sum (N : ℕ) : ∑ i : ι, (N : ℝ) * worth (0 : ι → ℝ) 1 i = N * cert (0 : ι → ℝ) 1 / 2 := by
  have h := ways_same (ι := ι) 0 (w := 1) fun _ => one_ne_zero
  have e : (fun _ : ι => (0 : ℝ)) = 0 := rfl
  rw [e] at h
  rw [h, mul_div_assoc, sum_div, mul_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [worth, integral_const_mul]; simp only [Pi.one_apply, Pi.zero_apply, inv_one, NNReal.coe_one]; ring

lemma worth_pos (i : ι) : 0 < worth (0 : ι → ℝ) 1 i := by
  rw [worth]
  refine mul_pos (by simp) ?_
  have w1 : ((1 : ι → ℝ≥0) i)⁻¹ ≠ 0 := by simp
  have pos : ∀ y : ι → ℝ, 0 < 1 / 2 * gaussianPDFReal ((0 : ι → ℝ) i) ((1 : ι → ℝ≥0) i)⁻¹ (others i y) := fun y => mul_pos (by norm_num) (gaussianPDFReal_pos _ _ _ w1)
  have it : Integrable (fun y : ι → ℝ => 1 / 2 * gaussianPDFReal ((0 : ι → ℝ) i) ((1 : ι → ℝ≥0) i)⁻¹ (others i y)) (law 0 1⁻¹) := by
    refine (integrable_const (1 : ℝ)).mono' (((measurable_gaussianPDFReal _ _).comp (others_meas i)).const_mul _).aestronglyMeasurable (.of_forall fun y => ?_)
    rw [Real.norm_of_nonneg (pos y).le, gaussianPDFReal_def]; simp only [Pi.one_apply, inv_one, NNReal.coe_one, mul_one, Pi.zero_apply, sub_zero]
    have pi : (√(2 * Real.pi))⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (Real.one_le_sqrt.2 (by linarith [Real.pi_gt_three]))
    have ex : Real.exp (-others i y ^ 2 / 2) ≤ 1 := Real.exp_le_one_iff.2 (by nlinarith [sq_nonneg (others i y)])
    nlinarith [mul_le_mul pi ex (Real.exp_pos _).le zero_le_one]
  refine (integral_pos_iff_support_of_nonneg (fun y => (pos y).le) it).2 ?_
  rw [show Function.support (fun y : ι → ℝ => 1 / 2 * gaussianPDFReal ((0 : ι → ℝ) i) ((1 : ι → ℝ≥0) i)⁻¹ (others i y)) = Set.univ from Set.eq_univ_of_forall fun y => (pos y).ne', measure_univ]
  exact one_pos

/-- The two chances, with `h ^ 2 / 2` the log of the number of ways. -/
lemma chances {e h : ℝ} (e0 : 0 < e) (e1 : e ≤ 1 / 32) (hh : 100 / e ^ 3 ≤ h) :
    100 ≤ e * h ∧ e⁻¹ * Real.exp (-((e * h / 2) ^ 2 / (2 * e))) ≤ e ∧
    Real.exp (-(Real.exp (h ^ 2 / 2) * ((√(2 * Real.pi))⁻¹ * Real.exp (-((e * h / 2 / √e + 1) ^ 2 / 2)) * ((√(2 * Real.pi))⁻¹ * Real.exp (-((((1 - e) * h - e * h / 2) / √(1 - 2 * e) + 1) ^ 2 / 2)))))) ≤ e := by
  have h3 : 100 ≤ e ^ 3 * h := by rw [div_le_iff₀ (by positivity)] at hh; linarith
  have h0 : 0 < h := lt_of_lt_of_le (by positivity) hh
  have e2 : e ^ 2 ≤ 1 := by nlinarith
  have eh : 100 ≤ e * h := h3.trans (by rw [show e ^ 3 * h = e ^ 2 * (e * h) by ring]; exact mul_le_of_le_one_left (by positivity) e2)
  have h1 : 1 ≤ h := by nlinarith
  refine ⟨eh, ?_, ?_⟩
  · have x : (e * h / 2) ^ 2 / (2 * e) = e * h ^ 2 / 8 := by field_simp; ring
    rw [x, Real.exp_neg, ← mul_inv]
    rw [inv_le_comm₀ (by positivity) e0]
    have a1 := Real.add_one_le_exp (e * h ^ 2 / 8)
    have a2 : e⁻¹ ≤ e * (e * h ^ 2 / 8) := by
      rw [inv_le_iff_one_le_mul₀ e0]
      nlinarith [mul_le_mul h3 h1 zero_le_one (by positivity)]
    exact a2.trans (mul_le_mul_of_nonneg_left (by linarith) e0.le)
  · set A := e * h / 2 / √e
    set B := ((1 - e) * h - e * h / 2) / √(1 - 2 * e)
    have o0 : 0 < 1 - 2 * e := by linarith
    have hA : A ^ 2 = e * h ^ 2 / 4 := by simp only [A]; rw [div_pow, Real.sq_sqrt e0.le]; field_simp; ring
    have hB : B ^ 2 ≤ (1 - 7 / 8 * e) * h ^ 2 := by
      simp only [B]; rw [div_pow, Real.sq_sqrt o0.le, div_le_iff₀ o0]
      have : (1 - 3 / 2 * e) ^ 2 ≤ (1 - 7 / 8 * e) * (1 - 2 * e) := by nlinarith
      nlinarith [mul_le_mul_of_nonneg_right this (sq_nonneg h)]
    have A1 : A ≤ h := abs_le_of_sq_le_sq' (by rw [hA]; nlinarith [sq_nonneg h]) h0.le |>.2
    have B1 : B ≤ h := abs_le_of_sq_le_sq' (hB.trans (by nlinarith [sq_nonneg h])) h0.le |>.2
    have ex : h ≤ h ^ 2 / 2 + (-((A + 1) ^ 2 / 2) + -((B + 1) ^ 2 / 2)) := by nlinarith [mul_le_mul_of_nonneg_right eh h0.le]
    have pi : (1 : ℝ) / 7 ≤ (√(2 * Real.pi))⁻¹ * (√(2 * Real.pi))⁻¹ := by
      rw [← mul_inv, Real.mul_self_sqrt (by positivity), one_div]; exact inv_anti₀ (by positivity) (by linarith [Real.pi_lt_d2])
    have big : e⁻¹ ≤ Real.exp (h ^ 2 / 2) * ((√(2 * Real.pi))⁻¹ * Real.exp (-((A + 1) ^ 2 / 2)) * ((√(2 * Real.pi))⁻¹ * Real.exp (-((B + 1) ^ 2 / 2)))) := by
      calc e⁻¹ ≤ 1 / 7 * h := by rw [inv_le_iff_one_le_mul₀ e0]; linarith
        _ ≤ (√(2 * Real.pi))⁻¹ * (√(2 * Real.pi))⁻¹ * Real.exp (h ^ 2 / 2 + (-((A + 1) ^ 2 / 2) + -((B + 1) ^ 2 / 2))) :=
            mul_le_mul pi (by linarith [Real.add_one_le_exp h, Real.exp_le_exp.2 ex]) h0.le (by positivity)
        _ = _ := by rw [Real.exp_add, Real.exp_add]; ring
    refine (Real.exp_le_exp.2 (neg_le_neg big)).trans ?_
    rw [Real.exp_neg]; exact (inv_anti₀ (by positivity) (by linarith [Real.add_one_le_exp e⁻¹] : e⁻¹ ≤ Real.exp e⁻¹)).trans (by rw [inv_inv])

/-- The sums at the end. -/
lemma sums {e h M l q W : ℝ} {n : ℕ} (e0 : 0 < e) (e1 : e ≤ 1 / 32) (eh : 100 ≤ e * h) (hn : 2 * h + 3 ≤ n) (M0 : 0 ≤ M) (hM : M ≤ h + 1) (hq : q - 1 ≤ 2 * e) (hW : W = (n + 2) * M / 2) (hl : l = (1 - e) * h)
    (low : n * l ≤ W * (q - 1) + M + W * e + (n + 1) * (M + 1) + n * (l * e)) :
    W * (q - 1) + M + W * e + (n + 1) * (M + 1) + n * (l * e) - n * l ≤ 32 * e * ((n + 2) * M) := by
  have h0 : 0 < h := by nlinarith
  have h1 : 3200 ≤ h := by nlinarith
  have n0 : (0 : ℝ) < n := by linarith
  have W0 : 0 ≤ W := by rw [hW]; positivity
  have k1 : W * (q - 1) ≤ 2 * e * W := by nlinarith
  have k2 : n * (l * e) ≤ n * h * e := by
    have : l ≤ h := by rw [hl]; nlinarith
    calc n * (l * e) = l * (n * e) := by ring
      _ ≤ h * (n * e) := by gcongr
      _ = _ := by ring
  have m1 : (n + 2) * M ≤ (n + 2) * (h + 1) := by gcongr
  have Mlow : h / 4 ≤ M := by
    have a1 : (n : ℝ) * ((1 - 2 * e) * h) ≤ (n + 2) * ((M + 1) * (1 + 3 / 2 * e)) := by
      rw [hW] at low k1; rw [hl] at low; rw [hl] at k2; nlinarith
    have a2 : (n : ℝ) * (15 / 16 * h) ≤ (n + 2) * ((M + 1) * (17 / 16)) := by
      refine le_trans ?_ (a1.trans ?_)
      · gcongr; linarith
      · gcongr; linarith
    have a3 : (n : ℝ) + 2 ≤ 17 / 16 * n := by linarith
    have a4 : (n : ℝ) * (15 / 16 * h) ≤ n * (17 / 16 * ((M + 1) * (17 / 16))) := a2.trans (by rw [← mul_assoc (n : ℝ), mul_comm (n : ℝ)]; gcongr)
    have a5 := le_of_mul_le_mul_left a4 n0
    linarith
  have up : W * (q - 1) + M + W * e + (n + 1) * (M + 1) + n * (l * e) - n * l ≤ 8 * e * ((n + 2) * h) := by
    have b1 : 3 * e * W ≤ 3 / 2 * e * ((n + 2) * (h + 1)) := by rw [hW]; nlinarith
    have b2 : (n + 1) * (M + 1) + M ≤ (n + 1) * (h + 2) + (h + 1) := by nlinarith
    have b3 : (n : ℝ) * 1 ≤ n * (e * h) := by gcongr; linarith
    have b4 : n * l = n * h - n * h * e := by rw [hl]; ring
    have b5 : e * ((n + 2) * 1) ≤ e * ((n + 2) * h) := by gcongr; linarith
    nlinarith [mul_nonneg e0.le h0.le]
  refine up.trans ?_
  calc 8 * e * ((n + 2) * h) = 32 * e * ((n + 2) * (h / 4)) := by ring
    _ ≤ _ := by gcongr

/-- **No constant.** For every `C` there are `k + 2` ways, alike and apart, each at 0 with width 1, prices, and `N` episodes, such that every agent that asks only what is worth its price at first sight, even were it to serve all `N` episodes, asks nothing at all, and loses `C` times as much as one that asks a little of all ways and then goes on with the few that came out high. -/
theorem no_constant (C : ℝ) (hC : 0 ≤ C) : ∃ (k N : ℕ) (a : Fin (k + 2) → ℝ) (s' : Plan (Fin (k + 2)) N), 0 < N ∧ (∀ i, 0 < a i) ∧ (∀ i, N * worth 0 1 i ≤ a i) ∧
    ∀ s : Plan (Fin (k + 2)) N, Sighted a N N s 0 1 → lose a N s 0 1 = N * ENNReal.ofReal (cert (0 : Fin (k + 2) → ℝ) 1) ∧ ENNReal.ofReal C * lose a N s' 0 1 ≤ lose a N s 0 1 := by
  obtain ⟨e, e0, e1, eC⟩ : ∃ e : ℝ≥0, (0 : ℝ) < e ∧ (e : ℝ) ≤ 1 / 32 ∧ C * (32 * e) ≤ 1 := by
    refine ⟨⟨1 / (32 * (C + 1)), by positivity⟩, by change (0 : ℝ) < 1 / (32 * (C + 1)); positivity, ?_, ?_⟩
    · change 1 / (32 * (C + 1)) ≤ 1 / 32; exact one_div_le_one_div_of_le (by norm_num) (by linarith)
    · change C * (32 * (1 / (32 * (C + 1)))) ≤ 1
      rw [show C * (32 * (1 / (32 * (C + 1)))) = C / (C + 1) by field_simp, div_le_one (by linarith)]; linarith
  obtain ⟨k, hk⟩ := exists_nat_ge (Real.exp ((100 / (e : ℝ) ^ 3) ^ 2 / 2))
  have k0 : (0 : ℝ) ≤ k := Nat.cast_nonneg _
  set h := √(2 * Real.log (k + 2)) with hh
  have lg : 0 ≤ 2 * Real.log ((k : ℝ) + 2) := mul_nonneg zero_le_two (Real.log_nonneg (by linarith))
  have hs : h ^ 2 / 2 = Real.log (k + 2) := by rw [hh, Real.sq_sqrt lg]; ring
  have hc : Real.exp (h ^ 2 / 2) = Fintype.card (Fin (k + 2)) := by rw [hs, Real.exp_log (by linarith)]; simp
  have hbig : 100 / (e : ℝ) ^ 3 ≤ h := by
    refine Real.le_sqrt_of_sq_le ?_
    have := (Real.le_log_iff_exp_le (by linarith : (0 : ℝ) < k + 2)).2 (hk.trans (by linarith)); linarith
  obtain ⟨eh, c1, c2⟩ := chances e0 e1 hbig
  have h0 : 0 < h := by nlinarith
  obtain ⟨n, hn⟩ := exists_nat_ge (2 * h + 3)
  set a : Fin (k + 2) → ℝ := fun i => ((n + 2 : ℕ) : ℝ) * worth 0 1 i with ha
  have ap : ∀ i, 0 < a i := fun i => mul_pos (by positivity) (worth_pos i)
  have el : e ≤ 1 := by rw [← NNReal.coe_le_coe]; push_cast; linarith
  have ep : 0 < e := by exact_mod_cast e0
  have e2 : e ≤ 1 - e := by rw [← NNReal.coe_le_coe, NNReal.coe_sub el]; push_cast; linarith
  have q0 : (0 : ℝ≥0) < 1 - e := ep.trans_le e2
  have rq : (1 - e)⁻¹ ≤ e⁻¹ := inv_anti₀ ep e2
  have oq : 1 ≤ (1 - e)⁻¹ := (one_le_inv₀ q0).2 tsub_le_self
  have u1 : 1 - ((1 - e)⁻¹)⁻¹ = e := by rw [inv_inv, tsub_tsub_cancel_of_le el]
  have u2 : (((1 - e)⁻¹)⁻¹ - (e⁻¹)⁻¹ : ℝ≥0) = 1 - e - e := by rw [inv_inv, inv_inv]
  have u2c : ((1 - e - e : ℝ≥0) : ℝ) = 1 - 2 * e := by rw [NNReal.coe_sub e2, NNReal.coe_sub el]; push_cast; ring
  have u2n : (1 - e - e : ℝ≥0) ≠ 0 := fun hz => by rw [hz] at u2c; push_cast at u2c; linarith
  set τ := (e : ℝ) * h / 2 with hτ
  set l := (1 - (e : ℝ)) * h with hl
  have τ0 : 0 ≤ τ := by positivity
  have lτ : 0 ≤ l - τ := by rw [hl, hτ]; nlinarith
  have t1 := tail_up ep.ne' τ0
  have t2 := tail_low ep.ne' τ0
  have t3 := tail_low u2n lτ
  rw [u2c] at t3
  set P := (√(2 * Real.pi))⁻¹ * Real.exp (-((τ / √e + 1) ^ 2 / 2)) * ((√(2 * Real.pi))⁻¹ * Real.exp (-(((l - τ) / √(1 - 2 * e) + 1) ^ 2 / 2))) with hP
  have R := rival_loses (fun i => (ap i).le) oq rq τ l (P := P) (P₁ := Real.exp (-(τ ^ 2 / (2 * e)))) (Real.exp_pos _).le n (by rw [u1]; exact t1) (by
    rw [u1, u2, hP, ENNReal.ofReal_mul (by positivity)]; exact mul_le_mul' t2 t3)
  set M := cert (0 : Fin (k + 2) → ℝ) 1 with hM
  have M0 : 0 ≤ M := cert_nonneg _ _
  set W := ∑ i, a i with hW
  have We : W = (n + 2) * M / 2 := by rw [hW, ha, worth_sum]; push_cast; ring
  have W0 : 0 ≤ W := by rw [We]; positivity
  have l0 : 0 ≤ l := by linarith
  have qr : (((1 - e)⁻¹ : ℝ≥0) : ℝ) - 1 ≤ 2 * e := by
    rw [NNReal.coe_inv, NNReal.coe_sub el, sub_le_iff_le_add, inv_le_iff_one_le_mul₀ (by push_cast; linarith)]; push_cast; nlinarith
  have q1 : 0 ≤ (((1 - e)⁻¹ : ℝ≥0) : ℝ) - 1 := sub_nonneg.2 (by exact_mod_cast oq)
  set q : ℝ := (((1 - e)⁻¹ : ℝ≥0) : ℝ) with hq
  set X := W * (q - 1) + M + W * e + (n + 1) * (M + 1) + n * (l * e) with hX
  have R2 : lose a (n + 2) (rival (1 - e)⁻¹ e⁻¹ τ n) 0 1 + ENNReal.ofReal (n * l) ≤ ENNReal.ofReal X := by
    have c3 : W * ((e⁻¹ : ℝ≥0) : ℝ) * Real.exp (-(τ ^ 2 / (2 * e))) ≤ W * e := by rw [mul_assoc, NNReal.coe_inv]; exact mul_le_mul_of_nonneg_left c1 W0
    rw [← hc] at R
    rw [ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
    refine R.trans ?_
    have o1 : ((n : ℝ≥0∞) + 1) * ENNReal.ofReal (M + 1) = ENNReal.ofReal ((n + 1) * (M + 1)) := by
      rw [ENNReal.ofReal_mul (by positivity), show ((n : ℝ) + 1) = ((n + 1 : ℕ) : ℝ) by push_cast; ring, ENNReal.ofReal_natCast]; push_cast; ring
    have o2 : (n : ℝ≥0∞) * (ENNReal.ofReal l * ENNReal.ofReal (Real.exp (-(Real.exp (h ^ 2 / 2) * P)))) ≤ ENNReal.ofReal (n * (l * e)) := by
      rw [← ENNReal.ofReal_mul l0, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
      exact ENNReal.ofReal_le_ofReal (by gcongr)
    have y1 : 0 ≤ W * (q - 1) + M := add_nonneg (mul_nonneg W0 q1) M0
    have y2 : 0 ≤ W * e := mul_nonneg W0 e0.le
    have y3 : 0 ≤ ((n : ℝ) + 1) * (M + 1) := by positivity
    have y4 : 0 ≤ (n : ℝ) * (l * e) := by positivity
    rw [hX, ENNReal.ofReal_add (by positivity) y4, ENNReal.ofReal_add (by positivity) y3, ENNReal.ofReal_add y1 y2, o1]
    exact add_le_add (add_le_add (add_le_add le_rfl (ENNReal.ofReal_le_ofReal c3)) le_rfl) o2
  have X0 : 0 ≤ X := by
    have : 0 ≤ W * (q - 1) := mul_nonneg W0 q1
    rw [hX]; positivity
  have low : n * l ≤ X := (ENNReal.ofReal_le_ofReal_iff X0).1 ((le_add_of_nonneg_left zero_le).trans R2)
  have fin := sums e0 e1 eh hn M0 (best_high h0.le hc) qr We rfl low
  have R3 : lose a (n + 2) (rival (1 - e)⁻¹ e⁻¹ τ n) 0 1 ≤ ENNReal.ofReal (32 * e * ((n + 2) * M)) := by
    refine (ENNReal.le_sub_of_add_le_right ENNReal.ofReal_ne_top R2).trans ?_
    rw [← ENNReal.ofReal_sub _ (by positivity)]; exact ENNReal.ofReal_le_ofReal fin
  refine ⟨k, n + 2, a, rival (1 - e)⁻¹ e⁻¹ τ n, by omega, ap, fun i => le_rfl, fun s hs => ?_⟩
  have st := stays (fun i => le_rfl) (n + 2) s hs
  rw [inv_one] at st
  refine ⟨st, ?_⟩
  rw [st]
  refine (mul_le_mul' le_rfl R3).trans ?_
  rw [← ENNReal.ofReal_mul hC, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
  refine ENNReal.ofReal_le_ofReal ?_
  have nm : 0 ≤ ((n : ℝ) + 2) * M := by positivity
  push_cast
  calc C * (32 * e * ((n + 2) * M)) = C * (32 * e) * ((n + 2) * M) := by ring
    _ ≤ 1 * ((n + 2) * M) := by gcongr
    _ = _ := one_mul _

end Ways
end BentBelief
end Bamdp

#print axioms Bamdp.BentBelief.loss_slope
#print axioms Bamdp.BentBelief.rest
#print axioms Bamdp.BentBelief.loss_bend
#print axioms Bamdp.BentBelief.ways_loss
#print axioms Bamdp.BentBelief.ways_same
#print axioms Bamdp.BentBelief.held
#print axioms Bamdp.BentBelief.lost_later
#print axioms Bamdp.BentBelief.stays
#print axioms Bamdp.BentBelief.ways_rest
#print axioms Bamdp.BentBelief.rival_loses
#print axioms Bamdp.BentBelief.no_constant
