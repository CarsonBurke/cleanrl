import BamdpBentBelief
import Mathlib.Analysis.Convex.Continuous
import Mathlib.Analysis.LocallyConvex.Separation
import Mathlib.Analysis.Calculus.ParametricIntegral

/-!
# Corners in any body: within a factor of the directions only

An agent lives `N` episodes with moves known. The best pay `f` is any convex number of `d` hidden numbers: corners, finitely many ways, bounded acts and smooth bends are all allowed. The price at first sight of a direction is what one more telling takes off an episode's certainty loss with the mean held still. `no_constant` in `BamdpBentBelief` showed that an agent that goes by it is within no factor good for every number of directions. Asked: is there one for each `d`?

**In short.** Yes. Where nothing is worth its price at first sight, that agent loses at most `24 d (d + 1) ^ 2` times what any other loses (`sighted_within`), at every mean, width, price and number of episodes. The bend `D` and the `κ` of `near_bayes` and `by_done` aren't needed. For the whole life there is a bound with the number of asks in it (`sized_within`).

**1. What any agent loses.**
* `any_agent`: take a telling `t` in all directions whose worth at first sight, `∑ t p / (p + t) · worth`, is at most `1 / (4 (d + 1))` of an episode's certainty loss. Any agent loses one part in `6 (d + 1)` of the less of two at least: `N` certainty losses, and the price of `t` in the direction where it is cheapest. This holds at any belief, at rest or not.
* That gives the right size of an ask in any body. For one corner in one number it is about `1 / (m² + 1 / p)`, as the older rule had it (by hand).
* `rest_within`: at rest, `t` is chosen to cost the same in every direction. If tellings are worth up to `R` times their price, the factor is `R` times as great.
* `ways_within`: the same for finitely many ways of any keys, with nothing left to assume. `finite_hope`: bounded keys are enough in general.

**2. Why.**
* `by_slopes`, `held_total`: a telling moves the hope, the mean held, by no more than its size by the prices of today, each direction for itself. By convexity alone.
* `left_over`: so after a small one the hope at the held mean is nearly the whole. To lose nothing the agent would have to get all of it from where its mean moved to. But nearer the mean by one part in `d + 1` the best pay is lower by that part, and answers that near are at least a third as likely (`narrow`). So something is left, and it is spread: no answer has more of it than the whole certainty loss.
* `walk`: therefore it doesn't help to go by the answers and ask on in a few worlds only.
* `worth_is`: the price at first sight exists for every such `f`, also at corners.

**3. In one number many corners cost no log.** `d = 1` gives 96 for any convex best pay. By hand there is a shorter way: certainty loss and price are both sums over the corners, so each corner may be given its share of the price, and one corner's bound (`rest_within` in `review/untilwrong/UntilWrongBend`, 134) adds up.

**4. The step by giving away all other directions fails.** `f = (x + y - c)⁺`, `x` and `y` apart, price just at rest. If `y` is told for nothing, `x` need be asked only where `y` came out at about `.3 c` to `.6 c` or more, which is rare. Computed, the loss then over that of living by the mean (one ask, its best size for each `y`):

    c       1    2    3    4    6    8    10   12
    ratio   .49  .66  .73  .73  .57  .32  .13  .03

It goes to 0 (by hand, about as `exp (- .043 c²)` up to powers of `c`), so what a rival with `y` given loses says nothing here. The bound holds all the same, since coming to know `y` has a price too. That is why the proof takes all directions at once.

**5. The whole life.**
* `told_free`: to be told something for nothing is no loss to the best agent, in the mean.
* `sized_within`: an agent that asks at most `k` times on any record, each time a telling of the size in 1 that costs the same in every direction, and then rests, loses at most `24 R d (d + 1) ^ 2 + k (6 d (d + 1) + 1)` times what the best agent loses. That a schedule of such asks with a `k` good for every record exists isn't shown.
* The `k` is likely not the truth. It comes from setting each ask against the whole of what the best agent still loses. Computed, one corner, `a = N = 1`, mean 0: 7, 27 and 79 asks in the mean at widths 3, 10 and 100, so `k` goes about as the log of the width.

What it does not say.
* The factor is from above. From below there is only `no_constant`, and its table looks like `log d`. From above `39200 d ^ 2` also holds (`rest_square`, `sighted_square` in `review/untilwrong/UntilWrongCornersByDirection.lean`). Between `log d` and `d ^ 2` nothing is known.
* Hidden numbers are apart under the belief, and a telling is of one of them. By hand for any normal belief and any asks, each not worth its price: a bound of the same order (`told_below` there; whiten, turn till the bend is diagonal; what is told is below `d` times its diagonal).
* A telling is bought beside the life at a price in proportion to it, and living tells nothing. It isn't a `Body` of `PricedEpisodes`.
* In 5 the best agent's asks are out of a countable list, any one likes (whole tries, say). `k` is over every record, not in the mean.
* The moves are known. Nothing on how the price is computed.

Not new in kind: convexity, and a rival that can't tell worlds apart before it has paid. From memory, the second is the usual way to lower bounds for bandits. No claim that any step is new.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal NNReal
namespace Bamdp
namespace ByDirection
open BentBelief (law Plan mv)

universe u
variable {ι : Type u} [Fintype ι] [DecidableEq ι]

/-! ### The law: shifted, told twice, scaled -/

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

lemma flow {f : (ι → ℝ) → ℝ≥0∞} (hf : Measurable f) (m : ι → ℝ) (w v : ι → ℝ≥0) : ∫⁻ x, ∫⁻ y, f y ∂law x v ∂law m w = ∫⁻ y, f y ∂law m (w + v) := by
  rw [← law_twice, lintegral_map hf add_meas, lintegral_prod (fun q : (ι → ℝ) × (ι → ℝ) => f (q.1 + q.2)) (hf.comp add_meas).aemeasurable]
  exact lintegral_congr fun x => by rw [law_shift, lintegral_map hf (by fun_prop)]

/-- A width's share, squared. -/
noncomputable def sq (r : ℝ) : ℝ≥0 := ⟨r ^ 2, sq_nonneg _⟩
@[simp] lemma sq_coe (r : ℝ) : (sq r : ℝ) = r ^ 2 := rfl

lemma law_scale (m r : ι → ℝ) (w : ι → ℝ≥0) : (law m w).map (fun v => m + r * (v - m)) = law m (fun i => sq (r i) * w i) := by
  have h := Measure.pi_map_pi (μ := fun i => gaussianReal (m i) (w i)) (f := fun i y => m i + r i * (y - m i)) (fun i => by fun_prop)
  have e : ∀ i, (gaussianReal (m i) (w i)).map (fun y => m i + r i * (y - m i)) = gaussianReal (m i) (sq (r i) * w i) := fun i => by
    have : (fun y => m i + r i * (y - m i)) = (fun y => (m i - r i * m i) + y) ∘ (fun y => r i * y) := by funext y; simp only [Function.comp]; ring
    rw [this, ← Measure.map_map (by fun_prop) (by fun_prop), gaussianReal_map_const_mul, gaussianReal_map_const_add]
    congr 1; ring
  simp only [e] at h; exact h

/-! ### A narrower belief lies under a wider one -/

lemma narrow_one (m : ℝ) {w : ℝ≥0} (hw : w ≠ 0) {r : ℝ} (r0 : 0 < r) (r1 : r ≤ 1) :
    gaussianReal m (sq r * w) ≤ ENNReal.ofReal r⁻¹ • gaussianReal m w := by
  have w0 : (0 : ℝ) < w := by exact_mod_cast pos_iff_ne_zero.2 hw
  have hr : sq r * w ≠ 0 := mul_ne_zero (fun h => by have := congrArg NNReal.toReal h; rw [sq_coe] at this; exact r0.ne' (by simpa using this)) hw
  rw [gaussianReal_of_var_ne_zero _ hr, gaussianReal_of_var_ne_zero _ hw, ← withDensity_smul _ (measurable_gaussianPDF _ _)]
  refine withDensity_mono (.of_forall fun x => ?_)
  simp only [Pi.smul_apply, smul_eq_mul, gaussianPDF]
  rw [← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [gaussianPDFReal, gaussianPDFReal, NNReal.coe_mul, sq_coe]
  have e : √(2 * Real.pi * (r ^ 2 * w)) = r * √(2 * Real.pi * w) := by
    rw [show 2 * Real.pi * (r ^ 2 * w) = r ^ 2 * (2 * Real.pi * w) by ring, Real.sqrt_mul (sq_nonneg r), Real.sqrt_sq r0.le]
  rw [e, mul_inv, mul_assoc]
  refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (by positivity)) (by positivity)
  rw [neg_div, neg_div, neg_le_neg_iff]
  refine div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) ?_
  have : r ^ 2 ≤ 1 := pow_le_one₀ r0.le r1
  nlinarith

lemma narrow (m : ι → ℝ) {w : ι → ℝ≥0} (hw : ∀ i, w i ≠ 0) {r : ℝ} (r0 : 0 < r) (r1 : r ≤ 1) :
    law m (fun i => sq r * w i) ≤ ENNReal.ofReal r⁻¹ ^ Fintype.card ι • law m w := by
  set c := ENNReal.ofReal r⁻¹ with hc
  have c0 : c ≠ 0 := by rw [hc]; simp [r0]
  have ct : c ≠ ⊤ := ENNReal.ofReal_ne_top
  have key : (c ^ Fintype.card ι)⁻¹ • (law m (fun i => sq r * w i)).toOuterMeasure ≤ OuterMeasure.pi fun i => (gaussianReal (m i) (w i)).toOuterMeasure := by
    refine OuterMeasure.le_pi.2 fun s _ => ?_
    simp only [_root_.smul_apply, smul_eq_mul, Measure.coe_toOuterMeasure]
    rw [law, Measure.pi_pi]
    calc _ ≤ (c ^ Fintype.card ι)⁻¹ * ∏ i, (c * gaussianReal (m i) (w i) (s i)) := by
          gcongr with i; exact narrow_one (m i) (hw i) r0 r1 (s i)
      _ = _ := by rw [prod_mul_distrib, prod_const, card_univ, ← mul_assoc, ENNReal.inv_mul_cancel (pow_ne_zero _ c0) (ENNReal.pow_ne_top ct), one_mul]
  refine Measure.le_iff.2 fun s hs => ?_
  have h := key s
  simp only [_root_.smul_apply, smul_eq_mul, Measure.coe_toOuterMeasure] at h
  have h2 : (OuterMeasure.pi fun i => (gaussianReal (m i) (w i)).toOuterMeasure) s = law m w s := by
    rw [law, Measure.pi, toMeasure_apply _ _ hs]
  rw [h2] at h
  rw [_root_.smul_apply, smul_eq_mul]
  calc _ = c ^ Fintype.card ι * ((c ^ Fintype.card ι)⁻¹ * law m (fun i => sq r * w i) s) := by
        rw [← mul_assoc, ENNReal.mul_inv_cancel (pow_ne_zero _ c0) (ENNReal.pow_ne_top ct), one_mul]
    _ ≤ _ := by gcongr

/-! ### Any convex best pay -/

variable {f : (ι → ℝ) → ℝ}

/-- What is hoped of the best pay under the belief of mean `m` and squared widths `w`. -/
noncomputable def hope (f : (ι → ℝ) → ℝ) (m : ι → ℝ) (w : ι → ℝ≥0) : ℝ := ∫ y, f y ∂law m w
/-- What an episode loses, lived by the mean. -/
noncomputable def cert (f : (ι → ℝ) → ℝ) (m : ι → ℝ) (w : ι → ℝ≥0) : ℝ := hope f m w - f m

lemma cont (hc : ConvexOn ℝ Set.univ f) : Continuous f := continuousOn_univ.1 (hc.continuousOn isOpen_univ)

lemma hope_shift (hc : ConvexOn ℝ Set.univ f) (m : ι → ℝ) (w) : hope f m w = ∫ y, f (m + y) ∂law 0 w := by
  rw [hope, law_shift, integral_map (by fun_prop) (cont hc).aestronglyMeasurable]

lemma int_shift (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) (w) : Integrable (fun y => f (m + y)) (law 0 w) := by
  have := hi m w
  rw [law_shift, integrable_map_measure (cont hc).aestronglyMeasurable (by fun_prop)] at this; exact this

lemma hope_convex (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (w : ι → ℝ≥0) : ConvexOn ℝ Set.univ fun x => hope f x w := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  simp only [hope_shift hc, smul_eq_mul]
  rw [← integral_const_mul, ← integral_const_mul, ← integral_add ((int_shift hc hi x w).const_mul a) ((int_shift hc hi y w).const_mul b)]
  refine integral_mono (int_shift hc hi _ w) (((int_shift hc hi x w).const_mul a).add ((int_shift hc hi y w).const_mul b)) fun z => ?_
  have := hc.2 (Set.mem_univ (x + z)) (Set.mem_univ (y + z)) ha hb hab
  have e : a • x + b • y + z = a • (x + z) + b • (y + z) := by rw [smul_add, smul_add, add_add_add_comm, ← add_smul, hab, one_smul]
  simp only [e]; exact this

lemma hope_twice (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) (w v : ι → ℝ≥0) :
    Integrable (fun x => hope f x v) (law m w) ∧ ∫ x, hope f x v ∂law m w = hope f m (w + v) := by
  have i := hi m (w + v)
  have fm := (cont hc).aestronglyMeasurable (μ := ((law m w).prod (law 0 v)).map (fun q => q.1 + q.2))
  rw [← law_twice, integrable_map_measure fm add_meas.aemeasurable] at i
  simp_rw [hope_shift hc _ v]
  refine ⟨i.integral_prod_left, ?_⟩
  rw [hope, ← law_twice, integral_map add_meas.aemeasurable fm]
  exact (integral_prod _ i).symm

/-- A convex number that is finite everywhere has a line under it that meets it at `m`. -/
lemma line_under {H : (ι → ℝ) → ℝ} (hc : ConvexOn ℝ Set.univ H) (m : ι → ℝ) : ∃ g : (ι → ℝ) →L[ℝ] ℝ, ∀ y, H m + g (y - m) ≤ H y := by
  have hH := cont hc
  have o : IsOpen {q : (ι → ℝ) × ℝ | H q.1 < q.2} := isOpen_lt (hH.comp continuous_fst) continuous_snd
  have cv : Convex ℝ {q : (ι → ℝ) × ℝ | H q.1 < q.2} := by
    have := hc.convex_strict_epigraph; simpa using this
  obtain ⟨l, hl⟩ := geometric_hahn_banach_open_point cv o (x := (m, H m)) (by simp)
  have sp : ∀ (y : ι → ℝ) (t : ℝ), l (y, t) = l (y, 0) + t * l (0, 1) := fun y t => by
    rw [show (y, t) = (y, (0 : ℝ)) + t • ((0 : ι → ℝ), (1 : ℝ)) by simp, map_add, map_smul, smul_eq_mul]
  have neg : l (0, 1) < 0 := by
    have := hl (m, H m + 1) (by simp); rw [sp, sp m (H m)] at this; linarith
  refine ⟨-(l (0, 1))⁻¹ • l.comp (ContinuousLinearMap.inl ℝ (ι → ℝ) ℝ), fun y => ?_⟩
  have h : l (y, 0) + H y * l (0, 1) ≤ l (m, 0) + H m * l (0, 1) := by
    refine le_of_forall_pos_lt_add fun e he => ?_
    have := hl (y, H y + e / (-l (0, 1))) (lt_add_of_pos_right _ (div_pos he (neg_pos.2 neg)))
    rw [sp, sp m (H m), add_mul, div_mul_eq_mul_div, div_neg, mul_div_assoc, div_self neg.ne] at this; linarith
  change H m + -(l (0, 1))⁻¹ * l (y - m, 0) ≤ H y
  have e : l (y - m, 0) = l (y, 0) - l (m, 0) := by rw [← map_sub]; simp
  rw [e]
  have : (l (y, 0) - l (m, 0)) ≤ (H m - H y) * l (0, 1) := by linarith
  have k : 0 < -(l (0, 1))⁻¹ := by rw [neg_pos]; exact inv_lt_zero.2 neg
  have := mul_le_mul_of_nonneg_left this k.le
  rw [show -(l (0, 1))⁻¹ * ((H m - H y) * l (0, 1)) = H y - H m by field_simp [neg.ne]; ring] at this
  linarith

lemma int_line (g : (ι → ℝ) →L[ℝ] ℝ) (m : ι → ℝ) (w) : Integrable (fun y => g (y - m)) (law m w) ∧ ∫ y, g (y - m) ∂law m w = 0 := by
  have e : ∀ y, g (y - m) = ∑ i, (y i - m i) * g (Pi.single i 1) := fun y => by
    have : y - m = ∑ i, (y i - m i) • (Pi.single i (1 : ℝ) : ι → ℝ) := by
      funext j; simp [Finset.sum_apply, Pi.single_apply]
    rw [this, map_sum]; simp
  have ii : ∀ i, Integrable (fun y : ι → ℝ => y i - m i) (law m w) := fun i =>
    integrable_comp_eval (μ := fun i => gaussianReal (m i) (w i)) (f := fun x => x - m i) ((Adapting.int_id (m i) (w i)).sub (integrable_const _))
  have zi : ∀ i, ∫ y, (y i - m i) ∂law m w = 0 := fun i => by
    have := integral_comp_eval (μ := fun i => gaussianReal (m i) (w i)) (i := i) (f := fun x : ℝ => x - m i) (by fun_prop)
    refine this.trans ?_
    rw [integral_sub (Adapting.int_id _ _) (integrable_const _), integral_id_gaussianReal]; simp
  simp only [e]
  refine ⟨integrable_finsetSum _ fun i _ => (ii i).mul_const _, ?_⟩
  rw [integral_finsetSum _ fun i _ => (ii i).mul_const _]
  exact sum_eq_zero fun i _ => by rw [integral_mul_const, zi, zero_mul]

lemma cert_nonneg (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) (w) : 0 ≤ cert f m w := by
  obtain ⟨g, hg⟩ := line_under hc m
  have h := integral_mono ((integrable_const (f m)).add (int_line g m w).1) (hi m w) hg
  have e : ∫ y, (f m + g (y - m)) ∂law m w = f m := by
    rw [integral_add (integrable_const _) (int_line g m w).1, (int_line g m w).2]; simp
  simp only [Pi.add_apply] at h; rw [e] at h; rw [cert, hope]; linarith

/-! ### What is told of each direction apart, against what is told of all -/

lemma hope_shrunk (hc : ConvexOn ℝ Set.univ f) (m r : ι → ℝ) (w : ι → ℝ≥0) : hope f m (fun i => sq (r i) * w i) = ∫ v, f (m + r * (v - m)) ∂law m w := by
  rw [hope, ← law_scale, integral_map (by fun_prop) (cont hc).aestronglyMeasurable]

lemma shrunk_convex (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) (w : ι → ℝ≥0) : ConvexOn ℝ Set.univ fun r : ι → ℝ => hope f m (fun i => sq (r i) * w i) := by
  have ir : ∀ r : ι → ℝ, Integrable (fun v => f (m + r * (v - m))) (law m w) := fun r => by
    have := hi m (fun i => sq (r i) * w i)
    rw [← law_scale, integrable_map_measure (cont hc).aestronglyMeasurable (by fun_prop)] at this; exact this
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  simp only [hope_shrunk hc, smul_eq_mul]
  rw [← integral_const_mul, ← integral_const_mul, ← integral_add ((ir x).const_mul a) ((ir y).const_mul b)]
  refine integral_mono (ir _) (((ir x).const_mul a).add ((ir y).const_mul b)) fun v => ?_
  have := hc.2 (Set.mem_univ (m + x * (v - m))) (Set.mem_univ (m + y * (v - m))) ha hb hab
  have e : m + (a • x + b • y) * (v - m) = a • (m + x * (v - m)) + b • (m + y * (v - m)) := by
    funext i; simp only [Pi.add_apply, Pi.mul_apply, Pi.smul_apply, smul_eq_mul, Pi.sub_apply]; linear_combination (-(m i)) * hab
  simp only [e]; exact this

/-- A convex number falls from `1` to `r` by no more than its slopes in each direction apart say. No smoothness is asked beyond those slopes. -/
lemma by_slopes [Nonempty ι] {F : (ι → ℝ) → ℝ} (hF : ConvexOn ℝ Set.univ F) {D : ι → ℝ} (hD : ∀ i, HasDerivAt (fun s => F (Function.update 1 i s)) (D i) 1) (r : ι → ℝ) :
    F 1 - F r ≤ ∑ i, (1 - r i) * D i := by
  set d : ℝ := (Fintype.card ι : ℝ) with hd
  have d0 : 0 < d := by rw [hd]; exact_mod_cast Fintype.card_pos
  set G : ℝ → ℝ := fun x => x * F r + d⁻¹ * ∑ i, F (Function.update 1 i (1 + x * (d * (1 - r i)))) - (1 + x) * F 1 with hG
  have G0 : G 0 = 0 := by
    simp only [hG, zero_mul, zero_add, add_zero, one_mul]
    rw [sum_congr rfl fun i _ => by rw [show (1 : ℝ) = (1 : ι → ℝ) i from rfl, Function.update_eq_self], sum_const, card_univ, nsmul_eq_mul, ← hd, ← mul_assoc, inv_mul_cancel₀ d0.ne', one_mul, sub_self]
  have pos : ∀ x, 0 < x → 0 ≤ G x := fun x hx => by
    have x1 : 0 < 1 + x := by linarith
    have sumc : ∑ _i : ι, ((1 + x)⁻¹ * d⁻¹) = (1 + x)⁻¹ := by rw [sum_const, card_univ, nsmul_eq_mul, ← hd]; field_simp
    have J1 := hF.map_sum_le (t := univ) (w := fun _ : ι => d⁻¹) (p := fun i => Function.update (1 : ι → ℝ) i (1 + x * (d * (1 - r i)))) (fun _ _ => by positivity)
      (by rw [sum_const, card_univ, nsmul_eq_mul, ← hd, mul_inv_cancel₀ d0.ne']) (fun _ _ => Set.mem_univ _)
    have e1 : ∑ i, d⁻¹ • Function.update (1 : ι → ℝ) i (1 + x * (d * (1 - r i))) = 1 + x • (1 - r) := by
      funext j
      have : ∀ i, (d⁻¹ • Function.update (1 : ι → ℝ) i (1 + x * (d * (1 - r i)))) j = d⁻¹ + if j = i then x * (1 - r j) else 0 := fun i => by
        rw [Pi.smul_apply, smul_eq_mul, Function.update_apply]
        split_ifs with h
        · subst h; field_simp
        · simp
      rw [Finset.sum_apply, sum_congr rfl fun i _ => this i, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, ← hd, mul_inv_cancel₀ d0.ne']
      simp
    rw [e1] at J1
    have J2 := hF.2 (Set.mem_univ r) (Set.mem_univ (1 + x • (1 - r))) (show (0 : ℝ) ≤ x / (1 + x) by positivity) (show (0 : ℝ) ≤ (1 + x)⁻¹ by positivity) (by field_simp; ring)
    have e2 : (x / (1 + x)) • r + (1 + x)⁻¹ • (1 + x • (1 - r)) = 1 := by
      funext j; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Pi.sub_apply, Pi.one_apply]; field_simp; ring
    rw [e2] at J2
    simp only [smul_eq_mul] at J1 J2
    rw [← mul_sum] at J1
    have J3 := mul_le_mul_of_nonneg_left (J2.trans (add_le_add_right (mul_le_mul_of_nonneg_left J1 (by positivity)) _)) x1.le
    have : (1 + x) * (x / (1 + x) * F r + (1 + x)⁻¹ * (d⁻¹ * ∑ i, F (Function.update 1 i (1 + x * (d * (1 - r i)))))) = x * F r + d⁻¹ * ∑ i, F (Function.update 1 i (1 + x * (d * (1 - r i)))) := by field_simp
    rw [this] at J3; simp only [hG]; linarith
  have dG : HasDerivAt G (F r + ∑ i, (1 - r i) * D i - F 1) 0 := by
    have h1 : ∀ i, HasDerivAt (fun x : ℝ => F (Function.update 1 i (1 + x * (d * (1 - r i))))) (D i * (d * (1 - r i))) 0 := fun i => by
      have inner : HasDerivAt (fun x : ℝ => 1 + x * (d * (1 - r i))) (d * (1 - r i)) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (d * (1 - r i))).const_add 1
      have o : HasDerivAt (fun s => F (Function.update 1 i s)) (D i) (1 + 0 * (d * (1 - r i))) := by simpa using hD i
      exact o.comp (0 : ℝ) inner
    have h2 := ((((hasDerivAt_id (0 : ℝ)).mul_const (F r)).add ((HasDerivAt.fun_sum (u := univ) fun i _ => h1 i).const_mul d⁻¹)).sub (((hasDerivAt_id (0 : ℝ)).const_add 1).mul_const (F 1)))
    refine h2.congr_deriv ?_
    rw [one_mul, one_mul, mul_sum]; congr 2
    exact sum_congr rfl fun i _ => by field_simp
  have := dG.hasDerivWithinAt (s := Set.Ioi 0)
  rw [hasDerivWithinAt_iff_tendsto_slope' (by simp)] at this
  have := ge_of_tendsto this (eventually_mem_nhdsWithin.mono fun x hx => by
    rw [slope_def_field, G0, sub_zero, sub_zero]; exact div_nonneg (pos x hx) (le_of_lt hx))
  linarith

/-! ### What is left of the certainty loss after a telling of the right size -/

/-- **After a telling that moves the hope little, something is left, and it isn't left to a few answers only.** Let the mean move by `U`, and `V` be what isn't known then. If the hope at `V` is less than that at `U + V` by a small share only, there is a number `Y` of the answers with `0 ≤ Y`, below the certainty loss left and never above the whole of it before, whose mean is one part in `6 (d + 1)` of it at least. -/
lemma left_over [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) {U V : ι → ℝ≥0} (hU : ∀ i, U i ≠ 0)
    (small : hope f m (U + V) - hope f m V ≤ cert f m (U + V) / (2 * (Fintype.card ι + 1))) :
    ∃ Y : (ι → ℝ) → ℝ, Measurable Y ∧ (∀ y, 0 ≤ Y y ∧ Y y ≤ cert f y V ∧ Y y ≤ cert f m (U + V)) ∧
      cert f m (U + V) / (6 * (Fintype.card ι + 1)) ≤ ∫ y, Y y ∂law m U := by
  set d : ℝ := (Fintype.card ι : ℝ) with hd
  have d0 : 0 < d := by rw [hd]; exact_mod_cast Fintype.card_pos
  set γ := cert f m (U + V) with hγ
  set h := cert f m V with hh
  have h0 : 0 ≤ h := cert_nonneg hc hi m V
  obtain ⟨g, hg⟩ := line_under (hope_convex hc hi V) m
  -- the best pay, less that line: above the mean's own pay
  set φ : (ι → ℝ) → ℝ := fun y => max (f y - f m - g (y - m)) 0 with hφ
  have fc := cont hc
  have φm : Continuous φ := by rw [hφ]; exact ((fc.sub continuous_const).sub (g.continuous.comp (continuous_id.sub continuous_const))).max continuous_const
  set Y : (ι → ℝ) → ℝ := fun y => max (h - φ y) 0 with hY
  have Ym : Continuous Y := (continuous_const.sub φm).max continuous_const
  have φ0 : ∀ y, 0 ≤ φ y := fun y => le_max_right _ _
  have Y0 : ∀ y, 0 ≤ Y y := fun y => le_max_right _ _
  have Yh : ∀ y, Y y ≤ h := fun y => max_le (by linarith [φ0 y]) h0
  have move : ∫ y, (hope f y V - hope f m V - g (y - m)) ∂law m U = γ - h ∧ Integrable (fun y => hope f y V - hope f m V - g (y - m)) (law m U) := by
    obtain ⟨i1, e1⟩ := hope_twice hc hi m U V
    obtain ⟨i2, e2⟩ := int_line g m U
    refine ⟨?_, (i1.sub (integrable_const _)).sub i2⟩
    rw [integral_sub (f := fun y => hope f y V - hope f m V) (g := fun y => g (y - m)) (i1.sub (integrable_const _)) i2, integral_sub i1 (integrable_const _), e1, e2]
    simp only [integral_const, probReal_univ, one_smul]; rw [hγ, hh, cert, cert]; ring
  have hle : h ≤ γ := by
    have := integral_nonneg (μ := law m U) (f := fun y => hope f y V - hope f m V - g (y - m)) fun y => by have := hg y; simp only [Pi.zero_apply]; linarith
    rw [move.1] at this; linarith
  have φle : ∀ y, φ y ≤ hope f y V - hope f m V - g (y - m) + h := fun y => by
    have a := cert_nonneg hc hi y V; have b := hg y
    rw [cert] at a
    refine max_le ?_ (by linarith)
    rw [hh, cert]; linarith
  have iφ : Integrable φ (law m U) := (move.2.add (integrable_const h)).mono' φm.aestronglyMeasurable (.of_forall fun y => by
    rw [Real.norm_eq_abs, abs_of_nonneg (φ0 y)]; exact φle y)
  have φγ : ∫ y, φ y ∂law m U ≤ γ := by
    refine (integral_mono iφ (move.2.add (integrable_const h)) φle).trans (le_of_eq ?_)
    have : ∫ y, (hope f y V - hope f m V - g (y - m) + h) ∂law m U = γ := by
      rw [integral_add move.2 (integrable_const _), move.1]; simp
    exact this
  -- nearer the mean by one part in `d + 1`
  set r : ℝ := d / (d + 1) with hr
  have r0 : 0 < r := by positivity
  have r1 : r ≤ 1 := by rw [hr, div_le_one (by positivity)]; linarith
  have φr : ∀ y, φ (m + (fun _ => r) * (y - m)) ≤ r * φ y := fun y => by
    have c := hc.2 (Set.mem_univ y) (Set.mem_univ m) r0.le (show (0 : ℝ) ≤ 1 - r by linarith) (by ring)
    have e : m + (fun _ => r) * (y - m) = r • y + (1 - r) • m := by funext i; simp only [Pi.add_apply, Pi.mul_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
    have e2 : m + (fun _ => r) * (y - m) - m = r • (y - m) := by rw [add_sub_cancel_left]; rfl
    simp only [hφ]
    refine max_le ?_ (mul_nonneg r0.le (le_max_right _ _))
    rw [e2, map_smul, smul_eq_mul, e]
    simp only [smul_eq_mul] at c
    refine le_trans ?_ (mul_le_mul_of_nonneg_left (le_max_left _ _) r0.le)
    nlinarith
  have near : h - r * γ ≤ ∫ y, Y y ∂law m (fun i => sq r * U i) := by
    rw [← law_scale m (fun _ => r) U, integral_map (by fun_prop) Ym.aestronglyMeasurable]
    have iY : Integrable (fun y => Y (m + (fun _ => r) * (y - m))) (law m U) := (integrable_const h).mono' (Ym.comp (by fun_prop)).aestronglyMeasurable (.of_forall fun y => by
      rw [Real.norm_eq_abs, abs_of_nonneg (Y0 _)]; exact Yh _)
    calc h - r * γ ≤ h - r * ∫ y, φ y ∂law m U := by gcongr
      _ = ∫ y, (h - r * φ y) ∂law m U := by rw [integral_sub (integrable_const _) (iφ.const_mul r), integral_const_mul]; simp
      _ ≤ _ := integral_mono ((integrable_const _).sub (iφ.const_mul r)) iY fun y => le_trans (by have := φr y; linarith) (le_max_left _ _)
  have three : r⁻¹ ^ Fintype.card ι ≤ 3 := by
    have e : r⁻¹ = d⁻¹ + 1 := by rw [hr]; field_simp; ring
    calc r⁻¹ ^ Fintype.card ι ≤ (Real.exp d⁻¹) ^ Fintype.card ι := by rw [e]; gcongr; exact Real.add_one_le_exp _
      _ = Real.exp 1 := by rw [← Real.exp_natCast_mul, ← hd, mul_inv_cancel₀ d0.ne']
      _ ≤ 3 := by have := Real.exp_bound' (x := 1) (by norm_num) (by norm_num) (n := 5) (by norm_num); norm_num [Finset.sum_range_succ, Nat.factorial] at this; linarith
  have iY : Integrable Y (law m U) := (integrable_const h).mono' Ym.aestronglyMeasurable (.of_forall fun y => by rw [Real.norm_eq_abs, abs_of_nonneg (Y0 _)]; exact Yh _)
  have far : ∫ y, Y y ∂law m (fun i => sq r * U i) ≤ 3 * ∫ y, Y y ∂law m U := by
    have nt : ENNReal.ofReal r⁻¹ ^ Fintype.card ι ≠ ⊤ := ENNReal.pow_ne_top ENNReal.ofReal_ne_top
    refine (integral_mono_measure (narrow m hU r0 r1) (.of_forall Y0) (iY.smul_measure nt)).trans ?_
    rw [integral_smul_measure, smul_eq_mul, ENNReal.toReal_pow, ENNReal.toReal_ofReal (by positivity)]
    exact mul_le_mul_of_nonneg_right three (integral_nonneg Y0)
  refine ⟨Y, Ym.measurable, fun y => ⟨Y0 y, max_le ?_ (cert_nonneg hc hi y V), (Yh y).trans hle⟩, ?_⟩
  · have b := hg y
    have := le_max_left (f y - f m - g (y - m)) 0
    simp only [hφ]; rw [hh, cert, cert]; linarith
  · have k : γ - h ≤ γ / (2 * (d + 1)) := by
      have : γ - h = hope f m (U + V) - hope f m V := by rw [hγ, hh, cert, cert]; ring
      rw [this]; exact small
    have e : γ / (2 * (d + 1)) = γ - r * γ - γ / (2 * (d + 1)) := by rw [hr]; field_simp; ring
    have e2 : γ / (6 * (d + 1)) = 1 / 3 * (γ / (2 * (d + 1))) := by field_simp; ring
    rw [e2]; linarith

/-! ### Any agent -/

/-- What it loses in the mean over the belief: `a i` for a telling of one of the direction `i`, and each episode the certainty loss of its morning. -/
noncomputable def lose (f : (ι → ℝ) → ℝ) (a : ι → ℝ) : ∀ n, Plan ι n → (ι → ℝ) → (ι → ℝ≥0) → ℝ≥0∞
  | 0, _, _, _ => 0
  | n + 1, s, m, p => ENNReal.ofReal (∑ i, a i * s.1 i + cert f m p⁻¹) + ∫⁻ y, lose f a n (s.2 y) y (p + s.1) ∂law m (mv p s.1)

lemma cert_told (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) (u v) : ∫⁻ y, ENNReal.ofReal (cert f y v) ∂law m u ≤ ENNReal.ofReal (cert f m (u + v)) := by
  obtain ⟨i, e⟩ := hope_twice hc hi m u v
  rw [← ofReal_integral_eq_lintegral_ofReal (f := fun y => cert f y v) (i.sub (hi m u)) (.of_forall fun y => cert_nonneg hc hi y v)]
  refine ENNReal.ofReal_le_ofReal ?_
  have : ∫ y, cert f y v ∂law m u = hope f m (u + v) - hope f m u := by simp only [cert]; rw [integral_sub i (hi m u), e]; rfl
  have c := cert_nonneg hc hi m u
  rw [cert] at c; refine this.le.trans ?_; rw [cert]; linarith

/-- If something of the answers is below the certainty loss once `Q` is known, and by all episodes below the price of coming to `Q` in any one direction, then an agent that begins with less loses it, less what it has paid. -/
lemma walk (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 ≤ a i) {p Q : ι → ℝ≥0} (hp : ∀ i, 0 < p i) {N : ℕ} {Z : (ι → ℝ) → ℝ} (Zm : Measurable Z)
    (Z0 : ∀ y, 0 ≤ Z y) (Zc : ∀ y, Z y ≤ cert f y Q⁻¹) (Za : ∀ y i, N * Z y ≤ a i * (Q i - p i)) :
    ∀ n ≤ N, ∀ (s : Plan ι n) (m : ι → ℝ) (q : ι → ℝ≥0), p ≤ q → q ≤ Q →
      ∫⁻ y, ENNReal.ofReal (n * Z y) ∂law m (q⁻¹ - Q⁻¹) ≤ lose f a n s m q + ENNReal.ofReal (∑ i, a i * (q i - p i)) := by
  intro n
  induction n with
  | zero => intro _ s m q _ _; simp
  | succ n ih =>
    intro hn s m q hpq hqQ
    obtain ⟨t, F⟩ := s
    have pay : ∀ q : ι → ℝ≥0, p ≤ q → 0 ≤ ∑ i, a i * ((q i : ℝ) - p i) := fun q h => sum_nonneg fun i _ => mul_nonneg (ha i) (sub_nonneg.2 (by exact_mod_cast h i))
    have inv : ∀ {x y : ι → ℝ≥0}, p ≤ x → x ≤ y → y⁻¹ ≤ x⁻¹ := fun hx h i => inv_anti₀ ((hp i).trans_le (hx i)) (h i)
    have qt : q ≤ q + t := fun i => le_add_of_nonneg_right zero_le
    change _ ≤ ENNReal.ofReal (∑ i, a i * t i + cert f m q⁻¹) + ∫⁻ y, lose f a n (F y) y (q + t) ∂law m (mv q t) + _
    have first : ∫⁻ y, ENNReal.ofReal (Z y) ∂law m (q⁻¹ - Q⁻¹) ≤ ENNReal.ofReal (cert f m q⁻¹) := by
      have back : q⁻¹ - Q⁻¹ + Q⁻¹ = q⁻¹ := funext fun i => tsub_add_cancel_of_le (inv hpq hqQ i)
      have := cert_told hc hi m (q⁻¹ - Q⁻¹) Q⁻¹
      rw [back] at this
      exact (lintegral_mono fun y => ENNReal.ofReal_le_ofReal (Zc y)).trans this
    have st : 0 ≤ ∑ i, a i * (t i : ℝ) := sum_nonneg fun i _ => mul_nonneg (ha i) (t i).2
    have at' : ENNReal.ofReal (∑ i, a i * t i) + ENNReal.ofReal (∑ i, a i * (q i - p i)) = ENNReal.ofReal (∑ i, a i * ((q + t) i - p i)) := by
      rw [← ENNReal.ofReal_add st (pay q hpq), ← sum_add_distrib]; congr 1
      exact sum_congr rfl fun i _ => by rw [Pi.add_apply, NNReal.coe_add]; ring
    have second : ∫⁻ y, ENNReal.ofReal (n * Z y) ∂law m (q⁻¹ - Q⁻¹) ≤ ∫⁻ y, lose f a n (F y) y (q + t) ∂law m (mv q t) + ENNReal.ofReal (∑ i, a i * ((q + t) i - p i)) := by
      by_cases h : q + t ≤ Q
      · have := lintegral_mono (μ := law m (mv q t)) fun y => ih (by omega) (F y) y (q + t) (hpq.trans qt) h
        rw [lintegral_add_right _ measurable_const] at this
        simp only [lintegral_const, measure_univ, mul_one] at this
        refine le_trans (le_of_eq ?_) this
        rw [flow (by fun_prop), show mv q t + ((q + t)⁻¹ - Q⁻¹) = q⁻¹ - Q⁻¹ from funext fun i => tsub_add_tsub_cancel (inv hpq qt i) (inv (hpq.trans qt) h i)]
      · refine le_trans ?_ (le_add_of_nonneg_left zero_le)
        obtain ⟨k, hk⟩ : ∃ k, Q k < (q + t) k := by simpa [Pi.le_def] using h
        have : ∀ y, ENNReal.ofReal (n * Z y) ≤ ENNReal.ofReal (∑ i, a i * ((q + t) i - p i)) := fun y => ENNReal.ofReal_le_ofReal <| by
          have h1 : (n : ℝ) ≤ N := by exact_mod_cast (Nat.le_succ n).trans hn
          have h2 : (Q k : ℝ) ≤ (q + t) k := by exact_mod_cast hk.le
          calc (n : ℝ) * Z y ≤ N * Z y := mul_le_mul_of_nonneg_right h1 (Z0 y)
            _ ≤ a k * (Q k - p k) := Za y k
            _ ≤ a k * ((q + t) k - p k) := by have := ha k; gcongr
            _ ≤ _ := single_le_sum (f := fun i => a i * (((q + t) i : ℝ) - p i)) (fun i _ => mul_nonneg (ha i) (sub_nonneg.2 (by exact_mod_cast (hpq.trans qt) i))) (mem_univ k)
        exact (lintegral_mono this).trans (by simp)
    calc _ = ∫⁻ y, (ENNReal.ofReal (Z y) + ENNReal.ofReal (n * Z y)) ∂law m (q⁻¹ - Q⁻¹) :=
          lintegral_congr fun y => by rw [← ENNReal.ofReal_add (Z0 y) (mul_nonneg (Nat.cast_nonneg _) (Z0 y))]; congr 1; push_cast; ring
      _ = _ := lintegral_add_left Zm.ennreal_ofReal _
      _ ≤ ENNReal.ofReal (cert f m q⁻¹) + (_ + ENNReal.ofReal (∑ i, a i * ((q + t) i - p i))) := add_le_add first second
      _ = _ := by rw [← at', ENNReal.ofReal_add st (cert_nonneg hc hi _ _)]; ring

/-! ### The price at first sight -/

/-- What is hoped if of the direction `i` so much is told, the mean held still: what is known goes from `p i` to `p i + t`. -/
noncomputable def heldAt (f : (ι → ℝ) → ℝ) (m : ι → ℝ) (p : ι → ℝ≥0) (i : ι) (t : ℝ) : ℝ := hope f m (Function.update p i (p i + t).toNNReal)⁻¹

/-- **The price at first sight of the direction `i`**: what one more telling takes off the certainty loss of an episode, with the mean held still. -/
noncomputable def worth (f : (ι → ℝ) → ℝ) (m : ι → ℝ) (p : ι → ℝ≥0) (i : ι) : ℝ := -deriv (heldAt f m p i) 0

lemma in_width {m : ι → ℝ} {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) {i : ι} {S : ℝ} (hS : HasDerivAt (heldAt f m p i) (-S) 0) :
    HasDerivAt (fun s => hope f m (fun j => sq (Function.update (1 : ι → ℝ) i s j) * p⁻¹ j)) (2 * p i * S) 1 := by
  have p0 : (0 : ℝ) < p i := by exact_mod_cast hp i
  have inner : HasDerivAt (fun s : ℝ => p i * (s ^ 2)⁻¹ - p i) (-(2 * p i)) 1 := by
    have := (((hasDerivAt_pow 2 (1 : ℝ)).fun_inv (by norm_num)).const_mul (p i : ℝ)).sub_const (p i : ℝ)
    refine this.congr_deriv ?_; norm_num; ring
  have o : HasDerivAt (heldAt f m p i) (-S) (p i * ((1 : ℝ) ^ 2)⁻¹ - p i) := by simpa using hS
  refine ((o.comp (1 : ℝ) inner).congr_deriv (by ring)).congr_of_eventuallyEq ?_
  filter_upwards [lt_mem_nhds (show (0 : ℝ) < 1 by norm_num)] with s hs
  simp only [Function.comp, heldAt]; congr 1; funext j
  rw [Pi.inv_apply, Pi.inv_apply]
  by_cases h : j = i
  · subst h
    rw [Function.update_self, Function.update_self]
    ext
    rw [NNReal.coe_mul, sq_coe, NNReal.coe_inv, NNReal.coe_inv, Real.coe_toNNReal _ (by rw [add_sub_cancel]; positivity), add_sub_cancel, mul_inv, inv_inv, mul_comm]
  · rw [Function.update_of_ne h, Function.update_of_ne h]
    ext; simp

/-! ### The price at first sight is there -/

lemma anew_meas (i : ι) : Measurable fun q : (ι → ℝ) × ℝ => Function.update q.1 i q.2 := measurable_pi_iff.2 fun j => by
    rcases eq_or_ne j i with rfl | h
    · simpa using measurable_snd
    · simp only [Function.update_of_ne h]; exact (measurable_pi_apply j).comp measurable_fst

/-- One direction may be drawn anew, and at another width. -/
lemma anew (m : ι → ℝ) (w) (i : ι) (c : ℝ≥0) : ((law m w).prod (gaussianReal (m i) c)).map (fun q => Function.update q.1 i q.2) = law m (Function.update w i c) := by
  refine (Measure.pi_eq fun s hs => ?_).symm
  rw [Measure.map_apply (anew_meas i) (.univ_pi hs)]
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
  rw [e, Measure.prod_prod, law, Measure.pi_pi, ← mul_prod_erase univ _ (mem_univ i), ← mul_prod_erase univ (fun j => gaussianReal (m j) (Function.update w i c j) (s j)) (mem_univ i)]
  simp only [Function.update_self, measure_univ, one_mul]
  rw [mul_comm]; congr 1
  exact prod_congr rfl fun j hj => by rw [Function.update_of_ne (ne_of_mem_erase hj), Function.update_of_ne (ne_of_mem_erase hj)]

/-- In one number the mean of anything finite is smooth in what is known. -/
lemma smooth_one {F : ℝ → ℝ} (m : ℝ) (Fm : Measurable F) (Fi : ∀ v, Integrable F (gaussianReal m v)) {p : ℝ} (hp : 0 < p) :
    DifferentiableAt ℝ (fun q : ℝ => ∫ x, F x ∂gaussianReal m q.toNNReal⁻¹) p := by
  set G : ℝ → ℝ → ℝ := fun q x => √(q / (2 * Real.pi)) * Real.exp (-(q * ((x - m) ^ 2 / 2))) * F x with hG
  have pi0 := Real.pi_pos
  have near : Set.Ioo (p / 2) (2 * p) ∈ 𝓝 p := Ioo_mem_nhds (by linarith) (by linarith)
  have pdf : ∀ q : ℝ, 0 < q → ∀ x, gaussianPDFReal m q.toNNReal⁻¹ x * F x = G q x := fun q hq x => by
    simp only [hG]; rw [gaussianPDFReal, NNReal.coe_inv, Real.coe_toNNReal _ hq.le, ← Real.sqrt_inv]
    congr 2
    · congr 1; field_simp
    · congr 1; field_simp
  have nz : ∀ q : ℝ, 0 < q → q.toNNReal⁻¹ ≠ 0 := fun q hq => inv_ne_zero (Real.toNNReal_pos.2 hq).ne'
  have int_is : ∀ q : ℝ, 0 < q → ∫ x, F x ∂gaussianReal m q.toNNReal⁻¹ = ∫ x, G q x := fun q hq => by
    rw [integral_gaussianReal_eq_integral_smul (nz q hq)]; exact integral_congr_ae (.of_forall fun x => by simpa [smul_eq_mul] using pdf q hq x)
  have iG : ∀ q : ℝ, 0 < q → Integrable (G q) := fun q hq => by
    have := Fi q.toNNReal⁻¹
    rw [gaussianReal_of_var_ne_zero _ (nz q hq), integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF _ _) (.of_forall fun x => gaussianPDF_lt_top)] at this
    refine this.congr (.of_forall fun x => ?_)
    simp only [toReal_gaussianPDF, smul_eq_mul]; exact pdf q hq x
  have Gm : ∀ q, Measurable (G q) := fun q => by simp only [hG]; fun_prop
  set G' : ℝ → ℝ → ℝ := fun q x => (1 / (2 * q) - (x - m) ^ 2 / 2) * G q x with hG'
  have dG : ∀ q, 0 < q → ∀ x, HasDerivAt (fun q => G q x) (G' q x) q := fun q hq x => by
    have h1 : HasDerivAt (fun q : ℝ => √(q / (2 * Real.pi))) (1 / (2 * Real.pi) / (2 * √(q / (2 * Real.pi)))) q := ((hasDerivAt_id q).div_const _).sqrt (by simp only [id]; positivity)
    have h2 : HasDerivAt (fun q : ℝ => Real.exp (-(q * ((x - m) ^ 2 / 2)))) (Real.exp (-(q * ((x - m) ^ 2 / 2))) * -(1 * ((x - m) ^ 2 / 2))) q := (((hasDerivAt_id q).mul_const _).neg).exp
    refine ((h1.mul h2).mul_const (F x)).congr_deriv ?_
    have s0 : 0 < √(q / (2 * Real.pi)) := Real.sqrt_pos.2 (by positivity)
    have e : 1 / (2 * Real.pi) / (2 * √(q / (2 * Real.pi))) = 1 / (2 * q) * √(q / (2 * Real.pi)) := by
      have := Real.mul_self_sqrt (show 0 ≤ q / (2 * Real.pi) by positivity)
      rw [div_eq_iff (by positivity)]
      calc 1 / (2 * Real.pi) = 1 / q * (q / (2 * Real.pi)) := by field_simp
        _ = 1 / q * (√(q / (2 * Real.pi)) * √(q / (2 * Real.pi))) := by rw [this]
        _ = _ := by ring
    simp only [hG', hG]; rw [e]; ring
  have bound : ∀ x, ∀ q ∈ Set.Ioo (p / 2) (2 * p), ‖G' q x‖ ≤ 20 / p * ‖G (p / 4) x‖ := fun x q ⟨q1, q2⟩ => by
    have q0 : 0 < q := by linarith
    set y := (x - m) ^ 2 / 2 with hy
    have y0 : 0 ≤ y := by positivity
    simp only [hG', hG]
    rw [norm_mul, norm_mul, norm_mul (√(p / 4 / (2 * Real.pi)) * _), ← mul_assoc, ← mul_assoc]
    refine mul_le_mul_of_nonneg_right ?_ (norm_nonneg _)
    rw [Real.norm_eq_abs, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (by positivity : 0 ≤ √(q / (2 * Real.pi)) * Real.exp (-(q * y))), abs_of_nonneg (by positivity : 0 ≤ √(p / 4 / (2 * Real.pi)) * Real.exp (-(p / 4 * y)))]
    have a1 : |1 / (2 * q) - y| ≤ 1 / p + y := by
      have : 1 / (2 * q) ≤ 1 / p := one_div_le_one_div_of_le hp (by linarith)
      have : 0 < 1 / (2 * q) := by positivity
      rw [abs_le]; constructor <;> linarith
    have a2 : √(q / (2 * Real.pi)) ≤ 3 * √(p / 4 / (2 * Real.pi)) := by
      rw [show (3 : ℝ) = √9 by rw [show (9 : ℝ) = 3 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)], ← Real.sqrt_mul (by norm_num)]
      refine Real.sqrt_le_sqrt ?_
      rw [← mul_div_assoc]; gcongr; linarith
    have a3 : (1 / p + y) * Real.exp (-(q * y)) ≤ 5 / p * Real.exp (-(p / 4 * y)) := by
      have : 1 / p + y ≤ 5 / p * Real.exp (p / 4 * y) := by
        have := Real.add_one_le_exp (p / 4 * y)
        calc 1 / p + y ≤ 5 / p * (p / 4 * y + 1) := by
              have : 5 / p * (p / 4 * y + 1) = 5 / 4 * y + 5 * (1 / p) := by field_simp
              rw [this]; have : 0 < 1 / p := by positivity
              linarith
          _ ≤ _ := by gcongr
      calc _ ≤ 5 / p * Real.exp (p / 4 * y) * Real.exp (-(p / 2 * y)) := by gcongr
        _ = _ := by rw [mul_assoc, ← Real.exp_add]; congr 2; ring
    calc |1 / (2 * q) - y| * (√(q / (2 * Real.pi)) * Real.exp (-(q * y))) ≤ (1 / p + y) * (3 * √(p / 4 / (2 * Real.pi)) * Real.exp (-(q * y))) := by gcongr
      _ = 3 * √(p / 4 / (2 * Real.pi)) * ((1 / p + y) * Real.exp (-(q * y))) := by ring
      _ ≤ 3 * √(p / 4 / (2 * Real.pi)) * (5 / p * Real.exp (-(p / 4 * y))) := by gcongr
      _ = 15 / p * (√(p / 4 / (2 * Real.pi)) * Real.exp (-(p / 4 * y))) := by ring
      _ ≤ _ := by gcongr; norm_num
  have main := (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (F := G) (F' := G') (x₀ := p) near (.of_forall fun q => (Gm q).aestronglyMeasurable) (iG p hp)
    (by simp only [hG']; exact ((by fun_prop : Measurable fun x : ℝ => 1 / (2 * p) - (x - m) ^ 2 / 2).mul (Gm p)).aestronglyMeasurable)
    (.of_forall bound) ((iG (p / 4) (by positivity)).norm.const_mul _) (.of_forall fun x q hq => dG q (by linarith [hq.1]) x)).2
  refine (main.congr_of_eventuallyEq ?_).differentiableAt
  filter_upwards [lt_mem_nhds hp] with q hq using int_is q hq

/-- For any convex best pay that is finite in the mean at every belief, corners or not, there is a price at first sight in each direction. -/
lemma worth_is (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (i : ι) :
    HasDerivAt (heldAt f m p i) (-(worth f m p i)) 0 := by
  rw [worth, neg_neg, hasDerivAt_deriv_iff]
  have p0 : (0 : ℝ) < p i := by exact_mod_cast hp i
  have fm := (cont hc).measurable
  have two : ∀ c, Integrable (fun q : (ι → ℝ) × ℝ => f (Function.update q.1 i q.2)) ((law m p⁻¹).prod (gaussianReal (m i) c)) := fun c => by
    have := hi m (Function.update p⁻¹ i c)
    rw [← anew, integrable_map_measure fm.aestronglyMeasurable (anew_meas i).aemeasurable] at this; exact this
  set F : ℝ → ℝ := fun x => ∫ y, f (Function.update y i x) ∂law m p⁻¹ with hF
  have Fm : Measurable F := by
    have : StronglyMeasurable (Function.uncurry fun (x : ℝ) (y : ι → ℝ) => f (Function.update y i x)) := (fm.comp ((anew_meas i).comp measurable_swap)).stronglyMeasurable
    exact this.integral_prod_right.measurable
  have h := smooth_one (m i) Fm (fun c => (two c).integral_prod_right) p0
  have e : heldAt f m p i = fun t => (fun q : ℝ => ∫ x, F x ∂gaussianReal (m i) q.toNNReal⁻¹) (p i + t) := by
    funext t
    have u : (Function.update p i (p i + t).toNNReal)⁻¹ = Function.update p⁻¹ i (p i + t).toNNReal⁻¹ := by
      funext j; rcases eq_or_ne j i with rfl | hj
      · simp
      · simp [Function.update_of_ne hj]
    rw [heldAt, u, hope, ← anew, integral_map (anew_meas i).aemeasurable fm.aestronglyMeasurable]
    exact integral_prod_symm _ (two _)
  rw [e]
  have h' : DifferentiableAt ℝ (fun q : ℝ => ∫ x, F x ∂gaussianReal (m i) q.toNNReal⁻¹) ((fun t : ℝ => (p i : ℝ) + t) 0) := by simpa using h
  exact h'.comp (0 : ℝ) (by fun_prop)

/-- **What a telling moves**: after a telling `t` the hope is lower, the mean held, by no more than its size by the prices at first sight, each direction for itself. -/
lemma held_total [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) {p t : ι → ℝ≥0} (hp : ∀ i, 0 < p i) {S : ι → ℝ} (hS : ∀ i, HasDerivAt (heldAt f m p i) (-(S i)) 0) :
    (∀ i, 0 ≤ S i) ∧ hope f m p⁻¹ - hope f m (p + t)⁻¹ ≤ 2 * ∑ i, t i * p i / (p i + t i) * S i := by
  set F : (ι → ℝ) → ℝ := fun r => hope f m (fun i => sq (r i) * p⁻¹ i) with hF
  have cF : ConvexOn ℝ Set.univ F := shrunk_convex hc hi m p⁻¹
  have key := by_slopes cF fun i => in_width (f := f) (m := m) hp (hS i)
  have F1 : ∀ r : ι → ℝ, (∀ i, r i ^ 2 = 1) → F r = hope f m p⁻¹ := fun r h => by
    simp only [hF]; congr 1; funext i; rw [show sq (r i) = 1 from NNReal.eq (h i), one_mul]
  have S0 : ∀ i, 0 ≤ S i := fun i => by
    have := key (Function.update 1 i (-1))
    rw [F1 1 (by simp), F1 _ (fun j => by rw [Function.update_apply]; split_ifs <;> simp), sub_self, sum_eq_single i (fun j _ h => by rw [Function.update_of_ne h]; simp) (by simp), Function.update_self] at this
    have p0 : (0 : ℝ) < p i := by exact_mod_cast hp i
    by_contra hn
    have := mul_neg_of_pos_of_neg (show (0 : ℝ) < 4 * p i by positivity) (not_le.1 hn)
    linarith
  refine ⟨S0, ?_⟩
  set r : ι → ℝ := fun i => √(p i / (p i + t i)) with hr
  have Fr : F r = hope f m (p + t)⁻¹ := by
    simp only [hF]; congr 1; funext i
    have p0 : (0 : ℝ) < p i := by exact_mod_cast hp i
    ext; rw [NNReal.coe_mul, sq_coe, Pi.inv_apply, Pi.inv_apply, NNReal.coe_inv, NNReal.coe_inv, Pi.add_apply, NNReal.coe_add, hr, Real.sq_sqrt (by positivity)]
    field_simp
  have := key r
  rw [F1 1 (by simp), Fr] at this
  refine this.trans ?_
  rw [mul_sum]
  refine sum_le_sum fun i _ => ?_
  have p0 : (0 : ℝ) < p i := by exact_mod_cast hp i
  have t0 : (0 : ℝ) ≤ t i := (t i).2
  have x1 : (p i : ℝ) / (p i + t i) ≤ 1 := by rw [div_le_one (by positivity)]; linarith
  have x0 : (0 : ℝ) ≤ p i / (p i + t i) := by positivity
  have : p i / (p i + t i) ≤ r i := by
    rw [hr]; refine Real.le_sqrt_of_sq_le ?_; nlinarith
  have k : 1 - r i ≤ t i / (p i + t i) := by
    have : (1 : ℝ) - p i / (p i + t i) = t i / (p i + t i) := by field_simp; ring
    linarith
  calc (1 - r i) * (2 * p i * S i) ≤ t i / (p i + t i) * (2 * p i * S i) := mul_le_mul_of_nonneg_right k (by have := S0 i; positivity)
    _ = _ := by ring

/-- **Any agent, from any belief.** Take any telling `t`, of something in every direction, whose worth at first sight is a small share of an episode's certainty loss. Then an agent, whatever it asks and however it goes by the answers, loses one part in `6 (d + 1)` of the less of two: what `N` episodes lose now, and the price of `t` in the direction where that is least. -/
theorem any_agent [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 ≤ a i) {p t : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (ht : ∀ i, 0 < t i) (m : ι → ℝ)
    (small : ∑ i, t i * p i / (p i + t i) * worth f m p i ≤ cert f m p⁻¹ / (4 * (Fintype.card ι + 1)))
    {N : ℕ} {P : ℝ} (hP : P ≤ N * cert f m p⁻¹) (hPa : ∀ i, P ≤ a i * t i) (s : Plan ι N) : ENNReal.ofReal (P / (6 * (Fintype.card ι + 1))) ≤ lose f a N s m p := by
  rcases le_or_gt P 0 with h | P0
  · rw [ENNReal.ofReal_of_nonpos (div_nonpos_of_nonpos_of_nonneg h (by positivity))]; exact zero_le
  set γ := cert f m p⁻¹ with hγ
  have γ0 : 0 < γ := by
    by_contra h
    have := mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg (α := ℝ) N) (not_lt.1 h); linarith
  have N0 : (0 : ℝ) < N := by
    rcases Nat.eq_zero_or_pos N with h | h
    · subst h; simp at hP; linarith
    · exact_mod_cast h
  have le : (p + t)⁻¹ ≤ p⁻¹ := fun i => inv_anti₀ (hp i) (le_add_of_nonneg_right zero_le)
  have back : p⁻¹ - (p + t)⁻¹ + (p + t)⁻¹ = p⁻¹ := funext fun i => tsub_add_cancel_of_le (le i)
  have hU : ∀ i, (p⁻¹ - (p + t)⁻¹) i ≠ 0 := fun i => (tsub_pos_of_lt (inv_strictAnti₀ (hp i) (lt_add_of_pos_right _ (ht i)))).ne'
  obtain ⟨Y, Ym, hY, big⟩ := left_over hc hi m (V := (p + t)⁻¹) hU (by
    rw [back]
    refine (held_total hc hi m hp (worth_is hc hi m hp)).2.trans ((mul_le_mul_of_nonneg_left small zero_le_two).trans (le_of_eq ?_))
    field_simp; ring)
  rw [back, ← hγ] at big hY
  set c := P / (N * γ) with hcdef
  have c0 : 0 ≤ c := by positivity
  have c1 : c ≤ 1 := by rw [hcdef, div_le_one (by positivity)]; exact hP
  have w := walk hc hi ha hp (N := N) (Z := fun y => c * Y y) (Q := p + t) (Ym.const_mul c) (fun y => mul_nonneg c0 (hY y).1)
    (fun y => (mul_le_of_le_one_left (hY y).1 c1).trans (hY y).2.1)
    (fun y i => by
      refine le_trans ?_ ((hPa i).trans (le_of_eq (by rw [Pi.add_apply, NNReal.coe_add]; ring)))
      calc N * (c * Y y) ≤ N * (c * γ) := by gcongr; exact (hY y).2.2
        _ = P := by rw [hcdef]; field_simp)
    N le_rfl s m p le_rfl (fun i => le_add_of_nonneg_right zero_le)
  simp only [sub_self, mul_zero, sum_const_zero, ENNReal.ofReal_zero, add_zero] at w
  refine le_trans ?_ w
  have iY : Integrable Y (law m (p⁻¹ - (p + t)⁻¹)) := (integrable_const γ).mono' Ym.aestronglyMeasurable (.of_forall fun y => by rw [Real.norm_eq_abs, abs_of_nonneg (hY y).1]; exact (hY y).2.2)
  rw [← ofReal_integral_eq_lintegral_ofReal ((iY.const_mul c).const_mul _) (.of_forall fun y => mul_nonneg N0.le (mul_nonneg c0 (hY y).1)), integral_const_mul, integral_const_mul]
  refine ENNReal.ofReal_le_ofReal ?_
  calc P / (6 * (Fintype.card ι + 1)) = N * (c * (γ / (6 * (Fintype.card ι + 1)))) := by rw [hcdef]; field_simp
    _ ≤ _ := by gcongr

/-- **At rest, within a constant of the directions only.** Where no direction's telling is worth more at first sight than `R` times its price, `N` episodes lived by the mean lose at most `24 R d (d + 1) ^ 2` times what any agent loses. -/
theorem rest_within [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (m : ι → ℝ)
    {N : ℕ} {R : ℝ} (hR : 1 ≤ R) (h : ∀ i, N * worth f m p i ≤ R * a i) (s : Plan ι N) :
    N * ENNReal.ofReal (cert f m p⁻¹) ≤ ENNReal.ofReal (24 * R * Fintype.card ι * (Fintype.card ι + 1) ^ 2) * lose f a N s m p := by
  set d : ℝ := (Fintype.card ι : ℝ) with hd
  have d0 : 0 < d := by rw [hd]; exact_mod_cast Fintype.card_pos
  have R0 : 0 < R := by linarith
  set γ := cert f m p⁻¹ with hγ
  rcases Nat.eq_zero_or_pos N with h0 | hN
  · subst h0; simp
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  rcases (cert_nonneg hc hi m p⁻¹).eq_or_lt with h0 | γ0
  · rw [hγ, ← h0]; simp
  rw [← hγ] at γ0
  have d1 : 1 ≤ d := by rw [hd]; exact_mod_cast Fintype.card_pos
  set P : ℝ := N * γ / (4 * R * d * (d + 1)) with hPd
  have P0 : 0 < P := by positivity
  have t0 : ∀ i, 0 < P / a i := fun i => div_pos P0 (ha i)
  have key := any_agent hc hi (fun i => (ha i).le) hp (t := fun i => (P / a i).toNNReal) (fun i => Real.toNNReal_pos.2 (t0 i)) m (N := N) (P := P) (by
      have : ∀ i ∈ univ, ((P / a i).toNNReal : ℝ) * p i / (p i + (P / a i).toNNReal) * worth f m p i ≤ γ / (4 * (d + 1)) / d := fun i _ => by
        have p0 : (0 : ℝ) < p i := by exact_mod_cast hp i
        have S0 := (held_total (t := 0) hc hi m hp (worth_is hc hi m hp)).1 i
        rw [Real.coe_toNNReal _ (t0 i).le]
        have q := t0 i
        calc P / a i * p i / (p i + P / a i) * worth f m p i ≤ P / a i * worth f m p i := by
              refine mul_le_mul_of_nonneg_right ?_ S0
              rw [div_le_iff₀ (by positivity)]; nlinarith
          _ ≤ P / a i * (R * a i / N) := by
              refine mul_le_mul_of_nonneg_left ?_ q.le
              rw [le_div_iff₀ N0]; linarith [h i]
          _ = _ := by have := (ha i).ne'; rw [hPd]; field_simp
      refine (sum_le_sum this).trans (le_of_eq ?_)
      rw [sum_const, card_univ, nsmul_eq_mul, ← hd]; field_simp; exact hγ) (by
      rw [hPd]; refine div_le_self (by positivity) ?_; nlinarith [mul_le_mul hR d1 zero_le_one R0.le, mul_pos R0 d0]) (fun i => by
      rw [Real.coe_toNNReal _ (t0 i).le]; have := (ha i).ne'; exact le_of_eq (by field_simp)) s
  rw [← hd] at key
  calc (N : ℝ≥0∞) * ENNReal.ofReal γ = ENNReal.ofReal (24 * R * d * (d + 1) ^ 2) * ENNReal.ofReal (P / (6 * (d + 1))) := by
        rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul N0.le, ← ENNReal.ofReal_mul (by positivity)]; congr 1; rw [hPd]; field_simp; ring
    _ ≤ _ := by gcongr

/-! ### The agent that goes by that price -/

/-- An agent that at no record asks of a direction where a telling isn't worth its price at first sight, even were it to serve all of `N` episodes. How much it asks, and whether it counts those done, those left or less, is free. -/
def Sighted (f : (ι → ℝ) → ℝ) (a : ι → ℝ) (N : ℕ) : ∀ n, Plan ι n → (ι → ℝ) → (ι → ℝ≥0) → Prop
  | 0, _, _, _ => True
  | n + 1, s, m, p => (∀ i, s.1 i ≠ 0 → a i < N * worth f m p i) ∧ ∀ y, Sighted f a N n (s.2 y) y (p + s.1)

lemma untold (m : ι → ℝ) (F : (ι → ℝ) → ℝ≥0∞) : ∫⁻ y, F y ∂law m 0 = F m := by
  have h : ∀ᵐ y ∂law m 0, y = m := by
    have : ∀ i, ∀ᵐ y ∂law m 0, y i = m i := fun i => by
      refine (Measure.tendsto_eval_ae_ae (μ := fun i => gaussianReal (m i) ((0 : ι → ℝ≥0) i)) (i := i)).eventually (p := fun x => x = m i) ?_
      simp only [Pi.zero_apply, gaussianReal_zero_var]; exact (ae_dirac_iff (measurableSet_singleton _)).2 rfl
    exact (ae_all_iff.2 this).mono fun y hy => funext hy
  rw [lintegral_congr_ae (g := fun _ => F m) (h.mono fun y hy => by simp only [hy]), lintegral_const, measure_univ, mul_one]

lemma asks_none (a : ι → ℝ) {n : ℕ} (s : Plan ι (n + 1)) (h : s.1 = 0) (m p) : lose f a (n + 1) s m p = ENNReal.ofReal (cert f m p⁻¹) + lose f a n (s.2 m) m p := by
  rw [lose, h, show mv p 0 = 0 from funext fun i => by simp [mv], untold]; simp

/-- Where no direction is worth its price at first sight, such an agent asks nothing and stays. -/
lemma stays {a : ι → ℝ} {N : ℕ} {m : ι → ℝ} {p : ι → ℝ≥0} (h : ∀ i, N * worth f m p i ≤ a i) : ∀ n (s : Plan ι n), Sighted f a N n s m p → lose f a n s m p = n * ENNReal.ofReal (cert f m p⁻¹)
  | 0, _, _ => by simp [lose]
  | n + 1, s, hs => by
    have z : s.1 = 0 := funext fun i => by_contra fun hi => absurd (hs.1 i hi) (not_lt.2 (h i))
    have hs2 := hs.2 m
    rw [z, add_zero] at hs2
    rw [asks_none a s z, stays h n _ hs2]; push_cast; ring

/-- **`no_constant` has its bound**: where nothing is worth its price at first sight, an agent that goes by that price loses at most `24 d (d + 1) ^ 2` times what any other loses. -/
theorem sighted_within [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (m : ι → ℝ)
    {N : ℕ} (h : ∀ i, N * worth f m p i ≤ a i) (s s' : Plan ι N) (hs : Sighted f a N N s m p) :
    lose f a N s m p ≤ ENNReal.ofReal (24 * Fintype.card ι * (Fintype.card ι + 1) ^ 2) * lose f a N s' m p := by
  rw [stays h N s hs]
  simpa using rest_within hc hi ha hp m le_rfl (fun i => by rw [one_mul]; exact h i) s'

/-! ### Bodies this is said of -/

/-- Bounded keys are enough for the hope to be finite. -/
lemma finite_hope (hc : ConvexOn ℝ Set.univ f) {A B : ℝ} (h : ∀ v, |f v| ≤ A + B * ∑ i, |v i|) (m : ι → ℝ) (w) : Integrable f (law m w) := by
  have : Integrable (fun v : ι → ℝ => A + B * ∑ i, |v i|) (law m w) := (integrable_const _).add ((integrable_finsetSum _ fun i _ =>
    integrable_comp_eval (μ := fun i => gaussianReal (m i) (w i)) (f := fun x => |x|) (Adapting.int_abs (m i) (w i))).const_mul B)
  exact this.mono' (cont hc).aestronglyMeasurable (.of_forall h)

/-- **Finitely many ways, of any keys.** The pay of the way `k` is `b k + ∑ i, key k i * v i`. -/
theorem ways_within [Nonempty ι] {κ : Type*} [Fintype κ] [Nonempty κ] (b : κ → ℝ) (key : κ → ι → ℝ) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (m : ι → ℝ) {N : ℕ}
    (top : (ι → ℝ) → ℝ) (ht : top = fun v => univ.sup' univ_nonempty fun k => b k + ∑ i, key k i * v i) (h : ∀ i, N * worth top m p i ≤ a i) (s s' : Plan ι N) (hs : Sighted top a N N s m p) :
    lose top a N s m p ≤ ENNReal.ofReal (24 * Fintype.card ι * (Fintype.card ι + 1) ^ 2) * lose top a N s' m p := by
  have hc : ConvexOn ℝ Set.univ top := by
    refine ⟨convex_univ, fun x _ y _ α β hα hβ hab => ?_⟩
    simp only [ht, smul_eq_mul]
    refine sup'_le _ _ fun k _ => ?_
    have hx := le_sup' (fun k => b k + ∑ i, key k i * x i) (mem_univ k)
    have hy := le_sup' (fun k => b k + ∑ i, key k i * y i) (mem_univ k)
    refine le_trans (le_of_eq ?_) (add_le_add (mul_le_mul_of_nonneg_left hx hα) (mul_le_mul_of_nonneg_left hy hβ))
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, mul_add, sum_add_distrib, mul_sum]
    rw [show ∑ i, key k i * (α * x i) = ∑ i, α * (key k i * x i) from sum_congr rfl fun i _ => by ring, show ∑ i, key k i * (β * y i) = ∑ i, β * (key k i * y i) from sum_congr rfl fun i _ => by ring]
    linear_combination (-(b k)) * hab
  refine sighted_within hc (finite_hope hc (A := ∑ k, |b k|) (B := ∑ k, ∑ i, |key k i|) fun v => ?_) ha hp m h s s' hs
  obtain ⟨k, _, hk⟩ := exists_mem_eq_sup' (univ_nonempty (α := κ)) fun k => b k + ∑ i, key k i * v i
  rw [ht]; simp only; rw [hk]
  have h1 : |b k| ≤ ∑ k, |b k| := single_le_sum (f := fun k => |b k|) (fun _ _ => abs_nonneg _) (mem_univ k)
  have h2 : ∀ i, |key k i| ≤ ∑ k, ∑ i, |key k i| := fun i => (single_le_sum (f := fun i => |key k i|) (fun _ _ => abs_nonneg _) (mem_univ i)).trans
    (single_le_sum (f := fun k => ∑ i, |key k i|) (fun _ _ => sum_nonneg fun _ _ => abs_nonneg _) (mem_univ k))
  refine (abs_add_le _ _).trans (add_le_add h1 ((abs_sum_le_sum_abs _ _).trans ?_))
  rw [mul_sum]
  exact sum_le_sum fun i _ => by rw [abs_mul]; exact mul_le_mul_of_nonneg_right (h2 i) (abs_nonneg _)

/-! ### While it still asks -/

/-- What the best agent loses whose asks are out of `A`, from `n` episodes on. -/
noncomputable def least (f : (ι → ℝ) → ℝ) (a : ι → ℝ) (A : Set (ι → ℝ≥0)) : ℕ → (ι → ℝ) → (ι → ℝ≥0) → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, m, p => ⨅ q ∈ A, (ENNReal.ofReal (∑ i, a i * q i + cert f m p⁻¹) + ∫⁻ y, least f a A n y (p + q) ∂law m (mv p q))

/-- An agent whose asks are out of `A`. -/
def From (A : Set (ι → ℝ≥0)) : ∀ n, Plan ι n → Prop
  | 0, _ => True
  | n + 1, s => s.1 ∈ A ∧ ∀ y, From A n (s.2 y)

lemma least_le (a : ι → ℝ) (A) : ∀ n (s : Plan ι n) m p, From A n s → least f a A n m p ≤ lose f a n s m p
  | 0, _, _, _, _ => by simp [least]
  | n + 1, s, m, p, h => (iInf₂_le s.1 h.1).trans (add_le_add_right (lintegral_mono fun y => least_le a A n (s.2 y) y _ (h.2 y)) _)

/-- What all agents lose at least, the best one does. -/
lemma least_near (a : ι → ℝ) (A) {e : ℝ≥0∞} (he : e ≠ 0) : ∀ n m p, ∃ s : Plan ι n, lose f a n s m p ≤ least f a A n m p + n * e
  | 0, _, _ => ⟨PUnit.unit, by simp [lose]⟩
  | n + 1, m, p => by
    choose F hF using fun (q : ι → ℝ≥0) (y : ι → ℝ) => least_near a A he n y (p + q)
    by_cases ht : least f a A (n + 1) m p = ⊤
    · exact ⟨(0, F 0), by rw [ht]; simp⟩
    obtain ⟨q, hq⟩ := iInf_lt_iff.1 (show (⨅ q, ⨅ _ : q ∈ A, (ENNReal.ofReal (∑ i, a i * q i + cert f m p⁻¹) + ∫⁻ y, least f a A n y (p + q) ∂law m (mv p q))) < least f a A (n + 1) m p + e from ENNReal.lt_add_right ht he)
    obtain ⟨_, hq⟩ := iInf_lt_iff.1 hq
    refine ⟨(q, F q), ?_⟩
    calc lose f a (n + 1) (q, F q) m p ≤ ENNReal.ofReal (∑ i, a i * q i + cert f m p⁻¹) + ∫⁻ y, (least f a A n y (p + q) + n * e) ∂law m (mv p q) := add_le_add_right (lintegral_mono fun y => hF q y) _
      _ = ENNReal.ofReal (∑ i, a i * q i + cert f m p⁻¹) + ∫⁻ y, least f a A n y (p + q) ∂law m (mv p q) + n * e := by rw [lintegral_add_right _ measurable_const]; simp [add_assoc]
      _ ≤ least f a A (n + 1) m p + e + n * e := add_le_add_left hq.le _
      _ = _ := by push_cast; ring

lemma least_ge {a : ι → ℝ} {A} {n : ℕ} {m p} {B : ℝ≥0∞} (h : ∀ s : Plan ι n, B ≤ lose f a n s m p) : B ≤ least f a A n m p := by
  refine ENNReal.le_of_forall_pos_le_add fun e he _ => ?_
  have e0 : (e : ℝ≥0∞) / (n + 1) ≠ 0 := (ENNReal.div_pos (by exact_mod_cast he.ne') (by finiteness)).ne'
  obtain ⟨s, hs⟩ := least_near (f := f) a A e0 n m p
  refine (h s).trans (hs.trans (add_le_add_right ?_ _))
  calc (n : ℝ≥0∞) * (e / (n + 1)) ≤ (n + 1) * (e / (n + 1)) := by gcongr; exact le_self_add
    _ = e := ENNReal.mul_div_cancel (by positivity) (by finiteness)

lemma least_mono (a : ι → ℝ) (A) : ∀ n m p, least f a A n m p ≤ least f a A (n + 1) m p
  | 0, _, _ => by simp [least]
  | n + 1, m, p => iInf₂_mono fun q _ => add_le_add_right (lintegral_mono fun y => least_mono a A n y _) _

lemma cert_meas (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (w) : Measurable fun y => ENNReal.ofReal (cert f y w) :=
  ((cont (hope_convex hc hi w)).measurable.sub (cont hc).measurable).ennreal_ofReal

lemma step_meas {F : (ι → ℝ) → ℝ≥0∞} (hF : Measurable F) (v : ι → ℝ≥0) : Measurable fun x => ∫⁻ y, F y ∂law x v := by
  have e : ∀ x, ∫⁻ y, F y ∂law x v = ∫⁻ y, F (x + y) ∂law 0 v := fun x => by rw [law_shift, lintegral_map hF (by fun_prop)]
  simp_rw [e]; exact (hF.comp add_meas).lintegral_prod_right'

lemma least_meas (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} {A : Set (ι → ℝ≥0)} (hA : A.Countable) : ∀ n p, Measurable fun m => least f a A n m p
  | 0, _ => measurable_const
  | n + 1, p => Measurable.biInf A hA fun q _ => (((cont (hope_convex hc hi p⁻¹)).measurable.sub (cont hc).measurable).const_add _).ennreal_ofReal.add (step_meas (least_meas hc hi hA n (p + q)) _)

/-- **To be told something for nothing is no loss** to the best agent, in the mean over what it is told. -/
lemma told_free (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 ≤ a i) {A : Set (ι → ℝ≥0)} (hA : A.Countable) (q : ι → ℝ≥0) :
    ∀ n m (p : ι → ℝ≥0), (∀ i, 0 < p i) → ∫⁻ y, least f a A n y (p + q) ∂law m (mv p q) ≤ least f a A n m p
  | 0, _, _, _ => by simp [least]
  | n + 1, m, p, hp => by
    refine le_iInf₂ fun t ht => ?_
    have inv : ∀ {x : ι → ℝ≥0} (y : ι → ℝ≥0), (∀ i, 0 < x i) → ∀ i, (x + y)⁻¹ i ≤ x⁻¹ i := fun y h i => inv_anti₀ (h i) (le_add_of_nonneg_right zero_le)
    have pq : ∀ q : ι → ℝ≥0, ∀ i, 0 < (p + q) i := fun q i => (hp i).trans_le (le_add_of_nonneg_right zero_le)
    have way : ∀ q t : ι → ℝ≥0, mv p q + mv (p + q) t = p⁻¹ - (p + q + t)⁻¹ := fun q t => by
      funext i; exact tsub_add_tsub_cancel (inv q hp i) (inv t (pq q) i)
    have st : 0 ≤ ∑ i, a i * (t i : ℝ) := sum_nonneg fun i _ => mul_nonneg (ha i) (t i).2
    have back : mv p q + (p + q)⁻¹ = p⁻¹ := funext fun i => tsub_add_cancel_of_le (inv q hp i)
    calc ∫⁻ y, least f a A (n + 1) y (p + q) ∂law m (mv p q)
        ≤ ∫⁻ y, (ENNReal.ofReal (∑ i, a i * t i) + ENNReal.ofReal (cert f y (p + q)⁻¹) + ∫⁻ z, least f a A n z (p + q + t) ∂law y (mv (p + q) t)) ∂law m (mv p q) :=
          lintegral_mono fun y => (iInf₂_le t ht).trans (le_of_eq (by rw [ENNReal.ofReal_add st (cert_nonneg hc hi _ _)]))
      _ = ENNReal.ofReal (∑ i, a i * t i) + ∫⁻ y, ENNReal.ofReal (cert f y (p + q)⁻¹) ∂law m (mv p q) + ∫⁻ z, least f a A n z (p + q + t) ∂law m (p⁻¹ - (p + q + t)⁻¹) := by
          rw [lintegral_add_right _ (step_meas (least_meas hc hi hA n _) _), lintegral_add_left measurable_const, flow (least_meas hc hi hA n _), way]; simp
      _ ≤ ENNReal.ofReal (∑ i, a i * t i) + ENNReal.ofReal (cert f m p⁻¹) + ∫⁻ z, least f a A n z (p + t) ∂law m (mv p t) := by
          refine add_le_add (add_le_add_right ?_ _) ?_
          · have := cert_told hc hi m (mv p q) (p + q)⁻¹
            rw [back] at this; exact this
          · rw [show p + q + t = p + t + q by ring, ← way t q, ← flow (least_meas hc hi hA n _)]
            exact lintegral_mono fun y => told_free hc hi ha hA q n y (p + t) (pq t)
      _ = _ := by rw [ENNReal.ofReal_add st (cert_nonneg hc hi _ _)]

/-- **An agent that asks at most `k` times, each time a telling of the right size, and then rests.** Right in size: it costs the same in every direction, `P`, which is no more than the episodes left would lose, and at first sight it is worth no more than a small share of one episode's certainty loss. At rest: nothing is worth more at first sight than `R` times its price, and it lives by the mean. -/
def Sized (f : (ι → ℝ) → ℝ) (a : ι → ℝ) (R : ℝ) : ℕ → ∀ n, Plan ι n → (ι → ℝ) → (ι → ℝ≥0) → Prop
  | _, 0, _, _, _ => True
  | 0, n + 1, s, m, p => (∀ i, (n + 1 : ℕ) * worth f m p i ≤ R * a i) ∧ lose f a (n + 1) s m p = (n + 1 : ℕ) * ENNReal.ofReal (cert f m p⁻¹)
  | k + 1, n + 1, s, m, p => ((∀ i, (n + 1 : ℕ) * worth f m p i ≤ R * a i) ∧ lose f a (n + 1) s m p = (n + 1 : ℕ) * ENNReal.ofReal (cert f m p⁻¹)) ∨
      ((∃ P : ℝ, 0 < P ∧ P ≤ (n + 1 : ℕ) * cert f m p⁻¹ ∧ (∀ i, a i * s.1 i = P) ∧ ∑ i, s.1 i * p i / (p i + s.1 i) * worth f m p i ≤ cert f m p⁻¹ / (4 * (Fintype.card ι + 1))) ∧
        ∀ y, Sized f a R k n (s.2 y) y (p + s.1))

/-- **The whole life**: such an agent loses at most `24 R d (d + 1) ^ 2`, and `6 d (d + 1) + 1` for each time it asks, times what the best agent loses. -/
theorem sized_within [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {A : Set (ι → ℝ≥0)} (hA : A.Countable) {R : ℝ} (hR : 1 ≤ R) :
    ∀ n k (s : Plan ι n) m (p : ι → ℝ≥0), (∀ i, 0 < p i) → Sized f a R k n s m p →
      lose f a n s m p ≤ ENNReal.ofReal (24 * R * Fintype.card ι * (Fintype.card ι + 1) ^ 2 + k * (6 * Fintype.card ι * (Fintype.card ι + 1) + 1)) * least f a A n m p := by
  intro n
  induction n with
  | zero => intro k s m p _ _; simp [lose]
  | succ n ih =>
    intro k s m p hp h
    set d : ℝ := (Fintype.card ι : ℝ) with hd
    have R0 : 0 < R := by linarith
    have resting : (∀ i, (n + 1 : ℕ) * worth f m p i ≤ R * a i) → lose f a (n + 1) s m p = (n + 1 : ℕ) * ENNReal.ofReal (cert f m p⁻¹) →
        lose f a (n + 1) s m p ≤ ENNReal.ofReal (24 * R * d * (d + 1) ^ 2 + k * (6 * d * (d + 1) + 1)) * least f a A (n + 1) m p := fun h1 h2 => by
      have K0 : 0 < 24 * R * d * (d + 1) ^ 2 := by have : 0 < d := by rw [hd]; exact_mod_cast Fintype.card_pos
                                                   positivity
      have := least_ge (A := A) (f := f) (a := a) (n := n + 1) (m := m) (p := p) (B := lose f a (n + 1) s m p / ENNReal.ofReal (24 * R * d * (d + 1) ^ 2)) fun s' =>
        ENNReal.div_le_of_le_mul' (by rw [h2]; exact rest_within hc hi ha hp m hR h1 s')
      rw [ENNReal.div_le_iff' (by simpa using K0) ENNReal.ofReal_ne_top] at this
      refine this.trans ?_
      gcongr; have : 0 ≤ d := by rw [hd]; positivity
      have : 0 ≤ (k : ℝ) * (6 * d * (d + 1) + 1) := by positivity
      linarith
    cases k with
    | zero => exact resting h.1 h.2
    | succ k =>
      rcases h with h | ⟨⟨P, P0, h1, h2, h3⟩, h4⟩
      · exact resting h.1 h.2
      have t0 : ∀ i, 0 < s.1 i := fun i => pos_iff_ne_zero.2 fun h => by have := h2 i; rw [h] at this; simp at this; linarith
      have d0 : 0 ≤ d := by rw [hd]; positivity
      have low := least_ge (A := A) (any_agent hc hi (fun i => (ha i).le) hp t0 m h3 h1 fun i => (h2 i).ge)
      rw [← hd] at low
      have paid : ENNReal.ofReal (∑ i, a i * s.1 i) ≤ ENNReal.ofReal (6 * d * (d + 1)) * least f a A (n + 1) m p := by
        refine le_trans (le_of_eq ?_) (mul_le_mul_right low _)
        rw [← ENNReal.ofReal_mul (by positivity), sum_congr rfl fun i _ => h2 i, sum_const, card_univ, nsmul_eq_mul, ← hd]; congr 1; field_simp
      have now : ENNReal.ofReal (cert f m p⁻¹) ≤ least f a A (n + 1) m p := le_iInf₂ fun q _ => le_trans (ENNReal.ofReal_le_ofReal (by
        have : 0 ≤ ∑ i, a i * (q i : ℝ) := sum_nonneg fun i _ => mul_nonneg (ha i).le (q i).2
        linarith)) le_self_add
      have later : ∫⁻ y, lose f a n (s.2 y) y (p + s.1) ∂law m (mv p s.1) ≤ ENNReal.ofReal (24 * R * d * (d + 1) ^ 2 + k * (6 * d * (d + 1) + 1)) * least f a A (n + 1) m p := by
        refine (lintegral_mono fun y => ih k (s.2 y) y (p + s.1) (fun i => (hp i).trans_le (le_add_of_nonneg_right zero_le)) (h4 y)).trans ?_
        rw [lintegral_const_mul _ (least_meas hc hi hA n _)]
        exact mul_le_mul_right ((told_free hc hi (fun i => (ha i).le) hA s.1 n m p hp).trans (least_mono a A n m p)) _
      have st : 0 ≤ ∑ i, a i * (s.1 i : ℝ) := sum_nonneg fun i _ => mul_nonneg (ha i).le (s.1 i).2
      calc lose f a (n + 1) s m p = ENNReal.ofReal (∑ i, a i * s.1 i) + ENNReal.ofReal (cert f m p⁻¹) + ∫⁻ y, lose f a n (s.2 y) y (p + s.1) ∂law m (mv p s.1) := by
            rw [lose, ENNReal.ofReal_add st (cert_nonneg hc hi _ _)]
        _ ≤ ENNReal.ofReal (6 * d * (d + 1)) * least f a A (n + 1) m p + least f a A (n + 1) m p + ENNReal.ofReal (24 * R * d * (d + 1) ^ 2 + k * (6 * d * (d + 1) + 1)) * least f a A (n + 1) m p := add_le_add (add_le_add paid now) later
        _ = (ENNReal.ofReal (6 * d * (d + 1)) + ENNReal.ofReal 1 + ENNReal.ofReal (24 * R * d * (d + 1) ^ 2 + k * (6 * d * (d + 1) + 1))) * least f a A (n + 1) m p := by rw [ENNReal.ofReal_one]; ring
        _ = _ := by rw [← ENNReal.ofReal_add (by positivity) zero_le_one, ← ENNReal.ofReal_add (by positivity) (by positivity)]; congr 2; push_cast; ring

end ByDirection
end Bamdp

#print axioms Bamdp.ByDirection.by_slopes
#print axioms Bamdp.ByDirection.worth_is
#print axioms Bamdp.ByDirection.held_total
#print axioms Bamdp.ByDirection.left_over
#print axioms Bamdp.ByDirection.any_agent
#print axioms Bamdp.ByDirection.rest_within
#print axioms Bamdp.ByDirection.sighted_within
#print axioms Bamdp.ByDirection.ways_within
#print axioms Bamdp.ByDirection.told_free
#print axioms Bamdp.ByDirection.sized_within
