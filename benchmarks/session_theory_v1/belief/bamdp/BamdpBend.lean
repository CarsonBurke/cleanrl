import BamdpAdapting
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.MeasureTheory.Integral.IntegralEqImproper

/-! # The price at first sight, at a corner

An agent lives `N` episodes. In each it may be told more about a number `v`, at the price `a` for a telling of one, and then lives by the better of two ways, of which one is worth `v` more than the other. The belief is normal, of mean `m` and width `1 / √p`. How much should be asked, and when should asking end?

In short: ask while the episodes left, by what one more telling takes off the certainty loss of one episode with the mean where it is, are more than the price. For a corner that is `n σ⁴ · (density of the belief on the corner) > a`. No schedule and no number made by hand. From the mean 0 this rule loses within a constant of any agent, whatever the width, the price and the number of episodes: the third root of the episodes, with no log.

* `corner_bend`, `bend`: the identity. What is hoped of the best pay grows with the square of the width by half its bend under the belief. For `|v|` that is the density on the corner. For a line, a smooth bend `D` and any corners it is half of `D` and of each corner's step in slope by its density. A best of lines in one number is of this kind.
* `told`, `little`: **what the identity is not.** It holds the mean still. In the mean over the answers, a telling that moves the mean by `u` takes off the certainty loss of `u` alone, and off the corner that is worth nothing in proportion to a little `u`: it is below `16 u² √u / m⁴`. So "what a little telling now takes off" is right where the bend is smooth and wrong at a corner: there the slope is what the *last* little telling takes off, when all the rest has been told. The certainty loss by the episodes left therefore does not fall by the price that is paid, and no bound on the rule's own loss follows that simply. The rule is good all the same.
* `at_rest`: where the rule asks nothing, at any mean and width, living by the mean loses at most twice the price of all that is known.
* `asks_near`: with `R ^ 3 = N / a`, the rule asks only while `p < R ^ 2` and `p m ^ 2 < 6 log (R / √p)`.
* `bends_loses`: from the mean 0 it loses at most `88 a R √p + 2 / √p`. `wide`: any agent loses at least `a R √p / 250` there. `within`: so within a constant of any agent. The rule here asks three times what is known at a time.
* `many_ways`: with many ways, each has one corner: where the best of the others lies. So the price of one way is half its belief's density there, in the mean over the belief about that best. No sum over pairs is needed.
* `poor_way`: if that best is surely `g` or more above this way's mean, the rule asks of this way only while what is known of it is below `6 log (R / √p) / g ^ 2`, against `R ^ 2` for a way at the corner.
* `ahead`: where living shows `f` an episode, an ask is worth `n / (p (p + n f))` in place of `n / p ^ 2`: the sum over the episodes to come, between its two ends.

Computed, one corner (job 47952, `bend_corner`; `a = N = 1`, small asks, no wait between answers; width in units of `(a / N)^(1/3)`). The worst mean's loss over that of the best agent:

    width   .5   .8   1    1.2  1.35 1.5  1.7  2    3    5    10   100  10⁴
    rule    1.04 1.17 1.33 1.54 1.73 1.24 1.14 1.10 1.17 1.18 1.13 1.05 1.06

So not within 1.3 everywhere. It fails at one place: just below the width `(2π)^(1/6) = 1.36` at the mean 0, where the first telling is worth a little less than its price and a larger ask would pay. From 1.5 on it is within 1.25. Far means are good (within 1.17).

Computed, living shows `F` over the life (same job). Loss over the best, worst mean, widths 1 to 1000: counted ahead at most 1.08 for `F` from 1 to 10⁴. At first sight, at the mean 0: up to 1.8, 6, 44, 180, 290 for `F` = 1, 10, 100, 1000, 10⁴; at far means more than a thousand.

Computed, `d` ways alike at first, width 100 (job 47953, `bend_ways`; worlds are drawn only to measure the loss). The loss of the best fixed ask, and of asking all alike with this rule's ending, over the rule's:

    d                 2     4     16    64    256
    best fixed        3.39  3.56  5.25  7.55  11.35
    all alike, ended  1.00  1.35  2.84  5.20  8.62

So the price drops the poor ways by itself, and that gains about `√d / 2`.

What it does not say. The rule in Lean asks three times what is known at a time, the tables small asks; far from the corner the first fails by any factor (`far_fails` in `review/untilwrong/UntilWrongBend.lean`). Where it asks nothing it is within 134 of any agent at every mean (`rest_within`, same review). `many_ways` takes ways as independent. In Lean the rule is held against any agent only from the mean 0, and the constant (22003) is far from the computed one. For other means there is `at_rest` and the table. The width at which the rule is worst, and that small asks do well, are computed only. With many ways nothing is proved about the loss, and the best agent is not known; `poor_way` wants the gap to be sure. `ahead` is a sum, not a bound on a loss. One wait of an episode between ask and use is in `lose`, but not in the tables. The moves are known. How the bend is computed for a large body is not asked.

Not new in kind. The one-step worth of a sample, and that it is nil off a corner, is known from work on the value of information; ending where a price meets a density is Chernoff's testing of a sign. From memory.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal NNReal
namespace Bamdp
namespace Bend
open Adapting

/-! ### The bend of the best pay under the belief -/

lemma pdf_deriv (m : ℝ) {w : ℝ≥0} (hw : w ≠ 0) (y : ℝ) : HasDerivAt (fun y => (w : ℝ) * gaussianPDFReal m w y) ((m - y) * gaussianPDFReal m w y) y := by
  have w0 : (w : ℝ) ≠ 0 := by exact_mod_cast hw
  have h1 : HasDerivAt (fun y : ℝ => -(y - m) ^ 2 / (2 * w)) (-(2 * (y - m)) / (2 * w)) y := by
    have := (((hasDerivAt_id y).sub_const m).pow 2).neg.div_const (2 * (w : ℝ))
    simpa using this
  have h2 := (h1.exp.const_mul ((√(2 * Real.pi * w))⁻¹)).const_mul (w : ℝ)
  simp only [gaussianPDFReal_def]
  convert h2 using 1; field_simp; ring

lemma pdf_top (m : ℝ) (w : ℝ≥0) : Tendsto (fun y => (w : ℝ) * gaussianPDFReal m w y) atBot (𝓝 0) := by
  rcases eq_or_ne w 0 with rfl | hw
  · simp
  have w0 : (0 : ℝ) < w := by exact_mod_cast pos_iff_ne_zero.2 hw
  have h1 : Tendsto (fun y : ℝ => -(y - m) ^ 2 / (2 * w)) atBot atBot := by
    have h : Tendsto (fun y : ℝ => (y - m) ^ 2) atBot atTop := by
      have h := tendsto_atBot_add_const_right (atBot : Filter ℝ) (-m) tendsto_id
      exact (h.atBot_mul_atBot₀ h).congr fun y => by simp [sq, sub_eq_add_neg]
    exact (tendsto_neg_atTop_atBot.comp h).atBot_div_const (by positivity)
  have h2 := ((Real.tendsto_exp_atBot.comp h1).const_mul ((√(2 * Real.pi * w))⁻¹)).const_mul (w : ℝ)
  simpa [gaussianPDFReal_def, Function.comp_def] using h2

lemma int_pdf (m : ℝ) {w : ℝ≥0} (hw : w ≠ 0) {f : ℝ → ℝ} (hf : Integrable f (gaussianReal m w)) : Integrable (fun y => f y * gaussianPDFReal m w y) := by
  rw [gaussianReal_of_var_ne_zero m hw, integrable_withDensity_iff (measurable_gaussianPDF m w) (.of_forall fun _ => gaussianPDF_lt_top)] at hf
  simpa [toReal_gaussianPDF] using hf

/-- What lies below `c`, counted from the mean. -/
lemma below (m c : ℝ) {w : ℝ≥0} (hw : w ≠ 0) : ∫ y in Set.Iic c, (m - y) ∂gaussianReal m w = w * gaussianPDFReal m w c := by
  have hi : Integrable (fun y => (m - y) * gaussianPDFReal m w y) := int_pdf m hw ((integrable_const m).sub (int_id m w))
  have h := integral_Iic_of_hasDerivAt_of_tendsto (a := c) (m := 0) ((pdf_deriv m hw c).continuousAt.continuousWithinAt) (fun y _ => pdf_deriv m hw y) hi.integrableOn (pdf_top m w)
  rw [sub_zero] at h; rw [← h, gaussianReal_of_var_ne_zero m hw, setIntegral_withDensity_eq_setIntegral_toReal_smul (measurable_gaussianPDF m w) (.of_forall fun _ => gaussianPDF_lt_top) _ measurableSet_Iic]
  exact setIntegral_congr_fun measurableSet_Iic fun y _ => by simp [toReal_gaussianPDF, mul_comm]

/-- **Never more is lost than twice the belief's density on the corner**, times the square of the width. -/
theorem cert_density (m : ℝ) {w : ℝ≥0} (hw : w ≠ 0) : cert m w ≤ 2 * (w * gaussianPDFReal m w 0) := by
  wlog hm : 0 ≤ m generalizing m
  · have := this (-m) (by linarith); rw [cert_neg] at this
    refine this.trans (le_of_eq ?_); simp [gaussianPDFReal_def]
  rw [cert_eq hm, ← below m 0 hw, ← integral_const_mul, ← integral_indicator measurableSet_Iic]
  refine integral_mono ((int_abs m w).sub (int_id m w)) (((integrable_const m).sub (int_id m w)).const_mul 2 |>.indicator measurableSet_Iic) fun y => ?_
  by_cases hy : y ∈ Set.Iic (0 : ℝ)
  · rw [Set.indicator_of_mem hy]; rw [abs_of_nonpos hy]; linarith
  · rw [Set.indicator_of_notMem hy, abs_of_pos (not_le.1 hy), sub_self]

lemma signed (c : ℝ) : ∫ z, z * (if c < z then 1 else -1) ∂gaussianReal 0 1 = 2 * gaussianPDFReal 0 1 c := by
  have b := below 0 c (w := 1) one_ne_zero
  have t : ∫ z, z ∂gaussianReal 0 1 = 0 := integral_id_gaussianReal
  have i := int_id 0 1
  have i5 : Integrable (fun z => 2 * (Set.Iic c).indicator (fun z => 0 - z) z) (gaussianReal 0 1) := (((integrable_zero ℝ ℝ _).sub i).indicator (measurableSet_Iic (a := c))).const_mul 2 |>.congr (.of_forall fun z => by simp [Set.indicator])
  have e : ∀ z : ℝ, z * (if c < z then 1 else -1) = z + 2 * (Set.Iic c).indicator (fun z => 0 - z) z := fun z => by
    by_cases h : z ≤ c
    · rw [Set.indicator_of_mem (by exact h), ite_eq_right (not_lt.2 h)]; ring
    · rw [Set.indicator_of_notMem (by exact h), ite_eq_left (not_le.1 h)]; ring
  simp_rw [e]
  rw [integral_add i i5, t, integral_const_mul, integral_indicator measurableSet_Iic, b]; simp

/-- How `E |v|` moves with the width `s`. -/
lemma width_deriv (m : ℝ) {s : ℝ} (hs : 0 < s) : HasDerivAt (fun s => ∫ z, |m + s * z| ∂gaussianReal 0 1) (2 * gaussianPDFReal 0 1 (m / s)) s := by
  have i := int_id 0 1
  have h := hasDerivAt_integral_of_dominated_loc_of_lip (μ := gaussianReal 0 1) (F := fun s z => |m + s * z|) (F' := fun z => z * (if -m / s < z then 1 else -1)) (x₀ := s) (bound := fun z => |z|) (s := Set.univ) univ_mem
    (.of_forall fun s => by fun_prop) (((integrable_const m).add (i.const_mul s)).abs)
    ((measurable_id.mul (Measurable.ite measurableSet_Ioi measurable_const measurable_const)).aestronglyMeasurable)
    (.of_forall fun z => LipschitzOnWith.of_dist_le_mul fun a _ b _ => ?_) i.abs ?_
  · have h2 := h.2
    rw [signed] at h2
    convert h2 using 2
    simp [gaussianPDFReal_def, neg_div]
  · rw [Real.dist_eq, Real.dist_eq]
    refine (abs_abs_sub_abs_le _ _).trans (le_of_eq ?_)
    rw [show m + a * z - (m + b * z) = z * (a - b) by ring, abs_mul]; simp
  · have ne : ∀ᵐ z ∂gaussianReal 0 1, z ≠ -m / s := by
      have := (nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero)
      exact Measure.ae_ne _ _
    filter_upwards [ne] with z hz
    have l : HasDerivAt (fun s => m + s * z) z s := by simpa using ((hasDerivAt_id s).mul_const z).const_add m
    rcases lt_or_gt_of_ne hz with h | h
    · rw [ite_eq_right (not_lt.2 h.le)]
      have n : m + s * z < 0 := by rw [lt_div_iff₀ hs] at h; linarith
      have := l.neg.congr_of_eventuallyEq (f₁ := fun s => |m + s * z|) (by
        filter_upwards [l.continuousAt.eventually_lt continuousAt_const n] with u hu; exact abs_of_neg hu)
      convert this using 1; ring
    · rw [ite_eq_left h]
      have n : 0 < m + s * z := by rw [div_lt_iff₀ hs] at h; linarith
      have := l.congr_of_eventuallyEq (f₁ := fun s => |m + s * z|) (by
        filter_upwards [continuousAt_const.eventually_lt l.continuousAt n] with u hu; exact abs_of_pos hu)
      convert this using 1; ring

lemma scaled (m : ℝ) (w : ℝ≥0) : ∫ y, |y| ∂gaussianReal m w = ∫ z, |m + √(w : ℝ) * z| ∂gaussianReal 0 1 := by
  have hS : gaussianReal m w = (gaussianReal 0 1).map (fun z => m + √(w : ℝ) * z) := by
    rw [show (fun z => m + √(w : ℝ) * z) = (m + ·) ∘ (√(w : ℝ) * ·) from rfl, ← Measure.map_map (by fun_prop) (by fun_prop), gaussianReal_map_const_mul, gaussianReal_map_const_add]
    congr 1
    · simp
    · ext; simp
  rw [hS, integral_map (by fun_prop) (by fun_prop)]

/-- **The identity at a corner**: what is hoped of `|v|` grows with the square of the width by half the bend, and the bend of `|v|` is 2 at the corner: so by the belief's density there. -/
theorem corner_bend (m : ℝ) {w : ℝ} (hw : 0 < w) : HasDerivAt (fun w : ℝ => ∫ y, |y| ∂gaussianReal m w.toNNReal) (gaussianPDFReal m w.toNNReal 0) w := by
  have h := (width_deriv m (Real.sqrt_pos.2 hw)).comp w (Real.hasDerivAt_sqrt hw.ne')
  have e : (fun w : ℝ => ∫ y, |y| ∂gaussianReal m w.toNNReal) =ᶠ[𝓝 w] (fun s => ∫ z, |m + s * z| ∂gaussianReal 0 1) ∘ fun w => √w := by
    filter_upwards [lt_mem_nhds hw] with u hu
    rw [scaled, Real.coe_toNNReal _ hu.le]; rfl
  refine (h.congr_of_eventuallyEq e).congr_deriv ?_
  rw [gaussianPDFReal_def, gaussianPDFReal_def]; simp only [Real.coe_toNNReal _ hw.le, NNReal.coe_one, mul_one]
  rw [Real.sqrt_mul (by positivity) w]
  have : (m / √w) ^ 2 = m ^ 2 / w := by rw [div_pow, Real.sq_sqrt hw.le]
  simp only [sub_zero, zero_sub, neg_sq, this]
  have : 0 < √w := Real.sqrt_pos.2 hw
  rw [show -(m ^ 2 / w) / 2 = -m ^ 2 / (2 * w) by field_simp]
  field_simp

/-- **The identity for a line, a smooth bend `D`, and any corners** `c k`, `j k` by how much the slopes of the two lines differ there. Half of: `D`, and each corner by its density. -/
theorem bend {ι : Type*} [Fintype ι] (α β D m : ℝ) (j c : ι → ℝ) {w : ℝ} (hw : 0 < w) :
    HasDerivAt (fun w : ℝ => ∫ v, (α + β * v + D / 2 * v ^ 2 + ∑ k, j k / 2 * |v - c k|) ∂gaussianReal m w.toNNReal) (1 / 2 * (D + ∑ k, j k * gaussianPDFReal m w.toNNReal (c k))) w := by
  have sh : ∀ (k : ι) (u : ℝ≥0), ∫ v, |v - c k| ∂gaussianReal m u = ∫ y, |y| ∂gaussianReal (m - c k) u := fun k u => by
    rw [← gaussianReal_map_sub_const (c k), integral_map (by fun_prop) (by fun_prop)]
  have e : (fun w : ℝ => ∫ v, (α + β * v + D / 2 * v ^ 2 + ∑ k, j k / 2 * |v - c k|) ∂gaussianReal m w.toNNReal) =ᶠ[𝓝 w]
      fun w => α + β * m + D / 2 * (m ^ 2 + w) + ∑ k, j k / 2 * ∫ y, |y| ∂gaussianReal (m - c k) w.toNNReal := by
    filter_upwards [lt_mem_nhds hw] with u hu
    have i1 := int_id m u.toNNReal
    have i2 := (int_sq m u.toNNReal).const_mul (D / 2)
    have i3 : ∀ k ∈ (univ : Finset ι), Integrable (fun v => j k / 2 * |v - c k|) (gaussianReal m u.toNNReal) := fun k _ => ((i1.sub (integrable_const _)).abs).const_mul _
    have i4 : Integrable (fun v => α + β * v) (gaussianReal m u.toNNReal) := (integrable_const _).add (i1.const_mul β)
    have i6 : Integrable (fun v => α + β * v + D / 2 * v ^ 2) (gaussianReal m u.toNNReal) := i4.add i2
    rw [integral_add i6 (integrable_finsetSum _ i3), integral_add i4 i2, integral_add (integrable_const _) (i1.const_mul β), integral_const_mul, integral_const_mul, integral_finsetSum _ i3, second, integral_id_gaussianReal, Real.coe_toNNReal _ hu.le]
    simp only [integral_const_mul, sh]; simp
  refine HasDerivAt.congr_of_eventuallyEq ?_ e
  have d1 : HasDerivAt (fun w : ℝ => α + β * m + D / 2 * (m ^ 2 + w)) (D / 2) w := by
    simpa using (((hasDerivAt_id w).const_add (m ^ 2)).const_mul (D / 2)).const_add (α + β * m)
  have d2 := HasDerivAt.fun_sum (u := univ) fun k (_ : k ∈ univ) => (corner_bend (m - c k) hw).const_mul (j k / 2)
  refine (d1.add d2).congr_deriv ?_
  rw [mul_add, mul_sum]; congr 1
  · ring
  · refine sum_congr rfl fun k _ => ?_
    have e : gaussianPDFReal (m - c k) w.toNNReal 0 = gaussianPDFReal m w.toNNReal (c k) := by simp [gaussianPDFReal_def]
    rw [e]; ring

/-- The best of two lines is one line and one corner. -/
lemma two_lines (x y : ℝ) : max x y = (x + y) / 2 + |x - y| / 2 := by
  rcases le_total x y with h | h
  · rw [max_eq_right h, abs_of_nonpos (by linarith)]; ring
  · rw [max_eq_left h, abs_of_nonneg (by linarith)]; ring

/-! ### What a little telling is worth in the mean over its answers -/

lemma cert_int (m : ℝ) (u v : ℝ≥0) : Integrable (fun y => ∫ x, |x| ∂gaussianReal y v) (gaussianReal m u) ∧ ∫ y, (∫ x, |x| ∂gaussianReal y v) ∂gaussianReal m u = ∫ x, |x| ∂gaussianReal m (u + v) := by
  have n0 : ∀ y (v : ℝ≥0), 0 ≤ ∫ x, |x| ∂gaussianReal y v := fun y v => integral_nonneg fun _ => abs_nonneg _
  have g : ∫⁻ y, ENNReal.ofReal (∫ x, |x| ∂gaussianReal y v) ∂gaussianReal m u = ENNReal.ofReal (∫ x, |x| ∂gaussianReal m (u + v)) := by
    simp_rw [← abs_lint]; rw [flow (by fun_prop)]
  have i1 : Integrable (fun y => ∫ x, |x| ∂gaussianReal y v) (gaussianReal m u) := by
    refine ⟨(meas_mean _).aestronglyMeasurable, ?_⟩
    rw [hasFiniteIntegral_iff_ofReal (.of_forall fun y => n0 y v), g]; exact ENNReal.ofReal_lt_top
  exact ⟨i1, by rw [integral_eq_lintegral_of_nonneg_ae (.of_forall fun y => n0 y v) i1.1, g, ENNReal.toReal_ofReal (n0 _ _)]⟩

/-- **What a telling takes off, in the mean over its answers**: when the mean moves by `u` and `v` is left, it is the certainty loss of `u` alone. -/
theorem told (m : ℝ) (u v : ℝ≥0) : ∫ y, cert y v ∂gaussianReal m u = cert m (u + v) - cert m u := by
  obtain ⟨i, e⟩ := cert_int m u v
  simp only [cert]; rw [integral_sub i (int_abs m u), e]; ring

/-- **Off the corner a little telling is worth nothing**, not even in proportion to how little it is. -/
theorem little {m : ℝ} {u : ℝ≥0} (hu : 0 < u) (h : (u : ℝ) ≤ m ^ 2) : cert m u ≤ √u * (4 * u / m ^ 2) ^ 2 := by
  have u0 : (0 : ℝ) < u := by exact_mod_cast hu
  have s0 : 0 < √(u : ℝ) := Real.sqrt_pos.2 u0
  have m2 : 0 < m ^ 2 := u0.trans_le h
  have ss := Real.sq_sqrt u0.le
  have c := cert_far (m := m) (z := |m| / √u) hu (by rw [le_div_iff₀ s0, one_mul]; exact Real.sqrt_le_iff.2 ⟨abs_nonneg _, by rwa [sq_abs]⟩) (by rw [div_mul_cancel₀ _ s0.ne'])
  refine c.trans (mul_le_mul_of_nonneg_left ?_ s0.le)
  rw [div_pow, sq_abs, ss]
  have x0 : 0 < m ^ 2 / (4 * u) := by positivity
  have e : Real.exp (-(m ^ 2 / u / 2)) = ((Real.exp (m ^ 2 / (4 * u))) ^ 2)⁻¹ := by
    rw [← Real.exp_natCast_mul, ← Real.exp_neg]; congr 1; push_cast; field_simp; ring
  rw [e, show 4 * (u : ℝ) / m ^ 2 = (m ^ 2 / (4 * u))⁻¹ by rw [inv_div], inv_pow]
  exact inv_anti₀ (by positivity) (pow_le_pow_left₀ x0.le (by linarith [Real.add_one_le_exp (m ^ 2 / (4 * (u : ℝ)))]) 2)

/-! ### The rule -/

/-- What one more telling takes off the certainty loss of one episode, with the mean where it is: the fourth power of the width by the density on the corner. -/
noncomputable def slope (m : ℝ) (p : ℝ≥0) : ℝ := ((p⁻¹ : ℝ≥0) : ℝ) ^ 2 * gaussianPDFReal m p⁻¹ 0

lemma slope_nonneg (m p) : 0 ≤ slope m p := mul_nonneg (sq_nonneg _) (gaussianPDFReal_nonneg _ _ _)

/-- **The rule**: while the episodes left, times that, are more than the price `a`, ask (three times what is known); else live by the mean. -/
noncomputable def bends (a : ℝ) : ∀ n, ℝ → ℝ≥0 → Plan n
  | 0, _, _ => PUnit.unit
  | n + 1, m, p => if a < (n + 1 : ℕ) * slope m p then ask (3 * p) fun y => bends a n y (4 * p) else ask 0 fun y => bends a n y p

lemma bends_ends {a m : ℝ} {p : ℝ≥0} : ∀ n : ℕ, n * slope m p ≤ a → lose a n (bends a n m p) m p = n * ENNReal.ofReal (cert m p⁻¹)
  | 0, _ => by simp [lose]
  | n + 1, h => by
    have h' : (n : ℝ) * slope m p ≤ a := le_trans (by push_cast; nlinarith [slope_nonneg m p]) h
    have e : lose a (n + 1) (bends a (n + 1) m p) m p = ENNReal.ofReal (a * ((0 : ℝ≥0) : ℝ) + cert m p⁻¹) + ∫⁻ y, lose a n (bends a n y p) y (p + 0) ∂gaussianReal m (moves p 0) := by
      rw [bends, ite_eq_right (not_lt.2 h)]; rfl
    rw [e, moves_none, gaussianReal_zero_var, lintegral_dirac, add_zero, bends_ends n h']; push_cast; simp only [mul_zero, zero_add]; ring

/-- **Where the rule asks nothing**, whatever the mean and the width, living by the mean loses no more than twice the price of all that is known. -/
theorem at_rest {a m : ℝ} {p : ℝ≥0} (hp : 0 < p) (n : ℕ) (h : n * slope m p ≤ a) : n * cert m p⁻¹ ≤ 2 * (a * p) := by
  have p0 : (0 : ℝ) < p := by exact_mod_cast hp
  have c := cert_density m (inv_ne_zero hp.ne')
  have e : ((p⁻¹ : ℝ≥0) : ℝ) * gaussianPDFReal m p⁻¹ 0 = slope m p * p := by rw [slope]; push_cast; field_simp
  rw [e] at c
  calc (n : ℝ) * cert m p⁻¹ ≤ n * (2 * (slope m p * p)) := mul_le_mul_of_nonneg_left c (Nat.cast_nonneg _)
    _ = 2 * (n * slope m p * p) := by ring
    _ ≤ _ := by gcongr

/-- Does the rule ask, were all `N` episodes left? -/
noncomputable def near (a : ℝ) (N : ℕ) (q : ℝ≥0) : ℝ → ℝ≥0∞ := Set.indicator {m | a < N * slope m q} fun _ => 1

lemma near_meas (a N q) : Measurable (near a N q) := by
  refine measurable_const.indicator (measurableSet_lt measurable_const ?_)
  unfold slope; simp only [gaussianPDFReal_def]; fun_prop

noncomputable def pays (a : ℝ) (N : ℕ) : ℕ → ℝ≥0 → ℝ → ℝ≥0∞
  | 0, _, _ => 0
  | d + 1, q, m => near a N q m * ENNReal.ofReal (9 * (a * q) + 1 / √q) + ∫⁻ y, pays a N d (4 * q) y ∂gaussianReal m (moves q (3 * q))

lemma pays_meas (a N) : ∀ d q, Measurable (pays a N d q)
  | 0, _ => measurable_const
  | d + 1, q => ((near_meas a N q).mul_const _).add (meas_step (pays_meas a N d (4 * q)) _)

lemma bends_pays {a : ℝ} (ha : 0 < a) (N : ℕ) : ∀ n m (q : ℝ≥0), 0 < q → n ≤ N → lose a n (bends a n m q) m q ≤ ENNReal.ofReal (2 * (a * q)) + pays a N n q m
  | 0, _, _, _, _ => by simp [lose]
  | n + 1, m, q, hq, hn => by
    have q0 : (0 : ℝ) < q := by exact_mod_cast hq
    rcases le_or_gt (((n + 1 : ℕ) : ℝ) * slope m q) a with h | h
    · rw [bends_ends _ h, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
      exact (ENNReal.ofReal_le_ofReal (at_rest hq _ h)).trans (le_add_of_nonneg_right zero_le)
    · have h' : a < N * slope m q := h.trans_le (mul_le_mul_of_nonneg_right (by exact_mod_cast hn) (slope_nonneg _ _))
      have e : lose a (n + 1) (bends a (n + 1) m q) m q = ENNReal.ofReal (a * ((3 * q : ℝ≥0) : ℝ) + cert m q⁻¹) + ∫⁻ y, lose a n (bends a n y (4 * q)) y (q + 3 * q) ∂gaussianReal m (moves q (3 * q)) := by
        rw [bends, ite_eq_left h]; rfl
      have c : cert m q⁻¹ ≤ 1 / √q := by
        have := cert_le m q⁻¹; rw [NNReal.coe_inv, Real.sqrt_inv] at this; rwa [one_div]
      rw [e, pays, near, Set.indicator_of_mem (by exact h'), one_mul, show q + 3 * q = 4 * q by ring]
      calc _ ≤ ENNReal.ofReal (3 * (a * q) + 1 / √q) + ∫⁻ y, (ENNReal.ofReal (2 * (a * (4 * q : ℝ≥0))) + pays a N n (4 * q) y) ∂gaussianReal m (moves q (3 * q)) :=
            add_le_add (ENNReal.ofReal_le_ofReal (by push_cast; linarith)) (lintegral_mono fun y => bends_pays ha N n y (4 * q) (by positivity) (by omega))
        _ = _ := by
            rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one, ← add_assoc, ← add_assoc, ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
            congr 2; push_cast; ring

/-- **How near the corner the rule asks**, `R ^ 3 = N / a`: only while what is known is below `R ^ 2`, and the square of the mean below six logs of `R` over its root, over what is known. -/
theorem asks_near {a R m : ℝ} {q : ℝ≥0} {N : ℕ} (ha : 0 < a) (hR : 0 < R) (hN : (N : ℝ) = a * R ^ 3) (hq : 0 < q) (h : a < N * slope m q) : √q < R ∧ q * m ^ 2 < 6 * Real.log (R / √q) := by
  have q0 : (0 : ℝ) < q := by exact_mod_cast hq
  set s := √(q : ℝ) with hs
  have s0 : 0 < s := Real.sqrt_pos.2 q0
  have ss : s ^ 2 = q := Real.sq_sqrt q0.le
  have e : slope m q = (s ^ 3)⁻¹ * ((√(2 * Real.pi))⁻¹ * Real.exp (-(q * m ^ 2 / 2))) := by
    rw [slope, gaussianPDFReal_def]; simp only [NNReal.coe_inv, zero_sub, neg_sq]
    rw [Real.sqrt_mul (by positivity), Real.sqrt_inv, ← hs, ← ss, show -m ^ 2 / (2 * (s ^ 2)⁻¹) = -(s ^ 2 * m ^ 2 / 2) by field_simp]
    have : 0 < √(2 * Real.pi) := by positivity
    field_simp
  have pi : (√(2 * Real.pi))⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (Real.one_le_sqrt.2 (by linarith [Real.pi_gt_three]))
  have k : Real.exp (q * m ^ 2 / 2) < (R / s) ^ 3 := by
    rw [hN, e, mul_assoc, lt_mul_iff_one_lt_right ha] at h
    have h2 : (1 : ℝ) < (R / s) ^ 3 * (Real.exp (q * m ^ 2 / 2))⁻¹ := by
      refine h.trans_le ?_
      have := mul_le_of_le_one_left (inv_pos.2 (Real.exp_pos (q * m ^ 2 / 2))).le pi
      rw [Real.exp_neg, div_pow]
      calc _ ≤ R ^ 3 * ((s ^ 3)⁻¹ * (Real.exp (q * m ^ 2 / 2))⁻¹) := by gcongr
        _ = _ := by rw [div_eq_mul_inv (R ^ 3), mul_assoc]
    rwa [← div_eq_mul_inv, one_lt_div (Real.exp_pos _)] at h2
  have o : 1 < R / s := by
    by_contra o
    have := pow_le_one₀ (n := 3) (by positivity) (not_lt.1 o)
    linarith [Real.one_le_exp (show 0 ≤ q * m ^ 2 / 2 by positivity)]
  refine ⟨(one_lt_div s0).1 o, ?_⟩
  have := (Real.lt_log_iff_exp_lt (by positivity)).2 k
  rw [Real.log_pow] at this; push_cast at this; linarith

/-- How far the mean has moved, squared and in the mean, when `q` is known and `p` was. -/
noncomputable def since (p q : ℝ≥0) : ℝ≥0 := p⁻¹ - q⁻¹

lemma since_moves {p q : ℝ≥0} (hp : 0 < p) (h : p ≤ q) (t : ℝ≥0) : since p q + moves q t = since p (q + t) := by
  have h1 : (q + t)⁻¹ ≤ q⁻¹ := inv_anti₀ (hp.trans_le h) (le_add_of_nonneg_right zero_le)
  have h2 : q⁻¹ ≤ p⁻¹ := inv_anti₀ hp h
  ext; rw [NNReal.coe_add, since, since, moves, NNReal.coe_sub h2, NNReal.coe_sub h1, NNReal.coe_sub (h1.trans h2)]; ring

lemma near_seldom {a R : ℝ} {p q : ℝ≥0} {N : ℕ} (ha : 0 < a) (hR : 0 < R) (hN : (N : ℝ) = a * R ^ 3) (hp : 0 < p) (hq : 4 * p ≤ q) :
    ∫⁻ y, near a N q y ∂gaussianReal 0 (since p q) ≤ ENNReal.ofReal (√p * √(6 * (R / √q) / q)) := by
  have p0 : (0 : ℝ) < p := by exact_mod_cast hp
  have hq' : 4 * (p : ℝ) ≤ q := by exact_mod_cast hq
  have q0 : (0 : ℝ) < q := by linarith
  have qq : 0 < q := by exact_mod_cast q0
  have s0 : 0 < √(q : ℝ) := Real.sqrt_pos.2 q0
  set b := √(6 * (R / √q) / q) with hb
  have wl : 3 / 4 / (p : ℝ) ≤ since p q := by
    rw [since, NNReal.coe_sub (inv_anti₀ hp (le_trans (le_mul_of_one_le_left zero_le (by norm_num)) hq))]; push_cast
    have : (q : ℝ)⁻¹ ≤ (4 * (p : ℝ))⁻¹ := inv_anti₀ (by positivity) hq'
    rw [mul_inv] at this
    have e : 3 / 4 / (p : ℝ) = 3 / 4 * (p : ℝ)⁻¹ := div_eq_mul_inv _ _
    rw [e]; linarith
  have w0 : since p q ≠ 0 := fun h => by rw [h] at wl; exact absurd wl (not_le.2 (by simp; positivity))
  have pd : ∀ y, gaussianPDFReal 0 (since p q) y ≤ √p / 2 := fun y => by
    rw [gaussianPDFReal_def]; simp only
    have sp : 0 < √(p : ℝ) := Real.sqrt_pos.2 p0
    have h1 : 2 / √(p : ℝ) ≤ √(2 * Real.pi * since p q) := by
      refine Real.le_sqrt_of_sq_le ?_
      rw [div_pow, Real.sq_sqrt p0.le]
      calc (2 : ℝ) ^ 2 / p ≤ 2 * 3 * (3 / 4 / p) := by rw [← mul_div_assoc]; gcongr; norm_num
        _ ≤ _ := by gcongr; exact Real.pi_gt_three.le
    calc _ ≤ (√(2 * Real.pi * since p q))⁻¹ * 1 := by gcongr; exact Real.exp_le_one_iff.2 (div_nonpos_of_nonpos_of_nonneg (by nlinarith [sq_nonneg (y - 0)]) (by positivity))
      _ ≤ (2 / √(p : ℝ))⁻¹ := by rw [mul_one]; exact inv_anti₀ (by positivity) h1
      _ = _ := inv_div _ _
  have sub : ∀ y, near a N q y ≤ Set.indicator (Set.Icc (-b) b) (fun _ => 1) y := fun y => by
    refine Set.indicator_le_indicator_of_subset (s := {m | a < N * slope m q}) (t := Set.Icc (-b) b) (fun y hy => ?_) (fun _ => zero_le) y
    have h := (asks_near ha hR hN qq hy)
    have l : Real.log (R / √q) ≤ R / √q := by have := Real.log_le_sub_one_of_pos (div_pos hR s0); linarith
    refine abs_le.1 (Real.abs_le_sqrt ?_)
    rw [le_div_iff₀ q0]; linarith [h.2]
  refine (lintegral_mono sub).trans ?_
  rw [lintegral_indicator_const measurableSet_Icc, one_mul, gaussianReal_apply 0 w0]
  calc _ ≤ ∫⁻ _ in Set.Icc (-b) b, ENNReal.ofReal (√p / 2) := lintegral_mono fun y => ENNReal.ofReal_le_ofReal (pd y)
    _ = ENNReal.ofReal (√p / 2) * ENNReal.ofReal (b - -b) := by rw [setLIntegral_const, Real.volume_Icc]
    _ = _ := by rw [← ENNReal.ofReal_mul (by positivity)]; congr 1; ring

lemma near_none {a R : ℝ} {q : ℝ≥0} {N : ℕ} (ha : 0 < a) (hR : 0 < R) (hN : (N : ℝ) = a * R ^ 3) (hq : 0 < q) (h : R ≤ √q) (y) : near a N q y = 0 :=
  Set.indicator_of_notMem (fun hy => absurd (asks_near ha hR hN hq hy).1 (not_lt.2 h)) _

lemma pays_sum {a R : ℝ} {p : ℝ≥0} {N : ℕ} (ha : 0 < a) (hR : 0 < R) (hN : (N : ℝ) = a * R ^ 3) (hp : 0 < p) : ∀ n (q : ℝ≥0), 4 * p ≤ q →
    ∫⁻ y, pays a N n q y ∂gaussianReal 0 (since p q) ≤ ENNReal.ofReal (54 * a * √p * √R * max (√2 * √R - √√q) 0 + 2 / √q)
  | 0, q, _ => by simp [pays]
  | n + 1, q, hq => by
    have q0 : (0 : ℝ) < q := by
      have : (0 : ℝ) < p := by exact_mod_cast hp
      have : 4 * (p : ℝ) ≤ q := by exact_mod_cast hq
      linarith
    have qq : 0 < q := by exact_mod_cast q0
    have hq' : p ≤ q := le_trans (le_mul_of_one_le_left zero_le (by norm_num)) hq
    simp only [pays]
    rw [lintegral_add_left ((near_meas _ _ _).mul_const _), flow (pays_meas a N n _), since_moves hp hq', show q + 3 * q = 4 * q by ring]
    have ih := pays_sum ha hR hN hp n (4 * q) (hq.trans (le_mul_of_one_le_left zero_le (by norm_num)))
    set s := √(q : ℝ) with hs
    have s0 : 0 < s := Real.sqrt_pos.2 q0
    have ss : s ^ 2 = q := Real.sq_sqrt q0.le
    set h := √s with hh
    have h0 : 0 < h := Real.sqrt_pos.2 s0
    have h2 : h ^ 2 = s := Real.sq_sqrt s0.le
    set T := √R with hT
    have T0 : 0 < T := Real.sqrt_pos.2 hR
    have T2 : T ^ 2 = R := Real.sq_sqrt hR.le
    have s4 : √((4 * q : ℝ≥0) : ℝ) = 2 * s := by
      push_cast; rw [Real.sqrt_mul (by norm_num), show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    rw [s4, Real.sqrt_mul (by norm_num) s, ← hh] at ih
    have r2 : (1.4142 : ℝ) ≤ √2 := Real.le_sqrt_of_sq_le (by norm_num)
    set P := √(p : ℝ) with hP
    have P0 : 0 < P := Real.sqrt_pos.2 (by exact_mod_cast hp)
    rcases le_or_gt R s with hc | hc
    · simp_rw [near_none ha hR hN qq hc]
      simp only [zero_mul, lintegral_zero, zero_add]
      refine ih.trans (ENNReal.ofReal_le_ofReal ?_)
      have : √2 * T - √2 * h ≤ √2 * T - h := by nlinarith
      gcongr; linarith
    · have hT' : h < T := Real.sqrt_lt_sqrt s0.le hc
      have b : √(6 * (R / s) / q) = √6 * T / h ^ 3 := by
        rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
        have : √6 * √6 = (6 : ℝ) := Real.mul_self_sqrt (by norm_num)
        rw [← ss, ← h2, ← T2]; field_simp; nlinarith
      have r6 : √6 ≤ (2.4495 : ℝ) := Real.sqrt_le_iff.2 (by norm_num)
      have first : ∫⁻ y, near a N q y * ENNReal.ofReal (9 * (a * q) + 1 / s) ∂gaussianReal 0 (since p q) ≤ ENNReal.ofReal (9 * √6 * (a * P * T * h) + 1 / s) := by
        rw [lintegral_mul_const _ (near_meas _ _ _), ENNReal.ofReal_add (by positivity) (by positivity), mul_add, ENNReal.ofReal_add (p := 9 * √6 * (a * P * T * h)) (by positivity) (by positivity)]
        refine add_le_add ((mul_le_mul' (near_seldom ha hR hN hp hq) le_rfl).trans (le_of_eq ?_)) ?_
        · rw [← ENNReal.ofReal_mul (by positivity), b, ← hP, ← ss, ← h2]; congr 1; field_simp
        · refine mul_le_of_le_one_left zero_le ((lintegral_mono fun y => (Set.indicator_le_self' (fun _ _ => zero_le) y : near a N q y ≤ 1)).trans ?_)
          simp
      refine (add_le_add first ih).trans ?_
      have m1 : max (√2 * T - √2 * h) 0 = √2 * T - √2 * h := max_eq_left (by nlinarith)
      have m2 : max (√2 * T - h) 0 = √2 * T - h := max_eq_left (by nlinarith)
      rw [m1, m2, ← ENNReal.ofReal_add (by positivity) (add_nonneg (mul_nonneg (by positivity) (by nlinarith)) (by positivity))]
      refine ENNReal.ofReal_le_ofReal ?_
      have x0 : 0 < a * P * T * h := by positivity
      have e1 : 2 / (2 * s) + 1 / s = 2 / s := by field_simp; norm_num
      have e2 : 54 * a * P * T * (√2 * T - h) - 54 * a * P * T * (√2 * T - √2 * h) = 54 * (√2 - 1) * (a * P * T * h) := by ring
      nlinarith [mul_le_mul_of_nonneg_right (show 9 * √6 ≤ 54 * (√2 - 1) by linarith) x0.le]

/-- **What the rule loses from the mean 0**, the width `1 / √p`, no narrower than `1 / R`, and `N = a R ^ 3` episodes. At `p = a = 1` it is 88 third roots of the episodes, and 2, with no log. -/
theorem bends_loses {a R : ℝ} {p : ℝ≥0} {N : ℕ} (ha : 0 < a) (hR : 0 < R) (hN : (N : ℝ) = a * R ^ 3) (hp : 0 < p) (h : √p ≤ R) :
    lose a N (bends a N 0 p) 0 p ≤ ENNReal.ofReal (88 * (a * R * √p) + 2 / √p) := by
  have p0 : (0 : ℝ) < p := by exact_mod_cast hp
  refine (bends_pays ha N N 0 p hp le_rfl).trans ?_
  set P := √(p : ℝ) with hP
  have P0 : 0 < P := Real.sqrt_pos.2 p0
  have PP : P ^ 2 = p := Real.sq_sqrt p0.le
  have ap : a * p ≤ a * R * P := by rw [← PP]; nlinarith [mul_le_mul_of_nonneg_left h (mul_pos ha P0).le]
  have x0 : 0 < a * R * P := by positivity
  rcases N with _ | n
  · rw [pays, add_zero]; exact ENNReal.ofReal_le_ofReal (by have : 0 < 2 / P := by positivity
                                                            linarith)
  have T2 : √R ^ 2 = R := Real.sq_sqrt hR.le
  have T0 : 0 < √R := Real.sqrt_pos.2 hR
  have r2 : √2 ≤ (1.415 : ℝ) := Real.sqrt_le_iff.2 (by norm_num)
  have s4 : √((4 * p : ℝ≥0) : ℝ) = 2 * P := by
    push_cast; rw [Real.sqrt_mul (by norm_num), show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have rest := pays_sum ha hR hN hp n (4 * p) le_rfl
  have e : since p (4 * p) = moves p (3 * p) := by rw [since, moves, show p + 3 * p = 4 * p by ring]
  rw [e, s4, ← hP] at rest
  rw [pays]
  refine (add_le_add le_rfl (add_le_add (mul_le_mul' (Set.indicator_le_self' (fun _ _ => zero_le) _ : near a (n + 1) p 0 ≤ 1) le_rfl) rest)).trans ?_
  rw [one_mul, ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have m1 : max (√2 * √R - √(2 * P)) 0 ≤ √2 * √R := max_le (by linarith [Real.sqrt_nonneg (2 * P)]) (by positivity)
  have m2 : 54 * a * P * √R * max (√2 * √R - √(2 * P)) 0 ≤ 77 * (a * R * P) := by
    calc _ ≤ 54 * a * P * √R * (√2 * √R) := by gcongr
      _ = 54 * √2 * (a * √R ^ 2 * P) := by ring
      _ = 54 * √2 * (a * R * P) := by rw [T2]
      _ ≤ _ := by gcongr; linarith
  have e1 : 1 / P + 2 / (2 * P) = 2 / P := by field_simp; norm_num
  linarith


/-! ### Any agent, from a wide belief -/

lemma since_since {p q r : ℝ≥0} (hp : 0 < p) (h : p ≤ q) (h' : q ≤ r) : since p q + since q r = since p r := by
  have h1 : r⁻¹ ≤ q⁻¹ := inv_anti₀ (hp.trans_le h) h'
  have h2 : q⁻¹ ≤ p⁻¹ := inv_anti₀ hp h
  ext; rw [NNReal.coe_add, since, since, since, NNReal.coe_sub h2, NNReal.coe_sub h1, NNReal.coe_sub (h1.trans h2)]; ring

lemma told_le (m : ℝ) (u v : ℝ≥0) : ∫⁻ y, ENNReal.ofReal (cert y v) ∂gaussianReal m u ≤ ENNReal.ofReal (cert m (u + v)) := by
  have i : Integrable (fun y => cert y v) (gaussianReal m u) := (cert_int m u v).1.sub (int_abs m u)
  rw [← ofReal_integral_eq_lintegral_ofReal i (.of_forall fun y => cert_nonneg y v), told]
  exact ENNReal.ofReal_le_ofReal (by linarith [cert_nonneg m u])

lemma wide_go {a : ℝ} {r : ℝ≥0} (ha : 0 < a) (hr : 0 < r) {N : ℕ} (hN : (N : ℝ) = a * r ^ 3) : ∀ n ≤ N, ∀ (s : Plan n) (m : ℝ) (q : ℝ≥0), 0 < q → q ≤ r ^ 2 →
    ∫⁻ y, ENNReal.ofReal (1 / (30 * r) * n * (1 - 4 * r ^ 2 * y ^ 2)) ∂gaussianReal m (since q (r ^ 2)) ≤ lose a n s m q := by
  have r0 : (0 : ℝ) < r := by exact_mod_cast hr
  have rr : (0 : ℝ≥0) < r ^ 2 := by positivity
  have sr : √((r ^ 2 : ℝ≥0) : ℝ) = r := by push_cast; exact Real.sqrt_sq r0.le
  set e : ℝ := 1 / (30 * r) with he
  have e0 : 0 < e := by positivity
  have h1 : 30 * (e * √((r ^ 2 : ℝ≥0) : ℝ)) ≤ 1 := by rw [sr, he]; exact le_of_eq (by field_simp)
  have h2 : 8 * (e * N) ≤ a * ((r ^ 2 : ℝ≥0) : ℝ) := by
    rw [hN, he]; push_cast
    rw [show 8 * (1 / (30 * (r : ℝ)) * (a * r ^ 3)) = 8 / 30 * (a * r ^ 2) by field_simp]
    nlinarith [mul_pos ha (pow_pos r0 2)]
  intro n
  induction n with
  | zero => intro _ s m q _ _; simp
  | succ n ih =>
    intro hn s m q hq hqr
    obtain ⟨t, f⟩ := s
    have t0 : (0 : ℝ) ≤ t := t.2
    change _ ≤ ENNReal.ofReal (a * t + cert m q⁻¹) + ∫⁻ y, lose a n (f y) y (q + t) ∂gaussianReal m (moves q t)
    have back : since q (r ^ 2) + (r ^ 2)⁻¹ = q⁻¹ := tsub_add_cancel_of_le (inv_anti₀ hq hqr)
    have first : ∫⁻ y, ENNReal.ofReal (e * (1 - 4 * r ^ 2 * y ^ 2)) ∂gaussianReal m (since q (r ^ 2)) ≤ ENNReal.ofReal (cert m q⁻¹) := by
      rw [← back]
      refine le_trans (lintegral_mono fun y => ENNReal.ofReal_le_ofReal ?_) (told_le m _ _)
      rcases le_total (1 - 4 * (r : ℝ) ^ 2 * y ^ 2) 0 with h | h
      · exact (mul_nonpos_of_nonneg_of_nonpos e0.le h).trans (cert_nonneg _ _)
      · have w : √(((r ^ 2)⁻¹ : ℝ≥0) : ℝ) = 1 / r := by rw [NNReal.coe_inv, Real.sqrt_inv, sr, one_div]
        have b : |y| ≤ 9 / 16 * √(((r ^ 2)⁻¹ : ℝ≥0) : ℝ) := by
          rw [w, mul_one_div, le_div_iff₀ r0]
          refine abs_le_of_sq_le_sq' ?_ (by norm_num) |>.2
          rw [mul_pow, sq_abs]; nlinarith
        refine le_trans ?_ (cert_near (inv_pos.2 rr) b)
        rw [w]
        calc e * (1 - 4 * r ^ 2 * y ^ 2) ≤ e := mul_le_of_le_one_right e0.le (by nlinarith [mul_nonneg (pow_pos r0 2).le (sq_nonneg y)])
          _ ≤ _ := by rw [he, div_div]; exact one_div_le_one_div_of_le (by positivity) (by linarith)
    have second : ∫⁻ y, ENNReal.ofReal (e * n * (1 - 4 * r ^ 2 * y ^ 2)) ∂gaussianReal m (since q (r ^ 2)) ≤ ENNReal.ofReal (a * t) + ∫⁻ y, lose a n (f y) y (q + t) ∂gaussianReal m (moves q t) := by
      have qt : q ≤ q + t := le_add_of_nonneg_right zero_le
      have mv : moves q t = since q (q + t) := rfl
      rcases le_total (q + t) (r ^ 2) with h | h
      · refine le_trans ?_ (le_add_of_nonneg_left zero_le)
        refine le_trans (le_of_eq ?_) (lintegral_mono fun y => ih (by omega) (f y) y (q + t) (hq.trans_le qt) h)
        rw [flow (by fun_prop), mv, since_since hq qt h]
      · set A : ℝ := 4 * (((q + t : ℝ≥0) : ℝ) / ((r ^ 2 : ℝ≥0) : ℝ) - 1) with hA
        have low : ∫⁻ y, ENNReal.ofReal (e * n * (1 - 4 * ((r ^ 2 : ℝ≥0) : ℝ) * y ^ 2 - A)) ∂gaussianReal m (moves q t) ≤ ∫⁻ y, lose a n (f y) y (q + t) ∂gaussianReal m (moves q t) :=
          lintegral_mono fun y => floor_go ha rr e0.le h1 h2 n (by omega) (f y) y (q + t) h
        refine le_trans ?_ (add_le_add le_rfl low)
        rw [mv, ← since_since hq hqr h, ← flow (by fun_prop)]
        have c : ∫⁻ _, ENNReal.ofReal (a * t) ∂gaussianReal m (since q (r ^ 2)) = ENNReal.ofReal (a * t) := by simp
        rw [← c, ← lintegral_add_left measurable_const]
        refine lintegral_mono fun x => ?_
        have i1 := (int_sq x (since (r ^ 2) (q + t))).const_mul (4 * ((r ^ 2 : ℝ≥0) : ℝ))
        have i2 : Integrable (fun y : ℝ => 1 - 4 * ((r ^ 2 : ℝ≥0) : ℝ) * y ^ 2) (gaussianReal x (since (r ^ 2) (q + t))) := (integrable_const _).sub i1
        have i3 : Integrable (fun y : ℝ => e * n * (1 - 4 * ((r ^ 2 : ℝ≥0) : ℝ) * y ^ 2 - A)) (gaussianReal x (since (r ^ 2) (q + t))) := (i2.sub (integrable_const _)).const_mul _
        refine le_trans ?_ (add_le_add le_rfl (ofReal_le_lint i3))
        rw [integral_const_mul, integral_sub i2 (integrable_const _), integral_sub (integrable_const _) i1, integral_const_mul, second]
        simp only [integral_const, probReal_univ, one_smul]
        refine le_trans (ENNReal.ofReal_le_ofReal ?_) ENNReal.ofReal_add_le
        obtain ⟨d, hd⟩ : ∃ d, q + t = r ^ 2 + d := ⟨q + t - r ^ 2, (add_tsub_cancel_of_le h).symm⟩
        have dt : (d : ℝ) ≤ t := by
          have h3 : (q : ℝ) + t = r ^ 2 + d := by exact_mod_cast hd
          have h4 : (q : ℝ) ≤ r ^ 2 := by exact_mod_cast hqr
          linarith
        have v : (since (r ^ 2) (q + t) : ℝ) ≤ d / (r ^ 2) ^ 2 := by
          have := moves_le (t := d) rr (le_refl (r ^ 2)); rw [hd]; exact_mod_cast this
        have d0 : (0 : ℝ) ≤ d := d.2
        have hA' : A = 4 * (d / r ^ 2) := by rw [hA, hd]; push_cast; field_simp; ring
        have en : 8 * (e * n) ≤ a * r ^ 2 := by
          refine le_trans ?_ (h2.trans_eq (by push_cast; rfl))
          have : (n : ℝ) ≤ N := by exact_mod_cast (Nat.le_succ n).trans hn
          gcongr
        have k1 : 4 * (r : ℝ) ^ 2 * since (r ^ 2) (q + t) ≤ 4 * (d / r ^ 2) := by
          calc 4 * (r : ℝ) ^ 2 * since (r ^ 2) (q + t) ≤ 4 * r ^ 2 * (d / (r ^ 2) ^ 2) := by gcongr
            _ = _ := by field_simp
        have k2 : 8 * (e * n) * (d / r ^ 2) ≤ a * t := by
          calc 8 * (e * n) * (d / r ^ 2) ≤ a * r ^ 2 * (d / r ^ 2) := by gcongr
            _ = a * d := by field_simp
            _ ≤ _ := by gcongr
        have k3 : (0 : ℝ) ≤ e * n := by positivity
        rw [hA']; push_cast at k1 ⊢; nlinarith [mul_le_mul_of_nonneg_left k1 k3]
    calc _ ≤ ∫⁻ y, (ENNReal.ofReal (e * (1 - 4 * r ^ 2 * y ^ 2)) + ENNReal.ofReal (e * n * (1 - 4 * r ^ 2 * y ^ 2))) ∂gaussianReal m (since q (r ^ 2)) :=
          lintegral_mono fun y => le_trans (le_of_eq (by congr 1; push_cast; ring)) ENNReal.ofReal_add_le
      _ = _ := lintegral_add_left (by fun_prop) _
      _ ≤ ENNReal.ofReal (cert m q⁻¹) + (ENNReal.ofReal (a * t) + _) := add_le_add first second
      _ = _ := by rw [ENNReal.ofReal_add (by positivity) (cert_nonneg _ _), ← add_assoc, add_comm (ENNReal.ofReal (cert m q⁻¹))]

/-- **What any agent loses from the mean 0**, the width `1 / √p`, no narrower than `1 / r`, and `N = a r ^ 3` episodes: the chance that it is near the corner, by what is lost there. -/
theorem wide {a : ℝ} {p r : ℝ≥0} (ha : 0 < a) (hp : 0 < p) (hr : 0 < r) {N : ℕ} (hN : (N : ℝ) = a * r ^ 3) (h : p ≤ r ^ 2) (s : Plan N) :
    ENNReal.ofReal (a * r * √p / 250) ≤ lose a N s 0 p := by
  have r0 : (0 : ℝ) < r := by exact_mod_cast hr
  have p0 : (0 : ℝ) < p := by exact_mod_cast hp
  have h' : (p : ℝ) ≤ r ^ 2 := by exact_mod_cast h
  set P := √(p : ℝ) with hP
  have P0 : 0 < P := Real.sqrt_pos.2 p0
  have PP : P ^ 2 = p := Real.sq_sqrt p0.le
  have Pr : P ≤ r := Real.sqrt_le_iff.2 ⟨r0.le, h'⟩
  rcases le_or_gt (4 * (p : ℝ)) (3 * r ^ 2) with hc | hc
  · refine le_trans ?_ (wide_go ha hr hN N le_rfl s 0 p hp h)
    set v := since p (r ^ 2) with hv
    have ve : (v : ℝ) = 1 / p - 1 / r ^ 2 := by rw [hv, since, NNReal.coe_sub (inv_anti₀ hp h)]; push_cast; rw [one_div, one_div]
    have x0 : (0 : ℝ) < 1 / r ^ 2 := by positivity
    have v1 : (v : ℝ) ≤ 1 / p := by linarith
    have v2 : 1 / (3 * (r : ℝ) ^ 2) ≤ v := by
      have : 4 / (3 * (r : ℝ) ^ 2) ≤ 1 / p := by rw [div_le_div_iff₀ (by positivity) p0]; linarith
      have e : 4 / (3 * (r : ℝ) ^ 2) = 1 / (3 * r ^ 2) + 1 / r ^ 2 := by field_simp; norm_num
      linarith
    have v0 : (0 : ℝ) < v := lt_of_lt_of_le (by positivity) v2
    have vn : v ≠ 0 := by intro h; rw [h] at v0; simp at v0
    set b : ℝ := 1 / (4 * r) with hb
    have b0 : 0 < b := by positivity
    have bb : 4 * (r : ℝ) ^ 2 * b ^ 2 = 1 / 4 := by rw [hb]; field_simp
    have pd : ∀ y ∈ Set.Icc (-b) b, 36 / 100 * P ≤ gaussianPDFReal 0 v y := fun y hy => by
      have yb : y ^ 2 ≤ b ^ 2 := by rw [← sq_abs y]; exact pow_le_pow_left₀ (abs_nonneg _) (abs_le.2 hy) 2
      rw [gaussianPDFReal_def]; simp only [sub_zero]
      have e1 : (29 : ℝ) / 32 ≤ Real.exp (-y ^ 2 / (2 * v)) := by
        refine le_trans ?_ (Real.add_one_le_exp _)
        have : y ^ 2 / (2 * v) ≤ 3 / 32 := by
          rw [div_le_iff₀ (by positivity)]
          have : b ^ 2 = 3 / 16 * (1 / (3 * r ^ 2)) := by rw [hb]; field_simp; norm_num
          linarith
        rw [neg_div]; linarith
      have e2 : √(2 * Real.pi * v) ≤ 251 / 100 / P := by
        refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
        rw [div_pow, PP]
        calc 2 * Real.pi * v ≤ 2 * 3.15 * (1 / p) := by gcongr; exact Real.pi_lt_d2.le
          _ ≤ _ := by rw [mul_one_div]; gcongr; norm_num
      calc 36 / 100 * P ≤ (251 / 100 / P)⁻¹ * (29 / 32) := by rw [inv_div, div_eq_mul_inv P]; norm_num; linarith
        _ ≤ _ := by gcongr
    have eN : 1 / (30 * (r : ℝ)) * N = a * r ^ 2 / 30 := by rw [hN]; field_simp
    rw [eN]
    calc ENNReal.ofReal (a * r * P / 250) ≤ ENNReal.ofReal (3 / 4 * (a * r ^ 2 / 30)) * (ENNReal.ofReal (36 / 100 * P) * ENNReal.ofReal (b - -b)) := by
          rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity)]
          refine ENNReal.ofReal_le_ofReal ?_
          have : 3 / 4 * (a * r ^ 2 / 30) * (36 / 100 * P * (b - -b)) = 45 / 10000 * (a * r * P) := by rw [hb]; field_simp; norm_num
          rw [this]; have : 0 < a * r * P := by positivity
          linarith
      _ ≤ ENNReal.ofReal (3 / 4 * (a * r ^ 2 / 30)) * gaussianReal 0 v (Set.Icc (-b) b) := by
          refine mul_le_mul' le_rfl ?_
          rw [gaussianReal_apply 0 vn, ← Real.volume_Icc, ← setLIntegral_const]
          exact setLIntegral_mono (measurable_gaussianPDF 0 v) fun y hy => ENNReal.ofReal_le_ofReal (pd y hy)
      _ = ∫⁻ y, (Set.Icc (-b) b).indicator (fun _ => ENNReal.ofReal (3 / 4 * (a * r ^ 2 / 30))) y ∂gaussianReal 0 v := (lintegral_indicator_const measurableSet_Icc _).symm
      _ ≤ _ := lintegral_mono fun y => by
          by_cases hy : y ∈ Set.Icc (-b) b
          · rw [Set.indicator_of_mem hy]; refine ENNReal.ofReal_le_ofReal ?_
            have yb : y ^ 2 ≤ b ^ 2 := by rw [← sq_abs y]; exact pow_le_pow_left₀ (abs_nonneg _) (abs_le.2 hy) 2
            rw [mul_comm]; gcongr; nlinarith [mul_le_mul_of_nonneg_left yb (by positivity : 0 ≤ 4 * (r : ℝ) ^ 2)]
          · rw [Set.indicator_of_notMem hy]; exact zero_le
  · refine le_trans (ENNReal.ofReal_le_ofReal ?_) (any_agent ha hp N s)
    have aP : a * r * P ≤ a * r ^ 2 := by nlinarith [mul_le_mul_of_nonneg_left Pr (mul_pos ha r0).le]
    refine le_min ?_ ?_
    · rw [← hP, le_div_iff₀ (by positivity), hN]
      have : a * r * P / 250 * (30 * P) ≤ a * r ^ 2 / 250 * (30 * r) := by gcongr
      refine this.trans ?_
      have : 0 < a * (r : ℝ) ^ 3 := by positivity
      nlinarith
    · nlinarith [mul_pos ha (pow_pos r0 2)]

/-- **The rule loses within a constant of any agent**, from the mean 0: whatever the width, the price and the number of episodes. The constant is far too great. Computed, and with small asks, the worst mean is 1.75. -/
theorem within {a : ℝ} {p : ℝ≥0} (ha : 0 < a) (hp : 0 < p) (N : ℕ) (s : Plan N) : lose a N (bends a N 0 p) 0 p ≤ 22003 * lose a N s 0 p := by
  rcases N with _ | n
  · simp [lose]
  have p0 : (0 : ℝ) < p := by exact_mod_cast hp
  set P := √(p : ℝ) with hP
  have P0 : 0 < P := Real.sqrt_pos.2 p0
  have PP : P ^ 2 = p := Real.sq_sqrt p0.le
  have N0 : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by positivity
  obtain ⟨r, hr, hN⟩ : ∃ r : ℝ≥0, 0 < r ∧ ((n + 1 : ℕ) : ℝ) = a * r ^ 3 := by
    have x0 : 0 < ((n + 1 : ℕ) : ℝ) / a := by positivity
    refine ⟨⟨(((n + 1 : ℕ) : ℝ) / a) ^ ((3 : ℕ) : ℝ)⁻¹, by positivity⟩, Real.rpow_pos_of_pos x0 _, ?_⟩
    change _ = a * ((((n + 1 : ℕ) : ℝ) / a) ^ ((3 : ℕ) : ℝ)⁻¹) ^ 3
    rw [Real.rpow_inv_natCast_pow x0.le (by norm_num)]; field_simp
  have r0 : (0 : ℝ) < r := by exact_mod_cast hr
  have nat : ∀ (c : ℕ) (x : ℝ), 0 ≤ x → ENNReal.ofReal (c * x) = c * ENNReal.ofReal x := fun c x _ => by rw [ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
  rcases le_or_gt P r with h | h
  · have h' : p ≤ r ^ 2 := by rw [← NNReal.coe_le_coe]; push_cast; rw [← PP]; exact pow_le_pow_left₀ P0.le h 2
    have one : ENNReal.ofReal (3 / 4 / P) ≤ lose a (n + 1) s 0 p := by
      obtain ⟨t, f⟩ := s
      change _ ≤ ENNReal.ofReal (a * t + cert 0 p⁻¹) + _
      refine le_trans (ENNReal.ofReal_le_ofReal ?_) (le_add_of_nonneg_right zero_le)
      have c : cert 0 p⁻¹ = K / P := by rw [cert, scale, NNReal.coe_inv, Real.sqrt_inv]; simp [hP, div_eq_mul_inv]
      have : 3 / 4 / P ≤ K / P := by gcongr; exact K_low
      have : 0 ≤ a * (t : ℝ) := mul_nonneg ha.le t.2
      linarith
    refine (bends_loses ha r0 hN hp h).trans ?_
    calc _ ≤ ENNReal.ofReal ((22000 : ℕ) * (a * r * P / 250) + (3 : ℕ) * (3 / 4 / P)) := by
          refine ENNReal.ofReal_le_ofReal ?_
          have : 2 / P ≤ (3 : ℕ) * (3 / 4 / P) := by rw [← mul_div_assoc]; gcongr; norm_num
          push_cast at this ⊢; linarith
      _ = (22000 : ℕ) * ENNReal.ofReal (a * r * P / 250) + (3 : ℕ) * ENNReal.ofReal (3 / 4 / P) := by
          rw [ENNReal.ofReal_add (by positivity) (by positivity), nat _ _ (by positivity), nat _ _ (by positivity)]
      _ ≤ (22000 : ℕ) * lose a (n + 1) s 0 p + (3 : ℕ) * lose a (n + 1) s 0 p := add_le_add (mul_le_mul' le_rfl (wide ha hp hr hN h' s)) (mul_le_mul' le_rfl one)
      _ = _ := by rw [← add_mul]; norm_num
  · have still : ((n + 1 : ℕ) : ℝ) * slope 0 p ≤ a := not_lt.1 fun hy => absurd (asks_near ha r0 hN hp hy).1 (not_lt.2 h.le)
    rw [bends_ends _ still, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
    have c := cert_le 0 p⁻¹; rw [NNReal.coe_inv, Real.sqrt_inv, ← hP] at c
    calc _ ≤ ENNReal.ofReal ((30 : ℕ) * (((n + 1 : ℕ) : ℝ) / (30 * P))) := by
          refine ENNReal.ofReal_le_ofReal ((mul_le_mul_of_nonneg_left c N0.le).trans (le_of_eq ?_)); push_cast; field_simp
      _ = (30 : ℕ) * ENNReal.ofReal (((n + 1 : ℕ) : ℝ) / (30 * P)) := nat _ _ (by positivity)
      _ ≤ (22003 : ℕ) * lose a (n + 1) s 0 p := by
          refine mul_le_mul' (by exact_mod_cast (by norm_num : 30 ≤ 22003)) (le_trans (ENNReal.ofReal_le_ofReal (le_min le_rfl ?_)) (any_agent ha hp (n + 1) s))
          rw [div_le_iff₀ (by positivity), hN, ← PP]
          have : (r : ℝ) ^ 3 ≤ P ^ 3 := pow_le_pow_left₀ r0.le h.le 3
          nlinarith [mul_le_mul_of_nonneg_left this ha.le, mul_pos ha (pow_pos P0 3)]
      _ = _ := by norm_num

/-! ### Many ways -/

lemma top_form (m c : ℝ) (w : ℝ≥0) : ∫ v, max v c ∂gaussianReal m w = (m + c) / 2 + (cert (m - c) w + |m - c|) / 2 := by
  have i := int_id m w
  have i1 : Integrable (fun v => (v + c) / 2) (gaussianReal m w) := (i.add (integrable_const c)).div_const 2
  have i2 : Integrable (fun v => |v - c| / 2) (gaussianReal m w) := (i.sub (integrable_const c)).abs.div_const 2
  have sh : ∫ v, |v - c| ∂gaussianReal m w = ∫ y, |y| ∂gaussianReal (m - c) w := by
    rw [← gaussianReal_map_sub_const c, integral_map (by fun_prop) (by fun_prop)]
  simp_rw [two_lines]
  rw [integral_add i1 i2, integral_div, integral_div, integral_add i (integrable_const c), sh, integral_id_gaussianReal, cert]; simp

/-- **Many ways are, for each, one corner**: where the best of the others lies. `ν` is any belief about that best. -/
theorem many_ways {ν : Measure ℝ} [IsProbabilityMeasure ν] (hν : Integrable (fun c => c) ν) (m : ℝ) {w : ℝ} (hw : 0 < w) :
    HasDerivAt (fun w : ℝ => ∫ c, ∫ v, max v c ∂gaussianReal m w.toNNReal ∂ν) (∫ c, 1 / 2 * gaussianPDFReal m w.toNNReal c ∂ν) w := by
  have ms : ∀ u : ℝ≥0, AEStronglyMeasurable (fun c => ∫ v, max v c ∂gaussianReal m u) ν := fun u => by
    simp_rw [top_form]
    exact ((measurable_const.add measurable_id).div_const 2 |>.add ((((cert_meas u).comp (measurable_const.sub measurable_id)).add (by fun_prop)).div_const 2)).aestronglyMeasurable
  have i0 : Integrable (fun c => m - c) ν := (integrable_const m).sub hν
  have i1 : Integrable (fun c => ∫ v, max v c ∂gaussianReal m w.toNNReal) ν := by
    have g : Integrable (fun c => (|m| + |c|) + (√(w.toNNReal : ℝ) + |m - c|)) ν := ((integrable_const _).add hν.abs).add ((integrable_const _).add i0.abs)
    refine g.mono' (ms _) (.of_forall fun c => ?_)
    have h1 := cert_nonneg (m - c) w.toNNReal; have h2 := cert_le (m - c) w.toNNReal
    rw [Real.norm_eq_abs, top_form]
    have h3 := neg_abs_le m; have h4 := neg_abs_le c; have h5 := le_abs_self m; have h6 := le_abs_self c; have h7 := abs_nonneg (m - c)
    exact abs_le.2 ⟨by linarith, by linarith⟩
  have k := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := ν) (F := fun (w : ℝ) c => ∫ v, max v c ∂gaussianReal m w.toNNReal) (F' := fun (w : ℝ) c => 1 / 2 * gaussianPDFReal m w.toNNReal c) (x₀ := w) (s := Set.Ioi (w / 2)) (bound := fun _ => (√(2 * Real.pi * (w / 2)))⁻¹)
    (Ioi_mem_nhds (by linarith)) (.of_forall fun u => ms _) i1 (((measurable_gaussianPDFReal m _).const_mul _).aestronglyMeasurable) (.of_forall fun c u hu => ?_) (integrable_const _) (.of_forall fun c u hu => ?_)
  · exact k.2
  · have u0 : w / 2 < u := hu
    have q := gaussianPDFReal_nonneg m u.toNNReal c
    rw [Real.norm_of_nonneg (by positivity)]
    have : gaussianPDFReal m u.toNNReal c ≤ (√(2 * Real.pi * (w / 2)))⁻¹ := by
      rw [gaussianPDFReal_def]; simp only [Real.coe_toNNReal u (by linarith)]
      calc _ ≤ (√(2 * Real.pi * (w / 2)))⁻¹ * 1 := by
            gcongr
            exact Real.exp_le_one_iff.2 (div_nonpos_of_nonpos_of_nonneg (by nlinarith [sq_nonneg (c - m)]) (by linarith))
        _ = _ := mul_one _
    linarith
  · have u0 : 0 < u := lt_trans (by linarith) (show w / 2 < u from hu)
    have b := bend (ι := Unit) (c / 2) (1 / 2) 0 m (fun _ => 1) (fun _ => c) u0
    simp only [univ_unique, sum_singleton, one_mul, zero_add] at b
    convert b using 1
    ext w; congr 1; ext v; rw [two_lines]; ring

/-- **A poor way is dropped early.** If the best of the others is surely at least `g` above the mean of this way, the rule asks of this way only while what is known of it is below six logs over `g ^ 2`. -/
theorem poor_way {ν : Measure ℝ} [IsProbabilityMeasure ν] {a R m g : ℝ} {q : ℝ≥0} {N : ℕ} (ha : 0 < a) (hR : 0 < R) (hN : (N : ℝ) = a * R ^ 3) (hq : 0 < q) (hg : 0 ≤ g) (far : ∀ᵐ c ∂ν, m + g ≤ c)
    (h : a < N * (((q⁻¹ : ℝ≥0) : ℝ) ^ 2 * ∫ c, 1 / 2 * gaussianPDFReal m q⁻¹ c ∂ν)) : √q < R ∧ q * g ^ 2 < 6 * Real.log (R / √q) := by
  refine asks_near ha hR hN hq (h.trans_le (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)))
  refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
  have le : ∀ᵐ c ∂ν, 1 / 2 * gaussianPDFReal m q⁻¹ c ≤ gaussianPDFReal g q⁻¹ 0 := far.mono fun c hc => by
    have q0 := gaussianPDFReal_nonneg m q⁻¹ c
    refine (show _ ≤ gaussianPDFReal m q⁻¹ c by linarith).trans ?_
    rw [gaussianPDFReal_def, gaussianPDFReal_def]; simp only
    have : (0 - g) ^ 2 ≤ (c - m) ^ 2 := by nlinarith
    gcongr
  have := integral_mono_of_nonneg (.of_forall fun c => mul_nonneg (by norm_num) (gaussianPDFReal_nonneg m q⁻¹ c)) (integrable_const (gaussianPDFReal g q⁻¹ 0)) le
  simpa using this

/-! ### Where living shows -/

/-- **Counted ahead**: an ask now helps the `l`th episode from now by the square of what is then left to be told, over what is known now: all `n` of them come to `n / (p (p + n f))`, in place of the `n / p ^ 2` of the first sight. -/
theorem ahead {p f : ℝ} (hp : 0 < p) (hf : 0 ≤ f) (n : ℕ) :
    ∑ l ∈ range n, 1 / (p + (l + 1) * f) ^ 2 ≤ n / (p * (p + n * f)) ∧ n / (p * (p + n * f)) ≤ ∑ l ∈ range n, 1 / (p + l * f) ^ 2 := by
  have e : ∑ l ∈ range n, 1 / ((p + l * f) * (p + (l + 1) * f)) = n / (p * (p + n * f)) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ, ih]; push_cast
      have : 0 < p + n * f := by positivity
      have : 0 < p + (n + 1) * f := by positivity
      field_simp; ring
  rw [← e]
  constructor <;> refine sum_le_sum fun l _ => ?_
  all_goals
    have h1 : 0 < p + l * f := by positivity
    have h2 : p + l * f ≤ p + (l + 1) * f := by nlinarith
    exact one_div_le_one_div_of_le (by positivity) (by rw [sq]; gcongr)

end Bend
end Bamdp

#print axioms Bamdp.Bend.cert_density
#print axioms Bamdp.Bend.corner_bend
#print axioms Bamdp.Bend.bend
#print axioms Bamdp.Bend.told
#print axioms Bamdp.Bend.little
#print axioms Bamdp.Bend.at_rest
#print axioms Bamdp.Bend.asks_near
#print axioms Bamdp.Bend.bends_loses
#print axioms Bamdp.Bend.wide
#print axioms Bamdp.Bend.within
#print axioms Bamdp.Bend.many_ways
#print axioms Bamdp.Bend.poor_way
#print axioms Bamdp.Bend.ahead
