import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Tactic

/-!
# Slope and bend of one value over the memory, for Gaussian acts

Items 264, 276 and 277 of REGRET_LINE.md for one act with Gaussian luck of variance `v`. The memory moves along a line,
`t` its place there. `m t` is the mean act, `W a t` the pay now plus the value at the memory written when the raw act is `a`;
the raw act and the row are held fixed, so `W` changes with `t` through the write alone. `W₁`, `W₂` are its two slopes along
the line: by the chain rule `W₁ = p'[d]` and `W₂ = -K'[d,d] + p'[f'']`, for a memory of any size.
The world is held fixed while the memory is moved: this is not the forecast of pay fitted on lived rows, where the memory
carries news of the world (see `Honest`, Neon's break).
All bounds are asked only near the point. One turn is treated; the tie over turns is that `W` holds the next value.
-/

namespace GaussianWay
open MeasureTheory ProbabilityTheory Real Filter
open scoped NNReal Topology
noncomputable section

variable {v : ℝ≥0} {m m₁ m₂ : ℝ → ℝ} {t₀ ε M : ℝ}

/-- Score of the raw act `a` along the line. -/
def score (v : ℝ≥0) (m m₁ : ℝ → ℝ) (a t : ℝ) : ℝ := (a - m t) * m₁ t / v

theorem pdf_slope (hv : v ≠ 0) {t : ℝ} (h : HasDerivAt m (m₁ t) t) (a : ℝ) :
    HasDerivAt (fun t => gaussianPDFReal (m t) v a) (gaussianPDFReal (m t) v a * score v m m₁ a t) t := by
  have hv' : (v : ℝ) ≠ 0 := by exact_mod_cast hv
  simp only [gaussianPDFReal]
  have h1 := ((((h.const_sub a).fun_pow 2).fun_neg.div_const (2 * (v : ℝ))).exp).const_mul (√(2 * π * v))⁻¹
  refine h1.congr_deriv ?_
  unfold score; push_cast; field_simp

/-- Near a point the density is under one fixed bell. -/
theorem pdf_le (hv : v ≠ 0) {x : ℝ} (hx : |x| ≤ M) (a : ℝ) :
    gaussianPDFReal x v a ≤ (√(2 * π * v))⁻¹ * exp (M ^ 2 / (2 * v)) * exp (-(1 / (4 * v)) * a ^ 2) := by
  have hv' : (0 : ℝ) < v := by exact_mod_cast pos_iff_ne_zero.mpr hv
  rw [gaussianPDFReal, mul_assoc (√(2 * π * v))⁻¹, ← exp_add]
  refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (by positivity)
  have h1 : x ^ 2 ≤ M ^ 2 := sq_le_sq' (abs_le.mp hx).1 (abs_le.mp hx).2
  have h2 : M ^ 2 / (2 * v) + -(1 / (4 * v)) * a ^ 2 - -(a - x) ^ 2 / (2 * v)
      = ((a - 2 * x) ^ 2 + 2 * (M ^ 2 - x ^ 2)) / (4 * v) := by field_simp; ring
  have h3 : 0 ≤ ((a - 2 * x) ^ 2 + 2 * (M ^ 2 - x ^ 2)) / (4 * (v : ℝ)) :=
    div_nonneg (by nlinarith [sq_nonneg (a - 2 * x)]) (by positivity)
  linarith

/-- Slope of a Gaussian mean whose inside also moves. `g` bounds the inside and its slope near the point. -/
theorem slope_general (hv : v ≠ 0) (hε : 0 < ε) {G G₁ : ℝ → ℝ → ℝ} {g : ℝ → ℝ}
    (hm : ∀ t ∈ Metric.ball t₀ ε, HasDerivAt m (m₁ t) t)
    (bm : ∀ t ∈ Metric.ball t₀ ε, |m t| ≤ M) (bm₁ : ∀ t ∈ Metric.ball t₀ ε, |m₁ t| ≤ M)
    (hG : ∀ a, ∀ t ∈ Metric.ball t₀ ε, HasDerivAt (G a) (G₁ a t) t)
    (bG : ∀ a, ∀ t ∈ Metric.ball t₀ ε, |G a t| ≤ g a) (bG₁ : ∀ a, ∀ t ∈ Metric.ball t₀ ε, |G₁ a t| ≤ g a)
    (mG : ∀ t ∈ Metric.ball t₀ ε, Measurable fun a => G a t) (mG₁ : Measurable fun a => G₁ a t₀)
    (hg : Integrable fun a => (1 + |a|) * g a * exp (-(1 / (4 * v)) * a ^ 2)) :
    HasDerivAt (fun t => ∫ a, gaussianPDFReal (m t) v a * G a t)
      (∫ a, gaussianPDFReal (m t₀) v a * (score v m m₁ a t₀ * G a t₀ + G₁ a t₀)) t₀ := by
  have hv' : (0 : ℝ) < v := by exact_mod_cast pos_iff_ne_zero.mpr hv
  have h0 : t₀ ∈ Metric.ball t₀ ε := Metric.mem_ball_self hε
  have M0 : 0 ≤ M := (abs_nonneg _).trans (bm t₀ h0)
  have g0 a : 0 ≤ g a := (abs_nonneg _).trans (bG a t₀ h0)
  set C := (√(2 * π * v))⁻¹ * exp (M ^ 2 / (2 * v)) with hC
  have C0 : 0 ≤ C := by positivity
  have bs a t (ht : t ∈ Metric.ball t₀ ε) : |score v m m₁ a t| ≤ (1 + |a|) * ((1 + M) * M / v) := by
    unfold score
    rw [abs_div, abs_mul, abs_of_pos hv', mul_div_assoc', div_le_div_iff_of_pos_right hv', ← mul_assoc]
    refine mul_le_mul ?_ (bm₁ t ht) (abs_nonneg _) (by positivity)
    have := (abs_sub a (m t)).trans (add_le_add_right (bm t ht) _)
    nlinarith [abs_nonneg a]
  have mpdf t : Measurable fun a => gaussianPDFReal (m t) v a := measurable_gaussianPDFReal _ _
  have key := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (x₀ := t₀)
    (F := fun t a => gaussianPDFReal (m t) v a * G a t)
    (F' := fun t a => gaussianPDFReal (m t) v a * (score v m m₁ a t * G a t + G₁ a t))
    (bound := fun a => C * ((1 + M) * M / v + 1) * ((1 + |a|) * g a * exp (-(1 / (4 * v)) * a ^ 2)))
    (Metric.ball_mem_nhds t₀ hε)
    (eventually_of_mem (Metric.ball_mem_nhds t₀ hε) fun t ht => ((mpdf t).mul (mG t ht)).aestronglyMeasurable)
    ?_ ?_ ?_ (hg.const_mul _) ?_
  · exact key.2
  · refine (hg.const_mul C).mono' ((mpdf t₀).mul (mG t₀ h0)).aestronglyMeasurable (ae_of_all _ fun a => ?_)
    rw [norm_mul, norm_eq_abs, norm_eq_abs, abs_of_nonneg (gaussianPDFReal_nonneg _ _ _)]
    calc _ ≤ C * exp (-(1 / (4 * v)) * a ^ 2) * ((1 + |a|) * g a) :=
          mul_le_mul (pdf_le hv (bm t₀ h0) a)
            ((bG a t₀ h0).trans (le_mul_of_one_le_left (g0 a) (by linarith [abs_nonneg a])))
            (abs_nonneg _) (by positivity)
      _ = _ := by ring
  · have ms : Measurable fun a => score v m m₁ a t₀ := by unfold score; fun_prop
    exact ((mpdf t₀).mul ((ms.mul (mG t₀ h0)).add mG₁)).aestronglyMeasurable
  · refine ae_of_all _ fun a t ht => ?_
    rw [norm_mul, norm_eq_abs, norm_eq_abs, abs_of_nonneg (gaussianPDFReal_nonneg _ _ _)]
    have h1 : |score v m m₁ a t * G a t + G₁ a t| ≤ ((1 + M) * M / v + 1) * ((1 + |a|) * g a) := by
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul]
      have h2 := mul_le_mul (bs a t ht) (bG a t ht) (abs_nonneg _) (by positivity)
      have h3 := (bG₁ a t ht).trans (le_mul_of_one_le_left (g0 a) (by linarith [abs_nonneg a] : 1 ≤ 1 + |a|))
      linarith
    have hc : 0 ≤ (1 + M) * M / (v : ℝ) + 1 := by positivity
    calc _ ≤ C * exp (-(1 / (4 * v)) * a ^ 2) * (((1 + M) * M / v + 1) * ((1 + |a|) * g a)) :=
          mul_le_mul (pdf_le hv (bm t ht) a) h1 (abs_nonneg _) (by positivity)
      _ = _ := by ring
  · refine ae_of_all _ fun a t ht => ?_
    exact ((pdf_slope hv (hm t ht) a).fun_mul (hG a t ht)).congr_deriv (by ring)

theorem bell_moment (hv : v ≠ 0) (c : ℝ) :
    Integrable fun a : ℝ => (1 + |a|) * (c * (1 + |a|)) * exp (-(1 / (4 * v)) * a ^ 2) := by
  have hv' : (0 : ℝ) < v := by exact_mod_cast pos_iff_ne_zero.mpr hv
  have hb : 0 < 1 / (4 * (v : ℝ)) := by positivity
  have h0 := integrable_exp_neg_mul_sq hb
  have h2 := integrable_rpow_mul_exp_neg_mul_sq hb (s := 2) (by norm_num)
  simp only [rpow_two] at h2
  refine ((h0.add h2).const_mul (2 * |c|)).mono' (by fun_prop) (ae_of_all _ fun a => ?_)
  rw [norm_mul, norm_eq_abs, norm_eq_abs, abs_of_pos (exp_pos _)]
  have h3 : |(1 + |a|) * (c * (1 + |a|))| ≤ 2 * |c| * (1 + a ^ 2) := by
    rw [show (1 + |a|) * (c * (1 + |a|)) = c * (1 + |a|) ^ 2 by ring, abs_mul, abs_of_nonneg (sq_nonneg (1 + |a|))]
    have : (1 + |a|) ^ 2 ≤ 2 * (1 + a ^ 2) := by nlinarith [sq_nonneg (1 - |a|), sq_abs a]
    nlinarith [abs_nonneg c]
  calc _ ≤ 2 * |c| * (1 + a ^ 2) * exp (-(1 / (4 * v)) * a ^ 2) := mul_le_mul_of_nonneg_right h3 (exp_pos _).le
    _ = _ := by simp only [Pi.add_apply]; ring

/-- What is asked of the programme near `t₀`: two slopes of the mean act and of the later value, all bounded. -/
structure Smooth (m m₁ m₂ : ℝ → ℝ) (W W₁ W₂ : ℝ → ℝ → ℝ) (t₀ ε M : ℝ) : Prop where
  pos : 0 < ε
  dm : ∀ t ∈ Metric.ball t₀ ε, HasDerivAt m (m₁ t) t
  dm₁ : ∀ t ∈ Metric.ball t₀ ε, HasDerivAt m₁ (m₂ t) t
  bm : ∀ t ∈ Metric.ball t₀ ε, |m t| ≤ M ∧ |m₁ t| ≤ M ∧ |m₂ t| ≤ M
  dW : ∀ a, ∀ t ∈ Metric.ball t₀ ε, HasDerivAt (W a) (W₁ a t) t
  dW₁ : ∀ a, ∀ t ∈ Metric.ball t₀ ε, HasDerivAt (W₁ a) (W₂ a t) t
  bW : ∀ a, ∀ t ∈ Metric.ball t₀ ε, |W a t| ≤ M ∧ |W₁ a t| ≤ M ∧ |W₂ a t| ≤ M
  mW : ∀ t ∈ Metric.ball t₀ ε, (Measurable fun a => W a t) ∧ (Measurable fun a => W₁ a t) ∧ Measurable fun a => W₂ a t

variable {W W₁ W₂ : ℝ → ℝ → ℝ}

/-- Slope of the value: score times later pay, plus the later slope through the write. -/
theorem slope (hv : v ≠ 0) (h : Smooth m m₁ m₂ W W₁ W₂ t₀ ε M) :
    HasDerivAt (fun t => ∫ a, gaussianPDFReal (m t) v a * W a t)
      (∫ a, gaussianPDFReal (m t₀) v a * (score v m m₁ a t₀ * W a t₀ + W₁ a t₀)) t₀ := by
  have h0 : t₀ ∈ Metric.ball t₀ ε := Metric.mem_ball_self h.pos
  have M0 : 0 ≤ M := (abs_nonneg _).trans (h.bm t₀ h0).1
  have le a : M ≤ M * (1 + |a|) := le_mul_of_one_le_right M0 (by linarith [abs_nonneg a])
  exact slope_general hv h.pos h.dm (fun t ht => (h.bm t ht).1) (fun t ht => (h.bm t ht).2.1) h.dW
    (fun a t ht => (h.bW a t ht).1.trans (le a)) (fun a t ht => (h.bW a t ht).2.1.trans (le a))
    (fun t ht => (h.mW t ht).1) (h.mW t₀ h0).2.1 (bell_moment hv M)

/-- Bend of the value. With `l` the score, minus this is
`(m₁²/v - l² - (a-m) m₂/v) W - 2 l W₁ - W₂`, which is item 277; nothing of the body enters. -/
theorem bend (hv : v ≠ 0) (h : Smooth m m₁ m₂ W W₁ W₂ t₀ ε M) :
    HasDerivAt (fun t => ∫ a, gaussianPDFReal (m t) v a * (score v m m₁ a t * W a t + W₁ a t))
      (∫ a, gaussianPDFReal (m t₀) v a *
        ((score v m m₁ a t₀ ^ 2 + (a - m t₀) * m₂ t₀ / v - m₁ t₀ ^ 2 / v) * W a t₀
          + 2 * score v m m₁ a t₀ * W₁ a t₀ + W₂ a t₀)) t₀ := by
  have hv' : (0 : ℝ) < v := by exact_mod_cast pos_iff_ne_zero.mpr hv
  have h0 : t₀ ∈ Metric.ball t₀ ε := Metric.mem_ball_self h.pos
  have M0 : 0 ≤ M := (abs_nonneg _).trans (h.bm t₀ h0).1
  have ds a t (ht : t ∈ Metric.ball t₀ ε) :
      HasDerivAt (score v m m₁ a) ((a - m t) * m₂ t / v - m₁ t ^ 2 / v) t := by
    unfold score
    exact ((((h.dm t ht).const_sub a).fun_mul (h.dm₁ t ht)).div_const (v : ℝ)).congr_deriv (by ring)
  have lin a t (ht : t ∈ Metric.ball t₀ ε) {y : ℝ} (hy : |y| ≤ M) :
      |(a - m t) * y / v| ≤ (1 + M) * M / v * (1 + |a|) := by
    rw [abs_div, abs_mul, abs_of_pos hv', div_mul_eq_mul_div, div_le_div_iff_of_pos_right hv']
    have h1 : |a - m t| ≤ (1 + M) * (1 + |a|) := by
      have := (abs_sub a (m t)).trans (add_le_add_right (h.bm t ht).1 _)
      nlinarith [abs_nonneg a]
    calc _ ≤ (1 + M) * (1 + |a|) * M := mul_le_mul h1 hy (abs_nonneg _) (by positivity)
      _ = _ := by ring
  set c := (1 + M) * M / v * M * 2 + M ^ 2 / v * M + M with hc
  have c0 : 0 ≤ (1 + M) * M / (v : ℝ) * M := by positivity
  have c1 : 0 ≤ M ^ 2 / (v : ℝ) * M := by positivity
  have one a : (1 : ℝ) ≤ 1 + |a| := by linarith [abs_nonneg a]
  have key := slope_general hv h.pos (G := fun a t => score v m m₁ a t * W a t + W₁ a t)
    (G₁ := fun a t => ((a - m t) * m₂ t / v - m₁ t ^ 2 / v) * W a t + score v m m₁ a t * W₁ a t + W₂ a t)
    (g := fun a => c * (1 + |a|)) h.dm (fun t ht => (h.bm t ht).1) (fun t ht => (h.bm t ht).2.1)
    (fun a t ht => (((ds a t ht).fun_mul (h.dW a t ht)).fun_add (h.dW₁ a t ht)))
    (fun a t ht => ?_) (fun a t ht => ?_) (fun t ht => ?_) ?_ (bell_moment hv c)
  · refine key.congr_deriv (integral_congr_ae (ae_of_all _ fun a => ?_))
    ring
  · have e1 := mul_le_mul (lin a t ht (h.bm t ht).2.1) (h.bW a t ht).1 (abs_nonneg _) (by positivity)
    have e2 := (h.bW a t ht).2.1
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]; unfold score
    nlinarith [mul_nonneg c0 (abs_nonneg a), mul_nonneg c1 (abs_nonneg a), mul_nonneg M0 (abs_nonneg a)]
  · have e1 := mul_le_mul (lin a t ht (h.bm t ht).2.1) (h.bW a t ht).2.1 (abs_nonneg _) (by positivity)
    have e2 := mul_le_mul (lin a t ht (h.bm t ht).2.2) (h.bW a t ht).1 (abs_nonneg _) (by positivity)
    have e3 := (h.bW a t ht).2.2
    have e4 : |m₁ t ^ 2 / (v : ℝ)| ≤ M ^ 2 / v := by
      rw [abs_div, abs_of_pos hv', abs_pow]
      exact div_le_div_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _) (h.bm t ht).2.1 2) hv'.le
    have e5 := mul_le_mul e4 (h.bW a t ht).1 (abs_nonneg _) (by positivity)
    have e6 : |((a - m t) * m₂ t / v - m₁ t ^ 2 / v) * W a t|
        ≤ |(a - m t) * m₂ t / v| * |W a t| + |m₁ t ^ 2 / (v : ℝ)| * |W a t| := by
      rw [abs_mul, ← add_mul]; exact mul_le_mul_of_nonneg_right (abs_sub _ _) (abs_nonneg _)
    refine (abs_add_le _ _).trans ((add_le_add_left (abs_add_le _ _) _).trans ?_)
    rw [abs_mul (score v m m₁ a t)]; unfold score
    nlinarith [mul_nonneg c0 (abs_nonneg a), mul_nonneg c1 (abs_nonneg a), mul_nonneg M0 (abs_nonneg a)]
  · have ms : Measurable fun a => score v m m₁ a t := by unfold score; fun_prop
    exact (ms.mul (h.mW t ht).1).add (h.mW t ht).2.1
  · have ms : Measurable fun a => score v m m₁ a t₀ := by unfold score; fun_prop
    have ml : Measurable fun a => (a - m t₀) * m₂ t₀ / v - m₁ t₀ ^ 2 / v := by fun_prop
    exact ((ml.mul (h.mW t₀ h0).1).add (ms.mul (h.mW t₀ h0).2.1)).add (h.mW t₀ h0).2.2

/-- The same integrals as means over the act drawn. -/
theorem as_mean (hv : v ≠ 0) (x : ℝ) (F : ℝ → ℝ) :
    ∫ a, gaussianPDFReal x v a * F a = ∫ a, F a ∂gaussianReal x v := by
  rw [integral_gaussianReal_eq_integral_smul hv]; rfl

namespace Honest

/-- Pay of the act `b + z` when the fact is `x`: the act should match the fact. -/
def track (x b z : ℝ) : ℝ := -(b + z - x) ^ 2 / 2

/-- World held fixed, memory moved off the fact by `e`: the loss is `e²/2`, whatever luck of mean nought. -/
theorem fixed_world (x e z : ℝ) :
    (track x x z + track x x (-z)) / 2 - (track x (x + e) z + track x (x + e) (-z)) / 2 = e ^ 2 / 2 := by
  unfold track; ring

/-- On lived rows the memory is the fact, and pay does not depend on it: that forecast is flat, its bend nought. -/
theorem lived_flat (b b' z : ℝ) : track b b z = track b' b' z := by unfold track; ring

/-- Two uses: weather that no act can change, and tracking. The lived forecast bends only along the weather,
the loss from a wrong memory only along the tracked fact. -/
def both (w x bx z : ℝ) : ℝ := -100 * w ^ 2 + track x bx z

theorem lived_bends_on_weather (b₁ b₂ z : ℝ) : both b₁ b₂ b₂ z = both 0 0 0 z - 100 * b₁ ^ 2 := by
  unfold both track; ring

end Honest

end
end GaussianWay
