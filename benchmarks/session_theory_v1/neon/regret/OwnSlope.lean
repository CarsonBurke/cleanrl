import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.Projection.Minimal

/-!
# What a critic has to get right about its own move

Hold the rule and critic fixed for a reading. Each coordinate of the
rule's score at time i is l i. A scalar h i is the critic at the actual
place, R i the remaining realized pay. The first identity is pathwise.

In the population interpretation, a is the mean score times current pay,
b the mean score times strictly later pay, and f the mean score times the
critic at the next place, each summed over the walk. Taking a+b as the
true slope requires a valid score for the whole change of law. The
one-step actor reports a+f. The inner product includes the fixed positive
metric carrying slopes to steps, so the linear promise is ‖a+f‖².

Fitting the squared norm of the *mean* trace amounts to projecting b on
the attainable f. This can calibrate one direction without recovering the
true worth. A mean squared trace per episode can have a different minimum.
The final bounds require control of the bend on the moves actually made.
They bound overstatement, with no guarantee of finding omitted gains.
-/

namespace OwnSlope
noncomputable section
open Finset
open scoped RealInnerProductSpace

/-- Scores from strictly earlier decisions. -/
def past (l : ℕ → ℝ) (j : ℕ) : ℝ := ∑ i ∈ range j, l i

private theorem partial_trace (l r h R : ℕ → ℝ) (n : ℕ)
    (pay : ∀ i < n, R i = r i + R (i + 1)) :
    (∑ j ∈ range n, past l j * (r j + h (j + 1) - h j)) =
      (∑ i ∈ range n, l i * (R (i + 1) - h (i + 1))) -
        past l n * (R n - h n) := by
  induction n with
  | zero => simp [past]
  | succ n ih =>
    have step : past l (n + 1) = past l n + l n := sum_range_succ l n
    rw [sum_range_succ, ih (fun i hi => pay i (by omega)), sum_range_succ,
        step, pay n (by omega)]
    ring

/-- The trace of one-turn errors contains the noise of all future pay. -/
theorem traced_miss (l r h R : ℕ → ℝ) (n : ℕ)
    (pay : ∀ i < n, R i = r i + R (i + 1))
    (anchor : h n = 0) (ended : R n = 0) :
    (∑ j ∈ range n, past l j * (r j + h (j + 1) - h j)) =
      ∑ i ∈ range n, l i * (R (i + 1) - h (i + 1)) := by
  rw [partial_trace l r h R n pay, anchor, ended]
  ring

section Slopes
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Signed excess of the linear promise over the true linear gain. -/
def excess (reported truth : E) : ℝ := ⟪reported - truth, reported⟫

/-- S is the range of the map from critic weights to landing slopes.
One may choose a₀ as the projection of the immediate part a onto S. -/
theorem projected_excess (S : Submodule ℝ E) (a b f a₀ : E)
    (hf : f ∈ S) (ha₀ : a₀ ∈ S)
    (fit : ‖b - f‖ = ⨅ v : S, ‖b - (v : E)‖) :
    excess (a + f) (a + b) = -⟪b - f, a - a₀⟫ := by
  have orth := (S.norm_eq_iInf_iff_inner_eq_zero hf).mp fit
  have swap : a + f - (a + b) = -(b - f) := by abel
  rw [excess, swap, inner_neg_left, inner_add_right, inner_sub_right,
      orth f hf, orth a₀ ha₀]
  ring

/-- Only the immediate part has to lie in range. The future part may
be far outside, in which case the learner can miss an improving direction. -/
theorem calibrated (S : Submodule ℝ E) (a b f : E) (hf : f ∈ S) (ha : a ∈ S)
    (fit : ‖b - f‖ = ⨅ v : S, ‖b - (v : E)‖) :
    excess (a + f) (a + b) = 0 := by
  rw [projected_excess S a b f a hf ha fit, sub_self, inner_zero_right, neg_zero]

/-- For nonnegative probabilities, selection on a noisy fitted slope costs
its variance in the same metric, conditional on the old rule and true slope. -/
theorem chosen_slope {I : Type*} [Fintype I] (p : I → ℝ) (g : I → E)
    (μ truth : E) (one : ∑ i, p i = 1) (avg : ∑ i, p i • g i = μ) :
    (∑ i, p i * excess (g i) truth) =
      excess μ truth + ∑ i, p i * ‖g i - μ‖^2 := by
  have drift : ∑ i, p i * ⟪g i - μ, μ + (μ - truth)⟫ = 0 := by
    simp_rw [← real_inner_smul_left]
    rw [← sum_inner, show (∑ i, p i • (g i - μ)) = 0 by
      simp_rw [smul_sub]
      rw [sum_sub_distrib, avg, ← sum_smul, one, one_smul, sub_self], inner_zero_left]
  calc
    _ = ∑ i, (p i * excess μ truth + p i * ‖g i - μ‖^2 +
        p i * ⟪g i - μ, μ + (μ - truth)⟫) := by
      refine sum_congr rfl fun i _ => ?_
      rw [← real_inner_self_eq_norm_sq]
      simp only [excess, inner_sub_left, inner_sub_right, inner_add_right]
      rw [real_inner_comm μ (g i), real_inner_comm truth (g i), real_inner_comm truth μ]
      ring
    _ = _ := by rw [sum_add_distrib, drift, add_zero, sum_add_distrib,
      ← sum_mul, one, one_mul]

end Slopes

/-- p is the linear promise, z is its signed excess, P is the finite
promise, and J is the true return from fixed starts. β and γ need only
bound curvature along the actual steps. The error z may change every step. -/
theorem series_bound (N : ℕ) (J P p z : ℕ → ℝ) {β γ : ℝ}
    (hb : 0 ≤ β) (hb' : β < 1) (hc : 0 ≤ γ)
    (hp : ∀ t < N, 0 ≤ p t)
    (gain : ∀ t < N, (1 - β) * p t - z t ≤ J (t+1) - J t)
    (claim : ∀ t < N, P t ≤ (1 + γ) * p t) :
    (1 - β) * (∑ t ∈ range N, max (P t - (J (t+1) - J t)) 0) ≤
      (β + γ) * (J N - J 0) + (1 + γ) * (∑ t ∈ range N, max (z t) 0) := by
  have point : (∑ t ∈ range N, max (P t - (J (t+1) - J t)) 0) ≤
      (β + γ) * (∑ t ∈ range N, p t) + ∑ t ∈ range N, max (z t) 0 := by
    rw [mul_sum, ← sum_add_distrib]
    refine sum_le_sum fun t ht => ?_
    have h := mem_range.mp ht
    refine max_le ?_ (add_nonneg (mul_nonneg (add_nonneg hb hc) (hp t h)) (le_max_right _ _))
    linarith [gain t h, claim t h, le_max_left (z t) 0]
  have budget : (1 - β) * (∑ t ∈ range N, p t) - (∑ t ∈ range N, max (z t) 0)
      ≤ J N - J 0 := by
    rw [mul_sum, ← sum_sub_distrib, ← sum_range_sub J N]
    exact sum_le_sum fun t ht =>
      le_trans (sub_le_sub_left (le_max_left _ _) _) (gain t (mem_range.mp ht))
  linarith only [mul_le_mul_of_nonneg_left point (sub_nonneg.mpr hb'.le),
    mul_le_mul_of_nonneg_left budget (add_nonneg hb hc)]

section Approximation
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The bound holds for any representative f with the same projection as
u onto S. It is sharpest when f belongs to S. -/
theorem excess_le (S : Submodule ℝ E) (u g f : E)
    (hg : g ∈ S) (orth : ∀ x ∈ S, ⟪u - f, x⟫ = 0) (a : ℝ) :
    2 * a * excess g u ≤ a^2 * ‖g‖^2 + ‖g - f‖^2 := by
  have eq : excess g u = ⟪g - f, g⟫ := by
    unfold excess
    rw [show g - u = g - f - (u - f) by abel, inner_sub_left, orth g hg, sub_zero]
  have h := sq_nonneg ‖(g - f) - a • g‖
  rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs, mul_pow,
    sq_abs] at h
  rw [eq]
  linarith

/-- Cumulative positive overstatement is bounded by a return difference
plus the *squared* errors in reachable directions. Each step may use a
different space, fit, and true slope. We clear the factor (1-β)². -/
theorem projected_series (N : ℕ) (J P : ℕ → ℝ) (g u f : ℕ → E)
    (S : ℕ → Submodule ℝ E) {β γ : ℝ} (hb : 0 ≤ β) (hb' : β < 1) (hc : 0 ≤ γ)
    (mem : ∀ t < N, g t ∈ S t)
    (inside : ∀ t < N, f t ∈ S t)
    (fit : ∀ t < N, ‖u t - f t‖ = ⨅ v : S t, ‖u t - (v : E)‖)
    (gain : ∀ t < N, ⟪u t, g t⟫ - β * ‖g t‖^2 ≤ J (t+1) - J t)
    (claim : ∀ t < N, P t ≤ (1 + γ) * ‖g t‖^2) :
    (1 - β)^2 * (∑ t ∈ range N, max (P t - (J (t+1) - J t)) 0) ≤
      (1 - β) * (1 + β + 2 * γ) * (J N - J 0) +
      (1 + γ) * (∑ t ∈ range N, ‖g t - f t‖^2) := by
  have ha : 0 < 1 - β := by linarith
  have hdiv : 0 < 2 * (1 - β) := by positivity
  let z : ℕ → ℝ := fun t => ‖g t - f t‖^2 / (2 * (1 - β))
  have correct : ∀ t < N, (1 - (1 + β)/2) * ‖g t‖^2 - z t ≤ J (t+1) - J t := by
    intro t ht
    have orth := ((S t).norm_eq_iInf_iff_inner_eq_zero (inside t ht)).mp (fit t ht)
    have h := excess_le (S t) (u t) (g t) (f t) (mem t ht) orth (1 - β)
    rw [excess, inner_sub_left, real_inner_self_eq_norm_sq] at h
    have hz : 2 * (1 - β) * z t = ‖g t - f t‖^2 := mul_div_cancel₀ _ hdiv.ne'
    apply (mul_le_mul_iff_right₀ hdiv).mp
    linarith only [hz, h, mul_le_mul_of_nonneg_left (gain t ht) hdiv.le]
  have tot := series_bound N J P (fun t => ‖g t‖^2) z
    (by linarith : 0 ≤ (1 + β)/2) (by linarith) hc
    (fun _ _ => sq_nonneg _) correct claim
  have scale : 2 * (1 - β) * (∑ t ∈ range N, max (z t) 0) =
      ∑ t ∈ range N, ‖g t - f t‖^2 := by
    rw [mul_sum]
    refine sum_congr rfl fun t _ => ?_
    rw [max_eq_left (show 0 ≤ z t from div_nonneg (sq_nonneg _) hdiv.le)]
    exact mul_div_cancel₀ _ hdiv.ne'
  rw [← scale]
  linarith only [mul_le_mul_of_nonneg_left tot hdiv.le]

end Approximation

end
end OwnSlope

#print axioms OwnSlope.traced_miss
#print axioms OwnSlope.projected_excess
#print axioms OwnSlope.calibrated
#print axioms OwnSlope.chosen_slope
#print axioms OwnSlope.series_bound
#print axioms OwnSlope.excess_le
#print axioms OwnSlope.projected_series
