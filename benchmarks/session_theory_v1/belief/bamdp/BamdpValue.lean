import BamdpFrozen
import Mathlib.Analysis.Real.Pi.Bounds

/-!
# Outcomes of many numbers, and what no policy can avoid

The world, the rule and the memory of `BamdpFrozen`: `N` episodes of `H` steps, each paying at most `C`; an outcome is `W φ(s, a)` plus noise,
`m` numbers; `d` features; `J` bounds the information in a life, about `d log (N H)`. There the loss was `C (√(12 slack N β J) + J / ℓ)` plus critic
errors, with `β = |W - Ŵ|² + m J`, `Ŵ` the memory's mean at the start. Here `m` is added, not multiplied.

`value_rate`: in every fixed world `β ≥ (|W - Ŵ|² + 2 m log ((1 + s) / s) + J) / (1 - s²)` is enough, `|·|` now the operator norm (`far`) and `s`
in `(0, 1)` free. `value_rate_mean`: in the mean over worlds drawn from the prior, `β = (d log (1 / (1 - θ)) + 2 m log ((1 + s) / s)) / ((1 - s²) θ)`,
without `J`; it is about any integrable lower bound on the loss, and the prior must be the true one. The rule is the same but for the constant `κ` it
is tuned with. `value_rate_path` and `value_rate_best_path` are for a critic that may be wrong anywhere. For `m = 1`, and in the mean for `d ≤ 2`, the
bound of `BamdpFrozen` is the smaller one. Whether the added `m` is needed is not settled here, nor is the logarithm in `J`.

How. The critic cares about one number, its value of the next state. The price of taking the memory for the world is `|(W - Ŵ) φ|² / (2 v)`, and
that needs only the direction in which the memory is most wrong. For one direction `u` the memory of `u ⬝ y` is a KDA memory with one output, and
the exponential of half of `uᵀ (W - Ŵ) P⁻¹ (W - Ŵ)ᵀ u` grows in the mean by the root of the volume a write removes. Averaged over directions, a `Fan`,
the logarithm is a soft maximum over directions, and costs `2 m log ((1 + s) / s)` once (`gauge_cost`, `gauge_write`).

Why not regression on the next value. `mixture_linear`: the mean next value is linear in the unknowns, for every critic, if the outcome law
is one mixture of known laws. The world here is not of that class, already with one output and one weight: no finite number of features, however
they are made from the critic, makes the mean next value linear (`not_linear`), so it is not a mixture of any finite number of known laws
(`not_mixture`). Both are about exact equality; approximation is not excluded. And in a mixture outcomes need not be Gaussian, where a KDA write
is least squares and not Bayes' rule.

Variance. With noise of one known variance all writes weigh the same, and that is Bayes' rule. If the variance is known, shared by the outputs and
different from place to place, the KDA write weighted by one over the variance is Bayes' rule (`weighted_write`, `weighted_bayes`), and `weighted_rate`
is `value_rate` for it, in the world and the units as they are, with `L ≥ |φ|² / ρ`. This takes no factor of `C` or `H` off the bound, and none can come
off for all worlds of the class at once, by what follows. A bound that adapts to a quiet world is not excluded.

`Gate` is a world of this class with one output and episodes that pay at most `H - 1`. The benchmark is the policy that knows the weights.
`no_policy_rate`: with weights drawn from a prior that is narrow in proportion to `d / N`, and `N ≥ 4 d²`, whatever a policy remembers, it loses at
least `(H - 1) d √N / 18` in the mean. The prior depends on `N`: for one prior and `N` growing nothing is said, and under that narrow prior no
policy loses more than about `0.36 (H - 1) d √N` (computed, not proved), so no upper bound is worth stating there. `bracket` therefore has both
bounds over one set of worlds, those with `|W|² ≤ 6`: for `N ≥ 4 d²`, in each of them the frozen rule with an exact critic loses at most `(H - 1)
(3.6 √(N (6 + J) J) + 2 J)`, `J = d log (1 + N H / d)`, by the bound of `BamdpFrozen` as `m = 1`, and every policy loses at least `(H - 1) d √N /
36` in one of them. So `C`, `d` and `√N` are real, uniformly over the class.

Borrowed: a ball in the operator norm and an additive dimension of the outcome (LC3, Kakade et al. 2020, the same world; what is gained over it is a
factor `√H`, by paying for the change of world in relative entropy); mixtures of exponentials over directions and covering a sphere (self-normalised
bounds); value-targeted regression and linear mixtures (Ayoub et al. 2020); bounds free of the horizon (Zhou and Gu 2022; Wang et al. 2024, without
weights); `d √N` for linear bandits (Dani et al. 2008; on corners, Lattimore and Szepesvári), as in `BamdpLower`. PlanEx draws from the same memory
a random pay whose deviation is the root of the width; here a multiple of the width is paid. Neither rule nor rate is new in kind.

Assumed: as in `BamdpFrozen`. In particular features, noise and the start of the memory are known, and critic errors are charged as they are met.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp.Value

/-! ### 1. A fan of directions -/

section Fan

variable (m : Type*) [Fintype m]

/-- Random unit directions, of which a share of at least `c` lies near any given line: their squared cosine to it is at least `q`. -/
structure Fan (q c : ℝ) where
  ν : Measure (m → ℝ)
  prob : IsProbabilityMeasure ν
  unit : ∀ᵐ u ∂ν, u ⬝ᵥ u = 1
  hit : ∀ x : m → ℝ, c ≤ ν.real {u | q * (x ⬝ᵥ x) ≤ (u ⬝ᵥ x) ^ 2}

attribute [instance] Fan.prob

lemma cone {t s a b : ℝ} (h : a ^ 2 + b ≤ t ^ 2 * s ^ 2) (hs : s ^ 2 ≤ 1) : (1 - s ^ 2) * ((t + a) ^ 2 + b) ≤ (t + a) ^ 2 := by
  nlinarith [sq_nonneg (a + t * s ^ 2), mul_le_mul_of_nonneg_left h (sub_nonneg.2 hs)]

/-- Directions of points drawn from the unit ball: a cone of sine `s` around any line holds a ball of radius `s / (1 + s)`. -/
theorem exists_fan [Nonempty m] [DecidableEq m] {s : ℝ} (hs : 0 < s) (hs1 : s < 1) :
    Nonempty (Fan m (1 - s ^ 2) ((s / (1 + s)) ^ Fintype.card m)) := by
  have dot : ∀ x y : EuclideanSpace ℝ m, inner ℝ x y = (x : m → ℝ) ⬝ᵥ y := fun x y => by
    simp [PiLp.inner_apply, dotProduct, mul_comm]
  let B : Set (EuclideanSpace ℝ m) := Metric.closedBall 0 1
  have B0 : (volume : Measure (EuclideanSpace ℝ m)) B ≠ 0 := (Metric.measure_closedBall_pos _ _ one_pos).ne'
  have B1 : (volume : Measure (EuclideanSpace ℝ m)) B ≠ ∞ := measure_closedBall_lt_top.ne
  let μ : Measure (EuclideanSpace ℝ m) := ProbabilityTheory.cond volume B
  have : IsProbabilityMeasure μ := cond_isProbabilityMeasure_of_finite B0 B1
  obtain ⟨j0⟩ := ‹Nonempty m›
  let f : EuclideanSpace ℝ m → m → ℝ := fun p => if p = 0 then Pi.single j0 1 else fun j => ‖p‖⁻¹ * p j
  have cm : Measurable fun p : EuclideanSpace ℝ m => (p : m → ℝ) := by fun_prop
  have fm : Measurable f := Measurable.ite (measurableSet_singleton 0) measurable_const
    (measurable_pi_iff.2 fun j => (measurable_norm.inv).mul ((measurable_pi_apply j).comp cm))
  refine ⟨⟨μ.map f, (Measure.isProbabilityMeasure_map_iff fm.aemeasurable).2 inferInstance, ?_, fun x => ?_⟩⟩
  · refine (ae_map_iff fm.aemeasurable (measurableSet_eq_fun (by fun_prop) measurable_const)).2 (Filter.Eventually.of_forall fun p => ?_)
    by_cases h : p = 0
    · simp [f, h]
    · have h1 : (p : m → ℝ) ⬝ᵥ p = ‖p‖ ^ 2 := by rw [← dot, real_inner_self_eq_norm_sq]
      have h2 : ‖p‖ ≠ 0 := norm_ne_zero_iff.2 h
      have e : f p = ‖p‖⁻¹ • (p : m → ℝ) := by simp only [f, h, ite_false]; rfl
      rw [e, smul_dotProduct, dotProduct_smul, h1, smul_eq_mul, smul_eq_mul]; field_simp
  have hS : MeasurableSet {u : m → ℝ | (1 - s ^ 2) * (x ⬝ᵥ x) ≤ (u ⬝ᵥ x) ^ 2} := measurableSet_le measurable_const (by fun_prop)
  rw [map_measureReal_apply fm hS]
  set t := (1 + s)⁻¹ with ht
  have t0 : 0 < t := by positivity
  have ts : t + t * s = 1 := by rw [ht]; field_simp
  -- the unit vector along `x`
  let X : EuclideanSpace ℝ m := WithLp.toLp 2 x
  have hX : (X : m → ℝ) = x := rfl
  obtain ⟨e, he, hxe⟩ : ∃ e : EuclideanSpace ℝ m, ‖e‖ = 1 ∧ X = ‖X‖ • e := by
    by_cases h : X = 0
    · exact ⟨EuclideanSpace.single j0 1, by simp, by simp [h]⟩
    · exact ⟨‖X‖⁻¹ • X, by rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (norm_ne_zero_iff.2 h)],
        by rw [smul_smul, mul_inv_cancel₀ (norm_ne_zero_iff.2 h), one_smul]⟩
  have sub : Metric.closedBall (t • e) (t * s) ⊆ B ∩ f ⁻¹' {u | (1 - s ^ 2) * (x ⬝ᵥ x) ≤ (u ⬝ᵥ x) ^ 2} := by
    intro p hp
    rw [Metric.mem_closedBall, dist_eq_norm] at hp
    set h := p - t • e with hh
    have pe : p = t • e + h := by rw [hh]; abel
    have nb : ‖t • e‖ = t := by rw [norm_smul, he, Real.norm_of_nonneg t0.le, mul_one]
    have p1 : ‖p‖ ≤ 1 := by rw [pe]; exact (norm_add_le _ _).trans (by rw [nb]; linarith)
    have p0 : p ≠ 0 := by
      intro h0
      have : ‖h‖ = t := by rw [hh, h0, zero_sub, norm_neg, nb]
      nlinarith
    refine ⟨by simpa [B] using p1, ?_⟩
    have fe : f p = ‖p‖⁻¹ • (p : m → ℝ) := by simp only [f, p0, ite_false]; rfl
    have np : 0 < ‖p‖ := norm_pos_iff.2 p0
    have xx : x ⬝ᵥ x = ‖X‖ ^ 2 := by rw [← hX, ← dot, real_inner_self_eq_norm_sq]
    have px : (p : m → ℝ) ⬝ᵥ x = ‖X‖ * inner ℝ p e := by
      rw [← hX, ← dot]; conv_lhs => rw [hxe]
      rw [inner_smul_right]
    have i1 : inner ℝ p e = t + inner ℝ h e := by
      rw [pe, inner_add_left, inner_smul_left, real_inner_self_eq_norm_sq, he]; simp
    have n1 : ‖p‖ ^ 2 = (t + inner ℝ h e) ^ 2 + (‖h‖ ^ 2 - (inner ℝ h e) ^ 2) := by
      rw [pe, norm_add_sq_real, nb, inner_smul_left, real_inner_comm]; simp; ring
    have key := cone (t := t) (s := s) (a := inner ℝ h e) (b := ‖h‖ ^ 2 - (inner ℝ h e) ^ 2)
      (by have := pow_le_pow_left₀ (norm_nonneg h) hp 2; rw [mul_pow] at this; linarith) (by nlinarith)
    rw [← n1, ← i1] at key
    change (1 - s ^ 2) * (x ⬝ᵥ x) ≤ (f p ⬝ᵥ x) ^ 2
    rw [fe, smul_dotProduct, px, xx, smul_eq_mul]
    have : (‖p‖⁻¹ * (‖X‖ * inner ℝ p e)) ^ 2 = ‖X‖ ^ 2 * ((inner ℝ p e) ^ 2 / ‖p‖ ^ 2) := by field_simp
    rw [this, mul_comm (1 - s ^ 2)]
    exact mul_le_mul_of_nonneg_left ((le_div_iff₀ (by positivity)).2 key) (sq_nonneg _)
  have vol := Measure.addHaar_closedBall (volume : Measure (EuclideanSpace ℝ m)) (t • e) (show 0 ≤ t * s by positivity)
  have vol1 := Measure.addHaar_closedBall (volume : Measure (EuclideanSpace ℝ m)) (0 : EuclideanSpace ℝ m) zero_le_one
  rw [one_pow, ENNReal.ofReal_one, one_mul] at vol1
  rw [measureReal_def, ProbabilityTheory.cond_apply measurableSet_closedBall, ← ENNReal.ofReal_le_iff_le_toReal (by
    exact ENNReal.mul_ne_top (ENNReal.inv_ne_top.2 B0) (measure_ne_top_of_subset Set.inter_subset_left B1))]
  refine le_trans (le_of_eq ?_) (mul_le_mul_right (measure_mono sub) _)
  rw [vol, ← vol1, mul_left_comm, ENNReal.inv_mul_cancel B0 B1, mul_one, finrank_euclideanSpace, ht]
  congr 2; field_simp

end Fan

/-! ### 2. Gaussian facts, one direction at a time -/

section Gauss

lemma lint_one {X : Type*} [MeasurableSpace X] {μ : Measure X} {f : X → ℝ} (h : Integrable f μ ∧ ∫ x, f x ∂μ = 1) (h0 : ∀ x, 0 ≤ f x) (c : ℝ≥0∞) :
    ∫⁻ x, ENNReal.ofReal (f x) * c ∂μ = c := by
  rw [lintegral_mul_const'' _ h.1.aemeasurable.ennreal_ofReal, ← ofReal_integral_eq_lintegral_ofReal h.1 (Filter.Eventually.of_forall h0), h.2,
    ENNReal.ofReal_one, one_mul]

lemma normal_nonneg' (μ s y : ℝ) : 0 ≤ Belief.normal μ s y := by unfold Belief.normal; positivity

/-- A normal weight tilted by an exponential is a shifted normal weight. -/
lemma normal_tilt {s : ℝ} (hs : 0 < s) (μ c y : ℝ) :
    Belief.normal μ s y * Real.exp (c * (y - μ)) = Belief.normal (μ + s * c) s y * Real.exp (s * c ^ 2 / 2) := by
  unfold Belief.normal
  rw [mul_assoc (√(2 * Real.pi * s))⁻¹, mul_assoc (√(2 * Real.pi * s))⁻¹, ← Real.exp_add, ← Real.exp_add]; congr 2; field_simp; ring

/-- The mean of the exponential of a quadratic under a standard normal weight. -/
lemma quad {p : ℝ} (hp : p < 1) (q x : ℝ) :
    Belief.normal 0 1 x * Real.exp (p * x ^ 2 / 2 + q * x) =
      Belief.normal (q / (1 - p)) (1 / (1 - p)) x * ((√(1 - p))⁻¹ * Real.exp (q ^ 2 / (2 * (1 - p)))) := by
  have h : 0 < 1 - p := sub_pos.2 hp
  unfold Belief.normal
  have e : (√(2 * Real.pi * (1 / (1 - p))))⁻¹ = (√(2 * Real.pi * 1))⁻¹ * √(1 - p) := by
    rw [mul_one, mul_one_div, Real.sqrt_div' _ h.le, inv_div]; field_simp
  have s0 : √(1 - p) ≠ 0 := (Real.sqrt_pos.2 h).ne'
  rw [e, mul_assoc, ← Real.exp_add]
  calc _ = (√(2 * Real.pi * 1))⁻¹ * (Real.exp (-((1 / (1 - p))⁻¹ * (x - q / (1 - p)) ^ 2) / 2) * Real.exp (q ^ 2 / (2 * (1 - p)))) := by
        rw [← Real.exp_add]; congr 2; field_simp; ring
    _ = _ := by field_simp

lemma ofReal_mul_exp {a : ℝ} (ha : 0 ≤ a) (x : ℝ) : ENNReal.ofReal a * ENNReal.ofReal (Real.exp x) = ENNReal.ofReal (a * Real.exp x) :=
  (ENNReal.ofReal_mul ha).symm

/-- `exp (θ x² / 2)` as a mean of exponentials linear in `x`. -/
lemma linearise {θ : ℝ} (hθ : 0 ≤ θ) (x : ℝ) :
    ∫⁻ t, ENNReal.ofReal (Belief.normal 0 1 t) * ENNReal.ofReal (Real.exp (√θ * x * t)) = ENNReal.ofReal (Real.exp (θ * x ^ 2 / 2)) := by
  have e : ∀ t, ENNReal.ofReal (Belief.normal 0 1 t) * ENNReal.ofReal (Real.exp (√θ * x * t)) =
      ENNReal.ofReal (Belief.normal (0 + 1 * (√θ * x)) 1 t) * ENNReal.ofReal (Real.exp (θ * x ^ 2 / 2)) := fun t => by
    have h := normal_tilt one_pos 0 (√θ * x) t
    rw [sub_zero] at h
    rw [ofReal_mul_exp (normal_nonneg' _ _ _), ofReal_mul_exp (normal_nonneg' _ _ _), h]
    congr 3; rw [mul_pow, Real.sq_sqrt hθ]; ring
  simp only [e]
  exact lint_one (Belief.normal_integral _ one_pos) (normal_nonneg' _ _) _

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m]

lemma lik_nonneg' (v : ℝ) (φ : k → ℝ) (W : m → k → ℝ) (y : m → ℝ) : 0 ≤ Belief.lik v φ W y := Finset.prod_nonneg fun _ _ => normal_nonneg' _ _ _

lemma lik_meas' (v : ℝ) (φ : k → ℝ) (W : m → k → ℝ) : Measurable (Belief.lik v φ W) := by unfold Belief.lik Belief.normal; fun_prop

/-- Along a unit direction the noise is one normal variable of the same size. -/
lemma noise_mgf {v : ℝ} (hv : 0 < v) (φ : k → ℝ) (W : m → k → ℝ) {u : m → ℝ} (hu : u ⬝ᵥ u = 1) (t : ℝ) :
    ∫⁻ y, ENNReal.ofReal (Belief.lik v φ W y) * ENNReal.ofReal (Real.exp (t * ∑ j, u j * (y j - φ ⬝ᵥ W j)))
      = ENNReal.ofReal (Real.exp (v * t ^ 2 / 2)) := by
  have hf : ∀ j : m, Integrable (Belief.normal (φ ⬝ᵥ W j + v * (t * u j)) v) := fun j => (Belief.normal_integral _ hv).1
  have e : ∀ y, ENNReal.ofReal (Belief.lik v φ W y) * ENNReal.ofReal (Real.exp (t * ∑ j, u j * (y j - φ ⬝ᵥ W j))) =
      ENNReal.ofReal (∏ j, Belief.normal (φ ⬝ᵥ W j + v * (t * u j)) v (y j)) * ENNReal.ofReal (Real.exp (v * t ^ 2 / 2)) := fun y => by
    rw [ofReal_mul_exp (lik_nonneg' _ _ _ _), ofReal_mul_exp (Finset.prod_nonneg fun _ _ => normal_nonneg' _ _ _)]
    congr 1
    have h1 : Real.exp (v * t ^ 2 / 2) = ∏ j, Real.exp (v * (t * u j) ^ 2 / 2) := by
      rw [← Real.exp_sum]; congr 1
      calc _ = v * t ^ 2 / 2 * (u ⬝ᵥ u) := by rw [hu, mul_one]
        _ = _ := by rw [dotProduct, Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
    rw [h1, Finset.mul_sum, Real.exp_sum, Belief.lik, ← Finset.prod_mul_distrib, ← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun j _ => ?_
    rw [← normal_tilt hv, ← mul_assoc]
  simp only [e]
  refine lint_one ⟨Integrable.fintype_prod (f := fun j => Belief.normal (φ ⬝ᵥ W j + v * (t * u j)) v) hf, ?_⟩
    (fun y => Finset.prod_nonneg fun _ _ => normal_nonneg' _ _ _) _
  exact (integral_fintype_prod_volume_eq_prod (fun j => Belief.normal (φ ⬝ᵥ W j + v * (t * u j)) v)).trans
    (Finset.prod_eq_one fun j _ => (Belief.normal_integral _ hv).2)

lemma normalVec_tilt {P : Matrix k k ℝ} (hP : P.PosDef) (μ h w : k → ℝ) :
    Belief.normalVec P μ w * Real.exp (h ⬝ᵥ (w - μ)) = Belief.normalVec P (μ + P *ᵥ h) w * Real.exp ((h ⬝ᵥ P *ᵥ h) / 2) := by
  have hu := (Matrix.isUnit_iff_isUnit_det _).mp hP.isUnit
  have sym : Pᵀ = P := by simpa using hP.isHermitian.eq
  unfold Belief.normalVec Belief.energy
  rw [mul_assoc, mul_assoc, ← Real.exp_add, ← Real.exp_add]
  congr 2
  set d := w - μ with hd
  have e : w - (μ + P *ᵥ h) = d - P *ᵥ h := by rw [hd]; abel
  have i1 : P⁻¹ *ᵥ (P *ᵥ h) = h := by rw [mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  have i2 : (P *ᵥ h) ⬝ᵥ (P⁻¹ *ᵥ d) = h ⬝ᵥ d := by
    rw [← vecMul_transpose, sym, ← dotProduct_mulVec, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]
  rw [e]
  clear_value d
  rw [mulVec_sub, i1, dotProduct_sub, sub_dotProduct, sub_dotProduct, i2, dotProduct_comm (P *ᵥ h) h, dotProduct_comm d h]
  ring

lemma normalVec_nonneg' (P : Matrix k k ℝ) (μ w : k → ℝ) : 0 ≤ Belief.normalVec P μ w := by unfold Belief.normalVec; positivity

/-- A square splits over the coordinates of a unit direction. -/
lemma unit_split {u : m → ℝ} (hu : u ⬝ᵥ u = 1) (P : Matrix k k ℝ) (h : k → ℝ) :
    Real.exp ((h ⬝ᵥ P *ᵥ h) / 2) = ∏ j, Real.exp (((-(u j) • h) ⬝ᵥ P *ᵥ (-(u j) • h)) / 2) := by
  have e : ∀ j, ((-(u j) • h) ⬝ᵥ P *ᵥ (-(u j) • h)) / 2 = (h ⬝ᵥ P *ᵥ h) / 2 * (u j * u j) := fun j => by
    rw [mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
    generalize h ⬝ᵥ P *ᵥ h = q
    ring
  simp only [e]
  rw [← Real.exp_sum, ← Finset.mul_sum]
  change _ = Real.exp (_ * (u ⬝ᵥ u))
  rw [hu, mul_one]

/-- Along a unit direction the weights of a world drawn from a belief are one normal vector with the same covariance. -/
lemma belief_mgf {P : Matrix k k ℝ} (hP : P.PosDef) (S : Matrix k m ℝ) {u : m → ℝ} (hu : u ⬝ᵥ u = 1) (h : k → ℝ) :
    ∫⁻ W, ENNReal.ofReal (Belief.belief P S W) * ENNReal.ofReal (Real.exp (h ⬝ᵥ fun i => ∑ j, u j * (S i j - W j i)))
      = ENNReal.ofReal (Real.exp ((h ⬝ᵥ P *ᵥ h) / 2)) := by
  let μ : m → k → ℝ := fun j => (fun i => S i j) + P *ᵥ (-(u j) • h)
  have hf : ∀ j : m, Integrable (Belief.normalVec P (μ j)) := fun j => (Belief.normalVec_integral hP _).1
  have e : ∀ W, ENNReal.ofReal (Belief.belief P S W) * ENNReal.ofReal (Real.exp (h ⬝ᵥ fun i => ∑ j, u j * (S i j - W j i))) =
      ENNReal.ofReal (∏ j, Belief.normalVec P (μ j) (W j)) * ENNReal.ofReal (Real.exp ((h ⬝ᵥ P *ᵥ h) / 2)) := fun W => by
    rw [ofReal_mul_exp (show 0 ≤ Belief.belief P S W from Finset.prod_nonneg fun _ _ => normalVec_nonneg' _ _ _),
      ofReal_mul_exp (Finset.prod_nonneg fun _ _ => normalVec_nonneg' _ _ _)]
    refine congrArg ENNReal.ofReal ?_
    have h1 := unit_split hu P h
    have h2 : (h ⬝ᵥ fun i => ∑ j, u j * (S i j - W j i)) = ∑ j, (-(u j) • h) ⬝ᵥ (W j - fun i => S i j) := by
      simp only [dotProduct, Finset.mul_sum, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
    rw [h1, h2, Real.exp_sum, Belief.belief, ← Finset.prod_mul_distrib, ← Finset.prod_mul_distrib]
    exact Finset.prod_congr rfl fun j _ => normalVec_tilt hP _ _ _
  simp only [e]
  refine lint_one ⟨Integrable.fintype_prod (f := fun j => Belief.normalVec P (μ j)) hf, ?_⟩
    (fun y => Finset.prod_nonneg fun _ _ => normalVec_nonneg' _ _ _) _
  exact (integral_fintype_prod_volume_eq_prod (fun j => Belief.normalVec P (μ j))).trans
    (Finset.prod_eq_one fun j _ => (Belief.normalVec_integral hP _).2)

/-- One normal variable `g` of variance `v`, seen along a unit direction: the mean of the exponential of a square. -/
lemma noise_quad {v w : ℝ} (hv : 0 < v) (hw : 0 ≤ w) (φ : k → ℝ) (W : m → k → ℝ) {u : m → ℝ} (hu : u ⬝ᵥ u = 1) (a : ℝ) :
    ∫⁻ y, ENNReal.ofReal (Belief.lik v φ W y) * ENNReal.ofReal (Real.exp
        ((v⁻¹ * (∑ j, u j * (y j - φ ⬝ᵥ W j)) ^ 2 - (v + w)⁻¹ * (∑ j, u j * (y j - φ ⬝ᵥ W j) - a) ^ 2) / 2))
      = ENNReal.ofReal √(1 + w / v) := by
  have vw : 0 < v + w := by linarith
  set θ := v⁻¹ - (v + w)⁻¹ with hθ
  have θ0 : 0 ≤ θ := sub_nonneg.2 (inv_anti₀ hv (by linarith))
  set β := a / (v + w) with hβ
  have hp : v * θ < 1 := by rw [hθ]; have : 0 < v * (v + w)⁻¹ := by positivity
                            rw [mul_sub, mul_inv_cancel₀ hv.ne']; linarith
  let g : (m → ℝ) → ℝ := fun y => ∑ j, u j * (y j - φ ⬝ᵥ W j)
  have gm : Measurable g := by fun_prop
  have nm : Measurable (Belief.normal 0 1) := by unfold Belief.normal; fun_prop
  -- square to linear
  have e1 : ∀ y, ENNReal.ofReal (Belief.lik v φ W y) * ENNReal.ofReal (Real.exp ((v⁻¹ * g y ^ 2 - (v + w)⁻¹ * (g y - a) ^ 2) / 2)) =
      ∫⁻ t, ENNReal.ofReal (Belief.normal 0 1 t) * (ENNReal.ofReal (Real.exp (-(a ^ 2 / (v + w)) / 2)) *
        (ENNReal.ofReal (Belief.lik v φ W y) * ENNReal.ofReal (Real.exp ((√θ * t + β) * g y)))) := fun y => by
    have : ∀ t, ENNReal.ofReal (Belief.normal 0 1 t) * (ENNReal.ofReal (Real.exp (-(a ^ 2 / (v + w)) / 2)) *
        (ENNReal.ofReal (Belief.lik v φ W y) * ENNReal.ofReal (Real.exp ((√θ * t + β) * g y)))) =
        (ENNReal.ofReal (Belief.lik v φ W y) * ENNReal.ofReal (Real.exp (-(a ^ 2 / (v + w)) / 2 + β * g y))) *
          (ENNReal.ofReal (Belief.normal 0 1 t) * ENNReal.ofReal (Real.exp (√θ * g y * t))) := fun t => by
      have h1 : ENNReal.ofReal (Real.exp ((√θ * t + β) * g y)) = ENNReal.ofReal (Real.exp (β * g y)) * ENNReal.ofReal (Real.exp (√θ * g y * t)) := by
        rw [ofReal_mul_exp (Real.exp_pos _).le, ← Real.exp_add]; congr 2; ring
      have h2 : ENNReal.ofReal (Real.exp (-(a ^ 2 / (v + w)) / 2 + β * g y)) =
          ENNReal.ofReal (Real.exp (-(a ^ 2 / (v + w)) / 2)) * ENNReal.ofReal (Real.exp (β * g y)) := by
        rw [ofReal_mul_exp (Real.exp_pos _).le, ← Real.exp_add]
      rw [h1, h2]; ring
    simp only [this]
    rw [lintegral_const_mul _ (show Measurable fun t => ENNReal.ofReal (Belief.normal 0 1 t) * ENNReal.ofReal (Real.exp (√θ * g y * t)) from
      nm.ennreal_ofReal.mul (by fun_prop)), linearise θ0, mul_assoc, ofReal_mul_exp (Real.exp_pos _).le, ← Real.exp_add]
    congr 3; rw [hθ, hβ]; field_simp; ring
  change ∫⁻ y, ENNReal.ofReal (Belief.lik v φ W y) * ENNReal.ofReal (Real.exp ((v⁻¹ * g y ^ 2 - (v + w)⁻¹ * (g y - a) ^ 2) / 2)) = _
  simp only [e1]
  have lm := lik_meas' v φ W
  rw [lintegral_lintegral_swap (Measurable.aemeasurable (by fun_prop))]
  have e2 : ∀ t, ∫⁻ y, ENNReal.ofReal (Belief.normal 0 1 t) * (ENNReal.ofReal (Real.exp (-(a ^ 2 / (v + w)) / 2)) *
        (ENNReal.ofReal (Belief.lik v φ W y) * ENNReal.ofReal (Real.exp ((√θ * t + β) * g y)))) =
      ENNReal.ofReal (Belief.normal ((v * √θ * β) / (1 - v * θ)) (1 / (1 - v * θ)) t) * ENNReal.ofReal √(1 + w / v) := fun t => by
    rw [lintegral_const_mul _ (by fun_prop), lintegral_const_mul _ (by fun_prop), noise_mgf hv φ W hu, ofReal_mul_exp (Real.exp_pos _).le,
      ← Real.exp_add, ofReal_mul_exp (normal_nonneg' _ _ _)]
    have q := quad hp (v * √θ * β) t
    have s2 : √θ ^ 2 = θ := Real.sq_sqrt θ0
    have h1 : -(a ^ 2 / (v + w)) / 2 + v * (√θ * t + β) ^ 2 / 2 = (v * θ * t ^ 2 / 2 + v * √θ * β * t) + (v * β ^ 2 / 2 - a ^ 2 / (v + w) / 2) := by
      calc _ = v * (√θ ^ 2 * t ^ 2 / 2 + √θ * t * β + β ^ 2 / 2) - a ^ 2 / (v + w) / 2 := by ring
        _ = _ := by rw [s2]; ring
    rw [h1, Real.exp_add, ← mul_assoc, q, mul_assoc (Belief.normal _ _ _), mul_assoc (√(1 - v * θ))⁻¹, ← Real.exp_add]
    have h2 : 1 - v * θ = v / (v + w) := by rw [hθ]; field_simp; ring
    have h3 : (v * √θ * β) ^ 2 / (2 * (1 - v * θ)) + (v * β ^ 2 / 2 - a ^ 2 / (v + w) / 2) = 0 := by
      rw [h2, mul_pow, mul_pow, s2, hθ, hβ]; field_simp; ring
    have h4 : (v / (v + w))⁻¹ = 1 + w / v := by field_simp
    rw [h3, Real.exp_zero, mul_one, h2, ← Real.sqrt_inv, h4, ENNReal.ofReal_mul (normal_nonneg' _ _ _)]
  simp only [e2]
  have h2 : 0 < 1 - v * θ := sub_pos.2 hp
  exact lint_one (Belief.normal_integral _ (by positivity)) (normal_nonneg' _ _) _

end Gauss

/-! ### 3. How wrong a memory is, in its worst direction -/

open Bamdp.Gaussian Bamdp.Frozen

section Gauge

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {Q : Notes S A (m → ℝ) Λ}
  {q c θ : ℝ} (F : Fan m q c)

/-- What the memory gets wrong about the outcome seen along `u`: `(S - W) u`. -/
def tilt (W : m → k → ℝ) (z : Bel k m Λ) (u : m → ℝ) : k → ℝ := fun i => ∑ j, u j * (z.1.2 i j - W j i)

/-- Its squared length in units of the belief. The largest over unit `u` is the squared operator norm of `(S - W)`; `off` is the squared
Frobenius norm. -/
noncomputable def look (W : m → k → ℝ) (z : Bel k m Λ) (u : m → ℝ) : ℝ := tilt W z u ⬝ᵥ (z.1.1.1)⁻¹ *ᵥ tilt W z u

/-- A soft maximum of `look` over directions. -/
noncomputable def soft (θ : ℝ) (W : m → k → ℝ) (z : Bel k m Λ) : ℝ := ∫ u, Real.exp (θ / 2 * look W z u) ∂F.ν

noncomputable def gauge (θ : ℝ) (W : m → k → ℝ) (z : Bel k m Λ) : ℝ := 2 / (θ * q) * (Real.log (soft F θ W z) + Real.log (1 / c))

lemma look_nonneg (W : m → k → ℝ) (z : Bel k m Λ) (u : m → ℝ) : 0 ≤ look W z u := form_nonneg z.1.1.2.inv _

lemma look_le (W : m → k → ℝ) (z : Bel k m Λ) {u : m → ℝ} (hu : u ⬝ᵥ u = 1) : look W z u ≤ off W z := by
  obtain ⟨y, -, hy⟩ := Belief.exists_factor z.1.1.2.inv
  have sq : ∀ a : k → ℝ, a ⬝ᵥ (z.1.1.1)⁻¹ *ᵥ a = ∑ i, (y *ᵥ a) i ^ 2 := fun a => by
    rw [hy, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]; simp [dotProduct, sq]
  let d : m → k → ℝ := fun j => mean z j - W j
  have t : tilt W z u = ∑ j, u j • d j := by ext i; simp [tilt, d, mean, Finset.sum_apply]
  have o : off W z = ∑ j, ∑ i, (y *ᵥ d j) i ^ 2 := Finset.sum_congr rfl fun j _ => sq _
  have yt : y *ᵥ tilt W z u = fun i => ∑ j, u j * (y *ᵥ d j) i := by
    rw [t, mulVec_sum]; ext i; simp [Finset.sum_apply, mulVec_smul]
  rw [look, sq, yt, o, Finset.sum_comm]
  refine Finset.sum_le_sum fun i _ => ?_
  have cs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u fun j => (y *ᵥ d j) i
  have : ∑ j, u j ^ 2 = 1 := by rw [← hu, dotProduct]; exact Finset.sum_congr rfl fun j _ => pow_two _
  rwa [this, one_mul] at cs

lemma look_meas : Measurable fun p : ((m → k → ℝ) × Bel k m Λ) × (m → ℝ) => look p.1.1 p.1.2 p.2 := by
  have hP : Measurable fun p : ((m → k → ℝ) × Bel k m Λ) × (m → ℝ) => p.1.2.1.1.1 := measurable_subtypeVal.comp measurable_fst.snd.fst.fst
  have ht : Measurable fun p : ((m → k → ℝ) × Bel k m Λ) × (m → ℝ) => tilt p.1.1 p.1.2 p.2 := by
    refine measurable_pi_iff.2 fun i => Finset.measurable_sum _ fun j _ => ((measurable_pi_apply j).comp measurable_snd).mul (Measurable.sub ?_ ?_)
    · exact meas_entry (f := fun p : ((m → k → ℝ) × Bel k m Λ) × (m → ℝ) => p.1.2.1.2) measurable_fst.snd.fst.snd i j
    · exact (measurable_pi_apply i).comp ((measurable_pi_apply j).comp measurable_fst.fst)
  exact meas_dot ht (meas_mulVec (meas_inv hP) ht)

lemma look_meas' (W : m → k → ℝ) (z : Bel k m Λ) : Measurable (look W z) :=
  look_meas.comp (f := fun u => ((W, z), u)) (measurable_const.prodMk measurable_id)

lemma soft_meas : Measurable fun p : (m → k → ℝ) × Bel k m Λ => soft F θ p.1 p.2 :=
  (Real.measurable_exp.comp (look_meas.const_mul _)).stronglyMeasurable.integral_prod_right'.measurable

lemma soft_int (hθ : 0 ≤ θ) (W : m → k → ℝ) (z : Bel k m Λ) : Integrable (fun u => Real.exp (θ / 2 * look W z u)) F.ν := by
  refine Integrable.of_bound (C := Real.exp (θ / 2 * off W z)) (Real.measurable_exp.comp ((look_meas' W z).const_mul _)).aestronglyMeasurable
    (F.unit.mono fun u hu => ?_)
  rw [Real.norm_of_nonneg (Real.exp_pos _).le]
  exact Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left (look_le W z hu) (by positivity))

lemma one_le_soft (hθ : 0 ≤ θ) (W : m → k → ℝ) (z : Bel k m Λ) : 1 ≤ soft F θ W z := by
  have h := integral_mono (μ := F.ν) (integrable_const 1) (soft_int F hθ W z) fun u =>
    Real.one_le_exp (mul_nonneg (by positivity) (look_nonneg W z u))
  simpa [soft] using h

lemma soft_le (hθ : 0 ≤ θ) (W : m → k → ℝ) (z : Bel k m Λ) {b : ℝ} (hb : ∀ u, u ⬝ᵥ u = 1 → look W z u ≤ b) : soft F θ W z ≤ Real.exp (θ / 2 * b) := by
  have h := integral_mono_ae (μ := F.ν) (soft_int F hθ W z) (integrable_const (Real.exp (θ / 2 * b)))
    (F.unit.mono fun u hu => Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left (hb u hu) (by positivity)))
  simpa [soft] using h

variable (hθ : 0 < θ) (hq : 0 < q) (hc : 0 < c) (hc1 : c ≤ 1)

include hθ hq hc hc1 in
lemma gauge_nonneg (W : m → k → ℝ) (z : Bel k m Λ) : 0 ≤ gauge F θ W z :=
  mul_nonneg (by positivity) (add_nonneg (Real.log_nonneg (one_le_soft F hθ.le W z)) (Real.log_nonneg ((one_le_div hc).2 hc1)))

include hθ hq in
/-- At most the squared operator norm, and a charge for the soft maximum that does not grow with time. -/
lemma gauge_le (W : m → k → ℝ) (z : Bel k m Λ) {b : ℝ} (hb : ∀ u, u ⬝ᵥ u = 1 → look W z u ≤ b) :
    gauge F θ W z ≤ 1 / q * (b + 2 / θ * Real.log (1 / c)) := by
  have h := Real.log_le_log (zero_lt_one.trans_le (one_le_soft F hθ.le W z)) (soft_le F hθ.le W z hb)
  rw [Real.log_exp] at h
  calc gauge F θ W z ≤ 2 / (θ * q) * (θ / 2 * b + Real.log (1 / c)) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    _ = _ := by field_simp

include hθ hq hc in
/-- **The price of standing in for the world needs only the worst direction**, whichever outcome the critic cares about. -/
lemma gauge_cost (W : m → k → ℝ) (z : Bel k m Λ) (s : S) (a : A) :
    swapCost G.v (G.φ s a) W (mean z) ≤ (2 * G.v)⁻¹ * (width G z s a * gauge F θ W z) := by
  have hv := G.v_pos
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  let x : m → ℝ := fun j => G.φ s a ⬝ᵥ (mean z j - W j)
  have hx : ∑ j, (G.φ s a ⬝ᵥ (mean z j - W j)) ^ 2 = x ⬝ᵥ x := Finset.sum_congr rfl fun j _ => pow_two _
  rw [hx]
  have w0 := width_nonneg G z s a
  have key : ∀ u, (u ⬝ᵥ x) ^ 2 ≤ width G z s a * look W z u := fun u => by
    have h := dot_sq_le z.1.1.2 (G.φ s a) (tilt W z u)
    have e : G.φ s a ⬝ᵥ tilt W z u = u ⬝ᵥ x := by
      simp only [dotProduct, tilt, x, mean, Finset.mul_sum, Pi.sub_apply]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
    rwa [e] at h
  rcases w0.eq_or_lt with h0 | w1
  · rw [← h0, zero_mul]
    have hit := F.hit x
    by_contra hn
    have xx : 0 < x ⬝ᵥ x := not_le.1 hn
    have : {u : m → ℝ | q * (x ⬝ᵥ x) ≤ (u ⬝ᵥ x) ^ 2} = ∅ := by
      refine Set.eq_empty_of_forall_notMem fun u hu => ?_
      have h1 := key u; rw [← h0, zero_mul] at h1
      have : 0 < q * (x ⬝ᵥ x) := mul_pos hq xx
      exact absurd (this.trans_le (hu.trans h1)) (lt_irrefl _)
    rw [this, measureReal_empty] at hit; linarith
  set r := x ⬝ᵥ x / width G z s a with hr
  have h1 : c * Real.exp (θ / 2 * (q * r)) ≤ soft F θ W z := by
    let B := {u : m → ℝ | q * (x ⬝ᵥ x) ≤ (u ⬝ᵥ x) ^ 2}
    have mB : MeasurableSet B := measurableSet_le measurable_const (by fun_prop)
    calc c * Real.exp (θ / 2 * (q * r)) ≤ F.ν.real B * Real.exp (θ / 2 * (q * r)) := mul_le_mul_of_nonneg_right (F.hit x) (Real.exp_pos _).le
      _ = ∫ u, B.indicator (fun _ => Real.exp (θ / 2 * (q * r))) u ∂F.ν := by rw [integral_indicator_const _ mB, smul_eq_mul]
      _ ≤ _ := by
        refine integral_mono ((integrable_const _).indicator mB) (soft_int F hθ.le W z) fun u => ?_
        by_cases hu : u ∈ B
        · rw [Set.indicator_of_mem hu]
          refine Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left ?_ (by positivity))
          rw [hr, ← mul_div_assoc, div_le_iff₀ w1, mul_comm (look W z u)]
          exact le_trans hu (key u)
        · rw [Set.indicator_of_notMem hu]; exact (Real.exp_pos _).le
  have h2 := Real.log_le_log (by positivity) h1
  rw [Real.log_mul hc.ne' (Real.exp_pos _).ne', Real.log_exp] at h2
  have h3 : r ≤ gauge F θ W z := by
    have : Real.log (1 / c) = -Real.log c := by rw [one_div, Real.log_inv]
    calc r = 2 / (θ * q) * (θ / 2 * (q * r)) := by field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_left (by rw [this]; linarith) (by positivity)
  have : x ⬝ᵥ x = width G z s a * r := by rw [hr]; field_simp
  rw [this]; exact mul_le_mul_of_nonneg_left h3 w0

/-- One write, seen along one direction. -/
lemma look_step {κ : ℝ} (hκ : 0 ≤ κ) (W : m → k → ℝ) (z : Bel k m Λ) (s : S) (a : A) (y u : m → ℝ) :
    look W ((kdaMemo G κ hκ Q).upd z s a y) u = look W z u
      + (G.v⁻¹ * (∑ j, u j * (y j - G.φ s a ⬝ᵥ W j)) ^ 2
        - (G.v + width G z s a)⁻¹ * (∑ j, u j * (y j - G.φ s a ⬝ᵥ W j) - G.φ s a ⬝ᵥ tilt W z u) ^ 2) := by
  let μ : k → ℝ := fun i => ∑ j, u j * z.1.2 i j
  let w : k → ℝ := fun i => ∑ j, u j * W j i
  have neg : ∀ (P : Matrix k k ℝ) (a b : k → ℝ), Belief.energy P a b = (a - b) ⬝ᵥ P⁻¹ *ᵥ (a - b) := fun P a b => by
    have : a - b = -(b - a) := by abel
    rw [Belief.energy, this, mulVec_neg, neg_dotProduct_neg]
  have e1 : tilt W z u = μ - w := by ext i; simp only [tilt, μ, w, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]
  have dw : G.φ s a ⬝ᵥ w = ∑ j, u j * (G.φ s a ⬝ᵥ W j) := by
    simp only [dotProduct, w, Finset.mul_sum]; rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
  have dμ : G.φ s a ⬝ᵥ μ = ∑ j, u j * (G.φ s a ⬝ᵥ fun i => z.1.2 i j) := by
    simp only [dotProduct, μ, Finset.mul_sum]; rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
  have e2 : tilt W ((kdaMemo G κ hκ Q).upd z s a y) u = μ + (u ⬝ᵥ y - G.φ s a ⬝ᵥ μ) • Belief.gain G.v z.1.1.1 (G.φ s a) - w := by
    ext i
    have h : ∀ j, Belief.stepS G.v (G.φ s a) y z.1.1.1 z.1.2 i j = z.1.2 i j + (y j - G.φ s a ⬝ᵥ fun i => z.1.2 i j) * Belief.gain G.v z.1.1.1 (G.φ s a) i :=
      fun j => congrFun (Belief.stepS_col (v := G.v) (φ := G.φ s a) (P := z.1.1.1) z.1.2 y j) i
    change ∑ j, u j * (Belief.stepS G.v (G.φ s a) y z.1.1.1 z.1.2 i j - W j i) = _
    simp only [h, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul, μ, w]
    have : (u ⬝ᵥ y - G.φ s a ⬝ᵥ μ) * Belief.gain G.v z.1.1.1 (G.φ s a) i =
        ∑ j, u j * ((y j - G.φ s a ⬝ᵥ fun i => z.1.2 i j) * Belief.gain G.v z.1.1.1 (G.φ s a) i) := by
      rw [dμ]; simp only [dotProduct]; rw [← Finset.sum_sub_distrib, Finset.sum_mul]; exact Finset.sum_congr rfl fun j _ => by ring
    change _ = _ + (u ⬝ᵥ y - G.φ s a ⬝ᵥ μ) * _ - _
    rw [this, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have b := Belief.bayes_step (φ := G.φ s a) G.v_pos z.1.1.2 μ w (u ⬝ᵥ y)
  rw [neg, neg, ← e1, ← e2] at b
  have g1 : ∑ j, u j * (y j - G.φ s a ⬝ᵥ W j) = u ⬝ᵥ y - G.φ s a ⬝ᵥ w := by
    rw [dw]; simp only [mul_sub, Finset.sum_sub_distrib]; rfl
  have g2 : ∑ j, u j * (y j - G.φ s a ⬝ᵥ W j) - G.φ s a ⬝ᵥ tilt W z u = u ⬝ᵥ y - G.φ s a ⬝ᵥ μ := by
    rw [g1, e1, dotProduct_sub]; ring
  rw [g2, g1]
  change look W z u + _ = _ + look W ((kdaMemo G κ hκ Q).upd z s a y) u at b
  change _ = _ + (_ - (Belief.spread G.v z.1.1.1 (G.φ s a))⁻¹ * _)
  linarith

/-- In the mean, one write scales the soft maximum by the root of the volume it removes: nothing is multiplied by the number of outputs. -/
lemma soft_write {κ : ℝ} (hκ : 0 ≤ κ) (W : m → k → ℝ) (z : Bel k m Λ) (s : S) (a : A) :
    ∫⁻ y, ENNReal.ofReal (soft F 1 W ((kdaMemo G κ hκ Q).upd z s a y)) ∂(world G W (s, a))
      = ENNReal.ofReal (soft F 1 W z * √(1 + width G z s a / G.v)) := by
  have w0 := width_nonneg G z s a
  have um : Measurable fun y => (kdaMemo G κ hκ Q).upd z s a y :=
    (kdaMemo G κ hκ Q).upd_meas.comp (f := fun y => ((z, (s, a)), y)) (measurable_const.prodMk measurable_id)
  have jm : Measurable fun p : (m → ℝ) × (m → ℝ) => ENNReal.ofReal (Real.exp (1 / 2 * look W ((kdaMemo G κ hκ Q).upd z s a p.1) p.2)) :=
    (Real.measurable_exp.comp ((look_meas.comp (f := fun p : (m → ℝ) × (m → ℝ) => ((W, (kdaMemo G κ hκ Q).upd z s a p.1), p.2))
      ((measurable_const.prodMk (um.comp measurable_fst)).prodMk measurable_snd)).const_mul _)).ennreal_ofReal
  have e1 : ∀ z : Bel k m Λ, ENNReal.ofReal (soft F 1 W z) = ∫⁻ u, ENNReal.ofReal (Real.exp (1 / 2 * look W z u)) ∂F.ν := fun z =>
    ofReal_integral_eq_lintegral_ofReal (soft_int F zero_le_one W z) (Filter.Eventually.of_forall fun u => (Real.exp_pos _).le)
  simp only [e1]
  rw [lintegral_lintegral_swap jm.aemeasurable]
  have e2 : ∀ᵐ u ∂F.ν, ∫⁻ y, ENNReal.ofReal (Real.exp (1 / 2 * look W ((kdaMemo G κ hκ Q).upd z s a y) u)) ∂(world G W (s, a)) =
      ENNReal.ofReal (Real.exp (1 / 2 * look W z u)) * ENNReal.ofReal √(1 + width G z s a / G.v) := F.unit.mono fun u hu => by
    have h := noise_quad G.v_pos w0 (G.φ s a) W hu (G.φ s a ⬝ᵥ tilt W z u)
    have mm : Measurable fun y => ENNReal.ofReal (Real.exp (1 / 2 * look W ((kdaMemo G κ hκ Q).upd z s a y) u)) :=
      jm.comp (f := fun y => (y, u)) (measurable_id.prodMk measurable_const)
    rw [world, Kernel.comap_apply, (model G).lintegral_likK _ _ _ mm, ← h, ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
    refine lintegral_congr fun y => ?_
    change ENNReal.ofReal (Belief.lik G.v (G.φ s a) W y) * _ = _
    rw [mul_left_comm, look_step, mul_add, Real.exp_add, ENNReal.ofReal_mul (Real.exp_pos _).le]
    congr 4; ring
  rw [lintegral_congr_ae e2, lintegral_mul_const' _ _ ENNReal.ofReal_ne_top, ← e1,
    ← ENNReal.ofReal_mul (zero_le_one.trans (one_le_soft F zero_le_one W z))]

include hq in
/-- **In any world, one write raises the gauge by at most what the step teaches**, in the mean, whatever the number of outputs. For `off` it is
`m` times that. -/
lemma gauge_write {κ : ℝ} (hκ : 0 ≤ κ) (W : m → k → ℝ) (z : Bel k m Λ) (s : S) (a : A) :
    Integrable (fun y => gauge F 1 W ((kdaMemo G κ hκ Q).upd z s a y)) (world G W (s, a)) ∧
      ∫ y, gauge F 1 W ((kdaMemo G κ hκ Q).upd z s a y) ∂(world G W (s, a)) ≤ gauge F 1 W z + 1 / q * Real.log (1 + width G z s a / G.v) := by
  have w0 := width_nonneg G z s a
  have hv := G.v_pos
  set f : (m → ℝ) → ℝ := fun y => soft F 1 W ((kdaMemo G κ hκ Q).upd z s a y) with hf
  have um : Measurable fun y => (kdaMemo G κ hκ Q).upd z s a y :=
    (kdaMemo G κ hκ Q).upd_meas.comp (f := fun y => ((z, (s, a)), y)) (measurable_const.prodMk measurable_id)
  have fm : Measurable f := (soft_meas F).comp (f := fun y => (W, (kdaMemo G κ hκ Q).upd z s a y)) (measurable_const.prodMk um)
  have f1 : ∀ y, 1 ≤ f y := fun y => one_le_soft F zero_le_one W _
  have s1 := one_le_soft F zero_le_one W z
  have r0 : 0 < √(1 + width G z s a / G.v) := Real.sqrt_pos.2 (by positivity)
  set M := soft F 1 W z * √(1 + width G z s a / G.v) with hM
  have M0 : 0 < M := mul_pos (by linarith) r0
  have h := soft_write (G := G) (Q := Q) F hκ W z s a
  change ∫⁻ y, ENNReal.ofReal (f y) ∂_ = _ at h
  have fi : Integrable f (world G W (s, a)) := by
    refine ⟨fm.aestronglyMeasurable, ?_⟩
    rw [hasFiniteIntegral_iff_ofReal (Filter.Eventually.of_forall fun y => zero_le_one.trans (f1 y)), h]; exact ENNReal.ofReal_lt_top
  have fv : ∫ y, f y ∂(world G W (s, a)) = M := by
    rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun y => zero_le_one.trans (f1 y)) fm.aestronglyMeasurable, h,
      ENNReal.toReal_ofReal M0.le]
  have li : Integrable (fun y => Real.log (f y)) (world G W (s, a)) := by
    refine fi.mono' (Real.measurable_log.comp fm).aestronglyMeasurable (Filter.Eventually.of_forall fun y => ?_)
    rw [Real.norm_of_nonneg (Real.log_nonneg (f1 y))]
    exact (Real.log_le_sub_one_of_pos (by linarith [f1 y])).trans (by linarith)
  have lv : ∫ y, Real.log (f y) ∂(world G W (s, a)) ≤ Real.log M := by
    have : ∀ y, Real.log (f y) ≤ f y / M + (Real.log M - 1) := fun y => by
      have p : 0 < f y := by linarith [f1 y]
      have := Real.log_le_sub_one_of_pos (div_pos p M0)
      rw [Real.log_div p.ne' M0.ne'] at this; linarith
    have h2 := integral_mono li ((fi.div_const M).add (integrable_const (Real.log M - 1))) this
    have h3 : ∫ y, (f y / M + (Real.log M - 1)) ∂(world G W (s, a)) = Real.log M := by
      rw [integral_add (fi.div_const M) (integrable_const _), integral_div, fv, div_self M0.ne']; simp
    exact h2.trans h3.le
  have lM : Real.log M = Real.log (soft F 1 W z) + 1 / 2 * Real.log (1 + width G z s a / G.v) := by
    rw [hM, Real.log_mul (by linarith) r0.ne', Real.log_sqrt (by positivity)]; ring
  refine ⟨(li.add (integrable_const _)).const_mul _, ?_⟩
  change ∫ y, 2 / (1 * q) * (Real.log (f y) + Real.log (1 / c)) ∂_ ≤ _
  rw [integral_const_mul, integral_add li (integrable_const _)]
  simp only [integral_const, probReal_univ, one_smul]
  calc _ ≤ 2 / (1 * q) * (Real.log (soft F 1 W z) + 1 / 2 * Real.log (1 + width G z s a / G.v) + Real.log (1 / c)) :=
        mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    _ = _ := by unfold gauge; field_simp; ring

end Gauge

/-! ### 4. The loss, with any score of how wrong the memory is -/

section Loss

open Bamdp.Gaussian Bamdp.Frozen

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C κ L ℓ q c θ : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ}

/-- `e` is large enough to pay for standing in for the world `W`. -/
def Pays (G : Setup S A k m) (W : m → k → ℝ) (e : Bel k m Λ → ℝ) : Prop :=
  (∀ z, 0 ≤ e z) ∧ ∀ z s a, swapCost G.v (G.φ s a) W (mean z) ≤ (2 * G.v)⁻¹ * (width G z s a * e z)

/-- The KDA memory against the world `W`, scored by `e`. -/
noncomputable def ledger (hκ : 0 < κ) (hℓ : 0 < ℓ) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hL0 : 0 ≤ L) (Q : Notes S A (m → ℝ) Λ)
    (W : m → k → ℝ) {e : Bel k m Λ → ℝ} (he : Pays G W e) {ω : ℝ} (hω : 0 < ω) :
    Ledger (kdaMemo G κ hκ.le Q) (world G W) κ (κ * slack ℓ) ℓ :=
  { kdaLedger hκ hℓ hL hL0 Q W hω with
    e := fun z => e z + ω
    e_pos := fun z => add_pos_of_nonneg_of_pos (he.1 z) hω
    K := fun z s a => swapCost G.v (G.φ s a) W (mean z)
    stand := fun z s a => gauss_stand G κ hκ.le Q W z s a
    cost := fun z s a => by
      have hv := G.v_pos
      have h := mul_le_mul_of_nonneg_left (he.2 z s a) hκ.le
      have w := width_nonneg G z s a
      change κ * _ ≤ (e z + ω) * (κ / (2 * G.v) * width G z s a)
      refine h.trans ?_
      have e1 : κ * ((2 * G.v)⁻¹ * (width G z s a * e z)) = e z * (κ / (2 * G.v) * width G z s a) := by field_simp
      rw [e1]
      exact mul_le_mul_of_nonneg_right (le_add_of_nonneg_right hω.le) (by positivity) }

/-- A write raises `e` by at most `g` times what it teaches. -/
def Grows (G : Setup S A k m) (κ : ℝ) (hκ : 0 ≤ κ) (Q : Notes S A (m → ℝ) Λ) (W : m → k → ℝ) (e : Bel k m Λ → ℝ) (g : ℝ) : Prop :=
  ∀ z s a, Integrable (fun y => e ((kdaMemo G κ hκ Q).upd z s a y)) (world G W (s, a)) ∧
    ∫ y, e ((kdaMemo G κ hκ Q).upd z s a y) ∂(world G W (s, a)) ≤ e z + g * Real.log (1 + width G z s a / G.v)

noncomputable def tally (hκ : 0 < κ) (hℓ : 0 < ℓ) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hL0 : 0 ≤ L) (W : m → k → ℝ) {e : Bel k m Λ → ℝ}
    (he : Pays G W e) {g : ℝ} (hg : 0 ≤ g) (hw : Grows G κ hκ.le Q W e g) {ω : ℝ} (hω : 0 < ω)
    (c : Claims τ (kdaMemo G κ hκ.le Q) E) : Tally c (ledger hκ hℓ hL hL0 Q W he hω) where
  acc n x := starts H n x.2.2.2 * (e x.2.1 + ω + g * room G.v L n x.2.1.1.1.1)
  nonneg n x := by
    have h1 := he.1 x.2.1
    have h2 := room_nonneg G.v_pos hL0 x.2.1.1.1.2 n
    positivity
  int n x := by
    simp only [next_live, next_clock]
    have h1 := (hw x.2.1 x.1 (c.play x)).1
    exact (((h1.add (integrable_const _)).add
      (integrable_const (g * room G.v L n (Belief.stepP G.v (G.φ x.1 (c.play x)) x.2.1.1.1.1)))).const_mul _)
  step n x := by
    simp only [next_live, next_clock]
    have h1 := hw x.2.1 x.1 (c.play x)
    have h2 := room_step (φ := G.φ x.1 (c.play x)) G.v_pos (hL x.1 (c.play x)) x.2.1.1.1.2 n
    set c' := if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1
    have e1 : ∀ y, e ((kdaMemo G κ hκ.le Q).upd x.2.1 x.1 (c.play x) y) + ω
        + g * room G.v L n ((kdaMemo G κ hκ.le Q).upd x.2.1 x.1 (c.play x) y).1.1.1 =
        e ((kdaMemo G κ hκ.le Q).upd x.2.1 x.1 (c.play x) y)
          + (ω + g * room G.v L n (Belief.stepP G.v (G.φ x.1 (c.play x)) x.2.1.1.1.1)) := fun y => add_assoc _ _ _
    simp only [e1]
    rw [integral_const_mul, integral_add h1.1 (integrable_const _)]
    simp only [integral_const, probReal_univ, one_smul]
    have s1 : (starts H (n + 1) x.2.2.2 : ℝ) = (if x.2.2.2 = H then 1 else 0) + starts H n c' := by rw [starts]; push_cast; rfl
    rw [s1, add_mul]
    have r1 := room_nonneg G.v_pos hL0 x.2.1.1.1.2 (n + 1)
    refine add_le_add ?_ (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
    · change (if x.2.2.2 = H then e x.2.1 + ω else 0) ≤ _
      split_ifs
      · rw [one_mul]; exact le_add_of_nonneg_right (mul_nonneg hg r1)
      · rw [zero_mul]
    · have h3 := mul_le_mul_of_nonneg_left h2 hg
      have h4 := h1.2
      change _ ≤ e x.2.1 + _ * Real.log (1 + G.φ x.1 (c.play x) ⬝ᵥ x.2.1.1.1.1 *ᵥ G.φ x.1 (c.play x) / G.v) at h4
      linarith

variable [Finite A] [Nonempty A]

/-- `claims_loss` for the KDA memory and any score. -/
theorem score_claims (hκ : 0 < κ) (hℓ : 0 < ℓ) (hC : 0 < C) (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L)
    (c : Claims τ (kdaMemo G κ hκ.le Q) E) (z0 : Bel k m Λ) (N : ℕ) (W : m → k → ℝ) {e : Bel k m Λ → ℝ} (he : Pays G W e) {g : ℝ} (hg : 0 ≤ g)
    (hw : Grows G κ hκ.le Q W e g) {b : ℝ} (hbC : b ≤ C) (hopt : ∀ ω > 0, ∀ z, b ≤ c.V z H s0 + H * c.under z + (e z + ω) / κ * (C ^ 2 / 8)) :
    N * b - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C ^ 2 / (6 * κ) * (N * (e z0 + g * room G.v L (N * H) z0.1.1.1))
        + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + visited W c (s0, z0, z0, H) (N * H) := by
  refine le_of_forall_pos_le_add fun δ hδ => ?_
  have hω : 0 < δ * (6 * κ) / (C ^ 2 * (N + 1)) := by positivity
  have h := claims_loss (tally hκ hℓ hL hL0 W he hg hw hω c) hC hκ (mul_nonneg hκ.le (slack_nonneg hℓ)) hℓ hH hbC (hopt _ hω) z0 N
  refine h.trans ?_
  change C ^ 2 / (6 * κ) * (starts H (N * H) H * (e z0 + δ * (6 * κ) / (C ^ 2 * (N + 1)) + g * room G.v L (N * H) z0.1.1.1))
    + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + visited W c (s0, z0, z0, H) (N * H) ≤ _
  rw [starts_eq hH]
  have e1 : C ^ 2 / (6 * κ) * (N * (e z0 + δ * (6 * κ) / (C ^ 2 * (N + 1)) + g * room G.v L (N * H) z0.1.1.1)) =
      C ^ 2 / (6 * κ) * (N * (e z0 + g * room G.v L (N * H) z0.1.1.1)) + δ * (N / (N + 1)) := by field_simp; ring
  have h1 : (N : ℝ) / (N + 1) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
  have h2 := mul_le_mul_of_nonneg_left h1 hδ.le
  rw [e1]; linarith

lemma gauge_pays (F : Fan m q c) (hθ : 0 < θ) (hq : 0 < q) (hc : 0 < c) (hc1 : c ≤ 1) (W : m → k → ℝ) :
    Pays G W (gauge F θ W : Bel k m Λ → ℝ) := ⟨gauge_nonneg F hθ hq hc hc1 W, gauge_cost F hθ hq hc W⟩

/-- Squared operator norm of `W - S`, in units of the belief. -/
noncomputable def far (W : m → k → ℝ) (z : Bel k m Λ) : ℝ := ⨆ u : {u : m → ℝ // u ⬝ᵥ u = 1}, look W z u

lemma look_le_far (W : m → k → ℝ) (z : Bel k m Λ) {u : m → ℝ} (hu : u ⬝ᵥ u = 1) : look W z u ≤ far W z :=
  le_ciSup (f := fun u : {u : m → ℝ // u ⬝ᵥ u = 1} => look W z u) ⟨off W z, by rintro _ ⟨u, rfl⟩; exact look_le W z u.2⟩ ⟨u, hu⟩

lemma far_le [Nonempty m] (W : m → k → ℝ) (z : Bel k m Λ) : far W z ≤ off W z := by
  have : Nonempty {u : m → ℝ // u ⬝ᵥ u = 1} := ⟨⟨Pi.single (Classical.arbitrary m) 1, by simp⟩⟩
  exact ciSup_le fun u => look_le W z u.2

/-- What the soft maximum adds, once: `2 m log ((1 + s) / s)`. -/
noncomputable def toll (m : Type*) [Fintype m] (s : ℝ) : ℝ := 2 * (Fintype.card m * Real.log ((1 + s) / s))

lemma toll_eq (s : ℝ) : 2 * Real.log (1 / (s / (1 + s)) ^ Fintype.card m) = toll m s := by
  rw [toll, one_div, ← inv_pow, inv_div, Real.log_pow]

/-- `value_loss`, against the best episode. -/
theorem value_loss_best [Nonempty m] (hκ : 0 < κ) (hℓ : 0 < ℓ) (hC : 0 < C) (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L)
    {s : ℝ} (hs : 0 < s) (hs1 : s < 1) (c : Critic τ (kdaMemo G κ hκ.le Q) E) (z0 : Bel k m Λ) (N : ℕ) (W : m → k → ℝ) :
    N * best τ (world G W) H s0 - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C ^ 2 / (6 * κ) * (N * (1 / (1 - s ^ 2) * (far W z0 + toll m s) + 1 / (1 - s ^ 2) * room G.v L (N * H) z0.1.1.1))
        + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + visited W c.toClaims (s0, z0, z0, H) (N * H) := by
  obtain ⟨F⟩ := exists_fan m hs hs1
  have hq : 0 < 1 - s ^ 2 := by nlinarith
  have r1 : s / (1 + s) ≤ 1 := (div_le_one (by linarith)).2 (by linarith)
  have hc : 0 < (s / (1 + s)) ^ Fintype.card m := by positivity
  have hc1 : (s / (1 + s)) ^ Fintype.card m ≤ 1 := pow_le_one₀ (by positivity) r1
  have pays : Pays G W (gauge F 1 W : Bel k m Λ → ℝ) := gauge_pays F one_pos hq hc hc1 W
  have h := score_claims hκ hℓ hC hH hL0 hL c.toClaims z0 N W pays (one_div_nonneg.2 hq.le) (fun z s a => gauge_write F hq hκ.le W z s a)
    ((best_le_cap (T := world G W) E H s0 E.start).trans (E.cap_le E.start))
    fun ω hω z => optimism (T := world G W) c hC (z := z) (div_pos ((ledger hκ hℓ hL hL0 Q W pays hω).e_pos z) hκ)
      ((ledger hκ hℓ hL hL0 Q W pays hω).stand z) (cost_form _ hκ z)
  have g0 := gauge_le F one_pos hq W z0 (fun u hu => look_le_far W z0 hu)
  rw [div_one, toll_eq s] at g0
  have h2 : C ^ 2 / (6 * κ) * (N * (gauge F 1 W z0 + 1 / (1 - s ^ 2) * room G.v L (N * H) z0.1.1.1)) ≤
      C ^ 2 / (6 * κ) * (N * (1 / (1 - s ^ 2) * (far W z0 + toll m s) + 1 / (1 - s ^ 2) * room G.v L (N * H) z0.1.1.1)) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (add_le_add_left g0 _) (Nat.cast_nonneg _)) (by positivity)
  linarith

/-- **One world, any outcome size.** As `kda_loss`, with `(far W z0 + toll m s + J) / (1 - s²)` in place of `off W z0 + m J`: the number of
outputs is added to the information, not multiplied by it. `s` in `(0, 1)` is free. -/
theorem value_loss [Nonempty m] (hκ : 0 < κ) (hℓ : 0 < ℓ) (hC : 0 < C) (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L)
    {s : ℝ} (hs : 0 < s) (hs1 : s < 1) (c : Critic τ (kdaMemo G κ hκ.le Q) E) (z0 : Bel k m Λ) (N : ℕ) (W : m → k → ℝ)
    (π : Policy A (ℝ × (m → ℝ))) :
    (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C ^ 2 / (6 * κ) * (N * (1 / (1 - s ^ 2) * (far W z0 + toll m s) + 1 / (1 - s ^ 2) * room G.v L (N * H) z0.1.1.1))
        + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + visited W c.toClaims (s0, z0, z0, H) (N * H) :=
  (sub_le_sub_right (ret_le_episodes (T := world G W) E N π) _).trans (value_loss_best hκ hℓ hC hH hL0 hL hs hs1 c z0 N W)

/-- **The rate in one world**, for `κ` tuned with a guess `β ≥ (|W - S₀|² + 2 m log ((1 + s) / s) + J) / (1 - s²)`, operator norm. -/
theorem value_rate [Nonempty m] {β J : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) {s : ℝ} (hs : 0 < s) (hs1 : s < 1) (z0 : Bel k m Λ) (hroom : room G.v L (N * H) z0.1.1.1 ≤ J)
    (c : Critic τ (kdaMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) E) (W : m → k → ℝ)
    (hW : 1 / (1 - s ^ 2) * (far W z0 + toll m s) + 1 / (1 - s ^ 2) * J ≤ β) (π : Policy A (ℝ × (m → ℝ))) :
    (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + visited W c.toClaims (s0, z0, z0, H) (N * H) :=
  (value_loss (scale_pos hC hℓ hβ hJ hN) hℓ hC hH hL0 hL hs hs1 c z0 N W π).trans
    (add_le_add_left (rate_le hC hℓ hβ hJ hN hroom (one_div_nonneg.2 (by nlinarith)) hW) _)

end Loss

/-! ### 5. The mean over the prior -/

section Chi

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m]

lemma vec_meas (P : Matrix k k ℝ) (μ : k → ℝ) : Measurable (Belief.normalVec P μ) := by
  unfold Belief.normalVec Belief.energy
  exact ((Real.measurable_exp.comp (((Bamdp.Gaussian.meas_dot (by fun_prop) (Bamdp.Gaussian.meas_mulVec measurable_const
    (by fun_prop))).neg).div_const 2))).const_mul _

/-- An exponential of a square is a mean of exponentials of linear forms, in `k` dimensions. -/
lemma linearise_vec (h : k → ℝ) :
    ∫⁻ t, ENNReal.ofReal (Belief.normalVec (1 : Matrix k k ℝ) 0 t) * ENNReal.ofReal (Real.exp (h ⬝ᵥ t)) = ENNReal.ofReal (Real.exp ((h ⬝ᵥ h) / 2)) := by
  have e : ∀ t, ENNReal.ofReal (Belief.normalVec (1 : Matrix k k ℝ) 0 t) * ENNReal.ofReal (Real.exp (h ⬝ᵥ t)) =
      ENNReal.ofReal (Belief.normalVec (1 : Matrix k k ℝ) h t) * ENNReal.ofReal (Real.exp ((h ⬝ᵥ h) / 2)) := fun t => by
    have := normalVec_tilt (P := (1 : Matrix k k ℝ)) PosDef.one 0 h t
    rw [ofReal_mul_exp (normalVec_nonneg' _ _ _), ofReal_mul_exp (normalVec_nonneg' _ _ _)]
    simpa using congrArg ENNReal.ofReal this
  simp only [e]
  exact lint_one (Belief.normalVec_integral PosDef.one _) (normalVec_nonneg' _ _) _

/-- The mean of the exponential of a squared length under the standard normal vector. -/
lemma chi {θ : ℝ} (hθ : θ < 1) :
    ∫⁻ t, ENNReal.ofReal (Belief.normalVec (1 : Matrix k k ℝ) 0 t) * ENNReal.ofReal (Real.exp (θ * (t ⬝ᵥ t) / 2))
      = ENNReal.ofReal ((√(1 - θ))⁻¹ ^ Fintype.card k) := by
  have h : 0 < 1 - θ := sub_pos.2 hθ
  have hP : ((1 - θ)⁻¹ • (1 : Matrix k k ℝ)).PosDef := PosDef.one.smul (inv_pos.2 h)
  have e : ∀ t, ENNReal.ofReal (Belief.normalVec (1 : Matrix k k ℝ) 0 t) * ENNReal.ofReal (Real.exp (θ * (t ⬝ᵥ t) / 2)) =
      ENNReal.ofReal (Belief.normalVec ((1 - θ)⁻¹ • (1 : Matrix k k ℝ)) 0 t) * ENNReal.ofReal ((√(1 - θ))⁻¹ ^ Fintype.card k) := fun t => by
    rw [← ENNReal.ofReal_mul (normalVec_nonneg' _ _ _), ← ENNReal.ofReal_mul (normalVec_nonneg' _ _ _)]
    refine congrArg ENNReal.ofReal ?_
    have i1 : ((1 - θ)⁻¹ • (1 : Matrix k k ℝ))⁻¹ = (1 - θ) • 1 := by
      refine inv_eq_right_inv ?_
      rw [smul_mul_smul_comm, inv_mul_cancel₀ h.ne', one_smul, one_mul]
    have s0 : 0 < √(1 - θ) := Real.sqrt_pos.2 h
    have d1 : √((1 - θ)⁻¹ • (1 : Matrix k k ℝ)).det = (√(1 - θ))⁻¹ ^ Fintype.card k := by
      rw [det_smul, det_one, mul_one, Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity), ← mul_pow, ← mul_inv, Real.mul_self_sqrt h.le]
    unfold Belief.normalVec Belief.energy
    rw [i1, d1, det_one, inv_one, Real.sqrt_one, sub_zero, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, mul_assoc, ← Real.exp_add]
    have : -(t ⬝ᵥ t) / 2 + θ * (t ⬝ᵥ t) / 2 = -((1 - θ) * (t ⬝ᵥ t)) / 2 := by ring
    rw [this]
    have : 0 < (√(1 - θ))⁻¹ ^ Fintype.card k := by positivity
    field_simp
  simp only [e]
  exact lint_one (Belief.normalVec_integral hP _) (normalVec_nonneg' _ _) _

end Chi

section Prior

open Bamdp.Gaussian Bamdp.Frozen

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C κ L ℓ q c θ : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ}

lemma belief_meas' (P : Matrix k k ℝ) (S : Matrix k m ℝ) : Measurable (Belief.belief P S) :=
  Finset.measurable_prod _ fun j _ => (vec_meas _ _).comp (measurable_pi_apply j)

/-- Seen along one direction, a world drawn from a belief is `k` squared standard normals away from its centre, whatever `m` is. -/
lemma look_mgf (hθ : 0 ≤ θ) (h1 : θ < 1) (z : Bel k m Λ) {u : m → ℝ} (hu : u ⬝ᵥ u = 1) :
    ∫⁻ W, ENNReal.ofReal (Belief.belief z.1.1.1 z.1.2 W) * ENNReal.ofReal (Real.exp (θ / 2 * look W z u))
      = ENNReal.ofReal ((√(1 - θ))⁻¹ ^ Fintype.card k) := by
  obtain ⟨⟨⟨P, hP⟩, S'⟩, t0⟩ := z
  obtain ⟨y, hy, hyP⟩ := Belief.exists_factor hP.inv
  have uy : IsUnit y.det := isUnit_iff_ne_zero.2 hy
  have Pe : P = y⁻¹ * (y⁻¹)ᵀ := by
    rw [← nonsing_inv_nonsing_inv P ((Matrix.isUnit_iff_isUnit_det _).1 hP.isUnit), hyP, Matrix.mul_inv_rev, transpose_nonsing_inv]
  have yPy : y * P * yᵀ = 1 := by
    rw [Pe, ← mul_assoc, mul_nonsing_inv _ uy, one_mul, transpose_nonsing_inv, nonsing_inv_mul _ (by rwa [det_transpose])]
  let z : Bel k m Λ := ⟨⟨⟨P, hP⟩, S'⟩, t0⟩
  let d : (m → k → ℝ) → k → ℝ := fun W => tilt W z u
  have lk : ∀ W, look W z u = (y *ᵥ d W) ⬝ᵥ (y *ᵥ d W) := fun W => by
    change d W ⬝ᵥ P⁻¹ *ᵥ d W = _
    rw [hyP, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]
  have dm : Measurable d := measurable_pi_iff.2 fun i => by unfold d tilt; fun_prop
  have ym : Measurable fun W => y *ᵥ d W := meas_mulVec measurable_const dm
  have bm := belief_meas' P S'
  have nm := vec_meas (1 : Matrix k k ℝ) 0
  change ∫⁻ W, ENNReal.ofReal (Belief.belief P S' W) * ENNReal.ofReal (Real.exp (θ / 2 * look W z u)) = _
  have e1 : ∀ W, ENNReal.ofReal (Belief.belief P S' W) * ENNReal.ofReal (Real.exp (θ / 2 * look W z u)) =
      ∫⁻ t, ENNReal.ofReal (Belief.normalVec (1 : Matrix k k ℝ) 0 t) *
        (ENNReal.ofReal (Belief.belief P S' W) * ENNReal.ofReal (Real.exp ((√θ • (t ᵥ* y)) ⬝ᵥ d W))) := fun W => by
    have a : ∀ t, ENNReal.ofReal (Belief.normalVec (1 : Matrix k k ℝ) 0 t) *
        (ENNReal.ofReal (Belief.belief P S' W) * ENNReal.ofReal (Real.exp ((√θ • (t ᵥ* y)) ⬝ᵥ d W))) =
        ENNReal.ofReal (Belief.belief P S' W) *
          (ENNReal.ofReal (Belief.normalVec (1 : Matrix k k ℝ) 0 t) * ENNReal.ofReal (Real.exp ((√θ • (y *ᵥ d W)) ⬝ᵥ t))) := fun t => by
      have : (√θ • (t ᵥ* y)) ⬝ᵥ d W = (√θ • (y *ᵥ d W)) ⬝ᵥ t := by
        rw [smul_dotProduct, smul_dotProduct, ← dotProduct_mulVec, dotProduct_comm t]
      rw [this]; ring
    simp only [a]
    rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, linearise_vec, smul_dotProduct, dotProduct_smul, smul_smul, ← lk W, smul_eq_mul,
      Real.mul_self_sqrt hθ]
    congr 3; ring
  simp only [e1]
  rw [lintegral_lintegral_swap (Measurable.aemeasurable ?_)]
  swap
  · refine (nm.comp measurable_snd).ennreal_ofReal.mul ((bm.comp measurable_fst).ennreal_ofReal.mul (Real.measurable_exp.comp ?_).ennreal_ofReal)
    exact meas_dot (by fun_prop) (dm.comp measurable_fst)
  rw [← chi h1]
  refine lintegral_congr fun t => ?_
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  congr 1
  refine (belief_mgf hP S' hu _).trans ?_
  congr 2
  rw [mulVec_smul, smul_dotProduct, dotProduct_smul, smul_smul, Real.mul_self_sqrt hθ, smul_eq_mul]
  have : (t ᵥ* y) ⬝ᵥ (P *ᵥ (t ᵥ* y)) = t ⬝ᵥ t := by
    rw [← mulVec_transpose y t, mulVec_mulVec, ← vecMul_transpose, transpose_transpose, ← dotProduct_mulVec, mulVec_mulVec, ← mul_assoc, yPy, one_mulVec]
  rw [this]

/-- What a mean score costs over the prior. -/
noncomputable def share (k m : Type*) [Fintype k] [Fintype m] (θ s : ℝ) : ℝ :=
  1 / ((1 - s ^ 2) * θ) * (Fintype.card k * Real.log (1 / (1 - θ)) + toll m s)

lemma soft_mean (F : Fan m q c) (hθ : 0 ≤ θ) (h1 : θ < 1) (z : Bel k m Λ) (s : S) :
    ∫⁻ W, ENNReal.ofReal (soft F θ W z) ∂(drawn G z s) = ENNReal.ofReal ((√(1 - θ))⁻¹ ^ Fintype.card k) := by
  have sm : Measurable fun W : m → k → ℝ => soft F θ W z := (soft_meas F).comp (f := fun W => (W, z)) (measurable_id.prodMk measurable_const)
  rw [drawn, (model G).lintegral_postK _ sm.ennreal_ofReal]
  have lm : Measurable fun p : (m → k → ℝ) × (m → ℝ) => look p.1 z p.2 :=
    look_meas.comp (f := fun p : (m → k → ℝ) × (m → ℝ) => ((p.1, z), p.2)) ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
  have e : ∀ W, ENNReal.ofReal ((model G).belief (s, z.1) W) * ENNReal.ofReal (soft F θ W z) =
      ∫⁻ u, ENNReal.ofReal (Belief.belief z.1.1.1 z.1.2 W) * ENNReal.ofReal (Real.exp (θ / 2 * look W z u)) ∂F.ν := fun W => by
    rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, soft, ofReal_integral_eq_lintegral_ofReal (soft_int F hθ W z)
      (Filter.Eventually.of_forall fun u => (Real.exp_pos _).le)]; rfl
  simp only [e]
  rw [lintegral_lintegral_swap (Measurable.aemeasurable ?_)]
  · rw [lintegral_congr_ae (F.unit.mono fun u hu => look_mgf hθ h1 z hu), lintegral_const, measure_univ, mul_one]
  · exact ((belief_meas' _ _).comp measurable_fst).ennreal_ofReal.mul (Real.measurable_exp.comp (lm.const_mul _)).ennreal_ofReal

/-- The mean score of a world drawn from a belief, against the centre of that belief. -/
lemma gauge_mean (F : Fan m q c) (hθ : 0 < θ) (h1 : θ < 1) (hq : 0 < q) (hc : 0 < c) (hc1 : c ≤ 1) (z : Bel k m Λ) (s : S) :
    ∫⁻ W, ENNReal.ofReal (gauge F θ W z) ∂(drawn G z s) ≤
      ENNReal.ofReal (1 / (q * θ) * (Fintype.card k * Real.log (1 / (1 - θ)) + 2 * Real.log (1 / c))) := by
  have h2 : 0 < 1 - θ := sub_pos.2 h1
  have sm : Measurable fun W : m → k → ℝ => soft F θ W z := (soft_meas F).comp (f := fun W => (W, z)) (measurable_id.prodMk measurable_const)
  set M := (√(1 - θ))⁻¹ ^ Fintype.card k with hM
  have M0 : 0 < M := by have := Real.sqrt_pos.2 h2; positivity
  have mean := soft_mean (G := G) F hθ.le h1 z s
  have i1 : Integrable (fun W => soft F θ W z) (drawn G z s) := by
    refine ⟨sm.aestronglyMeasurable, ?_⟩
    rw [hasFiniteIntegral_iff_ofReal (Filter.Eventually.of_forall fun W => zero_le_one.trans (one_le_soft F hθ.le W z)), mean]
    exact ENNReal.ofReal_lt_top
  have e1 : ∫ W, soft F θ W z ∂(drawn G z s) = M := by
    rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun W => zero_le_one.trans (one_le_soft F hθ.le W z)) sm.aestronglyMeasurable,
      mean, ENNReal.toReal_ofReal M0.le]
  -- the logarithm lies below its tangent at the mean
  have tan : ∀ W, gauge F θ W z ≤ 2 / (θ * q) * (soft F θ W z / M - 1 + Real.log M + Real.log (1 / c)) := fun W => by
    have p := zero_lt_one.trans_le (one_le_soft F hθ.le W z)
    have := Real.log_le_sub_one_of_pos (div_pos p M0)
    rw [Real.log_div p.ne' M0.ne'] at this
    exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  have i2 : Integrable (fun W => 2 / (θ * q) * (soft F θ W z / M - 1 + Real.log M + Real.log (1 / c))) (drawn G z s) :=
    ((((i1.div_const _).sub (integrable_const _)).add (integrable_const _)).add (integrable_const _)).const_mul _
  refine (lintegral_mono fun W => ENNReal.ofReal_le_ofReal (tan W)).trans ?_
  rw [← ofReal_integral_eq_lintegral_ofReal i2 (Filter.Eventually.of_forall fun W => (gauge_nonneg F hθ hq hc hc1 W z).trans (tan W))]
  refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
  have e2 : ∀ W, soft F θ W z / M - 1 + Real.log M + Real.log (1 / c) = soft F θ W z / M + (-1 + Real.log M + Real.log (1 / c)) := fun W => by ring
  simp only [e2]
  rw [integral_const_mul, integral_add (i1.div_const _) (integrable_const _), integral_div, e1]
  simp only [integral_const, probReal_univ, one_smul]
  have e3 : Real.log M = Fintype.card k * Real.log (1 / (1 - θ)) / 2 := by
    rw [hM, Real.log_pow, Real.log_inv, Real.log_sqrt h2.le, one_div (1 - θ), Real.log_inv]; ring
  rw [div_self M0.ne', e3]
  field_simp
  ring

end Prior

section Over

open Bamdp.Gaussian Bamdp.Frozen

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C κ L ℓ q c θ : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ}
variable [Finite A] [Nonempty A]

variable (G Q) in
/-- The score `f` of memory against world at the episode starts among the next `n` steps, summed, in the mean over the agent's life in `W`. -/
noncomputable def strew (f : (m → k → ℝ) × Bel k m Λ → ℝ) (hκ : 0 ≤ κ) (c : Claims τ (kdaMemo G κ hκ Q) E) :
    ℕ → (m → k → ℝ) × Full S (Bel k m Λ) → ℝ≥0∞
  | 0, _ => 0
  | n + 1, q => (if q.2.2.2.2 = H then ENNReal.ofReal (f (q.1, q.2.2.1)) else 0)
      + ∫⁻ y, strew f hκ c n (q.1, next τ (kdaMemo G κ hκ Q) H q.2 (c.play q.2) y) ∂((model G).likK (q.1, (q.2.1, c.play q.2)))

variable {f : (m → k → ℝ) × Bel k m Λ → ℝ} (hf : Measurable f) (hκ : 0 ≤ κ) (c : Claims τ (kdaMemo G κ hκ Q) E)

lemma strew_next (n : ℕ) (h : Measurable (strew G Q f hκ c n)) : Measurable fun r : ((m → k → ℝ) × Full S (Bel k m Λ)) × (m → ℝ) =>
    strew G Q f hκ c n (r.1.1, next τ (kdaMemo G κ hκ Q) H r.1.2 (c.play r.1.2) r.2) :=
  h.comp (measurable_fst.fst.prodMk ((next_meas H).comp ((measurable_fst.snd.prodMk ((play_meas c).comp measurable_fst.snd)).prodMk measurable_snd)))

include hf in
lemma strew_meas (n : ℕ) : Measurable (strew G Q f hκ c n) := by
  induction n with
  | zero => exact measurable_const
  | succ n ih =>
    have g : Measurable fun q : (m → k → ℝ) × Full S (Bel k m Λ) => (q.1, (q.2.1, c.play q.2)) :=
      measurable_fst.prodMk (measurable_snd.fst.prodMk ((play_meas c).comp measurable_snd))
    refine Measurable.add (Measurable.ite (measurable_snd.snd.snd.snd (MeasurableSet.singleton H))
      (hf.comp (measurable_fst.prodMk measurable_snd.snd.fst)).ennreal_ofReal measurable_const) ?_
    exact (strew_next hκ c n ih).lintegral_kernel_prod_right' (κ := (model G).likK.comap _ g)

/-- A score at most affine in `off` sums to something finite in every world. -/
lemma strew_le {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : ∀ W z, f (W, z) ≤ a * off W z + b) (n : ℕ) (q : (m → k → ℝ) × Full S (Bel k m Λ)) :
    strew G Q f hκ c n q ≤ ENNReal.ofReal a * spread G Q hκ c n q + starts H n q.2.2.2.2 * ENNReal.ofReal b := by
  induction n generalizing q with
  | zero => simp [strew]
  | succ n ih =>
    have sm := (spread_next hκ c n (spread_meas hκ c n)).comp (f := fun y : m → ℝ => (q, y)) (measurable_const.prodMk measurable_id)
    have h1 : ∫⁻ y, strew G Q f hκ c n (q.1, next τ (kdaMemo G κ hκ Q) H q.2 (c.play q.2) y) ∂((model G).likK (q.1, (q.2.1, c.play q.2))) ≤
        ENNReal.ofReal a * ∫⁻ y, spread G Q hκ c n (q.1, next τ (kdaMemo G κ hκ Q) H q.2 (c.play q.2) y) ∂((model G).likK (q.1, (q.2.1, c.play q.2)))
          + starts H n (if q.2.2.2.2 ≤ 1 then H else q.2.2.2.2 - 1) * ENNReal.ofReal b := by
      refine (lintegral_mono fun y => ih _).trans (le_of_eq ?_)
      simp only [next_clock]
      rw [lintegral_add_right _ measurable_const, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_const, measure_univ, mul_one]
    have h2 : (if q.2.2.2.2 = H then ENNReal.ofReal (f (q.1, q.2.2.1)) else 0) ≤
        ENNReal.ofReal a * (if q.2.2.2.2 = H then ENNReal.ofReal (off q.1 q.2.2.1) else 0) + (if q.2.2.2.2 = H then ENNReal.ofReal b else 0) := by
      split_ifs
      · have o0 : 0 ≤ off q.1 q.2.2.1 := apart_nonneg q.2.2.1.1.1.2 _ _
        rw [← ENNReal.ofReal_mul ha, ← ENNReal.ofReal_add (mul_nonneg ha o0) hb]
        exact ENNReal.ofReal_le_ofReal (hab _ _)
      · simp
    simp only [strew, spread]
    refine (add_le_add h2 h1).trans (le_of_eq ?_)
    rw [starts]
    split_ifs <;> push_cast <;> ring

/-- By Bayes' rule the mean score is bounded by the same number again at every later episode start, whatever the agent does. -/
lemma strew_mean {b : ℝ≥0∞} (hf : Measurable f) (hb : ∀ z s, ∫⁻ W, ENNReal.ofReal (f (W, z)) ∂(drawn G z s) ≤ b) (n : ℕ) (x : Full S (Bel k m Λ)) :
    ∫⁻ W, strew G Q f hκ c n (W, x) ∂(drawn G x.2.1 x.1) ≤ starts H n x.2.2.2 * b := by
  induction n generalizing x with
  | zero => simp [strew, starts]
  | succ n ih =>
    have sm := (strew_next hκ c n (strew_meas hf hκ c n)).comp (f := fun p : (m → k → ℝ) × (m → ℝ) => ((p.1, x), p.2))
      ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
    have by' := (model G).bayes_test (x.1, x.2.1.1) (c.play x) sm
    have hm : Measurable fun W : m → k → ℝ => if x.2.2.2 = H then ENNReal.ofReal (f (W, x.2.1)) else 0 := by
      split_ifs
      · exact (hf.comp (f := fun W => (W, x.2.1)) (measurable_id.prodMk measurable_const)).ennreal_ofReal
      · exact measurable_const
    simp only [strew]
    rw [lintegral_add_left hm]
    have h2 : ∫⁻ W, ∫⁻ y, strew G Q f hκ c n (W, next τ (kdaMemo G κ hκ Q) H x (c.play x) y) ∂((model G).likK (W, (x.1, c.play x))) ∂(drawn G x.2.1 x.1)
        ≤ starts H n (if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1) * b := by
      refine by'.le.trans ?_
      have e : ∀ y, ∫⁻ W, strew G Q f hκ c n (W, next τ (kdaMemo G κ hκ Q) H x (c.play x) y) ∂((model G).postK ((model G).upd (x.1, x.2.1.1) (c.play x) y))
          ≤ starts H n (if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1) * b := fun y => by
        have h := ih (next τ (kdaMemo G κ hκ Q) H x (c.play x) y)
        rw [next_clock, next_live, drawn_state _ _ (G.move x.1 (c.play x) y)] at h
        exact h
      refine (lintegral_mono e).trans ?_
      rw [lintegral_const, measure_univ, mul_one]
    refine (add_le_add_right h2 _).trans ?_
    rw [starts]
    generalize starts H n (if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1) = q
    by_cases h : x.2.2.2 = H
    · simp only [h, ite_true]; push_cast; rw [add_mul, one_mul]; exact add_le_add_left (hb _ _) _
    · simp [h]

/-- **World by world, with a mean over the prior.** In each world the loss is paid for by `X W`, whose mean over worlds drawn from the prior is
at most `N · share k m θ s`; `m k` is replaced by a multiple of `k + m`, with no logarithm of the length of life. The policy compared with may be
the best one for that world. -/
theorem value_loss_mean [Nonempty m] (hκ : 0 < κ) (hℓ : 0 < ℓ) (hC : 0 < C) (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L)
    {s : ℝ} (hs : 0 < s) (hs1 : s < 1) (hθ : 0 < θ) (h1 : θ < 1) (c' : Critic τ (kdaMemo G κ hκ.le Q) E) (z0 : Bel k m Λ) (N : ℕ) :
    ∃ X : (m → k → ℝ) → ℝ, Integrable X (drawn G z0 s0) ∧ ∫ W, X W ∂(drawn G z0 s0) ≤ N * share k m θ s ∧
      ∀ W, 0 ≤ X W ∧ ∀ π : Policy A (ℝ × (m → ℝ)),
        (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (world G W)).ret s0 (c'.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
          C ^ 2 / (6 * κ) * X W + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + visited W c'.toClaims (s0, z0, z0, H) (N * H) := by
  let c := c'.toClaims
  obtain ⟨F⟩ := exists_fan m hs hs1
  have hq : 0 < 1 - s ^ 2 := by nlinarith
  have r1 : s / (1 + s) ≤ 1 := (div_le_one (by linarith)).2 (by linarith)
  have hc : 0 < (s / (1 + s)) ^ Fintype.card m := by positivity
  have hc1 : (s / (1 + s)) ^ Fintype.card m ≤ 1 := pow_le_one₀ (by positivity) r1
  have pays : ∀ W, Pays G W (gauge F θ W : Bel k m Λ → ℝ) := gauge_pays F hθ hq hc hc1
  let f : (m → k → ℝ) × Bel k m Λ → ℝ := fun p => gauge F θ p.1 p.2
  have mf : Measurable f := ((Real.measurable_log.comp (soft_meas F)).add_const _).const_mul _
  have l0 : 0 ≤ Real.log (1 / (s / (1 + s)) ^ Fintype.card m) := Real.log_nonneg ((one_le_div hc).2 hc1)
  have fin : ∀ W n x, strew G Q f hκ.le c n (W, x) ≠ ∞ := fun W n x => by
    refine ne_top_of_le_ne_top ?_ (strew_le (a := 1 / (1 - s ^ 2)) (b := 1 / (1 - s ^ 2) * (2 / θ * Real.log (1 / (s / (1 + s)) ^ Fintype.card m)))
      hκ.le c (by positivity) (by positivity) (fun W z => ?_) n (W, x))
    · exact ENNReal.add_ne_top.2 ⟨ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ne_top_of_le_ne_top ENNReal.ofReal_ne_top (spread_le hκ.le c hκ hL hL0 W n x)),
        ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) ENNReal.ofReal_ne_top⟩
    · rw [← mul_add]; exact gauge_le F hθ hq W z fun u hu => look_le W z hu
  have share0 : 0 ≤ share k m θ s := by
    have : 0 ≤ Real.log (1 / (1 - θ)) := Real.log_nonneg ((one_le_div (sub_pos.2 h1)).2 (by linarith))
    rw [share, ← toll_eq s]; positivity
  have hmean := strew_mean (G := G) (Q := Q) hκ.le c mf (fun z s' => gauge_mean (G := G) F hθ h1 hq hc hc1 z s') (N * H) (s0, z0, z0, H)
  dsimp only at hmean
  rw [starts_eq hH, toll_eq s] at hmean
  change _ ≤ (N : ℝ≥0∞) * ENNReal.ofReal (share k m θ s) at hmean
  have mX : Measurable fun W => strew G Q f hκ.le c (N * H) (W, (s0, z0, z0, H)) :=
    (strew_meas mf hκ.le c _).comp (f := fun W => (W, (s0, z0, z0, H))) (measurable_id.prodMk measurable_const)
  have top : (N : ℝ≥0∞) * ENNReal.ofReal (share k m θ s) ≠ ∞ := ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) ENNReal.ofReal_ne_top
  refine ⟨fun W => (strew G Q f hκ.le c (N * H) (W, (s0, z0, z0, H))).toReal, integrable_toReal_of_lintegral_ne_top mX.aemeasurable
    (ne_top_of_le_ne_top top hmean), ?_, fun W => ⟨ENNReal.toReal_nonneg, fun π => ?_⟩⟩
  · rw [integral_toReal mX.aemeasurable (Filter.Eventually.of_forall fun W => (fin W _ _).lt_top)]
    refine (ENNReal.toReal_mono top hmean).trans (le_of_eq ?_)
    rw [ENNReal.toReal_mul, ENNReal.toReal_natCast, ENNReal.toReal_ofReal share0]
  refine le_of_forall_pos_le_add fun δ hδ => ?_
  have hω : 0 < δ * (6 * κ) / (C ^ 2 * (N + 1)) := by positivity
  set ω := δ * (6 * κ) / (C ^ 2 * (N + 1)) with hωe
  have lik : ∀ n x, ∫⁻ y, strew G Q f hκ.le c n (W, next τ (kdaMemo G κ hκ.le Q) H x (c.play x) y) ∂(world G W (x.1, c.play x)) ≤
      strew G Q f hκ.le c (n + 1) (W, x) := fun n x => le_add_self
  have ms : ∀ n x, Measurable fun y => strew G Q f hκ.le c n (W, next τ (kdaMemo G κ hκ.le Q) H x (c.play x) y) := fun n x =>
    (strew_next hκ.le c n (strew_meas mf hκ.le c n)).comp (f := fun y => ((W, x), y)) (measurable_const.prodMk measurable_id)
  let B : Tally c (ledger hκ hℓ hL hL0 Q W (pays W) hω) :=
    { acc := fun n x => (strew G Q f hκ.le c n (W, x)).toReal + starts H n x.2.2.2 * ω
      nonneg := fun n x => add_nonneg ENNReal.toReal_nonneg (by positivity)
      int := fun n x => by
        simp only [next_clock]
        exact (integrable_toReal_of_lintegral_ne_top (ms n x).aemeasurable (ne_top_of_le_ne_top (fin W _ _) (lik n x))).add (integrable_const _)
      step := fun n x => by
        simp only [next_clock]
        rw [integral_add (integrable_toReal_of_lintegral_ne_top (ms n x).aemeasurable (ne_top_of_le_ne_top (fin W _ _) (lik n x))) (integrable_const _),
          integral_const, probReal_univ, one_smul, integral_toReal (ms n x).aemeasurable (Filter.Eventually.of_forall fun y => (fin W _ _).lt_top)]
        have s1 : strew G Q f hκ.le c (n + 1) (W, x) = (if x.2.2.2 = H then ENNReal.ofReal (gauge F θ W x.2.1) else 0)
          + ∫⁻ y, strew G Q f hκ.le c n (W, next τ (kdaMemo G κ hκ.le Q) H x (c.play x) y) ∂(world G W (x.1, c.play x)) := rfl
        have s2 : (starts H (n + 1) x.2.2.2 : ℝ) = (if x.2.2.2 = H then 1 else 0) + starts H n (if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1) := by
          rw [starts]; push_cast; rfl
        rw [s1, s2, ENNReal.toReal_add (by split_ifs <;> simp) (ne_top_of_le_ne_top (fin W _ _) (lik n x))]
        have h1 := (pays W).1 x.2.1
        change (if x.2.2.2 = H then gauge F θ W x.2.1 + ω else 0) + _ ≤ _
        split_ifs
        all_goals first
          | rw [ENNReal.toReal_ofReal h1]; linarith
          | rw [ENNReal.toReal_zero]; linarith }
  have h := frozen_loss (c := c') B hC hκ (mul_nonneg hκ.le (slack_nonneg hℓ)) hℓ hH z0 N π
  refine h.trans ?_
  change C ^ 2 / (6 * κ) * ((strew G Q f hκ.le c (N * H) (W, (s0, z0, z0, H))).toReal + starts H (N * H) H * ω)
    + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + visited W c (s0, z0, z0, H) (N * H) ≤ _
  rw [starts_eq hH]
  have e : C ^ 2 / (6 * κ) * (N * ω) = δ * (N / (N + 1)) := by rw [hωe]; field_simp
  have h1 : (N : ℝ) / (N + 1) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
  have h2 := mul_le_mul_of_nonneg_left h1 hδ.le
  rw [mul_add, e]; linarith

lemma share_pos [Nonempty m] {s : ℝ} (hs : 0 < s) (hs1 : s < 1) (hθ : 0 < θ) (h1 : θ < 1) : 0 < share k m θ s := by
  have a : 0 < Real.log (1 / (1 - θ)) := Real.log_pos ((one_lt_div (sub_pos.2 h1)).2 (by linarith))
  have b : 0 < Real.log ((1 + s) / s) := Real.log_pos ((one_lt_div hs).2 (by linarith))
  have q : 0 < 1 - s ^ 2 := by nlinarith
  have mm : 0 < Fintype.card m := Fintype.card_pos
  rw [share, toll]; positivity

/-- **The rate in the mean over the prior**, against the best policy of each world, for `κ` tuned with `share k m θ s`, which is known. `D` is
anything below the loss less critic errors; that it is integrable is asked for, not derived. -/
theorem value_rate_mean {J s : ℝ} {N : ℕ} [Nonempty m] (hC : 0 < C) (hℓ : 0 < ℓ) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hs : 0 < s) (hs1 : s < 1) (hθ : 0 < θ) (h1 : θ < 1) (z0 : Bel k m Λ)
    (hroom : room G.v L (N * H) z0.1.1.1 ≤ J)
    (c : Critic τ (kdaMemo G (scale C ℓ (share k m θ s) J N) (scale_pos hC hℓ (share_pos hs hs1 hθ h1) hJ hN).le Q) E)
    (π : (m → k → ℝ) → Policy A (ℝ × (m → ℝ))) {D : (m → k → ℝ) → ℝ} (hD : Integrable D (drawn G z0 s0))
    (hDle : ∀ W, D W ≤ (real τ (world G W)).ret s0 (π W) Prod.fst 1 (N * H)
      - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) - visited W c.toClaims (s0, z0, z0, H) (N * H)) :
    ∫ W, D W ∂(drawn G z0 s0) ≤ C * (√(12 * slack ℓ * (N * share k m θ s * J)) + J / ℓ) := by
  have hβ := share_pos (k := k) (m := m) hs hs1 hθ h1
  have κ0 := scale_pos hC hℓ hβ hJ hN
  obtain ⟨X, iX, eX, h⟩ := value_loss_mean κ0 hℓ hC hH hL0 hL hs hs1 hθ h1 c z0 N
  have w := slack_pos hℓ
  set κ := scale C ℓ (share k m θ s) J N
  have i2 : Integrable (fun W => C ^ 2 / (6 * κ) * X W + (18 * (κ * slack ℓ) + C / ℓ) * J) (drawn G z0 s0) := (iX.const_mul _).add (integrable_const _)
  refine (integral_mono hD i2 fun W => ?_).trans ?_
  · have a := (h W).2 (π W)
    have b := hDle W
    have r := mul_le_mul_of_nonneg_left hroom (show 0 ≤ 18 * (κ * slack ℓ) + C / ℓ by positivity)
    dsimp only; linarith
  · rw [integral_add (iX.const_mul _) (integrable_const _), integral_const_mul, integral_const, probReal_univ, one_smul]
    have h3 := mul_le_mul_of_nonneg_left eX (show 0 ≤ C ^ 2 / (6 * κ) by positivity)
    exact (add_le_add_left h3 _).trans (balance hC hℓ hβ hJ hN).le

end Over

/-! ### 6. What no policy can avoid

First the bookkeeping: the mean over worlds drawn from a belief of what a policy earns in each is what it earns against the belief. -/

open Bamdp.Gaussian Bamdp.Frozen

section Tag

variable {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y]

/-- A kernel whose outcome comes with a number computed from it. -/
noncomputable def tag (κ : Kernel X Y) (f : X × Y → ℝ) : Kernel X (ℝ × Y) := (Kernel.id ×ₖ κ).map fun q => (f q, q.2)

variable {κ : Kernel X Y} [IsMarkovKernel κ] {f : X × Y → ℝ} (hf : Measurable f)

include hf in
lemma tag_markov : IsMarkovKernel (tag κ f) := Kernel.IsMarkovKernel.map _ (hf.prodMk measurable_snd)

include hf in
lemma tag_apply (x : X) : tag κ f x = (κ x).map fun y => (f (x, y), y) := by
  have m1 : Measurable fun q : X × Y => (f q, q.2) := hf.prodMk measurable_snd
  rw [tag, Kernel.map_apply _ m1, Kernel.prod_apply, Kernel.id_apply, Measure.dirac_prod,
    Measure.map_map m1 (f := Prod.mk x) (measurable_const.prodMk measurable_id)]
  rfl

include hf in
lemma tag_lintegral (x : X) {F : ℝ × Y → ℝ≥0∞} (hF : Measurable F) : ∫⁻ o, F o ∂(tag κ f x) = ∫⁻ y, F (f (x, y), y) ∂(κ x) := by
  have m : Measurable fun y => (f (x, y), y) := (hf.comp (measurable_const.prodMk measurable_id)).prodMk measurable_id
  rw [tag_apply hf, lintegral_map hF m]

include hf in
lemma tag_integral (x : X) {F : ℝ × Y → ℝ} (hF : Measurable F) : ∫ o, F o ∂(tag κ f x) = ∫ y, F (f (x, y), y) ∂(κ x) := by
  have m : Measurable fun y => (f (x, y), y) := (hf.comp (measurable_const.prodMk measurable_id)).prodMk measurable_id
  rw [tag_apply hf, integral_map m.aemeasurable hF.aestronglyMeasurable]

end Tag

/-- Finite action sets have an optimal policy. -/
lemma env_greedy {X A O : Type*} [MeasurableSpace X] [MeasurableSpace A] [MeasurableSpace O] [Finite A] [Nonempty A] [MeasurableSingletonClass A]
    (E : Env X A O) {r : O → ℝ} (hr : Measurable r) (γ : ℝ≥0) : ∃ g, IsGreedy (E.Qstar r γ) g := by
  have mV : ∀ n, Measurable (E.Vstar r γ n) := by
    intro n
    induction n with
    | zero => exact measurable_const
    | succ n ih =>
      have h : ∀ a, Measurable fun x => E.backup r γ (E.Vstar r γ n) x a := fun a =>
        (Env.measurable_backup hr ih).comp (f := fun x => (x, a)) (measurable_id.prodMk measurable_const)
      exact Measurable.iSup h
  refine exists_greedy fun n a => ?_
  cases n with
  | zero => exact measurable_const
  | succ n => exact (Env.measurable_backup hr (mV n)).comp (f := fun x => (x, a)) (measurable_id.prodMk measurable_const)

section Mixed

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A : Type*} [MeasurableSpace S] [MeasurableSpace A] {G : Setup S A k m} {τ : Task S A (m → ℝ)}

/-- The unknown world with the pay of `τ` shown, as a `Model`. -/
noncomputable def mixed (h : ∀ s a y, τ.move s a y = G.move s a y) : Model (m → k → ℝ) S (Mem S k m) A (ℝ × (m → ℝ)) :=
  have f1 : Measurable fun q : ((m → k → ℝ) × (S × A)) × (m → ℝ) => τ.pay q.1.2.1 q.1.2.2 q.2 := τ.pay_meas.comp (measurable_fst.snd.prodMk measurable_snd)
  have f2 : Measurable fun q : (Mem S k m × A) × (m → ℝ) => τ.pay q.1.1.1 q.1.2 q.2 :=
    τ.pay_meas.comp ((measurable_fst.fst.fst.prodMk measurable_fst.snd).prodMk measurable_snd)
  { lik := tag (model G).likK fun q => τ.pay q.1.2.1 q.1.2.2 q.2
    lik_markov := tag_markov f1
    move := fun s a o => τ.move s a o.2
    move_meas := τ.move_meas.comp (measurable_fst.prodMk measurable_snd.snd)
    post := (model G).postK
    post_markov := inferInstance
    pred := tag (model G).predK fun q => τ.pay q.1.1.1 q.1.2 q.2
    pred_markov := tag_markov f2
    upd := fun z a o => (model G).upd z a o.2
    upd_meas := (model G).upd_meas.comp (measurable_fst.prodMk measurable_snd.snd)
    phys := (model G).phys
    phys_meas := (model G).phys_meas
    phys_upd := fun z a o => ((model G).phys_upd z a o.2).trans (h _ _ _).symm
    bayes := fun z a => by
      have := tag_markov (κ := (model G).likK) f1
      have := tag_markov (κ := (model G).predK) f2
      refine Measure.ext_of_lintegral _ fun F hF => ?_
      rw [Measure.lintegral_compProd hF, lintegral_map hF measurable_swap,
        Measure.lintegral_compProd (f := fun q : (ℝ × (m → ℝ)) × (m → k → ℝ) => F q.swap) (hF.comp measurable_swap)]
      have b := (model G).bayes_test z a (F := fun q => F (q.1, (τ.pay z.1 a q.2, q.2)))
        (hF.comp (measurable_fst.prodMk (((pay_meas' z.1 a).comp measurable_snd).prodMk measurable_snd)))
      refine Eq.trans (lintegral_congr fun W => ?_) (b.trans (Eq.symm ?_))
      · exact tag_lintegral (κ := (model G).likK) f1 (W, (z.1, a)) (F := fun o => F (W, o)) (hF.comp (measurable_const.prodMk measurable_id))
      · refine tag_lintegral (κ := (model G).predK) f2 (z, a) (F := fun o => ∫⁻ W, F (W, o) ∂((model G).postK ((model G).upd z a o.2))) ?_
        exact hF.lintegral_kernel_prod_left' (κ := (model G).postK.comap (fun o : ℝ × (m → ℝ) => (model G).upd z a o.2)
          (((model G).upd_meas' z a).comp measurable_snd)) }

variable (h : ∀ s a y, τ.move s a y = G.move s a y)

lemma mixed_world (W : m → k → ℝ) : (mixed h).world W = real τ (world G W) := by
  have f1 : Measurable fun q : ((m → k → ℝ) × (S × A)) × (m → ℝ) => τ.pay q.1.2.1 q.1.2.2 q.2 := τ.pay_meas.comp (measurable_fst.snd.prodMk measurable_snd)
  have e : (mixed h).lik.comap (fun x => (W, x)) (measurable_const.prodMk measurable_id) = seen τ (world G W) := by
    ext p : 1
    rw [Kernel.comap_apply, seen_apply]
    exact tag_apply (κ := (model G).likK) f1 (W, p)
  unfold Model.world real
  congr 1

lemma mixed_envelope : (mixed h).memory.Envelope Prod.fst 1 fun n _ => ENNReal.ofReal (n * max 0 τ.top) :=
  flat_envelope _ (le_max_left _ _) fun z a => by
    have f2 : Measurable fun q : (Mem S k m × A) × (m → ℝ) => τ.pay q.1.1.1 q.1.2 q.2 :=
      τ.pay_meas.comp ((measurable_fst.fst.fst.prodMk measurable_fst.snd).prodMk measurable_snd)
    refine (tag_lintegral (κ := (model G).predK) f2 (z, a) measurable_fst.eNorm).le.trans ?_
    refine (lintegral_mono (g := fun _ => ENNReal.ofReal (max 0 τ.top)) fun y => ?_).trans (by simp)
    rw [Real.eNorm_of_nonneg (τ.pay_nonneg _ _ _)]; exact ENNReal.ofReal_le_ofReal ((τ.pay_le _ _ _).trans (le_max_right _ _))

/-- **Bayes' rule for what a policy earns.** -/
lemma mixed_ret {Λ : Type*} [MeasurableSpace Λ] (z : Bel k m Λ) (s : S) (π : Policy A (ℝ × (m → ℝ))) (n : ℕ) :
    Integrable (fun W => (real τ (world G W)).ret s π Prod.fst 1 n) (drawn G z s) ∧
      ∫ W, (real τ (world G W)).ret s π Prod.fst 1 n ∂(drawn G z s) = (mixed h).memory.ret (s, z.1) π Prod.fst 1 n := by
  let κ : Kernel (m → k → ℝ) (Hist A (ℝ × (m → ℝ)) n) := ⟨_, (mixed h).measurable_law (s, z.1) π n⟩
  have : IsMarkovKernel κ := ⟨fun W => ((mixed h).world W).isProb_law s π n⟩
  have hb : κ ∘ₘ (mixed h).post (s, z.1) = (mixed h).memory.law (s, z.1) π n := (mixed h).bind_law (s, z.1) π n
  have hi := (mixed_envelope h).integrable_sum (x0 := (s, z.1)) (π := π) one_pos measurable_fst n 0 ENNReal.ofReal_ne_top
  have e : ∀ W, ∫ o, (∑ i : Fin n, ((1 : ℝ≥0) : ℝ) ^ (i : ℕ) * (o i).2.1) ∂(κ W) = (real τ (world G W)).ret s π Prod.fst 1 n := fun W => by
    rw [← mixed_world h]; rfl
  constructor
  · rw [← hb] at hi
    exact (integrable_mix hi).congr (Filter.Eventually.of_forall e)
  · rw [Env.ret, ← hb, integral_mix (by rwa [hb])]
    exact (integral_congr_ae (Filter.Eventually.of_forall e)).symm

lemma mixed_backup {V : Mem S k m → ℝ} (hV : Measurable V) (z : Mem S k m) (a : A) : (mixed h).memory.backup Prod.fst 1 V z a =
    ∫ y, (τ.pay z.1 a y + V ((model G).upd z a y)) * Belief.pred G.v (G.φ z.1 a) z.2.1.1 z.2.2 y := by
  have f2 : Measurable fun q : (Mem S k m × A) × (m → ℝ) => τ.pay q.1.1.1 q.1.2 q.2 :=
    τ.pay_meas.comp ((measurable_fst.fst.fst.prodMk measurable_fst.snd).prodMk measurable_snd)
  have := tag_integral (κ := (model G).predK) f2 (z, a) (F := fun o => o.1 + ((1 : ℝ≥0) : ℝ) * V ((model G).upd z a o.2))
    (measurable_fst.add ((hV.comp (((model G).upd_meas' z a).comp measurable_snd)).const_mul _))
  refine this.trans ?_
  rw [DensityModel.predK, integral_densKer (model G).predU_meas (fun _ _ => (model G).pred_nonneg _ _ _)]
  simp only [NNReal.coe_one, one_mul]
  rfl

variable [Finite A] [Nonempty A] [MeasurableSingletonClass A]

lemma mixed_greedy : ∃ g, IsGreedy ((mixed h).memory.Qstar Prod.fst 1) g := env_greedy _ measurable_fst 1

lemma mixed_vstar (n : ℕ) : Measurable ((mixed h).memory.Vstar Prod.fst 1 n) ∧ ∀ z, |(mixed h).memory.Vstar Prod.fst 1 n z| ≤ n * max 0 τ.top := by
  obtain ⟨g, hg⟩ := mixed_greedy h
  refine ⟨Env.measurable_Vstar measurable_fst hg n, fun z => ?_⟩
  have h1 := Env.Vstar_le_envelope (mixed_envelope h) hg n z
  rw [Real.eNorm_eq_ofReal_abs] at h1
  exact (ENNReal.ofReal_le_ofReal_iff (mul_nonneg (Nat.cast_nonneg n) (le_max_left _ _))).1 h1

/-- No policy earns more, in the mean over worlds drawn from a belief, than the Bayes optimum. -/
lemma mixed_best {Λ : Type*} [MeasurableSpace Λ] (z : Bel k m Λ) (s : S) (π : Policy A (ℝ × (m → ℝ))) (n : ℕ) :
    ∫ W, (real τ (world G W)).ret s π Prod.fst 1 n ∂(drawn G z s) ≤ (mixed h).memory.Vstar Prod.fst 1 n (s, z.1) := by
  obtain ⟨g, hg⟩ := mixed_greedy h
  rw [(mixed_ret h z s π n).2]
  exact Env.ret_le_Vstar (mixed_envelope h) one_pos measurable_fst ENNReal.ofReal_ne_top hg π

end Mixed

section Chance

/-- Chance that a normal outcome with mean `a` and variance `s` is positive. -/
noncomputable def chance (a s : ℝ) : ℝ := ∫ t, (if 0 < t then 1 else 0) * Belief.normal a s t

lemma normal_meas (a s : ℝ) : Measurable (Belief.normal a s) := by unfold Belief.normal; fun_prop

variable {s : ℝ} (hs : 0 < s)

include hs in
lemma chance_int (a : ℝ) : Integrable fun t : ℝ => (if 0 < t then 1 else 0) * Belief.normal a s t :=
  (Belief.normal_integral a hs).1.mono' ((Measurable.ite measurableSet_Ioi measurable_const measurable_const).mul
    (normal_meas a s)).aestronglyMeasurable (Filter.Eventually.of_forall fun t => by
      rw [Real.norm_of_nonneg (mul_nonneg (by split_ifs <;> norm_num) (normal_nonneg' _ _ _))]
      split_ifs
      · rw [one_mul]
      · rw [zero_mul]; exact normal_nonneg' _ _ _)

lemma normal_swap (a s u : ℝ) : Belief.normal a s (a - u) = Belief.normal 0 s u := by unfold Belief.normal; congr 3; ring

lemma chance_eq (a s : ℝ) : chance a s = ∫ u in Set.Iic a, Belief.normal 0 s u := by
  rw [integral_Iic_eq_integral_Iio, ← integral_indicator measurableSet_Iio, chance, ← integral_sub_left_eq_self _ volume a]
  refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
  dsimp only
  rw [normal_swap]
  by_cases h : u < a
  · rw [Set.indicator_of_mem (Set.mem_Iio.2 h), ite_eq_left (sub_pos.2 h), one_mul]
  · rw [Set.indicator_of_notMem (by simpa using h), ite_eq_right (by simpa using h), zero_mul]

include hs in
lemma chance_zero : chance 0 s = 1 / 2 := by
  have i := (Belief.normal_integral 0 hs)
  have h1 : chance 0 s = ∫ u in Set.Ioi 0, Belief.normal 0 s u := by
    rw [← integral_indicator measurableSet_Ioi, chance]
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    by_cases h : 0 < u
    · simp [h]
    · simp [h]
  have h2 := integral_add_compl (measurableSet_Iic (a := (0 : ℝ))) i.1
  rw [Set.compl_Iic, ← h1, ← chance_eq, i.2] at h2
  linarith

include hs in
lemma chance_sub (a : ℝ) : chance a s = 1 / 2 + ∫ u in (0 : ℝ)..a, Belief.normal 0 s u := by
  have i := (Belief.normal_integral 0 hs).1
  rw [← intervalIntegral.integral_Iic_sub_Iic i.integrableOn i.integrableOn, ← chance_eq, ← chance_eq, chance_zero hs]; ring

lemma chance_le (h1 : 1 ≤ s) (a : ℝ) : chance a s ≤ 1 / 2 + (√(2 * Real.pi))⁻¹ * |a| := by
  have pi0 := Real.pi_pos
  rw [chance_sub (by linarith)]
  have h := intervalIntegral.norm_integral_le_of_norm_le_const (a := 0) (b := a) (f := Belief.normal 0 s) (C := (√(2 * Real.pi))⁻¹) fun u _ => by
    rw [Real.norm_of_nonneg (normal_nonneg' _ _ _), Belief.normal]
    have e0 : 0 ≤ s⁻¹ * (u - 0) ^ 2 := by positivity
    have e1 : Real.exp (-(s⁻¹ * (u - 0) ^ 2) / 2) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
    calc _ ≤ (√(2 * Real.pi * s))⁻¹ * 1 := mul_le_mul_of_nonneg_left e1 (by positivity)
      _ ≤ _ := by rw [mul_one]; exact inv_anti₀ (by positivity) (Real.sqrt_le_sqrt (by nlinarith))
  rw [sub_zero] at h
  exact add_le_add_right ((Real.le_norm_self _).trans h) _

lemma le_chance {a : ℝ} (ha : 0 ≤ a) : 1 / 2 + (√(2 * Real.pi))⁻¹ * (a - a ^ 2 / 2) ≤ chance a 1 := by
  rw [chance_sub one_pos]
  have e : (√(2 * Real.pi))⁻¹ * (a - a ^ 2 / 2) = ∫ u in (0 : ℝ)..a, (√(2 * Real.pi))⁻¹ * (1 - u) := by
    rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_sub (by simp) (by simp)]; simp
  rw [e]
  refine add_le_add_right (intervalIntegral.integral_mono_on ha (Continuous.intervalIntegrable (by fun_prop) _ _)
    (Belief.normal_integral 0 one_pos).1.intervalIntegrable fun u hu => ?_) _
  unfold Belief.normal
  rw [mul_one]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  have := Real.add_one_le_exp (-(1⁻¹ * (u - 0) ^ 2) / 2)
  rcases le_total u 1 with h | h
  · nlinarith [hu.1]
  · linarith [Real.exp_pos (-(1⁻¹ * (u - 0) ^ 2) / 2)]

/-- One coordinate of a product of normal densities. -/
lemma coord {ι : Type*} [Fintype ι] [DecidableEq ι] (hs : 0 < s) (μ : ι → ℝ) (j : ι) {F : ℝ → ℝ} (hF : Integrable fun u => F u * Belief.normal (μ j) s u) :
    Integrable (fun y : ι → ℝ => F (y j) * ∏ l, Belief.normal (μ l) s (y l)) ∧
      ∫ y : ι → ℝ, F (y j) * ∏ l, Belief.normal (μ l) s (y l) = ∫ u, F u * Belief.normal (μ j) s u := by
  let f : ι → ℝ → ℝ := fun l u => (if l = j then F u else 1) * Belief.normal (μ l) s u
  have e : ∀ y : ι → ℝ, F (y j) * ∏ l, Belief.normal (μ l) s (y l) = ∏ l, f l (y l) := fun y => by
    simp only [f, Finset.prod_mul_distrib, Finset.prod_ite_eq', Finset.mem_univ, ite_true]
  have hf : ∀ l, Integrable (f l) := fun l => by
    by_cases h : l = j
    · subst h; simpa [f] using hF
    · simpa [f, h] using (Belief.normal_integral _ hs).1
  simp only [e]
  refine ⟨Integrable.fintype_prod hf, ?_⟩
  rw [integral_fintype_prod_volume_eq_prod, Finset.prod_eq_single j]
  · simp only [f, ite_true]
  · intro l _ h; simpa [f, h] using (Belief.normal_integral (μ l) hs).2
  · simp

include hs in
lemma to_gauss (a : ℝ) (F : ℝ → ℝ) : ∫ u, F u * Belief.normal a s u = ∫ u, F u ∂(gaussianReal a s.toNNReal) := by
  rw [integral_gaussianReal_eq_integral_smul (Real.toNNReal_pos.2 hs).ne']
  refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
  dsimp only; rw [Bamdp.Gaussian.normal_eq a hs, smul_eq_mul, mul_comm]

include hs in
lemma to_gauss_int (a : ℝ) {F : ℝ → ℝ} (hF : Integrable F (gaussianReal a s.toNNReal)) : Integrable fun u => F u * Belief.normal a s u := by
  have hV0 : s.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hs).ne'
  rw [gaussianReal_of_var_ne_zero _ hV0, integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF a _)
    (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)] at hF
  refine hF.congr (Filter.Eventually.of_forall fun u => ?_)
  dsimp only; rw [toReal_gaussianPDF, Bamdp.Gaussian.normal_eq a hs, smul_eq_mul, mul_comm]

/-- Mean, second moment, and mean absolute value. -/
lemma centred (hs : 0 < s) (a : ℝ) : (Integrable (fun u => (u - a) * Belief.normal a s u) ∧ ∫ u, (u - a) * Belief.normal a s u = 0) ∧
    (Integrable (fun u => (u - a) ^ 2 * Belief.normal a s u) ∧ ∫ u, (u - a) ^ 2 * Belief.normal a s u = s) := by
  have iu : Integrable (fun u : ℝ => u) (gaussianReal a s.toNNReal) := (memLp_id_gaussianReal 1).integrable le_rfl
  have iu2 : Integrable (fun u : ℝ => (u - a) ^ 2) (gaussianReal a s.toNNReal) := ((memLp_id_gaussianReal 2).sub (memLp_const a)).integrable_sq
  refine ⟨⟨to_gauss_int hs a (iu.sub (integrable_const _)), ?_⟩, ⟨to_gauss_int hs a iu2, ?_⟩⟩
  · rw [to_gauss hs a fun u => u - a, integral_sub iu (integrable_const _), integral_id_gaussianReal]; simp
  · rw [to_gauss hs a fun u => (u - a) ^ 2]
    have h2 := variance_fun_id_gaussianReal (μ := a) (v := s.toNNReal)
    rw [variance_eq_integral measurable_id'.aemeasurable, integral_id_gaussianReal, Real.coe_toNNReal _ hs.le] at h2
    exact h2

lemma abs_mean {s : ℝ} (hs : 0 < s) : ∫ u, |u| ∂gaussianReal 0 s.toNNReal = √(2 * s / Real.pi) := by
  have hV0 : s.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hs).ne'
  have hpi := Real.pi_pos
  rw [integral_gaussianReal_eq_integral_smul hV0]
  have e : ∀ u : ℝ, gaussianPDFReal 0 s.toNNReal u • |u| =
      (fun r : ℝ => (√(2 * Real.pi * s))⁻¹ * (r * Real.exp (-(2 * s)⁻¹ * r ^ 2))) |u| := fun u => by
    simp only [gaussianPDFReal_def, Real.coe_toNNReal s hs.le, smul_eq_mul, sub_zero, sq_abs]
    rw [show -(2 * s)⁻¹ * u ^ 2 = -u ^ 2 / (2 * s) by field_simp]; ring
  have h0 : ∫ r in Set.Ioi (0 : ℝ), r * Real.exp (-(2 * s)⁻¹ * r ^ 2) = s := by
    have h := integral_mul_cexp_neg_mul_sq (b := (((2 * s)⁻¹ : ℝ) : ℂ)) (by rw [Complex.ofReal_re]; positivity)
    have h2 : ∫ r in Set.Ioi (0 : ℝ), ((r * Real.exp (-(2 * s)⁻¹ * r ^ 2) : ℝ) : ℂ) = ((s : ℝ) : ℂ) := by
      have h3 : (2 * (((2 * s)⁻¹ : ℝ) : ℂ))⁻¹ = ((s : ℝ) : ℂ) := by push_cast; field_simp
      rw [← h3, ← h]
      refine integral_congr_ae (Filter.Eventually.of_forall fun r => ?_)
      push_cast; rfl
    rw [integral_complex_ofReal] at h2
    exact_mod_cast h2
  simp_rw [e]
  rw [integral_comp_abs (f := fun r : ℝ => (√(2 * Real.pi * s))⁻¹ * (r * Real.exp (-(2 * s)⁻¹ * r ^ 2))), integral_const_mul, h0]
  symm
  rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
  symm
  have h := Real.sq_sqrt (show 0 ≤ 2 * Real.pi * s by positivity)
  have h' : √(2 * Real.pi * s) ≠ 0 := (Real.sqrt_pos.2 (by positivity)).ne'
  have h2 : (√(2 * Real.pi * s))⁻¹ * (√(2 * Real.pi * s))⁻¹ = (2 * Real.pi * s)⁻¹ := by rw [← mul_inv, ← sq, h]
  calc _ = ((√(2 * Real.pi * s))⁻¹ * (√(2 * Real.pi * s))⁻¹) * (2 * s) ^ 2 := by ring
    _ = _ := by rw [h2]; field_simp

end Chance

section Write

open Bamdp.Gaussian

variable {k : Type*} [Fintype k] [DecidableEq k]

/-- A write's direction is short when the coverage matrix is small. -/
lemma write_sq {P : Matrix k k ℝ} (hP : P.PosDef) {s : ℝ} (hs : 0 < s) (hPs : ∀ u, u ⬝ᵥ P *ᵥ u ≤ s * (u ⬝ᵥ u)) (c : k → ℝ) :
    P *ᵥ c ⬝ᵥ P *ᵥ c ≤ s * (c ⬝ᵥ P *ᵥ c) := by
  set u := P *ᵥ c with hu
  have h1 := form_nonneg hP (s • c - u)
  have h2 := hPs u
  have h3 : c ⬝ᵥ P *ᵥ u = u ⬝ᵥ u := by rw [symm_form hP]
  have h4 : u ⬝ᵥ P *ᵥ c = u ⬝ᵥ u := rfl
  have h5 : c ⬝ᵥ P *ᵥ c = c ⬝ᵥ u := rfl
  simp only [mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, smul_dotProduct, dotProduct_smul, smul_eq_mul, h3, h4] at h1
  rw [h5]
  rw [← hu] at h1
  nlinarith

/-- A write never raises the variance of any readout. -/
lemma form_step_le {P : Matrix k k ℝ} {v : ℝ} {φ : k → ℝ} (hv : 0 < v) (hP : P.PosDef) (x : k → ℝ) : x ⬝ᵥ Belief.stepP v φ P *ᵥ x ≤ x ⬝ᵥ P *ᵥ x := by
  have hs := Belief.spread_pos (φ := φ) hv hP
  have e : Belief.stepP v φ P *ᵥ x = P *ᵥ x - (φ ⬝ᵥ P *ᵥ x) • Belief.gain v P φ := by
    ext i
    have h : Belief.stepP v φ P = P - vecMulVec (Belief.gain v P φ) (φ ᵥ* P) := by
      rw [Belief.stepP, Belief.kda, Matrix.sub_mul, Matrix.one_mul, vecMulVec_mul]; ext; simp [vecMulVec_apply]
    rw [h, Matrix.sub_mulVec, dotProduct_mulVec]
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, mulVec, dotProduct, vecMulVec_apply, Finset.sum_mul]
    congr 1
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [e, dotProduct_sub, dotProduct_smul, Belief.gain, dotProduct_smul, symm_form hP φ x]
  have := mul_nonneg (inv_pos.2 hs).le (mul_self_nonneg (φ ⬝ᵥ P *ᵥ x))
  simp only [smul_eq_mul]
  nlinarith

end Write

namespace Gate

open Bamdp.Gaussian Bamdp.Frozen

/-! The world. A state is the number of steps left and whether the gate is open. At the first step of an episode the agent picks a corner `a` of
the cube, with features `a / √d`, and one number comes back; the gate opens if it is positive. Each of the other `H - 1` steps pays one if the
gate is open, and shows nothing but noise. -/

variable {k : Type*} [Fintype k] [DecidableEq k] [Nonempty k] {H : ℕ}

noncomputable def dir (a : k → Bool) (i : k) : ℝ := (√(Fintype.card k))⁻¹ * if a i then 1 else -1

lemma dir_sq (a : k → Bool) : dir a ⬝ᵥ dir a = 1 := by
  have h : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have e : ∀ i, dir a i * dir a i = (Fintype.card k : ℝ)⁻¹ := fun i => by
    have : dir a i * dir a i = ((√(Fintype.card k)) ^ 2)⁻¹ := by unfold dir; split_ifs <;> ring
    rw [this, Real.sq_sqrt h.le]
  rw [dotProduct, Finset.sum_congr rfl fun i _ => e i, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_inv_cancel₀ h.ne']

noncomputable def go (H : ℕ) (s : ℕ × Bool) (y : Unit → ℝ) : ℕ × Bool :=
  if s.1 = H then (H - 1, decide (0 < y ())) else if s.1 ≤ 1 then (H, false) else (s.1 - 1, s.2)

lemma go_meas : Measurable fun p : (ℕ × Bool) × (Unit → ℝ) => go H p.1 p.2 := by
  refine measurable_from_prod_countable_right fun s => ?_
  unfold go
  dsimp only
  refine Measurable.ite (MeasurableSet.const _) (measurable_const.prodMk ?_) (by split_ifs <;> exact measurable_const)
  exact measurable_to_bool (by simpa [Set.preimage] using measurableSet_lt measurable_const (measurable_pi_apply ()))

noncomputable def world (k : Type*) [Fintype k] (H : ℕ) : Setup (ℕ × Bool) (k → Bool) k Unit where
  φ s a := if s.1 = H then dir a else 0
  φ_meas := .of_discrete
  v := 1
  v_pos := one_pos
  move s _ y := go H s y
  move_meas := go_meas.comp (measurable_fst.fst.prodMk measurable_snd)

def open' (H : ℕ) (s : ℕ × Bool) : Prop := 0 < s.1 ∧ s.1 < H ∧ s.2 = true

instance (s : ℕ × Bool) : Decidable (open' H s) := by unfold open'; infer_instance

noncomputable def task (k : Type*) [Fintype k] (H : ℕ) : Task (ℕ × Bool) (k → Bool) (Unit → ℝ) where
  move s _ y := go H s y
  move_meas := go_meas.comp (measurable_fst.fst.prodMk measurable_snd)
  pay s _ _ := if open' H s then 1 else 0
  pay_meas := (Measurable.of_discrete (f := fun s : ℕ × Bool => if open' H s then (1 : ℝ) else 0)).comp measurable_fst.fst
  pay_nonneg _ _ _ := by split_ifs <;> norm_num
  top := 1
  pay_le _ _ _ := by split_ifs <;> norm_num

/-- Episodes of `H` steps that pay at most `H - 1`: the world is of the kind the upper bounds speak of, with `|φ|² ≤ 1` and `v = 1`. -/
def rounds (hH : 2 ≤ H) : Rounds (task k H) H (H, false) ((H - 1 : ℕ) : ℝ) where
  on h s := if h = 0 ∨ h = H then s = (H, false) else s.1 = h ∧ h < H
  start := by simp
  step {h s} a y hs := by
    have h0 : h + 1 ≠ 0 := by omega
    simp only [h0, false_or] at hs
    change if h = 0 ∨ h = H then go H s y = (H, false) else (go H s y).1 = h ∧ h < H
    by_cases e : h + 1 = H
    · rw [ite_eq_left e] at hs
      have h1 : ¬(h = 0 ∨ h = H) := by omega
      rw [ite_eq_right h1, hs]
      simp only [go, ite_true]; omega
    · rw [ite_eq_right e] at hs
      obtain ⟨h1, h2⟩ := hs
      have h3 : s.1 ≠ H := by omega
      by_cases h4 : h = 0
      · subst h4; simp [go, h1, e]
      · have h5 : ¬(h = 0 ∨ h = H) := by omega
        have h6 : ¬ s.1 ≤ 1 := by omega
        rw [ite_eq_right h5, go, ite_eq_right h3, ite_eq_right h6]; dsimp only; omega
  reset {s} hs := by simpa using hs
  cap h _ := (min h (H - 1) : ℕ)
  cap_nonneg _ _ := Nat.cast_nonneg _
  cap_step {h s} a y hs := by
    have h0 : h + 1 ≠ 0 := by omega
    simp only [h0, false_or] at hs
    change (if open' H s then (1 : ℝ) else 0) + _ ≤ _
    by_cases e : h + 1 = H
    · rw [ite_eq_left e] at hs
      have : ¬ open' H s := by rw [hs]; simp [open']
      rw [ite_eq_right this, zero_add]
      exact Nat.cast_le.2 (by omega)
    · rw [ite_eq_right e] at hs
      have : min (h + 1) (H - 1) = min h (H - 1) + 1 := by omega
      rw [this]; push_cast
      split_ifs <;> linarith
  cap_le _ := Nat.cast_le.2 (min_le_right _ _)

lemma len (s : ℕ × Bool) (a : k → Bool) : (world k H).φ s a ⬝ᵥ (world k H).φ s a ≤ 1 := by
  unfold world; dsimp only
  split_ifs
  · exact (dir_sq a).le
  · simp

lemma fits (s : ℕ × Bool) (a : k → Bool) (y : Unit → ℝ) : (task k H).move s a y = (world k H).move s a y := rfl

lemma pay_eq (s : ℕ × Bool) (a : k → Bool) (y : Unit → ℝ) : (task k H).pay s a y = if open' H s then 1 else 0 := rfl

/-! ##### What any policy can earn -/

/-- The share of chance that can be lost to one unit of error. -/
noncomputable def b0 : ℝ := (√(2 * Real.pi))⁻¹

lemma b0_pos : 0 < b0 := by unfold b0; have := Real.pi_pos; positivity

variable {s τ : ℝ}

/-- `j` episodes still to start, prediction of squared length `r`. -/
noncomputable def hope (H : ℕ) (s τ : ℝ) (j : ℕ) (r : ℝ) : ℝ :=
  ((H - 1 : ℕ) : ℝ) * (j * (1 / 2 + b0 * τ / 2) + b0 * (j * r + s ^ 2 * (j * (j - 1) / 2)) / (2 * τ))

def live (H : ℕ) (s : ℕ × Bool) : ℕ := if open' H s then s.1 else 0

lemma live_step {x : ℕ × Bool} (hx : x.1 ≠ H) (y : Unit → ℝ) : (if open' H x then (1 : ℝ) else 0) + live H (go H x y) ≤ live H x := by
  obtain ⟨c, g⟩ := x
  dsimp only at hx
  unfold live go
  rw [ite_eq_right hx]
  by_cases h1 : c ≤ 1
  · rw [ite_eq_left h1]
    have : ¬ open' H (H, false) := by simp [open']
    rw [ite_eq_right this]
    split_ifs with h
    · have : 0 < c := h.1
      push_cast; simp; exact_mod_cast this
    · simp
  · rw [ite_eq_right h1]
    by_cases h : open' H (c, g)
    · have h2 : open' H (c - 1, g) := ⟨by simp; omega, by have := h.2.1; simp at this ⊢; omega, h.2.2⟩
      rw [ite_eq_left h, ite_eq_left h2, ite_eq_left h]
      have : c = (c - 1) + 1 := by omega
      dsimp only
      conv_rhs => rw [this]
      push_cast; linarith
    · have h2 : ¬ open' H (c - 1, g) := fun h2 => h ⟨by simp; omega, by have := h2.2.1; simp at this ⊢; omega, h2.2.2⟩
      rw [ite_eq_right h, ite_eq_right h2, ite_eq_right h]; simp

/-- Bounds what is earned by the squared length of the predicted weights, which one episode raises by at most `s²` in the mean. -/
theorem vstar_le (hH : 2 ≤ H) (hs : 0 < s) (hτ : 0 < τ) : ∀ n (z : Mem (ℕ × Bool) k Unit), (∀ u, u ⬝ᵥ z.2.1.1 *ᵥ u ≤ s * (u ⬝ᵥ u)) →
    (mixed (G := world k H) (fits (k := k) (H := H))).memory.Vstar Prod.fst 1 n z ≤
      live H z.1 + hope H s τ (starts H n z.1.1) ((fun i => z.2.2 i ()) ⬝ᵥ fun i => z.2.2 i ()) := by
  have mV := fun n => (mixed_vstar (G := world k H) (fits (k := k) (H := H)) n).1
  have bV : ∀ n z, |(mixed (G := world k H) (fits (k := k) (H := H))).memory.Vstar Prod.fst 1 n z| ≤ n := fun n z => by
    have h := (mixed_vstar (G := world k H) (fits (k := k) (H := H)) n).2 z
    have e : max 0 (task k H).top = 1 := max_eq_right zero_le_one
    rwa [e, mul_one] at h
  generalize hV : (mixed (G := world k H) (fits (k := k) (H := H))).memory.Vstar Prod.fst 1 = V at mV bV ⊢
  intro n
  induction n with
  | zero =>
    intro z _
    have h1 : (0 : ℝ) ≤ hope H s τ (starts H 0 z.1.1) ((fun i => z.2.2 i ()) ⬝ᵥ fun i => z.2.2 i ()) := by simp [hope, starts]
    rw [← hV]
    exact add_nonneg (Nat.cast_nonneg _) h1
  | succ n ih =>
    intro z hz
    rw [← hV]
    refine ciSup_le fun a => ?_
    rw [hV, mixed_backup _ (mV n)]
    change ∫ y, ((if open' H z.1 then (1 : ℝ) else 0) + V n ((model (world k H)).upd z a y)) *
      Belief.pred 1 ((world k H).φ z.1 a) z.2.1.1 z.2.2 y ≤ _
    have hP := z.2.1.2
    set φ := (world k H).φ z.1 a with hφ
    set μ : k → ℝ := fun i => z.2.2 i () with hμ
    have pn : ∀ y, 0 ≤ Belief.pred 1 φ z.2.1.1 z.2.2 y := fun y => (model (world k H)).pred_nonneg z a y
    have p1 := Belief.pred_integral (φ := φ) one_pos hP z.2.2
    have mu := (model (world k H)).upd_meas' z a
    have iL : Integrable fun y => ((if open' H z.1 then 1 else 0) + V n ((model (world k H)).upd z a y)) *
        Belief.pred 1 φ z.2.1.1 z.2.2 y := by
      refine p1.1.bdd_mul (c := 1 + n) (measurable_const.add ((mV n).comp mu)).aestronglyMeasurable (Filter.Eventually.of_forall fun y => ?_)
      refine (norm_add_le _ _).trans (add_le_add ?_ (bV n _))
      split_ifs <;> norm_num
    have next : ∀ y, V n ((model (world k H)).upd z a y) ≤ live H (go H z.1 y)
        + hope H s τ (starts H n (go H z.1 y).1) ((fun i => Belief.stepS 1 φ y z.2.1.1 z.2.2 i ()) ⬝ᵥ fun i => Belief.stepS 1 φ y z.2.1.1 z.2.2 i ()) :=
      fun y => ih ((model (world k H)).upd z a y) fun u => (form_step_le one_pos hP u).trans (hz u)
    by_cases hc : z.1.1 = H
    · -- the first step of an episode
      have φd : φ = dir a := by rw [hφ]; exact ite_eq_left hc
      have φ1 : φ ⬝ᵥ φ = 1 := by rw [φd, dir_sq]
      set c := φ ⬝ᵥ μ with hcd
      set w := Belief.gain 1 z.2.1.1 φ with hw
      set σ := Belief.spread 1 z.2.1.1 φ with hσ
      have fn := form_nonneg hP φ
      have σ1 : 1 ≤ σ := le_add_of_nonneg_right fn
      have σ0 : 0 < σ := by linarith
      set j := starts H n (H - 1) with hj
      set D : ℝ := ((H - 1 : ℕ) : ℝ) with hD
      have D0 : 0 ≤ D := Nat.cast_nonneg _
      have b1 := b0_pos
      set r := μ ⬝ᵥ μ with hr
      -- the write is short
      have ww : (w ⬝ᵥ w) * σ ≤ s ^ 2 := by
        have e1 : (w ⬝ᵥ w) * σ = (z.2.1.1 *ᵥ φ ⬝ᵥ z.2.1.1 *ᵥ φ) / σ := by
          rw [hw, Belief.gain, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← hσ]; field_simp
        have e2 := write_sq hP hs hz φ
        have e3 := hz φ
        rw [φ1, mul_one] at e3
        rw [e1, div_le_iff₀ σ0]
        have e4 := mul_le_mul_of_nonneg_left e3 hs.le
        nlinarith [sq_nonneg s]
      -- the pay of this episode
      have cs : |c| ≤ τ / 2 + r / (2 * τ) := by
        have e1 : c ^ 2 ≤ r := by
          have := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ φ μ
          have h1 : ∑ i, φ i ^ 2 = 1 := by rw [← φ1, dotProduct]; exact Finset.sum_congr rfl fun i _ => pow_two _
          have h2 : ∑ i, μ i ^ 2 = r := by rw [hr, dotProduct]; exact Finset.sum_congr rfl fun i _ => pow_two _
          rwa [h1, h2, one_mul] at this
        have e2 : 0 ≤ (|c| - τ) ^ 2 / (2 * τ) := by positivity
        have e3 : (|c| - τ) ^ 2 / (2 * τ) = c ^ 2 / (2 * τ) + τ / 2 - |c| := by rw [sub_sq, sq_abs]; field_simp; ring
        have e4 : c ^ 2 / (2 * τ) ≤ r / (2 * τ) := by gcongr
        linarith
      have ch := chance_le σ1 c
      set α0 := D * (j * (1 / 2 + b0 * τ / 2) + b0 * (j * r + s ^ 2 * (j * (j - 1) / 2)) / (2 * τ)) with hα0
      set α1 := D * (b0 * (j * (2 * (μ ⬝ᵥ w))) / (2 * τ)) with hα1
      set α2 := D * (b0 * (j * (w ⬝ᵥ w)) / (2 * τ)) with hα2
      have i0 := chance_int σ0 c
      have iN := (Belief.normal_integral c σ0)
      obtain ⟨m1, m2⟩ := centred σ0 c
      let F : ℝ → ℝ := fun u => D * (if 0 < u then 1 else 0) + α0 + α1 * (u - c) + α2 * (u - c) ^ 2
      have eF : ∀ u, F u * Belief.normal c σ u = D * ((if 0 < u then 1 else 0) * Belief.normal c σ u) + α0 * Belief.normal c σ u
          + α1 * ((u - c) * Belief.normal c σ u) + α2 * ((u - c) ^ 2 * Belief.normal c σ u) := fun u => by simp only [F]; ring
      have j1 := (i0.const_mul D).add (iN.1.const_mul α0)
      have j2 := j1.add (m1.1.const_mul α1)
      have iF : Integrable fun u => F u * Belief.normal c σ u := (j2.add (m2.1.const_mul α2)).congr (Filter.Eventually.of_forall fun u => (eF u).symm)
      have vF : ∫ u, F u * Belief.normal c σ u = D * chance c σ + α0 + α2 * σ := by
        refine (integral_congr_ae (Filter.Eventually.of_forall eF)).trans ((integral_add j2 (m2.1.const_mul α2)).trans ?_)
        rw [integral_add' j1 (m1.1.const_mul α1), integral_add' (i0.const_mul D) (iN.1.const_mul α0),
          integral_const_mul, integral_const_mul, integral_const_mul, integral_const_mul, iN.2, m1.2, m2.2]
        rw [chance]; ring
      have cF := coord σ0 (fun j : Unit => φ ⬝ᵥ fun i => z.2.2 i j) () (F := F) iF
      have hle : ∀ y, ((if open' H z.1 then (1 : ℝ) else 0) + V n ((model (world k H)).upd z a y)) * Belief.pred 1 φ z.2.1.1 z.2.2 y ≤
          F (y ()) * Belief.pred 1 φ z.2.1.1 z.2.2 y := fun y => by
        refine mul_le_mul_of_nonneg_right ?_ (pn y)
        have h1 := next y
        have e1 : (fun i => Belief.stepS 1 φ y z.2.1.1 z.2.2 i ()) = μ + (y () - c) • w := stepS_col _ _ _
        have e2 : go H z.1 y = (H - 1, decide (0 < y ())) := ite_eq_left hc
        have e3 : ¬ open' H z.1 := fun h => by have := h.2.1; omega
        have e4 : (live H (H - 1, decide (0 < y ())) : ℝ) = D * if 0 < y () then 1 else 0 := by
          unfold live
          by_cases h : 0 < y ()
          · have : open' H (H - 1, decide (0 < y ())) := ⟨by simp; omega, by simp; omega, by simpa using h⟩
            rw [ite_eq_left this, ite_eq_left h, mul_one]
          · have : ¬ open' H (H - 1, decide (0 < y ())) := fun h' => h (by simpa using h'.2.2)
            rw [ite_eq_right this, ite_eq_right h, mul_zero, Nat.cast_zero]
        rw [e1, e2, e4] at h1
        rw [ite_eq_right e3, zero_add]
        refine h1.trans (le_of_eq ?_)
        simp only [F, hope, dotProduct_add, add_dotProduct, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm w μ, hα0, hα1, hα2,
          ← hr, ← hj, ← hD]
        field_simp; ring
      refine (integral_mono iL cF.1 hle).trans ?_
      refine (cF.2.trans vF).le.trans ?_
      have e5 : starts H (n + 1) z.1.1 = 1 + j := by
        rw [starts, ite_eq_left hc, hc]
        have : ¬ H ≤ 1 := by omega
        rw [ite_eq_right this]
      rw [e5]
      have l0 : (0 : ℝ) ≤ live H z.1 := Nat.cast_nonneg _
      refine le_trans ?_ (le_add_of_nonneg_left l0)
      have e6 : D * chance c σ ≤ D * (1 / 2 + b0 * (τ / 2 + r / (2 * τ))) :=
        mul_le_mul_of_nonneg_left (ch.trans (add_le_add_right (mul_le_mul_of_nonneg_left cs b1.le) _)) D0
      have e7 : α2 * σ ≤ D * (b0 * (j * s ^ 2) / (2 * τ)) := by
        have : α2 * σ = D * (b0 * (j * ((w ⬝ᵥ w) * σ)) / (2 * τ)) := by rw [hα2]; ring
        rw [this]; gcongr
      calc _ ≤ D * (1 / 2 + b0 * (τ / 2 + r / (2 * τ))) + α0 + D * (b0 * (j * s ^ 2) / (2 * τ)) := by linarith
        _ = _ := by simp only [hope, hα0, ← hD]; push_cast; field_simp; ring
    · have φ0 : φ = 0 := by rw [hφ]; exact ite_eq_right hc
      have hle : ∀ y, ((if open' H z.1 then 1 else 0) + V n ((model (world k H)).upd z a y)) * Belief.pred 1 φ z.2.1.1 z.2.2 y ≤
          (live H z.1 + hope H s τ (starts H (n + 1) z.1.1) (μ ⬝ᵥ μ)) * Belief.pred 1 φ z.2.1.1 z.2.2 y := fun y => by
        refine mul_le_mul_of_nonneg_right ?_ (pn y)
        have h1 := next y
        have h2 := live_step hc y
        have e1 : (fun i => Belief.stepS 1 φ y z.2.1.1 z.2.2 i ()) = μ := by rw [φ0]; funext i; simp [Belief.stepS, Belief.kda, Belief.gain, hμ]
        have e2 : starts H (n + 1) z.1.1 = starts H n (go H z.1 y).1 := by
          rw [starts, ite_eq_right hc, zero_add, go, ite_eq_right hc]; split_ifs <;> rfl
        rw [e1] at h1
        rw [e2]; linarith
      refine (integral_mono iL (p1.1.const_mul _) hle).trans (le_of_eq ?_)
      rw [integral_const_mul, p1.2, mul_one]

/-! ##### What knowing the weights earns -/

/-- `Σ |wᵢ| / √d`, the most the first step can shift the outcome. -/
noncomputable def lift (w : k → ℝ) : ℝ := (√(Fintype.card k))⁻¹ * ∑ i, |w i|

lemma lift_eq (w : k → ℝ) : dir (fun i => decide (0 ≤ w i)) ⬝ᵥ w = lift w := by
  rw [lift, dotProduct, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases h : 0 ≤ w i
  · simp [dir, h, abs_of_nonneg h]
  · simp [dir, h, abs_of_neg (not_le.1 h)]

lemma lift_nonneg (w : k → ℝ) : 0 ≤ lift w := mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => abs_nonneg _)

lemma lift_sq (w : k → ℝ) : lift w ^ 2 ≤ w ⬝ᵥ w := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (dir fun i => decide (0 ≤ w i)) w
  have h1 : ∑ i, dir (fun i => decide (0 ≤ w i)) i ^ 2 = 1 := by
    rw [← dir_sq (fun i => decide (0 ≤ w i)), dotProduct]; exact Finset.sum_congr rfl fun i _ => pow_two _
  have h2 : ∑ i, w i ^ 2 = w ⬝ᵥ w := by rw [dotProduct]; exact Finset.sum_congr rfl fun i _ => pow_two _
  rw [h1, h2, one_mul] at h
  rw [← lift_eq]; exact h

/-- Some policy, the one that knows `W`, earns `(H - 1)` times the chance of opening the gate, in every episode. -/
theorem told (hH : 2 ≤ H) (W : Unit → k → ℝ) (N : ℕ) : ∃ π : Policy (k → Bool) (ℝ × (Unit → ℝ)),
    N * (((H - 1 : ℕ) : ℝ) * chance (lift (W ())) 1) ≤ (real (task k H) (Frozen.world (world k H) W)).ret (H, false) π Prod.fst 1 (N * H) := by
  set T := Frozen.world (world k H) W with hT
  set E := real (task k H) T with hE
  have hr : Measurable (Prod.fst : ℝ × (Unit → ℝ) → ℝ) := measurable_fst
  obtain ⟨g, hg⟩ := env_greedy E hr 1
  have env : E.Envelope Prod.fst 1 fun n _ => ENNReal.ofReal (n * 1) := flat_envelope E zero_le_one fun x a => seen_top (T := T) (x, a) le_rfl
  refine ⟨E.play (H, false) (N * H) g hg.meas, ?_⟩
  rw [Env.ret_play_Qstar env one_pos hr ENNReal.ofReal_ne_top hg]
  have mV := Env.measurable_Vstar hr hg
  have bV : ∀ n x, |E.Vstar Prod.fst 1 n x| ≤ n := fun n x => by
    have h := Env.Vstar_le_envelope env hg n x
    rw [mul_one, Real.eNorm_eq_ofReal_abs] at h
    exact (ENNReal.ofReal_le_ofReal_iff (Nat.cast_nonneg n)).1 h
  have back : ∀ n x a, ∫ y, ((if open' H x then (1 : ℝ) else 0) + E.Vstar Prod.fst 1 n (go H x y)) ∂(T (x, a)) ≤ E.Vstar Prod.fst 1 (n + 1) x := fun n x a => by
    have h := seen_integral (task k H) T (x, a) (F := fun o => o.1 + ((1 : ℝ≥0) : ℝ) * E.Vstar Prod.fst 1 n (go H x o.2))
      (measurable_fst.add (((mV n).comp ((move_meas' (τ := task k H) x a).comp measurable_snd)).const_mul _))
    refine le_trans (le_of_eq ?_) (le_ciSup (f := fun a => E.backup Prod.fst 1 (E.Vstar Prod.fst 1 n) x a) (Set.finite_range _).bddAbove a)
    refine Eq.trans ?_ h.symm
    simp only [NNReal.coe_one, one_mul]; rfl
  generalize E.Vstar Prod.fst 1 = V at mV bV back ⊢
  set D : ℝ := ((H - 1 : ℕ) : ℝ) with hD
  set p := chance (lift (W ())) 1 with hp
  induction N with
  | zero => have := abs_le.1 (bV (0 * H) (H, false)); simp at this ⊢; linarith
  | succ q ih =>
    -- while the gate is open or shut
    have mid : ∀ j, j + 1 < H → ∀ b : Bool, q * (D * p) + (if b then ((j + 1 : ℕ) : ℝ) else 0) ≤ V (q * H + (j + 1)) (j + 1, b) := by
      intro j
      induction j with
      | zero =>
        intro hj b
        refine le_trans ?_ (back (q * H) (1, b) (Classical.arbitrary _))
        have e : ∀ y, go H (1, b) y = (H, false) := fun y => by
          have : (1 : ℕ) ≠ H := by omega
          simp [go, this]
        simp only [e, integral_const, probReal_univ, one_smul]
        have : (if open' H (1, b) then (1 : ℝ) else 0) = if b then ((0 + 1 : ℕ) : ℝ) else 0 := by
          have : 1 < H := by omega
          simp [open', this]
        rw [this]; linarith
      | succ j ihj =>
        intro hj b
        refine le_trans ?_ (back (q * H + (j + 1)) (j + 1 + 1, b) (Classical.arbitrary _))
        have e : ∀ y, go H (j + 1 + 1, b) y = (j + 1, b) := fun y => by
          have : j + 1 + 1 ≠ H := by omega
          simp [go, this]
        simp only [e, integral_const, probReal_univ, one_smul]
        have h1 : (if open' H (j + 1 + 1, b) then (1 : ℝ) else 0) = if b then 1 else 0 := by simp [open', hj]
        have h2 := ihj (by omega) b
        rw [h1]
        cases b
        · simpa using h2
        · simp only [ite_true] at h2 ⊢; push_cast at h2 ⊢; linarith
    obtain ⟨h, rfl⟩ : ∃ h, H = h + 2 := ⟨H - 2, by omega⟩
    have e0 : (q + 1) * (h + 2) = q * (h + 2) + (h + 1) + 1 := by ring
    rw [e0]
    let a : k → Bool := fun i => decide (0 ≤ W () i)
    refine le_trans ?_ (back (q * (h + 2) + (h + 1)) (h + 2, false) a)
    have c1 : ¬ open' (h + 2) (h + 2, false) := by simp [open']
    simp only [ite_eq_right c1, zero_add]
    have lo : ∀ y : Unit → ℝ, q * (D * p) + D * (if 0 < y () then 1 else 0) ≤ V (q * (h + 2) + (h + 1)) (go (h + 2) (h + 2, false) y) := fun y => by
      have := mid h (by omega) (decide (0 < y ()))
      have e : go (h + 2) (h + 2, false) y = (h + 1, decide (0 < y ())) := by simp [go]
      rw [e]
      refine le_trans (le_of_eq ?_) this
      have hD' : D = ((h + 1 : ℕ) : ℝ) := by rw [hD]; rfl
      rw [hD']; congr 1
      by_cases hy : 0 < y () <;> simp [hy]
    have mI : Measurable fun y : Unit → ℝ => if 0 < y () then (1 : ℝ) else 0 :=
      Measurable.ite (measurableSet_lt measurable_const (measurable_pi_apply ())) measurable_const measurable_const
    have iI : Integrable (fun y : Unit → ℝ => if 0 < y () then (1 : ℝ) else 0) (T ((h + 2, false), a)) :=
      Integrable.of_bound (C := 1) mI.aestronglyMeasurable (Filter.Eventually.of_forall fun y => by split_ifs <;> norm_num)
    have iV : Integrable (fun y => V (q * (h + 2) + (h + 1)) (go (h + 2) (h + 2, false) y)) (T ((h + 2, false), a)) :=
      Integrable.of_bound (C := ((q * (h + 2) + (h + 1) : ℕ) : ℝ)) ((mV _).comp (move_meas' (τ := task k (h + 2)) (h + 2, false) a)).aestronglyMeasurable
        (Filter.Eventually.of_forall fun y => bV _ _)
    refine le_trans (le_of_eq ?_) (integral_mono ((integrable_const _).add (iI.const_mul D)) iV lo)
    have ch : ∫ y : Unit → ℝ, (if 0 < y () then (1 : ℝ) else 0) ∂(T ((h + 2, false), a)) = p := by
      rw [hT, world_integral]
      have φe : (world k (h + 2)).φ (h + 2, false) a = dir a := ite_eq_left rfl
      rw [φe]
      have := (coord one_pos (fun j : Unit => dir a ⬝ᵥ W j) () (F := fun t => if 0 < t then 1 else 0) (chance_int one_pos _)).2
      refine this.trans ?_
      rw [lift_eq]; rfl
    refine Eq.trans ?_ (integral_add (integrable_const _) (iI.const_mul D)).symm
    rw [integral_const_mul D (fun y : Unit → ℝ => if 0 < y () then (1 : ℝ) else 0), ch]
    simp only [integral_const, probReal_univ, one_smul]; push_cast; ring

end Gate

namespace Gate

open Bamdp.Gaussian Bamdp.Frozen

variable {k : Type*} [Fintype k] [DecidableEq k] [Nonempty k] {H : ℕ} {s : ℝ}

/-! ##### The two together -/

/-- Nothing is known but that each weight has variance `s`. -/
noncomputable def prior (k : Type*) [Fintype k] [DecidableEq k] {s : ℝ} (hs : 0 < s) : Bel k Unit Unit :=
  ((⟨s • 1, PosDef.one.smul hs⟩, 0), ())

lemma prior_split (hs : 0 < s) (W : Unit → k → ℝ) :
    Belief.belief (s • (1 : Matrix k k ℝ)) (0 : Matrix k Unit ℝ) W = ∏ i, Belief.normal 0 s (W () i) := by
  have i1 : (s • (1 : Matrix k k ℝ))⁻¹ = s⁻¹ • 1 := by
    refine inv_eq_right_inv ?_
    rw [smul_mul_smul_comm, mul_inv_cancel₀ hs.ne', one_smul, one_mul]
  have p2 : (0 : ℝ) ≤ 2 * Real.pi := by have := Real.pi_pos; positivity
  have d1 : √(s • (1 : Matrix k k ℝ)).det = √s ^ Fintype.card k := by
    rw [det_smul, det_one, mul_one, Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity), ← mul_pow, Real.mul_self_sqrt hs.le]
  unfold Belief.belief Belief.normalVec Belief.normal Belief.energy
  rw [Fintype.prod_unique, i1, d1, Finset.prod_mul_distrib, ← Real.exp_sum, Finset.prod_const, Finset.card_univ, ← mul_pow,
    ← Real.sqrt_mul p2, inv_pow]
  congr 2
  change -((W () - 0) ⬝ᵥ (s⁻¹ • (1 : Matrix k k ℝ)) *ᵥ (W () - 0)) / 2 = _
  rw [sub_zero, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, dotProduct, Finset.mul_sum, ← Finset.sum_neg_distrib, Finset.sum_div]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- One output is as good as none. -/
lemma unique_int {g : (k → ℝ) → ℝ} (h : Integrable g) :
    Integrable (fun W : Unit → k → ℝ => g (W ())) ∧ ∫ W : Unit → k → ℝ, g (W ()) = ∫ w, g w := by
  have e : MeasurePreserving (MeasurableEquiv.funUnique Unit (k → ℝ)) volume volume := volume_preserving_funUnique Unit (k → ℝ)
  exact ⟨e.integrable_comp_of_integrable h, e.integral_comp (MeasurableEquiv.measurableEmbedding _) g⟩

lemma prior_mean (hs : 0 < s) (i : k) {F : ℝ → ℝ} (iF : Integrable fun u => F u * Belief.normal 0 s u) :
    Integrable (fun W : Unit → k → ℝ => F (W () i)) (drawn (world k H) (prior k hs) (H, false)) ∧
      ∫ W, F (W () i) ∂(drawn (world k H) (prior k hs) (H, false)) = ∫ u, F u * Belief.normal 0 s u := by
  obtain ⟨c1, c2⟩ := coord hs (fun _ : k => 0) i iF
  have b := prior_split (k := k) hs
  have bm := belief_meas' (s • (1 : Matrix k k ℝ)) (0 : Matrix k Unit ℝ)
  have dr : drawn (world k H) (prior k hs) (H, false) = volume.withDensity fun W => ENNReal.ofReal (Belief.belief (s • (1 : Matrix k k ℝ)) 0 W) :=
    densKer_apply (Bamdp.Gaussian.model (world k H)).belief_meas _
  rw [dr]
  generalize Belief.belief (s • (1 : Matrix k k ℝ)) (0 : Matrix k Unit ℝ) = B at b bm ⊢
  have b0 : ∀ W, 0 ≤ B W := fun W => by rw [b]; exact Finset.prod_nonneg fun _ _ => normal_nonneg' _ _ _
  obtain ⟨u1, u2⟩ := unique_int c1
  have eq : (fun W : Unit → k → ℝ => (ENNReal.ofReal (B W)).toReal • F (W () i)) = fun W => F (W () i) * ∏ l, Belief.normal 0 s (W () l) := by
    funext W; rw [ENNReal.toReal_ofReal (b0 W), b, smul_eq_mul, mul_comm]
  have fin : ∀ᵐ W : Unit → k → ℝ, ENNReal.ofReal (B W) < ∞ := Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top
  constructor
  · refine (integrable_withDensity_iff_integrable_smul' bm.ennreal_ofReal fin).2 ?_
    rw [eq]; exact u1
  · refine (integral_withDensity_eq_integral_toReal_smul bm.ennreal_ofReal fin _).trans ?_
    rw [eq]; exact u2.trans c2

/-- What the first step is worth to whoever knows the weights, in the mean over the prior. -/
lemma lift_mean (hs : 0 < s) : Integrable (fun W : Unit → k → ℝ => lift (W ()) - W () ⬝ᵥ W () / 2) (drawn (world k H) (prior k hs) (H, false)) ∧
    ∫ W : Unit → k → ℝ, (lift (W ()) - W () ⬝ᵥ W () / 2) ∂(drawn (world k H) (prior k hs) (H, false)) =
      √(Fintype.card k) * √(2 * s / Real.pi) - Fintype.card k * s / 2 := by
  have d0 : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have a1 : Integrable fun u => |u| * Belief.normal 0 s u := to_gauss_int hs 0 ((memLp_id_gaussianReal 1).integrable le_rfl).abs
  have a2 : Integrable fun u => u * u * Belief.normal 0 s u :=
    (centred hs 0).2.1.congr (Filter.Eventually.of_forall fun u => by simp only [sub_zero, pow_two])
  have e1 : ∫ u, |u| * Belief.normal 0 s u = √(2 * s / Real.pi) := (to_gauss hs 0 fun u => |u|).trans (abs_mean hs)
  have e2 : ∫ u, u * u * Belief.normal 0 s u = s := by
    exact (integral_congr_ae (Filter.Eventually.of_forall fun u => by simp only [sub_zero, pow_two])).trans (centred hs 0).2.2
  have m1 := fun i : k => prior_mean (H := H) hs i (F := fun u => |u|) a1
  have m2 := fun i : k => prior_mean (H := H) hs i (F := fun u => u * u) a2
  have i1 := (integrable_finsetSum Finset.univ fun i _ => (m1 i).1).const_mul (√(Fintype.card k : ℝ))⁻¹
  have i2 := (integrable_finsetSum Finset.univ fun i _ => (m2 i).1).div_const 2
  refine ⟨i1.sub i2, ?_⟩
  refine (integral_sub i1 i2).trans ?_
  rw [integral_const_mul, integral_div, integral_finsetSum _ fun i _ => (m1 i).1, integral_finsetSum _ fun i _ => (m2 i).1]
  simp only [fun i => (m1 i).2, fun i => (m2 i).2, e1, e2, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have : (√(Fintype.card k : ℝ))⁻¹ * (Fintype.card k * √(2 * s / Real.pi)) = √(Fintype.card k) * √(2 * s / Real.pi) := by
    have h := Real.mul_self_sqrt d0.le
    have h' : √(Fintype.card k : ℝ) ≠ 0 := (Real.sqrt_pos.2 d0).ne'
    nth_rewrite 2 [← h]; field_simp
  rw [this]

lemma chance_meas : Measurable fun a => chance a 1 := by
  have n : Measurable fun p : ℝ × ℝ => Belief.normal p.1 1 p.2 := by unfold Belief.normal; fun_prop
  have : Measurable fun p : ℝ × ℝ => (if 0 < p.2 then (1 : ℝ) else 0) * Belief.normal p.1 1 p.2 :=
    (Measurable.ite (measurableSet_lt measurable_const measurable_snd) measurable_const measurable_const).mul n
  exact this.stronglyMeasurable.integral_prod_right'.measurable

lemma chance_mem (a : ℝ) : 0 ≤ chance a 1 ∧ chance a 1 ≤ 1 := by
  have i := Belief.normal_integral a one_pos
  refine ⟨integral_nonneg fun t => mul_nonneg (by split_ifs <;> norm_num) (normal_nonneg' _ _ _), ?_⟩
  refine le_trans (integral_mono (chance_int one_pos a) i.1 fun t => ?_) (le_of_eq i.2)
  show (if 0 < t then (1 : ℝ) else 0) * Belief.normal a 1 t ≤ Belief.normal a 1 t
  split_ifs
  · rw [one_mul]
  · rw [zero_mul]; exact normal_nonneg' _ _ _

/-- **No policy avoids this loss.** `d` hidden weights, `N` episodes of `H` steps, each paying at most `H - 1`. In the mean over worlds whose
weights have variance `s`, every policy, randomised or not, using all it has seen, earns less than the policies of `told` by at least the
number on the left. `s` is free, and the number is positive only for small `s`. -/
theorem no_policy_mean (hH : 2 ≤ H) (hs : 0 < s) {N : ℕ} (hN : 0 < N) (π : Policy (k → Bool) (ℝ × (Unit → ℝ))) :
    Integrable (fun W => N * (((H - 1 : ℕ) : ℝ) * chance (lift (W ())) 1) - (real (task k H) (Frozen.world (world k H) W)).ret (H, false) π Prod.fst 1 (N * H))
      (drawn (world k H) (prior k hs) (H, false)) ∧
    ((H - 1 : ℕ) : ℝ) * (b0 * (N * (√(Fintype.card k) * √(2 * s / Real.pi) - Fintype.card k * s / 2) - N * √N * s / √2)) ≤
      ∫ W, (N * (((H - 1 : ℕ) : ℝ) * chance (lift (W ())) 1)
        - (real (task k H) (Frozen.world (world k H) W)).ret (H, false) π Prod.fst 1 (N * H)) ∂(drawn (world k H) (prior k hs) (H, false)) := by
  have N0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have s2 : (0 : ℝ) < √2 := Real.sqrt_pos.2 two_pos
  have s22 : √(2 : ℝ) ^ 2 = 2 := Real.sq_sqrt two_pos.le
  have sN : 0 < √(N : ℝ) := Real.sqrt_pos.2 N0
  have sN2 : √(N : ℝ) ^ 2 = N := Real.sq_sqrt N0.le
  set D : ℝ := ((H - 1 : ℕ) : ℝ) with hD
  have D0 : 0 ≤ D := Nat.cast_nonneg _
  have b1 := b0_pos
  obtain ⟨iT, eT⟩ := lift_mean (k := k) (H := H) hs
  have hh := fits (k := k) (H := H)
  obtain ⟨iR, -⟩ := mixed_ret hh (prior k hs) (H, false) π (N * H)
  have up := mixed_best hh (prior k hs) (H, false) π (N * H)
  have v := vstar_le (k := k) hH hs (τ := √N * s / √2) (by positivity) (N * H) ((H, false), (prior k hs).1) fun u => le_of_eq (by
    simp [prior, smul_mulVec, dotProduct_smul])
  have z0 : (fun i => (prior k hs).1.2 i ()) ⬝ᵥ (fun i => (prior k hs).1.2 i ()) = 0 := by simp [prior, dotProduct]
  have l0 : live H (H, false) = 0 := by simp [live, open']
  dsimp only at v
  rw [z0, l0, Frozen.starts_eq (by omega), Nat.cast_zero, zero_add] at v
  have mc : Measurable fun W : Unit → k → ℝ => chance (lift (W ())) 1 := chance_meas.comp (by unfold lift; fun_prop)
  have ic : Integrable (fun W : Unit → k → ℝ => N * (D * chance (lift (W ())) 1)) (drawn (world k H) (prior k hs) (H, false)) :=
    ((Integrable.of_bound (C := 1) mc.aestronglyMeasurable (Filter.Eventually.of_forall fun W => by
      rw [Real.norm_of_nonneg (chance_mem _).1]; exact (chance_mem _).2)).const_mul _).const_mul _
  refine ⟨ic.sub iR, ?_⟩
  rw [integral_sub ic iR]
  have lo : N * (D * (1 / 2 + b0 * (√(Fintype.card k) * √(2 * s / Real.pi) - Fintype.card k * s / 2))) ≤
      ∫ W : Unit → k → ℝ, N * (D * chance (lift (W ())) 1) ∂(drawn (world k H) (prior k hs) (H, false)) := by
    have i1 := (((integrable_const (1 / 2 : ℝ)).add (iT.const_mul b0)).const_mul D).const_mul (N : ℝ)
    have h := integral_mono i1 ic fun W => by
      refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ((le_trans ?_ (le_chance (lift_nonneg (W ()))))) D0) N0.le
      refine add_le_add_right (mul_le_mul_of_nonneg_left ?_ b1.le) _
      linarith [lift_sq (W ())]
    refine le_trans (le_of_eq ?_) h
    rw [integral_const_mul, integral_const_mul, integral_add' (integrable_const _) (iT.const_mul b0), integral_const_mul, eT]
    simp
  have e : hope H s (√N * s / √2) N 0 ≤ N * (D * (1 / 2)) + D * (b0 * (N * √N * s / √2)) := by
    have e1 : (N : ℝ) * (N - 1) / 2 ≤ N * N / 2 := by nlinarith
    have e2 : hope H s (√N * s / √2) N 0 ≤ D * (N * (1 / 2 + b0 * (√N * s / √2) / 2) + b0 * (N * 0 + s ^ 2 * (N * N / 2)) / (2 * (√N * s / √2))) := by
      unfold hope; rw [← hD]; gcongr
    refine e2.trans (le_of_eq ?_)
    have e3 : b0 * (N * 0 + s ^ 2 * (N * N / 2)) / (2 * (√N * s / √2)) = b0 * (N * √N * s / √2) / 2 := by
      have : (N : ℝ) * N = √N ^ 2 * N := by rw [sN2]
      rw [this, mul_zero, zero_add]; field_simp; rw [s22]
    rw [e3]; ring
  have := up.trans (v.trans e)
  linarith

/-- The prior that hurts most, up to constants: the more episodes to come, the closer the worlds. -/
noncomputable def tight (k : Type*) [Fintype k] (N : ℕ) : ℝ := Fintype.card k / (Real.pi * N)

lemma tight_pos {N : ℕ} (hN : 0 < N) : 0 < tight k N := by
  have d0 : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have N0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have := Real.pi_pos
  unfold tight; positivity

lemma rate_num {N : ℕ} (hN0 : 0 < N) (hN : 4 * Fintype.card k ^ 2 ≤ N) : (Fintype.card k * √N) / 18 ≤
    b0 * (N * (√(Fintype.card k) * √(2 * tight k N / Real.pi) - Fintype.card k * tight k N / 2) - N * √N * tight k N / √2) := by
  unfold tight
  set d : ℝ := (Fintype.card k : ℝ) with hd
  have d0 : 0 < d := Nat.cast_pos.2 Fintype.card_pos
  have N0 : (0 : ℝ) < N := Nat.cast_pos.2 hN0
  have pi0 := Real.pi_pos
  set R := √(N : ℝ) with hR
  have R0 : 0 < R := Real.sqrt_pos.2 N0
  have R2 : R ^ 2 = N := Real.sq_sqrt N0.le
  have s2 : (0 : ℝ) < √2 := Real.sqrt_pos.2 two_pos
  have s22 : √(2 : ℝ) ^ 2 = 2 := Real.sq_sqrt two_pos.le
  have hdR : 2 * d ≤ R := by
    refine Real.le_sqrt_of_sq_le ?_
    have : ((4 * Fintype.card k ^ 2 : ℕ) : ℝ) ≤ N := Nat.cast_le.2 hN
    push_cast at this; rw [← hd] at this; nlinarith
  have e1 : √d * √(2 * (d / (Real.pi * N)) / Real.pi) = √2 * d / (Real.pi * R) := by
    rw [← Real.sqrt_mul d0.le, Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
    have : √2 * d / (Real.pi * R) * (√2 * d / (Real.pi * R)) = √2 ^ 2 * d ^ 2 / (Real.pi ^ 2 * R ^ 2) := by ring
    rw [this, s22, R2]; field_simp
  have e2 : N * (√d * √(2 * (d / (Real.pi * N)) / Real.pi) - d * (d / (Real.pi * N)) / 2) - N * R * (d / (Real.pi * N)) / √2 =
      d * R * (√2 / (2 * Real.pi)) - d ^ 2 / (2 * Real.pi) := by
    have h2 : (1 : ℝ) / √2 = √2 / 2 := by rw [div_eq_div_iff s2.ne' two_ne_zero]; nlinarith
    have h3 : N * R * (d / (Real.pi * N)) / √2 = R * d / Real.pi * (√2 / 2) := by rw [← h2]; field_simp
    rw [e1, h3, ← R2]; field_simp; ring
  rw [e2]
  have p1 := Real.pi_lt_d4
  have e3 : (0.41421 : ℝ) + 0.5 ≤ √2 - 0.5 := by
    have : (1.41421 : ℝ) ≤ √2 := Real.le_sqrt_of_sq_le (by norm_num)
    linarith
  have e4 : d * R * (0.9142 / (2 * Real.pi)) ≤ d * R * (√2 / (2 * Real.pi)) - d ^ 2 / (2 * Real.pi) := by
    have : d ^ 2 / (2 * Real.pi) ≤ d * R * (0.5 / (2 * Real.pi)) := by
      rw [← mul_div_assoc]; gcongr; nlinarith
    have h4 : d * R * (0.9142 / (2 * Real.pi)) + d * R * (0.5 / (2 * Real.pi)) ≤ d * R * (√2 / (2 * Real.pi)) := by
      rw [← mul_add, ← add_div]; gcongr; linarith
    linarith
  have e5 : (1 : ℝ) / 18 ≤ b0 * (0.9142 / (2 * Real.pi)) := by
    have h5 : √(2 * Real.pi) ≤ 2.5067 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num at p1 ⊢; linarith⟩
    have h6 : (1 : ℝ) / 2.5067 ≤ b0 := by unfold b0; rw [one_div]; exact inv_anti₀ (by positivity) h5
    have h7 : (0.9142 : ℝ) / 6.2832 ≤ 0.9142 / (2 * Real.pi) := by gcongr; linarith
    calc (1 : ℝ) / 18 ≤ 1 / 2.5067 * (0.9142 / 6.2832) := by norm_num
      _ ≤ _ := by gcongr
  calc d * R / 18 = d * R * (1 / 18) := by ring
    _ ≤ d * R * (b0 * (0.9142 / (2 * Real.pi))) := by gcongr
    _ = b0 * (d * R * (0.9142 / (2 * Real.pi))) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left e4 b0_pos.le

/-- **`(H - 1) d √N / 18`, from `4 d²` episodes on**, in the mean over the prior `tight`. -/
theorem no_policy_rate (hH : 2 ≤ H) {N : ℕ} (hN0 : 0 < N) (hN : 4 * Fintype.card k ^ 2 ≤ N) (π : Policy (k → Bool) (ℝ × (Unit → ℝ))) :
    ((H - 1 : ℕ) : ℝ) * (Fintype.card k * √N / 18) ≤ ∫ W, (N * (((H - 1 : ℕ) : ℝ) * chance (lift (W ())) 1)
      - (real (task k H) (Frozen.world (world k H) W)).ret (H, false) π Prod.fst 1 (N * H))
        ∂(drawn (world k H) (prior k (tight_pos (k := k) hN0)) (H, false)) :=
  (mul_le_mul_of_nonneg_left (rate_num (k := k) hN0 hN) (Nat.cast_nonneg _)).trans (no_policy_mean hH (tight_pos (k := k) hN0) hN0 π).2

lemma sq_mean (hs : 0 < s) : Integrable (fun W : Unit → k → ℝ => W () ⬝ᵥ W ()) (drawn (world k H) (prior k hs) (H, false)) ∧
    ∫ W : Unit → k → ℝ, W () ⬝ᵥ W () ∂(drawn (world k H) (prior k hs) (H, false)) = Fintype.card k * s := by
  have a2 : Integrable fun u => u * u * Belief.normal 0 s u :=
    (centred hs 0).2.1.congr (Filter.Eventually.of_forall fun u => by simp only [sub_zero, pow_two])
  have e2 : ∫ u, u * u * Belief.normal 0 s u = s :=
    (integral_congr_ae (Filter.Eventually.of_forall fun u => by simp only [sub_zero, pow_two])).trans (centred hs 0).2.2
  have m2 := fun i : k => prior_mean (H := H) hs i (F := fun u => u * u) a2
  refine ⟨integrable_finsetSum Finset.univ fun i _ => (m2 i).1, ?_⟩
  refine (integral_finsetSum _ fun i _ => (m2 i).1).trans ?_
  simp only [fun i => (m2 i).2, e2, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

lemma ret_nonneg (W : Unit → k → ℝ) (π : Policy (k → Bool) (ℝ × (Unit → ℝ))) (n : ℕ) :
    0 ≤ (real (task k H) (Frozen.world (world k H) W)).ret (H, false) π Prod.fst 1 n := by
  set T := Frozen.world (world k H) W with hT
  set E := real (task k H) T with hE
  have hr : Measurable (Prod.fst : ℝ × (Unit → ℝ) → ℝ) := measurable_fst
  have env : E.Envelope Prod.fst 1 fun n _ => ENNReal.ofReal (n * 1) := flat_envelope E zero_le_one fun x a => seen_top (T := T) (x, a) le_rfl
  have h := Env.value_sub_ret (N := n) (x0 := (H, false)) env one_pos hr ENNReal.ofReal_ne_top (V := fun _ _ => 0) (fun _ => measurable_const)
    (fun n x => by simp) (fun _ => rfl) π
  have b : ∀ q : (ℕ × Bool) × (k → Bool), 0 ≤ E.backup Prod.fst 1 (fun _ => 0) q.1 q.2 := fun q => by
    have e : E.backup Prod.fst 1 (fun _ => 0) q.1 q.2 = ∫ o, o.1 ∂(seen (task k H) T q) := by unfold Env.backup; simp only [mul_zero, add_zero]; rfl
    rw [e, seen_integral (task k H) T q hr]
    exact integral_nonneg fun y => (task k H).pay_nonneg q.1 q.2 y
  have l : ∑ j ∈ Finset.range n, ((1 : ℝ≥0) : ℝ) ^ j * ∫ q, ((0 : ℝ) - E.backup Prod.fst 1 (fun _ => 0) q.1 q.2) ∂(E.visit (H, false) π j) ≤ 0 :=
    Finset.sum_nonpos fun j _ => mul_nonpos_of_nonneg_of_nonpos (by simp) (integral_nonpos fun q => by simpa using b q)
  linarith

/-- **For every policy there is a world of bounded size, `|W|² ≤ 6`, in which another policy earns `(H - 1) d √N / 36` more.** -/
theorem no_policy_ball (hH : 2 ≤ H) {N : ℕ} (hN : 4 * Fintype.card k ^ 2 ≤ N) (π : Policy (k → Bool) (ℝ × (Unit → ℝ))) :
    ∃ W : Unit → k → ℝ, W () ⬝ᵥ W () ≤ 6 ∧ ∃ π' : Policy (k → Bool) (ℝ × (Unit → ℝ)),
      ((H - 1 : ℕ) : ℝ) * (Fintype.card k * √N / 36) ≤
        (real (task k H) (Frozen.world (world k H) W)).ret (H, false) π' Prod.fst 1 (N * H)
          - (real (task k H) (Frozen.world (world k H) W)).ret (H, false) π Prod.fst 1 (N * H) := by
  have hN0 : 0 < N := lt_of_lt_of_le (by have : 0 < Fintype.card k := Fintype.card_pos; positivity) hN
  have hs := tight_pos (k := k) hN0
  have h1 := no_policy_rate hH hN0 hN π
  obtain ⟨i1, -⟩ := no_policy_mean hH hs hN0 π
  obtain ⟨i2, e2⟩ := sq_mean (k := k) (H := H) hs
  set d : ℝ := (Fintype.card k : ℝ) with hd
  set D : ℝ := ((H - 1 : ℕ) : ℝ) with hD
  have d0 : 0 < d := Nat.cast_pos.2 Fintype.card_pos
  have D0 : 0 < D := Nat.cast_pos.2 (by omega)
  have N0 : (0 : ℝ) < N := Nat.cast_pos.2 hN0
  have pi0 := Real.pi_pos
  have R0 : 0 < √(N : ℝ) := Real.sqrt_pos.2 N0
  have R2 : √(N : ℝ) ^ 2 = N := Real.sq_sqrt N0.le
  have hdR : 2 * d ≤ √(N : ℝ) := by
    refine Real.le_sqrt_of_sq_le ?_
    have : ((4 * Fintype.card k ^ 2 : ℕ) : ℝ) ≤ N := Nat.cast_le.2 hN
    push_cast at this; rw [← hd] at this; nlinarith
  -- the price per unit of squared length that takes half of the loss
  set c : ℝ := D * √N * N * Real.pi / (36 * d) with hc
  have c0 : 0 < c := by positivity
  obtain ⟨W, hW⟩ := exists_integral_le (i1.sub (i2.const_mul c))
  have e3 : c * (d * tight k N) = D * (d * √N / 36) := by rw [hc, tight, ← hd]; field_simp
  have h2 := integral_sub i1 (i2.const_mul c)
  rw [integral_const_mul, e2, e3] at h2
  simp only [Pi.sub_apply] at hW
  have hW' : D * (d * √N / 36) + c * (W () ⬝ᵥ W ()) ≤ N * (D * chance (lift (W ())) 1)
      - (real (task k H) (Frozen.world (world k H) W)).ret (H, false) π Prod.fst 1 (N * H) := by
    have : D * (d * √N / 18) = D * (d * √N / 36) + D * (d * √N / 36) := by ring
    linarith
  obtain ⟨π', hπ⟩ := told hH W N
  have w0 : 0 ≤ W () ⬝ᵥ W () := Finset.sum_nonneg fun i _ => mul_self_nonneg _
  refine ⟨W, ?_, π', ?_⟩
  · have r0 := ret_nonneg (H := H) W π (N * H)
    have ch := (chance_mem (lift (W ()))).2
    have b1 : N * (D * chance (lift (W ())) 1) ≤ N * D := by
      refine mul_le_mul_of_nonneg_left ?_ N0.le; nlinarith
    have b2 : 0 < D * (d * √N / 36) := by positivity
    have b3 : c * (W () ⬝ᵥ W ()) ≤ N * D := by linarith
    have b4 : N * D ≤ c * 6 := by
      rw [hc, div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
      have p3 := Real.pi_gt_three
      have : 36 * d ≤ √N * Real.pi * 6 := by nlinarith
      calc N * D * (36 * d) ≤ N * D * (√N * Real.pi * 6) := by gcongr
        _ = _ := by ring
    exact le_of_mul_le_mul_left (b3.trans b4) c0
  · have := mul_nonneg c0.le w0
    linarith

end Gate

/-! ### 7. Regression on the next value, and mixtures -/

section Mixture

/-- **Where value-targeted regression is linear.** If the outcome law of every `(s, a)` is one mixture of `D` known laws, with the same unknown
weights `w` everywhere, then whatever the critic `V` is, the mean of the next value is linear in `w`, with features the critic can compute. -/
theorem mixture_linear {X Y ι : Type*} [MeasurableSpace Y] [Fintype ι] (P : ι → X → Measure Y) (w : ι → ℝ≥0) (V : Y → ℝ)
    (hV : ∀ i x, Integrable V (P i x)) (x : X) :
    ∫ y, V y ∂(∑ i, w i • P i x) = ∑ i, (w i : ℝ) * ∫ y, V y ∂(P i x) := by
  rw [integral_finsetSum_measure fun i _ => (hV i x).smul_measure_nnreal]
  exact Finset.sum_congr rfl fun i _ => integral_smul_nnreal_measure _ _

lemma chance_tendsto : Filter.Tendsto (fun a => chance a 1) Filter.atTop (nhds 1) := by
  have i := Belief.normal_integral 0 one_pos
  have h := (aecover_Iic (μ := volume) Filter.tendsto_id).integral_tendsto_of_countably_generated i.1
  rw [i.2] at h
  simp only [id] at h
  simpa only [chance_eq] using h

/-- **No finite number of features makes the next value linear in the world of this file**, not even with one state, one action, one weight `w` and
one output `w + noise`. The critic is `1` on outcomes above `b` and `0` below; the features `ψ` may depend on it in any way. -/
theorem not_linear (D : ℕ) : ¬ ∃ (θ ψ : ℝ → Fin D → ℝ), ∀ w b : ℝ, chance (w - b) 1 = θ w ⬝ᵥ ψ b := by
  rintro ⟨θ, ψ, h⟩
  let f : ℝ → ℝ := fun a => chance a 1
  have hbot : Filter.Tendsto f Filter.atBot (nhds 0) := by
    have e : f = fun a => 1 - chance (-a) 1 := by
      funext a
      have i := (Belief.normal_integral 0 one_pos)
      have h1 := chance_sub one_pos a
      have h2 := chance_sub one_pos (-a)
      have h3 : ∫ u in (0 : ℝ)..(-a), Belief.normal 0 1 u = - ∫ u in (0 : ℝ)..a, Belief.normal 0 1 u := by
        have := intervalIntegral.integral_comp_neg (a := 0) (b := a) (fun u => Belief.normal 0 1 u)
        have e2 : (fun u : ℝ => Belief.normal 0 1 (-u)) = Belief.normal 0 1 := by funext u; unfold Belief.normal; congr 3; ring
        rw [e2, neg_zero] at this
        rw [this, intervalIntegral.integral_symm]
      simp only [f]; rw [h1, h2, h3]; ring
    rw [e]
    have := (chance_tendsto.comp Filter.tendsto_neg_atBot_atTop).const_sub 1
    simpa using this
  have f0 : f 0 = 1 / 2 := chance_zero one_pos
  let M : ℝ → Matrix (Fin (D + 1)) (Fin (D + 1)) ℝ := fun R i j => f (R * (i : ℕ) - R * (j : ℕ))
  let T : Matrix (Fin (D + 1)) (Fin (D + 1)) ℝ := fun i j => if j < i then 1 else if i = j then 1 / 2 else 0
  have dM : ∀ R, (M R).det = 0 := fun R => by
    let g : (Fin (D + 1) → ℝ) →ₗ[ℝ] (Fin D → ℝ) :=
      { toFun := fun v => ∑ j : Fin (D + 1), v j • ψ (R * (j : ℕ))
        map_add' := fun u v => by simp [add_smul, Finset.sum_add_distrib]
        map_smul' := fun r v => by simp [mul_smul, Finset.smul_sum] }
    have hk : LinearMap.ker g ≠ ⊥ := g.ker_ne_bot_of_finrank_lt (by simp)
    obtain ⟨v, hv, v0⟩ := (Submodule.ne_bot_iff _).1 hk
    refine exists_mulVec_eq_zero_iff.1 ⟨v, v0, funext fun i => ?_⟩
    have hv' : ∑ j : Fin (D + 1), v j • ψ (R * (j : ℕ)) = 0 := hv
    calc ∑ j : Fin (D + 1), f (R * (i : ℕ) - R * (j : ℕ)) * v j = ∑ j : Fin (D + 1), θ (R * (i : ℕ)) ⬝ᵥ (v j • ψ (R * (j : ℕ))) :=
          Finset.sum_congr rfl fun j _ => by simp only [f, h, dotProduct_smul, smul_eq_mul]; ring
      _ = 0 := by rw [← dotProduct_sum, hv', dotProduct_zero]
  have lim : Filter.Tendsto M Filter.atTop (nhds T) := by
    refine tendsto_pi_nhds.2 fun i => tendsto_pi_nhds.2 fun j => ?_
    have e : (fun R => M R i j) = fun R : ℝ => f (((i : ℕ) - (j : ℕ) : ℝ) * R) := by funext R; simp only [M]; congr 1; ring
    rw [e]
    rcases lt_trichotomy i j with hij | rfl | hij
    · have e : T i j = 0 := by simp only [T]; rw [ite_eq_right (not_lt.2 hij.le), ite_eq_right hij.ne]
      rw [e]
      have : ((i : ℕ) - (j : ℕ) : ℝ) < 0 := sub_neg.2 (Nat.cast_lt.2 hij)
      exact hbot.comp (Filter.tendsto_id.const_mul_atTop_of_neg this)
    · have e : T i i = f 0 := by simp [T, f0]
      rw [e]; simp
    · have e : T i j = 1 := by simp only [T]; rw [ite_eq_left hij]
      rw [e]
      have : (0 : ℝ) < ((i : ℕ) - (j : ℕ) : ℝ) := sub_pos.2 (Nat.cast_lt.2 hij)
      exact chance_tendsto.comp (Filter.tendsto_id.const_mul_atTop this)
  have dT : T.det = (1 / 2) ^ (D + 1) := by
    have lt : T.IsLowerTriangular := fun i j hij => by
      have hij' : i < j := hij
      simp only [T]; rw [ite_eq_right (not_lt.2 hij'.le), ite_eq_right hij'.ne]
    rw [det_of_isLowerTriangular T lt]; simp [T]
  have h1 := ((Continuous.matrix_det continuous_id).tendsto T).comp lim
  have h2 : T.det = 0 := tendsto_nhds_unique h1 (tendsto_const_nhds.congr fun R => (dM R).symm)
  rw [dT] at h2
  exact (by positivity : ((1 : ℝ) / 2) ^ (D + 1) ≠ 0) h2

/-- The law of an outcome with mean `w` and variance one. -/
noncomputable def bell (w : ℝ) : Measure ℝ := volume.withDensity fun y => ENNReal.ofReal (Belief.normal w 1 y)

/-- So **the world of this file is not a mixture of finitely many known laws**, exact, with unknown weights. -/
theorem not_mixture (D : ℕ) (P : Fin D → Measure ℝ) [∀ i, IsFiniteMeasure (P i)] :
    ¬ ∃ θ : ℝ → Fin D → ℝ≥0, ∀ w, bell w = ∑ i, θ w i • P i := by
  rintro ⟨θ, h⟩
  refine not_linear D ⟨fun w i => θ w i, fun b i => ∫ y, (if b < y then (1 : ℝ) else 0) ∂(P i), fun w b => ?_⟩
  have mV : Measurable fun y : ℝ => if b < y then (1 : ℝ) else 0 := Measurable.ite measurableSet_Ioi measurable_const measurable_const
  have iV : ∀ i, Integrable (fun y : ℝ => if b < y then (1 : ℝ) else 0) (P i) := fun i =>
    Integrable.of_bound (C := 1) mV.aestronglyMeasurable (Filter.Eventually.of_forall fun y => by split_ifs <;> simp)
  have e1 := mixture_linear (fun i (_ : Unit) => P i) (θ w) (fun y : ℝ => if b < y then (1 : ℝ) else 0) (fun i _ => iV i) ()
  rw [← h w] at e1
  refine Eq.trans ?_ e1
  rw [bell, integral_withDensity_eq_integral_toReal_smul (normal_meas w 1).ennreal_ofReal (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top),
    chance, ← integral_sub_right_eq_self _ b]
  refine integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
  have e2 : Belief.normal (w - b) 1 (y - b) = Belief.normal w 1 y := by unfold Belief.normal; congr 3; ring
  simp only [e2, sub_pos, ENNReal.toReal_ofReal (normal_nonneg' _ _ _), smul_eq_mul]
  rw [mul_comm]

end Mixture

/-! ### 8. Noise that differs from place to place -/

section Weighted

open Bamdp.Gaussian Bamdp.Frozen

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m]

/-- Scaling the noise, the features and the outcome together does not change what is written. -/
lemma stepP_scale {t : ℝ} (ht : t ≠ 0) (v : ℝ) (φ : k → ℝ) (P : Matrix k k ℝ) : Belief.stepP (t ^ 2 * v) (t • φ) P = Belief.stepP v φ P := by
  have s : Belief.spread (t ^ 2 * v) P (t • φ) = t ^ 2 * Belief.spread v P φ := by
    simp only [Belief.spread, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]; ring
  have g : Belief.gain (t ^ 2 * v) P (t • φ) = t⁻¹ • Belief.gain v P φ := by
    unfold Belief.gain; rw [s, mulVec_smul, smul_smul, smul_smul]; congr 1; field_simp
  unfold Belief.stepP Belief.kda
  rw [g, smul_vecMulVec, vecMulVec_smul, smul_smul, inv_mul_cancel₀ ht, one_smul]; simp

lemma stepS_scale {t : ℝ} (ht : t ≠ 0) (v : ℝ) (φ : k → ℝ) (y : m → ℝ) (P : Matrix k k ℝ) (S : Matrix k m ℝ) :
    Belief.stepS (t ^ 2 * v) (t • φ) (t • y) P S = Belief.stepS v φ y P S := by
  have s : Belief.spread (t ^ 2 * v) P (t • φ) = t ^ 2 * Belief.spread v P φ := by
    simp only [Belief.spread, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]; ring
  have g : Belief.gain (t ^ 2 * v) P (t • φ) = t⁻¹ • Belief.gain v P φ := by
    unfold Belief.gain; rw [s, mulVec_smul, smul_smul, smul_smul]; congr 1; field_simp
  unfold Belief.stepS Belief.kda
  rw [g, smul_vecMulVec, vecMulVec_smul, smul_vecMulVec, vecMulVec_smul, smul_smul, smul_smul, inv_mul_cancel₀ ht, one_smul, one_smul]

variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ]

/-- The world whose noise has the known variance `ρ s a`, with outcomes counted in units of their own standard deviation. The variance in `G`
is not used. -/
noncomputable def weigh (G : Setup S A k m) (ρ : S → A → ℝ) (hρ : Measurable fun p : S × A => ρ p.1 p.2) : Setup S A k m where
  φ s a := (√(ρ s a))⁻¹ • G.φ s a
  φ_meas := (Real.continuous_sqrt.measurable.comp hρ).inv.smul G.φ_meas
  v := 1
  v_pos := one_pos
  move s a y := G.move s a (√(ρ s a) • y)
  move_meas := G.move_meas.comp (f := fun p : (S × A) × (m → ℝ) => (p.1, √(ρ p.1.1 p.1.2) • p.2))
    (measurable_fst.prodMk (((Real.continuous_sqrt.measurable.comp hρ).comp measurable_fst).smul measurable_snd))

/-- The same for what is paid. -/
noncomputable def weighTask (τ : Task S A (m → ℝ)) (ρ : S → A → ℝ) (hρ : Measurable fun p : S × A => ρ p.1 p.2) : Task S A (m → ℝ) where
  move s a y := τ.move s a (√(ρ s a) • y)
  move_meas := τ.move_meas.comp (f := fun p : (S × A) × (m → ℝ) => (p.1, √(ρ p.1.1 p.1.2) • p.2))
    (measurable_fst.prodMk (((Real.continuous_sqrt.measurable.comp hρ).comp measurable_fst).smul measurable_snd))
  pay s a y := τ.pay s a (√(ρ s a) • y)
  pay_meas := τ.pay_meas.comp (f := fun p : (S × A) × (m → ℝ) => (p.1, √(ρ p.1.1 p.1.2) • p.2))
    (measurable_fst.prodMk (((Real.continuous_sqrt.measurable.comp hρ).comp measurable_fst).smul measurable_snd))
  pay_nonneg s a _ := τ.pay_nonneg s a _
  top := τ.top
  pay_le s a _ := τ.pay_le s a _

variable (G : Setup S A k m) {ρ : S → A → ℝ} (hρ : Measurable fun p : S × A => ρ p.1 p.2) (h0 : ∀ s a, 0 < ρ s a)

include h0 in
/-- **A write weighted by one over the variance.** On seeing `y`, the memory of `weigh` makes the KDA write for noise `ρ s a`: same key, same
value, with `ρ s a` in the gain. -/
theorem weighted_write {κ : ℝ} (hκ : 0 ≤ κ) (Q : Notes S A (m → ℝ) Λ) (z : Bel k m Λ) (s : S) (a : A) (y : m → ℝ) :
    let z' := (kdaMemo (weigh G ρ hρ) κ hκ Q).upd z s a ((√(ρ s a))⁻¹ • y)
    z'.1.1.1 = Belief.stepP (ρ s a) (G.φ s a) z.1.1.1 ∧ z'.1.2 = Belief.stepS (ρ s a) (G.φ s a) y z.1.1.1 z.1.2 := by
  have t0 : (√(ρ s a))⁻¹ ≠ 0 := (inv_pos.2 (Real.sqrt_pos.2 (h0 s a))).ne'
  have e : (√(ρ s a))⁻¹ ^ 2 * ρ s a = 1 := by rw [inv_pow, Real.sq_sqrt (h0 s a).le, inv_mul_cancel₀ (h0 s a).ne']
  constructor
  · change Belief.stepP 1 ((√(ρ s a))⁻¹ • G.φ s a) z.1.1.1 = _
    rw [← e]; exact stepP_scale t0 _ _ _
  · change Belief.stepS 1 ((√(ρ s a))⁻¹ • G.φ s a) ((√(ρ s a))⁻¹ • y) z.1.1.1 z.1.2 = _
    rw [← e]; exact stepS_scale t0 _ _ _ _ _

include h0 in
/-- **It is Bayes' rule** for an outcome with that variance: belief times likelihood is prediction times the new belief. -/
theorem weighted_bayes {κ : ℝ} (hκ : 0 ≤ κ) (Q : Notes S A (m → ℝ) Λ) (z : Bel k m Λ) (s : S) (a : A) (y : m → ℝ) (W : m → k → ℝ) :
    let z' := (kdaMemo (weigh G ρ hρ) κ hκ Q).upd z s a ((√(ρ s a))⁻¹ • y)
    Belief.belief z.1.1.1 z.1.2 W * Belief.lik (ρ s a) (G.φ s a) W y =
      Belief.pred (ρ s a) (G.φ s a) z.1.1.1 z.1.2 y * Belief.belief z'.1.1.1 z'.1.2 W := by
  obtain ⟨h1, h2⟩ := weighted_write G hρ h0 hκ Q z s a y
  dsimp only at h1 h2 ⊢
  rw [h1, h2]; exact Belief.conjugate (h0 s a) z.1.1.2 _ _ _

include h0 in
/-- The world of `weigh` is the one meant: `√ρ` times its outcome has mean `W φ` and variance `ρ`. -/
theorem weighted_world (W : m → k → ℝ) (s : S) (a : A) (F : (m → ℝ) → ℝ) :
    ∫ y, F (√(ρ s a) • y) ∂(world (weigh G ρ hρ) W (s, a)) = ∫ y, F y * Belief.lik (ρ s a) (G.φ s a) W y := by
  have r0 : 0 < √(ρ s a) := Real.sqrt_pos.2 (h0 s a)
  have r2 : √(ρ s a) ^ 2 = ρ s a := Real.sq_sqrt (h0 s a).le
  rw [world_integral]
  change ∫ y, F (√(ρ s a) • y) * Belief.lik 1 ((√(ρ s a))⁻¹ • G.φ s a) W y = _
  have e : ∀ y, Belief.lik 1 ((√(ρ s a))⁻¹ • G.φ s a) W y = √(ρ s a) ^ Fintype.card m * Belief.lik (ρ s a) (G.φ s a) W (√(ρ s a) • y) := fun y => by
    unfold Belief.lik
    rw [← Finset.card_univ, ← Finset.prod_const, ← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun j _ => ?_
    unfold Belief.normal
    have p2 : (0 : ℝ) ≤ 2 * Real.pi := by have := Real.pi_pos; positivity
    rw [mul_one, Real.sqrt_mul p2, smul_dotProduct, Pi.smul_apply, smul_eq_mul, smul_eq_mul, mul_inv, ← mul_assoc]
    congr 1
    · field_simp
    · have e1 : √(ρ s a) * y j - G.φ s a ⬝ᵥ W j = √(ρ s a) * (y j - (√(ρ s a))⁻¹ * G.φ s a ⬝ᵥ W j) := by field_simp
      rw [e1, mul_pow, r2, ← mul_assoc, inv_mul_cancel₀ (h0 s a).ne', inv_one]
  simp only [e]
  have h := Measure.integral_comp_smul volume (fun y : m → ℝ => F y * Belief.lik (ρ s a) (G.φ s a) W y) √(ρ s a)
  have h2 : ∀ y : m → ℝ, F (√(ρ s a) • y) * (√(ρ s a) ^ Fintype.card m * Belief.lik (ρ s a) (G.φ s a) W (√(ρ s a) • y)) =
      √(ρ s a) ^ Fintype.card m * (F (√(ρ s a) • y) * Belief.lik (ρ s a) (G.φ s a) W (√(ρ s a) • y)) := fun y => by ring
  simp only [h2]
  rw [integral_const_mul, h, Module.finrank_fintype_fun_eq_card, abs_of_pos (inv_pos.2 (pow_pos r0 _)), smul_eq_mul,
    mul_inv_cancel_left₀ (pow_pos r0 _).ne']

end Weighted

section Relabel

open Bamdp.Frozen

/-! Outcomes in other units. Nothing the agent does or earns depends on the units outcomes are written in. -/

variable {S A Y Z X : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z] [MeasurableSpace X]

/-- Draw from `K` at `x`, then apply `f x`. -/
noncomputable def pushed (K : Kernel X Y) (f : X × Y → Y) : Kernel X Y := (Kernel.id ×ₖ K).map f

lemma pushed_apply (K : Kernel X Y) [IsMarkovKernel K] {f : X × Y → Y} (hf : Measurable f) (x : X) : pushed K f x = (K x).map fun y => f (x, y) := by
  have m2 : Measurable fun y : Y => (x, y) := measurable_const.prodMk measurable_id
  rw [pushed, Kernel.map_apply _ hf, Kernel.prod_apply, Kernel.id_apply, Measure.dirac_prod, Measure.map_map hf m2]
  rfl

lemma pushed_markov (K : Kernel X Y) [IsMarkovKernel K] {f : X × Y → Y} (hf : Measurable f) : IsMarkovKernel (pushed K f) :=
  Kernel.IsMarkovKernel.map _ hf

lemma pushed_integral (K : Kernel X Y) [IsMarkovKernel K] {f : X × Y → Y} (hf : Measurable f) (x : X) {F : Y → ℝ} (hF : Measurable F) :
    ∫ y, F y ∂(pushed K f x) = ∫ y, F (f (x, y)) ∂(K x) := by
  rw [pushed_apply K hf, integral_map (φ := fun y => f (x, y)) (hf.comp (measurable_const.prodMk measurable_id)).aemeasurable hF.aestronglyMeasurable]

/-- The memory `M'` and the task `τ'` are `M` and `τ` for outcomes `f p y` in place of `y`. -/
structure Units (f : (S × A) × Y → Y) (τ τ' : Task S A Y) (M M' : Memo S A Y Z) : Prop where
  move : ∀ s a y, τ'.move s a y = τ.move s a (f ((s, a), y))
  pay : ∀ s a y, τ'.pay s a y = τ.pay s a (f ((s, a), y))
  upd : ∀ z s a y, M'.upd z s a y = M.upd z s a (f ((s, a), y))
  bonus : ∀ z s a, M'.bonus z s a = M.bonus z s a
  guess : ∀ z p (F : Y → ℝ), Measurable F → ∫ y, F y ∂(M.guess (z, p)) = ∫ y, F (f (p, y)) ∂(M'.guess (z, p))

variable {f : (S × A) × Y → Y} {τ τ' : Task S A Y} {M M' : Memo S A Y Z} {H : ℕ} {s0 : S} {C : ℝ}

/-- The same episodes. -/
def Units.rounds (u : Units f τ τ' M M') (E : Rounds τ H s0 C) : Rounds τ' H s0 C where
  on := E.on
  start := E.start
  step a y h := by rw [u.move]; exact E.step a _ h
  reset := E.reset
  cap := E.cap
  cap_nonneg := E.cap_nonneg
  cap_step a y h := by rw [u.move, u.pay]; exact E.cap_step a _ h
  cap_le := E.cap_le

lemma Units.target_eq (u : Units f τ τ' M M') {V : Z → ℕ → S → ℝ} (hV : ∀ h, Measurable fun p : Z × S => V p.1 h p.2) (z : Z) (h : ℕ) (s : S) (a : A) :
    target τ' M' V z h s a = target τ M V z h s a := by
  have g : Measurable fun y : Y => ((s, a), y) := measurable_const.prodMk measurable_id
  unfold target
  rw [u.bonus, u.guess z (s, a) (fun y => τ.pay s a y + V z h (τ.move s a y))
    ((τ.pay_meas.comp g).add ((hV h).comp (measurable_const.prodMk (τ.move_meas.comp g))))]
  simp only [u.move, u.pay]

/-- The same critic. -/
def Units.claims (u : Units f τ τ' M M') {E : Rounds τ H s0 C} (c : Claims τ M E) : Claims τ' M' (u.rounds E) :=
  { V := c.V, act := c.act, V_meas := c.V_meas, act_meas := c.act_meas, V_zero := c.V_zero, V_nonneg := c.V_nonneg, V_le := c.V_le, V_cap := c.V_cap,
    under := c.under, under_meas := c.under_meas, under_nonneg := c.under_nonneg, under_le := c.under_le }

def Units.critic (u : Units f τ τ' M M') {E : Rounds τ H s0 C} (c : Critic τ M E) : Critic τ' M' (u.rounds E) :=
  { u.claims c.toClaims with
    low := fun z h s a on => by
      change min (E.cap (h + 1) s) (target τ' M' c.V z h s a) ≤ _
      rw [u.target_eq c.V_meas]; exact c.low z a on }

lemma Units.err_eq (u : Units f τ τ' M M') {E : Rounds τ H s0 C} (c : Claims τ M E) (x : Full S Z) : (u.claims c).err x = c.err x := by
  unfold Claims.err Claims.over
  change 2 * max 0 (c.V _ _ _ - target τ' M' c.V _ _ _ _) + _ = _
  rw [u.target_eq c.V_meas]; rfl

variable {T T' : Kernel (S × A) Y} [IsMarkovKernel T] [IsMarkovKernel T']
  (hT : ∀ p (F : Y → ℝ), Measurable F → ∫ y, F y ∂(T p) = ∫ y, F (f (p, y)) ∂(T' p))

include hT

/-- The same life. -/
lemma Units.sum_same (u : Units f τ τ' M M') {E : Rounds τ H s0 C} (hC : 0 ≤ C) (c : Claims τ M E) :
    ∀ n x, (u.claims c).sum T' n x = c.sum T n x
  | 0, _ => rfl
  | n + 1, x => by
    have g : Measurable fun y : Y => ((x.1, c.play x), y) := measurable_const.prodMk measurable_id
    have g2 : Measurable fun y : Y => ((x, c.play x), y) := measurable_const.prodMk measurable_id
    rw [Claims.sum, Claims.sum, hT _ (fun y => τ.pay x.1 (c.play x) y + c.err x + c.sum T n (next τ M H x (c.play x) y))
      (((τ.pay_meas.comp g).add measurable_const).add ((sum_mem c T hC n).1.comp ((next_meas H).comp g2)))]
    refine integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
    change τ'.pay x.1 (c.play x) y + (u.claims c).err x + (u.claims c).sum T' n (next τ' M' H x (c.play x) y) = _
    have e : next τ' M' H x (c.play x) y = next τ M H x (c.play x) (f ((x.1, c.play x), y)) := by
      unfold next; simp only [u.move, u.upd]
    rw [Units.sum_same u hC c n, u.err_eq, u.pay, e]

lemma Units.best_same [Finite A] [Nonempty A] (u : Units f τ τ' M M') : ∀ h s, Frozen.best τ' T' h s = Frozen.best τ T h s
  | 0, _ => rfl
  | h + 1, s => by
    unfold Frozen.best
    refine iSup_congr fun a => ?_
    have g : Measurable fun y : Y => ((s, a), y) := measurable_const.prodMk measurable_id
    rw [hT _ (fun y => τ.pay s a y + Frozen.best τ T h (τ.move s a y)) ((τ.pay_meas.comp g).add ((best_mem h).1.comp (τ.move_meas.comp g)))]
    simp only [u.move, u.pay, Units.best_same u h]

end Relabel

section Noisy

/-! ##### The rate in a world with uneven noise -/

open Bamdp.Gaussian Bamdp.Frozen

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {ρ : S → A → ℝ}
  (hρ : Measurable fun p : S × A => ρ p.1 p.2) (h0 : ∀ s a, 0 < ρ s a) {κ : ℝ} (hκ : 0 ≤ κ) (Q : Notes S A (m → ℝ) Λ)

include hρ in
lemma stretch_meas : Measurable fun q : (S × A) × (m → ℝ) => √(ρ q.1.1 q.1.2) • q.2 :=
  ((Real.continuous_sqrt.measurable.comp hρ).comp measurable_fst).smul measurable_snd

/-- The world with weights `W` whose outcome at `(s, a)` has mean `W φ` and noise of variance `ρ s a`. -/
noncomputable def noisy (G : Setup S A k m) (W : m → k → ℝ) : Kernel (S × A) (m → ℝ) :=
  pushed (world (weigh G ρ hρ) W) fun q => √(ρ q.1.1 q.1.2) • q.2

instance (W : m → k → ℝ) : IsMarkovKernel (noisy hρ G W) := pushed_markov _ (stretch_meas hρ)

include h0 in
/-- It is that world. -/
theorem noisy_law (W : m → k → ℝ) (s : S) (a : A) {F : (m → ℝ) → ℝ} (hF : Measurable F) :
    ∫ y, F y ∂(noisy hρ G W (s, a)) = ∫ y, F y * Belief.lik (ρ s a) (G.φ s a) W y :=
  (pushed_integral _ (stretch_meas hρ) (s, a) hF).trans (weighted_world G hρ h0 W s a F)

/-- The KDA memory for it: each write weighted by one over the variance (`weighted_write`), predictions with the noise of the place,
bonus `κ φᵀPφ / (2 ρ)`. -/
noncomputable def weighMemo (G : Setup S A k m) (Q : Notes S A (m → ℝ) Λ) : Memo S A (m → ℝ) (Bel k m Λ) where
  upd z s a y := (kdaMemo (weigh G ρ hρ) κ hκ Q).upd z s a ((√(ρ s a))⁻¹ • y)
  upd_meas := (kdaMemo (weigh G ρ hρ) κ hκ Q).upd_meas.comp
    (f := fun p : (Bel k m Λ × (S × A)) × (m → ℝ) => (p.1, (√(ρ p.1.2.1 p.1.2.2))⁻¹ • p.2))
    (measurable_fst.prodMk ((((Real.continuous_sqrt.measurable.comp hρ).comp measurable_fst.snd).inv).smul measurable_snd))
  guess := pushed (kdaMemo (weigh G ρ hρ) κ hκ Q).guess fun q => √(ρ q.1.2.1 q.1.2.2) • q.2
  markov := pushed_markov _ ((stretch_meas hρ).comp (measurable_fst.snd.prodMk measurable_snd))
  bonus := (kdaMemo (weigh G ρ hρ) κ hκ Q).bonus
  bonus_meas := (kdaMemo (weigh G ρ hρ) κ hκ Q).bonus_meas
  bonus_nonneg := (kdaMemo (weigh G ρ hρ) κ hκ Q).bonus_nonneg

include h0 in
lemma weigh_units (τ : Task S A (m → ℝ)) : Units (fun q : (S × A) × (m → ℝ) => √(ρ q.1.1 q.1.2) • q.2) τ (weighTask τ ρ hρ)
    (weighMemo hρ hκ G Q) (kdaMemo (weigh G ρ hρ) κ hκ Q) where
  move _ _ _ := rfl
  pay _ _ _ := rfl
  upd z s a y := by
    change _ = (kdaMemo (weigh G ρ hρ) κ hκ Q).upd z s a ((√(ρ s a))⁻¹ • √(ρ s a) • y)
    rw [smul_smul, inv_mul_cancel₀ (Real.sqrt_pos.2 (h0 s a)).ne', one_smul]
  bonus _ _ _ := rfl
  guess z p F hF := pushed_integral _ ((stretch_meas hρ).comp (measurable_fst.snd.prodMk measurable_snd)) (z, p) hF

variable [Finite A] [Nonempty A] [Nonempty m] {τ : Task S A (m → ℝ)} {H : ℕ} {s0 : S} {C L ℓ : ℝ} {E : Rounds τ H s0 C} {Q}

include h0 in
/-- **The rate in one world whose noise has a known size `ρ s a`, different from place to place.** As `value_rate`, with writes weighted by
`1 / ρ` and `L ≥ |φ|² / ρ`: quiet places teach more and count for more. -/
theorem weighted_rate {β J : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L * ρ s a) {s : ℝ} (hs : 0 < s) (hs1 : s < 1) (z0 : Bel k m Λ) (hroom : room 1 L (N * H) z0.1.1.1 ≤ J)
    (c : Critic τ (weighMemo hρ (scale_pos hC hℓ hβ hJ hN).le G Q) E) (W : m → k → ℝ)
    (hW : 1 / (1 - s ^ 2) * (far W z0 + toll m s) + 1 / (1 - s ^ 2) * J ≤ β) (π : Policy A (ℝ × (m → ℝ))) :
    (real τ (noisy hρ G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (noisy hρ G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + ∑ j ∈ Finset.range (N * H),
        ∫ h, c.err (after τ (weighMemo hρ (scale_pos hC hℓ hβ hJ hN).le G Q) H (s0, z0, z0, H) j h)
          ∂((real τ (noisy hρ G W)).law s0 (c.agent (s0, z0, z0, H)) j) := by
  have κ0 := scale_pos hC hℓ hβ hJ hN
  have u := weigh_units (G := G) hρ h0 κ0.le Q τ
  have hT : ∀ p (F : (m → ℝ) → ℝ), Measurable F → ∫ y, F y ∂(noisy hρ G W p) = ∫ y, F (√(ρ p.1 p.2) • y) ∂(world (weigh G ρ hρ) W p) :=
    fun p F hF => pushed_integral _ (stretch_meas hρ) p hF
  have hL' : ∀ s a, (weigh G ρ hρ).φ s a ⬝ᵥ (weigh G ρ hρ).φ s a ≤ L := fun s a => by
    change ((√(ρ s a))⁻¹ • G.φ s a) ⬝ᵥ ((√(ρ s a))⁻¹ • G.φ s a) ≤ L
    rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← mul_inv, Real.mul_self_sqrt (h0 s a).le, inv_mul_le_iff₀ (h0 s a)]
    linarith [hL s a]
  have h1 := value_loss_best κ0 hℓ hC hH hL0 hL' hs hs1 (u.critic c) z0 N W
  have h2 := rate_le hC hℓ hβ hJ hN hroom (one_div_nonneg.2 (by nlinarith : 0 ≤ 1 - s ^ 2)) hW
  have e1 := sum_eq (T := world (weigh G ρ hρ) W) (u.critic c).toClaims hC.le (s0, z0, z0, H) (N * H)
  have e2 := sum_eq (T := noisy hρ G W) c.toClaims hC.le (s0, z0, z0, H) (N * H)
  have e3 := u.sum_same hT hC.le c.toClaims (N * H) (s0, z0, z0, H)
  have e4 := u.best_same hT H s0
  have h3 := ret_le_episodes (T := noisy hρ G W) E N π
  change (u.critic c).toClaims.sum _ _ _ = _ at e3
  rw [e1, e2] at e3
  rw [e4] at h1
  change _ ≤ C ^ 2 / _ * (N * (_ + _ * room 1 L (N * H) z0.1.1.1)) + _ * room 1 L (N * H) z0.1.1.1 + _ at h1
  unfold visited at h1
  dsimp only at e3 h1 h3 ⊢
  linarith

end Noisy

/-! ### 9. A critic that may be wrong anywhere -/

section Path

open Bamdp.Gaussian Bamdp.Frozen

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k] [Nonempty m]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C κ L ℓ : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ} [Finite A] [Nonempty A]

/-- As `value_rate`, against any plan `g`, charging the critic only where the agent goes and for what it misses on the path of `g`. -/
theorem value_rate_path {β J : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hcap : ∀ h, Measurable (E.cap h)) {s : ℝ} (hs : 0 < s) (hs1 : s < 1) (z0 : Bel k m Λ)
    (hroom : room G.v L (N * H) z0.1.1.1 ≤ J) (c : Claims τ (kdaMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) E) (W : m → k → ℝ)
    (hW : 1 / (1 - s ^ 2) * (far W z0 + toll m s) + 1 / (1 - s ^ 2) * J ≤ β) {g : ℕ → S → A} (hg : ∀ h, Measurable (g h)) :
    N * worth τ (world G W) g H s0 - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + visited W (c.along hg hC.le hcap) (s0, z0, z0, H) (N * H) := by
  have hκ := scale_pos hC hℓ hβ hJ hN
  obtain ⟨F⟩ := exists_fan m hs hs1
  have hq : 0 < 1 - s ^ 2 := by nlinarith
  have hc : 0 < (s / (1 + s)) ^ Fintype.card m := by positivity
  have hc1 : (s / (1 + s)) ^ Fintype.card m ≤ 1 := pow_le_one₀ (by positivity) ((div_le_one (by linarith)).2 (by linarith))
  have pays : Pays G W (gauge F 1 W : Bel k m Λ → ℝ) := gauge_pays F one_pos hq hc hc1 W
  have h := score_claims hκ hℓ hC hH hL0 hL (c.along hg hC.le hcap) z0 N W pays (one_div_nonneg.2 hq.le) (fun z s a => gauge_write F hq hκ.le W z s a)
    ((worth_le_cap (T := world G W) hg E H s0 E.start).trans (E.cap_le E.start)) fun ω hω z => by
      have h := optimism_path (T := world G W) hg c hC hcap (z := z) (div_pos ((ledger hκ hℓ hL hL0 Q W pays hω).e_pos z) hκ)
        ((ledger hκ hℓ hL hL0 Q W pays hω).stand z) (cost_form _ hκ z)
      change _ ≤ c.V z H s0 + H * (c.short g z H s0 / H) + _
      rwa [mul_div_cancel₀ _ (Nat.cast_ne_zero.2 hH.ne')]
  have g0 := gauge_le F one_pos hq W z0 (fun u hu => look_le_far W z0 hu)
  rw [div_one, toll_eq s] at g0
  exact h.trans (add_le_add_left (rate_le hC hℓ hβ hJ hN hroom (one_div_nonneg.2 hq.le) ((add_le_add_left g0 _).trans hW)) _)

/-- In particular against every policy: one plan `g`, a best one in the world `W`, is all the critic must not undervalue. -/
theorem value_rate_best_path [MeasurableSingletonClass A] {β J : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N)
    (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hcap : ∀ h, Measurable (E.cap h)) {s : ℝ} (hs : 0 < s) (hs1 : s < 1)
    (z0 : Bel k m Λ) (hroom : room G.v L (N * H) z0.1.1.1 ≤ J) (W : m → k → ℝ)
    (hW : 1 / (1 - s ^ 2) * (far W z0 + toll m s) + 1 / (1 - s ^ 2) * J ≤ β) :
    ∃ (g : ℕ → S → A) (hg : ∀ h, Measurable (g h)), ∀ (c : Claims τ (kdaMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) E)
      (π : Policy A (ℝ × (m → ℝ))),
      (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
        C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + visited W (c.along hg hC.le hcap) (s0, z0, z0, H) (N * H) := by
  obtain ⟨g, hg, e⟩ := exists_best_plan (τ := τ) (T := world G W)
  refine ⟨g, hg, fun c π => ?_⟩
  have h := value_rate_path hC hℓ hβ hJ hN hH hL0 hL hcap hs hs1 z0 hroom c W hW hg
  rw [e] at h
  linarith [ret_le_episodes (T := world G W) E N π]

end Path

/-! ### 10. Worlds where every hypothesis holds -/

namespace Gate

open Bamdp.Gaussian Bamdp.Frozen

variable {k : Type*} [Fintype k] [DecidableEq k] [Nonempty k] {H : ℕ}

def noNotes (k : Type*) : Notes (ℕ × Bool) (k → Bool) (Unit → ℝ) Unit where
  note _ _ _ _ := ()
  note_meas := measurable_const

/-- `P = 1`, `S = 0`. -/
noncomputable def blank (k : Type*) [Fintype k] [DecidableEq k] : Bel k Unit Unit := prior k one_pos

/-- What there is to learn: `d log (1 + N H / d)`. -/
noncomputable def info (k : Type*) [Fintype k] (H N : ℕ) : ℝ := Fintype.card k * Real.log (1 + (N * H : ℕ) / Fintype.card k)

lemma info_pos (hH : 2 ≤ H) {N : ℕ} (hN : 0 < N) : 0 < info k H N := by
  have d0 : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have h : (0 : ℝ) < (N * H : ℕ) := Nat.cast_pos.2 (by positivity)
  exact mul_pos d0 (Real.log_pos (by have := div_pos h d0; linarith))

lemma room_blank (N : ℕ) : room (world k H).v 1 (N * H) (blank k).1.1.1 = info k H N := by
  have d0 : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  change Real.log ((1 : ℝ) • (1 : Matrix k k ℝ)).det + _ * Real.log ((((1 : ℝ) • (1 : Matrix k k ℝ))⁻¹.trace + _ * (1 / 1)) / _) = _
  rw [one_smul, det_one, Real.log_one, zero_add, inv_one, trace_one, info]
  congr 2; field_simp

lemma off_blank (W : Unit → k → ℝ) : off W (blank k) = W () ⬝ᵥ W () := by
  unfold off apart mean blank prior
  simp only [Belief.energy, one_smul, inv_one, one_mulVec, Matrix.zero_apply, Fintype.sum_unique, dotProduct, Pi.sub_apply]
  exact Finset.sum_congr rfl fun i _ => by rw [show (default : Unit) = () from rfl]; ring

lemma knob_pos (hH : 2 ≤ H) {N : ℕ} (hN : 0 < N) : 0 < scale ((H - 1 : ℕ) : ℝ) (1 / 2) (6 + info k H N) (info k H N) N :=
  scale_pos (Nat.cast_pos.2 (by omega)) (by norm_num) (by have := info_pos (k := k) hH hN; linarith) (info_pos hH hN) hN

/-- **Upper and lower bound over the same worlds**, those with `|W|² ≤ 6`. `d` hidden weights, `N ≥ 4 d²` episodes of `H` steps that pay at most
`H - 1`, and `J = d log (1 + N H / d)`. In each of these worlds no policy beats the frozen rule, started blank and with an exact critic, by more than
`(H - 1) (3.6 √(N (6 + J) J) + 2 J)`. And whatever the policy, in one of them another beats it by `(H - 1) d √N / 36`. -/
theorem bracket (hH : 2 ≤ H) {N : ℕ} (hN : 4 * Fintype.card k ^ 2 ≤ N) (hN0 : 0 < N) :
    let M := kdaMemo (world k H) (scale ((H - 1 : ℕ) : ℝ) (1 / 2) (6 + info k H N) (info k H N) N) (knob_pos hH hN0).le (noNotes k)
    let earns := fun (W : Unit → k → ℝ) (π : Policy (k → Bool) (ℝ × (Unit → ℝ))) =>
      (real (task k H) (Frozen.world (world k H) W)).ret (H, false) π Prod.fst 1 (N * H)
    (∃ c : Critic (task k H) M (rounds hH), ∀ x, c.err x = 0) ∧
      (∀ c : Critic (task k H) M (rounds hH), (∀ x, c.err x = 0) → ∀ W : Unit → k → ℝ, W () ⬝ᵥ W () ≤ 6 → ∀ π,
        earns W π - earns W (c.agent ((H, false), blank k, blank k, H)) ≤
          ((H - 1 : ℕ) : ℝ) * (3.6 * √(N * (6 + info k H N) * info k H N) + 2 * info k H N)) ∧
      ∀ π, ∃ W : Unit → k → ℝ, W () ⬝ᵥ W () ≤ 6 ∧ ∃ π', ((H - 1 : ℕ) : ℝ) * (Fintype.card k * √N / 36) ≤ earns W π' - earns W π := by
  intro M earns
  have C0 : (0 : ℝ) < ((H - 1 : ℕ) : ℝ) := Nat.cast_pos.2 (by omega)
  have J0 := info_pos (k := k) hH hN0
  have β0 : 0 < 6 + info k H N := by linarith
  refine ⟨exact_critic M (rounds hH) C0.le fun _ => measurable_const, fun c hc W hW π => ?_, no_policy_ball hH hN⟩
  have h := kda_rate C0 (by norm_num) β0 J0 hN0 (by omega) zero_le_one len (blank k) (room_blank N).le c W
    (by rw [off_blank, Fintype.card_unit, Nat.cast_one, one_mul]; linarith) π
  rw [show Frozen.visited W c.toClaims ((H, false), blank k, blank k, H) (N * H) = 0 by simp [Frozen.visited, hc], add_zero] at h
  refine h.trans (mul_le_mul_of_nonneg_left (add_le_add ?_ (le_of_eq (by ring))) C0.le)
  have p : (0 : ℝ) ≤ N * (6 + info k H N) * info k H N := by positivity
  rw [show (3.6 : ℝ) * √(N * (6 + info k H N) * info k H N) = √(3.6 ^ 2 * (N * (6 + info k H N) * info k H N)) by
    rw [Real.sqrt_mul (show (0 : ℝ) ≤ 3.6 ^ 2 by norm_num), Real.sqrt_sq (show (0 : ℝ) ≤ 3.6 by norm_num)]]
  refine Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_right ?_ p)
  have := slack_half; norm_num at this ⊢; linarith

end Gate

namespace Cart

open Bamdp.Gaussian Bamdp.Gaussian.Cart Bamdp.Frozen Bamdp.Frozen.Cart

/-- Distance, toll and information for the cart, `s = 1 / 3`, when the squared weights of the world sum to at most `R`. -/
noncomputable def reach (R : ℝ) (H N : ℕ) : ℝ := 9 / 8 * (R + 4 * Real.log 4 + info H N)

lemma reach_pos {R : ℝ} {H N : ℕ} (hR : 0 ≤ R) (hH : 0 < H) (hN : 0 < N) : 0 < reach R H N := by
  have := info_pos hH hN; have := Real.log_pos (show (1 : ℝ) < 4 by norm_num)
  unfold reach; positivity

/-- **The rate in the cart**, two outputs, blank memory, at every episode length and count and in every world whose squared weights sum to at
most `R`. -/
theorem value_cart {R : ℝ} {H N : ℕ} (hR : 0 ≤ R) (hH : 0 < H) (hN : 0 < N) :
    let M := kdaMemo (cart H) (scale H (1 / 2) (reach R H N) (info H N) N)
      (scale_pos (Nat.cast_pos.2 hH) (by norm_num) (reach_pos hR hH hN) (info_pos hH hN) hN).le noNotes
    (∃ c : Critic (Frozen.Cart.task H) M (Frozen.Cart.rounds hH), ∀ x, c.err x = 0) ∧
      ∀ c : Critic (Frozen.Cart.task H) M (Frozen.Cart.rounds hH), (∀ x, c.err x = 0) →
      ∀ W : Fin 2 → Fin 2 → ℝ, ∑ j, W j ⬝ᵥ W j ≤ R → ∀ π : Policy Bool (ℝ × (Fin 2 → ℝ)),
        (real (Frozen.Cart.task H) (Frozen.world (cart H) W)).ret (0, 0) π Prod.fst 1 (N * H)
            - (real (Frozen.Cart.task H) (Frozen.world (cart H) W)).ret (0, 0) (c.agent ((0, 0), blank, blank, H)) Prod.fst 1 (N * H) ≤
          H * (√(12 * slack (1 / 2) * (N * reach R H N * info H N)) + 2 * info H N) := by
  intro M
  have C0 : (0 : ℝ) < H := Nat.cast_pos.2 hH
  refine ⟨exact_critic M _ C0.le fun _ => measurable_const, fun c hc W hW π => ?_⟩
  have h := value_rate C0 (by norm_num) (reach_pos hR hH hN) (info_pos hH hN) hN hH zero_le_two (feat H) (s := 1 / 3) (by norm_num) (by norm_num)
    blank (room_blank H N).le c W (by
      have a := (far_le W blank).trans ((off_blank W).le.trans hW)
      have t : toll (Fin 2) (1 / 3) = 4 * Real.log 4 := by unfold toll; rw [Fintype.card_fin]; norm_num; ring
      rw [t]; unfold reach; norm_num; linarith) π
  rw [show visited W c.toClaims ((0, 0), blank, blank, H) (N * H) = 0 by simp [visited, hc], add_zero] at h
  exact h.trans (le_of_eq (by ring))

/-- **All hypotheses of `weighted_rate` hold together**: the cart, with noise of any known variance `ρ ≥ 1` that may change with step, position and
action. -/
theorem uneven_cart {ρ : ℕ × ℝ → Bool → ℝ} (hρ : Measurable fun p : (ℕ × ℝ) × Bool => ρ p.1 p.2) (h1 : ∀ s a, 1 ≤ ρ s a)
    {R : ℝ} {H N : ℕ} (hR : 0 ≤ R) (hH : 0 < H) (hN : 0 < N) :
    let M := weighMemo hρ (scale_pos (Nat.cast_pos.2 hH) (by norm_num : (0 : ℝ) < 1 / 2) (reach_pos hR hH hN) (info_pos hH hN) hN).le (cart H) noNotes
    (∃ c : Critic (Frozen.Cart.task H) M (Frozen.Cart.rounds hH), ∀ x, c.err x = 0) ∧
      ∀ c : Critic (Frozen.Cart.task H) M (Frozen.Cart.rounds hH), (∀ x, c.err x = 0) →
      ∀ W : Fin 2 → Fin 2 → ℝ, ∑ j, W j ⬝ᵥ W j ≤ R → ∀ π : Policy Bool (ℝ × (Fin 2 → ℝ)),
        (real (Frozen.Cart.task H) (noisy hρ (cart H) W)).ret (0, 0) π Prod.fst 1 (N * H)
            - (real (Frozen.Cart.task H) (noisy hρ (cart H) W)).ret (0, 0) (c.agent ((0, 0), blank, blank, H)) Prod.fst 1 (N * H) ≤
          H * (√(12 * slack (1 / 2) * (N * reach R H N * info H N)) + 2 * info H N) := by
  intro M
  have C0 : (0 : ℝ) < H := Nat.cast_pos.2 hH
  refine ⟨exact_critic M _ C0.le fun _ => measurable_const, fun c hc W hW π => ?_⟩
  have h := weighted_rate hρ (fun s a => one_pos.trans_le (h1 s a)) C0 (by norm_num) (reach_pos hR hH hN) (info_pos hH hN) hN hH zero_le_two
    (fun s a => (feat H s a).trans (le_mul_of_one_le_right zero_le_two (h1 s a))) (s := 1 / 3) (by norm_num) (by norm_num)
    blank (room_blank H N).le c W (by
      have a := (far_le W blank).trans ((off_blank W).le.trans hW)
      have t : toll (Fin 2) (1 / 3) = 4 * Real.log 4 := by unfold toll; rw [Fintype.card_fin]; norm_num; ring
      rw [t]; unfold reach; norm_num; linarith) π
  simp only [hc, integral_zero, Finset.sum_const_zero, add_zero] at h
  exact h.trans (le_of_eq (by ring))

end Cart

section Axioms

#print axioms value_loss
#print axioms value_rate
#print axioms value_rate_path
#print axioms value_rate_best_path
#print axioms value_loss_mean
#print axioms value_rate_mean
#print axioms mixture_linear
#print axioms not_linear
#print axioms not_mixture
#print axioms weighted_write
#print axioms weighted_bayes
#print axioms weighted_world
#print axioms weighted_rate
#print axioms Gate.no_policy_mean
#print axioms Gate.no_policy_rate
#print axioms Gate.no_policy_ball
#print axioms Gate.bracket
#print axioms Cart.value_cart
#print axioms Cart.uneven_cart

end Axioms

end Bamdp.Value
