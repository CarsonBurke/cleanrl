import BamdpGauss
import BamdpReplan

/-!
# How much a cheap rule on the KDA state loses, at most, against any policy

The comparison goes through "knows the best behaviour from the start", so this is a regret bound. It holds for the Bayes optimum too, but
does not measure the gap to it: in small exact cases that gap is hundreds of times smaller than the bound.

One step is one episode: an action is a behaviour with known features `x a`, the outcome is linear in them plus noise, and pay is
coordinate `j0` of the outcome; the other coordinates say nothing about pay, because their weights are independent. The state slot `S` may
hold anything computed from past outcomes, but `priced_loss` asks for its condition at every reachable memory, which a memory whose readout
errs in proportion to the outcome cannot meet. `BamdpLossy` and `BamdpWorld` treat lossy memories.

A rule is *priced* if in every episode (best behaviour's pay, averaged over the belief) - (pay it expects)
is at most `c + lam * log (1 + variance it probes / noise)`. The logarithms are exactly the drops of `log det P`, so they add up to
`room`, which grows like `d log N`. Hence the loss against the best policy that exists is at most `N c + lam * room`.
Adding half of `t` times the variance read from `P` to the predicted pay is priced for every `t > 0`.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp.Gaussian

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m]

section Algebra

variable {P : Matrix k k ℝ} {v : ℝ} {φ : k → ℝ}

/-- A write never raises the variance of any readout. -/
lemma step_form_le (hv : 0 < v) (hP : P.PosDef) (x : k → ℝ) : x ⬝ᵥ Belief.stepP v φ P *ᵥ x ≤ x ⬝ᵥ P *ᵥ x := by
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

lemma logdet_step (hv : 0 < v) (hP : P.PosDef) :
    Real.log (Belief.stepP v φ P).det + Real.log (1 + φ ⬝ᵥ P *ᵥ φ / v) = Real.log P.det := by
  have hs := Belief.spread_pos (φ := φ) hv hP
  have h1 := (Belief.stepP_posDef (φ := φ) hv hP).det_pos
  have e : 1 + φ ⬝ᵥ P *ᵥ φ / v = Belief.spread v P φ / v := by unfold Belief.spread; field_simp
  rw [e, ← Real.log_mul h1.ne' (div_pos hs hv).ne', ← mul_div_assoc, Belief.det_stepP hv hP, mul_div_cancel_right₀ _ hv.ne']

lemma trace_step (hv : 0 < v) (hP : P.PosDef) : (Belief.stepP v φ P)⁻¹.trace = P⁻¹.trace + φ ⬝ᵥ φ / v := by
  rw [Belief.stepP_inv hv hP, trace_add, trace_smul, trace_vecMulVec, smul_eq_mul]; ring

lemma logdet_le_trace [Nonempty k] {M : Matrix k k ℝ} (hM : M.PosDef) :
    Real.log M.det ≤ Fintype.card k * Real.log (M.trace / Fintype.card k) := by
  have hH := hM.isHermitian
  have heig := fun i => hM.eigenvalues_pos i
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have htr : M.trace = ∑ i, hH.eigenvalues i := by simpa using hH.trace_eq_sum_eigenvalues
  have ht : 0 < M.trace := htr ▸ Finset.sum_pos (fun i _ => heig i) Finset.univ_nonempty
  have hc : 0 < M.trace / Fintype.card k := div_pos ht hd
  have hdet : M.det = ∏ i, hH.eigenvalues i := by simpa using hH.det_eq_prod_eigenvalues
  rw [hdet, Real.log_prod fun i _ => (heig i).ne']
  have h : ∑ i, (Real.log (hH.eigenvalues i) - Real.log (M.trace / Fintype.card k)) ≤
      ∑ i, (hH.eigenvalues i / (M.trace / Fintype.card k) - 1) := Finset.sum_le_sum fun i _ => by
    rw [← Real.log_div (heig i).ne' hc.ne']; exact Real.log_le_sub_one_of_pos (div_pos (heig i) hc)
  have e : ∑ i, (hH.eigenvalues i / (M.trace / Fintype.card k) - 1) = 0 := by
    rw [Finset.sum_sub_distrib, ← Finset.sum_div, ← htr]; simp; field_simp; simp
  rw [e, Finset.sum_sub_distrib] at h
  simp at h; linarith

/-- How far `log det P` can still fall in `n` episodes whose features satisfy `φ ⬝ᵥ φ ≤ L`. -/
noncomputable def room (v L : ℝ) (n : ℕ) (P : Matrix k k ℝ) : ℝ :=
  Real.log P.det + Fintype.card k * Real.log ((P⁻¹.trace + n * (L / v)) / Fintype.card k)

lemma trace_inv_pos [Nonempty k] (hP : P.PosDef) : 0 < P⁻¹.trace := hP.inv.trace_pos

lemma room_nonneg [Nonempty k] (hv : 0 < v) {L : ℝ} (hL : 0 ≤ L) (hP : P.PosDef) (n : ℕ) : 0 ≤ room v L n P := by
  have h := logdet_le_trace hP.inv
  rw [det_nonsing_inv, Ring.inverse_eq_inv', Real.log_inv] at h
  have ht := trace_inv_pos hP
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have h2 : Real.log (P⁻¹.trace / Fintype.card k) ≤ Real.log ((P⁻¹.trace + n * (L / v)) / Fintype.card k) :=
    Real.log_le_log (by positivity) (by gcongr; exact le_add_of_nonneg_right (by positivity))
  have := mul_le_mul_of_nonneg_left h2 hd.le
  unfold room; linarith

lemma room_step [Nonempty k] (hv : 0 < v) {L : ℝ} (hL : φ ⬝ᵥ φ ≤ L) (hP : P.PosDef) (n : ℕ) :
    room v L n (Belief.stepP v φ P) + Real.log (1 + φ ⬝ᵥ P *ᵥ φ / v) ≤ room v L (n + 1) P := by
  have ht := trace_inv_pos hP
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have hf : 0 ≤ φ ⬝ᵥ φ := by simpa using dotProduct_star_self_nonneg φ
  have hL0 := hf.trans hL
  have h : Real.log ((P⁻¹.trace + φ ⬝ᵥ φ / v + n * (L / v)) / Fintype.card k) ≤
      Real.log ((P⁻¹.trace + (n + 1 : ℕ) * (L / v)) / Fintype.card k) := by
    refine Real.log_le_log (by positivity) (div_le_div_of_nonneg_right ?_ hd.le)
    have : φ ⬝ᵥ φ / v ≤ L / v := div_le_div_of_nonneg_right hL hv.le
    push_cast; linarith
  have := mul_le_mul_of_nonneg_left h hd.le
  have := logdet_step (φ := φ) hv hP
  unfold room; rw [trace_step hv hP]; linarith

/-- Variance is paid for by volume: `s ≤ (v + b) log (1 + s / v)` while `s ≤ b`. -/
lemma var_le_log {s b : ℝ} (hv : 0 < v) (hs : 0 ≤ s) (hb : s ≤ b) : s ≤ (v + b) * Real.log (1 + s / v) := by
  have h1 : 0 < 1 + s / v := by positivity
  have h := Real.one_sub_inv_le_log_of_pos h1
  have e : 1 - (1 + s / v)⁻¹ = s / (v + s) := by field_simp; ring
  rw [e, div_le_iff₀ (by linarith)] at h
  have h0 : 0 ≤ Real.log (1 + s / v) := Real.log_nonneg (le_add_of_nonneg_right (by positivity))
  nlinarith

end Algebra

/-! ### Moments of the belief -/

section Moments

variable {P : Matrix k k ℝ}

lemma normalVec_tilt (hP : P.PosDef) (μ x w : k → ℝ) (t : ℝ) :
    Belief.normalVec P μ w * Real.exp (t * x ⬝ᵥ w) =
      Real.exp (t * x ⬝ᵥ μ + t ^ 2 / 2 * x ⬝ᵥ P *ᵥ x) * Belief.normalVec P (μ + t • P *ᵥ x) w := by
  have hu := (Matrix.isUnit_iff_isUnit_det _).mp hP.isUnit
  have c1 : P⁻¹ *ᵥ (P *ᵥ x) = x := by rw [mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  have key : Belief.energy P (μ + t • P *ᵥ x) w = Belief.energy P μ w - 2 * t * (x ⬝ᵥ w - x ⬝ᵥ μ) + t ^ 2 * x ⬝ᵥ P *ᵥ x := by
    have e : w - (μ + t • P *ᵥ x) = (w - μ) - t • P *ᵥ x := by abel
    have c2 : (P *ᵥ x) ⬝ᵥ P⁻¹ *ᵥ (w - μ) = x ⬝ᵥ (w - μ) := by rw [symm_form hP.inv, c1, dotProduct_comm]
    unfold Belief.energy
    rw [e, mulVec_sub, mulVec_smul, c1, sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, smul_dotProduct,
      dotProduct_smul, dotProduct_smul, c2, dotProduct_comm (w - μ) x, dotProduct_comm (P *ᵥ x) x, dotProduct_sub]
    simp only [smul_eq_mul]; ring
  unfold Belief.normalVec
  rw [key, mul_assoc, ← Real.exp_add, mul_left_comm, ← Real.exp_add]
  congr 2; ring

lemma tilt_integral (hP : P.PosDef) (μ x : k → ℝ) (t : ℝ) :
    Integrable (fun w => Belief.normalVec P μ w * Real.exp (t * x ⬝ᵥ w)) ∧
      ∫ w, Belief.normalVec P μ w * Real.exp (t * x ⬝ᵥ w) = Real.exp (t * x ⬝ᵥ μ + t ^ 2 / 2 * x ⬝ᵥ P *ᵥ x) := by
  have h := Belief.normalVec_integral hP (μ + t • P *ᵥ x)
  simp only [normalVec_tilt hP]
  exact ⟨h.1.const_mul _, by rw [integral_const_mul, h.2, mul_one]⟩

lemma normalVec_nonneg (P : Matrix k k ℝ) (μ w : k → ℝ) : 0 ≤ Belief.normalVec P μ w := by unfold Belief.normalVec; positivity

lemma normalVec_cont (P : Matrix k k ℝ) (μ : k → ℝ) : Continuous (Belief.normalVec P μ) := by
  unfold Belief.normalVec Belief.energy; fun_prop

lemma abs_le_exp (u : ℝ) : |u| ≤ Real.exp (1 * u) + Real.exp (-1 * u) := by
  have h1 := Real.add_one_le_exp (1 * u); have h2 := Real.add_one_le_exp (-1 * u)
  have p1 := Real.exp_pos (1 * u); have p2 := Real.exp_pos (-1 * u)
  rcases abs_cases u with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] <;> linarith

lemma lin_integrable (hP : P.PosDef) (μ x : k → ℝ) : Integrable fun w => Belief.normalVec P μ w * |x ⬝ᵥ w| := by
  refine ((tilt_integral hP μ x 1).1.add (tilt_integral hP μ x (-1)).1).mono' ?_ (Filter.Eventually.of_forall fun w => ?_)
  · exact ((normalVec_cont P μ).mul (by fun_prop)).aestronglyMeasurable
  · rw [Real.norm_of_nonneg (mul_nonneg (normalVec_nonneg _ _ _) (abs_nonneg _)), Pi.add_apply, ← mul_add]
    exact mul_le_mul_of_nonneg_left (abs_le_exp _) (normalVec_nonneg _ _ _)

lemma lin_integrable' (hP : P.PosDef) (μ x : k → ℝ) : Integrable fun w => Belief.normalVec P μ w * x ⬝ᵥ w := by
  refine (lin_integrable hP μ x).mono' ((normalVec_cont P μ).mul (by fun_prop)).aestronglyMeasurable
    (Filter.Eventually.of_forall fun w => ?_)
  rw [norm_mul, Real.norm_of_nonneg (normalVec_nonneg _ _ _), Real.norm_eq_abs]

lemma lin_mean (hP : P.PosDef) (μ x : k → ℝ) : ∫ w, Belief.normalVec P μ w * x ⬝ᵥ w = x ⬝ᵥ μ := by
  have h0 : ∀ u, Belief.normalVec P μ (u + μ) = Belief.normalVec P 0 u := fun u => by simp [Belief.normalVec, Belief.energy]
  have hodd : ∫ u, Belief.normalVec P 0 u * x ⬝ᵥ u = 0 := by
    have h := integral_neg_eq_self (fun u : k → ℝ => Belief.normalVec P 0 u * x ⬝ᵥ u) volume
    have e : ∀ u : k → ℝ, Belief.normalVec P 0 (-u) * x ⬝ᵥ (-u) = -(Belief.normalVec P 0 u * x ⬝ᵥ u) := fun u => by
      simp [Belief.normalVec, Belief.energy, mulVec_neg]
    simp only [e, integral_neg] at h; linarith
  rw [← integral_add_right_eq_self _ μ]
  simp only [h0, dotProduct_add, mul_add]
  rw [integral_add (lin_integrable' hP 0 x) ((Belief.normalVec_integral hP 0).1.mul_const _), hodd, integral_mul_const,
    (Belief.normalVec_integral hP 0).2]
  ring

/-- A function of one output's weights sees only that output's belief. -/
lemma belief_marginal [DecidableEq m] (hP : P.PosDef) (S : Matrix k m ℝ) (j : m) {F : (k → ℝ) → ℝ}
    (hF : Integrable fun w => Belief.normalVec P (fun i => S i j) w * F w) :
    Integrable (fun W : m → k → ℝ => Belief.belief P S W * F (W j)) ∧
      ∫ W : m → k → ℝ, Belief.belief P S W * F (W j) = ∫ w, Belief.normalVec P (fun i => S i j) w * F w := by
  let f : m → (k → ℝ) → ℝ := fun l w => Belief.normalVec P (fun i => S i l) w * if l = j then F w else 1
  have e : ∀ W : m → k → ℝ, Belief.belief P S W * F (W j) = ∏ l, f l (W l) := fun W => by
    simp only [f, Finset.prod_mul_distrib, Finset.prod_ite_eq', Finset.mem_univ, ite_true]; rfl
  have hf : ∀ l, Integrable (f l) := fun l => by
    by_cases h : l = j
    · subst h; simpa [f] using hF
    · simpa [f, h] using (Belief.normalVec_integral hP fun i => S i l).1
  simp only [e]
  refine ⟨Integrable.fintype_prod hf, ?_⟩
  rw [integral_fintype_prod_volume_eq_prod, Finset.prod_eq_single j]
  · simp [f]
  · intro l _ h; simpa [f, h] using (Belief.normalVec_integral hP fun i => S i l).2
  · simp

lemma normal_mean (c : ℝ) {s : ℝ} (hs : 0 < s) :
    Integrable (fun y => y * Belief.normal c s y) ∧ ∫ y, y * Belief.normal c s y = c := by
  have hV0 : s.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hs).ne'
  have e : ∀ y, y * Belief.normal c s y = gaussianPDFReal c s.toNNReal y • y := fun y => by rw [normal_eq c hs, smul_eq_mul, mul_comm]
  have i : Integrable (fun y : ℝ => y) (gaussianReal c s.toNNReal) := (memLp_id_gaussianReal 1).integrable (by norm_num)
  simp only [e]
  constructor
  · rw [gaussianReal_of_var_ne_zero _ hV0, integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF c _)
        (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)] at i
    simpa only [toReal_gaussianPDF] using i
  · rw [← integral_gaussianReal_eq_integral_smul hV0]; exact integral_id_gaussianReal

lemma pred_mean [DecidableEq m] {v : ℝ} {φ : k → ℝ} (hv : 0 < v) (hP : P.PosDef) (S : Matrix k m ℝ) (j : m) :
    Integrable (fun y : m → ℝ => y j * Belief.pred v φ P S y) ∧
      ∫ y : m → ℝ, y j * Belief.pred v φ P S y = φ ⬝ᵥ fun i => S i j := by
  have hs := Belief.spread_pos (φ := φ) hv hP
  let f : m → ℝ → ℝ := fun l t => (if l = j then t else 1) * Belief.normal (φ ⬝ᵥ fun i => S i l) (Belief.spread v P φ) t
  have e : ∀ y : m → ℝ, y j * Belief.pred v φ P S y = ∏ l, f l (y l) := fun y => by
    simp only [f, Finset.prod_mul_distrib, Finset.prod_ite_eq', Finset.mem_univ, ite_true]; rfl
  have hf : ∀ l, Integrable (f l) := fun l => by
    by_cases h : l = j
    · simpa [f, h] using (normal_mean _ hs).1
    · simpa [f, h] using (Belief.normal_integral _ hs).1
  simp only [e]
  refine ⟨Integrable.fintype_prod hf, ?_⟩
  rw [integral_fintype_prod_volume_eq_prod, Finset.prod_eq_single j]
  · simpa [f] using (normal_mean (φ ⬝ᵥ fun i => S i j) hs).2
  · intro l _ h; simpa [f, h] using (Belief.normal_integral (φ ⬝ᵥ fun i => S i l) hs).2
  · simp

end Moments

/-! ### The best behaviour's pay, averaged over the belief -/

variable {S A : Type*} [MeasurableSpace S] [MeasurableSpace A] [DecidableEq m] [Nonempty k] [Fintype A] [Nonempty A]
  [MeasurableSingletonClass A]

/-- Pay of the best behaviour in the world whose pay weights are `w`. -/
noncomputable def top (x : A → k → ℝ) (w : k → ℝ) : ℝ := ⨆ a, x a ⬝ᵥ w

lemma le_top (x : A → k → ℝ) (w : k → ℝ) (a : A) : x a ⬝ᵥ w ≤ top x w :=
  le_ciSup (f := fun a => x a ⬝ᵥ w) (Set.finite_range _).bddAbove a

lemma top_meas (x : A → k → ℝ) : Measurable (top x) :=
  Measurable.iSup fun a => (by fun_prop : Continuous fun w : k → ℝ => x a ⬝ᵥ w).measurable

lemma abs_top_le (x : A → k → ℝ) (w : k → ℝ) : |top x w| ≤ ∑ a, |x a ⬝ᵥ w| := by
  have h := fun a => Finset.single_le_sum (f := fun a => |x a ⬝ᵥ w|) (fun _ _ => abs_nonneg _) (Finset.mem_univ a)
  refine abs_le.2 ⟨?_, ciSup_le fun a => (le_abs_self _).trans (h a)⟩
  let a := Classical.arbitrary A
  have h1 := le_top x w a; have h2 := neg_abs_le (x a ⬝ᵥ w); have h3 := h a
  linarith

/-- Posterior mean of the best behaviour's pay. -/
noncomputable def best (x : A → k → ℝ) (j0 : m) (z : Mem S k m) : ℝ := ∫ W, Belief.belief z.2.1.1 z.2.2 W * top x (W j0)
/-- Pay the memory predicts for behaviour `a`. -/
def paid (x : A → k → ℝ) (j0 : m) (z : Mem S k m) (a : A) : ℝ := x a ⬝ᵥ fun i => z.2.2 i j0
/-- Variance of that prediction, read from the coverage matrix. -/
def var (x : A → k → ℝ) (z : Mem S k m) (a : A) : ℝ := x a ⬝ᵥ z.2.1.1 *ᵥ x a

variable (x : A → k → ℝ) (j0 : m)

lemma var_nonneg (z : Mem S k m) (a : A) : 0 ≤ var x z a := form_nonneg z.2.1.2 _

lemma top_integrable {P : Matrix k k ℝ} (hP : P.PosDef) (μ : k → ℝ) : Integrable fun w => Belief.normalVec P μ w * top x w := by
  refine (integrable_finsetSum Finset.univ fun a _ => lin_integrable hP μ (x a)).mono'
    ((normalVec_cont P μ).measurable.mul (top_meas x)).aestronglyMeasurable (Filter.Eventually.of_forall fun w => ?_)
  rw [norm_mul, Real.norm_of_nonneg (normalVec_nonneg _ _ _), Real.norm_eq_abs, ← Finset.mul_sum]
  exact mul_le_mul_of_nonneg_left (abs_top_le x w) (normalVec_nonneg _ _ _)

lemma best_eq (z : Mem S k m) : best x j0 z = ∫ w, Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * top x w :=
  (belief_marginal z.2.1.2 z.2.2 j0 (top_integrable x z.2.1.2 _)).2

lemma paid_le_best (z : Mem S k m) (a : A) : paid x j0 z a ≤ best x j0 z := by
  rw [best_eq, paid, ← lin_mean z.2.1.2]
  exact integral_mono (lin_integrable' z.2.1.2 _ _) (top_integrable x z.2.1.2 _) fun w =>
    mul_le_mul_of_nonneg_left (le_top x w a) (normalVec_nonneg _ _ _)

/-- The hope a belief holds is covered by variance bonuses: no square roots, no confidence level. -/
theorem best_le (z : Mem S k m) {t : ℝ} (ht : 0 < t) {U : ℝ} (hU : ∀ a, paid x j0 z a + t / 2 * var x z a ≤ U) :
    best x j0 z ≤ U + (Real.log (Fintype.card A) + 1) / t := by
  set μ : k → ℝ := fun i => z.2.2 i j0 with hμ
  set C : ℝ := Real.log (Fintype.card A) with hC
  have hA : (0 : ℝ) < Fintype.card A := Nat.cast_pos.2 Fintype.card_pos
  have hP := z.2.1.2
  let c : A → ℝ := fun a => Real.exp (-(t * (paid x j0 z a + t / 2 * var x z a)) - C) / t
  have hc : ∀ a, 0 ≤ c a := fun a => by positivity
  have pt : ∀ w, top x w ≤ (U + C / t) + ∑ a, c a * Real.exp (t * x a ⬝ᵥ w) := fun w => by
    refine ciSup_le fun a => ?_
    have h1 := Finset.single_le_sum (f := fun a => c a * Real.exp (t * x a ⬝ᵥ w))
      (fun a _ => mul_nonneg (hc a) (Real.exp_pos _).le) (Finset.mem_univ a)
    have h2 : c a * Real.exp (t * x a ⬝ᵥ w) =
        Real.exp (t * x a ⬝ᵥ w - t * (paid x j0 z a + t / 2 * var x z a) - C) / t := by
      simp only [c]; rw [div_mul_eq_mul_div, ← Real.exp_add]; congr 2; ring
    have h3 : (t * x a ⬝ᵥ w - t * (paid x j0 z a + t / 2 * var x z a) - C) / t ≤
        Real.exp (t * x a ⬝ᵥ w - t * (paid x j0 z a + t / 2 * var x z a) - C) / t :=
      div_le_div_of_nonneg_right (by linarith [Real.add_one_le_exp (t * x a ⬝ᵥ w - t * (paid x j0 z a + t / 2 * var x z a) - C)]) ht.le
    have h4 : (t * x a ⬝ᵥ w - t * (paid x j0 z a + t / 2 * var x z a) - C) / t =
        x a ⬝ᵥ w - (paid x j0 z a + t / 2 * var x z a) - C / t := by field_simp
    have := hU a
    rw [h2] at h1; linarith
  have hi : ∀ a, Integrable fun w => c a * (Belief.normalVec z.2.1.1 μ w * Real.exp (t * x a ⬝ᵥ w)) :=
    fun a => (tilt_integral hP μ (x a) t).1.const_mul _
  have hn := Belief.normalVec_integral hP μ
  have one : ∀ a, c a * Real.exp (t * x a ⬝ᵥ μ + t ^ 2 / 2 * x a ⬝ᵥ z.2.1.1 *ᵥ x a) = (Fintype.card A : ℝ)⁻¹ / t := fun a => by
    simp only [c]
    rw [div_mul_eq_mul_div, ← Real.exp_add]
    have : -(t * (paid x j0 z a + t / 2 * var x z a)) - C + (t * x a ⬝ᵥ μ + t ^ 2 / 2 * x a ⬝ᵥ z.2.1.1 *ᵥ x a) = -C := by
      simp only [paid, var, hμ]; ring
    rw [this, Real.exp_neg, hC, Real.exp_log hA]
  rw [best_eq]
  calc ∫ w, Belief.normalVec z.2.1.1 μ w * top x w
      ≤ ∫ w, (Belief.normalVec z.2.1.1 μ w * (U + C / t) + ∑ a, c a * (Belief.normalVec z.2.1.1 μ w * Real.exp (t * x a ⬝ᵥ w))) := by
        refine integral_mono (top_integrable x hP _) ((hn.1.mul_const _).add (integrable_finsetSum _ fun a _ => hi a)) fun w => ?_
        refine (mul_le_mul_of_nonneg_left (pt w) (normalVec_nonneg _ _ _)).trans_eq ?_
        rw [mul_add, Finset.mul_sum]
        congr 1
        exact Finset.sum_congr rfl fun a _ => by ring
    _ = U + (C + 1) / t := by
        rw [integral_add (hn.1.mul_const _) (integrable_finsetSum _ fun a _ => hi a), integral_mul_const, hn.2,
          integral_finsetSum _ fun a _ => hi a]
        simp only [integral_const_mul, (tilt_integral hP μ (x _) t).2, one, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
        field_simp
        ring

/-! ### Evidence moves the best pay but not on average -/

/-- Averaging a function of the world over the belief after an observation, then over the observation, changes nothing. -/
lemma tower {Θ S Z O : Type*} [MeasurableSpace Θ] [MeasurableSpace S] [MeasurableSpace Z] [MeasurableSpace O] {ν : Measure Θ}
    {μ : Measure O} [SigmaFinite ν] [SigmaFinite μ] (D : DensityModel ν μ S Z A) (z : Z) (a : A) {f : Θ → ℝ} (hf : Measurable f)
    (hi : Integrable (fun θ => D.belief z θ * f θ) ν) (hl : ∀ θ, Integrable (D.lik θ (D.phys z) a) μ) :
    Integrable (fun o => (∫ θ, D.belief (D.upd z a o) θ * f θ ∂ν) * D.pred z a o) μ ∧
      ∫ o, (∫ θ, D.belief (D.upd z a o) θ * f θ ∂ν) * D.pred z a o ∂μ = ∫ θ, D.belief z θ * f θ ∂ν := by
  have ml : Measurable fun p : Θ × O => D.lik p.1 (D.phys z) a p.2 :=
    D.lik_meas.comp (f := fun p : Θ × O => ((p.1, (D.phys z, a)), p.2))
      ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
  have mb : Measurable fun θ => D.belief z θ * f θ := (D.belief_meas.comp (measurable_const.prodMk measurable_id)).mul hf
  have mH : Measurable fun p : Θ × O => (D.belief z p.1 * f p.1) * D.lik p.1 (D.phys z) a p.2 := (mb.comp measurable_fst).mul ml
  have iH : Integrable (fun p : Θ × O => (D.belief z p.1 * f p.1) * D.lik p.1 (D.phys z) a p.2) (ν.prod μ) := by
    refine (integrable_prod_iff mH.aestronglyMeasurable).2
      ⟨Filter.Eventually.of_forall fun θ => (hl θ).const_mul (D.belief z θ * f θ), hi.norm.congr (Filter.Eventually.of_forall fun θ => ?_)⟩
    have h : ∀ o, ‖(D.belief z θ * f θ) * D.lik θ (D.phys z) a o‖ = ‖D.belief z θ * f θ‖ * D.lik θ (D.phys z) a o := fun o => by
      rw [norm_mul, Real.norm_of_nonneg (D.lik_nonneg _ _ _ _)]
    dsimp only
    rw [integral_congr_ae (Filter.Eventually.of_forall h), integral_const_mul, D.lik_one, mul_one]
  have e : ∀ o, ∫ θ, (D.belief z θ * f θ) * D.lik θ (D.phys z) a o ∂ν =
      (∫ θ, D.belief (D.upd z a o) θ * f θ ∂ν) * D.pred z a o := fun o => by
    rw [mul_comm, ← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun θ => ?_)
    dsimp only
    rw [mul_right_comm, D.bayes, mul_assoc]
  refine ⟨iH.integral_prod_right.congr (Filter.Eventually.of_forall e), ?_⟩
  rw [← integral_congr_ae (Filter.Eventually.of_forall e), ← integral_integral_swap iH]
  refine integral_congr_ae (Filter.Eventually.of_forall fun θ => ?_)
  dsimp only
  rw [integral_const_mul, D.lik_one, mul_one]

/-- Averaged over what will be seen, the best behaviour's expected pay stays where it is, whatever is tried. -/
theorem best_martingale (G : Setup S A k m) (z : Mem S k m) (a : A) :
    Integrable (fun y => best x j0 ((model G).upd z a y) * (model G).pred z a y) ∧
      ∫ y, best x j0 ((model G).upd z a y) * (model G).pred z a y = best x j0 z :=
  tower (model G) z a (f := fun W => top x (W j0)) ((top_meas x).comp (measurable_pi_apply j0))
    (belief_marginal z.2.1.2 z.2.2 j0 (top_integrable x z.2.1.2 _)).1 fun W => (Belief.lik_integral G.v_pos W).1

/-! ### One episode, then all of them -/

section Life

variable {x j0} {G : Setup S A k m} {B : ℝ} {P : Type*} [MeasurableSpace P] [Countable P] [MeasurableSingletonClass P]

lemma coord_growth (y : m → ℝ) : |y j0| ≤ 1 * (1 + ∑ j, |y j|) := by
  have := Finset.single_le_sum (f := fun j => |y j|) (fun _ _ => abs_nonneg _) (Finset.mem_univ j0); linarith

lemma pay_growth (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) :
    (model G).Growth (fun y => y j0) 1 fun n z => coef 1 (rate G B 1) (Fintype.card m) 0 n * size 1 z :=
  growth G hB hB0 zero_le_one (measurable_pi_apply j0) coord_growth 1 le_rfl

/-- Pay now plus `n` episodes of the best behaviour, less a constant, averaged over the coming outcome. -/
lemma mean_step (hx : ∀ s a, G.φ s a = x a) (z : Mem S k m) (a : A) (n K : ℝ) :
    Integrable (fun y : m → ℝ => (y j0 + (n * best x j0 ((model G).upd z a y) - K)) * (model G).pred z a y) ∧
      ∫ y : m → ℝ, (y j0 + (n * best x j0 ((model G).upd z a y) - K)) * (model G).pred z a y =
        paid x j0 z a + (n * best x j0 z - K) := by
  have h1 := pred_mean (φ := G.φ z.1 a) G.v_pos z.2.1.2 z.2.2 j0
  have h2 := best_martingale x j0 G z a
  have h3 := Belief.pred_integral (φ := G.φ z.1 a) G.v_pos z.2.1.2 z.2.2
  have e : ∀ y : m → ℝ, (y j0 + (n * best x j0 ((model G).upd z a y) - K)) * (model G).pred z a y =
      y j0 * Belief.pred G.v (G.φ z.1 a) z.2.1.1 z.2.2 y + (n * (best x j0 ((model G).upd z a y) * (model G).pred z a y)
        - K * Belief.pred G.v (G.φ z.1 a) z.2.1.1 z.2.2 y) := fun y => by
    change (y j0 + (n * best x j0 ((model G).upd z a y) - K)) * (model G).pred z a y =
      y j0 * (model G).pred z a y + (n * (best x j0 ((model G).upd z a y) * (model G).pred z a y) - K * (model G).pred z a y)
    ring
  simp only [e]
  have i2 : Integrable fun y : m → ℝ => n * (best x j0 ((model G).upd z a y) * (model G).pred z a y)
      - K * Belief.pred G.v (G.φ z.1 a) z.2.1.1 z.2.2 y := (h2.1.const_mul n).sub (h3.1.const_mul K)
  refine ⟨h1.1.add i2, ?_⟩
  rw [integral_add h1.1 i2, integral_sub (h2.1.const_mul n) (h3.1.const_mul K), integral_const_mul, integral_const_mul, h1.2, h2.2,
    h3.2, hx, mul_one]
  rfl

lemma look_integrable {w : ℕ → Mem S k m → ℝ} (hw : (model G).Growth (fun y => y j0) 1 w) {n : ℕ} {V : Mem S k m → ℝ}
    (hV : Measurable V) (hVw : ∀ z, |V z| ≤ w n z) (z : Mem S k m) (a : A) :
    Integrable fun y : m → ℝ => (y j0 + ((1 : ℝ≥0) : ℝ) * V ((model G).upd z a y)) * (model G).pred z a y := by
  refine (hw.integrable n z a).mono' ?_ (Filter.Eventually.of_forall fun y => ?_)
  · exact (((measurable_pi_apply j0).add ((hV.comp ((model G).upd_meas' z a)).const_mul _)).mul
      ((model G).pred_meas' z a)).aestronglyMeasurable
  · rw [norm_mul, Real.norm_of_nonneg ((model G).pred_nonneg _ _ _), Real.norm_eq_abs]
    refine mul_le_mul_of_nonneg_right ((abs_add_le _ _).trans ?_) ((model G).pred_nonneg _ _ _)
    rw [abs_mul, abs_of_nonneg (NNReal.coe_nonneg 1)]
    gcongr
    exact hVw _

lemma abs_le_of_env {u w : ℝ} (hw : 0 ≤ w) (h : ‖u‖ₑ ≤ ENNReal.ofReal w) : |u| ≤ w := by
  rwa [Real.eNorm_eq_ofReal_abs, ENNReal.ofReal_le_ofReal_iff hw] at h

/-- No policy, however it learns, beats knowing the best behaviour from the start. -/
theorem V_le_best (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) :
    ∀ n z, (model G).V (fun y => y j0) 1 n z ≤ n * best x j0 z := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  obtain ⟨g, hg⟩ := DensityModel.exists_greedy_Qopt (D := model G) (γ := 1) hr
  have hg' : IsGreedy ((model G).memory.Qstar (fun y => y j0) 1) g := by rwa [DensityModel.Qopt_eq]
  intro n
  induction n with
  | zero => intro z; simp [DensityModel.V]
  | succ n ih =>
    intro z
    refine ciSup_le fun a => ?_
    have mV : Measurable ((model G).V (fun y => y j0) 1 n) := by
      rw [← DensityModel.V_eq]; exact Env.measurable_Vstar hr hg' n
    have bV : ∀ z, |(model G).V (fun y => y j0) 1 n z| ≤ _ := fun z => abs_le_of_env (hw.nonneg n z) (by
      rw [← DensityModel.V_eq]; exact Env.Vstar_le_envelope (hw.envelope hr) hg' n z)
    have h := mean_step (j0 := j0) hx z a n 0
    calc (model G).look (fun y => y j0) 1 ((model G).V (fun y => y j0) 1 n) z a
        ≤ ∫ y : m → ℝ, (y j0 + (n * best x j0 ((model G).upd z a y) - 0)) * (model G).pred z a y := by
          refine integral_mono (look_integrable hw mV bV z a) h.1 fun y => ?_
          refine mul_le_mul_of_nonneg_right ?_ ((model G).pred_nonneg _ _ _)
          simp only [NNReal.coe_one, one_mul, sub_zero]
          linarith [ih ((model G).upd z a y)]
      _ = paid x j0 z a + (n * best x j0 z - 0) := h.2
      _ ≤ (n + 1 : ℕ) * best x j0 z := by push_cast; linarith [paid_le_best x j0 z a]

/-- **The accounting.** `p` is any plan that keeps to itself. `Inv` is anything true of the memories it reaches. If the plan is
priced there, `n` episodes of it earn at least `n` episodes of the best behaviour, minus `n c`, minus `lam` times the room left. -/
theorem priced_plan (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) {L c lam : ℝ}
    (hL : ∀ a, x a ⬝ᵥ x a ≤ L) (hL0 : 0 ≤ L) (hlam : 0 ≤ lam) (F : Plans P (Mem S k m) A) (p : P) (hp : ∀ n z, F.next n p z = p)
    (Inv : Mem S k m → Prop) (hInv : ∀ n z y, Inv z → Inv ((model G).upd z (F.act (n + 1) p z) y))
    (hc : ∀ n z, Inv z → best x j0 z - paid x j0 z (F.act (n + 1) p z) ≤
      c + lam * Real.log (1 + var x z (F.act (n + 1) p z) / G.v)) :
    ∀ n z, Inv z → n * best x j0 z - (n * c + lam * room G.v L n z.2.1.1) ≤ (model G).memory.planV (fun y => y j0) 1 F n z p := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  intro n
  induction n with
  | zero =>
    intro z _
    have := mul_nonneg hlam (room_nonneg G.v_pos hL0 z.2.1.2 0)
    simp only [Env.planV, Nat.cast_zero, zero_mul]; linarith
  | succ n ih =>
    intro z hz
    set a := F.act (n + 1) p z with ha
    have mV : Measurable fun z => (model G).memory.planV (fun y => y j0) 1 F n z p :=
      (Env.measurable_planV hr n).comp (measurable_id.prodMk measurable_const)
    have bV : ∀ z, |(model G).memory.planV (fun y => y j0) 1 F n z p| ≤ _ := fun z =>
      abs_le_of_env (hw.nonneg n z) (Env.planV_le_envelope (hw.envelope hr) n z p)
    set K : ℝ := n * c + lam * (room G.v L (n + 1) z.2.1.1 - Real.log (1 + var x z a / G.v)) with hK
    have h := mean_step (j0 := j0) hx z a n K
    have e : (model G).memory.planV (fun y => y j0) 1 F (n + 1) z p =
        (model G).look (fun y => y j0) 1 (fun z => (model G).memory.planV (fun y => y j0) 1 F n z p) z a := by
      rw [← DensityModel.look_eq]; simp only [Env.planV, hp, ← ha]
    rw [e]
    calc ((n + 1 : ℕ) : ℝ) * best x j0 z - ((n + 1 : ℕ) * c + lam * room G.v L (n + 1) z.2.1.1)
        ≤ paid x j0 z a + (n * best x j0 z - K) := by
          have := hc n z hz; rw [← ha] at this; rw [hK]; push_cast; linarith
      _ = _ := h.2.symm
      _ ≤ _ := by
          refine integral_mono h.1 (look_integrable hw mV bV z a) fun y => ?_
          refine mul_le_mul_of_nonneg_right ?_ ((model G).pred_nonneg _ _ _)
          have h1 := ih _ (hInv n z y hz)
          have h2 : room G.v L n ((model G).upd z a y).2.1.1 + Real.log (1 + var x z a / G.v) ≤ room G.v L (n + 1) z.2.1.1 := by
            have := room_step (φ := x a) G.v_pos (hL a) z.2.1.2 n
            change room G.v L n (Belief.stepP G.v (G.φ z.1 a) z.2.1.1) + _ ≤ _
            rw [hx]; exact this
          have h3 := mul_le_mul_of_nonneg_left h2 hlam
          simp only [NNReal.coe_one, one_mul]
          rw [← ha] at h1
          rw [hK]; linarith

/-- **Loss against the Bayes optimum, for an agent that replans** over any finite family containing one priced plan. With a
family of one plan this is the plan itself. -/
theorem priced_loss [Finite P] [Nonempty P] (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
    {L c lam : ℝ} (hL : ∀ a, x a ⬝ᵥ x a ≤ L) (hL0 : 0 ≤ L) (hlam : 0 ≤ lam) (F : Plans P (Mem S k m) A) (p : P)
    (hp : ∀ n z, F.next n p z = p) (Inv : Mem S k m → Prop)
    (hInv : ∀ n z y, Inv z → Inv ((model G).upd z (F.act (n + 1) p z) y))
    (hc : ∀ n z, Inv z → best x j0 z - paid x j0 z (F.act (n + 1) p z) ≤
      c + lam * Real.log (1 + var x z (F.act (n + 1) p z) / G.v))
    {b : ℕ → Mem S k m → P} (hb : IsGreedy ((model G).memory.planV (fun y => y j0) 1 F) b) {z0 : Mem S k m} (h0 : Inv z0) (N : ℕ)
    (π : Policy A (m → ℝ)) :
    (model G).bayesReturn (fun y => y j0) 1 z0 N π - (model G).bayesReturn (fun y => y j0) 1 z0 N
        ((model G).play z0 N (fun n z => F.act n (b n z) z) (Env.measurable_replan hb)) ≤ N * c + lam * room G.v L N z0.2.1.1 := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  have h1 := (bayes_optimal G hB hB0 zero_le_one hr coord_growth one_pos z0 N).1.2 ⟨π, rfl⟩
  have h2 := V_le_best (j0 := j0) hx hB hB0 N z0
  have h3 := priced_plan hx hB hB0 hL hL0 hlam F p hp Inv hInv hc N z0 h0
  have h4 := Env.planV_le_ret_replan (N := N) (x0 := z0) (hw.envelope hr) one_pos hr (fun _ _ => ENNReal.ofReal_ne_top) hb p
  rw [← DensityModel.bayesReturn_eq one_pos hr hw] at h4
  have h5 := h3.trans h4
  change _ ≤ (model G).bayesReturn (fun y => y j0) 1 z0 N
    ((model G).play z0 N (fun n z => F.act n (b n z) z) (Env.measurable_replan hb)) at h5
  linarith

/-! ### The variance bonus is priced -/

/-- Predicted pay plus `t / 2` times the variance of the prediction. -/
noncomputable def index (x : A → k → ℝ) (j0 : m) (t : ℝ) (z : Mem S k m) (a : A) : ℝ := paid x j0 z a + t / 2 * var x z a

lemma index_priced {t b : ℝ} (ht : 0 < t) (z : Mem S k m) (hb : ∀ a, var x z a ≤ b) {v : ℝ} (hv : 0 < v) {a : A}
    (ha : ∀ a', index x j0 t z a' ≤ index x j0 t z a) :
    best x j0 z - paid x j0 z a ≤ (Real.log (Fintype.card A) + 1) / t + t / 2 * (v + b) * Real.log (1 + var x z a / v) := by
  have h1 := best_le x j0 z ht ha
  have h2 := mul_le_mul_of_nonneg_left (var_le_log hv (var_nonneg x z a) (hb a)) (half_pos ht).le
  unfold index at h1; linarith

/-- **Main theorem.** World: outcomes linear in the features of the chosen behaviour, Gaussian noise, Gaussian prior, all exact.
Agent: replans over any finite family of plans that contains "always maximise predicted pay plus `t / 2` times the variance
read from the coverage matrix". Competitor: any randomized policy using the whole history, the Bayes-adaptive optimum included. -/
theorem variance_bonus_near_bayes_optimal [Finite P] [Nonempty P] (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B)
    (hB0 : 0 ≤ B) {L b t : ℝ} (hL : ∀ a, x a ⬝ᵥ x a ≤ L) (hL0 : 0 ≤ L) (ht : 0 < t) (F : Plans P (Mem S k m) A) (p : P)
    (hp : ∀ n z, F.next n p z = p) (hi : ∀ n z a, index x j0 t z a ≤ index x j0 t z (F.act (n + 1) p z))
    {g : ℕ → Mem S k m → P} (hg : IsGreedy ((model G).memory.planV (fun y => y j0) 1 F) g) {z0 : Mem S k m}
    (h0 : ∀ a, var x z0 a ≤ b) (N : ℕ) (π : Policy A (m → ℝ)) :
    (model G).bayesReturn (fun y => y j0) 1 z0 N π - (model G).bayesReturn (fun y => y j0) 1 z0 N
        ((model G).play z0 N (fun n z => F.act n (g n z) z) (Env.measurable_replan hg)) ≤
      N * ((Real.log (Fintype.card A) + 1) / t) + t / 2 * (G.v + b) * room G.v L N z0.2.1.1 := by
  have hb0 : 0 ≤ b := (var_nonneg x z0 (Classical.arbitrary A)).trans (h0 _)
  refine priced_loss hx hB hB0 hL hL0 (by have := G.v_pos; positivity) F p hp (fun z => ∀ a, var x z a ≤ b) (fun n z y hz a => ?_)
    (fun n z hz => index_priced ht z hz G.v_pos (hi n z)) hg h0 N π
  exact (step_form_le G.v_pos z.2.1.2 (x a)).trans (hz a)

/-- The bonus weight that balances the two costs for a life of `N` episodes. -/
noncomputable def weight (A : Type*) [Fintype A] (N : ℕ) (H : ℝ) : ℝ := √(2 * N * (Real.log (Fintype.card A) + 1) / H)

/-- **The rate.** With the balancing weight the loss of a whole life is at most `√(2 N (log |A| + 1) (v + b) R)`, for any
`R ≥ room`, and `room` is `log det P₀ + d log ((tr P₀⁻¹ + N L / v) / d)`: the square root of `N d log N log |A|`, up to constants. -/
theorem variance_bonus_rate [Finite P] [Nonempty P] (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B)
    (hB0 : 0 ≤ B) {L b R : ℝ} (hL : ∀ a, x a ⬝ᵥ x a ≤ L) (hL0 : 0 ≤ L) {N : ℕ} (hN : 0 < N) (hR : 0 < R) {z0 : Mem S k m}
    (hroom : room G.v L N z0.2.1.1 ≤ R) (h0 : ∀ a, var x z0 a ≤ b) (F : Plans P (Mem S k m) A) (p : P)
    (hp : ∀ n z, F.next n p z = p)
    (hi : ∀ n z a, index x j0 (weight A N ((G.v + b) * R)) z a ≤ index x j0 (weight A N ((G.v + b) * R)) z (F.act (n + 1) p z))
    {g : ℕ → Mem S k m → P} (hg : IsGreedy ((model G).memory.planV (fun y => y j0) 1 F) g) (π : Policy A (m → ℝ)) :
    (model G).bayesReturn (fun y => y j0) 1 z0 N π - (model G).bayesReturn (fun y => y j0) 1 z0 N
        ((model G).play z0 N (fun n z => F.act n (g n z) z) (Env.measurable_replan hg)) ≤
      √(2 * N * (Real.log (Fintype.card A) + 1) * ((G.v + b) * R)) := by
  have hb0 : 0 ≤ b := (var_nonneg x z0 (Classical.arbitrary A)).trans (h0 _)
  have hv := G.v_pos
  have hA : 0 ≤ Real.log (Fintype.card A) := Real.log_natCast_nonneg _
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  set C : ℝ := Real.log (Fintype.card A) + 1 with hC
  set H : ℝ := (G.v + b) * R with hH
  have hC0 : 0 < C := by linarith
  have hH0 : 0 < H := by positivity
  have ht : 0 < weight A N H := Real.sqrt_pos.2 (by positivity)
  have h := variance_bonus_near_bayes_optimal hx hB hB0 hL hL0 ht F p hp hi hg h0 N π
  refine h.trans ?_
  set t := weight A N H with htd
  have h1 : t / 2 * (G.v + b) * room G.v L N z0.2.1.1 ≤ t / 2 * H := by
    rw [hH, ← mul_assoc]; exact mul_le_mul_of_nonneg_left hroom (by positivity)
  have h2 : t ^ 2 = 2 * N * C / H := Real.sq_sqrt (by positivity)
  have h3 : N * (C / t) = t / 2 * H := by
    have : t ^ 2 * H = 2 * N * C := by rw [h2]; field_simp
    field_simp; linarith
  have h4 : √(2 * N * C * H) = t * H := by
    rw [show 2 * N * C * H = (t * H) ^ 2 by rw [mul_pow, h2]; field_simp]
    exact Real.sqrt_sq (by positivity)
  rw [h4]; linarith

/-- The loss per episode vanishes as life gets longer. -/
theorem rate_vanishes (v b C l d T c : ℝ) (hc : 0 < c) (hT : 0 < T) (hd : 0 < d) :
    Filter.Tendsto (fun N : ℕ => √(2 * N * C * ((v + b) * (l + d * Real.log ((T + N * c) / d)))) / N) Filter.atTop (nhds 0) := by
  have hlog : Filter.Tendsto (fun N : ℕ => Real.log ((T + N * c) / d) / N) Filter.atTop (nhds 0) := by
    have hlin : Filter.Tendsto (fun N : ℕ => (T + N * c) / d) Filter.atTop Filter.atTop :=
      (Filter.tendsto_atTop_add_const_left _ T (tendsto_natCast_atTop_atTop.atTop_mul_const hc)).atTop_div_const hd
    have h1 := (Real.isLittleO_log_id_atTop.tendsto_div_nhds_zero).comp hlin
    have h2 : Filter.Tendsto (fun N : ℕ => (T / N + c) / d) Filter.atTop (nhds ((0 + c) / d)) :=
      ((tendsto_const_div_atTop_nhds_zero_nat T).add_const c).div_const d
    have h3 := h1.mul h2
    rw [zero_mul] at h3
    refine h3.congr' ((Filter.eventually_gt_atTop 0).mono fun N hN => ?_)
    have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
    have : (0 : ℝ) < T + N * c := by positivity
    simp only [Function.comp, id]; field_simp
  have h1 : Filter.Tendsto (fun N : ℕ => 2 * C * (v + b) * (l / N + d * (Real.log ((T + N * c) / d) / N))) Filter.atTop (nhds 0) := by
    simpa using ((tendsto_const_div_atTop_nhds_zero_nat l).add (hlog.const_mul d)).const_mul (2 * C * (v + b))
  have h2 := (Real.continuous_sqrt.tendsto 0).comp h1
  rw [Real.sqrt_zero] at h2
  refine h2.congr' ((Filter.eventually_gt_atTop 0).mono fun N hN => ?_)
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  simp only [Function.comp]
  conv_rhs => rw [← Real.sqrt_sq hN'.le, ← Real.sqrt_div' _ (sq_nonneg _), Real.sqrt_sq hN'.le]
  congr 1; field_simp

end Life

end Bamdp.Gaussian

section Axioms
open Bamdp.Gaussian
#print axioms best_le
#print axioms best_martingale
#print axioms V_le_best
#print axioms priced_loss
#print axioms variance_bonus_near_bayes_optimal
#print axioms variance_bonus_rate
#print axioms rate_vanishes
end Axioms
