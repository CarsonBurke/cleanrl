import BamdpRate
import BamdpLifeNoise

/-!
# Episodes lived by one price: the pay by the mean, and a square in the key for what it tells

A body in episodes (`Body`): a way is held through an episode, its course is by chance, moves known, an act is paid `φ · v` and normal chance `Y`, `v` hidden. The agent has the exact normal belief (`Mind`): mean `m`, coverage `P = C⁻¹`. No width, no draws. All losses are in the mean over the belief at the start.

**In short.** Pay each act `φ · m + φ · G φ / Y²` and live the best way by that. The price that is right isn't `n / (2 τ) · P⁻¹ D P⁻¹` but
`G = 1 / (2 τ) · Σ_{i < n} P_i⁻¹ D P_i⁻¹`, `P_i = P + (i / τ) F`, with `F` what an episode shows whatever it is lived for, the way there with it. It is still one square form in the key, and where living shows a direction it goes out by itself. In a round body it loses `2 √3 · k Y √N`, a log and `3 X²`, for every number `k` of directions living doesn't show, against `k Y √N / 4` for any agent at the worst belief, `Y / √N` the square of its width.

**1. The certainty loss.** `certain`: living the best way by the mean loses just what `top` lies above its line at the mean, so `(v - m) · D (v - m) / 2` if `top` bends by `D`. `corners`: with corners it is one power of the error, by how wide the ways differ. `corner_has_no_bend`: no `D` does there. `corners_bend`: but `D / a` does, for `a / 2` an episode, any `a > 0`.

**2. The agent.** `agent_ok`: it is there, and a function of the record. `act_by_act`: one planner does both.
* `asked_comes`: what is told takes off at least what was asked for it, if one episode tells no more than `τ - 1` of what is known (`warm`). `shown_counts`: what comes anyhow is in the price already.
* `never_worse`: it loses no more than the bound for living by the mean (`stays`).
* `priced_loses`, `priced_root`: `S + 2 √(K (2 c + c₀)) + 2 c + c₀`. `c`: the most a way looked at costs by the mean; `K`, that goes with `N`: how well one of them asks (`Fits.asks`); `S`: what comes anyhow; `c₀`: an episode's certainty loss at the start.
* Early on: `early_errs`. A way that tells more than `τ P` is priced over all there is to lose. What holds is the same form over a larger `τ`, or `T` counted only up to `τ - 1` of what is known (`counted`), or `(P + T)⁻¹` outright.

**3. Any agent.** `round_loses`: the agent in the round body. `any_loses`: the floor. `k_of_d`: the two together, 14 apart (4 by the mean alone, `k_of_d_four`, `review/untilwrong/UntilWrongPriced.lean`, where the names not found here are). So nothing there speaks for asking. The simple price (`F = 0`) isn't within a constant: where living shows it asks as long as elsewhere (`FullBelief.eager_errs`, `simple_price` against `shown_is_cheap`).

**4. `D` not known.** `too_large`, `too_small`: `s` times wrong costs `√s` or `1 / √s` in the root; too large also `s` times what comes anyhow. None is unsafe by itself. With corners it is `D / a`, so there is no greatest one.

**5. Asked wrongly.** `hasty` and `early_errs` are sums; of the agent itself in `hasty_truly`, `early_truly`. `hasty`: greedy by one episode it takes a dear way that tells all at once, 200, where many cheap ones would cost less than 35 all life. `c` holds it off that: the ways looked at cost no more than `c` by the mean. That is put in by hand.

**What it does not say.**
* `F` is a floor on what the best way by the mean shows at EVERY record (`Fits.best`), and stays as it is. The held way's own `F`, new each episode, is not covered: if tomorrow's best way shows less, today's price was too low.
* `G` is new each episode. So one critic plans it only if it is planned again each episode, or holds a claim for each product of two entries of the key, `d (d + 1) / 2` of them.
* Within a constant is at that worst belief only. There living by the mean alone is within a constant too; what the agent adds is that `round_loses` holds from any warm start. At a wide belief in the round body the best place itself tells of `v`, which `F` doesn't count.
* The ways looked at do the holding: with acts free to go anywhere there may be no best way by the price (`free_runs_off`). A chain of places meets `Fits` too (`chain_fits`).
* The round body: two acts put anywhere and strays that go to both sides within an episode; the agent looks at `d + 1` ways. For bodies with other ways `Fits.asks` is to be checked. By hand: by first order one of the ways asks well wherever their keys together reach all of `D`, also where no way tells enough alone.
* With corners the root becomes `N^(2/3)` (`a` about `N^(-1/3)`). By hand, and not whether it is needed.
* A way is held through the episode, by the floor's agents too. The chance is normal and its size known.

`Mind`, `bayes` and `square` are as in `BamdpFullBelief`, for any index. From memory: knowledge gradients and information-directed pricing (Frazier, Powell; Russo, Van Roy) are near to it.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace PricedEpisodes
open Gaussian

/-! ### What a telling takes off a doubt -/

section Forms
variable {k : Type*} [Fintype k] [DecidableEq k] {A T : Matrix k k ℝ} {τ : ℝ}

/-- `A` is no more than `B`, in every direction. -/
def Under (A B : Matrix k k ℝ) : Prop := ∀ y : k → ℝ, y ⬝ᵥ A *ᵥ y ≤ y ⬝ᵥ B *ᵥ y

lemma form_swap (hT : T.IsHermitian) (x y : k → ℝ) : x ⬝ᵥ T *ᵥ y = y ⬝ᵥ T *ᵥ x := by
  have h : Tᵀ = T := by simpa [conjTranspose_eq_transpose_of_trivial] using hT.eq
  rw [dotProduct_mulVec, ← mulVec_transpose, h, dotProduct_comm]

lemma undo (hA : A.PosDef) (x : k → ℝ) : A *ᵥ (A⁻¹ *ᵥ x) = x ∧ A⁻¹ *ᵥ (A *ᵥ x) = x := by
  have h := (Matrix.isUnit_iff_isUnit_det _).1 hA.isUnit
  exact ⟨by rw [mulVec_mulVec, mul_nonsing_inv _ h, one_mulVec], by rw [mulVec_mulVec, nonsing_inv_mul _ h, one_mulVec]⟩

/-- A doubt is the greatest of what a coverage leaves open. -/
lemma inv_form_ge (hA : A.PosDef) (x y : k → ℝ) : 2 * (x ⬝ᵥ y) - y ⬝ᵥ A *ᵥ y ≤ x ⬝ᵥ A⁻¹ *ᵥ x := by
  have h := form_nonneg hA (y - A⁻¹ *ᵥ x)
  have e : y ⬝ᵥ A *ᵥ (A⁻¹ *ᵥ x) = x ⬝ᵥ y := by rw [(undo hA x).1, dotProduct_comm]
  have e2 : (A⁻¹ *ᵥ x) ⬝ᵥ A *ᵥ y = x ⬝ᵥ y := by rw [form_swap hA.1, e]
  have e3 : (A⁻¹ *ᵥ x) ⬝ᵥ A *ᵥ (A⁻¹ *ᵥ x) = x ⬝ᵥ A⁻¹ *ᵥ x := by rw [(undo hA x).1, dotProduct_comm]
  simp only [mulVec_sub, dotProduct_sub, sub_dotProduct, e, e2, e3] at h
  linarith

lemma inv_form_eq (hA : A.PosDef) (x : k → ℝ) : x ⬝ᵥ A⁻¹ *ᵥ x = 2 * (x ⬝ᵥ A⁻¹ *ᵥ x) - (A⁻¹ *ᵥ x) ⬝ᵥ A *ᵥ (A⁻¹ *ᵥ x) := by
  rw [(undo hA x).1, dotProduct_comm (A⁻¹ *ᵥ x) x]; ring

/-- More coverage, less doubt. -/
lemma inv_under {B : Matrix k k ℝ} (hA : A.PosDef) (hB : B.PosDef) (h : Under A B) : Under B⁻¹ A⁻¹ := fun x => by
  rw [inv_form_eq hB]
  linarith [inv_form_ge hA x (B⁻¹ *ᵥ x), h (B⁻¹ *ᵥ x)]

/-- **A telling `T` takes at least `1 / τ` of its first order off the doubt**, if `T ≤ (τ - 1) A`. -/
lemma saves (hA : A.PosDef) (hT : T.PosSemidef) (hτ : 1 < τ) (h : ∀ y : k → ℝ, y ⬝ᵥ T *ᵥ y ≤ (τ - 1) * (y ⬝ᵥ A *ᵥ y)) (x : k → ℝ) :
    x ⬝ᵥ (A + T)⁻¹ *ᵥ x ≤ x ⬝ᵥ A⁻¹ *ᵥ x - 1 / τ * ((A⁻¹ *ᵥ x) ⬝ᵥ T *ᵥ (A⁻¹ *ᵥ x)) := by
  have hB : (A + T).PosDef := hA.add_posSemidef hT
  set w := A⁻¹ *ᵥ x with hw
  set y := (A + T)⁻¹ *ᵥ x with hy
  have hx : A *ᵥ w = x := (undo hA x).1
  have τ0 : 0 < τ := by linarith
  have τ1 : 0 < τ - 1 := by linarith
  have e1 := inv_form_eq hB x
  rw [← hy, add_mulVec, dotProduct_add] at e1
  have e2 : x ⬝ᵥ w = w ⬝ᵥ A *ᵥ w := by rw [hx, dotProduct_comm]
  have e3 : x ⬝ᵥ y = w ⬝ᵥ A *ᵥ y := by rw [form_swap hA.1, hx, dotProduct_comm]
  have e4 : y ⬝ᵥ A *ᵥ w = w ⬝ᵥ A *ᵥ y := form_swap hA.1 _ _
  have e5 : y ⬝ᵥ T *ᵥ w = w ⬝ᵥ T *ᵥ y := form_swap hT.1 _ _
  have h1 := h (w - y)
  have h2 : 0 ≤ (w - τ • y) ⬝ᵥ T *ᵥ (w - τ • y) := by simpa using hT.dotProduct_mulVec_nonneg (w - τ • y)
  simp only [mulVec_sub, dotProduct_sub, sub_dotProduct, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, e4, e5] at h1 h2
  have e6 : 1 / τ * (w ⬝ᵥ T *ᵥ w) ≤ w ⬝ᵥ A *ᵥ w - 2 * (w ⬝ᵥ A *ᵥ y) + y ⬝ᵥ A *ᵥ y + y ⬝ᵥ T *ᵥ y := by
    rw [one_div, inv_mul_le_iff₀ τ0]
    have h3 : (τ - 1) * (w ⬝ᵥ T *ᵥ w) ≤ (τ - 1) * (τ * (w ⬝ᵥ A *ᵥ w - 2 * (w ⬝ᵥ A *ᵥ y) + y ⬝ᵥ A *ᵥ y + y ⬝ᵥ T *ᵥ y)) := by nlinarith
    exact le_of_mul_le_mul_left h3 τ1
  linarith

/-- And never more than its first order. -/
lemma saves_most (hA : A.PosDef) (hT : T.PosSemidef) (x : k → ℝ) : x ⬝ᵥ A⁻¹ *ᵥ x - (A⁻¹ *ᵥ x) ⬝ᵥ T *ᵥ (A⁻¹ *ᵥ x) ≤ x ⬝ᵥ (A + T)⁻¹ *ᵥ x := by
  have h := inv_form_ge (hA.add_posSemidef hT) x (A⁻¹ *ᵥ x)
  rw [add_mulVec, dotProduct_add] at h
  have := inv_form_eq hA x
  linarith
end Forms

/-! ### The record, and what is believed -/

section Mind
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y : ℝ}

/-- A record of any kind, that holds at least the filter. `nx h z y`: an act with key `z` was paid `y`. -/
structure Mind (k H : Type*) [Fintype k] [DecidableEq k] [MeasurableSpace H] (Y : ℝ) where
  C : H → Matrix k k ℝ
  mean : H → k → ℝ
  nx : H → (k → ℝ) → ℝ → H
  pos : ∀ h, (C h).PosDef
  mC : Measurable C
  mmean : Measurable mean
  mnx : Measurable fun p : H × (k → ℝ) × ℝ => nx p.1 p.2.1 p.2.2
  C_nx : ∀ h z y, C (nx h z y) = Belief.stepP (Y ^ 2) z (C h)
  mean_nx : ∀ h z y, mean (nx h z y) = mean h + (y - z ⬝ᵥ mean h) • Belief.gain (Y ^ 2) (C h) z

/-- The chance of a normal. -/
noncomputable def nrm (Y c y : ℝ) : ℝ≥0∞ := ENNReal.ofReal (Belief.normal c (Y ^ 2) y)

lemma nrm_all {v : ℝ} (hv : 0 < v) (c : ℝ) : ∫⁻ y, ENNReal.ofReal (Belief.normal c v y) = 1 := by
  obtain ⟨h1, h2⟩ := Belief.normal_integral c hv
  rw [← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normal_nonneg _ _ _), h2, ENNReal.ofReal_one]

lemma nrm_times {v : ℝ} (hv : 0 < v) (c : ℝ) (b : ℝ≥0∞) : ∫⁻ y, ENNReal.ofReal (Belief.normal c v y) * b = b := by
  have m : Measurable fun y => ENNReal.ofReal (Belief.normal c v y) := (meas_normal measurable_const measurable_const measurable_id).ennreal_ofReal
  rw [lintegral_mul_const _ m, nrm_all hv, one_mul]

lemma nrm_meas (c : ℝ) : Measurable (nrm Y c) := (meas_normal measurable_const measurable_const measurable_id).ennreal_ofReal

namespace Mind
variable (M : Mind k H Y)

/-- What is believed at a record, as a density over the worlds. -/
noncomputable def bel (h : H) (w : k → ℝ) : ℝ≥0∞ := ENNReal.ofReal (Belief.normalVec (M.C h) (M.mean h) w)

lemma bel_one (h : H) : ∫⁻ w, M.bel h w = 1 := by
  obtain ⟨h1, h2⟩ := Belief.normalVec_integral (M.pos h) (M.mean h)
  simp only [bel]
  rw [← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normalVec_nonneg _ _ _), h2, ENNReal.ofReal_one]

lemma bel_meas (h : H) : Measurable (M.bel h) := (normalVec_cont _ _).measurable.ennreal_ofReal

lemma nx_meas (z : k → ℝ) (h : H) : Measurable fun y => M.nx h z y := M.mnx.comp (measurable_const.prodMk (measurable_const.prodMk measurable_id))

/-- **The filter is what is believed** (as `FullBelief.Memory.bayes`, for any index). -/
lemma bayes (hY : 0 < Y) {f : (k → ℝ) → H → ℝ≥0∞} (hf : Measurable fun p : (k → ℝ) × H => f p.1 p.2) (h z) :
    ∫⁻ w, M.bel h w * ∫⁻ y, nrm Y (z ⬝ᵥ w) y * f w (M.nx h z y) = ∫⁻ y, ENNReal.ofReal (Belief.normal (z ⬝ᵥ M.mean h) (Belief.spread (Y ^ 2) (M.C h) z) y) * ∫⁻ w, M.bel (M.nx h z y) w * f w (M.nx h z y) := by
  have hY2 : 0 < Y ^ 2 := by positivity
  have key : ∀ w y, M.bel h w * nrm Y (z ⬝ᵥ w) y = ENNReal.ofReal (Belief.normal (z ⬝ᵥ M.mean h) (Belief.spread (Y ^ 2) (M.C h) z) y) * M.bel (M.nx h z y) w := fun w y => by
    simp only [bel, nrm, M.C_nx, M.mean_nx]
    rw [← ENNReal.ofReal_mul (normalVec_nonneg _ _ _), ← ENNReal.ofReal_mul (normal_nonneg _ _ _), Belief.normal_step hY2 (M.pos h)]
  have m1 : Measurable fun q : (k → ℝ) × ℝ => nrm Y (z ⬝ᵥ q.1) q.2 := (meas_normal (meas_dot measurable_const measurable_fst) measurable_const measurable_snd).ennreal_ofReal
  have m2 : Measurable fun q : (k → ℝ) × ℝ => f q.1 (M.nx h z q.2) := hf.comp (measurable_fst.prodMk ((M.nx_meas z h).comp measurable_snd))
  have m3 : ∀ h, Measurable fun w => f w h := fun h => hf.comp (measurable_id.prodMk measurable_const)
  calc _ = ∫⁻ w, ∫⁻ y, M.bel h w * (nrm Y (z ⬝ᵥ w) y * f w (M.nx h z y)) := lintegral_congr fun w => (lintegral_const_mul _ ((nrm_meas _).mul (hf.comp (measurable_const.prodMk (M.nx_meas z h))))).symm
    _ = ∫⁻ y, ∫⁻ w, M.bel h w * (nrm Y (z ⬝ᵥ w) y * f w (M.nx h z y)) := lintegral_lintegral_swap (((M.bel_meas h).comp measurable_fst).mul (m1.mul m2)).aemeasurable
    _ = _ := lintegral_congr fun y => by
      have h1 : Measurable fun w => M.bel (M.nx h z y) w * f w (M.nx h z y) := (M.bel_meas _).mul (m3 _)
      rw [← lintegral_const_mul _ h1]
      exact lintegral_congr fun w => by rw [← mul_assoc, key, mul_assoc]
end Mind

/-- A square seen through a normal chance (as `FullBelief.nrm_square`). -/
lemma nrm_square {v : ℝ} (hv : 0 < v) (c b : ℝ) : ∫⁻ y, ENNReal.ofReal (Belief.normal c v y) * ENNReal.ofReal ((y - b) ^ 2) = ENNReal.ofReal ((c - b) ^ 2) + ENNReal.ofReal v := by
  have hV0 : v.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hv).ne'
  have hL : MemLp (fun u : ℝ => u) 2 (ProbabilityTheory.gaussianReal c v.toNNReal) := ProbabilityTheory.memLp_id_gaussianReal 2
  have i1 : Integrable (fun u : ℝ => (u - b) ^ 2) (ProbabilityTheory.gaussianReal c v.toNNReal) := (hL.sub (memLp_const b)).integrable_sq
  have e1 : ∫ u, (u - b) ^ 2 ∂ProbabilityTheory.gaussianReal c v.toNNReal = (c - b) ^ 2 + v := by
    have h := ProbabilityTheory.variance_eq_sub (μ := ProbabilityTheory.gaussianReal c v.toNNReal) (X := fun u : ℝ => u - b) (hL.sub (memLp_const b))
    rw [ProbabilityTheory.variance_sub_const hL.aestronglyMeasurable, ProbabilityTheory.variance_fun_id_gaussianReal, Real.coe_toNNReal _ hv.le, integral_sub (hL.integrable (by norm_num)) (integrable_const _), ProbabilityTheory.integral_id_gaussianReal] at h
    simp only [Pi.pow_apply, integral_const, probReal_univ, one_smul] at h
    linarith
  rw [← ENNReal.ofReal_add (sq_nonneg _) hv.le, ← e1, ofReal_integral_eq_lintegral_ofReal i1 (Filter.Eventually.of_forall fun _ => sq_nonneg _), ProbabilityTheory.gaussianReal_of_var_ne_zero _ hV0,
    lintegral_withDensity_eq_lintegral_mul _ (ProbabilityTheory.measurable_gaussianPDF _ _) (by fun_prop)]
  refine lintegral_congr fun y => ?_
  rw [Pi.mul_apply, ProbabilityTheory.gaussianPDF, normal_eq c hv]

/-- **What the mean has wrong is what the filter says**, in the mean by the belief. -/
lemma Mind.square (M : Mind k H Y) (hY : 0 < Y) (h : H) (x : k → ℝ) (b : ℝ) : ∫⁻ w, M.bel h w * ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2) = ENNReal.ofReal ((x ⬝ᵥ M.mean h - b) ^ 2 + x ⬝ᵥ M.C h *ᵥ x) := by
  have hY2 : 0 < Y ^ 2 := by positivity
  have hs := Belief.spread_pos (φ := x) hY2 (M.pos h)
  have h0 := form_nonneg (M.pos h) x
  have mb : Measurable fun q : (k → ℝ) × ℝ => M.bel h q.1 * (nrm Y (x ⬝ᵥ q.1) q.2 * ENNReal.ofReal ((q.2 - b) ^ 2)) := by
    have m1 : Measurable fun q : (k → ℝ) × ℝ => nrm Y (x ⬝ᵥ q.1) q.2 := (meas_normal (meas_dot measurable_const measurable_fst) measurable_const measurable_snd).ennreal_ofReal
    have m2 : Measurable fun q : (k → ℝ) × ℝ => ENNReal.ofReal ((q.2 - b) ^ 2) := ((measurable_snd.sub_const b).pow_const 2).ennreal_ofReal
    exact ((M.bel_meas h).comp measurable_fst).mul (m1.mul m2)
  have hn : ∀ w : k → ℝ, Measurable fun y => nrm Y (x ⬝ᵥ w) y * ENNReal.ofReal ((y - b) ^ 2) := fun w => (nrm_meas _).mul ((measurable_id.sub_const b).pow_const 2).ennreal_ofReal
  have key : (∫⁻ w, M.bel h w * ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2)) + ENNReal.ofReal (Y ^ 2) = ENNReal.ofReal ((x ⬝ᵥ M.mean h - b) ^ 2 + x ⬝ᵥ M.C h *ᵥ x) + ENNReal.ofReal (Y ^ 2) := by
    calc _ = ∫⁻ w, M.bel h w * (ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2) + ENNReal.ofReal (Y ^ 2)) := by
          simp only [mul_add]
          rw [lintegral_add_right _ ((M.bel_meas h).mul_const _), lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]
      _ = ∫⁻ w, ∫⁻ y, M.bel h w * (nrm Y (x ⬝ᵥ w) y * ENNReal.ofReal ((y - b) ^ 2)) := lintegral_congr fun w => by
          rw [lintegral_const_mul _ (hn w), ← nrm_square hY2]; rfl
      _ = ∫⁻ y, ∫⁻ w, M.bel h w * (nrm Y (x ⬝ᵥ w) y * ENNReal.ofReal ((y - b) ^ 2)) := lintegral_lintegral_swap mb.aemeasurable
      _ = ∫⁻ y, ENNReal.ofReal (Belief.normal (x ⬝ᵥ M.mean h) (Belief.spread (Y ^ 2) (M.C h) x) y) * ENNReal.ofReal ((y - b) ^ 2) := lintegral_congr fun y => by
          have hP1 := Belief.stepP_posDef (φ := x) hY2 (M.pos h)
          have e : ∀ w, M.bel h w * (nrm Y (x ⬝ᵥ w) y * ENNReal.ofReal ((y - b) ^ 2)) = ENNReal.ofReal (Belief.normalVec (Belief.stepP (Y ^ 2) x (M.C h)) (M.mean h + (y - x ⬝ᵥ M.mean h) • Belief.gain (Y ^ 2) (M.C h) x) w) * (ENNReal.ofReal (Belief.normal (x ⬝ᵥ M.mean h) (Belief.spread (Y ^ 2) (M.C h) x) y) * ENNReal.ofReal ((y - b) ^ 2)) := fun w => by
            rw [← mul_assoc, ← mul_assoc, Mind.bel, nrm, ← ENNReal.ofReal_mul (normalVec_nonneg _ _ _), Belief.normal_step hY2 (M.pos h), mul_comm (Belief.normal _ _ _), ENNReal.ofReal_mul (normalVec_nonneg _ _ _)]
          obtain ⟨h1, h2⟩ := Belief.normalVec_integral hP1 (M.mean h + (y - x ⬝ᵥ M.mean h) • Belief.gain (Y ^ 2) (M.C h) x)
          simp only [e]
          rw [lintegral_mul_const _ (normalVec_cont _ _).measurable.ennreal_ofReal, ← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normalVec_nonneg _ _ _), h2, ENNReal.ofReal_one, one_mul]
      _ = _ := by
          rw [nrm_square hs, ← ENNReal.ofReal_add (sq_nonneg _) hs.le, ← ENNReal.ofReal_add (by positivity) hY2.le]
          congr 1; unfold Belief.spread; ring
  exact (ENNReal.add_left_inj ENNReal.ofReal_ne_top).1 key

/-- What is no more than squares about the mean, and something straight in the error, costs those squares in the mean: the straight part goes out. -/
lemma Mind.squares {ι : Type*} [Fintype ι] (M : Mind k H Y) (hY : 0 < Y) (h : H) {f : (k → ℝ) → ℝ} (x : k → ℝ) (g : ι → k → ℝ) {a r : ℝ} (ha : 0 ≤ a) (hr : 0 ≤ r) (h0 : ∀ w, 0 ≤ f w)
    (hf : ∀ w, f w ≤ a + x ⬝ᵥ (w - M.mean h) + r * ∑ l, (g l ⬝ᵥ (w - M.mean h)) ^ 2) :
    ∫⁻ w, M.bel h w * ENNReal.ofReal (f w) ≤ ENNReal.ofReal (a + r * ∑ l, g l ⬝ᵥ M.C h *ᵥ g l) := by
  set m := M.mean h with hm
  have c0 := form_nonneg (M.pos h) x
  have g0 := fun l => form_nonneg (M.pos h) (g l)
  have mq : ∀ (x : k → ℝ) (b : ℝ), Measurable fun w : k → ℝ => ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2) := fun x b => (((meas_dot measurable_const measurable_id).sub_const b).pow_const 2).ennreal_ofReal
  have q4 : 0 ≤ (1 / 4 : ℝ) := by norm_num
  have h1 : ∀ w, ENNReal.ofReal (f w) + ENNReal.ofReal (1 / 4) * ENNReal.ofReal ((x ⬝ᵥ w - (x ⬝ᵥ m + 1)) ^ 2) ≤ ENNReal.ofReal a + ENNReal.ofReal (1 / 4) * ENNReal.ofReal ((x ⬝ᵥ w - (x ⬝ᵥ m - 1)) ^ 2) + ∑ l, ENNReal.ofReal r * ENNReal.ofReal ((g l ⬝ᵥ w - g l ⬝ᵥ m) ^ 2) := fun w => by
    have h2 := hf w
    simp only [dotProduct_sub] at h2
    simp only [← ENNReal.ofReal_mul q4, ← ENNReal.ofReal_mul hr]
    rw [← ENNReal.ofReal_add (h0 w) (by positivity), ← ENNReal.ofReal_sum_of_nonneg fun l _ => by positivity, ← ENNReal.ofReal_add ha (by positivity), ← ENNReal.ofReal_add (by positivity) (sum_nonneg fun l _ => by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [← mul_sum]; linarith
  have b := M.bel_meas h
  have bq : ∀ (x : k → ℝ) (b : ℝ), Measurable fun w : k → ℝ => M.bel h w * ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2) := fun x c => b.mul (mq x c)
  have h2 : (∫⁻ w, M.bel h w * ENNReal.ofReal (f w)) + ENNReal.ofReal (1 / 4 * (1 + x ⬝ᵥ M.C h *ᵥ x)) ≤ ENNReal.ofReal (a + r * ∑ l, g l ⬝ᵥ M.C h *ᵥ g l) + ENNReal.ofReal (1 / 4 * (1 + x ⬝ᵥ M.C h *ᵥ x)) := by
    calc _ = ∫⁻ w, M.bel h w * (ENNReal.ofReal (f w) + ENNReal.ofReal (1 / 4) * ENNReal.ofReal ((x ⬝ᵥ w - (x ⬝ᵥ m + 1)) ^ 2)) := by
          simp only [mul_add (M.bel h _), mul_left_comm _ (ENNReal.ofReal (1 / 4))]
          rw [lintegral_add_right _ ((bq _ _).const_mul _), lintegral_const_mul _ (bq _ _), M.square hY, ← ENNReal.ofReal_mul q4]
          congr 3; ring
      _ ≤ ∫⁻ w, M.bel h w * (ENNReal.ofReal a + ENNReal.ofReal (1 / 4) * ENNReal.ofReal ((x ⬝ᵥ w - (x ⬝ᵥ m - 1)) ^ 2) + ∑ l, ENNReal.ofReal r * ENNReal.ofReal ((g l ⬝ᵥ w - g l ⬝ᵥ m) ^ 2)) := lintegral_mono fun w => mul_le_mul_right (h1 w) _
      _ = _ := by
          simp only [mul_add (M.bel h _), mul_sum _ _ (M.bel h _), mul_left_comm _ (ENNReal.ofReal (1 / 4)), mul_left_comm _ (ENNReal.ofReal r)]
          rw [lintegral_add_right _ (Finset.measurable_sum _ fun l _ => (bq _ _).const_mul _), lintegral_add_right _ ((bq _ _).const_mul _), lintegral_mul_const _ b, M.bel_one, one_mul,
            lintegral_const_mul _ (bq _ _), M.square hY, ← ENNReal.ofReal_mul q4, lintegral_finsetSum _ fun l _ => (bq _ _).const_mul _]
          have h3 : ∀ l, ∫⁻ w, ENNReal.ofReal r * (M.bel h w * ENNReal.ofReal ((g l ⬝ᵥ w - g l ⬝ᵥ m) ^ 2)) = ENNReal.ofReal (r * (g l ⬝ᵥ M.C h *ᵥ g l)) := fun l => by
            rw [lintegral_const_mul _ (bq _ _), M.square hY, ← ENNReal.ofReal_mul hr]; congr 2; rw [← hm]; ring
          simp only [h3]
          rw [← ENNReal.ofReal_sum_of_nonneg fun l _ => mul_nonneg hr (g0 l), ← ENNReal.ofReal_add ha (by positivity), ← ENNReal.ofReal_add (by positivity) (sum_nonneg fun l _ => mul_nonneg hr (g0 l)),
            ← ENNReal.ofReal_add (add_nonneg ha (mul_nonneg hr (sum_nonneg fun l _ => g0 l))) (by positivity), ← mul_sum]
          congr 1; ring
  exact (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 h2
end Mind

/-! ### A body in episodes -/

section Life
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}

/-- A body in episodes, its moves known. The agent holds a way `u` through an episode; the episode goes the course `o` with chance `p u o`, and its acts have the keys `key l u o`, `l < L`. An act is paid its key times the hidden `v`, and chance; `fare u` is what is known of the pay. -/
structure Body (k U O : Type*) [MeasurableSpace U] [Fintype O] (L : ℕ) where
  p : U → O → ℝ
  key : ℕ → U → O → k → ℝ
  fare : U → ℝ
  nn : ∀ u o, 0 ≤ p u o
  one : ∀ u, ∑ o, p u o = 1
  mp : ∀ o, Measurable fun u => p u o
  mkey : ∀ l o, Measurable fun u => key l u o
  mfare : Measurable fare

namespace Body
variable (B : Body k U O L) (M : Mind k H Y)

/-- The mean sum of the keys. -/
def keys (u : U) : k → ℝ := ∑ o, B.p u o • ∑ l ∈ range L, B.key l u o

/-- What an episode pays in the mean, in the world `v`. -/
def pay (v : k → ℝ) (u : U) : ℝ := B.keys u ⬝ᵥ v - B.fare u

/-- What the first `l` acts tell. -/
noncomputable def told (Y : ℝ) (l : ℕ) (u : U) (o : O) : Matrix k k ℝ := ∑ i ∈ range l, (Y ^ 2)⁻¹ • vecMulVec (B.key i u o) (B.key i u o)

/-- `l` acts of an episode, and then `f`. -/
noncomputable def tell (f : (k → ℝ) → H → ℝ≥0∞) (u : U) (o : O) : ℕ → (k → ℝ) → H → ℝ≥0∞
  | 0, w, h => f w h
  | l + 1, w, h => ∫⁻ y, nrm Y (B.key l u o ⬝ᵥ w) y * tell f u o l w (M.nx h (B.key l u o) y)

/-- **What a life of `n` episodes loses in the world `w`** against living each the best way for `w`. `σ n h`: the way at the record `h` with `n` episodes left after it. -/
noncomputable def lose (top : (k → ℝ) → ℝ) (σ : ℕ → H → U) : ℕ → (k → ℝ) → H → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, w, h => ENNReal.ofReal (top w - B.pay w (σ n h)) + ∑ o, ENNReal.ofReal (B.p (σ n h) o) * B.tell M (lose top σ n) (σ n h) o L w h

variable {f g : (k → ℝ) → H → ℝ≥0∞} {top : (k → ℝ) → ℝ} {σ : ℕ → H → U}

lemma keys_meas : Measurable B.keys := Finset.measurable_sum _ fun o _ => (B.mp o).smul (Finset.measurable_sum _ fun l _ => B.mkey l o : Measurable fun u => ∑ l ∈ range L, B.key l u o)

lemma tell_meas (hf : Measurable fun p : (k → ℝ) × H => f p.1 p.2) (o) (l) : Measurable fun p : U × (k → ℝ) × H => B.tell M f p.1 o l p.2.1 p.2.2 := by
  induction l with
  | zero => exact hf.comp measurable_snd
  | succ l ih =>
    simp only [tell]
    have m1 : Measurable fun q : (U × (k → ℝ) × H) × ℝ => B.key l q.1.1 o := (B.mkey l o).comp measurable_fst.fst
    refine Measurable.lintegral_prod_right' (f := fun q : (U × (k → ℝ) × H) × ℝ => nrm Y (B.key l q.1.1 o ⬝ᵥ q.1.2.1) q.2 * B.tell M f q.1.1 o l q.1.2.1 (M.nx q.1.2.2 (B.key l q.1.1 o) q.2)) ?_
    refine (meas_normal (meas_dot m1 measurable_fst.snd.fst) measurable_const measurable_snd).ennreal_ofReal.mul ?_
    have m2 : Measurable fun q : (U × (k → ℝ) × H) × ℝ => (q.1.1, q.1.2.1, M.nx q.1.2.2 (B.key l q.1.1 o) q.2) := measurable_fst.fst.prodMk (measurable_fst.snd.fst.prodMk (M.mnx.comp (measurable_fst.snd.snd.prodMk (m1.prodMk measurable_snd))))
    exact ih.comp m2

lemma tell_at (hf : Measurable fun p : (k → ℝ) × H => f p.1 p.2) (u o l) : Measurable fun p : (k → ℝ) × H => B.tell M f u o l p.1 p.2 := (B.tell_meas M hf o l).comp (measurable_const.prodMk measurable_id)

lemma lose_meas (ht : Measurable top) (hσ : ∀ n, Measurable (σ n)) (n) : Measurable fun p : (k → ℝ) × H => B.lose M top σ n p.1 p.2 := by
  induction n with
  | zero => exact measurable_const
  | succ n ih =>
    simp only [lose]
    have m1 : Measurable fun p : (k → ℝ) × H => σ n p.2 := (hσ n).comp measurable_snd
    refine Measurable.add ((ht.comp measurable_fst).sub ((meas_dot (B.keys_meas.comp m1) measurable_fst).sub (B.mfare.comp m1))).ennreal_ofReal ?_
    exact Finset.measurable_sum _ fun o _ => ((B.mp o).comp m1).ennreal_ofReal.mul ((B.tell_meas M ih o L).comp (m1.prodMk measurable_id))

lemma told_succ (l u o) : B.told Y (l + 1) u o = B.told Y l u o + (Y ^ 2)⁻¹ • vecMulVec (B.key l u o) (B.key l u o) := by rw [told, sum_range_succ, told]

/-- What holds by every belief an episode may leave, holds before it. -/
lemma onward (hY : 0 < Y) (hf : Measurable fun p : (k → ℝ) × H => f p.1 p.2) (u o) {b : ℝ≥0∞} (l) : ∀ h,
    (∀ h', (M.C h')⁻¹ = (M.C h)⁻¹ + B.told Y l u o → ∫⁻ w, M.bel h' w * f w h' ≤ b) → ∫⁻ w, M.bel h w * B.tell M f u o l w h ≤ b := by
  induction l with
  | zero => exact fun h hb => hb h (by simp [told])
  | succ l ih =>
    intro h hb
    have hY2 : 0 < Y ^ 2 := by positivity
    simp only [tell]
    rw [M.bayes hY (B.tell_at M hf u o l)]
    calc _ ≤ ∫⁻ y, ENNReal.ofReal (Belief.normal (B.key l u o ⬝ᵥ M.mean h) (Belief.spread (Y ^ 2) (M.C h) (B.key l u o)) y) * b := lintegral_mono fun y => mul_le_mul_right (ih _ fun h' hh => hb h' (by
          rw [hh, M.C_nx, Belief.stepP_inv hY2 (M.pos h), told_succ]; abel)) _
      _ = b := by rw [nrm_times (Belief.spread_pos hY2 (M.pos h))]

lemma onward_ge (hY : 0 < Y) (hf : Measurable fun p : (k → ℝ) × H => f p.1 p.2) (u o) {b : ℝ≥0∞} (l) : ∀ h,
    (∀ h', (M.C h')⁻¹ = (M.C h)⁻¹ + B.told Y l u o → b ≤ ∫⁻ w, M.bel h' w * f w h') → b ≤ ∫⁻ w, M.bel h w * B.tell M f u o l w h := by
  induction l with
  | zero => exact fun h hb => hb h (by simp [told])
  | succ l ih =>
    intro h hb
    have hY2 : 0 < Y ^ 2 := by positivity
    simp only [tell]
    rw [M.bayes hY (B.tell_at M hf u o l)]
    calc b = ∫⁻ y, ENNReal.ofReal (Belief.normal (B.key l u o ⬝ᵥ M.mean h) (Belief.spread (Y ^ 2) (M.C h) (B.key l u o)) y) * b := by rw [nrm_times (Belief.spread_pos hY2 (M.pos h))]
      _ ≤ _ := lintegral_mono fun y => mul_le_mul_right (ih _ fun h' hh => hb h' (by
          rw [hh, M.C_nx, Belief.stepP_inv hY2 (M.pos h), told_succ]; abel)) _

/-- What doesn't hang on what is told stays as it was. -/
lemma tell_add (hY : 0 < Y) (c : (k → ℝ) → ℝ≥0∞) (u o l) : ∀ w h, B.tell M (fun w h => f w h + c w) u o l w h = B.tell M f u o l w h + c w := by
  induction l with
  | zero => exact fun _ _ => rfl
  | succ l ih =>
    intro w h
    simp only [tell, ih, mul_add]
    rw [lintegral_add_right _ ((nrm_meas _).mul_const _), lintegral_mul_const _ (nrm_meas _)]
    simp only [nrm]; rw [nrm_all (by positivity : 0 < Y ^ 2), one_mul]

lemma tell_mul (hf : Measurable fun p : (k → ℝ) × H => f p.1 p.2) (c : ℝ≥0∞) (u o l) : ∀ w h, B.tell M (fun w h => c * f w h) u o l w h = c * B.tell M f u o l w h := by
  induction l with
  | zero => exact fun _ _ => rfl
  | succ l ih =>
    intro w h
    simp only [tell, ih, mul_left_comm _ c]
    exact lintegral_const_mul _ ((nrm_meas _).mul ((B.tell_at M hf u o l).comp (measurable_const.prodMk (M.nx_meas _ h))))

/-- A life's loss in the mean: the episode's, and what comes after. -/
lemma lose_mean (ht : Measurable top) (hσ : ∀ n, Measurable (σ n)) (n h) : ∫⁻ w, M.bel h w * B.lose M top σ (n + 1) w h =
    (∫⁻ w, M.bel h w * ENNReal.ofReal (top w - B.pay w (σ n h))) + ∑ o, ENNReal.ofReal (B.p (σ n h) o) * ∫⁻ w, M.bel h w * B.tell M (B.lose M top σ n) (σ n h) o L w h := by
  have m1 : ∀ o, Measurable fun w => M.bel h w * B.tell M (B.lose M top σ n) (σ n h) o L w h := fun o => (M.bel_meas h).mul ((B.tell_at M (B.lose_meas M ht hσ n) (σ n h) o L).comp (measurable_id.prodMk measurable_const))
  simp only [lose, mul_add, mul_sum, mul_left_comm (M.bel h _) (ENNReal.ofReal (B.p _ _))]
  rw [lintegral_add_right _ (Finset.measurable_sum _ fun o _ => (m1 o).const_mul _), lintegral_finsetSum _ fun o _ => (m1 o).const_mul _]
  exact congrArg _ (Finset.sum_congr rfl fun o _ => lintegral_const_mul _ (m1 o))
end Body
end Life

/-! ### The price of telling, as one quadratic form -/

section Price
variable {k ι : Type*} [Fintype k] [DecidableEq k] [Fintype ι] {g : ι → k → ℝ} {F P P' T : Matrix k k ℝ} {τ : ℝ}

/-- What the mean's error costs an episode at the coverage `P`: `tr (D P⁻¹) / 2`, with `D = Σ g l (g l)'`. -/
noncomputable def doubt (g : ι → k → ℝ) (P : Matrix k k ℝ) : ℝ := 1 / 2 * ∑ l, g l ⬝ᵥ P⁻¹ *ᵥ g l

/-- The coverage `i` episodes on, by what living shows anyhow. -/
noncomputable def later (F : Matrix k k ℝ) (τ : ℝ) (i : ℕ) (P : Matrix k k ℝ) : Matrix k k ℝ := P + ((i : ℝ) / τ) • F

/-- What `n` episodes will lose if nothing is asked, by what living shows anyhow. -/
noncomputable def stays (g : ι → k → ℝ) (F : Matrix k k ℝ) (τ : ℝ) (n : ℕ) (P : Matrix k k ℝ) : ℝ := ∑ i ∈ range n, doubt g (later F τ i P)

/-- **The price of telling.** `G = 1 / (2 τ) Σ_{i < n} P_i⁻¹ D P_i⁻¹`, `P_i = P + (i / τ) F`. With `F = 0` it is `n / (2 τ) · P⁻¹ D P⁻¹`. -/
noncomputable def price (g : ι → k → ℝ) (F : Matrix k k ℝ) (τ : ℝ) (n : ℕ) (P : Matrix k k ℝ) : Matrix k k ℝ :=
  (1 / (2 * τ)) • ∑ i ∈ range n, ∑ l, vecMulVec ((later F τ i P)⁻¹ *ᵥ g l) ((later F τ i P)⁻¹ *ᵥ g l)

lemma trace_form (w : k → ℝ) (T : Matrix k k ℝ) : (vecMulVec w w * T).trace = w ⬝ᵥ T *ᵥ w := by
  rw [vecMulVec_mul, trace_vecMulVec, dotProduct_mulVec, dotProduct_comm]

lemma price_asks (n) (T : Matrix k k ℝ) : (price g F τ n P * T).trace = 1 / (2 * τ) * ∑ i ∈ range n, ∑ l, ((later F τ i P)⁻¹ *ᵥ g l) ⬝ᵥ T *ᵥ ((later F τ i P)⁻¹ *ᵥ g l) := by
  simp only [price, smul_mul_assoc, trace_smul, sum_mul, trace_sum, trace_form, smul_eq_mul]

/-- What the price asks of an act is a square form in its key. -/
lemma price_key (n) (z : k → ℝ) : (price g F τ n P * vecMulVec z z).trace = z ⬝ᵥ price g F τ n P *ᵥ z := by
  rw [trace_mul_comm, trace_form]

lemma later_pos (hP : P.PosDef) (hF : F.PosSemidef) (hτ : 0 < τ) (i) : (later F τ i P).PosDef := hP.add_posSemidef (hF.smul (by positivity))

lemma doubt_mono (hP : P.PosDef) (hP' : P'.PosDef) (h : Under P P') : doubt g P' ≤ doubt g P :=
  mul_le_mul_of_nonneg_left (sum_le_sum fun l _ => inv_under hP hP' h _) (by norm_num)

lemma doubt_nonneg (hP : P.PosDef) : 0 ≤ doubt g P := mul_nonneg (by norm_num) (sum_nonneg fun l _ => form_nonneg hP.inv _)

lemma stays_nonneg (hP : P.PosDef) (hF : F.PosSemidef) (hτ : 0 < τ) (n) : 0 ≤ stays g F τ n P := sum_nonneg fun i _ => doubt_nonneg (later_pos hP hF hτ i)

lemma stays_mono (hP : P.PosDef) (hP' : P'.PosDef) (hF : F.PosSemidef) (hτ : 0 < τ) (h : Under P P') (n) : stays g F τ n P' ≤ stays g F τ n P :=
  sum_le_sum fun i _ => doubt_mono (later_pos hP hF hτ i) (later_pos hP' hF hτ i) fun y => by
    have := h y
    simp only [later, add_mulVec, dotProduct_add]; linarith

lemma stays_more (hP : P.PosDef) (hF : F.PosSemidef) (hτ : 0 < τ) (n) : stays g F τ n P ≤ stays g F τ (n + 1) P := by
  rw [stays, stays, sum_range_succ]; exact le_add_of_nonneg_right (doubt_nonneg (later_pos hP hF hτ n))

lemma stays_succ (n) : stays g F τ (n + 1) P = doubt g P + stays g F τ n (P + (1 / τ) • F) := by
  have h0 : later F τ 0 P = P := by simp [later]
  have h1 : ∀ i : ℕ, later F τ (i + 1) P = later F τ i (P + (1 / τ) • F) := fun i => by
    have e : ((i + 1 : ℕ) : ℝ) / τ = 1 / τ + (i : ℝ) / τ := by push_cast; ring
    rw [later, later, e, add_smul, add_assoc]
  rw [stays, sum_range_succ', h0, add_comm]
  simp only [h1, stays]

/-- **The price is safe**: what a telling takes off is at least what was asked for it, if it is no more than `τ - 1` of what is known. -/
lemma asked_comes (hP : P.PosDef) (hP' : P'.PosDef) (hF : F.PosSemidef) (hT : T.PosSemidef) (hτ : 1 < τ) (hw : ∀ y : k → ℝ, y ⬝ᵥ T *ᵥ y ≤ (τ - 1) * (y ⬝ᵥ P *ᵥ y)) (h : Under (P + T) P') (n) :
    stays g F τ n P' ≤ stays g F τ n P - (price g F τ n P * T).trace := by
  have τ0 : 0 < τ := by linarith
  refine (stays_mono (hP.add_posSemidef hT) hP' hF τ0 h n).trans ?_
  rw [price_asks, stays, stays, mul_sum, ← sum_sub_distrib]
  refine sum_le_sum fun i _ => ?_
  have hi := later_pos hP hF τ0 i
  have e : later F τ i (P + T) = later F τ i P + T := by simp only [later]; abel
  have h1 : ∀ l, _ := fun l => saves hi hT hτ (fun y => (hw y).trans (mul_le_mul_of_nonneg_left (by
    simp only [later, add_mulVec, dotProduct_add]
    have := (hF.smul (by positivity : 0 ≤ (i : ℝ) / τ)).dotProduct_mulVec_nonneg y
    simp only [star_trivial] at this; linarith) (by linarith))) (g l)
  rw [doubt, doubt, e]
  have h2 := sum_le_sum fun l (_ : l ∈ univ) => h1 l
  rw [sum_sub_distrib, ← mul_sum] at h2
  have e2 : 1 / (2 * τ) = 1 / 2 * (1 / τ) := by field_simp
  rw [e2, mul_assoc, ← mul_sub]
  exact mul_le_mul_of_nonneg_left h2 (by norm_num)

/-- And what living shows anyhow is not asked for: it is in the price already. -/
lemma shown_counts (hP : P.PosDef) (hF : F.PosSemidef) (hτ : 0 < τ) (n) : stays g F τ n P - (price g F τ n P * F).trace ≤ stays g F τ n (P + (1 / τ) • F) := by
  rw [price_asks, stays, stays, mul_sum, ← sum_sub_distrib]
  refine sum_le_sum fun i _ => ?_
  have hi := later_pos hP hF hτ i
  have e : later F τ i (P + (1 / τ) • F) = later F τ i P + (1 / τ) • F := by simp only [later]; abel
  have h2 := sum_le_sum fun l (_ : l ∈ univ) => saves_most hi (hF.smul (by positivity : 0 ≤ 1 / τ)) (g l)
  simp only [smul_mulVec, dotProduct_smul, smul_eq_mul] at h2
  rw [sum_sub_distrib, ← mul_sum] at h2
  have e2 : 1 / (2 * τ) = 1 / 2 * (1 / τ) := by field_simp
  rw [doubt, doubt, e, e2, mul_assoc, ← mul_sub]
  exact mul_le_mul_of_nonneg_left h2 (by norm_num)

lemma asks_mono {T' : Matrix k k ℝ} (hτ : 0 < τ) (h : Under T T') (n) : (price g F τ n P * T).trace ≤ (price g F τ n P * T').trace := by
  rw [price_asks, price_asks]
  exact mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => sum_le_sum fun l _ => h _) (by positivity)

lemma asks_nonneg (hτ : 0 < τ) (hT : T.PosSemidef) (n) : 0 ≤ (price g F τ n P * T).trace := by
  rw [price_asks]
  exact mul_nonneg (by positivity) (sum_nonneg fun i _ => sum_nonneg fun l _ => by
    have := hT.dotProduct_mulVec_nonneg ((later F τ i P)⁻¹ *ᵥ g l)
    rwa [star_trivial] at this)
end Price

/-! ### The agent, and what it loses -/

section Agent
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}

/-- The mean of what a way tells. -/
def Body.shows (B : Body k U O L) (T : U → O → Matrix k k ℝ) (u : U) : Matrix k k ℝ := ∑ o, B.p u o • T u o

/-- **What a way is worth**: its pay by the mean, and its telling by the price. -/
def Body.worth (B : Body k U O L) (T : U → O → Matrix k k ℝ) (G : Matrix k k ℝ) (m : k → ℝ) (u : U) : ℝ := B.pay m u + (G * B.shows T u).trace

lemma Body.asked (B : Body k U O L) (T : U → O → Matrix k k ℝ) (G : Matrix k k ℝ) (u : U) : (G * B.shows T u).trace = ∑ o, B.p u o * (G * T u o).trace := by
  simp only [shows, mul_sum, trace_sum, mul_smul_comm, trace_smul, smul_eq_mul]

/-- **One critic does for both**: where all that is told is counted, it is the pay of a body whose every act is paid `φ · m + φ · G φ / Y²`. -/
theorem Body.act_by_act (B : Body k U O L) (G : Matrix k k ℝ) (m : k → ℝ) (u : U) :
    B.worth (B.told Y L) G m u = ∑ o, B.p u o * ∑ l ∈ range L, (B.key l u o ⬝ᵥ m + B.key l u o ⬝ᵥ G *ᵥ B.key l u o / Y ^ 2) - B.fare u := by
  have h1 : B.keys u ⬝ᵥ m = ∑ o, B.p u o * ∑ l ∈ range L, B.key l u o ⬝ᵥ m := by
    simp only [Body.keys, sum_dotProduct, smul_dotProduct, smul_eq_mul]
  have h2 : ∀ o, (G * B.told Y L u o).trace = ∑ l ∈ range L, B.key l u o ⬝ᵥ G *ᵥ B.key l u o / Y ^ 2 := fun o => by
    simp only [Body.told, mul_sum, trace_sum, mul_smul_comm, trace_smul, smul_eq_mul]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [trace_mul_comm, trace_form]; ring
  rw [Body.worth, Body.pay, h1, B.asked]
  simp only [h2, sum_add_distrib, mul_add]; ring

lemma told_psd (B : Body k U O L) (l u o) : (B.told Y l u o).PosSemidef :=
  posSemidef_sum _ fun i _ => (by simpa using posSemidef_vecMulVec_self_star (B.key i u o) : (vecMulVec (B.key i u o) (B.key i u o)).PosSemidef).smul (by positivity)

/-- What is needed of a body, of the ways looked at (`menu`), and of the telling that is counted (`T`).

* `up`, `best`, `bends`: `top` is the best pay, met by a way on the menu, and it bends by no more than `ρ D`, but for `ε` an episode. `ρ = 1`, `ε = 0`: `D` is known and there are no corners.
* `counted`, `warm`: no more is counted than is told, and one episode's is no more than `τ - 1` of what is known.
* `shown`: `F` is told by the best way whatever its episode is lived for.
* `near`: no way on the menu costs more than `c`.
* `asks`: one of them asks well. `S` is what isn't worth asking for, as living shows it. -/
structure Fits (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (F P₀ : Matrix k k ℝ) (τ : ℝ) (T : U → O → Matrix k k ℝ) (menu : H → Set U) (ε ρ c S K : ℝ) (N : ℕ) : Prop where
  hY : 0 < Y
  hτ : 1 < τ
  hρ : 1 ≤ ρ
  hε : 0 ≤ ε
  hS : 0 ≤ S
  hK : 0 < K
  hP₀ : P₀.PosDef
  mtop : Measurable top
  up : ∀ v u, B.pay v u ≤ top v
  best : ∀ h, ∃ u ∈ menu h, B.pay (M.mean h) u = top (M.mean h) ∧ (∀ v, top v ≤ B.pay v u + ε + ρ * (1 / 2 * ∑ l, (g l ⬝ᵥ (v - M.mean h)) ^ 2)) ∧ Under F (B.shows T u)
  hF : F.PosSemidef
  hT : ∀ u o, (T u o).PosSemidef
  counted : ∀ h, ∀ u ∈ menu h, ∀ o, Under (T u o) (B.told Y L u o)
  warm : ∀ h, ∀ u ∈ menu h, ∀ o, ∀ y : k → ℝ, y ⬝ᵥ T u o *ᵥ y ≤ (τ - 1) * (y ⬝ᵥ P₀ *ᵥ y)
  near : ∀ h, ∀ u ∈ menu h, top (M.mean h) - B.pay (M.mean h) u ≤ c
  asks : ∀ h, Under P₀ (M.C h)⁻¹ → ∀ n < N, ∃ u ∈ menu h, max (stays g F τ n (M.C h)⁻¹ - S) 0 ^ 2 ≤ K * (price g F τ n (M.C h)⁻¹ * B.shows T u).trace

variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {F P₀ : Matrix k k ℝ} {τ : ℝ} {T : U → O → Matrix k k ℝ} {menu : H → Set U} {ε ρ c S K c₀ : ℝ} {N : ℕ} {σ : ℕ → H → U}

/-- **The agent**: of the ways it looks at it lives the one worth the most, by the price at its record and by the episodes left. -/
def Priced (B : Body k U O L) (M : Mind k H Y) (g : ι → k → ℝ) (F : Matrix k k ℝ) (τ : ℝ) (T : U → O → Matrix k k ℝ) (menu : H → Set U) (σ : ℕ → H → U) : Prop :=
  ∀ n h, σ n h ∈ menu h ∧ ∀ u ∈ menu h, B.worth T (price g F τ n (M.C h)⁻¹) (M.mean h) u ≤ B.worth T (price g F τ n (M.C h)⁻¹) (M.mean h) (σ n h)

/-- One episode: the certainty loss, what the way gives away by the mean, and what comes after. -/
lemma one_episode (Q : Fits B M top g F P₀ τ T menu ε ρ c S K N) (hσ : ∀ n, Measurable (σ n)) (n h) {u₀ : U} (h1 : B.pay (M.mean h) u₀ = top (M.mean h))
    (h2 : ∀ v, top v ≤ B.pay v u₀ + ε + ρ * (1 / 2 * ∑ l, (g l ⬝ᵥ (v - M.mean h)) ^ 2)) {b : O → ℝ} (hb0 : ∀ o, 0 ≤ b o)
    (hb : ∀ o h', (M.C h')⁻¹ = (M.C h)⁻¹ + B.told Y L (σ n h) o → ∫⁻ w, M.bel h' w * B.lose M top σ n w h' ≤ ENNReal.ofReal (b o)) :
    ∫⁻ w, M.bel h w * B.lose M top σ (n + 1) w h ≤ ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) (σ n h) + ε + ρ * doubt g (M.C h)⁻¹ + ∑ o, B.p (σ n h) o * b o) := by
  have hρ : 0 ≤ ρ := by linarith [Q.hρ]
  have gap := Q.up (M.mean h) (σ n h)
  have ha : 0 ≤ top (M.mean h) - B.pay (M.mean h) (σ n h) + ε := by linarith [Q.hε]
  have hd : 0 ≤ doubt g (M.C h)⁻¹ := doubt_nonneg (M.pos h).inv
  rw [B.lose_mean M Q.mtop hσ, ENNReal.ofReal_add (by positivity) (sum_nonneg fun o _ => mul_nonneg (B.nn _ _) (hb0 o)), ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (B.nn _ _) (hb0 o)]
  refine add_le_add ?_ (sum_le_sum fun o _ => ?_)
  · have h3 := M.squares Q.hY h (f := fun w => top w - B.pay w (σ n h)) (B.keys u₀ - B.keys (σ n h)) g (a := top (M.mean h) - B.pay (M.mean h) (σ n h) + ε) (r := ρ * (1 / 2)) ha (by positivity) (fun w => sub_nonneg.2 (Q.up _ _)) fun w => by
      have := h2 w
      rw [← h1]
      simp only [Body.pay, sub_dotProduct, dotProduct_sub] at this ⊢
      linarith
    refine h3.trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
    have h := (Matrix.isUnit_iff_isUnit_det _).1 (M.pos h).isUnit
    rw [doubt, nonsing_inv_nonsing_inv _ h]; ring
  · rw [ENNReal.ofReal_mul (B.nn _ _)]
    exact mul_le_mul_right (B.onward M Q.hY (B.lose_meas M Q.mtop hσ n) _ _ L h (hb o)) _

/-- What the choice gives: the price never asks for more than comes, and it asks as well as any on the menu. -/
lemma chosen (Q : Fits B M top g F P₀ τ T menu ε ρ c S K N) (hP : Priced B M g F τ T menu σ) {n h} (hn : n < N) (hh : Under P₀ (M.C h)⁻¹) :
    ∃ b : O → ℝ, (∀ o, 0 ≤ b o) ∧ (∀ o h', (M.C h')⁻¹ = (M.C h)⁻¹ + B.told Y L (σ n h) o → Under P₀ (M.C h')⁻¹ ∧ stays g F τ n (M.C h')⁻¹ ≤ b o) ∧
      top (M.mean h) - B.pay (M.mean h) (σ n h) + ∑ o, B.p (σ n h) o * b o + doubt g (M.C h)⁻¹ ≤ stays g F τ (n + 1) (M.C h)⁻¹ ∧
      ∃ a, max (stays g F τ n (M.C h)⁻¹ - S) 0 ^ 2 ≤ K * a ∧ ∑ o, B.p (σ n h) o * b o ≤ stays g F τ n (M.C h)⁻¹ - a + c := by
  have τ0 : 0 < τ := by linarith [Q.hτ]
  have p0 := (M.pos h).inv
  set P := (M.C h)⁻¹ with hPd
  set u := σ n h with hu
  obtain ⟨hm, hw⟩ := hP n h
  have hA : ∀ o, (P + B.told Y L u o).PosDef := fun o => p0.add_posSemidef (told_psd B L u o)
  have hT0 : ∀ o, 0 ≤ B.p u o := B.nn u
  have hs : ∀ o, stays g F τ n (P + B.told Y L u o) ≤ stays g F τ n P - (price g F τ n P * T u o).trace := fun o =>
    asked_comes p0 (hA o) Q.hF (Q.hT u o) Q.hτ (fun y => (Q.warm h u hm o y).trans (mul_le_mul_of_nonneg_left (hh y) (by linarith [Q.hτ]))) (fun y => by
      have := Q.counted h u hm o y; simp only [add_mulVec, dotProduct_add]; linarith) n
  have hsum : ∑ o, B.p u o * stays g F τ n (P + B.told Y L u o) ≤ stays g F τ n P - (price g F τ n P * B.shows T u).trace := by
    calc _ ≤ ∑ o, B.p u o * (stays g F τ n P - (price g F τ n P * T u o).trace) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hs o) (hT0 o)
      _ = _ := by simp only [mul_sub, sum_sub_distrib, ← sum_mul]; rw [B.one, one_mul, B.asked]
  have hup := Q.up (M.mean h) u
  refine ⟨fun o => stays g F τ n (P + B.told Y L u o), fun o => stays_nonneg (hA o) Q.hF τ0 n, fun o h' e => ⟨fun y => ?_, by rw [e]⟩, ?_, ?_⟩
  · have := (told_psd B (Y := Y) L u o).dotProduct_mulVec_nonneg y
    rw [e, add_mulVec, dotProduct_add]; simp only [star_trivial] at this; linarith [hh y]
  · obtain ⟨u₀, m0, h1, -, h3⟩ := Q.best h
    have h4 := hw u₀ m0
    have h5 := asks_mono (g := g) (F := F) (P := P) τ0 h3 n
    have h6 := shown_counts (g := g) p0 Q.hF τ0 n
    rw [stays_succ]
    simp only [Body.worth] at h4
    linarith
  · obtain ⟨u₁, m1, h1⟩ := Q.asks h hh n hn
    have h4 := hw u₁ m1
    have h5 := Q.near h u₁ m1
    simp only [Body.worth] at h4
    exact ⟨_, h1, by linarith⟩

/-- Nothing is lost by it beside living by the mean alone: with `n` episodes left it loses at most what they would. -/
theorem never_worse (Q : Fits B M top g F P₀ τ T menu ε ρ c S K N) (hσ : ∀ n, Measurable (σ n)) (hP : Priced B M g F τ T menu σ) (n) (hn : n ≤ N) : ∀ h, Under P₀ (M.C h)⁻¹ →
    ∫⁻ w, M.bel h w * B.lose M top σ n w h ≤ ENNReal.ofReal (n * ε + ρ * stays g F τ n (M.C h)⁻¹) := by
  have hρ : 0 ≤ ρ := by linarith [Q.hρ]
  induction n with
  | zero => intro h _; simp [Body.lose]
  | succ n ih =>
    intro h hh
    obtain ⟨b, b0, b1, b2, -⟩ := chosen Q hP (Nat.lt_of_succ_le hn) hh
    obtain ⟨u₀, -, h1, h2, -⟩ := Q.best h
    have e : ∑ o, B.p (σ n h) o * (n * ε + ρ * b o) = n * ε + ρ * ∑ o, B.p (σ n h) o * b o := by
      simp only [mul_add, sum_add_distrib, ← sum_mul, B.one, one_mul, mul_sum, mul_left_comm ρ]
    have hε := Q.hε
    refine (one_episode Q hσ n h h1 h2 (b := fun o => n * ε + ρ * b o) (fun o => add_nonneg (by positivity) (mul_nonneg hρ (b0 o))) fun o h' e => ?_).trans (ENNReal.ofReal_le_ofReal ?_)
    · obtain ⟨h3, h4⟩ := b1 o h' e
      exact (ih (by omega) h' h3).trans (ENNReal.ofReal_le_ofReal (by gcongr))
    · rw [e]; push_cast
      have h5 := Q.up (M.mean h) (σ n h)
      have h6 := mul_le_mul_of_nonneg_left b2 hρ
      nlinarith [Q.hρ]

/-- The sum behind the root. -/
lemma step_root {K x a J z : ℝ} (hK : 0 < K) (hJ : 0 < J) (hz : 1 ≤ z) (ha : max x 0 ^ 2 ≤ K * a) : (z / J) ^ 2 * (x - a) ≤ ((z - 1) / J) ^ 2 * x + K / J ^ 2 := by
  have a0 : 0 ≤ a := by
    by_contra h
    nlinarith [sq_nonneg (max x 0), mul_pos hK (neg_pos.2 (not_le.1 h))]
  have key : z ^ 2 * (x - a) ≤ (z - 1) ^ 2 * x + K := by
    rcases le_total x 0 with hx | hx
    · nlinarith [mul_nonneg (sq_nonneg z) a0, mul_nonneg (by linarith : 0 ≤ 2 * z - 1) (neg_nonneg.2 hx)]
    · rw [max_eq_left hx] at ha
      have h1 : 2 * (z * x) ≤ z ^ 2 * a + K := by
        have h2 : K * (2 * (z * x)) ≤ K * (z ^ 2 * a + K) := by nlinarith [sq_nonneg (z * x - K), mul_le_mul_of_nonneg_left ha (sq_nonneg z)]
        exact le_of_mul_le_mul_left h2 hK
      nlinarith
  have e1 : (z / J) ^ 2 * (x - a) = z ^ 2 * (x - a) / J ^ 2 := by field_simp
  have e2 : ((z - 1) / J) ^ 2 * x + K / J ^ 2 = ((z - 1) ^ 2 * x + K) / J ^ 2 := by field_simp
  rw [e1, e2]; gcongr

lemma early (Q : Fits B M top g F P₀ τ T menu ε ρ c S K N) (hσ : ∀ n, Measurable (σ n)) (hP : Priced B M g F τ T menu σ) (hc₀ : doubt g P₀ ≤ c₀) {J : ℕ} (hJ : 0 < J) (r) (hr : r ≤ J) : ∀ n ≤ N, ∀ h, Under P₀ (M.C h)⁻¹ →
    ∫⁻ w, M.bel h w * B.lose M top σ n w h ≤ ENNReal.ofReal (n * ε + ρ * ((1 - (((J : ℝ) - r) / J) ^ 2) * S + (((J : ℝ) - r) / J) ^ 2 * stays g F τ n (M.C h)⁻¹ + r * (K / J ^ 2 + 2 * c + c₀))) := by
  have hρ : 0 ≤ ρ := by linarith [Q.hρ]
  have J0 : (0 : ℝ) < J := by exact_mod_cast hJ
  have τ0 : 0 < τ := by linarith [Q.hτ]
  induction r with
  | zero =>
    intro n hn h hh
    refine (never_worse Q hσ hP n hn h hh).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
    simp only [Nat.cast_zero, sub_zero, div_self J0.ne']; ring
  | succ r ih =>
    intro n hn h hh
    cases n with
    | zero => simp [Body.lose]
    | succ n =>
      obtain ⟨b, b0, b1, -, a, h7, h8⟩ := chosen Q hP (Nat.lt_of_succ_le hn) hh
      obtain ⟨u₀, m0, h1, h2, -⟩ := Q.best h
      have c0 : 0 ≤ c := by have := Q.near h u₀ m0; linarith
      have d0 : 0 ≤ c₀ := (doubt_nonneg Q.hP₀).trans hc₀
      have hε := Q.hε; have hK := Q.hK; have hS := Q.hS
      set z : ℝ := J - r with hz
      have z1 : 1 ≤ z := by have : ((r : ℝ) + 1) ≤ J := by exact_mod_cast hr
                            linarith
      have z2 : z ≤ J := by have : (0 : ℝ) ≤ r := Nat.cast_nonneg r
                            linarith
      have hl : (z / J) ^ 2 ≤ 1 := pow_le_one₀ (by positivity) ((div_le_one J0).2 z2)
      set X := K / (J : ℝ) ^ 2 + 2 * c + c₀ with hX
      have X0 : 0 ≤ X := by positivity
      set d := fun o => (n : ℝ) * ε + ρ * ((1 - (z / J) ^ 2) * S + (z / J) ^ 2 * b o + r * X) with hd
      have e : ∑ o, B.p (σ n h) o * d o = n * ε + ρ * ((1 - (z / J) ^ 2) * S + (z / J) ^ 2 * ∑ o, B.p (σ n h) o * b o + r * X) := by
        have e1 : ∀ o, B.p (σ n h) o * d o = B.p (σ n h) o * (n * ε + ρ * ((1 - (z / J) ^ 2) * S + r * X)) + ρ * (z / J) ^ 2 * (B.p (σ n h) o * b o) := fun o => by simp only [hd]; ring
        simp only [e1, sum_add_distrib, ← sum_mul, ← mul_sum, B.one]; ring
      refine (one_episode Q hσ n h h1 h2 (b := d) (fun o => ?_) fun o h' e => ?_).trans (ENNReal.ofReal_le_ofReal ?_)
      · have := b0 o
        have : 0 ≤ (1 - (z / J) ^ 2) * S := mul_nonneg (by linarith) hS
        positivity
      · obtain ⟨h3, h4⟩ := b1 o h' e
        exact (ih (by omega) n (by omega) h' h3).trans (ENNReal.ofReal_le_ofReal (by simp only [hd]; gcongr))
      · rw [e]
        have h5 := Q.near h _ (hP n h).1
        have h9 : doubt g (M.C h)⁻¹ ≤ c₀ := (doubt_mono Q.hP₀ (M.pos h).inv hh).trans hc₀
        have h10 := step_root hK J0 z1 h7
        have h11 := stays_more (g := g) (M.pos h).inv Q.hF τ0 n
        have h12 : ((z - 1) / J) ^ 2 * stays g F τ n (M.C h)⁻¹ ≤ ((z - 1) / J) ^ 2 * stays g F τ (n + 1) (M.C h)⁻¹ := by gcongr
        have h13 : (z / J) ^ 2 * ∑ o, B.p (σ n h) o * b o ≤ (z / J) ^ 2 * (stays g F τ n (M.C h)⁻¹ - S - a) + (z / J) ^ 2 * S + c := by nlinarith [mul_le_mul_of_nonneg_left h8 (sq_nonneg (z / J))]
        have h14 : c ≤ ρ * c := le_mul_of_one_le_left c0 Q.hρ
        have e2 : (J : ℝ) - (r + 1 : ℕ) = z - 1 := by rw [hz]; push_cast; ring
        have h15 : (z / J) ^ 2 * ∑ o, B.p (σ n h) o * b o + (1 - (z / J) ^ 2) * S + r * X + doubt g (M.C h)⁻¹ + c ≤ (1 - ((z - 1) / J) ^ 2) * S + ((z - 1) / J) ^ 2 * stays g F τ (n + 1) (M.C h)⁻¹ + ((r + 1 : ℕ) : ℝ) * X := by
          push_cast; rw [hX] at *; nlinarith
        have h16 := mul_le_mul_of_nonneg_left h15 hρ
        rw [e2]; push_cast at h16 ⊢
        nlinarith

/-- **What the priced agent loses**, in the mean by an honest belief: for any `J`, `S + K / J + J (2 c + c₀)`, times `ρ`, and `ε` an episode. -/
theorem priced_loses (Q : Fits B M top g F P₀ τ T menu ε ρ c S K N) (hσ : ∀ n, Measurable (σ n)) (hP : Priced B M g F τ T menu σ) (hc₀ : doubt g P₀ ≤ c₀) {J : ℕ} (hJ : 0 < J) {h : H} (hh : Under P₀ (M.C h)⁻¹) :
    ∫⁻ w, M.bel h w * B.lose M top σ N w h ≤ ENNReal.ofReal (N * ε + ρ * (S + K / J + J * (2 * c + c₀))) := by
  have J0 : (0 : ℝ) < J := by exact_mod_cast hJ
  refine (early Q hσ hP hc₀ hJ J le_rfl N le_rfl h hh).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  rw [sub_self, zero_div]; field_simp; ring

/-- With the best `J`: `2 √(K (2 c + c₀))`. As `K` goes with the length of the life, this is the root. -/
theorem priced_root (Q : Fits B M top g F P₀ τ T menu ε ρ c S K N) (hσ : ∀ n, Measurable (σ n)) (hP : Priced B M g F τ T menu σ) (hc₀ : doubt g P₀ ≤ c₀) (hc : 0 < 2 * c + c₀) {h : H} (hh : Under P₀ (M.C h)⁻¹) :
    ∫⁻ w, M.bel h w * B.lose M top σ N w h ≤ ENNReal.ofReal (N * ε + ρ * (S + 2 * √(K * (2 * c + c₀)) + (2 * c + c₀))) := by
  set q := 2 * c + c₀ with hq
  have hK := Q.hK
  have r0 : 0 < √(K / q) := Real.sqrt_pos.2 (by positivity)
  have hJ : 0 < ⌈√(K / q)⌉₊ := Nat.ceil_pos.2 r0
  have h1 := Nat.le_ceil √(K / q)
  have h2 := (Nat.ceil_lt_add_one r0.le).le
  refine (priced_loses Q hσ hP hc₀ hJ hh).trans (ENNReal.ofReal_le_ofReal ?_)
  have e : √(K * q) = √(K / q) * q := by
    rw [show K * q = K / q * q ^ 2 by field_simp, Real.sqrt_mul (by positivity), Real.sqrt_sq hc.le]
  have h3 : K / (⌈√(K / q)⌉₊ : ℝ) ≤ √(K * q) := by
    rw [div_le_iff₀ (r0.trans_le h1), e]
    have h4 : √(K / q) * q * √(K / q) = K := by
      rw [mul_right_comm, Real.mul_self_sqrt (by positivity)]; field_simp
    calc K = √(K / q) * q * √(K / q) := h4.symm
      _ ≤ _ := by gcongr
  have h5 : (⌈√(K / q)⌉₊ : ℝ) * q ≤ √(K * q) + q := by rw [e]; nlinarith
  have h6 := mul_le_mul_of_nonneg_left (show S + K / (⌈√(K / q)⌉₊ : ℝ) + ⌈√(K / q)⌉₊ * q ≤ S + 2 * √(K * q) + q by linarith) (by linarith [Q.hρ] : 0 ≤ ρ)
  linarith
end Agent

/-! ### It is there, and can be told from the record -/

section There
variable {k ι I H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [Finite I] [Nonempty I] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable (B : Body k U O L) (M : Mind k H Y) (g : ι → k → ℝ) (F : Matrix k k ℝ) (τ : ℝ) (T : U → O → Matrix k k ℝ) (look : I → H → U)

/-- The agent that looks at the ways `look i h`, finitely many. -/
noncomputable def agent (n : ℕ) (h : H) : U := look (LifeList.top fun i => B.worth T (price g F τ n (M.C h)⁻¹) (M.mean h) (look i h)) h

lemma price_meas (n) : Measurable fun h => price g F τ n (M.C h)⁻¹ := by
  have m1 : ∀ i : ℕ, Measurable fun h => (later F τ i (M.C h)⁻¹)⁻¹ := fun i => meas_inv (meas_matrix fun a b => (meas_entry (meas_inv M.mC) a b).add_const _)
  have m2 : ∀ i l, Measurable fun h => (later F τ i (M.C h)⁻¹)⁻¹ *ᵥ g l := fun i l => meas_mulVec (m1 i) measurable_const
  refine meas_matrix fun a b => ?_
  simp only [price, Matrix.smul_apply, Matrix.sum_apply, vecMulVec_apply, smul_eq_mul]
  exact (Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun l _ => ((measurable_pi_apply a).comp (m2 i l)).mul ((measurable_pi_apply b).comp (m2 i l))).const_mul _

theorem agent_ok (hl : ∀ i, Measurable (look i)) (hT : ∀ o, Measurable fun u => T u o) :
    (∀ n, Measurable (agent B M g F τ T look n)) ∧ Priced B M g F τ T (fun h => Set.range fun i => look i h) (agent B M g F τ T look) := by
  refine ⟨fun n => ?_, fun n h => ⟨⟨_, rfl⟩, ?_⟩⟩
  · have mw : ∀ i, Measurable fun h => B.worth T (price g F τ n (M.C h)⁻¹) (M.mean h) (look i h) := fun i => by
      have m1 : Measurable fun h => B.shows T (look i h) := meas_matrix fun a b => by
        simp only [Body.shows, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
        exact Finset.measurable_sum _ fun o _ => ((B.mp o).comp (hl i)).mul (meas_entry ((hT o).comp (hl i)) a b)
      have m2 := price_meas M g F τ n
      refine ((meas_dot (B.keys_meas.comp (hl i)) M.mmean).sub (B.mfare.comp (hl i))).add ?_
      simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply]
      exact Finset.measurable_sum _ fun a _ => Finset.measurable_sum _ fun b _ => (meas_entry m2 a b).mul (meas_entry m1 b a)
    exact LifeList.meas_at hl fun j => LifeList.meas_top mw j
  · rintro _ ⟨i, rfl⟩
    exact LifeList.top_spec (fun i => B.worth T (price g F τ n (M.C h)⁻¹) (M.mean h) (look i h)) i
end There

/-! ### What living by the mean loses -/

section Certain
variable {k ι U O : Type*} [Fintype k] [Fintype ι] [MeasurableSpace U] [Fintype O] {L : ℕ} {B : Body k U O L} {top : (k → ℝ) → ℝ}

/-- **What the way that is best by the mean loses in the world `v`** is how far the best pay lies above its own line at the mean, no more and no less. So if `top` bends by no more than `D = Σ g l (g l)'` there, it is `(v - m) · D (v - m) / 2` at most. -/
theorem certain {m : k → ℝ} {u : U} (hu : B.pay m u = top m) (v : k → ℝ) :
    top v - B.pay v u = top v - top m - B.keys u ⬝ᵥ (v - m) := by
  rw [← hu]; simp only [Body.pay, dotProduct_sub]; ring

/-- **With corners.** `W` as wide as the ways differ: `((s - s') · x)² ≤ Σ (g l · x)²` for any two sums of keys. Then it is one power of the error, not two: `√ Σ (g l · (v - m))²` at most. -/
theorem corners {g : ι → k → ℝ} (hg : ∀ u u' (x : k → ℝ), ((B.keys u - B.keys u') ⬝ᵥ x) ^ 2 ≤ ∑ l, (g l ⬝ᵥ x) ^ 2) (hup : ∀ v u, B.pay v u ≤ top v) (hat : ∀ v, ∃ u, B.pay v u = top v)
    {m : k → ℝ} {u : U} (hu : B.pay m u = top m) (v : k → ℝ) : top v - B.pay v u ≤ √(∑ l, (g l ⬝ᵥ (v - m)) ^ 2) := by
  obtain ⟨u', h'⟩ := hat v
  refine le_trans ?_ (Real.le_sqrt_of_sq_le (hg u' u (v - m)))
  have := hup m u'
  rw [← hu] at this; rw [← h']
  simp only [Body.pay, sub_dotProduct, dotProduct_sub] at this ⊢; linarith

/-- So a corner is a bend after all, of `D / a`, but for `a / 2` an episode, for any `a > 0`. This is what `Fits` asks, with `ε = a / 2`. -/
theorem corners_bend {g : ι → k → ℝ} (hg : ∀ u u' (x : k → ℝ), ((B.keys u - B.keys u') ⬝ᵥ x) ^ 2 ≤ ∑ l, (g l ⬝ᵥ x) ^ 2) (hup : ∀ v u, B.pay v u ≤ top v) (hat : ∀ v, ∃ u, B.pay v u = top v)
    {m : k → ℝ} {u : U} (hu : B.pay m u = top m) {a : ℝ} (ha : 0 < a) (v : k → ℝ) : top v ≤ B.pay v u + a / 2 + 1 * (1 / 2 * ∑ l, (((1 / √a) • g l) ⬝ᵥ (v - m)) ^ 2) := by
  have h1 := corners hg hup hat hu v
  have q0 : 0 ≤ ∑ l, (g l ⬝ᵥ (v - m)) ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  set q := ∑ l, (g l ⬝ᵥ (v - m)) ^ 2 with hq
  have e : ∑ l, (((1 / √a) • g l) ⬝ᵥ (v - m)) ^ 2 = q / a := by
    simp only [smul_dotProduct, smul_eq_mul, mul_pow, ← mul_sum, ← hq, div_pow, Real.sq_sqrt ha.le]; ring
  have h2 : √q ≤ a / 2 + 1 / 2 * (q / a) := by
    have h3 : 2 * a * √q ≤ a ^ 2 + q := by nlinarith [sq_nonneg (a - √q), Real.sq_sqrt q0]
    have e2 : a / 2 + 1 / 2 * (q / a) = (a ^ 2 + q) / (2 * a) := by field_simp
    rw [e2, le_div_iff₀ (by positivity)]; linarith
  rw [e]; linarith

/-- And no `D` will do without: two ways, `1` and `-1`. Whatever `D`, close by the corner the loss is more than error² by `D / 2`. -/
theorem corner_has_no_bend (D : ℝ) : ∃ v m : ℝ, 0 < v ∧ m < 0 ∧ D / 2 * (v - m) ^ 2 < |v| - v * (-1) := by
  have h : 0 < 1 / (|D| + 1) := by positivity
  refine ⟨_, _, h, neg_neg_of_pos h, ?_⟩
  rw [abs_of_pos h]
  have h1 : (|D| + 1) * (1 / (|D| + 1)) = 1 := by field_simp
  have h2 := le_abs_self D
  set x := 1 / (|D| + 1)
  nlinarith [mul_pos h h]
end Certain

/-! ### A round set of ways -/

section Round
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y X p₀ f : ℝ} {a N : ℕ} {q : ℕ → k → ℝ} {P₀ : Matrix k k ℝ} {J : Finset k}

/-- **A round body.** An episode has two acts that may be put anywhere, `x` paid `x · v - |x|² / 2` and chance, and `a` more with keys `q i` that come whatever is done: the way there, kicks, the rest of the gait. -/
noncomputable def round (a : ℕ) (q : ℕ → k → ℝ) : Body k ((k → ℝ) × (k → ℝ)) Unit (a + 2) where
  p _ _ := 1
  key l u _ := match l with
    | 0 => u.1
    | 1 => u.2
    | i + 2 => q i
  fare u := (u.1 ⬝ᵥ u.1 + u.2 ⬝ᵥ u.2) / 2
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey l _ := by
    match l with
    | 0 => exact measurable_fst
    | 1 => exact measurable_snd
    | i + 2 => exact measurable_const
  mfare := ((meas_dot measurable_fst measurable_fst).add (meas_dot measurable_snd measurable_snd)).div_const _

/-- What comes whatever is done. -/
def anyhow (a : ℕ) (q : ℕ → k → ℝ) : k → ℝ := ∑ i ∈ range a, q i

/-- And what that tells. -/
noncomputable def told_anyhow (Y : ℝ) (a : ℕ) (q : ℕ → k → ℝ) : Matrix k k ℝ := ∑ i ∈ range a, (Y ^ 2)⁻¹ • vecMulVec (q i) (q i)

/-- The best an episode can pay. -/
def peak (a : ℕ) (q : ℕ → k → ℝ) (v : k → ℝ) : ℝ := v ⬝ᵥ v + anyhow a q ⬝ᵥ v

lemma round_loss (v : k → ℝ) (u) : peak a q v - (round a q).pay v u = 1 / 2 * ∑ j, ((u.1 j - v j) ^ 2 + (u.2 j - v j) ^ 2) := by
  have e : (round a q).keys u = anyhow a q + u.1 + u.2 := by
    simp only [Body.keys, univ_unique, sum_singleton, round, one_smul, sum_range_succ', anyhow]; abel
  rw [Body.pay, e, peak]
  simp only [round, add_dotProduct]
  have h : ∀ x : k → ℝ, ∑ j, (x j - v j) ^ 2 = x ⬝ᵥ x - 2 * (x ⬝ᵥ v) + v ⬝ᵥ v := fun x => by
    simp only [dotProduct, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]; exact Finset.sum_congr rfl fun j _ => by ring
  rw [sum_add_distrib, h, h]; ring

lemma round_told (u o) : (round a q).told Y (a + 2) u o = told_anyhow Y a q + (Y ^ 2)⁻¹ • vecMulVec u.1 u.1 + (Y ^ 2)⁻¹ • vecMulVec u.2 u.2 := by
  simp only [Body.told, round, sum_range_succ', told_anyhow]; abel

lemma form_vec (z y : k → ℝ) : y ⬝ᵥ vecMulVec z z *ᵥ y = (z ⬝ᵥ y) ^ 2 := by
  rw [vecMulVec_mulVec]; simp only [dotProduct_smul, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op, dotProduct_comm y z]; ring

/-- The telling that is counted: what comes anyhow, and what the two acts tell by lying apart. -/
noncomputable def apart (Y : ℝ) (a : ℕ) (q : ℕ → k → ℝ) (u : (k → ℝ) × (k → ℝ)) (_ : Unit) : Matrix k k ℝ := told_anyhow Y a q + (1 / (2 * Y ^ 2)) • vecMulVec (u.1 - u.2) (u.1 - u.2)

/-- To the side by `X` in one direction, or not at all. -/
def side (X : ℝ) : Option k → k → ℝ
  | none => 0
  | some j => Pi.single j X

/-- **The ways looked at**: the mean, or one act to each side of it. -/
def sides (M : Mind k H Y) (X : ℝ) (i : Option k) (h : H) : (k → ℝ) × (k → ℝ) := (M.mean h + side X i, M.mean h - side X i)

lemma apart_is (M : Mind k H Y) (i : Option k) (h : H) (o) : apart Y a q (sides M X i h) o = told_anyhow Y a q + (2 / Y ^ 2) • vecMulVec (side X i) (side X i) := by
  have e : (sides M X i h).1 - (sides M X i h).2 = (2 : ℝ) • side X i := by simp only [sides, two_smul]; abel
  rw [apart, e, smul_vecMulVec, vecMulVec_smul, smul_smul, smul_smul]
  congr 2; ring

lemma apart_side (M : Mind k H Y) (i : Option k) (h : H) (o) (y : k → ℝ) : y ⬝ᵥ apart Y a q (sides M X i h) o *ᵥ y = y ⬝ᵥ told_anyhow Y a q *ᵥ y + 2 / Y ^ 2 * (side X i ⬝ᵥ y) ^ 2 := by
  rw [apart_is, add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul]

lemma round_shows (T : (k → ℝ) × (k → ℝ) → Unit → Matrix k k ℝ) (u) : (round a q).shows T u = T u () := by simp [Body.shows, round]

lemma anyhow_psd : (told_anyhow Y a q).PosSemidef := posSemidef_sum _ fun i _ => (by simpa using posSemidef_vecMulVec_self_star (q i) : (vecMulVec (q i) (q i)).PosSemidef).smul (by positivity)

lemma apart_psd (u o) : (apart Y a q u o).PosSemidef := anyhow_psd.add ((by simpa using posSemidef_vecMulVec_self_star (u.1 - u.2) : (vecMulVec (u.1 - u.2) (u.1 - u.2)).PosSemidef).smul (by positivity))

lemma side_dot (j : k) (y : k → ℝ) : side X (some j) ⬝ᵥ y = X * y j := by simp [side]

/-- Doubt in a direction, where the coverage is at least `r` there. -/
lemma entry_le {A : Matrix k k ℝ} (hA : A.PosDef) {r : ℝ} (hr : 0 < r) (j : k) (h : ∀ y : k → ℝ, r * y j ^ 2 ≤ y ⬝ᵥ A *ᵥ y) : A⁻¹ j j ≤ 1 / r := by
  have e : ∀ B : Matrix k k ℝ, B j j = Pi.single j 1 ⬝ᵥ B *ᵥ Pi.single j 1 := fun B => by simp
  have h1 := inv_form_eq hA (Pi.single j 1)
  have h2 := h (A⁻¹ *ᵥ Pi.single j 1)
  have e2 : (A⁻¹ *ᵥ Pi.single j 1) j = A⁻¹ j j := by simp
  rw [← e] at h1
  rw [e2] at h2
  rw [le_div_iff₀ hr]
  nlinarith [sq_nonneg (r * A⁻¹ j j - 1)]

/-- `√2` along each axis: the bend of `peak`. -/
noncomputable def axes (l : k) : k → ℝ := Pi.single l √2

lemma axes_doubt (P : Matrix k k ℝ) : doubt axes P = ∑ j, P⁻¹ j j := by
  have h2 : √2 * √2 = (2 : ℝ) := Real.mul_self_sqrt (by norm_num)
  simp only [doubt, axes, mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [mulVec_single, single_dotProduct, Pi.smul_apply, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op, col_apply]
  linear_combination P⁻¹ j j / 2 * h2

lemma axes_bend (v m : k → ℝ) : 1 / 2 * ∑ l, (axes l ⬝ᵥ (v - m)) ^ 2 = ∑ j, (v j - m j) ^ 2 := by
  have h2 : √2 ^ 2 = (2 : ℝ) := Real.sq_sqrt (by norm_num)
  simp only [axes, single_dotProduct, mul_pow, h2, mul_sum, Pi.sub_apply]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- What a stray to the side of `j` is asked for: the squares of the doubt in `j`, over all episodes left. -/
lemma side_asks {F P : Matrix k k ℝ} (n : ℕ) (j : k) :
    1 / 2 * ∑ i ∈ range n, ((later F 2 i P)⁻¹ j j) ^ 2 ≤ Pi.single j 1 ⬝ᵥ price axes F 2 n P *ᵥ Pi.single j 1 := by
  rw [← price_key, price_asks]
  simp only [form_vec]
  have h2 : √2 ^ 2 = (2 : ℝ) := Real.sq_sqrt (by norm_num)
  have h : ∀ i, 2 * ((later F 2 i P)⁻¹ j j) ^ 2 ≤ ∑ l, (Pi.single j 1 ⬝ᵥ (later F 2 i P)⁻¹ *ᵥ axes l) ^ 2 := fun i => by
    refine le_trans (le_of_eq ?_) (single_le_sum (f := fun l => (Pi.single j 1 ⬝ᵥ (later F 2 i P)⁻¹ *ᵥ axes l) ^ 2) (fun l _ => sq_nonneg _) (mem_univ j))
    simp [axes, mul_pow, h2]
  calc _ = 1 / (2 * 2) * ∑ i ∈ range n, 2 * ((later F 2 i P)⁻¹ j j) ^ 2 := by rw [← mul_sum]; ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => h i) (by norm_num)

/-- What isn't worth asking for, as it comes anyhow: a log. -/
noncomputable def comes (J : Finset k) (p₀ f : ℝ) (N : ℕ) : ℝ := (Jᶜ.card : ℝ) * ∑ i ∈ range N, 1 / (p₀ + i / 2 * f)

/-- What a stray to one side is asked for, in the round body. -/
lemma side_price (M : Mind k H Y) (hY : 0 < Y) (j : k) (h : H) (n : ℕ) : X ^ 2 / Y ^ 2 * ∑ i ∈ range n, ((later (told_anyhow Y a q) 2 i (M.C h)⁻¹)⁻¹ j j) ^ 2 ≤
    (price axes (told_anyhow Y a q) 2 n (M.C h)⁻¹ * (round a q).shows (apart Y a q) (sides M X (some j) h)).trace := by
  have p0 := (M.pos h).inv
  set P := (M.C h)⁻¹
  set F := told_anyhow Y a q with hF
  have h7 := side_asks (P := P) (F := F) n j
  have h8 := asks_nonneg (g := axes) (F := F) (P := P) (by norm_num : (0 : ℝ) < 2) (anyhow_psd (Y := Y) (a := a) (q := q)) n
  have e2 : side X (some j) = X • Pi.single j (1 : ℝ) := by
    ext l; simp only [side, Pi.smul_apply, Pi.single_apply, smul_eq_mul]; split_ifs <;> ring
  rw [round_shows, apart_is, mul_add, trace_add, ← hF, mul_smul_comm, trace_smul, price_key, e2]
  simp only [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]
  have h9 := mul_le_mul_of_nonneg_left h7 (by positivity : 0 ≤ 2 * X ^ 2 / Y ^ 2)
  have e4 : X ^ 2 / Y ^ 2 * ∑ i ∈ range n, ((later F 2 i P)⁻¹ j j) ^ 2 = 2 * X ^ 2 / Y ^ 2 * (1 / 2 * ∑ i ∈ range n, ((later F 2 i P)⁻¹ j j) ^ 2) := by ring
  have e3 : 2 / Y ^ 2 * (X * (X * (Pi.single j 1 ⬝ᵥ price axes F 2 n P *ᵥ Pi.single j 1))) = 2 * X ^ 2 / Y ^ 2 * (Pi.single j 1 ⬝ᵥ price axes F 2 n P *ᵥ Pi.single j 1) := by ring
  rw [e3, e4]; linarith

lemma round_asks (M : Mind k H Y) (hY : 0 < Y) (hX : 0 < X) (hJ : J.Nonempty) (hp : 0 < p₀) (hf : 0 ≤ f)
    (hp₀ : ∀ y : k → ℝ, p₀ * (y ⬝ᵥ y) ≤ y ⬝ᵥ P₀ *ᵥ y) (hs : ∀ y : k → ℝ, f * ∑ j ∈ Jᶜ, y j ^ 2 ≤ y ⬝ᵥ told_anyhow Y a q *ᵥ y) (h : H) (hh : Under P₀ (M.C h)⁻¹) (n) (hn : n < N) :
    ∃ u ∈ Set.range fun i => sides M X i h, max (stays axes (told_anyhow Y a q) 2 n (M.C h)⁻¹ - comes J p₀ f N) 0 ^ 2 ≤ J.card ^ 2 * Y ^ 2 * N / X ^ 2 * (price axes (told_anyhow Y a q) 2 n (M.C h)⁻¹ * (round a q).shows (apart Y a q) u).trace := by
  set P := (M.C h)⁻¹ with hP
  set F := told_anyhow Y a q with hF
  have p0 : P.PosDef := (M.pos h).inv
  have hi := fun i => later_pos p0 (anyhow_psd (Y := Y) (a := a) (q := q)) (by norm_num : (0 : ℝ) < 2) i
  set r : k → ℕ → ℝ := fun j i => (later F 2 i P)⁻¹ j j with hr
  have hrn : ∀ j i, 0 ≤ r j i := fun j i => by have := form_nonneg (hi i).inv (Pi.single j 1); simpa using this
  have h1 : stays axes F 2 n P = ∑ j ∈ J, ∑ i ∈ range n, r j i + ∑ j ∈ Jᶜ, ∑ i ∈ range n, r j i := by
    rw [sum_add_sum_compl, sum_comm]; exact Finset.sum_congr rfl fun i _ => axes_doubt _
  have h2 : ∑ j ∈ Jᶜ, ∑ i ∈ range n, r j i ≤ comes J p₀ f N := by
    rw [comes, ← nsmul_eq_mul]
    refine sum_le_card_nsmul _ _ _ fun j hj => ?_
    refine (sum_le_sum fun i _ => entry_le (hi i) (r := p₀ + i / 2 * f) (by positivity) j fun y => ?_).trans (sum_le_sum_of_subset_of_nonneg (range_mono hn.le) fun i _ _ => by positivity)
    have h3 := hh y; have h4 := hp₀ y; have h5 := hs y
    have h6 : y j ^ 2 ≤ y ⬝ᵥ y := by
      simp only [dotProduct]; exact le_trans (le_of_eq (sq _)) (single_le_sum (f := fun l => y l * y l) (fun l _ => mul_self_nonneg _) (mem_univ j))
    have h7 : y j ^ 2 ≤ ∑ l ∈ Jᶜ, y l ^ 2 := single_le_sum (f := fun l => y l ^ 2) (fun l _ => sq_nonneg _) hj
    simp only [later, add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul]
    have h8 := mul_le_mul_of_nonneg_left h6 hp.le
    have h9 : (i : ℝ) / 2 * (f * y j ^ 2) ≤ (i : ℝ) / 2 * (y ⬝ᵥ F *ᵥ y) := mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_left h7 hf).trans h5) (by positivity)
    linarith
  obtain ⟨j, hj, hmax⟩ := exists_max_image J (fun j => ∑ i ∈ range n, r j i) hJ
  have h3 : ∑ j ∈ J, ∑ i ∈ range n, r j i ≤ J.card * ∑ i ∈ range n, r j i := by
    rw [← nsmul_eq_mul]; exact sum_le_card_nsmul _ _ _ hmax
  have h4 : (∑ i ∈ range n, r j i) ^ 2 ≤ n * ∑ i ∈ range n, r j i ^ 2 := by simpa using sum_mul_sq_le_sq_mul_sq (range n) (fun _ => (1 : ℝ)) (r j)
  have h5 : max (stays axes F 2 n P - comes J p₀ f N) 0 ≤ J.card * ∑ i ∈ range n, r j i := max_le (by linarith) (mul_nonneg (by positivity) (sum_nonneg fun i _ => hrn j i))
  refine ⟨_, ⟨some j, rfl⟩, ?_⟩
  have h6 := side_price (a := a) (q := q) (X := X) M hY j h n
  have r0 : 0 ≤ ∑ i ∈ range n, r j i ^ 2 := sum_nonneg fun i _ => sq_nonneg _
  have hnN : (n : ℝ) ≤ N := by exact_mod_cast hn.le
  calc _ ≤ (J.card * ∑ i ∈ range n, r j i) ^ 2 := pow_le_pow_left₀ (le_max_right _ _) h5 2
    _ ≤ J.card ^ 2 * (N * ∑ i ∈ range n, r j i ^ 2) := by rw [mul_pow]; exact mul_le_mul_of_nonneg_left (h4.trans (mul_le_mul_of_nonneg_right hnN r0)) (by positivity)
    _ = J.card ^ 2 * Y ^ 2 * N / X ^ 2 * (X ^ 2 / Y ^ 2 * ∑ i ∈ range n, r j i ^ 2) := by field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left h6 (by positivity)

/-- The round body is as asked. `J`: what living doesn't show. `f`: what it shows of the rest, at the least. -/
lemma round_fits (M : Mind k H Y) (hY : 0 < Y) (hX : 0 < X) (hN : 0 < N) (hJ : J.Nonempty) (hp : 0 < p₀) (hf : 0 ≤ f) (hP₀ : P₀.PosDef)
    (hp₀ : ∀ y : k → ℝ, p₀ * (y ⬝ᵥ y) ≤ y ⬝ᵥ P₀ *ᵥ y) (hw : ∀ (j : k) (y : k → ℝ), y ⬝ᵥ told_anyhow Y a q *ᵥ y + 2 * X ^ 2 / Y ^ 2 * y j ^ 2 ≤ y ⬝ᵥ P₀ *ᵥ y)
    (hs : ∀ y : k → ℝ, f * ∑ j ∈ Jᶜ, y j ^ 2 ≤ y ⬝ᵥ told_anyhow Y a q *ᵥ y) :
    Fits (round a q) M (peak a q) axes (told_anyhow Y a q) P₀ 2 (apart Y a q) (fun h => Set.range fun i => sides M X i h) 0 1 (X ^ 2) (comes J p₀ f N) (J.card ^ 2 * Y ^ 2 * N / X ^ 2) N where
  hY := hY
  hτ := by norm_num
  hρ := le_rfl
  hε := le_rfl
  hS := mul_nonneg (by positivity) (sum_nonneg fun i _ => by positivity)
  hK := by have := hJ.card_pos; positivity
  hP₀ := hP₀
  mtop := (meas_dot measurable_id measurable_id).add (meas_dot measurable_const measurable_id)
  up v u := by
    have := round_loss (a := a) (q := q) v u
    have h : 0 ≤ ∑ j, ((u.1 j - v j) ^ 2 + (u.2 j - v j) ^ 2) := sum_nonneg fun _ _ => by positivity
    linarith
  best h := by
    have e : sides M X none h = (M.mean h, M.mean h) := by simp [sides, side]
    refine ⟨_, ⟨none, rfl⟩, ?_, fun v => ?_, fun y => ?_⟩
    · have := round_loss (a := a) (q := q) (M.mean h) (sides M X none h)
      beta_reduce
      rw [e] at this ⊢; simp only [sub_self] at this; norm_num at this; linarith
    · have := round_loss (a := a) (q := q) v (sides M X none h)
      beta_reduce
      rw [e] at this ⊢
      rw [axes_bend]
      have e2 : ∑ j, (v j - M.mean h j) ^ 2 = 1 / 2 * ∑ j, ((M.mean h j - v j) ^ 2 + (M.mean h j - v j) ^ 2) := by
        rw [mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
      linarith
    · rw [round_shows, apart_side]; exact le_add_of_nonneg_right (by positivity)
  hF := anyhow_psd
  hT := apart_psd
  counted h u hu o y := by
    rw [round_told, apart]
    simp only [add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul, sub_dotProduct]
    have h0 : 0 < (Y ^ 2)⁻¹ := by positivity
    have e : 1 / (2 * Y ^ 2) = (Y ^ 2)⁻¹ / 2 := by field_simp
    rw [e]; nlinarith [mul_nonneg h0.le (sq_nonneg (u.1 ⬝ᵥ y + u.2 ⬝ᵥ y))]
  warm h u hu o y := by
    obtain ⟨i, rfl⟩ := hu
    rw [apart_side]
    cases i with
    | none =>
      obtain ⟨j, -⟩ := hJ
      have h1 := hw j y
      have h2 : 0 ≤ 2 * X ^ 2 / Y ^ 2 * y j ^ 2 := by positivity
      simp only [side, zero_dotProduct]; linarith
    | some j => rw [side_dot]; have h1 := hw j y
                have e : 2 / Y ^ 2 * (X * y j) ^ 2 = 2 * X ^ 2 / Y ^ 2 * y j ^ 2 := by ring
                linarith
  near h u hu := by
    obtain ⟨i, rfl⟩ := hu
    rw [round_loss]
    cases i with
    | none => simp [sides, side]; positivity
    | some j =>
      have e : ∑ l, (((sides M X (some j) h).1 l - M.mean h l) ^ 2 + ((sides M X (some j) h).2 l - M.mean h l) ^ 2) = 2 * X ^ 2 := by
        rw [Finset.sum_eq_single j (fun l _ hl => by simp [sides, side, hl]) (by simp)]
        simp [sides, side]; ring
      rw [e]; linarith
  asks h hh n hn := round_asks M hY hX hJ hp hf hp₀ hs h hh n hn

/-- The agent there: by its mean, or one act to each side of it where the price is worth `X²`. -/
noncomputable def sider (M : Mind k H Y) (X : ℝ) (a : ℕ) (q : ℕ → k → ℝ) : ℕ → H → (k → ℝ) × (k → ℝ) := agent (round a q) M axes (told_anyhow Y a q) 2 (apart Y a q) (sides M X)

/-- **What it loses, for every number of directions living doesn't show**: `2 √3 · |J| Y √N`, a log for the rest, and `3 X²`. -/
theorem round_loses (M : Mind k H Y) (hY : 0 < Y) (hX : 0 < X) (hN : 0 < N) (hJ : J.Nonempty) (hp : 0 < p₀) (hf : 0 ≤ f) (hP₀ : P₀.PosDef)
    (hp₀ : ∀ y : k → ℝ, p₀ * (y ⬝ᵥ y) ≤ y ⬝ᵥ P₀ *ᵥ y) (hw : ∀ (j : k) (y : k → ℝ), y ⬝ᵥ told_anyhow Y a q *ᵥ y + 2 * X ^ 2 / Y ^ 2 * y j ^ 2 ≤ y ⬝ᵥ P₀ *ᵥ y)
    (hs : ∀ y : k → ℝ, f * ∑ j ∈ Jᶜ, y j ^ 2 ≤ y ⬝ᵥ told_anyhow Y a q *ᵥ y) (ht : ∑ j, P₀⁻¹ j j ≤ X ^ 2) {h : H} (hh : Under P₀ (M.C h)⁻¹) :
    ∫⁻ w, M.bel h w * (round a q).lose M (peak a q) (sider M X a q) N w h ≤ ENNReal.ofReal (2 * √3 * (J.card * Y * √N) + 3 * X ^ 2 + comes J p₀ f N) := by
  have ms : ∀ i : Option k, Measurable (sides M X i) := fun i => by
    have h1 : Measurable fun h => M.mean h + side X i := Measurable.of_eval fun j => ((measurable_pi_apply j).comp M.mmean).add_const _
    have h2 : Measurable fun h => M.mean h - side X i := Measurable.of_eval fun j => ((measurable_pi_apply j).comp M.mmean).sub_const _
    exact h1.prodMk h2
  have mT : ∀ o, Measurable fun u : (k → ℝ) × (k → ℝ) => apart Y a q u o := fun o => meas_matrix fun i j => by
    simp only [apart, Matrix.add_apply, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul, Pi.sub_apply]
    have h1 : ∀ i, Measurable fun u : (k → ℝ) × (k → ℝ) => u.1 i - u.2 i := fun i => ((measurable_pi_apply i).comp measurable_fst).sub ((measurable_pi_apply i).comp measurable_snd)
    exact (((h1 i).mul (h1 j)).const_mul _).const_add _
  obtain ⟨h1, h2⟩ := agent_ok (round a q) M axes (told_anyhow Y a q) 2 (apart Y a q) (sides M X) ms mT
  refine (priced_root (round_fits M hY hX hN hJ hp hf hP₀ hp₀ hw hs) h1 h2 (c₀ := X ^ 2) (by rw [axes_doubt]; exact ht) (by positivity) hh).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  have e : (J.card : ℝ) ^ 2 * Y ^ 2 * N / X ^ 2 * (2 * X ^ 2 + X ^ 2) = (J.card * Y) ^ 2 * (3 * N) := by field_simp; ring
  rw [e, Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity), Real.sqrt_mul (by norm_num)]; ring
end Round

/-! ### What no agent gets below, there -/

section Floor
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y A : ℝ} {a N : ℕ} {q : ℕ → k → ℝ} {J : Finset k} {σ : ℕ → H → (k → ℝ) × (k → ℝ)}

/-- What is known in the directions `J`. -/
noncomputable def known (M : Mind k H Y) (J : Finset k) (h : H) : ℝ := ∑ j ∈ J, (M.C h)⁻¹ j j

/-- How far the two acts lie from the best place, in the directions `J`. -/
def off (J : Finset k) (u : (k → ℝ) × (k → ℝ)) (w : k → ℝ) : ℝ := ∑ j ∈ J, ((w j - u.1 j) ^ 2 + (w j - u.2 j) ^ 2)

/-- Being off costs at least what is open. -/
lemma off_costs (M : Mind k H Y) (hY : 0 < Y) (hA : 0 < A) (h : H) (u) :
    ENNReal.ofReal (4 * J.card / A) ≤ ∫⁻ w, M.bel h w * ENNReal.ofReal (off J u w + 2 * known M J h / A ^ 2) := by
  have hC : (M.C h).PosDef := M.pos h
  have hd := (Matrix.isUnit_iff_isUnit_det _).1 hC.isUnit
  have one : ∀ (j : k) (b : ℝ), ∫⁻ w, M.bel h w * ENNReal.ofReal ((w j - b) ^ 2) = ENNReal.ofReal ((M.mean h j - b) ^ 2 + M.C h j j) := fun j b => by
    have := M.square hY h (Pi.single j 1) b; simpa using this
  have cj : ∀ j, 0 ≤ M.C h j j := fun j => by have := form_nonneg hC (Pi.single j 1); simpa using this
  have pj : ∀ j, 0 ≤ (M.C h)⁻¹ j j := fun j => by have := form_nonneg hC.inv (Pi.single j 1); simpa using this
  have low : ∀ j, 2 / A - (M.C h)⁻¹ j j / A ^ 2 ≤ M.C h j j := fun j => by
    have h1 := inv_form_ge hC.inv (Pi.single j 1) ((1 / A) • Pi.single j 1)
    rw [nonsing_inv_nonsing_inv _ hd] at h1
    simp only [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul] at h1
    have e : ∀ B : Matrix k k ℝ, Pi.single j 1 ⬝ᵥ B *ᵥ Pi.single j 1 = B j j := fun B => by simp
    rw [e, e] at h1
    have e2 : (Pi.single j 1 : k → ℝ) ⬝ᵥ Pi.single j 1 = 1 := by simp
    rw [e2] at h1
    refine le_trans (le_of_eq ?_) h1; field_simp
  have mq : ∀ (j : k) (b : ℝ), Measurable fun w : k → ℝ => M.bel h w * ENNReal.ofReal ((w j - b) ^ 2) := fun j b => by
    have m1 : Measurable fun w : k → ℝ => (w j - b) ^ 2 := by fun_prop
    exact (M.bel_meas h).mul m1.ennreal_ofReal
  have e : ∀ w, M.bel h w * ENNReal.ofReal (off J u w + 2 * known M J h / A ^ 2) = ∑ j ∈ J, (M.bel h w * ENNReal.ofReal ((w j - u.1 j) ^ 2) + M.bel h w * ENNReal.ofReal ((w j - u.2 j) ^ 2)) + M.bel h w * ENNReal.ofReal (2 * known M J h / A ^ 2) := fun w => by
    have k0 : 0 ≤ known M J h := sum_nonneg fun j _ => pj j
    have o0 : 0 ≤ off J u w := sum_nonneg fun j _ => by positivity
    rw [ENNReal.ofReal_add o0 (by positivity), off, ENNReal.ofReal_sum_of_nonneg fun j _ => by positivity, mul_add, mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by rw [ENNReal.ofReal_add (sq_nonneg _) (sq_nonneg _), mul_add]
  simp only [e]
  have mq2 : ∀ j : k, Measurable fun w : k → ℝ => M.bel h w * ENNReal.ofReal ((w j - u.1 j) ^ 2) + M.bel h w * ENNReal.ofReal ((w j - u.2 j) ^ 2) := fun j => (mq j _).add (mq j _)
  have k0 : 0 ≤ known M J h := sum_nonneg fun j _ => pj j
  rw [lintegral_add_right _ ((M.bel_meas h).mul_const _), lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul, lintegral_finsetSum _ fun j _ => mq2 j]
  have e3 : ∀ j, ∫⁻ w, (M.bel h w * ENNReal.ofReal ((w j - u.1 j) ^ 2) + M.bel h w * ENNReal.ofReal ((w j - u.2 j) ^ 2)) = ENNReal.ofReal ((M.mean h j - u.1 j) ^ 2 + M.C h j j + ((M.mean h j - u.2 j) ^ 2 + M.C h j j)) := fun j => by
    rw [lintegral_add_left (mq j _), one, one, ← ENNReal.ofReal_add (add_nonneg (sq_nonneg _) (cj j)) (add_nonneg (sq_nonneg _) (cj j))]
  simp only [e3]
  rw [← ENNReal.ofReal_sum_of_nonneg fun j _ => add_nonneg (add_nonneg (sq_nonneg _) (cj j)) (add_nonneg (sq_nonneg _) (cj j)), ← ENNReal.ofReal_add (sum_nonneg fun j _ => add_nonneg (add_nonneg (sq_nonneg _) (cj j)) (add_nonneg (sq_nonneg _) (cj j))) (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have h2 : ∑ j ∈ J, (4 / A - 2 * (M.C h)⁻¹ j j / A ^ 2) ≤ ∑ j ∈ J, ((M.mean h j - u.1 j) ^ 2 + M.C h j j + ((M.mean h j - u.2 j) ^ 2 + M.C h j j)) := sum_le_sum fun j _ => by
    have h3 := low j
    have e4 : 4 / A - 2 * (M.C h)⁻¹ j j / A ^ 2 = 2 * (2 / A - (M.C h)⁻¹ j j / A ^ 2) := by ring
    rw [e4]; linarith [sq_nonneg (M.mean h j - u.1 j), sq_nonneg (M.mean h j - u.2 j)]
  rw [sum_sub_distrib, sum_const, nsmul_eq_mul, ← sum_div, ← mul_sum] at h2
  rw [known]
  have e5 : 4 * (J.card : ℝ) / A = J.card * (4 / A) := by ring
  rw [e5]; linarith

/-- A life off the best place, against what it is told by being off: any agent at all, on its record. -/
lemma owed (M : Mind k H Y) (hY : 0 < Y) (hA : 0 < A) (hq : ∀ i < a, ∀ j ∈ J, q i j = 0) (hσ : ∀ n, Measurable (σ n)) (n) (hn : n ≤ N) : ∀ h,
    ENNReal.ofReal (4 * n * J.card / A) ≤ ∫⁻ w, M.bel h w * (ENNReal.ofReal (2 * (1 + 4 * N / (Y ^ 2 * A ^ 2))) * (round a q).lose M (peak a q) σ n w h + ENNReal.ofReal (2 * n * known M J h / A ^ 2 + 4 * n ^ 2 / (Y ^ 2 * A ^ 2) * ∑ j ∈ J, w j ^ 2)) := by
  have mt : Measurable (peak a q) := (meas_dot measurable_id measurable_id).add (meas_dot measurable_const measurable_id)
  induction n with
  | zero => intro h; simp
  | succ n ih =>
    intro h
    have hn' : (n : ℝ) ≤ N := by exact_mod_cast (by omega : n ≤ N)
    set μ := ENNReal.ofReal (2 * (1 + 4 * N / (Y ^ 2 * A ^ 2))) with hμ
    set u := σ n h with hu
    set t := ∑ j ∈ J, (u.1 j ^ 2 + u.2 j ^ 2) with ht
    set c : (k → ℝ) → ℝ≥0∞ := fun w => ENNReal.ofReal (2 * n * (known M J h + t / Y ^ 2) / A ^ 2 + 4 * n ^ 2 / (Y ^ 2 * A ^ 2) * ∑ j ∈ J, w j ^ 2) with hc
    have k0 : 0 ≤ known M J h := sum_nonneg fun j _ => by have := form_nonneg (M.pos h).inv (Pi.single j 1); simpa using this
    have t0 : 0 ≤ t := sum_nonneg fun j _ => by positivity
    have ml := (round a q).lose_meas M mt hσ n
    have mc : Measurable c := ((Measurable.const_mul (Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).pow_const 2) _).const_add _).ennreal_ofReal
    have hk : ∀ h', (M.C h')⁻¹ = (M.C h)⁻¹ + (round a q).told Y (a + 2) u () → known M J h' = known M J h + t / Y ^ 2 := fun h' e => by
      have h0 : ∀ j ∈ J, told_anyhow Y a q j j = 0 := fun j hj => by
        simp only [told_anyhow, Matrix.sum_apply, Matrix.smul_apply, vecMulVec_apply]
        exact Finset.sum_eq_zero fun i hi => by rw [hq i (mem_range.1 hi) j hj]; simp
      rw [known, known, ht, sum_div, ← sum_add_distrib, e, round_told]
      refine Finset.sum_congr rfl fun j hj => ?_
      simp only [Matrix.add_apply, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul, h0 j hj]; field_simp; ring
    have s1 : ENNReal.ofReal (4 * n * J.card / A) ≤ ∫⁻ w, M.bel h w * (μ * (round a q).tell M ((round a q).lose M (peak a q) σ n) u () (a + 2) w h + c w) := by
      have mG : Measurable fun p : (k → ℝ) × H => μ * (round a q).lose M (peak a q) σ n p.1 p.2 := ml.const_mul _
      have := (round a q).onward_ge M hY (f := fun w h => μ * (round a q).lose M (peak a q) σ n w h + c w) (mG.add (mc.comp measurable_fst)) u () (b := ENNReal.ofReal (4 * n * J.card / A)) (a + 2) h fun h' e => by
        have := ih (by omega) h'; rwa [hk h' e] at this
      refine this.trans (le_of_eq (lintegral_congr fun w => ?_))
      rw [(round a q).tell_add M hY (f := fun w h => μ * (round a q).lose M (peak a q) σ n w h), (round a q).tell_mul M ml]
    have s2 := off_costs (J := J) M hY hA h u
    have mB : Measurable fun w : k → ℝ => M.bel h w * ENNReal.ofReal (off J u w + 2 * known M J h / A ^ 2) :=
      (M.bel_meas h).mul ((Finset.measurable_sum _ fun j _ => (((measurable_pi_apply j).sub_const _).pow_const 2).add (((measurable_pi_apply j).sub_const _).pow_const 2) : Measurable (off J u)).add_const _).ennreal_ofReal
    have e : (4 : ℝ) * (n + 1 : ℕ) * J.card / A = 4 * n * J.card / A + 4 * J.card / A := by push_cast; ring
    rw [e, ENNReal.ofReal_add (by positivity) (by positivity)]
    refine (add_le_add s1 s2).trans ?_
    rw [← lintegral_add_right _ mB]
    refine lintegral_mono fun w => ?_
    rw [← mul_add]
    refine mul_le_mul_right ?_ _
    have hl : (round a q).lose M (peak a q) σ (n + 1) w h = ENNReal.ofReal (1 / 2 * ∑ j, ((u.1 j - w j) ^ 2 + (u.2 j - w j) ^ 2)) + (round a q).tell M ((round a q).lose M (peak a q) σ n) u () (a + 2) w h := by
      rw [Body.lose, round_loss]; simp [round, ← hu]
    rw [hl, mul_add, add_right_comm (μ * ENNReal.ofReal _), add_comm (μ * _) (c w), add_right_comm]
    refine add_le_add ?_ le_rfl
    rw [hμ, hc, ← ENNReal.ofReal_mul (by positivity)]
    have w0 : 0 ≤ ∑ j ∈ J, w j ^ 2 := sum_nonneg fun j _ => sq_nonneg _
    have o0 : 0 ≤ off J u w := sum_nonneg fun j _ => by positivity
    have s0 : 0 ≤ ∑ j, ((u.1 j - w j) ^ 2 + (u.2 j - w j) ^ 2) := sum_nonneg fun j _ => by positivity
    rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    have f1 : off J u w ≤ ∑ j, ((u.1 j - w j) ^ 2 + (u.2 j - w j) ^ 2) := by
      refine le_trans (le_of_eq ?_) (sum_le_sum_of_subset_of_nonneg (subset_univ J) fun j _ _ => by positivity)
      exact Finset.sum_congr rfl fun j _ => by ring
    have f2 : t ≤ 2 * off J u w + 4 * ∑ j ∈ J, w j ^ 2 := by
      rw [ht, off, mul_sum, mul_sum, ← sum_add_distrib]
      exact sum_le_sum fun j _ => by nlinarith [sq_nonneg (w j - u.1 j - w j), sq_nonneg (2 * w j - u.1 j), sq_nonneg (2 * w j - u.2 j)]
    set r := 1 / (Y ^ 2 * A ^ 2) with hr
    have r0 : 0 < r := by positivity
    have g1 : 2 * n * (known M J h + t / Y ^ 2) / A ^ 2 = 2 * n * known M J h / A ^ 2 + 2 * n * r * t := by rw [hr]; field_simp
    have g2 : 4 * (n : ℝ) ^ 2 / (Y ^ 2 * A ^ 2) = 4 * n ^ 2 * r := by rw [hr]; ring
    have g3 : 4 * ((n + 1 : ℕ) : ℝ) ^ 2 / (Y ^ 2 * A ^ 2) = 4 * (n + 1) ^ 2 * r := by rw [hr]; push_cast; ring
    have g4 : 4 * (N : ℝ) / (Y ^ 2 * A ^ 2) = 4 * N * r := by rw [hr]; ring
    have g5 : 2 * ((n + 1 : ℕ) : ℝ) * known M J h / A ^ 2 = 2 * n * known M J h / A ^ 2 + 2 * known M J h / A ^ 2 := by push_cast; ring
    rw [g1, g2, g3, g4, g5]
    have h1 := mul_le_mul_of_nonneg_left f2 (by positivity : 0 ≤ 2 * n * r)
    have h2 := mul_le_mul_of_nonneg_left f1 (by positivity : 0 ≤ 1 + 4 * N * r)
    have h3 : 4 * n * r * off J u w ≤ 4 * N * r * off J u w := by gcongr
    nlinarith [mul_nonneg r0.le w0, mul_nonneg (Nat.cast_nonneg (α := ℝ) n) (mul_nonneg r0.le w0)]

/-- **No agent loses less than `|J| Y √N / 4`**, where `J` is not shown by what comes anyhow, and the belief at the start is as wide there as `Y / √N` and no better. -/
theorem any_loses (M : Mind k H Y) (hY : 0 < Y) (hN : 0 < N) (hq : ∀ i < a, ∀ j ∈ J, q i j = 0) (hσ : ∀ n, Measurable (σ n)) {h : H}
    (hk : ∀ j ∈ J, (M.C h)⁻¹ j j ≤ √N / Y) (hv : ∀ j ∈ J, M.mean h j ^ 2 + M.C h j j ≤ Y / √N) :
    ENNReal.ofReal (J.card * Y * √N / 4) ≤ ∫⁻ w, M.bel h w * (round a q).lose M (peak a q) σ N w h := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have s0 : 0 < √(N : ℝ) := Real.sqrt_pos.2 hN'
  have ss : √(N : ℝ) * √N = N := Real.mul_self_sqrt hN'.le
  have mt : Measurable (peak a q) := (meas_dot measurable_id measurable_id).add (meas_dot measurable_const measurable_id)
  set A := 4 * √(N : ℝ) / Y with hA
  have A0 : 0 < A := by positivity
  have hYA : Y ^ 2 * A ^ 2 = 16 * N := by rw [hA, div_pow, mul_pow, Real.sq_sqrt hN'.le]; field_simp; norm_num
  have h1 := owed (N := N) M hY A0 hq hσ N le_rfl h
  rw [hYA] at h1
  have e1 : 2 * (1 + 4 * (N : ℝ) / (16 * N)) = 5 / 2 := by field_simp; norm_num
  rw [e1] at h1
  have ml : Measurable fun w => (round a q).lose M (peak a q) σ N w h := ((round a q).lose_meas M mt hσ N).comp (measurable_id.prodMk measurable_const)
  have k0 : 0 ≤ known M J h := sum_nonneg fun j _ => by have := form_nonneg (M.pos h).inv (Pi.single j 1); simpa using this
  have c0 : ∀ j, 0 ≤ M.C h j j := fun j => by have := form_nonneg (M.pos h) (Pi.single j 1); simpa using this
  have hW : ∫⁻ w, M.bel h w * ENNReal.ofReal (∑ j ∈ J, w j ^ 2) ≤ ENNReal.ofReal (J.card * (Y / √N)) := by
    have one : ∀ j : k, ∫⁻ w, M.bel h w * ENNReal.ofReal (w j ^ 2) = ENNReal.ofReal (M.mean h j ^ 2 + M.C h j j) := fun j => by
      have := M.square hY h (Pi.single j 1) 0; simpa using this
    have e : ∀ w : k → ℝ, M.bel h w * ENNReal.ofReal (∑ j ∈ J, w j ^ 2) = ∑ j ∈ J, M.bel h w * ENNReal.ofReal (w j ^ 2) := fun w => by
      rw [ENNReal.ofReal_sum_of_nonneg fun j _ => sq_nonneg _, mul_sum]
    have mj : ∀ j : k, Measurable fun w : k → ℝ => M.bel h w * ENNReal.ofReal (w j ^ 2) := fun j => (M.bel_meas h).mul ((measurable_pi_apply j).pow_const 2).ennreal_ofReal
    simp only [e]
    rw [lintegral_finsetSum _ fun j _ => mj j]
    simp only [one]
    rw [← ENNReal.ofReal_sum_of_nonneg fun j _ => add_nonneg (sq_nonneg _) (c0 j), ← nsmul_eq_mul]
    exact ENNReal.ofReal_le_ofReal (sum_le_card_nsmul _ _ _ hv)
  have hK : known M J h ≤ J.card * (√N / Y) := by rw [known, ← nsmul_eq_mul]; exact sum_le_card_nsmul _ _ _ hk
  have mW : Measurable fun w : k → ℝ => M.bel h w * ENNReal.ofReal (∑ j ∈ J, w j ^ 2) := (M.bel_meas h).mul (Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).pow_const 2).ennreal_ofReal
  have e2 : ∀ w : k → ℝ, M.bel h w * (ENNReal.ofReal (5 / 2) * (round a q).lose M (peak a q) σ N w h + ENNReal.ofReal (2 * N * known M J h / A ^ 2 + 4 * (N : ℝ) ^ 2 / (16 * N) * ∑ j ∈ J, w j ^ 2)) =
      ENNReal.ofReal (5 / 2) * (M.bel h w * (round a q).lose M (peak a q) σ N w h) + (M.bel h w * ENNReal.ofReal (2 * N * known M J h / A ^ 2) + ENNReal.ofReal (N / 4) * (M.bel h w * ENNReal.ofReal (∑ j ∈ J, w j ^ 2))) := fun w => by
    have w0 : 0 ≤ ∑ j ∈ J, w j ^ 2 := sum_nonneg fun j _ => sq_nonneg _
    have e3 : 4 * (N : ℝ) ^ 2 / (16 * N) = N / 4 := by field_simp; norm_num
    rw [e3, ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_mul (by positivity : 0 ≤ (N : ℝ) / 4)]; ring
  simp only [e2] at h1
  have m2 : Measurable fun w : k → ℝ => M.bel h w * ENNReal.ofReal (2 * N * known M J h / A ^ 2) + ENNReal.ofReal (N / 4) * (M.bel h w * ENNReal.ofReal (∑ j ∈ J, w j ^ 2)) := ((M.bel_meas h).mul_const _).add (mW.const_mul _)
  have m3 : Measurable fun w : k → ℝ => M.bel h w * (round a q).lose M (peak a q) σ N w h := (M.bel_meas h).mul ml
  rw [lintegral_add_right _ m2, lintegral_const_mul _ m3, lintegral_add_right _ (mW.const_mul _), lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul, lintegral_const_mul _ mW] at h1
  set V := ∫⁻ w, M.bel h w * (round a q).lose M (peak a q) σ N w h with hV
  set z := (J.card : ℝ) * Y * √N with hz
  have z0 : 0 ≤ z := by positivity
  have h2 : ENNReal.ofReal z ≤ ENNReal.ofReal (5 / 2) * V + ENNReal.ofReal (3 / 8 * z) := by
    have e4 : 4 * (N : ℝ) * J.card / A = z := by rw [hA, hz]; field_simp; rw [sq, ss]; ring
    rw [e4] at h1
    refine h1.trans (add_le_add le_rfl ?_)
    have h3 : ENNReal.ofReal (N / 4) * ∫⁻ w, M.bel h w * ENNReal.ofReal (∑ j ∈ J, w j ^ 2) ≤ ENNReal.ofReal (z / 4) := by
      refine (mul_le_mul_right hW _).trans ?_
      rw [← ENNReal.ofReal_mul (by positivity)]
      refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
      rw [hz]; field_simp; rw [sq, ss]; ring
    have h4 : 2 * N * known M J h / A ^ 2 ≤ z / 8 := by
      calc _ ≤ 2 * N * (J.card * (√N / Y)) / A ^ 2 := by gcongr
        _ = z / 8 := by rw [hA, hz, div_pow, mul_pow, Real.sq_sqrt hN'.le]; field_simp; ring
    refine (add_le_add (ENNReal.ofReal_le_ofReal h4) h3).trans (le_of_eq ?_)
    rw [← ENNReal.ofReal_add (by positivity) (by positivity)]; congr 1; ring
  have h5 : ENNReal.ofReal (5 / 2 * (z / 4)) ≤ ENNReal.ofReal (5 / 2) * V := by
    have e5 : z = 5 / 2 * (z / 4) + 3 / 8 * z := by ring
    rw [e5, ENNReal.ofReal_add (by positivity) (by positivity)] at h2
    have e6 : ENNReal.ofReal (3 / 8 * (5 / 2 * (z / 4) + 3 / 8 * z)) = ENNReal.ofReal (3 / 8 * z) := by rw [← e5]
    rw [e6] at h2
    exact (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 h2
  rw [ENNReal.ofReal_mul (by norm_num)] at h5
  exact (ENNReal.mul_le_mul_iff_right (by simp) ENNReal.ofReal_ne_top).1 h5
end Floor

/-! ### The two together -/

section Both
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y X f : ℝ} {a N : ℕ} {q : ℕ → k → ℝ} {J : Finset k} {σ : ℕ → H → (k → ℝ) × (k → ℝ)}

/-- **Within 14 times of any agent, for every number `k = |J|` of directions living doesn't show**, but for `3 X²` and a log. The belief at the start: mean nought, and `Y / √N` the square of its width in every direction; the strays may be as long as `X² ≤ Y √N / 4`. -/
theorem k_of_d (M : Mind k H Y) (hY : 0 < Y) (hX : 0 < X) (hN : 0 < N) (hJ : J.Nonempty) (hf : 0 ≤ f) (hσ : ∀ n, Measurable (σ n))
    (hq : ∀ i < a, ∀ j ∈ J, q i j = 0) (hs : ∀ y : k → ℝ, f * ∑ j ∈ Jᶜ, y j ^ 2 ≤ y ⬝ᵥ told_anyhow Y a q *ᵥ y) (hw : ∀ y : k → ℝ, y ⬝ᵥ told_anyhow Y a q *ᵥ y ≤ √N / Y / 2 * (y ⬝ᵥ y))
    (hX1 : X ^ 2 ≤ Y * √N / 4) (hX2 : Fintype.card k * (Y / √N) ≤ X ^ 2) {h : H} (h0 : M.mean h = 0) (hC : M.C h = (Y / √N) • 1) :
    ∫⁻ w, M.bel h w * (round a q).lose M (peak a q) (sider M X a q) N w h ≤
      ENNReal.ofReal 14 * (∫⁻ w, M.bel h w * (round a q).lose M (peak a q) σ N w h) + ENNReal.ofReal (3 * X ^ 2 + comes J (√N / Y) f N) := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have s0 : 0 < √(N : ℝ) := Real.sqrt_pos.2 hN'
  have r0 : 0 < √(N : ℝ) / Y := by positivity
  have hP : (M.C h)⁻¹ = (√N / Y) • (1 : Matrix k k ℝ) := by
    rw [hC]
    refine inv_eq_right_inv ?_
    rw [smul_mul_smul_comm, one_mul, show Y / √(N : ℝ) * (√N / Y) = 1 by field_simp, one_smul]
  have form : ∀ y : k → ℝ, y ⬝ᵥ ((√N / Y) • (1 : Matrix k k ℝ)) *ᵥ y = √N / Y * (y ⬝ᵥ y) := fun y => by rw [smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
  have hinv : ((√N / Y) • (1 : Matrix k k ℝ))⁻¹ = (Y / √N) • 1 := by
    rw [← hP, nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 (M.pos h).isUnit), hC]
  have up := round_loses (a := a) (q := q) (P₀ := (√N / Y) • 1) M hY hX hN hJ r0 hf (PosDef.one.smul r0) (fun y => (form y).ge) (fun j y => by
    rw [form]
    have h1 : y j ^ 2 ≤ y ⬝ᵥ y := by
      simp only [dotProduct]; exact le_trans (le_of_eq (sq _)) (single_le_sum (f := fun l => y l * y l) (fun l _ => mul_self_nonneg _) (mem_univ j))
    have h2 : 2 * X ^ 2 / Y ^ 2 ≤ √N / Y / 2 := by
      rw [div_le_iff₀ (by positivity)]
      calc 2 * X ^ 2 ≤ 2 * (Y * √N / 4) := by linarith
        _ = _ := by field_simp; ring
    have h3 : 2 * X ^ 2 / Y ^ 2 * y j ^ 2 ≤ √N / Y / 2 * (y ⬝ᵥ y) := mul_le_mul h2 h1 (sq_nonneg _) (by positivity)
    linarith [hw y]) hs (by rw [hinv]; simpa using hX2) (h := h) (fun y => by rw [hP])
  have low := any_loses (a := a) (q := q) (J := J) M hY hN hq hσ (h := h) (fun j _ => by rw [hP]; simp) (fun j _ => by rw [h0, hC]; simp)
  have c0 : 0 ≤ comes J (√N / Y) f N := mul_nonneg (by positivity) (sum_nonneg fun i _ => by positivity)
  refine up.trans ?_
  rw [add_assoc, ENNReal.ofReal_add (by positivity) (by positivity)]
  refine add_le_add ?_ le_rfl
  refine le_trans ?_ (mul_le_mul_right low _)
  rw [← ENNReal.ofReal_mul (by norm_num)]
  refine ENNReal.ofReal_le_ofReal ?_
  have h3 : √3 ≤ (7 / 4 : ℝ) := by rw [Real.sqrt_le_left (by norm_num)]; norm_num
  have z0 : 0 ≤ (J.card : ℝ) * Y * √N := by positivity
  nlinarith
end Both

/-! ### When the bend isn't known -/

section Bend
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {F P P₀ : Matrix k k ℝ} {τ : ℝ} {T : U → O → Matrix k k ℝ} {menu : H → Set U} {ε ρ ρ' c S K c₀ s : ℝ} {N : ℕ} {σ : ℕ → H → U}

lemma doubt_scaled (hs : 0 ≤ s) : doubt (fun l => √s • g l) P = s * doubt g P := by
  simp only [doubt, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, ← mul_assoc, Real.mul_self_sqrt hs, ← mul_sum]; ring

lemma price_scaled (hs : 0 ≤ s) (n) : price (fun l => √s • g l) F τ n P = s • price g F τ n P := by
  simp only [price, mulVec_smul, smul_vecMulVec, vecMulVec_smul, smul_smul, Real.mul_self_sqrt hs, ← smul_sum]; congr 1; ring

/-- **A bend taken `s` times too large or too small still fits**, `ρ'` for `ρ`. -/
theorem Fits.scaled (Q : Fits B M top g F P₀ τ T menu ε ρ c S K N) (hs : 0 < s) (h1 : 1 ≤ ρ') (h2 : ρ ≤ s * ρ') : Fits B M top (fun l => √s • g l) F P₀ τ T menu ε ρ' c (s * S) (s * K) N :=
  { Q with
    hρ := h1
    hS := mul_nonneg hs.le Q.hS
    hK := mul_pos hs Q.hK
    best := fun h => by
      obtain ⟨u, m, e, b, f⟩ := Q.best h
      refine ⟨u, m, e, fun v => (b v).trans ?_, f⟩
      have q0 : 0 ≤ 1 / 2 * ∑ l, (g l ⬝ᵥ (v - M.mean h)) ^ 2 := mul_nonneg (by norm_num) (sum_nonneg fun _ _ => sq_nonneg _)
      have e2 : ∑ l, ((√s • g l) ⬝ᵥ (v - M.mean h)) ^ 2 = s * ∑ l, (g l ⬝ᵥ (v - M.mean h)) ^ 2 := by
        simp only [smul_dotProduct, smul_eq_mul, mul_pow, Real.sq_sqrt hs.le, mul_sum]
      rw [e2]
      have := mul_le_mul_of_nonneg_right h2 q0
      nlinarith
    asks := fun h hh n hn => by
      obtain ⟨u, m, e⟩ := Q.asks h hh n hn
      refine ⟨u, m, ?_⟩
      have e1 : stays (fun l => √s • g l) F τ n (M.C h)⁻¹ = s * stays g F τ n (M.C h)⁻¹ := by simp only [stays, doubt_scaled hs.le, mul_sum]
      rw [e1, price_scaled hs.le, ← mul_sub, smul_mul_assoc, trace_smul, smul_eq_mul]
      have e3 : max (s * (stays g F τ n (M.C h)⁻¹ - S)) 0 = s * max (stays g F τ n (M.C h)⁻¹ - S) 0 := by rw [mul_max_of_nonneg _ _ hs.le, mul_zero]
      rw [e3, mul_pow]
      calc _ ≤ s ^ 2 * (K * (price g F τ n (M.C h)⁻¹ * B.shows T u).trace) := mul_le_mul_of_nonneg_left e (sq_nonneg s)
        _ = _ := by ring }

/-- **Any `D` will do, to its root.** The agent prices with `s D` where the bend is `D`. Too large, `s ≥ 1`: the root is `√s` times as large, and what comes anyhow `s` times. -/
theorem too_large (Q : Fits B M top g F P₀ τ T menu ε 1 c S K N) (hs : 1 ≤ s) (hσ : ∀ n, Measurable (σ n)) (hP : Priced B M (fun l => √s • g l) F τ T menu σ) (hc₀ : doubt g P₀ ≤ c₀) (hc : 0 < 2 * c + s * c₀) {h : H} (hh : Under P₀ (M.C h)⁻¹) :
    ∫⁻ w, M.bel h w * B.lose M top σ N w h ≤ ENNReal.ofReal (N * ε + (s * S + 2 * √(s * K * (2 * c + s * c₀)) + (2 * c + s * c₀))) := by
  have := priced_root (Q.scaled (by linarith : 0 < s) (ρ' := 1) le_rfl (by linarith)) hσ hP (c₀ := s * c₀) (by rw [doubt_scaled (by linarith)]; gcongr) hc hh
  rwa [one_mul] at this

/-- Too small, `s ≤ 1`: `1 / √s` times. What comes anyhow costs no more than it did. -/
theorem too_small (Q : Fits B M top g F P₀ τ T menu ε 1 c S K N) (hs : 0 < s) (hs1 : s ≤ 1) (hσ : ∀ n, Measurable (σ n)) (hP : Priced B M (fun l => √s • g l) F τ T menu σ) (hc₀ : doubt g P₀ ≤ c₀) (hc : 0 < 2 * c + s * c₀) {h : H} (hh : Under P₀ (M.C h)⁻¹) :
    ∫⁻ w, M.bel h w * B.lose M top σ N w h ≤ ENNReal.ofReal (N * ε + (S + 2 * √(K * (2 * c + s * c₀)) / √s + (2 * c / s + c₀))) := by
  have := priced_root (Q.scaled hs (ρ' := 1 / s) (by rw [le_div_iff₀ hs]; linarith) (by rw [mul_one_div_cancel hs.ne'])) hσ hP (c₀ := s * c₀) (by rw [doubt_scaled hs.le]; gcongr) hc hh
  refine this.trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  have e : √(s * K * (2 * c + s * c₀)) = √s * √(K * (2 * c + s * c₀)) := by rw [mul_assoc, Real.sqrt_mul hs.le]
  have r0 : 0 < √s := Real.sqrt_pos.2 hs
  have e2 : 1 / s * √s = 1 / √s := by rw [one_div_mul_eq_div, div_eq_div_iff hs.ne' r0.ne', one_mul, Real.mul_self_sqrt hs.le]
  rw [e]
  linear_combination (2 * √(K * (2 * c + s * c₀))) * e2 + (c₀ + S) * (one_div_mul_cancel hs.ne')
end Bend

/-! ### Where it asks rightly, and where not -/

section Asks
variable {k ι : Type*} [Fintype k] [DecidableEq k] [Fintype ι] {g : ι → k → ℝ} {F P : Matrix k k ℝ} {τ p f δ : ℝ}

lemma sum_falls {s : ℝ} (hp : 0 < p) (hs : 0 < s) (n : ℕ) : ∑ i ∈ range n, 1 / (p + i * s) ^ 2 ≤ 1 / p ^ 2 + 1 / (p * s) := by
  have key : ∀ n : ℕ, ∑ i ∈ range (n + 1), 1 / (p + i * s) ^ 2 ≤ 1 / p ^ 2 + 1 / (p * s) - 1 / (s * (p + n * s)) := fun n => by
    induction n with
    | zero => simp [mul_comm]
    | succ n ih =>
      rw [sum_range_succ]
      have a0 : 0 < p + n * s := by positivity
      have h1 : 1 / (p + ((n + 1 : ℕ) : ℝ) * s) ^ 2 ≤ 1 / (s * (p + n * s)) - 1 / (s * (p + ((n + 1 : ℕ) : ℝ) * s)) := by
        push_cast
        have e : 1 / (s * (p + n * s)) - 1 / (s * (p + (n + 1) * s)) = 1 / ((p + n * s) * (p + (n + 1) * s)) := by field_simp; ring
        rw [e, sq]
        exact one_div_le_one_div_of_le (by positivity) (mul_le_mul_of_nonneg_right (by linarith) (by positivity))
      linarith
  cases n with
  | zero => simp; positivity
  | succ n => exact (key n).trans (sub_le_self _ (by positivity))

/-- **Where living shows a direction the price comes out small by itself, however long the life**: it is `1 / P² + τ / (P f)` where the simple price is `n / P²`. -/
theorem shown_is_cheap (hP : P.PosDef) (hF : F.PosSemidef) (hτ : 0 < τ) (hp : 0 < p) (hf : 0 < f) (hδ : 0 ≤ δ) (h1 : ∀ y : k → ℝ, p * (y ⬝ᵥ y) ≤ y ⬝ᵥ P *ᵥ y) (h2 : ∀ y : k → ℝ, f * (y ⬝ᵥ y) ≤ y ⬝ᵥ F *ᵥ y)
    (hD : ∀ y : k → ℝ, ∑ l, (g l ⬝ᵥ y) ^ 2 ≤ δ * (y ⬝ᵥ y)) (n) (z : k → ℝ) : z ⬝ᵥ price g F τ n P *ᵥ z ≤ δ / (2 * τ) * (1 / p ^ 2 + τ / (p * f)) * (z ⬝ᵥ z) := by
  have z0 : 0 ≤ z ⬝ᵥ z := by simpa using dotProduct_star_self_nonneg z
  have key : ∀ i : ℕ, ∑ l, (z ⬝ᵥ (later F τ i P)⁻¹ *ᵥ g l) ^ 2 ≤ δ * (z ⬝ᵥ z) * (1 / (p + i * (f / τ)) ^ 2) := fun i => by
    have hA := later_pos hP hF hτ i
    set y := (later F τ i P)⁻¹ *ᵥ z with hy
    have y0 : 0 ≤ y ⬝ᵥ y := by simpa using dotProduct_star_self_nonneg y
    have a0 : 0 < p + i * (f / τ) := by positivity
    have e : ∀ l, z ⬝ᵥ (later F τ i P)⁻¹ *ᵥ g l = g l ⬝ᵥ y := fun l => form_swap hA.inv.1 _ _
    simp only [e]
    refine (hD y).trans ?_
    rw [mul_assoc]; refine mul_le_mul_of_nonneg_left ?_ hδ
    have h3 : (p + i * (f / τ)) * (y ⬝ᵥ y) ≤ y ⬝ᵥ z := by
      have h4 : y ⬝ᵥ later F τ i P *ᵥ y = y ⬝ᵥ z := by rw [hy, (undo hA z).1]
      rw [← h4, later, add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul]
      have h5 := mul_le_mul_of_nonneg_left (h2 y) (by positivity : 0 ≤ (i : ℝ) / τ)
      have e2 : (p + i * (f / τ)) * (y ⬝ᵥ y) = p * (y ⬝ᵥ y) + i / τ * (f * (y ⬝ᵥ y)) := by ring
      rw [e2]; exact add_le_add (h1 y) h5
    have h6 : 0 ≤ (z - (p + i * (f / τ)) • y) ⬝ᵥ (z - (p + i * (f / τ)) • y) := by simpa using dotProduct_star_self_nonneg (z - (p + i * (f / τ)) • y)
    simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm z y] at h6
    rw [mul_one_div, le_div_iff₀ (by positivity)]
    nlinarith
  rw [← price_key, price_asks]
  simp only [form_vec]
  calc _ ≤ 1 / (2 * τ) * ∑ i ∈ range n, δ * (z ⬝ᵥ z) * (1 / (p + i * (f / τ)) ^ 2) := mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => key i) (by positivity)
    _ ≤ 1 / (2 * τ) * (δ * (z ⬝ᵥ z) * (1 / p ^ 2 + 1 / (p * (f / τ)))) := by rw [← mul_sum]; gcongr; exact sum_falls hp (by positivity) n
    _ = _ := by field_simp

/-- The simple price, `F = 0`, grows with the life whatever living shows. -/
theorem simple_price (n) (z : k → ℝ) : z ⬝ᵥ price g 0 τ n P *ᵥ z = n * (1 / (2 * τ) * ∑ l, (z ⬝ᵥ P⁻¹ *ᵥ g l) ^ 2) := by
  rw [← price_key, price_asks]
  simp only [form_vec, later, smul_zero, add_zero, sum_const, card_range, nsmul_eq_mul]; ring

/-- **Early on**: one direction, bend 1, coverage `P`. A way that tells `t > τ P` is priced at more than all there is to lose. So the price holds only by `warm`, with `τ - 1` the most an episode tells over what is known. -/
theorem early_errs {P t τ n : ℝ} (hP : 0 < P) (hτ : 0 < τ) (hn : 0 < n) (ht : τ * P < t) : n / 2 * (1 / P) < n / (2 * τ) * t / P ^ 2 := by
  rw [lt_div_iff₀ (by positivity)]
  have e : n / 2 * (1 / P) * P ^ 2 = n / (2 * τ) * (τ * P) := by field_simp
  rw [e]; exact mul_lt_mul_of_pos_left ht (by positivity)

/-- **Where it asks wrongly**, being greedy by one episode: one direction, `P = 1`, bend 1, nothing shown, 1000 episodes after this, `τ = 2`: a telling is priced at 250. A dear way tells 1 and costs 200, a cheap one tells .1 and costs .01, a third is the best by the mean. The dear one is worth 50, the cheap one 24.99. So it pays 200 at once, where living the cheap one all life loses less than 35 in all. -/
theorem hasty : let G : ℚ := 1000 / (2 * 2) * 1; max 0 (G * (1 / 10) - 1 / 100) < G * 1 - 200 ∧ ∑ i ∈ range 1001, (1 / 2 * (1 / (1 + (i : ℚ) / 10)) + 1 / 100) < 35 := by
  refine ⟨by norm_num, ?_⟩
  decide +kernel
end Asks

end PricedEpisodes
end Bamdp

#print axioms Bamdp.PricedEpisodes.saves
#print axioms Bamdp.PricedEpisodes.Body.act_by_act
#print axioms Bamdp.PricedEpisodes.asked_comes
#print axioms Bamdp.PricedEpisodes.never_worse
#print axioms Bamdp.PricedEpisodes.priced_loses
#print axioms Bamdp.PricedEpisodes.priced_root
#print axioms Bamdp.PricedEpisodes.agent_ok
#print axioms Bamdp.PricedEpisodes.certain
#print axioms Bamdp.PricedEpisodes.corners
#print axioms Bamdp.PricedEpisodes.corners_bend
#print axioms Bamdp.PricedEpisodes.corner_has_no_bend
#print axioms Bamdp.PricedEpisodes.round_loses
#print axioms Bamdp.PricedEpisodes.any_loses
#print axioms Bamdp.PricedEpisodes.k_of_d
#print axioms Bamdp.PricedEpisodes.too_large
#print axioms Bamdp.PricedEpisodes.too_small
#print axioms Bamdp.PricedEpisodes.shown_is_cheap
#print axioms Bamdp.PricedEpisodes.simple_price
#print axioms Bamdp.PricedEpisodes.early_errs
#print axioms Bamdp.PricedEpisodes.hasty
