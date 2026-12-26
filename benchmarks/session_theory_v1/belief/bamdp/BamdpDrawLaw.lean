import BamdpSmallSteps
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.Probability.Kernel.Composition.IntegralCompProd

/-!
# Learning within one life, from its own surprises

The setting is that of `BamdpSmallSteps`. One act is here one trial, which may be a long practice, and `N` is the number of trials. `k (c, ·)` is the law of the trial for the centre `c`, as a density against a broad law; `C` and `A` are any spaces, no list. The learner weighs the centres by what they would have paid, as far as it can tell: the claims, corrected by its surprise at the trial it made, divided by the chance of that trial. Then it acts by the weighted law. It uses nothing but its own past.

* `one_life`: pay lost against the best fixed law of the trial ≤ (nats from the first law to that one) / `η` + `η D` × sum of (squared surprise / density of the trial). An error of the claims enters by the surprises and nowhere else. The last sum is seen in the life itself.
* `one_life_rate`: with the best step, `2 s √(N D J)`: `s` the spread of the surprise, `J` the nats, `D` how much a law may exceed the broad one, which is about the number of trials that can be told apart.
* `drift`: what the comparison leaves out, below.
* `mixed`: laws as asked for exist: any bounded densities with a share `γ` of the broad law.

What it does not say.
* The step must obey `η (D / γ) 2 K ≤ 1`. For few trials this binds and not the spread. By hand, pay between 0 and 1, `N = 50`: with 2 laws to tell apart a quarter of the most that can be lost, with 5 about 0.6 of it, with 20 nothing is promised. `BamdpFewDraws` says why it cannot be much better without likeness between trials.
* The world may remember, so the weights of the learner and what practice did to them may be part of it. But the best law is measured **as things stood on the path that was lived**: one trial from it, at each time. Against a life that had practised it all along nothing is promised, and nothing can be (`drift`; policy regret, Arora, Dekel, Tewari 2012).
* It is a mean over the luck of one life. With high probability: Freedman's inequality, by hand.
* A mean over trials with laws that are known up to the past. How a network would do it is not here.
* Not new: exponential weights with a guess (Rakhlin, Sridharan), bandits against smoothed laws (Krishnamurthy, Langford, Slivkins, Zhang). What is specific is that the world remembers all, and that the claims are free.
-/

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace DrawLaw
universe u
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]

/-! ### One step of the weights -/

section Pure
variable {C : Type*} [mC : MeasurableSpace C] {P : Measure C} [IsProbabilityMeasure P] {T M X ρ : C → ℝ} {η B : ℝ}

lemma pm {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y] {ν : Measure Y} [SFinite ν] {f : X × Y → ℝ} (hf : Measurable f) : Measurable fun x => ∫ y, f (x, y) ∂ν :=
  hf.stronglyMeasurable.integral_prod_right'.measurable

lemma ib {f : C → ℝ} (hf : Measurable f) (h : ∀ c, |f c| ≤ B) : Integrable f P := Integrable.of_bound hf.aestronglyMeasurable B (Filter.Eventually.of_forall h)

lemma exp_bd {f : C → ℝ} (h : ∀ c, |f c| ≤ B) (c : C) : |Real.exp (f c)| ≤ Real.exp B := by
  rw [abs_of_pos (Real.exp_pos _)]; exact Real.exp_le_exp.2 (abs_le.1 (h c)).2

lemma exp_int_pos {f : C → ℝ} (hf : Measurable f) (h : ∀ c, |f c| ≤ B) : 0 < ∫ c, Real.exp (f c) ∂P := by
  have h1 : Real.exp (-B) ≤ ∫ c, Real.exp (f c) ∂P := by
    have := integral_mono (μ := P) (integrable_const (Real.exp (-B))) (ib (Real.measurable_exp.comp hf) (exp_bd h)) fun c => Real.exp_le_exp.2 (abs_le.1 (h c)).1
    simpa using this
  exact (Real.exp_pos _).trans_le h1

/-- Weights `exp (η (T + M))`, made from the past `T` and the claims `M`; then `M + X` is seen. The logarithm of the total grows by at most the mean of what was seen and a term in the square of the surprise `X`. The claims themselves are not in the second term. -/
lemma weigh (hη : 0 ≤ η) (mT : Measurable T) (mM : Measurable M) (mX : Measurable X) (bT : ∀ c, |T c| ≤ B) (bM : ∀ c, |M c| ≤ B) (bX : ∀ c, |X c| ≤ B) (h1 : ∀ c, η * X c ≤ 1)
    {w : C → ℝ} (hw : ∀ c, w c = Real.exp (η * (T c + M c)) / ∫ c, Real.exp (η * (T c + M c)) ∂P) :
    Real.log (∫ c, Real.exp (η * (T c + M c + X c)) ∂P) - Real.log (∫ c, Real.exp (η * T c) ∂P) ≤ η * ∫ c, w c * (M c + X c) ∂P + η ^ 2 * ∫ c, w c * X c ^ 2 ∂P := by
  have b1 : ∀ c, |η * (T c + M c)| ≤ η * (2 * B) := fun c => by
    rw [abs_mul, abs_of_nonneg hη]; exact mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans (by linarith [bT c, bM c])) hη
  have m1 : Measurable fun c => η * (T c + M c) := (mT.add mM).const_mul η
  set Z := ∫ c, Real.exp (η * (T c + M c)) ∂P with hZ
  have hZ0 : 0 < Z := exp_int_pos m1 b1
  have w0 : ∀ c, 0 ≤ w c := fun c => by rw [hw]; positivity
  have mw : Measurable w := by rw [funext hw]; exact (Real.measurable_exp.comp m1).div_const _
  have wB : ∀ c, |w c| ≤ Real.exp (η * (2 * B)) / Z := fun c => by
    rw [hw, abs_div, abs_of_pos hZ0]; exact div_le_div_of_nonneg_right (exp_bd b1 c) hZ0.le
  have iw : Integrable w P := ib mw wB
  have w1 : ∫ c, w c ∂P = 1 := by simp only [hw]; rw [integral_div]; exact div_self hZ0.ne'
  have iwm : ∀ {f : C → ℝ} {L : ℝ}, Measurable f → (∀ c, |f c| ≤ L) → Integrable (fun c => w c * f c) P := fun hf hL => iw.mul_bdd hf.aestronglyMeasurable (Filter.Eventually.of_forall hL)
  have hB0 : ∀ _ : C, 0 ≤ B := fun c => (abs_nonneg _).trans (bT c)
  have iM := iwm mM bM
  have iX := iwm mX bX
  have iX2 : Integrable (fun c => w c * X c ^ 2) P := iwm (L := B ^ 2) (mX.pow_const 2) fun c => by rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (bX c) 2
  -- the surprise
  have e1 : ∫ c, Real.exp (η * (T c + M c + X c)) ∂P = Z * ∫ c, w c * Real.exp (η * X c) ∂P := by
    rw [← integral_const_mul]; refine integral_congr_ae (Filter.Eventually.of_forall fun c => ?_)
    beta_reduce; rw [hw, show η * (T c + M c + X c) = η * (T c + M c) + η * X c by ring, Real.exp_add]; field_simp
  have bE : ∀ c, |Real.exp (η * X c)| ≤ Real.exp 1 := fun c => by rw [abs_of_pos (Real.exp_pos _)]; exact Real.exp_le_exp.2 (h1 c)
  have iE := iwm (Real.measurable_exp.comp (mX.const_mul η)) bE
  have h2 : ∫ c, w c * Real.exp (η * X c) ∂P ≤ 1 + (η * ∫ c, w c * X c ∂P + η ^ 2 * ∫ c, w c * X c ^ 2 ∂P) := by
    have h0 : ∫ c, (w c + (η * (w c * X c) + η ^ 2 * (w c * X c ^ 2))) ∂P = 1 + (η * ∫ c, w c * X c ∂P + η ^ 2 * ∫ c, w c * X c ^ 2 ∂P) := by
      rw [integral_add iw (g := fun c => η * (w c * X c) + η ^ 2 * (w c * X c ^ 2)) ((iX.const_mul η).add (iX2.const_mul _)), integral_add (iX.const_mul η) (iX2.const_mul _), integral_const_mul, integral_const_mul, w1]
    rw [← h0]
    refine integral_mono iE (iw.add ((iX.const_mul η).add (iX2.const_mul _))) fun c => ?_
    have h3 : Real.exp (η * X c) ≤ 1 + η * X c + (η * X c) ^ 2 := by
      by_cases h : |η * X c| ≤ 1
      · have := (abs_le.1 (Real.abs_exp_sub_one_sub_id_le h)).2; linarith
      · have hx : η * X c < -1 := by
          by_contra h4; exact h (abs_le.2 ⟨not_lt.1 h4, h1 c⟩)
        have : Real.exp (η * X c) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
        nlinarith
    change w c * Real.exp (η * X c) ≤ w c + (η * (w c * X c) + η ^ 2 * (w c * X c ^ 2))
    nlinarith [mul_le_mul_of_nonneg_left h3 (w0 c)]
  -- the claims
  have b3 : ∀ c, |-(η * M c)| ≤ η * B := fun c => by rw [abs_neg, abs_mul, abs_of_nonneg hη]; exact mul_le_mul_of_nonneg_left (bM c) hη
  have m3 : Measurable fun c => -(η * M c) := (mM.const_mul η).neg
  have e2 : ∫ c, Real.exp (η * T c) ∂P = Z * ∫ c, w c * Real.exp (-(η * M c)) ∂P := by
    rw [← integral_const_mul]; refine integral_congr_ae (Filter.Eventually.of_forall fun c => ?_)
    beta_reduce; rw [hw, show η * T c = η * (T c + M c) + -(η * M c) by ring, Real.exp_add]; field_simp
  set a := η * ∫ c, w c * M c ∂P with ha
  have h4 : Real.exp (-a) ≤ ∫ c, w c * Real.exp (-(η * M c)) ∂P := by
    have h5 : ∫ c, (Real.exp (-a) * (1 + a) * w c - Real.exp (-a) * η * (w c * M c)) ∂P = Real.exp (-a) := by
      rw [integral_sub (iw.const_mul _) (iM.const_mul _), integral_const_mul, integral_const_mul, w1, mul_assoc (Real.exp (-a)) η, ← ha]; ring
    refine h5.symm.le.trans (integral_mono ((iw.const_mul _).sub (iM.const_mul _)) (iwm (Real.measurable_exp.comp m3) (exp_bd b3)) fun c => ?_)
    have h6 : Real.exp (-(η * M c)) = Real.exp (-a) * Real.exp (a - η * M c) := by rw [← Real.exp_add]; congr 1; ring
    have h7 := Real.add_one_le_exp (a - η * M c)
    change Real.exp (-a) * (1 + a) * w c - Real.exp (-a) * η * (w c * M c) ≤ w c * Real.exp (-(η * M c))
    rw [h6]
    have h8 := mul_le_mul_of_nonneg_left h7 (mul_nonneg (w0 c) (Real.exp_pos (-a)).le)
    nlinarith
  have h9 : 0 < ∫ c, w c * Real.exp (η * X c) ∂P := by
    have h10 : 0 < Z * ∫ c, w c * Real.exp (η * X c) ∂P := by
      rw [← e1]
      refine exp_int_pos (B := η * (3 * B)) (((mT.add mM).add mX).const_mul η) fun c => ?_
      rw [abs_mul, abs_of_nonneg hη]; exact mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans (by linarith [abs_add_le (T c) (M c), bT c, bM c, bX c])) hη
    exact pos_of_mul_pos_right h10 hZ0.le
  have h11 : 0 < ∫ c, w c * Real.exp (-(η * M c)) ∂P := (Real.exp_pos _).trans_le h4
  have h12 : -a ≤ Real.log (∫ c, w c * Real.exp (-(η * M c)) ∂P) := (Real.le_log_iff_exp_le h11).2 h4
  have h13 := Real.log_le_sub_one_of_pos h9
  rw [e1, e2, Real.log_mul hZ0.ne' h9.ne', Real.log_mul hZ0.ne' h11.ne']
  have e3 : ∫ c, w c * (M c + X c) ∂P = ∫ c, w c * M c ∂P + ∫ c, w c * X c ∂P := by rw [← integral_add iM iX]; exact integral_congr_ae (Filter.Eventually.of_forall fun c => mul_add _ _ _)
  rw [e3, mul_add]; linarith

/-- What the total says of any law of centres with density `ρ`. -/
lemma compare (mT : Measurable T) (bT : ∀ c, |T c| ≤ B) (hη : 0 ≤ η) (mρ : Measurable ρ) {L : ℝ} (ρ0 : ∀ c, 0 < ρ c) (ρL : ∀ c, |ρ c| ≤ L) (iK : Integrable (fun c => ρ c * Real.log (ρ c)) P) (h1 : ∫ c, ρ c ∂P = 1) :
    η * ∫ c, ρ c * T c ∂P - ∫ c, ρ c * Real.log (ρ c) ∂P ≤ Real.log (∫ c, Real.exp (η * T c) ∂P) := by
  have b1 : ∀ c, |η * T c| ≤ η * B := fun c => by rw [abs_mul, abs_of_nonneg hη]; exact mul_le_mul_of_nonneg_left (bT c) hη
  have hZ0 := exp_int_pos (P := P) (mT.const_mul η) b1
  set Z := ∫ c, Real.exp (η * T c) ∂P with hZ
  have iρ : Integrable ρ P := ib mρ ρL
  have iT : Integrable (fun c => ρ c * T c) P := iρ.mul_bdd mT.aestronglyMeasurable (Filter.Eventually.of_forall bT)
  have iE : Integrable (fun c => Real.exp (η * T c)) P := ib (Real.measurable_exp.comp (mT.const_mul η)) (exp_bd b1)
  have h2 : ∀ c, η * (ρ c * T c) - ρ c * Real.log (ρ c) - ρ c * Real.log Z ≤ Real.exp (η * T c) / Z - ρ c := fun c => by
    have h3 := Real.log_le_sub_one_of_pos (x := Real.exp (η * T c) / Z / ρ c) (div_pos (div_pos (Real.exp_pos _) hZ0) (ρ0 c))
    rw [Real.log_div (div_pos (Real.exp_pos _) hZ0).ne' (ρ0 c).ne', Real.log_div (Real.exp_pos _).ne' hZ0.ne', Real.log_exp] at h3
    have h4 := mul_le_mul_of_nonneg_left h3 (ρ0 c).le
    have h5 : ρ c * (Real.exp (η * T c) / Z / ρ c - 1) = Real.exp (η * T c) / Z - ρ c := by have := (ρ0 c).ne'; field_simp
    linarith
  have h3 := integral_mono (((iT.const_mul η).sub iK).sub (iρ.mul_const _)) ((iE.div_const Z).sub iρ) h2
  have h4 : ∫ c, (η * (ρ c * T c) - ρ c * Real.log (ρ c) - ρ c * Real.log Z) ∂P = η * ∫ c, ρ c * T c ∂P - ∫ c, ρ c * Real.log (ρ c) ∂P - Real.log Z := by
    rw [integral_sub (f := fun c => η * (ρ c * T c) - ρ c * Real.log (ρ c)) ((iT.const_mul η).sub iK) (iρ.mul_const _), integral_sub (iT.const_mul η) iK, integral_const_mul, integral_mul_const, h1, one_mul]
  have h5 : ∫ c, (Real.exp (η * T c) / Z - ρ c) ∂P = 0 := by rw [integral_sub (iE.div_const Z) iρ, integral_div, h1, div_self hZ0.ne', sub_self]
  have h6 : η * ∫ c, ρ c * T c ∂P - ∫ c, ρ c * Real.log (ρ c) ∂P - Real.log Z ≤ 0 := by rw [← h4, ← h5]; exact h3
  linarith
end Pure

/-! ### The learner -/

section Learner
variable {C : Type*} [mC : MeasurableSpace C] (P : Measure C) (lam : Measure A) (k : C × A → ℝ) (m : ∀ t, Past S A O t × A → ℝ) (g : ∀ t, Past S A O (t + 1) → ℝ) (η : ℝ)

/-- What the claims `m` say of the centre `c`: the mean of the claims over the draws of its law. -/
noncomputable def cl (t : ℕ) (y : Past S A O t × C) : ℝ := ∫ z, k (y.2, z) * m t (y.1, z) ∂lam

/-- Weight of the centre `c`, from the total `T` so far and the claims now. -/
noncomputable def wt (t : ℕ) (T : Past S A O t × C → ℝ) (y : Past S A O t × C) : ℝ :=
  Real.exp (η * (T y + cl lam k m t y)) / ∫ c, Real.exp (η * (T (y.1, c) + cl lam k m t (y.1, c))) ∂P

/-- The law of the next draw: how much likelier `z` is than under the broad law `lam`. -/
noncomputable def dens (t : ℕ) (T : Past S A O t × C → ℝ) (y : Past S A O t × A) : ℝ := ∫ c, wt P lam k m η t T (y.1, c) * k (c, y.2) ∂P

/-- The total for each centre: the claims, corrected by the surprise of the draw that was made, counted by how much likelier the centre makes this draw than the learner did. Made from the one life alone. -/
noncomputable def tot : ∀ t, Past S A O t × C → ℝ
  | 0, _ => 0
  | t + 1, y => tot t (y.1.1, y.2) + cl lam k m t (y.1.1, y.2) + k (y.2, y.1.2.1) / dens P lam k m η t (tot t) (y.1.1, y.1.2.1) * (g t y.1 - m t (y.1.1, y.1.2.1))

/-- The density of the law of the next draw. -/
noncomputable def law (t : ℕ) : Past S A O t × A → ℝ := dens P lam k m η t (tot P lam k m g η t)

/-- **The learner.** It draws, follows the draw, sees what it paid, and moves the law of the draw. -/
noncomputable def learner [SFinite lam] : Policy S A O := fun t => (Kernel.const _ lam).withDensity fun h z => ENNReal.ofReal (law P lam k m g η t (h, z))

/-- What the laws of the draw are: centre `c` has the density `k (c, ·)`, at least `γ` and at most `D` times the broad law. -/
structure Laws (γ D : ℝ) : Prop where
  meas : Measurable k
  pos : 0 < γ
  lo : ∀ y, γ ≤ k y
  hi : ∀ y, k y ≤ D
  one : ∀ c, ∫ z, k (c, z) ∂lam = 1

variable {P lam k m g η} [IsProbabilityMeasure P] [IsProbabilityMeasure lam] {γ D K : ℝ} (F : Laws lam k γ D) (mm : ∀ t, Measurable (m t)) (bm : ∀ t y, |m t y| ≤ K) (mg : ∀ t, Measurable (g t)) (bg : ∀ t h, |g t h| ≤ K)
include F

omit [IsProbabilityMeasure P] [IsProbabilityMeasure lam] F in
/-- Such laws exist: any densities up to `D`, each mixed with the share `γ` of the broad law. -/
theorem mixed [IsProbabilityMeasure lam] {k : C × A → ℝ} (mk : Measurable k) (k0 : ∀ y, 0 ≤ k y) (kD : ∀ y, k y ≤ D) (k1 : ∀ c, ∫ z, k (c, z) ∂lam = 1) (h0 : 0 < γ) (h1 : γ ≤ 1) : Laws lam (fun y => (1 - γ) * k y + γ) γ ((1 - γ) * D + γ) where
  meas := (mk.const_mul _).add_const _
  pos := h0
  lo y := by have := mul_nonneg (sub_nonneg.2 h1) (k0 y); linarith
  hi y := by have := mul_le_mul_of_nonneg_left (kD y) (sub_nonneg.2 h1); linarith
  one c := by
    have i1 : Integrable (fun z => k (c, z)) lam := Integrable.of_bound (mk.comp measurable_prodMk_left).aestronglyMeasurable D (Filter.Eventually.of_forall fun z => by rw [Real.norm_eq_abs, abs_of_nonneg (k0 _)]; exact kD _)
    rw [integral_add (i1.const_mul _) (integrable_const _), integral_const_mul, k1]; simp

lemma kD : ∀ y, |k y| ≤ D := fun y => by rw [abs_of_nonneg (F.pos.le.trans (F.lo y))]; exact F.hi y

lemma mix_meas {R : C → ℝ} (mR : Measurable R) : Measurable fun z => ∫ c, R c * k (c, z) ∂P :=
  pm (f := fun y : A × C => R y.2 * k (y.2, y.1)) ((mR.comp measurable_snd).mul (F.meas.comp measurable_swap))

/-- A law of centres is a law of draws. -/
lemma mix {R : C → ℝ} (mR : Measurable R) {L : ℝ} (bR : ∀ c, |R c| ≤ L) (R0 : ∀ c, 0 ≤ R c) (R1 : ∫ c, R c ∂P = 1) : (∀ z, γ ≤ ∫ c, R c * k (c, z) ∂P ∧ ∫ c, R c * k (c, z) ∂P ≤ D) ∧ ∫ z, ∫ c, R c * k (c, z) ∂P ∂lam = 1 := by
  have iR : Integrable R P := ib mR bR
  have iRk : ∀ z, Integrable (fun c => R c * k (c, z)) P := fun z => iR.mul_bdd (F.meas.comp measurable_prodMk_right).aestronglyMeasurable (Filter.Eventually.of_forall fun c => kD F _)
  refine ⟨fun z => ⟨?_, ?_⟩, ?_⟩
  · have := integral_mono (iR.mul_const γ) (iRk z) fun c => mul_le_mul_of_nonneg_left (F.lo (c, z)) (R0 c)
    rwa [integral_mul_const, R1, one_mul] at this
  · have := integral_mono (iRk z) (iR.mul_const D) fun c => mul_le_mul_of_nonneg_left (F.hi (c, z)) (R0 c)
    rwa [integral_mul_const, R1, one_mul] at this
  · have h1 : Integrable (fun y : A × C => R y.2 * k (y.2, y.1)) (lam.prod P) := Integrable.of_bound ((mR.comp measurable_snd).mul (F.meas.comp measurable_swap)).aestronglyMeasurable (L * D) (Filter.Eventually.of_forall fun y => by
      rw [Real.norm_eq_abs, abs_mul]; exact mul_le_mul (bR _) (kD F _) (abs_nonneg _) ((abs_nonneg _).trans (bR y.2)))
    rw [integral_integral_swap (f := fun z c => R c * k (c, z)) h1]
    simp only [integral_const_mul, F.one, mul_one, R1]

include mm bm

lemma cl_meas (t : ℕ) : Measurable (cl lam k m t) :=
  pm (f := fun x : (Past S A O t × C) × A => k (x.1.2, x.2) * m t (x.1.1, x.2)) ((F.meas.comp (by fun_prop)).mul ((mm t).comp (by fun_prop)))

lemma cl_bd (t : ℕ) (y : Past S A O t × C) : |cl lam k m t y| ≤ K := by
  have ik : Integrable (fun z => k (y.2, z)) lam := ib (F.meas.comp measurable_prodMk_left) fun z => kD F _
  refine abs_integral_le_integral_abs.trans ?_
  have h1 := integral_mono_of_nonneg (μ := lam) (f := fun z => |k (y.2, z) * m t (y.1, z)|) (g := fun z => k (y.2, z) * K) (Filter.Eventually.of_forall fun _ => abs_nonneg _) (ik.mul_const K) (Filter.Eventually.of_forall fun z => by
    beta_reduce; rw [abs_mul, abs_of_nonneg (F.pos.le.trans (F.lo _))]; exact mul_le_mul_of_nonneg_left (bm _ _) (F.pos.le.trans (F.lo _)))
  rwa [integral_mul_const, F.one, one_mul] at h1

/-- The mean of the claims over centres is their mean over draws. -/
lemma cl_mix {t : ℕ} (h : Past S A O t) {R : C → ℝ} (mR : Measurable R) {L : ℝ} (bR : ∀ c, |R c| ≤ L) : ∫ c, R c * cl lam k m t (h, c) ∂P = ∫ z, (∫ c, R c * k (c, z) ∂P) * m t (h, z) ∂lam := by
  have h1 : Integrable (fun y : C × A => R y.1 * (k (y.1, y.2) * m t (h, y.2))) (P.prod lam) := Integrable.of_bound ((mR.comp measurable_fst).mul (F.meas.mul ((mm t).comp (by fun_prop)))).aestronglyMeasurable (L * (D * K)) (Filter.Eventually.of_forall fun y => by
    rw [Real.norm_eq_abs, abs_mul, abs_mul]; exact mul_le_mul (bR _) (mul_le_mul (kD F _) (bm _ _) (abs_nonneg _) ((abs_nonneg _).trans (kD F y))) (by positivity) ((abs_nonneg _).trans (bR y.1)))
  calc _ = ∫ c, ∫ z, R c * (k (c, z) * m t (h, z)) ∂lam ∂P := by simp only [cl, integral_const_mul]
    _ = ∫ z, ∫ c, R c * (k (c, z) * m t (h, z)) ∂P ∂lam := integral_integral_swap (f := fun c z => R c * (k (c, z) * m t (h, z))) h1
    _ = _ := by simp only [← mul_assoc, integral_mul_const]

variable (hη : 0 ≤ η)
include hη

lemma wt_law {t : ℕ} {T : Past S A O t × C → ℝ} (mT : Measurable T) {B : ℝ} (bT : ∀ y, |T y| ≤ B) :
    Measurable (wt P lam k m η t T) ∧ (∀ y, 0 ≤ wt P lam k m η t T y) ∧ (∃ L, ∀ y, |wt P lam k m η t T y| ≤ L) ∧ ∀ h, ∫ c, wt P lam k m η t T (h, c) ∂P = 1 := by
  have m1 : Measurable fun y : Past S A O t × C => η * (T y + cl lam k m t y) := (mT.add (cl_meas F mm bm t)).const_mul η
  have b1 : ∀ y, |η * (T y + cl lam k m t y)| ≤ η * (B + K) := fun y => by
    rw [abs_mul, abs_of_nonneg hη]; exact mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans (add_le_add (bT y) (cl_bd F mm bm t y))) hη
  have m2 : ∀ h, Measurable fun c => η * (T (h, c) + cl lam k m t (h, c)) := fun h => m1.comp measurable_prodMk_left
  have hZ := fun h => exp_int_pos (P := P) (m2 h) fun c => b1 (h, c)
  have hZ1 : ∀ h, Real.exp (-(η * (B + K))) ≤ ∫ c, Real.exp (η * (T (h, c) + cl lam k m t (h, c))) ∂P := fun h => by
    have := integral_mono (μ := P) (integrable_const (Real.exp (-(η * (B + K))))) (ib (Real.measurable_exp.comp (m2 h)) (exp_bd fun c => b1 (h, c))) fun c => Real.exp_le_exp.2 (abs_le.1 (b1 (h, c))).1
    simpa using this
  refine ⟨?_, fun y => div_nonneg (Real.exp_pos _).le (hZ y.1).le, ⟨Real.exp (η * (B + K)) / Real.exp (-(η * (B + K))), fun y => ?_⟩, fun h => ?_⟩
  · have m3 : Measurable fun h : Past S A O t => ∫ c, Real.exp (η * (T (h, c) + cl lam k m t (h, c))) ∂P := pm (Real.measurable_exp.comp m1)
    exact (Real.measurable_exp.comp m1).div (m3.comp measurable_fst)
  · rw [wt, abs_div, abs_of_pos (hZ y.1)]
    exact div_le_div₀ (Real.exp_pos _).le (exp_bd b1 y) (Real.exp_pos _) (hZ1 y.1)
  · simp only [wt]; rw [integral_div]; exact div_self (hZ h).ne'

lemma dens_law {t : ℕ} {T : Past S A O t × C → ℝ} (mT : Measurable T) {B : ℝ} (bT : ∀ y, |T y| ≤ B) :
    Measurable (dens P lam k m η t T) ∧ (∀ y, γ ≤ dens P lam k m η t T y ∧ dens P lam k m η t T y ≤ D) ∧ ∀ h, ∫ z, dens P lam k m η t T (h, z) ∂lam = 1 := by
  obtain ⟨mw, w0, ⟨L, wL⟩, w1⟩ := wt_law (P := P) F mm bm hη mT bT
  have hx := fun h => mix (P := P) F (mw.comp measurable_prodMk_left) (fun c => wL (h, c)) (fun c => w0 (h, c)) (w1 h)
  exact ⟨pm (f := fun x : (Past S A O t × A) × C => wt P lam k m η t T (x.1.1, x.2) * k (x.2, x.1.2)) ((mw.comp (by fun_prop)).mul (F.meas.comp (by fun_prop))), fun y => (hx y.1).1 y.2, fun h => (hx h).2⟩

include mg bg

lemma tot_ok : ∀ t, Measurable (tot P lam k m g η t) ∧ ∃ B, ∀ y, |tot P lam k m g η t y| ≤ B
  | 0 => ⟨measurable_const, 0, fun _ => by simp [tot]⟩
  | t + 1 => by
    obtain ⟨mT, B, bT⟩ := tot_ok t
    obtain ⟨mQ, bQ, -⟩ := dens_law (P := P) F mm bm hη mT bT
    have a1 : Measurable fun y : Past S A O (t + 1) × C => (y.1.1, y.2) := by fun_prop
    have a2 : Measurable fun y : Past S A O (t + 1) × C => (y.1.1, y.1.2.1) := by fun_prop
    have a3 : Measurable fun y : Past S A O (t + 1) × C => (y.2, y.1.2.1) := by fun_prop
    refine ⟨((mT.comp a1).add ((cl_meas F mm bm t).comp a1)).add (((F.meas.comp a3).div (mQ.comp a2)).mul (((mg t).comp measurable_fst).sub ((mm t).comp a2))), B + K + D / γ * (K + K), fun y => ?_⟩
    rw [tot]
    refine (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add (bT _) (cl_bd F mm bm t _))) ?_)
    have h1 := (bQ (y.1.1, y.1.2.1)).1
    have h2 : 0 < dens P lam k m η t (tot P lam k m g η t) (y.1.1, y.1.2.1) := F.pos.trans_le h1
    have hD : 0 ≤ D := (abs_nonneg _).trans (kD F (y.2, y.1.2.1))
    rw [abs_mul, abs_div, abs_of_pos h2]
    exact mul_le_mul (div_le_div₀ hD (kD F _) F.pos h1) ((abs_sub _ _).trans (add_le_add (bg _ _) (bm _ _))) (abs_nonneg _) (div_nonneg hD F.pos.le)

lemma law_ok (t : ℕ) : Measurable (law P lam k m g η t) ∧ (∀ y, γ ≤ law P lam k m g η t y ∧ law P lam k m g η t y ≤ D) ∧ ∀ h, ∫ z, law P lam k m g η t (h, z) ∂lam = 1 := by
  obtain ⟨mT, B, bT⟩ := tot_ok (P := P) F mm bm mg bg hη t
  exact dens_law (P := P) F mm bm hη mT bT

lemma learner_eq (t : ℕ) (h : Past S A O t) : learner P lam k m g η t h = lam.withDensity fun z => ENNReal.ofReal (law P lam k m g η t (h, z)) := by
  have h1 : Measurable (Function.uncurry fun h z => ENNReal.ofReal (law P lam k m g η t (h, z))) := (law_ok F mm bm mg bg hη t).1.ennreal_ofReal
  rw [learner, Kernel.withDensity_apply _ h1, Kernel.const_apply]

lemma learner_markov (t : ℕ) : IsMarkovKernel (learner P lam k m g η t) := ⟨fun h => ⟨by
  obtain ⟨mQ, bQ, Q1⟩ := law_ok (P := P) F mm bm mg bg hη t
  have i1 : Integrable (fun z => law P lam k m g η t (h, z)) lam := ib (mQ.comp measurable_prodMk_left) (B := D) fun z => by rw [abs_of_nonneg (F.pos.le.trans (bQ _).1)]; exact (bQ _).2
  rw [learner_eq F mm bm mg bg hη, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ, ← ofReal_integral_eq_lintegral_ofReal i1 (Filter.Eventually.of_forall fun z => F.pos.le.trans (bQ _).1), Q1, ENNReal.ofReal_one]⟩⟩

omit F mm bm hη mg bg in
/-- Two policies that act alike up to `t`; at `t` the other does each act `R` times as often. -/
lemma mean_once {μ : Measure (Θ × S)} {q : World Θ S A O} {π π' : Policy S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (π t)] [∀ t, IsMarkovKernel (π' t)] {t : ℕ} (h : ∀ s < t, π' s = π s) {R : Past S A O t × A → ℝ} (mR : Measurable R) (R0 : ∀ y, 0 ≤ R y)
    (hR : ∀ p, π' t p = (π t p).withDensity fun z => ENNReal.ofReal (R (p, z))) (f : Past S A O (t + 1) → ℝ) : mean μ q π' (t + 1) f = mean μ q π (t + 1) fun h => R (h.1, h.2.1) * f h := by
  have m1 : Measurable fun x : Θ × Past S A O (t + 1) => ENNReal.ofReal (R (x.2.1, x.2.2.1)) := (mR.comp (by fun_prop)).ennreal_ofReal
  have h1 : life μ q π' (t + 1) = (life μ q π (t + 1)).withDensity fun x => ENNReal.ofReal (R (x.2.1, x.2.2.1)) := by
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    have mRf : Measurable fun x : Θ × Past S A O (t + 1) => ENNReal.ofReal (R (x.2.1, x.2.2.1)) * f x := m1.mul hf
    rw [lintegral_withDensity_eq_lintegral_mul _ m1 hf, lint_succ t hf]
    change _ = ∫⁻ x : Θ × Past S A O (t + 1), ENNReal.ofReal (R (x.2.1, x.2.2.1)) * f x ∂life μ q π (t + 1)
    rw [lint_succ t mRf, life_congr h]
    refine lintegral_congr fun x => ?_
    have h2 : Measurable fun a => ∫⁻ o, f (x.1, (x.2, (a, o))) ∂q t (x, a) := (inner_meas (q := q) t hf).comp measurable_prodMk_left
    have h3 : Measurable fun z => ENNReal.ofReal (R (x.2, z)) := (mR.comp measurable_prodMk_left).ennreal_ofReal
    rw [hR, lintegral_withDensity_eq_lintegral_mul _ h3 h2]
    refine lintegral_congr fun a => ?_
    have h4 : Measurable fun o => f (x.1, (x.2, (a, o))) := hf.comp (Measurable.prodMk measurable_const (Measurable.prodMk measurable_const (by fun_prop)))
    change _ = ∫⁻ o, ENNReal.ofReal (R (x.2, a)) * f (x.1, (x.2, (a, o))) ∂q t (x, a)
    rw [Pi.mul_apply, lintegral_const_mul _ h4]
  rw [mean, h1, integral_withDensity_eq_integral_toReal_smul m1 (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  exact integral_congr_ae (Filter.Eventually.of_forall fun x => by simp [ENNReal.toReal_ofReal (R0 _)])

omit F mm bm hη mg bg in
/-- The mean over the act that is made. -/
lemma mean_act {μ : Measure (Θ × S)} {q : World Θ S A O} {π : Policy S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (π t)] {t : ℕ} {ψ : Past S A O t × A → ℝ} (mψ : Measurable ψ) {L : ℝ} (bψ : ∀ y, |ψ y| ≤ L) :
    mean μ q π (t + 1) (fun h => ψ (h.1, h.2.1)) = mean μ q π t fun h => ∫ z, ψ (h, z) ∂π t h := by
  have hp : Measurable fun x : Θ × Past S A O (t + 1) => ((x.1, x.2.1), x.2.2.1) := by fun_prop
  have h1 : (life μ q π (t + 1)).map (fun x => ((x.1, x.2.1), x.2.2.1)) = life μ q π t ⊗ₘ (π t).comap Prod.snd measurable_snd := by
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    have hfp : Measurable fun x : Θ × Past S A O (t + 1) => f ((x.1, x.2.1), x.2.2.1) := hf.comp hp
    rw [lintegral_map hf hp, lint_succ t hfp, Measure.lintegral_compProd hf]
    simp [Kernel.comap_apply]
  have mφ : Measurable fun y : (Θ × Past S A O t) × A => ψ (y.1.2, y.2) := mψ.comp (by fun_prop)
  have h2 := integral_map (μ := life μ q π (t + 1)) hp.aemeasurable mφ.aestronglyMeasurable
  have hP : IsProbabilityMeasure (life μ q π t) := life_prob t
  rw [mean, ← h2, h1, Measure.integral_compProd (Integrable.of_bound mφ.aestronglyMeasurable L (Filter.Eventually.of_forall fun y => bψ _))]
  rfl

/-- The learner's policy, but the draw at `t` is from the fixed law `ν`. -/
noncomputable def instead (π : Policy S A O) (ν : Measure A) (t : ℕ) : Policy S A O := fun s => if s = t then Kernel.const _ ν else π s

/-- **One life against the best law of the draw, by its own surprises.** Any world, which may remember all that was done; so the learner's weights, and what practice did to them, may be part of it. Any claims `m`, right or wrong. The mean is over the luck of the one life.
`ρ` is any law of centres, for one the best in this world. The left side is what the life would have gained if at each draw, as things then stood, the draw had been from that law. It is at most
(how far the law is from the first one, in nats) / `η`, and `η D` times the sum of the squared surprises, each divided by the density of the draw that was made. An error of the claims enters by the surprise and nowhere else. -/
theorem one_life {μ : Measure (Θ × S)} {q : World Θ S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] (hη0 : 0 < η) (hη1 : η * (D / γ * (K + K)) ≤ 1)
    {ρ : C → ℝ} (mρ : Measurable ρ) {L : ℝ} (ρ0 : ∀ c, 0 < ρ c) (ρL : ∀ c, |ρ c| ≤ L) (iK : Integrable (fun c => ρ c * Real.log (ρ c)) P) (ρ1 : ∫ c, ρ c ∂P = 1) (N : ℕ) :
    ∑ t ∈ range N, mean μ q (instead (learner P lam k m g η) (lam.withDensity fun z => ENNReal.ofReal (∫ c, ρ c * k (c, z) ∂P)) t) (t + 1) (g t) - worth μ q (learner P lam k m g η) g N ≤
      (∫ c, ρ c * Real.log (ρ c) ∂P) / η + η * D * ∑ t ∈ range N, mean μ q (learner P lam k m g η) (t + 1) fun h => (g t h - m t (h.1, h.2.1)) ^ 2 / law P lam k m g η t (h.1, h.2.1) := by
  set π := learner P lam k m g η with hπ
  have hM : ∀ t, IsMarkovKernel (π t) := learner_markov F mm bm mg bg hη
  set kρ : A → ℝ := fun z => ∫ c, ρ c * k (c, z) ∂P with hkρ
  obtain ⟨bkρ, kρ1⟩ := mix (P := P) F mρ ρL (fun c => (ρ0 c).le) ρ1
  have mkρ : Measurable kρ := mix_meas F mρ
  set T := tot P lam k m g η with hT
  set Q := law P lam k m g η with hQ
  choose mT B bT using tot_ok (P := P) F mm bm mg bg hη
  have hQok := law_ok (P := P) F mm bm mg bg hη
  have Q0 : ∀ t y, 0 < Q t y := fun t y => F.pos.trans_le ((hQok t).2.1 y).1
  have bQ : ∀ t y, |Q t y| ≤ D := fun t y => by rw [abs_of_pos (Q0 t y)]; exact ((hQok t).2.1 y).2
  obtain ⟨z0⟩ : Nonempty A := nonempty_of_isProbabilityMeasure lam
  obtain ⟨c0⟩ : Nonempty C := nonempty_of_isProbabilityMeasure P
  have hD : 0 ≤ D := (abs_nonneg _).trans (kD F (c0, z0))
  -- the potential, and the total of the law compared with
  set Φ : ∀ t, Past S A O t → ℝ := fun t h => Real.log (∫ c, Real.exp (η * T t (h, c)) ∂P) with hΦ
  set G : ∀ t, Past S A O t → ℝ := fun t h => ∫ c, ρ c * T t (h, c) ∂P with hG
  set X : ∀ t, Past S A O (t + 1) → ℝ := fun t h => g t h - m t (h.1, h.2.1) with hX
  have B0 : ∀ t, Past S A O t → 0 ≤ B t := fun t p => (abs_nonneg _).trans (bT t (p, c0))
  have L0 : 0 ≤ L := (abs_nonneg _).trans (ρL c0)
  have K0 : ∀ t, Past S A O t → 0 ≤ K := fun t p => (abs_nonneg _).trans (bm t (p, z0))
  have mTp : ∀ t p, Measurable fun c => T t (p, c) := fun t p => (mT t).comp measurable_prodMk_left
  have mΦ : ∀ t, Measurable (Φ t) := fun t => (pm (f := fun y => Real.exp (η * T t y)) (Real.measurable_exp.comp ((mT t).const_mul η))).log
  have bE : ∀ t p c, |η * T t (p, c)| ≤ η * B t := fun t p c => by rw [abs_mul, abs_of_nonneg hη]; exact mul_le_mul_of_nonneg_left (bT t _) hη
  have bΦ : ∀ t p, |Φ t p| ≤ η * B t := fun t p => by
    have hZ := exp_int_pos (P := P) ((mTp t p).const_mul η) (bE t p)
    have i1 := ib (P := P) (Real.measurable_exp.comp ((mTp t p).const_mul η)) (exp_bd (bE t p))
    have h1 := integral_mono (integrable_const (μ := P) (Real.exp (-(η * B t)))) i1 fun c => Real.exp_le_exp.2 (abs_le.1 (bE t p c)).1
    have h2 := integral_mono i1 (integrable_const (μ := P) (Real.exp (η * B t))) fun c => Real.exp_le_exp.2 (abs_le.1 (bE t p c)).2
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul] at h1 h2
    exact abs_le.2 ⟨(Real.le_log_iff_exp_le hZ).2 h1, (Real.log_le_iff_le_exp hZ).2 h2⟩
  have mG : ∀ t, Measurable (G t) := fun t => pm (f := fun y : Past S A O t × C => ρ y.2 * T t y) ((mρ.comp measurable_snd).mul (mT t))
  have iρ : Integrable ρ P := ib mρ ρL
  have iρT : ∀ t p, Integrable (fun c => ρ c * T t (p, c)) P := fun t p => iρ.mul_bdd (mTp t p).aestronglyMeasurable (Filter.Eventually.of_forall fun c => bT t _)
  have bG : ∀ t p, |G t p| ≤ B t := fun t p => by
    refine abs_integral_le_integral_abs.trans ?_
    have h1 := integral_mono (iρT t p).abs (iρ.mul_const (B t)) fun c => by
      beta_reduce; rw [abs_mul, abs_of_pos (ρ0 c)]; exact mul_le_mul_of_nonneg_left (bT t _) (ρ0 c).le
    rwa [integral_mul_const, ρ1, one_mul] at h1
  have mX : ∀ t, Measurable (X t) := fun t => (mg t).sub ((mm t).comp (act_meas t))
  have bX : ∀ t h, |X t h| ≤ K + K := fun t h => (abs_sub _ _).trans (add_le_add (bg _ _) (bm _ _))
  have mQh : ∀ t, Measurable fun h : Past S A O (t + 1) => Q t (h.1, h.2.1) := fun t => (hQok t).1.comp (act_meas t)
  -- integrals over the draw that is made
  have hlaw : ∀ t (p : Past S A O t) (ψ : A → ℝ), ∫ z, ψ z ∂π t p = ∫ z, Q t (p, z) * ψ z ∂lam := fun t p ψ => by
    have h1 : Measurable fun z => ENNReal.ofReal (Q t (p, z)) := ((hQok t).1.comp measurable_prodMk_left).ennreal_ofReal
    rw [hπ, learner_eq F mm bm mg bg hη, integral_withDensity_eq_integral_toReal_smul h1 (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
    exact integral_congr_ae (Filter.Eventually.of_forall fun z => by
      beta_reduce; rw [ENNReal.toReal_ofReal (show 0 ≤ law P lam k m g η t (p, z) from (Q0 t (p, z)).le), smul_eq_mul])
  -- one step of the total
  have hstep : ∀ t (h : Past S A O (t + 1)), Φ (t + 1) h - Φ t h.1 ≤ η * (∫ z, m t (h.1, z) ∂π t h.1 + X t h) + η ^ 2 * (D * (X t h ^ 2 / Q t (h.1, h.2.1))) := fun t h => by
    obtain ⟨mw, w0, ⟨Lw, wL⟩, w1⟩ := wt_law (P := P) F mm bm hη (mT t) (bT t)
    set w : C → ℝ := fun c => wt P lam k m η t (T t) (h.1, c) with hw
    have mw' : Measurable w := mw.comp measurable_prodMk_left
    have iw : Integrable w P := ib mw' fun c => wL (h.1, c)
    have q0 := Q0 t (h.1, h.2.1)
    have mk' : Measurable fun c => k (c, h.2.1) := F.meas.comp measurable_prodMk_right
    set Y : C → ℝ := fun c => k (c, h.2.1) / Q t (h.1, h.2.1) * X t h with hY
    have hK := K0 _ h.1
    have hDγ : 0 ≤ D / γ * (K + K) := mul_nonneg (div_nonneg hD F.pos.le) (by linarith)
    have bY : ∀ c, |Y c| ≤ D / γ * (K + K) := fun c => by
      rw [hY]; beta_reduce; rw [abs_mul, abs_div, abs_of_pos q0]
      exact mul_le_mul (div_le_div₀ hD (kD F _) F.pos ((hQok t).2.1 _).1) (bX t h) (abs_nonneg _) (div_nonneg hD F.pos.le)
    have hB := B0 _ h.1
    have h1 := weigh (P := P) (T := fun c => T t (h.1, c)) (M := fun c => cl lam k m t (h.1, c)) (X := Y) (B := B t + K + D / γ * (K + K)) hη (mTp t h.1) ((cl_meas F mm bm t).comp measurable_prodMk_left) ((mk'.div_const _).mul_const _)
      (fun c => (bT t _).trans (by linarith)) (fun c => (cl_bd F mm bm t _).trans (by linarith)) (fun c => (bY c).trans (by linarith)) (fun c => (mul_le_mul_of_nonneg_left ((le_abs_self _).trans (bY c)) hη).trans hη1) (w := w) (fun c => rfl)
    have iwk : Integrable (fun c => w c * k (c, h.2.1)) P := iw.mul_bdd mk'.aestronglyMeasurable (Filter.Eventually.of_forall fun c => kD F _)
    have hQw : ∫ c, w c * k (c, h.2.1) ∂P = Q t (h.1, h.2.1) := rfl
    have e1 : ∫ c, w c * Y c ∂P = X t h := by
      have : ∀ c, w c * Y c = (w c * k (c, h.2.1)) * (X t h / Q t (h.1, h.2.1)) := fun c => by rw [hY]; ring
      simp only [this]; rw [integral_mul_const, hQw, mul_div_cancel₀ _ q0.ne']
    have e2 : ∫ c, w c * cl lam k m t (h.1, c) ∂P = ∫ z, m t (h.1, z) ∂π t h.1 := by
      rw [hlaw, cl_mix F mm bm h.1 mw' fun c => wL (h.1, c)]; rfl
    have iwM : Integrable (fun c => w c * cl lam k m t (h.1, c)) P := iw.mul_bdd ((cl_meas F mm bm t).comp measurable_prodMk_left).aestronglyMeasurable (Filter.Eventually.of_forall fun c => cl_bd F mm bm t _)
    have iwY : Integrable (fun c => w c * Y c) P := iw.mul_bdd ((mk'.div_const _).mul_const _).aestronglyMeasurable (Filter.Eventually.of_forall bY)
    have e3 : ∫ c, w c * (cl lam k m t (h.1, c) + Y c) ∂P = ∫ z, m t (h.1, z) ∂π t h.1 + X t h := by
      simp only [mul_add]; rw [integral_add iwM iwY, e1, e2]
    have e4 : ∫ c, w c * Y c ^ 2 ∂P ≤ D * (X t h ^ 2 / Q t (h.1, h.2.1)) := by
      have h3 : ∀ c, w c * Y c ^ 2 ≤ (w c * k (c, h.2.1)) * (D * (X t h ^ 2 / Q t (h.1, h.2.1) ^ 2)) := fun c => by
        have h4 : w c * Y c ^ 2 = (w c * k (c, h.2.1)) * (k (c, h.2.1) * (X t h ^ 2 / Q t (h.1, h.2.1) ^ 2)) := by rw [hY]; ring
        rw [h4]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (F.hi _) (by positivity)) (mul_nonneg (w0 _) (F.pos.le.trans (F.lo _)))
      have iY2 : Integrable (fun c => w c * Y c ^ 2) P := iw.mul_bdd (c := (D / γ * (K + K)) ^ 2) (((mk'.div_const _).mul_const _).pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun c => by
        rw [Real.norm_eq_abs, abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (bY c) 2)
      refine (integral_mono iY2 (iwk.mul_const _) h3).trans (le_of_eq ?_)
      rw [integral_mul_const, hQw]; field_simp
    rw [e3] at h1
    refine le_trans h1 (add_le_add le_rfl (mul_le_mul_of_nonneg_left e4 (by positivity)))
  -- one step of the total of the law compared with
  have gstep : ∀ t (h : Past S A O (t + 1)), G (t + 1) h - G t h.1 = ∫ z, kρ z * m t (h.1, z) ∂lam + kρ h.2.1 / Q t (h.1, h.2.1) * X t h := fun t h => by
    have mk' : Measurable fun c => k (c, h.2.1) := F.meas.comp measurable_prodMk_right
    have i1 : Integrable (fun c => ρ c * cl lam k m t (h.1, c)) P := iρ.mul_bdd ((cl_meas F mm bm t).comp measurable_prodMk_left).aestronglyMeasurable (Filter.Eventually.of_forall fun c => cl_bd F mm bm t _)
    have i2 : Integrable (fun c => ρ c * k (c, h.2.1)) P := iρ.mul_bdd mk'.aestronglyMeasurable (Filter.Eventually.of_forall fun c => kD F _)
    have e1 : ∀ c, ρ c * T (t + 1) (h, c) - ρ c * T t (h.1, c) = ρ c * cl lam k m t (h.1, c) + (ρ c * k (c, h.2.1)) * (X t h / Q t (h.1, h.2.1)) := fun c => by
      have : T (t + 1) (h, c) = T t (h.1, c) + cl lam k m t (h.1, c) + k (c, h.2.1) / Q t (h.1, h.2.1) * X t h := rfl
      rw [this]; ring
    change ∫ c, ρ c * T (t + 1) (h, c) ∂P - ∫ c, ρ c * T t (h.1, c) ∂P = _
    rw [← integral_sub (iρT _ _) (iρT _ _)]
    simp only [e1]
    rw [integral_add i1 (i2.mul_const _), integral_mul_const, cl_mix F mm bm h.1 mρ ρL]
    ring
  -- means over the life
  have hm : ∀ t, mean μ q π (t + 1) (fun h => ∫ z, m t (h.1, z) ∂π t h.1) = mean μ q π (t + 1) fun h => m t (h.1, h.2.1) := fun t => by
    have mJ : Measurable fun p : Past S A O t => ∫ z, m t (p, z) ∂π t p := by
      simp only [hlaw]; exact pm (f := fun y => Q t y * m t y) ((hQok t).1.mul (mm t))
    rw [mean_past (f := fun p => ∫ z, m t (p, z) ∂π t p) mJ, mean_act (mm t) (bm t)]
  have mJ' : ∀ t, Measurable fun p : Past S A O t => ∫ z, m t (p, z) ∂π t p := fun t => by
    simp only [hlaw]; exact pm (f := fun y => Q t y * m t y) ((hQok t).1.mul (mm t))
  have bJ' : ∀ t p, |∫ z, m t (p, z) ∂π t p| ≤ K := fun t p => by
    refine abs_integral_le_integral_abs.trans ((integral_mono (ib (B := K) ((continuous_abs.measurable.comp ((mm t).comp measurable_prodMk_left))) fun z => by rw [Function.comp, abs_abs]; exact bm t _) (integrable_const K) fun z => bm t _).trans (by simp))
  have bX2 : ∀ t h, |X t h ^ 2 / Q t (h.1, h.2.1)| ≤ (K + K) ^ 2 / γ := fun t h => by
    rw [abs_div, abs_pow, abs_of_pos (Q0 _ _)]
    exact div_le_div₀ (by positivity) (pow_le_pow_left₀ (abs_nonneg _) (bX t h) 2) F.pos ((hQok t).2.1 _).1
  have mX2 : ∀ t, Measurable fun h => X t h ^ 2 / Q t (h.1, h.2.1) := fun t => ((mX t).pow_const 2).div (mQh t)
  have m1 : ∀ t, mean μ q π (t + 1) (Φ (t + 1)) - mean μ q π t (Φ t) ≤ η * mean μ q π (t + 1) (g t) + η ^ 2 * (D * mean μ q π (t + 1) fun h => X t h ^ 2 / Q t (h.1, h.2.1)) := fun t => by
    rw [← mean_past (mΦ t), ← mean_sub (int_bd (mΦ _) (bΦ _)) (int_bd (f := fun h : Past S A O (t + 1) => Φ t h.1) ((mΦ t).comp (past_meas t)) fun h => bΦ t _)]
    have i1 : Integrable (fun x : Θ × Past S A O (t + 1) => ∫ z, m t (x.2.1, z) ∂π t x.2.1) (life μ q π (t + 1)) := int_bd (f := fun h : Past S A O (t + 1) => ∫ z, m t (h.1, z) ∂π t h.1) ((mJ' t).comp (past_meas t)) fun h => bJ' t _
    have i2 := int_bd (μ := μ) (q := q) (π := π) (mX t) (bX t)
    have i3 := int_bd (μ := μ) (q := q) (π := π) (mX2 t) (bX2 t)
    have i4 := int_bd (μ := μ) (q := q) (π := π) (f := fun h : Past S A O (t + 1) => m t (h.1, h.2.1)) ((mm t).comp (act_meas t)) fun h => bm t _
    refine (integral_mono ((int_bd (mΦ _) (bΦ _)).sub (int_bd (f := fun h : Past S A O (t + 1) => Φ t h.1) ((mΦ t).comp (past_meas t)) fun h => bΦ t _)) (((i1.add i2).const_mul η).add ((i3.const_mul D).const_mul (η ^ 2))) fun x => hstep t x.2).trans (le_of_eq ?_)
    have e1 : mean μ q π (t + 1) (X t) = mean μ q π (t + 1) (g t) - mean μ q π (t + 1) fun h => m t (h.1, h.2.1) := mean_sub (int_bd (mg t) (bg t)) i4
    have e2 : ∫ x : Θ × Past S A O (t + 1), (∫ z, m t (x.2.1, z) ∂π t x.2.1 + X t x.2) ∂life μ q π (t + 1) = mean μ q π (t + 1) (g t) := by
      have e3 := hm t
      rw [integral_add i1 i2]
      change mean μ q π (t + 1) (fun h => ∫ z, m t (h.1, z) ∂π t h.1) + mean μ q π (t + 1) (X t) = _
      rw [e3, e1]; ring
    rw [← e2, mean, ← integral_const_mul, ← integral_const_mul, ← integral_const_mul]
    exact integral_add ((i1.add i2).const_mul η) ((i3.const_mul D).const_mul (η ^ 2))
  set ν := lam.withDensity fun z => ENNReal.ofReal (kρ z) with hν
  have kρ0 : ∀ z, 0 ≤ kρ z := fun z => F.pos.le.trans (bkρ z).1
  have pν : IsProbabilityMeasure ν := ⟨by
    rw [hν, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ, ← ofReal_integral_eq_lintegral_ofReal (ib mkρ (B := D) fun z => by rw [abs_of_nonneg (kρ0 z)]; exact (bkρ z).2) (Filter.Eventually.of_forall kρ0), kρ1, ENNReal.ofReal_one]⟩
  have m2 : ∀ t, mean μ q π (t + 1) (G (t + 1)) - mean μ q π t (G t) = mean μ q (instead π ν t) (t + 1) (g t) := fun t => by
    have hI : ∀ s, IsMarkovKernel (instead π ν t s) := fun s => by unfold instead; split_ifs; exacts [inferInstance, hM s]
    have mR : Measurable fun y : Past S A O t × A => kρ y.2 / Q t y := (mkρ.comp measurable_snd).div (hQok t).1
    have bR : ∀ y : Past S A O t × A, |kρ y.2 / Q t y| ≤ D / γ := fun y => by
      rw [abs_div, abs_of_nonneg (kρ0 _), abs_of_pos (Q0 _ _)]; exact div_le_div₀ hD (bkρ _).2 F.pos ((hQok t).2.1 _).1
    have h1 : mean μ q (instead π ν t) (t + 1) (g t) = mean μ q π (t + 1) fun h => kρ h.2.1 / Q t (h.1, h.2.1) * g t h := by
      refine mean_once (π := π) (π' := instead π ν t) (R := fun y => kρ y.2 / Q t y) (fun s hs => ite_eq_right hs.ne) mR (fun y => div_nonneg (kρ0 _) (Q0 _ _).le) (fun p => ?_) (g t)
      have h2 : Measurable fun z => ENNReal.ofReal (Q t (p, z)) := ((hQok t).1.comp measurable_prodMk_left).ennreal_ofReal
      have h3 : Measurable fun z => ENNReal.ofReal (kρ z / Q t (p, z)) := (mR.comp (measurable_prodMk_left (x := p))).ennreal_ofReal
      have h4 : instead π ν t t = Kernel.const _ ν := ite_eq_left rfl
      rw [h4, Kernel.const_apply, hπ, learner_eq F mm bm mg bg hη, ← withDensity_mul _ h2 h3, hν]
      congr 1; funext z
      rw [Pi.mul_apply, ← ENNReal.ofReal_mul (Q0 _ _).le, mul_div_cancel₀ _ (Q0 _ _).ne']
    have mJ : Measurable fun p : Past S A O t => ∫ z, kρ z * m t (p, z) ∂lam := pm (f := fun y : Past S A O t × A => kρ y.2 * m t y) ((mkρ.comp measurable_snd).mul (mm t))
    have h5 : mean μ q π (t + 1) (fun h => kρ h.2.1 / Q t (h.1, h.2.1) * m t (h.1, h.2.1)) = mean μ q π (t + 1) fun h => ∫ z, kρ z * m t (h.1, z) ∂lam := by
      rw [mean_past (f := fun p => ∫ z, kρ z * m t (p, z) ∂lam) mJ, mean_act (ψ := fun y => kρ y.2 / Q t y * m t y) (L := D / γ * K) (mR.mul (mm t)) fun y => by rw [abs_mul]; exact mul_le_mul (bR y) (bm t y) (abs_nonneg _) (div_nonneg hD F.pos.le)]
      congr 1; funext p; rw [hlaw]
      refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
      beta_reduce; rw [← mul_assoc, mul_div_cancel₀ _ (Q0 _ _).ne']
    have mRh : Measurable fun h : Past S A O (t + 1) => kρ h.2.1 / Q t (h.1, h.2.1) := mR.comp (act_meas t)
    have b1 : ∀ h : Past S A O (t + 1), |kρ h.2.1 / Q t (h.1, h.2.1) * g t h| ≤ D / γ * K := fun h => by rw [abs_mul]; exact mul_le_mul (bR (h.1, h.2.1)) (bg _ _) (abs_nonneg _) (div_nonneg hD F.pos.le)
    have b2 : ∀ h : Past S A O (t + 1), |kρ h.2.1 / Q t (h.1, h.2.1) * m t (h.1, h.2.1)| ≤ D / γ * K := fun h => by rw [abs_mul]; exact mul_le_mul (bR (h.1, h.2.1)) (bm _ _) (abs_nonneg _) (div_nonneg hD F.pos.le)
    have b3 : ∀ h : Past S A O (t + 1), |kρ h.2.1 / Q t (h.1, h.2.1) * X t h| ≤ D / γ * (K + K) := fun h => by rw [abs_mul]; exact mul_le_mul (bR (h.1, h.2.1)) (bX _ _) (abs_nonneg _) (div_nonneg hD F.pos.le)
    have bJ : ∀ p : Past S A O t, |∫ z, kρ z * m t (p, z) ∂lam| ≤ D * K := fun p => by
      have h7 : ∀ z, |kρ z * m t (p, z)| ≤ D * K := fun z => by rw [abs_mul, abs_of_nonneg (kρ0 z)]; exact mul_le_mul (bkρ z).2 (bm _ _) (abs_nonneg _) hD
      have m7 : Measurable fun z => kρ z * m t (p, z) := mkρ.mul ((mm t).comp measurable_prodMk_left)
      exact abs_integral_le_integral_abs.trans ((integral_mono (ib m7 h7).abs (integrable_const _) h7).trans (by simp))
    have h6 : mean μ q π (t + 1) (fun h => kρ h.2.1 / Q t (h.1, h.2.1) * X t h) = mean μ q π (t + 1) (fun h => kρ h.2.1 / Q t (h.1, h.2.1) * g t h) - mean μ q π (t + 1) fun h => kρ h.2.1 / Q t (h.1, h.2.1) * m t (h.1, h.2.1) := by
      rw [← mean_sub (a := fun h : Past S A O (t + 1) => kρ h.2.1 / Q t (h.1, h.2.1) * g t h) (b := fun h : Past S A O (t + 1) => kρ h.2.1 / Q t (h.1, h.2.1) * m t (h.1, h.2.1)) (int_bd (mRh.mul (mg t)) b1) (int_bd (mRh.mul ((mm t).comp (act_meas t))) b2)]
      congr 1; funext h; rw [hX]; ring
    rw [← mean_past (mG t), ← mean_sub (int_bd (mG _) (bG _)) (int_bd (f := fun h : Past S A O (t + 1) => G t h.1) ((mG t).comp (past_meas t)) fun h => bG t _)]
    simp only [gstep]
    rw [mean_add (a := fun h : Past S A O (t + 1) => ∫ z, kρ z * m t (h.1, z) ∂lam) (b := fun h : Past S A O (t + 1) => kρ h.2.1 / Q t (h.1, h.2.1) * X t h) (int_bd (mJ.comp (past_meas t)) fun h => bJ _) (int_bd (mRh.mul (mX t)) b3), h6, h5, h1]
    ring
  -- all steps together
  have s1 : mean μ q π N (Φ N) ≤ ∑ t ∈ range N, (η * mean μ q π (t + 1) (g t) + η ^ 2 * (D * mean μ q π (t + 1) fun h => X t h ^ 2 / Q t (h.1, h.2.1))) := by
    have h1 := sum_le_sum fun t (_ : t ∈ range N) => m1 t
    rw [sum_range_sub fun t => mean μ q π t (Φ t)] at h1
    have h2 : mean μ q π 0 (Φ 0) = 0 := by
      have : ∀ p, Φ 0 p = 0 := fun p => by simp [hΦ, hT, tot]
      simp [mean, this]
    linarith
  have s2 : mean μ q π N (G N) = ∑ t ∈ range N, mean μ q (instead π ν t) (t + 1) (g t) := by
    rw [← sum_congr rfl fun t _ => m2 t, sum_range_sub fun t => mean μ q π t (G t)]
    have h2 : mean μ q π 0 (G 0) = 0 := by
      have : ∀ p, G 0 p = 0 := fun p => by simp [hG, hT, tot]
      simp [mean, this]
    linarith
  have s3 : η * mean μ q π N (G N) - ∫ c, ρ c * Real.log (ρ c) ∂P ≤ mean μ q π N (Φ N) := by
    have hP := life_prob (μ := μ) (q := q) (π := π) N
    have h1 := integral_mono (((int_bd (μ := μ) (q := q) (π := π) (mG N) (bG N)).const_mul η).sub (integrable_const (∫ c, ρ c * Real.log (ρ c) ∂P))) (int_bd (mΦ N) (bΦ N)) fun x => compare (mTp N x.2) (fun c => bT N (x.2, c)) hη mρ ρ0 ρL iK ρ1
    have h2 : ∫ x : Θ × Past S A O N, (η * G N x.2 - ∫ c, ρ c * Real.log (ρ c) ∂P) ∂life μ q π N = η * mean μ q π N (G N) - ∫ c, ρ c * Real.log (ρ c) ∂P := by
      rw [integral_sub ((int_bd (mG N) (bG N)).const_mul η) (integrable_const _), integral_const_mul]; simp [mean]
    rw [← h2]; exact h1
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum] at s1
  rw [s2] at s3
  have h9 := s3.trans s1
  change _ - ∑ t ∈ range N, mean μ q π (t + 1) (g t) ≤ _
  set a := ∑ t ∈ range N, mean μ q (instead π ν t) (t + 1) (g t)
  set b := ∑ t ∈ range N, mean μ q π (t + 1) (g t)
  set v := ∑ t ∈ range N, mean μ q π (t + 1) fun h => X t h ^ 2 / Q t (h.1, h.2.1)
  set kl := ∫ c, ρ c * Real.log (ρ c) ∂P
  change a - b ≤ kl / η + η * D * v
  have h10 : η * (a - b) ≤ η * (kl / η + η * D * v) := by
    have : η * (kl / η + η * D * v) = kl + η ^ 2 * (D * v) := by field_simp
    rw [this]; linarith
  exact le_of_mul_le_mul_left h10 hη0
omit F mm bm hη mg bg in
lemma spread_aux {μ : Measure (Θ × S)} {q : World Θ S A O} {π : Policy S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (π t)] {V : ℝ≥0∞} {t : ℕ}
    {w : Past S A O t × A → ℝ≥0∞} (mw : Measurable w) (hπ : ∀ h, π t h = lam.withDensity fun z => w (h, z)) {Y : Past S A O (t + 1) → ℝ≥0∞} (mY : Measurable Y)
    (hs : ∀ (x : Θ × Past S A O t) (a : A), w (x.2, a) * ∫⁻ o, Y (x.2, (a, o)) ∂q t (x, a) ≤ V) : ∫⁻ x, Y x.2 ∂life μ q π (t + 1) ≤ V := by
  have mf : Measurable fun x : Θ × Past S A O (t + 1) => Y x.2 := mY.comp measurable_snd
  rw [lint_succ t mf]
  have pL : IsProbabilityMeasure (life μ q π t) := life_prob t
  have h1 : ∀ x : Θ × Past S A O t, ∫⁻ a, ∫⁻ o, Y (x.2, (a, o)) ∂q t (x, a) ∂π t x.2 ≤ V := fun x => by
    have mA' : Measurable fun a => ∫⁻ o, Y (x.2, (a, o)) ∂q t (x, a) := (inner_meas (q := q) t mf).comp measurable_prodMk_left
    have mq : Measurable fun a => w (x.2, a) := mw.comp measurable_prodMk_left
    rw [hπ, lintegral_withDensity_eq_lintegral_mul _ mq mA']
    exact (lintegral_mono (hs x)).trans (by simp)
  exact (lintegral_mono h1).trans (by simp)

omit F mm bm hη mg bg in
/-- The mean of a squared surprise over the density of the draw is at most what the square is in the mean for one draw: rare draws are counted for more, but are rarer by as much. -/
lemma spread {μ : Measure (Θ × S)} {q : World Θ S A O} {π : Policy S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (π t)] {V : ℝ} (hV : 0 ≤ V) {t : ℕ}
    {w : Past S A O t × A → ℝ} (mw : Measurable w) (w0 : ∀ y, 0 < w y) (hπ : ∀ h, π t h = lam.withDensity fun z => ENNReal.ofReal (w (h, z))) {X : Past S A O (t + 1) → ℝ} (mX : Measurable X)
    (hs : ∀ (x : Θ × Past S A O t) (a : A), ∫⁻ o, ENNReal.ofReal (X (x.2, (a, o)) ^ 2) ∂q t (x, a) ≤ ENNReal.ofReal V) :
    mean μ q π (t + 1) (fun h => X h ^ 2 / w (h.1, h.2.1)) ≤ V := by
  have mY : Measurable fun h : Past S A O (t + 1) => X h ^ 2 / w (h.1, h.2.1) := (mX.pow_const 2).div (mw.comp (by fun_prop))
  have h1 := spread_aux (μ := μ) (q := q) (lam := lam) (V := ENNReal.ofReal V) (w := fun y => ENNReal.ofReal (w y)) mw.ennreal_ofReal hπ (Y := fun h => ENNReal.ofReal (X h ^ 2 / w (h.1, h.2.1))) mY.ennreal_ofReal fun x a => by
    have mo : Measurable fun o => ENNReal.ofReal (X (x.2, (a, o)) ^ 2) := by
      have h5 : Measurable fun o => X (x.2, (a, o)) := mX.comp (Measurable.prodMk measurable_const (Measurable.prodMk measurable_const measurable_id))
      exact (h5.pow_const 2).ennreal_ofReal
    have h4 : ∀ o, ENNReal.ofReal (X (x.2, (a, o)) ^ 2 / w (x.2, a)) = ENNReal.ofReal (w (x.2, a))⁻¹ * ENNReal.ofReal (X (x.2, (a, o)) ^ 2) := fun o => by
      rw [← ENNReal.ofReal_mul (inv_nonneg.2 (w0 _).le), div_eq_inv_mul]
    simp only [h4]
    rw [lintegral_const_mul _ mo, ← mul_assoc, ← ENNReal.ofReal_mul (w0 _).le, mul_inv_cancel₀ (w0 _).ne', ENNReal.ofReal_one, one_mul]
    exact hs x a
  rw [mean, integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun x => div_nonneg (sq_nonneg _) (w0 _).le) (mY.comp measurable_snd).aestronglyMeasurable]
  exact ENNReal.toReal_le_of_le_ofReal hV h1

/-- **The loss of one life in one number.** `N` draws, `D` the most that a law of the draw exceeds the broad one, `J` nats from the first law to the best, `s` the spread of the surprise, error of the claims in it. With the step `√(J / (N D)) / s`, if that is small enough, the loss is at most `2 s √(N D J)`. -/
theorem one_life_rate {μ : Measure (Θ × S)} {q : World Θ S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] {N : ℕ} {s J : ℝ} (hs0 : 0 < s) (hJ0 : 0 < J) (hND : 0 < N * D)
    (hηJ : η = √(J / (N * D)) / s) (hη1 : η * (D / γ * (K + K)) ≤ 1)
    (hs : ∀ t (x : Θ × Past S A O t) (a : A), ∫⁻ o, ENNReal.ofReal ((g t (x.2, (a, o)) - m t (x.2, a)) ^ 2) ∂q t (x, a) ≤ ENNReal.ofReal (s ^ 2))
    {ρ : C → ℝ} (mρ : Measurable ρ) {L : ℝ} (ρ0 : ∀ c, 0 < ρ c) (ρL : ∀ c, |ρ c| ≤ L) (iK : Integrable (fun c => ρ c * Real.log (ρ c)) P) (ρ1 : ∫ c, ρ c ∂P = 1) (hJ : ∫ c, ρ c * Real.log (ρ c) ∂P ≤ J) :
    ∑ t ∈ range N, mean μ q (instead (learner P lam k m g η) (lam.withDensity fun z => ENNReal.ofReal (∫ c, ρ c * k (c, z) ∂P)) t) (t + 1) (g t) - worth μ q (learner P lam k m g η) g N ≤ 2 * s * √(N * D * J) := by
  have r0 : 0 < √(J / (N * D)) := Real.sqrt_pos.2 (div_pos hJ0 hND)
  have hη0 : 0 < η := hηJ ▸ div_pos r0 hs0
  refine (one_life F mm bm mg bg hη hη0 hη1 mρ ρ0 ρL iK ρ1 N).trans ?_
  have hM : ∀ t, IsMarkovKernel (learner P lam k m g η t) := learner_markov F mm bm mg bg hη
  have h0 : ∀ t, mean μ q (learner P lam k m g η) (t + 1) (fun h => (g t h - m t (h.1, h.2.1)) ^ 2 / law P lam k m g η t (h.1, h.2.1)) ≤ s ^ 2 := fun t => by
    obtain ⟨mQ, bQ, -⟩ := law_ok (P := P) F mm bm mg bg hη t
    exact spread (X := fun h : Past S A O (t + 1) => g t h - m t (h.1, h.2.1)) (sq_nonneg s) mQ (fun y => F.pos.trans_le (bQ y).1) (learner_eq F mm bm mg bg hη t) ((mg t).sub ((mm t).comp (by fun_prop))) (hs t)
  have h1 := sum_le_sum fun t (_ : t ∈ range N) => h0 t
  rw [sum_const, card_range, nsmul_eq_mul] at h1
  have N0 : 0 < (N : ℝ) := (Nat.cast_nonneg N).lt_of_ne fun h => by rw [← h, zero_mul] at hND; exact hND.false
  have D0 : 0 < D := pos_of_mul_pos_right hND N0.le |>.trans_le le_rfl
  have h2 : √(N * D * J) = √(J / (N * D)) * (N * D) := by
    rw [show N * D * J = J / (N * D) * (N * D) ^ 2 by field_simp, Real.sqrt_mul (div_pos hJ0 hND).le, Real.sqrt_sq hND.le]
  have h3 : J = √(J / (N * D)) ^ 2 * (N * D) := by rw [Real.sq_sqrt (div_pos hJ0 hND).le]; field_simp
  calc _ ≤ J / η + η * D * (N * s ^ 2) := add_le_add (div_le_div_of_nonneg_right hJ hη0.le) (mul_le_mul_of_nonneg_left h1 (mul_pos hη0 D0).le)
    _ = 2 * s * √(N * D * J) := by
      rw [h2, hηJ]
      set w := √(J / (N * D))
      rw [h3]; field_simp; ring
end Learner

/-! ### What drift leaves of it -/

/-- What the `k`-th draw of the same kind pays: nothing before it was practised `τ` times, then 1. -/
def grown (τ k : ℕ) : ℝ := if k < τ then 0 else 1

/-- **Against the draws as things stood, a life may be faultless and lose half.** Beside `grown` there is a draw that always pays 1/2. The life that always makes that one loses nothing in the sense of `one_life`: at each moment the other would have paid 0, for it was never practised. Had the other been made from the start, the life would have earned `N - τ` in place of `N / 2`. -/
theorem drift {τ N : ℕ} (hτ : 0 < τ) (hN : τ ≤ N) : ∑ _t ∈ range N, (grown τ 0 - 1 / 2) = -(N / 2 : ℝ) ∧ ∑ t ∈ range N, grown τ t = N - τ := by
  constructor
  · simp [grown, hτ]; ring
  · obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le hN
    have h0 : ∀ t ∈ range τ, grown τ t = 0 := fun t ht => ite_eq_left (mem_range.1 ht)
    have h1 : ∀ t ∈ range n, grown τ (τ + t) = 1 := fun t _ => ite_eq_right (by omega)
    rw [sum_range_add, sum_eq_zero h0, sum_congr rfl h1]
    simp
end DrawLaw
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.DrawLaw.mixed
#print axioms Bamdp.WholeLife.DrawLaw.weigh
#print axioms Bamdp.WholeLife.DrawLaw.one_life
#print axioms Bamdp.WholeLife.DrawLaw.spread
#print axioms Bamdp.WholeLife.DrawLaw.one_life_rate
#print axioms Bamdp.WholeLife.DrawLaw.drift
