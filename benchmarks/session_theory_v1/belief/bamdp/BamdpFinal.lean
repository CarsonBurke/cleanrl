import BamdpBelief

/-!
# The Bayes-adaptive problem is an ordinary one on the memory, and what an imperfect `Q` costs there

Everything here is stated with densities. `bayesReturn` and `bayesMean` are defined by drawing a world `θ` from the prior and
living in it; `pred` does not occur in them. `V`, `Qopt`, `bellmanErr` use only the memory, `pred` and `upd`.
Steps left are counted by `n`, the current one included. `γ = 1` is the plain sum.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp

variable {Θ S Z A O : Type*} [MeasurableSpace Θ] [MeasurableSpace S] [MeasurableSpace Z] [MeasurableSpace A] [MeasurableSpace O]

section Mix

variable {κ : Kernel Θ O} [IsMarkovKernel κ] {ρ : Measure Θ} [SFinite ρ] {f : O → ℝ}

lemma integral_mix (hf : Integrable f (κ ∘ₘ ρ)) : ∫ o, f o ∂(κ ∘ₘ ρ) = ∫ θ, ∫ o, f o ∂(κ θ) ∂ρ := by
  rw [Measure.comp_eq_comp_const_apply] at hf ⊢
  exact ProbabilityTheory.Kernel.integral_comp hf

lemma integrable_mix (hf : Integrable f (κ ∘ₘ ρ)) : Integrable (fun θ => ∫ o, f o ∂(κ θ)) ρ := by
  rw [Measure.comp_eq_comp_const_apply] at hf
  exact hf.integral_comp

end Mix

/-- The data. `lik` is the true world, a function of the physical state only; `belief` is the density a memory stands for. -/
structure DensityModel (ν : Measure Θ) (μ : Measure O) (S Z A : Type*) [MeasurableSpace S] [MeasurableSpace Z]
    [MeasurableSpace A] where
  lik : Θ → S → A → O → ℝ
  lik_meas : Measurable fun p : (Θ × (S × A)) × O => lik p.1.1 p.1.2.1 p.1.2.2 p.2
  lik_nonneg : ∀ θ s a o, 0 ≤ lik θ s a o
  lik_one : ∀ θ s a, ∫ o, lik θ s a o ∂μ = 1
  move : S → A → O → S
  move_meas : Measurable fun p : (S × A) × O => move p.1.1 p.1.2 p.2
  belief : Z → Θ → ℝ
  belief_meas : Measurable fun p : Z × Θ => belief p.1 p.2
  belief_nonneg : ∀ z θ, 0 ≤ belief z θ
  belief_one : ∀ z, ∫ θ, belief z θ ∂ν = 1
  pred : Z → A → O → ℝ
  pred_meas : Measurable fun p : (Z × A) × O => pred p.1.1 p.1.2 p.2
  pred_nonneg : ∀ z a o, 0 ≤ pred z a o
  pred_one : ∀ z a, ∫ o, pred z a o ∂μ = 1
  upd : Z → A → O → Z
  upd_meas : Measurable fun p : (Z × A) × O => upd p.1.1 p.1.2 p.2
  phys : Z → S
  phys_meas : Measurable phys
  phys_upd : ∀ z a o, phys (upd z a o) = move (phys z) a o
  bayes : ∀ z a θ o, belief z θ * lik θ (phys z) a o = pred z a o * belief (upd z a o) θ

section DensityKernel

variable {X : Type*} [MeasurableSpace X] (μ : Measure O) [SFinite μ]

/-- The kernel with density `f` against `μ`. -/
noncomputable def densKer (f : X → O → ℝ) : Kernel X O :=
  Kernel.withDensity (Kernel.const X μ) fun x o => ENNReal.ofReal (f x o)

variable {μ} {f : X → O → ℝ} (hf : Measurable fun p : X × O => f p.1 p.2)
include hf

lemma densKer_apply (x : X) : densKer μ f x = μ.withDensity fun o => ENNReal.ofReal (f x o) := by
  rw [densKer, Kernel.withDensity_apply _ hf.ennreal_ofReal, Kernel.const_apply]

lemma measurable_section (x : X) : Measurable (f x) := hf.comp (measurable_const.prodMk measurable_id)

lemma lintegral_densKer (x : X) {F : O → ℝ≥0∞} (hF : Measurable F) :
    ∫⁻ o, F o ∂(densKer μ f x) = ∫⁻ o, ENNReal.ofReal (f x o) * F o ∂μ := by
  rw [densKer_apply hf, lintegral_withDensity_eq_lintegral_mul _ (measurable_section hf x).ennreal_ofReal hF]
  rfl

lemma integral_densKer (h0 : ∀ x o, 0 ≤ f x o) (x : X) (F : O → ℝ) :
    ∫ o, F o ∂(densKer μ f x) = ∫ o, F o * f x o ∂μ := by
  rw [densKer_apply hf, integral_withDensity_eq_integral_toReal_smul (measurable_section hf x).ennreal_ofReal
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun o => ?_)
  simp [ENNReal.toReal_ofReal (h0 x o), mul_comm]

lemma markov_densKer (h0 : ∀ x o, 0 ≤ f x o) (h1 : ∀ x, ∫ o, f x o ∂μ = 1) : IsMarkovKernel (densKer μ f) := by
  refine ⟨fun x => ⟨?_⟩⟩
  have hi : Integrable (f x) μ := Integrable.of_integral_ne_zero (by rw [h1]; exact one_ne_zero)
  rw [densKer_apply hf, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
    ← ofReal_integral_eq_lintegral_ofReal hi (Filter.Eventually.of_forall (h0 x)), h1, ENNReal.ofReal_one]

end DensityKernel

namespace DensityModel

variable {ν : Measure Θ} {μ : Measure O} [SigmaFinite ν] [SigmaFinite μ] (D : DensityModel ν μ S Z A)

/-- `lik` with the world, state and action bundled. -/
def likU (x : Θ × (S × A)) (o : O) : ℝ := D.lik x.1 x.2.1 x.2.2 o

/-- `pred` with the memory and action bundled. -/
def predU (x : Z × A) (o : O) : ℝ := D.pred x.1 x.2 o

lemma likU_meas : Measurable fun p : (Θ × (S × A)) × O => D.likU p.1 p.2 := D.lik_meas

lemma predU_meas : Measurable fun p : (Z × A) × O => D.predU p.1 p.2 := D.pred_meas

/-- The true worlds, as one kernel. -/
noncomputable def likK : Kernel (Θ × (S × A)) O := densKer μ D.likU

/-- The beliefs, as a kernel. -/
noncomputable def postK : Kernel Z Θ := densKer ν D.belief

/-- The predictions, as a kernel. -/
noncomputable def predK : Kernel (Z × A) O := densKer μ D.predU

instance : IsMarkovKernel D.likK := markov_densKer D.likU_meas (fun _ _ => D.lik_nonneg _ _ _ _) fun _ => D.lik_one _ _ _

instance : IsMarkovKernel D.postK := markov_densKer D.belief_meas D.belief_nonneg D.belief_one

instance : IsMarkovKernel D.predK := markov_densKer D.predU_meas (fun _ _ => D.pred_nonneg _ _ _) fun _ => D.pred_one _ _

lemma upd_meas' (z : Z) (a : A) : Measurable (D.upd z a) :=
  D.upd_meas.comp (f := fun o => ((z, a), o)) (measurable_const.prodMk measurable_id)

lemma pred_meas' (z : Z) (a : A) : Measurable (D.pred z a) := measurable_section D.predU_meas (z, a)

lemma lintegral_likK (θ : Θ) (s : S) (a : A) {F : O → ℝ≥0∞} (hF : Measurable F) :
    ∫⁻ o, F o ∂(D.likK (θ, (s, a))) = ∫⁻ o, ENNReal.ofReal (D.lik θ s a o) * F o ∂μ :=
  lintegral_densKer D.likU_meas _ hF

lemma lintegral_postK (z : Z) {F : Θ → ℝ≥0∞} (hF : Measurable F) :
    ∫⁻ θ, F θ ∂(D.postK z) = ∫⁻ θ, ENNReal.ofReal (D.belief z θ) * F θ ∂ν :=
  lintegral_densKer D.belief_meas _ hF

lemma lintegral_predK (z : Z) (a : A) {F : O → ℝ≥0∞} (hF : Measurable F) :
    ∫⁻ o, F o ∂(D.predK (z, a)) = ∫⁻ o, ENNReal.ofReal (D.pred z a o) * F o ∂μ :=
  lintegral_densKer D.predU_meas _ hF

/-- Bayes' rule for densities, integrated against any test function. -/
lemma bayes_test (z : Z) (a : A) {F : Θ × O → ℝ≥0∞} (hF : Measurable F) :
    ∫⁻ θ, ∫⁻ o, F (θ, o) ∂(D.likK (θ, (D.phys z, a))) ∂(D.postK z)
      = ∫⁻ o, ∫⁻ θ, F (θ, o) ∂(D.postK (D.upd z a o)) ∂(D.predK (z, a)) := by
  have hl : Measurable fun q : Θ × O => D.lik q.1 (D.phys z) a q.2 :=
    D.lik_meas.comp (f := fun q : Θ × O => ((q.1, (D.phys z, a)), q.2))
      ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
  have hb : Measurable (D.belief z) := measurable_section D.belief_meas z
  have hbu : Measurable fun q : O × Θ => D.belief (D.upd z a q.1) q.2 :=
    D.belief_meas.comp (((D.upd_meas' z a).comp measurable_fst).prodMk measurable_snd)
  have hF1 : ∀ θ, Measurable fun o => F (θ, o) := fun θ => hF.comp (measurable_const.prodMk measurable_id)
  have hF2 : ∀ o, Measurable fun θ => F (θ, o) := fun o => hF.comp (measurable_id.prodMk measurable_const)
  have m1 : Measurable fun θ => ∫⁻ o, ENNReal.ofReal (D.lik θ (D.phys z) a o) * F (θ, o) ∂μ :=
    (hl.ennreal_ofReal.mul hF).lintegral_prod_right'
  have m2 : Measurable fun o => ∫⁻ θ, ENNReal.ofReal (D.belief (D.upd z a o) θ) * F (θ, o) ∂ν :=
    (hbu.ennreal_ofReal.mul (hF.comp measurable_swap)).lintegral_prod_right'
  simp only [D.lintegral_likK _ _ _ (hF1 _), D.lintegral_postK _ (hF2 _)]
  rw [D.lintegral_postK z m1, D.lintegral_predK z a m2]
  calc ∫⁻ θ, ENNReal.ofReal (D.belief z θ) * ∫⁻ o, ENNReal.ofReal (D.lik θ (D.phys z) a o) * F (θ, o) ∂μ ∂ν
      = ∫⁻ θ, ∫⁻ o, ENNReal.ofReal (D.belief z θ * D.lik θ (D.phys z) a o) * F (θ, o) ∂μ ∂ν := by
        refine lintegral_congr fun θ => ?_
        rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
        refine lintegral_congr fun o => ?_
        rw [ENNReal.ofReal_mul (D.belief_nonneg _ _), mul_assoc]
    _ = ∫⁻ o, ∫⁻ θ, ENNReal.ofReal (D.belief z θ * D.lik θ (D.phys z) a o) * F (θ, o) ∂ν ∂μ :=
        lintegral_lintegral_swap (((hb.comp measurable_fst).mul hl).ennreal_ofReal.mul hF).aemeasurable
    _ = ∫⁻ o, ENNReal.ofReal (D.pred z a o) * ∫⁻ θ, ENNReal.ofReal (D.belief (D.upd z a o) θ) * F (θ, o) ∂ν ∂μ := by
        refine lintegral_congr fun o => ?_
        rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
        refine lintegral_congr fun θ => ?_
        rw [D.bayes, ENNReal.ofReal_mul (D.pred_nonneg _ _ _), mul_assoc]

/-- Bayes' rule for densities gives Bayes' rule for laws. -/
noncomputable def toModel : Model Θ S Z A O where
  lik := D.likK
  lik_markov := inferInstance
  move := D.move
  move_meas := D.move_meas
  post := D.postK
  post_markov := inferInstance
  pred := D.predK
  pred_markov := inferInstance
  upd := D.upd
  upd_meas := D.upd_meas
  phys := D.phys
  phys_meas := D.phys_meas
  phys_upd := D.phys_upd
  bayes z a := by
    refine Measure.ext_of_lintegral _ fun F hF => ?_
    rw [Measure.lintegral_compProd hF, lintegral_map hF measurable_swap,
      Measure.lintegral_compProd (f := fun q : O × Θ => F q.swap) (hF.comp measurable_swap)]
    exact D.bayes_test z a hF

/-! ### Definitions the statements are about -/

/-- The true world `θ` on physical states: observations have density `lik θ s a`, and `move` gives the next state. -/
noncomputable def world (θ : Θ) : Env S A O := D.toModel.world θ

/-- The memory process: observations have density `pred z a`, and `upd` gives the next memory. -/
noncomputable def memory : Env Z A O := D.toModel.memory

/-- The memory a history leaves behind, computed by `upd` alone. -/
noncomputable def memAfter (z0 : Z) (k : ℕ) (h : Hist A O k) : Z := D.memory.state z0 k h

theorem world_obs (θ : Θ) (s : S) (a : A) :
    (D.world θ).obs (s, a) = μ.withDensity fun o => ENNReal.ofReal (D.lik θ s a o) :=
  densKer_apply D.likU_meas (θ, (s, a))

theorem memory_obs (z : Z) (a : A) :
    D.memory.obs (z, a) = μ.withDensity fun o => ENNReal.ofReal (D.pred z a o) :=
  densKer_apply D.predU_meas (z, a)

/-- Bayes expected return: average over true worlds, weighted by the prior density `belief z0`, of the expected return of `π`
in that world. -/
noncomputable def bayesReturn (r : O → ℝ) (γ : ℝ≥0) (z0 : Z) (N : ℕ) (π : Policy A O) : ℝ :=
  ∫ θ, D.belief z0 θ * (D.world θ).ret (D.phys z0) π r γ N ∂ν

/-- Mean of `F (memory, action)` at step `k` when `π` lives in a true world drawn from the prior. -/
noncomputable def bayesMean (z0 : Z) (π : Policy A O) (k : ℕ) (F : Z → A → ℝ) : ℝ :=
  ∫ θ, D.belief z0 θ * ∫ p, F (D.memAfter z0 k p.1) p.2 ∂((D.world θ).dec (D.phys z0) π k) ∂ν

/-- One-step lookahead on memory. -/
noncomputable def look (r : O → ℝ) (γ : ℝ≥0) (V : Z → ℝ) (z : Z) (a : A) : ℝ :=
  ∫ o, (r o + γ * V (D.upd z a o)) * D.pred z a o ∂μ

/-- `V*_n`: the Bellman recursion on memory. -/
noncomputable def V (r : O → ℝ) (γ : ℝ≥0) : ℕ → Z → ℝ
  | 0, _ => 0
  | n + 1, z => ⨆ a, D.look r γ (V r γ n) z a

/-- `Q*_n`. -/
noncomputable def Qopt (r : O → ℝ) (γ : ℝ≥0) : ℕ → Z → A → ℝ
  | 0, _, _ => 0
  | n + 1, z, a => D.look r γ (D.V r γ n) z a

/-- Bellman error of a table `Q`, with `n` steps left after this one. `claimed Q n z = ⨆ a, Q n z a`, and `0` at `n = 0`. -/
noncomputable def bellmanErr (r : O → ℝ) (γ : ℝ≥0) (Q : ℕ → Z → A → ℝ) (n : ℕ) (z : Z) (a : A) : ℝ :=
  Q (n + 1) z a - D.look r γ (claimed Q n) z a

/-- Play `g` from memory: at step `k` the action is `g (steps left) (memory)`. -/
noncomputable def play (z0 : Z) (N : ℕ) (g : ℕ → Z → A) (hg : ∀ n, Measurable (g n)) : Policy A O :=
  Policy.det (fun k h => g (N - k) (D.memAfter z0 k h)) fun k => (hg _).comp (D.memory.measurable_state z0 k)

/-- The integrability hypothesis: `w n z` bounds the expected absolute return of `n` steps from memory `z`. It may grow
without bound in `z` and with `n`, so it does not force rewards to be bounded. -/
structure Growth (r : O → ℝ) (γ : ℝ≥0) (w : ℕ → Z → ℝ) : Prop where
  meas : ∀ n, Measurable (w n)
  nonneg : ∀ n z, 0 ≤ w n z
  integrable : ∀ n z a, Integrable (fun o => (|r o| + γ * w n (D.upd z a o)) * D.pred z a o) μ
  le : ∀ n z a, ∫ o, (|r o| + γ * w n (D.upd z a o)) * D.pred z a o ∂μ ≤ w (n + 1) z

/-! ### Bridges to the kernel statements -/

variable {D} {r : O → ℝ} {γ : ℝ≥0} {w : ℕ → Z → ℝ} {z0 : Z} {N : ℕ}

lemma look_eq (V : Z → ℝ) (z : Z) (a : A) : D.memory.backup r γ V z a = D.look r γ V z a :=
  integral_densKer D.predU_meas (fun _ _ => D.pred_nonneg _ _ _) (z, a) _

lemma V_eq : ∀ n, D.memory.Vstar r γ n = D.V r γ n
  | 0 => rfl
  | n + 1 => by funext z; simp only [Env.Vstar, V, look_eq, V_eq n]

lemma Qopt_eq : D.memory.Qstar r γ = D.Qopt r γ := by
  funext n z a
  cases n with
  | zero => rfl
  | succ n => simp only [Env.Qstar, Qopt, look_eq, V_eq]

lemma bellmanErr_eq (Q : ℕ → Z → A → ℝ) (n : ℕ) : D.memory.bellmanErr r γ Q n = D.bellmanErr r γ Q n := by
  funext z a; rw [Env.bellmanErr, look_eq, bellmanErr]

lemma Growth.envelope (hw : D.Growth r γ w) (hr : Measurable r) :
    D.memory.Envelope r γ fun n z => ENNReal.ofReal (w n z) where
  meas n := (hw.meas n).ennreal_ofReal
  step n z a := by
    have hu := D.upd_meas' z a
    have hF : Measurable fun o => ‖r o‖ₑ + (γ : ℝ≥0∞) * ENNReal.ofReal (w n (D.upd z a o)) :=
      hr.eNorm.add (((hw.meas n).comp hu).ennreal_ofReal.const_mul _)
    refine le_trans (le_of_eq ?_) (ENNReal.ofReal_le_ofReal (hw.le n z a))
    have h0 : ∀ o, 0 ≤ (|r o| + γ * w n (D.upd z a o)) * D.pred z a o := fun o =>
      mul_nonneg (add_nonneg (abs_nonneg _) (mul_nonneg γ.2 (hw.nonneg _ _))) (D.pred_nonneg _ _ _)
    rw [ofReal_integral_eq_lintegral_ofReal (hw.integrable n z a) (Filter.Eventually.of_forall h0)]
    refine (D.lintegral_predK z a hF).trans (lintegral_congr fun o => ?_)
    have h1 : 0 ≤ (γ : ℝ) * w n (D.upd z a o) := mul_nonneg γ.2 (hw.nonneg _ _)
    rw [mul_comm (|r o| + _), ENNReal.ofReal_mul (D.pred_nonneg _ _ _), ENNReal.ofReal_add (abs_nonneg _) h1,
      ENNReal.ofReal_mul (NNReal.coe_nonneg γ), ENNReal.ofReal_coe_nnreal, Real.eNorm_eq_ofReal_abs]

lemma le_envelope {Q : ℕ → Z → A → ℝ} (hQw : ∀ n z a, |Q n z a| ≤ w n z) (n : ℕ) (z : Z) (a : A) :
    ‖Q n z a‖ₑ ≤ ENNReal.ofReal (w n z) := by
  rw [Real.eNorm_eq_ofReal_abs]; exact ENNReal.ofReal_le_ofReal (hQw n z a)

lemma integral_belief (z : Z) (f : Θ → ℝ) : ∫ θ, f θ ∂(D.toModel.post z) = ∫ θ, D.belief z θ * f θ ∂ν :=
  (integral_densKer D.belief_meas D.belief_nonneg z f).trans (by simp only [mul_comm])

/-- Averages over true worlds of what happens at a decision are averages over the memory process. -/
theorem bayesMean_eq {π : Policy A O} {k : ℕ} {F : Z → A → ℝ} (hF : Measurable fun q : Z × A => F q.1 q.2)
    (hi : Integrable (fun q => F q.1 q.2) (D.memory.visit z0 π k)) :
    D.bayesMean z0 π k F = ∫ q, F q.1 q.2 ∂(D.memory.visit z0 π k) := by
  have hs := D.memory.measurable_sa (A := A) (O := O) z0 k
  let κ : Kernel Θ (Hist A O k × A) := ⟨_, D.toModel.measurable_dec z0 π k⟩
  have : IsMarkovKernel κ := ⟨fun θ => (D.world θ).isProb_dec (D.phys z0) π k⟩
  have hb : κ ∘ₘ D.toModel.post z0 = D.memory.dec z0 π k := D.toModel.bind_dec z0 π k
  rw [Env.visit, integrable_map_measure hF.aestronglyMeasurable hs.aemeasurable] at hi
  rw [Env.visit, integral_map hs.aemeasurable hF.aestronglyMeasurable, ← hb, integral_mix (by rwa [hb]),
    integral_belief]
  rfl

/-! ### 1. The Bayes-adaptive value of every policy is its value in the memory process -/

/-- **Theorem 1.** For every measurable randomized history-dependent policy, the Bayes expected return equals the expected
return in the memory process. -/
theorem bayesReturn_eq (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (z0 : Z) (N : ℕ) (π : Policy A O) :
    D.bayesReturn r γ z0 N π = D.memory.ret z0 π r γ N := by
  let κ : Kernel Θ (Hist A O N) := ⟨_, D.toModel.measurable_law z0 π N⟩
  have : IsMarkovKernel κ := ⟨fun θ => (D.world θ).isProb_law (D.phys z0) π N⟩
  have hb : κ ∘ₘ D.toModel.post z0 = D.memory.law z0 π N := D.toModel.bind_law z0 π N
  have hi := (hw.envelope hr).integrable_sum (x0 := z0) (π := π) hγ hr N 0 ENNReal.ofReal_ne_top
  rw [Env.ret, ← hb, integral_mix (by rwa [hb]), integral_belief]
  rfl

/-- The returns averaged in Theorem 1 are genuine: in almost every world of the prior the return is integrable, and so is
the average. No value comes from an integral that failed to exist. -/
theorem bayesReturn_integrable (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (z0 : Z) (N : ℕ) (π : Policy A O) :
    (∀ᵐ θ ∂(ν.withDensity fun θ => ENNReal.ofReal (D.belief z0 θ)),
      Integrable (fun τ => ∑ i : Fin N, (γ : ℝ) ^ (i : ℕ) * r (τ i).2) ((D.world θ).law (D.phys z0) π N)) ∧
    Integrable (fun θ => (D.world θ).ret (D.phys z0) π r γ N) (ν.withDensity fun θ => ENNReal.ofReal (D.belief z0 θ)) := by
  let κ : Kernel Θ (Hist A O N) := ⟨_, D.toModel.measurable_law z0 π N⟩
  have : IsMarkovKernel κ := ⟨fun θ => (D.world θ).isProb_law (D.phys z0) π N⟩
  have hb : κ ∘ₘ D.toModel.post z0 = D.memory.law z0 π N := D.toModel.bind_law z0 π N
  have hi := (hw.envelope hr).integrable_sum (x0 := z0) (π := π) hγ hr N 0 ENNReal.ofReal_ne_top
  rw [← hb] at hi
  have hp : D.toModel.post z0 = ν.withDensity fun θ => ENNReal.ofReal (D.belief z0 θ) := densKer_apply D.belief_meas z0
  rw [← hp]
  exact ⟨((Measure.integrable_comp_iff hi.1).1 hi).1, integrable_mix hi⟩

/-- **The memory carries the posterior.** For every policy, world event `T` and history event `H`: the prior-weighted chance
that the world is in `T` and the history in `H` is the average, over memory-process histories in `H`, of the mass that the
belief stored in the final memory gives to `T`. -/
theorem memAfter_is_posterior (z0 : Z) (π : Policy A O) (k : ℕ) {T : Set Θ} (hT : MeasurableSet T)
    {H : Set (Hist A O k)} (hH : MeasurableSet H) :
    ∫⁻ θ in T, (D.world θ).law (D.phys z0) π k H ∂(ν.withDensity fun θ => ENNReal.ofReal (D.belief z0 θ))
      = ∫⁻ h in H, (∫⁻ θ in T, ENNReal.ofReal (D.belief (D.memAfter z0 k h) θ) ∂ν) ∂(D.memory.law z0 π k) := by
  have h := D.toModel.memory_is_posterior z0 π k hT hH
  have hp : ∀ z, D.toModel.post z = ν.withDensity fun θ => ENNReal.ofReal (D.belief z θ) :=
    fun z => densKer_apply D.belief_meas z
  simp only [hp, withDensity_apply _ hT] at h
  exact h

/-! ### 2. Optimality -/

/-- Finite action sets always have measurable greedy selectors, for `Q*` and for any measurable table. -/
theorem exists_greedy_Qopt [Finite A] [Nonempty A] [MeasurableSingletonClass A] (hr : Measurable r) :
    ∃ g, IsGreedy (D.Qopt r γ) g := by
  have hV : ∀ n, Measurable (D.V r γ n) := by
    intro n
    induction n with
    | zero => exact measurable_const
    | succ n ih =>
      refine Measurable.iSup fun a => ?_
      have hb : Measurable fun q : Z × A => D.memory.backup r γ (D.V r γ n) q.1 q.2 := Env.measurable_backup hr ih
      have hp : Measurable fun z : Z => (z, a) := measurable_id.prodMk measurable_const
      simpa only [Function.comp_def, look_eq] using hb.comp hp
  refine exists_greedy fun n a => ?_
  cases n with
  | zero => exact measurable_const
  | succ n =>
    have hb : Measurable fun q : Z × A => D.memory.backup r γ (D.V r γ n) q.1 q.2 := Env.measurable_backup hr (hV n)
    have hp : Measurable fun z : Z => (z, a) := measurable_id.prodMk measurable_const
    simpa only [Function.comp_def, look_eq, Qopt] using hb.comp hp

/-- Theorem 2 for any measurable action space, given a measurable maximizer of `Q*`: every such maximizer is Bayes-optimal. -/
theorem bayes_optimal_of_selector (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (z0 : Z) (N : ℕ)
    {g : ℕ → Z → A} (hg : IsGreedy (D.Qopt r γ) g) :
    D.bayesReturn r γ z0 N (D.play z0 N g hg.meas) = D.V r γ N z0
      ∧ ∀ π : Policy A O, D.bayesReturn r γ z0 N π ≤ D.V r γ N z0 := by
  have hg' : IsGreedy (D.memory.Qstar r γ) g := by rwa [Qopt_eq]
  have hE := hw.envelope hr
  constructor
  · rw [bayesReturn_eq hγ hr hw, ← V_eq]
    exact Env.ret_play_Qstar hE hγ hr ENNReal.ofReal_ne_top hg'
  · intro π
    rw [bayesReturn_eq hγ hr hw, ← V_eq]
    exact Env.ret_le_Vstar hE hγ hr ENNReal.ofReal_ne_top hg' π

/-- **Theorem 2.** The Bellman recursion on memory gives the maximum of the Bayes expected return over all measurable
randomized history-dependent policies, and a policy reading only (memory, steps left) attains it. -/
theorem bayes_optimal [Finite A] [Nonempty A] [MeasurableSingletonClass A] (hγ : 0 < γ) (hr : Measurable r)
    (hw : D.Growth r γ w) (z0 : Z) (N : ℕ) :
    IsGreatest (Set.range (D.bayesReturn r γ z0 N)) (D.V r γ N z0) ∧
      ∃ g : ℕ → Z → A, ∃ hg : ∀ n, Measurable (g n), D.bayesReturn r γ z0 N (D.play z0 N g hg) = D.V r γ N z0 := by
  obtain ⟨g, hg⟩ := exists_greedy_Qopt (D := D) (γ := γ) hr
  have h := bayes_optimal_of_selector hγ hr hw z0 N hg
  exact ⟨⟨⟨_, h.1⟩, by rintro _ ⟨π, rfl⟩; exact h.2 π⟩, g, hg.meas, h.1⟩

/-- `Q*(z, a)` is the best Bayes expected return among all policies whose first action is `a`. -/
theorem Qopt_isGreatest [Finite A] [Nonempty A] [MeasurableSingletonClass A] (hγ : 0 < γ) (hr : Measurable r)
    (hw : D.Growth r γ w) (z0 : Z) (N : ℕ) (a : A) :
    IsGreatest (D.bayesReturn r γ z0 (N + 1) '' {π | Env.Policy.StartsWith π a}) (D.Qopt r γ (N + 1) z0 a) := by
  obtain ⟨g, hg⟩ := exists_greedy_Qopt (D := D) (γ := γ) hr
  rw [← Qopt_eq] at hg ⊢
  have hE := hw.envelope hr
  constructor
  · refine ⟨D.memory.playAfter z0 (N + 1) a g hg.meas, Env.playAfter_startsWith hg.meas, ?_⟩
    rw [bayesReturn_eq hγ hr hw]
    exact Env.ret_playAfter hE hγ hr ENNReal.ofReal_ne_top hg a
  · rintro _ ⟨π, hπ, rfl⟩
    rw [bayesReturn_eq hγ hr hw]
    exact Env.ret_le_Qstar hE hγ hr ENNReal.ofReal_ne_top hg hπ

/-! ### 3. The price of an imperfect `Q` -/

section Loss

variable {Q : ℕ → Z → A → ℝ} {g : ℕ → Z → A}

private lemma mean_err (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w)
    (hQ : ∀ n, Measurable fun q : Z × A => Q n q.1 q.2) (hQw : ∀ n z a, |Q n z a| ≤ w n z) (hg : IsGreedy Q g)
    (π : Policy A O) {j : ℕ} :
    D.bayesMean z0 π j (D.bellmanErr r γ Q (N - 1 - j))
        = ∫ q, D.memory.bellmanErr r γ Q (N - 1 - j) q.1 q.2 ∂(D.memory.visit z0 π j) ∧
    D.bayesMean z0 π j (fun z a => |D.bellmanErr r γ Q (N - 1 - j) z a|)
        = ∫ q, |D.memory.bellmanErr r γ Q (N - 1 - j) q.1 q.2| ∂(D.memory.visit z0 π j) := by
  have hE := hw.envelope hr
  have hc := Env.claimed_le_envelope hg (le_envelope hQw)
  have hm := Env.measurable_bellmanErr (E := D.memory) (γ := γ) hr hg hQ (N - 1 - j)
  have hf : ENNReal.ofReal (w (N - 1 - j + 1 + j) z0) ≠ ∞ := ENNReal.ofReal_ne_top
  have hi : Integrable (fun q : Z × A => D.memory.bellmanErr r γ Q (N - 1 - j) q.1 q.2) (D.memory.visit z0 π j) :=
    (hE.integrable_visit hγ (m := N - 1 - j + 1) hf (hQ _) (le_envelope hQw _)).sub
      (hE.integrable_visit hγ (m := N - 1 - j + 1) hf
        (Env.measurable_backup hr (Env.measurable_claimed hg hQ _)) fun x a => hE.backup_le (hc _) x a)
  rw [← bellmanErr_eq]
  exact ⟨bayesMean_eq hm hi, bayesMean_eq (F := fun z a => |D.memory.bellmanErr r γ Q (N - 1 - j) z a|)
    (measurable_norm.comp hm) hi.abs⟩

/-- **Theorem 3.** Let `g` be greedy in any table `Q` that stays under the growth bound. Against EVERY history-dependent
policy `π`, playing `g` from memory loses at most the summed Bellman errors met by `g` minus those met by `π`. Both averages
are over true worlds drawn from the prior: `bayesMean z0 (play g) j` is the law of (memory, action) at step `j` when greedy
lives there, `bayesMean z0 π j` the same for the competitor. -/
theorem greedy_loss (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (z0 : Z) (N : ℕ)
    (hQ : ∀ n, Measurable fun q : Z × A => Q n q.1 q.2) (hQw : ∀ n z a, |Q n z a| ≤ w n z) (hg : IsGreedy Q g)
    (π : Policy A O) :
    D.bayesReturn r γ z0 N π - D.bayesReturn r γ z0 N (D.play z0 N g hg.meas) ≤
      ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
        (D.bayesMean z0 (D.play z0 N g hg.meas) j (D.bellmanErr r γ Q (N - 1 - j))
          - D.bayesMean z0 π j (D.bellmanErr r γ Q (N - 1 - j))) := by
  have h := Env.greedy_loss (hw.envelope hr) hγ hr (x0 := z0) (N := N) ENNReal.ofReal_ne_top hQ (le_envelope hQw) hg π
  rw [bayesReturn_eq hγ hr hw, bayesReturn_eq hγ hr hw]
  refine h.trans_eq (Finset.sum_congr rfl fun j hj => ?_)
  rw [(mean_err hγ hr hw hQ hQw hg _).1, (mean_err hγ hr hw hQ hQw hg _).1]
  rfl

/-- What greedy earns, exactly: its claim, minus the Bellman errors it meets. -/
theorem greedy_return (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (z0 : Z) (N : ℕ)
    (hQ : ∀ n, Measurable fun q : Z × A => Q n q.1 q.2) (hQw : ∀ n z a, |Q n z a| ≤ w n z) (hg : IsGreedy Q g) :
    D.bayesReturn r γ z0 N (D.play z0 N g hg.meas) = claimed Q N z0 -
      ∑ j ∈ Finset.range N, (γ : ℝ) ^ j * D.bayesMean z0 (D.play z0 N g hg.meas) j (D.bellmanErr r γ Q (N - 1 - j)) := by
  have h := Env.ret_greedy_eq (hw.envelope hr) hγ hr (x0 := z0) (N := N) ENNReal.ofReal_ne_top hQ (le_envelope hQw) hg
  rw [bayesReturn_eq hγ hr hw]
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j hj => ?_
  rw [(mean_err hγ hr hw hQ hQw hg _).1]
  rfl

/-- **Theorem 3, against `V*`.** The gap to the Bayes-optimal value is at most the absolute Bellman errors along greedy's own
memories and actions plus those along the memories and actions of an optimal memory policy `gs`. -/
theorem greedy_loss_optimal (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (z0 : Z) (N : ℕ)
    (hQ : ∀ n, Measurable fun q : Z × A => Q n q.1 q.2) (hQw : ∀ n z a, |Q n z a| ≤ w n z) (hg : IsGreedy Q g)
    {gs : ℕ → Z → A} (hgs : IsGreedy (D.Qopt r γ) gs) :
    D.V r γ N z0 - D.bayesReturn r γ z0 N (D.play z0 N g hg.meas) ≤
      ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
        (D.bayesMean z0 (D.play z0 N g hg.meas) j (fun z a => |D.bellmanErr r γ Q (N - 1 - j) z a|)
          + D.bayesMean z0 (D.play z0 N gs hgs.meas) j (fun z a => |D.bellmanErr r γ Q (N - 1 - j) z a|)) := by
  have h := Env.greedy_loss_abs (hw.envelope hr) hγ hr (x0 := z0) (N := N) ENNReal.ofReal_ne_top hQ (le_envelope hQw) hg
    (D.play z0 N gs hgs.meas)
  rw [← (bayes_optimal_of_selector hγ hr hw z0 N hgs).1, bayesReturn_eq hγ hr hw, bayesReturn_eq hγ hr hw]
  refine h.trans_eq (Finset.sum_congr rfl fun j hj => ?_)
  rw [(mean_err hγ hr hw hQ hQw hg _).2, (mean_err hγ hr hw hQ hQw hg _).2]
  rfl

end Loss

/-- Bounded rewards satisfy the growth hypothesis. -/
theorem growth_of_bounded {C : ℝ} (hr : Measurable r) (hC : ∀ o, |r o| ≤ C) (hC0 : 0 ≤ C) :
    D.Growth r γ fun n _ => C * ∑ i ∈ Finset.range n, (γ : ℝ) ^ i where
  meas _ := measurable_const
  nonneg n _ := mul_nonneg hC0 (Finset.sum_nonneg fun i _ => pow_nonneg γ.2 i)
  integrable n z a := by
    have hp : Integrable (D.pred z a) μ := Integrable.of_integral_ne_zero (by rw [D.pred_one]; exact one_ne_zero)
    refine hp.bdd_mul (c := C + γ * (C * ∑ i ∈ Finset.range n, (γ : ℝ) ^ i)) (by fun_prop)
      (Filter.Eventually.of_forall fun o => ?_)
    have h0 : (0 : ℝ) ≤ γ * (C * ∑ i ∈ Finset.range n, (γ : ℝ) ^ i) :=
      mul_nonneg γ.2 (mul_nonneg hC0 (Finset.sum_nonneg fun i _ => pow_nonneg γ.2 i))
    rw [Real.norm_of_nonneg (add_nonneg (abs_nonneg _) h0)]
    exact add_le_add_left (hC o) _
  le n z a := by
    have hp : Integrable (D.pred z a) μ := Integrable.of_integral_ne_zero (by rw [D.pred_one]; exact one_ne_zero)
    have h0 : (0 : ℝ) ≤ γ * (C * ∑ i ∈ Finset.range n, (γ : ℝ) ^ i) :=
      mul_nonneg γ.2 (mul_nonneg hC0 (Finset.sum_nonneg fun i _ => pow_nonneg γ.2 i))
    refine (integral_mono_of_nonneg (Filter.Eventually.of_forall fun o =>
      mul_nonneg (add_nonneg (abs_nonneg _) h0) (D.pred_nonneg _ _ _)) (hp.const_mul _)
      (Filter.Eventually.of_forall fun o => mul_le_mul_of_nonneg_right (add_le_add_left (hC o) _)
        (D.pred_nonneg _ _ _))).trans_eq ?_
    rw [integral_const_mul, D.pred_one, Finset.sum_range_succ', mul_add, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    simp only [pow_succ, pow_zero, mul_one]
    rw [add_comm]
    congr 1
    exact Finset.sum_congr rfl fun i _ => by ring

end DensityModel

end Bamdp
