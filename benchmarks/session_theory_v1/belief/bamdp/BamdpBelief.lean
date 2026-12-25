import BamdpOptimal
import Mathlib.Probability.Kernel.WithDensity

/-!
# Unknown worlds, and a memory that carries the posterior

`Model` states Bayes' rule for one step as an equality of joint laws, so it also covers observations with no density.
`DensityModel` is the version with densities. The main fact, `Model.lintegral_law`: draw the world from the prior and
run ANY policy in it; the joint law of (world, history) is the one obtained by running the policy in the memory process and
drawing the world from the final memory.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp

variable {Θ S Z A O : Type*} [MeasurableSpace Θ] [MeasurableSpace S] [MeasurableSpace Z] [MeasurableSpace A] [MeasurableSpace O]

/-- An unknown world `θ` with known physical state in `S`, and a memory in `Z` that updates recursively. -/
structure Model (Θ S Z A O : Type*) [MeasurableSpace Θ] [MeasurableSpace S] [MeasurableSpace Z] [MeasurableSpace A]
    [MeasurableSpace O] where
  /-- what world `θ` shows after action `a` in physical state `s` -/
  lik : Kernel (Θ × (S × A)) O
  lik_markov : IsMarkovKernel lik
  /-- how the physical state moves, given the observation -/
  move : S → A → O → S
  move_meas : Measurable fun p : (S × A) × O => move p.1.1 p.1.2 p.2
  /-- the belief a memory stands for -/
  post : Kernel Z Θ
  post_markov : IsMarkovKernel post
  /-- what the memory predicts -/
  pred : Kernel (Z × A) O
  pred_markov : IsMarkovKernel pred
  upd : Z → A → O → Z
  upd_meas : Measurable fun p : (Z × A) × O => upd p.1.1 p.1.2 p.2
  phys : Z → S
  phys_meas : Measurable phys
  phys_upd : ∀ z a o, phys (upd z a o) = move (phys z) a o
  /-- Bayes' rule for one step -/
  bayes : ∀ z a, post z ⊗ₘ lik.comap (fun θ => (θ, (phys z, a))) (measurable_id.prodMk measurable_const)
    = (pred (z, a) ⊗ₘ post.comap (upd z a) (upd_meas.comp (f := fun o => ((z, a), o)) (measurable_const.prodMk measurable_id))).map Prod.swap

namespace Model

attribute [instance] Model.lik_markov Model.post_markov Model.pred_markov

variable (M : Model Θ S Z A O)

/-- The true world `θ`. It knows nothing of memories, beliefs or predictions. -/
noncomputable def world (θ : Θ) : Env S A O where
  obs := M.lik.comap (fun x => (θ, x)) (measurable_const.prodMk measurable_id)
  markov := inferInstance
  step := M.move
  step_meas := M.move_meas

/-- The memory as an ordinary controlled process. -/
noncomputable def memory : Env Z A O where
  obs := M.pred
  markov := inferInstance
  step := M.upd
  step_meas := M.upd_meas

/-- The physical state inside the memory is the world's state. -/
lemma state_world (θ : Θ) (z0 : Z) : ∀ k (h : Hist A O k), (M.world θ).state (M.phys z0) k h = M.phys (M.memory.state z0 k h)
  | 0, _ => rfl
  | k + 1, h => by
    rw [Env.state, state_world θ z0 k, Env.state]
    exact (M.phys_upd _ _ _).symm

lemma sa_world (θ : Θ) (z0 : Z) (k : ℕ) (p : Hist A O k × A) :
    (M.world θ).sa (M.phys z0) k p = (M.phys (M.memory.state z0 k p.1), p.2) := by
  rw [Env.sa, state_world]

lemma bayes_lintegral (z : Z) (a : A) {F : Θ × O → ℝ≥0∞} (hF : Measurable F) :
    ∫⁻ θ, ∫⁻ o, F (θ, o) ∂(M.lik (θ, (M.phys z, a))) ∂(M.post z)
      = ∫⁻ o, ∫⁻ θ, F (θ, o) ∂(M.post (M.upd z a o)) ∂(M.pred (z, a)) := by
  have h := congrArg (fun m => ∫⁻ q, F q ∂m) (M.bayes z a)
  rw [Measure.lintegral_compProd hF, lintegral_map hF measurable_swap] at h
  exact h.trans (Measure.lintegral_compProd (hF.comp measurable_swap))

variable (z0 : Z) (π : Policy A O)

lemma measurable_dec_of_law {k : ℕ} (h : Measurable fun θ => (M.world θ).law (M.phys z0) π k) :
    Measurable fun θ => (M.world θ).dec (M.phys z0) π k := by
  refine Measure.measurable_of_measurable_coe _ fun T hT => ?_
  have e : ∀ θ, (M.world θ).dec (M.phys z0) π k T
      = ∫⁻ h, π.act k h (Prod.mk h ⁻¹' T) ∂((M.world θ).law (M.phys z0) π k) := fun θ => Measure.compProd_apply hT
  simp only [e]
  exact (Measure.measurable_lintegral (Kernel.measurable_kernel_prodMk_left hT)).comp h

/-- What a policy meets depends measurably on the world, so averaging over worlds makes sense. -/
lemma measurable_law : ∀ k, Measurable fun θ => (M.world θ).law (M.phys z0) π k
  | 0 => measurable_const
  | k + 1 => by
    have hd := M.measurable_dec_of_law z0 π (measurable_law k)
    refine Measure.measurable_of_measurable_coe _ fun T hT => ?_
    let κ : Kernel Θ (Hist A O k × A) := ⟨_, hd⟩
    have : IsMarkovKernel κ := ⟨fun θ => (M.world θ).isProb_dec (M.phys z0) π k⟩
    have hs : Measurable fun q : Θ × (Hist A O k × A) => (q.1, (M.phys (M.memory.state z0 k q.2.1), q.2.2)) :=
      measurable_fst.prodMk (((M.phys_meas.comp (M.memory.measurable_state z0 k)).comp measurable_snd.fst).prodMk
        measurable_snd.snd)
    have hf : Measurable (T.indicator (1 : Hist A O (k + 1) → ℝ≥0∞)) := measurable_one.indicator hT
    have e : ∀ θ, (M.world θ).law (M.phys z0) π (k + 1) T
        = ∫⁻ p, ∫⁻ o, T.indicator 1 (snoc (p, o)) ∂(M.lik.comap _ hs (θ, p)) ∂(κ θ) := by
      intro θ
      rw [← lintegral_indicator_one hT, Env.lintegral_law_succ _ _ _ _ hf]
      refine lintegral_congr fun p => ?_
      rw [sa_world]
      rfl
    simp only [e]
    have h1 : Measurable fun q : (Θ × (Hist A O k × A)) × O => T.indicator (1 : Hist A O (k + 1) → ℝ≥0∞) (snoc (q.1.2, q.2)) :=
      hf.comp (measurable_snoc.comp (measurable_fst.snd.prodMk measurable_snd))
    exact (h1.lintegral_kernel_prod_right' (κ := M.lik.comap _ hs)).lintegral_kernel_prod_right' (κ := κ)

lemma measurable_dec (k : ℕ) : Measurable fun θ => (M.world θ).dec (M.phys z0) π k :=
  M.measurable_dec_of_law z0 π (M.measurable_law z0 π k)

/-- The same swap, one decision later. -/
lemma lintegral_dec_of_law {k : ℕ}
    (IH : ∀ {F : Θ × Hist A O k → ℝ≥0∞}, Measurable F →
      ∫⁻ θ, ∫⁻ h, F (θ, h) ∂((M.world θ).law (M.phys z0) π k) ∂(M.post z0)
        = ∫⁻ h, ∫⁻ θ, F (θ, h) ∂(M.post (M.memory.state z0 k h)) ∂(M.memory.law z0 π k))
    {F : Θ × (Hist A O k × A) → ℝ≥0∞} (hF : Measurable F) :
    ∫⁻ θ, ∫⁻ p, F (θ, p) ∂((M.world θ).dec (M.phys z0) π k) ∂(M.post z0)
      = ∫⁻ p, ∫⁻ θ, F (θ, p) ∂(M.post (M.memory.state z0 k p.1)) ∂(M.memory.dec z0 π k) := by
  have hs : Measurable fun p : Hist A O k × A => M.memory.state z0 k p.1 :=
    (M.memory.measurable_state z0 k).comp measurable_fst
  have h1 : Measurable fun q : (Θ × Hist A O k) × A => F (q.1.1, (q.1.2, q.2)) :=
    hF.comp (measurable_fst.fst.prodMk (measurable_fst.snd.prodMk measurable_snd))
  have h2 : Measurable fun p : Hist A O k × A => ∫⁻ θ, F (θ, p) ∂(M.post (M.memory.state z0 k p.1)) :=
    (hF.comp measurable_swap).lintegral_kernel_prod_right' (κ := M.post.comap _ hs)
  calc ∫⁻ θ, ∫⁻ p, F (θ, p) ∂((M.world θ).dec (M.phys z0) π k) ∂(M.post z0)
      = ∫⁻ θ, ∫⁻ h, ∫⁻ a, F (θ, (h, a)) ∂(π.act k h) ∂((M.world θ).law (M.phys z0) π k) ∂(M.post z0) :=
        lintegral_congr fun θ => Env.lintegral_dec _ _ _ _ (hF.comp (measurable_const.prodMk measurable_id))
    _ = ∫⁻ h, ∫⁻ θ, ∫⁻ a, F (θ, (h, a)) ∂(π.act k h) ∂(M.post (M.memory.state z0 k h)) ∂(M.memory.law z0 π k) :=
        IH (F := fun q => ∫⁻ a, F (q.1, (q.2, a)) ∂(π.act k q.2))
          (h1.lintegral_kernel_prod_right' (κ := (π.act k).comap Prod.snd measurable_snd))
    _ = ∫⁻ h, ∫⁻ a, ∫⁻ θ, F (θ, (h, a)) ∂(M.post (M.memory.state z0 k h)) ∂(π.act k h) ∂(M.memory.law z0 π k) :=
        lintegral_congr fun h => lintegral_lintegral_swap
          (hF.comp (measurable_fst.prodMk (measurable_const.prodMk measurable_snd))).aemeasurable
    _ = _ := (Env.lintegral_dec _ _ _ _ h2).symm

/-- The same swap, one step later. -/
lemma lintegral_law_succ_of_law {k : ℕ}
    (IH : ∀ {F : Θ × Hist A O k → ℝ≥0∞}, Measurable F →
      ∫⁻ θ, ∫⁻ h, F (θ, h) ∂((M.world θ).law (M.phys z0) π k) ∂(M.post z0)
        = ∫⁻ h, ∫⁻ θ, F (θ, h) ∂(M.post (M.memory.state z0 k h)) ∂(M.memory.law z0 π k))
    {F : Θ × Hist A O (k + 1) → ℝ≥0∞} (hF : Measurable F) :
    ∫⁻ θ, ∫⁻ h, F (θ, h) ∂((M.world θ).law (M.phys z0) π (k + 1)) ∂(M.post z0)
      = ∫⁻ h, ∫⁻ θ, F (θ, h) ∂(M.post (M.memory.state z0 (k + 1) h)) ∂(M.memory.law z0 π (k + 1)) := by
  have hs : Measurable fun p : Hist A O k × A => (M.phys (M.memory.state z0 k p.1), p.2) :=
    ((M.phys_meas.comp (M.memory.measurable_state z0 k)).comp measurable_fst).prodMk measurable_snd
  have hst := M.memory.measurable_state z0 (k + 1) (A := A) (O := O)
  have hsn : Measurable fun q : (Θ × (Hist A O k × A)) × O => F (q.1.1, snoc (q.1.2, q.2)) :=
    hF.comp (measurable_fst.fst.prodMk (measurable_snoc.comp (measurable_fst.snd.prodMk measurable_snd)))
  have hG : Measurable fun q : Θ × (Hist A O k × A) =>
      ∫⁻ o, F (q.1, snoc (q.2, o)) ∂(M.lik (q.1, (M.phys (M.memory.state z0 k q.2.1), q.2.2))) :=
    hsn.lintegral_kernel_prod_right' (κ := M.lik.comap _ (measurable_fst.prodMk (hs.comp measurable_snd)))
  have hR : Measurable fun h : Hist A O (k + 1) => ∫⁻ θ, F (θ, h) ∂(M.post (M.memory.state z0 (k + 1) h)) :=
    (hF.comp measurable_swap).lintegral_kernel_prod_right' (κ := M.post.comap _ hst)
  calc ∫⁻ θ, ∫⁻ h, F (θ, h) ∂((M.world θ).law (M.phys z0) π (k + 1)) ∂(M.post z0)
      = ∫⁻ θ, ∫⁻ p, ∫⁻ o, F (θ, snoc (p, o)) ∂(M.lik (θ, (M.phys (M.memory.state z0 k p.1), p.2)))
          ∂((M.world θ).dec (M.phys z0) π k) ∂(M.post z0) := by
        refine lintegral_congr fun θ => ?_
        rw [Env.lintegral_law_succ _ _ _ _ (f := fun h => F (θ, h)) (hF.comp (measurable_const.prodMk measurable_id))]
        refine lintegral_congr fun p => ?_
        rw [sa_world]
        rfl
    _ = ∫⁻ p, ∫⁻ θ, ∫⁻ o, F (θ, snoc (p, o)) ∂(M.lik (θ, (M.phys (M.memory.state z0 k p.1), p.2)))
          ∂(M.post (M.memory.state z0 k p.1)) ∂(M.memory.dec z0 π k) :=
        M.lintegral_dec_of_law z0 π IH (F := fun q =>
          ∫⁻ o, F (q.1, snoc (q.2, o)) ∂(M.lik (q.1, (M.phys (M.memory.state z0 k q.2.1), q.2.2)))) hG
    _ = ∫⁻ p, ∫⁻ o, ∫⁻ θ, F (θ, snoc (p, o)) ∂(M.post (M.upd (M.memory.state z0 k p.1) p.2 o))
          ∂(M.pred (M.memory.state z0 k p.1, p.2)) ∂(M.memory.dec z0 π k) :=
        lintegral_congr fun p => M.bayes_lintegral _ _ (F := fun q => F (q.1, snoc (p, q.2)))
          (hF.comp (measurable_fst.prodMk (measurable_snoc.comp (measurable_const.prodMk measurable_snd))))
    _ = _ := by
        rw [Env.lintegral_law_succ _ _ _ _ hR]
        refine lintegral_congr fun p => lintegral_congr fun o => ?_
        rw [Env.state_snoc]
        rfl

/-- **The memory is a sufficient statistic, exactly.** World from the prior then history in that world, or history from the
memory process then world from the memory it ends in: the same joint law, for every policy and every length. -/
theorem lintegral_law : ∀ k {F : Θ × Hist A O k → ℝ≥0∞}, Measurable F →
    ∫⁻ θ, ∫⁻ h, F (θ, h) ∂((M.world θ).law (M.phys z0) π k) ∂(M.post z0)
      = ∫⁻ h, ∫⁻ θ, F (θ, h) ∂(M.post (M.memory.state z0 k h)) ∂(M.memory.law z0 π k)
  | 0, F, hF => by
    have h1 : Measurable fun h : Hist A O 0 => ∫⁻ θ, F (θ, h) ∂(M.post z0) :=
      (hF.comp measurable_swap).lintegral_prod_right'
    have h2 : ∀ θ, Measurable fun h : Hist A O 0 => F (θ, h) := fun θ => hF.comp (measurable_const.prodMk measurable_id)
    simp only [Env.law, Env.state]
    rw [lintegral_dirac' _ h1]
    exact lintegral_congr fun θ => lintegral_dirac' _ (h2 θ)
  | k + 1, _, hF => M.lintegral_law_succ_of_law z0 π (fun hG => lintegral_law k hG) hF

/-- After any history, the memory's belief is the true posterior over worlds: it gives every event about the world and the
history the probability it has when the world is drawn from the prior and lived in. -/
theorem memory_is_posterior (k : ℕ) {T : Set Θ} (hT : MeasurableSet T) {H : Set (Hist A O k)} (hH : MeasurableSet H) :
    ∫⁻ θ in T, (M.world θ).law (M.phys z0) π k H ∂(M.post z0)
      = ∫⁻ h in H, M.post (M.memory.state z0 k h) T ∂(M.memory.law z0 π k) := by
  have h := M.lintegral_law z0 π k (F := (T ×ˢ H).indicator 1) (measurable_one.indicator (hT.prod hH))
  have e : ∀ θ h, (T ×ˢ H).indicator (1 : Θ × Hist A O k → ℝ≥0∞) (θ, h) = T.indicator 1 θ * H.indicator 1 h := by
    intro θ h
    by_cases h1 : θ ∈ T <;> by_cases h2 : h ∈ H <;> simp [h1, h2]
  simp only [e] at h
  rw [← lintegral_indicator hT, ← lintegral_indicator hH]
  convert h using 2
  · funext θ
    rw [lintegral_const_mul _ (measurable_one.indicator hH), lintegral_indicator_one hH]
    by_cases h1 : θ ∈ T <;> simp [h1]
  · funext h
    rw [lintegral_mul_const _ (measurable_one.indicator hT), lintegral_indicator_one hT]
    by_cases h1 : h ∈ H <;> simp [h1]

/-- The mixture over true worlds of what a policy lives through is the law of the memory process. -/
theorem bind_law (k : ℕ) :
    (M.post z0).bind (fun θ => (M.world θ).law (M.phys z0) π k) = M.memory.law z0 π k := by
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  rw [Measure.lintegral_bind (M.measurable_law z0 π k).aemeasurable hf.aemeasurable]
  refine (M.lintegral_law z0 π k (F := fun q => f q.2) (hf.comp measurable_snd)).trans ?_
  simp

theorem bind_dec (k : ℕ) :
    (M.post z0).bind (fun θ => (M.world θ).dec (M.phys z0) π k) = M.memory.dec z0 π k := by
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  rw [Measure.lintegral_bind (M.measurable_dec z0 π k).aemeasurable hf.aemeasurable]
  refine (M.lintegral_dec_of_law z0 π (fun hF => M.lintegral_law z0 π k hF) (F := fun q => f q.2)
    (hf.comp measurable_snd)).trans ?_
  simp

end Model

end Bamdp
