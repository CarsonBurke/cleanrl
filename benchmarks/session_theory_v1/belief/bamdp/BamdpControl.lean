import Mathlib.Probability.Kernel.Composition.IntegralCompProd
import Mathlib.Tactic

/-!
# Finite-horizon control with general observations

One definition of "run a policy in an environment" is used for every true world and for the memory process alike.
The law of the interaction is an honest measure on histories `Fin k → A × O`, built by composing kernels.
Nothing here mentions beliefs. The action space is any measurable space; finiteness is used only to *produce*
measurable greedy selectors (`exists_greedy`).
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp

/-- What an agent has seen after `k` steps: its actions and the observations. -/
abbrev Hist (A O : Type*) (k : ℕ) := Fin k → A × O

/-- A controlled environment on states `X`: the observation law, and how an observation moves the state. -/
structure Env (X A O : Type*) [MeasurableSpace X] [MeasurableSpace A] [MeasurableSpace O] where
  obs : Kernel (X × A) O
  markov : IsMarkovKernel obs
  step : X → A → O → X
  step_meas : Measurable fun p : (X × A) × O => step p.1.1 p.1.2 p.2

/-- A randomized policy that may use the whole history. Deterministic ones are `Policy.det`. -/
structure Policy (A O : Type*) [MeasurableSpace A] [MeasurableSpace O] where
  act : ∀ k, Kernel (Hist A O k) A
  markov : ∀ k, IsMarkovKernel (act k)

attribute [instance] Env.markov Policy.markov

variable {X A O : Type*} [MeasurableSpace X] [MeasurableSpace A] [MeasurableSpace O]

/-- The deterministic history-dependent policy given by a measurable rule. -/
noncomputable def Policy.det (f : ∀ k, Hist A O k → A) (hf : ∀ k, Measurable (f k)) : Policy A O :=
  ⟨fun k => Kernel.deterministic (f k) (hf k), fun _ => inferInstance⟩

/-- Append an action and an observation to a history. -/
def snoc {k : ℕ} (p : (Hist A O k × A) × O) : Hist A O (k + 1) :=
  Fin.snoc (α := fun _ => A × O) p.1.1 (p.1.2, p.2)

lemma measurable_snoc {k : ℕ} : Measurable (snoc (A := A) (O := O) (k := k)) := by
  refine Measurable.of_eval fun i => ?_
  refine Fin.lastCases ?_ (fun i => ?_) i
  · simp only [snoc, Fin.snoc_last]; fun_prop
  · simp only [snoc, Fin.snoc_castSucc]; fun_prop

lemma measurable_init {k : ℕ} : Measurable (fun h : Hist A O (k + 1) => (Fin.init h : Hist A O k)) :=
  Measurable.of_eval fun _ => measurable_pi_apply _

@[simp] lemma init_snoc {k : ℕ} (p : (Hist A O k × A) × O) : (Fin.init (snoc p) : Hist A O k) = p.1.1 :=
  Fin.init_snoc (α := fun _ => A × O) _ _

@[simp] lemma snoc_last {k : ℕ} (p : (Hist A O k × A) × O) : snoc p (Fin.last k) = (p.1.2, p.2) :=
  Fin.snoc_last (α := fun _ => A × O) _ _

@[simp] lemma snoc_castSucc {k : ℕ} (p : (Hist A O k × A) × O) (i : Fin k) : snoc p i.castSucc = p.1.1 i :=
  Fin.snoc_castSucc (α := fun _ => A × O) _ _ _

namespace Env

variable (E : Env X A O) (x0 : X) (π : Policy A O)

/-- The state reached from `x0` along a history. -/
def state : ∀ k, Hist A O k → X
  | 0, _ => x0
  | k + 1, h => E.step (state k (Fin.init h)) (h (Fin.last k)).1 (h (Fin.last k)).2

lemma measurable_state : ∀ k, Measurable (E.state x0 k)
  | 0 => measurable_const
  | k + 1 => by
    have h1 := (measurable_state k).comp (measurable_init (A := A) (O := O) (k := k))
    have h2 : Measurable fun h : Hist A O (k + 1) => h (Fin.last k) := measurable_pi_apply _
    exact E.step_meas.comp ((h1.prodMk h2.fst).prodMk h2.snd)

/-- State and action, from history and action. -/
def sa (k : ℕ) (p : Hist A O k × A) : X × A := (E.state x0 k p.1, p.2)

lemma measurable_sa (k : ℕ) : Measurable (E.sa x0 k) :=
  ((E.measurable_state x0 k).comp measurable_fst).prodMk measurable_snd

@[simp] lemma state_snoc {k : ℕ} (p : (Hist A O k × A) × O) :
    E.state x0 (k + 1) (snoc p) = E.step (E.sa x0 k p.1).1 (E.sa x0 k p.1).2 p.2 := by
  simp [state, sa]

/-- The law of the first `k` steps when `π` is run from `x0`: draw the action from the policy given the history,
draw the observation from the environment given the current state and that action, append, repeat. -/
noncomputable def law : ∀ k, Measure (Hist A O k)
  | 0 => Measure.dirac Fin.elim0
  | k + 1 => ((law k ⊗ₘ π.act k) ⊗ₘ E.obs.comap (E.sa x0 k) (E.measurable_sa x0 k)).map snoc

/-- The law of the history before step `k` and the action taken there. -/
noncomputable def dec (k : ℕ) : Measure (Hist A O k × A) := E.law x0 π k ⊗ₘ π.act k

/-- The law of the state and action at step `k`. -/
noncomputable def visit (k : ℕ) : Measure (X × A) := (E.dec x0 π k).map (E.sa x0 k)

/-- Expected discounted return over `N` steps. `γ = 1` is the plain sum. -/
noncomputable def ret (r : O → ℝ) (γ : ℝ≥0) (N : ℕ) : ℝ :=
  ∫ τ, ∑ i : Fin N, (γ : ℝ) ^ (i : ℕ) * r (τ i).2 ∂(E.law x0 π N)

instance isProb_law : ∀ k, IsProbabilityMeasure (E.law x0 π k)
  | 0 => by unfold law; infer_instance
  | k + 1 => by
    have := isProb_law k
    unfold law
    exact (Measure.isProbabilityMeasure_map_iff measurable_snoc.aemeasurable).2 inferInstance

instance isProb_dec (k : ℕ) : IsProbabilityMeasure (E.dec x0 π k) := by unfold dec; infer_instance

instance isProb_visit (k : ℕ) : IsProbabilityMeasure (E.visit x0 π k) :=
  (Measure.isProbabilityMeasure_map_iff (E.measurable_sa x0 k).aemeasurable).2 inferInstance

/-- The observation law seen from history and action. -/
noncomputable abbrev obsAt (k : ℕ) : Kernel (Hist A O k × A) O := E.obs.comap (E.sa x0 k) (E.measurable_sa x0 k)

lemma law_succ (k : ℕ) : E.law x0 π (k + 1) = (E.dec x0 π k ⊗ₘ E.obsAt x0 k).map snoc := rfl

lemma lintegral_law_succ (k : ℕ) {f : Hist A O (k + 1) → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ τ, f τ ∂(E.law x0 π (k + 1)) = ∫⁻ p, ∫⁻ o, f (snoc (p, o)) ∂(E.obs (E.sa x0 k p)) ∂(E.dec x0 π k) := by
  rw [law_succ, lintegral_map hf measurable_snoc]
  exact Measure.lintegral_compProd (hf.comp measurable_snoc)

lemma lintegral_dec (k : ℕ) {f : Hist A O k × A → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ p, f p ∂(E.dec x0 π k) = ∫⁻ h, ∫⁻ a, f (h, a) ∂(π.act k h) ∂(E.law x0 π k) :=
  Measure.lintegral_compProd hf

lemma dec_fst (k : ℕ) : (E.dec x0 π k).map Prod.fst = E.law x0 π k := Measure.fst_compProd _ _

lemma lintegral_law_eq (k : ℕ) {f : Hist A O k → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ h, f h ∂(E.law x0 π k) = ∫⁻ p, f p.1 ∂(E.dec x0 π k) := by
  rw [← E.dec_fst x0 π k, lintegral_map hf measurable_fst]

lemma integral_law_eq (k : ℕ) {f : Hist A O k → ℝ} (hf : Measurable f) :
    ∫ h, f h ∂(E.law x0 π k) = ∫ p, f p.1 ∂(E.dec x0 π k) := by
  rw [← E.dec_fst x0 π k, integral_map measurable_fst.aemeasurable hf.aestronglyMeasurable]

lemma law_init (k : ℕ) : (E.law x0 π (k + 1)).map Fin.init = E.law x0 π k := by
  rw [law_succ, Measure.map_map measurable_init measurable_snoc]
  have : (Fin.init ∘ snoc : (Hist A O k × A) × O → Hist A O k) = Prod.fst ∘ Prod.fst := by
    funext p; exact init_snoc p
  rw [this, ← Measure.map_map measurable_fst measurable_fst]
  change ((E.dec x0 π k ⊗ₘ E.obsAt x0 k).fst).map Prod.fst = _
  rw [Measure.fst_compProd, dec_fst]

/-! ### Integrability: envelopes -/

/-- A growth bound: `W n x` dominates the expected absolute return of any `n` steps from `x`. It may be unbounded in `x`
and may grow with `n`, so Gaussian rewards are allowed. -/
structure Envelope (r : O → ℝ) (γ : ℝ≥0) (W : ℕ → X → ℝ≥0∞) : Prop where
  meas : ∀ n, Measurable (W n)
  step : ∀ n x a, ∫⁻ o, (‖r o‖ₑ + γ * W n (E.step x a o)) ∂(E.obs (x, a)) ≤ W (n + 1) x

variable {E x0 π} {r : O → ℝ} {γ : ℝ≥0} {W : ℕ → X → ℝ≥0∞}

lemma step_meas' (x : X) (a : A) : Measurable (E.step x a) :=
  E.step_meas.comp (f := fun o => ((x, a), o)) (measurable_const.prodMk measurable_id)

/-- Expected envelopes never exceed the initial one, whatever the policy. -/
lemma Envelope.state_le (hW : E.Envelope r γ W) : ∀ k m,
    (γ : ℝ≥0∞) ^ k * ∫⁻ h, W m (E.state x0 k h) ∂(E.law x0 π k) ≤ W (m + k) x0
  | 0, m => by simp [state]
  | k + 1, m => by
    have hS := E.measurable_state x0 (k + 1)
    calc (γ : ℝ≥0∞) ^ (k + 1) * ∫⁻ h, W m (E.state x0 (k + 1) h) ∂(E.law x0 π (k + 1))
        = γ ^ k * ∫⁻ p, γ * ∫⁻ o, W m (E.state x0 (k + 1) (snoc (p, o))) ∂(E.obs (E.sa x0 k p)) ∂(E.dec x0 π k) := by
          rw [E.lintegral_law_succ x0 π k (f := fun h => W m (E.state x0 (k + 1) h)) ((hW.meas m).comp hS), pow_succ, mul_assoc]
          congr 1
          rw [lintegral_const_mul' _ _ ENNReal.coe_ne_top]
      _ ≤ γ ^ k * ∫⁻ p, W (m + 1) (E.state x0 k p.1) ∂(E.dec x0 π k) := by
          gcongr with p
          refine le_trans ?_ (hW.step m (E.state x0 k p.1) p.2)
          rw [← lintegral_const_mul' _ _ ENNReal.coe_ne_top]
          refine lintegral_mono fun o => ?_
          simp only [state_snoc]
          exact le_add_self
      _ = γ ^ k * ∫⁻ h, W (m + 1) (E.state x0 k h) ∂(E.law x0 π k) := by
          rw [E.lintegral_law_eq x0 π k (f := fun h => W (m + 1) (E.state x0 k h)) ((hW.meas _).comp (E.measurable_state x0 k))]
      _ ≤ W (m + 1 + k) x0 := Envelope.state_le hW k (m + 1)
      _ = W (m + (k + 1)) x0 := by congr 1; ring

lemma Envelope.reward_le (hW : E.Envelope r γ W) (k m : ℕ) :
    (γ : ℝ≥0∞) ^ k * ∫⁻ p, ∫⁻ o, ‖r o‖ₑ ∂(E.obs (E.sa x0 k p)) ∂(E.dec x0 π k) ≤ W (m + 1 + k) x0 := by
  refine le_trans ?_ (hW.state_le (π := π) k (m + 1))
  rw [E.lintegral_law_eq x0 π k (f := fun h => W (m + 1) (E.state x0 k h)) ((hW.meas _).comp (E.measurable_state x0 k))]
  gcongr with p
  exact le_trans (lintegral_mono fun o => le_self_add) (hW.step m (E.state x0 k p.1) p.2)

lemma lt_top_of_pow_mul {γ : ℝ≥0} (hγ : 0 < γ) {k : ℕ} {a b : ℝ≥0∞} (h : (γ : ℝ≥0∞) ^ k * a ≤ b) (hb : b ≠ ∞) :
    a < ∞ := by
  refine lt_top_iff_ne_top.2 fun ha => hb (top_le_iff.1 (le_trans (le_of_eq ?_) h))
  rw [ha, ENNReal.mul_top]
  exact pow_ne_zero _ (by exact_mod_cast hγ.ne')

/-- Reward at step `k` is integrable under the joint law of history, action and observation. -/
lemma Envelope.integrable_reward (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) {k m : ℕ}
    (hfin : W (m + 1 + k) x0 ≠ ∞) :
    Integrable (fun q : (Hist A O k × A) × O => r q.2) (E.dec x0 π k ⊗ₘ E.obsAt x0 k) := by
  refine ⟨(hr.comp measurable_snd).aestronglyMeasurable, ?_⟩
  rw [HasFiniteIntegral, Measure.lintegral_compProd (by fun_prop)]
  exact lt_top_of_pow_mul hγ (hW.reward_le k m) hfin

/-- Any function dominated by the envelope is integrable along any policy. -/
lemma Envelope.integrable_state (hW : E.Envelope r γ W) (hγ : 0 < γ) {k m : ℕ} (hfin : W (m + k) x0 ≠ ∞)
    {V : X → ℝ} (hV : Measurable V) (hVW : ∀ x, ‖V x‖ₑ ≤ W m x) :
    Integrable (fun h => V (E.state x0 k h)) (E.law x0 π k) := by
  refine ⟨(hV.comp (E.measurable_state x0 k)).aestronglyMeasurable, ?_⟩
  exact lt_of_le_of_lt (lintegral_mono fun h => hVW _) (lt_top_of_pow_mul hγ (hW.state_le k m) hfin)

lemma Envelope.integrable_dec (hW : E.Envelope r γ W) (hγ : 0 < γ) {k m : ℕ} (hfin : W (m + k) x0 ≠ ∞)
    {F : X → A → ℝ} (hF : Measurable fun q : X × A => F q.1 q.2) (hFW : ∀ x a, ‖F x a‖ₑ ≤ W m x) :
    Integrable (fun p : Hist A O k × A => F (E.state x0 k p.1) p.2) (E.dec x0 π k) := by
  refine ⟨(hF.comp (E.measurable_sa x0 k)).aestronglyMeasurable, ?_⟩
  refine lt_of_le_of_lt (lintegral_mono fun p => hFW _ _) ?_
  have := lt_top_of_pow_mul hγ (hW.state_le (π := π) k m) hfin
  rwa [E.lintegral_law_eq x0 π k (f := fun h => W m (E.state x0 k h)) ((hW.meas _).comp (E.measurable_state x0 k))] at this

/-! ### Returns -/

lemma integral_law_succ (k : ℕ) {f : Hist A O (k + 1) → ℝ} (hf : Measurable f)
    (hi : Integrable (fun q => f (snoc q)) (E.dec x0 π k ⊗ₘ E.obsAt x0 k)) :
    ∫ τ, f τ ∂(E.law x0 π (k + 1)) = ∫ p, ∫ o, f (snoc (p, o)) ∂(E.obs (E.sa x0 k p)) ∂(E.dec x0 π k) := by
  rw [law_succ, integral_map measurable_snoc.aemeasurable hf.aestronglyMeasurable, Measure.integral_compProd hi]
  rfl

lemma measurable_sum (hr : Measurable r) (k : ℕ) :
    Measurable fun τ : Hist A O k => ∑ i : Fin k, (γ : ℝ) ^ (i : ℕ) * r (τ i).2 :=
  Finset.measurable_sum _ fun i _ => (hr.comp (measurable_pi_apply i).snd).const_mul _

lemma Envelope.integrable_last (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) {k m : ℕ}
    (hfin : W (m + 1 + k) x0 ≠ ∞) :
    Integrable (fun τ : Hist A O (k + 1) => r (τ (Fin.last k)).2) (E.law x0 π (k + 1)) := by
  have hm : Measurable fun τ : Hist A O (k + 1) => r (τ (Fin.last k)).2 := hr.comp (measurable_pi_apply _).snd
  rw [law_succ, integrable_map_measure hm.aestronglyMeasurable measurable_snoc.aemeasurable]
  simpa [Function.comp_def] using hW.integrable_reward (π := π) hγ hr hfin

lemma Envelope.integrable_sum (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) : ∀ k m, W (m + k) x0 ≠ ∞ →
    Integrable (fun τ : Hist A O k => ∑ i : Fin k, (γ : ℝ) ^ (i : ℕ) * r (τ i).2) (E.law x0 π k)
  | 0, _, _ => by simp
  | k + 1, m, h => by
    simp only [Fin.sum_univ_castSucc, Fin.val_castSucc, Fin.val_last]
    have h' : W (m + 1 + k) x0 ≠ ∞ := by rwa [add_assoc, add_comm 1 k]
    refine Integrable.add ?_ ((hW.integrable_last hγ hr h').const_mul _)
    have := Envelope.integrable_sum hW hγ hr k (m + 1) h'
    rw [← E.law_init x0 π k, integrable_map_measure (measurable_sum hr k).aestronglyMeasurable
      measurable_init.aemeasurable] at this
    exact this

/-- One more step adds the expected discounted reward of that step. -/
lemma Envelope.ret_succ (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) {k m : ℕ}
    (hfin : W (m + 1 + k) x0 ≠ ∞) :
    E.ret x0 π r γ (k + 1) = E.ret x0 π r γ k
      + γ ^ k * ∫ p, ∫ o, r o ∂(E.obs (E.sa x0 k p)) ∂(E.dec x0 π k) := by
  have h1 := hW.integrable_sum (π := π) hγ hr k (m + 1) hfin
  have h2 := hW.integrable_last (π := π) hγ hr hfin
  have h1' := h1
  rw [← E.law_init x0 π k, integrable_map_measure (measurable_sum hr k).aestronglyMeasurable
    measurable_init.aemeasurable] at h1'
  have e : E.ret x0 π r γ k
      = ∫ τ, ∑ i : Fin k, (γ : ℝ) ^ (i : ℕ) * r (τ i.castSucc).2 ∂(E.law x0 π (k + 1)) := by
    rw [ret, ← E.law_init x0 π k, integral_map measurable_init.aemeasurable (measurable_sum hr k).aestronglyMeasurable]
    rfl
  rw [e, ret]
  simp only [Fin.sum_univ_castSucc, Fin.val_castSucc, Fin.val_last]
  rw [integral_add (by exact h1') (h2.const_mul _), integral_const_mul,
    integral_law_succ k (f := fun τ => r (τ (Fin.last k)).2) (hr.comp (measurable_pi_apply _).snd)
      (by simpa using hW.integrable_reward (π := π) hγ hr hfin)]
  simp

/-! ### Bellman backup and the exact regret identity -/

variable (E r γ) in
/-- Expected reward plus discounted value of the next state. -/
noncomputable def backup (V : X → ℝ) (x : X) (a : A) : ℝ := ∫ o, (r o + γ * V (E.step x a o)) ∂(E.obs (x, a))

lemma measurable_backup (hr : Measurable r) {V : X → ℝ} (hV : Measurable V) :
    Measurable fun q : X × A => E.backup r γ V q.1 q.2 := by
  have h : StronglyMeasurable fun q : (X × A) × O => r q.2 + γ * V (E.step q.1.1 q.1.2 q.2) :=
    ((hr.comp measurable_snd).add ((hV.comp E.step_meas).const_mul _)).stronglyMeasurable
  exact (h.integral_kernel_prod_right' (κ := E.obs)).measurable

lemma Envelope.backup_le (hW : E.Envelope r γ W) {n : ℕ} {V : X → ℝ} (hVW : ∀ x, ‖V x‖ₑ ≤ W n x) (x : X) (a : A) :
    ‖E.backup r γ V x a‖ₑ ≤ W (n + 1) x := by
  refine le_trans (eNorm_integral_le_lintegral_eNorm _) (le_trans (lintegral_mono fun o => ?_) (hW.step n x a))
  refine le_trans (eNorm_add_le _ _) ?_
  gcongr
  rw [eNorm_mul]
  gcongr
  · simp
  · exact hVW _

/-- **Exact accounting.** For any policy and any candidate value `V`, what `V` promises at the start is the return, plus the
one-step surpluses of `V` over its own backup along the policy's own states and actions, plus what is promised at the end. -/
theorem value_eq_ret_add (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) {V : ℕ → X → ℝ}
    (hV : ∀ n, Measurable (V n)) (hVW : ∀ n x, ‖V n x‖ₑ ≤ W n x) : ∀ k m, W (m + k) x0 ≠ ∞ →
    V (m + k) x0 = E.ret x0 π r γ k
      + ∑ j ∈ Finset.range k, (γ : ℝ) ^ j *
          ∫ q, (V (m + k - 1 - j + 1) q.1 - E.backup r γ (V (m + k - 1 - j)) q.1 q.2) ∂(E.visit x0 π j)
      + γ ^ k * ∫ h, V m (E.state x0 k h) ∂(E.law x0 π k)
  | 0, m, _ => by simp [ret, law, state]
  | k + 1, m, h => by
    have h' : W (m + 1 + k) x0 ≠ ∞ := by rwa [add_assoc, add_comm 1 k]
    have IH := value_eq_ret_add hW hγ hr hV hVW k (m + 1) h'
    have e : m + (k + 1) = m + 1 + k := by ring
    have ek : m + 1 + k - 1 - k = m := by omega
    rw [e, IH, Finset.sum_range_succ, hW.ret_succ hγ hr h', ek]
    have iV : Integrable (fun p : Hist A O k × A => V (m + 1) (E.state x0 k p.1)) (E.dec x0 π k) :=
      hW.integrable_dec hγ h' (F := fun x _ => V (m + 1) x) ((hV _).comp measurable_fst) fun x _ => hVW _ x
    have iB : Integrable (fun p : Hist A O k × A => E.backup r γ (V m) (E.state x0 k p.1) p.2) (E.dec x0 π k) :=
      hW.integrable_dec hγ h' (measurable_backup hr (hV m)) fun x a => hW.backup_le (hVW m) x a
    have iR := hW.integrable_reward (π := π) hγ hr h'
    have mS : Measurable fun h : Hist A O (k + 1) => V m (E.state x0 (k + 1) h) :=
      (hV m).comp (E.measurable_state x0 (k + 1))
    have iN : Integrable (fun q : (Hist A O k × A) × O => V m (E.state x0 (k + 1) (snoc q)))
        (E.dec x0 π k ⊗ₘ E.obsAt x0 k) := by
      have := hW.integrable_state (π := π) hγ h (hV m) (hVW m)
      rwa [law_succ, integrable_map_measure mS.aestronglyMeasurable measurable_snoc.aemeasurable] at this
    have s1 : ∫ q, (V (m + 1) q.1 - E.backup r γ (V m) q.1 q.2) ∂(E.visit x0 π k)
        = ∫ h, V (m + 1) (E.state x0 k h) ∂(E.law x0 π k)
          - ∫ p, E.backup r γ (V m) (E.state x0 k p.1) p.2 ∂(E.dec x0 π k) := by
      have mD : Measurable fun q : X × A => V (m + 1) q.1 - E.backup r γ (V m) q.1 q.2 :=
        ((hV _).comp measurable_fst).sub (measurable_backup hr (hV m))
      rw [visit, integral_map (E.measurable_sa x0 k).aemeasurable mD.aestronglyMeasurable]
      refine (integral_sub iV iB).trans ?_
      congr 1
      exact (E.integral_law_eq x0 π k (f := fun h => V (m + 1) (E.state x0 k h)) ((hV _).comp (E.measurable_state x0 k))).symm
    have s2 : ∫ p, E.backup r γ (V m) (E.state x0 k p.1) p.2 ∂(E.dec x0 π k)
        = ∫ p, ∫ o, r o ∂(E.obs (E.sa x0 k p)) ∂(E.dec x0 π k)
          + γ * ∫ h, V m (E.state x0 (k + 1) h) ∂(E.law x0 π (k + 1)) := by
      rw [integral_law_succ k mS iN]
      have a1 := Measure.integral_compProd (iR.add (iN.const_mul (γ : ℝ)))
      have a2 := integral_add iR (iN.const_mul (γ : ℝ))
      have a3 := Measure.integral_compProd iR
      have a4 := Measure.integral_compProd iN
      rw [integral_const_mul, a3, a4] at a2
      refine Eq.trans ?_ (a1.symm.trans a2)
      refine integral_congr_ae (Filter.Eventually.of_forall fun p => ?_)
      simp only [backup, Pi.add_apply, state_snoc]
      rfl
    rw [s1, s2]
    ring

end Env

end Bamdp
