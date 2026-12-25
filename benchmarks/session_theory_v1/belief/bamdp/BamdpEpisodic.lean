import BamdpReplan
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.Probability.Moments.SubGaussian

/-!
# Decisions inside episodes: what an episode-long planner loses against the Bayes optimum

A life is `N` episodes of `H` steps in one unknown world. Inside an episode the state moves, the agent acts at every step, and the belief
changes at every step. The rule looks only to the end of the current episode: it plans the remaining steps exactly on its memory, where the
belief keeps moving, with a bonus for the information each step will bring. It replans at every step and ignores later episodes.

This file is about any world with densities. Three parts:
1. `V_le_oracle`: no policy beats knowing the world, episode by episode.
2. `priced_life`: if knowing the world is worth at most `C` more than the plan's own index at the start of every episode, the life loses at
   most `N C + lam * room`.
3. `oracle_le_prudent`: how to get `C`. Compare with the plan "act as if the world were `θ'`", and pay for the difference between worlds with
   one change of measure for the whole episode (an entropic value) instead of one per step.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp

variable {Θ S Z A O P : Type*} [MeasurableSpace Θ] [MeasurableSpace S] [MeasurableSpace Z] [MeasurableSpace A] [MeasurableSpace O]
  [MeasurableSpace P]

/-- Episodes of `H` steps from `s0`. `on h s` says that `s` can be the state with `h` steps of the episode to go, `cap h s` bounds the pay
still to come in it, and `D` bounds the pay of an episode. Any `H`-step problem gets this form by keeping a step counter in the state. -/
structure Episodes (move : S → A → O → S) (r : O → ℝ) (H : ℕ) (s0 : S) (D : ℝ) where
  on : ℕ → S → Prop
  start : on H s0
  step : ∀ {h s} a o, on (h + 1) s → on h (move s a o)
  reset : ∀ {s}, on 0 s → s = s0
  cap : ℕ → S → ℝ
  cap_nonneg : ∀ h s, 0 ≤ cap h s
  cap_step : ∀ {h s} a o, on (h + 1) s → r o + cap h (move s a o) ≤ cap (h + 1) s
  cap_le : ∀ {h s}, on h s → cap h s ≤ D

namespace DensityModel

variable {ν : Measure Θ} {μ : Measure O} [SigmaFinite ν] [SigmaFinite μ] (D : DensityModel ν μ S Z A)

/-- What a step teaches (`gain`), and how much there is to learn in `n` steps (`room`). -/
structure Info where
  gain : Z → A → ℝ
  room : ℕ → Z → ℝ
  gain_meas : ∀ a, Measurable fun z => gain z a
  gain_nonneg : ∀ z a, 0 ≤ gain z a
  room_nonneg : ∀ n z, 0 ≤ room n z
  step : ∀ n z a o, room n (D.upd z a o) + gain z a ≤ room (n + 1) z

/-! ### Averages of bounded functions -/

section Averages

lemma lik_meas' (θ : Θ) (s : S) (a : A) : Measurable (D.lik θ s a) := measurable_section D.likU_meas (θ, (s, a))

lemma belief_meas' (z : Z) : Measurable (D.belief z) := measurable_section D.belief_meas z

lemma move_meas' (s : S) (a : A) : Measurable (D.move s a) :=
  D.move_meas.comp (f := fun o => ((s, a), o)) (measurable_const.prodMk measurable_id)

lemma lik_int (θ : Θ) (s : S) (a : A) : Integrable (D.lik θ s a) μ :=
  Integrable.of_integral_ne_zero (by rw [D.lik_one]; exact one_ne_zero)

lemma pred_int (z : Z) (a : A) : Integrable (D.pred z a) μ :=
  Integrable.of_integral_ne_zero (by rw [D.pred_one]; exact one_ne_zero)

lemma belief_int (z : Z) : Integrable (D.belief z) ν :=
  Integrable.of_integral_ne_zero (by rw [D.belief_one]; exact one_ne_zero)

variable {D}

lemma int_lik {f : O → ℝ} (hf : Measurable f) {C : ℝ} (hC : ∀ o, |f o| ≤ C) (θ : Θ) (s : S) (a : A) :
    Integrable (fun o => f o * D.lik θ s a o) μ :=
  (D.lik_int θ s a).bdd_mul hf.aestronglyMeasurable (Filter.Eventually.of_forall hC)

lemma int_pred {f : O → ℝ} (hf : Measurable f) {C : ℝ} (hC : ∀ o, |f o| ≤ C) (z : Z) (a : A) :
    Integrable (fun o => f o * D.pred z a o) μ :=
  (D.pred_int z a).bdd_mul hf.aestronglyMeasurable (Filter.Eventually.of_forall hC)

lemma int_belief {f : Θ → ℝ} (hf : Measurable f) {C : ℝ} (hC : ∀ θ, |f θ| ≤ C) (z : Z) :
    Integrable (fun θ => D.belief z θ * f θ) ν := by
  simpa only [mul_comm] using (D.belief_int z).bdd_mul hf.aestronglyMeasurable (Filter.Eventually.of_forall hC)

/-- A mean against a density of mass one stays between bounds. -/
lemma mean_mem {X : Type*} [MeasurableSpace X] {τ : Measure X} {p f : X → ℝ} (hp0 : ∀ x, 0 ≤ p x) (hp1 : ∫ x, p x ∂τ = 1) (hf : Measurable f)
    {l u : ℝ} (hl : ∀ x, l ≤ f x) (hu : ∀ x, f x ≤ u) : l ≤ ∫ x, f x * p x ∂τ ∧ ∫ x, f x * p x ∂τ ≤ u := by
  have hp : Integrable p τ := Integrable.of_integral_ne_zero (by rw [hp1]; exact one_ne_zero)
  have hi : Integrable (fun x => f x * p x) τ := hp.bdd_mul (c := max |l| |u|) hf.aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => abs_le_max_abs_abs (hl x) (hu x))
  have e : ∀ c : ℝ, ∫ x, c * p x ∂τ = c := fun c => by rw [integral_const_mul, hp1, mul_one]
  constructor
  · rw [← e l]; exact integral_mono (hp.const_mul l) hi fun x => mul_le_mul_of_nonneg_right (hl x) (hp0 x)
  · rw [← e u]; exact integral_mono hi (hp.const_mul u) fun x => mul_le_mul_of_nonneg_right (hu x) (hp0 x)

/-- Averaging over the world and then what it shows is averaging over what the memory expects to see and then the updated belief. -/
theorem tower_joint {f : Θ → O → ℝ} (hf : Measurable fun q : Θ × O => f q.1 q.2) {C : ℝ} (hC : ∀ θ o, |f θ o| ≤ C) (z : Z) (a : A) :
    Integrable (fun o => (∫ θ, D.belief (D.upd z a o) θ * f θ o ∂ν) * D.pred z a o) μ ∧
      ∫ o, (∫ θ, D.belief (D.upd z a o) θ * f θ o ∂ν) * D.pred z a o ∂μ
        = ∫ θ, D.belief z θ * ∫ o, f θ o * D.lik θ (D.phys z) a o ∂μ ∂ν := by
  have ml : Measurable fun p : Θ × O => D.lik p.1 (D.phys z) a p.2 :=
    D.lik_meas.comp (f := fun p : Θ × O => ((p.1, (D.phys z, a)), p.2))
      ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
  have mb := D.belief_meas' z
  have mJ : Measurable fun p : Θ × O => D.belief z p.1 * D.lik p.1 (D.phys z) a p.2 := (mb.comp measurable_fst).mul ml
  have iJ : Integrable (fun p : Θ × O => D.belief z p.1 * D.lik p.1 (D.phys z) a p.2) (ν.prod μ) := by
    refine (integrable_prod_iff mJ.aestronglyMeasurable).2 ⟨Filter.Eventually.of_forall fun θ => (D.lik_int θ (D.phys z) a).const_mul (D.belief z θ),
      (D.belief_int z).congr (Filter.Eventually.of_forall fun θ => ?_)⟩
    have h : ∀ o, ‖D.belief z θ * D.lik θ (D.phys z) a o‖ = D.belief z θ * D.lik θ (D.phys z) a o := fun o =>
      Real.norm_of_nonneg (mul_nonneg (D.belief_nonneg _ _) (D.lik_nonneg _ _ _ _))
    dsimp only
    rw [integral_congr_ae (Filter.Eventually.of_forall h), integral_const_mul, D.lik_one, mul_one]
  have iH : Integrable (fun p : Θ × O => f p.1 p.2 * (D.belief z p.1 * D.lik p.1 (D.phys z) a p.2)) (ν.prod μ) :=
    iJ.bdd_mul hf.aestronglyMeasurable (Filter.Eventually.of_forall fun p => hC p.1 p.2)
  have e : ∀ o, ∫ θ, f θ o * (D.belief z θ * D.lik θ (D.phys z) a o) ∂ν = (∫ θ, D.belief (D.upd z a o) θ * f θ o ∂ν) * D.pred z a o :=
    fun o => by
      rw [mul_comm, ← integral_const_mul]
      refine integral_congr_ae (Filter.Eventually.of_forall fun θ => ?_)
      dsimp only
      rw [D.bayes]; ring
  refine ⟨iH.integral_prod_right.congr (Filter.Eventually.of_forall e), ?_⟩
  rw [← integral_congr_ae (Filter.Eventually.of_forall e), ← integral_integral_swap iH]
  refine integral_congr_ae (Filter.Eventually.of_forall fun θ => ?_)
  dsimp only
  rw [← integral_const_mul]
  exact integral_congr_ae (Filter.Eventually.of_forall fun o => by ring)

end Averages

/-! ### 1. Knowing the world -/

section Oracle

variable (r : O → ℝ)

/-- Best expected pay of `h` steps from `s` in the world `θ`, when `θ` is known. -/
noncomputable def oracle : ℕ → Θ → S → ℝ
  | 0, _, _ => 0
  | h + 1, θ, s => ⨆ a, ∫ o, (r o + oracle h θ (D.move s a o)) * D.lik θ s a o ∂μ

/-- Its average over the belief, from a fixed state. -/
noncomputable def known (h : ℕ) (s : S) (z : Z) : ℝ := ∫ θ, D.belief z θ * D.oracle r h θ s ∂ν

/-- `oracle` is the ordinary optimal value of the known world, so it beats every history-dependent policy there. -/
lemma oracle_eq (h : ℕ) (θ : Θ) : D.oracle r h θ = (D.world θ).Vstar r 1 h := by
  induction h with
  | zero => rfl
  | succ h ih =>
    funext s
    refine iSup_congr fun a => ?_
    have e : (D.world θ).backup r 1 ((D.world θ).Vstar r 1 h) s a =
        ∫ o, (r o + ((1 : ℝ≥0) : ℝ) * (D.world θ).Vstar r 1 h (D.move s a o)) * D.lik θ s a o ∂μ :=
      integral_densKer D.likU_meas (fun _ _ => D.lik_nonneg _ _ _ _) (θ, (s, a)) _
    rw [e, ← ih]; simp only [NNReal.coe_one, one_mul]

variable {D r} [Finite A] [Nonempty A] {ρ : ℝ} (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ)

lemma oracle_look_meas {f : Θ × S → ℝ} (hr : Measurable r) (hf : Measurable f) (a : A) :
    Measurable fun q : Θ × S => ∫ o, (r o + f (q.1, D.move q.2 a o)) * D.lik q.1 q.2 a o ∂μ := by
  have m1 : Measurable fun p : (Θ × S) × O => D.move p.1.2 a p.2 :=
    D.move_meas.comp (f := fun p : (Θ × S) × O => ((p.1.2, a), p.2)) ((measurable_fst.snd.prodMk measurable_const).prodMk measurable_snd)
  have m2 : Measurable fun p : (Θ × S) × O => D.lik p.1.1 p.1.2 a p.2 :=
    D.lik_meas.comp (f := fun p : (Θ × S) × O => ((p.1.1, (p.1.2, a)), p.2))
      ((measurable_fst.fst.prodMk (measurable_fst.snd.prodMk measurable_const)).prodMk measurable_snd)
  exact (((hr.comp measurable_snd).add (hf.comp (measurable_fst.fst.prodMk m1))).mul m2).stronglyMeasurable.integral_prod_right.measurable

include hr in
lemma oracle_meas : ∀ h, Measurable fun q : Θ × S => D.oracle r h q.1 q.2
  | 0 => measurable_const
  | h + 1 => Measurable.iSup fun a => oracle_look_meas hr (oracle_meas h) a

include hr in
lemma oracle_meas_world (h : ℕ) (s : S) : Measurable fun θ => D.oracle r h θ s :=
  (oracle_meas hr h).comp (measurable_id.prodMk measurable_const)

include hr in
lemma oracle_meas_state (h : ℕ) (θ : Θ) : Measurable (D.oracle r h θ) :=
  (oracle_meas hr h).comp (measurable_const.prodMk measurable_id)

lemma le_oracle (h : ℕ) (θ : Θ) (s : S) (a : A) : ∫ o, (r o + D.oracle r h θ (D.move s a o)) * D.lik θ s a o ∂μ ≤ D.oracle r (h + 1) θ s :=
  le_ciSup (f := fun a => ∫ o, (r o + D.oracle r h θ (D.move s a o)) * D.lik θ s a o ∂μ) (Set.finite_range _).bddAbove a

include hr h0 hρ in
lemma oracle_mem : ∀ h θ s, 0 ≤ D.oracle r h θ s ∧ D.oracle r h θ s ≤ h * ρ
  | 0, _, _ => by simp [oracle]
  | h + 1, θ, s => by
    have m : ∀ a, Measurable fun o => r o + D.oracle r h θ (D.move s a o) := fun a =>
      hr.add ((oracle_meas_state hr h θ).comp (D.move_meas' s a))
    have k := fun a => mean_mem (τ := μ) (D.lik_nonneg θ s a) (D.lik_one θ s a) (m a) (l := 0) (u := (h + 1 : ℕ) * ρ)
      (fun o => add_nonneg (h0 o) (oracle_mem h θ _).1) (fun o => by have := (oracle_mem h θ (D.move s a o)).2; have := hρ o; push_cast; linarith)
    exact ⟨(k (Classical.arbitrary A)).1.trans (le_oracle h θ s _), ciSup_le fun a => (k a).2⟩

include hr h0 hρ in
lemma known_mem (h : ℕ) (s : S) (z : Z) : 0 ≤ D.known r h s z ∧ D.known r h s z ≤ h * ρ := by
  have b := fun θ => oracle_mem (D := D) hr h0 hρ h θ s
  have := mean_mem (D.belief_nonneg z) (D.belief_one z) (oracle_meas_world hr h s) (fun θ => (b θ).1) fun θ => (b θ).2
  simpa only [known, mul_comm] using this

lemma look_meas {V : Z → ℝ} (hr : Measurable r) (hV : Measurable V) (a : A) : Measurable fun z => D.look r 1 V z a := by
  have := (Env.measurable_backup (E := D.memory) (γ := 1) hr hV).comp (measurable_id.prodMk (measurable_const (a := a)))
  simpa only [Function.comp_def, look_eq, id] using this

lemma look_one (V : Z → ℝ) (z : Z) (a : A) : D.look r 1 V z a = ∫ o, (r o + V (D.upd z a o)) * D.pred z a o ∂μ := by
  simp only [look, NNReal.coe_one, one_mul]

/-- What an informed agent earns in a later episode does not move, on average, when the belief does. -/
lemma known_tower (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) (H : ℕ) (s0 : S) (z : Z) (a : A) :
    Integrable (fun o => D.known r H s0 (D.upd z a o) * D.pred z a o) μ ∧
      ∫ o, D.known r H s0 (D.upd z a o) * D.pred z a o ∂μ = D.known r H s0 z := by
  have b := fun θ => oracle_mem (D := D) hr h0 hρ H θ s0
  have m : Measurable fun q : Θ × O => D.oracle r H q.1 s0 := (oracle_meas_world hr H s0).comp measurable_fst
  have key := tower_joint (D := D) (f := fun θ _ => D.oracle r H θ s0) m (C := H * ρ)
    (fun θ _ => by rw [abs_of_nonneg (b θ).1]; exact (b θ).2) z a
  refine ⟨key.1, key.2.trans (integral_congr_ae (Filter.Eventually.of_forall fun θ => ?_))⟩
  dsimp only
  rw [integral_const_mul, D.lik_one, mul_one]

lemma look_oracle_meas (hr : Measurable r) (h : ℕ) (s : S) (a : A) :
    Measurable fun θ => ∫ o, (r o + D.oracle r h θ (D.move s a o)) * D.lik θ s a o ∂μ :=
  (oracle_look_meas (D := D) (f := fun q => D.oracle r h q.1 q.2) hr (oracle_meas hr h) a).comp (f := fun θ => (θ, s))
    (measurable_id.prodMk measurable_const)

/-- Pay now and `h` more steps in a known world, averaged over what the step shows. -/
lemma known_look (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) (h : ℕ) (z : Z) (a : A) :
    Integrable (fun o => (r o + D.known r h (D.move (D.phys z) a o) (D.upd z a o)) * D.pred z a o) μ ∧
      ∫ o, (r o + D.known r h (D.move (D.phys z) a o) (D.upd z a o)) * D.pred z a o ∂μ
        = ∫ θ, D.belief z θ * ∫ o, (r o + D.oracle r h θ (D.move (D.phys z) a o)) * D.lik θ (D.phys z) a o ∂μ ∂ν := by
  have b := oracle_mem (D := D) hr h0 hρ h
  have m1 : Measurable fun p : Θ × O => D.oracle r h p.1 (D.move (D.phys z) a p.2) :=
    (oracle_meas hr h).comp (measurable_fst.prodMk ((D.move_meas' _ _).comp measurable_snd))
  have key := tower_joint (D := D) (f := fun θ o => r o + D.oracle r h θ (D.move (D.phys z) a o)) ((hr.comp measurable_snd).add m1)
    (C := ρ + h * ρ) (fun θ o => by
      have b1 := b θ (D.move (D.phys z) a o)
      rw [abs_of_nonneg (add_nonneg (h0 o) b1.1)]; exact add_le_add (hρ o) b1.2) z a
  have e : ∀ o, ∫ θ, D.belief (D.upd z a o) θ * (r o + D.oracle r h θ (D.move (D.phys z) a o)) ∂ν
      = r o + D.known r h (D.move (D.phys z) a o) (D.upd z a o) := fun o => by
    have i := int_belief (D := D) (oracle_meas_world hr h (D.move (D.phys z) a o)) (C := h * ρ)
      (fun θ => by rw [abs_of_nonneg (b θ _).1]; exact (b θ _).2) (D.upd z a o)
    simp only [mul_add]
    rw [integral_add ((D.belief_int _).mul_const _) i, integral_mul_const, D.belief_one, one_mul]
    rfl
  simp only [e] at key
  exact key

lemma V_mem (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) :
    ∀ n, Measurable (D.V r 1 n) ∧ ∀ z, 0 ≤ D.V r 1 n z ∧ D.V r 1 n z ≤ n * ρ
  | 0 => ⟨measurable_const, fun z => by simp [V]⟩
  | n + 1 => by
    obtain ⟨m, b⟩ := V_mem hr h0 hρ n
    refine ⟨Measurable.iSup fun a => look_meas hr m a, fun z => ?_⟩
    have k := fun a => mean_mem (τ := μ) (D.pred_nonneg z a) (D.pred_one z a) (f := fun o => r o + D.V r 1 n (D.upd z a o))
      (hr.add (m.comp (D.upd_meas' z a))) (l := 0) (u := (n + 1 : ℕ) * ρ)
      (fun o => add_nonneg (h0 o) (b _).1) (fun o => by have := (b (D.upd z a o)).2; have := hρ o; push_cast; linarith)
    simp only [V, look_one]
    exact ⟨(k (Classical.arbitrary A)).1.trans (le_ciSup (f := fun a => ∫ o, (r o + D.V r 1 n (D.upd z a o)) * D.pred z a o ∂μ)
      (Set.finite_range _).bddAbove (Classical.arbitrary A)), ciSup_le fun a => (k a).2⟩

/-- The value of a table bounded by `u` one step later. -/
lemma look_int {V : Z → ℝ} (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) (hV : Measurable V) {u : ℝ} (z : Z) (a : A)
    (hu : ∀ o, |V (D.upd z a o)| ≤ u) : Integrable (fun o => (r o + V (D.upd z a o)) * D.pred z a o) μ :=
  int_pred (D := D) (f := fun o => r o + V (D.upd z a o)) (hr.add (hV.comp (D.upd_meas' z a))) (C := ρ + u) (fun o => by
    refine (abs_add_le _ _).trans (add_le_add ?_ (hu o)); rw [abs_of_nonneg (h0 o)]; exact hρ o) z a

lemma V_step (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) {H : ℕ} {s0 : S} {C : ℝ} (E : Episodes D.move r H s0 C) (q h : ℕ)
    (ih : ∀ z, E.on h (D.phys z) → D.V r 1 (q * H + h) z ≤ D.known r h (D.phys z) z + q * D.known r H s0 z) (z : Z)
    (hz : E.on (h + 1) (D.phys z)) : D.V r 1 (q * H + (h + 1)) z ≤ D.known r (h + 1) (D.phys z) z + q * D.known r H s0 z := by
  refine ciSup_le fun a => ?_
  obtain ⟨m, b⟩ := V_mem (D := D) hr h0 hρ (q * H + h)
  have k1 := known_look (D := D) hr h0 hρ h z a
  have k2 := known_tower (D := D) hr h0 hρ H s0 z a
  have i := look_int (D := D) hr h0 hρ m z a fun o => by rw [abs_of_nonneg (b _).1]; exact (b _).2
  have b1 := oracle_mem (D := D) hr h0 hρ
  have nn : ∀ θ, 0 ≤ ∫ o, (r o + D.oracle r h θ (D.move (D.phys z) a o)) * D.lik θ (D.phys z) a o ∂μ := fun θ =>
    integral_nonneg fun o => mul_nonneg (add_nonneg (h0 o) (b1 h θ _).1) (D.lik_nonneg _ _ _ _)
  have s1 : D.look r 1 (D.V r 1 (q * H + h)) z a ≤
      ∫ o, ((r o + D.known r h (D.move (D.phys z) a o) (D.upd z a o)) * D.pred z a o + q * (D.known r H s0 (D.upd z a o) * D.pred z a o)) ∂μ := by
    rw [look_one]
    refine integral_mono i (k1.1.add (k2.1.const_mul _)) fun o => ?_
    have := ih (D.upd z a o) (by rw [D.phys_upd]; exact E.step a o hz)
    rw [D.phys_upd] at this
    have := mul_le_mul_of_nonneg_right (add_le_add_right this (r o)) (D.pred_nonneg z a o)
    dsimp only; linarith
  have s2 : ∫ θ, D.belief z θ * ∫ o, (r o + D.oracle r h θ (D.move (D.phys z) a o)) * D.lik θ (D.phys z) a o ∂μ ∂ν
      ≤ D.known r (h + 1) (D.phys z) z :=
    integral_mono (int_belief (look_oracle_meas hr h (D.phys z) a) (C := (h + 1 : ℕ) * ρ)
        (fun θ => by rw [abs_of_nonneg (nn θ)]; exact (le_oracle h θ _ a).trans (b1 _ _ _).2) z)
      (int_belief (oracle_meas_world hr (h + 1) (D.phys z)) (C := (h + 1 : ℕ) * ρ)
        (fun θ => by rw [abs_of_nonneg (b1 _ _ _).1]; exact (b1 _ _ _).2) z)
      fun θ => mul_le_mul_of_nonneg_left (le_oracle h θ _ a) (D.belief_nonneg _ _)
  rw [integral_add k1.1 (k2.1.const_mul _), integral_const_mul, k1.2, k2.2] at s1
  exact s1.trans (by linarith)

/-- **No policy beats knowing the world.** `q` whole episodes and `h` steps of the current one are worth at most what an agent told the
world would earn, averaged over the belief. -/
theorem V_le_oracle (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) {H : ℕ} {s0 : S} {C : ℝ} (E : Episodes D.move r H s0 C) :
    ∀ q h z, E.on h (D.phys z) → D.V r 1 (q * H + h) z ≤ D.known r h (D.phys z) z + q * D.known r H s0 z := by
  intro q
  induction q with
  | zero =>
    intro h
    induction h with
    | zero => intro z _; simp [V, known, oracle]
    | succ h ih => exact V_step hr h0 hρ E 0 h ih
  | succ q iq =>
    intro h
    induction h with
    | zero =>
      intro z hz
      have hs := E.reset hz
      have := iq H z (hs ▸ E.start)
      rw [hs] at this ⊢
      have e : (q + 1) * H + 0 = q * H + H := by ring
      have z0 : D.known r 0 s0 z = 0 := by simp [known, oracle]
      rw [e, z0]; push_cast; linarith
    | succ h ih => exact V_step hr h0 hρ E (q + 1) h ih

end Oracle

/-! ### 2. The rule, and the accounting over a life -/

section Life

variable (r : O → ℝ) (I : D.Info) (lam : ℝ)

/-- What the best plan for the next `h` steps promises on the memory: expected pay plus `lam` times what is learned on the way. The belief
moves inside the recursion. Nothing after these `h` steps counts. -/
noncomputable def index : ℕ → Z → ℝ
  | 0, _ => 0
  | h + 1, z => ⨆ a, (D.look r 1 (index h) z a + lam * I.gain z a)

/-- The same for a given first action, with `h` steps to go after it. -/
noncomputable def score (h : ℕ) (z : Z) (a : A) : ℝ := D.look r 1 (D.index r I lam h) z a + lam * I.gain z a

variable {D r I lam} [Finite A] [Nonempty A] {ρ : ℝ}

lemma score_le_index (h : ℕ) (z : Z) (a : A) : D.score r I lam h z a ≤ D.index r I lam (h + 1) z :=
  le_ciSup (f := D.score r I lam h z) (Set.finite_range _).bddAbove a

lemma index_mem (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) (hlam : 0 ≤ lam) :
    ∀ h, Measurable (D.index r I lam h) ∧ ∀ z, 0 ≤ D.index r I lam h z ∧ D.index r I lam h z ≤ h * ρ + lam * I.room h z
  | 0 => ⟨measurable_const, fun z => by simpa [index] using mul_nonneg hlam (I.room_nonneg 0 z)⟩
  | h + 1 => by
    obtain ⟨m, b⟩ := index_mem hr h0 hρ hlam h
    refine ⟨Measurable.iSup fun a => (look_meas hr m a).add ((I.gain_meas a).const_mul _), fun z => ?_⟩
    have k := fun a => mean_mem (τ := μ) (D.pred_nonneg z a) (D.pred_one z a) (f := fun o => r o + D.index r I lam h (D.upd z a o))
      (hr.add (m.comp (D.upd_meas' z a))) (l := 0) (u := (h + 1 : ℕ) * ρ + lam * (I.room (h + 1) z - I.gain z a))
      (fun o => add_nonneg (h0 o) (b _).1) (fun o => by
        have := (b (D.upd z a o)).2; have := hρ o
        have := mul_le_mul_of_nonneg_left (I.step h z a o) hlam
        push_cast; linarith)
    simp only [← look_one] at k
    let a := Classical.arbitrary A
    refine ⟨?_, ciSup_le fun a => ?_⟩
    · exact (add_nonneg (k a).1 (mul_nonneg hlam (I.gain_nonneg z a))).trans (score_le_index h z a)
    · have := (k a).2; linarith

lemma index_int (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) (hlam : 0 ≤ lam) (h : ℕ) (z : Z) (a : A) :
    Integrable (fun o => (r o + D.index r I lam h (D.upd z a o)) * D.pred z a o) μ := by
  obtain ⟨m, b⟩ := index_mem (D := D) (I := I) hr h0 hρ hlam h
  refine look_int hr h0 hρ m z a (u := h * ρ + lam * I.room (h + 1) z) fun o => ?_
  rw [abs_of_nonneg (b _).1]
  refine (b _).2.trans (add_le_add_right (mul_le_mul_of_nonneg_left ?_ hlam) _)
  have := I.step h z a o; have := I.gain_nonneg z a; linarith

variable [Countable P] [MeasurableSingletonClass P] {H : ℕ} {s0 : S} {C c ε : ℝ}

include D in
lemma top_nonneg (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) (z : Z) : 0 ≤ ρ :=
  let a := Classical.arbitrary A
  have h := mean_mem (D.pred_nonneg z a) (D.pred_one z a) hr h0 hρ
  h.1.trans h.2

lemma planV_mem (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) (ρ0 : 0 ≤ ρ) (F : Plans P Z A) (n : ℕ) (p : P) :
    Measurable (fun z => D.memory.planV r 1 F n z p) ∧ ∀ z, |D.memory.planV r 1 F n z p| ≤ n * ρ := by
  have hw := (growth_of_bounded (D := D) (γ := 1) hr (C := ρ) (fun o => by rw [abs_of_nonneg (h0 o)]; exact hρ o) ρ0).envelope hr
  refine ⟨(Env.measurable_planV hr n).comp (measurable_id.prodMk measurable_const), fun z => ?_⟩
  have := Env.planV_le_envelope (F := F) hw n z p
  rw [Real.eNorm_eq_ofReal_abs, ENNReal.ofReal_le_ofReal_iff (by positivity)] at this
  simpa [mul_comm] using this

/-- One step of the accounting. -/
lemma life_step (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) (hlam : 0 ≤ lam) (E : Episodes D.move r H s0 c)
    (F : Plans P Z A) (p : P) (hp : ∀ n z, F.next n p z = p) {q h : ℕ}
    (hi : ∀ z, D.index r I lam (h + 1) z ≤ D.score r I lam h z (F.act (q * H + h + 1) p z) + ε)
    (ih : ∀ z, E.on h (D.phys z) →
      D.index r I lam h z + q * D.known r H s0 z - (q * C + (q * H + h : ℕ) * ε + lam * I.room (q * H + h) z)
        ≤ D.memory.planV r 1 F (q * H + h) z p) (z : Z) (hz : E.on (h + 1) (D.phys z)) :
    D.index r I lam (h + 1) z + q * D.known r H s0 z - (q * C + (q * H + (h + 1) : ℕ) * ε + lam * I.room (q * H + (h + 1)) z)
        ≤ D.memory.planV r 1 F (q * H + (h + 1)) z p := by
  have ρ0 := top_nonneg (D := D) hr h0 hρ z
  obtain ⟨m, b⟩ := planV_mem (D := D) hr h0 hρ ρ0 F (q * H + h) p
  set a := F.act (q * H + h + 1) p z with ha
  set n := q * H + h with hn
  have k1 := index_int (D := D) (I := I) hr h0 hρ hlam h z a
  have k2 := known_tower (D := D) hr h0 hρ H s0 z a
  have i := look_int (D := D) hr h0 hρ m z a fun o => b _
  set K : ℝ := q * C + n * ε + lam * (I.room (n + 1) z - I.gain z a) with hK
  have e : D.memory.planV r 1 F (n + 1) z p = ∫ o, (r o + D.memory.planV r 1 F n (D.upd z a o) p) * D.pred z a o ∂μ := by
    rw [← look_one (D := D) (r := r) (fun z => D.memory.planV r 1 F n z p), ← look_eq]; simp only [Env.planV, hp, ← ha]
  have s1 : ∫ o, ((r o + D.index r I lam h (D.upd z a o)) * D.pred z a o + (q * (D.known r H s0 (D.upd z a o) * D.pred z a o)
      - K * D.pred z a o)) ∂μ ≤ D.memory.planV r 1 F (n + 1) z p := by
    rw [e]
    refine integral_mono (k1.add ((k2.1.const_mul _).sub ((D.pred_int z a).const_mul K))) i fun o => ?_
    have h1 := ih (D.upd z a o) (by rw [D.phys_upd]; exact E.step a o hz)
    have h2 := mul_le_mul_of_nonneg_left (I.step n z a o) hlam
    have h3 : r o + D.index r I lam h (D.upd z a o) + (q * D.known r H s0 (D.upd z a o) - K) ≤
        r o + D.memory.planV r 1 F n (D.upd z a o) p := by rw [hK]; linarith
    have := mul_le_mul_of_nonneg_right h3 (D.pred_nonneg z a o)
    dsimp only; linarith
  have i2 : Integrable (fun o => q * (D.known r H s0 (D.upd z a o) * D.pred z a o) - K * D.pred z a o) μ :=
    (k2.1.const_mul _).sub ((D.pred_int z a).const_mul K)
  rw [integral_add k1 i2, integral_sub (k2.1.const_mul _) ((D.pred_int z a).const_mul K), integral_const_mul, integral_const_mul, k2.2,
    D.pred_one, ← look_one] at s1
  have h4 := hi z
  rw [← ha, score] at h4
  have e2 : q * H + (h + 1) = n + 1 := by rw [hn]; ring
  rw [e2]
  refine le_trans ?_ s1
  rw [hK]; push_cast; linarith

/-- **The accounting.** `p` plays the index rule: with `n + 1` steps of life left its action is within `ε` of the best score for the rest of
the current episode, which has `n % H` steps after this one. If at every episode start knowing the world is worth at most `C` more than
the index, then `q` whole episodes and `h` steps earn what an informed agent would, less `C` per episode, `ε` per step, and `lam` times the
room for learning. -/
theorem priced_life (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) (hlam : 0 ≤ lam) (E : Episodes D.move r H s0 c)
    (F : Plans P Z A) (p : P) (hp : ∀ n z, F.next n p z = p)
    (hi : ∀ n z, D.index r I lam (n % H + 1) z ≤ D.score r I lam (n % H) z (F.act (n + 1) p z) + ε)
    (hC : ∀ z, D.phys z = s0 → D.known r H s0 z ≤ D.index r I lam H z + C) :
    ∀ q h, h ≤ H → ∀ z, E.on h (D.phys z) →
      D.index r I lam h z + q * D.known r H s0 z - (q * C + (q * H + h : ℕ) * ε + lam * I.room (q * H + h) z)
        ≤ D.memory.planV r 1 F (q * H + h) z p := by
  have st : ∀ q h, h < H → ∀ z, D.index r I lam (h + 1) z ≤ D.score r I lam h z (F.act (q * H + h + 1) p z) + ε := fun q h hh z => by
    have := hi (q * H + h) z
    rwa [Nat.mul_add_mod', Nat.mod_eq_of_lt hh] at this
  intro q
  induction q with
  | zero =>
    intro h
    induction h with
    | zero =>
      intro _ z _
      have := mul_nonneg hlam (I.room_nonneg 0 z)
      simp [index, Env.planV]; linarith
    | succ h ih => intro hh; exact life_step hr h0 hρ hlam E F p hp (st 0 h hh) (ih (Nat.le_of_succ_le hh))
  | succ q iq =>
    intro h
    induction h with
    | zero =>
      intro _ z hz
      have hs := E.reset hz
      have h1 := iq H le_rfl z (hs ▸ E.start)
      have h2 := hC z hs
      have e : (q + 1) * H + 0 = q * H + H := by ring
      rw [e, show D.index r I lam 0 z = 0 from rfl]
      refine le_trans ?_ h1
      push_cast; linarith
    | succ h ih => intro hh; exact life_step hr h0 hρ hlam E F p hp (st (q + 1) h hh) (ih (Nat.le_of_succ_le hh))

/-- **Loss of a whole life against every history-dependent policy**, for an agent that replans over any finite family of plans containing the
index rule. With a family of one it is the rule itself. -/
theorem priced_life_loss [MeasurableSingletonClass A] [Finite P] [Nonempty P] (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) (hlam : 0 ≤ lam)
    (E : Episodes D.move r H s0 c) (F : Plans P Z A) (p : P) (hp : ∀ n z, F.next n p z = p)
    (hi : ∀ n z, D.index r I lam (n % H + 1) z ≤ D.score r I lam (n % H) z (F.act (n + 1) p z) + ε)
    (hC : ∀ z, D.phys z = s0 → D.known r H s0 z ≤ D.index r I lam H z + C)
    {b : ℕ → Z → P} (hb : IsGreedy (D.memory.planV r 1 F) b) {z0 : Z} (hz : D.phys z0 = s0) (N : ℕ) (π : Policy A O) :
    D.bayesReturn r 1 z0 (N * H) π - D.bayesReturn r 1 z0 (N * H) (D.play z0 (N * H) (fun n z => F.act n (b n z) z) (Env.measurable_replan hb))
      ≤ N * C + (N * H : ℕ) * ε + lam * I.room (N * H) z0 := by
  have ρ0 := top_nonneg (D := D) hr h0 hρ z0
  have hw := growth_of_bounded (D := D) (γ := 1) hr (C := ρ) (fun o => by rw [abs_of_nonneg (h0 o)]; exact hρ o) ρ0
  have h1 := (bayes_optimal (γ := 1) one_pos hr hw z0 (N * H)).1.2 ⟨π, rfl⟩
  have h4 := Env.planV_le_ret_replan (N := N * H) (x0 := z0) (hw.envelope hr) one_pos hr (fun _ _ => ENNReal.ofReal_ne_top) hb p
  rw [← bayesReturn_eq one_pos hr hw] at h4
  change _ ≤ D.bayesReturn r 1 z0 (N * H) (D.play z0 (N * H) (fun n z => F.act n (b n z) z) (Env.measurable_replan hb)) at h4
  have h5 : D.V r 1 (N * H) z0 - (N * C + (N * H : ℕ) * ε + lam * I.room (N * H) z0) ≤ D.memory.planV r 1 F (N * H) z0 p := by
    cases N with
    | zero =>
      have := mul_nonneg hlam (I.room_nonneg (0 * H) z0)
      simp only [Nat.zero_mul] at this ⊢
      simp [V, Env.planV]; linarith
    | succ q =>
      have a1 := V_le_oracle (D := D) hr h0 hρ E q H z0 (hz ▸ E.start)
      have a2 := priced_life hr h0 hρ hlam E F p hp hi hC q H le_rfl z0 (hz ▸ E.start)
      have a3 := hC z0 hz
      have e : (q + 1) * H = q * H + H := by ring
      rw [hz] at a1
      rw [e]; push_cast at a2 ⊢; linarith
  linarith

end Life

/-! ### 3. Paying for the difference between two worlds once per episode -/

lemma unit_mul_le {x y : ℝ} (hx : x ≤ 1) (hy : 0 ≤ y) (hy1 : y ≤ 1) : x * y ≤ 1 :=
  (mul_le_mul_of_nonneg_right hx hy).trans (by rwa [one_mul])

/-- Hoeffding's bound for a coin, in the form used below. -/
lemma coin_le {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (t : ℝ) : 1 - p * (1 - Real.exp (-t)) ≤ Real.exp (-(p * t) + t ^ 2 / 8) := by
  let τ : Measure ℝ := ENNReal.ofReal p • Measure.dirac 1 + ENNReal.ofReal (1 - p) • Measure.dirac 0
  have hτ : IsProbabilityMeasure τ := ⟨by
    simp only [τ, add_apply, smul_apply, measure_univ, smul_eq_mul, mul_one]
    rw [← ENNReal.ofReal_add h0 (by linarith)]; simp⟩
  have hint : ∀ f : ℝ → ℝ, ∫ x, f x ∂τ = p * f 1 + (1 - p) * f 0 := fun f => by
    rw [integral_add_measure (integrable_dirac (by simp) |>.smul_measure ENNReal.ofReal_ne_top)
      (integrable_dirac (by simp) |>.smul_measure ENNReal.ofReal_ne_top), integral_smul_measure, integral_smul_measure, integral_dirac,
      integral_dirac, ENNReal.toReal_ofReal h0, ENNReal.toReal_ofReal (by linarith)]
    simp
  have hb : ∀ᵐ x ∂τ, (id x : ℝ) ∈ Set.Icc (0 : ℝ) 1 := by
    simp only [τ, ae_add_measure_iff]
    exact ⟨Measure.ae_smul_measure (by simp) _, Measure.ae_smul_measure (by simp) _⟩
  have h := (hasSubgaussianMGF_of_mem_Icc (μ := τ) aemeasurable_id hb).mgf_le (-t)
  simp only [mgf, hint, id] at h
  have e : ((‖(1 : ℝ) - 0‖₊ / 2) ^ 2 : ℝ≥0) * (-t) ^ 2 / 2 = t ^ 2 / 8 := by simp; ring
  rw [e] at h
  have e1 : Real.exp (-(p * t) + t ^ 2 / 8) = Real.exp (-(p * t)) * Real.exp (t ^ 2 / 8) := Real.exp_add _ _
  rw [e1]
  refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left h (Real.exp_pos _).le)
  rw [mul_add, mul_left_comm, mul_left_comm _ (1 - p), ← Real.exp_add, ← Real.exp_add]
  have a1 : -(p * t) + -t * (1 - (p * 1 + (1 - p) * 0)) = -t := by ring
  have a2 : -(p * t) + -t * (0 - (p * 1 + (1 - p) * 0)) = 0 := by ring
  rw [a1, a2, Real.exp_zero]; ring

section Price

variable (r : O → ℝ) (g : ℕ → S → A) (θ' : Θ)

/-- Mean of `exp (-η * pay)` over `h` steps in the world `θ'`, acting by `g` (first argument: steps to go after this one). -/
noncomputable def pays (η : ℝ) : ℕ → S → ℝ
  | 0, _ => 1
  | h + 1, s => ∫ o, (Real.exp (-(η * r o)) * pays η h (D.move s (g h s) o)) * D.lik θ' s (g h s) o ∂μ

/-- The pay a cautious agent would swap those `h` steps for. -/
noncomputable def prudent (η : ℝ) (h : ℕ) (s : S) : ℝ := -(Real.log (D.pays r g θ' η h s) / η)

variable {D r g θ'} {ρ : ℝ} (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) (hg : ∀ h, Measurable (g h))

include hr hg in
lemma pays_meas : ∀ h, Measurable fun q : ℝ × S => D.pays r g θ' q.1 h q.2
  | 0 => measurable_const
  | h + 1 => by
    have mg : Measurable fun p : (ℝ × S) × O => ((p.1.2, g h p.1.2), p.2) :=
      (measurable_fst.snd.prodMk ((hg h).comp measurable_fst.snd)).prodMk measurable_snd
    have m1 : Measurable fun p : (ℝ × S) × O => D.move p.1.2 (g h p.1.2) p.2 := D.move_meas.comp mg
    have m2 : Measurable fun p : (ℝ × S) × O => D.lik θ' p.1.2 (g h p.1.2) p.2 :=
      D.lik_meas.comp (f := fun p : (ℝ × S) × O => ((θ', (p.1.2, g h p.1.2)), p.2))
        ((measurable_const.prodMk (measurable_fst.snd.prodMk ((hg h).comp measurable_fst.snd))).prodMk measurable_snd)
    have m3 : Measurable fun p : (ℝ × S) × O => Real.exp (-(p.1.1 * r p.2)) :=
      ((measurable_fst.fst.mul (hr.comp measurable_snd)).neg).exp
    have m4 : Measurable fun p : (ℝ × S) × O => D.pays r g θ' p.1.1 h (D.move p.1.2 (g h p.1.2) p.2) :=
      (pays_meas h).comp (measurable_fst.fst.prodMk m1)
    exact ((m3.mul m4).mul m2).stronglyMeasurable.integral_prod_right.measurable

include hr hg in
lemma step_meas (η : ℝ) (h : ℕ) (s : S) : Measurable fun o => Real.exp (-(η * r o)) * D.pays r g θ' η h (D.move s (g h s) o) :=
  (((hr.const_mul η).neg).exp).mul ((pays_meas (D := D) (θ' := θ') hr hg h).comp (f := fun o => (η, D.move s (g h s) o))
    (measurable_const.prodMk (D.move_meas' s _)))

include hr h0 hρ hg in
lemma pays_mem {η : ℝ} (hη : 0 < η) : ∀ (h : ℕ) (s : S), Real.exp (-(η * (h * ρ))) ≤ D.pays r g θ' η h s ∧ D.pays r g θ' η h s ≤ 1
  | 0, s => by simp [pays]
  | h + 1, s => by
    refine mean_mem (τ := μ) (D.lik_nonneg _ _ _) (D.lik_one _ _ _) (step_meas hr hg η h s) (fun o => ?_) fun o => ?_
    · have h1 := (pays_mem hη h (D.move s (g h s) o)).1
      have h2 : Real.exp (-(η * ρ)) ≤ Real.exp (-(η * r o)) := Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left (hρ o) hη.le))
      refine le_trans (le_of_eq ?_) (mul_le_mul h2 h1 (Real.exp_pos _).le (Real.exp_pos _).le)
      rw [← Real.exp_add]; congr 1; push_cast; ring
    · have h1 := pays_mem hη h (D.move s (g h s) o)
      have h2 : Real.exp (-(η * r o)) ≤ 1 := Real.exp_le_one_iff.2 (neg_nonpos.2 (mul_nonneg hη.le (h0 o)))
      exact unit_mul_le h2 ((Real.exp_pos _).le.trans h1.1) h1.2

include hr h0 hρ hg in
lemma pays_pos {η : ℝ} (hη : 0 < η) (h : ℕ) (s : S) : 0 < D.pays r g θ' η h s :=
  (Real.exp_pos _).trans_le (pays_mem hr h0 hρ hg hη h s).1

include hr h0 hρ hg in
lemma prudent_mem {η : ℝ} (hη : 0 < η) (h : ℕ) (s : S) : 0 ≤ D.prudent r g θ' η h s ∧ D.prudent r g θ' η h s ≤ h * ρ := by
  have h1 := pays_mem (D := D) (θ' := θ') hr h0 hρ hg hη h s
  have p := pays_pos (D := D) (θ' := θ') hr h0 hρ hg hη h s
  have h2 := Real.log_nonpos p.le h1.2
  have h3 := (Real.le_log_iff_exp_le p).2 h1.1
  unfold prudent
  constructor
  · rw [← neg_div]; exact div_nonneg (by linarith) hη.le
  · rw [← neg_div, div_le_iff₀ hη]; linarith

variable {H : ℕ} {s0 : S} {C : ℝ} (E : Episodes D.move r H s0 C)

include hr h0 hρ hg E in
/-- Pay to come is bounded by what the state still allows. -/
lemma prudent_le_cap {η : ℝ} (hη : 0 < η) (h : ℕ) (s : S) (hs : E.on h s) : D.prudent r g θ' η h s ≤ E.cap h s := by
  have key : ∀ h s, E.on h s → Real.exp (-(η * E.cap h s)) ≤ D.pays r g θ' η h s := by
    intro h
    induction h with
    | zero => intro s _; simpa [pays] using mul_nonneg hη.le (E.cap_nonneg 0 s)
    | succ h ih =>
      intro s hs
      refine (mean_mem (τ := μ) (D.lik_nonneg _ _ _) (D.lik_one _ _ _) (step_meas hr hg η h s) (u := 1) (fun o => ?_) fun o => ?_).1
      · refine le_trans ?_ (mul_le_mul_of_nonneg_left (ih _ (E.step (g h s) o hs)) (Real.exp_pos _).le)
        rw [← Real.exp_add]
        refine Real.exp_le_exp.2 ?_
        have := mul_le_mul_of_nonneg_left (E.cap_step (g h s) o hs) hη.le; linarith
      · have h1 := pays_mem (D := D) (θ' := θ') hr h0 hρ hg hη h (D.move s (g h s) o)
        have h2 : Real.exp (-(η * r o)) ≤ 1 := Real.exp_le_one_iff.2 (neg_nonpos.2 (mul_nonneg hη.le (h0 o)))
        exact unit_mul_le h2 ((Real.exp_pos _).le.trans h1.1) h1.2
  have h3 := (Real.le_log_iff_exp_le (pays_pos (D := D) (θ' := θ') hr h0 hρ hg hη h s)).2 (key h s hs)
  unfold prudent
  rw [← neg_div, div_le_iff₀ hη]; linarith

variable [Finite A] [Nonempty A]

include hr h0 hρ hg E in
/-- The mean of `exp (-η * pay)` lies under the chord of the exponential, so only the mean pay matters. -/
lemma pays_le_chord {η : ℝ} (hη : 0 < η) (hC : 0 < C)
    (hb : ∀ h s, D.oracle r (h + 1) θ' s ≤ ∫ o, (r o + D.oracle r h θ' (D.move s (g h s) o)) * D.lik θ' s (g h s) o ∂μ) :
    ∀ h s u, E.on h s → 0 ≤ u → u + E.cap h s ≤ C →
      Real.exp (-(η * u)) * D.pays r g θ' η h s ≤ 1 - (u + D.oracle r h θ' s) / C * (1 - Real.exp (-(η * C))) := by
  have K0 : 0 ≤ 1 - Real.exp (-(η * C)) := sub_nonneg.2 (Real.exp_le_one_iff.2 (neg_nonpos.2 (mul_pos hη hC).le))
  intro h
  induction h with
  | zero =>
    intro s u _ hu huC
    have hu1 : u ≤ C := (le_add_of_nonneg_right (E.cap_nonneg 0 s)).trans huC
    have hc := convexOn_exp.2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ (-(η * C)))
      (show 0 ≤ 1 - u / C from sub_nonneg.2 ((div_le_one hC).2 hu1)) (show 0 ≤ u / C from div_nonneg hu hC.le) (by ring)
    simp only [smul_eq_mul, Real.exp_zero, mul_zero, zero_add, mul_one] at hc
    have e : u / C * -(η * C) = -(η * u) := by field_simp
    rw [e] at hc
    simp only [pays, oracle, mul_one, add_zero]; linarith
  | succ h ih =>
    intro s u hs hu huC
    have m := step_meas (D := D) (θ' := θ') hr hg η h s
    have b := fun o => pays_mem (D := D) (θ' := θ') hr h0 hρ hg hη h (D.move s (g h s) o)
    have e1 : ∀ o, Real.exp (-(η * u)) * (Real.exp (-(η * r o)) * D.pays r g θ' η h (D.move s (g h s) o)) =
        Real.exp (-(η * (u + r o))) * D.pays r g θ' η h (D.move s (g h s) o) := fun o => by
      rw [← mul_assoc, ← Real.exp_add]; congr 2; ring
    have i1 : Integrable (fun o => (Real.exp (-(η * u)) * (Real.exp (-(η * r o)) * D.pays r g θ' η h (D.move s (g h s) o)))
        * D.lik θ' s (g h s) o) μ := int_lik (m.const_mul _) (C := 1) (fun o => by
      have h1 := (Real.exp_pos (-(η * h * ρ)))
      have p := pays_pos (D := D) (θ' := θ') hr h0 hρ hg hη h (D.move s (g h s) o)
      rw [e1, abs_of_nonneg (mul_nonneg (Real.exp_pos _).le p.le)]
      exact unit_mul_le (Real.exp_le_one_iff.2 (neg_nonpos.2 (mul_nonneg hη.le (add_nonneg hu (h0 o))))) p.le (b o).2) _ _ _
    have b2 := fun o => oracle_mem (D := D) hr h0 hρ h θ' (D.move s (g h s) o)
    have i2 : Integrable (fun o => (r o + D.oracle r h θ' (D.move s (g h s) o)) * D.lik θ' s (g h s) o) μ :=
      int_lik (hr.add ((oracle_meas_state hr h θ').comp (D.move_meas' s _))) (C := ρ + h * ρ) (fun o => by
        simp only [Pi.add_apply, Function.comp]
        rw [abs_of_nonneg (add_nonneg (h0 o) (b2 o).1)]; exact add_le_add (hρ o) (b2 o).2) _ _ _
    have i3 := D.lik_int θ' s (g h s)
    set K := 1 - Real.exp (-(η * C)) with hK
    have e2 : ∀ o, (1 - (u + r o + D.oracle r h θ' (D.move s (g h s) o)) / C * K) * D.lik θ' s (g h s) o =
        (1 - u / C * K) * D.lik θ' s (g h s) o - K / C * ((r o + D.oracle r h θ' (D.move s (g h s) o)) * D.lik θ' s (g h s) o) :=
      fun o => by ring
    calc Real.exp (-(η * u)) * D.pays r g θ' η (h + 1) s
        = ∫ o, (Real.exp (-(η * u)) * (Real.exp (-(η * r o)) * D.pays r g θ' η h (D.move s (g h s) o))) * D.lik θ' s (g h s) o ∂μ := by
          rw [pays, ← integral_const_mul]; exact integral_congr_ae (Filter.Eventually.of_forall fun o => by ring)
      _ ≤ ∫ o, ((1 - u / C * K) * D.lik θ' s (g h s) o - K / C * ((r o + D.oracle r h θ' (D.move s (g h s) o)) * D.lik θ' s (g h s) o)) ∂μ := by
          refine integral_mono i1 ((i3.const_mul _).sub (i2.const_mul _)) fun o => ?_
          dsimp only
          rw [← e2, e1]
          exact mul_le_mul_of_nonneg_right (ih _ (u + r o) (E.step _ o hs) (add_nonneg hu (h0 o))
            (by have := E.cap_step (g h s) o hs; linarith)) (D.lik_nonneg _ _ _ _)
      _ = 1 - u / C * K - K / C * ∫ o, (r o + D.oracle r h θ' (D.move s (g h s) o)) * D.lik θ' s (g h s) o ∂μ := by
          rw [integral_sub (i3.const_mul _) (i2.const_mul _), integral_const_mul, integral_const_mul, D.lik_one, mul_one]
      _ ≤ _ := by
          have := mul_le_mul_of_nonneg_left (hb h s) (div_nonneg K0 hC.le)
          have e3 : (u + D.oracle r (h + 1) θ' s) / C * K = u / C * K + K / C * D.oracle r (h + 1) θ' s := by ring
          rw [e3]; linarith

include hr h0 hρ hg E in
/-- **Caution costs `η C² / 8` for the whole episode**, however many steps it has. -/
theorem oracle_le_prudent {η : ℝ} (hη : 0 < η) (hC : 0 < C)
    (hb : ∀ h s, D.oracle r (h + 1) θ' s ≤ ∫ o, (r o + D.oracle r h θ' (D.move s (g h s) o)) * D.lik θ' s (g h s) o ∂μ)
    {h : ℕ} {s : S} (hs : E.on h s) : D.oracle r h θ' s ≤ D.prudent r g θ' η h s + η * (C ^ 2 / 8) := by
  have hO : ∀ h s, E.on h s → D.oracle r h θ' s ≤ E.cap h s := by
    intro h
    induction h with
    | zero => intro s _; exact E.cap_nonneg 0 s
    | succ h ih =>
      intro s hs
      exact (hb h s).trans (mean_mem (τ := μ) (D.lik_nonneg _ _ _) (D.lik_one _ _ _)
        (hr.add ((oracle_meas_state hr h θ').comp (D.move_meas' s _))) (l := 0)
        (fun o => add_nonneg (h0 o) (oracle_mem (D := D) hr h0 hρ h θ' _).1)
        fun o => (add_le_add_right (ih _ (E.step _ o hs)) _).trans (E.cap_step _ o hs)).2
  have h1 := pays_le_chord (D := D) (θ' := θ') hr h0 hρ hg E hη hC hb h s 0 hs le_rfl (by rw [zero_add]; exact E.cap_le hs)
  have p := pays_pos (D := D) (θ' := θ') hr h0 hρ hg hη h s
  simp only [mul_zero, neg_zero, Real.exp_zero, one_mul, zero_add] at h1
  have j0 := (oracle_mem (D := D) hr h0 hρ h θ' s).1
  have h2 := h1.trans (coin_le (div_nonneg j0 hC.le) ((div_le_one hC).2 ((hO h s hs).trans (E.cap_le hs))) (η * C))
  have h3 := (Real.log_le_iff_le_exp p).2 h2
  have e : D.oracle r h θ' s / C * (η * C) = η * D.oracle r h θ' s := by field_simp
  rw [e] at h3
  unfold prudent
  rw [← neg_div, ← sub_le_iff_le_add, le_div_iff₀ hη]
  linarith

/-- `K θ s a` prices the change of world from `θ` to `θ'` at `(s, a)`: Gibbs' inequality for one observation. -/
def Swap (D : DensityModel ν μ S Z A) (θ' : Θ) (K : Θ → S → A → ℝ) : Prop :=
  ∀ θ s a (F : O → ℝ), Measurable F → ∀ l > 0, (∀ o, l ≤ F o) → (∀ o, F o ≤ 1) →
    ∫ o, Real.log (F o) * D.lik θ s a o ∂μ ≤ Real.log (∫ o, F o * D.lik θ' s a o ∂μ) + K θ s a

include hr h0 hρ hg in
/-- One step in the world `θ` instead of `θ'` costs `K / η`. No factor for the value still to come. -/
lemma prudent_step {K : Θ → S → A → ℝ} (hK : D.Swap θ' K) {η : ℝ} (hη : 0 < η) (θ : Θ) (h : ℕ) (s : S) :
    D.prudent r g θ' η (h + 1) s ≤
      ∫ o, (r o + D.prudent r g θ' η h (D.move s (g h s) o)) * D.lik θ s (g h s) o ∂μ + K θ s (g h s) / η := by
  have m := step_meas (D := D) (θ' := θ') hr hg η h s
  have p := fun o => pays_pos (D := D) (θ' := θ') hr h0 hρ hg hη h (D.move s (g h s) o)
  have h1 := hK θ s (g h s) _ m (Real.exp (-(η * ((h + 1 : ℕ) * ρ)))) (Real.exp_pos _) (fun o => by
      have h1 := (pays_mem (D := D) (θ' := θ') hr h0 hρ hg hη h (D.move s (g h s) o)).1
      have h2 : Real.exp (-(η * ρ)) ≤ Real.exp (-(η * r o)) := Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left (hρ o) hη.le))
      refine le_trans (le_of_eq ?_) (mul_le_mul h2 h1 (Real.exp_pos _).le (Real.exp_pos _).le)
      rw [← Real.exp_add]; congr 1; push_cast; ring) fun o =>
    unit_mul_le (Real.exp_le_one_iff.2 (neg_nonpos.2 (mul_nonneg hη.le (h0 o)))) (p o).le (pays_mem hr h0 hρ hg hη h _).2
  have e : ∀ o, Real.log (Real.exp (-(η * r o)) * D.pays r g θ' η h (D.move s (g h s) o)) * D.lik θ s (g h s) o =
      -η * ((r o + D.prudent r g θ' η h (D.move s (g h s) o)) * D.lik θ s (g h s) o) := fun o => by
    rw [Real.log_mul (Real.exp_pos _).ne' (p o).ne', Real.log_exp, prudent]; field_simp; ring
  simp only [e] at h1
  rw [integral_const_mul] at h1
  change _ ≤ Real.log (D.pays r g θ' η (h + 1) s) + _ at h1
  rw [prudent, ← neg_div, div_le_iff₀ hη, add_mul, div_mul_cancel₀ _ hη.ne']
  linarith

variable {I : D.Info} {lam k ℓ : ℝ} {K : Θ → S → A → ℝ} {η : Θ → ℝ} {Inv : Z → Prop} {spent : Z → ℝ}

include hr h0 hρ hg E in
/-- **The plan "act as if the world were `θ'`" measured on the memory.** Its cautious value in `θ'`, averaged over the belief about the
true world, is at most what the index promises. `spent` is what has been learned since the episode began: once that reaches `ℓ`, or one step
teaches `ℓ`, the rest of the episode is written off at `C`. -/
lemma prudent_le_index (hC : 0 < C) (hK : D.Swap θ' K) (hη : ∀ θ, 0 < η θ) (hηm : Measurable η) (hk : 0 ≤ k) (hℓ : 0 < ℓ) (hlam : k + C / ℓ ≤ lam)
    (hInv : ∀ z a o, Inv z → Inv (D.upd z a o)) (hs : ∀ z a o, spent (D.upd z a o) = spent z + I.gain z a)
    (hcost : ∀ θ z a, Inv z → spent z < ℓ → I.gain z a < ℓ → K θ (D.phys z) a / η θ ≤ k * I.gain z a) :
    ∀ h z, E.on h (D.phys z) → Inv z → 0 ≤ spent z →
      ∫ θ, D.belief z θ * D.prudent r g θ' (η θ) h (D.phys z) ∂ν ≤ D.index r I lam h z + C / ℓ * spent z := by
  have cl : 0 ≤ C / ℓ := div_nonneg hC.le hℓ.le
  have lam0 : 0 ≤ lam := by linarith
  have mP : ∀ h, Measurable fun q : Θ × S => D.prudent r g θ' (η q.1) h q.2 := fun h =>
    (((pays_meas (D := D) (θ' := θ') hr hg h).comp ((hηm.comp measurable_fst).prodMk measurable_snd)).log.div (hηm.comp measurable_fst)).neg
  have bP := fun θ => prudent_mem (D := D) (θ' := θ') hr h0 hρ hg (hη θ)
  intro h
  induction h with
  | zero => intro z _ _ hz; simpa [prudent, pays, index] using mul_nonneg cl hz
  | succ h ih =>
    intro z hz hI hz0
    set a := g h (D.phys z) with ha
    have mPz : Measurable fun θ => D.prudent r g θ' (η θ) (h + 1) (D.phys z) :=
      (mP (h + 1)).comp (f := fun θ => (θ, D.phys z)) (measurable_id.prodMk measurable_const)
    have iPz := int_belief (D := D) mPz (C := (h + 1 : ℕ) * ρ) (fun θ => by rw [abs_of_nonneg (bP θ _ _).1]; exact (bP θ _ _).2) z
    have big : ∫ θ, D.belief z θ * D.prudent r g θ' (η θ) (h + 1) (D.phys z) ∂ν ≤ C := by
      have := mean_mem (τ := ν) (D.belief_nonneg z) (D.belief_one z) mPz (fun θ => (bP θ _ _).1) fun θ =>
        (prudent_le_cap (D := D) (θ' := θ') hr h0 hρ hg E (hη θ) (h + 1) _ hz).trans (E.cap_le hz)
      simpa only [mul_comm] using this.2
    have i0 := (index_mem (D := D) (I := I) hr h0 hρ lam0 (h + 1)).2 z
    rcases le_or_gt ℓ (spent z) with c1 | c1
    · have := mul_le_mul_of_nonneg_left c1 cl
      rw [div_mul_cancel₀ _ hℓ.ne'] at this; linarith [i0.1]
    have hsc := score_le_index (D := D) (r := r) (I := I) (lam := lam) h z a
    have mi := index_mem (D := D) (I := I) hr h0 hρ lam0 h
    rcases le_or_gt ℓ (I.gain z a) with c2 | c2
    · have h1 : 0 ≤ D.look r 1 (D.index r I lam h) z a := by
        rw [look_one]; exact integral_nonneg fun o => mul_nonneg (add_nonneg (h0 o) (mi.2 _).1) (D.pred_nonneg _ _ _)
      have h2 : C ≤ lam * I.gain z a := by
        have := mul_le_mul hlam c2 hℓ.le lam0
        have e : (k + C / ℓ) * ℓ = k * ℓ + C := by field_simp
        have := mul_nonneg hk hℓ.le; linarith
      unfold score at hsc
      linarith [mul_nonneg cl hz0]
    have mj : Measurable fun q : Θ × O => r q.2 + D.prudent r g θ' (η q.1) h (D.move (D.phys z) a q.2) :=
      (hr.comp measurable_snd).add ((mP h).comp (f := fun q : Θ × O => (q.1, D.move (D.phys z) a q.2))
        (measurable_fst.prodMk ((D.move_meas' _ _).comp measurable_snd)))
    have bj : ∀ θ o, |r o + D.prudent r g θ' (η θ) h (D.move (D.phys z) a o)| ≤ ρ + h * ρ := fun θ o => by
      rw [abs_of_nonneg (add_nonneg (h0 o) (bP θ _ _).1)]; exact add_le_add (hρ o) (bP θ _ _).2
    have T := tower_joint (D := D) (f := fun θ o => r o + D.prudent r g θ' (η θ) h (D.move (D.phys z) a o)) mj bj z a
    have mL : Measurable fun θ => ∫ o, (r o + D.prudent r g θ' (η θ) h (D.move (D.phys z) a o)) * D.lik θ (D.phys z) a o ∂μ :=
      (oracle_look_meas (D := D) (f := fun q => D.prudent r g θ' (η q.1) h q.2) hr (mP h) a).comp (f := fun θ => (θ, D.phys z))
        (measurable_id.prodMk measurable_const)
    have iL := int_belief (D := D) mL (C := ρ + h * ρ) (fun θ => by
      have := mean_mem (τ := μ) (D.lik_nonneg θ (D.phys z) a) (D.lik_one _ _ _) (mj.comp (f := fun o : O => (θ, o)) (measurable_const.prodMk measurable_id))
        (fun o => (abs_le.1 (bj θ o)).1) fun o => (abs_le.1 (bj θ o)).2
      exact abs_le.2 this) z
    have s1 : ∫ θ, D.belief z θ * D.prudent r g θ' (η θ) (h + 1) (D.phys z) ∂ν ≤
        ∫ θ, D.belief z θ * ∫ o, (r o + D.prudent r g θ' (η θ) h (D.move (D.phys z) a o)) * D.lik θ (D.phys z) a o ∂μ ∂ν + k * I.gain z a := by
      have e : ∫ θ, (D.belief z θ * ∫ o, (r o + D.prudent r g θ' (η θ) h (D.move (D.phys z) a o)) * D.lik θ (D.phys z) a o ∂μ
          + D.belief z θ * (k * I.gain z a)) ∂ν = _ := integral_add iL ((D.belief_int z).mul_const _)
      rw [integral_mul_const, D.belief_one, one_mul] at e
      rw [← e]
      refine integral_mono iPz (iL.add ((D.belief_int z).mul_const _)) fun θ => ?_
      dsimp only
      rw [← mul_add]
      exact mul_le_mul_of_nonneg_left ((prudent_step hr h0 hρ hg hK (hη θ) θ h (D.phys z)).trans
        (add_le_add_right (hcost θ z a hI c1 c2) _)) (D.belief_nonneg _ _)
    have s2 : ∫ o, (∫ θ, D.belief (D.upd z a o) θ * (r o + D.prudent r g θ' (η θ) h (D.move (D.phys z) a o)) ∂ν) * D.pred z a o ∂μ ≤
        D.look r 1 (D.index r I lam h) z a + C / ℓ * (spent z + I.gain z a) := by
      have ii := index_int (D := D) (I := I) hr h0 hρ lam0 h z a
      have e : ∫ o, ((r o + D.index r I lam h (D.upd z a o)) * D.pred z a o + C / ℓ * (spent z + I.gain z a) * D.pred z a o) ∂μ = _ :=
        integral_add ii ((D.pred_int z a).const_mul _)
      rw [integral_const_mul, D.pred_one, mul_one, ← look_one] at e
      rw [← e]
      refine integral_mono T.1 (ii.add ((D.pred_int z a).const_mul _)) fun o => ?_
      dsimp only
      rw [← add_mul]
      refine mul_le_mul_of_nonneg_right ?_ (D.pred_nonneg _ _ _)
      have h1 := ih (D.upd z a o) (by rw [D.phys_upd]; exact E.step a o hz) (hInv z a o hI) (by rw [hs]; exact add_nonneg hz0 (I.gain_nonneg _ _))
      rw [D.phys_upd, hs] at h1
      have mh : Measurable fun θ => D.prudent r g θ' (η θ) h (D.move (D.phys z) a o) :=
        (mP h).comp (f := fun θ => (θ, D.move (D.phys z) a o)) (measurable_id.prodMk measurable_const)
      have ih2 := int_belief (D := D) mh (C := h * ρ) (fun θ => by rw [abs_of_nonneg (bP θ _ _).1]; exact (bP θ _ _).2) (D.upd z a o)
      have e3 : ∫ θ, D.belief (D.upd z a o) θ * (r o + D.prudent r g θ' (η θ) h (D.move (D.phys z) a o)) ∂ν =
          r o + ∫ θ, D.belief (D.upd z a o) θ * D.prudent r g θ' (η θ) h (D.move (D.phys z) a o) ∂ν := by
        simp only [mul_add]
        rw [integral_add ((D.belief_int _).mul_const _) ih2, integral_mul_const, D.belief_one, one_mul]
      rw [e3]; linarith
    rw [T.2] at s2
    unfold score at hsc
    have := mul_le_mul_of_nonneg_right hlam (I.gain_nonneg z a)
    linarith

end Price

section KnownWorld

variable {r : O → ℝ} [Finite A] [Nonempty A] [MeasurableSingletonClass A] {ρ : ℝ} {H : ℕ} {s0 : S} {C : ℝ} {I : D.Info} {lam k ℓ : ℝ}

variable {D} in
/-- **What a known world `θ'` is worth, seen from the memory.** Nothing here depends on how `θ'` was chosen. `K` prices the change of world,
`η` spreads that price between caution and information, and only the average of `η` over the belief is left. -/
theorem oracle_le_index (hr : Measurable r) (h0 : ∀ o, 0 ≤ r o) (hρ : ∀ o, r o ≤ ρ) (E : Episodes D.move r H s0 C) (hC : 0 < C) {θ' : Θ}
    {K : Θ → S → A → ℝ} (hK : D.Swap θ' K) {η : Θ → ℝ} (hη : ∀ θ, 0 < η θ) (hηm : Measurable η) (hk : 0 ≤ k) (hℓ : 0 < ℓ)
    (hlam : k + C / ℓ ≤ lam) {Inv : Z → Prop} {spent : Z → ℝ} (hInv : ∀ z a o, Inv z → Inv (D.upd z a o))
    (hs : ∀ z a o, spent (D.upd z a o) = spent z + I.gain z a)
    (hcost : ∀ θ z a, Inv z → spent z < ℓ → I.gain z a < ℓ → K θ (D.phys z) a / η θ ≤ k * I.gain z a) {z : Z} (hz : E.on H (D.phys z))
    (hI : Inv z) (hz0 : spent z = 0) (hi : Integrable (fun θ => D.belief z θ * η θ) ν) :
    D.oracle r H θ' (D.phys z) ≤ D.index r I lam H z + C ^ 2 / 8 * ∫ θ, D.belief z θ * η θ ∂ν := by
  obtain ⟨g, hg⟩ := exists_greedy (Q := fun h s a => ∫ o, (r o + D.oracle r h θ' (D.move s a o)) * D.lik θ' s a o ∂μ) fun h a =>
    (oracle_look_meas (D := D) (f := fun q => D.oracle r h q.1 q.2) hr (oracle_meas hr h) a).comp (f := fun s => (θ', s))
      (measurable_const.prodMk measurable_id)
  have hb : ∀ h s, D.oracle r (h + 1) θ' s ≤ ∫ o, (r o + D.oracle r h θ' (D.move s (g h s) o)) * D.lik θ' s (g h s) o ∂μ :=
    fun h s => ciSup_le fun a => hg.le h s a
  have h1 := prudent_le_index hr h0 hρ hg.meas E hC hK hη hηm hk hℓ hlam hInv hs hcost H z hz hI hz0.ge
  rw [hz0, mul_zero, add_zero] at h1
  have mP : Measurable fun θ => D.prudent r g θ' (η θ) H (D.phys z) :=
    (((pays_meas (D := D) (θ' := θ') hr hg.meas H).comp (f := fun θ => (η θ, D.phys z)) (hηm.prodMk measurable_const)).log.div hηm).neg
  have bP := fun θ => prudent_mem (D := D) (θ' := θ') hr h0 hρ hg.meas (hη θ) H (D.phys z)
  have iP := int_belief (D := D) mP (C := H * ρ) (fun θ => by rw [abs_of_nonneg (bP θ).1]; exact (bP θ).2) z
  have h2 : ∫ θ, D.belief z θ * D.oracle r H θ' (D.phys z) ∂ν ≤
      ∫ θ, (D.belief z θ * D.prudent r g θ' (η θ) H (D.phys z) + C ^ 2 / 8 * (D.belief z θ * η θ)) ∂ν := by
    refine integral_mono ((D.belief_int z).mul_const _) (iP.add (hi.const_mul _)) fun θ => ?_
    have := mul_le_mul_of_nonneg_left (oracle_le_prudent (D := D) hr h0 hρ hg.meas E (hη θ) hC hb hz) (D.belief_nonneg z θ)
    dsimp only; linarith
  rw [integral_mul_const, D.belief_one, one_mul, integral_add iP (hi.const_mul _), integral_const_mul] at h2
  linarith

end KnownWorld

end DensityModel

end Bamdp

#print axioms Bamdp.DensityModel.V_le_oracle
#print axioms Bamdp.DensityModel.priced_life_loss
#print axioms Bamdp.DensityModel.oracle_le_index
