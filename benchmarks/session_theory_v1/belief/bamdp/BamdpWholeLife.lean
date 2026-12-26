import Mathlib.Probability.Kernel.RadonNikodym
import Mathlib.Probability.Kernel.Composition.MeasureCompProd
import Mathlib.Probability.Kernel.WithDensity

/-!
# One policy for the whole life: what its own lives show of another policy

No skills, no list, no episodes: one stream of acts. Worlds, acts and what follows them are from any continuum. The policy is a law of the next act given all that is remembered (`Past`), so learning, trying and giving up are part of it and have no name here. `μ` is the law of the world and of what is remembered at the start: a belief, one true world, or a law of tasks; every statement is for all three. `S` is anything remembered at the start, so all of it holds from any moment of a life on.

* `tilt`: another policy lives the own lives, each counted `ratio` times. The ratio is made of the two policies' chances of the acts alone. The world is not in it.
* `shown_and_hidden`: the pay of any other policy is a mean over the own lives, up to `∑ b t * hidden t`, with `hidden t` the chance that it has by then done what the own policy never does. That chance is a mean over the own lives too.
  Nothing less can be said: there are two worlds with the same law of own lives, where the other policy earns the least and the most.
* `any_claim`: **as stated it says nothing**, since `ρ` is not tied to the two policies and `ρ = 1` will do (`any_claim_empty`). What was meant is `any_claim_tied`, both in `BamdpWholeChecks`: every claim about it, from data, prior or likeness in a class of functions, is off by half of that in one of the two worlds.

**Read it so.** For a policy that does nothing new, all of the error of a value can be measured on recorded lives, before any use. For the rest, a claim is prior or likeness, and own lives never say how wrong it is. There is no third part. A policy without noise shows nothing of another one from the first act on that it would not have done itself.

What it does not say.
* These are means over lives. One life gives one draw of each. From `n` recorded lives of the same law of worlds the error is about the spread of `ratio * pay` over `√n` (by hand), and the spread grows with the ratio. For another law of worlds nothing follows without a bound on how much more often its worlds come.
* The two worlds may do anything after a new act. If the world is known to be smooth, less is hidden; how smooth it is, the own lives do not show either.
* Not new: likelihood ratios and the split into a continuous and a singular part are standard. `BamdpMainRough.unseen` and `BamdpLifeList.untouched` are special cases in kind.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife

universe u
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]

/-- All that is remembered `t` acts after the start: `S`, what was remembered then, and each act with what followed it. -/
@[reducible] def Past (S A O : Type u) : ℕ → Type u
  | 0 => S
  | t + 1 => Past S A O t × (A × O)

instance measPast : ∀ t, MeasurableSpace (Past S A O t)
  | 0 => mS
  | t + 1 => @Prod.instMeasurableSpace _ _ (measPast t) inferInstance

/-- What follows an act: a law that may depend on the world, on all that was before and on the act. -/
abbrev World (Θ S A O : Type u) [MeasurableSpace Θ] [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace O] := ∀ t, Kernel ((Θ × Past S A O t) × A) O

/-- One policy for the whole life: the law of the next act, from all that is remembered. It does not see the world. -/
abbrev Policy (S A O : Type u) [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace O] := ∀ t, Kernel (Past S A O t) A

variable (μ : Measure (Θ × S)) (q : World Θ S A O) (π : Policy S A O)

/-- The act, then what follows. -/
noncomputable def next (t : ℕ) : Kernel (Θ × Past S A O t) (A × O) := ((π t).comap Prod.snd measurable_snd) ⊗ₖ q t

def join (t : ℕ) (x : (Θ × Past S A O t) × (A × O)) : Θ × Past S A O (t + 1) := (x.1.1, (x.1.2, x.2))

lemma join_meas (t : ℕ) : Measurable (join (Θ := Θ) (S := S) (A := A) (O := O) t) := by
  refine Measurable.prodMk (by fun_prop) (Measurable.prodMk ?_ ?_) <;> fun_prop

/-- The law of the world and of the life lived in it up to `t`. `μ` is the law at the start: a belief, one true world, or a law of tasks. -/
noncomputable def life : ∀ t, Measure (Θ × Past S A O t)
  | 0 => μ
  | t + 1 => (life t ⊗ₘ next q π t).map (join t)

variable {μ q π} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (π t)]

instance next_markov (t : ℕ) : IsMarkovKernel (next q π t) := by unfold next; infer_instance

instance life_prob : ∀ t, IsProbabilityMeasure (life μ q π t)
  | 0 => ‹IsProbabilityMeasure μ›
  | t + 1 => by
    have := life_prob t
    exact (Measure.isProbabilityMeasure_map_iff (join_meas t).aemeasurable).2 inferInstance

/-- One step more. -/
lemma lint_succ (t : ℕ) {f : Θ × Past S A O (t + 1) → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ x, f x ∂life μ q π (t + 1) = ∫⁻ x, ∫⁻ a, ∫⁻ o, f (x.1, (x.2, (a, o))) ∂q t (x, a) ∂π t x.2 ∂life μ q π t := by
  have h1 : Measurable fun y => f (join t y) := hf.comp (join_meas t)
  rw [life, lintegral_map hf (join_meas t), Measure.lintegral_compProd h1]
  refine lintegral_congr fun x => ?_
  rw [next, Kernel.lintegral_compProd _ _ _ (f := fun b => f (join t (x, b))) (h1.comp measurable_prodMk_left), Kernel.comap_apply]
  rfl

lemma inner_meas (t : ℕ) {f : Θ × Past S A O (t + 1) → ℝ≥0∞} (hf : Measurable f) : Measurable fun y : (Θ × Past S A O t) × A => ∫⁻ o, f (y.1.1, (y.1.2, (y.2, o))) ∂q t y := by
  have h1 : Measurable fun z : ((Θ × Past S A O t) × A) × O => f (z.1.1.1, (z.1.1.2, (z.1.2, z.2))) := hf.comp (Measurable.prodMk (by fun_prop) (Measurable.prodMk (by fun_prop) (by fun_prop)))
  exact h1.lintegral_kernel_prod_right'

lemma inner_meas' (t : ℕ) {f : (Θ × Past S A O t) × A → ℝ≥0∞} (hf : Measurable f) : Measurable fun x : Θ × Past S A O t => ∫⁻ a, f (x, a) ∂π t x.2 := by
  have := hf.lintegral_kernel_prod_right' (κ := (π t).comap Prod.snd measurable_snd)
  simpa [Kernel.comap_apply] using this

/-- How much more often another policy does what was done: the product, over the acts, of the ratios of the chances of the act. The world is not in it. -/
noncomputable def ratio (ρ : ∀ t, Past S A O t × A → ℝ≥0∞) : ∀ t, Past S A O t → ℝ≥0∞
  | 0, _ => 1
  | t + 1, h => ratio ρ t h.1 * ρ t (h.1, h.2.1)

variable {ρ : ∀ t, Past S A O t × A → ℝ≥0∞} {π' : Policy S A O} [∀ t, IsMarkovKernel (π' t)]

lemma ratio_meas (hρ : ∀ t, Measurable (ρ t)) : ∀ t, Measurable (ratio ρ t)
  | 0 => measurable_const
  | t + 1 => by
    refine ((ratio_meas hρ t).comp measurable_fst).mul ((hρ t).comp (Measurable.prodMk measurable_fst ?_))
    exact measurable_fst.comp measurable_snd

lemma ratio_one (t : ℕ) (h : Past S A O t) : ratio (fun _ _ => 1) t h = 1 := by
  induction t with
  | zero => rfl
  | succ t ih => rw [ratio, ih, one_mul]

/-- **Another policy, read off the own lives.** If the other policy does each act `ρ` times as often, its lives are the own lives, each counted `ratio` times, in every world and for every belief. -/
lemma tilt (hρ : ∀ t, Measurable (ρ t)) (h : ∀ t p, π' t p = (π t p).withDensity fun a => ρ t (p, a)) : ∀ t {f : Θ × Past S A O t → ℝ≥0∞}, Measurable f →
    ∫⁻ x, f x ∂life μ q π' t = ∫⁻ x, ratio ρ t x.2 * f x ∂life μ q π t
  | 0, f, _ => by simp [life, ratio]
  | t + 1, f, hf => by
    have hr : Measurable fun x : Θ × Past S A O (t + 1) => ratio ρ (t + 1) x.2 := (ratio_meas hρ (t + 1)).comp measurable_snd
    have hrf : Measurable fun x : Θ × Past S A O (t + 1) => ratio ρ (t + 1) x.2 * f x := hr.mul hf
    rw [lint_succ t hf, tilt hρ h t (inner_meas' t (inner_meas t hf)), lint_succ t hrf]
    refine lintegral_congr fun x => ?_
    have h1 : Measurable fun a => ∫⁻ o, f (x.1, (x.2, (a, o))) ∂q t (x, a) := (inner_meas (q := q) t hf).comp measurable_prodMk_left
    have h2 : Measurable fun a => ρ t (x.2, a) := (hρ t).comp measurable_prodMk_left
    rw [h, lintegral_withDensity_eq_lintegral_mul _ h2 h1, ← lintegral_const_mul _ (h2.mul h1)]
    refine lintegral_congr fun a => ?_
    have h3 : Measurable fun o => f (x.1, (x.2, (a, o))) := hf.comp (Measurable.prodMk measurable_const (Measurable.prodMk measurable_const (by fun_prop)))
    simp only [Pi.mul_apply, ratio]
    rw [lintegral_const_mul _ h3, mul_assoc]

/-! ### What own lives show of another policy -/

section Seen
variable (U : ∀ t, Set (Past S A O t × A))

/-- An act was done that the own policy never does. -/
def Gone : ∀ t, Set (Past S A O t)
  | 0 => ∅
  | t + 1 => {h | h.1 ∈ Gone t ∨ (h.1, h.2.1) ∈ U t}

variable {U}

lemma gone_meas (hU : ∀ t, MeasurableSet (U t)) : ∀ t, MeasurableSet (Gone U t)
  | 0 => MeasurableSet.empty
  | t + 1 => ((gone_meas hU t).preimage measurable_fst).union ((hU t).preimage (Measurable.prodMk measurable_fst (measurable_fst.comp measurable_snd)))

/-- After such an act. -/
def Left (U : ∀ t, Set (Past S A O t × A)) (t : ℕ) : Set ((Θ × Past S A O t) × A) := {y | y.1.2 ∈ Gone U t ∨ (y.1.2, y.2) ∈ U t}

lemma left_meas (hU : ∀ t, MeasurableSet (U t)) (t : ℕ) : MeasurableSet (Left (Θ := Θ) U t) :=
  ((gone_meas hU t).preimage (measurable_snd.comp measurable_fst)).union ((hU t).preimage (by fun_prop))

open Classical in
/-- The same world, but from the first such act on nothing but `z` is seen. -/
noncomputable def other (q : World Θ S A O) (hU : ∀ t, MeasurableSet (U t)) (z : O) : World Θ S A O := fun t =>
  Kernel.piecewise (left_meas hU t) (Kernel.const _ (Measure.dirac z)) (q t)

instance other_markov (hU : ∀ t, MeasurableSet (U t)) (z : O) (t : ℕ) : IsMarkovKernel (other q hU z t) := by unfold other; infer_instance

/-- `ρ` tells how often `π'` does each act that `π` may do; in `U` are the others. -/
structure Parts (π π' : Policy S A O) (ρ : ∀ t, Past S A O t × A → ℝ≥0∞) (U : ∀ t, Set (Past S A O t × A)) : Prop where
  ρm : ∀ t, Measurable (ρ t)
  Um : ∀ t, MeasurableSet (U t)
  never : ∀ t p, π t p {a | (p, a) ∈ U t} = 0
  rest : ∀ t p, (π' t p).restrict {a | (p, a) ∈ U t}ᶜ = (π t p).withDensity fun a => ρ t (p, a)

/-- There always are such parts. -/
lemma parts_exist [StandardBorelSpace A] (π π' : Policy S A O) [∀ t, IsMarkovKernel (π t)] [∀ t, IsMarkovKernel (π' t)] : ∃ ρ U, Parts π π' ρ U := by
  refine ⟨fun t y => Kernel.rnDeriv (π' t) (π t) y.1 y.2, fun t => Kernel.mutuallySingularSet (π' t) (π t), fun t => Kernel.measurable_rnDeriv _ _, fun t => Kernel.measurableSet_mutuallySingularSet _ _, fun t p => Kernel.measure_mutuallySingularSetSlice (π' t) (π t) p, fun t p => ?_⟩
  ext s hs
  have hm : MeasurableSet {a | (p, a) ∈ Kernel.mutuallySingularSet (π' t) (π t)} := Kernel.measurableSet_mutuallySingularSetSlice (π' t) (π t) p
  have h1 := Kernel.withDensity_rnDeriv_of_subset_compl_mutuallySingularSetSlice (κ := π' t) (η := π t) (a := p) (s := s ∩ {a | (p, a) ∈ Kernel.mutuallySingularSet (π' t) (π t)}ᶜ) (hs.inter hm.compl) Set.inter_subset_right
  have h2 : (π t p) {a | (p, a) ∈ Kernel.mutuallySingularSet (π' t) (π t)} = 0 := Kernel.measure_mutuallySingularSetSlice (π' t) (π t) p
  rw [Kernel.withDensity_apply _ (Kernel.measurable_rnDeriv _ _)] at h1
  rw [Measure.restrict_apply hs, ← h1]
  refine measure_congr ?_
  have h3 := (withDensity_absolutelyContinuous (π t p) fun a => Kernel.rnDeriv (π' t) (π t) p a) h2
  have h4 : ∀ᵐ a ∂(π t p).withDensity (fun a => Kernel.rnDeriv (π' t) (π t) p a), a ∈ {a | (p, a) ∈ Kernel.mutuallySingularSet (π' t) (π t)}ᶜ := by
    rw [ae_iff]; simpa using h3
  filter_upwards [h4] with a ha
  exact and_iff_left ha

lemma other_off (hU : ∀ t, MeasurableSet (U t)) (z : O) (t : ℕ) (y : (Θ × Past S A O t) × A) (h : y ∉ Left U t) : other q hU z t y = q t y := by
  classical
  rw [other, Kernel.piecewise_apply, ite_eq_right h]

variable {q' : World Θ S A O} [∀ t, IsMarkovKernel (q' t)]

/-- `q'` is a world that is as `q` where only acts were done that the own policy may do. There the other policy lives as in the own lives, as long as it does only such acts. -/
lemma stay (P : Parts π π' ρ U) (hq : ∀ t (y : (Θ × Past S A O t) × A), y ∉ Left U t → q' t y = q t y) : ∀ t {f : Θ × Past S A O t → ℝ≥0∞}, Measurable f →
    ∫⁻ x, (Prod.snd ⁻¹' Gone U t)ᶜ.indicator f x ∂life μ q' π' t = ∫⁻ x, ratio ρ t x.2 * f x ∂life μ q π t
  | 0, f, _ => by simp [life, ratio, Gone]
  | t + 1, f, hf => by
    classical
    have hr : Measurable fun x : Θ × Past S A O (t + 1) => ratio ρ (t + 1) x.2 := (ratio_meas P.ρm (t + 1)).comp measurable_snd
    have hrf : Measurable fun x : Θ × Past S A O (t + 1) => ratio ρ (t + 1) x.2 * f x := hr.mul hf
    have hG : ∀ t, MeasurableSet (Prod.snd ⁻¹' Gone U t : Set (Θ × Past S A O t))ᶜ := fun t => ((gone_meas P.Um t).preimage measurable_snd).compl
    rw [lint_succ t (hf.indicator (hG (t + 1))), lint_succ t hrf]
    set F : Θ × Past S A O t → ℝ≥0∞ := fun x => ∫⁻ a, ρ t (x.2, a) * ∫⁻ o, f (x.1, (x.2, (a, o))) ∂q t (x, a) ∂π t x.2
    have hF : Measurable F := inner_meas' t (f := fun y => ρ t (y.1.2, y.2) * ∫⁻ o, f (y.1.1, (y.1.2, (y.2, o))) ∂q t y) (((P.ρm t).comp (by fun_prop)).mul (inner_meas t hf))
    refine Eq.trans (lintegral_congr fun x => ?_) ((stay P hq t hF).trans (lintegral_congr fun x => ?_))
    · by_cases hx : x.2 ∈ Gone U t
      · rw [Set.indicator_of_notMem (by simpa using hx)]
        simp [Set.indicator, Gone, hx]
      · rw [Set.indicator_of_mem (by simpa using hx)]
        have hUm : MeasurableSet {a | (x.2, a) ∈ U t}ᶜ := ((P.Um t).preimage measurable_prodMk_left).compl
        have h1 : Measurable fun a => ∫⁻ o, f (x.1, (x.2, (a, o))) ∂q t (x, a) := (inner_meas (q := q) t hf).comp measurable_prodMk_left
        have h2 : Measurable fun a => ρ t (x.2, a) := (P.ρm t).comp measurable_prodMk_left
        change _ = ∫⁻ a, ((fun a => ρ t (x.2, a)) * fun a => ∫⁻ o, f (x.1, (x.2, (a, o))) ∂q t (x, a)) a ∂π t x.2
        rw [← lintegral_withDensity_eq_lintegral_mul _ h2 h1, ← P.rest, ← lintegral_indicator hUm]
        refine lintegral_congr fun a => ?_
        by_cases ha : (x.2, a) ∈ U t
        · rw [Set.indicator_of_notMem (by simpa using ha)]
          simp [Set.indicator, Gone, ha]
        · rw [Set.indicator_of_mem (by simpa using ha), hq t _ (by simp [Left, hx, ha])]
          simp [Set.indicator, Gone, hx, ha]
    · have h2 : Measurable fun a => ρ t (x.2, a) := (P.ρm t).comp measurable_prodMk_left
      have h1 : Measurable fun a => ∫⁻ o, f (x.1, (x.2, (a, o))) ∂q t (x, a) := (inner_meas (q := q) t hf).comp measurable_prodMk_left
      rw [← lintegral_const_mul _ (show Measurable fun a => ρ t (x.2, a) * ∫⁻ o, f (x.1, (x.2, (a, o))) ∂q t (x, a) from h2.mul h1)]
      refine lintegral_congr fun a => ?_
      have h3 : Measurable fun o => f (x.1, (x.2, (a, o))) := hf.comp (Measurable.prodMk measurable_const (Measurable.prodMk measurable_const (by fun_prop)))
      simp only [ratio]
      rw [lintegral_const_mul _ h3, mul_assoc]

/-- **The own policy cannot tell the two worlds apart**: its lives have the same law, however many are recorded. -/
theorem same_lives (P : Parts π π' ρ U) (hq : ∀ t (y : (Θ × Past S A O t) × A), y ∉ Left U t → q' t y = q t y) (t : ℕ) : life μ q' π t = life μ q π t := by
  have P1 : Parts π π (fun _ _ => 1) U := ⟨fun _ => measurable_const, P.Um, P.never, fun t p => by
    have h1 : (fun _ : A => (1 : ℝ≥0∞)) = 1 := rfl
    rw [h1, withDensity_one, Measure.restrict_eq_self_of_ae_mem]
    rw [ae_iff]; simpa using P.never t p⟩
  refine (Measure.eq_of_le_of_measure_univ_eq (Measure.le_iff.2 fun s hs => ?_) (by simp)).symm
  have h := stay (μ := μ) P1 hq t (f := s.indicator 1) (measurable_one.indicator hs)
  simp only [ratio_one, one_mul, lintegral_indicator_one hs] at h
  rw [← h, ← lintegral_indicator_one hs]
  exact lintegral_mono fun x => Set.indicator_le_self _ _ _

variable {g : ∀ t, Past S A O (t + 1) → ℝ≥0∞} {b : ℕ → ℝ≥0∞}

/-- What the own lives show of the pay of the other policy at time `t`: the pay of the own lives, each counted `ratio` times. -/
noncomputable def shown (μ : Measure (Θ × S)) (q : World Θ S A O) (π : Policy S A O) (ρ : ∀ t, Past S A O t × A → ℝ≥0∞) (g : ∀ t, Past S A O (t + 1) → ℝ≥0∞) (t : ℕ) : ℝ≥0∞ := ∫⁻ x, ratio ρ (t + 1) x.2 * g t x.2 ∂life μ q π (t + 1)

/-- Pay of a policy over `N` acts. -/
noncomputable def pay (μ : Measure (Θ × S)) (q : World Θ S A O) (π : Policy S A O) (g : ∀ t, Past S A O (t + 1) → ℝ≥0∞) (N : ℕ) : ℝ≥0∞ := ∑ t ∈ Finset.range N, ∫⁻ x, g t x.2 ∂life μ q π (t + 1)

/-- The chance that the other policy has by then done something the own one never does. The own lives show it too: it is one less the mean of `ratio`. -/
noncomputable def hidden (μ : Measure (Θ × S)) (q : World Θ S A O) (π : Policy S A O) (ρ : ∀ t, Past S A O t × A → ℝ≥0∞) (t : ℕ) : ℝ≥0∞ := 1 - ∫⁻ x, ratio ρ (t + 1) x.2 ∂life μ q π (t + 1)

lemma cut (P : Parts π π' ρ U) (hq : ∀ t (y : (Θ × Past S A O t) × A), y ∉ Left U t → q' t y = q t y) (hg : ∀ t, Measurable (g t)) (t : ℕ) :
    ∫⁻ x, g t x.2 ∂life μ q' π' (t + 1) = shown μ q π ρ g t + ∫⁻ x, (Prod.snd ⁻¹' Gone U (t + 1)).indicator (fun x => g t x.2) x ∂life μ q' π' (t + 1) := by
  have hG : MeasurableSet (Prod.snd ⁻¹' Gone U (t + 1) : Set (Θ × Past S A O (t + 1))) := (gone_meas P.Um _).preimage measurable_snd
  have hgs : Measurable fun x : Θ × Past S A O (t + 1) => g t x.2 := (hg t).comp measurable_snd
  rw [shown, ← stay (μ := μ) P hq (t + 1) hgs, ← lintegral_add_right _ (hgs.indicator hG)]
  exact lintegral_congr fun x => (Set.indicator_compl_add_self_apply _ (fun x : Θ × Past S A O (t + 1) => g t x.2) x).symm

lemma gone_mass (P : Parts π π' ρ U) (hq : ∀ t (y : (Θ × Past S A O t) × A), y ∉ Left U t → q' t y = q t y) (t : ℕ) :
    life μ q' π' (t + 1) (Prod.snd ⁻¹' Gone U (t + 1)) = hidden μ q π ρ t := by
  have hG : MeasurableSet (Prod.snd ⁻¹' Gone U (t + 1) : Set (Θ × Past S A O (t + 1))) := (gone_meas P.Um _).preimage measurable_snd
  have h2 := stay (μ := μ) P hq (t + 1) (f := fun _ => 1) measurable_const
  simp only [mul_one] at h2
  have h8 : IsProbabilityMeasure (life μ q' π' (t + 1)) := life_prob (t + 1)
  have h7 := prob_compl_eq_one_sub (μ := life μ q' π' (t + 1)) hG.compl
  rw [compl_compl] at h7
  rw [h7, hidden, ← h2]
  congr 1
  exact (lintegral_indicator_one hG.compl).symm

lemma pay_other (P : Parts π π' ρ U) {z : O} {c : ℕ → ℝ≥0∞} (hz : ∀ t p a, g t (p, (a, z)) = c t) (hg : ∀ t, Measurable (g t)) (N : ℕ) :
    pay μ (other q P.Um z) π' g N = ∑ t ∈ Finset.range N, (shown μ q π ρ g t + c t * hidden μ q π ρ t) := by
  classical
  refine Finset.sum_congr rfl fun t _ => ?_
  have hG : MeasurableSet (Prod.snd ⁻¹' Gone U (t + 1) : Set (Θ × Past S A O (t + 1))) := (gone_meas P.Um _).preimage measurable_snd
  have hgs : Measurable fun x : Θ × Past S A O (t + 1) => g t x.2 := (hg t).comp measurable_snd
  rw [cut P (other_off P.Um z) hg, ← gone_mass P (other_off P.Um z)]
  congr 1
  rw [← lintegral_indicator_one hG, ← lintegral_const_mul _ (measurable_one.indicator hG), lint_succ t (hgs.indicator hG), lint_succ t ((measurable_one.indicator hG).const_mul _)]
  refine lintegral_congr fun x => lintegral_congr fun a => ?_
  by_cases hx : (x, a) ∈ Left (Θ := Θ) U t
  · have h4 : ∀ o, ((x.1, (x.2, (a, o))) : Θ × Past S A O (t + 1)) ∈ (Prod.snd ⁻¹' Gone U (t + 1) : Set (Θ × Past S A O (t + 1))) := fun o => hx
    have h5 : Measurable fun o => g t (x.2, (a, o)) := (hg t).comp (Measurable.prodMk measurable_const (by fun_prop))
    simp only [Set.indicator_of_mem (h4 _), other, Kernel.piecewise_apply, ite_eq_left hx, Kernel.const_apply, Pi.one_apply, mul_one]
    rw [lintegral_dirac' _ h5, lintegral_dirac' _ measurable_const, hz]
  · have h4 : ∀ o, ((x.1, (x.2, (a, o))) : Θ × Past S A O (t + 1)) ∉ (Prod.snd ⁻¹' Gone U (t + 1) : Set (Θ × Past S A O (t + 1))) := fun o => hx
    simp only [Set.indicator_of_notMem (h4 _), mul_zero]

/-- **What own lives show of another policy, and what they cannot.** `π` is the policy that lives, `π'` any other, acts from any continuum. The pay at `t` is between 0 and `b t`, and after any past it can be either. Then there are ratios `ρ` (in the proof made from the two policies alone; the statement does not say so), such that in every world, for every law at the start:
the own lives fix the pay of `π'` up to `∑ b t * hidden t`, where `hidden t` is the chance that `π'` has by then done what `π` never does. Both parts are means over the own lives.
And nothing less can be said. There are two worlds in which `π` lives by the same law, to the last detail, and `π'` earns the least in one, the most in the other. -/
theorem shown_and_hidden [StandardBorelSpace A] (π π' : Policy S A O) [∀ t, IsMarkovKernel (π t)] [∀ t, IsMarkovKernel (π' t)] {lo hi : O}
    (hg : ∀ t, Measurable (g t)) (hb : ∀ t h, g t h ≤ b t) (hlo : ∀ t p a, g t (p, (a, lo)) = 0) (hhi : ∀ t p a, g t (p, (a, hi)) = b t) :
    ∃ ρ : ∀ t, Past S A O t × A → ℝ≥0∞, (∀ t, Measurable (ρ t)) ∧ ∀ (μ : Measure (Θ × S)) (q : World Θ S A O) (N : ℕ), IsProbabilityMeasure μ → (∀ t, IsMarkovKernel (q t)) →
      (∑ t ∈ Finset.range N, shown μ q π ρ g t ≤ pay μ q π' g N ∧ pay μ q π' g N ≤ ∑ t ∈ Finset.range N, (shown μ q π ρ g t + b t * hidden μ q π ρ t)) ∧
      ∃ q₀ q₁ : World Θ S A O, (∀ t, IsMarkovKernel (q₀ t)) ∧ (∀ t, IsMarkovKernel (q₁ t)) ∧ (∀ t, life μ q₀ π t = life μ q π t ∧ life μ q₁ π t = life μ q π t) ∧
        pay μ q₀ π' g N = ∑ t ∈ Finset.range N, shown μ q π ρ g t ∧ pay μ q₁ π' g N = ∑ t ∈ Finset.range N, (shown μ q π ρ g t + b t * hidden μ q π ρ t) := by
  obtain ⟨ρ, U, P⟩ := parts_exist π π'
  refine ⟨ρ, P.ρm, fun μ q N _ _ => ⟨⟨Finset.sum_le_sum fun t _ => ?_, Finset.sum_le_sum fun t _ => ?_⟩, other q P.Um lo, other q P.Um hi, inferInstance, inferInstance,
    fun t => ⟨same_lives P (other_off P.Um lo) t, same_lives P (other_off P.Um hi) t⟩, ?_, pay_other P hhi hg N⟩⟩
  · rw [cut (q := q) P (fun _ _ _ => rfl) hg]; exact le_self_add
  · have hG : MeasurableSet (Prod.snd ⁻¹' Gone U (t + 1) : Set (Θ × Past S A O (t + 1))) := (gone_meas P.Um _).preimage measurable_snd
    rw [cut (q := q) P (fun _ _ _ => rfl) hg, ← gone_mass P (q := q) (fun _ _ _ => rfl), ← lintegral_indicator_one hG, ← lintegral_const_mul _ (measurable_one.indicator hG)]
    refine add_le_add le_rfl (lintegral_mono fun x => ?_)
    by_cases hx : x ∈ (Prod.snd ⁻¹' Gone U (t + 1) : Set (Θ × Past S A O (t + 1)))
    · simpa [Set.indicator_of_mem hx] using hb t x.2
    · simp [Set.indicator_of_notMem hx]
  · rw [pay_other P (c := fun _ => 0) hlo hg]; simp

/-- **No claim about the other policy can do better than half of what is hidden**, wherever it comes from, own lives, prior or likeness: it is the same number `c` in the two worlds, and in them together it is off by at least `∑ b t * hidden t`. -/
theorem any_claim [StandardBorelSpace A] (π π' : Policy S A O) [∀ t, IsMarkovKernel (π t)] [∀ t, IsMarkovKernel (π' t)] {lo hi : O} (hbt : ∀ t, b t ≠ ⊤)
    (hg : ∀ t, Measurable (g t)) (hb : ∀ t h, g t h ≤ b t) (hlo : ∀ t p a, g t (p, (a, lo)) = 0) (hhi : ∀ t p a, g t (p, (a, hi)) = b t) :
    ∃ ρ : ∀ t, Past S A O t × A → ℝ≥0∞, ∀ (μ : Measure (Θ × S)) (q : World Θ S A O) (N : ℕ), IsProbabilityMeasure μ → (∀ t, IsMarkovKernel (q t)) →
      ∃ q₀ q₁ : World Θ S A O, (∀ t, life μ q₀ π t = life μ q π t ∧ life μ q₁ π t = life μ q π t) ∧
        ∀ c : ℝ≥0∞, ∑ t ∈ Finset.range N, b t * hidden μ q π ρ t ≤ (pay μ q₁ π' g N - c) + (c - pay μ q₀ π' g N) := by
  obtain ⟨ρ, -, h⟩ := shown_and_hidden (Θ := Θ) π π' hg hb hlo hhi
  refine ⟨ρ, fun μ q N hμ hq => ?_⟩
  obtain ⟨⟨h1, -⟩, q₀, q₁, -, -, hl, h2, h3⟩ := h μ q N hμ hq
  refine ⟨q₀, q₁, hl, fun c => le_trans ?_ tsub_le_tsub_add_tsub⟩
  have hf : pay μ q π' g N ≠ ⊤ := ENNReal.sum_ne_top.2 fun t _ => by
    have := life_prob (μ := μ) (q := q) (π := π') (t + 1)
    have h4 : ∫⁻ x, g t x.2 ∂life μ q π' (t + 1) ≤ ∫⁻ _, b t ∂life μ q π' (t + 1) := lintegral_mono fun x => hb t _
    rw [lintegral_const, measure_univ, mul_one] at h4
    exact ne_top_of_le_ne_top (hbt t) h4
  rw [h2, h3, Finset.sum_add_distrib, ENNReal.add_sub_cancel_left (ne_top_of_le_ne_top hf h1)]

end Seen
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.tilt
#print axioms Bamdp.WholeLife.same_lives
#print axioms Bamdp.WholeLife.shown_and_hidden
#print axioms Bamdp.WholeLife.any_claim
