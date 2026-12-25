import Budget
import Mathlib.InformationTheory.KullbackLeibler.DataProcessing
import Mathlib.Probability.Kernel.CondDistrib
import Mathlib.Probability.Kernel.CompProdEqIff

/-!
# The part of the prediction loss that no predictor built on a given memory can remove

The truth predicts the next observation from the whole history `h` and the action `a`. A memory keeps only `mem n h`, and a
model built on it predicts from `(mem n h, a)`. The model's loss is the loss of the best such model plus its misfit to it.
-/

open MeasureTheory ProbabilityTheory InformationTheory
open scoped ENNReal

namespace Floor
universe u

section Split
variable {X Y O : Type*} [MeasurableSpace X] [MeasurableSpace Y] [MeasurableSpace O]

/-- Relabelling without loss does not change KL. -/
theorem klDiv_map_of_leftInverse {μ ν : Measure X} [IsFiniteMeasure μ] [IsFiniteMeasure ν] {f : X → Y} {g : Y → X}
    (hf : Measurable f) (hg : Measurable g) (h : Function.LeftInverse g f) :
    klDiv (μ.map f) (ν.map f) = klDiv μ ν := by
  refine le_antisymm (klDiv_map_le μ ν hf) ?_
  have := klDiv_map_le (μ.map f) (ν.map f) hg
  rwa [Measure.map_map hg hf, Measure.map_map hg hf, h.comp_eq_id, Measure.map_id, Measure.map_id] at this

variable [StandardBorelSpace O] [Nonempty O]

/-- The best prediction of the observation from the statistic `T x` alone, when `x ∼ P` and the observation is drawn from `κ x`. -/
noncomputable def best (P : Measure X) [IsFiniteMeasure P] (κ : Kernel X O) [IsMarkovKernel κ] (T : X → Y) : Kernel Y O :=
  condDistrib (fun p : X × O => p.2) (fun p => T p.1) (P ⊗ₘ κ)

variable {P : Measure X} [IsProbabilityMeasure P] {κ : Kernel X O} [IsMarkovKernel κ] {T : X → Y}

instance : IsMarkovKernel (best P κ T) := by unfold best; infer_instance

/-- The joint law of statistic and observation, factored through the best predictor. -/
theorem map_eq_best (hT : Measurable T) : (P ⊗ₘ κ).map (fun p => (T p.1, p.2)) = P.map T ⊗ₘ best P κ T := by
  have h := compProd_map_condDistrib (μ := P ⊗ₘ κ) (X := fun p : X × O => T p.1) (Y := fun p => p.2)
    (by fun_prop) (by fun_prop)
  have e : (P ⊗ₘ κ).map (fun p : X × O => T p.1) = P.map T := by
    rw [show (fun p : X × O => T p.1) = T ∘ Prod.fst from rfl, ← Measure.map_map hT measurable_fst]
    exact congrArg _ (Measure.fst_compProd P κ)
  rw [← h, e, best]

omit [StandardBorelSpace O] [Nonempty O] in
theorem map_model_aux (hT : Measurable T) (q : Kernel Y O) [IsMarkovKernel q] (p : Kernel Y X) [IsMarkovKernel p]
    (hp : P.map T ⊗ₘ p = P.map fun x => (T x, x)) :
    (P ⊗ₘ q.comap T hT).map (fun p => ((T p.1, p.2), p.1)) = (P.map T ⊗ₘ q) ⊗ₘ p.comap Prod.fst measurable_fst := by
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  have hm : Measurable fun z : Y × X => ∫⁻ o, f ((z.1, o), z.2) ∂q z.1 :=
    Measurable.lintegral_kernel_prod_right' (κ := q.comap Prod.fst measurable_fst)
      (f := fun z : (Y × X) × O => f ((z.1.1, z.2), z.1.2)) (by fun_prop)
  calc ∫⁻ z, f z ∂(P ⊗ₘ q.comap T hT).map (fun p => ((T p.1, p.2), p.1))
      = ∫⁻ x, ∫⁻ o, f ((T x, o), x) ∂q (T x) ∂P := by
        rw [lintegral_map hf (by fun_prop), Measure.lintegral_compProd (by fun_prop)]; rfl
    _ = ∫⁻ z, ∫⁻ o, f ((z.1, o), z.2) ∂q z.1 ∂(P.map fun x => (T x, x)) := by
        rw [lintegral_map hm (hT.prodMk measurable_id')]
    _ = ∫⁻ y, ∫⁻ x, ∫⁻ o, f ((y, o), x) ∂q y ∂p y ∂P.map T := by rw [← hp, Measure.lintegral_compProd hm]
    _ = ∫⁻ y, ∫⁻ o, ∫⁻ x, f ((y, o), x) ∂p y ∂q y ∂P.map T := by
        refine lintegral_congr fun y => lintegral_lintegral_swap (f := fun x o => f ((y, o), x)) ?_
        exact (hf.comp ((measurable_const.prodMk measurable_snd).prodMk measurable_fst)).aemeasurable
    _ = _ := by
        rw [Measure.lintegral_compProd hf, Measure.lintegral_compProd (Measurable.lintegral_kernel_prod_right' hf)]; rfl

variable [StandardBorelSpace X] [Nonempty X]

omit [StandardBorelSpace O] [Nonempty O] in
/-- Under a model that sees only `T x`, the observation says nothing about `x` beyond `T x`. -/
theorem map_model (hT : Measurable T) (q : Kernel Y O) [IsMarkovKernel q] :
    (P ⊗ₘ q.comap T hT).map (fun p => ((T p.1, p.2), p.1)) =
      (P.map T ⊗ₘ q) ⊗ₘ (condDistrib id T P).comap Prod.fst measurable_fst :=
  map_model_aux hT q _ (compProd_map_condDistrib hT.aemeasurable (by fun_prop))

/-- How much the observation tells about `x` once `T x` is known: the conditional mutual information between them,
written as the KL from the joint law of `((T x, o), x)` to the law in which `x` is redrawn from its law given `T x`. -/
noncomputable def lost (P : Measure X) [IsProbabilityMeasure P] (κ : Kernel X O) [IsMarkovKernel κ] (T : X → Y) : ℝ≥0∞ :=
  klDiv ((P ⊗ₘ κ).map fun p => ((T p.1, p.2), p.1))
    ((P ⊗ₘ κ).map (fun p => (T p.1, p.2)) ⊗ₘ (condDistrib id T P).comap Prod.fst measurable_fst)

/-- Exact split of the loss of any predictor `q` that sees only `T x`. Holds in `[0, ∞]` with no finiteness assumption. -/
theorem loss_split (hT : Measurable T) (q : Kernel Y O) [IsMarkovKernel q] :
    klDiv (P ⊗ₘ κ) (P ⊗ₘ q.comap T hT) = lost P κ T + klDiv (P.map T ⊗ₘ best P κ T) (P.map T ⊗ₘ q) := by
  have : IsProbabilityMeasure (P.map T) := (Measure.isProbabilityMeasure_map_iff hT.aemeasurable).mpr inferInstance
  have hR := compProd_map_condDistrib (μ := P ⊗ₘ κ) (X := fun p : X × O => (T p.1, p.2)) (Y := fun p => p.1)
    (by fun_prop) (by fun_prop)
  rw [← klDiv_map_of_leftInverse (f := fun p : X × O => ((T p.1, p.2), p.1)) (g := fun z => (z.2, z.1.2))
    (by fun_prop) (by fun_prop) fun _ => rfl, map_model hT q, lost, ← hR, map_eq_best hT, klDiv_compProd_eq_add, add_comm]

/-- What is lost is exactly the loss of the best predictor. -/
theorem lost_eq (hT : Measurable T) : lost P κ T = klDiv (P ⊗ₘ κ) (P ⊗ₘ (best P κ T).comap T hT) := by
  have : IsProbabilityMeasure (P.map T) := (Measure.isProbabilityMeasure_map_iff hT.aemeasurable).mpr inferInstance
  rw [loss_split hT, klDiv_self, add_zero]

/-- Nothing is lost exactly when the best prediction from the statistic is the truth, almost surely. -/
theorem lost_eq_zero_iff (hT : Measurable T) : lost P κ T = 0 ↔ κ =ᵐ[P] (best P κ T).comap T hT := by
  rw [lost_eq hT, klDiv_eq_zero_iff]
  exact ⟨Kernel.ae_eq_of_compProd_eq, Measure.compProd_congr⟩
end Split

open Budget
variable {A O : Type u} [MeasurableSpace A] [MeasurableSpace O]

theorem hist_borel_aux [StandardBorelSpace A] [StandardBorelSpace O] : ∀ n, StandardBorelSpace (Hist A O n)
  | 0 => inferInstanceAs (StandardBorelSpace PUnit)
  | n + 1 => have := hist_borel_aux n; inferInstanceAs (StandardBorelSpace (Hist A O n × (A × O)))
instance [StandardBorelSpace A] [StandardBorelSpace O] (n : ℕ) : StandardBorelSpace (Hist A O n) := hist_borel_aux n

omit [MeasurableSpace A] [MeasurableSpace O] in
theorem hist_nonempty_aux [Nonempty A] [Nonempty O] : ∀ n, Nonempty (Hist A O n)
  | 0 => ⟨PUnit.unit⟩
  | n + 1 => have := hist_nonempty_aux n; inferInstanceAs (Nonempty (Hist A O n × (A × O)))
instance [Nonempty A] [Nonempty O] (n : ℕ) : Nonempty (Hist A O n) := hist_nonempty_aux n

variable {M : ℕ → Type u} [∀ n, MeasurableSpace (M n)]

/-- What a predictor built on the memory `mem` is shown at step `n`. -/
def seen (mem : ∀ n, Hist A O n → M n) (n : ℕ) (p : Hist A O n × A) : M n × A := (mem n p.1, p.2)

theorem seen_meas {mem : ∀ n, Hist A O n → M n} (hm : ∀ n, Measurable (mem n)) (n : ℕ) : Measurable (seen mem n) :=
  ((hm n).comp measurable_fst).prodMk measurable_snd

/-- A model that predicts from the memory and the action, regarded as a model of the world. -/
noncomputable def lift (mem : ∀ n, Hist A O n → M n) (hm : ∀ n, Measurable (mem n)) (q : ∀ n, Kernel (M n × A) O) : World A O :=
  fun n => (q n).comap (seen mem n) (seen_meas hm n)

instance {mem : ∀ n, Hist A O n → M n} {hm : ∀ n, Measurable (mem n)} {q : ∀ n, Kernel (M n × A) O}
    [∀ n, IsMarkovKernel (q n)] (n : ℕ) : IsMarkovKernel (lift mem hm q n) := by unfold lift; infer_instance

/-- The law of (history, action) at step `n`: the data agent `ρ` collects in world `w`. -/
noncomputable def data (w : World A O) (ρ : Agent A O) (n : ℕ) : Measure (Hist A O n × A) := life w ρ n ⊗ₘ ρ n

variable {w : World A O} {ρ : Agent A O} [∀ n, IsMarkovKernel (w n)] [∀ n, IsMarkovKernel (ρ n)]

instance (n : ℕ) : IsProbabilityMeasure (data w ρ n) := by unfold data; infer_instance

theorem excess_eq (q : World A O) [∀ n, IsMarkovKernel (q n)] (n : ℕ) :
    excess w q ρ n = klDiv (data w ρ n ⊗ₘ w n) (data w ρ n ⊗ₘ q n) := by
  rw [excess, ← klDiv_map_of_leftInverse (f := MeasurableEquiv.prodAssoc.symm) (MeasurableEquiv.measurable _)
    MeasurableEquiv.prodAssoc.measurable MeasurableEquiv.prodAssoc.apply_symm_apply]
  rw [Measure.compProd_assoc, Measure.compProd_assoc]; rfl

variable [StandardBorelSpace A] [Nonempty A] [StandardBorelSpace O] [Nonempty O]

/-- The best memory-based model on the data agent `ρ` collects: the true conditional law of the observation given memory and action. -/
noncomputable def bestModel (w : World A O) (ρ : Agent A O) [∀ n, IsMarkovKernel (w n)] [∀ n, IsMarkovKernel (ρ n)]
    (mem : ∀ n, Hist A O n → M n) (n : ℕ) : Kernel (M n × A) O := best (data w ρ n) (w n) (seen mem n)

instance (mem : ∀ n, Hist A O n → M n) (n : ℕ) : IsMarkovKernel (bestModel w ρ mem n) := by unfold bestModel; infer_instance

/-- Information about the next observation that is in the history but not in the memory, given memory and action.
The definition mentions no model. -/
noncomputable def forgotten (w : World A O) (ρ : Agent A O) [∀ n, IsMarkovKernel (w n)] [∀ n, IsMarkovKernel (ρ n)]
    (mem : ∀ n, Hist A O n → M n) (n : ℕ) : ℝ≥0∞ := lost (data w ρ n) (w n) (seen mem n)

/-- KL from the best memory-based model to `q`, on the memories and actions that occur. -/
noncomputable def misfit (w : World A O) (ρ : Agent A O) [∀ n, IsMarkovKernel (w n)] [∀ n, IsMarkovKernel (ρ n)]
    (mem : ∀ n, Hist A O n → M n) (q : ∀ n, Kernel (M n × A) O) (n : ℕ) : ℝ≥0∞ :=
  klDiv ((data w ρ n).map (seen mem n) ⊗ₘ bestModel w ρ mem n) ((data w ρ n).map (seen mem n) ⊗ₘ q n)

variable {mem : ∀ n, Hist A O n → M n}

/-- MAIN. The accumulated prediction loss of a memory-based model is what the memory forgot plus the model's own misfit. -/
theorem budget_split (hm : ∀ n, Measurable (mem n)) (q : ∀ n, Kernel (M n × A) O) [∀ n, IsMarkovKernel (q n)] (N : ℕ) :
    ∑ n ∈ Finset.range N, excess w (lift mem hm q) ρ n =
      ∑ n ∈ Finset.range N, forgotten w ρ mem n + ∑ n ∈ Finset.range N, misfit w ρ mem q n := by
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun n _ => (excess_eq _ n).trans (loss_split (seen_meas hm n) (q n))

/-- The floor is attained: over all memory-based models, the least accumulated loss on `ρ`'s data is what was forgotten. -/
theorem forgotten_isLeast (hm : ∀ n, Measurable (mem n)) (N : ℕ) :
    IsLeast {K | ∃ q : ∀ n, Kernel (M n × A) O, (∀ n, IsMarkovKernel (q n)) ∧
      K = ∑ n ∈ Finset.range N, excess w (lift mem hm q) ρ n} (∑ n ∈ Finset.range N, forgotten w ρ mem n) := by
  refine ⟨⟨bestModel w ρ mem, inferInstance, ?_⟩, ?_⟩
  · exact Finset.sum_congr rfl fun n _ => (lost_eq (seen_meas hm n)).trans (excess_eq (lift mem hm (bestModel w ρ mem)) n).symm
  · rintro _ ⟨q, hq, rfl⟩
    rw [budget_split]; exact le_self_add

/-- Nothing was forgotten at step `n` exactly when the memory predicts the next observation as well as the whole history does. -/
theorem forgotten_eq_zero_iff (hm : ∀ n, Measurable (mem n)) (n : ℕ) :
    forgotten w ρ mem n = 0 ↔ w n =ᵐ[data w ρ n] lift mem hm (bestModel w ρ mem) n := lost_eq_zero_iff (seen_meas hm n)

/-- A memory computable from another memory forgets at least as much. -/
theorem forgotten_mono {M' : ℕ → Type u} [∀ n, MeasurableSpace (M' n)] (hm : ∀ n, Measurable (mem n))
    {f : ∀ n, M n → M' n} (hf : ∀ n, Measurable (f n)) (n : ℕ) :
    forgotten w ρ mem n ≤ forgotten w ρ (fun n h => f n (mem n h)) n := by
  have hm' : ∀ n, Measurable fun h => f n (mem n h) := fun n => (hf n).comp (hm n)
  have hg : Measurable fun p : M n × A => (f n p.1, p.2) := by have := hf n; fun_prop
  rw [forgotten, forgotten, lost_eq (seen_meas hm' n)]
  refine le_of_le_of_eq ?_ (loss_split (seen_meas hm n)
    ((best (data w ρ n) (w n) (seen (fun n h => f n (mem n h)) n)).comap _ hg)).symm
  exact le_self_add

end Floor
#print axioms Floor.loss_split
#print axioms Floor.budget_split
#print axioms Floor.forgotten_isLeast
#print axioms Floor.forgotten_eq_zero_iff
#print axioms Floor.forgotten_mono
