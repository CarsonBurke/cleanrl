import Mathlib.InformationTheory.KullbackLeibler.ChainRule
import Mathlib.MeasureTheory.Measure.LogLikelihoodRatio
import Mathlib.Probability.Moments.SubGaussian
import Mathlib.Probability.Kernel.Composition.CompProd

/-!
# What an agent loses by living inside an imperfect memory

`env n` is the true law of the next observation given everything so far and the action (for a Bayesian: the exact posterior
predictive of the declared prior). `mem n` is the law an approximate memory assigns. `G` is the return of the whole life.
The agent plans inside `mem` and lives in `env`. Policies are arbitrary, stochastic, and see the whole history.
-/

open MeasureTheory ProbabilityTheory InformationTheory Real
open scoped ENNReal NNReal

namespace Budget

section Gibbs
variable {Ω : Type*} [MeasurableSpace Ω] {P Q : Measure Ω} [IsProbabilityMeasure P] [IsProbabilityMeasure Q]

/-- Gibbs / Donsker–Varadhan: `E_P f ≤ KL(P‖Q) + log E_Q e^f`. -/
theorem gibbs (hK : klDiv P Q ≠ ∞) {f : Ω → ℝ} (hP : Integrable f P) (hQ : Integrable (fun x => exp (f x)) Q) :
    ∫ x, f x ∂P ≤ (klDiv P Q).toReal + log (∫ x, exp (f x) ∂Q) := by
  obtain ⟨hac, hint⟩ := klDiv_ne_top_iff.mp hK
  have : IsProbabilityMeasure (Q.tilted f) := isProbabilityMeasure_tilted hQ
  have h1 := integral_llr_tilted_right hac hP hQ hint
  have h2 := integral_llr_add_sub_measure_univ_nonneg (hac.trans (absolutelyContinuous_tilted hQ))
    (integrable_llr_tilted_right hac hP hint hQ)
  have h3 := toReal_klDiv_of_measure_eq hac (by simp)
  simp only [probReal_univ, add_sub_cancel_right] at h2
  linarith

/-- If `G` has sub-Gaussian spread `c` under the model, its true mean is within `√(2 c KL)` of its model mean. -/
theorem mean_gap (hK : klDiv P Q ≠ ∞) {G : Ω → ℝ} {c : ℝ≥0} (hP : Integrable G P)
    (hG : HasSubgaussianMGF (fun x => G x - ∫ z, G z ∂Q) c Q) :
    |∫ x, G x ∂P - ∫ x, G x ∂Q| ≤ √(2 * c * (klDiv P Q).toReal) := by
  set g := ∫ z, G z ∂Q
  set K := (klDiv P Q).toReal
  have key : ∀ t : ℝ, t * (∫ x, G x ∂P - g) ≤ K + c * t ^ 2 / 2 := fun t => by
    have h := gibbs hK (f := fun x => t * (G x - g)) ((hP.sub (integrable_const _)).const_mul t) (hG.integrable_exp_mul t)
    rw [integral_const_mul, integral_sub hP (integrable_const _), integral_const, probReal_univ, one_smul] at h
    exact h.trans (add_le_add_right (hG.cgf_le t) K)
  apply Real.abs_le_sqrt
  set x := ∫ x, G x ∂P - g
  have hKn : 0 ≤ K := ENNReal.toReal_nonneg
  rcases eq_or_lt_of_le (NNReal.coe_nonneg c) with hc | hc
  · rw [← hc] at key ⊢
    have hx : x = 0 := by
      by_contra hx
      have h := key ((K + 1) / x)
      rw [div_mul_cancel₀ _ hx] at h
      linarith
    simp [hx]
  · have h := key (x / c)
    have e1 : x / c * x = x ^ 2 / c := by ring
    have e2 : (c : ℝ) * (x / c) ^ 2 / 2 = x ^ 2 / c / 2 := by field_simp
    rw [e1, e2] at h
    have : x ^ 2 / c ≤ 2 * K := by linarith
    rw [div_le_iff₀ hc] at this
    linarith
end Gibbs

universe u
variable (A O : Type u) [MeasurableSpace A] [MeasurableSpace O]

/-- Everything seen and done in the first `n` steps, across all episodes. -/
def Hist : ℕ → Type u
  | 0 => PUnit
  | n + 1 => Hist n × (A × O)

instance histMeasurable : ∀ n, MeasurableSpace (Hist A O n)
  | 0 => inferInstanceAs (MeasurableSpace PUnit)
  | n + 1 => @Prod.instMeasurableSpace _ _ (histMeasurable n) _

variable {A O}

/-- A world, or a model of it: the law of the next observation given the whole past and the action. -/
abbrev World (A O : Type u) [MeasurableSpace A] [MeasurableSpace O] := ∀ n, Kernel (Hist A O n × A) O
/-- An agent: any stochastic, history-dependent choice of action. -/
abbrev Agent (A O : Type u) [MeasurableSpace A] [MeasurableSpace O] := ∀ n, Kernel (Hist A O n) A

/-- The law of the first `n` steps of life of agent `ρ` in world `w`. -/
noncomputable def life (w : World A O) (ρ : Agent A O) : ∀ n, Measure (Hist A O n)
  | 0 => Measure.dirac PUnit.unit
  | n + 1 => (life w ρ n) ⊗ₘ (ρ n ⊗ₖ w n)

variable {w q : World A O} {ρ : Agent A O}

theorem life_prob_aux [∀ n, IsMarkovKernel (w n)] [∀ n, IsMarkovKernel (ρ n)] (n : ℕ) : IsProbabilityMeasure (life w ρ n) := by
  induction n with
  | zero => exact Measure.dirac.isProbabilityMeasure (x := (PUnit.unit : PUnit))
  | succ n ih => exact inferInstanceAs (IsProbabilityMeasure (life w ρ n ⊗ₘ (ρ n ⊗ₖ w n)))

instance life_prob [∀ n, IsMarkovKernel (w n)] [∀ n, IsMarkovKernel (ρ n)] (n : ℕ) : IsProbabilityMeasure (life w ρ n) := life_prob_aux n

/-- Excess prediction loss of the memory at step `n`, on the data agent `ρ` really collects: the expected `log (true density / memory's density)`. -/
noncomputable def excess (w q : World A O) (ρ : Agent A O) (n : ℕ) : ℝ≥0∞ :=
  klDiv (life w ρ n ⊗ₘ (ρ n ⊗ₖ w n)) (life w ρ n ⊗ₘ (ρ n ⊗ₖ q n))

/-- The gap between the true life and the remembered life is the accumulated next-observation loss, exactly. -/
theorem life_kl [∀ n, IsMarkovKernel (w n)] [∀ n, IsMarkovKernel (q n)] [∀ n, IsMarkovKernel (ρ n)] (N : ℕ) :
    klDiv (life w ρ N) (life q ρ N) = ∑ n ∈ Finset.range N, excess w q ρ n := by
  induction N with
  | zero => rw [Finset.range_zero, Finset.sum_empty]; exact klDiv_self (life w ρ 0)
  | succ n ih => rw [Finset.sum_range_succ, ← ih]; exact klDiv_compProd_eq_add _ _ _ _

/-- MAIN. `ρq` is `δ`-optimal inside the memory's own world `q`. In the true world it loses to any agent `ρs` at most
`δ` plus, for each of the two agents, `√(2 · spread of the life's return · accumulated prediction loss)`. -/
theorem plan_in_memory [∀ n, IsMarkovKernel (w n)] [∀ n, IsMarkovKernel (q n)] {ρs ρq : Agent A O}
    [∀ n, IsMarkovKernel (ρs n)] [∀ n, IsMarkovKernel (ρq n)] {N : ℕ} {G : Hist A O N → ℝ} {cs cq : ℝ≥0} {δ : ℝ}
    (hs : Integrable G (life w ρs N)) (hq : Integrable G (life w ρq N))
    (hcs : HasSubgaussianMGF (fun h => G h - ∫ z, G z ∂life q ρs N) cs (life q ρs N))
    (hcq : HasSubgaussianMGF (fun h => G h - ∫ z, G z ∂life q ρq N) cq (life q ρq N))
    (hKs : ∑ n ∈ Finset.range N, excess w q ρs n ≠ ∞) (hKq : ∑ n ∈ Finset.range N, excess w q ρq n ≠ ∞)
    (hplan : ∫ h, G h ∂life q ρs N ≤ ∫ h, G h ∂life q ρq N + δ) :
    ∫ h, G h ∂life w ρs N - ∫ h, G h ∂life w ρq N ≤
      δ + √(2 * cs * (∑ n ∈ Finset.range N, excess w q ρs n).toReal) + √(2 * cq * (∑ n ∈ Finset.range N, excess w q ρq n).toReal) := by
  rw [← life_kl] at hKs hKq ⊢
  rw [← life_kl]
  have h1 := (abs_le.mp (mean_gap hKs hs hcs)).2
  have h2 := (abs_le.mp (mean_gap hKq hq hcq)).1
  linarith

end Budget
#print axioms Budget.life_kl
#print axioms Budget.plan_in_memory
