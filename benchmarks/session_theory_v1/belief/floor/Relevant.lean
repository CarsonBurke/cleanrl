import Tight

/-!
# Forgotten information is not the same thing as lost return

`plan_on_return`: only the error in the predicted law of the return matters, and it is at most the whole prediction loss.
`echo_forgets`, `echo_idle`, `echo_guess`, `echo_expert`: one world and one memory in which `log 2` of predictive information is forgotten.
For one return this costs nothing, for another it costs half of the range, and on the expert's own data it does not show at all.
-/

open MeasureTheory ProbabilityTheory InformationTheory Real Budget
open scoped ENNReal NNReal

namespace Floor
universe u

section Return
variable {A O : Type u} [MeasurableSpace A] [MeasurableSpace O]

/-- The error in the law of the return is at most the accumulated prediction loss. -/
theorem return_kl_le (w q : World A O) (ρ : Agent A O) [∀ n, IsMarkovKernel (w n)] [∀ n, IsMarkovKernel (q n)]
    [∀ n, IsMarkovKernel (ρ n)] {N : ℕ} {G : Hist A O N → ℝ} (hG : Measurable G) :
    klDiv ((life w ρ N).map G) ((life q ρ N).map G) ≤ ∑ n ∈ Finset.range N, excess w q ρ n :=
  (klDiv_map_le _ _ hG).trans_eq (life_kl N)

/-- `plan_in_memory` with the prediction loss replaced by the error in the law of the return alone. By `return_kl_le` this is
never a weaker bound, and it can be finite, or zero, when the prediction loss is infinite. -/
theorem plan_on_return {w q : World A O} {ρs ρq : Agent A O} [∀ n, IsMarkovKernel (w n)] [∀ n, IsMarkovKernel (q n)]
    [∀ n, IsMarkovKernel (ρs n)] [∀ n, IsMarkovKernel (ρq n)] {N : ℕ} {G : Hist A O N → ℝ} {cs cq : ℝ≥0} {δ : ℝ}
    (hG : Measurable G) (hs : Integrable G (life w ρs N)) (hq : Integrable G (life w ρq N))
    (hcs : HasSubgaussianMGF (fun h => G h - ∫ z, G z ∂life q ρs N) cs (life q ρs N))
    (hcq : HasSubgaussianMGF (fun h => G h - ∫ z, G z ∂life q ρq N) cq (life q ρq N))
    (hKs : klDiv ((life w ρs N).map G) ((life q ρs N).map G) ≠ ∞) (hKq : klDiv ((life w ρq N).map G) ((life q ρq N).map G) ≠ ∞)
    (hplan : ∫ h, G h ∂life q ρs N ≤ ∫ h, G h ∂life q ρq N + δ) :
    ∫ h, G h ∂life w ρs N - ∫ h, G h ∂life w ρq N ≤
      δ + √(2 * cs * (klDiv ((life w ρs N).map G) ((life q ρs N).map G)).toReal) +
        √(2 * cq * (klDiv ((life w ρq N).map G) ((life q ρq N).map G)).toReal) := by
  have key : ∀ (ρ : Agent A O) (c : ℝ≥0), (∀ n, IsMarkovKernel (ρ n)) → Integrable G (life w ρ N) →
      HasSubgaussianMGF (fun h => G h - ∫ z, G z ∂life q ρ N) c (life q ρ N) →
      klDiv ((life w ρ N).map G) ((life q ρ N).map G) ≠ ∞ →
      |∫ x, G x ∂life w ρ N - ∫ x, G x ∂life q ρ N| ≤ √(2 * c * (klDiv ((life w ρ N).map G) ((life q ρ N).map G)).toReal) := by
    intro ρ c _ hi hc hK
    have e : ∀ v : World A O, ∫ x, x ∂(life v ρ N).map G = ∫ h, G h ∂life v ρ N := fun v =>
      integral_map hG.aemeasurable measurable_id.aestronglyMeasurable
    have h := mean_gap hK (G := fun x => x) (c := c) ((integrable_map_measure measurable_id.aestronglyMeasurable hG.aemeasurable).mpr hi)
      (by
        rw [e]
        refine ⟨fun t => (integrable_map_measure (by fun_prop) hG.aemeasurable).mpr (hc.integrable_exp_mul t), fun t => ?_⟩
        rw [mgf, integral_map hG.aemeasurable (by fun_prop)]; exact hc.mgf_le t)
    rwa [e, e] at h
  have h1 := (abs_le.mp (key ρs cs inferInstance hs hcs hKs)).2
  have h2 := (abs_le.mp (key ρq cq inferInstance hq hcq hKq)).1
  linarith
end Return

/-- An agent that chooses from the memory alone. -/
noncomputable def memAgent {A O : Type u} [MeasurableSpace A] [MeasurableSpace O] {M : ℕ → Type u} [∀ n, MeasurableSpace (M n)]
    (mem : ∀ n, Hist A O n → M n) (hm : ∀ n, Measurable (mem n)) (σ : ∀ n, Kernel (M n) A) : Agent A O :=
  fun n => (σ n).comap (mem n) (hm n)

/-- First a fair coin; afterwards the observation says whether the action equals the previous observation. -/
noncomputable def echo : World Bool Bool
  | 0 => Kernel.const _ (coin (1 / 2))
  | _ + 1 => Kernel.deterministic (fun z => z.2 == z.1.2.2) (measurable_of_finite _)

/-- The memory that keeps nothing. -/
def blank (n : ℕ) (_ : Hist Bool Bool n) : PUnit.{1} := PUnit.unit
theorem blank_meas (n : ℕ) : Measurable (blank n) := measurable_const

/-- The agent that repeats the last observation. -/
noncomputable def expert : Agent Bool Bool
  | 0 => Kernel.const _ (Measure.dirac false)
  | _ + 1 => Kernel.deterministic (fun h => h.2.2) (measurable_of_finite _)

/-- Return 1: the first action. Return 2: whether the second action matched the first observation. -/
noncomputable def idle (h : Hist Bool Bool 2) : ℝ := if h.1.2.1 then 1 else 0
noncomputable def guess (h : Hist Bool Bool 2) : ℝ := if h.2.2 then 1 else 0

instance : ∀ n, IsMarkovKernel (echo n)
  | 0 => by unfold echo; infer_instance
  | _ + 1 => by unfold echo; infer_instance
instance : ∀ n, IsMarkovKernel (expert n)
  | 0 => by unfold expert; infer_instance
  | _ + 1 => by unfold expert; infer_instance
instance {σ : ∀ _ : ℕ, Kernel PUnit.{1} Bool} [∀ n, IsMarkovKernel (σ n)] (n : ℕ) :
    IsMarkovKernel (memAgent blank blank_meas σ n) := by unfold memAgent; infer_instance

variable {ρ : Agent Bool Bool} [∀ n, IsMarkovKernel (ρ n)]

/-- No memory-based model does better than what was forgotten, step by step. -/
theorem forgotten_le (w : World Bool Bool) [∀ n, IsMarkovKernel (w n)] (q : ∀ _ : ℕ, Kernel (PUnit.{1} × Bool) Bool)
    [∀ n, IsMarkovKernel (q n)] (n : ℕ) : forgotten w ρ blank n ≤ klDiv (data w ρ n ⊗ₘ w n) (data w ρ n ⊗ₘ lift blank blank_meas q n) :=
  le_self_add.trans_eq (loss_split (seen_meas blank_meas n) (q n)).symm

theorem lift_const (c : ℝ) (n : ℕ) : lift blank blank_meas (fun _ => Kernel.const _ (coin c)) n = Kernel.const _ (coin c) := rfl

/-- Relabelling an observation by whether it is the predicted one turns a deterministic answer into a constant. -/
theorem klDiv_answer {X : Type} [MeasurableSpace X] [Finite X] [MeasurableSingletonClass X] (P : Measure X) [IsProbabilityMeasure P]
    (g : X → Bool) : klDiv (P ⊗ₘ Kernel.deterministic g (measurable_of_finite g)) (P ⊗ₘ Kernel.const _ (coin (1 / 2))) =
      ENNReal.ofReal (log 2) := by
  have hf : Measurable fun z : X × Bool => (z.1, z.2 == g z.1) := measurable_of_finite _
  have e1 : (P ⊗ₘ Kernel.deterministic g (measurable_of_finite g)).map (fun z => (z.1, z.2 == g z.1)) =
      P ⊗ₘ Kernel.const _ (coin 1) := by
    refine Measure.ext_of_lintegral _ fun f hf' => ?_
    rw [lintegral_map hf' hf, Measure.lintegral_compProd (f := fun z : X × Bool => f (z.1, z.2 == g z.1)) (hf'.comp hf), Measure.lintegral_compProd hf']
    refine lintegral_congr fun x => ?_
    rw [Kernel.deterministic_apply, Kernel.const_apply, coin_eq zero_le_one le_rfl]; simp
  have e2 : (P ⊗ₘ Kernel.const _ (coin (1 / 2))).map (fun z => (z.1, z.2 == g z.1)) = P ⊗ₘ Kernel.const _ (coin (1 / 2)) := by
    refine Measure.ext_of_lintegral _ fun f hf' => ?_
    rw [lintegral_map hf' hf, Measure.lintegral_compProd (f := fun z : X × Bool => f (z.1, z.2 == g z.1)) (hf'.comp hf), Measure.lintegral_compProd hf']
    refine lintegral_congr fun x => ?_
    rw [Kernel.const_apply, coin_eq (by norm_num) (by norm_num)]
    simp only [lintegral_add_measure, lintegral_smul_measure, lintegral_dirac, smul_eq_mul]
    generalize g x = y
    cases y <;> norm_num [add_comm]
  have k := klDiv_coin (p := 1) (r := 1 / 2) zero_le_one le_rfl (by norm_num) (by norm_num)
  rw [← klDiv_map_of_leftInverse hf hf (fun z => by rcases z with ⟨x, o⟩; cases o <;> cases g x <;> simp), e1, e2,
    Measure.compProd_const, Measure.compProd_const, ← klDiv_map_of_leftInverse measurable_swap measurable_swap Prod.swap_swap,
    Measure.prod_swap, Measure.prod_swap, ← Measure.compProd_const, ← Measure.compProd_const, klDiv_compProd_left,
    ← ENNReal.ofReal_toReal k.1, k.2]
  norm_num

theorem lintegral_first_obs (φ : Bool → ℝ≥0∞) : ∫⁻ h, φ h.2.2 ∂life echo ρ 1 = ∫⁻ o, φ o ∂coin (1 / 2) := by
  refine (Measure.lintegral_compProd (μ := life echo ρ 0) (κ := ρ 0 ⊗ₖ echo 0) (f := fun h => φ h.2.2) (measurable_of_finite _)).trans ?_
  have : ∀ h, ∫⁻ z, φ z.2 ∂(ρ 0 ⊗ₖ echo 0) h = ∫⁻ o, φ o ∂coin (1 / 2) := fun h => by
    rw [Kernel.lintegral_compProd _ _ _ (measurable_of_finite _)]
    simp only [echo, Kernel.const_apply]
    rw [lintegral_const, measure_univ, mul_one]
  simp [this]

/-- For every agent that uses the blank memory, the two-step life forgets exactly `log 2`. -/
theorem echo_forgets (σ : ∀ _ : ℕ, Kernel PUnit.{1} Bool) [∀ n, IsMarkovKernel (σ n)] :
    ∑ n ∈ Finset.range 2, forgotten echo (memAgent blank blank_meas σ) blank n = ENNReal.ofReal (log 2) := by
  set ρ := memAgent blank blank_meas σ
  have z0 : forgotten echo ρ blank 0 = 0 := by
    refine le_antisymm ((forgotten_le echo (fun _ => Kernel.const _ (coin (1 / 2))) 0).trans_eq ?_) zero_le
    rw [lift_const]; exact klDiv_self _
  have hs := loss_split (P := data echo ρ 1) (κ := echo 1) (seen_meas blank_meas 1) (Kernel.const _ (coin (1 / 2)))
  have hm : (data echo ρ 1).map (seen blank 1) ⊗ₘ best (data echo ρ 1) (echo 1) (seen blank 1) =
      (data echo ρ 1).map (seen blank 1) ⊗ₘ Kernel.const _ (coin (1 / 2)) := by
    rw [← map_eq_best (seen_meas blank_meas 1)]
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    rw [lintegral_map hf (by have := seen_meas blank_meas 1; fun_prop), Measure.lintegral_compProd (measurable_of_finite _),
      Measure.lintegral_compProd hf, lintegral_map (measurable_of_finite _) (seen_meas blank_meas 1), data,
      Measure.lintegral_compProd (measurable_of_finite _), Measure.lintegral_compProd (measurable_of_finite _)]
    have l : ∀ h, ∫⁻ a, ∫⁻ o, f (seen blank 1 (h, a), o) ∂echo 1 (h, a) ∂ρ 1 h =
        (fun x => ∫⁻ a, f ((PUnit.unit, a), a == x) ∂σ 1 PUnit.unit) h.2.2 := fun h => by
      simp only [echo, Kernel.deterministic_apply, lintegral_dirac]; rfl
    have r : ∀ h, ∫⁻ a, ∫⁻ o, f (seen blank 1 (h, a), o) ∂Kernel.const _ (coin (1 / 2)) (seen blank 1 (h, a)) ∂ρ 1 h =
        ∫⁻ a, ∫⁻ o, f ((PUnit.unit, a), o) ∂coin (1 / 2) ∂σ 1 PUnit.unit := fun h => rfl
    simp only [l, r]
    rw [lintegral_first_obs (fun x => ∫⁻ a, f ((PUnit.unit, a), a == x) ∂σ 1 PUnit.unit), lintegral_const, measure_univ, mul_one,
      coin_eq (by norm_num) (by norm_num)]
    simp only [lintegral_add_measure, lintegral_smul_measure, lintegral_dirac, smul_eq_mul]
    rw [← lintegral_const_mul _ (measurable_of_finite _), ← lintegral_const_mul _ (measurable_of_finite _),
      ← lintegral_add_left (measurable_of_finite _)]
    refine lintegral_congr fun a => ?_
    cases a <;> norm_num [add_comm]
  rw [hm, klDiv_self, add_zero] at hs
  rw [Finset.sum_range_succ, Finset.sum_range_one, z0, zero_add, forgotten, ← hs]
  exact klDiv_answer (data echo ρ 1) fun z => z.2 == z.1.2.2

/-- On the data of the expert, who does see the past, the same memory looks perfect: the expert's action gives away what the
memory dropped, so nothing is forgotten given memory and action. -/
theorem echo_expert : ∑ n ∈ Finset.range 2, forgotten echo expert blank n = 0 := by
  have z0 : forgotten echo expert blank 0 = 0 := by
    refine le_antisymm ((forgotten_le echo (fun _ => Kernel.const _ (coin (1 / 2))) 0).trans_eq ?_) zero_le
    rw [lift_const]; exact klDiv_self _
  have z1 : forgotten echo expert blank 1 = 0 := by
    refine le_antisymm ((forgotten_le echo (fun _ => Kernel.const _ (coin 1)) 1).trans_eq ?_) zero_le
    rw [lift_const, Measure.compProd_congr (κ := echo 1) (η := Kernel.const _ (coin 1)), klDiv_self]
    refine Measure.ae_compProd_of_ae_ae (Set.toFinite _).measurableSet (.of_forall fun h => ?_)
    simp only [expert, Kernel.deterministic_apply, ae_dirac_eq, Filter.eventually_pure]
    simp [echo, Kernel.deterministic_apply, coin_eq zero_le_one le_rfl]
  rw [Finset.sum_range_succ, Finset.sum_range_one, z0, z1, add_zero]

/-- The empty history. -/
def start : Hist Bool Bool 0 := PUnit.unit

theorem prob_const {α : Type*} [MeasurableSpace α] (m : Measure α) [IsProbabilityMeasure m] (c : ℝ) : ∫ _, c ∂m = c := by simp

/-- The first step of life, as an iterated average. -/
theorem integral_first_step (w : World Bool Bool) [∀ n, IsMarkovKernel (w n)] (f : Bool × Bool → ℝ) :
    ∫ h, f h.2 ∂life w ρ 1 = ∫ a, ∫ o, f (a, o) ∂w 0 (start, a) ∂ρ 0 start := by
  refine (Measure.integral_compProd (μ := life w ρ 0) (κ := ρ 0 ⊗ₖ w 0) (f := fun h => f h.2) .of_finite).trans ?_
  refine (integral_dirac _ start).trans (ProbabilityTheory.integral_compProd (κ := ρ 0) (η := w 0) (f := f) .of_finite)

theorem mean_idle (w : World Bool Bool) [∀ n, IsMarkovKernel (w n)] :
    ∫ h, idle h ∂life w ρ 2 = ∫ a, (if a then 1 else 0) ∂ρ 0 start := by
  refine (Measure.integral_compProd (μ := life w ρ 1) (κ := ρ 1 ⊗ₖ w 1) (f := idle) .of_finite).trans ?_
  have e : ∀ h : Hist Bool Bool 1, ∫ z, idle (h, z) ∂(ρ 1 ⊗ₖ w 1) h = if h.2.1 then 1 else 0 := fun h => by
    exact prob_const ((ρ 1 ⊗ₖ w 1) h) (if h.2.1 then 1 else 0)
  simp only [e]
  rw [integral_first_step w (fun z => if z.1 then 1 else 0)]
  exact integral_congr_ae (.of_forall fun a => prob_const (w 0 (start, a)) (if a then 1 else 0))

/-- For the return `idle` the forgotten bit is free: whatever model is used, even a wrong one, the agent that is best in the
model is best in truth. The return does depend on the agent; it just does not depend on what was forgotten. -/
theorem echo_idle (q : World Bool Bool) [∀ n, IsMarkovKernel (q n)] {ρs ρq : Agent Bool Bool} [∀ n, IsMarkovKernel (ρs n)]
    [∀ n, IsMarkovKernel (ρq n)] (hplan : ∫ h, idle h ∂life q ρs 2 ≤ ∫ h, idle h ∂life q ρq 2) :
    ∫ h, idle h ∂life echo ρs 2 ≤ ∫ h, idle h ∂life echo ρq 2 := by
  rwa [mean_idle, mean_idle, ← mean_idle (ρ := ρs) q, ← mean_idle (ρ := ρq) q]

theorem mean_guess : ∫ h, guess h ∂life echo ρ 2 = ∫ h, ∫ a, (if a == h.2.2 then 1 else 0) ∂ρ 1 h ∂life echo ρ 1 := by
  refine (Measure.integral_compProd (μ := life echo ρ 1) (κ := ρ 1 ⊗ₖ echo 1) (f := guess) .of_finite).trans ?_
  refine integral_congr_ae (.of_forall fun h => ?_)
  dsimp only
  rw [ProbabilityTheory.integral_compProd .of_finite]
  simp [echo, guess, Kernel.deterministic_apply]

/-- For the return `guess` the same forgotten bit costs half the range: the expert gets `1`, every agent using the memory `1/2`. -/
theorem echo_guess : ∫ h, guess h ∂life echo expert 2 = 1 ∧
    ∀ σ : ∀ _ : ℕ, Kernel PUnit.{1} Bool, (∀ n, IsMarkovKernel (σ n)) →
      ∫ h, guess h ∂life echo (memAgent blank blank_meas σ) 2 = 1 / 2 := by
  constructor
  · rw [mean_guess]; simp [expert, Kernel.deterministic_apply]
  · intro σ _
    rw [mean_guess]
    refine (integral_first_step echo (fun z => ∫ a, (if a == z.2 then (1 : ℝ) else 0) ∂σ 1 PUnit.unit)).trans ?_
    have e : ∀ z, ∫ o, ∫ a, (if a == o then (1 : ℝ) else 0) ∂σ 1 PUnit.unit ∂echo 0 z = 1 / 2 := fun z => by
      rw [echo, Kernel.const_apply, integral_coin (by norm_num) (by norm_num), ← integral_const_mul, ← integral_const_mul,
        ← integral_add .of_finite .of_finite]
      refine (integral_congr_ae (g := fun _ => 1 / 2) (.of_forall fun a => ?_)).trans (prob_const _ _)
      cases a <;> norm_num
    simp only [e]
    exact prob_const (memAgent blank blank_meas σ 0 start) _

end Floor
#print axioms Floor.return_kl_le
#print axioms Floor.plan_on_return
#print axioms Floor.echo_forgets
#print axioms Floor.echo_expert
#print axioms Floor.echo_idle
#print axioms Floor.echo_guess
