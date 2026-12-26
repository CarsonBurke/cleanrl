import BamdpOneLifeNoise
import Mathlib.Probability.Independence.InfinitePi

/-! A class of worlds for `learns_all` with nothing left to assume, and what learning is worth in it. Needs a Mathlib module that is not in the shared build: compile as `NoiseExists.lean`. -/

open MeasureTheory ProbabilityTheory Matrix Finset
open scoped ENNReal
open Bamdp.Gaussian Bamdp.Frozen Bamdp.LifeList Bamdp.Practice Bamdp.Practice.Course Bamdp.Practice.Begin
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
open Filter Topology
namespace Bamdp.OneLife
variable {k W : Type*} [Fintype k] [DecidableEq k] [Fintype W] [Nonempty W] {ρ : W → ℕ → ℝ} {q : W → k → ℝ} {θ : k → ℝ}

/-- One draw for each episode of practice: independent, even on `[0, 1]`. -/
noncomputable def lots : Measure (ℕ → ℝ) := Measure.infinitePi fun _ : ℕ => volume.restrict (Set.Icc (0 : ℝ) 1)

instance : IsProbabilityMeasure (volume.restrict (Set.Icc (0 : ℝ) 1)) := ⟨by simp⟩
instance : IsProbabilityMeasure lots := by unfold lots; infer_instance

lemma draw_meas (i : ℕ) : StronglyMeasurable fun ω : ℕ → ℝ => ω i := (measurable_pi_apply i).stronglyMeasurable

/-- What is known after `n` episodes of practice. -/
noncomputable def drawn : Filtration ℕ (inferInstance : MeasurableSpace (ℕ → ℝ)) := Filtration.natural (fun i ω => ω i) draw_meas

/-- A want pays 1 or nothing, 1 with the chance its features say. -/
noncomputable def coin (ρ : W → ℕ → ℝ) (q : W → k → ℝ) (θ : k → ℝ) (ω : ℕ → ℝ) (l : List W) (a : W) : ℝ := if ω (l.length + 1) ≤ ripe ρ q l a ⬝ᵥ θ then 1 else 0

/-- **Coins make a world**, whatever the features and `θ`, if the chances are chances. -/
theorem coin_world (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (hq : ∀ a, 0 ≤ q a ⬝ᵥ θ ∧ q a ⬝ᵥ θ ≤ 1) : World lots drawn ρ q 1 θ (coin ρ q θ) := by
  have hr : ∀ l a, 0 ≤ ripe ρ q l a ⬝ᵥ θ ∧ ripe ρ q l a ⬝ᵥ θ ≤ 1 := fun l a => by
    rw [ripe, smul_dotProduct, smul_eq_mul]
    exact ⟨mul_nonneg (hρ _ _).1 (hq a).1, (mul_le_of_le_one_left (hq a).1 (hρ _ _).2).trans (hq a).2⟩
  have md : ∀ i, Measurable[drawn i] fun ω : ℕ → ℝ => ω i := fun i => (comap_measurable _).mono (le_iSup₂_of_le i le_rfl le_rfl) le_rfl
  refine ⟨fun l a => ?_, fun ω l a => ?_, fun l a F mF => ?_⟩
  · let _ : MeasurableSpace (ℕ → ℝ) := drawn (l.length + 1)
    exact Measurable.ite (md _ measurableSet_Iic) measurable_const measurable_const
  · unfold coin; split_ifs <;> norm_num
  · have hi : iIndepFun (fun i (ω : ℕ → ℝ) => ω i) lots := iIndepFun_infinitePi (X := fun _ x => x) fun _ => measurable_id
    have h : Indep (⨆ j ∈ {j | j ≤ l.length}, MeasurableSpace.comap (fun ω : ℕ → ℝ => ω j) inferInstance) (⨆ j ∈ ({l.length + 1} : Set ℕ), MeasurableSpace.comap (fun ω : ℕ → ℝ => ω j) inferInstance) lots :=
      indep_iSup_of_disjoint (fun j => (draw_meas j).measurable.comap_le) hi (by simp)
    rw [_root_.iSup_singleton] at h
    set c := ripe ρ q l a ⬝ᵥ θ with hc
    have hcoin : (fun ω => ENNReal.ofReal (coin ρ q θ ω l a)) = fun ω => (Set.Iic c).indicator (fun _ => (1 : ℝ≥0∞)) (ω (l.length + 1)) := by
      ext ω; unfold coin; rw [← hc, Set.indicator_apply]; simp only [Set.mem_Iic]; split_ifs <;> simp
    have mg : Measurable[MeasurableSpace.comap (fun ω : ℕ → ℝ => ω (l.length + 1)) inferInstance] fun ω : ℕ → ℝ => (Set.Iic c).indicator (fun _ => (1 : ℝ≥0∞)) (ω (l.length + 1)) :=
      (measurable_const.indicator measurableSet_Iic).comp (comap_measurable _)
    have e1 := lintegral_mul_eq_lintegral_mul_lintegral_of_independent_measurableSpace (drawn.le l.length) (draw_meas (l.length + 1)).measurable.comap_le h mF mg
    have e2 : ∫⁻ ω, (Set.Iic c).indicator (fun _ => (1 : ℝ≥0∞)) (ω (l.length + 1)) ∂lots = ENNReal.ofReal c := by
      have := lintegral_map (μ := lots) (f := (Set.Iic c).indicator fun _ => (1 : ℝ≥0∞)) (measurable_const.indicator measurableSet_Iic) (measurable_pi_apply (l.length + 1))
      rw [← this, lots, Measure.infinitePi_map_eval, lintegral_indicator_const measurableSet_Iic, one_mul, Measure.restrict_apply measurableSet_Iic, show Set.Iic c ∩ Set.Icc 0 1 = Set.Icc 0 c by
        ext x; simp only [Set.mem_inter_iff, Set.mem_Iic, Set.mem_Icc]; constructor
        · exact fun h => ⟨h.2.1, h.1⟩
        · exact fun h => ⟨h.2, h.1, h.2.trans (hr l a).2⟩, Real.volume_Icc, sub_zero]
    have e3 : ∫⁻ ω, F ω * ENNReal.ofReal (coin ρ q θ ω l a) ∂lots = ∫⁻ ω, F ω * (Set.Iic c).indicator (fun _ => (1 : ℝ≥0∞)) (ω (l.length + 1)) ∂lots := by
      refine lintegral_congr fun ω => ?_
      rw [← congrFun hcoin ω]
    rw [e3, lintegral_mul_const' _ _ ENNReal.ofReal_ne_top, ← e2]; exact e1

section Class
variable {b K : ℕ} {skill : ℕ → W} {e α : ℝ} {N : ℕ}

/-- Every want has a chance of its own: its features say which want it is, and nothing carries over. -/
noncomputable def own (a : W) : W → ℝ := Pi.single a 1

/-- How sure the memory asks to be in a life of `N` episodes, with a prior of width 1 for each want. -/
noncomputable def sureness (W : Type*) [Fintype W] (N : ℕ) : ℝ := √(Fintype.card W + room (1 ^ 2) 1 N (1 : Matrix W W ℝ) + 2 * Real.log N)

/-- The agent's choice of want: one function of what was practised and paid. -/
noncomputable def chooser (ρ : W → ℕ → ℝ) (N : ℕ) : List (W × ℝ) → W := learner (1 ^ 2) 1 (sureness W N) 1 0 (fun _ => own) (ripe ρ own)

/-- What the agent makes in the mean in the world where want `a` pays 1 with chance `θ a` in the end. The earner pays `e` each time. -/
noncomputable def ours (ρ : W → ℕ → ℝ) (e α : ℝ) (b K : ℕ) (skill : ℕ → W) (N : ℕ) (θ : W → ℝ) : ℝ≥0∞ := ∫⁻ ω, ENNReal.ofReal (agent (fun _ => e) N α 0 1 b K skill (chooser ρ N) (coin ρ own θ ω) (fun _ => 0) N).got ∂lots

/-- **Every prior over chances.** Finitely many wants, each pays 1 or nothing, with any chances `θ a` in the end and any known way to ripen; an earner that pays `e`. From some `N0` on, whatever the prior `μ` over the chances: no agent, Bayes-optimal or told `θ`, makes more in the mean than `1 + α` times the one agent, plus 2. Nothing else is assumed. -/
theorem every_prior (he : 0 < e) (he1 : e ≤ 1) (hα : 0 < α) (hb : 1 + α < α * b) (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (hρ1 : ∀ a, Tendsto (ρ a) atTop (𝓝 1)) :
    ∃ N0 : ℕ, ∀ N ≥ N0, ∀ {Θ : Type*} [MeasurableSpace Θ] (μ : Measure Θ) [IsProbabilityMeasure μ] (θ : Θ → W → ℝ), (∀ x a, 0 ≤ θ x a ∧ θ x a ≤ 1) → ∀ (d : Θ → (ℕ → ℝ) → ℕ → Act W) (u : Θ → (ℕ → ℝ) → ℕ → ℝ), (∀ x, Causal drawn (d x)) → (∀ x t, Measurable fun ω => u x ω t) → (∀ x ω t, ∃ a, u x ω t ≤ θ x a) →
      ∫⁻ x, value lots (fun _ => e) (coin ρ own (θ x)) (u x) (d x) N ∂μ ≤ ENNReal.ofReal (1 + α) * ∫⁻ x, ours ρ e α b K skill N (θ x) ∂μ + 2 := by
  have h1 : ∀ (a : W) (x : W → ℝ), own a ⬝ᵥ x = x a := fun a x => by rw [own, single_dotProduct, one_mul]
  have h2 : ∀ a : W, own a ⬝ᵥ own a = 1 := fun a => by rw [h1, own, Pi.single_eq_same]
  obtain ⟨N0, h⟩ := learns_all (W := W) (k := W) (P0 := 1) (S0 := 0) (q := own) (ρ := ρ) (X := 1) (Λ := 1) (ℓ := 1) (b := b) (K := K) (skill := skill) (E := Fintype.card W) he hα hb one_pos he1 PosDef.one one_pos hρ hρ1 (fun a => by rw [one_mulVec, h2]) (fun a => (h2 a).le)
  refine ⟨N0, fun N hN Θ _ μ _ θ hθ d u hd mu hu => ?_⟩
  have hm : ∀ x a, θ x a ≤ univ.sup' univ_nonempty (θ x) := fun x a => le_sup' (θ x) (mem_univ a)
  have := h N hN (μ := μ) (Pr := fun _ => lots) (ℱ := fun _ => drawn) (θ := θ) (m := fun x => univ.sup' univ_nonempty (θ x)) (z := fun _ _ _ => 0) (u := u) (d := d) (fun x => coin_world hρ fun a => by rw [h1]; exact hθ x a) (fun x a => by rw [h1]; exact ⟨(hθ x a).1, hm x a⟩)
    (fun x => by obtain ⟨a, -, ha⟩ := exists_mem_eq_sup' univ_nonempty (θ x); exact ⟨a, by rw [h1, ha]⟩) (fun x => sup'_le _ _ fun a _ => (hθ x a).2)
    (fun x => by
      rw [Belief.energy, inv_one, one_mulVec, sub_zero]
      refine (sum_le_card_nsmul univ _ 1 fun a _ => ?_).trans (by simp)
      exact (mul_le_of_le_one_left (hθ x a).1 (hθ x a).2).trans (hθ x a).2) (fun _ _ _ => le_rfl) hd mu (fun x ω t => (hu x ω t).elim fun a h => h.trans (hm x a))
  refine this.trans_eq ?_
  simp [ours, chooser, sureness]

/-! What learning is worth: one want of `K` is good, and nothing says which. -/

/-- The world in which want `x` is the good one. -/
noncomputable def good (x : W) : W → ℝ := own x

lemma good_le (x a : W) : 0 ≤ good x a ∧ good x a ≤ 1 := by
  unfold good own; rw [Pi.single_apply]; split_ifs <;> norm_num

lemma coin_mean (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (x : W) (l : List W) (a : W) : ∫⁻ ω, ENNReal.ofReal (coin ρ own (good x) ω l a) ∂lots = ENNReal.ofReal (ρ a (l.count a) * good x a) := by
  have h1 : ∀ a : W, own a ⬝ᵥ good x = good x a := fun a => by rw [own, single_dotProduct, one_mul]
  have := (coin_world (θ := good x) (q := own) hρ fun a => by rw [h1]; exact good_le x a).mean l a (fun _ => 1) (by let _ : MeasurableSpace (ℕ → ℝ) := drawn l.length; exact measurable_const)
  simpa [ripe, smul_dotProduct, h1] using this

lemma coin_meas (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (x : W) (l : List W) (a : W) : Measurable fun ω => coin ρ own (good x) ω l a := by
  have h1 : ∀ a : W, own a ⬝ᵥ good x = good x a := fun a => by rw [own, single_dotProduct, one_mul]
  exact ((coin_world (θ := good x) (q := own) hρ fun a => by rw [h1]; exact good_le x a).known l a).mono (drawn.le _) le_rfl

lemma fixed_causal (d : ℕ → Act W) : Causal drawn fun _ : ℕ → ℝ => d := fun t L c => by
  let _ : MeasurableSpace (ℕ → ℝ) := drawn L.length
  exact MeasurableSet.const _

/-- **Who does not learn makes at most the larger of `e` and one in `K`** an episode: any fixed plan `d` that earns or practises, averaged over which want is good. -/
theorem blind (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (d : ℕ → Act W) (hd : ∀ t, d t ≠ some none) :
    ∑ x : W, value lots (fun _ => e) (coin ρ own (good x)) (fun _ _ => 0) (fun _ => d) N ≤ ENNReal.ofReal (N * max (Fintype.card W * e) 1) := by
  have h1 : ∀ x : W, value lots (fun _ => e) (coin ρ own (good x)) (fun _ _ => 0) (fun _ => d) N = ∑ t ∈ range N, ∫⁻ ω, ENNReal.ofReal (makes (fun _ => e) (coin ρ own (good x) ω) (fun _ => 0) d t) ∂lots := fun x => by
    rw [value, lintegral_finsetSum _ fun t _ => (causal_makes (fixed_causal d) (coin_meas hρ x) (fun _ => measurable_const) t).ennreal_ofReal]
  simp_rw [h1]
  rw [sum_comm]
  have h2 : ∀ t ∈ range N, ∑ x : W, ∫⁻ ω, ENNReal.ofReal (makes (fun _ => e) (coin ρ own (good x) ω) (fun _ => 0) d t) ∂lots ≤ ENNReal.ofReal (max (Fintype.card W * e) 1) := fun t _ => by
    unfold makes
    rcases h : d t with _ | _ | a
    · simp only [lintegral_const, measure_univ, mul_one, sum_const, card_univ, nsmul_eq_mul]
      rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
      exact ENNReal.ofReal_le_ofReal (le_max_left _ _)
    · exact absurd h (hd t)
    · simp only [coin_mean hρ]
      rw [← ENNReal.ofReal_sum_of_nonneg fun x _ => mul_nonneg (hρ _ _).1 (good_le x a).1, ← mul_sum]
      refine ENNReal.ofReal_le_ofReal (le_trans ?_ (le_max_right _ _))
      have : ∑ x : W, good x a = 1 := by simp [good, own, Pi.single_apply]
      rw [this, mul_one]; exact (hρ _ _).2
  refine (sum_le_sum h2).trans_eq ?_
  rw [sum_const, card_range, nsmul_eq_mul, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]

/-- Told which want is good, one makes what that want pays as it ripens. -/
lemma told (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (x : W) : value lots (fun _ => e) (coin ρ own (good x)) (fun _ _ => 0) (fun _ _ => some (some x)) N = ENNReal.ofReal (∑ t ∈ range N, ρ x t) := by
  have hp : ∀ t, past (fun _ : ℕ => (some (some x) : Act W)) t = List.replicate t x := fun t => by
    induction t with
    | zero => rfl
    | succ t ih => rw [past, ih, List.replicate_succ]
  rw [value, lintegral_finsetSum _ fun t _ => (causal_makes (fixed_causal _) (coin_meas hρ x) (fun _ => measurable_const) t).ennreal_ofReal, ENNReal.ofReal_sum_of_nonneg fun t _ => (hρ _ _).1]
  refine sum_congr rfl fun t _ => ?_
  simp only [makes, hp]
  rw [coin_mean hρ, List.count_replicate_self, good, own, Pi.single_eq_same, mul_one]

/-- **What the one agent makes there**: summed over the `K` worlds, all that being told would make, but for `1 + α` and two episodes each. With `blind`: it learns, if `(1 + α) max e (1 / K) < 1`. -/
theorem learns (he : 0 < e) (he1 : e ≤ 1) (hα : 0 < α) (hb : 1 + α < α * b) (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (hρ1 : ∀ a, Tendsto (ρ a) atTop (𝓝 1)) :
    ∃ N0 : ℕ, ∀ N ≥ N0, ∀ x : W, ENNReal.ofReal (∑ t ∈ range N, ρ x t) ≤ ENNReal.ofReal (1 + α) * ours ρ e α b K skill N (good x) + 2 := by
  obtain ⟨N0, h⟩ := every_prior (b := b) (K := K) (skill := skill) he he1 hα hb hρ hρ1
  refine ⟨N0, fun N hN x => ?_⟩
  have := h N hN (Measure.dirac ()) (fun _ => good x) (fun _ => good_le x) (fun _ _ _ => some (some x)) (fun _ _ _ => 0) (fun _ => fixed_causal _) (fun _ _ => measurable_const) fun _ _ _ => ⟨x, (good_le x x).1⟩
  simpa [told hρ x] using this
end Class
end Bamdp.OneLife

#print axioms Bamdp.OneLife.every_prior
#print axioms Bamdp.OneLife.blind
#print axioms Bamdp.OneLife.learns
#print axioms Bamdp.OneLife.bayes_near
#print axioms Bamdp.OneLife.learns_all
