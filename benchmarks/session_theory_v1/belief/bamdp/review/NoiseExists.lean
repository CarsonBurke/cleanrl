import BamdpLifeNoise
import Mathlib.Probability.Independence.InfinitePi

/-! Independent normal noise exists, so `noisy_instance` assumes nothing but bounds. Needs a Mathlib module that is not in the shared build: see `noise_exists.sh`. -/

open MeasureTheory ProbabilityTheory Matrix Finset
open scoped ENNReal
open Bamdp.Gaussian Bamdp.Frozen
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp.LifeList
variable {k Ω W : Type*} [Fintype k] [DecidableEq k] {v ℓ β : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ}

/-- **Such noise exists**: independent normal draws, `ω (t + 1)` in episode `t`, and what came before. -/
theorem noise_exists (hv : 0 < v) : ∃ (ℱ : Filtration ℕ (inferInstance : MeasurableSpace (ℕ → ℝ))) (Pr : Measure (ℕ → ℝ)), IsProbabilityMeasure Pr ∧ (∀ t, Measurable[ℱ (t + 1)] fun ω : ℕ → ℝ => ω (t + 1)) ∧
    (∀ t, @IndepFun (ℕ → ℝ) (ℕ → ℝ) ℝ _ (ℱ t) _ id (fun ω => ω (t + 1)) Pr) ∧ ∀ t, Pr.map (fun ω : ℕ → ℝ => ω (t + 1)) = volume.withDensity fun x => ENNReal.ofReal (Belief.normal 0 v x) := by
  let g : Measure ℝ := gaussianReal 0 v.toNNReal
  have : IsProbabilityMeasure g := by simp only [g]; infer_instance
  have hm : ∀ i, StronglyMeasurable fun ω : ℕ → ℝ => ω i := fun i => (measurable_pi_apply i).stronglyMeasurable
  have hi : iIndepFun (fun i (ω : ℕ → ℝ) => ω i) (Measure.infinitePi fun _ : ℕ => g) := iIndepFun_infinitePi (X := fun _ x => x) fun _ => measurable_id
  refine ⟨Filtration.natural (fun i ω => ω i) hm, Measure.infinitePi fun _ => g, inferInstance, fun t => ?_, fun t => ?_, fun t => ?_⟩
  · exact (comap_measurable _).mono (le_iSup₂_of_le (t + 1) le_rfl le_rfl) le_rfl
  · have h : Indep (⨆ j ∈ {j | j ≤ t}, MeasurableSpace.comap (fun ω : ℕ → ℝ => ω j) inferInstance) (⨆ j ∈ ({t + 1} : Set ℕ), MeasurableSpace.comap (fun ω : ℕ → ℝ => ω j) inferInstance) (Measure.infinitePi fun _ : ℕ => g) :=
      indep_iSup_of_disjoint (fun j => (hm j).measurable.comap_le) hi (by simp)
    rw [_root_.iSup_singleton] at h
    refine (IndepFun_iff_Indep (mβ := Filtration.natural (fun i (ω : ℕ → ℝ) => ω i) hm t) _ _ _).2 ?_
    rw [@MeasurableSpace.comap_id _ (Filtration.natural (fun i (ω : ℕ → ℝ) => ω i) hm t)]; exact h
  · rw [Measure.infinitePi_map_eval]
    simp only [g]
    rw [gaussianReal_of_var_ne_zero _ (Real.toNNReal_pos.2 hv).ne', gaussianPDF_def]
    congr 1; ext x; congr 1
    simp only [gaussianPDFReal, Belief.normal, Real.coe_toNNReal v hv.le]
    congr 2; field_simp

/-- **Nothing is assumed here but bounds.** Wants whose pay changes with time (`g t a ⬝ᵥ θ` in episode `t`), a world `θ`, noise `v`, a prior, `δ`: there are chances, a rule that knows its choices when it makes them, all hypotheses of `life` in each outcome, `Noisy`, and `Sure` with the `β` of the theorem but for chance `δ`. -/
theorem noisy_instance [Nonempty k] [Finite W] [Nonempty W] (hv : 0 < v) (hP : P0.PosDef) (g : ℕ → W → k → ℝ) (N : ℕ) {c L δ : ℝ} (hc : ∀ t a b, g t a ⬝ᵥ θ - g t b ⬝ᵥ θ ≤ c) (hL0 : 0 ≤ L) (hL : ∀ t a, g t a ⬝ᵥ g t a ≤ L) (hδ : 0 < δ)
    (hβ : √(Belief.energy P0 S0 θ + room v L N P0 + 2 * Real.log (1 / δ)) ≤ β) : ∃ (ℱ : Filtration ℕ (inferInstance : MeasurableSpace (ℕ → ℝ))) (Pr : Measure (ℕ → ℝ)), IsProbabilityMeasure Pr ∧ ∃ w : (ℕ → ℝ) → ℕ → W, (∀ t a, MeasurableSet[ℱ t] {ω | w ω t = a}) ∧
      let ψ : ℕ → W → k → ℝ := fun t a => plan (fun _ _ _ => ()) (fun t _ a => g t a) (N - t) t () a
      let φ : (ℕ → ℝ) → ℕ → k → ℝ := fun ω t => if t < N then g t (w ω t) else 0
      let y : (ℕ → ℝ) → ℕ → ℝ := fun ω t => φ ω t ⬝ᵥ θ + ω (t + 1)
      (∀ ω, Lived v ℓ β c 0 P0 θ N ψ (φ ω) (fun t a => ψ t a ⬝ᵥ θ) (w ω) (center v P0 S0 (φ ω) (y ω))) ∧ Noisy Pr ℱ v θ φ y ∧
      Pr {ω | ¬ Sure β (cov v P0 (φ ω)) (center v P0 S0 (φ ω) (y ω)) θ N} ≤ ENNReal.ofReal δ := by
  obtain ⟨ℱ, Pr, hPr, mu, ind, law⟩ := noise_exists hv
  let Φ : (ℕ → W) → ℕ → k → ℝ := fun h t => if t < N then g t (h t) else 0
  have cΦ : ∀ h h' t, (∀ u ≤ t, h u = h' u) → Φ h t = Φ h' t := fun h h' t e => by simp only [Φ, e t le_rfl]
  obtain ⟨w, mw, hw⟩ := rule_noisy (ℱ := ℱ) (β := β) (ℓ := ℓ) (S0 := S0) hv hP (fun _ _ t a => plan (fun _ _ _ => ()) (fun t (_ : Unit) a => g t a) (N - t) t () a) (fun _ => Φ) (fun ω h t => Φ h t ⬝ᵥ θ + ω (t + 1)) (fun _ _ _ _ _ => rfl) (fun _ => cΦ)
    (fun ω h h' t e => by simp only [cΦ h h' t e]) (fun _ _ _ => measurable_const) (fun _ _ => measurable_const) (fun h t => (mu t).const_add _)
  have mΦ : ∀ t, Measurable[ℱ t] fun ω => Φ (w ω) t := fun t => by
    let _ : MeasurableSpace (ℕ → ℝ) := ℱ t
    exact meas_course (n := t + 1) (F := fun _ h => Φ h t) (fun u hu a => ℱ.mono (Nat.lt_succ_iff.1 hu) _ (mw u a)) (fun _ => measurable_const) fun _ h h' e => cΦ h h' t fun u hu => e u (by omega)
  have hn : Noisy Pr ℱ v θ (fun ω => Φ (w ω)) fun ω t => Φ (w ω) t ⬝ᵥ θ + ω (t + 1) := noisy_of_indep (fun t => ℱ.le t) mΦ (fun t => (mu t).mono (ℱ.le _) le_rfl) ind law
  have hc0 : 0 ≤ c := by have := hc 0 (Classical.arbitrary W) (Classical.arbitrary W); linarith
  refine ⟨ℱ, Pr, hPr, w, mw, fun ω => ⟨hw ω, fun t a => (add_zero _).ge, fun t a => ?_, fun a => by simp only [Nat.sub_self, plan]⟩, hn, ?_⟩
  · by_cases ht : t < N
    · obtain ⟨r, hr⟩ : ∃ r, N - t = r + 1 := ⟨N - t - 1, by omega⟩
      have h1 : ∀ b, plan (fun _ _ _ => ()) (fun t (_ : Unit) a => g t a) (N - t) t () b = g t b + plan (fun _ _ _ => ()) (fun t (_ : Unit) a => g t a) (N - (t + 1)) (t + 1) () b := fun b => by rw [hr, show N - (t + 1) = r by omega]; rfl
      have e1 := h1 a; have e2 := h1 (w ω t)
      simp only [e1, e2, add_dotProduct, add_sub_cancel_right]; linarith [hc t a (w ω t)]
    · simp only [show N - t = 0 by omega, show N - (t + 1) = 0 by omega, plan, zero_dotProduct, sub_zero, zero_add]; exact hc0
  · refine le_trans (measure_mono fun ω hω => ?_) (sure_life (S0 := S0) (fun _ => le_rfl) mΦ (fun t => (mΦ t).mono (ℱ.mono t.le_succ) le_rfl)
      (fun t => (mΦ t).mono (ℱ.mono t.le_succ) le_rfl |> fun h => (by let _ : MeasurableSpace (ℕ → ℝ) := ℱ (t + 1); exact (meas_dot h measurable_const).add (mu t))) hv hP hn hδ N)
    by_contra hno
    simp only [Set.mem_ofPred_eq, not_exists, not_and, not_le] at hno
    have hΦ : ∀ t, Φ (w ω) t ⬝ᵥ Φ (w ω) t ≤ L := fun t => by
      simp only [Φ]; split_ifs
      · exact hL _ _
      · simpa using hL0
    refine hω fun s hs x => ?_
    have hC := cov_pos (φ := Φ (w ω)) hv hP s
    refine (off_le hC _ θ x).trans (mul_le_mul_of_nonneg_right (le_trans (Real.sqrt_le_sqrt ?_) hβ) (Real.sqrt_nonneg _))
    have r1 := bits hv hP (φ := Φ (w ω)) s
    have r2 := bits hv hP (φ := Φ (w ω)) N
    have r3 := sum_le_sum_of_subset_of_nonneg (range_mono hs) fun t _ _ => bit_nonneg (φ := Φ (w ω)) hv hP t
    have r4 := bits_le hv hP hL0 hΦ N
    linarith [hno s hs]
end Bamdp.LifeList

#print axioms Bamdp.LifeList.noise_exists
#print axioms Bamdp.LifeList.noisy_instance
