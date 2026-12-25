import BamdpPractice
open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
namespace Bamdp.Practice
variable {I : Type*} [Fintype I] [MeasurableSpace I] [MeasurableSingletonClass I]
theorem forecast_needed_told [Nonempty I] (h : ℕ) {ρ : ℝ} (h0 : 0 ≤ ρ) (hρ : ρ < Fintype.card I) :
    ∃ N : ℕ, ∀ {S : Type*} [MeasurableSpace S] {ν : Measure S} [IsProbabilityMeasure ν]
      (R : S → List (I → Fin (h + 1) → ℝ) → I) (_ : ∀ H, Measurable fun s => R s H),
    ∃ (j : I) (M : ℕ), 0 < M ∧ ∑ t ∈ Finset.range N, ripe j M j t ≤ M ∧
      ENNReal.ofReal (ρ * M) < ∫⁻ s, ENNReal.ofReal (lookLoss h (ripe j M) (R s) N) ∂ν := by
  set K : ℝ := (Fintype.card I : ℝ)
  have hK : 0 < K := by simp only [K]; exact_mod_cast Fintype.card_pos
  obtain ⟨B, hB⟩ := exists_nat_gt (Real.exp ((K + ρ * (1 + 2 * h)) / (K - ρ)))
  have hlog : (K + ρ * (1 + 2 * h)) / (K - ρ) < Real.log (B + 1) := by
    rw [Real.lt_log_iff_exp_lt (by positivity)]; linarith
  rw [div_lt_iff₀ (by linarith)] at hlog
  refine ⟨Fintype.card I * B, fun {S} _ {ν} _ R hR => ?_⟩
  by_contra hcon
  push Not at hcon
  set c : S → ℕ → I → ℕ := fun s t => (look h (fun _ _ => 1) (R s) t).1 with hc
  have hcm : ∀ t j, Measurable fun s => c s t j := by
    have h1 : ∀ t s, (look h (fun _ _ => 1) (R s) t).2 = List.replicate t fun _ _ => 1 := by
      intro t s; induction t with
      | zero => rfl
      | succ t ih => simp only [look, ih, List.replicate_succ]
    intro t j
    induction t with
    | zero => exact measurable_const
    | succ t ih =>
      have h2 : (fun s => c s (t + 1) j) = fun s => c s t j + if R s (List.replicate (t + 1) fun _ _ => 1) = j then 1 else 0 := by
        funext s; simp only [hc, look_step, pick, h1]
      rw [h2]; exact ih.add (Measurable.ite (hR _ (measurableSet_singleton j)) measurable_const measurable_const)
  set X : I → ℕ → S → ℝ := fun j m s => ∑ t ∈ Finset.range (Fintype.card I * B), if c s t j < m + 1 then (1 : ℝ) else 0
  have hXm : ∀ j m, Measurable (X j m) := fun j m => Finset.measurable_sum _ fun t _ =>
    Measurable.ite (measurableSet_lt (hcm t j) measurable_const) measurable_const measurable_const
  have hX0 : ∀ j m s, 0 ≤ X j m s := fun j m s => Finset.sum_nonneg fun t _ => by split_ifs <;> norm_num
  have hX : ∀ j m, ∫⁻ s, ENNReal.ofReal (X j m s) ∂ν ≤ ENNReal.ofReal (ρ * (m + 1 + h)) := by
    intro j m
    refine (lintegral_mono fun s => ENNReal.ofReal_le_ofReal (loss_ge (R := R s) (h := h) (j := j) (m + 1) _)).trans ?_
    simpa using hcon j (m + 1 + h) (by omega) (known_loss _)
  have h1 : ENNReal.ofReal (K ^ 2 * (Real.log (B + 1) - 1)) ≤
      ENNReal.ofReal (∑ _j : I, ∑ m ∈ Finset.range B, 1 / ((m : ℝ) + 1) ^ 2 * (ρ * (m + 1 + h))) := by
    calc _ = ∫⁻ _, ENNReal.ofReal (K ^ 2 * (Real.log (B + 1) - 1)) ∂ν := by simp
      _ ≤ ∫⁻ s, ENNReal.ofReal (∑ j : I, ∑ m ∈ Finset.range B, 1 / ((m : ℝ) + 1) ^ 2 * X j m s) ∂ν :=
          lintegral_mono fun s => ENNReal.ofReal_le_ofReal (spread (c s) (fun t => look_sum t) B)
      _ = ∑ j : I, ∑ m ∈ Finset.range B, ENNReal.ofReal (1 / ((m : ℝ) + 1) ^ 2) * ∫⁻ s, ENNReal.ofReal (X j m s) ∂ν := by
          have h2 : ∀ s, ENNReal.ofReal (∑ j : I, ∑ m ∈ Finset.range B, 1 / ((m : ℝ) + 1) ^ 2 * X j m s) =
              ∑ j : I, ∑ m ∈ Finset.range B, ENNReal.ofReal (1 / ((m : ℝ) + 1) ^ 2) * ENNReal.ofReal (X j m s) := by
            intro s
            rw [ENNReal.ofReal_sum_of_nonneg fun j _ => Finset.sum_nonneg fun m _ => mul_nonneg (by positivity) (hX0 _ _ _)]
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [ENNReal.ofReal_sum_of_nonneg fun m _ => mul_nonneg (by positivity) (hX0 _ _ _)]
            exact Finset.sum_congr rfl fun m _ => ENNReal.ofReal_mul (by positivity)
          simp_rw [h2]
          rw [lintegral_finsetSum _ fun j _ => Finset.measurable_sum _ fun m _ => (hXm j m).ennreal_ofReal.const_mul _]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [lintegral_finsetSum _ fun m _ => (hXm j m).ennreal_ofReal.const_mul _]
          exact Finset.sum_congr rfl fun m _ => lintegral_const_mul _ (hXm j m).ennreal_ofReal
      _ ≤ ∑ j : I, ∑ m ∈ Finset.range B, ENNReal.ofReal (1 / ((m : ℝ) + 1) ^ 2) * ENNReal.ofReal (ρ * (m + 1 + h)) := by
          gcongr with j _ m _; exact hX j m
      _ = _ := by
          rw [ENNReal.ofReal_sum_of_nonneg fun j _ => Finset.sum_nonneg fun m _ => by positivity]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [ENNReal.ofReal_sum_of_nonneg fun m _ => by positivity]
          exact Finset.sum_congr rfl fun m _ => (ENNReal.ofReal_mul (by positivity)).symm
  have h3 : ∀ B : ℕ, ∑ m ∈ Finset.range (B + 1), 1 / ((m : ℝ) + 1) ^ 2 * (ρ * (m + 1 + h)) ≤ ρ * (1 + Real.log (B + 1) + h * (2 - 1 / (B + 1))) := by
    intro B
    induction B with
    | zero => simp; nlinarith
    | succ B ih =>
      rw [Finset.sum_range_succ]; push_cast
      have h4 : 1 / ((B : ℝ) + 1 + 1) ≤ Real.log (B + 1 + 1) - Real.log (B + 1) := by
        have := Real.log_le_sub_one_of_pos (by positivity : (0 : ℝ) < (B + 1) / (B + 1 + 1))
        rw [Real.log_div (by positivity) (by positivity)] at this
        have h5 : ((B : ℝ) + 1) / (B + 1 + 1) - 1 = - (1 / (B + 1 + 1)) := by field_simp; ring
        linarith
      have h5 : 1 / ((B : ℝ) + 1 + 1) ^ 2 ≤ 1 / (B + 1) - 1 / (B + 1 + 1) := by
        rw [div_sub_div _ _ (by positivity) (by positivity), div_le_div_iff₀ (by positivity) (by positivity)]
        nlinarith [B.cast_nonneg (α := ℝ)]
      have h6 : 1 / ((B : ℝ) + 1 + 1) ^ 2 * (ρ * (B + 1 + 1 + h)) = ρ * (1 / (B + 1 + 1) + h * (1 / (B + 1 + 1) ^ 2)) := by
        field_simp
      have h7 := mul_le_mul_of_nonneg_left h5 (h.cast_nonneg (α := ℝ))
      have h8 := mul_le_mul_of_nonneg_left (add_le_add h4 h7) h0
      rw [h6]; nlinarith
  have h4 : 0 ≤ K * (ρ * (1 + Real.log (B + 1) + 2 * h)) := by have := Real.log_nonneg (by linarith [B.cast_nonneg (α := ℝ)] : (1 : ℝ) ≤ B + 1); positivity
  have h5 : K ^ 2 * (Real.log (B + 1) - 1) ≤ K * (ρ * (1 + Real.log (B + 1) + 2 * h)) := by
    have h6 := (ENNReal.ofReal_le_ofReal_iff (Finset.sum_nonneg fun j _ => Finset.sum_nonneg fun m _ => by positivity)).1 h1
    refine h6.trans ?_
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    refine mul_le_mul_of_nonneg_left (((Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono B.le_succ) fun m _ _ => by positivity).trans
      (h3 B)).trans (mul_le_mul_of_nonneg_left ?_ h0)) hK.le
    have : (0 : ℝ) ≤ h * (1 / (B + 1)) := by positivity
    linarith
  have h7 : K * (Real.log (B + 1) - 1) ≤ ρ * (1 + Real.log (B + 1) + 2 * h) := by
    refine le_of_mul_le_mul_left ?_ hK; linarith [h5, (by ring : K * (K * (Real.log (B + 1) - 1)) = K ^ 2 * (Real.log (B + 1) - 1))]
  nlinarith


end Bamdp.Practice
#print axioms Bamdp.Practice.forecast_needed_told
