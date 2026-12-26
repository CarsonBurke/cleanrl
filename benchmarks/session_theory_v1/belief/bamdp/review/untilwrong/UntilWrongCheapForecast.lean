import BamdpCheapForecast

/-!
# A reading of `BamdpCheapForecast`

The theorems hold, and `World` can be met with noise that is no nought (`coin_world`, `coin_bound`): one coin, seen at the first step.
-/

open Matrix Finset MeasureTheory ProbabilityTheory
namespace Bamdp.CheapForecast
namespace Checks

noncomputable def coin : Measure Bool := (2 : ENNReal)⁻¹ • (Measure.dirac true + Measure.dirac false)
instance : IsProbabilityMeasure coin := ⟨by simp [coin, ENNReal.inv_two_add_inv_two]⟩

lemma coin_mean (f : Bool → ℝ) : ∫ b, f b ∂coin = (f true + f false) / 2 := by
  rw [coin, integral_smul_measure, integral_add_measure (.of_finite) (.of_finite), integral_dirac, integral_dirac]; simp; ring

/-- Nothing is known at first, and then all. -/
def after : Filtration ℕ (⊤ : MeasurableSpace Bool) where
  seq n := if n = 0 then ⊥ else ⊤
  mono' i j h := by
    by_cases hi : i = 0
    · simp [hi]
    · have : j ≠ 0 := by omega
      simp [hi, this]
  le' _ := le_top

def side (b : Bool) : ℝ := if b then 1 else -1
def ns (t : ℕ) (b : Bool) (_ : Unit) : ℝ := if t = 0 then side b else 0

theorem coin_world : World (k := Unit) (ι := Unit) coin after 1 (fun _ _ _ => 1) (fun _ _ _ => 0) ns 0 1 where
  feature _ := stronglyMeasurable_const
  short _ _ := by simp [dotProduct]
  misfit _ _ := stronglyMeasurable_const
  small _ _ := by simp
  noise t _ := by
    have : (after (t / 1 + 1) : MeasurableSpace Bool) = ⊤ := by simp [after]
    rw [this]; exact Measurable.stronglyMeasurable (fun _ _ => trivial)
  square _ _ := .of_discrete
  fair t a := by
    rcases t with _ | t
    · have : (after (0 / 1) : MeasurableSpace Bool) = ⊥ := by simp [after]
      rw [this, condExp_bot]; refine .of_forall fun _ => ?_
      simp [ns, coin_mean, side]
    · simp only [ns, Nat.succ_ne_zero, ite_false]; exact condExp_zero.eventuallyEq
  width t a := by
    rcases t with _ | t
    · have : (after (0 / 1) : MeasurableSpace Bool) = ⊥ := by simp [after]
      rw [this, condExp_bot]; refine .of_forall fun _ => ?_
      simp [ns, side]
    · simp only [ns, Nat.succ_ne_zero, ite_false]
      have : (fun _ : Bool => (0 : ℝ) ^ 2) = 0 := by funext; simp
      rw [this, condExp_zero]; exact .of_forall fun _ => zero_le_one

/-- What the bound says there, `lam = H = 1`, `κ = 2`. -/
theorem coin_bound (M : ℕ) : ∫ b, ∑ t ∈ range (M * 1), miss (k := Unit) (ι := Unit) 1 2 1 (fun _ _ => 0) (fun _ _ _ => 1) (fun _ _ _ => 0) ns t b ∂coin ≤ 2 * 4 * (1 * 0 + 0 ^ 2 * (M * 1 : ℕ) + (2 * 4 - 1) * (1 : ℕ) * 1 * Fintype.card Unit * nats Unit 1 (M * 1)) :=
  (cheap_forecast (κ := 2) (H := 1) (lam := 1) (S := 0) (w := fun _ _ => 0) coin_world one_pos one_lt_two one_pos (one_dvd 1) zero_le_one (by simp) (by norm_num) M).2

end Checks
end Bamdp.CheapForecast

#print axioms Bamdp.CheapForecast.Checks.coin_world
#print axioms Bamdp.CheapForecast.Checks.coin_bound
