import SmallMemoryPay

/-! The scale family after an even report. Nodes are squared standardized
coordinates. On success the centered fit keeps the tilted second moment. -/
namespace MovingCells
open Finset
noncomputable section

variable {I : Type*} [Fintype I]

def forecast (w x : I → ℝ) (f : ℝ → ℝ) (v : ℝ) : ℝ :=
  ∑ i, w i * f (v * x i)

def tilted (w x : I → ℝ) (f : ℝ → ℝ) (v : ℝ) : ℝ :=
  (∑ i, w i * (v * x i) * f (v * x i)) / forecast w x f v

variable (w x : I → ℝ) (f : ℝ → ℝ)
  (hw : ∀ i, 0 < w i) (hx : ∀ i, 0 ≤ x i)
  (hj : ∃ j, 1 < x j) (hf : StrictMonoOn f (Set.Ici 0))

include hw hx hj hf in
theorem increasing : StrictMonoOn (forecast w x f) (Set.Ici 0) := by
  obtain ⟨j, hj⟩ := hj
  intro u hu v hv huv
  apply sum_lt_sum
  · intro i _
    exact mul_le_mul_of_nonneg_left (hf.monotoneOn
      (mul_nonneg hu (hx i)) (mul_nonneg hv (hx i))
      (mul_le_mul_of_nonneg_right huv.le (hx i))) (hw i).le
  · exact ⟨j, mem_univ _, mul_lt_mul_of_pos_left
      (hf (mul_nonneg hu (hx j)) (mul_nonneg hv (hx j))
        (mul_lt_mul_of_pos_right huv (by linarith))) (hw j)⟩

include hw hx hj hf in
theorem raises (mass : ∑ i, w i = 1) (scale : ∑ i, w i * x i = 1)
    (v : ℝ) (hv : 0 < v) (hp : 0 < forecast w x f v) :
    v < tilted w x f v := by
  obtain ⟨j, hj⟩ := hj
  have pos : 0 < ∑ i, w i * (v * x i - v) * (f (v * x i) - f v) := by
    apply sum_pos'
    · intro i _
      have hi := mul_nonneg hv.le (hx i)
      rcases le_total v (v * x i) with h|h
      · exact mul_nonneg (mul_nonneg (hw i).le (sub_nonneg.mpr h))
          (sub_nonneg.mpr (hf.monotoneOn hv.le hi h))
      · exact mul_nonneg_of_nonpos_of_nonpos
          (mul_nonpos_of_nonneg_of_nonpos (hw i).le (sub_nonpos.mpr h))
          (sub_nonpos.mpr (hf.monotoneOn hi hv.le h))
    · have h : v < v * x j := by simpa using mul_lt_mul_of_pos_left hj hv
      exact ⟨j, mem_univ _, mul_pos (mul_pos (hw j) (sub_pos.mpr h))
        (sub_pos.mpr (hf hv.le (mul_nonneg hv.le (hx j)) h))⟩
  apply (lt_div_iff₀ hp).mpr
  apply sub_pos.mp
  have eq : ∑ i, w i * (v * x i - v) * (f (v * x i) - f v) =
      (∑ i, w i * (v * x i) * f (v * x i)) - v * forecast w x f v -
      v * f v * ((∑ i, w i * x i) - ∑ i, w i) := by
    unfold forecast
    rw [← sum_sub_distrib, mul_sum, mul_sum, ← sum_sub_distrib, ← sum_sub_distrib]
    apply sum_congr rfl
    intro i _
    ring
  rwa [eq, scale, mass, sub_self, mul_zero, sub_zero] at pos

include hw hx hj hf in
theorem pair (mass : ∑ i, w i = 1) (scale : ∑ i, w i * x i = 1)
    (v t : ℝ) (hv : 0 < v) (hp : 0 < forecast w x f v) :
    ¬(forecast w x f v = t ∧ forecast w x f (tilted w x f v) = t) := by
  have h := raises w x f hw hx hj hf mass scale v hv hp
  have inc := increasing w x f hw hx hj hf hv.le (hv.le.trans h.le) h
  rintro ⟨h₁, h₂⟩
  exact inc.ne (h₁.trans h₂.symm)

end
end MovingCells
#print axioms MovingCells.increasing
#print axioms MovingCells.pair
