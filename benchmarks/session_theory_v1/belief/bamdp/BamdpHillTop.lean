import BamdpShapeConvex

/-!
# How low the best shape gets

`BamdpShapeConvex`: over a whole life the loss is one hill in the shapes of the variation. How good is its top, beside one who knows all from birth? Here is a life that is easy to write down, and a best one does no worse.

It looks once in each of the `D` directions, at the first `D` turns, all as far, and then never again.

* `plain_life`: it loses at most `D K / l + √(2 a D K T)` in `T` turns. `K` is how much hangs on the hidden at a turn, `l` what was known at birth in the least known direction, `a` the price of a departure as large as the noise (price times noise).
* `top`: so does no worse any shape that no small step betters. By `BamdpShapeConvex` that is where a slope of `loss` in the shape can end; not so for an agent that draws one departure a turn. `plain_life` is of real departures, one a turn.

**Reading.** The MEAN loss a turn goes to nought like `1 / √T`, with `K`, `a` and `l > 0` fixed; the few turns that look cost more the longer the life. With `K` in proportion to `D` this is `D √T`, from memory the order that no agent can beat in the worst case for a linear hidden and `D` directions; here only the upper side is shown.
The dearness of birth, `D K / l`, is paid once.

## Limits

* Those of `BamdpShapeConvex`: linear, near the old way, use and look apart. The departures are of size `T ^ (1/4)`, so for a long life the quadratic pay must reach that far.
* About the true loss, not about how a slope is found from what is lived.
* This plain life is a means of the proof: no such stages are meant for an agent.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace HillTop
open ShapeConvex

variable {ι : Type*} [Fintype ι] {D T : ℕ}

lemma doubt_le {d : Type*} [Fintype d] [DecidableEq d] {S : Matrix d d ℝ} (hS : S.PosDef) {c : ℝ} (c0 : 0 < c) (h : ∀ y, c * (y ⬝ᵥ y) ≤ y ⬝ᵥ S *ᵥ y) (x : d → ℝ) : doubt S x ≤ (x ⬝ᵥ x) / c := by
  rw [← reached hS]
  set y := S⁻¹ *ᵥ x
  have h1 := h y
  have h2 : 0 ≤ (x - c • y) ⬝ᵥ (x - c • y) := sum_nonneg fun i _ => mul_self_nonneg _
  rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, dotProduct_smul, dotProduct_smul, smul_dotProduct, dotProduct_comm y x] at h2
  simp only [smul_eq_mul] at h2
  rw [le_div_iff₀ c0]
  nlinarith

/-- One look in each direction. -/
def once (T : ℕ) (u : ℝ) (t : Fin T) : Matrix (Fin D) (Fin D) ℝ := if h : (t : ℕ) < D then u • vecMulVec (Pi.single ⟨t, h⟩ 1) (Pi.single ⟨t, h⟩ 1) else 0

lemma once_pos {u : ℝ} (u0 : 0 ≤ u) (t : Fin T) : (once (D := D) T u t).PosSemidef := by
  unfold once
  split_ifs with h
  · have : (vecMulVec (Pi.single ⟨t, h⟩ (1 : ℝ)) (Pi.single ⟨t, h⟩ 1) : Matrix (Fin D) (Fin D) ℝ).PosSemidef := by
      simpa using posSemidef_vecMulVec_self_star (Pi.single (⟨t, h⟩ : Fin D) (1 : ℝ))
    exact this.smul u0
  · exact PosSemidef.zero

lemma once_form (u : ℝ) (t : Fin T) (y : Fin D → ℝ) : y ⬝ᵥ once T u t *ᵥ y = if h : (t : ℕ) < D then u * y ⟨t, h⟩ ^ 2 else 0 := by
  unfold once
  split_ifs with h
  · rw [smul_mulVec, dotProduct_smul, vecMulVec_mulVec, smul_eq_mul]
    simp [pow_two]
  · simp

variable {Λ : Matrix (Fin D) (Fin D) ℝ} (hΛ : Λ.PosDef) {l : ℝ} (l0 : 0 < l) (hl : ∀ y, l * (y ⬝ᵥ y) ≤ y ⬝ᵥ Λ *ᵥ y)
  {A : Fin T → Matrix (Fin D) (Fin D) ℝ} {a : ℝ} (a0 : 0 < a) (hA : ∀ t i, A t i i ≤ a) {x : Fin T → ι → Fin D → ℝ} {K : ℝ} (K0 : 0 < K) (hK : ∀ t, ∑ i, x t i ⬝ᵥ x t i ≤ K)
include hΛ l0 hl a0 hA K0 hK

/-- With departures of square `u`. -/
lemma plain (hT : D ≤ T) {u : ℝ} (u0 : 0 ≤ u) : loss Λ A x (once T u) ≤ D * (a * u / 2) + (D * (K / l) + T * (K / (l + u))) := by
  have pay : ∀ t : Fin T, (A t * once T u t).trace / 2 ≤ if (t : ℕ) < D then a * u / 2 else 0 := fun t => by
    unfold once
    split_ifs with h
    · have : (A t * u • vecMulVec (Pi.single (⟨t, h⟩ : Fin D) (1 : ℝ)) (Pi.single (⟨t, h⟩ : Fin D) 1)).trace = u * A t ⟨t, h⟩ ⟨t, h⟩ := by
        rw [Matrix.mul_smul, trace_smul, mul_vecMulVec, trace_vecMulVec]; simp
      rw [this]; nlinarith [hA t ⟨t, h⟩]
    · simp
  have low : ∀ (t : Fin T) y, l * (y ⬝ᵥ y) ≤ y ⬝ᵥ known Λ (once T u) t *ᵥ y := fun t y => by
    rw [known, add_mulVec, dotProduct_add, sum_mulVec, dotProduct_sum]
    have : 0 ≤ ∑ s with s < t, y ⬝ᵥ once T u s *ᵥ y := sum_nonneg fun s _ => by simpa using (once_pos (D := D) u0 s).dotProduct_mulVec_nonneg y
    linarith [hl y]
  have high : ∀ t : Fin T, D ≤ (t : ℕ) → ∀ y, (l + u) * (y ⬝ᵥ y) ≤ y ⬝ᵥ known Λ (once T u) t *ᵥ y := fun t ht y => by
    rw [known, add_mulVec, dotProduct_add, sum_mulVec, dotProduct_sum]
    have inj : ∑ i : Fin D, u * y i ^ 2 ≤ ∑ s with s < t, y ⬝ᵥ once T u s *ᵥ y := by
      let f : Fin D → Fin T := fun i => ⟨i, i.2.trans_le hT⟩
      have fi : Function.Injective f := fun i j h => Fin.ext (by simpa [f] using h)
      calc ∑ i : Fin D, u * y i ^ 2 = ∑ i : Fin D, y ⬝ᵥ once T u (f i) *ᵥ y := sum_congr rfl fun i _ => by rw [once_form]; simp [f]
        _ = ∑ s ∈ univ.map ⟨f, fi⟩, y ⬝ᵥ once T u s *ᵥ y := by rw [sum_map]; rfl
        _ ≤ _ := sum_le_sum_of_subset_of_nonneg (fun s hs => by
              obtain ⟨i, _, rfl⟩ := mem_map.1 hs
              exact mem_filter.2 ⟨mem_univ _, Fin.lt_def.2 (i.2.trans_le ht)⟩) fun s _ _ => by simpa using (once_pos (D := D) u0 s).dotProduct_mulVec_nonneg y
    have e : ∑ i : Fin D, u * y i ^ 2 = u * (y ⬝ᵥ y) := by simp only [dotProduct, mul_sum, pow_two]
    linarith [hl y]
  have use : ∀ t : Fin T, ∑ i, doubt (known Λ (once T u) t) (x t i) ≤ (if (t : ℕ) < D then K / l else 0) + K / (l + u) := fun t => by
    have pos := known_pos hΛ (once_pos (D := D) (T := T) u0) t
    have g0 : 0 ≤ K / (l + u) := by positivity
    split_ifs with h
    · refine (sum_le_sum fun i _ => doubt_le pos l0 (low t) (x t i)).trans ?_
      rw [← sum_div]
      have := div_le_div_of_nonneg_right (hK t) l0.le
      linarith
    · refine (sum_le_sum fun i _ => doubt_le pos (by linarith) (high t (not_lt.1 h)) (x t i)).trans ?_
      rw [← sum_div, zero_add]
      exact div_le_div_of_nonneg_right (hK t) (by linarith)
  have count : ∀ c : ℝ, ∑ t : Fin T, (if (t : ℕ) < D then c else 0) = D * c := fun c => by
    rw [Fin.sum_univ_eq_sum_range (fun t => if t < D then c else 0) T, ← sum_filter]
    have : (range T).filter (· < D) = range D := by ext t; simp; omega
    rw [this]; simp
  unfold loss
  rw [sum_add_distrib]
  refine add_le_add ((sum_le_sum fun t _ => pay t).trans (count _).le) ((sum_le_sum fun t _ => use t).trans ?_)
  rw [sum_add_distrib, count]; simp

/-- **A life that is easy to write down.** -/
theorem plain_life (D0 : 0 < D) (hT : D ≤ T) : ∃ U : Fin T → Matrix (Fin D) (Fin D) ℝ, (∀ t, (U t).PosSemidef) ∧ loss Λ A x U ≤ D * K / l + √(2 * a * D * K * T) := by
  have d0 : (0 : ℝ) < D := by exact_mod_cast D0
  have t0 : (0 : ℝ) < T := by exact_mod_cast D0.trans_le hT
  set R := √(2 * a * D * K * T) with hR
  have R0 : 0 < R := Real.sqrt_pos.2 (by positivity)
  have RR : R * R = 2 * a * D * K * T := Real.mul_self_sqrt (by positivity)
  have u0 : 0 < R / (a * D) := by positivity
  refine ⟨once T (R / (a * D)), once_pos u0.le, (plain hΛ l0 hl a0 hA K0 hK hT u0.le).trans ?_⟩
  have h1 : (T : ℝ) * (K / (l + R / (a * D))) ≤ R / 2 := by
    calc (T : ℝ) * (K / (l + R / (a * D))) ≤ T * (K / (R / (a * D))) := by gcongr; linarith
      _ = (2 * a * D * K * T) / (2 * R) := by field_simp
      _ = R / 2 := by rw [← RR]; field_simp
  have h2 : (D : ℝ) * (a * (R / (a * D)) / 2) = R / 2 := by field_simp
  rw [h2, mul_div_assoc]
  linarith

/-- **So does no worse any shape that no small step betters.** -/
theorem top (D0 : 0 < D) (hT : D ≤ T) {U : Fin T → Matrix (Fin D) (Fin D) ℝ} (hU : ∀ t, (U t).PosSemidef)
    (still : ∀ U' : Fin T → Matrix (Fin D) (Fin D) ℝ, (∀ t, (U' t).PosSemidef) → ∃ e : ℝ, 0 < e ∧ e ≤ 1 ∧ loss Λ A x U ≤ loss Λ A x (fun t => (1 - e) • U t + e • U' t)) :
    loss Λ A x U ≤ D * K / l + √(2 * a * D * K * T) := by
  obtain ⟨V, hV, h⟩ := plain_life hΛ l0 hl a0 hA K0 hK D0 hT
  exact (no_false_top hΛ A x hU hV (still V hV)).trans h

end HillTop
end Bamdp
#print axioms Bamdp.HillTop.plain_life
#print axioms Bamdp.HillTop.top
