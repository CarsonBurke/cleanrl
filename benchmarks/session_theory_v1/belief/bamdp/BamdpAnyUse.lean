import BamdpDrawn

/-!
# Whatever the acts of use are, a departure shows

An act is `a = m + w`: `m` is use, by any rule of what was seen, and `w` a departure of covariance `U`, that has mean nought whatever came before. Both go through the same joints. How far can use spoil what the departures show?

The agent knows its own draws. A reader may weigh what it saw at a turn by the DEPARTURE alone, `w ⬝ y`. Then what `m` puts in has mean nought, turn by turn, and drops out.

* `any_use`: what is still not known after the turns in `F` is in the mean at most `1 + δ` times what `Λ + ∑ U s` would leave. `δ` is how much one WHOLE act shows beside what was known at birth: the mean of `(w ⬝ y)² (a ⬝ Λ⁻¹ a)` is at most `δ` times that of `(w ⬝ y)²`.
* `life`: so over a life the prices of the departures and what not knowing costs are at most `1 + δ` times `BamdpShapeConvex.loss U`. If use isn't the best act on what is known, it also pays for leaning off, and that isn't counted here.

**Reading.** For an upper side one may think of looking as if it were apart from use, at the factor `1 + δ`. Use may go by any rule, but its SIZE is in `δ`, and small looks don't make that small. So use can spoil a look: with `w = ±1`, `m = 1`, `Λ = .01` the mean doubt is `50.1`, and `.99` apart from use. Where `δ` is small this does without the two-sided plan of `BamdpSameActs`; that plan has no `δ`.
For use `G θ̂` the true loss lies between `BamdpSharedHill.life` and this. The two differ by what use shows by the way and by `1 + δ`. The upper side is one hill only among shapes that share one `δ`, for `δ` hangs on the shape. `loss U` without the factor is no upper bound.

## Limits

* `δ` grows like 1 over the variance of the noise. In a small simulated case (2 directions, 10 turns) the bound is 2.8 times the true loss at noise 1 and some 180 times at noise .01.
* `mean` and `cross` are how the draws have to go. That they hold for draws that have mean nought and covariance `U` given all before, use being fixed by what was before, is by hand. `U` is the same whatever was seen.
* The best reader is as good as the one used here or better: nothing says that an agent should read so.
* Doubt as for normal noise and prior; finitely many outcomes; linear, near the old way, noise 1.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace AnyUse
open ShapeConvex Drawn

variable {d ι Ω : Type*} [Fintype d] [DecidableEq d] [Fintype ι] [Fintype Ω] {T : ℕ}

/-- Any weights `r`. -/
lemma reader {Λ : Matrix d d ℝ} (hΛ : Λ.PosDef) (F : Finset (Fin T)) (a : Fin T → d → ℝ) (r : Fin T → ℝ) (x : d → ℝ) :
    doubt (Λ + ∑ s ∈ F, one (a s)) x ≤ doubt Λ (x - ∑ s ∈ F, r s • a s) + ∑ s ∈ F, r s ^ 2 := by
  have hS : (Λ + ∑ s ∈ F, one (a s)).PosDef := hΛ.add_posSemidef (posSemidef_sum _ fun s _ => one_pos _)
  rw [← reached hS]
  set z := (Λ + ∑ s ∈ F, one (a s))⁻¹ *ᵥ x
  have h1 := below hΛ (x - ∑ s ∈ F, r s • a s) z
  have e1 : (x - ∑ s ∈ F, r s • a s) ⬝ᵥ z = x ⬝ᵥ z - ∑ s ∈ F, r s * (a s ⬝ᵥ z) := by
    rw [sub_dotProduct, sum_dotProduct]; simp only [smul_dotProduct, smul_eq_mul]
  have e2 : z ⬝ᵥ (Λ + ∑ s ∈ F, one (a s)) *ᵥ z = z ⬝ᵥ Λ *ᵥ z + ∑ s ∈ F, (a s ⬝ᵥ z) ^ 2 := by
    rw [add_mulVec, dotProduct_add, sum_mulVec, dotProduct_sum]; simp only [one_form]
  have h2 : 0 ≤ ∑ s ∈ F, (r s - a s ⬝ᵥ z) ^ 2 := sum_nonneg fun s _ => sq_nonneg _
  have e3 : ∑ s ∈ F, (r s - a s ⬝ᵥ z) ^ 2 = ∑ s ∈ F, r s ^ 2 - 2 * ∑ s ∈ F, r s * (a s ⬝ᵥ z) + ∑ s ∈ F, (a s ⬝ᵥ z) ^ 2 := by
    rw [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]; exact sum_congr rfl fun s _ => by ring
  rw [e1] at h1
  rw [e2]
  linarith

/-- How departures `w` and whole acts `a` go. -/
structure Goes (Λ : Matrix d d ℝ) (p : Ω → ℝ) (w a : Ω → Fin T → d → ℝ) (U : Fin T → Matrix d d ℝ) (δ : ℝ) : Prop where
  pos : ∀ o, 0 ≤ p o
  all : ∑ o, p o = 1
  semi : ∀ t, (U t).PosSemidef
  shape : ∀ t, ∑ o, p o • one (w o t) = U t
  mean : ∀ t y, ∑ o, p o • ((w o t ⬝ᵥ y) • a o t) = U t *ᵥ y
  cross : ∀ s t, s ≠ t → ∀ y, ∑ o, p o * beside Λ (U s *ᵥ y - (w o s ⬝ᵥ y) • a o s) (U t *ᵥ y - (w o t ⬝ᵥ y) • a o t) = 0
  small : ∀ t y, ∑ o, p o * ((w o t ⬝ᵥ y) ^ 2 * doubt Λ (a o t)) ≤ δ * (y ⬝ᵥ U t *ᵥ y)

variable {Λ : Matrix d d ℝ} (hΛ : Λ.PosDef) {p : Ω → ℝ} {w a : Ω → Fin T → d → ℝ} {U : Fin T → Matrix d d ℝ} {δ : ℝ} (H : Goes Λ p w a U δ)
include hΛ H

lemma one_turn (t : Fin T) (y : d → ℝ) : ∑ o, p o * beside Λ (U t *ᵥ y - (w o t ⬝ᵥ y) • a o t) (U t *ᵥ y - (w o t ⬝ᵥ y) • a o t) ≤ δ * (y ⬝ᵥ U t *ᵥ y) := by
  have mean : ∑ o, p o * beside Λ (U t *ᵥ y) ((w o t ⬝ᵥ y) • a o t) = beside Λ (U t *ᵥ y) (U t *ᵥ y) := by
    have h : beside Λ (U t *ᵥ y) (∑ o, p o • ((w o t ⬝ᵥ y) • a o t)) = ∑ o, p o * beside Λ (U t *ᵥ y) ((w o t ⬝ᵥ y) • a o t) := by
      unfold beside; rw [mulVec_sum, dotProduct_sum]
      exact sum_congr rfl fun o _ => by rw [mulVec_smul, dotProduct_smul, smul_eq_mul]
    rw [← h, H.mean]
  have nn : 0 ≤ beside Λ (U t *ᵥ y) (U t *ᵥ y) := by simpa [beside] using hΛ.inv.posSemidef.dotProduct_mulVec_nonneg (U t *ᵥ y)
  have ex : ∀ o, p o * beside Λ (U t *ᵥ y - (w o t ⬝ᵥ y) • a o t) (U t *ᵥ y - (w o t ⬝ᵥ y) • a o t) = p o * beside Λ (U t *ᵥ y) (U t *ᵥ y) - 2 * (p o * beside Λ (U t *ᵥ y) ((w o t ⬝ᵥ y) • a o t)) + p o * ((w o t ⬝ᵥ y) ^ 2 * doubt Λ (a o t)) := fun o => by
    have c := beside_comm hΛ ((w o t ⬝ᵥ y) • a o t) (U t *ᵥ y)
    have q : beside Λ ((w o t ⬝ᵥ y) • a o t) ((w o t ⬝ᵥ y) • a o t) = (w o t ⬝ᵥ y) ^ 2 * doubt Λ (a o t) := by
      unfold beside doubt; rw [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul]; ring
    rw [← q]
    unfold beside at c ⊢
    rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, c]; ring
  simp only [ex, sum_add_distrib, sum_sub_distrib, ← sum_mul, H.all, one_mul, ← mul_sum, mean]
  linarith [H.small t y]

/-- **Use drops out.** -/
theorem any_use (δ0 : 0 ≤ δ) (F : Finset (Fin T)) (x : d → ℝ) : ∑ o, p o * doubt (Λ + ∑ s ∈ F, one (a o s)) x ≤ (1 + δ) * doubt (Λ + ∑ s ∈ F, U s) x := by
  have hS : (Λ + ∑ s ∈ F, U s).PosDef := hΛ.add_posSemidef (posSemidef_sum _ fun s _ => H.semi s)
  set y := (Λ + ∑ s ∈ F, U s)⁻¹ *ᵥ x with hy
  have hb := back hS x
  rw [← hy, add_mulVec, sum_mulVec] at hb
  let z : Ω → Fin T → d → ℝ := fun o s => U s *ᵥ y - (w o s ⬝ᵥ y) • a o s
  have hx : ∀ o, x - ∑ s ∈ F, (w o s ⬝ᵥ y) • a o s = Λ *ᵥ y + ∑ s ∈ F, z o s := fun o => by
    rw [← hb]; simp only [z, sum_sub_distrib]; abel
  have hi : ∀ b, beside Λ (Λ *ᵥ y) b = y ⬝ᵥ b := fun b => by
    rw [beside_comm hΛ]; unfold beside
    rw [mulVec_mulVec, nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).1 hΛ.isUnit), one_mulVec, dotProduct_comm]
  have ex : ∀ o, doubt Λ (Λ *ᵥ y + ∑ s ∈ F, z o s) = y ⬝ᵥ Λ *ᵥ y + 2 * ∑ s ∈ F, y ⬝ᵥ z o s + ∑ s ∈ F, ∑ t ∈ F, beside Λ (z o s) (z o t) := fun o => by
    rw [← beside_sum, ← dotProduct_sum, ← hi, ← hi]
    have c := beside_comm hΛ (∑ s ∈ F, z o s) (Λ *ᵥ y)
    unfold doubt; unfold beside at c ⊢
    rw [mulVec_add, dotProduct_add, add_dotProduct, add_dotProduct, c]; ring
  have m1 : ∀ s, ∑ o, p o * (y ⬝ᵥ z o s) = 0 := fun s => by
    have h : ∑ o, p o * (y ⬝ᵥ (w o s ⬝ᵥ y) • a o s) = y ⬝ᵥ U s *ᵥ y := by
      rw [← H.mean s y, dotProduct_sum]; exact sum_congr rfl fun o _ => by rw [dotProduct_smul (p o), smul_eq_mul]
    simp only [z, dotProduct_sub, mul_sub, sum_sub_distrib, ← sum_mul, H.all, one_mul, h, sub_self]
  have m2 : ∑ o, p o * ∑ s ∈ F, ∑ t ∈ F, beside Λ (z o s) (z o t) ≤ δ * ∑ s ∈ F, y ⬝ᵥ U s *ᵥ y := by
    have e : ∑ o, p o * ∑ s ∈ F, ∑ t ∈ F, beside Λ (z o s) (z o t) = ∑ s ∈ F, ∑ t ∈ F, ∑ o, p o * beside Λ (z o s) (z o t) := by
      simp only [mul_sum]; rw [sum_comm]; exact sum_congr rfl fun s _ => sum_comm
    rw [e, mul_sum]
    refine sum_le_sum fun s hs => ?_
    rw [sum_eq_single_of_mem s hs fun t _ hts => H.cross s t hts.symm y]
    exact one_turn hΛ H s y
  have m3 : ∑ o, p o * ∑ s ∈ F, (w o s ⬝ᵥ y) ^ 2 = ∑ s ∈ F, y ⬝ᵥ U s *ᵥ y := by
    simp only [mul_sum]; rw [sum_comm]; exact sum_congr rfl fun s _ => shape_form H.shape s y
  have fin : doubt (Λ + ∑ s ∈ F, U s) x = y ⬝ᵥ Λ *ᵥ y + ∑ s ∈ F, y ⬝ᵥ U s *ᵥ y := by
    have : doubt (Λ + ∑ s ∈ F, U s) x = y ⬝ᵥ x := by unfold doubt; rw [← hy, dotProduct_comm]
    rw [this]; conv_lhs => rw [← hb]
    rw [dotProduct_add, dotProduct_sum]
  have l0 : 0 ≤ y ⬝ᵥ Λ *ᵥ y := by simpa using hΛ.posSemidef.dotProduct_mulVec_nonneg y
  calc _ ≤ ∑ o, p o * (doubt Λ (Λ *ᵥ y + ∑ s ∈ F, z o s) + ∑ s ∈ F, (w o s ⬝ᵥ y) ^ 2) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by rw [← hx]; exact reader hΛ F (a o) (fun s => w o s ⬝ᵥ y) x) (H.pos o)
    _ = y ⬝ᵥ Λ *ᵥ y + 2 * ∑ s ∈ F, ∑ o, p o * (y ⬝ᵥ z o s) + ∑ o, p o * ∑ s ∈ F, ∑ t ∈ F, beside Λ (z o s) (z o t) + ∑ s ∈ F, y ⬝ᵥ U s *ᵥ y := by
        have sw : ∑ s ∈ F, ∑ o, p o * (y ⬝ᵥ z o s) = ∑ o, p o * ∑ s ∈ F, y ⬝ᵥ z o s := by simp only [mul_sum]; exact sum_comm
        rw [← m3, sw]
        have e : ∀ o, p o * (doubt Λ (Λ *ᵥ y + ∑ s ∈ F, z o s) + ∑ s ∈ F, (w o s ⬝ᵥ y) ^ 2) = p o * (y ⬝ᵥ Λ *ᵥ y) + 2 * (p o * ∑ s ∈ F, y ⬝ᵥ z o s) + p o * (∑ s ∈ F, ∑ t ∈ F, beside Λ (z o s) (z o t)) + p o * ∑ s ∈ F, (w o s ⬝ᵥ y) ^ 2 := fun o => by rw [ex]; ring
        rw [sum_congr rfl fun o _ => e o, sum_add_distrib, sum_add_distrib, sum_add_distrib, ← sum_mul, H.all, one_mul, ← mul_sum]
    _ ≤ (1 + δ) * doubt (Λ + ∑ s ∈ F, U s) x := by
        rw [sum_congr rfl fun s _ => m1 s, sum_const_zero, fin]
        nlinarith [mul_nonneg δ0 l0]

/-- **Over a life.** The price is of the departures alone. -/
theorem life (δ0 : 0 ≤ δ) {A : Fin T → Matrix d d ℝ} (hA : ∀ t, 0 ≤ (A t * U t).trace) (x : Fin T → ι → d → ℝ) :
    ∑ t, ((A t * U t).trace / 2 + ∑ i, ∑ o, p o * doubt (known Λ (fun s => one (a o s)) t) (x t i)) ≤ (1 + δ) * loss Λ A x U := by
  unfold loss
  rw [mul_sum]
  refine sum_le_sum fun t _ => ?_
  rw [mul_add, mul_sum]
  refine add_le_add ?_ (sum_le_sum fun i _ => any_use hΛ H δ0 _ (x t i))
  nlinarith [mul_nonneg δ0 (hA t)]

end AnyUse
end Bamdp
#print axioms Bamdp.AnyUse.any_use
#print axioms Bamdp.AnyUse.life
