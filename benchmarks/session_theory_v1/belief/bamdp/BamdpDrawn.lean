import BamdpShapeConvex

/-!
# How far a life of drawn departures is from the one hill

`BamdpShapeConvex`: `loss U` is one hill in the shapes `U`, but an agent draws ONE departure `w t` a turn, with covariance `U t`, and what it loses in the mean, `drawn`, can have false tops. How much do the two differ?

* `close`: `loss U ≤ drawn ≤ (1 + δ) loss U`. `δ` is how much one draw shows beside what was known at BIRTH: the mean of `(w ⬝ y)² (w ⬝ Λ⁻¹ w)` is at most `δ` times that of `(w ⬝ y)²`, for each `y`. `if_small`: it is enough that `w ⬝ Λ⁻¹ w ≤ δ` for every draw.
* `shallow`: so let no step of ONE size `e` from `U` toward `U'` lower what is lost, `U` and the shape stepped to being drawn so. Then what is lost at `U` times `e - δ (1 - e)` is at most `(1 + δ) e` times `loss U'`. At `e = 1 / 2`: at most `(1 + δ) / (1 - δ)` times.

**Reading.** False tops are there, but only as deep as one draw is telling. A top WORSE than the factor is left by a step of size `e`. One within it may hold against nearly every step: with one normal look, uses `(1, 0)` and `(0, .1)`, prices `1.988` and `.018788`, from `diag (.001008, 0)` toward the better `diag (0, .01091)` only steps of about `.98` and more help (by numbers). So false tops may be there, and wide, but not deep where each turn shows little. It says something only if `δ < e / (1 - e)`.

## Limits

* Units: noise 1. Draws have mean square `U t` and are such that what one shows beyond its mean doesn't go with what another does (`cross`; so it is for independent draws, by hand).
* `shallow` takes `f` and `g` as numbers: `close` gives `hf` with no `δ`, and `hg` for the shape stepped to, whose `δ` it is. Small at both ends is enough for that with normal draws. If departures cost the same at all turns, by `early` the one hill may as well have all looking at the first turn. So the best to compare with is the best among shapes that look a little at a time. How much that puts on for the delay isn't here.
* Finitely many outcomes in Lean. For normal draws `δ` is at most three times the largest `tr (Λ⁻¹ U t)`, by hand.
* `δ` beside what was known at birth, not at that turn; the latter would be less.
* Linear and near the old way, as all of `BamdpShapeConvex`; and about the true mean, not what a few lives show of it.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace Drawn
open ShapeConvex

variable {d ι Ω : Type*} [Fintype d] [DecidableEq d] [Fintype ι] [Fintype Ω] {T : ℕ}

/-- What one departure shows. -/
def one (w : d → ℝ) : Matrix d d ℝ := vecMulVec w w

lemma one_pos (w : d → ℝ) : (one w).PosSemidef := by simpa [one] using posSemidef_vecMulVec_self_star w

lemma one_mul_vec (w y : d → ℝ) : one w *ᵥ y = (w ⬝ᵥ y) • w := by
  unfold one; rw [vecMulVec_mulVec]; ext i; simp [mul_comm]

lemma one_form (w y : d → ℝ) : y ⬝ᵥ one w *ᵥ y = (w ⬝ᵥ y) ^ 2 := by
  rw [one_mul_vec, dotProduct_smul, smul_eq_mul, dotProduct_comm y w, pow_two]

/-- `BamdpShapeConvex.least`, with the weights that would be right for `y`. -/
lemma reader {Λ : Matrix d d ℝ} (hΛ : Λ.PosDef) (F : Finset (Fin T)) (w : Fin T → d → ℝ) (x y : d → ℝ) :
    doubt (Λ + ∑ s ∈ F, one (w s)) x ≤ doubt Λ (x - ∑ s ∈ F, one (w s) *ᵥ y) + ∑ s ∈ F, (w s ⬝ᵥ y) ^ 2 := by
  have hS : (Λ + ∑ s ∈ F, one (w s)).PosDef := hΛ.add_posSemidef (posSemidef_sum _ fun s _ => one_pos _)
  rw [← reached hS]
  set z := (Λ + ∑ s ∈ F, one (w s))⁻¹ *ᵥ x
  have h1 := below hΛ (x - ∑ s ∈ F, one (w s) *ᵥ y) z
  have e1 : (x - ∑ s ∈ F, one (w s) *ᵥ y) ⬝ᵥ z = x ⬝ᵥ z - ∑ s ∈ F, (w s ⬝ᵥ y) * (w s ⬝ᵥ z) := by
    rw [sub_dotProduct, sum_dotProduct]; simp only [one_mul_vec, smul_dotProduct, smul_eq_mul]
  have e2 : z ⬝ᵥ (Λ + ∑ s ∈ F, one (w s)) *ᵥ z = z ⬝ᵥ Λ *ᵥ z + ∑ s ∈ F, (w s ⬝ᵥ z) ^ 2 := by
    rw [add_mulVec, dotProduct_add, sum_mulVec, dotProduct_sum]; simp only [one_form]
  have h2 : 0 ≤ ∑ s ∈ F, (w s ⬝ᵥ y - w s ⬝ᵥ z) ^ 2 := sum_nonneg fun s _ => sq_nonneg _
  have e3 : ∑ s ∈ F, (w s ⬝ᵥ y - w s ⬝ᵥ z) ^ 2 = ∑ s ∈ F, (w s ⬝ᵥ y) ^ 2 - 2 * ∑ s ∈ F, (w s ⬝ᵥ y) * (w s ⬝ᵥ z) + ∑ s ∈ F, (w s ⬝ᵥ z) ^ 2 := by
    rw [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]; exact sum_congr rfl fun s _ => by ring
  rw [e1] at h1
  rw [e2]
  linarith

/-- Two things side by side, by what was known at birth. -/
noncomputable def beside (Λ : Matrix d d ℝ) (a b : d → ℝ) : ℝ := a ⬝ᵥ Λ⁻¹ *ᵥ b

lemma beside_comm {Λ : Matrix d d ℝ} (hΛ : Λ.PosDef) (a b : d → ℝ) : beside Λ a b = beside Λ b a := sym hΛ.inv a b

lemma beside_sum (Λ : Matrix d d ℝ) (F : Finset (Fin T)) (z : Fin T → d → ℝ) : beside Λ (∑ s ∈ F, z s) (∑ s ∈ F, z s) = ∑ s ∈ F, ∑ t ∈ F, beside Λ (z s) (z t) := by
  unfold beside
  rw [sum_dotProduct]
  refine sum_congr rfl fun s _ => ?_
  rw [mulVec_sum, dotProduct_sum]

/-- How the draws go. -/
structure Draws (Λ : Matrix d d ℝ) (p : Ω → ℝ) (w : Ω → Fin T → d → ℝ) (U : Fin T → Matrix d d ℝ) (δ : ℝ) : Prop where
  pos : ∀ o, 0 ≤ p o
  all : ∑ o, p o = 1
  shape : ∀ t, ∑ o, p o • one (w o t) = U t
  cross : ∀ s t, s ≠ t → ∀ y, ∑ o, p o * beside Λ ((U s - one (w o s)) *ᵥ y) ((U t - one (w o t)) *ᵥ y) = 0
  small : ∀ t y, ∑ o, p o * ((w o t ⬝ᵥ y) ^ 2 * doubt Λ (w o t)) ≤ δ * (y ⬝ᵥ U t *ᵥ y)

variable {Λ : Matrix d d ℝ} (hΛ : Λ.PosDef) {p : Ω → ℝ} {w : Ω → Fin T → d → ℝ} {U : Fin T → Matrix d d ℝ} {δ : ℝ}

lemma shape_form (sh : ∀ t, ∑ o, p o • one (w o t) = U t) (t : Fin T) (y : d → ℝ) : ∑ o, p o * (w o t ⬝ᵥ y) ^ 2 = y ⬝ᵥ U t *ᵥ y := by
  rw [← sh, sum_mulVec, dotProduct_sum]
  exact sum_congr rfl fun o _ => by rw [smul_mulVec, dotProduct_smul, one_form, smul_eq_mul]

/-- Enough for `small`. -/
lemma if_small (p0 : ∀ o, 0 ≤ p o) (sh : ∀ t, ∑ o, p o • one (w o t) = U t) (h : ∀ o t, doubt Λ (w o t) ≤ δ) (t : Fin T) (y : d → ℝ) :
    ∑ o, p o * ((w o t ⬝ᵥ y) ^ 2 * doubt Λ (w o t)) ≤ δ * (y ⬝ᵥ U t *ᵥ y) := by
  rw [← shape_form sh, mul_sum]
  refine sum_le_sum fun o _ => ?_
  have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (h o t) (sq_nonneg (w o t ⬝ᵥ y))) (p0 o)
  linarith

variable (H : Draws Λ p w U δ)
include hΛ H

lemma shape_pos (t : Fin T) : (U t).PosSemidef := by
  rw [← H.shape t]; exact posSemidef_sum _ fun o _ => (one_pos _).smul (H.pos o)

/-- What one draw adds to the error. -/
lemma one_turn (t : Fin T) (y : d → ℝ) : ∑ o, p o * beside Λ ((U t - one (w o t)) *ᵥ y) ((U t - one (w o t)) *ᵥ y) ≤ δ * (y ⬝ᵥ U t *ᵥ y) := by
  have mean : ∑ o, p o * beside Λ (U t *ᵥ y) (one (w o t) *ᵥ y) = beside Λ (U t *ᵥ y) (U t *ᵥ y) := by
    have e : U t *ᵥ y = ∑ o, p o • (one (w o t) *ᵥ y) := by rw [← H.shape t, sum_mulVec]; simp only [smul_mulVec]
    have h : beside Λ (U t *ᵥ y) (∑ o, p o • (one (w o t) *ᵥ y)) = ∑ o, p o * beside Λ (U t *ᵥ y) (one (w o t) *ᵥ y) := by
      unfold beside; rw [mulVec_sum, dotProduct_sum]
      exact sum_congr rfl fun o _ => by rw [mulVec_smul, dotProduct_smul, smul_eq_mul]
    rw [← h, ← e]
  have nn : 0 ≤ beside Λ (U t *ᵥ y) (U t *ᵥ y) := by simpa [beside] using hΛ.inv.posSemidef.dotProduct_mulVec_nonneg (U t *ᵥ y)
  have ex : ∀ o, beside Λ ((U t - one (w o t)) *ᵥ y) ((U t - one (w o t)) *ᵥ y) = beside Λ (U t *ᵥ y) (U t *ᵥ y) - 2 * beside Λ (U t *ᵥ y) (one (w o t) *ᵥ y) + (w o t ⬝ᵥ y) ^ 2 * doubt Λ (w o t) := fun o => by
    have c := beside_comm hΛ (one (w o t) *ᵥ y) (U t *ᵥ y)
    have q : beside Λ (one (w o t) *ᵥ y) (one (w o t) *ᵥ y) = (w o t ⬝ᵥ y) ^ 2 * doubt Λ (w o t) := by
      unfold beside doubt; rw [one_mul_vec, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul]; ring
    rw [← q]
    unfold beside at c ⊢
    rw [sub_mulVec, mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, c]; ring
  have sum : ∑ o, p o * beside Λ ((U t - one (w o t)) *ᵥ y) ((U t - one (w o t)) *ᵥ y) = beside Λ (U t *ᵥ y) (U t *ᵥ y) - 2 * beside Λ (U t *ᵥ y) (U t *ᵥ y) + ∑ o, p o * ((w o t ⬝ᵥ y) ^ 2 * doubt Λ (w o t)) := by
    have e : ∀ o, p o * beside Λ ((U t - one (w o t)) *ᵥ y) ((U t - one (w o t)) *ᵥ y) = p o * beside Λ (U t *ᵥ y) (U t *ᵥ y) - 2 * (p o * beside Λ (U t *ᵥ y) (one (w o t) *ᵥ y)) + p o * ((w o t ⬝ᵥ y) ^ 2 * doubt Λ (w o t)) := fun o => by rw [ex]; ring
    simp only [e, sum_add_distrib, sum_sub_distrib, ← sum_mul, H.all, one_mul, ← mul_sum, mean]
  rw [sum]
  linarith [H.small t y]

/-- **One thing that matters, after the draws in `F`.** -/
lemma doubt_close (δ0 : 0 ≤ δ) (F : Finset (Fin T)) (x : d → ℝ) : ∑ o, p o * doubt (Λ + ∑ s ∈ F, one (w o s)) x ≤ (1 + δ) * doubt (Λ + ∑ s ∈ F, U s) x := by
  have hS : (Λ + ∑ s ∈ F, U s).PosDef := hΛ.add_posSemidef (posSemidef_sum _ fun s _ => shape_pos hΛ H s)
  set y := (Λ + ∑ s ∈ F, U s)⁻¹ *ᵥ x with hy
  let z : Ω → Fin T → d → ℝ := fun o s => (U s - one (w o s)) *ᵥ y
  have hx : ∀ o, x - ∑ s ∈ F, one (w o s) *ᵥ y = Λ *ᵥ y + ∑ s ∈ F, z o s := fun o => by
    have h := back hS x
    rw [← hy, add_mulVec, sum_mulVec] at h
    rw [← h]; simp only [z, sub_mulVec, sum_sub_distrib]; abel
  have hi : ∀ b, beside Λ (Λ *ᵥ y) b = y ⬝ᵥ b := fun b => by
    rw [beside_comm hΛ]; unfold beside
    rw [mulVec_mulVec, nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).1 hΛ.isUnit), one_mulVec, dotProduct_comm]
  have ex : ∀ o, doubt Λ (Λ *ᵥ y + ∑ s ∈ F, z o s) = y ⬝ᵥ Λ *ᵥ y + 2 * ∑ s ∈ F, y ⬝ᵥ z o s + ∑ s ∈ F, ∑ t ∈ F, beside Λ (z o s) (z o t) := fun o => by
    rw [← beside_sum, ← dotProduct_sum, ← hi, ← hi]
    have c := beside_comm hΛ (∑ s ∈ F, z o s) (Λ *ᵥ y)
    unfold doubt; unfold beside at c ⊢
    rw [mulVec_add, dotProduct_add, add_dotProduct, add_dotProduct, c]; ring
  have m1 : ∀ s, ∑ o, p o * (y ⬝ᵥ z o s) = 0 := fun s => by
    have e : ∀ o, p o * (y ⬝ᵥ z o s) = p o * (y ⬝ᵥ U s *ᵥ y) - p o * (w o s ⬝ᵥ y) ^ 2 := fun o => by
      simp only [z]; rw [sub_mulVec, dotProduct_sub, one_form]; ring
    simp only [e, sum_sub_distrib, ← sum_mul, H.all, one_mul, shape_form H.shape, sub_self]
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
    have h := back hS x
    rw [← hy] at h
    have : doubt (Λ + ∑ s ∈ F, U s) x = y ⬝ᵥ (Λ + ∑ s ∈ F, U s) *ᵥ y := by rw [h]; unfold doubt; rw [← hy, dotProduct_comm]
    rw [this, add_mulVec, dotProduct_add, sum_mulVec, dotProduct_sum]
  have l0 : 0 ≤ y ⬝ᵥ Λ *ᵥ y := by simpa using hΛ.posSemidef.dotProduct_mulVec_nonneg y
  calc _ ≤ ∑ o, p o * (doubt Λ (Λ *ᵥ y + ∑ s ∈ F, z o s) + ∑ s ∈ F, (w o s ⬝ᵥ y) ^ 2) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by rw [← hx]; exact reader hΛ F (w o) x y) (H.pos o)
    _ = y ⬝ᵥ Λ *ᵥ y + 2 * ∑ s ∈ F, ∑ o, p o * (y ⬝ᵥ z o s) + ∑ o, p o * ∑ s ∈ F, ∑ t ∈ F, beside Λ (z o s) (z o t) + ∑ s ∈ F, y ⬝ᵥ U s *ᵥ y := by
        have sw : ∑ s ∈ F, ∑ o, p o * (y ⬝ᵥ z o s) = ∑ o, p o * ∑ s ∈ F, y ⬝ᵥ z o s := by simp only [mul_sum]; exact sum_comm
        rw [← m3, sw]
        have e : ∀ o, p o * (doubt Λ (Λ *ᵥ y + ∑ s ∈ F, z o s) + ∑ s ∈ F, (w o s ⬝ᵥ y) ^ 2) = p o * (y ⬝ᵥ Λ *ᵥ y) + 2 * (p o * ∑ s ∈ F, y ⬝ᵥ z o s) + p o * (∑ s ∈ F, ∑ t ∈ F, beside Λ (z o s) (z o t)) + p o * ∑ s ∈ F, (w o s ⬝ᵥ y) ^ 2 := fun o => by rw [ex]; ring
        rw [sum_congr rfl fun o _ => e o, sum_add_distrib, sum_add_distrib, sum_add_distrib, ← sum_mul, H.all, one_mul, ← mul_sum]
    _ ≤ (1 + δ) * doubt (Λ + ∑ s ∈ F, U s) x := by
        rw [sum_congr rfl fun s _ => m1 s, sum_const_zero, fin]
        nlinarith [mul_nonneg δ0 l0]

omit hΛ H in
/-- What is lost in the mean by drawing one departure a turn. -/
noncomputable def drawn (Λ : Matrix d d ℝ) (A : Fin T → Matrix d d ℝ) (x : Fin T → ι → d → ℝ) (p : Ω → ℝ) (w : Ω → Fin T → d → ℝ) : ℝ := ∑ o, p o * loss Λ A x fun t => one (w o t)

/-- **Within `1 + δ` of the one hill.** -/
theorem close (δ0 : 0 ≤ δ) {A : Fin T → Matrix d d ℝ} (hA : ∀ t, 0 ≤ (A t * U t).trace) (x : Fin T → ι → d → ℝ) :
    loss Λ A x U ≤ drawn Λ A x p w ∧ drawn Λ A x p w ≤ (1 + δ) * loss Λ A x U := by
  constructor
  · have h := mixes hΛ A x H.pos H.all (U := fun o t => one (w o t)) fun o t => one_pos _
    have e : (fun t => ∑ o, p o • one (w o t)) = U := funext H.shape
    rwa [e] at h
  · have tr : ∀ t, ∑ o, p o * ((A t * one (w o t)).trace / 2) = (A t * U t).trace / 2 := fun t => by
      rw [← H.shape t, Matrix.mul_sum, trace_sum, sum_div]
      exact sum_congr rfl fun o _ => by rw [Matrix.mul_smul, trace_smul, smul_eq_mul]; ring
    have e : drawn Λ A x p w = ∑ t, (∑ o, p o * ((A t * one (w o t)).trace / 2) + ∑ i, ∑ o, p o * doubt (known Λ (fun t => one (w o t)) t) (x t i)) := by
      unfold drawn loss
      simp only [mul_sum]
      rw [sum_comm]
      refine sum_congr rfl fun t _ => ?_
      simp only [mul_add, sum_add_distrib, mul_sum]
      rw [sum_comm (s := (univ : Finset Ω))]
    rw [e]; unfold loss
    rw [mul_sum]
    refine sum_le_sum fun t _ => ?_
    rw [tr, mul_add, mul_sum]
    refine add_le_add ?_ (sum_le_sum fun i _ => doubt_close hΛ H δ0 _ (x t i))
    nlinarith [mul_nonneg δ0 (hA t)]

omit H in
/-- **False tops are shallow.** `f` and `g` are what is lost at `U` and one step of size `e` on. -/
theorem shallow {U U' : Fin T → Matrix d d ℝ} (hU : ∀ t, (U t).PosSemidef) (hU' : ∀ t, (U' t).PosSemidef) (A : Fin T → Matrix d d ℝ) (x : Fin T → ι → d → ℝ) (δ0 : 0 ≤ δ) {e f g : ℝ} (e0 : 0 ≤ e) (e1 : e ≤ 1)
    (hf : loss Λ A x U ≤ f) (hg : g ≤ (1 + δ) * loss Λ A x fun t => (1 - e) • U t + e • U' t) (still : f ≤ g) :
    f * (e - δ * (1 - e)) ≤ (1 + δ) * e * loss Λ A x U' := by
  have m := mixes hΛ A x (p := fun o : Bool => if o then e else 1 - e) (fun o => by cases o <;> simp <;> linarith) (by simp) (U := fun o => if o then U' else U) (fun o => by cases o <;> simpa using by assumption)
  simp only [Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false] at m
  have c : (fun t => e • U' t + (1 - e) • U t) = fun t => (1 - e) • U t + e • U' t := funext fun t => add_comm _ _
  rw [c] at m
  have h1 := mul_le_mul_of_nonneg_left m (by linarith : 0 ≤ 1 + δ)
  have h2 := mul_le_mul_of_nonneg_left hf (mul_nonneg (by linarith : 0 ≤ 1 + δ) (by linarith : 0 ≤ 1 - e))
  nlinarith

end Drawn
end Bamdp
#print axioms Bamdp.Drawn.close
#print axioms Bamdp.Drawn.shallow
