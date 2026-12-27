import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Algebra.Order.Star.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

/-!
# In the shapes of the variation, a bound on the loss of a life is one hill

`BamdpNoTrap` had one hidden number and one look. Here are many, tied together as they may be, and a life of any length.

`U t` is the covariance of the agent's departures at turn `t`, over the noise: how far it varies, and which things vary TOGETHER. Its cost is linear in it, `tr (A t U t) / 2`, where the old way is locally best at acting. What is still not known after turns `s < t` is `S⁻¹`, `S = Λ + ∑ U s`, with `Λ` what was known at birth. At turn `t` the things that matter for use are `x t i`, and not knowing them costs `x ⬝ S⁻¹ x`. `loss` is the sum over the life.

* `least`: no linear reader of what was seen has a smaller mean square error for `x` than `x ⬝ S⁻¹ x`.
* `mixes`: `loss` at a mean of shapes is at most the mean of the losses. So it is convex in the shape of the variation, over the whole life at once. Also: to make the shape hang on lots gains nothing over its mean. By hand, for normal laws and prices and uses that don't hang on what was seen, nor does making it hang on that.
* `no_false_top`: if no small step from `U` towards `U'` helps, `U'` is no better than `U`. So the slope of `loss` in the shape leads to a best shape, from anywhere.
* `early`: if a departure costs the same at all turns, all looking may as well be at the first.

**Reading.** In the WEIGHTS of an agent, or in means, the way from not looking to looking can be flat or a trap. For `loss`, in the covariances, it is not: that is one hill, and which directions are worth looking in, how far, and which must go together, comes out as its top. Nothing is set by hand: no bonus and no price on doubt. The doubt is here in the proof, as what the return hangs on; the agent need hold no such thing.

## Limits

* **`loss U` is NOT the return of an agent that draws one departure a turn with covariance `U`.** It is what that agent loses at least. Its true return can have a false top, by a worked case with one look: known precisions 1, 1, noise 1, uses `(1, 0)` and `(0, √.1)`, prices `.3114` and `.000107`; no small step helps from about `diag (1, 0)`, loss about `.91`, nor from about `diag (0, 100)`, loss about `1.02` (by numbers). Over many like turns, where what is shown comes near its mean, the two should come together; not shown.
* What is hidden enters what is seen linearly, noise and doubt as if normal, and the pay is quadratic near the old way. That `loss` is what such a life loses beside one who knows, is by hand.
* Looking and using are apart: what the acts of use show by the way is left out. It can only lower the doubt, but then the loss is no longer shown to be convex.
* A turn has one departure, of rank one. Its covariance over lots is `U t`, and by `mixes` a life lived so loses at least `loss U`; how much more isn't shown. Over many turns that are alike it should be little.
* One hill in the true return. How many lives show its slope is `BamdpHowManyLives`: with `D` directions `U` has some `D²` parts.
* That a normal experiment's worth is concave in its design is well known (design of experiments); the use made of it here is what matters.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace ShapeConvex

variable {d ι Ω : Type*} [Fintype d] [DecidableEq d] [Fintype ι] [Fintype Ω]

/-- What not knowing `x` costs, `S` known of the whole. -/
noncomputable def doubt (S : Matrix d d ℝ) (x : d → ℝ) : ℝ := x ⬝ᵥ S⁻¹ *ᵥ x

lemma sym {S : Matrix d d ℝ} (hS : S.PosDef) (x y : d → ℝ) : x ⬝ᵥ S *ᵥ y = y ⬝ᵥ S *ᵥ x := by
  have h : Sᵀ = S := by simpa [conjTranspose_eq_transpose_of_trivial] using hS.isHermitian.eq
  rw [dotProduct_mulVec, ← mulVec_transpose, h, dotProduct_comm]

lemma back {S : Matrix d d ℝ} (hS : S.PosDef) (x : d → ℝ) : S *ᵥ (S⁻¹ *ᵥ x) = x := by
  rw [mulVec_mulVec, mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 hS.isUnit), one_mulVec]

/-- From below, by any `y`. -/
lemma below {S : Matrix d d ℝ} (hS : S.PosDef) (x y : d → ℝ) : 2 * (x ⬝ᵥ y) - y ⬝ᵥ S *ᵥ y ≤ doubt S x := by
  set z := S⁻¹ *ᵥ x with hz
  have hb : S *ᵥ z = x := back hS x
  have h0 : 0 ≤ (z - y) ⬝ᵥ S *ᵥ (z - y) := by simpa using hS.posSemidef.dotProduct_mulVec_nonneg (z - y)
  rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, sym hS z y, hb] at h0
  unfold doubt
  rw [← hz, dotProduct_comm x z]
  rw [dotProduct_comm x y]
  linarith

/-- And it is reached. -/
lemma reached {S : Matrix d d ℝ} (hS : S.PosDef) (x : d → ℝ) : 2 * (x ⬝ᵥ S⁻¹ *ᵥ x) - (S⁻¹ *ᵥ x) ⬝ᵥ S *ᵥ (S⁻¹ *ᵥ x) = doubt S x := by
  rw [back hS, dotProduct_comm (S⁻¹ *ᵥ x) x]; unfold doubt; ring

/-- **What no linear reader beats.** `w s` were the departures, `v` the noise, `r s` the weight of what was seen at `s`; the left side is the mean square error for a hidden `θ` of covariance `Λ⁻¹`. -/
theorem least {n : ℕ} {Λ : Matrix d d ℝ} (hΛ : Λ.PosDef) (w : Fin n → d → ℝ) {v : ℝ} (hv : 0 < v) (hS : (Λ + ∑ s, v⁻¹ • vecMulVec (w s) (w s)).PosDef) (x : d → ℝ) (r : Fin n → ℝ) :
    doubt (Λ + ∑ s, v⁻¹ • vecMulVec (w s) (w s)) x ≤ doubt Λ (x - ∑ s, r s • w s) + v * ∑ s, r s ^ 2 := by
  rw [← reached hS]
  set y := (Λ + ∑ s, v⁻¹ • vecMulVec (w s) (w s))⁻¹ *ᵥ x
  have h1 := below hΛ (x - ∑ s, r s • w s) y
  have h2 : ∀ s, 2 * (r s * (w s ⬝ᵥ y)) - v⁻¹ * (w s ⬝ᵥ y) ^ 2 ≤ v * r s ^ 2 := fun s => by
    have : 0 ≤ v⁻¹ * (v * r s - w s ⬝ᵥ y) ^ 2 := by positivity
    have e : v⁻¹ * (v * r s - w s ⬝ᵥ y) ^ 2 = v * r s ^ 2 - 2 * (r s * (w s ⬝ᵥ y)) + v⁻¹ * (w s ⬝ᵥ y) ^ 2 := by field_simp; ring
    linarith
  have h3 := sum_le_sum fun s (_ : s ∈ (univ : Finset (Fin n))) => h2 s
  rw [sum_sub_distrib, ← mul_sum, ← mul_sum] at h3
  have e1 : (x - ∑ s, r s • w s) ⬝ᵥ y = x ⬝ᵥ y - ∑ s, r s * (w s ⬝ᵥ y) := by
    rw [sub_dotProduct, sum_dotProduct]; simp only [smul_dotProduct, smul_eq_mul]
  have e2 : y ⬝ᵥ (Λ + ∑ s, v⁻¹ • vecMulVec (w s) (w s)) *ᵥ y = y ⬝ᵥ Λ *ᵥ y + ∑ s, v⁻¹ * (w s ⬝ᵥ y) ^ 2 := by
    rw [add_mulVec, dotProduct_add, sum_mulVec, dotProduct_sum]
    congr 1
    refine sum_congr rfl fun s _ => ?_
    rw [smul_mulVec, dotProduct_smul, vecMulVec_mulVec, smul_eq_mul]
    simp [dotProduct_comm y (w s), pow_two]
  rw [e1] at h1
  rw [e2, mul_sum univ (fun s => r s ^ 2) v]
  linarith [mul_sum univ (fun s => (w s ⬝ᵥ y) ^ 2) v⁻¹]

variable {T : ℕ}

/-- What is known at turn `t`. -/
def known (Λ : Matrix d d ℝ) (U : Fin T → Matrix d d ℝ) (t : Fin T) : Matrix d d ℝ := Λ + ∑ s with s < t, U s

/-- What the life loses. -/
noncomputable def loss (Λ : Matrix d d ℝ) (A : Fin T → Matrix d d ℝ) (x : Fin T → ι → d → ℝ) (U : Fin T → Matrix d d ℝ) : ℝ :=
  ∑ t, ((A t * U t).trace / 2 + ∑ i, doubt (known Λ U t) (x t i))

variable {Λ : Matrix d d ℝ} (hΛ : Λ.PosDef) (A : Fin T → Matrix d d ℝ) (x : Fin T → ι → d → ℝ)
include hΛ

lemma known_pos {U : Fin T → Matrix d d ℝ} (hU : ∀ t, (U t).PosSemidef) (t : Fin T) : (known Λ U t).PosDef :=
  hΛ.add_posSemidef (posSemidef_sum _ fun s _ => hU s)

/-- **At a mean of shapes no more is lost than in the mean of them.** -/
theorem mixes {p : Ω → ℝ} (p0 : ∀ o, 0 ≤ p o) (p1 : ∑ o, p o = 1) {U : Ω → Fin T → Matrix d d ℝ} (hU : ∀ o t, (U o t).PosSemidef) :
    loss Λ A x (fun t => ∑ o, p o • U o t) ≤ ∑ o, p o * loss Λ A x (U o) := by
  have hM : ∀ t, (∑ o, p o • U o t).PosSemidef := fun t => posSemidef_sum _ fun o _ => (hU o t).smul (p0 o)
  have kn : ∀ t, known Λ (fun t => ∑ o, p o • U o t) t = ∑ o, p o • known Λ (U o) t := fun t => by
    simp only [known, smul_add, sum_add_distrib, ← sum_smul, p1, one_smul, smul_sum]
    rw [sum_comm]
  have dt : ∀ t i, doubt (known Λ (fun t => ∑ o, p o • U o t) t) (x t i) ≤ ∑ o, p o * doubt (known Λ (U o) t) (x t i) := fun t i => by
    rw [← reached (known_pos hΛ hM t)]
    set y := (known Λ (fun t => ∑ o, p o • U o t) t)⁻¹ *ᵥ x t i
    have h := sum_le_sum fun o (_ : o ∈ (univ : Finset Ω)) => mul_le_mul_of_nonneg_left (below (known_pos hΛ (hU o) t) (x t i) y) (p0 o)
    refine le_trans (le_of_eq ?_) h
    rw [kn, sum_mulVec, dotProduct_sum]
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, p1, one_mul, smul_mulVec, dotProduct_smul, smul_eq_mul]
  have tr : ∀ t, (∑ o, A t * p o • U o t).trace / 2 = ∑ o, p o * ((A t * U o t).trace / 2) := fun t => by
    rw [trace_sum, sum_div]
    exact sum_congr rfl fun o _ => by rw [Matrix.mul_smul, trace_smul, smul_eq_mul]; ring
  unfold loss
  simp only [mul_sum]
  rw [sum_comm]
  refine sum_le_sum fun t _ => ?_
  simp only [mul_add, sum_add_distrib, mul_sum]
  rw [tr, sum_comm (s := (univ : Finset Ω))]
  exact add_le_add le_rfl (sum_le_sum fun i _ => dt t i)

/-- **No false top.** -/
theorem no_false_top {U U' : Fin T → Matrix d d ℝ} (hU : ∀ t, (U t).PosSemidef) (hU' : ∀ t, (U' t).PosSemidef)
    (still : ∃ e : ℝ, 0 < e ∧ e ≤ 1 ∧ loss Λ A x U ≤ loss Λ A x (fun t => (1 - e) • U t + e • U' t)) : loss Λ A x U ≤ loss Λ A x U' := by
  obtain ⟨e, e0, e1, h⟩ := still
  have m := mixes hΛ A x (p := fun o : Bool => if o then e else 1 - e) (fun o => by cases o <;> simp <;> linarith) (by simp) (U := fun o => if o then U' else U) (fun o => by cases o <;> simpa using by assumption)
  simp only [Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false] at m
  have c : (fun t => e • U' t + (1 - e) • U t) = fun t => (1 - e) • U t + e • U' t := funext fun t => add_comm _ _
  rw [c] at m
  have := h.trans m
  nlinarith

/-- **Early.** -/
theorem early {n : ℕ} (A : Matrix d d ℝ) (x : Fin (n + 1) → ι → d → ℝ) {U : Fin (n + 1) → Matrix d d ℝ} (hU : ∀ t, (U t).PosSemidef) :
    loss Λ (fun _ => A) x (fun t => if t = 0 then ∑ s, U s else 0) ≤ loss Λ (fun _ => A) x U := by
  have hE : ∀ t : Fin (n + 1), (if t = 0 then ∑ s, U s else 0 : Matrix d d ℝ).PosSemidef := fun t => by
    split_ifs
    · exact posSemidef_sum _ fun s _ => hU s
    · exact PosSemidef.zero
  unfold loss
  rw [sum_add_distrib, sum_add_distrib]
  refine add_le_add (le_of_eq ?_) (sum_le_sum fun t _ => sum_le_sum fun i _ => ?_)
  · rw [← sum_div, ← sum_div, ← trace_sum, ← trace_sum, ← Matrix.mul_sum, ← Matrix.mul_sum, sum_ite_eq' univ (0 : Fin (n + 1))]
    simp
  · rw [← reached (known_pos hΛ hE t)]
    set y := (known Λ (fun t => if t = 0 then ∑ s, U s else 0) t)⁻¹ *ᵥ x t i
    refine le_trans (sub_le_sub_left ?_ _) (below (known_pos hΛ hU t) (x t i) y)
    have more : ∀ M : Matrix d d ℝ, M.PosSemidef → 0 ≤ y ⬝ᵥ M *ᵥ y := fun M hM => by simpa using hM.dotProduct_mulVec_nonneg y
    simp only [known, add_mulVec, dotProduct_add]
    refine add_le_add le_rfl ?_
    by_cases t0 : t = 0
    · subst t0; simp
    · have : (∑ s with s < t, if s = 0 then ∑ s, U s else 0) = ∑ s, U s := by
        rw [sum_ite_eq' _ (0 : Fin (n + 1))]
        simp [Fin.pos_iff_ne_zero.2 t0]
      rw [this, sum_mulVec, sum_mulVec, dotProduct_sum, dotProduct_sum]
      exact sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun s _ _ => more _ (hU s)

end ShapeConvex
end Bamdp
#print axioms Bamdp.ShapeConvex.least
#print axioms Bamdp.ShapeConvex.mixes
#print axioms Bamdp.ShapeConvex.no_false_top
#print axioms Bamdp.ShapeConvex.early
