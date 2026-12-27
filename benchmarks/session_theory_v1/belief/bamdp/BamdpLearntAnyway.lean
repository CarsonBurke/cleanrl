import BamdpWorthOfLearning
import Mathlib.Analysis.Matrix.Order

/-!
# What will be learnt anyway needn't be paid for

`BamdpWorthOfLearning` prices a look by `M`, what knowing is worth by direction, and had it only for a last look: turns left times the bend `K` of one turn. But a life goes on learning. Let the keys to come be set, `f`, let a turn cost `tr (K P)` for what is unsure in it, and let `cost n P` be the sum over `n` turns, `P` going down by the best write at each. The recursion and the two bounds are the reader's.

* `M`: `M 0 = 0`, `M (n + 1) = K + Aᵀ M n A`, `A = 1 - g fᵀ` the way the write at that turn draws the weights in. So `M` is found going back over the keys to come, from what the memory holds and `K` alone.
* `at_most`: from any other `P'` at the same keys, `cost n P' ≤ cost n P + tr (M P (P' - P))`.
* `look`: so what a look is worth, `P` going to `P'`, lies between `tr (M P (P - P'))` and `tr (M P' (P - P'))`. To go by `M` at what is held now never says too much.

**Reading.** By the reader, one key at every turn, all numbers 1: with 1000 turns left a look is worth 1.00, `M` says .82 and turns times bend 500. The other way round, where the turn to come joins two directions, a look at a direction that is of no use by itself can be worth 48 where turns times bend says nought.

## Limits

* The keys to come must not hang on what is learnt. Where they do, value isn't of this shape. This is so in every body where news changes the way taken, so `M` is a part of the answer and not the whole of it.
* `K` is the same at every turn here and has no corners (`BamdpWorthOfSwitching`).
-/

namespace BamdpLearntAnyway

open Finset Matrix BamdpWorthOfLearning
open scoped MatrixOrder

variable {k : Type*} [Fintype k] [DecidableEq k]

/-- How a write of gain `g` at key `f` draws the weights in. -/
def draws (g f : k → ℝ) : Matrix k k ℝ := 1 - vecMulVec g f

/-- What is unsure after a write of any gain. -/
def after (v : ℝ) (g f : k → ℝ) (P : Matrix k k ℝ) : Matrix k k ℝ :=
  draws g f * P * (draws g f)ᵀ + v • vecMulVec g g

/-- The gain of the best write. -/
noncomputable def gain (v : ℝ) (P : Matrix k k ℝ) (f : k → ℝ) : k → ℝ := (width v P f)⁻¹ • (P *ᵥ f)

/-- What being unsure costs over `n` turns, each write the best. `f n` is the key with `n` turns after it. -/
noncomputable def cost (v : ℝ) (K : Matrix k k ℝ) (f : ℕ → k → ℝ) : ℕ → Matrix k k ℝ → ℝ
  | 0, _ => 0
  | n + 1, P => (K * P).trace + cost v K f n (left v P (f n))

/-- What knowing is worth, by direction, with `n` turns left. -/
noncomputable def M (v : ℝ) (K : Matrix k k ℝ) (f : ℕ → k → ℝ) : ℕ → Matrix k k ℝ → Matrix k k ℝ
  | 0, _ => 0
  | n + 1, P => K + (draws (gain v P (f n)) (f n))ᵀ * M v K f n (left v P (f n))
      * draws (gain v P (f n)) (f n)

variable {v : ℝ} {K P P' : Matrix k k ℝ}

/-- What another gain leaves unsure beside the best. -/
lemma after_eq (hP : Pᵀ = P) (g f : k → ℝ) (hs : width v P f ≠ 0) :
    after v g f P = left v P f
      + width v P f • vecMulVec (g - gain v P f) (g - gain v P f) := by
  have h1 : vecMulVec g f * P = vecMulVec g (P *ᵥ f) := by
    rw [vecMulVec_mul, ← mulVec_transpose, hP]
  have h2 : P * vecMulVec f g = vecMulVec (P *ᵥ f) g := mul_vecMulVec _ _ _
  have h3 : vecMulVec g f * P * vecMulVec f g = (f ⬝ᵥ P *ᵥ f) • vecMulVec g g := by
    rw [h1, vecMulVec_mul_vecMulVec, dotProduct_comm]
    ext i j; simp [vecMulVec_apply]; ring
  have h4 : after v g f P = P - vecMulVec (P *ᵥ f) g - vecMulVec g (P *ᵥ f)
      + width v P f • vecMulVec g g := by
    rw [after, draws, transpose_sub, transpose_one, transpose_vecMulVec, Matrix.sub_mul,
      Matrix.one_mul, Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul, h2, h3, h1, width, add_smul]
    abel
  rw [h4, left]
  ext i j
  simp only [gain, Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, vecMulVec_apply, Pi.sub_apply, Pi.smul_apply,
    smul_eq_mul]
  field_simp
  ring

lemma after_gain (hP : Pᵀ = P) (f : k → ℝ) (hs : width v P f ≠ 0) :
    after v (gain v P f) f P = left v P f := by
  rw [after_eq hP _ f hs, sub_self]
  ext i j; simp

omit [Fintype k] [DecidableEq k] in
lemma sym (h : P.PosSemidef) : Pᵀ = P := by simpa using h.isHermitian.eq

omit [DecidableEq k] in
lemma wide (hv : 0 < v) (h : P.PosSemidef) (f : k → ℝ) : 0 < width v P f := by
  have := h.dotProduct_mulVec_nonneg f
  simp only [star_trivial] at this
  rw [width]; linarith

omit [Fintype k] [DecidableEq k] in
lemma square (g : k → ℝ) : (vecMulVec g g).PosSemidef := by
  simpa using posSemidef_vecMulVec_self_star g

lemma after_pos (hv : 0 < v) (h : P.PosSemidef) (g f : k → ℝ) : (after v g f P).PosSemidef := by
  have := h.mul_mul_conjTranspose_same (draws g f)
  rw [conjTranspose_eq_transpose_of_trivial] at this
  exact this.add ((square g).smul hv.le)

lemma left_pos (hv : 0 < v) (h : P.PosSemidef) (f : k → ℝ) : (left v P f).PosSemidef := by
  rw [← after_gain (sym h) f (wide hv h f).ne']
  exact after_pos hv h _ _

/-- Two that are nowhere below nought have a trace that isn't either. -/
lemma trace_pos {D : Matrix k k ℝ} (hK : K.PosSemidef) (hD : D.PosSemidef) : 0 ≤ (K * D).trace := by
  obtain ⟨B, rfl⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.1 hK.nonneg
  rw [star_eq_conjTranspose]
  rw [Matrix.mul_assoc, trace_mul_comm]
  exact (hD.mul_mul_conjTranspose_same B).trace_nonneg

/-- **With other writes, and more unsure to begin with, no less is lost.** One turn of it. -/
lemma less (hv : 0 < v) (h : P'.PosSemidef) {Q : Matrix k k ℝ} (hQ : (Q - P').PosSemidef)
    (g f : k → ℝ) : (after v g f Q - left v P' f).PosSemidef := by
  have e : after v g f Q - left v P' f = draws g f * (Q - P') * (draws g f)ᵀ
      + width v P' f • vecMulVec (g - gain v P' f) (g - gain v P' f) := by
    have := after_eq (v := v) (sym h) g f (wide hv h f).ne'
    rw [← sub_eq_iff_eq_add'] at this
    rw [← this, after, after, Matrix.mul_sub, Matrix.sub_mul]
    abel
  rw [e]
  have := hQ.mul_mul_conjTranspose_same (draws g f)
  rw [conjTranspose_eq_transpose_of_trivial] at this
  exact this.add ((square _).smul (wide hv h f).le)

/-- **The cost from elsewhere is at most what `M` says from here.** -/
theorem at_most (hv : 0 < v) (hK : K.PosSemidef) (f : ℕ → k → ℝ) (n : ℕ) :
    ∀ {P P' Q : Matrix k k ℝ}, P.PosSemidef → P'.PosSemidef → (Q - P').PosSemidef →
      cost v K f n P' ≤ cost v K f n P + (M v K f n P * (Q - P)).trace := by
  induction n with
  | zero => intro P P' Q _ _ _; simp [cost, M]
  | succ n ih =>
    intro P P' Q hP hP' hQ
    set g := gain v P (f n)
    have i := ih (left_pos hv hP (f n)) (left_pos hv hP' (f n)) (less hv hP' hQ g (f n))
    have t := trace_pos hK hQ
    rw [Matrix.mul_sub, trace_sub] at t
    have e : after v g (f n) Q - left v P (f n) = draws g (f n) * (Q - P) * (draws g (f n))ᵀ := by
      rw [← after_gain (sym hP) (f n) (wide hv hP (f n)).ne', after, after, Matrix.mul_sub,
        Matrix.sub_mul]
      abel
    have c : (M v K f n (left v P (f n)) * (draws g (f n) * (Q - P) * (draws g (f n))ᵀ)).trace
        = ((draws g (f n))ᵀ * M v K f n (left v P (f n)) * draws g (f n) * (Q - P)).trace := by
      rw [← Matrix.mul_assoc, trace_mul_comm]
      simp only [Matrix.mul_assoc]
    rw [e, c] at i
    have m : (M v K f (n + 1) P * (Q - P)).trace = (K * Q).trace - (K * P).trace
        + ((draws g (f n))ᵀ * M v K f n (left v P (f n)) * draws g (f n) * (Q - P)).trace := by
      rw [M, Matrix.add_mul, trace_add, Matrix.mul_sub K, trace_sub]
    rw [m, cost, cost]
    linarith

/-- **What a look is worth lies between `M` before it and `M` after it.** -/
theorem look (hv : 0 < v) (hK : K.PosSemidef) (f : ℕ → k → ℝ) (n : ℕ) (hP : P.PosSemidef)
    (hP' : P'.PosSemidef) :
    (M v K f n P * (P - P')).trace ≤ cost v K f n P - cost v K f n P' ∧
      cost v K f n P - cost v K f n P' ≤ (M v K f n P' * (P - P')).trace := by
  have z : ∀ X : Matrix k k ℝ, (X - X).PosSemidef := fun X => by rw [sub_self]; exact PosSemidef.zero
  have h1 := at_most hv hK f n hP hP' (z P')
  have h2 := at_most hv hK f n hP' hP (z P)
  have e : (M v K f n P * (P' - P)).trace = -(M v K f n P * (P - P')).trace := by
    rw [← neg_sub P P', Matrix.mul_neg, trace_neg]
  constructor <;> linarith

end BamdpLearntAnyway

#print axioms BamdpLearntAnyway.after_eq
#print axioms BamdpLearntAnyway.at_most
#print axioms BamdpLearntAnyway.look
