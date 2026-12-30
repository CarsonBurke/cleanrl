import Mathlib.Analysis.InnerProductSpace.Orthonormal
import Mathlib.Tactic

/-!
# What r numbers can hold, and what a held thing cannot tell you

`explained_le_top`: each habit `i` wants its own direction `u i` of the past and pays `w i` for the
share of that direction which the memory keeps. However the r numbers are written (any subspace with
orthonormal basis `v`), the pay is at most that of the r best habits. `held_attains`: holding them
attains it.

`stays_too` / `leave_or_lose`: a rule whose held thing shows the same in two bodies behaves the same in
both, so if it never lets go where that thing is best it never lets go where it is second best.

`write_order_free`: evidence kept as a sum does not depend on the order of the rows.
-/

open Finset BigOperators

namespace SmallMemoryCeiling

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The share of direction `x` kept by a memory with orthonormal basis `v`. -/
noncomputable def kept {r : ℕ} (v : Fin r → E) (x : E) : ℝ := ∑ j, (inner ℝ (v j) x) ^ 2

theorem kept_nonneg {r : ℕ} (v : Fin r → E) (x : E) : 0 ≤ kept v x :=
  sum_nonneg fun _ _ => sq_nonneg _

theorem kept_le_one {r : ℕ} {v : Fin r → E} (hv : Orthonormal ℝ v) {x : E} (hx : ‖x‖ = 1) :
    kept v x ≤ 1 := by
  have h := hv.sum_inner_products_le (x := x) (s := univ)
  simpa [kept, hx, sq_abs] using h

theorem kept_total {M r : ℕ} {v : Fin r → E} {u : Fin M → E} (hv : Orthonormal ℝ v)
    (hu : Orthonormal ℝ u) : ∑ i, kept v (u i) ≤ r := by
  unfold kept
  rw [sum_comm]
  calc ∑ j, ∑ i, (inner ℝ (v j) (u i)) ^ 2 ≤ ∑ _j : Fin r, (1 : ℝ) := by
        refine sum_le_sum fun j _ => ?_
        have h := hu.sum_inner_products_le (x := v j) (s := univ)
        simpa [hv.1 j, sq_abs, real_inner_comm] using h
    _ = r := by simp

/-- No way of writing r numbers earns more than the r best habits `S`. -/
theorem explained_le_top {M r : ℕ} {v : Fin r → E} {u : Fin M → E} (hv : Orthonormal ℝ v)
    (hu : Orthonormal ℝ u) (w : Fin M → ℝ) (S : Finset (Fin M)) (hS : S.card = r) (t : ℝ)
    (ht : 0 ≤ t) (hin : ∀ i ∈ S, t ≤ w i) (hout : ∀ i ∉ S, w i ≤ t) :
    ∑ i, w i * kept v (u i) ≤ ∑ i ∈ S, w i := by
  have key : ∀ i, w i * kept v (u i) ≤ t * kept v (u i) + if i ∈ S then w i - t else 0 := by
    intro i
    have h0 := kept_nonneg v (u i)
    have h1 := kept_le_one hv (hu.1 i)
    by_cases h : i ∈ S
    · simp only [h, ite_true]; nlinarith [hin i h]
    · simp only [h, ite_false]; nlinarith [hout i h]
  have hs := sum_le_sum fun i (_ : i ∈ univ) => key i
  rw [sum_add_distrib, ← mul_sum, sum_ite_mem, univ_inter, sum_sub_distrib, sum_const, hS,
    nsmul_eq_mul] at hs
  nlinarith [mul_le_mul_of_nonneg_left (kept_total hv hu) ht]

/-- Holding habits `e 0, …, e (r-1)` themselves earns exactly their pay. -/
theorem held_attains {M r : ℕ} {u : Fin M → E} (hu : Orthonormal ℝ u) (w : Fin M → ℝ)
    (e : Fin r ↪ Fin M) : ∑ i, w i * kept (u ∘ e) (u i) = ∑ j, w (e j) := by
  unfold kept
  simp_rw [mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  rw [sum_eq_single (e j)]
  · simp [hu.1 (e j)]
  · intro i _ hi
    simp [hu.2 (Ne.symm hi)]
  · simp

/-- What a rule has seen after `n` turns when body `b` shows `b a n` for held thing `a`. -/
def seen {A O : Type*} (rule : List O → A) (b : A → ℕ → O) : ℕ → List O
  | 0 => []
  | n + 1 => b (rule (seen rule b n)) n :: seen rule b n

/-- If `a` shows the same in both bodies and the rule never leaves `a` in the first, it has seen, and so
does, exactly the same in the second. -/
theorem stays_too {A O : Type*} (rule : List O → A) (b b' : A → ℕ → O) (a : A)
    (same : ∀ n, b a n = b' a n) (stay : ∀ n, rule (seen rule b n) = a) (n : ℕ) :
    seen rule b' n = seen rule b n ∧ rule (seen rule b' n) = a := by
  induction n with
  | zero => exact ⟨rfl, stay 0⟩
  | succ n ih =>
    have h : seen rule b' (n + 1) = seen rule b (n + 1) := by
      simp only [seen]
      rw [ih.1, stay n, same n]
    exact ⟨h, h ▸ stay (n + 1)⟩

/-- Either the rule lets go of `a` where `a` pays, or it loses the whole gap every turn where it does not. -/
theorem leave_or_lose {A O : Type*} (rule : List O → A) (b b' : A → ℕ → O) (a : A)
    (same : ∀ n, b a n = b' a n) (pay' : A → ℝ) (best gap : ℝ) (hgap : best - pay' a = gap) :
    (∃ n, rule (seen rule b n) ≠ a) ∨
      ∀ T : ℕ, ∑ n ∈ range T, (best - pay' (rule (seen rule b' n))) = T * gap := by
  by_cases h : ∃ n, rule (seen rule b n) ≠ a
  · exact Or.inl h
  · push Not at h
    refine Or.inr fun T => ?_
    simp [(stays_too rule b b' a same h _).2, hgap]

/-- Evidence kept as a sum over rows does not depend on their order. -/
theorem write_order_free {R V : Type*} [AddCommMonoid V] (ev : R → V) {l l' : List R}
    (h : l.Perm l') : (l.map ev).sum = (l'.map ev).sum :=
  (h.map ev).sum_eq

#print axioms explained_le_top
#print axioms held_attains
#print axioms leave_or_lose
#print axioms write_order_free

end SmallMemoryCeiling
