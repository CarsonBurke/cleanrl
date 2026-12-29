import Mathlib.Tactic
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

/-!
# What agrees at short lengths agrees at every length

One rule is held. `r` is the mean pay of a turn as a function of place and act,
`P` takes a function to its mean at the next place under the rule, and
`V h` is the pay of `h` turns, so `V (h+1) = r + P (V h)`.

If the worth at one more length is a mix of those before it, then the worths up
to there are closed under `P`, and hold the worth at every length. So a linear
reading that vanishes on the short lengths (for instance "this place less a
given mix of lived places") vanishes at all of them.

The rule is held: a best choice inside the recursion is not linear, and nothing
here covers it. Nothing here says that a relation seen on lived rows holds
elsewhere; it says how many lengths have to be asked once it does.
-/

open Submodule Module
namespace AllLengths

variable {K E F : Type*} [Field K] [AddCommGroup E] [Module K E] [AddCommGroup F] [Module K F]
variable (P : E →ₗ[K] E) (r : E)

/-- Pay of `h` turns under the held rule. -/
def V : ℕ → E
  | 0 => 0
  | h + 1 => r + P (V h)

/-- All mixes of the worths at lengths up to `n`. -/
def S (n : ℕ) : Submodule K E := span K (V P r '' Set.Iic n)

lemma mem {n h : ℕ} (hn : h ≤ n) : V P r h ∈ S P r n := subset_span ⟨h, hn, rfl⟩

lemma step (h : ℕ) : P (V P r h) = V P r (h + 1) - V P r 1 := by simp [V]

lemma first {n : ℕ} (hc : V P r (n + 1) ∈ S P r n) : V P r 1 ∈ S P r n := by
  cases n with
  | zero => exact hc
  | succ n => exact mem P r (by omega)

/-- Closed: the mean at the next place of any mix is again a mix. -/
theorem closed {n : ℕ} (hc : V P r (n + 1) ∈ S P r n) {f : E} (hf : f ∈ S P r n) :
    P f ∈ S P r n := by
  have : S P r n ≤ (S P r n).comap P := by
    refine span_le.2 ?_
    rintro _ ⟨j, hj, rfl⟩
    have hj : j ≤ n := hj
    change P (V P r j) ∈ S P r n
    rw [step]
    refine sub_mem ?_ (first P r hc)
    rcases hj.lt_or_eq with h | rfl
    · exact mem P r h
    · exact hc
  exact this hf

theorem every_length {n : ℕ} (hc : V P r (n + 1) ∈ S P r n) (h : ℕ) : V P r h ∈ S P r n := by
  induction h with
  | zero => exact mem P r (Nat.zero_le n)
  | succ h ih =>
    have := add_mem (closed P r hc ih) (first P r hc)
    rwa [step, sub_add_cancel] at this

/-- Short to long: a linear reading that is nought up to `n` is nought always. -/
theorem short_to_long {n : ℕ} (hc : V P r (n + 1) ∈ S P r n) (l : E →ₗ[K] F)
    (hl : ∀ j ≤ n, l (V P r j) = 0) (h : ℕ) : l (V P r h) = 0 := by
  have : S P r n ≤ LinearMap.ker l := by
    refine span_le.2 ?_
    rintro _ ⟨j, hj, rfl⟩
    exact hl j hj
  exact this (every_length P r hc h)

/-- If all worths lie in some space of dimension `d`, a length up to `d` will do. -/
theorem exists_length (W : Submodule K E) [FiniteDimensional K W] (hW : ∀ h, V P r h ∈ W) :
    ∃ n ≤ finrank K W, V P r (n + 1) ∈ S P r n := by
  by_contra hno
  push Not at hno
  have hle (n : ℕ) : S P r n ≤ W := span_le.2 (by rintro _ ⟨j, _, rfl⟩; exact hW j)
  have grow : ∀ n ≤ finrank K W + 1, n ≤ finrank K (S P r n) := by
    intro n
    induction n with
    | zero => intro _; exact Nat.zero_le _
    | succ n ih =>
      intro hn
      have : FiniteDimensional K (S P r (n + 1)) := finiteDimensional_of_le (hle _)
      have hlt : S P r n < S P r (n + 1) :=
        lt_of_le_of_ne (span_mono (Set.image_mono (Set.Iic_subset_Iic.2 (Nat.le_succ n))))
          fun he => hno n (by omega) (he ▸ mem P r le_rfl)
      have := finrank_lt_finrank_of_lt hlt
      have := ih (by omega)
      omega
  have h1 := grow _ le_rfl
  have h2 := finrank_mono (hle (finrank K W + 1))
  omega

/-- One length alone does not do: agreement at length two, not at one or three. -/
theorem one_length_is_not_enough :
    ∃ (P : (Fin 3 → ℚ) →ₗ[ℚ] (Fin 3 → ℚ)) (r : Fin 3 → ℚ) (l : (Fin 3 → ℚ) →ₗ[ℚ] ℚ),
      l (V P r 2) = 0 ∧ l (V P r 1) ≠ 0 ∧ l (V P r 3) ≠ 0 := by
  let g : Fin 3 → Fin 3 := fun i => if i = 1 then 1 else 2
  let r : Fin 3 → ℚ := fun i => if i = 0 then 2 else if i = 1 then 1 else 0
  have h0 (i : Fin 3) : V (LinearMap.funLeft ℚ ℚ g) r 0 i = 0 := rfl
  have hs (h : ℕ) (i : Fin 3) : V (LinearMap.funLeft ℚ ℚ g) r (h + 1) i
      = r i + V (LinearMap.funLeft ℚ ℚ g) r h (g i) := rfl
  refine ⟨LinearMap.funLeft ℚ ℚ g, r,
    (LinearMap.proj 0 : (Fin 3 → ℚ) →ₗ[ℚ] ℚ) - LinearMap.proj 1, ?_, ?_, ?_⟩ <;>
    simp only [LinearMap.sub_apply, LinearMap.proj_apply, hs, h0] <;> norm_num [g, r]

end AllLengths

#print axioms AllLengths.closed
#print axioms AllLengths.every_length
#print axioms AllLengths.short_to_long
#print axioms AllLengths.exists_length
#print axioms AllLengths.one_length_is_not_enough
