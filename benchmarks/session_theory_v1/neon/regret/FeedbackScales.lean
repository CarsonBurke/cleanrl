import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Reflection traps and two balances on the same feedback record

Deterministic readers with pointwise equivariance are distinct from
symmetric laws on acts. Observation at the neutral act is fixed by
reflection. The write need only preserve symmetry on those rows.

Scalar contractions of the vector drift identities are named in the
theorem comments. Probabilistic arguments are in NOTES_RULE.
-/

namespace FeedbackScales
noncomputable section
open Finset

section Symmetry
variable {W A O : Type*}

def course (init : W) (read : ℕ → W → A) (write : ℕ → W → A → O → W)
    (obs : ℕ → W → A → O) : ℕ → W
  | 0 => init
  | n+1 =>
    let w := course init read write obs n
    write n w (read n w) (obs n w (read n w))

/-- Abstract closure of the neutral history, with time-dependent
reader and write. The hidden state or a fixed seed can be included
in the observation mechanism. -/
theorem neutral (init : W) (read : ℕ → W → A) (write : ℕ → W → A → O → W)
    (obs : ℕ → W → A → O) (zero : A) (P : ℕ → W → Prop)
    (start : P 0 init)
    (only : ∀ n w, P n w → read n w = zero)
    (keep : ∀ n w, P n w → P (n+1) (write n w zero (obs n w zero))) (t : ℕ) :
    P t (course init read write obs t) ∧ read t (course init read write obs t) = zero := by
  suffices h : P t (course init read write obs t) from ⟨h, only t _ h⟩
  induction t with
  | zero => exact start
  | succ t ih =>
    rw [course]
    dsimp only
    rw [only t _ ih]
    exact keep t _ ih

theorem reflection (init : W) (read : ℕ → W → A) (write : ℕ → W → A → O → W)
    (obs : ℕ → W → A → O) (zero : A) (J : W → W) (R : A → A)
    (start : J init = init)
    (fixed : ∀ a, R a = a → a = zero)
    (equiv : ∀ n w, R (read n w) = read n (J w))
    (keep : ∀ n w, J w = w → J (write n w zero (obs n w zero)) =
      write n w zero (obs n w zero)) (t : ℕ) :
    read t (course init read write obs t) = zero := by
  have only (n : ℕ) (w : W) (h : J w = w) : read n w = zero :=
    fixed _ ((equiv n w).trans (congrArg (read n) h))
  exact (neutral init read write obs zero (fun _ w => J w = w) start only keep t).2

/-- Alternative behavioral premise: a strict immediate deficit
and no positive relative continuation term on neutral histories. -/
theorem strict_gap (gain future : A → ℝ) (zero a : A)
    (strict : ∀ b, b ≠ zero → gain b < gain zero)
    (flat : ∀ b, future b ≤ future zero)
    (opt : gain zero + future zero ≤ gain a + future a) : a = zero := by
  by_contra h
  exact (not_lt_of_ge opt) (add_lt_add_of_lt_of_le (strict a h) (flat a))
/-- Neutrality at birth is not enough. The joint condition on
belief and relative continuation scores has to survive neutral data.
The reader need not be equivariant in this version. -/
theorem zero_valuation (init : W) (read : ℕ → W → A) (write : ℕ → W → A → O → W)
    (obs : ℕ → W → A → O) (zero : A) (P : ℕ → W → Prop)
    (gain future : ℕ → W → A → ℝ)
    (start : P 0 init)
    (keep : ∀ n w, P n w → P (n+1) (write n w zero (obs n w zero)))
    (strict : ∀ n w, P n w → ∀ a, a ≠ zero → gain n w a < gain n w zero)
    (flat : ∀ n w, P n w → ∀ a, future n w a ≤ future n w zero)
    (opt : ∀ n w, gain n w zero + future n w zero ≤
      gain n w (read n w) + future n w (read n w)) (t : ℕ) :
    read t (course init read write obs t) = zero := by
  exact (neutral init read write obs zero P start
    (fun n w h => strict_gap _ _ _ _ (strict n w h) (flat n w h) (opt n w)) keep t).2

#print axioms zero_valuation

/-- A symmetric distribution can have no mass at the fixed point. -/
theorem symmetry_in_law (f : ℝ → ℝ) :
    (f 1 + f (-1))/2 = (f (-1) + f 1)/2 := by ring

end Symmetry

/-- Squared error before and after projecting on a unit row.
p = zᵀe, a = uε, b = zᵀv. The post-projection error component
is a. Taking expectations yields the two balances. -/
theorem balances (p a b : ℝ) :
    (a^2-p^2) + (a-p)^2 = 2*a^2 - 2*a*p ∧
    (a*(a-p)-p*b) - (a-p)*b = a^2-a*(p+b) := by
  constructor <;> ring

/-- e⁺=e+zδ−η, v⁺=v−zb+Hzδ. Arguments Hez, h, ηHe, ηHz,
ηv, ηz and ηHη stand for the corresponding inner products.
This is the change in eᵀHe−2eᵀv for any fixed symmetric H. -/
theorem directional (p a b Hez h ηHe ηHz ηv ηz ηHη : ℝ) :
    let δ := a-p
    let energyChange := 2*δ*Hez + δ^2*h - 2*ηHe - 2*δ*ηHz + ηHη
    let crossChange := -p*b + δ*Hez + δ^2*h - ηv + b*ηz - δ*ηHz
    energyChange - 2*crossChange + δ^2*h + 2*δ*b =
      2*a*b + ηHη + 2*(ηv-b*ηz-ηHe) := by
  dsimp only
  ring

/-- The finite boundary matters even when the measurement itself
is noise-free. This telescopes for any sequence of actual writes. -/
theorem telescope (B row correction : ℕ → ℝ) (d : ℝ)
    (h : ∀ t, B (t+1)-B t + row t = d+correction t) (n : ℕ) :
    (∑ t ∈ range n, row t) - n*d = B 0 - B n + ∑ t ∈ range n, correction t := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ, Nat.cast_succ]
    linarith only [ih, h n]

/-- In scalar direct observations, covariance of the posterior
derivative with the newest measured difference. r = 1. -/
theorem derivative_test (p g : ℝ) (hp : 0 < p) :
    (1+g)/(1+p)^2*(1+p) - (1-p/(1+p))*g = 1/(1+p) := by
  field_simp
  ring

#print axioms neutral
#print axioms reflection
#print axioms strict_gap
#print axioms symmetry_in_law
#print axioms balances
#print axioms directional
#print axioms telescope
#print axioms derivative_test
end
end FeedbackScales
