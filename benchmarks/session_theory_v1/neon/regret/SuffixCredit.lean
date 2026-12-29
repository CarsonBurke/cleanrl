import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.Basic

/-!
# One advantage equation per turn from a single return

Turn i has i later turns, numbered 0 through i−1. In the intended real
L² space all histories include the learner's own writes. V is the true
value of the given course. A is its centered advantage and L the landing
innovation. The conditional mean of L is zero given the action, and the
mean of A is zero given the history before acting. Theorems below state
exactly which of the resulting orthogonalities are used.

A future control C may be zero or a centered previous forecast recorded
at the time of acting. It changes label noise. It does not change the
population minimizer of the linear score. Its use does not turn suffixes
from a shared history into independent samples.
-/

open Finset
open scoped RealInnerProductSpace
namespace SuffixCredit
noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

structure Course (E : Type*) [NormedAddCommGroup E] where
  r : ℕ → E
  V : ℕ → E
  A : ℕ → E
  L : ℕ → E
  anchor : V 0 = 0
  row : ∀ i, r i = V (i+1) - V i + A i + L i

variable (q : Course E) (C : ℕ → E)

def block (i : ℕ) : E := q.A i - C i + q.L i

def noise (n : ℕ) : E := ∑ i ∈ range n, block q C i

def label (i : ℕ) : E :=
  (∑ j ∈ range (i+1), q.r j) - ∑ j ∈ range i, C j

omit [InnerProductSpace ℝ E] in
theorem return_eq (n : ℕ) :
    (∑ i ∈ range n, q.r i) - (∑ i ∈ range n, C i) = q.V n + noise q C n := by
  unfold noise
  induction n with
  | zero => simp [q.anchor]
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ, sum_range_succ, q.row n, block]
    rw [sub_eq_iff_eq_add.mp ih]
    abel

omit [InnerProductSpace ℝ E] in
theorem label_eq (i : ℕ) :
    label q C i = q.V (i+1) + q.A i + q.L i + noise q C i := by
  rw [label, sum_range_succ, q.row i, sub_eq_iff_eq_add.mp (return_eq q C i)]
  abel

theorem noise_energy
    (within : ∀ i, ⟪q.A i - C i, q.L i⟫ = 0)
    (across : ∀ i j, j < i → ⟪block q C i, block q C j⟫ = 0) (n : ℕ) :
    ‖noise q C n‖^2 = ∑ i ∈ range n, (‖q.A i - C i‖^2 + ‖q.L i‖^2) := by
  induction n with
  | zero => simp [noise]
  | succ n ih =>
    have orth : ⟪noise q C n, block q C n⟫ = 0 := by
      rw [real_inner_comm, noise, inner_sum]
      exact sum_eq_zero fun j hj => across n j (mem_range.mp hj)
    have step : noise q C (n+1) = noise q C n + block q C n := sum_range_succ _ _
    rw [step, norm_add_sq_real, orth, ih, sum_range_succ, block, norm_add_sq_real,
      within n]
    ring

/-- Only the current landing news and the later blocks remain. -/
theorem label_energy (i : ℕ)
    (within : ∀ t, ⟪q.A t - C t, q.L t⟫ = 0)
    (across : ∀ t j, j < t → ⟪block q C t, block q C j⟫ = 0)
    (future : ∀ j < i, ⟪q.L i, block q C j⟫ = 0) :
    ‖label q C i - (q.V (i+1) + q.A i)‖^2 =
      ‖q.L i‖^2 + ∑ j ∈ range i, (‖q.A j - C j‖^2 + ‖q.L j‖^2) := by
  have orth : ⟪q.L i, noise q C i⟫ = 0 := by
    rw [noise, inner_sum]
    exact sum_eq_zero fun j hj => future j (mem_range.mp hj)
  rw [label_eq, add_assoc (q.V (i+1) + q.A i), add_sub_cancel_left, norm_add_sq_real,
    orth, noise_energy q C within across]
  ring

/-- Only the cross moment with the label is needed in this score,
even if the control is itself being learned. -/
def score (a z : E) := ‖a‖^2 - 2 * ⟪a, z⟫

theorem score_eq (i : ℕ) (a b : E)
    (centered : ⟪a, q.V (i+1) - b⟫ = 0)
    (landing : ⟪a, q.L i⟫ = 0)
    (future : ∀ j < i, ⟪a, block q C j⟫ = 0) :
    score a (label q C i - b) = ‖a - q.A i‖^2 - ‖q.A i‖^2 := by
  have orth : ⟪a, noise q C i⟫ = 0 := by
    rw [noise, inner_sum]
    exact sum_eq_zero fun j hj => future j (mem_range.mp hj)
  rw [inner_sub_right] at centered
  rw [score, label_eq, inner_sub_right, inner_add_right, inner_add_right,
    inner_add_right, landing, orth, norm_sub_sq_real]
  linarith

/-- The same population cost as the sum of advantage errors, up to a
constant independent of both the predictions and the controls. -/
theorem all_scores (a b : ℕ → E) (n : ℕ)
    (centered : ∀ i < n, ⟪a i, q.V (i+1) - b i⟫ = 0)
    (landing : ∀ i < n, ⟪a i, q.L i⟫ = 0)
    (future : ∀ i < n, ∀ j < i, ⟪a i, block q C j⟫ = 0) :
    ∑ i ∈ range n, score (a i) (label q C i - b i) =
      (∑ i ∈ range n, ‖a i - q.A i‖^2) - ∑ i ∈ range n, ‖q.A i‖^2 := by
  rw [← sum_sub_distrib]
  refine sum_congr rfl fun i hi => ?_
  have lt := mem_range.mp hi
  exact score_eq q C i (a i) (b i) (centered i lt) (landing i lt) (future i lt)

/-- A qualification about sample curvature. If the controls are the very
predictions being refitted, the separate squared terms plus cross terms
are a single square on a realised scalar tape. -/
theorem same_tape (a : ℕ → E) (n : ℕ) :
    (∑ i ∈ range n, (‖a i‖^2 + 2 * ⟪a i, ∑ j ∈ range i, a j⟫)) =
      ‖∑ i ∈ range n, a i‖^2 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, ih, sum_range_succ, norm_add_sq_real, real_inner_comm]
    ring

end
end SuffixCredit

#print axioms SuffixCredit.return_eq
#print axioms SuffixCredit.label_eq
#print axioms SuffixCredit.noise_energy
#print axioms SuffixCredit.label_energy
#print axioms SuffixCredit.score_eq
#print axioms SuffixCredit.all_scores
#print axioms SuffixCredit.same_tape
