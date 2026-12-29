import Mathlib.Tactic

/-!
# Transferring a one-step miss from lived rows to a signed visit difference

For one frozen head in REGRET_LINE item 184, X indexes history and action
pairs, including the stored memories. Δ is the learner's visit mass minus
the comparator's, and x i records the input of lived row i. Inputs outside
the comparison can have zero Δ. Repeated rows are allowed.

The head is B + c ⟪φ, est⟫. The hypothesis on D subtracts the expected
backup B + c (⟪φ, w⟫ + e), cancelling the common level B. In the same
units y is the row's target with the frozen child, used is the target
actually fitted, and ξ is y minus its conditional mean.

The identities are pathwise. Any signed row weights l work. Choosing the
least-squares projection weights makes the remainder orthogonal to the
lived features. No such choice, coverage assumption or probabilistic
bound on the weighted noise is needed here.
-/

namespace RowTransfer
noncomputable section
open Finset
open scoped RealInnerProductSpace

variable {E X I : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [Fintype X] [Fintype I]

def direction (Δ c : X → ℝ) (φ : X → E) : E :=
  ∑ a, (Δ a * c a) • φ a

def remainder (d : E) (rows : I → E) (l : I → ℝ) : E :=
  d - ∑ i, l i • rows i

variable (Δ c : X → ℝ) (φ : X → E) (x : I → X) (l : I → ℝ)
  (est w : E) (D e : X → ℝ) (used y ξ : I → ℝ)

/-- The four signed row sums measure fitting, changed labels, noise,
and the failure of the linear relation on the lived inputs. -/
theorem identity
    (backup : ∀ a, D a = c a * (⟪φ a, est⟫ - (⟪φ a, w⟫ + e a)))
    (target : ∀ i, y i = ⟪φ (x i), w⟫ + e (x i) + ξ i) :
    (∑ a, Δ a * D a) =
      ⟪remainder (direction Δ c φ) (φ ∘ x) l, est - w⟫ +
      (∑ i, l i * (⟪φ (x i), est⟫ - used i)) +
      (∑ i, l i * (used i - y i)) +
      (∑ i, l i * ξ i) + (∑ i, l i * e (x i)) -
      ∑ a, Δ a * c a * e a := by
  have visits : (∑ a, Δ a * D a) =
      ⟪direction Δ c φ, est - w⟫ - ∑ a, Δ a * c a * e a := by
    rw [direction, sum_inner, ← sum_sub_distrib]
    refine sum_congr rfl fun a _ => ?_
    rw [backup a, real_inner_smul_left, inner_sub_right]
    ring
  have rows : (∑ i, l i * ⟪φ (x i), est - w⟫) =
      (∑ i, l i * (⟪φ (x i), est⟫ - used i)) +
      (∑ i, l i * (used i - y i)) +
      (∑ i, l i * ξ i) + (∑ i, l i * e (x i)) := by
    simp only [← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    rw [target i, inner_sub_right]
    ring
  rw [visits, remainder, inner_sub_left, sum_inner]
  simp only [real_inner_smul_left, Function.comp_apply]
  rw [rows]
  ring

private lemma weighted {α : Type*} [Fintype α] (a b : α → ℝ) {ε : ℝ}
    (small : ∀ i, |b i| ≤ ε) :
    |∑ i, a i * b i| ≤ ε * ∑ i, |a i| := by
  rw [mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
  rw [abs_mul, mul_comm ε]
  exact mul_le_mul_of_nonneg_left (small i) (abs_nonneg _)

private lemma charges (a b c d e f : ℝ) :
    |a + b + c + d + e - f| ≤ |a| + |b| + |c| + |d| + |e| + |f| := by
  linarith only [abs_sub (a+b+c+d+e) f, abs_add_le (a+b+c+d) e,
    abs_add_le (a+b+c) d, abs_add_le (a+b) c, abs_add_le a b]

/-- Keep cancellation inside each of the fitting, drift and noise sums.
For nonnegative units c, the last visit weight is the integral of c
against the absolute visit difference. -/
theorem bound
    (backup : ∀ a, D a = c a * (⟪φ a, est⟫ - (⟪φ a, w⟫ + e a)))
    (target : ∀ i, y i = ⟪φ (x i), w⟫ + e (x i) + ξ i)
    {R ε : ℝ} (radius : ‖w‖ ≤ R) (small : ∀ a, |e a| ≤ ε) :
    |∑ a, Δ a * D a| ≤
      |⟪remainder (direction Δ c φ) (φ ∘ x) l, est⟫| +
      R * ‖remainder (direction Δ c φ) (φ ∘ x) l‖ +
      |∑ i, l i * (⟪φ (x i), est⟫ - used i)| +
      |∑ i, l i * (used i - y i)| +
      |∑ i, l i * ξ i| +
      ε * ((∑ i, |l i|) + ∑ a, |Δ a * c a|) := by
  have uncovered (r : E) : |⟪r, est - w⟫| ≤ |⟪r, est⟫| + R * ‖r‖ := by
    rw [inner_sub_right, mul_comm R]
    exact (abs_sub _ _).trans (add_le_add le_rfl
      ((abs_real_inner_le_norm r w).trans (mul_le_mul_of_nonneg_left radius (norm_nonneg _))))
  rw [identity Δ c φ x l est w D e used y ξ backup target]
  refine (charges ..).trans ?_
  linarith only [uncovered (remainder (direction Δ c φ) (φ ∘ x) l),
    weighted l (fun i => e (x i)) (fun i => small (x i)),
    weighted (fun a => Δ a * c a) e small]

end
end RowTransfer

#print axioms RowTransfer.identity
#print axioms RowTransfer.bound
