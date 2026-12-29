import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.Basic

/-!
# Measuring a path of belief updates from a single fixed body

Consider a Gaussian linear experiment, with a full vector of unknowns.
For a block of noise-whitened readings y with design X, the precision
increase is X'X and the increase in precision times mean is X'y. A fit z
solves the block normal equations X'X z = X'y. No block needs full rank.

The squared movement of the mean in the inverse covariance drop is
well defined even if the drop is singular. Subtract the squared movement
between the endpoints from the sum of movements over blocks. The result
is exactly the sum of squared differences, measured by X, between the
separate block fits and a single fit of the entire tape.

This pathwise algebra needs no fixed-design assumption. For exact Gaussian
updates the statistic can also be written entirely in terms of the data,
without the starting mean or precision. It cannot diagnose a wrong prior
by itself. One scalar prediction extracted from a larger posterior need
not have the required data law at a fixed setting of all the unknowns.
-/

open Finset
open scoped RealInnerProductSpace
namespace WriteBridge
noncomputable section

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- Only symmetry and the inverse relation are used in the algebra. -/
structure State (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] where
  m : E
  prec : E →ₗ[ℝ] E
  cov : E →ₗ[ℝ] E
  sym : ∀ x y, ⟪x, prec y⟫ = ⟪y, prec x⟫
  csym : ∀ x y, ⟪x, cov y⟫ = ⟪y, cov x⟫
  inv : ∀ x, cov (prec x) = x

variable (a b : State E)

/-- Equivalent to (prec_b − prec_a) z = prec_b m_b − prec_a m_a. -/
def Fits (z : E) : Prop := a.prec (z - a.m) = b.prec (z - b.m)

/-- An inverse image of the mean move under the drop in covariance. -/
def Lift (w : E) : Prop := a.cov w - b.cov w = b.m - a.m

def energy (θ : E) : ℝ := ⟪a.m - θ, a.prec (a.m - θ)⟫

def information (u : E) : ℝ := ⟪u, b.prec u - a.prec u⟫

theorem fit_lift {z : E} (fit : Fits a b z) : Lift a b (a.prec (z - a.m)) := by
  unfold Lift
  rw [a.inv, show a.prec (z - a.m) = b.prec (z - b.m) from fit, b.inv]
  abel

/-- The inner product does not depend on the choice of inverse image.
In finite dimensions one may use the Moore-Penrose inverse. -/
theorem lift_unique {w v : E} (hw : Lift a b w) (hv : Lift a b v) :
    ⟪b.m - a.m, w⟫ = ⟪b.m - a.m, v⟫ := by
  unfold Lift at *
  conv_lhs => rw [real_inner_comm, ← hv, inner_sub_right, a.csym, b.csym,
    ← inner_sub_right, hw]
  exact real_inner_comm _ _

private theorem part (z θ : E) :
    ⟪z - θ, a.prec (z - θ)⟫ - energy a θ =
      ⟪z - θ, a.prec (z - a.m)⟫ + ⟪a.m - θ, a.prec (z - a.m)⟫ := by
  have e : a.prec (z - a.m) = a.prec (z - θ) - a.prec (a.m - θ) := by
    rw [← map_sub]
    congr 1
    abel
  rw [energy, e, inner_sub_right, inner_sub_right, a.sym (a.m - θ) (z - θ)]
  ring

theorem movement {w z : E} (hw : Lift a b w) (fit : Fits a b z) (θ : E) :
    ⟪b.m - a.m, w⟫ =
      information a b (z - θ) - (energy b θ - energy a θ) := by
  have hb := part b z θ
  have ha := part a z θ
  unfold Fits at fit
  rw [← fit] at hb
  rw [lift_unique a b hw (fit_lift a b fit), information, inner_sub_right]
  have e : b.m - a.m = (b.m - θ) - (a.m - θ) := by abel
  rw [e, inner_sub_left]
  linarith

/-- The two normal equations for a block in noise-whitened coordinates. -/
structure Reading (a b : State E) (X : E →ₗ[ℝ] F) (y : F) : Prop where
  precision : ∀ u v, ⟪u, b.prec v - a.prec v⟫ = ⟪X u, X v⟫
  response : ∀ u, ⟪u, b.prec b.m - a.prec a.m⟫ = ⟪X u, y⟫

theorem normal_row {X : E →ₗ[ℝ] F} {y : F} (read : Reading a b X y) (z u : E) :
    ⟪u, b.prec (z - b.m)⟫ - ⟪u, a.prec (z - a.m)⟫ = ⟪X u, X z - y⟫ := by
  rw [inner_sub_right, ← read.precision, ← read.response, map_sub, map_sub]
  simp only [inner_sub_right]
  ring

theorem fits_iff (z : E) :
    Fits a b z ↔ ∀ u, ⟪u, b.prec (z - b.m)⟫ - ⟪u, a.prec (z - a.m)⟫ = 0 := by
  unfold Fits
  constructor
  · intro h u
    rw [h, sub_self]
  · intro h
    specialize h (b.prec (z - b.m) - a.prec (z - a.m))
    rw [← inner_sub_right, real_inner_self_eq_norm_sq, sq_eq_zero_iff, norm_eq_zero,
      sub_eq_zero] at h
    exact h.symm

variable {n : ℕ} {M : ℕ → State E} {X : ℕ → E →ₗ[ℝ] F} {y : ℕ → F}
  {z w : ℕ → E} {zAll wAll : E}

theorem joint_fit (data : ∀ i < n, Reading (M i) (M (i+1)) (X i) (y i)) :
    Fits (M 0) (M n) zAll ↔
      ∀ u, ∑ i ∈ range n, ⟪X i u, X i zAll - y i⟫ = 0 := by
  rw [fits_iff]
  apply forall_congr'
  intro u
  have h := sum_congr (s₁ := range n) rfl fun i hi =>
    normal_row (M i) (M (i+1)) (data i (mem_range.mp hi)) zAll u
  rw [sum_range_sub (fun i => ⟪u, (M i).prec (zAll - (M i).m)⟫)] at h
  rw [h]

def bridge (M : ℕ → State E) (n : ℕ) (w : ℕ → E) (wAll : E) : ℝ :=
  (∑ i ∈ range n, ⟪(M (i+1)).m - (M i).m, w i⟫) - ⟪(M n).m - (M 0).m, wAll⟫

theorem bridge_eq
    (lift : ∀ i < n, Lift (M i) (M (i+1)) (w i))
    (fit : ∀ i < n, Fits (M i) (M (i+1)) (z i))
    (total : Lift (M 0) (M n) wAll) (joint : Fits (M 0) (M n) zAll) (θ : E) :
    bridge M n w wAll =
      (∑ i ∈ range n, information (M i) (M (i+1)) (z i - θ)) -
        information (M 0) (M n) (zAll - θ) := by
  have h := sum_congr (s₁ := range n) rfl fun i hi =>
    movement (M i) (M (i+1)) (lift i (mem_range.mp hi)) (fit i (mem_range.mp hi)) θ
  rw [sum_sub_distrib, sum_range_sub (fun i => energy (M i) θ)] at h
  rw [bridge, h, movement _ _ total joint θ]
  ring

theorem information_sum (data : ∀ i < n, Reading (M i) (M (i+1)) (X i) (y i))
    (u : E) :
    information (M 0) (M n) u = ∑ i ∈ range n, ‖X i u‖^2 := by
  rw [information, inner_sub_right, ← sum_range_sub (fun i => ⟪u, (M i).prec u⟫) n]
  refine sum_congr rfl fun i hi => ?_
  rw [← inner_sub_right, (data i (mem_range.mp hi)).precision, real_inner_self_eq_norm_sq]

/-- Centering at the true parameter gives the projected noise identity.
The equality is pathwise and holds at any other center as well. -/
theorem from_data
    (data : ∀ i < n, Reading (M i) (M (i+1)) (X i) (y i))
    (lift : ∀ i < n, Lift (M i) (M (i+1)) (w i))
    (fit : ∀ i < n, ∀ u, ⟪X i u, X i (z i) - y i⟫ = 0)
    (total : Lift (M 0) (M n) wAll)
    (joint : ∀ u, ∑ i ∈ range n, ⟪X i u, X i zAll - y i⟫ = 0) (θ : E) :
    bridge M n w wAll =
      (∑ i ∈ range n, ‖X i (z i - θ)‖^2) -
      ∑ i ∈ range n, ‖X i (zAll - θ)‖^2 := by
  have rows (i : ℕ) (hi : i < n) : Fits (M i) (M (i+1)) (z i) := by
    rw [fits_iff]
    intro u
    rw [normal_row _ _ (data i hi), fit i hi]
  rw [bridge_eq lift rows total ((joint_fit data).mpr joint) θ, information_sum data]
  congr 1
  refine sum_congr rfl fun i hi => ?_
  rw [information, (data i (mem_range.mp hi)).precision, real_inner_self_eq_norm_sq]

/-- The bridge is the disagreement among the fitted blocks. Its value
for a given dataset is independent of the prior used in the exact fit. -/
theorem disagreement
    (data : ∀ i < n, Reading (M i) (M (i+1)) (X i) (y i))
    (lift : ∀ i < n, Lift (M i) (M (i+1)) (w i))
    (fit : ∀ i < n, ∀ u, ⟪X i u, X i (z i) - y i⟫ = 0)
    (total : Lift (M 0) (M n) wAll)
    (joint : ∀ u, ∑ i ∈ range n, ⟪X i u, X i zAll - y i⟫ = 0) :
    bridge M n w wAll = ∑ i ∈ range n, ‖X i (z i - zAll)‖^2 := by
  simpa using from_data data lift fit total joint zAll

/-- If all rows are jointly interpolable there is no within-body
disagreement left to test, however many readings were taken. -/
theorem no_disagreement
    (data : ∀ i < n, Reading (M i) (M (i+1)) (X i) (y i))
    (lift : ∀ i < n, Lift (M i) (M (i+1)) (w i))
    (total : Lift (M 0) (M n) wAll)
    (common : ∀ i < n, X i zAll = y i) :
    bridge M n w wAll = 0 := by
  have hit (i : ℕ) (hi : i < n) (u : E) : ⟪X i u, X i zAll - y i⟫ = 0 := by
    rw [common i hi, sub_self, inner_zero_right]
  have allRows (u : E) : ∑ i ∈ range n, ⟪X i u, X i zAll - y i⟫ = 0 :=
    sum_eq_zero fun i hi => hit i (mem_range.mp hi) u
  simpa using disagreement (z := fun _ => zAll) data lift hit total allRows

end
end WriteBridge

#print axioms WriteBridge.fit_lift
#print axioms WriteBridge.lift_unique
#print axioms WriteBridge.movement
#print axioms WriteBridge.joint_fit
#print axioms WriteBridge.bridge_eq
#print axioms WriteBridge.from_data
#print axioms WriteBridge.disagreement
#print axioms WriteBridge.no_disagreement
