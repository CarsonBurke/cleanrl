import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.Basic

/-!
# Updating a running sum along a changing read

Let x i be the error of the i-th oriented frame relative to a fixed
useful frame. The running average m includes x i at index i+1. The
difference x i - m (i+1) is the mismatch between today's read and the
orientations used on all previous writes.

This file proves the exact scatter identity, the projection-error
inequality given the two spectral estimates, and the lifetime bound.
The Gaussian reduction and the derivation of the spectral estimates
are in MovingFrame.md. No stochastic independence is used in this file.
-/

namespace MovingFrame
open Finset
open scoped RealInnerProductSpace
noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def Average (x m : ℕ → E) : Prop :=
  ∀ i : ℕ, ((i:ℝ) + 1) • m (i+1) = (i:ℝ) • m i + x i

theorem scatter_step {s : ℝ} (u v w : E) (hav : (s+1) • w = s • v + u) :
    ‖u - w‖^2 + s * ‖v - w‖^2 + (s+1)*‖w‖^2 =
    s * ‖v‖^2 + ‖u‖^2 := by
  have h := congrArg (fun z => ⟪z, w⟫) hav
  simp only [real_inner_smul_left, real_inner_self_eq_norm_sq, inner_add_left] at h
  rw [norm_sub_sq_real, norm_sub_sq_real]
  linarith

theorem scatter {x m : ℕ → E} (hav : Average x m) (T : ℕ) :
    (∑ i ∈ range T, (‖x i - m (i+1)‖^2 + (i:ℝ)*‖m i - m (i+1)‖^2)) +
      (T:ℝ) * ‖m T‖^2 = ∑ i ∈ range T, ‖x i‖^2 := by
  induction T with
  | zero => simp
  | succ T ih =>
    rw [sum_range_succ, sum_range_succ, Nat.cast_succ]
    linarith [scatter_step _ _ _ (hav T)]

theorem mismatch {x m : ℕ → E} (hav : Average x m) (T : ℕ) :
    ∑ i ∈ range T, ‖x i - m (i+1)‖^2 ≤ ∑ i ∈ range T, ‖x i‖^2 := by
  rw [← scatter hav T]
  refine le_trans ?_ (le_add_of_nonneg_right (by positivity))
  exact sum_le_sum fun i _ => le_add_of_nonneg_right (by positivity)

/-- The lag of a moving basis is charged in the same units as its error. -/
theorem age_free {x m : ℕ → E} (hav : Average x m) (T : ℕ) :
    ∑ i ∈ range T, (‖x i‖ + ‖x i - m (i+1)‖)^2 ≤
    4 * ∑ i ∈ range T, ‖x i‖^2 := by
  calc
    _ ≤ ∑ i ∈ range T, (2 * ‖x i‖^2 + 2 * ‖x i - m (i+1)‖^2) := by
        exact sum_le_sum fun i _ => by
          nlinarith [sq_nonneg (‖x i‖ - ‖x i - m (i+1)‖)]
    _ ≤ _ := by
        rw [sum_add_distrib, ← mul_sum, ← mul_sum]
        linarith [mismatch hav T]

/-- The positive and negative pieces of a spectrum split at a cut τ.
Cauchy with weights (a-τ,τ) gives the cross term estimate with no gap. -/
theorem split_spectrum {a τ u v p q : ℝ}
    (hτ : 0 ≤ τ) (ha : τ ≤ a) (hp : 0 ≤ p) (hq : 0 ≤ q)
    (hu : u^2 ≤ (a-τ)*p) (hv : v^2 ≤ τ*q) :
    (u+v)^2 ≤ a*(p+q) := by
  have h : 2*u*v ≤ (a-τ)*q+τ*p := by
    apply le_of_sq_le_sq _ (by positivity)
    have h₁ : u^2*v^2 ≤ ((a-τ)*p)*(τ*q) :=
      mul_le_mul hu hv (sq_nonneg _) (mul_nonneg (sub_nonneg.mpr ha) hp)
    nlinarith [sq_nonneg ((a-τ)*q-τ*p)]
  linarith

/-- Here k is the loss from using the instantaneous frame, z its leakage
into the directions it omits, and y today's read minus the mean frame. -/
theorem row {a k e : ℝ} (x y z : E) (ha : 0 ≤ a)
    (hk : k ≤ a*‖x‖^2) (hz : ‖z‖^2 ≤ a*k)
    (h : e ≤ k + 2*⟪z,y⟫ + a*‖y‖^2) :
    e ≤ a*(‖x‖ + ‖y‖)^2 := by
  have h₁ : ⟪z,y⟫ ≤ a*‖x‖*‖y‖ := by
    refine (real_inner_le_norm z y).trans ?_
    apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
    apply le_of_sq_le_sq _ (by positivity)
    nlinarith [mul_le_mul_of_nonneg_left hk ha]
  linarith

theorem running_excess {x m z : ℕ → E} {k e : ℕ → ℝ} {a : ℝ}
    (hav : Average x m) (ha : 0 ≤ a) (T : ℕ)
    (hk : ∀ i < T, k i ≤ a*‖x i‖^2)
    (hz : ∀ i < T, ‖z i‖^2 ≤ a*k i)
    (he : ∀ i < T, e i ≤ k i + 2*⟪z i, x i - m (i+1)⟫ +
      a*‖x i - m (i+1)‖^2) :
    ∑ i ∈ range T, e i ≤ 4*a*∑ i ∈ range T, ‖x i‖^2 := by
  calc
    _ ≤ ∑ i ∈ range T, a*(‖x i‖ + ‖x i - m (i+1)‖)^2 :=
        sum_le_sum fun i hi => row _ _ _ ha (hk i (mem_range.mp hi))
          (hz i (mem_range.mp hi)) (he i (mem_range.mp hi))
    _ ≤ _ := by
        rw [← mul_sum]
        linarith [mul_le_mul_of_nonneg_left (age_free hav T) ha]

/-- Extra risk when using the literal average in the told frame instead
of multiplying it by t/(t+s). Here q is the sum of the useful eigenvalues. -/
def rawBill (q s : ℝ) (i : ℕ) := q * s^2 / (((i:ℝ)+1)*((i:ℝ)+1+s))

theorem raw_cost (q s : ℝ) (hq : 0 ≤ q) (hs : 0 ≤ s) (i : ℕ) :
    rawBill q s i ≤ 2*q*s^2/((i:ℝ)+1) - 2*q*s^2/((i:ℝ)+2) := by
  have ht : 0 ≤ (i : ℝ) := by positivity
  unfold rawBill
  field_simp
  nlinarith [mul_nonneg (show 0 ≤ q*s^2 by positivity)
    (show 0 ≤ (i:ℝ)+2*s by linarith)]

theorem raw_sum (q s : ℝ) (hq : 0 ≤ q) (hs : 0 ≤ s) (T : ℕ) :
    ∑ i ∈ range T, rawBill q s i ≤ 2*q*s^2 := by
  let f := fun i : ℕ => 2*q*s^2/((i:ℝ)+1)
  have h : ∀ i, rawBill q s i ≤ f i - f (i+1) := by
    intro i
    simpa [f, add_assoc, Nat.cast_succ, show (1:ℝ)+1=2 by norm_num] using
      raw_cost q s hq hs i
  have tel : ∑ i ∈ range T, (f i - f (i+1)) = f 0 - f T := sum_range_sub' f T
  have hT : 0 ≤ f T := by unfold f; positivity
  refine (sum_le_sum fun i _ => h i).trans ?_
  rw [tel]
  simpa [f] using sub_le_self (f 0) hT

/-- The time-independent constant here uses the elementary upper bound 2
on the reciprocal-square series. -/
theorem full_bill {x m z : ℕ → E} {k e : ℕ → ℝ} {a q s : ℝ}
    (hav : Average x m) (ha : 0 ≤ a) (hq : 0 ≤ q) (hs : 0 ≤ s) (T : ℕ)
    (hk : ∀ i < T, k i ≤ a*‖x i‖^2)
    (hz : ∀ i < T, ‖z i‖^2 ≤ a*k i)
    (he : ∀ i < T, e i ≤ k i + 2*⟪z i, x i - m (i+1)⟫ +
      a*‖x i - m (i+1)‖^2) :
    ∑ i ∈ range T, (e i + rawBill q s i) ≤
      4*a*(∑ i ∈ range T, ‖x i‖^2) + 2*q*s^2 := by
  rw [sum_add_distrib]
  exact add_le_add (running_excess hav ha T hk hz he) (raw_sum q s hq hs T)

end
end MovingFrame

#print axioms MovingFrame.scatter
#print axioms MovingFrame.age_free
#print axioms MovingFrame.split_spectrum
#print axioms MovingFrame.row
#print axioms MovingFrame.running_excess
#print axioms MovingFrame.raw_sum
#print axioms MovingFrame.full_bill
