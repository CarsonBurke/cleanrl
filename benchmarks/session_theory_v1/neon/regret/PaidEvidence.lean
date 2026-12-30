import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
A pay-preserving evidence drop. The comparisons use the variance
of one paid direction and its covariance with future queries.
See NOTES_RULE.md for the probabilistic assumptions.
-/

namespace PaidEvidence
open Finset
noncomputable section

variable {I : Type*} [Fintype I]

/-- Variance lost on a use by forgetting a unit signal direction. -/
theorem drop (a u : I → ℝ) (hu : ∑ i, (u i)^2 = 1) :
    let d := ∑ i, a i * u i
    (∑ i, (a i - d*u i)^2) + d^2 = ∑ i, (a i)^2 := by
  let d := ∑ i, a i * u i
  change (∑ i, (a i - d*u i)^2) + d^2 = _
  have ex : ∀ i, (a i - d*u i)^2 =
      (a i)^2 - 2*d*(a i*u i) + d^2*(u i)^2 := fun i => by ring
  simp_rw [ex]
  rw [sum_add_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, hu]
  change ((∑ i, a i ^ 2) - 2*d*d + d^2*1) + d^2 = _
  ring

/-- Losing zero paid variance preserves the whole paid covariance column. -/
theorem preserve (a b u : I → ℝ) (h : ∑ i, a i*u i = 0) :
    (∑ i, a i * (b i - (∑ j, b j*u j)*u i)) = ∑ i, a i*b i := by
  simp_rw [mul_sub, mul_left_comm (a _) (∑ j, b j*u j)]
  rw [sum_sub_distrib, ← mul_sum, h, mul_zero, sub_zero]

/-- One further noisy row. s is its innovation variance, c its
cross covariance with the paid direction. Dropping a signal adds
the outer product of (a,b) to the joint covariance. -/
theorem later (v a b c s : ℝ) (hs : 0 < s) :
    (v+a^2 - (c+a*b)^2/(s+b^2)) - (v-c^2/s) =
      (a-c*b/s)^2/(1+b^2/s) := by
  have ht : 0 < s+b^2 := by positivity
  have hp : 0 < 1+b^2/s := by positivity
  field_simp
  ring

/-- If only precision is dropped, only the innovation multiplier changes. -/
theorem later_mean (a b c s : ℝ) (hs : 0 < s) :
    s*((c+a*b)/(s+b^2)-c/s)^2 =
      (a-c*b/s)^2*(b^2/s)/(1+b^2/s)^2 := by
  have ht : 0 < s+b^2 := by positivity
  have hp : 0 < 1+b^2/s := by positivity
  field_simp
  ring

/-- Directional coverage gives quadratic improvement in expectation. -/
theorem progress (p c s q : I → ℝ) (v k : ℝ)
    (hp : ∑ i, p i = 1) (hn : ∀ i, 0 ≤ p i)
    (hs : ∀ i, 0 < s i) (hq : ∀ i, s i ≤ q i)
    (cover : k*v^2 ≤ ∑ i, p i*(c i^2/q i)) :
    (∑ i, p i*(v-c i^2/s i)) ≤ v-k*v^2 := by
  have hc := sum_le_sum (s := (univ : Finset I)) (fun i _ =>
    mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left
      (sq_nonneg (c i)) (hs i) (hq i)) (hn i))
  simp_rw [mul_sub]
  rw [sum_sub_distrib, ← sum_mul, hp, one_mul]
  linarith

theorem rate (v : ℕ → ℝ) (k : ℝ) (hk : 0 ≤ k) (init : v 0 ≤ 1)
    (hn : ∀ n, 0 ≤ v n)
    (step : ∀ n, v (n+1) ≤ v n - k*(v n)^2) (n : ℕ) :
    v n ≤ 1/(1+n*k) := by
  induction n with
  | zero => simpa using init
  | succ n ih =>
    have x := (le_div_iff₀ (by positivity : 0 < 1+(n:ℝ)*k)).mp ih
    have dec : v (n+1) ≤ v n := by
      linarith only [step n, mul_nonneg hk (sq_nonneg (v n))]
    rw [Nat.cast_succ, le_div_iff₀ (by positivity)]
    rcases (hn n).eq_or_lt with hz | hp
    · rw [← hz] at dec
      exact le_trans (mul_nonpos_of_nonpos_of_nonneg dec (by positivity)) (by norm_num)
    apply le_of_mul_le_mul_left _ hp
    nlinarith only [step n, mul_le_mul_of_nonneg_left x (hn (n+1)),
      mul_le_mul_of_nonneg_left dec (mul_nonneg hk (hn n))]

#print axioms drop
#print axioms preserve
#print axioms later
#print axioms later_mean
#print axioms progress
#print axioms rate

/-- In an orthonormal eigenbasis the expected paid squared change is
a convex combination of the eigenvalues. The least is attained. -/
theorem cheapest [DecidableEq I] (w : I → ℝ) (j : I) (h : ∀ i, w j ≤ w i) :
    (∑ i, w i * (if i = j then (1:ℝ) else 0)^2) = w j ∧
    ∀ u : I → ℝ, (∑ i, u i^2) = 1 → w j ≤ ∑ i, w i*u i^2 := by
  constructor
  · simp
  intro u hu
  have hs := sum_le_sum (s := (univ : Finset I)) (fun i _ =>
    mul_le_mul_of_nonneg_right (h i) (sq_nonneg (u i)))
  rwa [← mul_sum, hu, mul_one] at hs

/-- The same deletion has no immediate effect on the first coordinate,
but after measuring their sum it loses 1/80 unit of pay. -/
theorem change_of_best (a : ℝ) (ha : a^2 = 1/2) :
    (0:ℝ)^2/2 = 0 ∧
    (0-(1/2)*a/2)^2/(1+a^2/2)/2 = 1/80 ∧
    (a-(1/2)*(a+3*a)/2)^2 = 0 := by
  refine ⟨by norm_num, ?_, ?_⟩
  · rw [ha]
    rw [show (0 - 1/2*a/2)^2 = a^2/16 by ring, ha]
    norm_num
  · ring

/-- Exact row energy after a mean update. E is the old energy, d
is row prediction error and q is row variance. The updated precision
adds the row outer product before any compression. -/
theorem energy (E d q : ℝ) (hq : 0 ≤ q) :
    let gain := d/(1+q)
    E - 2*gain*d + gain^2*q + (d-q*gain)^2 = E-d^2/(1+q) := by
  have hs : 0 < 1+q := by positivity
  dsimp only
  field_simp
  ring

#print axioms cheapest
#print axioms change_of_best
#print axioms energy
end
end PaidEvidence
