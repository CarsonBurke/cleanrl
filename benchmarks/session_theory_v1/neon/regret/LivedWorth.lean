import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
Signed witnesses for policy evaluation from conditional rows.
A vector x can include the average pay and all coefficients of the bias.
The conclusions about identifiability concern the declared equations.
-/

namespace LivedWorth
open Finset
noncomputable section
variable {I V : Type*} [Fintype I] [AddCommGroup V] [Module ℝ V]

theorem identified_iff (L : I → V →ₗ[ℝ] ℝ) (f : V →ₗ[ℝ] ℝ) :
    (∀ x y, (∀ i, L i x = L i y) → f x = f y) ↔
      ∃ w : I → ℝ, ∀ x, (∑ i, w i * L i x) = f x := by
  constructor
  · intro h
    have sub : (⨅ i, LinearMap.ker (L i)) ≤ LinearMap.ker f := by
      intro x hx
      rw [LinearMap.mem_ker, ← map_zero f]
      exact h x 0 fun i => by
        rw [map_zero]
        exact LinearMap.mem_ker.mp ((Submodule.mem_iInf _).mp hx i)
    obtain ⟨w, hw⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).mp
      (mem_span_of_iInf_ker_le_ker sub)
    refine ⟨w, fun x => ?_⟩
    simpa using LinearMap.congr_fun hw x
  · rintro ⟨w, hw⟩ x y h
    rw [← hw x, ← hw y]
    exact sum_congr rfl fun i _ => by rw [h i]

theorem witness_mass (L : I → V →ₗ[ℝ] ℝ) (f : V →ₗ[ℝ] ℝ) (w : I → ℝ)
    (repr : ∀ x, (∑ i, w i * L i x) = f x) (unit : V) (hu : ∀ i, L i unit = 1) :
    ∑ i, w i = f unit := by
  simpa [hu] using repr unit

def read (w y : I → ℝ) := ∑ i, w i * y i

theorem shift (w y : I → ℝ) (c : ℝ) :
    read w (fun i => y i + c) = read w y + (∑ i, w i)*c := by
  simp only [read, mul_add, sum_add_distrib, sum_mul]

theorem bias_invariant (w y : I → ℝ) (c : ℝ) (hz : ∑ i, w i = 0) :
    read w (fun i => y i + c) = read w y := by
  rw [shift, hz, zero_mul, add_zero]

theorem advantage_invariant (w y : I → ℝ) (a c : ℝ) (hone : ∑ i, w i = 1) :
    (a+c) - read w (fun i => y i + c) = a - read w y := by
  rw [shift, hone]
  ring

theorem slope (v y d nuisance : I → ℝ) (b : ℝ)
    (rows : ∀ i, y i = nuisance i + b * d i)
    (orth : read v nuisance = 0) (projection : read v d = read v v)
    (positive : 0 < read v v) : read v y / read v v = b := by
  have h : read v y = read v nuisance + b * read v d := by
    unfold read
    rw [mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by rw [rows]; ring
  rw [div_eq_iff positive.ne', h, orth, zero_add, projection]

theorem observation_error (w y D : I → ℝ) (rate contrast : ℝ)
    (zero : ∑ i, w i = 0) (flow : read w D = contrast) :
    read w y - contrast = read w (fun i => y i - rate - D i) := by
  rw [← flow]
  simp only [read, mul_sub, sum_sub_distrib, ← sum_mul, zero, zero_mul, sub_zero]

theorem variance_budget (u : ℕ → ℝ) (d : ℕ → ℝ) (n : ℕ)
    (balance : ∀ i, d i = u i - u (i+1)) :
    ∑ i ∈ range n, d i = u 0 - u n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, ih, balance]
    ring

theorem change (paid realised historic currentLaw currentWrite currentWay rate value : ℝ)
    (target : currentWay = rate + value) :
    paid + realised - rate - value =
      (paid + realised - historic) + (historic - currentLaw) +
      (currentLaw - currentWrite) + (currentWrite - currentWay) := by
  rw [target]
  ring

/-- The comparator weights need only balance the displayed potential.
The row difference is value now minus expected value after the write. -/
theorem gap (weight reward D known missing hidden : I → ℝ) (rate : ℝ)
    (mass : ∑ i, weight i = 1) (balance : read weight D = 0)
    (row : ∀ i, reward i - rate - D i = missing i - known i + hidden i) :
    read weight reward - rate =
      read weight missing - read weight known + read weight hidden := by
  have h : read weight (fun i => reward i - rate - D i) =
      read weight (fun i => missing i - known i + hidden i) := by
    exact congrArg (read weight) (funext row)
  unfold read at *
  simp only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib, ← sum_mul, mass,
    one_mul, balance, sub_zero] at h
  exact h


/-- The same numerical bias can describe different optimal acts. -/
theorem mixture_price (a z w : ℝ) :
    ((a-z)^2+(a-w)^2)/2 = (a-(z+w)/2)^2 + (z-w)^2/4 := by ring

/-- Invariance of the full course requires equivariance of the write. -/
theorem translated_course {S A : Type*} (T : S → S) (old new : ℕ → S)
    (act act' : S → A) (step step' : ℕ → S → A → S)
    (initial : new 0 = T (old 0)) (same : ∀ x, act' (T x) = act x)
    (commute : ∀ i x a, step' i (T x) a = T (step i x a))
    (path : ∀ i, old (i+1) = step i (old i) (act (old i)))
    (path' : ∀ i, new (i+1) = step' i (new i) (act' (new i))) (n : ℕ) :
    new n = T (old n) ∧ act' (new n) = act (old n) := by
  have h : new n = T (old n) := by
    induction n with
    | zero => exact initial
    | succ i ih => rw [path', ih, same, commute, path]
  exact ⟨h, by rw [h, same]⟩

end
end LivedWorth
