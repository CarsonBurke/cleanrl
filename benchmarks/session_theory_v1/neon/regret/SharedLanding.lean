import LivedWorth
import Mathlib.Tactic.NormNum

/-!
Two signed row witnesses, a joint ambiguity test and a returning
branch in the average-pay equation. The witnesses are conditional
identities, with no claim that the measured moments are noiseless.
-/
namespace SharedLanding
open Finset
noncomputable section

section Identification
variable {I J H B : Type*} [Fintype I] [Fintype J] [AddCommGroup H] [Module ℝ H]

/-- The landing facts Y are maps from value coefficients to expected
successor worth. The first witness transfers their contrast. The second
witness expresses the resulting linear functional in the on-way rows. -/
theorem comparison
    (obs : I → B → H →ₗ[ℝ] ℝ) (Y : I → H →ₗ[ℝ] ℝ)
    (target : B → H →ₗ[ℝ] ℝ) (v : I → ℝ)
    (L : J → H →ₗ[ℝ] ℝ) (w y : J → ℝ)
    (unit : H) (rateUnit : ∀ j, L j unit = 1)
    (constant : ∀ b, target b unit = 0)
    (transfer : ∀ b h, target b h = ∑ i, v i * obs i b h)
    (flow : ∀ h, (∑ j, w j * L j h) = ∑ i, v i * Y i h)
    (b : B) (h : H) (paid shift : ℝ)
    (facts : ∀ i, obs i b = Y i) (current : ∀ j, L j h = y j) :
    (∑ j, w j) = 0 ∧
    paid + target b h = paid + LivedWorth.read w (fun j => y j + shift) := by
  have hw : ∀ x, (∑ j, w j * L j x) = target b x := by
    intro x
    simp only [flow x, transfer b x, facts]
  have hz := (LivedWorth.witness_mass L (target b) w hw unit rateUnit).trans (constant b)
  refine ⟨hz, ?_⟩
  rw [LivedWorth.bias_invariant _ _ shift hz, ← hw]
  simp only [current, LivedWorth.read]

/-- Along a joint observational null direction the two linear effects
combine in p, and the interaction is q. -/
theorem joint_null (c p q : ℝ) :
    (∀ t : ℝ, c + t*p + t^2*q = c) ↔ p = 0 ∧ q = 0 := by
  constructor
  · intro h
    constructor <;> linarith only [h 1, h (-1)]
  · rintro ⟨rfl, rfl⟩ t
    ring

theorem joint_expansion (d e h v : I → ℝ) (t : ℝ) :
    ∑ i, (d i+t*e i)*(h i+t*v i) =
      (∑ i, d i*h i) + t*(∑ i, (d i*v i+e i*h i)) + t^2*(∑ i, e i*v i) := by
  rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

end Identification

/-- Fresh D and its resolved high endpoint span the affine landing at C. -/
theorem affine_transfer (a b : ℝ) :
    a + b*(3/10) = 7/4*(a+b*(3/5)) - 3/4*(a+b) := by ring

def nullColumn (m : ℝ) := (m-3/5)*(m-1)

theorem quadratic_failure :
    nullColumn (3/5) = 0 ∧ nullColumn 1 = 0 ∧ nullColumn (3/10) = 21/100 := by
  norm_num [nullColumn]

theorem contraction (old next best α β : ℝ)
    (improve : α*β*(best-old) ≤ next-old) :
    best-next ≤ (1-α*β)*(best-old) := by linarith

/-- A neutral return with persistence p has no new term after
centering at the common passive baseline. -/
theorem same_cell (p x b : ℝ) (hp : p < 1) :
    x = max (p*x) b ↔ x = max 0 b := by
  constructor
  · intro h
    have hx : p*x ≤ x := (le_max_left (p*x) b).trans_eq h.symm
    have hn : 0 ≤ x := by
      by_contra! hh
      nlinarith [mul_lt_mul_of_neg_right hp hh]
    rcases le_total (p*x) b with h1 | h1
    · rw [max_eq_right h1] at h
      rw [max_eq_right (h ▸ hn : 0 ≤ b)]
      exact h
    · have hb : b ≤ x := h1.trans hx
      rw [max_eq_left h1] at h
      have zero : x = 0 := by nlinarith
      rw [zero] at hb
      rw [max_eq_left hb, zero]
  · intro h
    rcases le_total 0 b with h1 | h1
    · rw [max_eq_right h1] at h
      rw [h, max_eq_right (by nlinarith : p*b ≤ b)]
    · rw [max_eq_left h1] at h
      rw [h, mul_zero, max_eq_left h1]

theorem centered (pay rate hold next common shift : ℝ) :
    (pay+shift)-(rate+shift)+hold*next+common =
      pay-rate+hold*next+common := by ring

end
end SharedLanding
