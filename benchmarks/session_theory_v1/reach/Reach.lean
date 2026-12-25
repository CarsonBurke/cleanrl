import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.Basic

/-!
Reach: when does exploration ever produce a behavior?

A rollout perturbs the action at step t by e_t = <phi_t, z>, with z drawn once per rollout (unit covariance).
Then Cov(e_t, e_s) = <phi_t, phi_s>. The first-order effect along a pattern w is sum_t w_t e_t,
whose variance is ‖sum_t w_t phi_t‖^2. Independent noise is the case of orthogonal phi_t.
-/

open Finset

namespace Reach

/-- R1. The chance of ever sampling a behavior of probability p in N rollouts is at most N p. -/
theorem ever_sampled_le (p : ℝ) (hp : p ≤ 1) (N : ℕ) : 1 - (1 - p) ^ N ≤ N * p := by
  have h := one_add_mul_le_pow (a := -p) (by linarith) N
  have e : (1 + -p) = 1 - p := by ring
  rw [e] at h
  linarith

/-- R2. If a behavior needs L choices, each made independently with probability at most q,
N rollouts find it with chance at most N q^L. A choice made once finds it with chance q per rollout. -/
theorem independent_choices (q : ℝ) (h0 : 0 ≤ q) (h1 : q ≤ 1) (N L : ℕ) :
    1 - (1 - q ^ L) ^ N ≤ N * q ^ L :=
  ever_sampled_le _ (pow_le_one₀ h0 h1) N

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- R3. With per-step noise size at most s, no noise process displaces a pattern by more than s * sum |w_t|. -/
theorem displacement_le {L : ℕ} (w : Fin L → ℝ) (phi : Fin L → E) (s : ℝ) (h : ∀ t, ‖phi t‖ ≤ s) :
    ‖∑ t, w t • phi t‖ ≤ s * ∑ t, |w t| := by
  calc ‖∑ t, w t • phi t‖ ≤ ∑ t, ‖w t • phi t‖ := norm_sum_le _ _
    _ ≤ ∑ t, s * |w t| := sum_le_sum fun t _ => by
        rw [norm_smul, Real.norm_eq_abs, mul_comm]
        exact mul_le_mul_of_nonneg_right (h t) (abs_nonneg _)
    _ = s * ∑ t, |w t| := by rw [mul_sum]

/-- R4. Noise that follows the pattern attains that bound for a +-1 pattern: displacement s * L. -/
theorem aligned_attains {L : ℕ} (w : Fin L → ℝ) (hw : ∀ t, w t * w t = 1) (s : ℝ) (hs : 0 ≤ s)
    (u : E) (hu : ‖u‖ = 1) : ‖∑ t, w t • ((s * w t) • u)‖ = s * L := by
  have : ∀ t, w t • ((s * w t) • u) = s • u := fun t => by
    rw [smul_smul]; congr 1; linear_combination s * hw t
  simp only [this, sum_const, card_univ, Fintype.card_fin]
  rw [← Nat.cast_smul_eq_nsmul ℝ, norm_smul, norm_smul, hu, Real.norm_of_nonneg hs]
  simp [mul_comm]

/-- R5. Independent noise of the same per-step size has displacement variance only s^2 * L. -/
theorem independent_variance {L : ℕ} (w : Fin L → ℝ) (hw : ∀ t, w t * w t = 1) (s : ℝ)
    (C : Fin L → Fin L → ℝ) (hC : ∀ t r, C t r = if t = r then s ^ 2 else 0) :
    ∑ t, ∑ r, w t * w r * C t r = s ^ 2 * L := by
  have : ∀ t, ∑ r, w t * w r * C t r = s ^ 2 := fun t => by
    simp [hC, hw t]
  rw [sum_congr rfl fun t _ => this t]
  simp [mul_comm]

/-- R6. Noise held constant in time cannot move an oscillating pattern at all. -/
theorem constant_noise_fails {L : ℕ} (w : Fin L → ℝ) (h : ∑ t, w t = 0) (u : E) :
    ‖∑ t, w t • u‖ = 0 := by
  rw [← sum_smul, h, zero_smul, norm_zero]

end Reach

#print axioms Reach.independent_choices
#print axioms Reach.displacement_le
#print axioms Reach.aligned_attains
#print axioms Reach.independent_variance
#print axioms Reach.constant_noise_fails
