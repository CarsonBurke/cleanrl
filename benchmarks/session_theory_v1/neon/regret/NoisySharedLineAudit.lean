import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Audit of the noisy shared-line belief derivation (§56, response to Lead `8e288b81`):
1. `noisy_task_lagrange_decomposition`: Exact $R = 2$ decomposition of the task quadratic form
   `y' (r I + z z')^{-1} y` into the $O(1)$ Size term `(y1^2 + y2^2)/(r + z1^2 + z2^2)` plus
   the $O(1/r)$ Constraint term `(y1 z2 - y2 z1)^2 / (r (r + z1^2 + z2^2))`.
2. `forward_kl_trace_reduces_to_530`: Exact trace-variance (forward KL) update
   `(k - 2)/λ + 1/(λ + γ) = ((k - 1)/λ) * (1 - (1/(k - 1)) * (γ / (λ + γ)))`, strictly
   bounded below by the 530 factor `((k - 1)/λ) * (1 - 1/(k - 1))` for all `γ ≥ 0`.
3. `sphere_adf_exact_size_fisher_identity`: Exact cancellation in the asymptotic variance
   reduction of sphere-consistent `g`-marginalized ADF along the signal axis `z`:
   `1/r - ((r - w)^2 + 2 r w) / (r (r + w)^2) = 2 w / (r + w)^2` (`w = ||z||^2`).
4. `projective_eff_precision_and_noisy_shrinkage`: In projective coordinates
   `e = (k - 1)/κ`, `p = 1/(1 + e)`, the effective unit-sphere precision is `κ/p = κ + k - 1`,
   and at `κ = 1` with constraint precision `γ = k/r` the shrinkage weight equals `1/(1 + r)`.
-/

namespace NoisySharedLineAudit

/-- 1. Exact R=2 Size + Constraint decomposition of `y' (r I + z z')^{-1} y`. -/
theorem noisy_task_lagrange_decomposition
    (y1 y2 z1 z2 r : ℝ) (hr : 0 < r) :
    (y1 ^ 2 + y2 ^ 2) / r - (y1 * z1 + y2 * z2) ^ 2 / (r * (r + z1 ^ 2 + z2 ^ 2)) =
      (y1 ^ 2 + y2 ^ 2) / (r + z1 ^ 2 + z2 ^ 2) +
      (y1 * z2 - y2 * z1) ^ 2 / (r * (r + z1 ^ 2 + z2 ^ 2)) := by
  have hs : 0 < r + z1 ^ 2 + z2 ^ 2 := by positivity
  field_simp [ne_of_gt hr, ne_of_gt hs]
  ring

/-- 2. Exact forward-KL trace-variance update and 530 lower bound. -/
theorem forward_kl_trace_reduces_to_530
    (k lam gam : ℝ) (hk : 2 ≤ k) (hlam : 0 < lam) (hgam : 0 ≤ gam) :
    (k - 2) / lam + 1 / (lam + gam) =
      ((k - 1) / lam) * (1 - (1 / (k - 1)) * (gam / (lam + gam))) ∧
    ((k - 1) / lam) * (1 - 1 / (k - 1)) < (k - 2) / lam + 1 / (lam + gam) := by
  have hk1 : 0 < k - 1 := by linarith
  have hlg : 0 < lam + gam := by linarith
  refine ⟨?_, ?_⟩
  · field_simp [ne_of_gt hlam, ne_of_gt hk1, ne_of_gt hlg]
    ring
  · have hEq : ((k - 1) / lam) * (1 - 1 / (k - 1)) = (k - 2) / lam := by
      field_simp [ne_of_gt hlam, ne_of_gt hk1]
      ring
    rw [hEq]
    have hpos : 0 < 1 / (lam + gam) := by positivity
    linarith

/-- 3. Exact Size Fisher information cancellation in sphere-consistent ADF. -/
theorem sphere_adf_exact_size_fisher_identity
    (r w : ℝ) (hr : 0 < r) (hw : 0 ≤ w) :
    1 / r - ((r - w) ^ 2 + 2 * r * w) / (r * (r + w) ^ 2) = 2 * w / (r + w) ^ 2 := by
  have hs : 0 < r + w := by linarith
  field_simp [ne_of_gt hr, ne_of_gt hs]
  ring

/-- 4. Projective effective precision `κ/p = κ + k - 1` and noisy shrinkage `1/(1 + r)`. -/
theorem projective_eff_precision_and_noisy_shrinkage
    (k kap r : ℝ) (hk : 2 ≤ k) (hkap : 0 < kap) (hr : 0 < r) :
    let e := (k - 1) / kap
    let p := 1 / (1 + e)
    kap / p = kap + k - 1 ∧
    (k / r) / (k + k / r) = 1 / (1 + r) := by
  dsimp only
  have hkpos : 0 < k := by linarith
  have hden : 0 < 1 + (k - 1) / kap := by
    have : 0 < (k - 1) / kap := div_pos (by linarith) hkap
    linarith
  have h1r : 0 < 1 + r := by linarith
  have hkkr : 0 < k + k / r := by positivity
  refine ⟨?_, ?_⟩
  · field_simp [ne_of_gt hkap, ne_of_gt hden]
    ring
  · field_simp [ne_of_gt hr, ne_of_gt hkpos, ne_of_gt h1r, ne_of_gt hkkr]
    ring

end NoisySharedLineAudit
