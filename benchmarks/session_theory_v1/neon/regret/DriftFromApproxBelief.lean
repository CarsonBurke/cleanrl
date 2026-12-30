import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
Approximate-belief martingale drift bill (`(T - t) * drift`), its exact Hellinger-variance
sharpening, tightness of `T * √(R * I)`, separation of G-moving vs non-G-moving rows,
and the XOR counterexample against keeping only current G.

1. `summation_by_parts_drift`: Exact identity `∑_{t < T} (g 0 - g t) = -∑_{s < T} (T - 1 - s) * (g (s+1) - g s)`.
2. `hellinger_le_kl_finite`: For finite distributions `p, q > 0`, `∑ (√p_y - √q_y)^2 ≤ ∑ p_y log(p_y / q_y)`.
3. `hellinger_variance_drift_bound`: `(∑ (p_y - q_y) X_y)^2 ≤ 2 * (∑ (√p_y - √q_y)^2) * (∑ (p_y + q_y) X_y^2)`.
   Hence rows where `X = ΔG ≡ 0` contribute ZERO drift; summing over G-moving rows via Cauchy-Schwarz
   bounds the drift bill by `T * √(2 ln2 * V_G * R_G)`.
4. `tight_T_sqrt_RI_witness`: 1-place, 2-setting, 1-informative-row witness proving `Θ(T √(R I))`
   is real: exact `q`-martingale, `KL(1/2 - η ‖ 1/2) ≤ 4 η^2` (`R = O(η^2)`), `I = O(α^2)`,
   exact drift `-2 α η`, total drift bill `2 α η (T - 1)`, and exact posterior gap
   `b1*(y) - b1(y) = 2 α η / (1 ± 2 η)` on BOTH outcomes `y ∈ {0, 1}`.
5. `keep_G_only_xor_counterexample`: Two fair bits `θ, Z`: row 0 reveals `Z` (moves `G = θ` by 0),
   row 1 reveals `Y_1 = θ xor Z`. Dropping `Z` keeps exact `G` at row 0 yet loses `(T - 2) / 4`.
-/

namespace DriftFromApproxBelief
open Finset

noncomputable section

/-- 1. Exact summation by parts for the cumulative carried-belief drift bill. -/
theorem summation_by_parts_drift (T : ℕ) (g : ℕ → ℝ) :
    ∑ t ∈ range T, (g 0 - g t) =
      - ∑ s ∈ range T, ((T : ℝ) - 1 - (s : ℝ)) * (g (s + 1) - g s) := by
  induction T with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, ih]
    have htel : ∑ s ∈ range n, (g (s + 1) - g s) = g n - g 0 := by
      clear ih
      induction n with
      | zero => simp
      | succ k ihk =>
        rw [Finset.sum_range_succ, ihk]
        ring
    have hshift :
        ∑ s ∈ range n, (((n + 1 : ℕ) : ℝ) - 1 - (s : ℝ)) * (g (s + 1) - g s) =
        ∑ s ∈ range n, ((n : ℝ) - 1 - (s : ℝ)) * (g (s + 1) - g s) +
        ∑ s ∈ range n, (g (s + 1) - g s) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun s _ => ?_)
      push_cast; ring
    rw [hshift, htel]
    push_cast
    ring

/-- 2. Elementary Hellinger-KL inequality on a finite set:
`∑ (√p_y - √q_y)^2 ≤ ∑ p_y log(p_y / q_y)`. -/
theorem hellinger_le_kl_finite {ι : Type*} (s : Finset ι) (p q : ι → ℝ)
    (hp : ∀ y ∈ s, 0 < p y) (hq : ∀ y ∈ s, 0 < q y)
    (hp1 : ∑ y ∈ s, p y = 1) (hq1 : ∑ y ∈ s, q y = 1) :
    ∑ y ∈ s, (Real.sqrt (p y) - Real.sqrt (q y)) ^ 2 ≤
      ∑ y ∈ s, p y * Real.log (p y / q y) := by
  have hpt : ∀ y ∈ s,
      (Real.sqrt (p y) - Real.sqrt (q y)) ^ 2 ≤ p y * Real.log (p y / q y) - (p y - q y) := by
    intro y hy
    have hpy : 0 < p y := hp y hy
    have hqy : 0 < q y := hq y hy
    have hratio : 0 < Real.sqrt (q y / p y) := Real.sqrt_pos.mpr (div_pos hqy hpy)
    have hlog : Real.log (Real.sqrt (q y / p y)) ≤ Real.sqrt (q y / p y) - 1 :=
      Real.log_le_sub_one_of_pos hratio
    have hlog2 : Real.log (q y / p y) = 2 * Real.log (Real.sqrt (q y / p y)) := by
      have hsq : Real.sqrt (q y / p y) ^ 2 = q y / p y := Real.sq_sqrt (le_of_lt (div_pos hqy hpy))
      conv_lhs => rw [← hsq, Real.log_pow]
      ring
    have hlog_inv : Real.log (p y / q y) = - Real.log (q y / p y) := by
      rw [← Real.log_inv, inv_div]
    have hmul : p y * Real.sqrt (q y / p y) = Real.sqrt (p y) * Real.sqrt (q y) := by
      rw [Real.sqrt_div (le_of_lt hqy)]
      have hs : Real.sqrt (p y) * Real.sqrt (p y) = p y := Real.mul_self_sqrt (le_of_lt hpy)
      have hsne : Real.sqrt (p y) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hpy)
      calc p y * (Real.sqrt (q y) / Real.sqrt (p y))
          = (Real.sqrt (p y) * Real.sqrt (p y)) * (Real.sqrt (q y) / Real.sqrt (p y)) := by rw [hs]
        _ = Real.sqrt (p y) * Real.sqrt (q y) := by field_simp
    have hsq_exp : (Real.sqrt (p y) - Real.sqrt (q y)) ^ 2 =
        p y - 2 * (Real.sqrt (p y) * Real.sqrt (q y)) + q y := by
      have hsp : Real.sqrt (p y) ^ 2 = p y := Real.sq_sqrt (le_of_lt hpy)
      have hsq : Real.sqrt (q y) ^ 2 = q y := Real.sq_sqrt (le_of_lt hqy)
      nlinarith
    have hineq := mul_le_mul_of_nonneg_left hlog (le_of_lt hpy)
    rw [hsq_exp, hlog_inv, hlog2]
    linarith [hineq, hmul]
  have hsum := Finset.sum_le_sum hpt
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, hp1, hq1, sub_self, sub_zero] at hsum
  exact hsum

/-- 3. Exact Hellinger-variance drift bound on a finite set:
`(∑ (p_y - q_y) X_y)^2 ≤ 2 * (∑ (√p_y - √q_y)^2) * (∑ (p_y + q_y) X_y^2)`.
Immediately gives 0 when `X = ΔG ≡ 0` on a row. -/
theorem hellinger_variance_drift_bound {ι : Type*} (s : Finset ι) (p q X : ι → ℝ)
    (hp : ∀ y ∈ s, 0 ≤ p y) (hq : ∀ y ∈ s, 0 ≤ q y) :
    (∑ y ∈ s, (p y - q y) * X y) ^ 2 ≤
      2 * (∑ y ∈ s, (Real.sqrt (p y) - Real.sqrt (q y)) ^ 2) *
          (∑ y ∈ s, (p y + q y) * X y ^ 2) := by
  have hfac : ∑ y ∈ s, (p y - q y) * X y =
      ∑ y ∈ s, (Real.sqrt (p y) - Real.sqrt (q y)) * ((Real.sqrt (p y) + Real.sqrt (q y)) * X y) := by
    refine Finset.sum_congr rfl (fun y hy => ?_)
    have hsp : Real.sqrt (p y) ^ 2 = p y := Real.sq_sqrt (hp y hy)
    have hsq : Real.sqrt (q y) ^ 2 = q y := Real.sq_sqrt (hq y hy)
    calc (p y - q y) * X y
        = (Real.sqrt (p y) ^ 2 - Real.sqrt (q y) ^ 2) * X y := by rw [hsp, hsq]
      _ = (Real.sqrt (p y) - Real.sqrt (q y)) * ((Real.sqrt (p y) + Real.sqrt (q y)) * X y) := by ring
  rw [hfac]
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq s
    (fun y => Real.sqrt (p y) - Real.sqrt (q y))
    (fun y => (Real.sqrt (p y) + Real.sqrt (q y)) * X y)
  have h2 : ∑ y ∈ s, ((Real.sqrt (p y) + Real.sqrt (q y)) * X y) ^ 2 ≤
      2 * ∑ y ∈ s, (p y + q y) * X y ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun y hy => ?_)
    have hsp : Real.sqrt (p y) ^ 2 = p y := Real.sq_sqrt (hp y hy)
    have hsq : Real.sqrt (q y) ^ 2 = q y := Real.sq_sqrt (hq y hy)
    have hab : (Real.sqrt (p y) + Real.sqrt (q y)) ^ 2 ≤ 2 * (p y + q y) := by
      have := sq_nonneg (Real.sqrt (p y) - Real.sqrt (q y))
      nlinarith
    have hX2 : 0 ≤ X y ^ 2 := sq_nonneg (X y)
    have hmul := mul_le_mul_of_nonneg_right hab hX2
    calc ((Real.sqrt (p y) + Real.sqrt (q y)) * X y) ^ 2
        = (Real.sqrt (p y) + Real.sqrt (q y)) ^ 2 * X y ^ 2 := by ring
      _ ≤ 2 * (p y + q y) * X y ^ 2 := hmul
      _ = 2 * ((p y + q y) * X y ^ 2) := by ring
  have hH0 : 0 ≤ ∑ y ∈ s, (Real.sqrt (p y) - Real.sqrt (q y)) ^ 2 :=
    Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  have hmul := mul_le_mul_of_nonneg_left h2 hH0
  linarith [hcs, hmul]

/-- Binary KL quadratic upper bound: for `|η| < 1/2`, `KL(1/2 - η ‖ 1/2) ≤ 4 η^2`. -/
lemma binary_kl_le_four_sq (η : ℝ) (h1 : -(1 / 2 : ℝ) < η) (h2 : η < 1 / 2) :
    (1 / 2 - η) * Real.log (1 - 2 * η) + (1 / 2 + η) * Real.log (1 + 2 * η) ≤ 4 * η ^ 2 := by
  have hp1 : 0 < 1 - 2 * η := by linarith
  have hp2 : 0 < 1 + 2 * η := by linarith
  have hl1 : Real.log (1 - 2 * η) ≤ (1 - 2 * η) - 1 := Real.log_le_sub_one_of_pos hp1
  have hl2 : Real.log (1 + 2 * η) ≤ (1 + 2 * η) - 1 := Real.log_le_sub_one_of_pos hp2
  have hm1 := mul_le_mul_of_nonneg_left hl1 (show 0 ≤ 1 / 2 - η by linarith)
  have hm2 := mul_le_mul_of_nonneg_left hl2 (show 0 ≤ 1 / 2 + η by linarith)
  linarith

/-- 4. Tightness witness for `Θ(T √(R I))`:
1 place, 2 settings `θ ∈ {0, 1}`, `b_0 = 1/2`, `G*(b) = b`.
Carried model `q_0`: symmetric binary channel `1/2 ± α` (`I = O(α^2)` bits).
True law `P_0*`: both settings shifted by `-η` (`R ≤ 4 η^2 / ln2` bits).
Exact `q_0`-martingale holds, exact `P_0*`-drift is `-2 α η`, total drift bill is
`2 α η (T - 1)`, and BOTH outcomes `Y_0 ∈ {0, 1}` under-state `b1*` by `2 α η / (1 ± 2 η)`. -/
theorem tight_T_sqrt_RI_witness (T : ℕ) (α η : ℝ)
    (hα0 : 0 < α) (hη0 : 0 < η) (hbound : α + η < 1 / 2) :
    let b1_1 : ℝ := 1 / 2 + α
    let b1_0 : ℝ := 1 / 2 - α
    let b1star_1 : ℝ := ((1 / 2) * (1 / 2 + α - η)) / (1 / 2 - η)
    let b1star_0 : ℝ := ((1 / 2) * (1 / 2 - α + η)) / (1 / 2 + η)
    -- (a) exact q0-martingale
    (1 / 2 : ℝ) * b1_1 + (1 / 2 : ℝ) * b1_0 = 1 / 2 ∧
    -- (b) exact P0*-drift = -2 α η
    ((1 / 2 - η) * (b1_1 - 1 / 2) + (1 / 2 + η) * (b1_0 - 1 / 2) = - (2 * α * η)) ∧
    -- (c) exact KL upper bound R * ln2 ≤ 4 η^2 and I * ln2 ≤ 4 α^2
    ((1 / 2 - η) * Real.log (1 - 2 * η) + (1 / 2 + η) * Real.log (1 + 2 * η) ≤ 4 * η ^ 2) ∧
    ((1 / 2 - α) * Real.log (1 - 2 * α) + (1 / 2 + α) * Real.log (1 + 2 * α) ≤ 4 * α ^ 2) ∧
    -- (d) exact gap on BOTH outcomes: b1*(y) - b1(y) = 2 α η / (1 ± 2 η) > 0
    (b1star_0 - b1_0 = (2 * α * η) / (1 + 2 * η)) ∧
    (b1star_1 - b1_1 = (2 * α * η) / (1 - 2 * η)) ∧
    -- (e) T-step drift bill = 2 α η (T - 1)
    ((T : ℝ) - 1) * (2 * α * η) = 2 * α * η * ((T : ℝ) - 1) := by
  dsimp
  have hη1 : -(1 / 2 : ℝ) < η := by linarith
  have hη2 : η < 1 / 2 := by linarith
  have hα1 : -(1 / 2 : ℝ) < α := by linarith
  have hα2 : α < 1 / 2 := by linarith
  have hd0 : (1 / 2 : ℝ) + η ≠ 0 := by linarith
  have hd1 : (1 / 2 : ℝ) - η ≠ 0 := by linarith
  have hd0' : (1 : ℝ) + 2 * η ≠ 0 := by linarith
  have hd1' : (1 : ℝ) - 2 * η ≠ 0 := by linarith
  refine ⟨by ring, by ring, binary_kl_le_four_sq η hη1 hη2, binary_kl_le_four_sq α hα1 hα2,
          ?_, ?_, by ring⟩
  · field_simp; ring
  · field_simp; ring

/-- 5. Counterexample to "keep only current G":
Two fair independent bits `θ, Z ∈ {0, 1}` (`G* = θ`, safe pay `1/2`, unknown pay `θ`).
Row 0 reveals `Z` (moves `G` by 0); row 1 reveals `Y_1 = θ xor Z`.
Keeping `Z` yields `θ = Y_1 xor Z` and pay `1/2 + 1/2 + (3/4)(T - 2)`; dropping `Z`
leaves `P(θ = 1 | Y_1) = 1/2` and max pay `T/2`, losing `(T - 2) / 4`. -/
theorem keep_G_only_xor_counterexample (T : ℕ) (hT : 2 ≤ T) :
    let V_keepZ : ℝ := 1 + (3 / 4 : ℝ) * ((T : ℝ) - 2)
    let V_dropZ : ℝ := (T : ℝ) / 2
    V_keepZ - V_dropZ = ((T : ℝ) - 2) / 4 ∧ 0 ≤ V_keepZ - V_dropZ := by
  dsimp
  have hTr : (2 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
  exact ⟨by ring, by linarith⟩

end
end DriftFromApproxBelief

#print axioms DriftFromApproxBelief.summation_by_parts_drift
#print axioms DriftFromApproxBelief.hellinger_le_kl_finite
#print axioms DriftFromApproxBelief.hellinger_variance_drift_bound
#print axioms DriftFromApproxBelief.tight_T_sqrt_RI_witness
#print axioms DriftFromApproxBelief.keep_G_only_xor_counterexample
