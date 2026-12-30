import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Local price of a small memory drop (smooth Hessian vs Gaussian moment correction
vs first-order kink MAD), XOR trapezoid flat pieces, and exact 100%-limit failure
of single-drop and L-write-window pricing against full-memory V*.
-/

namespace DropPricing
open Finset
noncomputable section

/-- 1. Exact second-order Jensen gap for a quadratic value function
`V(b) = a + g*b + (1/2)*h*b^2`: equals `(1/2) * h * Var(b)`. -/
theorem smooth_drop_exact_quadratic {ι : Type*} (s : Finset ι)
    (p b : ι → ℝ) (a g h : ℝ)
    (hsum : ∑ i ∈ s, p i = 1) :
    let bbar := ∑ i ∈ s, p i * b i
    let V : ℝ → ℝ := fun x => a + g * x + (1 / 2) * h * x ^ 2
    (∑ i ∈ s, p i * V (b i)) - V bbar =
      (1 / 2) * h * (∑ i ∈ s, p i * (b i - bbar) ^ 2) := by
  set bbar := ∑ i ∈ s, p i * b i
  have hmean : ∑ i ∈ s, p i * (b i - bbar) = 0 := by
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, hsum, one_mul, bbar, sub_self]
  have hvar : ∑ i ∈ s, p i * (b i - bbar) ^ 2 = (∑ i ∈ s, p i * b i ^ 2) - bbar ^ 2 := by
    have hexp : ∑ i ∈ s, p i * (b i - bbar) ^ 2 =
        ∑ i ∈ s, (p i * b i ^ 2 - 2 * bbar * (p i * b i) + bbar ^ 2 * p i) :=
      sum_congr rfl (fun i _ => by ring)
    rw [hexp, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, hsum]
    simp only [bbar]
    ring
  have hVsum : ∑ i ∈ s, p i * (a + g * b i + (1 / 2) * h * b i ^ 2) =
      a * (∑ i ∈ s, p i) + g * (∑ i ∈ s, p i * b i) + (1 / 2) * h * (∑ i ∈ s, p i * b i ^ 2) := by
    have hexp : ∑ i ∈ s, p i * (a + g * b i + (1 / 2) * h * b i ^ 2) =
        ∑ i ∈ s, (a * p i + g * (p i * b i) + ((1 / 2) * h) * (p i * b i ^ 2)) :=
      sum_congr rfl (fun i _ => by ring)
    rw [hexp, sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum]
  dsimp only
  rw [hVsum, hsum, hvar]
  simp only [bbar]
  ring

/-- 2. Gaussian moment drop price: when `V(μ, Σ) = (1/2)*q*μ^2 + β*Σ` and a drop
replaces `(μ_i, Σ_pre)` by `(μbar, Σ_pre + ΔΣ)` with `ΔΣ = Var(μ_i)`,
the exact drop price is `((1/2)*q - β) * ΔΣ`.
When future rows reveal `θ` cleanly (`β = q/2`), the two terms cancel to `0`. -/
theorem gaussian_moment_heat_cancel {ι : Type*} (s : Finset ι)
    (p μ : ι → ℝ) (q β sig_pre : ℝ)
    (hsum : ∑ i ∈ s, p i = 1) :
    let μbar := ∑ i ∈ s, p i * μ i
    let dSig := ∑ i ∈ s, p i * (μ i - μbar) ^ 2
    let V : ℝ → ℝ → ℝ := fun m sig => (1 / 2) * q * m ^ 2 + β * sig
    (∑ i ∈ s, p i * V (μ i) sig_pre) - V μbar (sig_pre + dSig) = ((1 / 2) * q - β) * dSig ∧
    (β = q / 2 → (∑ i ∈ s, p i * V (μ i) sig_pre) - V μbar (sig_pre + dSig) = 0) := by
  set μbar := ∑ i ∈ s, p i * μ i
  set dSig := ∑ i ∈ s, p i * (μ i - μbar) ^ 2
  have hquad := smooth_drop_exact_quadratic s p μ (β * sig_pre) 0 q hsum
  dsimp at hquad
  have hlhs : ∑ i ∈ s, p i * ((1 / 2) * q * μ i ^ 2 + β * sig_pre) =
      ∑ i ∈ s, p i * (β * sig_pre + 0 * μ i + (1 / 2) * q * μ i ^ 2) := by
    refine sum_congr rfl (fun i _ => by ring)
  have hmain : (∑ i ∈ s, p i * ((1 / 2) * q * μ i ^ 2 + β * sig_pre)) -
      ((1 / 2) * q * μbar ^ 2 + β * (sig_pre + dSig)) = ((1 / 2) * q - β) * dSig := by
    rw [hlhs]
    have hq' : (∑ i ∈ s, p i * (β * sig_pre + 0 * μ i + (1 / 2) * q * μ i ^ 2)) -
        (β * sig_pre + 0 * μbar + (1 / 2) * q * μbar ^ 2) = (1 / 2) * q * dSig := hquad
    linarith
  exact ⟨hmain, fun hβ => by rw [hmain, hβ]; ring⟩

/-- 3. Exact first-order MAD price at a kink:
`V(b) = V0 + max (g1 * (b - b0)) (g2 * (b - b0))` with `g2 ≤ g1` and `∑ p_i b_i = b0`.
Drop price equals `((g1 - g2) / 2) * ∑ p_i |b_i - b0|` — first order in `σ`, not `σ^2`. -/
theorem kink_drop_first_order_mad {ι : Type*} (s : Finset ι)
    (p b : ι → ℝ) (V0 g1 g2 b0 : ℝ)
    (hg : g2 ≤ g1)
    (hsum : ∑ i ∈ s, p i = 1)
    (hmean : ∑ i ∈ s, p i * b i = b0) :
    let V : ℝ → ℝ := fun x => V0 + max (g1 * (x - b0)) (g2 * (x - b0))
    (∑ i ∈ s, p i * V (b i)) - V b0 =
      ((g1 - g2) / 2) * (∑ i ∈ s, p i * |b i - b0|) := by
  have hmax : ∀ x : ℝ, max (g1 * (x - b0)) (g2 * (x - b0)) =
      ((g1 + g2) / 2) * (x - b0) + ((g1 - g2) / 2) * |x - b0| := by
    intro x
    rcases le_total 0 (x - b0) with h | h
    · rw [abs_of_nonneg h, max_eq_left (by nlinarith)]; ring
    · rw [abs_of_nonpos h, max_eq_right (by nlinarith)]; ring
  have hcenter : ∑ i ∈ s, p i * (b i - b0) = 0 := by
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, hsum, one_mul, hmean, sub_self]
  have hVb0 : V0 + max (g1 * (b0 - b0)) (g2 * (b0 - b0)) = V0 := by simp
  dsimp only
  rw [hVb0]
  have hrew : ∑ i ∈ s, p i * (V0 + max (g1 * (b i - b0)) (g2 * (b i - b0))) =
      V0 * (∑ i ∈ s, p i) + ((g1 + g2) / 2) * (∑ i ∈ s, p i * (b i - b0)) +
      ((g1 - g2) / 2) * (∑ i ∈ s, p i * |b i - b0|) := by
    rw [mul_sum, mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    refine sum_congr rfl (fun i _ => ?_)
    rw [hmax (b i)]
    ring
  rw [hrew, hsum, hcenter]
  ring

/-- 4. XOR optimal worth as a 3-piece trapezoid in `bZ = P(Z = 1 | M)` for `c ∈ (1/2, 1)`:
linear on `[0, 1-c]`, flat `c` on `[1-c, c]`, linear on `[c, 1]`.
Any contraction supported within a single piece has exact drop price `0`. -/
def xorTrapezoid (c bZ : ℝ) : ℝ :=
  (1 / 2) * (max c bZ + max c (1 - bZ))

theorem xor_trapezoid_pieces (c bZ : ℝ) (hc : 1 / 2 ≤ c) :
    (bZ ≤ 1 - c → xorTrapezoid c bZ = (1 + c - bZ) / 2) ∧
    (1 - c ≤ bZ ∧ bZ ≤ c → xorTrapezoid c bZ = c) ∧
    (c ≤ bZ → xorTrapezoid c bZ = (c + bZ) / 2) := by
  refine ⟨fun h => ?_, fun ⟨h1, h2⟩ => ?_, fun h => ?_⟩ <;> dsimp [xorTrapezoid]
  · rw [max_eq_left (by linarith), max_eq_right (by linarith)]; ring
  · rw [max_eq_left (by linarith), max_eq_left (by linarith)]; ring
  · rw [max_eq_right (by linarith), max_eq_left (by linarith)]; ring

/-- Any contraction supported inside the upper linear piece `[c, 1]` of `xorTrapezoid`
has exact drop price `0` (and identically inside the flat piece `[1-c, c]`). -/
theorem xor_single_piece_drop_zero {ι : Type*} (s : Finset ι)
    (c : ℝ) (hc : 1 / 2 ≤ c) (p b : ι → ℝ)
    (hp : ∀ i ∈ s, 0 ≤ p i) (hsum : ∑ i ∈ s, p i = 1)
    (hpiece : ∀ i ∈ s, c ≤ b i) :
    (∑ i ∈ s, p i * xorTrapezoid c (b i)) - xorTrapezoid c (∑ i ∈ s, p i * b i) = 0 := by
  have hbar : c ≤ ∑ i ∈ s, p i * b i := by
    have hle : ∑ i ∈ s, p i * c ≤ ∑ i ∈ s, p i * b i :=
      sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (hpiece i hi) (hp i hi))
    rw [← sum_mul, hsum, one_mul] at hle
    exact hle
  have hlin : ∑ i ∈ s, p i * xorTrapezoid c (b i) =
      (c / 2) * (∑ i ∈ s, p i) + (1 / 2) * (∑ i ∈ s, p i * b i) := by
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl (fun i hi => ?_)
    rw [(xor_trapezoid_pieces c (b i) hc).2.2 (hpiece i hi)]
    ring
  rw [hlin, hsum, (xor_trapezoid_pieces c (∑ i ∈ s, p i * b i) hc).2.2 hbar]
  ring

/-- 5. Exact 100%-limit failure of both single-drop (`L = 1`) and `L`-write-window pricing
against full-memory `V*` under a 1-bit room constraint:
Bit `A` (shown at row 0, paid at end with stake `1`, gain `1/4`) competes against
`K` short-lived bits `B_1..B_K` (each stake `1/(L+1)`, gain `1/(4*(L+1))`).
(a) Every `L`-write window strictly prefers keeping `A` and dropping all `L` of `B_t`
    because `L/(4*(L+1)) < 1/4`.
(b) Over `K > L + 1` steps, the `L`-window rule earns `1/4` vs optimal 1-bit `K/(4*(L+1))`,
    losing fraction `1 - (L + 1) / K` of the optimal 1-bit gain (→ 100% as `K → ∞`). -/
theorem slot_competition_L_window_full_loss (L K : ℕ) (hK : L + 1 < K) :
    let gain_A : ℝ := 1 / 4
    let gain_B : ℝ := 1 / (4 * ((L : ℝ) + 1))
    let window_drop_B : ℝ := (L : ℝ) * gain_B
    let opt_1bit : ℝ := (K : ℝ) * gain_B
    let greedy_L : ℝ := gain_A
    window_drop_B < gain_A ∧
    greedy_L < opt_1bit ∧
    (opt_1bit - greedy_L) / opt_1bit = 1 - ((L : ℝ) + 1) / (K : ℝ) := by
  dsimp
  have hLpos : (0 : ℝ) < (L : ℝ) + 1 := by positivity
  have hKpos : (0 : ℝ) < (K : ℝ) := by
    have : 0 < K := by omega
    exact_mod_cast this
  have hLK : (L : ℝ) + 1 < (K : ℝ) := by exact_mod_cast hK
  refine ⟨?_, ?_, ?_⟩
  · rw [show (L : ℝ) * (1 / (4 * ((L : ℝ) + 1))) = (L : ℝ) / (4 * ((L : ℝ) + 1)) by ring]
    rw [div_lt_div_iff₀ (by positivity) (by norm_num)]
    linarith
  · rw [show (K : ℝ) * (1 / (4 * ((L : ℝ) + 1))) = (K : ℝ) / (4 * ((L : ℝ) + 1)) by ring]
    rw [div_lt_div_iff₀ (by norm_num) (by positivity)]
    linarith
  · field_simp

end
end DropPricing

#print axioms DropPricing.smooth_drop_exact_quadratic
#print axioms DropPricing.gaussian_moment_heat_cancel
#print axioms DropPricing.kink_drop_first_order_mad
#print axioms DropPricing.xor_trapezoid_pieces
#print axioms DropPricing.xor_single_piece_drop_zero
#print axioms DropPricing.slot_competition_L_window_full_loss
