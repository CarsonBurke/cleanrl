import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.GroupWithZero.Finset
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# How much of independent cell signs a finite memory can explain

Item 293. A uniform function from the cell set to Bool gives independent
fair signs. The memory can inspect the entire function before storing a
message. The reader learns the queried cell only after that write.

An arbitrary real prediction earns the decrease in squared error from
predicting zero. All logarithms are natural.
-/

namespace CellBits
open Finset
noncomputable section

def sign (b : Bool) : ℝ := if b then 1 else -1

def gain (b : Bool) (v : ℝ) : ℝ := 2 * sign b * v - v ^ 2

theorem gain_eq (b : Bool) (v : ℝ) : gain b v = 1 - (sign b - v) ^ 2 := by
  cases b <;> simp [gain, sign] <;> ring

/-- For one fair sign, the mean exponential of half the gain is at most one. -/
theorem one_cell (v : ℝ) : (∑ b : Bool, Real.exp (gain b v / 2)) ≤ 2 := by
  have ht : gain true v / 2 = v - v ^ 2 / 2 := by simp [gain, sign]; ring
  have hf : gain false v / 2 = -v - v ^ 2 / 2 := by simp [gain, sign]; ring
  rw [Fintype.sum_bool, ht, hf, Real.exp_sub, Real.exp_sub, ← add_div]
  apply (div_le_iff₀ (Real.exp_pos _)).mpr
  have h := Real.cosh_le_exp_half_sq v
  rw [Real.cosh_eq] at h
  linarith

variable {ι W : Type*} [Fintype ι] [DecidableEq ι]

def total (H : ι → Bool) (v : ι → ℝ) : ℝ := ∑ i, gain (H i) (v i)

/-- Sum over the whole sign cube for a single fixed vector of forecasts. -/
theorem fixed_forecast (v : ι → ℝ) :
    (∑ H : ι → Bool, Real.exp (total H v / 2)) ≤ (Fintype.card (ι → Bool) : ℝ) := by
  simp_rw [total, sum_div, Real.exp_sum]
  rw [← Fintype.prod_sum (κ := fun _ : ι => Bool)
    (fun i b => Real.exp (gain b (v i) / 2))]
  calc
    _ ≤ ∏ _i : ι, (2 : ℝ) :=
      prod_le_prod₀ (fun _ _ => sum_nonneg fun _ _ => (Real.exp_pos _).le)
        (fun i _ => one_cell (v i))
    _ = _ := by simp

/-- The writer may depend arbitrarily on the signs. Sum over all allowed
messages to remove that dependence before applying the fixed-vector bound. -/
theorem memory_exp (messages : Finset W) (write : (ι → Bool) → W)
    (hw : ∀ H, write H ∈ messages) (read : W → ι → ℝ) :
    (∑ H, Real.exp (total H (read (write H)) / 2)) ≤
      (messages.card : ℝ) * Fintype.card (ι → Bool) := by
  calc
    _ ≤ ∑ H : ι → Bool, ∑ w ∈ messages, Real.exp (total H (read w) / 2) :=
      sum_le_sum fun H _ => single_le_sum (fun _ _ => (Real.exp_pos _).le) (hw H)
    _ = ∑ w ∈ messages, ∑ H : ι → Bool, Real.exp (total H (read w) / 2) := sum_comm
    _ ≤ ∑ _w ∈ messages, (Fintype.card (ι → Bool) : ℝ) :=
      sum_le_sum fun w _ => fixed_forecast (read w)
    _ = _ := by simp

/-- Tangency of exp after subtracting log K gives the needed mean bound. -/
theorem mean_le_log {S : Type*} [Fintype S] [Nonempty S] (g : S → ℝ) {K : ℝ}
    (hK : 0 < K) (h : (∑ x, Real.exp (g x / 2)) ≤ K * Fintype.card S) :
    (∑ x, g x) / (Fintype.card S : ℝ) ≤ 2 * Real.log K := by
  have hs := sum_le_sum (s := univ) (fun x _ => Real.add_one_le_exp (g x / 2 - Real.log K))
  simp only [Real.exp_sub, Real.exp_log hK, sum_add_distrib, sum_sub_distrib,
    ← sum_div, sum_const, card_univ, nsmul_eq_mul, mul_one] at hs
  have ht : (∑ x, Real.exp (g x / 2)) / K ≤ Fintype.card S :=
    (div_le_iff₀ hK).mpr (by rwa [mul_comm])
  have hS : (0 : ℝ) < Fintype.card S := by positivity
  apply (div_le_iff₀ hS).mpr
  linarith

/-- A bound by the size of any set containing the range of the writer. -/
theorem total_le_log_card (messages : Finset W) (write : (ι → Bool) → W)
    (hw : ∀ H, write H ∈ messages) (read : W → ι → ℝ) :
    (∑ H, total H (read (write H))) / (Fintype.card (ι → Bool) : ℝ) ≤
      2 * Real.log messages.card := by
  have hn : messages.Nonempty := ⟨_, hw (fun _ => false)⟩
  exact mean_le_log (fun H => total H (read (write H)))
    (Nat.cast_pos.mpr (card_pos.mpr hn)) (memory_exp messages write hw read)

/-- Even the best R-bit summary of all the signs has limited total gain. -/
theorem total_le (R : ℕ) (messages : Finset W) (hR : messages.card ≤ 2 ^ R)
    (write : (ι → Bool) → W) (hw : ∀ H, write H ∈ messages) (read : W → ι → ℝ) :
    (∑ H, total H (read (write H))) / (Fintype.card (ι → Bool) : ℝ) ≤
      2 * R * Real.log 2 := by
  have hn : messages.Nonempty := ⟨_, hw (fun _ => false)⟩
  have hpos : (0 : ℝ) < messages.card := Nat.cast_pos.mpr (card_pos.mpr hn)
  have hcast : (messages.card : ℝ) ≤ 2 ^ R := by exact_mod_cast hR
  have hlog := Real.log_le_log hpos hcast
  rw [Real.log_pow] at hlog
  exact (total_le_log_card messages write hw read).trans (by linarith)

/-- A fresh query is uniform on all cells and independent of the signs. -/
theorem uniform_cell [Nonempty ι] (R : ℕ) (messages : Finset W)
    (hR : messages.card ≤ 2 ^ R) (write : (ι → Bool) → W)
    (hw : ∀ H, write H ∈ messages) (read : W → ι → ℝ) :
    (∑ H, (∑ i, gain (H i) (read (write H) i)) / (Fintype.card ι : ℝ)) /
        (Fintype.card (ι → Bool) : ℝ) ≤
      2 * R * Real.log 2 / Fintype.card ι := by
  rw [← sum_div, div_right_comm]
  exact div_le_div_of_nonneg_right (total_le R messages hR write hw read) (by positivity)

/-- Even a randomized writer cannot improve on the best message for each
sign vector. The conditional law may depend on every cell. -/
theorem randomized_uniform_cell [Nonempty ι] (R : ℕ) (messages : Finset W)
    (hR : messages.card ≤ 2 ^ R) (law : (ι → Bool) → W → ℝ)
    (hpos : ∀ H, ∀ w ∈ messages, 0 ≤ law H w)
    (hmass : ∀ H, ∑ w ∈ messages, law H w = 1) (read : W → ι → ℝ) :
    (∑ H, (∑ w ∈ messages, law H w * total H (read w)) / (Fintype.card ι : ℝ)) /
        (Fintype.card (ι → Bool) : ℝ) ≤
      2 * R * Real.log 2 / Fintype.card ι := by
  have hn : messages.Nonempty := by
    by_contra! he
    simpa [he] using hmass (fun _ => false)
  obtain ⟨write, hw⟩ := Classical.axiomOfChoice
    (fun H : ι → Bool => messages.exists_max_image (fun w => total H (read w)) hn)
  refine le_trans ?_ (uniform_cell R messages hR write (fun H => (hw H).1) read)
  refine div_le_div_of_nonneg_right (sum_le_sum fun H _ => ?_) (by positivity)
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  calc
    _ ≤ ∑ w ∈ messages, law H w * total H (read (write H)) :=
      sum_le_sum fun w hw' => mul_le_mul_of_nonneg_left ((hw H).2 w hw') (hpos H w hw')
    _ = total H (read (write H)) := by rw [← sum_mul, hmass, one_mul]

#print axioms gain_eq
#print axioms fixed_forecast
#print axioms memory_exp
#print axioms total_le_log_card
#print axioms total_le
#print axioms uniform_cell
#print axioms randomized_uniform_cell

end
end CellBits
