import SmallMemoryPay
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! Loss attributed to writes on one fixed course law. Indices start at 0.
Z j is available before report j. It is a function of Z (j-1) and
the preceding report. The retained suffix in this proof is accounting
only. The learner never stores or replays it. -/
namespace ForecastWrite
open Finset Real
noncomputable section

variable {Ω Z A : Type*} [Fintype Ω]
variable (p : Ω → ℝ) (z : ℕ → Ω → Z) (y : ℕ → Ω → A)

/-- Two tapes have the same code at cut j and the same raw suffix
from j through t-1. -/
def same (j t : ℕ) (u v : Ω) : Prop :=
  z j u = z j v ∧ ∀ k, j ≤ k → k < t → y k u = y k v

omit [Fintype Ω] in
theorem nested (j t : ℕ) (h : j < t) (u v : Ω)
    (write : ∀ i a b, z i a = z i b → y i a = y i b → z (i+1) a = z (i+1) b)
    (hv : same z y j t u v) : same z y (j+1) t u v := by
  exact ⟨write j u v hv.1 (hv.2 j le_rfl h),
    fun k hk hl => hv.2 k (Nat.le_trans (Nat.le_succ j) hk) hl⟩

/-- Joint entropy of (code at j, raw suffix before t). -/
def B (j t : ℕ) : ℝ := by
  classical
  exact ∑ u, -p u * log (∑ v ∈ univ.filter (same z y j t u), p v)

/-- Expected honest loss for report t at a specified earlier cut j. -/
def H (j t : ℕ) := B p z y j (t+1) - B p z y j t

/-- Contribution to report t from the write following report j. -/
def cell (j t : ℕ) := H p z y (j+1) t - H p z y j t

/-- Conditional information of that write about the whole suffix. -/
def charge (j n : ℕ) :=
  (B p z y (j+1) n - B p z y (j+1) (j+1)) -
  (B p z y j n - B p z y j (j+1))

theorem column (t : ℕ) (issued calibrated : ℝ) :
    issued - H p z y 0 t =
      (∑ j ∈ range t, cell p z y j t) +
       (calibrated - H p z y t t) + (issued - calibrated) := by
  unfold cell
  rw [sum_range_sub (fun j => H p z y j t)]
  ring

/-- Accumulate a write's charge report by report. -/
theorem row (j n : ℕ) :
    ∑ k ∈ range n, cell p z y j (j+1+k) = charge p z y j (j+1+n) := by
  induction n with
  | zero => simp [charge]
  | succ n ih =>
    rw [sum_range_succ, ih]
    simp only [charge, cell, H, Nat.add_succ]
    ring

/-- Lifetime excess equals the sum of the write charges and the
two terminal read errors. This includes the free final write. -/
theorem lifetime (n : ℕ) (issued calibrated : ℕ → ℝ) :
    (∑ t ∈ range n, (issued t - H p z y 0 t)) =
      (∑ j ∈ range n, charge p z y j n) +
      (∑ t ∈ range n, (calibrated t - H p z y t t)) +
      ∑ t ∈ range n, (issued t - calibrated t) := by
  have splits : ∀ j, charge p z y j n =
      (B p z y (j+1) n - B p z y j n) -
      (B p z y (j+1) (j+1) - B p z y j j) + H p z y j j := by
    intro j; unfold charge H; ring
  simp_rw [splits, sum_add_distrib, sum_sub_distrib]
  have a := sum_range_sub (fun j => B p z y j n) n
  have b := sum_range_sub (fun j => B p z y j j) n
  have c : ∑ j ∈ range n, H p z y 0 j = B p z y 0 n - B p z y 0 0 :=
    sum_range_sub (B p z y 0) n
  rw [sum_sub_distrib] at a b
  linarith only [a, b, c]

/-- In one retained cell, replacing the suffix forecast q by its
conditional barycenter removes exactly KL(center || q). Expressed
in log coordinates so only supported scores need to be supplied. -/
theorem centroid {I J : Type*} [Fintype I] [Fintype J]
    (w : I → ℝ) (P logP : I → J → ℝ) (center logCenter logQ : J → ℝ)
    (mix : ∀ j, (∑ i, w i * P i j) = center j) :
    (∑ i, ∑ j, w i * P i j * (logP i j - logQ j)) =
    (∑ i, ∑ j, w i * P i j * (logP i j - logCenter j)) +
    ∑ j, center j * (logCenter j - logQ j) := by
  rw [sum_comm, sum_comm (f := fun i j => w i * P i j * (logP i j - logCenter j)),
    ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  rw [← mix j, sum_mul, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

theorem kl_nonneg {I : Type*} [Fintype I] (P Q : I → ℝ)
    (posP : ∀ i, 0 ≤ P i) (posQ : ∀ i, 0 ≤ Q i)
    (supp : ∀ i, 0 < P i → 0 < Q i) (norm : ∑ i, P i = ∑ i, Q i) :
    0 ≤ ∑ i, P i * (log (P i) - log (Q i)) := by
  have zero : ∑ i, (P i-Q i) = 0 := by rw [sum_sub_distrib, norm, sub_self]
  rw [← zero]
  refine sum_le_sum fun i _ => ?_
  rcases (posP i).eq_or_lt with h | h
  · rw [← h, zero_mul]
    linarith [posQ i]
  have q := supp i h
  have d := log_le_sub_one_of_pos (div_pos q h)
  rw [log_div q.ne' h.ne'] at d
  have e := mul_le_mul_of_nonneg_left d h.le
  rw [mul_sub, mul_sub, mul_div_cancel₀ _ h.ne'] at e
  linarith only [e]

end
end ForecastWrite
#print axioms ForecastWrite.nested
#print axioms ForecastWrite.column
#print axioms ForecastWrite.row
#print axioms ForecastWrite.lifetime
#print axioms ForecastWrite.centroid
#print axioms ForecastWrite.kl_nonneg
