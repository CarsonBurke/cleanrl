import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Prices for three nested program restrictions and for a single acting course.
All streams in the latter are expectations under that course. The one-state
example checks the average equation and the whole finite-life comparator.
-/

namespace SmallMemoryPay
open Finset
noncomputable section

theorem nested (full memory learned actual : ℝ) (hM : memory ≤ full)
    (hL : learned ≤ memory) (hA : actual ≤ learned) :
    full - actual = (full-memory) + (memory-learned) + (learned-actual) ∧
    0 ≤ full-memory ∧ 0 ≤ memory-learned ∧ 0 ≤ learned-actual :=
  ⟨by ring, sub_nonneg.mpr hM, sub_nonneg.mpr hL, sub_nonneg.mpr hA⟩

/-- H is the honest conditional bias after the preceding write. U is
the fine successor bias, before this write. QF is the full score of
the honest frozen read, Qa that of the executed act. -/
theorem course (rate : ℝ) (H U QF Qa paid : ℕ → ℝ) (n : ℕ)
    (condition : ∀ i < n, Qa i = paid i + U i) :
    n * rate + H 0 - ((∑ i ∈ range n, paid i) + H n) =
      (∑ i ∈ range n, (U i - H (i+1))) +
      (∑ i ∈ range n, (QF i - Qa i)) +
      ∑ i ∈ range n, (rate + H i - QF i) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have prev := ih (fun i hi => condition i (Nat.lt_succ_of_lt hi))
    rw [Nat.cast_succ, sum_range_succ, sum_range_succ, sum_range_succ, sum_range_succ]
    linarith only [prev, condition n (Nat.lt_succ_self n)]

/-- At one stored cell, lin is a coarse supporting functional applied
to the difference in laws. Its weighted mean is zero by conditioning.
upper is the fine supporting functional on the same difference. -/
theorem cell {I : Type*} [Fintype I] (w fine lin upper price : I → ℝ)
    (coarse : ℝ) (mass : ∑ i, w i = 1) (pos : ∀ i, 0 ≤ w i)
    (center : ∑ i, w i * lin i = 0)
    (support : ∀ i, lin i ≤ fine i - coarse)
    (reverse : ∀ i, fine i - coarse ≤ upper i)
    (sensitivity : ∀ i, upper i - lin i ≤ price i) :
    (∑ i, w i * fine i) - coarse = ∑ i, w i * (fine i - coarse - lin i) ∧
    0 ≤ (∑ i, w i * fine i) - coarse ∧
    (∑ i, w i * fine i) - coarse ≤ ∑ i, w i * price i := by
  have h : (∑ i, w i * fine i) - coarse = ∑ i, w i * (fine i - coarse - lin i) := by
    simp only [mul_sub, sum_sub_distrib, center, ← sum_mul, mass, one_mul, sub_zero]
  refine ⟨h, ?_, ?_⟩
  · rw [h]
    exact sum_nonneg fun i _ => mul_nonneg (pos i) (sub_nonneg.mpr (support i))
  · rw [h]
    refine sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (pos i)
    linarith only [reverse i, sensitivity i]

namespace Renewal

def bias (b : ℝ) := max (-2/15) (8*b/5-8/15)

theorem equation (b : ℝ) :
    1/15 + bias b = max ((bias b + bias (1/3))/2)
      (b-2/5 + (bias (1/3) + (1-b)*bias 0 + b*bias 1)/2) := by
  have h0 : bias 0 = -2/15 := by norm_num [bias]
  have h1 : bias 1 = 16/15 := by norm_num [bias]
  have hp : bias (1/3) = 0 := by norm_num [bias]
  rw [hp, h0, h1]
  unfold bias
  rcases le_total (8*b/5-8/15) (-2/15) with h | h
  · rw [max_eq_left h, max_eq_left (by linarith)]
    ring
  · rw [max_eq_right h, max_eq_right (by linarith)]
    ring

structure Values where
  low : ℝ
  high : ℝ
  prior : ℝ

def gap (v : Values) := (2*v.low + v.high)/3 - v.prior

/-- The arguments of max are the expected returns on the two acts
at the prior. At the known endpoints their successors agree. -/
def step (v : Values) : Values where
  low := (v.low + v.prior)/2
  high := 3/5 + (v.high + v.prior)/2
  prior := max v.prior (-1/15 + (v.prior + (2*v.low + v.high)/3)/2)

def values : ℕ → Values
  | 0 => ⟨0,0,0⟩
  | n+1 => step (values n)

theorem advance (v : Values) (hg : gap v = 4/15) :
    gap (step v) = 4/15 ∧ (step v).prior = v.prior + 1/15 := by
  unfold gap at hg
  simp only [gap, step, max_eq_right (by
    linarith only [hg] : v.prior ≤ -1/15 + (v.prior + (2*v.low + v.high)/3)/2)]
  constructor <;> linarith only [hg]

theorem lifetime (n : ℕ) :
    gap (values (n+2)) = 4/15 ∧ (values (n+2)).prior = n/15 + 1/30 := by
  induction n with
  | zero => norm_num [values, gap, step]
  | succ n ih =>
    rw [show n.succ + 2 = (n+2)+1 from rfl, values]
    have h := advance _ ih.1
    refine ⟨h.1, ?_⟩
    rw [h.2, ih.2, Nat.cast_succ]
    ring

end Renewal

/-- G and fine are normalized supporting payoffs averaged under the
actual latent law. The last term compares supports at one successor
before and after replacing its represented belief. -/
theorem represented (rate : ℝ) (H G fine paid : ℕ → ℝ) (n : ℕ)
    (consistent : ∀ i < n, rate + G i = paid i + fine i) :
    n * rate + H 0 - ((∑ i ∈ range n, paid i) + H n) =
      (H 0-G 0) - (H n-G n) + ∑ i ∈ range n, (fine i-G (i+1)) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have prev := ih (fun i hi => consistent i (Nat.lt_succ_of_lt hi))
    rw [Nat.cast_succ, sum_range_succ, sum_range_succ]
    linarith only [prev, consistent n (Nat.lt_succ_self n)]

theorem represented_bound (rate : ℝ) (H G fine paid L drop : ℕ → ℝ) (n : ℕ)
    (consistent : ∀ i < n, rate + G i = paid i + fine i)
    (terminal : G n ≤ H n)
    (sensitive : ∀ i < n, fine i - G (i+1) ≤ L i * drop i) :
    n * rate + H 0 - ((∑ i ∈ range n, paid i) + H n) ≤
      H 0 - G 0 + ∑ i ∈ range n, L i * drop i := by
  rw [represented rate H G fine paid n consistent]
  refine add_le_add ?_ (sum_le_sum fun i hi => sensitive i (mem_range.mp hi))
  linarith

/-- K-1 untouched variances v and one smaller variance u. -/
theorem harmonic_distance (K a s : ℝ) (hK : 1 ≤ K) (ha : 0 < a) (hs : 0 ≤ s) :
    let v := 1/a
    let u := 1/(a+s)
    let m := ((K-1)*v+u)/K
    |m-u|+(K-1)*|v-m| = 2*(1-1/K)*s/(a*(a+s)) := by
  have hk : 0 < K := by linarith
  have h : 1/(a+s) ≤ 1/a := by
    exact one_div_le_one_div_of_le ha (by linarith)
  have h1 : 1/(a+s) ≤ ((K-1)*(1/a)+1/(a+s))/K := by
    apply (le_div_iff₀ hk).mpr
    nlinarith [mul_le_mul_of_nonneg_left h (sub_nonneg.mpr hK)]
  have h2 : ((K-1)*(1/a)+1/(a+s))/K ≤ 1/a := by
    apply (div_le_iff₀ hk).mpr
    linarith
  dsimp only
  rw [abs_of_nonneg (sub_nonneg.mpr h1), abs_of_nonneg (sub_nonneg.mpr h2)]
  field_simp
  ring

end
end SmallMemoryPay
