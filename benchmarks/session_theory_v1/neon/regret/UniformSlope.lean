import Mathlib.Algebra.BigOperators.Field
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.EquivFin
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Reading a prespecified change from uniform starts

Item 298. Fix the entire population of contributions a i, for example
a i = v i * H i. All randomness here belongs to the sampled starts.
Only the single-position and two-position laws enter the proof.
-/

namespace UniformSlope
open Finset
noncomputable section

variable {I Ω : Type*} [Fintype I] [Fintype Ω] {m : ℕ}

def mean (a : I → ℝ) : ℝ := (∑ i, a i) / Fintype.card I

def variance (a : I → ℝ) : ℝ := mean (fun i => a i ^ 2) - mean a ^ 2

def centered (a : I → ℝ) (i : I) : ℝ := a i - mean a

theorem sum_centered [Nonempty I] (a : I → ℝ) : ∑ i, centered a i = 0 := by
  have hn : (Fintype.card I : ℝ) ≠ 0 := by positivity
  simp only [centered, mean, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]
  field_simp
  ring

theorem mean_centered_sq [Nonempty I] (a : I → ℝ) :
    mean (fun i => centered a i ^ 2) = variance a := by
  have hn : (Fintype.card I : ℝ) ≠ 0 := by positivity
  simp only [mean, variance, centered, sub_sq, sum_add_distrib, sum_sub_distrib,
    ← sum_mul, ← mul_sum, sum_const, card_univ, nsmul_eq_mul]
  field_simp
  ring

/-- The total over ordered pairs of distinct indices removes the diagonal. -/
theorem distinct_sum [DecidableEq I] (a : I → ℝ) :
    (∑ i, ∑ j ∈ univ.erase i, a i * a j) = (∑ i, a i) ^ 2 - ∑ i, a i ^ 2 := by
  calc
    _ = ∑ i, (a i * (∑ j, a j) - a i ^ 2) := by
      refine sum_congr rfl fun i _ => ?_
      rw [sum_erase_eq_sub (mem_univ i), ← mul_sum, sq]
    _ = _ := by rw [sum_sub_distrib, ← sum_mul, sq]

/-- The sample slots may be dependent. Each one is uniform on the population. -/
structure Design (I Ω : Type*) [Fintype I] [Fintype Ω] (m : ℕ) where
  p : Ω → ℝ
  pick : Ω → Fin m → I
  nn : ∀ ω, 0 ≤ p ω
  mass : ∑ ω, p ω = 1
  uniform : ∀ (j : Fin m) (f : I → ℝ), ∑ ω, p ω * f (pick ω j) = mean f

namespace Design

variable (D : Design I Ω m)

def sample (a : I → ℝ) (ω : Ω) : ℝ := (∑ j, a (D.pick ω j)) / m

def mse (a : I → ℝ) : ℝ := ∑ ω, D.p ω * (D.sample a ω - mean a) ^ 2

/-- Every two different sample positions are uniform on ordered distinct pairs. -/
def WithoutReplacement [DecidableEq I] : Prop :=
  ∀ j k : Fin m, j ≠ k → ∀ f : I → I → ℝ,
    (∑ ω, D.p ω * f (D.pick ω j) (D.pick ω k)) =
      (∑ i, ∑ l ∈ univ.erase i, f i l) /
        ((Fintype.card I : ℝ) * (Fintype.card I - 1 : ℝ))

/-- Every two different sample positions are uniform on all ordered pairs. -/
def WithReplacement : Prop :=
  ∀ j k : Fin m, j ≠ k → ∀ f : I → I → ℝ,
    (∑ ω, D.p ω * f (D.pick ω j) (D.pick ω k)) =
      (∑ i, ∑ l, f i l) / (Fintype.card I : ℝ) ^ 2

theorem unbiased (hm : 0 < m) (a : I → ℝ) :
    (∑ ω, D.p ω * D.sample a ω) = mean a := by
  have hm' : (m : ℝ) ≠ 0 := by positivity
  simp only [sample, ← mul_div_assoc, ← sum_div, mul_sum]
  rw [sum_comm]
  simp_rw [D.uniform]
  rw [sum_const, nsmul_eq_mul, card_univ, Fintype.card_fin]
  field_simp

theorem sample_centered (hm : 0 < m) (a : I → ℝ) (ω : Ω) :
    D.sample (centered a) ω = D.sample a ω - mean a := by
  have hm' : (m : ℝ) ≠ 0 := by positivity
  simp only [sample, centered, sum_sub_distrib, sum_const, card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- Count m diagonal terms and m(m−1) off-diagonal terms in the square.
The two sampling laws below determine the off-diagonal moment separately. -/
private theorem second_moment (hm : 0 < m) (a : I → ℝ) (q : ℝ)
    (hq : ∀ j k : Fin m, j ≠ k →
      (∑ ω, D.p ω * (a (D.pick ω j) * a (D.pick ω k))) = q) :
    (∑ ω, D.p ω * D.sample a ω ^ 2) =
      (mean (fun i => a i ^ 2) + (m - 1 : ℝ) * q) / m := by
  have hm' : (m : ℝ) ≠ 0 := by positivity
  have row (j : Fin m) :
      (∑ k, ∑ ω, D.p ω * (a (D.pick ω j) * a (D.pick ω k))) =
        mean (fun i => a i ^ 2) + (m - 1 : ℝ) * q := by
    rw [← sum_erase_add _ _ (mem_univ j)]
    have hoff : (∑ k ∈ univ.erase j, ∑ ω, D.p ω * (a (D.pick ω j) * a (D.pick ω k))) =
        ∑ _k ∈ univ.erase j, q := by
      exact sum_congr rfl fun k hk => hq j k (mem_erase.mp hk).1.symm
    have hd := D.uniform j (fun i => a i ^ 2)
    simp only [sq] at hd ⊢
    rw [hoff, hd, sum_const, nsmul_eq_mul, card_erase_of_mem (mem_univ j), card_univ,
      Fintype.card_fin, Nat.cast_sub hm, Nat.cast_one, add_comm]
  calc
    _ = (∑ j, ∑ k, ∑ ω, D.p ω * (a (D.pick ω j) * a (D.pick ω k))) / (m : ℝ) ^ 2 := by
      simp only [sample, div_pow]
      simp only [sq, sum_mul_sum]
      simp only [← mul_div_assoc, ← sum_div, mul_sum]
      rw [sum_comm]
      congr 1
      exact sum_congr rfl fun j _ => sum_comm
    _ = _ := by
      simp_rw [row]
      rw [sum_const, nsmul_eq_mul, card_univ, Fintype.card_fin]
      field_simp

/-- Pairwise independence suffices. The population may be a singleton. -/
theorem with_replacement [Nonempty I] (hm : 0 < m) (hp : D.WithReplacement) (a : I → ℝ) :
    D.mse a = variance a / m := by
  have hpair (j k : Fin m) (hne : j ≠ k) :
      (∑ ω, D.p ω * (centered a (D.pick ω j) * centered a (D.pick ω k))) = 0 := by
    rw [hp j k hne (fun i l => centered a i * centered a l),
      ← Fintype.sum_mul_sum, sum_centered, zero_mul, zero_div]
  simp only [mse, ← D.sample_centered hm]
  rw [D.second_moment hm _ 0 hpair, mean_centered_sq, mul_zero, add_zero]

/-- Sampling without replacement gives the finite population correction.
The result includes m = 1 and the census m = card I. -/
theorem without_replacement [DecidableEq I] (hI : 1 < Fintype.card I) (hm : 0 < m)
    (hp : D.WithoutReplacement) (a : I → ℝ) :
    D.mse a =
      ((Fintype.card I : ℝ) - m) / ((m : ℝ) * (Fintype.card I - 1 : ℝ)) * variance a := by
  have : Nonempty I := Fintype.card_pos_iff.mp (lt_trans Nat.zero_lt_one hI)
  have hI' : (1 : ℝ) < Fintype.card I := by exact_mod_cast hI
  have hpred : (Fintype.card I - 1 : ℝ) ≠ 0 := (sub_pos.mpr hI').ne'
  have hm' : (m : ℝ) ≠ 0 := by positivity
  have hpair (j k : Fin m) (hne : j ≠ k) :
      (∑ ω, D.p ω * (centered a (D.pick ω j) * centered a (D.pick ω k))) =
        -variance a / (Fintype.card I - 1 : ℝ) := by
    rw [hp j k hne (fun i l => centered a i * centered a l),
      distinct_sum, sum_centered, zero_pow (by decide : 2 ≠ 0), zero_sub,
      ← mean_centered_sq a]
    unfold mean
    field_simp
  simp only [mse, ← D.sample_centered hm]
  rw [D.second_moment hm _ _ hpair, mean_centered_sq]
  field_simp
  ring

/-- A single draw needs no pair assumption. -/
theorem one_draw [Nonempty I] (D : Design I Ω 1) (a : I → ℝ) :
    D.mse a = variance a := by
  have hp : D.WithReplacement := fun j k h => (h (Subsingleton.elim j k)).elim
  simpa using D.with_replacement Nat.zero_lt_one hp a

/-- The singleton case has no error, independently of the pair law. -/
theorem singleton (hI : Fintype.card I = 1) (hm : 0 < m) (a : I → ℝ) :
    D.mse a = 0 := by
  obtain ⟨i, hi⟩ := Fintype.card_eq_one_iff.mp hI
  have ha : a = fun _ => a i := funext fun j => congrArg a (hi j)
  have hm' : (m : ℝ) ≠ 0 := by positivity
  refine sum_eq_zero fun ω _ => ?_
  have he : D.sample a ω = mean a := by
    rw [ha]
    simp only [sample, mean, sum_const, nsmul_eq_mul, card_univ, Fintype.card_fin, hI]
    field_simp
  simp [he]

end Design

#print axioms Design.unbiased
#print axioms Design.with_replacement
#print axioms Design.without_replacement
#print axioms Design.one_draw
#print axioms Design.singleton

end
end UniformSlope
