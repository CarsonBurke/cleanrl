import SmallMemoryPay
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! 391. Aggregate the single-categorical half-count envelopes at 100k.
The scalar envelope and the identification of the six names are by hand. -/
set_option maxRecDepth 4096
namespace ReadingBits
noncomputable section
open Real Finset

def factor (j x : ℝ) := 1 + 2*x/j

theorem six (n : Fin 6 → ℝ) (nn : ∀ i, 0 ≤ n i)
    (budget : ∑ i, n i ≤ 100000) (j : ℝ) (hj : 0 < j) :
    ∏ i, factor j (n i) ≤ factor j (100000/6)^6 := by
  have pos (x : ℝ) (h : 0 ≤ x) : 0 < factor j x := by unfold factor; positivity
  have a := pos (100000/6) (by norm_num)
  have b (i : Fin 6) := pos _ (nn i)
  apply (Real.log_le_log_iff (prod_pos (fun i _ => b i)) (pow_pos a _)).mp
  rw [Real.log_prod (fun i _ => (b i).ne'), Real.log_pow]
  have h := sum_le_sum (s := univ) (fun i _ =>
    Real.log_le_sub_one_of_pos (div_pos (b i) a))
  simp_rw [Real.log_div (b _).ne' a.ne'] at h
  have sd (x : Fin 6 → ℝ) (c : ℝ) : (∑ i, x i / c) = (∑ i, x i) / c := by
    simp only [div_eq_mul_inv, ← sum_mul]
  rw [sum_sub_distrib, sum_sub_distrib, sd, sum_const, sum_const,
    card_univ, Fintype.card_fin, nsmul_eq_mul, nsmul_eq_mul] at h
  have cut : (∑ i, factor j (n i)) / factor j (100000/6) ≤ 6 := by
    apply (div_le_iff₀ a).mpr
    unfold factor
    rw [sum_add_distrib, sd, ← mul_sum, sum_const, card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    push_cast
    have h' := div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left budget
      (by norm_num : (0:ℝ) ≤ 2)) hj.le
    simp only [div_eq_mul_inv] at h' ⊢
    linarith
  push_cast at *
  linarith

def word (x : ℝ) := factor 1 x * factor 3 x * factor 5 x * factor 7 x

/-- Absolute likelihood ratio, not a rate or a mean over lives. -/
theorem at100k (n : Fin 6 → ℝ) (nn : ∀ i, 0 ≤ n i)
    (budget : ∑ i, n i ≤ 100000) (f g ratio : ℝ)
    (flags : f^2 + g^2 ≤ 4*(100000+2))
    (mix : ratio ≤ 512 * (∏ i, word (n i)) * (f*g)) :
    ratio < (2:ℝ)^347 := by
  have h (j : ℝ) (hj : 0 < j) : 0 ≤ ∏ i, factor j (n i) := by
    apply le_of_lt
    refine prod_pos fun i _ => ?_
    have hi := nn i
    unfold factor
    positivity
  have hf : f*g ≤ 200004 := by nlinarith [sq_nonneg (f-g)]
  have join {x y a b : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (ha : x ≤ a) (hb : y ≤ b) :
      x*y ≤ a*b := mul_le_mul ha hb hy (hx.trans ha)
  have h1 := h 1 (by norm_num)
  have h3 := h 3 (by norm_num)
  have h5 := h 5 (by norm_num)
  have h7 := h 7 (by norm_num)
  have s := six n nn budget
  have b13 := join h1 h3 (s 1 (by norm_num)) (s 3 (by norm_num))
  have b135 := join (mul_nonneg h1 h3) h5 b13 (s 5 (by norm_num))
  have b := join (mul_nonneg (mul_nonneg h1 h3) h5) h7 b135 (s 7 (by norm_num))
  unfold word at mix
  simp only [prod_mul_distrib] at mix
  refine lt_of_le_of_lt mix ?_
  apply lt_of_le_of_lt (mul_le_mul_of_nonneg_left hf
    (mul_nonneg (by norm_num : (0 : ℝ) ≤ 512) (mul_nonneg (mul_nonneg (mul_nonneg h1 h3) h5) h7)))
  apply lt_of_le_of_lt (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left b (by norm_num : (0:ℝ) ≤ 512)) (by norm_num : (0:ℝ) ≤ 200004))
  rw [show 347 = 200 + 147 by rfl, pow_add]
  norm_num [factor]

#print axioms at100k
end
end ReadingBits
