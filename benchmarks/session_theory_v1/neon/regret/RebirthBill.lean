import SmallMemoryPay
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! A survivor or a fresh component bought by the removed mass.
All logarithms here are natural. -/
namespace RebirthBill
noncomputable section
open Real Finset

/-- On an ordinary step set d=w, entry=1. At a transfer d is the whole
normalized dropped share and w is the tracked part of that share. -/
theorem step (old likelihood forecast w d entry newMass : ℝ)
    (positive : 0 < old) (hl : 0 < likelihood) (hz : 0 < forecast)
    (hw : 0 < w) (hd : 0 < d) (he : 0 < entry) (_hn : 0 < newMass)
    (update : w * forecast = old * likelihood)
    (born : newMass = d * entry) :
    log likelihood - log forecast = log newMass - log old - log entry -
        (log d - log w) := by
  have a := congrArg log update
  have b := congrArg log born
  rw [log_mul hw.ne' hz.ne', log_mul positive.ne' hl.ne'] at a
  rw [log_mul hd.ne' he.ne'] at b
  linarith only [a,b]

/-- One cumulative prediction bill. An entry cost is paid at every
new segment. The old comparator's posterior share never costs extra. -/
theorem course (mass like score part pool entry : ℕ → ℝ) (n : ℕ)
    (positive : ∀ i ≤ n, 0 < mass i) (last : mass n ≤ 1)
    (hl : ∀ i < n, 0 < like i) (hz : ∀ i < n, 0 < score i)
    (hw : ∀ i < n, 0 < part i) (he : ∀ i < n, 0 < entry i)
    (share : ∀ i < n, part i ≤ pool i)
    (update : ∀ i < n, part i * score i = mass i * like i)
    (born : ∀ i < n, mass (i+1) = pool i * entry i) :
    (∑ i ∈ range n, (log (like i) - log (score i))) ≤
      -log (mass 0) + ∑ i ∈ range n, -log (entry i) := by
  have each (i : ℕ) (hi : i ∈ range n) : log (like i) - log (score i) ≤
      (log (mass (i+1))-log (mass i)) + -log (entry i) := by
    have lt := mem_range.mp hi
    have h := step _ _ _ _ _ _ _ (positive i lt.le) (hl i lt) (hz i lt) (hw i lt)
      ((hw i lt).trans_le (share i lt)) (he i lt) (positive (i+1) lt)
      (update i lt) (born i lt)
    linarith only [h, log_le_log (hw i lt) (share i lt)]
  have total := sum_le_sum each
  rw [sum_add_distrib, sum_range_sub (fun i => log (mass i))] at total
  linarith only [total, log_nonpos (positive n le_rfl).le last]

/-- One-row algebra behind the quadratic density bound.
B and Q are positive masses of the background and compressed laws. -/
theorem envelope (p q b g : ℝ) (hb : 0 < b) (hg : 0 < g) (cover : g*b ≤ q) :
    (p-q)^2/q ≤ (p-q)^2/b/g := by
  have eq : (p-q)^2/b/g = (p-q)^2/(g*b) := by field_simp
  rw [eq]
  exact div_le_div_of_nonneg_left (sq_nonneg _) (mul_pos hg hb) cover

theorem density_bill {I : Type*} [Fintype I] (p q b : I → ℝ) (g : ℝ)
    (nn : ∀ i, 0 ≤ p i) (pos : ∀ i, 0 < b i) (hg : 0 < g)
    (cover : ∀ i, g * b i ≤ q i)
    (pm : ∑ i, p i = 1) (qm : ∑ i, q i = 1) :
    (∑ i, p i * log (p i / q i)) ≤
      log (1 + ∑ i, (p i - q i)^2 / b i / g) := by
  let a := 1 + ∑ i, (p i - q i)^2 / b i / g
  have ha : 0 < a := by
    have h : 0 ≤ ∑ i, (p i - q i)^2 / b i / g :=
      sum_nonneg fun i _ => div_nonneg (div_nonneg (sq_nonneg _) (pos i).le) hg.le
    exact add_pos_of_pos_of_nonneg zero_lt_one h
  have pq (i : I) : 0 < q i := (mul_pos hg (pos i)).trans_le (cover i)
  have bound (i : I) : p i * log (p i / q i) ≤
      p i * log a + ((p i-q i)^2/b i/g + 2*p i - q i)/a - p i := by
    have alg : p i * (p i / q i / a) = ((p i-q i)^2/q i + 2*p i - q i)/a := by
      have hp := pq i
      field_simp
      ring
    have li : p i * log (p i / q i) ≤ p i * log a + p i * (p i/q i/a) - p i := by
      rcases (nn i).eq_or_lt with zero | plus
      · simp [← zero]
      have h := mul_le_mul_of_nonneg_left
        (log_le_sub_one_of_pos (div_pos (div_pos plus (pq i)) ha)) plus.le
      rw [log_div (div_pos plus (pq i)).ne' ha.ne'] at h
      linarith only [h]
    rw [alg] at li
    have h := envelope (p i) (q i) (b i) g (pos i) hg (cover i)
    have le := div_le_div_of_nonneg_right
      (show (p i-q i)^2/q i + 2*p i - q i ≤ (p i-q i)^2/b i/g + 2*p i - q i by
        linarith only [h]) ha.le
    linarith only [le,li]
  have total := sum_le_sum (s := univ) (fun i _ => bound i)
  simp only [div_eq_mul_inv] at total
  rw [sum_sub_distrib, sum_add_distrib, ← sum_mul, ← sum_mul, sum_sub_distrib,
    sum_add_distrib, ← mul_sum, pm, qm] at total
  have aux : (∑ i, (p i-q i)^2*(b i)⁻¹*g⁻¹) + 2*1-1 = a := by
    unfold a
    simp only [div_eq_mul_inv]
    ring
  rw [aux, mul_inv_cancel₀ ha.ne', one_mul, add_sub_cancel_right] at total
  exact total

#print axioms course
#print axioms density_bill
end
end RebirthBill
