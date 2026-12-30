import SmallMemoryPay

/-! Shifting to the Bellman upper bound and converting a weighted
mean guarantee to a uniform one. -/
namespace LiveUpper
open Finset

theorem shift (q tq h b : ℝ) (hi : tq-q ≤ b) :
    tq+(h-1)*b ≤ q+h*b := by linarith

theorem uniform {I : Type*} [Fintype I] (p f : I → ℝ) (i : I)
    (r D : ℝ) (hr : 0 ≤ r)
    (hp : ∀ j, 0 ≤ p j) (hf : ∀ j, 0 ≤ f j)
    (top : ∀ j, f j ≤ f i)
    (lev : f i ^ 2 ≤ r * ∑ j, p j * f j ^ 2)
    (mean : (∑ j, p j * f j) ≤ D) :
    f i ≤ r * D := by
  have h : (∑ j, p j * f j ^ 2) ≤ f i * ∑ j, p j * f j := by
    rw [mul_sum]
    apply sum_le_sum
    intro j _
    have := mul_le_mul_of_nonneg_left (top j) (mul_nonneg (hp j) (hf j))
    linarith
  have hmean : 0 ≤ D := le_trans
    (sum_nonneg fun j _ => mul_nonneg (hp j) (hf j)) mean
  have hx := lev.trans (mul_le_mul_of_nonneg_left
    (h.trans (mul_le_mul_of_nonneg_left mean (hf i))) hr)
  by_contra! hbad
  have hpos := lt_of_le_of_lt (mul_nonneg hr hmean) hbad
  linarith [mul_lt_mul_of_pos_left hbad hpos]

/-- One stage of the telescoping estimate for the pairwise LP. -/
theorem step (c c' a d d' old ref major : ℝ)
    (hc : 1 ≤ c) (hrec : c' = 1 + a*(2*c-1))
    (hd : d ≤ old+ref+a*d') (hm : major ≤ ref+a*d') :
    c*major + (c-1)*d ≤
      (c-1)*old + (2*c-1)*ref + (c'-1)*d' := by
  rw [hrec]
  linarith [mul_le_mul_of_nonneg_left hd (sub_nonneg.mpr hc),
    mul_le_mul_of_nonneg_left hm (show 0 ≤ c by linarith)]

end LiveUpper
#print axioms LiveUpper.shift
#print axioms LiveUpper.uniform
#print axioms LiveUpper.step
