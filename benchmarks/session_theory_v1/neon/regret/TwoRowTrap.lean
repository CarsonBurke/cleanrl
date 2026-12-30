import SmallMemoryPay

/-! Expected pay of one two-row problem. x is the first try, u the
unresolved final try, y and z the known high and low final tries. -/
namespace TwoRowTrap
noncomputable section

def b : ℝ := 89/264

def pay (x u y z : ℝ) : ℝ :=
  (1-x) * (1/2 + (1-u)/2 + u*b) +
    x * (b * (1 + y + (1-y)/2) + (1-b)*(1-z)/2)

theorem independent (x u y z : ℝ) :
    pay x u y z = 1 + (b-1/2)*(x + (1-x)*u) + x*(b*y-(1-b)*z)/2 := by
  unfold pay
  ring

theorem edge (x u y z : ℝ)
    (hx : 0 ≤ x) (hx' : x ≤ 1) (hu : 0 ≤ u) (hy : y ≤ 1/4) (hz : 0 ≤ z) :
    pay x u y z ≤ pay 0 0 y z := by
  rw [independent, independent]
  unfold b
  nlinarith [mul_nonneg (sub_nonneg.mpr hx') hu, mul_nonneg hx hz,
    mul_le_mul_of_nonneg_left hy hx]

def den (p : ℝ) := p^2+(1-p)^2
def tied (p : ℝ) := pay (p^2 / den p) (1-p) p (1-p)

theorem den_pos (p : ℝ) : 0 < den p := by
  unfold den
  nlinarith [sq_nonneg (p-1/2)]

theorem factor (p : ℝ) :
    tied p - 41/48 = (5*p-1)^2*(14*p-9)/(528*den p) := by
  unfold tied
  rw [independent]
  have h := (den_pos p).ne'
  unfold b
  field_simp
  unfold den
  ring

theorem peak (p : ℝ) (hp : p < 9/14) (hn : p ≠ 1/5) :
    tied p < tied (1/5) := by
  have he := factor (1/5)
  norm_num at he
  have h : 5*p-1 ≠ 0 := fun h => hn (by linarith)
  have hneg : tied p - 41/48 < 0 := by
    rw [factor]
    exact div_neg_of_neg_of_pos
      (mul_neg_of_pos_of_neg (sq_pos_of_ne_zero h) (by linarith))
      (mul_pos (by norm_num) (den_pos p))
  linarith

theorem bill : tied 1 - tied (1/5) = 5/33 := by
  norm_num [tied, pay, den, b]

end
end TwoRowTrap

#print axioms TwoRowTrap.independent
#print axioms TwoRowTrap.edge
#print axioms TwoRowTrap.peak
#print axioms TwoRowTrap.bill
