import SmallMemoryPay

/-! Two terminal guesses after a signal with accuracy 2/3. -/
namespace AlphaPlans
noncomputable section

theorem identified (a b x y : ℝ) (h : x ≠ y)
    (hx : a + b*x = 0) (hy : a + b*y = 0) : a = 0 ∧ b = 0 := by
  have he : b * (x-y) = 0 := by linarith
  have hb := (mul_eq_zero.mp he).resolve_right (sub_ne_zero.mpr h)
  simp [hb] at hx
  exact ⟨hx, hb⟩

theorem posteriorMargins :
    ((4/100 + 6/100:ℝ)/2 < 1/3) ∧
    (2/3 < (6*(55/100:ℝ)+3*(95/100))/9) ∧
    ((6*(55/100:ℝ)+3*(95/100))/9 = 41/60) ∧
    (1/3 < (1/20 + 6*(55/100:ℝ))/7) ∧
    ((1/20 + 6*(55/100:ℝ))/7 < 2/3) := by norm_num

def left (x : ℝ) : ℝ := 1-x
def right (x : ℝ) : ℝ := x
def follow (_ : ℝ) : ℝ := 2/3

def pay (a b : ℝ → ℝ) : ℝ :=
  let f := fun x => max (a x) (b x)
  (f (4/100) + f (6/100) + 12*f (55/100) + 6*f (95/100))/20

theorem gap :
    pay left right = 71/100 ∧ pay left follow = 695/1000 ∧
    pay follow right - pay left right = 1/24 := by
  norm_num [pay, left, right, follow]

end
end AlphaPlans
#print axioms AlphaPlans.identified
#print axioms AlphaPlans.posteriorMargins
#print axioms AlphaPlans.gap
