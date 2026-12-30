import SmallMemoryPay

/-! Fixed-weight expected updates summed over one recurring problem.
The next value is held fixed when differentiating the current score. -/
namespace SharedQTrap
noncomputable section

def flow (w : ℝ) := max (1+2*w) 0 - (1+w) - w/2
def loss (w : ℝ) := ((1+w-max (1+2*w) 0)^2 + (2*w)^2/8)/2

theorem exact : flow 0 = 0 ∧ loss 0 = 0 := by norm_num [flow, loss]

theorem wrong_branch (w : ℝ) (hw : w < -1/2) :
    flow w = -(3/2)*(w+2/3) ∧ loss w = 1/6 + (3/4)*(w+2/3)^2 := by
  unfold flow loss
  rw [max_eq_right (by linarith : 1+2*w ≤ 0)]
  constructor <;> ring

theorem rotation (x y : ℝ) :
    (((x-y) - (2*(2*x-y)+(x+2*y))/5)/2,
      ((x+y) - (-(2*x-y)+2*(x+2*y))/5)/2) = (-y/2,x/2) := by
  apply Prod.ext <;> dsimp <;> ring

def b : ℝ := 89/264
def a : ℝ := 1/2-b

/-- w ≤ 0. x is the first try probability and p the correct
final-action probability. k shifts both first scores by k*w. -/
def bitFlow (k w x p : ℝ) :=
  -k*(k+1)*(1-x)*w + (k+2)*x*(-a-(k+3-b)*w)
  + (1-x)*(1-p)*(a-w) + x*(b*p+(1-b)*(1-p))*(1/2-w)

theorem baseline (w x p : ℝ) (hw : w ≤ 0)
    (x0 : 0 ≤ x) (hx : x ≤ 1/2) (hp : p ≤ 1/2) :
    1/352 ≤ bitFlow 0 w x p := by
  have key : 1/2 ≤ b*p + (1-b)*(1-p) := by unfold b; linarith
  have ha : 0 ≤ a := by unfold a b; norm_num
  have h1 := mul_le_mul_of_nonneg_left (show 1/2 ≤ 1-p by linarith)
    (show 0 ≤ 1-x by linarith)
  have h2 := mul_le_mul h1 (show a ≤ a-w by linarith) ha
    (by nlinarith : 0 ≤ (1-x)*(1-p))
  have h3 := mul_le_mul (mul_le_mul_of_nonneg_left key x0)
    (show 1/2 ≤ 1/2-w by linarith) (by norm_num)
    (mul_nonneg x0 (by linarith))
  have h4 := mul_le_mul_of_nonneg_left
    (show -a ≤ -a-(0+3-b)*w by unfold b; linarith) x0
  unfold bitFlow
  unfold a b at *
  linarith

theorem shifted : bitFlow 1 0 (1/2) (1/2) = -83/1056 := by
  norm_num [bitFlow, a, b]

end
end SharedQTrap

#print axioms SharedQTrap.wrong_branch
#print axioms SharedQTrap.rotation
#print axioms SharedQTrap.baseline
#print axioms SharedQTrap.shifted
