import SmallMemoryPay

/-! Deterministic equation scores. n and k count pairs. -/
namespace WorthScale
noncomputable section

def common (u v b : ℝ) :=
  (v - max 0 u - b)^2 + (v - max 0 (2*u-1) + b)^2

def telling (u b : ℝ) := (u-1-b)^2 + (2*u-2+b)^2

theorem shifted (b : ℝ) (hb : 0 ≤ b) :
    common (1+2*b) (1+3*b) b = 0 ∧ telling (1+2*b) b = 26*b^2 := by
  unfold common telling
  rw [max_eq_right (by linarith : 0 ≤ 1+2*b),
      max_eq_right (by linarith : 0 ≤ 2*(1+2*b)-1)]
  constructor <;> ring

theorem wrong (u v b : ℝ) (hu : u ≤ 1/2) (hb : 0 ≤ b) :
    2*b^2 ≤ common u v b := by
  unfold common
  rw [max_eq_left (by linarith : 2*u-1 ≤ 0)]
  rcases le_total u 0 with h | h
  · rw [max_eq_left h]
    nlinarith [sq_nonneg v]
  rw [max_eq_right h]
  nlinarith [sq_nonneg (2*v-u), sq_nonneg u, mul_nonneg h hb]

theorem one_bad (u : ℝ) (hu : u ≤ 1/2) : 5/4 ≤ telling u 0 := by
  unfold telling
  nlinarith [sq_nonneg (1/2-u)]

theorem floor (e b : ℝ) : ((e-b)^2+(e+b)^2)/2 = e^2+b^2 := by ring

/-- Applying the common-error covariance (diagonal v plus r everywhere)
to a constant vector gives ones. Its resulting precision is bounded. -/
theorem common_error (n r v : ℝ) (hn : 0 < n) (hr : 0 < r) (hv : 0 ≤ v) :
    v*(1/(v+n*r)) + r*(n/(v+n*r)) = 1 ∧ n/(v+n*r) ≤ 1/r := by
  have hp : 0 < v+n*r := by positivity
  constructor
  · field_simp
  rw [div_le_div_iff₀ hp hr]
  linarith

end
end WorthScale
#print axioms WorthScale.shifted
#print axioms WorthScale.wrong
#print axioms WorthScale.one_bad
#print axioms WorthScale.floor
#print axioms WorthScale.common_error
