import SmallMemoryPay

/-! Scalar precision and lost memory curvature. The Gaussian integration
identities and the limit in the variance are by hand in NOTES_RULE. -/
namespace SilentCurvature
noncomputable section

/-- V is the old variance and j the second derivative of the smoothed
log likelihood, holding the conditional report law fixed. -/
theorem precision (V j : ℝ) (pos : 0 < V) (ok : 0 < 1+V*j) :
    1/(V + V^2*j) - 1/V = -j/(1+V*j) := by
  rw [show V + V^2*j = V*(1+V*j) by ring]
  field_simp
  ring

/-- Value and first and second derivatives of m -> 1 + a m
at a=1/2. -/
def step (m : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (1+m.1/2, m.1+m.2.1/2, 2*m.2.1+m.2.2/2)

theorem jets :
    let s := step (2,0,0)
    let t := step (step s)
    s = (2,2,0) ∧ step t = (2,15/4,11) ∧ step (t.1,t.2.1,0) = (2,15/4,7) := by
  norm_num [step]

/-- u and v are the magnitudes of the deviations from a fair report
in short and long problems, respectively. -/
theorem stationary (u v w : ℝ) (h : w*(2*u+15/4*v)=2*u) :
    (1-w)*(-2*u)+w*(15/4)*v=0 := by linarith

/-- f is the positive Gauss-Newton term. The second derivative
of the last fused map is seven instead of eleven. -/
theorem reversal (u v w : ℝ) (hu : 48/100 < u) (hv : 49/100 < v)
    (bu : u ≤ 1/2) (bv : v ≤ 1/2) (hw : 0 < w)
    (h : w*(2*u+15/4*v)=2*u) :
    let f := (4/5:ℝ)^2/4 * ((1-w)*2^2+w*(15/4)^2)
    f - (4/5)*w*v*11 < 0 ∧ 0 < f - (4/5)*w*v*7 := by
  have hi : w < 37/100 := by
    nlinarith [mul_lt_mul_of_pos_left hu hw, mul_lt_mul_of_pos_left hv hw]
  have lo : 33/100 < w := by
    nlinarith [mul_le_mul_of_nonneg_left bu hw.le, mul_le_mul_of_nonneg_left bv hw.le]
  dsimp
  constructor
  · nlinarith [mul_lt_mul_of_pos_left hv hw]
  · nlinarith [mul_le_mul_of_nonneg_left bv hw.le]

end
end SilentCurvature
#print axioms SilentCurvature.precision
#print axioms SilentCurvature.jets
#print axioms SilentCurvature.stationary
#print axioms SilentCurvature.reversal
