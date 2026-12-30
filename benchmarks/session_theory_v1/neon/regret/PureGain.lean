import SmallMemoryPay

/-! Algebra for changing gains. All increments are conditional means.
The upper and lower certificates refer to the same executed act. -/
namespace PureGain

/-- cW is the block's expected width scaled by the inner fraction. -/
theorem row (pay lo hi ga gz g W c e : ℝ)
    (anchor : ga - gz ≥ -(c*W+e)/4)
    (lower : pay + lo ≥ (3*ga-gz)/2 - 5*e)
    (upper : pay + hi ≤ gz - c*W + 2*e)
    (truth : g ≤ gz + W) (hc : 0 < c) (hc1 : c ≤ 1)
    (hw : 0 ≤ W) (he : 0 ≤ e) :
    c * (g - pay) ≤ c*lo + 3*(lo-hi) + 28*e := by
  have charge : 5 * (c*W) ≤ 8 * (lo-hi) + 59*e := by linarith
  have bill : g - pay ≤ lo + 11*W/8 + 43*e/8 := by
    linarith [mul_le_mul_of_nonneg_right hc1 hw]
  have scaled := mul_le_mul_of_nonneg_left bill hc.le
  linarith [mul_le_mul_of_nonneg_right hc1 he, mul_nonneg hc.le hw]

/-- In the two-setting example every switch reveals with chance
1-q. The displayed expression is the average Bellman deficit. -/
theorem switch_or_wait (a q T switches waits : ℝ)
    (ha : 0 < a) (ha' : a ≤ 1/16) (_hq : 0 ≤ q)
    (hw : 0 ≤ waits) (hs : 0 ≤ switches)
    (coverage : T/2 ≤ switches + waits ∨ 1/2 ≤ (1-q)*switches)
    (hazard : 1-q ≤ 4*a) :
    min (a*T/2) (1/(128*a)) ≤ a*waits + ((1+q)/8-a)*switches := by
  have hcoef : 1/16 ≤ (1+q)/8 - a := by linarith [_hq]
  rcases coverage with h | h
  · apply le_trans (min_le_left _ _)
    linarith [mul_le_mul_of_nonneg_left h ha.le,
      mul_le_mul_of_nonneg_right (ha'.trans hcoef) hs]
  · apply le_trans (min_le_right _ _)
    have h' : 1/(128*a) ≤ (1/16)*switches := by
      apply (div_le_iff₀ (by positivity : 0 < 128*a)).2
      linarith [mul_le_mul_of_nonneg_right hazard hs]
    linarith [mul_nonneg ha.le hw, mul_le_mul_of_nonneg_right hcoef hs]

end PureGain

#print axioms PureGain.row
#print axioms PureGain.switch_or_wait
