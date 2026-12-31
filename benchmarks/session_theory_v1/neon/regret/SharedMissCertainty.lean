import Mathlib.Tactic

/-!
Deterministic misspecified learning (r = 0, law richer than the net, shared misses across
similar rows): exact optimal 1-step gain with cross-covariance c = E[delta * b], zero new
weight information on an exact repeat, exact 1/rho precision ceiling for m correlated rows,
Kaczmarz stationary excess floor (where r-free normalized writes lose to tuned small-rate
Adam), and permanent O(1) distribution-shift excess when the irreducible residual b != 0.
-/
namespace SharedMissCertainty

/-- Post-step weight-error variance V(g) for linear write theta_new = theta + g * e,
    where e = -phi * delta + b, E[delta^2] = s, E[b^2] = v, E[delta * b] = c. -/
def postVar (s phi v c g : ℝ) : ℝ :=
  (1 - g * phi) ^ 2 * s + 2 * (1 - g * phi) * g * c + g ^ 2 * v

/-- Exact completing-the-square optimality of the shared-miss write g* = (s*phi - c) / D. -/
theorem optimal_shared_miss_gain (s phi v c g : ℝ)
    (hD : 0 < s * phi ^ 2 - 2 * phi * c + v) :
    let D := s * phi ^ 2 - 2 * phi * c + v
    let gStar := (s * phi - c) / D
    postVar s phi v c g =
      (s - (s * phi - c) ^ 2 / D) + D * (g - gStar) ^ 2 := by
  intro D gStar
  have hDne : D ≠ 0 := ne_of_gt hD
  unfold postVar
  dsimp only [gStar]
  field_simp [hDne]
  dsimp only [D]
  ring

/-- Corollary: postVar is uniquely minimized at gStar with drop (s*phi - c)^2 / D >= 0. -/
theorem postVar_ge_opt (s phi v c g : ℝ)
    (hD : 0 < s * phi ^ 2 - 2 * phi * c + v) :
    s - (s * phi - c) ^ 2 / (s * phi ^ 2 - 2 * phi * c + v) ≤ postVar s phi v c g := by
  have h := optimal_shared_miss_gain s phi v c g hD
  dsimp only at h
  rw [h]
  nlinarith [sq_nonneg (g - (s * phi - c) / (s * phi ^ 2 - 2 * phi * c + v))]

/-- After an initial row with independent miss (c = 0), s1 = s*v/(s*phi^2 + v) and
    c2 = rho * g1 * v. The numerator s1*phi - c2 equals (1 - rho) * s1 * phi:
    for an exact repeat (rho = 1), s1*phi - c2 = 0 so g2* = 0 and certainty does not grow. -/
theorem similar_row_innovation (s phi v rho : ℝ)
    (hpos : 0 < s * phi ^ 2 + v) :
    let g1 := s * phi / (s * phi ^ 2 + v)
    let s1 := s * v / (s * phi ^ 2 + v)
    let c2 := rho * g1 * v
    s1 * phi - c2 = (1 - rho) * (s1 * phi) := by
  intro g1 s1 c2
  have hne : s * phi ^ 2 + v ≠ 0 := ne_of_gt hpos
  dsimp only [g1, s1, c2]
  field_simp [hne]

/-- Exact repeat (rho = 1): optimal gain is zero and denominator stays strictly positive. -/
theorem repeat_row_zero_info (s phi v : ℝ) (hs : 0 < s) (hv : 0 < v) :
    let g1 := s * phi / (s * phi ^ 2 + v)
    let s1 := s * v / (s * phi ^ 2 + v)
    let c2 := g1 * v
    s1 * phi - c2 = 0 ∧ 0 < s1 * phi ^ 2 - 2 * phi * c2 + v := by
  have hpos : 0 < s * phi ^ 2 + v := by nlinarith [sq_nonneg phi]
  have hne : s * phi ^ 2 + v ≠ 0 := ne_of_gt hpos
  dsimp only
  constructor
  · field_simp [hne]; ring
  · have hEq :
      (s * v / (s * phi ^ 2 + v)) * phi ^ 2 - 2 * phi * (s * phi / (s * phi ^ 2 + v) * v) + v =
      v ^ 2 / (s * phi ^ 2 + v) := by
      field_simp [hne]; ring
    rw [hEq]
    exact div_pos (sq_pos_of_pos hv) hpos

/-- Precision of m rows in one similarity neighborhood with pairwise residual correlation rho
    and miss variance v > 0: Lam(m) = (1/v) * m / (1 + (m - 1) * rho). -/
noncomputable def clusterPrec (v rho m : ℝ) : ℝ :=
  m / (v * (1 + (m - 1) * rho))

/-- For any rho in (0, 1] and any row count m >= 1, cluster precision is bounded above
    by 1 / (v * rho) (saturating at 1/rho effective rows instead of growing as m). -/
theorem cluster_precision_ceiling (v rho m : ℝ)
    (hv : 0 < v) (hrho : 0 < rho) (hrho1 : rho ≤ 1) (hm : 1 ≤ m) :
    clusterPrec v rho m ≤ 1 / (v * rho) := by
  unfold clusterPrec
  have hden : 0 < 1 + (m - 1) * rho := by nlinarith
  have h1 : 0 < v * (1 + (m - 1) * rho) := mul_pos hv hden
  have h2 : 0 < v * rho := mul_pos hv hrho
  rw [div_le_div_iff₀ h1 h2]
  nlinarith

/-- Strict inequality when rho < 1: never even reaches 1/(v*rho) at any finite m. -/
theorem cluster_precision_strict_lt (v rho m : ℝ)
    (hv : 0 < v) (hrho : 0 < rho) (hrho1 : rho < 1) (hm : 1 ≤ m) :
    clusterPrec v rho m < 1 / (v * rho) := by
  unfold clusterPrec
  have hden : 0 < 1 + (m - 1) * rho := by nlinarith
  have h1 : 0 < v * (1 + (m - 1) * rho) := mul_pos hv hden
  have h2 : 0 < v * rho := mul_pos hv hrho
  rw [div_lt_div_iff₀ h1 h2]
  nlinarith

/-- Boundary checks: rho = 0 recovers linear count m/v; rho = 1 freezes at 1/v for all m >= 1. -/
theorem cluster_precision_limits (v m : ℝ) (hv : 0 < v) (hm : 0 < m) :
    clusterPrec v 0 m = m / v ∧ clusterPrec v 1 m = 1 / v := by
  unfold clusterPrec
  have hvne : v ≠ 0 := ne_of_gt hv
  have hmne : m ≠ 0 := ne_of_gt hm
  constructor
  · field_simp [hvne]; ring
  · field_simp [hvne, hmne]; ring

/-- Stationary excess miss of r-free normalized step alpha in (0, 2) under irreducible miss v:
    E_ex = (alpha / (2 - alpha)) * v, strictly worse than any smaller step eta in (0, alpha)
    (case where r-free Kaczmarz/Polyak loses to tuned small-rate Adam). -/
theorem kaczmarz_misspec_floor (v alpha eta : ℝ)
    (hv : 0 < v) (hlt : eta < alpha) (ha2 : alpha < 2) :
    (eta / (2 - eta)) * v < (alpha / (2 - alpha)) * v := by
  have h1 : 0 < 2 - eta := by linarith
  have h2 : 0 < 2 - alpha := by linarith
  apply mul_lt_mul_of_pos_right _ hv
  rw [div_lt_div_iff₀ h1 h2]
  nlinarith

/-- Permanent O(1) distribution-shift excess under misspecification:
    two states with deterministic answers +b and -b (b != 0), fitted by a constant theta.
    The optimal constant for past frequency p in [0,1] is theta_p = (2p - 1)*b, whose squared
    miss on future frequency q exceeds theta_q's miss by exactly 4*(p - q)^2 * b^2. -/
theorem shift_excess_exact (b p q : ℝ) :
    let thP := (2 * p - 1) * b
    let thQ := (2 * q - 1) * b
    let miss (th freq : ℝ) := freq * (b - th) ^ 2 + (1 - freq) * (-b - th) ^ 2
    miss thP q - miss thQ q = 4 * (p - q) ^ 2 * b ^ 2 := by
  dsimp only
  ring

end SharedMissCertainty
