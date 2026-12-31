import Mathlib.Tactic

/-!
Non-diagonal Kronecker bypass (within Adam's 3p memory budget on balanced widths) and its
exact structural lower bounds (r = 0, squared whole-life miss, deterministic richer law):
  1. kron_nonseparable_upper_leak & kron_nonseparable_lower_zero:
     Even a Kronecker metric G ⊗ A cannot cover a non-separable gated 2x2 Hessian
     H = diag(1, 0, 0, 1) without either leaking >= 2 precision onto unseen blocks (upper
     cover) or assigning 0 precision to at least one active block (lower cover).
  2. kron_rank1_cs_cancel:
     Exact per-row Cauchy-Schwarz cancellation for rank-1 gradients G_t = u_t v_t^T:
     (u_t^T L_t^{-1/4} u_t)(v_t^T R_t^{-1/4} v_t) <= sqrt(q_L * q_R), where
     q_L = ||v_t||^2 u_t^T L_t^{-1/2} u_t and q_R = ||u_t||^2 v_t^T R_t^{-1/2} v_t.
  3. shampoo_opt_constant & one_sided_opt_constant:
     Unique exact minimizers of the whole-life Kronecker regret bounds:
     - Two-sided Shampoo on m x n: c* = D * (m * n)^(1/4) / sqrt 2 (with D^2 * sqrt(m*n)).
     - One-sided Right-Matrix AdaGrad on o x n: c* = D * sqrt(o / 2).
  4. kron_budget_24_64_18 & kron_asymptotic_width_wall:
     On 24-64-18 (p = 2706), Rule A (weights + symmetric L_W, R_W, R_V) uses 7231 < 8118 = 3p
     floats (strictly less than Adam); yet for any budget factor C > 0, once h > C*(k + o),
     h^2 > C * h * (k + o) breaks O(p) memory.
-/
namespace KroneckerBypassAndWall

/-- Upper-cover leakage of a single Kronecker product on a non-separable gated 2x2 Hessian
    H = diag(1, 0, 0, 1) on R^2 ⊗ R^2 (neuron 1 on input 1, neuron 2 on input 2).
    If G ⊗ A covers both active blocks (g1*a1 >= 1 and g2*a2 >= 1), then the total precision
    leaked onto the unseen blocks (1,2) and (2,1) is at least 2. -/
theorem kron_nonseparable_upper_leak (g1 g2 a1 a2 : ℝ)
    (hg1 : 0 ≤ g1) (hg2 : 0 ≤ g2) (ha1 : 0 ≤ a1) (ha2 : 0 ≤ a2)
    (h11 : 1 ≤ g1 * a1) (h22 : 1 ≤ g2 * a2) :
    2 ≤ g1 * a2 + g2 * a1 := by
  have hprod : 1 ≤ (g1 * a1) * (g2 * a2) := by nlinarith
  have hsq : (g1 * a2 + g2 * a1) ^ 2 = (g1 * a2 - g2 * a1) ^ 2 + 4 * ((g1 * a1) * (g2 * a2)) := by
    ring
  have hnn : 0 ≤ g1 * a2 + g2 * a1 := by positivity
  nlinarith [sq_nonneg (g1 * a2 - g2 * a1)]

/-- Lower-cover impossibility (Kronecker analogue of diag_le_rank1_zero):
    If a nonnegative Kronecker product G ⊗ A <= H = diag(1, 0, 0, 1) (so the unseen-block
    entries satisfy g1*a2 = 0 and g2*a1 = 0), then at least one active block has 0 precision. -/
theorem kron_nonseparable_lower_zero (g1 g2 a1 a2 : ℝ)
    (h12 : g1 * a2 = 0) (h21 : g2 * a1 = 0) :
    g1 * a1 = 0 ∨ g2 * a2 = 0 := by
  have h : (g1 * a1) * (g2 * a2) = (g1 * a2) * (g2 * a1) := by ring
  rw [h12, h21, mul_zero] at h
  exact mul_eq_zero.mp h

/-- Exact per-row Cauchy-Schwarz cancellation for rank-1 Shampoo step energy:
    For un = ||u_t||^2 > 0, vn = ||v_t||^2 > 0, pL = u_t^T L_t^{-1/4} u_t >= 0,
    pR = v_t^T R_t^{-1/4} v_t >= 0, qL = ||v_t||^2 u_t^T L_t^{-1/2} u_t >= 0,
    qR = ||u_t||^2 v_t^T R_t^{-1/2} v_t >= 0:
    Cauchy-Schwarz gives vn * pL^2 <= un * qL and un * pR^2 <= vn * qR.
    Multiplying cancels un * vn identically: pL * pR <= sqrt(qL * qR). -/
theorem kron_rank1_cs_cancel (un vn pL pR qL qR : ℝ)
    (hun : 0 < un) (hvn : 0 < vn)
    (hpL : 0 ≤ pL) (hpR : 0 ≤ pR) (hqL : 0 ≤ qL) (_hqR : 0 ≤ qR)
    (hcsL : vn * pL ^ 2 ≤ un * qL) (hcsR : un * pR ^ 2 ≤ vn * qR) :
    pL * pR ≤ Real.sqrt (qL * qR) := by
  have hprod : (vn * pL ^ 2) * (un * pR ^ 2) ≤ (un * qL) * (vn * qR) :=
    mul_le_mul hcsL hcsR (by positivity) (by positivity)
  have huv : 0 < un * vn := mul_pos hun hvn
  have hrew : (un * vn) * (pL * pR) ^ 2 ≤ (un * vn) * (qL * qR) := by nlinarith
  have hsq : (pL * pR) ^ 2 ≤ qL * qR := le_of_mul_le_mul_left hrew huv
  have hnn : 0 ≤ pL * pR := mul_nonneg hpL hpR
  rw [← Real.sqrt_sq hnn]
  exact Real.sqrt_le_sqrt hsq

/-- Exact derivation of the optimal two-sided Shampoo constant c* = D * (m*n)^(1/4) / sqrt 2
    from the whole-life regret bound B(c) = (1/2) * (D^2 * sqrt(m*n) / c + 2*c) * R.
    Written in terms of s = (m*n)^(1/4) > 0 so s^2 = sqrt(m*n). -/
theorem shampoo_opt_constant (D s R c : ℝ) (hc : 0 < c) :
    (1 / 2 : ℝ) * (D ^ 2 * s ^ 2 / c + 2 * c) * R =
      Real.sqrt 2 * D * s * R + (R / (2 * c)) * (Real.sqrt 2 * c - D * s) ^ 2 := by
  have hcne : c ≠ 0 := ne_of_gt hc
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  field_simp [hcne]
  ring_nf
  rw [h2]

theorem shampoo_opt_constant_min (D s R c : ℝ) (hR : 0 < R) (hc : 0 < c) :
    Real.sqrt 2 * D * s * R ≤ (1 / 2 : ℝ) * (D ^ 2 * s ^ 2 / c + 2 * c) * R := by
  rw [shampoo_opt_constant D s R c hc]
  have hpos : 0 ≤ (R / (2 * c)) * (Real.sqrt 2 * c - D * s) ^ 2 :=
    mul_nonneg (div_nonneg (le_of_lt hR) (by linarith)) (sq_nonneg _)
  linarith

/-- Exact derivation of the optimal one-sided Right-Matrix AdaGrad constant c* = D * sqrt(o/2)
    on V in R^{o x (h+1)} from B(c) = (1/2) * (o * D^2 / c + 2*c) * R. -/
theorem one_sided_opt_constant (D o R c : ℝ) (ho : 0 ≤ o) (hc : 0 < c) :
    (1 / 2 : ℝ) * (o * D ^ 2 / c + 2 * c) * R =
      Real.sqrt (2 * o) * D * R + (R / (2 * c)) * (Real.sqrt 2 * c - Real.sqrt o * D) ^ 2 := by
  have hcne : c ≠ 0 := ne_of_gt hc
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hso : Real.sqrt o ^ 2 = o := Real.sq_sqrt ho
  have hmul : Real.sqrt (2 * o) = Real.sqrt 2 * Real.sqrt o :=
    Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2) o
  rw [hmul]
  field_simp [hcne]
  ring_nf
  rw [h2, hso]
  ring

theorem one_sided_opt_constant_min (D o R c : ℝ) (ho : 0 ≤ o) (hR : 0 < R) (hc : 0 < c) :
    Real.sqrt (2 * o) * D * R ≤ (1 / 2 : ℝ) * (o * D ^ 2 / c + 2 * c) * R := by
  rw [one_sided_opt_constant D o R c ho hc]
  have hpos : 0 ≤ (R / (2 * c)) * (Real.sqrt 2 * c - Real.sqrt o * D) ^ 2 :=
    mul_nonneg (div_nonneg (le_of_lt hR) (by linarith)) (sq_nonneg _)
  linarith

/-- Exact memory count on 24-64-18 (p = 2706): weights + symmetric L_W (64x64) + R_W (24x24)
    + R_V (65x65) = 7231 floats < 8118 = 3p (strictly below Adam's 3p memory). -/
theorem kron_budget_24_64_18 :
    let k : ℕ := 24
    let h : ℕ := 64
    let o : ℕ := 18
    let p := h * k + o * (h + 1)
    let mem := p + h * (h + 1) / 2 + k * (k + 1) / 2 + (h + 1) * (h + 2) / 2
    p = 2706 ∧ mem = 7231 ∧ mem < 3 * p := by
  decide

/-- Asymptotic width wall: for any constant budget multiple C > 0, once hidden width
    h > C * (k + o), storing an h x h factor exceeds C * h * (k + o) = O(p). -/
theorem kron_asymptotic_width_wall (C h k o : ℝ) (hh : 0 < h) (hbig : C * (k + o) < h) :
    C * (h * (k + o)) < h ^ 2 := by
  nlinarith

/-- Prior-anchored Kronecker initialization identity (zero dials, zero pseudoinverse cutoff):
    Setting rho0 = 3*o/(4*v2) with cV = sqrt(3*o*v2/4) gives exact prior precision cV^{-1}*sqrt(rho0) = 1/v2;
    setting l0 = 3*k/(4*v1), r0 = 3*h/(4*v1) with cW^2 = (3/4)*v1*sqrt(h*k) gives
    (l0 * r0) / cW^4 = 1 / v1^4 (so taking 4th roots gives cW^{-1} * l0^(1/4) * r0^(1/4) = 1/v1). -/
theorem prior_anchored_kron_init (v1 v2 h k o : ℝ)
    (hv1 : 0 < v1) (hv2 : 0 < v2) (hh : 0 < h) (hk : 0 < k) (ho : 0 < o) :
    let rho0 := (3 * o) / (4 * v2)
    let cV := Real.sqrt ((3 / 4 : ℝ) * o * v2)
    let l0 := (3 * k) / (4 * v1)
    let r0 := (3 * h) / (4 * v1)
    let cW2 := (3 / 4 : ℝ) * v1 * Real.sqrt (h * k)
    Real.sqrt rho0 / cV = 1 / v2 ∧ (l0 * r0) / cW2 ^ 2 = 1 / v1 ^ 4 := by
  intro rho0 cV l0 r0 cW2
  constructor
  · have hpos1 : 0 ≤ (3 * o) / (4 * v2) := by positivity
    have hpos2 : 0 < (3 / 4 : ℝ) * o * v2 := by positivity
    have hcV_pos : 0 < cV := Real.sqrt_pos.mpr hpos2
    rw [div_eq_div_iff (ne_of_gt hcV_pos) (ne_of_gt hv2)]
    rw [one_mul, ← Real.sqrt_sq (le_of_lt hv2), ← Real.sqrt_mul hpos1]
    dsimp only [rho0, cV]
    congr 1
    field_simp [ne_of_gt hv2]
  · have hhk : Real.sqrt (h * k) ^ 2 = h * k := Real.sq_sqrt (by positivity)
    dsimp only [l0, r0, cW2]
    rw [mul_pow, hhk]
    field_simp [ne_of_gt hv1, ne_of_gt hh, ne_of_gt hk]

/-- Subadditivity of sqrt for prior-anchored AdaGrad: for S0 >= 0, S >= 0,
    sqrt(S0 + S) <= sqrt(S0) + sqrt(S) (so prior anchoring adds only an O(1)-in-T prior term
    to the potential while strictly shrinking every per-step energy a / sqrt(S0 + S)). -/
theorem sqrt_prior_subadditive (S0 S : ℝ) (hS0 : 0 ≤ S0) (hS : 0 ≤ S) :
    Real.sqrt (S0 + S) ≤ Real.sqrt S0 + Real.sqrt S := by
  have hnn : 0 ≤ Real.sqrt S0 + Real.sqrt S := by positivity
  rw [← Real.sqrt_sq hnn]
  apply Real.sqrt_le_sqrt
  have hsq : (Real.sqrt S0 + Real.sqrt S) ^ 2 =
      Real.sqrt S0 ^ 2 + 2 * Real.sqrt S0 * Real.sqrt S + Real.sqrt S ^ 2 := by ring
  rw [hsq, Real.sq_sqrt hS0, Real.sq_sqrt hS]
  have hcross : 0 ≤ 2 * Real.sqrt S0 * Real.sqrt S := by positivity
  linarith

end KroneckerBypassAndWall
