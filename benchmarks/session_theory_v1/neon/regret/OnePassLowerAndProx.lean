import Mathlib.Tactic

/-!
One-pass O(p) memory lower bounds (scoped honestly!) and exact 1D/linearized proximal AdaGrad
identities (r = 0, squared whole-life miss, deterministic richer law):
  1. diag_anisotropy_lower_bound: for unaveraged scalar 1/t SGD, achieving O(1/t) squared bias
     contraction on slow mode lm (gamma * lm > 1/2, tightened from >= 1 after red-team!) forces
     asymptotic predictive variance > (kappa/4) * v on fast mode lp (against OLS's v).
     (Bypassed by tail-averaged / accelerated SGD in 2p-3p, or Kronecker preconditioning.)
  2. polyak_ruppert_slow_mode_bias: for unaccelerated first-order SGD with stability cap
     eta in [0, 1/lp], slow-mode contraction stays >= 1/2 for all n <= kappa/2.
     (Bypassed by momentum/accelerated tail-averaged SGD in O(sqrt(kappa)).)
  3. polyak_half_is_loose_bound: on 1D noiseless (b = 0) quadratic loss, Polyak's 1/2 step leaves
     1/4 of squared weight error while full step 2*ell/g^2 gives 0. (Under b != 0, 1/2 acts as
     miss-variance damping.)
  4. adagrad_sqrt_sum_step & adagrad_opt_constant(_min): exact 1D telescoping bound and unique
     minimizer c* = D / sqrt(2) of (1/2)*(D^2/c + 2*c)*R (requires bounded max_t |th_t - th*| <= D).
  5. prox_regret_identity & prox_tighter_than_explicit: exact 1D linearized proximal squared-miss
     regret identity and non-strict (strict when j*e != 0) energy bound vs explicit AdaGrad.
  6. diag_le_rank1_zero: for any coupled rank-1 row (phi1, phi2) with phi1, phi2 != 0, the only
     nonnegative diagonal matrix D <= phi * phi^T is D = 0.
-/
namespace OnePassLowerAndProx

/-- Anisotropy lower bound for unaveraged scalar 1/t SGD (tightened after red-team):
    If gamma * lm > 1/2 (necessary for O(1/t) squared bias decay (E[delta_t])^2 ~ t^{-2*gamma*lm}
    on slow mode lm), then on fast mode lp > lm the asymptotic predictive excess coefficient
    gamma^2 * lp^2 * v / (2*gamma*lp - 1) strictly exceeds (lp / (4 * lm)) * v = (kappa / 4) * v
    (versus OLS's v). -/
theorem diag_anisotropy_lower_bound (lp lm gamma v : ℝ)
    (hlm : 0 < lm) (hlt : lm < lp) (hv : 0 < v) (hbias : (1 / 2 : ℝ) < gamma * lm) :
    (lp / (4 * lm)) * v < (gamma ^ 2 * lp ^ 2 * v) / (2 * gamma * lp - 1) := by
  have hgamma : 0 < gamma := by nlinarith
  have hglp : (1 / 2 : ℝ) < gamma * lp := by nlinarith
  have hden : 0 < 2 * gamma * lp - 1 := by linarith
  have h4lm : 0 < 4 * lm := by linarith
  rw [mul_div_right_comm]
  apply mul_lt_mul_of_pos_right _ hv
  rw [div_lt_div_iff₀ h4lm hden]
  have hdiff : 4 * lm * (gamma ^ 2 * lp ^ 2) - lp * (2 * gamma * lp - 1) =
      2 * gamma * lp ^ 2 * (2 * gamma * lm - 1) + lp := by ring
  have hlp : 0 < lp := by linarith
  have hpos1 : 0 < 2 * gamma * lm - 1 := by linarith
  have hpos2 : 0 < 2 * gamma * lp ^ 2 := by positivity
  nlinarith [mul_pos hpos2 hpos1]

/-- Polyak's 1/2 step on 1D exact quadratic loss ell = (1/2)*(phi*(th* - th))^2:
    g = phi^2*(th* - th). Full step 2*ell/g^2 = 1/phi^2 gives 0 error; Polyak's ell/g^2 = 1/(2*phi^2)
    leaves 1/4 of the squared error. -/
theorem polyak_half_is_loose_bound (phi d : ℝ) (hphi : phi ≠ 0) :
    let e := phi * d
    let ell := (1 / 2 : ℝ) * e ^ 2
    let g := phi * e
    (d - (2 * ell / g ^ 2) * g) ^ 2 = (if d = 0 then 0 else 0) ∧
    (d - (ell / g ^ 2) * g) ^ 2 = (if d = 0 then 0 else (1 / 4 : ℝ) * d ^ 2) := by
  intro e ell g
  by_cases hd : d = 0
  · subst hd; simp [e, ell, g]
  · simp only [hd, ↓reduceIte]
    have hg : g ≠ 0 := by
      dsimp only [g, e]
      exact mul_ne_zero hphi (mul_ne_zero hphi hd)
    dsimp only [ell, g, e]
    constructor
    · field_simp [hphi, hd]; ring
    · field_simp [hphi, hd]; ring

/-- Per-step telescoping inequality for AdaGrad: for S >= 0, a >= 0, S + a > 0,
    a / sqrt(S + a) <= 2 * (sqrt(S + a) - sqrt(S)). -/
theorem adagrad_sqrt_sum_step (S a : ℝ) (hS : 0 ≤ S) (ha : 0 ≤ a) (hpos : 0 < S + a) :
    a / Real.sqrt (S + a) ≤ 2 * (Real.sqrt (S + a) - Real.sqrt S) := by
  have hsq : 0 < Real.sqrt (S + a) := Real.sqrt_pos.mpr hpos
  have hsqS : 0 ≤ Real.sqrt S := Real.sqrt_nonneg S
  rw [div_le_iff₀ hsq]
  have hmul : 2 * (Real.sqrt (S + a) - Real.sqrt S) * Real.sqrt (S + a) =
      2 * (S + a) - 2 * Real.sqrt S * Real.sqrt (S + a) := by
    nlinarith [Real.mul_self_sqrt (le_of_lt hpos)]
  rw [hmul]
  have hle : Real.sqrt S ≤ Real.sqrt (S + a) := Real.sqrt_le_sqrt (by linarith)
  have hprod : Real.sqrt S * Real.sqrt (S + a) ≤ S + a := by
    nlinarith [Real.mul_self_sqrt (le_of_lt hpos)]
  have hgm : 2 * Real.sqrt S * Real.sqrt (S + a) ≤ S + (S + a) := by
    have hsqdiff : 0 ≤ (Real.sqrt (S + a) - Real.sqrt S) ^ 2 := sq_nonneg _
    nlinarith [Real.mul_self_sqrt (le_of_lt hpos), Real.mul_self_sqrt hS]
  linarith

/-- Exact derivation of the optimal AdaGrad constant c* = D / sqrt(2) from the whole-life
    regret bound B(c) = (1/2) * (D^2 / c + 2 * c) * R. -/
theorem adagrad_opt_constant (D R c : ℝ) (hc : 0 < c) :
    (1 / 2 : ℝ) * (D ^ 2 / c + 2 * c) * R =
      Real.sqrt 2 * D * R + (R / (2 * c)) * (Real.sqrt 2 * c - D) ^ 2 := by
  have hcne : c ≠ 0 := ne_of_gt hc
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  field_simp [hcne]
  ring_nf
  rw [h2]

/-- Corollary: B(c) >= sqrt(2) * D * R for all c > 0, with equality at c = D / sqrt(2). -/
theorem adagrad_opt_constant_min (D R c : ℝ) (hR : 0 < R) (hc : 0 < c) :
    Real.sqrt 2 * D * R ≤ (1 / 2 : ℝ) * (D ^ 2 / c + 2 * c) * R := by
  rw [adagrad_opt_constant D R c hc]
  have hpos : 0 ≤ (R / (2 * c)) * (Real.sqrt 2 * c - D) ^ 2 :=
    mul_nonneg (div_nonneg (le_of_lt hR) (by linarith)) (sq_nonneg _)
  linarith

/-- Exact 1-step proximal linearized squared-miss regret identity:
    for ell_hat(th) = (1/2)*(e - j*(th - th0))^2 and proximal step th1 = th0 + w*j*e/(1 + w*j^2),
    ell_hat(th0) - ell_hat(th*) equals the potential drop minus (1/2)*(j*(th1 - th*))^2 plus
    the proximal step energy (1/2) * (w*j^2*e^2)/(1 + w*j^2) <= (1/2) * w * (j*e)^2. -/
theorem prox_regret_identity (th0 thStar e j w : ℝ) (hw : 0 < w) :
    let d := w * j * e / (1 + w * j ^ 2)
    let th1 := th0 + d
    let l0 := (1 / 2 : ℝ) * e ^ 2
    let lStar := (1 / 2 : ℝ) * (e - j * (thStar - th0)) ^ 2
    l0 - lStar =
      (1 / (2 * w)) * ((th0 - thStar) ^ 2 - (th1 - thStar) ^ 2)
      - (1 / 2 : ℝ) * (j * (th1 - thStar)) ^ 2
      + (1 / 2 : ℝ) * (w * j ^ 2 * e ^ 2 / (1 + w * j ^ 2)) := by
  intro d th1 l0 lStar
  have hden : 1 + w * j ^ 2 ≠ 0 := by nlinarith [sq_nonneg j]
  have hwne : w ≠ 0 := ne_of_gt hw
  dsimp only [th1, d, l0, lStar]
  field_simp [hden, hwne]
  ring

/-- Proximal step energy is bounded by explicit AdaGrad energy w*(j*e)^2 (strictly when
    j != 0 and e != 0), and the post-step residual e / (1 + w*j^2) never overshoots e. -/
theorem prox_tighter_than_explicit (e j w : ℝ) (hw : 0 < w) :
    w * j ^ 2 * e ^ 2 / (1 + w * j ^ 2) ≤ w * (j * e) ^ 2 ∧
    (e / (1 + w * j ^ 2)) ^ 2 ≤ e ^ 2 := by
  have hden : 1 ≤ 1 + w * j ^ 2 := by nlinarith [sq_nonneg j]
  have hden_pos : 0 < 1 + w * j ^ 2 := by linarith
  constructor
  · rw [div_le_iff₀ hden_pos]
    have hnn : 0 ≤ w * j ^ 2 * e ^ 2 := by positivity
    nlinarith
  · rw [div_pow, div_le_iff₀ (sq_pos_of_pos hden_pos)]
    have h1 : 1 ≤ (1 + w * j ^ 2) ^ 2 := by nlinarith
    nlinarith [sq_nonneg e]

/-- Unaccelerated first-order slow-mode bias bound when stability caps eta in [0, 1/lp]
    (so a := eta * lm <= lm / lp = 1 / kappa): for all n <= kappa / 2, 1 - n*a >= 1/2
    and squared predictive bias stays >= (1/4) * lm * d0^2 (Bernoulli step (1-a)^t >= 1-t*a
    and averaging factor by hand; bypassed by momentum/acceleration in O(sqrt(kappa))). -/
theorem polyak_ruppert_slow_mode_bias (lp lm eta n d0 : ℝ)
    (hlm : 0 < lm) (hlp : 0 < lp) (_heta : 0 ≤ eta)
    (hstab : eta ≤ 1 / lp) (hn : 0 ≤ n) (hsmall : n * lm ≤ lp / 2) :
    (1 / 2 : ℝ) ≤ 1 - n * (eta * lm) ∧
    (1 / 4 : ℝ) * lm * d0 ^ 2 ≤ lm * ((1 - n * (eta * lm)) * d0) ^ 2 := by
  have h1 : eta * lm ≤ lm / lp := by
    have := mul_le_mul_of_nonneg_right hstab (le_of_lt hlm)
    simpa [div_eq_mul_inv, mul_comm, mul_left_comm, mul_assoc] using this
  have h2 : n * (eta * lm) ≤ n * (lm / lp) := mul_le_mul_of_nonneg_left h1 hn
  have h3 : n * (lm / lp) ≤ 1 / 2 := by
    rw [← mul_div_assoc, div_le_iff₀ hlp]
    linarith
  have h4 : (1 / 2 : ℝ) ≤ 1 - n * (eta * lm) := by linarith
  refine ⟨h4, ?_⟩
  have hsq : (1 / 4 : ℝ) ≤ (1 - n * (eta * lm)) ^ 2 := by nlinarith
  have hd : 0 ≤ lm * d0 ^ 2 := mul_nonneg (le_of_lt hlm) (sq_nonneg d0)
  nlinarith

/-- Diagonal-dominance impossibility for per-row quadratic cancellation:
    For any rank-1 row (phi1, phi2) with phi1 != 0 and phi2 != 0, the ONLY nonnegative
    diagonal matrix diag(d1, d2) <= phi * phi^T is diag(0, 0). Thus no diagonal O(p) metric
    M_{t+1} - M_t can cancel -(1/2)*||J_t (theta_t - theta*)||^2 per row the way O(p^2)
    Vovk / online Gauss-Newton does. -/
theorem diag_le_rank1_zero (phi1 phi2 d1 d2 : ℝ)
    (hp1 : phi1 ≠ 0) (hp2 : phi2 ≠ 0) (hd1 : 0 ≤ d1) (hd2 : 0 ≤ d2)
    (hle : ∀ v1 v2 : ℝ, d1 * v1 ^ 2 + d2 * v2 ^ 2 ≤ (phi1 * v1 + phi2 * v2) ^ 2) :
    d1 = 0 ∧ d2 = 0 := by
  have h := hle phi2 (-phi1)
  have hzero : phi1 * phi2 + phi2 * (-phi1) = 0 := by ring
  rw [hzero] at h
  have hp1_pos : 0 < phi1 ^ 2 := sq_pos_of_pos (abs_pos.mpr hp1) |> fun x => by simpa [sq_abs] using x
  have hp2_pos : 0 < phi2 ^ 2 := sq_pos_of_pos (abs_pos.mpr hp2) |> fun x => by simpa [sq_abs] using x
  have hsum : d1 * phi2 ^ 2 + d2 * phi1 ^ 2 ≤ 0 := by nlinarith
  have ht1 : 0 ≤ d1 * phi2 ^ 2 := mul_nonneg hd1 (le_of_lt hp2_pos)
  have ht2 : 0 ≤ d2 * phi1 ^ 2 := mul_nonneg hd2 (le_of_lt hp1_pos)
  have heq1 : d1 * phi2 ^ 2 = 0 := by linarith
  have heq2 : d2 * phi1 ^ 2 = 0 := by linarith
  constructor
  · exact (mul_eq_zero.mp heq1).resolve_right (ne_of_gt hp2_pos)
  · exact (mul_eq_zero.mp heq2).resolve_right (ne_of_gt hp1_pos)

end OnePassLowerAndProx
