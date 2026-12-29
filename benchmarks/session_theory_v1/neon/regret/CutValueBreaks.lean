import Mathlib.Tactic

/-!
# Breaks against compressing and bootstrapping the backward use matrix G_t

Four exact counterexamples to linear-cost O(r m) rank-r / diagonal+rank-r
tracking of Item 275's backward use recursion
  G_t = E[ J_t^T H_t J_t + Phi_t^T G_{t+1} Phi_t ]
and compressed-memory bootstrapping:

1. **One-step contractive cut (`m = 2, r = 1`):**
   G_1 = diag(1 + eps, 1) with contractive invertible Phi_0 = diag(delta, 1).
   The unique Frobenius-best rank-1 PSD cut Ghat_1 = diag(1 + eps, 0) pulls
   back to Ghat_0 = diag((1 + eps) delta^2, 0), rating slot 2 as exact 0
   while true G_0 = diag((1 + eps) delta^2, 1) has unbounded ratio
   1 / ((1 + eps) delta^2) -> +infinity as delta -> 0+.

2. **Stationary repeller and unbounded-ratio trap for the iterated rank-1 cut:**
   For J^T H J = diag(c_1, c_2), Phi = diag(gamma_1, gamma_2), exact stationary
   use is G = diag(g_1, g_2) with g_i = c_i / (1 - gamma_i^2). Under the exact
   rank-1 top-eigenpair map T_1(u) = top1(diag(c_1, c_2) + (Phi u)(Phi u)^T):
   - E_1 = (sqrt g_1, 0) and E_2 = (0, sqrt g_2) are exact fixed points;
   - The exact derivative of (T_1(x, sqrt g_2))_1 at x = 0 is
       gamma_1 * gamma_2 * g_2 / (g_2 - c_1);
   - At (c_1, gamma_1) = (1, 1/2), (c_2, gamma_2) = (3/10, 9/10), slot 2 wins
     (g_2 = 30/19 > 4/3 = g_1), yet the exact multiplier at E_2 is 27/22 > 1,
     so T_1 strictly repels every small perturbation x > 0 away from E_2;
   - At (c_1, gamma_1) = (1, 1/2), c_2 = 1/2, gamma_2 in (3/4, 1), the wrong
     slot E_1 has multiplier 4 gamma_2 / 5 < 1 (attracting), every backward
     sweep from u^(0) = (0, 0) stays strictly on the u_1-axis (u_2^(n) = 0 for
     all n), and the true ratio g_2 / g_1 = 3 / (8 (1 - gamma_2^2)) exceeds any
     bound M as gamma_2 -> 1-.

3. **Compressed-memory non-Markov tower failure (`p` vs `p^2`):**
   Even at full rank, replacing G'_{t+1} by E[G'_{t+1} | W_{t+1}] when Phi_t
   reads a binary feature z in {0, 1} (prob p) dropped from W_{t+1} that also
   gates future use gives bootstrapped value p^2 against exact value p.

4. **Diagonal + rank-1 breakdown (`m = 4, r = 1`, unconstrained diagonal D):**
   For block-rotated G_1 = (1 + eps) e1p e1p^T + e2p e2p^T (eps > 0), over ALL
   unconstrained diagonal D in R^4 and ALL u in R^4, the Frobenius squared
   error ||G_1 - (diag D + u u^T)||_F^2 is at least 1/2, achieved iff the
   matrix diag D + u u^T equals the unique matrix
     Ghat_1 = (1 + eps) e1p e1p^T + (1/2) (e2p e2p^T + e2m e2m^T).
   Pulling back through contractive invertible Phi_0 = diag_e(delta, delta, 1/2, 1)
   gives Ghat_0 unique top direction e2m (eigenvalue 1/2 > max(1/8, (1+eps) delta^2)),
   whose true worth e2m^T G_0 e2m is exact 0 (while e2p has true worth 1/4).
-/

namespace CutValueBreaks
open Filter Topology BigOperators
noncomputable section

/-! ## Section 1: One-step contractive rank-1 cut (`m = 2, r = 1`) -/

/-- Squared Frobenius distance between two 2x2 real matrices. -/
def frob2 (A B : Fin 2 → Fin 2 → ℝ) : ℝ :=
  ∑ i : Fin 2, ∑ j : Fin 2, (A i j - B i j) ^ 2

/-- Rank-1 PSD outer product u u^T in R^{2x2}. -/
def rank1_2 (u : Fin 2 → ℝ) : Fin 2 → Fin 2 → ℝ :=
  fun i j => u i * u j

/-- Diagonal 2x2 matrix diag(d0, d1). -/
def diag2 (d0 d1 : ℝ) : Fin 2 → Fin 2 → ℝ :=
  fun i j => if i = j then (if i = 0 then d0 else d1) else 0

/-- Pullback Phi^T G Phi for diagonal Phi = diag(p0, p1) and 2x2 matrix G. -/
def pullbackDiag2 (p0 p1 : ℝ) (G : Fin 2 → Fin 2 → ℝ) : Fin 2 → Fin 2 → ℝ :=
  fun i j => (if i = 0 then p0 else p1) * G i j * (if j = 0 then p0 else p1)

/-- Exact Frobenius-best rank-1 PSD cut of G_1 = diag(1 + eps, 1) for eps > 0:
    squared error >= 1 for all u in R^2, with equality iff u_0^2 = 1 + eps and u_1 = 0. -/
theorem one_step_best_rank1 {eps : ℝ} (heps : 0 < eps) (u : Fin 2 → ℝ) :
    1 ≤ frob2 (diag2 (1 + eps) 1) (rank1_2 u) ∧
    (frob2 (diag2 (1 + eps) 1) (rank1_2 u) = 1 ↔ u 0 ^ 2 = 1 + eps ∧ u 1 = 0) := by
  have h_expand : frob2 (diag2 (1 + eps) 1) (rank1_2 u) =
      (1 + eps - u 0 ^ 2) ^ 2 + (1 - u 1 ^ 2) ^ 2 + 2 * (u 0 * u 1) ^ 2 := by
    simp only [frob2, diag2, rank1_2, Fin.sum_univ_two]
    norm_num
    ring
  rw [h_expand]
  set x := u 0 ^ 2
  set y := u 1 ^ 2
  have hx : 0 ≤ x := sq_nonneg (u 0)
  have hy : 0 ≤ y := sq_nonneg (u 1)
  have hxy : (u 0 * u 1) ^ 2 = x * y := by ring
  rw [hxy]
  have h_ge : 1 ≤ (1 + eps - x) ^ 2 + (1 - y) ^ 2 + 2 * (x * y) := by
    by_cases h1 : 1 ≤ x
    · have hid : (1 + eps - x) ^ 2 + (1 - y) ^ 2 + 2 * (x * y) - 1 =
          (1 + eps - x) ^ 2 + y ^ 2 + 2 * (x - 1) * y := by ring
      nlinarith [sq_nonneg (1 + eps - x), sq_nonneg y]
    · push Not at h1
      have hid : (1 + eps - x) ^ 2 + (1 - y) ^ 2 + 2 * (x * y) - 1 =
          (1 - x - y) ^ 2 + 2 * eps * (1 - x) + eps ^ 2 := by ring
      nlinarith [sq_nonneg (1 - x - y), sq_nonneg eps]
  refine ⟨h_ge, ⟨?_, ?_⟩⟩
  · intro heq
    by_cases h1 : 1 ≤ x
    · have hid : (1 + eps - x) ^ 2 + y ^ 2 + 2 * (x - 1) * y = 0 := by linarith
      have hy0 : y = 0 := by nlinarith [sq_nonneg (1 + eps - x), sq_nonneg y]
      have hx0 : x = 1 + eps := by nlinarith [sq_nonneg (1 + eps - x)]
      exact ⟨hx0, sq_eq_zero_iff.mp hy0⟩
    · push Not at h1
      have hid : (1 - x - y) ^ 2 + 2 * eps * (1 - x) + eps ^ 2 = 0 := by linarith
      nlinarith [sq_nonneg (1 - x - y), sq_nonneg eps]
  · rintro ⟨hx0, hu1⟩
    have hy0 : y = 0 := by simp [y, hu1]
    rw [hx0, hy0]
    ring

/-- One-step contractive pullback collapse:
    With Phi_0 = diag(delta, 1) (invertible, contractive for 0 < delta < 1),
    true G_0 = diag((1+eps) delta^2, 1) gives slot 2 worth 1, while the rank-1 cut
    Ghat_0 = diag((1+eps) delta^2, 0) rates slot 2 as exact 0 and ranks slot 1 strictly above it;
    moreover the regret ratio 1 / ((1+eps) delta^2) exceeds any M > 0 for small delta in (0, 1). -/
theorem one_step_pullback_collapse {eps : ℝ} (heps : 0 < eps) :
    (∀ delta : ℝ, 0 < delta →
      let G0 := pullbackDiag2 delta 1 (diag2 (1 + eps) 1)
      let Ghat0 := pullbackDiag2 delta 1 (diag2 (1 + eps) 0)
      G0 0 0 = (1 + eps) * delta ^ 2 ∧
      G0 1 1 = 1 ∧
      Ghat0 0 0 = (1 + eps) * delta ^ 2 ∧
      Ghat0 1 1 = 0 ∧
      Ghat0 1 1 < Ghat0 0 0) ∧
    (∀ M : ℝ, ∃ delta : ℝ, 0 < delta ∧ delta < 1 ∧
      M < (pullbackDiag2 delta 1 (diag2 (1 + eps) 1) 1 1) /
          (pullbackDiag2 delta 1 (diag2 (1 + eps) 1) 0 0)) := by
  constructor
  · intro delta hdelta
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · simp [pullbackDiag2, diag2]; ring
    · simp [pullbackDiag2, diag2]
    · simp [pullbackDiag2, diag2]; ring
    · simp [pullbackDiag2, diag2]
    · simp [pullbackDiag2, diag2]; positivity
  · intro M
    set B := max M 0 + 1
    have hB : 0 < B := by positivity
    set delta := min (1 / 2) (1 / Real.sqrt ((1 + eps) * B + 1))
    have hpos_arg : 0 < (1 + eps) * B + 1 := by nlinarith
    have hsqrt_pos : 0 < Real.sqrt ((1 + eps) * B + 1) := Real.sqrt_pos.mpr hpos_arg
    have hdelta_pos : 0 < delta := lt_min (by norm_num) (div_pos one_pos hsqrt_pos)
    have hdelta_lt1 : delta < 1 := lt_of_le_of_lt (min_le_left _ _) (by norm_num)
    have hdelta_le : delta ≤ 1 / Real.sqrt ((1 + eps) * B + 1) := min_le_right _ _
    have hsq : delta ^ 2 ≤ 1 / ((1 + eps) * B + 1) := by
      have h1 : delta ^ 2 ≤ (1 / Real.sqrt ((1 + eps) * B + 1)) ^ 2 :=
        sq_le_sq' (by linarith) hdelta_le
      rw [div_pow, one_pow, Real.sq_sqrt hpos_arg.le] at h1
      exact h1
    refine ⟨delta, hdelta_pos, hdelta_lt1, ?_⟩
    simp only [pullbackDiag2, diag2, ↓reduceIte, Fin.one_eq_zero_iff, Nat.succ_ne_self]
    have hden_pos : 0 < delta * (1 + eps) * delta := by
      have : delta * (1 + eps) * delta = (1 + eps) * delta ^ 2 := by ring
      rw [this]; positivity
    have hden_lt : delta * (1 + eps) * delta < 1 / B := by
      have hprod : (1 + eps) * delta ^ 2 ≤ (1 + eps) / ((1 + eps) * B + 1) := by
        calc (1 + eps) * delta ^ 2
            ≤ (1 + eps) * (1 / ((1 + eps) * B + 1)) :=
              mul_le_mul_of_nonneg_left hsq (by linarith)
          _ = (1 + eps) / ((1 + eps) * B + 1) := by ring
      have hlt : (1 + eps) / ((1 + eps) * B + 1) < 1 / B := by
        rw [div_lt_div_iff₀ hpos_arg hB]
        linarith
      linarith
    have hM_lt_B : M < B := lt_of_le_of_lt (le_max_left M 0) (lt_add_one _)
    have hB_lt : B < 1 * 1 * 1 / (delta * (1 + eps) * delta) := by
      rw [lt_div_iff₀ hden_pos]
      have h1 : B * (delta * (1 + eps) * delta) < B * (1 / B) :=
        mul_lt_mul_of_pos_left hden_lt hB
      have h2 : B * (1 / B) = 1 := mul_one_div_cancel hB.ne'
      linarith
    linarith


/-! ## Section 2: Stationary repeller & unbounded-ratio trap for iterated rank-1 cut -/

/-- Exact stationary diagonal use g_i = c_i / (1 - gamma_i^2). -/
def statG (c γ : ℝ) : ℝ := c / (1 - γ ^ 2)

/-- Top eigenvalue of M(u) = diag(c1, c2) + (Phi u)(Phi u)^T for Phi = diag(g1p, g2p). -/
def lamMax (c1 c2 γ1 γ2 u1 u2 : ℝ) : ℝ :=
  let a := c1 + γ1 ^ 2 * u1 ^ 2
  let d := c2 + γ2 ^ 2 * u2 ^ 2
  let b := γ1 * γ2 * u1 * u2
  (a + d + Real.sqrt ((a - d) ^ 2 + 4 * b ^ 2)) / 2

/-- First coordinate of the exact rank-1 top-eigenpair map T_1(u) on the non-negative quadrant
    when off-diagonal b = γ1 γ2 u1 u2 >= 0 and d > a (near E_2):
    u1' = b * sqrt(lamMax) / sqrt((lamMax - a)^2 + b^2). -/
def T1_coord1 (c1 c2 γ1 γ2 u1 u2 : ℝ) : ℝ :=
  let a := c1 + γ1 ^ 2 * u1 ^ 2
  let b := γ1 * γ2 * u1 * u2
  let lam := lamMax c1 c2 γ1 γ2 u1 u2
  b * Real.sqrt lam / Real.sqrt ((lam - a) ^ 2 + b ^ 2)

/-- Second coordinate of the exact rank-1 top-eigenpair map T_1(u) near E_2:
    u2' = (lamMax - a) * sqrt(lamMax) / sqrt((lamMax - a)^2 + b^2). -/
def T1_coord2 (c1 c2 γ1 γ2 u1 u2 : ℝ) : ℝ :=
  let a := c1 + γ1 ^ 2 * u1 ^ 2
  let b := γ1 * γ2 * u1 * u2
  let lam := lamMax c1 c2 γ1 γ2 u1 u2
  (lam - a) * Real.sqrt lam / Real.sqrt ((lam - a) ^ 2 + b ^ 2)

/-- Verification that (T1_coord1, T1_coord2) is an EXACT top eigenpair of
    M(u) = diag(c1, c2) + (Phi u)(Phi u)^T with squared norm equal to lamMax. -/
theorem T1_is_exact_top_eigenpair {c1 c2 γ1 γ2 u1 u2 : ℝ}
    (hc1 : 0 < c1) (hc2 : 0 < c2)
    (hden : 0 < (lamMax c1 c2 γ1 γ2 u1 u2 - (c1 + γ1 ^ 2 * u1 ^ 2)) ^ 2 +
                (γ1 * γ2 * u1 * u2) ^ 2) :
    let a := c1 + γ1 ^ 2 * u1 ^ 2
    let d := c2 + γ2 ^ 2 * u2 ^ 2
    let b := γ1 * γ2 * u1 * u2
    let lam := lamMax c1 c2 γ1 γ2 u1 u2
    let v1 := T1_coord1 c1 c2 γ1 γ2 u1 u2
    let v2 := T1_coord2 c1 c2 γ1 γ2 u1 u2
    a * v1 + b * v2 = lam * v1 ∧
    b * v1 + d * v2 = lam * v2 ∧
    v1 ^ 2 + v2 ^ 2 = lam := by
  intro a d b lam v1 v2
  have hchar : (lam - a) * (lam - d) = b ^ 2 := by
    have hlam : lam = (a + d + Real.sqrt ((a - d) ^ 2 + 4 * b ^ 2)) / 2 := rfl
    have hsq : Real.sqrt ((a - d) ^ 2 + 4 * b ^ 2) ^ 2 = (a - d) ^ 2 + 4 * b ^ 2 :=
      Real.sq_sqrt (by positivity)
    rw [hlam]
    nlinarith
  have hlam_pos : 0 < lam := by
    have hlam : lam = (a + d + Real.sqrt ((a - d) ^ 2 + 4 * b ^ 2)) / 2 := rfl
    have hrt : 0 ≤ Real.sqrt ((a - d) ^ 2 + 4 * b ^ 2) := Real.sqrt_nonneg _
    have ha : 0 < a := by positivity
    have hd : 0 < d := by positivity
    linarith
  have hrt_den : 0 < Real.sqrt ((lam - a) ^ 2 + b ^ 2) := Real.sqrt_pos.mpr hden
  have hv1 : v1 = b * Real.sqrt lam / Real.sqrt ((lam - a) ^ 2 + b ^ 2) := rfl
  have hv2 : v2 = (lam - a) * Real.sqrt lam / Real.sqrt ((lam - a) ^ 2 + b ^ 2) := rfl
  refine ⟨?_, ?_, ?_⟩
  · rw [hv1, hv2]
    field_simp [hrt_den.ne']
    ring
  · rw [hv1, hv2]
    field_simp [hrt_den.ne']
    nlinarith
  · rw [hv1, hv2]
    have hsq1 : Real.sqrt lam ^ 2 = lam := Real.sq_sqrt hlam_pos.le
    have hsq2 : Real.sqrt ((lam - a) ^ 2 + b ^ 2) ^ 2 = (lam - a) ^ 2 + b ^ 2 :=
      Real.sq_sqrt hden.le
    field_simp [hrt_den.ne']
    rw [hsq1, hsq2]
    ring

/-- Exact fixed point E_2 = (0, sqrt g_2) when g_2 > c_1. -/
theorem fixed_point_E2 {c1 c2 γ1 γ2 : ℝ}
    (hc2 : 0 < c2) (hγ2 : γ2 ^ 2 < 1)
    (hgap : c1 < statG c2 γ2) :
    let g2 := statG c2 γ2
    lamMax c1 c2 γ1 γ2 0 (Real.sqrt g2) = g2 ∧
    T1_coord1 c1 c2 γ1 γ2 0 (Real.sqrt g2) = 0 ∧
    T1_coord2 c1 c2 γ1 γ2 0 (Real.sqrt g2) = Real.sqrt g2 := by
  intro g2
  have hg2_pos : 0 < g2 := div_pos hc2 (by linarith)
  have hsq : Real.sqrt g2 ^ 2 = g2 := Real.sq_sqrt hg2_pos.le
  have hd : c2 + γ2 ^ 2 * Real.sqrt g2 ^ 2 = g2 := by
    rw [hsq]
    have hne : 1 - γ2 ^ 2 ≠ 0 := by linarith
    simp only [g2, statG]
    field_simp [hne]
    ring
  have hlam : lamMax c1 c2 γ1 γ2 0 (Real.sqrt g2) = g2 := by
    simp only [lamMax, sq, zero_mul, mul_zero, add_zero]
    have hd' : c2 + γ2 * γ2 * (Real.sqrt g2 * Real.sqrt g2) = g2 := by
      simpa only [sq] using hd
    rw [hd']
    have hsub : 0 < g2 - c1 := sub_pos.mpr hgap
    have hrt : Real.sqrt ((c1 - g2) * (c1 - g2)) = g2 - c1 := by
      have : (c1 - g2) * (c1 - g2) = (g2 - c1) ^ 2 := by ring
      rw [this, Real.sqrt_sq hsub.le]
    rw [hrt]
    ring
  refine ⟨hlam, ?_, ?_⟩
  · simp [T1_coord1]
  · simp only [T1_coord2, hlam, sq, zero_mul, mul_zero, add_zero]
    have hsub : 0 < g2 - c1 := sub_pos.mpr hgap
    have hrt : Real.sqrt ((g2 - c1) * (g2 - c1)) = g2 - c1 := by
      have : (g2 - c1) * (g2 - c1) = (g2 - c1) ^ 2 := by ring
      rw [this, Real.sqrt_sq hsub.le]
    rw [hrt]
    field_simp [hsub.ne']

/-- Exact fixed point E_1 = (sqrt g_1, 0) of M(u) when g_1 > c_2:
    M(E_1) = diag(g_1, c_2) has strict top eigenvalue g_1 and unique top-1 cut E_1 E_1^T. -/
theorem fixed_point_E1 {c1 c2 γ1 γ2 : ℝ}
    (hc1 : 0 < c1) (hγ1 : γ1 ^ 2 < 1) (hgap : c2 < statG c1 γ1) :
    let g1 := statG c1 γ1
    lamMax c1 c2 γ1 γ2 (Real.sqrt g1) 0 = g1 ∧
    c1 + γ1 ^ 2 * Real.sqrt g1 ^ 2 = g1 ∧
    c2 < g1 := by
  intro g1
  have hg1_pos : 0 < g1 := div_pos hc1 (by linarith)
  have hsq : Real.sqrt g1 ^ 2 = g1 := Real.sq_sqrt hg1_pos.le
  have ha : c1 + γ1 ^ 2 * Real.sqrt g1 ^ 2 = g1 := by
    rw [hsq]
    have hne : 1 - γ1 ^ 2 ≠ 0 := by linarith
    simp only [g1, statG]
    field_simp [hne]
    ring
  refine ⟨?_, ha, hgap⟩
  simp only [lamMax, sq, mul_zero, add_zero]
  have ha' : c1 + γ1 * γ1 * (Real.sqrt g1 * Real.sqrt g1) = g1 := by
    simpa only [sq] using ha
  rw [ha']
  have hsub : 0 < g1 - c2 := sub_pos.mpr hgap
  have hrt : Real.sqrt ((g1 - c2) * (g1 - c2)) = g1 - c2 := by
    have : (g1 - c2) * (g1 - c2) = (g1 - c2) ^ 2 := by ring
    rw [this, Real.sqrt_sq hsub.le]
  rw [hrt]
  ring

/-- Exact derivative (linearized multiplier) of x ↦ (T_1(x, sqrt g_2))_1 at x = 0 is
    gamma_1 * gamma_2 * g_2 / (g_2 - c_1). -/
theorem repeller_deriv_at_E2 {c1 c2 γ1 γ2 : ℝ}
    (hc2 : 0 < c2) (hγ2 : γ2 ^ 2 < 1)
    (hgap : c1 < statG c2 γ2) :
    let g2 := statG c2 γ2
    HasDerivAt (fun x => T1_coord1 c1 c2 γ1 γ2 x (Real.sqrt g2))
      (γ1 * γ2 * g2 / (g2 - c1)) 0 := by
  intro g2
  have hg2_pos : 0 < g2 := div_pos hc2 (by linarith)
  have hsub_pos : 0 < g2 - c1 := sub_pos.mpr hgap
  have hlam0 : lamMax c1 c2 γ1 γ2 0 (Real.sqrt g2) = g2 :=
    (fixed_point_E2 (γ1 := γ1) hc2 hγ2 hgap).1
  -- Rewrite T1_coord1(x, sqrt g2) = x * phi(x) where phi is continuous at 0 with phi(0) = γ1 γ2 g2 / (g2 - c1).
  set phi : ℝ → ℝ := fun x =>
    γ1 * γ2 * Real.sqrt g2 * Real.sqrt (lamMax c1 c2 γ1 γ2 x (Real.sqrt g2)) /
    Real.sqrt ((lamMax c1 c2 γ1 γ2 x (Real.sqrt g2) - (c1 + γ1 ^ 2 * x ^ 2)) ^ 2 +
               (γ1 * γ2 * x * Real.sqrt g2) ^ 2)
  have h_eq : (fun x => T1_coord1 c1 c2 γ1 γ2 x (Real.sqrt g2)) = fun x => x * phi x := by
    ext x
    simp only [T1_coord1, phi]
    ring
  rw [h_eq]
  have hlam_cont : Continuous (fun x => lamMax c1 c2 γ1 γ2 x (Real.sqrt g2)) := by
    unfold lamMax
    fun_prop
  have hden_pos0 : (lamMax c1 c2 γ1 γ2 0 (Real.sqrt g2) - (c1 + γ1 ^ 2 * 0 ^ 2)) ^ 2 +
      (γ1 * γ2 * 0 * Real.sqrt g2) ^ 2 = (g2 - c1) ^ 2 := by
    rw [hlam0]; ring
  have hden_ne0 : Real.sqrt ((lamMax c1 c2 γ1 γ2 0 (Real.sqrt g2) - (c1 + γ1 ^ 2 * 0 ^ 2)) ^ 2 +
      (γ1 * γ2 * 0 * Real.sqrt g2) ^ 2) ≠ 0 := by
    rw [hden_pos0, Real.sqrt_sq hsub_pos.le]
    exact hsub_pos.ne'
  have hphi_cont : ContinuousAt phi 0 := by
    unfold phi
    refine ContinuousAt.div ?_ ?_ hden_ne0
    · exact continuousAt_const.mul (hlam_cont.continuousAt.sqrt)
    · refine ContinuousAt.sqrt ?_
      have h1 : Continuous (fun x : ℝ => lamMax c1 c2 γ1 γ2 x (Real.sqrt g2) - (c1 + γ1 ^ 2 * x ^ 2)) :=
        hlam_cont.sub (continuous_const.add (continuous_const.mul (continuous_pow 2)))
      have h2 : Continuous (fun x : ℝ => γ1 * γ2 * x * Real.sqrt g2) :=
        ((continuous_const.mul continuous_id).mul continuous_const)
      exact ((h1.pow 2).add (h2.pow 2)).continuousAt
  have hphi0 : phi 0 = γ1 * γ2 * g2 / (g2 - c1) := by
    dsimp only [phi]
    rw [hden_pos0, hlam0, Real.sqrt_sq hsub_pos.le]
    have hsq : Real.sqrt g2 * Real.sqrt g2 = g2 := Real.mul_self_sqrt hg2_pos.le
    calc γ1 * γ2 * Real.sqrt g2 * Real.sqrt g2 / (g2 - c1)
        = γ1 * γ2 * (Real.sqrt g2 * Real.sqrt g2) / (g2 - c1) := by ring
      _ = γ1 * γ2 * g2 / (g2 - c1) := by rw [hsq]
  -- Derivative of x * phi(x) at x = 0 equals phi(0) whenever phi is continuous at 0.
  rw [hasDerivAt_iff_tendsto_slope_zero]
  have hslope : ∀ᶠ x in 𝓝[≠] (0 : ℝ), x⁻¹ • ((0 + x) * phi (0 + x) - 0 * phi 0) = phi x := by
    filter_upwards [self_mem_nhdsWithin] with x hx
    simp only [Set.mem_compl_iff, Set.mem_singleton_iff] at hx
    simp only [zero_add, zero_mul, sub_zero, smul_eq_mul]
    field_simp [hx]
  rw [tendsto_congr' hslope, ← hphi0]
  exact hphi_cont.tendsto.mono_left nhdsWithin_le_nhds

/-- Strict 2D repulsion (Lyapunov instability) at E_2:
    Whenever the exact multiplier m = gamma_1 * gamma_2 * g_2 / (g_2 - c_1) > 1,
    setting r = (1 + m) / 2 > 1, there is an open box around (0, sqrt g_2) on which
    T_1 strictly amplifies the u_1-coordinate by a factor > r at every step; hence
    no iterated T_1-orbit starting with u_1^(0) > 0 can remain in that neighborhood. -/
theorem strict_repulsion_near_E2 {c1 c2 γ1 γ2 : ℝ}
    (hc2 : 0 < c2) (hγ2 : γ2 ^ 2 < 1)
    (hgap : c1 < statG c2 γ2)
    (hmult : 1 < γ1 * γ2 * statG c2 γ2 / (statG c2 γ2 - c1)) :
    let g2 := statG c2 γ2
    let r := (1 + γ1 * γ2 * g2 / (g2 - c1)) / 2
    1 < r ∧
    ∃ η : ℝ, 0 < η ∧
      (∀ u1 u2 : ℝ, 0 < u1 → u1 < η → |u2 - Real.sqrt g2| < η →
        r * u1 < T1_coord1 c1 c2 γ1 γ2 u1 u2) ∧
      (∀ u : ℕ → ℝ × ℝ,
        0 < (u 0).1 →
        (∀ n, (u (n + 1)).1 = T1_coord1 c1 c2 γ1 γ2 (u n).1 (u n).2) →
        ∃ n : ℕ, ¬(0 < (u n).1 ∧ (u n).1 < η ∧ |(u n).2 - Real.sqrt g2| < η)) := by
  intro g2 r
  have hr : 1 < r := by dsimp only [r]; linarith
  have hg2_pos : 0 < g2 := div_pos hc2 (by linarith)
  have hsub_pos : 0 < g2 - c1 := sub_pos.mpr hgap
  have hlam0 : lamMax c1 c2 γ1 γ2 0 (Real.sqrt g2) = g2 :=
    (fixed_point_E2 (γ1 := γ1) hc2 hγ2 hgap).1
  set phi2 : ℝ × ℝ → ℝ := fun p =>
    γ1 * γ2 * p.2 * Real.sqrt (lamMax c1 c2 γ1 γ2 p.1 p.2) /
    Real.sqrt ((lamMax c1 c2 γ1 γ2 p.1 p.2 - (c1 + γ1 ^ 2 * p.1 ^ 2)) ^ 2 +
               (γ1 * γ2 * p.1 * p.2) ^ 2)
  have h_eq : ∀ u1 u2 : ℝ, T1_coord1 c1 c2 γ1 γ2 u1 u2 = u1 * phi2 (u1, u2) := by
    intro u1 u2
    simp only [T1_coord1, phi2]
    ring
  have hlam_cont : Continuous (fun p : ℝ × ℝ => lamMax c1 c2 γ1 γ2 p.1 p.2) := by
    unfold lamMax
    fun_prop
  have hden_pos0 : (lamMax c1 c2 γ1 γ2 0 (Real.sqrt g2) - (c1 + γ1 ^ 2 * 0 ^ 2)) ^ 2 +
      (γ1 * γ2 * 0 * Real.sqrt g2) ^ 2 = (g2 - c1) ^ 2 := by
    rw [hlam0]; ring
  have hden_ne0 : Real.sqrt ((lamMax c1 c2 γ1 γ2 0 (Real.sqrt g2) - (c1 + γ1 ^ 2 * 0 ^ 2)) ^ 2 +
      (γ1 * γ2 * 0 * Real.sqrt g2) ^ 2) ≠ 0 := by
    rw [hden_pos0, Real.sqrt_sq hsub_pos.le]
    exact hsub_pos.ne'
  have hphi_cont : ContinuousAt phi2 (0, Real.sqrt g2) := by
    unfold phi2
    refine ContinuousAt.div ?_ ?_ hden_ne0
    · exact ((continuous_const.mul continuous_snd).mul (hlam_cont.sqrt)).continuousAt
    · refine ContinuousAt.sqrt ?_
      have h1 : Continuous (fun p : ℝ × ℝ =>
          lamMax c1 c2 γ1 γ2 p.1 p.2 - (c1 + γ1 ^ 2 * p.1 ^ 2)) :=
        hlam_cont.sub (continuous_const.add (continuous_const.mul (continuous_fst.pow 2)))
      have h2 : Continuous (fun p : ℝ × ℝ => γ1 * γ2 * p.1 * p.2) :=
        (continuous_const.mul continuous_fst).mul continuous_snd
      exact ((h1.pow 2).add (h2.pow 2)).continuousAt
  have hphi0 : phi2 (0, Real.sqrt g2) = γ1 * γ2 * g2 / (g2 - c1) := by
    dsimp only [phi2]
    rw [hden_pos0, hlam0, Real.sqrt_sq hsub_pos.le]
    have hsq : Real.sqrt g2 * Real.sqrt g2 = g2 := Real.mul_self_sqrt hg2_pos.le
    calc γ1 * γ2 * Real.sqrt g2 * Real.sqrt g2 / (g2 - c1)
        = γ1 * γ2 * (Real.sqrt g2 * Real.sqrt g2) / (g2 - c1) := by ring
      _ = γ1 * γ2 * g2 / (g2 - c1) := by rw [hsq]
  have hr_lt : r < phi2 (0, Real.sqrt g2) := by rw [hphi0]; dsimp only [r]; linarith
  have hev : ∀ᶠ p in 𝓝 ((0 : ℝ), Real.sqrt g2), r < phi2 p :=
    hphi_cont.tendsto.eventually (Ioi_mem_nhds hr_lt)
  rw [Metric.eventually_nhds_iff] at hev
  obtain ⟨η, hη, hball⟩ := hev
  have hstep : ∀ u1 u2 : ℝ, 0 < u1 → u1 < η → |u2 - Real.sqrt g2| < η →
      r * u1 < T1_coord1 c1 c2 γ1 γ2 u1 u2 := by
    intro u1 u2 hu1_pos hu1_lt hu2_lt
    have hmem : dist (u1, u2) ((0 : ℝ), Real.sqrt g2) < η := by
      rw [Prod.dist_eq, Real.dist_eq, Real.dist_eq, sub_zero, abs_of_pos hu1_pos]
      exact max_lt hu1_lt hu2_lt
    have hgt : r < phi2 (u1, u2) := hball hmem
    rw [h_eq]
    have := mul_lt_mul_of_pos_right hgt hu1_pos
    linarith
  refine ⟨hr, η, hη, hstep, ?_⟩
  intro u hu0 hrec
  by_contra hstay
  push Not at hstay
  have hgrow : ∀ n : ℕ, r ^ n * (u 0).1 ≤ (u n).1 := by
    intro n
    induction n with
    | zero => simp
    | succ k ih =>
      obtain ⟨hk_pos, hk_lt, hk_u2⟩ := hstay k
      have hs := hstep (u k).1 (u k).2 hk_pos hk_lt hk_u2
      rw [← hrec k] at hs
      have hmul : r * (r ^ k * (u 0).1) ≤ r * (u k).1 :=
        mul_le_mul_of_nonneg_left ih (by linarith)
      have hpow : r ^ (k + 1) * (u 0).1 = r * (r ^ k * (u 0).1) := by ring
      linarith
  have htend := tendsto_pow_atTop_atTop_of_one_lt hr
  rw [Filter.tendsto_atTop_atTop] at htend
  obtain ⟨N, hN⟩ := htend (η / (u 0).1)
  have h1 : η / (u 0).1 ≤ r ^ N := hN N le_rfl
  have h2 : η ≤ r ^ N * (u 0).1 := (div_le_iff₀ hu0).mp h1
  have h3 : (u N).1 < η := (hstay N).2.1
  have h4 : r ^ N * (u 0).1 ≤ (u N).1 := hgrow N
  linarith

/-- Concrete stationary repeller instance:
    (c1, γ1) = (1, 1/2), (c2, γ2) = (3/10, 9/10).
    Slot 2 strictly beats slot 1 (g_2 = 30/19 > 4/3 = g_1), yet the exact multiplier
    at the true optimum E_2 is 27/22 > 1, so T_1 strictly repels every orbit starting
    near E_2 with u_1 > 0. -/
theorem repeller_concrete_instance :
    statG 1 (1 / 2) = 4 / 3 ∧
    statG (3 / 10) (9 / 10) = 30 / 19 ∧
    statG 1 (1 / 2) < statG (3 / 10) (9 / 10) ∧
    (1 / 2) * (9 / 10) * statG (3 / 10) (9 / 10) / (statG (3 / 10) (9 / 10) - 1) = 27 / 22 ∧
    ∃ η : ℝ, 0 < η ∧
      (∀ u1 u2 : ℝ, 0 < u1 → u1 < η → |u2 - Real.sqrt (statG (3 / 10) (9 / 10))| < η →
        (49 / 44) * u1 < T1_coord1 1 (3 / 10) (1 / 2) (9 / 10) u1 u2) ∧
      (∀ u : ℕ → ℝ × ℝ,
        0 < (u 0).1 →
        (∀ n, (u (n + 1)).1 = T1_coord1 1 (3 / 10) (1 / 2) (9 / 10) (u n).1 (u n).2) →
        ∃ n : ℕ, ¬(0 < (u n).1 ∧ (u n).1 < η ∧
          |(u n).2 - Real.sqrt (statG (3 / 10) (9 / 10))| < η)) := by
  have hg1 : statG 1 (1 / 2) = 4 / 3 := by unfold statG; norm_num
  have hg2 : statG (3 / 10) (9 / 10) = 30 / 19 := by unfold statG; norm_num
  have hmult : (1 / 2 : ℝ) * (9 / 10) * statG (3 / 10) (9 / 10) /
      (statG (3 / 10) (9 / 10) - 1) = 27 / 22 := by
    rw [hg2]; norm_num
  have hrep := strict_repulsion_near_E2 (c1 := 1) (c2 := 3 / 10) (γ1 := 1 / 2) (γ2 := 9 / 10)
    (by norm_num) (by norm_num) (by rw [hg2]; norm_num) (by rw [hmult]; norm_num)
  have hr : (1 + (1 / 2 : ℝ) * (9 / 10) * statG (3 / 10) (9 / 10) /
      (statG (3 / 10) (9 / 10) - 1)) / 2 = 49 / 44 := by
    rw [hmult]; norm_num
  refine ⟨hg1, hg2, by rw [hg1, hg2]; norm_num, hmult, ?_⟩
  obtain ⟨_, η, hη, hstep, horbit⟩ := hrep
  refine ⟨η, hη, fun u1 u2 h1 h2 h3 => ?_, horbit⟩
  have hs := hstep u1 u2 h1 h2 h3
  rwa [hr] at hs

/-- Finite-horizon backward sweep of the iterated rank-1 cut starting from G_T = 0:
    When c1 = 1, γ1 = 1/2, c2 = 1/2 and γ2 in (3/4, 1), at every step n >= 0 the
    sequence g1^(n) satisfies g1^(n) >= 1 > c2 = 1/2, so keeping u2 = 0 keeps
    M(u^(n)) = diag(c1 + γ1^2 g1^(n), c2) strictly maximized on slot 1 forever;
    meanwhile the attracting multiplier at E_1 is 4 γ2 / 5 < 1 and g_2 / g_1 is unbounded. -/
def backwardSweepG1 (c1 γ1 : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => c1 + γ1 ^ 2 * backwardSweepG1 c1 γ1 n

theorem attractor_E1_unbounded_ratio :
    (∀ n : ℕ, 1 ≤ backwardSweepG1 1 (1 / 2) (n + 1) ∧
      backwardSweepG1 1 (1 / 2) (n + 1) < statG 1 (1 / 2)) ∧
    (∀ γ2 : ℝ, 3 / 4 < γ2 → γ2 < 1 →
      (1 / 2) * γ2 * statG 1 (1 / 2) / (statG 1 (1 / 2) - 1 / 2) = 4 * γ2 / 5 ∧
      4 * γ2 / 5 < 1 ∧
      ∀ n : ℕ,
        lamMax 1 (1 / 2) (1 / 2) γ2 (Real.sqrt (backwardSweepG1 1 (1 / 2) n)) 0 =
          backwardSweepG1 1 (1 / 2) (n + 1) ∧
        1 / 2 < backwardSweepG1 1 (1 / 2) (n + 1)) ∧
    (∀ M : ℝ, ∃ γ2 : ℝ, 3 / 4 < γ2 ∧ γ2 < 1 ∧
      M < statG (1 / 2) γ2 / statG 1 (1 / 2)) := by
  have hrec : ∀ n : ℕ, 0 ≤ backwardSweepG1 1 (1 / 2) n ∧
      backwardSweepG1 1 (1 / 2) n < 4 / 3 := by
    intro n
    induction n with
    | zero => simp [backwardSweepG1]
    | succ k ih =>
      simp only [backwardSweepG1]
      constructor <;> nlinarith
  have hg1 : statG 1 (1 / 2) = 4 / 3 := by unfold statG; norm_num
  refine ⟨?_, ?_, ?_⟩
  · intro n
    have h0 := (hrec n).1
    have h1 := (hrec (n + 1)).2
    rw [hg1]
    refine ⟨?_, h1⟩
    simp only [backwardSweepG1]
    nlinarith
  · intro γ2 hγ2_lo hγ2_hi
    have hm : (1 / 2 : ℝ) * γ2 * statG 1 (1 / 2) / (statG 1 (1 / 2) - 1 / 2) = 4 * γ2 / 5 := by
      rw [hg1]; ring
    refine ⟨hm, by linarith, fun n => ?_⟩
    have hn0 := (hrec n).1
    have hsq : Real.sqrt (backwardSweepG1 1 (1 / 2) n) ^ 2 = backwardSweepG1 1 (1 / 2) n :=
      Real.sq_sqrt hn0
    have hge1 : 1 ≤ backwardSweepG1 1 (1 / 2) (n + 1) := by
      simp only [backwardSweepG1]; nlinarith
    refine ⟨?_, by linarith⟩
    simp only [lamMax, sq, mul_zero, add_zero]
    have ha : 1 + 1 / 2 * (1 / 2) *
        (Real.sqrt (backwardSweepG1 1 (1 / 2) n) * Real.sqrt (backwardSweepG1 1 (1 / 2) n)) =
        backwardSweepG1 1 (1 / 2) (n + 1) := by
      simp only [backwardSweepG1]
      have hsq' : Real.sqrt (backwardSweepG1 1 (1 / 2) n) *
          Real.sqrt (backwardSweepG1 1 (1 / 2) n) = backwardSweepG1 1 (1 / 2) n :=
        Real.mul_self_sqrt hn0
      rw [hsq']; ring
    rw [ha]
    have hsub : 0 ≤ backwardSweepG1 1 (1 / 2) (n + 1) - 1 / 2 := by linarith
    have hrt : Real.sqrt ((backwardSweepG1 1 (1 / 2) (n + 1) - 1 / 2) *
        (backwardSweepG1 1 (1 / 2) (n + 1) - 1 / 2)) =
        backwardSweepG1 1 (1 / 2) (n + 1) - 1 / 2 := by
      have : (backwardSweepG1 1 (1 / 2) (n + 1) - 1 / 2) *
          (backwardSweepG1 1 (1 / 2) (n + 1) - 1 / 2) =
          (backwardSweepG1 1 (1 / 2) (n + 1) - 1 / 2) ^ 2 := by ring
      rw [this, Real.sqrt_sq hsub]
    rw [hrt]
    ring
  · intro M
    set B := max M 0 + 1
    have hB : 0 < B := by positivity
    -- Need 1 - γ2^2 < 3 / (8 B); pick η = min (1/8) (1 / (8 B)) and γ2 = 1 - η.
    set η := min (1 / 8) (1 / (8 * B))
    have hη_pos : 0 < η := lt_min (by norm_num) (div_pos one_pos (by linarith))
    have hη_le1 : η ≤ 1 / 8 := min_le_left _ _
    have hη_le2 : η ≤ 1 / (8 * B) := min_le_right _ _
    set γ2 := 1 - η
    refine ⟨γ2, by linarith, by linarith, ?_⟩
    rw [hg1]
    unfold statG
    have hden_pos : 0 < 1 - γ2 ^ 2 := by nlinarith
    have hden_lt : 1 - γ2 ^ 2 < 3 / (8 * B) := by
      have h1 : 1 - γ2 ^ 2 = η * (2 - η) := by ring
      have h2 : η * (2 - η) ≤ 2 * η := by nlinarith
      have h3 : 2 * η ≤ 2 / (8 * B) := by
        have h3a := mul_le_mul_of_nonneg_left hη_le2 (by norm_num : (0 : ℝ) ≤ 2)
        have h3b : 2 * (1 / (8 * B)) = 2 / (8 * B) := by ring
        linarith
      have h4 : 2 / (8 * B) < 3 / (8 * B) := by
        apply div_lt_div_of_pos_right (by norm_num) (by linarith)
      linarith
    have hratio : 1 / 2 / (1 - γ2 ^ 2) / (4 / 3) = 3 / (8 * (1 - γ2 ^ 2)) := by
      field_simp [hden_pos.ne']; ring
    rw [hratio]
    have hB_lt : B < 3 / (8 * (1 - γ2 ^ 2)) := by
      rw [lt_div_iff₀ (by linarith)]
      have hmul := mul_lt_mul_of_pos_left hden_lt (by linarith : (0 : ℝ) < 8 * B)
      have hcancel : 8 * B * (3 / (8 * B)) = 3 := by field_simp [hB.ne']
      linarith
    have hM_lt_B : M < B := lt_of_le_of_lt (le_max_left M 0) (lt_add_one _)
    linarith


/-! ## Section 3: Compressed-memory non-Markov tower failure (`p` vs `p^2`) -/

/-- Exact expectation on the 2-point law P(z = true) = p, P(z = false) = 1 - p. -/
def expectBool (p : ℝ) (f : Bool → ℝ) : ℝ :=
  p * f true + (1 - p) * f false

/-- Indicator z in {0, 1} of the dropped binary feature. -/
def zInd : Bool → ℝ
  | true => 1
  | false => 0

/-- Even at full rank (scalar m = 1), when Phi_t(z) = z and G'_{t+1}(z) = z both depend on
    a feature z dropped from compressed W_{t+1} (so E[G'_{t+1} | W_{t+1}] = E[G'_{t+1}] = p),
    exact pullback E[Phi_t^2 G'_{t+1}] = p while bootstrapped E[Phi_t^2 E[G'_{t+1} | W_{t+1}]] = p^2. -/
theorem tower_failure_p_vs_p2 {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) :
    let exactVal := expectBool p (fun z => zInd z ^ 2 * zInd z)
    let gBar := expectBool p zInd
    let bootVal := expectBool p (fun z => zInd z ^ 2 * gBar)
    exactVal = p ∧ bootVal = p ^ 2 ∧ bootVal < exactVal ∧ exactVal / bootVal = 1 / p := by
  simp only [expectBool, zInd]
  refine ⟨by ring, by ring, ?_, ?_⟩
  · nlinarith
  · have hpne : p ≠ 0 := hp0.ne'
    field_simp [hpne]
    ring


/-! ## Section 4: Diagonal + rank-1 breakdown (`m = 4, r = 1`, unconstrained diagonal D) -/

/-- Squared Frobenius distance on 4x4 real matrices. -/
def frob4 (A B : Fin 4 → Fin 4 → ℝ) : ℝ :=
  ∑ i : Fin 4, ∑ j : Fin 4, (A i j - B i j) ^ 2

/-- Block-rotated rank-2 target G_1 = (1+eps) e1p e1p^T + e2p e2p^T in R^{4x4}:
    upper-left 2x2 block is (1+eps)/2, lower-right 2x2 block is 1/2, off-blocks 0. -/
def G1_4 (eps : ℝ) : Fin 4 → Fin 4 → ℝ :=
  fun i j =>
    if i.val < 2 ∧ j.val < 2 then (1 + eps) / 2
    else if 2 ≤ i.val ∧ 2 ≤ j.val then 1 / 2
    else 0

/-- Diagonal + rank-1 approximation diag(D) + u u^T in R^{4x4} (D unconstrained in R^4). -/
def diagPlusRank1 (D u : Fin 4 → ℝ) : Fin 4 → Fin 4 → ℝ :=
  fun i j => (if i = j then D i else 0) + u i * u j

/-- The unique optimal diagonal + rank-1 matrix:
    upper-left 2x2 block (1+eps)/2, lower-right 2x2 block (1/2) I_2. -/
def Ghat1_4 (eps : ℝ) : Fin 4 → Fin 4 → ℝ :=
  fun i j =>
    if i.val < 2 ∧ j.val < 2 then (1 + eps) / 2
    else if i = j ∧ 2 ≤ i.val then 1 / 2
    else 0

private lemma two_abs_mul_le_sum_sq (a b : ℝ) : 2 * |a * b| ≤ a ^ 2 + b ^ 2 := by
  rcases le_or_gt 0 (a * b) with h | h
  · rw [abs_of_nonneg h]; nlinarith [sq_nonneg (a - b)]
  · rw [abs_of_neg h]; nlinarith [sq_nonneg (a + b)]

/-- Helper: exact algebraic inequality for the reduced off-diagonal 2-block problem. -/
private lemma offdiag_lower_bound {eps x y : ℝ} (heps : 0 < eps) (hx : 0 ≤ x) (hy : 0 ≤ y) :
    1 / 2 ≤ (1 + eps - x) ^ 2 / 2 + (1 - y) ^ 2 / 2 + 2 * x * y ∧
    ((1 + eps - x) ^ 2 / 2 + (1 - y) ^ 2 / 2 + 2 * x * y = 1 / 2 ↔
      x = 1 + eps ∧ y = 0) := by
  have hge : 1 / 2 ≤ (1 + eps - x) ^ 2 / 2 + (1 - y) ^ 2 / 2 + 2 * x * y := by
    by_cases h : 1 / 2 ≤ x
    · have hid : (1 + eps - x) ^ 2 / 2 + (1 - y) ^ 2 / 2 + 2 * x * y - 1 / 2 =
          (1 + eps - x) ^ 2 / 2 + y ^ 2 / 2 + (2 * x - 1) * y := by ring
      nlinarith [sq_nonneg (1 + eps - x), sq_nonneg y]
    · push Not at h
      have hid : (1 + eps - x) ^ 2 / 2 + (1 - y) ^ 2 / 2 + 2 * x * y - 1 / 2 =
          (1 - x - y) ^ 2 / 2 + x * y + eps * (1 - x) + eps ^ 2 / 2 := by ring
      nlinarith [sq_nonneg (1 - x - y), sq_nonneg eps]
  refine ⟨hge, ⟨?_, ?_⟩⟩
  · intro heq
    by_cases h : 1 / 2 ≤ x
    · have hid : (1 + eps - x) ^ 2 / 2 + y ^ 2 / 2 + (2 * x - 1) * y = 0 := by linarith
      have hy0 : y = 0 := by nlinarith [sq_nonneg (1 + eps - x), sq_nonneg y]
      have hx0 : x = 1 + eps := by nlinarith [sq_nonneg (1 + eps - x)]
      exact ⟨hx0, hy0⟩
    · push Not at h
      have hid : (1 - x - y) ^ 2 / 2 + x * y + eps * (1 - x) + eps ^ 2 / 2 = 0 := by linarith
      nlinarith [sq_nonneg (1 - x - y), sq_nonneg eps]
  · rintro ⟨rfl, rfl⟩; ring

private lemma frob4_G1_decomp (eps : ℝ) (D u : Fin 4 → ℝ) :
    frob4 (G1_4 eps) (diagPlusRank1 D u) =
      ((1 + eps) / 2 - (D 0 + u 0 * u 0)) ^ 2 +
      ((1 + eps) / 2 - (D 1 + u 1 * u 1)) ^ 2 +
      (1 / 2 - (D 2 + u 2 * u 2)) ^ 2 +
      (1 / 2 - (D 3 + u 3 * u 3)) ^ 2 +
      (2 * ((1 + eps) / 2 - u 0 * u 1) ^ 2 +
       2 * (1 / 2 - u 2 * u 3) ^ 2 +
       2 * (u 0 ^ 2 + u 1 ^ 2) * (u 2 ^ 2 + u 3 ^ 2)) := by
  simp only [frob4, G1_4, diagPlusRank1, Fin.sum_univ_four]
  norm_num
  ring

private lemma offdiag_G1_lower_and_eq {eps : ℝ} (heps : 0 < eps) (u : Fin 4 → ℝ) :
    1 / 2 ≤ 2 * ((1 + eps) / 2 - u 0 * u 1) ^ 2 +
            2 * (1 / 2 - u 2 * u 3) ^ 2 +
            2 * (u 0 ^ 2 + u 1 ^ 2) * (u 2 ^ 2 + u 3 ^ 2) ∧
    (2 * ((1 + eps) / 2 - u 0 * u 1) ^ 2 +
     2 * (1 / 2 - u 2 * u 3) ^ 2 +
     2 * (u 0 ^ 2 + u 1 ^ 2) * (u 2 ^ 2 + u 3 ^ 2) = 1 / 2 →
     u 0 * u 1 = (1 + eps) / 2 ∧ u 2 = 0 ∧ u 3 = 0) := by
  set x := 2 * |u 0 * u 1|
  set y := 2 * |u 2 * u 3|
  have hx : 0 ≤ x := by positivity
  have hy : 0 ≤ y := by positivity
  have ham1 : x ≤ u 0 ^ 2 + u 1 ^ 2 := two_abs_mul_le_sum_sq (u 0) (u 1)
  have ham2 : y ≤ u 2 ^ 2 + u 3 ^ 2 := two_abs_mul_le_sum_sq (u 2) (u 3)
  have hprod : 2 * x * y ≤ 2 * (u 0 ^ 2 + u 1 ^ 2) * (u 2 ^ 2 + u 3 ^ 2) := by
    have hmul := mul_le_mul ham1 ham2 hy (by positivity : 0 ≤ u 0 ^ 2 + u 1 ^ 2)
    linarith only [hmul]
  have hsq1 : (1 + eps - x) ^ 2 / 2 ≤ 2 * ((1 + eps) / 2 - u 0 * u 1) ^ 2 := by
    have hle : u 0 * u 1 ≤ |u 0 * u 1| := le_abs_self _
    have hab : |u 0 * u 1| ^ 2 = (u 0 * u 1) ^ 2 := sq_abs _
    have hid : 2 * ((1 + eps) / 2 - u 0 * u 1) ^ 2 - (1 + eps - x) ^ 2 / 2 =
        2 * (1 + eps) * (|u 0 * u 1| - u 0 * u 1) := by
      simp only [x]
      calc 2 * ((1 + eps) / 2 - u 0 * u 1) ^ 2 - (1 + eps - 2 * |u 0 * u 1|) ^ 2 / 2
          = 2 * ((u 0 * u 1) ^ 2 - |u 0 * u 1| ^ 2) + 2 * (1 + eps) * (|u 0 * u 1| - u 0 * u 1) := by ring
        _ = 2 * (1 + eps) * (|u 0 * u 1| - u 0 * u 1) := by rw [hab]; ring
    have hnn : 0 ≤ 2 * (1 + eps) * (|u 0 * u 1| - u 0 * u 1) :=
      mul_nonneg (by linarith only [heps]) (sub_nonneg.mpr hle)
    linarith only [hid, hnn]
  have hsq2 : (1 - y) ^ 2 / 2 ≤ 2 * (1 / 2 - u 2 * u 3) ^ 2 := by
    have hle : u 2 * u 3 ≤ |u 2 * u 3| := le_abs_self _
    have hab : |u 2 * u 3| ^ 2 = (u 2 * u 3) ^ 2 := sq_abs _
    have hid : 2 * (1 / 2 - u 2 * u 3) ^ 2 - (1 - y) ^ 2 / 2 =
        2 * (|u 2 * u 3| - u 2 * u 3) := by
      simp only [y]
      calc 2 * (1 / 2 - u 2 * u 3) ^ 2 - (1 - 2 * |u 2 * u 3|) ^ 2 / 2
          = 2 * ((u 2 * u 3) ^ 2 - |u 2 * u 3| ^ 2) + 2 * (|u 2 * u 3| - u 2 * u 3) := by ring
        _ = 2 * (|u 2 * u 3| - u 2 * u 3) := by rw [hab]; ring
    linarith only [hid, hle]
  have hlb := offdiag_lower_bound heps hx hy
  refine ⟨by linarith only [hprod, hsq1, hsq2, hlb.1], fun hoff_eq => ?_⟩
  have hxy_eq : (1 + eps - x) ^ 2 / 2 + (1 - y) ^ 2 / 2 + 2 * x * y = 1 / 2 :=
    by linarith only [hprod, hsq1, hsq2, hlb.1, hoff_eq]
  obtain ⟨hx_val, hy_val⟩ := hlb.2.mp hxy_eq
  have h_sq1_eq : 2 * ((1 + eps) / 2 - u 0 * u 1) ^ 2 = (1 + eps - x) ^ 2 / 2 :=
    by linarith only [hprod, hsq1, hsq2, hoff_eq, hxy_eq]
  have h_u01 : u 0 * u 1 = (1 + eps) / 2 := by
    have hz : ((1 + eps) / 2 - u 0 * u 1) ^ 2 = 0 := by
      rw [hx_val] at h_sq1_eq
      linarith only [h_sq1_eq]
    linarith only [sq_eq_zero_iff.mp hz]
  have h_prod_eq : (u 0 ^ 2 + u 1 ^ 2) * (u 2 ^ 2 + u 3 ^ 2) = 0 := by
    have h2xy : 2 * x * y = 0 := by rw [hy_val]; ring
    linarith only [hprod, hsq1, hsq2, hoff_eq, hxy_eq, h2xy]
  have h01_pos : 0 < u 0 ^ 2 + u 1 ^ 2 := by linarith only [ham1, hx_val, heps]
  have h23_zero : u 2 ^ 2 + u 3 ^ 2 = 0 :=
    (mul_eq_zero.mp h_prod_eq).resolve_left h01_pos.ne'
  have hu2 : u 2 = 0 := sq_eq_zero_iff.mp (by linarith only [h23_zero, sq_nonneg (u 2), sq_nonneg (u 3)])
  have hu3 : u 3 = 0 := sq_eq_zero_iff.mp (by linarith only [h23_zero, sq_nonneg (u 2), sq_nonneg (u 3)])
  exact ⟨h_u01, hu2, hu3⟩

/-- Global optimality and matrix uniqueness of diag(D) + u u^T for G1_4(eps) over ALL
    unconstrained diagonal D in R^4 and ALL u in R^4 (no D >= 0 needed). -/
theorem diag_plus_rank1_global_opt {eps : ℝ} (heps : 0 < eps) :
    (∀ D u : Fin 4 → ℝ, 1 / 2 ≤ frob4 (G1_4 eps) (diagPlusRank1 D u)) ∧
    (∃ D u : Fin 4 → ℝ, (∀ i, 0 ≤ D i) ∧
      diagPlusRank1 D u = Ghat1_4 eps ∧
      frob4 (G1_4 eps) (diagPlusRank1 D u) = 1 / 2) ∧
    (∀ D u : Fin 4 → ℝ, frob4 (G1_4 eps) (diagPlusRank1 D u) = 1 / 2 →
      diagPlusRank1 D u = Ghat1_4 eps) := by
  refine ⟨?_, ?_, ?_⟩
  · intro D u
    rw [frob4_G1_decomp]
    have h0 := (offdiag_G1_lower_and_eq heps u).1
    linarith only [h0, sq_nonneg ((1 + eps) / 2 - (D 0 + u 0 * u 0)),
      sq_nonneg ((1 + eps) / 2 - (D 1 + u 1 * u 1)),
      sq_nonneg (1 / 2 - (D 2 + u 2 * u 2)),
      sq_nonneg (1 / 2 - (D 3 + u 3 * u 3))]
  · set s := Real.sqrt ((1 + eps) / 2)
    have hs2 : s * s = (1 + eps) / 2 := Real.mul_self_sqrt (by linarith only [heps])
    set Dw : Fin 4 → ℝ := fun i => if 2 ≤ i.val then 1 / 2 else 0
    set uw : Fin 4 → ℝ := fun i => if i.val < 2 then s else 0
    refine ⟨Dw, uw, ?_, ?_, ?_⟩
    · intro i; fin_cases i <;> simp [Dw]
    · ext i j; fin_cases i <;> fin_cases j <;> simp [diagPlusRank1, Ghat1_4, Dw, uw, hs2]
    · rw [frob4_G1_decomp]
      have hs2' : s ^ 2 = (1 + eps) / 2 := by simpa [sq] using hs2
      simp [Dw, uw, hs2, hs2']
      ring
  · intro D u heq
    rw [frob4_G1_decomp] at heq
    have hoff := offdiag_G1_lower_and_eq heps u
    have hsqd0 : 0 ≤ ((1 + eps) / 2 - (D 0 + u 0 * u 0)) ^ 2 := sq_nonneg _
    have hsqd1 : 0 ≤ ((1 + eps) / 2 - (D 1 + u 1 * u 1)) ^ 2 := sq_nonneg _
    have hsqd2 : 0 ≤ (1 / 2 - (D 2 + u 2 * u 2)) ^ 2 := sq_nonneg _
    have hsqd3 : 0 ≤ (1 / 2 - (D 3 + u 3 * u 3)) ^ 2 := sq_nonneg _
    have hd0 : D 0 + u 0 * u 0 = (1 + eps) / 2 := by
      have hz : ((1 + eps) / 2 - (D 0 + u 0 * u 0)) ^ 2 = 0 :=
        by linarith only [heq, hoff.1, hsqd0, hsqd1, hsqd2, hsqd3]
      linarith only [sq_eq_zero_iff.mp hz]
    have hd1 : D 1 + u 1 * u 1 = (1 + eps) / 2 := by
      have hz : ((1 + eps) / 2 - (D 1 + u 1 * u 1)) ^ 2 = 0 :=
        by linarith only [heq, hoff.1, hsqd0, hsqd1, hsqd2, hsqd3]
      linarith only [sq_eq_zero_iff.mp hz]
    have hd2 : D 2 + u 2 * u 2 = 1 / 2 := by
      have hz : (1 / 2 - (D 2 + u 2 * u 2)) ^ 2 = 0 :=
        by linarith only [heq, hoff.1, hsqd0, hsqd1, hsqd2, hsqd3]
      linarith only [sq_eq_zero_iff.mp hz]
    have hd3 : D 3 + u 3 * u 3 = 1 / 2 := by
      have hz : (1 / 2 - (D 3 + u 3 * u 3)) ^ 2 = 0 :=
        by linarith only [heq, hoff.1, hsqd0, hsqd1, hsqd2, hsqd3]
      linarith only [sq_eq_zero_iff.mp hz]
    have hoff_eq : 2 * ((1 + eps) / 2 - u 0 * u 1) ^ 2 +
        2 * (1 / 2 - u 2 * u 3) ^ 2 +
        2 * (u 0 ^ 2 + u 1 ^ 2) * (u 2 ^ 2 + u 3 ^ 2) = 1 / 2 := by
      rw [hd0, hd1, hd2, hd3] at heq
      linarith only [heq]
    obtain ⟨h_u01, hu2, hu3⟩ := hoff.2 hoff_eq
    have h_u10 : u 1 * u 0 = (1 + eps) / 2 := by rw [mul_comm]; exact h_u01
    have hd2' : D 2 = 1 / 2 := by rw [hu2] at hd2; linarith only [hd2]
    have hd3' : D 3 = 1 / 2 := by rw [hu3] at hd3; linarith only [hd3]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [diagPlusRank1, Ghat1_4, hd0, hd1, hd2', hd3', h_u01, h_u10, hu2, hu3]

/-- Contractive invertible 4x4 write Jacobian Phi_0 = diag_e(delta, delta, 1/2, 1):
    block 1 is delta * I_2, block 2 is [[3/4, -1/4], [-1/4, 3/4]]. -/
def Phi0_4 (delta : ℝ) : Fin 4 → Fin 4 → ℝ :=
  fun i j =>
    if i.val < 2 ∧ j.val < 2 then (if i = j then delta else 0)
    else if 2 ≤ i.val ∧ 2 ≤ j.val then (if i = j then 3 / 4 else -1 / 4)
    else 0

/-- Quadratic form v^T (Phi^T G Phi) v = (Phi v)^T G (Phi v) in R^4. -/
def quadPullback4 (Phi G : Fin 4 → Fin 4 → ℝ) (v : Fin 4 → ℝ) : ℝ :=
  let w : Fin 4 → ℝ := fun i => ∑ j : Fin 4, Phi i j * v j
  ∑ i : Fin 4, ∑ j : Fin 4, w i * G i j * w j

/-- Orthonormal basis vectors e2p = (0, 0, 1/sqrt 2, 1/sqrt 2) and e2m = (0, 0, 1/sqrt 2, -1/sqrt 2). -/
def e2p : Fin 4 → ℝ := fun i => if i = 2 ∨ i = 3 then 1 / Real.sqrt 2 else 0
def e2m : Fin 4 → ℝ := fun i => if i = 2 then 1 / Real.sqrt 2 else if i = 3 then -(1 / Real.sqrt 2) else 0

/-- Pulling back the unique diag + rank-1 approximation Ghat1_4 through contractive invertible
    Phi0_4(delta) (with (1 + eps) * delta^2 < 1/2) makes e2m the UNIQUE maximizer of
    v^T Ghat_0 v over all unit vectors v (value 1/2 vs 1/8 on e2p), EVEN THOUGH e2m's
    TRUE worth e2m^T G_0 e2m is exact 0 (while e2p has true worth 1/4). -/
theorem diag_plus_rank1_pullback_picks_zero {eps delta : ℝ}
    (heps : 0 < eps) (hdelta0 : 0 < delta) (hdelta : (1 + eps) * delta ^ 2 < 1 / 2) :
    -- Phi0_4 is contractive (||Phi0 v||^2 <= ||v||^2) and invertible (||Phi0 v||^2 >= min(delta^2, 1/4) ||v||^2)
    (∀ v : Fin 4 → ℝ,
      min (delta ^ 2) (1 / 4) * (∑ i : Fin 4, v i ^ 2) ≤
        ∑ i : Fin 4, (∑ j : Fin 4, Phi0_4 delta i j * v j) ^ 2 ∧
      ∑ i : Fin 4, (∑ j : Fin 4, Phi0_4 delta i j * v j) ^ 2 ≤ ∑ i : Fin 4, v i ^ 2 ∧
      0 < min (delta ^ 2) (1 / 4)) ∧
    -- Unit norm check for e2m and e2p
    (∑ i : Fin 4, e2m i ^ 2 = 1 ∧ ∑ i : Fin 4, e2p i ^ 2 = 1) ∧
    -- True worth: e2m has exact 0, e2p has 1/4
    quadPullback4 (Phi0_4 delta) (G1_4 eps) e2m = 0 ∧
    quadPullback4 (Phi0_4 delta) (G1_4 eps) e2p = 1 / 4 ∧
    -- Approximated worth: e2m has 1/2, e2p has 1/8
    quadPullback4 (Phi0_4 delta) (Ghat1_4 eps) e2m = 1 / 2 ∧
    quadPullback4 (Phi0_4 delta) (Ghat1_4 eps) e2p = 1 / 8 ∧
    -- e2m is the UNIQUE maximizer (up to sign) of v^T Ghat_0 v over all unit vectors ||v||^2 = 1
    (∀ v : Fin 4 → ℝ, ∑ i : Fin 4, v i ^ 2 = 1 →
      quadPullback4 (Phi0_4 delta) (Ghat1_4 eps) v ≤ 1 / 2 ∧
      (quadPullback4 (Phi0_4 delta) (Ghat1_4 eps) v = 1 / 2 ↔
        v 0 = 0 ∧ v 1 = 0 ∧ v 2 + v 3 = 0 ∧ v 2 ^ 2 + v 3 ^ 2 = 1)) := by
  have hrt2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have h_quad_Ghat : ∀ v : Fin 4 → ℝ,
      quadPullback4 (Phi0_4 delta) (Ghat1_4 eps) v =
        (1 + eps) * delta ^ 2 * ((v 0 + v 1) ^ 2 / 2) +
        (1 / 8) * ((v 2 + v 3) ^ 2 / 2) +
        (1 / 2) * ((v 2 - v 3) ^ 2 / 2) := by
    intro v
    simp only [quadPullback4, Phi0_4, Ghat1_4, Fin.sum_univ_four]
    norm_num
    ring
  have h_quad_G : ∀ v : Fin 4 → ℝ,
      quadPullback4 (Phi0_4 delta) (G1_4 eps) v =
        (1 + eps) * delta ^ 2 * ((v 0 + v 1) ^ 2 / 2) +
        (1 / 4) * ((v 2 + v 3) ^ 2 / 2) := by
    intro v
    simp only [quadPullback4, Phi0_4, G1_4, Fin.sum_univ_four]
    norm_num
    ring
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro v
    simp only [Phi0_4, Fin.sum_univ_four]
    norm_num
    have hd2 : delta ^ 2 ≤ 1 := by nlinarith [sq_nonneg delta]
    have hm1 : min (delta ^ 2) (1 / 4) ≤ delta ^ 2 := min_le_left _ _
    have hm2 : min (delta ^ 2) (1 / 4) ≤ 1 / 4 := min_le_right _ _
    have hlo : (delta * v 0) ^ 2 + (delta * v 1) ^ 2 +
        (3 / 4 * v 2 + -(1 / 4 * v 3)) ^ 2 + (-(1 / 4 * v 2) + 3 / 4 * v 3) ^ 2 =
        delta ^ 2 * (v 0 ^ 2 + v 1 ^ 2) + (1 / 4) * ((v 2 + v 3) ^ 2 / 2) + ((v 2 - v 3) ^ 2 / 2) := by
      ring
    have hsplit : v 2 ^ 2 + v 3 ^ 2 = (v 2 + v 3) ^ 2 / 2 + (v 2 - v 3) ^ 2 / 2 := by ring
    refine ⟨?_, ?_, sq_pos_of_pos hdelta0⟩
    · rw [hlo]
      nlinarith [sq_nonneg (v 0), sq_nonneg (v 1), sq_nonneg (v 2 + v 3), sq_nonneg (v 2 - v 3), hsplit]
    · have hid : (v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 + v 3 ^ 2) -
          ((delta * v 0) ^ 2 + (delta * v 1) ^ 2 +
           (3 / 4 * v 2 + -(1 / 4 * v 3)) ^ 2 + (-(1 / 4 * v 2) + 3 / 4 * v 3) ^ 2) =
          (1 - delta ^ 2) * (v 0 ^ 2 + v 1 ^ 2) + 3 / 8 * (v 2 + v 3) ^ 2 := by ring
      nlinarith [sq_nonneg (v 0), sq_nonneg (v 1), sq_nonneg (v 2 + v 3)]
  · constructor
    · simp only [e2m, Fin.sum_univ_four]; norm_num
    · simp only [e2p, Fin.sum_univ_four]; norm_num
  · rw [h_quad_G]; simp [e2m]
  · rw [h_quad_G]; simp only [e2p]; norm_num
    have hne : Real.sqrt 2 ≠ 0 := by positivity
    field_simp [hne]; rw [hrt2]; norm_num
  · rw [h_quad_Ghat]; simp only [e2m]; norm_num
    have hne : Real.sqrt 2 ≠ 0 := by positivity
    field_simp [hne]; rw [hrt2]; norm_num
  · rw [h_quad_Ghat]; simp only [e2p]; norm_num
    have hne : Real.sqrt 2 ≠ 0 := by positivity
    field_simp [hne]; rw [hrt2]; norm_num
  · intro v hv1
    rw [h_quad_Ghat]
    have hnorm : v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 + v 3 ^ 2 = 1 := by
      simpa only [Fin.sum_univ_four] using hv1
    have h_gap : 1 / 2 -
        ((1 + eps) * delta ^ 2 * ((v 0 + v 1) ^ 2 / 2) +
         (1 / 8) * ((v 2 + v 3) ^ 2 / 2) +
         (1 / 2) * ((v 2 - v 3) ^ 2 / 2)) =
        (1 / 2 - (1 + eps) * delta ^ 2) * ((v 0 + v 1) ^ 2 / 2) +
        (1 / 2) * ((v 0 - v 1) ^ 2 / 2) +
        (3 / 8) * ((v 2 + v 3) ^ 2 / 2) := by
      have h1 : (v 0 + v 1) ^ 2 / 2 + (v 0 - v 1) ^ 2 / 2 +
          (v 2 + v 3) ^ 2 / 2 + (v 2 - v 3) ^ 2 / 2 = 1 := by linarith
      linarith
    have hge : 0 ≤ (1 / 2 - (1 + eps) * delta ^ 2) * ((v 0 + v 1) ^ 2 / 2) +
        (1 / 2) * ((v 0 - v 1) ^ 2 / 2) +
        (3 / 8) * ((v 2 + v 3) ^ 2 / 2) := by
      nlinarith [sq_nonneg (v 0 + v 1), sq_nonneg (v 0 - v 1), sq_nonneg (v 2 + v 3)]
    refine ⟨by linarith, ⟨?_, ?_⟩⟩
    · intro heq
      have h0 : (1 / 2 - (1 + eps) * delta ^ 2) * ((v 0 + v 1) ^ 2 / 2) +
          (1 / 2) * ((v 0 - v 1) ^ 2 / 2) +
          (3 / 8) * ((v 2 + v 3) ^ 2 / 2) = 0 := by linarith
      have hp1 : v 0 + v 1 = 0 := by
        have : (v 0 + v 1) ^ 2 = 0 := by
          nlinarith [sq_nonneg (v 0 + v 1), sq_nonneg (v 0 - v 1), sq_nonneg (v 2 + v 3)]
        exact sq_eq_zero_iff.mp this
      have hm1 : v 0 - v 1 = 0 := by
        have : (v 0 - v 1) ^ 2 = 0 := by
          nlinarith [sq_nonneg (v 0 + v 1), sq_nonneg (v 0 - v 1), sq_nonneg (v 2 + v 3)]
        exact sq_eq_zero_iff.mp this
      have hp2 : v 2 + v 3 = 0 := by
        have : (v 2 + v 3) ^ 2 = 0 := by
          nlinarith [sq_nonneg (v 0 + v 1), sq_nonneg (v 0 - v 1), sq_nonneg (v 2 + v 3)]
        exact sq_eq_zero_iff.mp this
      have hv0 : v 0 = 0 := by linarith
      have hv1' : v 1 = 0 := by linarith
      refine ⟨hv0, hv1', hp2, ?_⟩
      rw [hv0, hv1'] at hnorm; linarith
    · rintro ⟨hv0, hv1', hp2, _⟩
      have hm1 : v 0 - v 1 = 0 := by linarith
      have hp1 : v 0 + v 1 = 0 := by linarith
      rw [hp1, hm1, hp2] at h_gap
      rw [hp1, hp2]
      linarith

end
end CutValueBreaks
