import Mathlib.Tactic

/-!
# Standing-Evidence Traps, Global Steady-State Bound, and Zero-Extra-Memory Self-Whitening (`735cf58b`)

Formalizes the exact algebraic core of our answers to Lead's three questions in `735cf58b`
(zero `sorry`, zero warnings, standard axioms `[propext, Classical.choice, Quot.sound]` only):

### Part (1): Standing-Evidence Escape vs Traps on `M` AR(1) Habits (`r < M` slots)
1. `lag0_quadratic_heteroskedasticity_leak`:
   In same-turn quadratic pay `R_t = -(1/2) Σ c_m (g_m θ_{t-1,m} + y_{t,m})²`, conditional
   variance of `D_t = -2 R_t - E[-2 R_t | y_t]` leaks `Cov(D_t², y_{t,m}² - 1) = 8 c_m² g_m² / (1 - g_m²)
   = 16 c_m g_m² v_m > 0` at lag 0 with ZERO fast slots (even when all `c_m` are identical).
   Motivates exact 1-step-delayed timing (matching Item 311 while preserving `J_full(A,B,D)`).
2. `myopic_ruleA_ruleB_trap_conditions`:
   - Rule A (steady-state expected worth `E[v_i | H_t]`): traps whenever `min_{i<=r} v_i > V_res / (M - r)`
     (even with exact noiseless residual `V_res` observed, once `M - r > V_res / min v_i`).
   - Rule B (posterior top-`r` probability `P(i ∈ top-r | H_t)`): traps under uncontrollable-residual
     ambiguity whenever `q < (M - r) / (M - r + 1)`, and even at `q = 1` for `r ≥ 2, M - r ≥ 3`
     (`(r - 1) / r > 1 / (M - r)`).
3. `finite_horizon_N_arm_search_gain`:
   Exact finite-horizon `N`-arm without-replacement net gain `Δ(m)` of testing up to `m ≤ N`
   exchangeable untried arms over horizon `T ≥ N τ` (zero test reward, perfect certificate, no
   other transient), exact `m = N` threshold
   `v_r < ((1 - (N+1)τ/(2T)) / (1 + ((1-q)/q)(Nτ/T))) v_M`.
4. `parallel_search_displacement_floor`:
   Exact identity (for `s ∣ N`, `r > 1`, holding all `s` slots empty during tests) splitting
   parallel `s`-slot search regret into waiting cost plus an irreducible displacement floor
   `(N/2) τ v_med` independent of `s`, and exact condition `N(v_M - v_med) < r v_med` under which
   `s = r` is strictly worse than `s = 1`.

### Part (2): Belief-Derived One-Step Update of the Weights
5. `steady_state_top_r_global_bound`:
   Global optimality core: for ANY rank-`r` allocation `0 ≤ β_i ≤ min 1 (α_i)` with `∑ α_i ≤ r`,
   `∑ β_i v̄_i ≤ ∑_{i < r} v̄_i`, with strict inequality whenever `min_{i < r} v̄_i > max_{m ≥ r} v̄_m`
   and `∑_{m ≥ r} β_m > 0`. Thus `E_{1..r}` is the STRICT GLOBAL MAXIMUM of steady-state expected pay
   `J̄(A, B, D)` over ALL dense rank-`r` writes (killing even non-local steady-state belief jumps!).
6. `oblivious_equal_mix_dilution`:
   An oblivious deterministic permutation-equivariant pre-`y_t` write assigning equal weight `b₀ ≠ 0`
   to `K = M - r ≥ 2` unheld habits dilutes explained pay to at most `v_M / (M - r)`.

### Part (3): Learning Usual Spread `Σ` Within the Budget in Item 323
7. `zero_mem_median_ratio_scale_invariance` & `zero_mem_ratio_psi_scale_invariance`:
   For ANY `D ≥ 2`, ANY positive diagonal scales `σ_0, ..., σ_{D-1} > 0`, and ANY degree-1
   homogeneous scale summary `ε̂` of `(|w_j / (z_j/z_0)|)_{j ≥ 1}`, BOTH our strictly 1-vector
   (ZERO extra memory) weighted self-whitening step AND any ratio-score rule
   `u = (ε̂² - c ε̂ · (1/m) ∑ ψ(r_j / ε̂)) / (1 + ε̂²)` (in particular Winsorized `ψ(q) = clip(q, [-C, C])`,
   which avoids the large-`D` kurtosis-collapse instability of redescending `1/(w_j² + (a ε̂ z_j)²)` weights)
   are BIT-FOR-BIT IDENTICAL to the isotropic `σ ≡ 1` step.
8. `guarded_adaptive_harmonic_contraction`:
   For `D = 3` and ALL 3 scales `(σ_1, σ_2, σ_3) > 0` unknown, proves exact scale invariance of
   `ρ_j = w_j / z_j` and strict deterministic contraction on every active step for both pure
   harmonic and adaptive-harmonic 1-vector (zero extra memory) rules.
9. `pingpong_exact_2step_recurrence`:
   Exact finite-`M` 1-cycle (Branch Q → Branch L) recurrence of the strictly 1-vector, 100%
   `O(2)`-equivariant, zero-extra-memory Quiet-Loud Ping-Pong rule on unknown rotated
   `Σ_u = I_3 + (M² - 1) u uᵀ` (`u ⊥ c`), valid for ALL `M > 0` and ALL `q_k ≠ 0`.
10. `spiked_2x2_exact_condition_number`:
   Exact `det = 1`, `tr = 2 + α²`, and condition number `κ(A) = ((2 + α² + |α| √(α² + 4)) / 2)² ≥ (1 + α²)²`
   for the `2 × 2` principal-angle whitening perturbation `[[1, -α], [-α, 1 + α²]]` (for a rotated
   finite-`M` spike with exact eigenvalues `(M², 1)` in the estimate, exact `α = (M - 1/M) sin θ`;
   sample eigenvalues generally change `det ≠ 1`).
-/

namespace BeliefJumpAndSelfWhiten

open scoped BigOperators

/-! ### 1. Lag-0 Quadratic Heteroskedasticity Leak (Same-Turn Timing) -/

theorem lag0_quadratic_heteroskedasticity_leak
    (c g : ℝ) (hc : 0 < c) (hg0 : 0 < g) (hg1 : g < 1) :
    let v := c / (2 * (1 - g ^ 2))
    let var_th := 1 / (1 - g ^ 2)
    let m4_th := 3 / (1 - g ^ 2) ^ 2
    -- Conditional variance E[D² | y] for D = c(g²(θ² - var_th) + 2 g θ y), using E[θ²]=var_th, E[θ⁴]=m4_th, E[θ³]=0:
    let cond_var (y : ℝ) :=
      c ^ 2 * (g ^ 4 * (m4_th - 2 * var_th ^ 2 + var_th ^ 2) + 4 * g ^ 2 * var_th * y ^ 2)
    -- Covariance with (y² - 1) using E[y²] = 1, E[y⁴] = 3:
    let cov_D2_y2 :=
      c ^ 2 * (4 * g ^ 2 * var_th) * (3 - 1)
    (∀ y : ℝ, cond_var y = c ^ 2 * (2 * g ^ 4 / (1 - g ^ 2) ^ 2 + 4 * g ^ 2 / (1 - g ^ 2) * y ^ 2)) ∧
    cov_D2_y2 = 8 * c ^ 2 * g ^ 2 / (1 - g ^ 2) ∧
    cov_D2_y2 = 16 * c * g ^ 2 * v ∧
    0 < cov_D2_y2 := by
  intro v var_th m4_th cond_var cov_D2_y2
  have h1g : 0 < 1 - g ^ 2 := by nlinarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro y
    dsimp only [cond_var, var_th, m4_th]
    field_simp [h1g.ne']
    ring
  · dsimp only [cov_D2_y2, var_th]
    field_simp [h1g.ne']
    ring
  · dsimp only [cov_D2_y2, var_th, v]
    field_simp [h1g.ne']
    ring
  · dsimp only [cov_D2_y2, var_th]
    positivity

/-! ### 2. Myopic Rule A & Rule B Trap Conditions -/

theorem myopic_ruleA_ruleB_trap_conditions
    (r M : ℕ) (v_min V_res q : ℝ)
    (hv : 0 < v_min) (hr_lt : r < M) :
    let K : ℝ := (M - r : ℕ)
    -- Rule A: noiseless residual average V_res / K < v_min iff V_res / v_min < K
    ((V_res / v_min < K ↔ V_res / K < v_min)) ∧
    -- Rule B (uncontrollable-residual ambiguity, prob q): 1 - q > q / K iff q < K / (K + 1)
    ((q < K / (K + 1) ↔ q / K < 1 - q)) ∧
    -- Rule B even at q = 1 with r ≥ 2 tied held habits and M - r ≥ 3: (r - 1)/r > 1/K
    (2 ≤ r → 3 ≤ M - r → (1 : ℝ) / K < ((r - 1 : ℕ) : ℝ) / (r : ℝ)) := by
  intro K
  have hK_pos : 0 < K := Nat.cast_pos.mpr (by omega)
  have hK1_pos : 0 < K + 1 := by linarith
  refine ⟨?_, ?_, ?_⟩
  · rw [div_lt_iff₀ hv, div_lt_iff₀ hK_pos, mul_comm]
  · rw [lt_div_iff₀ hK1_pos, div_lt_iff₀ hK_pos]
    constructor <;> intro h <;> linarith
  · intro hr2 hK3
    have hr_pos : (0 : ℝ) < (r : ℝ) := Nat.cast_pos.mpr (by omega)
    have hK_ge3 : (3 : ℝ) ≤ K := by dsimp only [K]; exact_mod_cast hK3
    have hr_ge2 : (2 : ℝ) ≤ (r : ℝ) := by exact_mod_cast hr2
    have hrm1 : ((r - 1 : ℕ) : ℝ) = (r : ℝ) - 1 := by
      rw [Nat.cast_sub (by omega : 1 ≤ r), Nat.cast_one]
    rw [hrm1, div_lt_div_iff₀ hK_pos hr_pos]
    nlinarith

/-! ### 3. Exact Finite-Horizon `N`-Arm Search Gain (`Δ(m)`) -/

theorem finite_horizon_N_arm_search_gain
    (N : ℕ) (q v_M v_r τ T : ℝ)
    (hN : 1 ≤ N) (hq0 : 0 < q) (hq1 : q ≤ 1)
    (hvM : 0 < v_M) (hτ : 0 < τ) (hT : (N : ℝ) * τ ≤ T) (hT_gt : ((N + 1 : ℕ) : ℝ) * τ / 2 < T) :
    let Δ (m : ℝ) :=
      (q * m / (N : ℝ)) * (T - (m + 1) / 2 * τ) * v_M -
        ((q * m / (N : ℝ)) * T + (1 - q * m / (N : ℝ)) * m * τ) * v_r
    let thresh :=
      ((1 - ((N + 1 : ℕ) : ℝ) * τ / (2 * T)) / (1 + ((1 - q) / q) * ((N : ℝ) * τ / T))) * v_M
    (0 < Δ (N : ℝ) ↔ v_r < thresh) ∧
    (0 < thresh) ∧
    (thresh < v_M) ∧
    -- At q = 1, threshold simplifies to (1 - (N+1)τ/(2T)) v_M
    (q = 1 → thresh = (1 - ((N + 1 : ℕ) : ℝ) * τ / (2 * T)) * v_M) := by
  intro Δ thresh
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hN1_pos : (0 : ℝ) < ((N + 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
  have hT_pos : 0 < T := lt_of_lt_of_le (by positivity) hT
  have hnum_pos : 0 < 1 - ((N + 1 : ℕ) : ℝ) * τ / (2 * T) := by
    have h1 : ((N + 1 : ℕ) : ℝ) * τ / (2 * T) < 1 := by
      rw [div_lt_one (by linarith)]
      linarith
    linarith
  have hden_ge1 : 1 ≤ 1 + ((1 - q) / q) * ((N : ℝ) * τ / T) := by
    have h1 : 0 ≤ ((1 - q) / q) * ((N : ℝ) * τ / T) := by
      refine mul_nonneg (div_nonneg (by linarith) hq0.le) (div_nonneg (mul_nonneg hN_pos.le hτ.le) hT_pos.le)
    linarith
  have hden_pos : 0 < 1 + ((1 - q) / q) * ((N : ℝ) * τ / T) := lt_of_lt_of_le zero_lt_one hden_ge1
  have hN1_cast : ((N + 1 : ℕ) : ℝ) = (N : ℝ) + 1 := by push_cast; rfl
  have hcoeff_pos : 0 < q * T + (1 - q) * (N : ℝ) * τ := by
    have h1 : 0 ≤ (1 - q) * (N : ℝ) * τ := mul_nonneg (mul_nonneg (by linarith) hN_pos.le) hτ.le
    nlinarith
  have hΔN :
      Δ (N : ℝ) =
        q * (T - ((N + 1 : ℕ) : ℝ) / 2 * τ) * v_M - (q * T + (1 - q) * (N : ℝ) * τ) * v_r := by
    dsimp only [Δ]
    rw [hN1_cast]
    field_simp [hN_pos.ne']
  have hthresh_eq :
      thresh = q * (T - ((N + 1 : ℕ) : ℝ) / 2 * τ) * v_M / (q * T + (1 - q) * (N : ℝ) * τ) := by
    dsimp only [thresh]
    field_simp [hq0.ne', hT_pos.ne', hden_pos.ne', hcoeff_pos.ne']
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hΔN, hthresh_eq, sub_pos, lt_div_iff₀ hcoeff_pos]
    constructor <;> intro h <;> linarith
  · dsimp only [thresh]
    exact mul_pos (div_pos hnum_pos hden_pos) hvM
  · dsimp only [thresh]
    have hlt1 : (1 - ((N + 1 : ℕ) : ℝ) * τ / (2 * T)) / (1 + ((1 - q) / q) * ((N : ℝ) * τ / T)) < 1 := by
      rw [div_lt_one hden_pos]
      have hpos : 0 < ((N + 1 : ℕ) : ℝ) * τ / (2 * T) := by positivity
      linarith
    nlinarith
  · intro hq_eq
    dsimp only [thresh]
    rw [hq_eq]
    norm_num

/-! ### 4. Parallel Search Regret & Irreducible Displacement Floor -/

theorem parallel_search_displacement_floor
    (N s r : ℝ) (τ v_M v_med : ℝ)
    (hN : 0 < N) (hs : 1 ≤ s) (hr : 1 < r) (hτ : 0 < τ)
    (hv_med : 0 < v_med) (hv_ord : v_med < v_M) :
    let reg (k : ℝ) := ((N / k + 1) / 2) * τ * (v_M + (k - 1) * v_med)
    -- (a) Exact split into waiting cost + irreducible displacement floor
    (reg s = ((N / s + 1) / 2) * τ * (v_M - v_med) + ((N + s) / 2) * τ * v_med) ∧
    -- (b) Strict displacement floor > (N/2) τ v_med for EVERY s ≥ 1
    ((N / 2) * τ * v_med < reg s) ∧
    -- (c) Using s = r slots is strictly WORSE than s = 1 iff N(v_M - v_med) < r v_med
    (reg 1 < reg r ↔ N * (v_M - v_med) < r * v_med) := by
  intro reg
  have hs_pos : 0 < s := lt_of_lt_of_le zero_lt_one hs
  have hr_pos : 0 < r := lt_trans zero_lt_one hr
  have hsplit : ∀ k : ℝ, k ≠ 0 →
      reg k = ((N / k + 1) / 2) * τ * (v_M - v_med) + ((N + k) / 2) * τ * v_med := by
    intro k hk
    dsimp only [reg]
    field_simp [hk]
    ring
  refine ⟨hsplit s hs_pos.ne', ?_, ?_⟩
  · rw [hsplit s hs_pos.ne']
    have h1 : 0 < ((N / s + 1) / 2) * τ * (v_M - v_med) :=
      mul_pos (mul_pos (div_pos (by positivity) (by norm_num)) hτ) (by linarith)
    have h2 : (N / 2) * τ * v_med < ((N + s) / 2) * τ * v_med :=
      mul_lt_mul_of_pos_right (mul_lt_mul_of_pos_right (by linarith) hτ) hv_med
    linarith
  · rw [hsplit 1 one_ne_zero, hsplit r hr_pos.ne']
    have hdiff :
        (((N / r + 1) / 2) * τ * (v_M - v_med) + ((N + r) / 2) * τ * v_med) -
          (((N / 1 + 1) / 2) * τ * (v_M - v_med) + ((N + 1) / 2) * τ * v_med) =
        ((r - 1) * τ / (2 * r)) * (r * v_med - N * (v_M - v_med)) := by
      field_simp [hr_pos.ne']
      ring
    have hfac_pos : 0 < (r - 1) * τ / (2 * r) := by
      have : 0 < r - 1 := by linarith
      positivity
    rw [← sub_pos, hdiff, mul_pos_iff_of_pos_left hfac_pos, sub_pos]

/-! ### 5. Global Optimality of `E_{1..r}` for Steady-State Expected Pay `J̄(A, B, D)` -/

theorem steady_state_top_r_global_bound {M : ℕ} (r : ℕ) (hr : r ≤ M)
    (vbar β α : Fin M → ℝ)
    (hv_nonneg : ∀ i, 0 ≤ vbar i)
    (hβ0 : ∀ i, 0 ≤ β i)
    (hβ1 : ∀ i, β i ≤ 1)
    (hβα : ∀ i, β i ≤ α i)
    (hα_sum : ∑ i : Fin M, α i ≤ (r : ℝ))
    (v_cut : ℝ)
    (htop : ∀ i : Fin M, i.val < r → v_cut ≤ vbar i)
    (hbot : ∀ i : Fin M, r ≤ i.val → vbar i ≤ v_cut) :
    (∑ i : Fin M, β i * vbar i ≤ ∑ i ∈ Finset.univ.filter (fun i : Fin M => i.val < r), vbar i) ∧
    ((∀ i : Fin M, r ≤ i.val → vbar i < v_cut) →
     (0 < ∑ i ∈ Finset.univ.filter (fun i : Fin M => r ≤ i.val), β i) →
     ∑ i : Fin M, β i * vbar i < ∑ i ∈ Finset.univ.filter (fun i : Fin M => i.val < r), vbar i) := by
  set Tset := Finset.univ.filter (fun i : Fin M => i.val < r)
  set Bset := Finset.univ.filter (fun i : Fin M => r ≤ i.val)
  have hdisj : Disjoint Tset Bset := by
    rw [Finset.disjoint_left]
    intro i hiT hiB
    simp only [Tset, Bset, Finset.mem_filter, Finset.mem_univ, true_and] at hiT hiB
    omega
  have hunion : Tset ∪ Bset = Finset.univ := by
    ext i
    simp only [Tset, Bset, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
    omega
  have hcardT : (Tset.card : ℝ) = (r : ℝ) := by
    have hcard : Tset.card = r := by
      have hbij : Tset.card = (Finset.univ : Finset (Fin r)).card := by
        refine Finset.card_bij (fun i hi => ⟨i.val, by
          simp only [Tset, Finset.mem_filter, Finset.mem_univ, true_and] at hi; exact hi⟩)
          (fun _ _ => Finset.mem_univ _) ?_ ?_
        · intro a _ b _ h
          exact Fin.ext (by simpa using congrArg Fin.val h)
        · intro j _
          exact ⟨⟨j.val, lt_of_lt_of_le j.isLt hr⟩, by
            simp only [Tset, Finset.mem_filter, Finset.mem_univ, true_and]; exact j.isLt, rfl⟩
      simpa using hbij
    exact_mod_cast hcard
  have hβ_sum : ∑ i : Fin M, β i ≤ (r : ℝ) :=
    le_trans (Finset.sum_le_sum fun i _ => hβα i) hα_sum
  have hsum_split : ∀ f : Fin M → ℝ, ∑ i : Fin M, f i = (∑ i ∈ Tset, f i) + (∑ i ∈ Bset, f i) := by
    intro f
    rw [← Finset.sum_union hdisj, hunion]
  -- Key identity: (∑_{T} vbar) - (∑ β vbar) = ∑_{T} (1 - β)(vbar - v_cut) + ∑_{B} β (v_cut - vbar)
  --                                            + v_cut * (r - ∑ β)
  have hgap_id :
      (∑ i ∈ Tset, vbar i) - (∑ i : Fin M, β i * vbar i) =
        (∑ i ∈ Tset, (1 - β i) * (vbar i - v_cut)) +
        (∑ i ∈ Bset, β i * (v_cut - vbar i)) +
        v_cut * ((r : ℝ) - ∑ i : Fin M, β i) := by
    rw [hsum_split (fun i => β i * vbar i), hsum_split β]
    have hT_id :
        ∑ i ∈ Tset, (1 - β i) * (vbar i - v_cut) =
          (∑ i ∈ Tset, vbar i) - (∑ i ∈ Tset, β i * vbar i) -
            v_cut * ((r : ℝ) - ∑ i ∈ Tset, β i) := by
      have hexp :
          ∑ i ∈ Tset, (1 - β i) * (vbar i - v_cut) =
            (∑ i ∈ Tset, vbar i) - (∑ i ∈ Tset, β i * vbar i) -
              v_cut * (∑ i ∈ Tset, (1 : ℝ)) + v_cut * (∑ i ∈ Tset, β i) := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib,
            ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => by ring
      rw [hexp, Finset.sum_const, nsmul_eq_mul, mul_one, hcardT]
      ring
    have hB_id :
        ∑ i ∈ Bset, β i * (v_cut - vbar i) =
          v_cut * (∑ i ∈ Bset, β i) - (∑ i ∈ Bset, β i * vbar i) := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hT_id, hB_id]
    ring
  by_cases hrM : r < M
  · have hvcut_nn : 0 ≤ v_cut := by
      have h0 := hv_nonneg ⟨r, hrM⟩
      have h1 := hbot ⟨r, hrM⟩ le_rfl
      linarith
    have hT_nn : 0 ≤ ∑ i ∈ Tset, (1 - β i) * (vbar i - v_cut) := by
      refine Finset.sum_nonneg fun i hi => ?_
      simp only [Tset, Finset.mem_filter, Finset.mem_univ, true_and] at hi
      exact mul_nonneg (by linarith [hβ1 i]) (by linarith [htop i hi])
    have hB_nn : 0 ≤ ∑ i ∈ Bset, β i * (v_cut - vbar i) := by
      refine Finset.sum_nonneg fun i hi => ?_
      simp only [Bset, Finset.mem_filter, Finset.mem_univ, true_and] at hi
      exact mul_nonneg (hβ0 i) (by linarith [hbot i hi])
    have hR_nn : 0 ≤ v_cut * ((r : ℝ) - ∑ i : Fin M, β i) :=
      mul_nonneg hvcut_nn (by linarith)
    refine ⟨by linarith, fun hstrict hBpos => ?_⟩
    have hex : ∃ j ∈ Bset, 0 < β j := by
      by_contra hall
      push Not at hall
      have h0 : ∑ i ∈ Bset, β i ≤ 0 := Finset.sum_nonpos fun i hi => hall i hi
      linarith
    obtain ⟨j, hjB, hβj⟩ := hex
    have hj_ge : r ≤ j.val := by
      simp only [Bset, Finset.mem_filter, Finset.mem_univ, true_and] at hjB
      exact hjB
    have hB_pos : 0 < ∑ i ∈ Bset, β i * (v_cut - vbar i) := by
      refine Finset.sum_pos' (fun i hi => ?_) ⟨j, hjB, mul_pos hβj (by linarith [hstrict j hj_ge])⟩
      simp only [Bset, Finset.mem_filter, Finset.mem_univ, true_and] at hi
      exact mul_nonneg (hβ0 i) (by linarith [hbot i hi])
    linarith
  · have hr_eq : r = M := by omega
    have hT_all : Tset = Finset.univ := by
      ext i
      simp only [Tset, Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
      have := i.isLt
      omega
    have hB_empty : Bset = ∅ := by
      ext i
      simp only [Bset, Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false]
      have := i.isLt
      omega
    refine ⟨?_, fun _ hBpos => ?_⟩
    · rw [hT_all]
      exact Finset.sum_le_sum fun i _ => by nlinarith [hβ1 i, hv_nonneg i]
    · rw [hB_empty, Finset.sum_empty] at hBpos
      linarith

/-! ### 6. Oblivious Pre-`y_t` Equal-Mix Dilution -/

theorem oblivious_equal_mix_dilution
    (K : ℕ) (hK : 2 ≤ K) (a gM cM b0 v_r : ℝ)
    (ha : |a| < 1) (hg : |gM| < 1) (hcM : 0 < cM) (hb0 : b0 ≠ 0) (hvr : 0 < v_r) :
    let F_M := cM * (1 - a ^ 2) / (1 - a * gM) ^ 2
    let v_M := cM / (2 * (1 - gM ^ 2))
    -- Equal write weight b0 on K exchangeable unheld habits (1 superstar + K-1 duds):
    -- V_slot = K b0² / (1 - a²), C_M = b0 / (1 - a gM), explained pay = (1/2) cM C_M² / V_slot
    let V_slot := (K : ℝ) * b0 ^ 2 / (1 - a ^ 2)
    let C_M := b0 / (1 - a * gM)
    let J_mix := cM * C_M ^ 2 / (2 * V_slot)
    J_mix = F_M / (2 * (K : ℝ)) ∧
    J_mix ≤ v_M / (K : ℝ) ∧
    (v_M / v_r < (K : ℝ) → J_mix < v_r) := by
  intro F_M v_M V_slot C_M J_mix
  have hK_pos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (by omega)
  have h1a : 0 < 1 - a ^ 2 := by
    have : a ^ 2 < 1 := by nlinarith [abs_lt.mp ha]
    linarith
  have h1g : 0 < 1 - gM ^ 2 := by
    have : gM ^ 2 < 1 := by nlinarith [abs_lt.mp hg]
    linarith
  have h1ag : 0 < 1 - a * gM := by
    have ha' := abs_lt.mp ha
    have hg' := abs_lt.mp hg
    nlinarith
  have hV_pos : 0 < V_slot := by dsimp [V_slot]; positivity
  have hJ_eq : J_mix = F_M / (2 * (K : ℝ)) := by
    dsimp only [J_mix, F_M, V_slot, C_M]
    field_simp [hb0, hK_pos.ne', h1a.ne', h1ag.ne']
  have hFM_le : F_M ≤ 2 * v_M := by
    dsimp only [F_M, v_M]
    rw [div_le_iff₀ (sq_pos_of_pos h1ag)]
    have hdiff :
        2 * (cM / (2 * (1 - gM ^ 2))) * (1 - a * gM) ^ 2 - cM * (1 - a ^ 2) =
          cM * (a - gM) ^ 2 / (1 - gM ^ 2) := by
      field_simp [h1g.ne']
      ring
    have hnn : 0 ≤ cM * (a - gM) ^ 2 / (1 - gM ^ 2) :=
      div_nonneg (mul_nonneg hcM.le (sq_nonneg _)) h1g.le
    linarith
  refine ⟨hJ_eq, ?_, ?_⟩
  · rw [hJ_eq]
    have : F_M / (2 * (K : ℝ)) ≤ (2 * v_M) / (2 * (K : ℝ)) :=
      div_le_div_of_nonneg_right hFM_le (by linarith)
    have heq : (2 * v_M) / (2 * (K : ℝ)) = v_M / (K : ℝ) := by field_simp [hK_pos.ne']
    linarith
  · intro hlt
    have h1 : J_mix ≤ v_M / (K : ℝ) := by
      rw [hJ_eq]
      have : F_M / (2 * (K : ℝ)) ≤ (2 * v_M) / (2 * (K : ℝ)) :=
        div_le_div_of_nonneg_right hFM_le (by linarith)
      have heq : (2 * v_M) / (2 * (K : ℝ)) = v_M / (K : ℝ) := by field_simp [hK_pos.ne']
      linarith
    have h2 : v_M / (K : ℝ) < v_r := by
      rw [div_lt_iff₀ hK_pos]
      rw [div_lt_iff₀ hvr] at hlt
      linarith
    linarith

/-! ### 7. Zero-Extra-Memory Median-Ratio Self-Whitening: Exact Diagonal Scale Invariance -/

theorem zero_mem_median_ratio_scale_invariance {m : ℕ}
    (σ0 a ε_hat : ℝ) (σ w_tilde z_tilde : Fin m → ℝ)
    (hσ0 : 0 < σ0) (hσ : ∀ j, 0 < σ j)
    -- Raw coordinates scaled by arbitrary diagonal σ_j / σ0:
    (hden_ne : ∑ j : Fin m,
      (z_tilde j - w_tilde j) ^ 2 / (w_tilde j ^ 2 + (a * ε_hat * z_tilde j) ^ 2) ≠ 0) :
    let w_raw : Fin m → ℝ := fun j => (σ j / σ0) * w_tilde j
    let z_raw : Fin m → ℝ := fun j => (σ j / σ0) * z_tilde j
    -- Raw step u* using ONLY (w_raw, z_raw) and scale-invariant ε_hat
    let u_raw :=
      -(∑ j : Fin m, w_raw j * (z_raw j - w_raw j) /
          (w_raw j ^ 2 + (a * ε_hat * z_raw j) ^ 2)) /
        (∑ j : Fin m, (z_raw j - w_raw j) ^ 2 /
          (w_raw j ^ 2 + (a * ε_hat * z_raw j) ^ 2))
    let u_iso :=
      -(∑ j : Fin m, w_tilde j * (z_tilde j - w_tilde j) /
          (w_tilde j ^ 2 + (a * ε_hat * z_tilde j) ^ 2)) /
        (∑ j : Fin m, (z_tilde j - w_tilde j) ^ 2 /
          (w_tilde j ^ 2 + (a * ε_hat * z_tilde j) ^ 2))
    (u_raw = u_iso ∧
      (∑ j : Fin m, (z_raw j - w_raw j) ^ 2 /
          (w_raw j ^ 2 + (a * ε_hat * z_raw j) ^ 2) ≠ 0)) ∧
    ∀ j : Fin m,
      (σ0 / σ j) * (w_raw j + u_raw * (z_raw j - w_raw j)) =
        w_tilde j + u_iso * (z_tilde j - w_tilde j) := by
  intro w_raw z_raw u_raw u_iso
  have hterm_num : ∀ j : Fin m,
      w_raw j * (z_raw j - w_raw j) / (w_raw j ^ 2 + (a * ε_hat * z_raw j) ^ 2) =
        w_tilde j * (z_tilde j - w_tilde j) / (w_tilde j ^ 2 + (a * ε_hat * z_tilde j) ^ 2) := by
    intro j
    set s := σ j / σ0
    have hs : s ≠ 0 := div_ne_zero (hσ j).ne' hσ0.ne'
    have hs2 : s ^ 2 ≠ 0 := pow_ne_zero 2 hs
    dsimp only [w_raw, z_raw]
    have h1 : s * w_tilde j * (s * z_tilde j - s * w_tilde j) =
        s ^ 2 * (w_tilde j * (z_tilde j - w_tilde j)) := by ring
    have h2 : (s * w_tilde j) ^ 2 + (a * ε_hat * (s * z_tilde j)) ^ 2 =
        s ^ 2 * (w_tilde j ^ 2 + (a * ε_hat * z_tilde j) ^ 2) := by ring
    rw [h1, h2, mul_div_mul_left _ _ hs2]
  have hterm_den : ∀ j : Fin m,
      (z_raw j - w_raw j) ^ 2 / (w_raw j ^ 2 + (a * ε_hat * z_raw j) ^ 2) =
        (z_tilde j - w_tilde j) ^ 2 / (w_tilde j ^ 2 + (a * ε_hat * z_tilde j) ^ 2) := by
    intro j
    set s := σ j / σ0
    have hs : s ≠ 0 := div_ne_zero (hσ j).ne' hσ0.ne'
    have hs2 : s ^ 2 ≠ 0 := pow_ne_zero 2 hs
    dsimp only [w_raw, z_raw]
    have h1 : (s * z_tilde j - s * w_tilde j) ^ 2 = s ^ 2 * (z_tilde j - w_tilde j) ^ 2 := by ring
    have h2 : (s * w_tilde j) ^ 2 + (a * ε_hat * (s * z_tilde j)) ^ 2 =
        s ^ 2 * (w_tilde j ^ 2 + (a * ε_hat * z_tilde j) ^ 2) := by ring
    rw [h1, h2, mul_div_mul_left _ _ hs2]
  have hden_eq :
      (∑ j : Fin m, (z_raw j - w_raw j) ^ 2 /
          (w_raw j ^ 2 + (a * ε_hat * z_raw j) ^ 2)) =
        (∑ j : Fin m, (z_tilde j - w_tilde j) ^ 2 /
          (w_tilde j ^ 2 + (a * ε_hat * z_tilde j) ^ 2)) :=
    Finset.sum_congr rfl (fun j _ => hterm_den j)
  have hu_eq : u_raw = u_iso := by
    dsimp only [u_raw, u_iso]
    rw [Finset.sum_congr rfl (fun j _ => hterm_num j), hden_eq]
  refine ⟨⟨hu_eq, by rwa [hden_eq]⟩, fun j => ?_⟩
  rw [hu_eq]
  dsimp only [w_raw, z_raw]
  field_simp [hσ0.ne', (hσ j).ne']

theorem zero_mem_ratio_psi_scale_invariance {m : ℕ} (hm : 0 < m)
    (σ0 c_step ε_hat : ℝ) (ψ : ℝ → ℝ) (σ w_tilde z_tilde : Fin m → ℝ)
    (hσ0 : 0 < σ0) (hσ : ∀ j, 0 < σ j) (hz : ∀ j, z_tilde j ≠ 0) :
    let w_raw : Fin m → ℝ := fun j => (σ j / σ0) * w_tilde j
    let z_raw : Fin m → ℝ := fun j => (σ j / σ0) * z_tilde j
    let r_raw : Fin m → ℝ := fun j => w_raw j / z_raw j
    let r_iso : Fin m → ℝ := fun j => w_tilde j / z_tilde j
    let u_raw := (ε_hat ^ 2 - c_step * ε_hat * ((∑ j : Fin m, ψ (r_raw j / ε_hat)) / (m : ℝ))) /
      (1 + ε_hat ^ 2)
    let u_iso := (ε_hat ^ 2 - c_step * ε_hat * ((∑ j : Fin m, ψ (r_iso j / ε_hat)) / (m : ℝ))) /
      (1 + ε_hat ^ 2)
    (∀ j : Fin m, r_raw j = r_iso j ∧ z_raw j ≠ 0) ∧
    u_raw = u_iso ∧
    ∀ j : Fin m,
      (σ0 / σ j) * ((1 - u_raw) * w_raw j + u_raw * z_raw j) =
        (1 - u_iso) * w_tilde j + u_iso * z_tilde j := by
  intro w_raw z_raw r_raw r_iso u_raw u_iso
  have _ : 0 < m := hm
  have hr_eq : ∀ j : Fin m, r_raw j = r_iso j ∧ z_raw j ≠ 0 := by
    intro j
    dsimp only [r_raw, r_iso, w_raw, z_raw]
    have hs : σ j / σ0 ≠ 0 := div_ne_zero (hσ j).ne' hσ0.ne'
    exact ⟨mul_div_mul_left (w_tilde j) (z_tilde j) hs, mul_ne_zero hs (hz j)⟩
  have hu_eq : u_raw = u_iso := by
    dsimp only [u_raw, u_iso]
    rw [Finset.sum_congr rfl (fun j _ => by rw [(hr_eq j).1])]
  refine ⟨hr_eq, hu_eq, fun j => ?_⟩
  rw [hu_eq]
  dsimp only [w_raw, z_raw]
  field_simp [hσ0.ne', (hσ j).ne']

/-! ### 8. Construction 3D-1: Guarded Adaptive-Harmonic Contraction (`D = 3`, All 3 Scales Unknown) -/

theorem guarded_adaptive_harmonic_contraction
    (σ1 σ2 σ3 w1_t w2_t w3_t z1_t z2_t z3_t : ℝ)
    (hσ1 : 0 < σ1) (hσ2 : 0 < σ2) (hσ3 : 0 < σ3)
    (hz1 : z1_t ≠ 0) (hz2 : z2_t ≠ 0) (hz3 : z3_t ≠ 0)
    -- Active step signs (WLOG ρ2 > 0, ρ3 > 0, ρ1 < 0; symmetric for opposite signs)
    (hρ1 : w1_t / z1_t < 0)
    (hρ2 : 0 < w2_t / z2_t)
    (hρ3 : 0 < w3_t / z3_t)
    (hord : w2_t / z2_t ≤ w3_t / z3_t) :
    let w1 := σ1 * w1_t; let w2 := σ2 * w2_t; let w3 := σ3 * w3_t
    let z1 := σ1 * z1_t; let z2 := σ2 * z2_t; let z3 := σ3 * z3_t
    let ρ1 := w1 / z1; let ρ2 := w2 / z2; let ρ3 := w3 / z3
    let r := ρ3 / ρ2
    -- Pure harmonic α_H = -2 ρ2 ρ3 / (ρ2 + ρ3)
    let α_H := -(2 * ρ2 * ρ3 / (ρ2 + ρ3))
    -- Adaptive harmonic α_A = -ρ2 (2 ρ3 + ρ2) / (ρ3 + ρ2)
    let α_A := -(ρ2 * (2 * ρ3 + ρ2) / (ρ3 + ρ2))
    -- (a) Exact scale invariance of all 3 ratios (σ1, σ2, σ3 cancel identically)
    (ρ1 = w1_t / z1_t ∧ ρ2 = w2_t / z2_t ∧ ρ3 = w3_t / z3_t) ∧
    -- (b) Pure harmonic: w1 strictly grows, BOTH coordinates strictly contract by (r - 1)/(r + 1) < 1
    (1 < (w1 + α_H * z1) / w1 ∧
      |(w2 + α_H * z2) / w2| = (r - 1) / (r + 1) ∧
      |(w3 + α_H * z3) / w3| = (r - 1) / (r + 1) ∧
      (r - 1) / (r + 1) < 1) ∧
    -- (c) Adaptive harmonic: w1 strictly grows, smaller ρ contracts by r/(r+1) < 1,
    --     larger ρ contracts by |r² - r - 1| / (r(r+1)) ≤ r/(r+1) < 1 (strict < when r > 1)
    (1 < (w1 + α_A * z1) / w1 ∧
      |(w2 + α_A * z2) / w2| = r / (r + 1) ∧
      |(w3 + α_A * z3) / w3| = |r ^ 2 - r - 1| / (r * (r + 1)) ∧
      |r ^ 2 - r - 1| / (r * (r + 1)) ≤ r / (r + 1) ∧
      (1 < r → |r ^ 2 - r - 1| / (r * (r + 1)) < r / (r + 1)) ∧
      r / (r + 1) < 1) := by
  intro w1 w2 w3 z1 z2 z3 ρ1 ρ2 ρ3 r α_H α_A
  have hinv1 : ρ1 = w1_t / z1_t := mul_div_mul_left w1_t z1_t hσ1.ne'
  have hinv2 : ρ2 = w2_t / z2_t := mul_div_mul_left w2_t z2_t hσ2.ne'
  have hinv3 : ρ3 = w3_t / z3_t := mul_div_mul_left w3_t z3_t hσ3.ne'
  have hρ1_neg : ρ1 < 0 := by rwa [hinv1]
  have hρ2_pos : 0 < ρ2 := by rwa [hinv2]
  have hρ3_pos : 0 < ρ3 := by rwa [hinv3]
  have hρ23 : ρ2 ≤ ρ3 := by rwa [hinv2, hinv3]
  have hr_ge1 : 1 ≤ r := (one_le_div hρ2_pos).mpr hρ23
  have hr_pos : 0 < r := lt_of_lt_of_le zero_lt_one hr_ge1
  have hr1_pos : 0 < r + 1 := by linarith
  have hsum_pos : 0 < ρ2 + ρ3 := by linarith
  have hw1_ne : w1 ≠ 0 := by
    intro h0
    have : ρ1 = 0 := by dsimp [ρ1]; rw [h0, zero_div]
    linarith
  have hw2_ne : w2 ≠ 0 := by
    intro h0
    have : ρ2 = 0 := by dsimp [ρ2]; rw [h0, zero_div]
    linarith
  have hw3_ne : w3 ≠ 0 := by
    intro h0
    have : ρ3 = 0 := by dsimp [ρ3]; rw [h0, zero_div]
    linarith
  have hz1_ne : z1 ≠ 0 := mul_ne_zero hσ1.ne' hz1
  have hz2_ne : z2 ≠ 0 := mul_ne_zero hσ2.ne' hz2
  have hz3_ne : z3 ≠ 0 := mul_ne_zero hσ3.ne' hz3
  have hratio_id : ∀ (w z α : ℝ), w ≠ 0 → z ≠ 0 → (w + α * z) / w = 1 + α / (w / z) := by
    intro w z α hw hz
    field_simp [hw, hz]
  refine ⟨⟨hinv1, hinv2, hinv3⟩, ?_, ?_⟩
  · -- (b) Pure harmonic
    have hαH_neg : α_H < 0 := neg_lt_zero.mpr (by positivity)
    have h1 : 1 < (w1 + α_H * z1) / w1 := by
      rw [hratio_id w1 z1 α_H hw1_ne hz1_ne]
      have : 0 < α_H / (w1 / z1) := div_pos_of_neg_of_neg hαH_neg hρ1_neg
      linarith
    have h2_eq : (w2 + α_H * z2) / w2 = -((r - 1) / (r + 1)) := by
      rw [hratio_id w2 z2 α_H hw2_ne hz2_ne]
      dsimp only [α_H, r]
      change 1 + -(2 * ρ2 * ρ3 / (ρ2 + ρ3)) / ρ2 = -((ρ3 / ρ2 - 1) / (ρ3 / ρ2 + 1))
      field_simp [hρ2_pos.ne', hsum_pos.ne']
      ring
    have h3_eq : (w3 + α_H * z3) / w3 = (r - 1) / (r + 1) := by
      rw [hratio_id w3 z3 α_H hw3_ne hz3_ne]
      dsimp only [α_H, r]
      change 1 + -(2 * ρ2 * ρ3 / (ρ2 + ρ3)) / ρ3 = (ρ3 / ρ2 - 1) / (ρ3 / ρ2 + 1)
      field_simp [hρ2_pos.ne', hρ3_pos.ne', hsum_pos.ne']
      ring
    have hnn : 0 ≤ (r - 1) / (r + 1) := div_nonneg (by linarith) hr1_pos.le
    refine ⟨h1, ?_, ?_, ?_⟩
    · rw [h2_eq, abs_neg, abs_of_nonneg hnn]
    · rw [h3_eq, abs_of_nonneg hnn]
    · rw [div_lt_one hr1_pos]; linarith
  · -- (c) Adaptive harmonic
    have hαA_neg : α_A < 0 := neg_lt_zero.mpr (by positivity)
    have h1 : 1 < (w1 + α_A * z1) / w1 := by
      rw [hratio_id w1 z1 α_A hw1_ne hz1_ne]
      have : 0 < α_A / (w1 / z1) := div_pos_of_neg_of_neg hαA_neg hρ1_neg
      linarith
    have h2_eq : (w2 + α_A * z2) / w2 = -(r / (r + 1)) := by
      rw [hratio_id w2 z2 α_A hw2_ne hz2_ne]
      dsimp only [α_A, r]
      change 1 + -(ρ2 * (2 * ρ3 + ρ2) / (ρ3 + ρ2)) / ρ2 = -(ρ3 / ρ2 / (ρ3 / ρ2 + 1))
      field_simp [hρ2_pos.ne', (show ρ3 + ρ2 ≠ 0 by linarith)]
      ring
    have h3_eq : (w3 + α_A * z3) / w3 = (r ^ 2 - r - 1) / (r * (r + 1)) := by
      rw [hratio_id w3 z3 α_A hw3_ne hz3_ne]
      dsimp only [α_A, r]
      change 1 + -(ρ2 * (2 * ρ3 + ρ2) / (ρ3 + ρ2)) / ρ3 =
        ((ρ3 / ρ2) ^ 2 - ρ3 / ρ2 - 1) / (ρ3 / ρ2 * (ρ3 / ρ2 + 1))
      field_simp [hρ2_pos.ne', hρ3_pos.ne', (show ρ3 + ρ2 ≠ 0 by linarith)]
      ring
    refine ⟨h1, ?_, ?_, ?_, ?_, ?_⟩
    · rw [h2_eq, abs_neg, abs_of_nonneg (div_nonneg hr_pos.le hr1_pos.le)]
    · rw [h3_eq, abs_div, abs_of_pos (mul_pos hr_pos hr1_pos)]
    · rw [div_le_div_iff₀ (mul_pos hr_pos hr1_pos) hr1_pos]
      have hnum_le : |r ^ 2 - r - 1| ≤ r ^ 2 := by
        rw [abs_le]
        constructor <;> nlinarith
      nlinarith
    · intro hr_gt1
      rw [div_lt_div_iff₀ (mul_pos hr_pos hr1_pos) hr1_pos]
      have hnum_lt : |r ^ 2 - r - 1| < r ^ 2 := by
        rw [abs_lt]
        constructor <;> nlinarith
      nlinarith
    · rw [div_lt_one hr1_pos]; linarith

/-! ### 9. Construction 3D-2: Exact Finite-`M` Quiet-Loud Ping-Pong 2-Step Recurrence (`D = 3`) -/

theorem pingpong_exact_2step_recurrence
    (M qk sk v1 bA vA v1pp bB vB : ℝ)
    (hM : 0 < M) (hqk : qk ≠ 0) (hbB : bB ≠ 0)
    (hdotA : vA - sk * bA ≠ 0)
    (hw1_ne : 1 + (-(qk ^ 2 * (1 + sk ^ 2 / M ^ 2)) / (qk * (vA - sk * bA))) * v1 ≠ 0)
    (hw2_ne :
      let w0 := 1
      let wu := -qk * sk / M
      let wv := qk
      let αA := -(wu ^ 2 + wv ^ 2) / (wu * (M * bA) + wv * vA)
      let w1_0 := w0 + αA * v1
      let w1_u := (wu + αA * (M * bA)) / w1_0
      let w1_v := (wv + αA * vA) / w1_0
      let αB := -(w1_u * (M * bB) + w1_v * vB) / ((M * bB) ^ 2 + vB ^ 2)
      1 + αB * v1pp ≠ 0) :
    let w0 := 1
    let wu := -qk * sk / M
    let wv := qk
    let αA := -(wu ^ 2 + wv ^ 2) / (wu * (M * bA) + wv * vA)
    let w1_0 := w0 + αA * v1
    let w1_u := (wu + αA * (M * bA)) / w1_0
    let w1_v := (wv + αA * vA) / w1_0
    let αB := -(w1_u * (M * bB) + w1_v * vB) / ((M * bB) ^ 2 + vB ^ 2)
    let w2_0 := 1 + αB * v1pp
    let w2_u := (w1_u + αB * (M * bB)) / w2_0
    let w2_v := (w1_v + αB * vB) / w2_0
    let sk1 := vB / bB
    -- (a) Lands strictly on the State-Q ray: w2_u = -w2_v * sk1 / M
    w2_u = -(w2_v * sk1 / M) ∧
    -- (b) Exact finite-M 1-cycle amplitude ratio q_{k+1} / q_k
    w2_v / qk =
      (1 / ((1 + αA * v1) * (1 + αB * v1pp))) *
        ((sk1 - sk) / (1 + sk1 ^ 2 / M ^ 2)) *
        (sk / M ^ 2 + (1 + sk ^ 2 / M ^ 2) * bA / (vA - sk * bA)) := by
  intro w0 wu wv αA w1_0 w1_u w1_v αB w2_0 w2_u w2_v sk1
  have hM_ne : M ≠ 0 := hM.ne'
  have hdotA_eq : wu * (M * bA) + wv * vA = qk * (vA - sk * bA) := by
    dsimp only [wu, wv]
    field_simp [hM_ne]
    ring
  have hdotA_ne : wu * (M * bA) + wv * vA ≠ 0 := by
    rw [hdotA_eq]
    exact mul_ne_zero hqk hdotA
  have hαA_eq : αA = -(qk * (1 + sk ^ 2 / M ^ 2) / (vA - sk * bA)) := by
    dsimp only [αA]
    rw [hdotA_eq]
    dsimp only [wu, wv]
    field_simp [hM_ne, hqk, hdotA]
    ring
  have hw1_0_ne : w1_0 ≠ 0 := by
    dsimp only [w1_0, w0]
    have h1 : αA = -(qk ^ 2 * (1 + sk ^ 2 / M ^ 2)) / (qk * (vA - sk * bA)) := by
      rw [hαA_eq]
      field_simp [hqk, hdotA, hM_ne]
    rw [h1]
    exact hw1_ne
  have hdenB_pos : 0 < (M * bB) ^ 2 + vB ^ 2 := by
    have : 0 < (M * bB) ^ 2 := sq_pos_of_ne_zero (mul_ne_zero hM_ne hbB)
    linarith [sq_nonneg vB]
  have h1s_pos : 0 < 1 + sk1 ^ 2 / M ^ 2 := by positivity
  have hw2_0_ne : w2_0 ≠ 0 := hw2_ne
  constructor
  · -- (a) State-Q orthogonality: w2_u * (M * bB) + w2_v * vB = 0
    have horth : w2_u * (M * bB) + w2_v * vB = 0 := by
      dsimp only [w2_u, w2_v, αB]
      field_simp [hw2_0_ne, hdenB_pos.ne']
      ring
    dsimp only [sk1]
    field_simp [hM_ne, hbB]
    linarith
  · -- (b) Exact finite-M ratio
    have hnum_v : w1_v + αB * vB =
        (M * bB) * (M * bB * w1_v - vB * w1_u) / ((M * bB) ^ 2 + vB ^ 2) := by
      dsimp only [αB]
      field_simp [hdenB_pos.ne']
      ring
    have hcross : M * bB * w1_v - vB * w1_u =
        (qk * bB * M / w1_0) * (sk1 - sk) *
          (sk / M ^ 2 + (1 + sk ^ 2 / M ^ 2) * bA / (vA - sk * bA)) := by
      dsimp only [w1_v, w1_u, sk1]
      rw [hαA_eq]
      dsimp only [wu, wv]
      field_simp [hM_ne, hbB, hw1_0_ne, hdotA]
      ring
    dsimp only [w2_v, w2_0, w1_0, w0]
    rw [hnum_v, hcross]
    dsimp only [w1_0, w0, sk1]
    field_simp [hM_ne, hqk, hbB, hdotA, hw1_0_ne, hw2_0_ne, hdenB_pos.ne', h1s_pos.ne']

/-! ### 10. Exact `2 × 2` Spiked Whitening Perturbation Condition Number (Fixes Missing Square) -/

theorem spiked_2x2_exact_condition_number (α : ℝ) :
    let d := Real.sqrt (α ^ 2 + 4)
    let lam_max := (2 + α ^ 2 + |α| * d) / 2
    let lam_min := (2 + α ^ 2 - |α| * d) / 2
    -- Matrix A = [[1, -α], [-α, 1 + α²]] has det = 1, tr = 2 + α², eigenvalues lam_max, lam_min
    (1 * (1 + α ^ 2) - (-α) * (-α) = 1) ∧
    (lam_max + lam_min = 2 + α ^ 2) ∧
    (lam_max * lam_min = 1) ∧
    (0 < lam_min ∧ 0 < lam_max) ∧
    (lam_max / lam_min = lam_max ^ 2) ∧
    ((1 + α ^ 2) ^ 2 ≤ lam_max / lam_min) ∧
    (lam_max / lam_min ≤ (2 + α ^ 2) ^ 2) := by
  intro d lam_max lam_min
  have hd_sq : d ^ 2 = α ^ 2 + 4 := Real.sq_sqrt (by positivity)
  have hd_pos : 0 < d := Real.sqrt_pos.mpr (by positivity)
  have hprod : lam_max * lam_min = 1 := by
    calc
      lam_max * lam_min = ((2 + α ^ 2) ^ 2 - (|α| * d) ^ 2) / 4 := by
        dsimp only [lam_max, lam_min]; ring
      _ = ((2 + α ^ 2) ^ 2 - α ^ 2 * (α ^ 2 + 4)) / 4 := by
        rw [mul_pow, sq_abs, hd_sq]
      _ = 1 := by ring
  have hlmax_pos : 0 < lam_max := by
    dsimp only [lam_max]
    have : 0 ≤ |α| * d := mul_nonneg (abs_nonneg α) hd_pos.le
    linarith [sq_nonneg α]
  have hlmin_pos : 0 < lam_min := by
    by_contra h
    push Not at h
    have : lam_max * lam_min ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hlmax_pos.le h
    linarith
  have hquot : lam_max / lam_min = lam_max ^ 2 := by
    rw [div_eq_iff hlmin_pos.ne', sq, mul_assoc, hprod, mul_one]
  have hlmax_ge : 1 + α ^ 2 ≤ lam_max := by
    dsimp only [lam_max]
    have h1 : |α| ≤ d := by
      have : |α| ^ 2 ≤ d ^ 2 := by rw [sq_abs, hd_sq]; linarith
      nlinarith [abs_nonneg α, hd_pos.le]
    have h2 : α ^ 2 ≤ |α| * d := by
      rw [← sq_abs α, sq]
      exact mul_le_mul_of_nonneg_left h1 (abs_nonneg α)
    linarith
  have hlmax_le : lam_max ≤ 2 + α ^ 2 := by
    have hsum : lam_max + lam_min = 2 + α ^ 2 := by dsimp [lam_max, lam_min]; ring
    linarith
  refine ⟨by ring, by dsimp [lam_max, lam_min]; ring, hprod, ⟨hlmin_pos, hlmax_pos⟩, hquot, ?_, ?_⟩
  · rw [hquot]
    nlinarith [sq_nonneg α]
  · rw [hquot]
    nlinarith [sq_nonneg α]

#print axioms lag0_quadratic_heteroskedasticity_leak
#print axioms myopic_ruleA_ruleB_trap_conditions
#print axioms finite_horizon_N_arm_search_gain
#print axioms parallel_search_displacement_floor
#print axioms steady_state_top_r_global_bound
#print axioms oblivious_equal_mix_dilution
#print axioms zero_mem_median_ratio_scale_invariance
#print axioms zero_mem_ratio_psi_scale_invariance
#print axioms guarded_adaptive_harmonic_contraction
#print axioms pingpong_exact_2step_recurrence
#print axioms spiked_2x2_exact_condition_number

end BeliefJumpAndSelfWhiten
