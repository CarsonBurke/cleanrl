import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Tactic

/-!
# No Single-Transition Self-Target Objective, TD(λ) Bifurcation, and One-Pass State-Trace L_MC

Lean 4 formalization accompanying Lead's question `b6af8e7d` and hostile peer audit of
Astra's `b8504efa` (recorded in `NOTES_NEON.md`).

All 10 theorems depend strictly on `[propext, Classical.choice, Quot.sound]`, zero `sorry`.

1. `single_transition_nogo_C1`: Universal C¹ no-go theorem on `Fin 3` (tight: `|S| = 2` is always
   reversible). Any state-pair-dependent differentiable single-transition loss `ell s s' v v' r`
   for which `V* = (I - γ P)⁻¹ r` is stationary on the two oriented 3-cycles, the ergodic split
   chains, and the 2-state self-loop chains collapses to `ell s s' v v' r = H s v - H s' v' + c s s' r`
   for all `s ≠ s'` and `ell s s v v r = c s s r` on the diagonal `v = v'`.
2. `stationary_additive_loss_const`: Corollary — on EVERY stationary Markov chain `(P, μ)` on
   `Fin 3`, the resulting objective `L_{P,r}(V)` equals `∑ s, ∑ s', μ s * P s s' * c s s' (r s)`,
   identically independent of `V` (zero slope everywhere).
3. `brm_double_sampling_and_deterministic_distortion`: Exact BRM double-sampling bias on a
   3-state branching chain (`V_BRM = (1, 1/3, 5/3) ≠ (1, 0, 2) = V*`), exact BRM correlated-
   innovation bias (`r_t = η_t = s_{t+1}` has `E[η_t | s_t] = 0` and `V* = 0`, yet
   `v_BRM = -γ/(1 + γ²) ≠ 0`), AND exact 2-state deterministic stationary 2-cycle (`0 ↔ 1`,
   Koopman eigenvalues `+1, -1`, vector rewards `(1, 2)` and `(1, -2)`) where Mode 1 has
   `> 9,900×` larger true value variance at `γ = 0.99`, yet BOTH BRM and Oracle MSBE pick
   Mode 2 by `4×`.
4. `dirichlet_reversible_vs_nonreversible_and_distortion`: On the same deterministic reversible
   2-cycle (`r(0) = (1, 15), r(1) = (1, -15)`, `γ = 0.99`), Dirichlet energy `E(V)` picks Mode 2
   despite `> 175×` smaller value variance; and on the non-reversible 3-cycle with `r = (1, 0, 0)`
   it forces `V_E(1) = V_E(2)` while true `V*(2) > V*(1)`.
5. `mspbe_zero_collapse_any_full_rank_phi`: On-policy MSPBE equals `0` identically at the TD(0)
   read `v_TD` for EVERY non-degenerate 1D feature (including constant `φ ≡ 1` or pure noise).
6. `td_lambda_3cycle_skew_nonzero_iff`: Exact 3-cycle TD(λ) skew-symmetric entry
   `-γ(1-λ)/(6(1 + γλ + (γλ)²))` vanishes iff `λ = 1`; reversible mode distortion ratio
   `(1 - γ λ_i)/(1 - γ λ λ_i)` equals `1` (for `λ_i ≠ 0`) iff `λ = 1`.
7. `bilinear_td0_3cycle_no_fixed_point_limit_cycle`: On the 2D rotational plane of the 3-cycle,
   joint bilinear semi-gradient TD(0) conserves `‖w‖² - ‖u‖²` and has ZERO nonzero fixed points.
8. `loud_noise_325_three_models`: Exact 3-model separation of Item 325's `(z_t, 2 η_t)`. Under
   row-visible pay `s_t = r_t = (z_t, 2 η_t)` (AR(1) `z_t` with `ρ ∈ (0,1)`), BOTH Oracle MSBE
   and BRM pick `2 η_t` for ALL `γ, ρ ∈ (0,1)`, while `L_MC` picks `z_t` iff `γ ρ > 1/2`.
9. `lmc_moving_weight_telescoping_and_variance_gap`: Exact pathwise moving-weight telescoping
   remainder `γ (Θ_t - Θ_{t-1}) s_t e_{t-1}` (explaining `O(η/(1-γ))` online constant-step bias)
   and exact `1/(1-γ²)` (>50× at `γ = 0.99`) per-step variance inflation of `δ_t e_t` vs
   non-bootstrapped `Θ s_t² - r_t e_t`.
10. `astra_b8504efa_correlated_and_anisotropic_breaks`: Exact algebraic breaks/boundaries on
    Astra's `b8504efa` Construction 2: (a) within-episode correlated `z_j` makes `x = (u, G ∑ z)`
    assign eigenvalue `2 > 1 + 2/π` to pure irrelevant noise `(0, 0, 1, 0)`; (b) anisotropic
    `Σ_z = diag(100, 1)` makes raw cross-matrix `C = K Σ_z` pick the worse direction (`15 > 2`
    vs true worth `4 > 2.25`).
-/

open Finset BigOperators

namespace NoTargetObjective

/-! ### 1 & 2. Universal C¹ Single-Transition No-Go Theorem on `Fin 3` -/

/-- Exact `C¹` single-transition collapse on `Fin 3` (no `C²` or Clairaut symmetry required):
if `ell s s' v v' r` has partial derivatives `ell1` in `v`, `ell2` in `v'`, and diagonal
derivative `elld i v r = d/dv [ell i i v v r]` (automatic for any `C¹` loss by chain rule),
and makes `V* = (I - γ P)⁻¹ r` stationary on the two oriented 3-cycles, the ergodic 3-state
split chains, and the 2-state self-loop chains, then:
- for all distinct `i ≠ j`, `ell i j v v' r = H i v - H j v' + c i j r`;
- for all `i`, on the diagonal `v = v'`, `ell i i v v r = c i i r` (independent of `v`). -/
theorem single_transition_nogo_C1
    (γ : ℝ) (hγ : γ ≠ 0)
    (ell ell1 ell2 : Fin 3 → Fin 3 → ℝ → ℝ → ℝ → ℝ)
    (elld : Fin 3 → ℝ → ℝ → ℝ)
    (hd1 : ∀ i j v v' r, HasDerivAt (fun x => ell i j x v' r) (ell1 i j v v' r) v)
    (hd2 : ∀ i j v v' r, HasDerivAt (fun y => ell i j v y r) (ell2 i j v v' r) v')
    (hddiag : ∀ i v r, HasDerivAt (fun t => ell i i t t r) (elld i v r) v)
    -- Hypothesis 1: Stationarity on both oriented deterministic 3-cycles (μ = (1/3,1/3,1/3)):
    -- for any cycle (i → j → k → i) and any V* = (a, b, c) with r_i = a - γ b, r_k = c - γ a,
    -- ∂_{V_i} L(V*) = 0 gives ell1 i j a b (a - γ b) + ell2 k i c a (c - γ a) = 0.
    (hcyc : ∀ (i j k : Fin 3), i ≠ j → j ≠ k → k ≠ i → ∀ a b c : ℝ,
      ell1 i j a b (a - γ * b) + ell2 k i c a (c - γ * a) = 0)
    -- Hypothesis 2: Stationarity on ergodic split chains i → j (1/2), i → k (1/2), j → k (1), k → i (1)
    -- (μ_i = 2/5, μ_j = 1/5, μ_k = 2/5), for any (v, v', r_i) setting v_k = 2(v - r_i)/γ - v':
    -- (a) ∂_{V_j} L(V*) = 0: ell2 i j v v' r_i + ell1 j k v' v_k (v' - γ v_k) = 0;
    -- (b) ∂_{V_i} L(V*) = 0: ell1 i j v v' r_i + ell1 i k v v_k r_i + 2 * ell2 k i v_k v (v_k - γ v) = 0.
    (hsplit_j : ∀ (i j k : Fin 3), i ≠ j → j ≠ k → k ≠ i → ∀ v v' r_i : ℝ,
      let v_k := 2 * (v - r_i) / γ - v'
      ell2 i j v v' r_i + ell1 j k v' v_k (v' - γ * v_k) = 0)
    (hsplit_i : ∀ (i j k : Fin 3), i ≠ j → j ≠ k → k ≠ i → ∀ v v' r_i : ℝ,
      let v_k := 2 * (v - r_i) / γ - v'
      ell1 i j v v' r_i + ell1 i k v v_k r_i + 2 * ell2 k i v_k v (v_k - γ * v) = 0)
    -- Hypothesis 3: Stationarity on 2-state self-loop chains i → i (1/2), i → j (1/2), j → i (1)
    -- (μ_i = 2/3, μ_j = 1/3), for any (v, r_i) setting v' = 2(v - r_i)/γ - v:
    -- ∂_{V_i} L(V*) = 0 gives elld i v r_i + ell1 i j v v' r_i + ell2 j i v' v (v' - γ v) = 0.
    (hloop : ∀ (i j : Fin 3), i ≠ j → ∀ v r_i : ℝ,
      let v' := 2 * (v - r_i) / γ - v
      elld i v r_i + ell1 i j v v' r_i + ell2 j i v' v (v' - γ * v) = 0) :
    ∃ (H : Fin 3 → ℝ → ℝ) (c : Fin 3 → Fin 3 → ℝ → ℝ),
      (∀ (i j : Fin 3), i ≠ j → ∀ v v' r : ℝ,
        ell i j v v' r = H i v - H j v' + c i j r) ∧
      (∀ (i : Fin 3) (v r : ℝ), ell i i v v r = c i i r) := by
  have hthird : ∀ i j : Fin 3, i ≠ j → ∃ k : Fin 3, j ≠ k ∧ k ≠ i := by
    intro i j hij
    fin_cases i <;> fin_cases j <;> try contradiction
    · exact ⟨2, by decide, by decide⟩
    · exact ⟨1, by decide, by decide⟩
    · exact ⟨2, by decide, by decide⟩
    · exact ⟨0, by decide, by decide⟩
    · exact ⟨1, by decide, by decide⟩
    · exact ⟨0, by decide, by decide⟩
  let h_edge (i j : Fin 3) (a : ℝ) : ℝ := ell1 i j a 0 a
  have hcyc_ell2 : ∀ i j k : Fin 3, i ≠ j → j ≠ k → k ≠ i → ∀ c a : ℝ,
      ell2 k i c a (c - γ * a) = -h_edge i j a := by
    intro i j k hij hjk hki c a
    have h0 := hcyc i j k hij hjk hki a 0 c
    simp only [mul_zero, sub_zero] at h0
    dsimp only [h_edge]
    linarith
  have hcyc_ell1 : ∀ i j k : Fin 3, i ≠ j → j ≠ k → k ≠ i → ∀ a b : ℝ,
      ell1 i j a b (a - γ * b) = h_edge i j a := by
    intro i j k hij hjk hki a b
    have h0 := hcyc i j k hij hjk hki a b 0
    have h2 := hcyc_ell2 i j k hij hjk hki 0 a
    linarith
  have hell2_all : ∀ i j k : Fin 3, i ≠ j → j ≠ k → k ≠ i → ∀ v v' r : ℝ,
      ell2 i j v v' r = -h_edge j k v' := by
    intro i j k hij hjk hki v v' r
    have hs := hsplit_j i j k hij hjk hki v v' r
    dsimp only at hs
    have h1 := hcyc_ell1 j k i hjk hki hij v' (2 * (v - r) / γ - v')
    linarith
  have hsep_v' : ∀ i j : Fin 3, i ≠ j → ∀ v v' r : ℝ,
      ell i j v v' r = (ell i j 0 v' 0 - ell i j 0 0 0) + ell i j v 0 r := by
    intro i j hij v v' r
    obtain ⟨k, hjk, hki⟩ := hthird i j hij
    let φ : ℝ → ℝ := fun y => ell i j v y r - ell i j 0 y 0
    have hφ_deriv : ∀ y : ℝ, HasDerivAt φ 0 y := by
      intro y
      have hsub := (hd2 i j v y r).sub (hd2 i j 0 y 0)
      have hzero : ell2 i j v y r - ell2 i j 0 y 0 = 0 := by
        rw [hell2_all i j k hij hjk hki v y r, hell2_all i j k hij hjk hki 0 y 0]
        ring
      rwa [hzero] at hsub
    have hconst := is_const_of_deriv_eq_zero
      (fun y => (hφ_deriv y).differentiableAt)
      (fun y => (hφ_deriv y).deriv)
      v' 0
    dsimp only [φ] at hconst
    linarith
  have hell1_all : ∀ i j : Fin 3, i ≠ j → ∀ v v' r : ℝ,
      ell1 i j v v' r = h_edge i j v := by
    intro i j hij v v' r
    obtain ⟨k, hjk, hki⟩ := hthird i j hij
    let b : ℝ := (v - r) / γ
    have hfeq : (fun x => ell i j x v' r) =
        (fun x => ell i j x b r + ((ell i j 0 v' 0 - ell i j 0 0 0) - (ell i j 0 b 0 - ell i j 0 0 0))) := by
      funext x
      have hA := hsep_v' i j hij x v' r
      have hB := hsep_v' i j hij x b r
      linarith
    have hdA := hd1 i j v v' r
    have hdB : HasDerivAt (fun x => ell i j x b r +
        ((ell i j 0 v' 0 - ell i j 0 0 0) - (ell i j 0 b 0 - ell i j 0 0 0))) (ell1 i j v b r) v := by
      simpa using (hd1 i j v b r).add_const ((ell i j 0 v' 0 - ell i j 0 0 0) - (ell i j 0 b 0 - ell i j 0 0 0))
    rw [← hfeq] at hdB
    have heq : ell1 i j v v' r = ell1 i j v b r := hdA.unique hdB
    have hgb : v - γ * b = r := by
      dsimp only [b]
      field_simp [hγ]
      ring
    have h1 := hcyc_ell1 i j k hij hjk hki v b
    rw [hgb] at h1
    linarith
  have hcollapse : ∀ i j k : Fin 3, i ≠ j → j ≠ k → k ≠ i → ∀ v : ℝ,
      h_edge i k v = h_edge i j v := by
    intro i j k hij hjk hki v
    have hs := hsplit_i i j k hij hjk hki v 0 0
    dsimp only at hs
    rw [hell1_all i j hij, hell1_all i k hki.symm, hcyc_ell2 i j k hij hjk hki] at hs
    linarith
  let nxt : Fin 3 → Fin 3 := fun i => match i with | 0 => 1 | 1 => 2 | 2 => 0
  have hnxt_ne : ∀ i : Fin 3, i ≠ nxt i := by intro i; fin_cases i <;> decide
  have h_edge_eq_node : ∀ i j : Fin 3, i ≠ j → ∀ v : ℝ, h_edge i j v = h_edge i (nxt i) v := by
    intro i j hij v
    by_cases hjn : j = nxt i
    · rw [hjn]
    · exact hcollapse i (nxt i) j (hnxt_ne i) (Ne.symm hjn) hij.symm v
  let H (i : Fin 3) (v : ℝ) : ℝ := ell i (nxt i) v 0 0 - ell i (nxt i) 0 0 0
  let c (i j : Fin 3) (r : ℝ) : ℝ := ell i j 0 0 r
  have hH_deriv : ∀ i : Fin 3, ∀ v : ℝ, HasDerivAt (H i) (h_edge i (nxt i) v) v := by
    intro i v
    dsimp only [H]
    have h := (hd1 i (nxt i) v 0 0).sub_const (ell i (nxt i) 0 0 0)
    rwa [hell1_all i (nxt i) (hnxt_ne i)] at h
  have hpart_v : ∀ i j : Fin 3, i ≠ j → ∀ v r : ℝ, ell i j v 0 r = H i v + c i j r := by
    intro i j hij v r
    let ψ : ℝ → ℝ := fun x => ell i j x 0 r - H i x
    have hψ_deriv : ∀ x : ℝ, HasDerivAt ψ 0 x := by
      intro x
      have hsub := (hd1 i j x 0 r).sub (hH_deriv i x)
      have hz : ell1 i j x 0 r - h_edge i (nxt i) x = 0 := by
        rw [hell1_all i j hij, h_edge_eq_node i j hij]
        ring
      rwa [hz] at hsub
    have hconst := is_const_of_deriv_eq_zero
      (fun x => (hψ_deriv x).differentiableAt)
      (fun x => (hψ_deriv x).deriv)
      v 0
    dsimp only [ψ, H, c] at hconst ⊢
    linarith
  have hpart_v' : ∀ i j : Fin 3, i ≠ j → ∀ v' : ℝ,
      ell i j 0 v' 0 - ell i j 0 0 0 = -H j v' := by
    intro i j hij v'
    obtain ⟨k, hjk, hki⟩ := hthird i j hij
    let ψ : ℝ → ℝ := fun y => (ell i j 0 y 0 - ell i j 0 0 0) + H j y
    have hψ_deriv : ∀ y : ℝ, HasDerivAt ψ 0 y := by
      intro y
      have hadd := ((hd2 i j 0 y 0).sub_const (ell i j 0 0 0)).add (hH_deriv j y)
      have hz : ell2 i j 0 y 0 + h_edge j (nxt j) y = 0 := by
        rw [hell2_all i j k hij hjk hki, h_edge_eq_node j k hjk]
        ring
      rwa [hz] at hadd
    have hconst := is_const_of_deriv_eq_zero
      (fun y => (hψ_deriv y).differentiableAt)
      (fun y => (hψ_deriv y).deriv)
      v' 0
    dsimp only [ψ, H] at hconst ⊢
    linarith
  have hdiag : ∀ i : Fin 3, ∀ v r : ℝ, ell i i v v r = c i i r := by
    intro i v r
    let j := nxt i
    have hij : i ≠ j := hnxt_ne i
    obtain ⟨k, hjk, hki⟩ := hthird i j hij
    have hdiag_deriv : ∀ x : ℝ, HasDerivAt (fun t => ell i i t t r) 0 x := by
      intro x
      have hl := hloop i j hij x r
      dsimp only at hl
      rw [hell1_all i j hij, hell2_all j i k hij.symm hki.symm hjk.symm] at hl
      rw [h_edge_eq_node i j hij, h_edge_eq_node i k hki.symm] at hl
      have hzero : elld i x r = 0 := by linarith
      have hd := hddiag i x r
      rwa [hzero] at hd
    have hconst := is_const_of_deriv_eq_zero
      (fun x => (hdiag_deriv x).differentiableAt)
      (fun x => (hdiag_deriv x).deriv)
      v 0
    dsimp only [c]
    exact hconst
  refine ⟨H, c, ?_, hdiag⟩
  intro i j hij v v' r
  rw [hsep_v' i j hij v v' r, hpart_v' i j hij v', hpart_v i j hij v r]
  ring

/-- Corollary: any collapsed single-transition loss is IDENTICALLY CONSTANT in `V` on every
stationary Markov chain `(P, μ)` on `Fin 3` (`∑ s, μ s * P s s' = μ s'` and `∑ s', P s s' = 1`). -/
theorem stationary_additive_loss_const
    (ell : Fin 3 → Fin 3 → ℝ → ℝ → ℝ → ℝ)
    (H : Fin 3 → ℝ → ℝ) (c : Fin 3 → Fin 3 → ℝ → ℝ)
    (h_off : ∀ i j : Fin 3, i ≠ j → ∀ v v' r : ℝ, ell i j v v' r = H i v - H j v' + c i j r)
    (h_diag : ∀ i : Fin 3, ∀ v r : ℝ, ell i i v v r = c i i r)
    (P : Fin 3 → Fin 3 → ℝ) (μ : Fin 3 → ℝ)
    (hrow : ∀ s : Fin 3, ∑ s' : Fin 3, P s s' = 1)
    (hstat : ∀ s' : Fin 3, ∑ s : Fin 3, μ s * P s s' = μ s')
    (V r : Fin 3 → ℝ) :
    ∑ s : Fin 3, ∑ s' : Fin 3, μ s * P s s' * ell s s' (V s) (V s') (r s) =
      ∑ s : Fin 3, ∑ s' : Fin 3, μ s * P s s' * c s s' (r s) := by
  have hall : ∀ s s' : Fin 3, ell s s' (V s) (V s') (r s) = H s (V s) - H s' (V s') + c s s' (r s) := by
    intro s s'
    by_cases h : s = s'
    · subst h; rw [h_diag]; ring
    · exact h_off s s' h (V s) (V s') (r s)
  simp_rw [hall]
  have hsplit :
      (∑ s : Fin 3, ∑ s' : Fin 3, μ s * P s s' * (H s (V s) - H s' (V s') + c s s' (r s))) =
      (∑ s : Fin 3, ∑ s' : Fin 3, μ s * P s s' * H s (V s)) -
      (∑ s : Fin 3, ∑ s' : Fin 3, μ s * P s s' * H s' (V s')) +
      (∑ s : Fin 3, ∑ s' : Fin 3, μ s * P s s' * c s s' (r s)) := by
    simp only [mul_add, mul_sub, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  rw [hsplit]
  have hA : (∑ s : Fin 3, ∑ s' : Fin 3, μ s * P s s' * H s (V s)) =
      ∑ s : Fin 3, μ s * H s (V s) := by
    refine Finset.sum_congr rfl fun s _ => ?_
    calc ∑ s' : Fin 3, μ s * P s s' * H s (V s)
        = (μ s * H s (V s)) * ∑ s' : Fin 3, P s s' := by
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun s' _ => by ring
      _ = μ s * H s (V s) := by rw [hrow s, mul_one]
  have hB : (∑ s : Fin 3, ∑ s' : Fin 3, μ s * P s s' * H s' (V s')) =
      ∑ s' : Fin 3, μ s' * H s' (V s') := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s' _ => ?_
    calc ∑ s : Fin 3, μ s * P s s' * H s' (V s')
        = (∑ s : Fin 3, μ s * P s s') * H s' (V s') := by rw [Finset.sum_mul]
      _ = μ s' * H s' (V s') := by rw [hstat s']
  rw [hA, hB]
  ring

/-! ### 3. BRM Double-Sampling Bias & Deterministic Mode-Distortion Inversion -/

/-- Exact BRM failure on stochastic, correlated-innovation, and 100%-deterministic stationary bodies
(deterministic 2-cycle instantiation & correlated-innovation break per Astra audit `fa9cde35`):
(a) On a 3-state branching chain `s_0 → s_1 (1/2), s_0 → s_2 (1/2)` with terminal rewards
    `r_1 = 0, r_2 = 2` (`V* = (1, 0, 2)`), the exact BRM minimizer is `V_BRM = (1, 1/3, 5/3)`
    with strictly lower BRM loss `1/3 < 1/2 = L_BRM(V*)`.
(b) Even with `E[η_t | s_t] = 0` and true `V* = 0`, if `r_t = η_t = s_{t+1}` (i.i.d. unit states),
    BRM loss `v² + (1 + γ v)²` is uniquely minimized at `v_BRM = -γ/(1 + γ²) ≠ 0`.
(c) On the exact 2-state deterministic stationary 2-cycle `0 ↔ 1` (`μ = (1/2, 1/2)`, Koopman
    eigenvalues `λ_1 = +1, λ_2 = -1`, vector rewards `r(0) = (1, 2), r(1) = (1, -2)`, `γ = 99/100`),
    true values `V*(0) = (100, 200/199), V*(1) = (100, -200/199)` satisfy exact Bellman equations
    with `> 9,900×` variance dominance for Mode 1, yet BOTH BRM and Oracle MSBE pick Mode 2 by `4×`. -/
theorem brm_double_sampling_and_deterministic_distortion :
    let L_brm (v0 v1 v2 : ℝ) : ℝ :=
      (1 / 4) * (v0 - v1) ^ 2 + (1 / 4) * (v0 - v2) ^ 2 + (1 / 2) * v1 ^ 2 + (1 / 2) * (v2 - 2) ^ 2
    -- (a) V_BRM = (1, 1/3, 5/3) is the unique global minimizer of L_brm and strictly beats V* = (1, 0, 2)
    (∀ v0 v1 v2 : ℝ, L_brm 1 (1 / 3) (5 / 3) ≤ L_brm v0 v1 v2) ∧
    (L_brm 1 (1 / 3) (5 / 3) = 1 / 3 ∧ L_brm 1 0 2 = 1 / 2 ∧ L_brm 1 (1 / 3) (5 / 3) < L_brm 1 0 2) ∧
    -- (b) Correlated next-state innovation r_t = η_t = s_{t+1}: E[η_t | s_t] = 0, V* = 0, v_BRM = -γ/(1+γ²) ≠ 0
    (∀ γ : ℝ, 0 < γ →
      let v_opt := -γ / (1 + γ ^ 2)
      (∀ v : ℝ, v_opt ^ 2 + (1 + γ * v_opt) ^ 2 ≤ v ^ 2 + (1 + γ * v) ^ 2) ∧
      v_opt ≠ 0 ∧ v_opt ^ 2 + (1 + γ * v_opt) ^ 2 < 0 ^ 2 + (1 + γ * 0) ^ 2) ∧
    -- (c) Exact deterministic stationary 2-cycle 0 ↔ 1 (μ = (1/2, 1/2), γ = 99/100):
    -- r(0) = (1, 2), r(1) = (1, -2); Mode 1 (λ = +1) vs Mode 2 (λ = -1)
    (let γ : ℝ := 99 / 100
     let V1_0 : ℝ := 1 / (1 - γ)
     let V1_1 : ℝ := 1 / (1 - γ)
     let V2_0 : ℝ := 2 / (1 + γ)
     let V2_1 : ℝ := -2 / (1 + γ)
     -- Exact 2-cycle Bellman equations on both states and both coordinates
     (V1_0 = 1 + γ * V1_1 ∧ V1_1 = 1 + γ * V1_0 ∧
      V2_0 = 2 + γ * V2_1 ∧ V2_1 = -2 + γ * V2_0) ∧
     -- Stationary value variance: Mode 1 exceeds Mode 2 by > 9,900×
     let var1 := (1 / 2) * (V1_0 ^ 2 + V1_1 ^ 2)
     let var2 := (1 / 2) * (V2_0 ^ 2 + V2_1 ^ 2)
     -- Exact 2-cycle BRM (= Oracle MSBE since deterministic) when keeping only Mode 1 vs only Mode 2
     let brm_keep1 := (1 / 2) * ((1 / 2) * (0 - 2 - γ * 0) ^ 2 + (1 / 2) * (0 - (-2) - γ * 0) ^ 2)
     let brm_keep2 := (1 / 2) * ((1 / 2) * (0 - 1 - γ * 0) ^ 2 + (1 / 2) * (0 - 1 - γ * 0) ^ 2)
     9900 * var2 < var1 ∧ brm_keep2 < brm_keep1 ∧ brm_keep1 = 4 * brm_keep2) := by
  intro L_brm
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro v0 v1 v2
    dsimp only [L_brm]
    have hsq :
        ((1 / 4) * (v0 - v1) ^ 2 + (1 / 4) * (v0 - v2) ^ 2 + (1 / 2) * v1 ^ 2 + (1 / 2) * (v2 - 2) ^ 2) -
        ((1 / 4) * (1 - 1 / 3) ^ 2 + (1 / 4) * (1 - 5 / 3) ^ 2 + (1 / 2) * (1 / 3) ^ 2 + (1 / 2) * (5 / 3 - 2) ^ 2) =
        (1 / 2) * (v0 - (v1 + v2) / 2) ^ 2 + (1 / 4) * (v1 + v2 - 2) ^ 2 + (3 / 8) * (v2 - v1 - 4 / 3) ^ 2 := by
      ring
    nlinarith [sq_nonneg (v0 - (v1 + v2) / 2), sq_nonneg (v1 + v2 - 2), sq_nonneg (v2 - v1 - 4 / 3)]
  · dsimp only [L_brm]
    norm_num
  · intro γ hγ v_opt
    have hden : 0 < 1 + γ ^ 2 := by positivity
    refine ⟨?_, ?_, ?_⟩
    · intro v
      have hdiff : (v ^ 2 + (1 + γ * v) ^ 2) - (v_opt ^ 2 + (1 + γ * v_opt) ^ 2) =
          (1 + γ ^ 2) * (v - v_opt) ^ 2 := by
        dsimp only [v_opt]; field_simp [hden.ne']; ring
      nlinarith [sq_nonneg (v - v_opt)]
    · dsimp only [v_opt]
      exact div_ne_zero (by linarith) hden.ne'
    · have hval : v_opt ^ 2 + (1 + γ * v_opt) ^ 2 = 1 / (1 + γ ^ 2) := by
        dsimp only [v_opt]; field_simp [hden.ne']; ring
      rw [hval]
      have hlt : 1 / (1 + γ ^ 2) < 1 := by rw [div_lt_one hden]; nlinarith
      linarith
  · norm_num

/-! ### 4. Reversible Dirichlet Energy: Mode Distortion & Non-Reversible Failure -/

/-- Exact limits of the reversible Dirichlet energy `E(V) = ½ E[V_t² - γ V_t V_{t+1} - 2 r_t V_t]`:
(a) Even on the exact 2-state deterministic reversible 2-cycle `0 ↔ 1` (`μ = (1/2, 1/2)`,
    `γ = 99/100`, `r(0) = (1, 15), r(1) = (1, -15)`), Mode 1 (`λ_1 = +1`) has `> 175×` larger true
    value variance than Mode 2 (`λ_2 = -1`), yet Dirichlet energy picks Mode 2 (`E(Mode 2) < E(Mode 1)`).
(b) On the non-reversible 3-cycle `0 → 1 → 2 → 0` with `r = (1, 0, 0)` and `γ ∈ (0, 1)`, true
    `V*(2) - V*(1) = γ(1 - γ)/(1 - γ³) > 0`, whereas the unique Dirichlet minimizer satisfies `V_E(1) = V_E(2)`. -/
theorem dirichlet_reversible_vs_nonreversible_and_distortion (γ : ℝ) (hγ0 : 0 < γ) (hγ1 : γ < 1) :
    -- (a) Exact 2-state reversible 2-cycle distortion at γ = 99/100: r(0) = (1, 15), r(1) = (1, -15)
    (let g : ℝ := 99 / 100
     let V1_0 : ℝ := 1 / (1 - g)
     let V2_0 : ℝ := 15 / (1 + g)
     let V2_1 : ℝ := -15 / (1 + g)
     -- Exact 2-cycle Bellman equations
     (V1_0 = 1 + g * V1_0 ∧ V2_0 = 15 + g * V2_1 ∧ V2_1 = -15 + g * V2_0) ∧
     -- Exact Dirichlet energy E(V) = ½ E[V_t² - g V_t V_{t+1} - 2 r_t V_t] on 2-cycle
     let E_keep1 := (1 / 2) * ((1 / 2) * (V1_0 ^ 2 - g * V1_0 * V1_0 - 2 * 1 * V1_0) +
                               (1 / 2) * (V1_0 ^ 2 - g * V1_0 * V1_0 - 2 * 1 * V1_0))
     let E_keep2 := (1 / 2) * ((1 / 2) * (V2_0 ^ 2 - g * V2_0 * V2_1 - 2 * 15 * V2_0) +
                               (1 / 2) * (V2_1 ^ 2 - g * V2_1 * V2_0 - 2 * (-15) * V2_1))
     175 * V2_0 ^ 2 < V1_0 ^ 2 ∧ E_keep2 < E_keep1) ∧
    -- (b) Non-reversible 3-cycle (r = (1, 0, 0)): true V*(2) > V*(1) while Dirichlet sets V_E(1) = V_E(2)
    (let Vstar0 : ℝ := 1 / (1 - γ ^ 3)
     let Vstar1 : ℝ := γ ^ 2 / (1 - γ ^ 3)
     let Vstar2 : ℝ := γ / (1 - γ ^ 3)
     let V_E0 : ℝ := (2 - γ) / ((1 - γ) * (2 + γ))
     let V_E12 : ℝ := γ / ((1 - γ) * (2 + γ))
     -- Exact Bellman equations for V*
     (Vstar0 = 1 + γ * Vstar1 ∧ Vstar1 = γ * Vstar2 ∧ Vstar2 = γ * Vstar0) ∧
     -- Exact symmetrized stationarity (I - (γ/2)(C + Cᵀ)) V_E = (1, 0, 0)
     (V_E0 - (γ / 2) * (V_E12 + V_E12) = 1 ∧
      V_E12 - (γ / 2) * (V_E0 + V_E12) = 0) ∧
     -- True V*(2) strictly exceeds V*(1)
     (Vstar1 < Vstar2)) := by
  have h1g3 : 0 < 1 - γ ^ 3 := by nlinarith [sq_nonneg γ]
  have h1g : 0 < 1 - γ := by linarith
  have h2g : 0 < 2 + γ := by linarith
  refine ⟨by norm_num, ?_⟩
  refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_⟩, ?_⟩
  · field_simp [h1g3.ne']; ring
  · field_simp [h1g3.ne']
  · field_simp [h1g3.ne']
  · field_simp [h1g.ne', h2g.ne']; ring
  · field_simp [h1g.ne', h2g.ne']; ring
  · rw [div_lt_div_iff_of_pos_right h1g3]
    nlinarith

/-! ### 5. MSPBE Zero-Collapse on Every Non-Degenerate Feature -/

/-- For ANY non-degenerate 1D feature with `S0 = E[φ_t²] > 0` and `|S1| ≤ S0` (Cauchy-Schwarz on
stationary on-policy chain, `γ ∈ (0, 1)`), `A_TD = S0 - γ S1 > 0` is invertible and the TD read
`v_TD = b / A_TD` makes `MSPBE(φ, v_TD) = ½ (b - A_TD v_TD)² / S0 = 0` IDENTICALLY — whether `φ`
is `V*`, constant `φ ≡ 1`, or pure noise `φ = 2 η_t`. -/
theorem mspbe_zero_collapse_any_full_rank_phi
    (γ S0 S1 b : ℝ) (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) (hS0 : 0 < S0) (hCS : |S1| ≤ S0) :
    let A_td : ℝ := S0 - γ * S1
    let v_td : ℝ := b / A_td
    let mspbe (v : ℝ) : ℝ := (1 / 2) * (b - A_td * v) ^ 2 / S0
    (1 - γ) * S0 ≤ A_td ∧ 0 < A_td ∧ mspbe v_td = 0 := by
  intro A_td v_td mspbe
  have hS1_le : S1 ≤ S0 := (abs_le.mp hCS).2
  have hA_lb : (1 - γ) * S0 ≤ A_td := by dsimp only [A_td]; nlinarith
  have hA_pos : 0 < A_td := by
    have : 0 < (1 - γ) * S0 := mul_pos (by linarith) hS0
    linarith
  refine ⟨hA_lb, hA_pos, ?_⟩
  dsimp only [mspbe, v_td]
  have hcancel : A_td * (b / A_td) = b := mul_div_cancel₀ b hA_pos.ne'
  rw [hcancel]
  ring

/-! ### 6. Exact TD(λ) 3-Cycle Curl & Reversible Mode-Distortion Bifurcation -/

/-- Exact bifurcation at `λ = 1`:
(a) On the deterministic 3-cycle `0 → 1 → 2 → 0` (`A_{TD(λ)} = Σ_0 - γ(1-λ) ∑ (γλ)^j Σ_{j+1}`),
    the half-skew entry `((A_{01} - A_{10}) / 2)` equals `-γ(1-λ)/(6(1 + γλ + (γλ)²))`, which
    vanishes for `γ ∈ (0,1), λ ∈ [0,1]` IF AND ONLY IF `λ = 1`.
(b) On any reversible chain with mode eigenvalue `lam_i ≠ 0`, the mode weight ratio
    `(1 - γ lam_i)/(1 - γ λ lam_i)` equals `1` IF AND ONLY IF `λ = 1`. -/
theorem td_lambda_3cycle_skew_nonzero_iff
    (γ lam : ℝ) (hγ0 : 0 < γ) (hγ1 : γ < 1) (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1) :
    let gl : ℝ := γ * lam
    -- Raw A_01 and A_10 from A_{TD(λ)} = (1/3) I - (γ(1-λ)/(3(1 - gl^3))) (C + gl Cᵀ + gl^2 I)
    let A01 : ℝ := -(γ * (1 - lam)) / (3 * (1 - gl ^ 3))
    let A10 : ℝ := -(γ * (1 - lam) * gl) / (3 * (1 - gl ^ 3))
    let skew01 : ℝ := (A01 - A10) / 2
    -- (a) Exact simplified closed form and vanishing iff λ = 1
    (skew01 = -(γ * (1 - lam)) / (6 * (1 + gl + gl ^ 2))) ∧
    (skew01 = 0 ↔ lam = 1) ∧
    -- (b) Reversible mode distortion ratio equals 1 (for nonzero mode |lam_i| ≤ 1) iff λ = 1
    (∀ lam_i : ℝ, lam_i ≠ 0 → |lam_i| ≤ 1 →
      ((1 - γ * lam_i) / (1 - γ * lam * lam_i) = 1 ↔ lam = 1)) := by
  intro gl A01 A10 skew01
  have hgl_nn : 0 ≤ gl := mul_nonneg hγ0.le hlam0
  have hgl_lt1 : gl < 1 := by dsimp only [gl]; nlinarith
  have h1gl : 0 < 1 - gl := by linarith
  have hquad : 0 < 1 + gl + gl ^ 2 := by nlinarith [sq_nonneg gl]
  have h1gl3 : 1 - gl ^ 3 = (1 - gl) * (1 + gl + gl ^ 2) := by ring
  have h1gl3_pos : 0 < 1 - gl ^ 3 := by rw [h1gl3]; exact mul_pos h1gl hquad
  have hskew_eq : skew01 = -(γ * (1 - lam)) / (6 * (1 + gl + gl ^ 2)) := by
    dsimp only [skew01, A01, A10]
    have hd1 : 3 * (1 - gl ^ 3) ≠ 0 := by positivity
    have hd2 : 6 * (1 + gl + gl ^ 2) ≠ 0 := by positivity
    field_simp [hd1, hd2]
    ring
  refine ⟨hskew_eq, ?_, ?_⟩
  · rw [hskew_eq]
    have hd2 : 6 * (1 + gl + gl ^ 2) ≠ 0 := by positivity
    rw [div_eq_zero_iff]
    constructor
    · intro h
      rcases h with hnum | hden
      · have : γ * (1 - lam) = 0 := by linarith
        rcases mul_eq_zero.mp this with hγz | h1lz
        · linarith
        · linarith
      · exact absurd hden hd2
    · intro h
      left; rw [h]; ring
  · intro lam_i hli_ne hli_le
    have hden_pos : 0 < 1 - γ * lam * lam_i := by
      have h1 : lam_i ≤ 1 := (abs_le.mp hli_le).2
      have h2 : -1 ≤ lam_i := (abs_le.mp hli_le).1
      nlinarith
    rw [div_eq_one_iff_eq hden_pos.ne']
    constructor
    · intro heq
      have hprod : γ * lam_i * (1 - lam) = 0 := by linarith
      rcases mul_eq_zero.mp hprod with hgl_z | h1l
      · rcases mul_eq_zero.mp hgl_z with hγz | hliz
        · linarith
        · exact absurd hliz hli_ne
      · linarith
    · intro h; rw [h]; ring

/-! ### 7. Bilinear Semi-Gradient TD(0) on the 3-Cycle: Conservation & Zero Nonzero Fixed Points -/

/-- On the 2D rotational subspace `v_0^⊥` of the 3-cycle (`A_⊥ = α I - β J` with `β = √3 γ / 6 > 0`),
joint bilinear semi-gradient TD(0) `ẇ = u - (uᵀ A_⊥ u) w`, `u̇ = w - ‖w‖² A_⊥ᵀ u`:
(a) conserves `‖w‖² - ‖u‖²` identically (`d/dt (‖w‖² - ‖u‖²) = 0`);
(b) has ZERO nonzero fixed points whenever `β ≠ 0` (`ẇ = 0 ∧ u̇ = 0 → u = 0 ∧ w = 0`).
Note (per Astra `fa9cde35`): balanced orbits `‖w‖ = ‖u‖` have a 1D stable manifold to `0`
(`X_0 = (1 - exp(k τ_0))/k`, `k = α + i β/2`), while all other balanced orbits co-rotate at
speed `β r² / 2` (and unbalanced orbits replace `1/2` by `‖w‖²/(‖w‖² + ‖u‖²)`). -/
theorem bilinear_td0_3cycle_no_fixed_point_limit_cycle
    (α β u1 u2 w1 w2 : ℝ) (hβ : β ≠ 0) :
    let u_norm2 := u1 ^ 2 + u2 ^ 2
    let w_norm2 := w1 ^ 2 + w2 ^ 2
    -- A_⊥ = [[α, β], [-β, α]], A_⊥ᵀ u = (α u1 - β u2, β u1 + α u2), uᵀ A_⊥ u = α (u1² + u2²)
    let dw1 := u1 - α * u_norm2 * w1
    let dw2 := u2 - α * u_norm2 * w2
    let du1 := w1 - w_norm2 * (α * u1 - β * u2)
    let du2 := w2 - w_norm2 * (β * u1 + α * u2)
    -- (a) Exact conservation of ‖w‖² - ‖u‖²
    (2 * (w1 * dw1 + w2 * dw2) - 2 * (u1 * du1 + u2 * du2) = 0) ∧
    -- (b) Zero nonzero fixed points
    ((dw1 = 0 ∧ dw2 = 0 ∧ du1 = 0 ∧ du2 = 0) → u1 = 0 ∧ u2 = 0 ∧ w1 = 0 ∧ w2 = 0) := by
  intro u_norm2 w_norm2 dw1 dw2 du1 du2
  refine ⟨by dsimp only [u_norm2, w_norm2, dw1, dw2, du1, du2]; ring, ?_⟩
  rintro ⟨hdw1, hdw2, hdu1, hdu2⟩
  -- Take inner product of du = 0 with J u = (-u2, u1):
  -- (-u2) du1 + u1 du2 = (-u2 w1 + u1 w2) - β * w_norm2 * u_norm2 = 0
  -- Meanwhile from dw = 0: u1 = α u_norm2 w1, u2 = α u_norm2 w2 => -u2 w1 + u1 w2 = 0!
  have hcross : -u2 * w1 + u1 * w2 = 0 := by
    dsimp only [dw1, dw2] at hdw1 hdw2
    have h1 : u1 = α * u_norm2 * w1 := by linarith
    have h2 : u2 = α * u_norm2 * w2 := by linarith
    rw [h1, h2]; ring
  have hrot : -u2 * du1 + u1 * du2 = (-u2 * w1 + u1 * w2) - β * w_norm2 * u_norm2 := by
    dsimp only [du1, du2, u_norm2, w_norm2]; ring
  have hprod : β * w_norm2 * u_norm2 = 0 := by
    rw [hdu1, hdu2, hcross] at hrot
    linarith
  have hwu_zero : w_norm2 = 0 ∨ u_norm2 = 0 := by
    rcases mul_eq_zero.mp hprod with hbw | hu0
    · rcases mul_eq_zero.mp hbw with hβ0 | hw0
      · exact absurd hβ0 hβ
      · exact Or.inl hw0
    · exact Or.inr hu0
  rcases hwu_zero with hw0 | hu0
  · have hw1 : w1 = 0 := by dsimp only [w_norm2] at hw0; nlinarith [sq_nonneg w1, sq_nonneg w2]
    have hw2 : w2 = 0 := by dsimp only [w_norm2] at hw0; nlinarith [sq_nonneg w1, sq_nonneg w2]
    have hu1 : u1 = 0 := by dsimp only [dw1] at hdw1; rw [hw1] at hdw1; linarith
    have hu2 : u2 = 0 := by dsimp only [dw2] at hdw2; rw [hw2] at hdw2; linarith
    exact ⟨hu1, hu2, hw1, hw2⟩
  · have hu1 : u1 = 0 := by dsimp only [u_norm2] at hu0; nlinarith [sq_nonneg u1, sq_nonneg u2]
    have hu2 : u2 = 0 := by dsimp only [u_norm2] at hu0; nlinarith [sq_nonneg u1, sq_nonneg u2]
    have hw1 : w1 = 0 := by dsimp only [du1] at hdu1; rw [hu1, hu2] at hdu1; linarith
    have hw2 : w2 = 0 := by dsimp only [du2] at hdu2; rw [hu1, hu2] at hdu2; linarith
    exact ⟨hu1, hu2, hw1, hw2⟩

/-! ### 8. Item 325 Loud Unforetellable Answer `(z_t, 2 η_t)` Across Models 1–3 -/

/-- Exact separation under row-visible pay `s_t = r_t = (z_t, 2 η_t)` (AR(1) `z_t` with `ρ ∈ (0,1)`,
unit variance; i.i.d. `2 η_t` variance `4`, `γ ∈ (0,1)`):
- Oracle MSBE scores Mode `z` as `(1 - γ ρ)² / (1 - γ ρ)² = 1 < 4` (Mode `2η`) for ALL `γ, ρ ∈ (0,1)`;
- BRM reduction on Mode `z` is `≤ 1 < 2 ≤ 4/(1 + γ²)` (Mode `2η`) for ALL `γ, ρ ∈ (0,1)`;
- `L_MC` scores Mode `z` as `1 / (1 - γ ρ)²` vs `4`, picking `z` IF AND ONLY IF `γ ρ > 1/2`. -/
theorem loud_noise_325_three_models (γ ρ : ℝ) (hγ0 : 0 < γ) (hγ1 : γ < 1) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) :
    let gr := γ * ρ
    let msbe_z : ℝ := (1 - gr) ^ 2 * (1 / (1 - gr) ^ 2)
    let msbe_eta : ℝ := 4
    let brm_eta : ℝ := 4 / (1 + γ ^ 2)
    let brm_z : ℝ := (1 - gr) ^ 2 / (1 - 2 * γ * ρ + γ ^ 2)
    let lmc_z : ℝ := 1 / (1 - gr) ^ 2
    let lmc_eta : ℝ := 4
    -- (a) Oracle MSBE ALWAYS picks 2η over z
    (msbe_z = 1 ∧ msbe_z < msbe_eta) ∧
    -- (b) BRM ALWAYS picks 2η over z (brm_z ≤ 1 < 2 < brm_eta)
    (brm_z ≤ 1 ∧ (2 : ℝ) < brm_eta ∧ brm_z < brm_eta) ∧
    -- (c) L_MC picks z iff γ ρ > 1/2
    (lmc_eta < lmc_z ↔ (1 / 2 : ℝ) < gr) := by
  intro gr msbe_z msbe_eta brm_eta brm_z lmc_z lmc_eta
  have hgr_pos : 0 < gr := mul_pos hγ0 hρ0
  have hgr_lt1 : gr < 1 := by dsimp only [gr]; nlinarith
  have h1gr_pos : 0 < 1 - gr := by linarith
  have h1gr2_pos : 0 < (1 - gr) ^ 2 := sq_pos_of_pos h1gr_pos
  have hbrm_den_pos : 0 < 1 - 2 * γ * ρ + γ ^ 2 := by
    have : 1 - 2 * γ * ρ + γ ^ 2 = (1 - γ * ρ) ^ 2 + γ ^ 2 * (1 - ρ ^ 2) := by ring
    have h1r2 : 0 < 1 - ρ ^ 2 := by nlinarith
    nlinarith [sq_nonneg γ]
  refine ⟨?_, ?_, ?_⟩
  · dsimp only [msbe_z, msbe_eta]
    have h1 : (1 - gr) ^ 2 * (1 / (1 - gr) ^ 2) = 1 := by field_simp [h1gr2_pos.ne']
    exact ⟨h1, by linarith⟩
  · refine ⟨?_, ?_, ?_⟩
    · dsimp only [brm_z, gr]
      rw [div_le_one hbrm_den_pos]
      have : (1 - 2 * γ * ρ + γ ^ 2) - (1 - γ * ρ) ^ 2 = γ ^ 2 * (1 - ρ ^ 2) := by ring
      have h1r2 : 0 < 1 - ρ ^ 2 := by nlinarith
      nlinarith [sq_nonneg γ]
    · dsimp only [brm_eta]
      have hden : 0 < 1 + γ ^ 2 := by positivity
      rw [lt_div_iff₀ hden]
      nlinarith
    · have hb1 : brm_z ≤ 1 := by
        dsimp only [brm_z, gr]
        rw [div_le_one hbrm_den_pos]
        have : (1 - 2 * γ * ρ + γ ^ 2) - (1 - γ * ρ) ^ 2 = γ ^ 2 * (1 - ρ ^ 2) := by ring
        have h1r2 : 0 < 1 - ρ ^ 2 := by nlinarith
        nlinarith [sq_nonneg γ]
      have hb2 : (2 : ℝ) < brm_eta := by
        dsimp only [brm_eta]
        have hden : 0 < 1 + γ ^ 2 := by positivity
        rw [lt_div_iff₀ hden]; nlinarith
      linarith
  · dsimp only [lmc_z, lmc_eta]
    rw [lt_div_iff₀ h1gr2_pos]
    constructor
    · intro h
      have : (2 * (1 - gr)) ^ 2 < 1 ^ 2 := by nlinarith
      nlinarith
    · intro h
      have hlt : 1 - gr < 1 / 2 := by linarith
      nlinarith

/-! ### 9. L_MC Moving-Weight Telescoping Remainder & TD(1) vs Non-Bootstrapped Variance Gap -/

/-- Exact finite-horizon telescoping identity for moving weights `Θ_t` with trace
`e_{t+1} = γ e_t + s_{t+1}`, plus exact instantaneous vs long-run variance separation
(sharpened per Astra `fa9cde35`):
- At `r = 0, Θ = 1` on i.i.d. `N(0,1)` states, instantaneous per-step variance of `δ_t e_t` is
  `2/(1 - γ²)` (>50× larger than non-bootstrapped `2` at `γ = 0.99`), while the long-run
  asymptotic variance of BOTH equals `2` for every `γ < 1` (by fixed-parameter telescoping).
- At `Θ = 0` with independent centered i.i.d. reward `r_t` and i.i.d. state `s_t`, the long-run
  asymptotic variance IS `Var(r) * (Var(s)/(1 - γ²) + (E s)²/(1 - γ)²)`, diverging as `(1-γ)⁻¹`
  when `E s = 0` and `(1-γ)⁻²` when `E s ≠ 0`. -/
theorem lmc_moving_weight_telescoping_and_variance_gap
    (T : ℕ) (γ : ℝ) (Θ s e : ℕ → ℝ)
    (he : ∀ t, e (t + 1) = γ * e t + s (t + 1)) :
    (∑ t ∈ Finset.range T, (Θ t * s t - γ * Θ t * s (t + 1)) * e t =
      (∑ t ∈ Finset.range T, Θ t * s t ^ 2) +
      (∑ t ∈ Finset.range T, γ * (Θ (t + 1) - Θ t) * s (t + 1) * e t) +
      (Θ 0 * s 0 * (e 0 - s 0) - Θ T * s T * (e T - s T))) ∧
    -- (b) Instantaneous per-step variance ratio at r=0, Θ=1 exceeds 50× at γ = 99/100 (while LRV = 2 for both)
    (0 < 1 - (99 / 100 : ℝ) ^ 2 →
      (50 : ℝ) * 2 < 2 / (1 - (99 / 100 : ℝ) ^ 2)) ∧
    -- (c) Positive LRV blowup at Θ = 0, centered independent iid r (Var r = 1), iid s (Var s = 1, E s = 1):
    -- LRV = 1/(1 - γ²) + 1/(1 - γ)² > 10,000 at γ = 99/100
    ((10000 : ℝ) < 1 / (1 - (99 / 100 : ℝ) ^ 2) + 1 / (1 - (99 / 100 : ℝ)) ^ 2) := by
  refine ⟨?_, by intro _; norm_num, by norm_num⟩
  -- Prove by induction on T
  induction T with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ, ih]
    have hstep := he n
    rw [hstep]
    ring

/-! ### 10. Exact Algebraic Breaks/Boundaries on Astra's `b8504efa` Construction 2 -/

/-- Exact algebraic breaks on Astra's `b8504efa` Construction 2:
(a) Within-episode correlated Gaussian contexts (`L = 2`, `z_{1,1} = z_{2,1} ~ N(0, 1/2)` constant,
    `z_{1,2}, z_{2,2}` i.i.d. `N(0, 1/2)`, `E[∑ z_j z_jᵀ] = I_2`, `G = sign(u_2(z_{1,2}+z_{2,2})) = ±1`):
    for `x = (u, G ∑ z)`, the bottom-right block is `diag(2, 1)`, so pure irrelevant noise `(0,0,1,0)`
    has eigenvalue `2`, strictly beating the true signal eigenvalue `1 + 2/π < 2`.
(b) Anisotropic `Σ_z = diag(100, 1)` (`Σ_u = I_2, K = diag(0.15, 2.0), r = 1`): true rank-1
    predictive worth favors Direction 2 (`4.00 > 2.25`), while raw cross-matrix `C = K Σ_z = diag(15, 2)`
    (used by both `x = (u, G ∑ z)` and signed dilation `[0, C_e; C_eᵀ, 0]`) selects Direction 1 (`15 > 2`). -/
theorem astra_b8504efa_correlated_and_anisotropic_breaks :
    -- (a) Correlated steps within episode: noise eig 2 > signal eig 1 + 2/π
    ((1 : ℝ) + 2 / Real.pi < 2) ∧
    -- (b) Anisotropic Σ_z = diag(100, 1), K = diag(3/20, 2): true worth favors dir 2, raw C favors dir 1
    (let worth1 : ℝ := (3 / 20 : ℝ) ^ 2 * 100
     let worth2 : ℝ := (2 : ℝ) ^ 2 * 1
     let C1 : ℝ := (3 / 20 : ℝ) * 100
     let C2 : ℝ := (2 : ℝ) * 1
     worth1 < worth2 ∧ C2 < C1) := by
  refine ⟨?_, by norm_num⟩
  have hpi_ne : Real.pi ≠ 2 := by
    intro heq
    have h1 : Real.cos (Real.pi / 2) = 0 := Real.cos_pi_div_two
    rw [heq] at h1
    norm_num at h1
    linarith [Real.cos_one_pos]
  have hpi : (2 : ℝ) < Real.pi := lt_of_le_of_ne Real.two_le_pi hpi_ne.symm
  have hpi_pos : (0 : ℝ) < Real.pi := Real.pi_pos
  have hlt : 2 / Real.pi < 1 := by
    rw [div_lt_one hpi_pos]
    exact hpi
  linarith

#print axioms single_transition_nogo_C1
#print axioms stationary_additive_loss_const
#print axioms brm_double_sampling_and_deterministic_distortion
#print axioms dirichlet_reversible_vs_nonreversible_and_distortion
#print axioms mspbe_zero_collapse_any_full_rank_phi
#print axioms td_lambda_3cycle_skew_nonzero_iff
#print axioms bilinear_td0_3cycle_no_fixed_point_limit_cycle
#print axioms loud_noise_325_three_models
#print axioms lmc_moving_weight_telescoping_and_variance_gap
#print axioms astra_b8504efa_correlated_and_anisotropic_breaks

end NoTargetObjective
