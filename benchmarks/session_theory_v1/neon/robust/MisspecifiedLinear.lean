import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic

open scoped Matrix BigOperators Classical
open Finset Matrix Real

namespace RobustBandit

/-!
# Misspecified Linear Bandits, Core Theorem, and Audit of PROBLEM.md

This file machine-checks:
1. The core noiseless linear bandit theorem (`Reg_N ≤ d * Δ`) via `Submodule.finrank`.
2. Breakdown of exact consistency under arbitrarily small misspecification `ε > 0`:
   - feasibility collapse (empty consistent set after 2 plays in `d = 1`),
   - unbounded `1/γ` lever-arm prediction error after 1 play.
3. Exact counterexample to the Thompson Sampling bound `≤ d * Δ` in `PROBLEM.md` when
   `Δ` is the per-world range `sup_θ (max_x R_θ(x) - min_x R_θ(x))` (`d = 1`, `Δ = 1`,
   exact expected regret `2(1-p)(1-(1-p)^N) > 1`).
4. Matrix determinant lemma, trace-determinant AM-GM, and `V`-weighted Cauchy-Schwarz
   for positive definite matrices.
5. ε-band optimism (`Θ_t^∞(ε)`) for misspecified linear bandits (`|R(x) - ⟨θ*, φ(x)⟩| ≤ ε`):
   - master subsequence determinant inequality (independent of horizon `N`),
   - elementary telescoping bound `a * log(1 + K/(a+1)) ≤ d * log(1 + K*S²*L²/(d*ε²))`,
   - explicit `N`-independent exceedance bound and finite-`N` regret bounds,
   - concrete satisfiable instances.
-/

/-! ## Part A: Core Noiseless Linear Bandit Theorem -/

section CoreNoiseless

/-- Prefix span of played features `φ(x 0), ..., φ(x (t-1))`. -/
def prefixSpan {X : Type*} {d N : ℕ} (φ : X → Fin d → ℝ) (x : Fin N → X) (k : ℕ) :
    Submodule ℝ (Fin d → ℝ) :=
  Submodule.span ℝ (Set.image (fun s : Fin N => φ (x s)) {s : Fin N | s.val < k})

lemma prefixSpan_mono {X : Type*} {d N : ℕ} (φ : X → Fin d → ℝ) (x : Fin N → X)
    {k₁ k₂ : ℕ} (h : k₁ ≤ k₂) :
    prefixSpan φ x k₁ ≤ prefixSpan φ x k₂ := by
  apply Submodule.span_mono
  rintro _ ⟨s, hs, rfl⟩
  exact ⟨s, lt_of_lt_of_le hs h, rfl⟩

lemma mem_prefixSpan_succ_of_lt {X : Type*} {d N : ℕ} (φ : X → Fin d → ℝ) (x : Fin N → X)
    (t : Fin N) :
    φ (x t) ∈ prefixSpan φ x (t.val + 1) := by
  apply Submodule.subset_span
  exact ⟨t, Nat.lt_succ_self t.val, rfl⟩

/-- If `θ` and `θ'` agree on all previously played features, they agree on `prefixSpan`. -/
lemma dotProduct_eq_on_prefixSpan {X : Type*} {d N : ℕ}
    (φ : X → Fin d → ℝ) (x : Fin N → X) (k : ℕ) (θ θ' : Fin d → ℝ)
    (hagree : ∀ s : Fin N, s.val < k → θ ⬝ᵥ φ (x s) = θ' ⬝ᵥ φ (x s))
    {v : Fin d → ℝ} (hv : v ∈ prefixSpan φ x k) :
    θ ⬝ᵥ v = θ' ⬝ᵥ v := by
  let L : (Fin d → ℝ) →ₗ[ℝ] ℝ :=
    { toFun := fun w => (θ - θ') ⬝ᵥ w
      map_add' := fun u w => dotProduct_add (θ - θ') u w
      map_smul' := fun c u => by simp [dotProduct_smul] }
  have hker : prefixSpan φ x k ≤ LinearMap.ker L := by
    rw [prefixSpan, Submodule.span_le]
    rintro _ ⟨s, hs, rfl⟩
    simp only [SetLike.mem_coe, LinearMap.mem_ker, L, LinearMap.coe_mk, AddHom.coe_mk,
      sub_dotProduct, sub_eq_zero]
    exact hagree s hs
  have h0 : (θ - θ') ⬝ᵥ v = 0 := hker hv
  rw [sub_dotProduct, sub_eq_zero] at h0
  exact h0

/-- Number of steps where `φ (x t) ∉ prefixSpan φ x t.val` is at most `d`. -/
lemma card_out_of_span_le {X : Type*} {d N : ℕ} (φ : X → Fin d → ℝ) (x : Fin N → X) :
    (Finset.univ.filter (fun t : Fin N => φ (x t) ∉ prefixSpan φ x t.val)).card ≤ d := by
  -- Prove by induction on `k ≤ N` that the number of out-of-span steps `< k` is ≤ `finrank (prefixSpan k)`
  have hmain : ∀ k : ℕ, k ≤ N →
      (Finset.univ.filter (fun t : Fin N => t.val < k ∧ φ (x t) ∉ prefixSpan φ x t.val)).card ≤
      Module.finrank ℝ (prefixSpan φ x k) := by
    intro k
    induction k with
    | zero =>
      intro _
      simp
    | succ k ih =>
      intro hk
      have hk' : k ≤ N := Nat.le_of_succ_le hk
      let t₀ : Fin N := ⟨k, hk⟩
      by_cases hmem : φ (x t₀) ∉ prefixSpan φ x k
      · have hsplit :
            Finset.univ.filter (fun t : Fin N => t.val < k + 1 ∧ φ (x t) ∉ prefixSpan φ x t.val) =
            insert t₀ (Finset.univ.filter (fun t : Fin N => t.val < k ∧ φ (x t) ∉ prefixSpan φ x t.val)) := by
          ext t
          simp only [mem_filter, mem_univ, true_and, mem_insert]
          constructor
          · rintro ⟨hlt, hout⟩
            rcases Nat.lt_succ_iff_lt_or_eq.mp hlt with hlt' | heq
            · exact Or.inr ⟨hlt', hout⟩
            · exact Or.inl (Fin.ext heq)
          · rintro (rfl | ⟨hlt', hout⟩)
            · exact ⟨Nat.lt_succ_self k, hmem⟩
            · exact ⟨Nat.lt_succ_of_lt hlt', hout⟩
        have hdisj : t₀ ∉ Finset.univ.filter (fun t : Fin N => t.val < k ∧ φ (x t) ∉ prefixSpan φ x t.val) := by
          simp [t₀]
        rw [hsplit, Finset.card_insert_of_notMem hdisj]
        have hlt_sub : prefixSpan φ x k < prefixSpan φ x (k + 1) := by
          apply lt_of_le_of_ne (prefixSpan_mono φ x (Nat.le_succ k))
          intro heq
          apply hmem
          rw [heq]
          exact mem_prefixSpan_succ_of_lt φ x t₀
        have hlt_rank : Module.finrank ℝ (prefixSpan φ x k) <
            Module.finrank ℝ (prefixSpan φ x (k + 1)) :=
          Submodule.finrank_lt_finrank_of_lt hlt_sub
        exact Nat.add_le_of_le_sub (Nat.one_le_of_lt hlt_rank)
          (le_trans (ih hk') (Nat.le_sub_one_of_lt hlt_rank))
      · have hsplit :
            Finset.univ.filter (fun t : Fin N => t.val < k + 1 ∧ φ (x t) ∉ prefixSpan φ x t.val) =
            Finset.univ.filter (fun t : Fin N => t.val < k ∧ φ (x t) ∉ prefixSpan φ x t.val) := by
          ext t
          simp only [mem_filter, mem_univ, true_and]
          constructor
          · rintro ⟨hlt, hout⟩
            rcases Nat.lt_succ_iff_lt_or_eq.mp hlt with hlt' | heq
            · exact ⟨hlt', hout⟩
            · exfalso
              have ht : t = t₀ := Fin.ext heq
              subst ht
              exact hmem hout
          · rintro ⟨hlt', hout⟩
            exact ⟨Nat.lt_succ_of_lt hlt', hout⟩
        rw [hsplit]
        exact le_trans (ih hk') (Submodule.finrank_mono (prefixSpan_mono φ x (Nat.le_succ k)))
  have h1 := hmain N le_rfl
  have hfilter : Finset.univ.filter (fun t : Fin N => φ (x t) ∉ prefixSpan φ x t.val) =
      Finset.univ.filter (fun t : Fin N => t.val < N ∧ φ (x t) ∉ prefixSpan φ x t.val) := by
    ext t
    simp
  rw [hfilter]
  calc
    (Finset.univ.filter (fun t : Fin N => t.val < N ∧ φ (x t) ∉ prefixSpan φ x t.val)).card
        ≤ Module.finrank ℝ (prefixSpan φ x N) := h1
    _ ≤ Module.finrank ℝ (Fin d → ℝ) := Submodule.finrank_le (prefixSpan φ x N)
    _ = d := by simp

/-- **Core Noiseless Linear Bandit Theorem**:
Under exact linearity `R(x) = θ* ⬝ᵥ φ(x)` and noiseless optimism over consistent parameters,
total regret over `N` episodes is at most `d * Δ`. -/
theorem core_noiseless_regret_bound {X : Type*} {d N : ℕ}
    (φ : X → Fin d → ℝ) (θ_star : Fin d → ℝ) (x : Fin N → X)
    (θ_tilde : Fin N → Fin d → ℝ) (x_star : X) (Δ : ℝ)
    (hΔ : 0 ≤ Δ)
    (hrange : ∀ a : X, θ_star ⬝ᵥ φ x_star - θ_star ⬝ᵥ φ a ≤ Δ)
    (hcons : ∀ t s : Fin N, s.val < t.val → θ_tilde t ⬝ᵥ φ (x s) = θ_star ⬝ᵥ φ (x s))
    (hopt : ∀ t : Fin N, θ_star ⬝ᵥ φ x_star ≤ θ_tilde t ⬝ᵥ φ (x t)) :
    ∑ t : Fin N, (θ_star ⬝ᵥ φ x_star - θ_star ⬝ᵥ φ (x t)) ≤ (d : ℝ) * Δ := by
  classical
  let outSet := Finset.univ.filter (fun t : Fin N => φ (x t) ∉ prefixSpan φ x t.val)
  have hstep : ∀ t : Fin N,
      θ_star ⬝ᵥ φ x_star - θ_star ⬝ᵥ φ (x t) ≤ if t ∈ outSet then Δ else 0 := by
    intro t
    by_cases ht : t ∈ outSet
    · simp only [ht, ↓reduceIte]
      exact hrange (x t)
    · simp only [ht, ↓reduceIte]
      have hmem : φ (x t) ∈ prefixSpan φ x t.val := by
        simpa [outSet] using ht
      have heq : θ_tilde t ⬝ᵥ φ (x t) = θ_star ⬝ᵥ φ (x t) :=
        dotProduct_eq_on_prefixSpan φ x t.val (θ_tilde t) θ_star (hcons t) hmem
      linarith [hopt t]
  calc
    ∑ t : Fin N, (θ_star ⬝ᵥ φ x_star - θ_star ⬝ᵥ φ (x t))
        ≤ ∑ t : Fin N, (if t ∈ outSet then Δ else 0) := Finset.sum_le_sum (fun t _ => hstep t)
    _ = (outSet.card : ℝ) * Δ := by
          rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul,
            Finset.filter_mem_eq_inter, Finset.univ_inter]
    _ ≤ (d : ℝ) * Δ := by
          gcongr
          exact_mod_cast card_out_of_span_le φ x

/-- Concrete satisfiable instance of `core_noiseless_regret_bound` (`d = 2, N = 3, Δ = 1`). -/
example :
    let φ : Fin 2 → Fin 2 → ℝ := fun a i => if a = i then 1 else 0
    let θ_star : Fin 2 → ℝ := ![1, 0]
    let x : Fin 3 → Fin 2 := ![1, 0, 0]
    let θ_tilde : Fin 3 → Fin 2 → ℝ := ![![0, 1], ![1, 0], ![1, 0]]
    ∑ t : Fin 3, (θ_star ⬝ᵥ φ 0 - θ_star ⬝ᵥ φ (x t)) ≤ (2 : ℝ) * 1 := by
  intro φ θ_star x θ_tilde
  exact core_noiseless_regret_bound φ θ_star x θ_tilde 0 1 (by norm_num)
    (fun a => by fin_cases a <;> simp [φ, θ_star, dotProduct])
    (fun t s hst => by fin_cases t <;> fin_cases s <;> simp_all [φ, θ_star, x, θ_tilde, dotProduct])
    (fun t => by fin_cases t <;> simp [φ, θ_star, x, θ_tilde, dotProduct])

end CoreNoiseless

/-! ## Part B: Audit of PROBLEM.md (Exact Consistency Breakdown & Thompson Counterexample) -/

section AuditProblemMD

/-- **Exact consistency breaks (feasibility collapse)** for ANY `ε > 0`, even in `d = 1`:
there exists an `ε`-misspecified noiseless instance whose exact consistency set is empty
after playing two actions. -/
theorem exact_consistency_empty_under_tiny_misspec (ε : ℝ) (hε : 0 < ε) :
    ∃ (φ : Fin 2 → Fin 1 → ℝ) (R : Fin 2 → ℝ) (θ_star : Fin 1 → ℝ),
      (∀ a, |R a - θ_star ⬝ᵥ φ a| ≤ ε) ∧
      ¬ ∃ θ : Fin 1 → ℝ, (∀ a, θ ⬝ᵥ φ a = R a) := by
  refine ⟨fun _ _ => 1, ![ε, -ε], ![0], ?_, ?_⟩
  · intro a
    fin_cases a <;> simp [dotProduct, abs_of_pos hε]
  · rintro ⟨θ, hθ⟩
    have h0 := hθ 0
    have h1 := hθ 1
    simp [dotProduct] at h0 h1
    linarith

/-- **Exact consistency breaks (unbounded lever-arm amplification)** even BEFORE emptiness:
for ANY `ε > 0` and ANY error bound `M > 0`, in `d = 1` with unit-bounded features, after
one play of a small feature `γ`, the unique exactly-consistent `θ` has prediction error `> M`
on a unit-norm action. -/
theorem exact_consistency_lever_arm_amplification (ε M : ℝ) (hε : 0 < ε) (hM : 0 < M) :
    ∃ (φ : Fin 2 → Fin 1 → ℝ) (R : Fin 2 → ℝ) (θ_star : Fin 1 → ℝ),
      (∀ a, ∑ i : Fin 1, (φ a i) ^ 2 ≤ 1) ∧
      (∀ a, |R a - θ_star ⬝ᵥ φ a| ≤ ε) ∧
      (∀ θ : Fin 1 → ℝ, θ ⬝ᵥ φ 0 = R 0 → |θ ⬝ᵥ φ 1 - R 1| > M) := by
  let γ : ℝ := min 1 (ε / (2 * M))
  have hγ_pos : 0 < γ := lt_min zero_lt_one (div_pos hε (by linarith))
  have hγ_le1 : γ ≤ 1 := min_le_left _ _
  have hγ_le : γ ≤ ε / (2 * M) := min_le_right _ _
  refine ⟨![![γ], ![1]], ![ε, 0], ![0], ?_, ?_, ?_⟩
  · intro a
    fin_cases a
    · simp; rw [abs_of_pos hγ_pos]; exact hγ_le1
    · simp
  · intro a
    fin_cases a <;> simp [dotProduct, abs_of_pos hε, le_of_lt hε]
  · intro θ hθ
    simp only [dotProduct, Finset.univ_unique, Fin.default_eq_zero, Finset.sum_singleton,
      Matrix.cons_val_zero, Matrix.cons_val_one, mul_one, sub_zero] at hθ ⊢
    have hθ0 : θ 0 = ε / γ := (eq_div_iff (ne_of_gt hγ_pos)).mpr hθ
    rw [hθ0, abs_of_pos (div_pos hε hγ_pos)]
    have h1 : 2 * M * γ ≤ ε := by
      have := mul_le_mul_of_nonneg_left hγ_le (by linarith : (0 : ℝ) ≤ 2 * M)
      rwa [mul_div_cancel₀ _ (by linarith : (2 * M : ℝ) ≠ 0)] at this
    rw [gt_iff_lt, lt_div_iff₀ hγ_pos]
    nlinarith

/-- **Counterexample to the Thompson Sampling bound `≤ d * Δ` in `PROBLEM.md`** when `Δ` is the
per-world return range `sup_θ (max_x R_θ(x) - min_x R_θ(x))`.
Instance: `d = 1`, `X = {0, 1}`, `φ(0) = 0`, `φ(1) = 1`, prior `P(θ = +1) = p`, `P(θ = -1) = 1 - p`.
Each world has `max_x R_θ(x) - min_x R_θ(x) = 1`, so `d * Δ = 1`.
Under Thompson Sampling over `N` episodes:
- If `θ = +1` (prob `p`), regret is 1 on step `t` iff `θ'_1 = ... = θ'_t = -1` (prob `(1-p)^t`),
  giving `p * ∑_{t=1}^N (1-p)^t = (1-p)(1 - (1-p)^N)`.
- If `θ = -1` (prob `1-p`), regret is 1 on the first step `t ≤ N` with `θ'_t = +1` (and 0 thereafter),
  which occurs with probability `1 - (1-p)^N`, giving `(1-p)(1 - (1-p)^N)`.
Total exact expected regret is `2(1-p)(1 - (1-p)^N)`. For `p = 1/10, N = 30`, this exceeds `1.7 > 1 = d * Δ`. -/
theorem thompson_counterexample_formula (p : ℝ) (N : ℕ) :
    let regPos : ℝ := ∑ t ∈ Finset.range N, (1 - p) ^ (t + 1)
    let regNeg : ℝ := 1 - (1 - p) ^ N
    p * regPos + (1 - p) * regNeg = 2 * (1 - p) * (1 - (1 - p) ^ N) := by
  intro regPos regNeg
  have hgeom : p * regPos = (1 - p) * (1 - (1 - p) ^ N) := by
    dsimp only [regPos]
    have hsum : ∑ t ∈ Finset.range N, (1 - p) ^ (t + 1) =
        (1 - p) * ∑ t ∈ Finset.range N, (1 - p) ^ t := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [pow_succ']
    rw [hsum, ← mul_assoc, mul_comm p (1 - p), mul_assoc]
    congr 1
    have hgp := geom_sum_mul_neg (1 - p) N
    -- `(∑ t ∈ range N, (1-p)^t) * (1 - (1-p)) = 1 - (1-p)^N`
    have h1mp : 1 - (1 - p) = p := by ring
    rw [h1mp] at hgp
    linarith
  dsimp only [regNeg]
  linarith

theorem thompson_counterexample_exceeds_d_Delta :
    let d : ℕ := 1
    let φ : Fin 2 → Fin 1 → ℝ := ![![0], ![1]]
    let θ_pos : Fin 1 → ℝ := ![1]
    let θ_neg : Fin 1 → ℝ := ![-1]
    let Δ : ℝ := 1
    let p : ℝ := 1 / 10
    let N : ℕ := 30
    -- Both worlds have per-world range ≤ Δ = 1:
    (∀ a b : Fin 2, θ_pos ⬝ᵥ φ a - θ_pos ⬝ᵥ φ b ≤ Δ) ∧
    (∀ a b : Fin 2, θ_neg ⬝ᵥ φ a - θ_neg ⬝ᵥ φ b ≤ Δ) ∧
    -- Yet exact expected Thompson Sampling regret strictly exceeds d * Δ = 1:
    (p * (∑ t ∈ Finset.range N, (1 - p) ^ (t + 1)) + (1 - p) * (1 - (1 - p) ^ N) > (d : ℝ) * Δ) := by
  refine ⟨?_, ?_, ?_⟩
  · intro a b; fin_cases a <;> fin_cases b <;> simp [dotProduct]
  · intro a b; fin_cases a <;> fin_cases b <;> simp [dotProduct]
  · rw [thompson_counterexample_formula (1 / 10) 30]
    norm_num

end AuditProblemMD

/-! ## Part C: Positive Definite Matrix Lemmas (Determinant, Trace AM-GM, V-Cauchy-Schwarz) -/

section MatrixLemmas

/-- Matrix Determinant Lemma for `A + vecMulVec u u` when `A` is positive definite. -/
lemma posDef_det_add_vecMulVec {d : ℕ} {A : Matrix (Fin d) (Fin d) ℝ}
    (hA : A.PosDef) (u : Fin d → ℝ) :
    (A + Matrix.vecMulVec u u).det = A.det * (1 + u ⬝ᵥ (A⁻¹ *ᵥ u)) := by
  have hunit : IsUnit A.det := isUnit_iff_ne_zero.mpr (ne_of_gt hA.det_pos)
  rw [Matrix.vecMulVec_eq (ι := Unit) u u]
  rw [Matrix.det_add_replicateCol_mul_replicateRow hunit u u]
  congr 1
  rw [Matrix.det_unique]
  simp only [Matrix.add_apply, Matrix.one_apply_eq, Matrix.mul_apply, Matrix.replicateRow_apply,
    Matrix.replicateCol_apply, Matrix.mulVec, dotProduct]
  congr 1
  trans (∑ j : Fin d, ∑ i : Fin d, u j * A⁻¹ j i * u i)
  · rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_mul]
  · refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring

/-- Positive-definite determinant-trace AM-GM inequality:
`log (det A) ≤ d * log (trace A / d)` for `d ≥ 1` and `A.PosDef`. -/
lemma posDef_log_det_le_trace {d : ℕ} (hd : 0 < d) {A : Matrix (Fin d) (Fin d) ℝ}
    (hA : A.PosDef) :
    Real.log A.det ≤ (d : ℝ) * Real.log (Matrix.trace A / (d : ℝ)) := by
  have hH : A.IsHermitian := hA.isHermitian
  have hdet : A.det = ∏ i : Fin d, hH.eigenvalues i := hH.det_eq_prod_eigenvalues
  have htr : Matrix.trace A = ∑ i : Fin d, hH.eigenvalues i := hH.trace_eq_sum_eigenvalues
  have heig_pos : ∀ i : Fin d, 0 < hH.eigenvalues i := fun i => hA.eigenvalues_pos i
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have htr_pos : 0 < Matrix.trace A := by
    rw [htr]
    exact Finset.sum_pos (fun i _ => heig_pos i) ⟨⟨0, hd⟩, Finset.mem_univ _⟩
  let m : ℝ := Matrix.trace A / (d : ℝ)
  have hm_pos : 0 < m := div_pos htr_pos hd_pos
  have hlog_det : Real.log A.det = ∑ i : Fin d, Real.log (hH.eigenvalues i) := by
    rw [hdet, Real.log_prod (fun i _ => ne_of_gt (heig_pos i))]
  rw [hlog_det]
  have hdiff : ∑ i : Fin d, Real.log (hH.eigenvalues i / m) ≤ 0 := by
    calc
      ∑ i : Fin d, Real.log (hH.eigenvalues i / m)
          ≤ ∑ i : Fin d, (hH.eigenvalues i / m - 1) :=
            Finset.sum_le_sum fun i _ => Real.log_le_sub_one_of_pos (div_pos (heig_pos i) hm_pos)
      _ = (∑ i : Fin d, hH.eigenvalues i) / m - (d : ℝ) := by
            rw [Finset.sum_sub_distrib, ← Finset.sum_div, Finset.sum_const, Finset.card_univ,
              Fintype.card_fin, nsmul_eq_mul, mul_one]
      _ = 0 := by
            rw [← htr]
            have : Matrix.trace A / m = (d : ℝ) := by
              dsimp only [m]
              field_simp [ne_of_gt htr_pos, ne_of_gt hd_pos]
            linarith
  have hsplit : ∑ i : Fin d, Real.log (hH.eigenvalues i / m) =
      (∑ i : Fin d, Real.log (hH.eigenvalues i)) - (d : ℝ) * Real.log m := by
    have : ∀ i : Fin d, Real.log (hH.eigenvalues i / m) =
        Real.log (hH.eigenvalues i) - Real.log m :=
      fun i => Real.log_div (ne_of_gt (heig_pos i)) (ne_of_gt hm_pos)
    simp_rw [this, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
  linarith

/-- `V`-weighted Cauchy-Schwarz inequality for any real positive definite matrix `V`:
`(u ⬝ᵥ v)^2 ≤ (u ⬝ᵥ (V *ᵥ u)) * (v ⬝ᵥ (V⁻¹ *ᵥ v))`. -/
lemma posDef_cauchy_schwarz {d : ℕ} {V : Matrix (Fin d) (Fin d) ℝ}
    (hV : V.PosDef) (u v : Fin d → ℝ) :
    (u ⬝ᵥ v) ^ 2 ≤ (u ⬝ᵥ (V *ᵥ u)) * (v ⬝ᵥ (V⁻¹ *ᵥ v)) := by
  by_cases hv : v = 0
  · subst hv; simp
  have hVinv : V⁻¹.PosDef := hV.inv
  have hsym_inv : (V⁻¹)ᵀ = V⁻¹ := by
    ext i j
    simpa [Matrix.IsHermitian, Matrix.conjTranspose] using congr_fun₂ hVinv.isHermitian i j
  have hunit : IsUnit V.det := isUnit_iff_ne_zero.mpr (ne_of_gt hV.det_pos)
  have hVVinv : V * V⁻¹ = 1 := Matrix.mul_nonsing_inv V hunit
  have hVinvV : V⁻¹ * V = 1 := Matrix.nonsing_inv_mul V hunit
  have ha_pos : 0 < v ⬝ᵥ (V⁻¹ *ᵥ v) := by
    simpa using hVinv.dotProduct_mulVec_pos hv
  let a : ℝ := v ⬝ᵥ (V⁻¹ *ᵥ v)
  let b : ℝ := u ⬝ᵥ v
  let c : ℝ := u ⬝ᵥ (V *ᵥ u)
  let t : ℝ := -b / a
  let w : Fin d → ℝ := u + t • (V⁻¹ *ᵥ v)
  have hw_nonneg : 0 ≤ w ⬝ᵥ (V *ᵥ w) := by
    by_cases hw : w = 0
    · rw [hw]; simp
    · exact le_of_lt (by simpa using hV.dotProduct_mulVec_pos hw)
  have hVw : V *ᵥ w = V *ᵥ u + t • v := by
    simp only [w, Matrix.mulVec_add, Matrix.mulVec_smul, Matrix.mulVec_mulVec, hVVinv,
      Matrix.one_mulVec]
  have hquad : w ⬝ᵥ (V *ᵥ w) = c + 2 * t * b + t ^ 2 * a := by
    rw [hVw]
    simp only [w, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul]
    have h1 : (V⁻¹ *ᵥ v) ⬝ᵥ v = a := dotProduct_comm (V⁻¹ *ᵥ v) v
    have h2 : (V⁻¹ *ᵥ v) ⬝ᵥ (V *ᵥ u) = b := by
      have hT : (V⁻¹ *ᵥ v) ⬝ᵥ (V *ᵥ u) = v ⬝ᵥ ((V⁻¹)ᵀ *ᵥ (V *ᵥ u)) := by
        rw [← Matrix.vecMul_transpose, ← Matrix.dotProduct_mulVec]
      rw [hT, hsym_inv, Matrix.mulVec_mulVec, hVinvV, Matrix.one_mulVec, dotProduct_comm]
    rw [h1, h2]
    ring
  rw [hquad] at hw_nonneg
  have ha0 : a ≠ 0 := ne_of_gt ha_pos
  have hmul := mul_nonneg (le_of_lt ha_pos) hw_nonneg
  have hsimp : a * (c + 2 * t * b + t ^ 2 * a) = c * a - b ^ 2 := by
    dsimp only [t]
    field_simp [ha0]
    ring
  rw [hsimp] at hmul
  linarith

end MatrixLemmas

/-! ## Part D: Misspecified Linear Bandit (`ε`-Band Optimism) -/

section MisspecifiedLinear

/-- `ε`-band consistent parameter set after rounds `< t`. -/
def epsBandConsistent {X : Type*} {d N : ℕ}
    (φ : X → Fin d → ℝ) (R : X → ℝ) (x : Fin N → X)
    (S ε : ℝ) (t : ℕ) : Set (Fin d → ℝ) :=
  {θ | θ ⬝ᵥ θ ≤ S ^ 2 ∧ ∀ s : Fin N, s.val < t → |θ ⬝ᵥ φ (x s) - R (x s)| ≤ ε}

/-- The true parameter `θ*` is ALWAYS inside the `ε`-band consistent set. -/
lemma theta_star_mem_epsBand {X : Type*} {d N : ℕ}
    (φ : X → Fin d → ℝ) (R : X → ℝ) (x : Fin N → X)
    (θ_star : Fin d → ℝ) (S ε : ℝ)
    (hS : θ_star ⬝ᵥ θ_star ≤ S ^ 2)
    (hmisspec : ∀ a : X, |R a - θ_star ⬝ᵥ φ a| ≤ ε)
    (t : ℕ) :
    θ_star ∈ epsBandConsistent φ R x S ε t := by
  refine ⟨hS, fun s _ => ?_⟩
  rw [abs_sub_comm]
  exact hmisspec (x s)

/-- Per-step regret bound under `ε`-band optimism:
`R(x*) - R(x_t) ≤ (θ̃_t - θ*) ⬝ᵥ φ(x_t) + 2ε`. -/
lemma epsBand_per_step_regret {X : Type*} {d : ℕ}
    (φ : X → Fin d → ℝ) (R : X → ℝ) (θ_star θ_tilde : Fin d → ℝ)
    (x_star x_t : X) (ε : ℝ)
    (hmisspec : ∀ a : X, |R a - θ_star ⬝ᵥ φ a| ≤ ε)
    (hopt : θ_star ⬝ᵥ φ x_star ≤ θ_tilde ⬝ᵥ φ x_t) :
    R x_star - R x_t ≤ (θ_tilde - θ_star) ⬝ᵥ φ x_t + 2 * ε := by
  have h1 : R x_star - θ_star ⬝ᵥ φ x_star ≤ ε := (abs_le.mp (hmisspec x_star)).2
  have h2 : -(R x_t - θ_star ⬝ᵥ φ x_t) ≤ ε := by linarith [(abs_le.mp (hmisspec x_t)).1]
  rw [sub_dotProduct]
  linarith

/-- Regularized Gram matrix on a finite sequence of `k` feature vectors `u : Fin K → Fin d → ℝ`. -/
def regGram {d K : ℕ} (lam : ℝ) (u : Fin K → Fin d → ℝ) (k : ℕ) : Matrix (Fin d) (Fin d) ℝ :=
  lam • (1 : Matrix (Fin d) (Fin d) ℝ) +
    ∑ j ∈ Finset.univ.filter (fun j : Fin K => j.val < k), Matrix.vecMulVec (u j) (u j)

lemma regGram_zero {d K : ℕ} (lam : ℝ) (u : Fin K → Fin d → ℝ) :
    regGram lam u 0 = lam • (1 : Matrix (Fin d) (Fin d) ℝ) := by
  simp [regGram]

lemma regGram_succ {d K : ℕ} (lam : ℝ) (u : Fin K → Fin d → ℝ) (k : Fin K) :
    regGram lam u (k.val + 1) = regGram lam u k.val + Matrix.vecMulVec (u k) (u k) := by
  unfold regGram
  have hset : Finset.univ.filter (fun j : Fin K => j.val < k.val + 1) =
      insert k (Finset.univ.filter (fun j : Fin K => j.val < k.val)) := by
    ext j
    simp only [mem_filter, mem_univ, true_and, mem_insert]
    constructor
    · intro h
      rcases Nat.lt_succ_iff_lt_or_eq.mp h with hlt | heq
      · exact Or.inr hlt
      · exact Or.inl (Fin.ext heq)
    · rintro (rfl | hlt)
      · exact Nat.lt_succ_self _
      · exact Nat.lt_succ_of_lt hlt
  have hnotmem : k ∉ Finset.univ.filter (fun j : Fin K => j.val < k.val) := by simp
  rw [hset, Finset.sum_insert hnotmem]
  abel

lemma regGram_posDef {d K : ℕ} {lam : ℝ} (hlam : 0 < lam)
    (u : Fin K → Fin d → ℝ) (k : ℕ) :
    (regGram lam u k).PosDef := by
  unfold regGram
  have h1 : (lam • (1 : Matrix (Fin d) (Fin d) ℝ)).PosDef := by
    apply Matrix.PosDef.of_dotProduct_mulVec_pos
    · ext i j; simp [Matrix.conjTranspose, Matrix.one_apply]
    · intro x hx
      simp only [star_trivial, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_smul, smul_eq_mul]
      have hxpos : 0 < x ⬝ᵥ x := by
        obtain ⟨i, hi⟩ : ∃ i, x i ≠ 0 := Function.ne_iff.mp hx
        exact Finset.sum_pos' (fun j _ => mul_self_nonneg (x j))
          ⟨i, Finset.mem_univ i, mul_self_pos.mpr hi⟩
      exact mul_pos hlam hxpos
  have h2 : (∑ j ∈ Finset.univ.filter (fun j : Fin K => j.val < k),
      Matrix.vecMulVec (u j) (u j)).PosSemidef := by
    apply Matrix.posSemidef_sum
    intro j _
    apply Matrix.PosSemidef.of_dotProduct_mulVec_nonneg
    · ext a b; simp [Matrix.conjTranspose, Matrix.vecMulVec_apply]
    · intro x
      have hmv : Matrix.vecMulVec (u j) (u j) *ᵥ x = (u j ⬝ᵥ x) • u j := by
        ext i
        simp only [Matrix.mulVec, Matrix.vecMulVec_apply, dotProduct, Pi.smul_apply, smul_eq_mul,
          Finset.sum_mul]
        refine Finset.sum_congr rfl fun l _ => by ring
      simp only [star_trivial, hmv, dotProduct_smul, smul_eq_mul, dotProduct_comm (u j) x]
      exact mul_self_nonneg _
  exact h1.add_posSemidef h2

lemma regGram_quadratic {d K : ℕ} (lam : ℝ) (u : Fin K → Fin d → ℝ) (k : ℕ) (δ : Fin d → ℝ) :
    δ ⬝ᵥ (regGram lam u k *ᵥ δ) =
      lam * (δ ⬝ᵥ δ) +
      ∑ j ∈ Finset.univ.filter (fun j : Fin K => j.val < k), (δ ⬝ᵥ u j) ^ 2 := by
  unfold regGram
  rw [Matrix.add_mulVec, dotProduct_add, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_smul,
    smul_eq_mul, Matrix.sum_mulVec, dotProduct_sum]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  have hmv : Matrix.vecMulVec (u j) (u j) *ᵥ δ = (u j ⬝ᵥ δ) • u j := by
    ext i
    simp only [Matrix.mulVec, Matrix.vecMulVec_apply, dotProduct, Pi.smul_apply, smul_eq_mul,
      Finset.sum_mul]
    refine Finset.sum_congr rfl fun l _ => by ring
  rw [hmv, dotProduct_smul, smul_eq_mul, dotProduct_comm (u j) δ, sq]

lemma regGram_trace {d K : ℕ} (lam : ℝ) (u : Fin K → Fin d → ℝ) :
    Matrix.trace (regGram lam u K) = (d : ℝ) * lam + ∑ j : Fin K, u j ⬝ᵥ u j := by
  unfold regGram
  have hall : Finset.univ.filter (fun j : Fin K => j.val < K) = Finset.univ := by
    ext j; simp
  rw [hall, Matrix.trace_add, Matrix.trace_smul, Matrix.trace_one, smul_eq_mul, Fintype.card_fin,
    mul_comm, Matrix.trace_sum]
  rfl

/-- **Master Subsequence Determinant Inequality (Pure Misspecification, `N`-independent!)**:
If `K` rounds have features `u_0, ..., u_{K-1}` (norm `≤ L`) and difference vectors
`δ_0, ..., δ_{K-1}` (norm `≤ 2S`) satisfying `|δ_k ⬝ᵥ u_j| ≤ 2ε` for all `j < k` and
`δ_k ⬝ᵥ u_k ≥ ω > 0`, then for EVERY `λ > 0`:
`∑_{k < K} log(1 + ω² / (4λS² + 4kε²)) ≤ d * log(1 + K*L² / (d*λ))`. -/
theorem master_subsequence_det_ineq {d K : ℕ} (hd : 0 < d)
    (u δ : Fin K → Fin d → ℝ) (S L ε ω lam : ℝ)
    (_hS : 0 ≤ S) (_hL : 0 ≤ L) (hε : 0 ≤ ε) (hω : 0 < ω) (hlam : 0 < lam)
    (hu : ∀ k : Fin K, u k ⬝ᵥ u k ≤ L ^ 2)
    (hδ : ∀ k : Fin K, δ k ⬝ᵥ δ k ≤ (2 * S) ^ 2)
    (hprev : ∀ j k : Fin K, j.val < k.val → |δ k ⬝ᵥ u j| ≤ 2 * ε)
    (hexc : ∀ k : Fin K, ω ≤ δ k ⬝ᵥ u k) :
    ∑ k : Fin K, Real.log (1 + ω ^ 2 / (4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2)) ≤
      (d : ℝ) * Real.log (1 + (K : ℝ) * L ^ 2 / ((d : ℝ) * lam)) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  -- Step 1: Lower bound `log(1 + u_kᵀ V_k⁻¹ u_k)` at each step `k`
  have hstep : ∀ k : Fin K,
      Real.log (1 + ω ^ 2 / (4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2)) ≤
      Real.log (1 + u k ⬝ᵥ ((regGram lam u k.val)⁻¹ *ᵥ u k)) := by
    intro k
    have hVk : (regGram lam u k.val).PosDef := regGram_posDef hlam u k.val
    have hcs := posDef_cauchy_schwarz hVk (δ k) (u k)
    have hquad_le : δ k ⬝ᵥ (regGram lam u k.val *ᵥ δ k) ≤
        4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2 := by
      rw [regGram_quadratic]
      have hterm1 : lam * (δ k ⬝ᵥ δ k) ≤ 4 * lam * S ^ 2 := by
        have := mul_le_mul_of_nonneg_left (hδ k) (le_of_lt hlam)
        have hring : lam * (2 * S) ^ 2 = 4 * lam * S ^ 2 := by ring
        linarith
      have hterm2 : ∑ j ∈ Finset.univ.filter (fun j : Fin K => j.val < k.val), (δ k ⬝ᵥ u j) ^ 2 ≤
          4 * (k.val : ℝ) * ε ^ 2 := by
        have hle : ∀ j ∈ Finset.univ.filter (fun j : Fin K => j.val < k.val),
            (δ k ⬝ᵥ u j) ^ 2 ≤ (2 * ε) ^ 2 := by
          intro j hj
          have hjk : j.val < k.val := (Finset.mem_filter.mp hj).2
          have habs := hprev j k hjk
          nlinarith [sq_abs (δ k ⬝ᵥ u j), abs_nonneg (δ k ⬝ᵥ u j)]
        have hcard : (Finset.univ.filter (fun j : Fin K => j.val < k.val)).card = k.val := by
          have : Finset.univ.filter (fun j : Fin K => j.val < k.val) =
              Finset.image (fun i : Fin k.val => (⟨i.val, lt_trans i.isLt k.isLt⟩ : Fin K)) Finset.univ := by
            ext j
            simp only [mem_filter, mem_univ, true_and, mem_image]
            constructor
            · intro hj
              exact ⟨⟨j.val, hj⟩, rfl⟩
            · rintro ⟨i, rfl⟩
              exact i.isLt
          rw [this, Finset.card_image_of_injective]
          · simp
          · intro a b hab
            exact Fin.ext (by simpa using congrArg Fin.val hab)
        calc
          ∑ j ∈ Finset.univ.filter (fun j : Fin K => j.val < k.val), (δ k ⬝ᵥ u j) ^ 2
              ≤ ∑ _j ∈ Finset.univ.filter (fun j : Fin K => j.val < k.val), (2 * ε) ^ 2 :=
                Finset.sum_le_sum hle
          _ = (k.val : ℝ) * (2 * ε) ^ 2 := by rw [Finset.sum_const, hcard, nsmul_eq_mul]
          _ = 4 * (k.val : ℝ) * ε ^ 2 := by ring
      linarith
    have hω_sq : ω ^ 2 ≤ (δ k ⬝ᵥ u k) ^ 2 := by nlinarith [hexc k]
    have hquad_pos : 0 < δ k ⬝ᵥ (regGram lam u k.val *ᵥ δ k) := by
      have hδne : δ k ≠ 0 := by
        intro h0
        have hhk := hexc k
        rw [h0, zero_dotProduct] at hhk
        linarith
      simpa using hVk.dotProduct_mulVec_pos hδne
    have hdenom_pos : 0 < 4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2 :=
      lt_of_lt_of_le hquad_pos hquad_le
    have hw_nonneg : 0 ≤ u k ⬝ᵥ ((regGram lam u k.val)⁻¹ *ᵥ u k) := by
      by_cases huk : u k = 0
      · rw [huk]; simp
      · exact le_of_lt (by simpa using hVk.inv.dotProduct_mulVec_pos huk)
    have hfrac : ω ^ 2 / (4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2) ≤
        u k ⬝ᵥ ((regGram lam u k.val)⁻¹ *ᵥ u k) := by
      rw [div_le_iff₀ hdenom_pos]
      have h1 : ω ^ 2 ≤ (δ k ⬝ᵥ (regGram lam u k.val *ᵥ δ k)) *
          (u k ⬝ᵥ ((regGram lam u k.val)⁻¹ *ᵥ u k)) := le_trans hω_sq hcs
      have h2 : (δ k ⬝ᵥ (regGram lam u k.val *ᵥ δ k)) *
          (u k ⬝ᵥ ((regGram lam u k.val)⁻¹ *ᵥ u k)) ≤
          (4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2) *
          (u k ⬝ᵥ ((regGram lam u k.val)⁻¹ *ᵥ u k)) :=
        mul_le_mul_of_nonneg_right hquad_le hw_nonneg
      linarith
    apply Real.log_le_log (by positivity)
    linarith
  -- Step 2: Telescoping log det identity `∑_{k < K} log(1 + w_k²) = log(det V_K) - log(det V_0)`
  have htelescope : ∀ m : ℕ, m ≤ K →
      ∑ k ∈ Finset.univ.filter (fun k : Fin K => k.val < m),
        Real.log (1 + u k ⬝ᵥ ((regGram lam u k.val)⁻¹ *ᵥ u k)) =
      Real.log (regGram lam u m).det - Real.log (regGram lam u 0).det := by
    intro m
    induction m with
    | zero =>
      intro _; simp
    | succ m ih =>
      intro hm
      let k₀ : Fin K := ⟨m, hm⟩
      have hset : Finset.univ.filter (fun k : Fin K => k.val < m + 1) =
          insert k₀ (Finset.univ.filter (fun k : Fin K => k.val < m)) := by
        ext j
        simp only [mem_filter, mem_univ, true_and, mem_insert]
        constructor
        · intro h
          rcases Nat.lt_succ_iff_lt_or_eq.mp h with hlt | heq
          · exact Or.inr hlt
          · exact Or.inl (Fin.ext heq)
        · rintro (rfl | hlt)
          · exact Nat.lt_succ_self _
          · exact Nat.lt_succ_of_lt hlt
      have hnotmem : k₀ ∉ Finset.univ.filter (fun k : Fin K => k.val < m) := by simp [k₀]
      rw [hset, Finset.sum_insert hnotmem, ih (Nat.le_of_succ_le hm)]
      have hVm : (regGram lam u m).PosDef := regGram_posDef hlam u m
      have hdet_step : (regGram lam u (m + 1)).det =
          (regGram lam u m).det * (1 + u k₀ ⬝ᵥ ((regGram lam u m)⁻¹ *ᵥ u k₀)) := by
        have hsucc : regGram lam u (m + 1) = regGram lam u m + Matrix.vecMulVec (u k₀) (u k₀) :=
          regGram_succ lam u k₀
        rw [hsucc]
        exact posDef_det_add_vecMulVec hVm (u k₀)
      have hw_nonneg : 0 ≤ u k₀ ⬝ᵥ ((regGram lam u m)⁻¹ *ᵥ u k₀) := by
        by_cases huk : u k₀ = 0
        · rw [huk]; simp
        · exact le_of_lt (by simpa using hVm.inv.dotProduct_mulVec_pos huk)
      have hlog_step : Real.log (regGram lam u (m + 1)).det =
          Real.log (regGram lam u m).det + Real.log (1 + u k₀ ⬝ᵥ ((regGram lam u m)⁻¹ *ᵥ u k₀)) := by
        rw [hdet_step, Real.log_mul (ne_of_gt hVm.det_pos) (by linarith)]
      have : k₀.val = m := rfl
      rw [this]
      linarith
  have hall : Finset.univ.filter (fun k : Fin K => k.val < K) = Finset.univ := by
    ext k; simp
  have htelK := htelescope K le_rfl
  rw [hall] at htelK
  -- Step 3: Upper bound `log(det V_K) - log(det V_0)` via trace AM-GM
  have hdet0 : Real.log (regGram lam u 0).det = (d : ℝ) * Real.log lam := by
    rw [regGram_zero, Matrix.det_smul, Matrix.det_one, mul_one, Fintype.card_fin, Real.log_pow]
  have hVK : (regGram lam u K).PosDef := regGram_posDef hlam u K
  have htr_le : Matrix.trace (regGram lam u K) / (d : ℝ) ≤ lam + (K : ℝ) * L ^ 2 / (d : ℝ) := by
    rw [regGram_trace]
    have hsum : ∑ j : Fin K, u j ⬝ᵥ u j ≤ (K : ℝ) * L ^ 2 := by
      calc
        ∑ j : Fin K, u j ⬝ᵥ u j ≤ ∑ _j : Fin K, L ^ 2 := Finset.sum_le_sum (fun j _ => hu j)
        _ = (K : ℝ) * L ^ 2 := by simp
    have hdiv : ((d : ℝ) * lam + ∑ j : Fin K, u j ⬝ᵥ u j) / (d : ℝ) ≤
        ((d : ℝ) * lam + (K : ℝ) * L ^ 2) / (d : ℝ) := by gcongr
    calc
      ((d : ℝ) * lam + ∑ j : Fin K, u j ⬝ᵥ u j) / (d : ℝ)
          ≤ ((d : ℝ) * lam + (K : ℝ) * L ^ 2) / (d : ℝ) := hdiv
      _ = lam + (K : ℝ) * L ^ 2 / (d : ℝ) := by
            field_simp [ne_of_gt hd_pos]
  have htr_pos : 0 < Matrix.trace (regGram lam u K) / (d : ℝ) := by
    have h1 : 0 < Matrix.trace (regGram lam u K) := by
      rw [hVK.isHermitian.trace_eq_sum_eigenvalues]
      exact Finset.sum_pos (fun i _ => hVK.eigenvalues_pos i) ⟨⟨0, hd⟩, Finset.mem_univ _⟩
    exact div_pos h1 hd_pos
  calc
    ∑ k : Fin K, Real.log (1 + ω ^ 2 / (4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2))
        ≤ ∑ k : Fin K, Real.log (1 + u k ⬝ᵥ ((regGram lam u k.val)⁻¹ *ᵥ u k)) :=
          Finset.sum_le_sum fun k _ => hstep k
    _ = Real.log (regGram lam u K).det - (d : ℝ) * Real.log lam := by rw [htelK, hdet0]
    _ ≤ (d : ℝ) * Real.log (Matrix.trace (regGram lam u K) / (d : ℝ)) - (d : ℝ) * Real.log lam := by
          linarith [posDef_log_det_le_trace hd hVK]
    _ ≤ (d : ℝ) * Real.log (lam + (K : ℝ) * L ^ 2 / (d : ℝ)) - (d : ℝ) * Real.log lam := by
          have := Real.log_le_log htr_pos htr_le
          nlinarith
    _ = (d : ℝ) * Real.log ((lam + (K : ℝ) * L ^ 2 / (d : ℝ)) / lam) := by
          rw [← mul_sub, ← Real.log_div (by positivity) (ne_of_gt hlam)]
    _ = (d : ℝ) * Real.log (1 + (K : ℝ) * L ^ 2 / ((d : ℝ) * lam)) := by
          congr 2
          field_simp [ne_of_gt hlam, ne_of_gt hd_pos]

/-- Elementary telescoping lower bound:
for `a > 0` and any `K : ℕ`, `a * log(1 + K / (a + 1)) ≤ ∑_{k < K} log(1 + a / (k + 1))`. -/
lemma sum_log_one_add_div_ge (a : ℝ) (ha : 0 < a) (K : ℕ) :
    a * Real.log (1 + (K : ℝ) / (a + 1)) ≤
      ∑ k : Fin K, Real.log (1 + a / ((k.val : ℝ) + 1)) := by
  -- For each `k`, `log(1 + a/(k+1)) ≥ a/(k+1+a) ≥ a * (log(k+2+a) - log(k+1+a))`
  have hterm : ∀ k : Fin K,
      a * (Real.log ((k.val : ℝ) + 2 + a) - Real.log ((k.val : ℝ) + 1 + a)) ≤
      Real.log (1 + a / ((k.val : ℝ) + 1)) := by
    intro k
    have hk1 : (0 : ℝ) < (k.val : ℝ) + 1 := by positivity
    have hka : (0 : ℝ) < (k.val : ℝ) + 1 + a := by positivity
    have hka2 : (0 : ℝ) < (k.val : ℝ) + 2 + a := by positivity
    -- (1) `log(1 + u) ≥ u / (1 + u)` for `u = a / (k + 1)`
    have h1 : a / ((k.val : ℝ) + 1 + a) ≤ Real.log (1 + a / ((k.val : ℝ) + 1)) := by
      have hsub := Real.log_le_sub_one_of_pos (show 0 < 1 / (1 + a / ((k.val : ℝ) + 1)) by positivity)
      rw [Real.log_div one_ne_zero (by positivity), Real.log_one, zero_sub] at hsub
      have halg : 1 - 1 / (1 + a / ((k.val : ℝ) + 1)) = a / ((k.val : ℝ) + 1 + a) := by
        field_simp [ne_of_gt hk1, ne_of_gt hka]
        ring
      linarith
    -- (2) `log(k+2+a) - log(k+1+a) = log(1 + 1/(k+1+a)) ≤ 1/(k+1+a)`
    have h2 : Real.log ((k.val : ℝ) + 2 + a) - Real.log ((k.val : ℝ) + 1 + a) ≤
        1 / ((k.val : ℝ) + 1 + a) := by
      rw [← Real.log_div (ne_of_gt hka2) (ne_of_gt hka)]
      have hdiv : ((k.val : ℝ) + 2 + a) / ((k.val : ℝ) + 1 + a) =
          1 + 1 / ((k.val : ℝ) + 1 + a) := by
        field_simp [ne_of_gt hka]
        ring
      rw [hdiv]
      linarith [Real.log_le_sub_one_of_pos (show 0 < 1 + 1 / ((k.val : ℝ) + 1 + a) by positivity)]
    have h3 : a * (Real.log ((k.val : ℝ) + 2 + a) - Real.log ((k.val : ℝ) + 1 + a)) ≤
        a / ((k.val : ℝ) + 1 + a) := by
      have := mul_le_mul_of_nonneg_left h2 (le_of_lt ha)
      rwa [mul_one_div] at this
    exact le_trans h3 h1
  -- Telescope the LHS sum over `Fin K`
  have htel : ∀ M : ℕ, ∑ k : Fin M, (Real.log ((k.val : ℝ) + 2 + a) - Real.log ((k.val : ℝ) + 1 + a)) =
      Real.log ((M : ℝ) + 1 + a) - Real.log (1 + a) := by
    intro M
    induction M with
    | zero => simp
    | succ n ih =>
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.val_castSucc, Fin.val_last, Nat.cast_add, Nat.cast_one]
      rw [ih]
      ring
  have hlog_eq : Real.log ((K : ℝ) + 1 + a) - Real.log (1 + a) =
      Real.log (1 + (K : ℝ) / (a + 1)) := by
    rw [← Real.log_div (by positivity) (by positivity)]
    have hring : ((K : ℝ) + 1 + a) / (1 + a) = 1 + (K : ℝ) / (a + 1) := by
      have ha1 : (1 + a : ℝ) ≠ 0 := by positivity
      have ha1' : (a + 1 : ℝ) ≠ 0 := by positivity
      field_simp [ha1, ha1']
      ring
    rw [hring]
  calc
    a * Real.log (1 + (K : ℝ) / (a + 1))
        = a * ∑ k : Fin K, (Real.log ((k.val : ℝ) + 2 + a) - Real.log ((k.val : ℝ) + 1 + a)) := by
          rw [htel K, hlog_eq]
    _ = ∑ k : Fin K, a * (Real.log ((k.val : ℝ) + 2 + a) - Real.log ((k.val : ℝ) + 1 + a)) := by
          rw [Finset.mul_sum]
    _ ≤ ∑ k : Fin K, Real.log (1 + a / ((k.val : ℝ) + 1)) :=
          Finset.sum_le_sum fun k _ => hterm k

/-- **Telescoping Exceedance Inequality** (setting `λ = ε² / S²` in `master_subsequence_det_ineq`):
for `ε > 0, S > 0, ω > 0` and `a = ω² / (4 ε²)`, any `K` exceedances satisfy:
`a * log(1 + K / (a + 1)) ≤ d * log(1 + K * S² * L² / (d * ε²))`. -/
theorem subsequence_telescoping_bound {d K : ℕ} (hd : 0 < d)
    (u δ : Fin K → Fin d → ℝ) (S L ε ω : ℝ)
    (hS : 0 < S) (hL : 0 ≤ L) (hε : 0 < ε) (hω : 0 < ω)
    (hu : ∀ k : Fin K, u k ⬝ᵥ u k ≤ L ^ 2)
    (hδ : ∀ k : Fin K, δ k ⬝ᵥ δ k ≤ (2 * S) ^ 2)
    (hprev : ∀ j k : Fin K, j.val < k.val → |δ k ⬝ᵥ u j| ≤ 2 * ε)
    (hexc : ∀ k : Fin K, ω ≤ δ k ⬝ᵥ u k) :
    let a : ℝ := ω ^ 2 / (4 * ε ^ 2)
    a * Real.log (1 + (K : ℝ) / (a + 1)) ≤
      (d : ℝ) * Real.log (1 + (K : ℝ) * S ^ 2 * L ^ 2 / ((d : ℝ) * ε ^ 2)) := by
  intro a
  have ha : 0 < a := by positivity
  let lam : ℝ := ε ^ 2 / S ^ 2
  have hlam : 0 < lam := by positivity
  have hmaster := master_subsequence_det_ineq hd u δ S L ε ω lam
    (le_of_lt hS) hL (le_of_lt hε) hω hlam hu hδ hprev hexc
  have hlam_eq : ∀ k : Fin K,
      ω ^ 2 / (4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2) = a / ((k.val : ℝ) + 1) := by
    intro k
    dsimp only [a, lam]
    have hS0 : S ^ 2 ≠ 0 := ne_of_gt (sq_pos_of_pos hS)
    have hε0 : ε ^ 2 ≠ 0 := ne_of_gt (sq_pos_of_pos hε)
    have hk0 : ((k.val : ℝ) + 1) ≠ 0 := by positivity
    field_simp [hS0, hε0, hk0]
    ring
  have hrhs_eq : (K : ℝ) * L ^ 2 / ((d : ℝ) * lam) =
      (K : ℝ) * S ^ 2 * L ^ 2 / ((d : ℝ) * ε ^ 2) := by
    dsimp only [lam]
    have hS0 : S ^ 2 ≠ 0 := ne_of_gt (sq_pos_of_pos hS)
    have hε0 : ε ^ 2 ≠ 0 := ne_of_gt (sq_pos_of_pos hε)
    have hd0 : (d : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr hd)
    field_simp [hS0, hε0, hd0]
  calc
    a * Real.log (1 + (K : ℝ) / (a + 1))
        ≤ ∑ k : Fin K, Real.log (1 + a / ((k.val : ℝ) + 1)) := sum_log_one_add_div_ge a ha K
    _ = ∑ k : Fin K, Real.log (1 + ω ^ 2 / (4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2)) := by
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [hlam_eq k]
    _ ≤ (d : ℝ) * Real.log (1 + (K : ℝ) * L ^ 2 / ((d : ℝ) * lam)) := hmaster
    _ = (d : ℝ) * Real.log (1 + (K : ℝ) * S ^ 2 * L ^ 2 / ((d : ℝ) * ε ^ 2)) := by rw [hrhs_eq]

/-- **Explicit `N`-Independent Exceedance Bound at `ω = 2√2 ε √d` (`a = 2d`)**:
Whenever `ω² ≥ 8 d ε²`, the number of exceedances `K` is bounded INDEPENDENTLY OF `N` by
`K ≤ (2d + 1)² S² L² / (d ε²)`. -/
theorem subsequence_count_bound_two_d {d K : ℕ} (hd : 0 < d)
    (u δ : Fin K → Fin d → ℝ) (S L ε ω : ℝ)
    (hS : 0 < S) (hL : 0 ≤ L) (hε : 0 < ε) (hω : 0 < ω)
    (hω_ge : 8 * (d : ℝ) * ε ^ 2 ≤ ω ^ 2)
    (hu : ∀ k : Fin K, u k ⬝ᵥ u k ≤ L ^ 2)
    (hδ : ∀ k : Fin K, δ k ⬝ᵥ δ k ≤ (2 * S) ^ 2)
    (hprev : ∀ j k : Fin K, j.val < k.val → |δ k ⬝ᵥ u j| ≤ 2 * ε)
    (hexc : ∀ k : Fin K, ω ≤ δ k ⬝ᵥ u k) :
    (K : ℝ) ≤ (2 * (d : ℝ) + 1) ^ 2 * S ^ 2 * L ^ 2 / ((d : ℝ) * ε ^ 2) := by
  -- Use `ω' = √(8 d ε²) ≤ ω`, which has `a' = 2 d`
  let ω' : ℝ := Real.sqrt (8 * (d : ℝ) * ε ^ 2)
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hω'_sq : ω' ^ 2 = 8 * (d : ℝ) * ε ^ 2 := Real.sq_sqrt (by positivity)
  have hω'_pos : 0 < ω' := Real.sqrt_pos.mpr (by positivity)
  have hω'_le : ω' ≤ ω := by
    rw [← Real.sqrt_sq (le_of_lt hω)]
    exact Real.sqrt_le_sqrt hω_ge
  have hexc' : ∀ k : Fin K, ω' ≤ δ k ⬝ᵥ u k := fun k => le_trans hω'_le (hexc k)
  have htel := subsequence_telescoping_bound hd u δ S L ε ω' hS hL hε hω'_pos hu hδ hprev hexc'
  dsimp only at htel
  have ha_eq : ω' ^ 2 / (4 * ε ^ 2) = 2 * (d : ℝ) := by
    rw [hω'_sq]
    have hε0 : ε ^ 2 ≠ 0 := ne_of_gt (sq_pos_of_pos hε)
    field_simp [hε0]
    ring
  rw [ha_eq] at htel
  -- `2 d log(1 + K/(2d+1)) ≤ d log(1 + K S² L² / (d ε²))`
  -- Divide by `d > 0`: `log((1 + K/(2d+1))^2) ≤ log(1 + K S² L² / (d ε²))`
  have hlog2 : Real.log ((1 + (K : ℝ) / (2 * (d : ℝ) + 1)) ^ 2) ≤
      Real.log (1 + (K : ℝ) * S ^ 2 * L ^ 2 / ((d : ℝ) * ε ^ 2)) := by
    rw [Real.log_pow]
    push_cast
    nlinarith
  have hsq : (1 + (K : ℝ) / (2 * (d : ℝ) + 1)) ^ 2 ≤
      1 + (K : ℝ) * S ^ 2 * L ^ 2 / ((d : ℝ) * ε ^ 2) := by
    exact (Real.log_le_log_iff (by positivity) (by positivity)).mp hlog2
  by_cases hK : K = 0
  · subst hK; simp; positivity
  have hK_pos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hK)
  have h2d1_pos : (0 : ℝ) < 2 * (d : ℝ) + 1 := by positivity
  have hquad : ((K : ℝ) / (2 * (d : ℝ) + 1)) ^ 2 ≤ (K : ℝ) * S ^ 2 * L ^ 2 / ((d : ℝ) * ε ^ 2) := by
    have h1 : 0 ≤ 2 * ((K : ℝ) / (2 * (d : ℝ) + 1)) := by positivity
    nlinarith
  have hmul : (K : ℝ) ^ 2 ≤
      (K : ℝ) * ((2 * (d : ℝ) + 1) ^ 2 * S ^ 2 * L ^ 2 / ((d : ℝ) * ε ^ 2)) := by
    rw [div_pow, div_le_iff₀ (sq_pos_of_pos h2d1_pos)] at hquad
    calc
      (K : ℝ) ^ 2 ≤ (K : ℝ) * S ^ 2 * L ^ 2 / ((d : ℝ) * ε ^ 2) * (2 * (d : ℝ) + 1) ^ 2 := hquad
      _ = (K : ℝ) * ((2 * (d : ℝ) + 1) ^ 2 * S ^ 2 * L ^ 2 / ((d : ℝ) * ε ^ 2)) := by ring
  nlinarith

/-- Helper: extracting an order-preserving enumeration of any `s : Finset (Fin N)`. -/
lemma finset_order_enum {N : ℕ} (s : Finset (Fin N)) :
    ∃ e : Fin s.card → Fin N,
      (∀ k, e k ∈ s) ∧ (∀ j k : Fin s.card, j.val < k.val → (e j).val < (e k).val) := by
  let emb := s.orderEmbOfFin rfl
  refine ⟨fun k => emb k, fun k => Finset.orderEmbOfFin_mem s rfl k, fun j k hjk => ?_⟩
  exact emb.strictMono hjk

/-- **General Misspecified Linear Bandit Regret Bound (via Master Determinant Inequality)**:
Under `ε`-band optimism (`θ̃_t ∈ Θ_{t-1}^∞(ε)`), for ANY threshold `ω > 0`, `λ > 0`, and
integer `K₀ : ℕ` such that
`d * log(1 + K₀ * L² / (d * λ)) < ∑_{k < K₀} log(1 + ω² / (4λS² + 4kε²))`,
the number of rounds with `(θ̃_t - θ*) ⬝ᵥ φ(x_t) ≥ ω` is strictly less than `K₀`, and
total regret over `N` episodes satisfies:
`∑_t (R(x*) - R(x_t)) ≤ (K₀ - 1) * Δ + N * (2ε + ω)`. -/
theorem misspecified_linear_regret_bound {X : Type*} {d N : ℕ} (hd : 0 < d)
    (φ : X → Fin d → ℝ) (R : X → ℝ) (θ_star : Fin d → ℝ)
    (x : Fin N → X) (θ_tilde : Fin N → Fin d → ℝ) (x_star : X)
    (S L ε Δ ω lam : ℝ) (K₀ : ℕ)
    (hS : 0 ≤ S) (hL : 0 ≤ L) (hε : 0 ≤ ε) (hΔ : 0 ≤ Δ) (hω : 0 < ω) (hlam : 0 < lam)
    (hφ : ∀ a : X, φ a ⬝ᵥ φ a ≤ L ^ 2)
    (hθ_star_norm : θ_star ⬝ᵥ θ_star ≤ S ^ 2)
    (hmisspec : ∀ a : X, |R a - θ_star ⬝ᵥ φ a| ≤ ε)
    (hrange : ∀ a : X, R x_star - R a ≤ Δ)
    (hcons : ∀ t : Fin N, θ_tilde t ∈ epsBandConsistent φ R x S ε t.val)
    (hopt : ∀ t : Fin N, θ_star ⬝ᵥ φ x_star ≤ θ_tilde t ⬝ᵥ φ (x t))
    (hK₀ : (d : ℝ) * Real.log (1 + (K₀ : ℝ) * L ^ 2 / ((d : ℝ) * lam)) <
      ∑ k : Fin K₀, Real.log (1 + ω ^ 2 / (4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2))) :
    ∑ t : Fin N, (R x_star - R (x t)) ≤ ((K₀ - 1 : ℕ) : ℝ) * Δ + (N : ℝ) * (2 * ε + ω) := by
  classical
  let bad := Finset.univ.filter (fun t : Fin N => ω ≤ (θ_tilde t - θ_star) ⬝ᵥ φ (x t))
  -- First prove `bad.card < K₀`
  have hbad_lt : bad.card < K₀ := by
    by_contra hge
    push Not at hge
    rcases finset_order_enum bad with ⟨e, he_mem, he_mono⟩
    -- Take the first `K₀` elements of `bad`
    let f : Fin K₀ → Fin N := fun k => e ⟨k.val, lt_of_lt_of_le k.isLt hge⟩
    let u : Fin K₀ → Fin d → ℝ := fun k => φ (x (f k))
    let δ : Fin K₀ → Fin d → ℝ := fun k => θ_tilde (f k) - θ_star
    have hu : ∀ k : Fin K₀, u k ⬝ᵥ u k ≤ L ^ 2 := fun k => hφ (x (f k))
    have hδ : ∀ k : Fin K₀, δ k ⬝ᵥ δ k ≤ (2 * S) ^ 2 := by
      intro k
      have h1 : θ_tilde (f k) ⬝ᵥ θ_tilde (f k) ≤ S ^ 2 := (hcons (f k)).1
      have h2 : θ_star ⬝ᵥ θ_star ≤ S ^ 2 := hθ_star_norm
      have hsum_nonneg : 0 ≤ (θ_tilde (f k) + θ_star) ⬝ᵥ (θ_tilde (f k) + θ_star) :=
        Finset.sum_nonneg fun i _ => mul_self_nonneg _
      have hpar : (θ_tilde (f k) - θ_star) ⬝ᵥ (θ_tilde (f k) - θ_star) +
          (θ_tilde (f k) + θ_star) ⬝ᵥ (θ_tilde (f k) + θ_star) =
          2 * (θ_tilde (f k) ⬝ᵥ θ_tilde (f k)) + 2 * (θ_star ⬝ᵥ θ_star) := by
        simp only [sub_dotProduct, dotProduct_sub, add_dotProduct, dotProduct_add,
          dotProduct_comm θ_star (θ_tilde (f k))]
        ring
      dsimp only [δ]
      nlinarith
    have hprev : ∀ j k : Fin K₀, j.val < k.val → |δ k ⬝ᵥ u j| ≤ 2 * ε := by
      intro j k hjk
      have hlt : (f j).val < (f k).val := he_mono ⟨j.val, lt_of_lt_of_le j.isLt hge⟩
        ⟨k.val, lt_of_lt_of_le k.isLt hge⟩ hjk
      have h1 : |θ_tilde (f k) ⬝ᵥ φ (x (f j)) - R (x (f j))| ≤ ε := (hcons (f k)).2 (f j) hlt
      have h2 : |R (x (f j)) - θ_star ⬝ᵥ φ (x (f j))| ≤ ε := hmisspec (x (f j))
      have htri : |θ_tilde (f k) ⬝ᵥ φ (x (f j)) - θ_star ⬝ᵥ φ (x (f j))| ≤
          |θ_tilde (f k) ⬝ᵥ φ (x (f j)) - R (x (f j))| + |R (x (f j)) - θ_star ⬝ᵥ φ (x (f j))| := by
        have : θ_tilde (f k) ⬝ᵥ φ (x (f j)) - θ_star ⬝ᵥ φ (x (f j)) =
            (θ_tilde (f k) ⬝ᵥ φ (x (f j)) - R (x (f j))) +
            (R (x (f j)) - θ_star ⬝ᵥ φ (x (f j))) := by ring
        rw [this]
        exact abs_add_le _ _
      dsimp only [δ, u]
      rw [sub_dotProduct]
      linarith
    have hexc : ∀ k : Fin K₀, ω ≤ δ k ⬝ᵥ u k := by
      intro k
      have hmem := he_mem ⟨k.val, lt_of_lt_of_le k.isLt hge⟩
      exact (Finset.mem_filter.mp hmem).2
    have hmaster := master_subsequence_det_ineq hd u δ S L ε ω lam hS hL hε hω hlam hu hδ hprev hexc
    linarith
  have hbad_le : bad.card ≤ K₀ - 1 := Nat.le_sub_one_of_lt hbad_lt
  -- Sum per-step regret over `bad` (capped by `Δ`) and complement (bounded by `2ε + ω`)
  have hstep : ∀ t : Fin N,
      R x_star - R (x t) ≤ (if t ∈ bad then Δ else 0) + (2 * ε + ω) := by
    intro t
    by_cases ht : t ∈ bad
    · simp only [ht, ↓reduceIte]
      have h1 := hrange (x t)
      linarith
    · simp only [ht, ↓reduceIte, zero_add]
      have hlt : (θ_tilde t - θ_star) ⬝ᵥ φ (x t) < ω := by
        have : ¬ (ω ≤ (θ_tilde t - θ_star) ⬝ᵥ φ (x t)) := by simpa [bad] using ht
        linarith
      have hreg := epsBand_per_step_regret φ R θ_star (θ_tilde t) x_star (x t) ε hmisspec (hopt t)
      linarith
  calc
    ∑ t : Fin N, (R x_star - R (x t))
        ≤ ∑ t : Fin N, ((if t ∈ bad then Δ else 0) + (2 * ε + ω)) :=
          Finset.sum_le_sum fun t _ => hstep t
    _ = (∑ t : Fin N, (if t ∈ bad then Δ else 0)) + ∑ _t : Fin N, (2 * ε + ω) :=
          Finset.sum_add_distrib
    _ = (bad.card : ℝ) * Δ + (N : ℝ) * (2 * ε + ω) := by
          congr 1
          · rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul,
              Finset.filter_mem_eq_inter, Finset.univ_inter]
          · simp; ring
    _ ≤ ((K₀ - 1 : ℕ) : ℝ) * Δ + (N : ℝ) * (2 * ε + ω) := by
          gcongr

/-- **Closed-Form `N`-Independent Constant + Linear-in-`N` Regret Bound (at `ω = 2√2 ε √d`)**:
For ANY horizon `N`, `ε`-band optimism achieves:
`Reg_N ≤ ((2d + 1)² S² L² / (d ε²)) * Δ + N * (2ε + 2√(2d) ε)`,
showing `O(√d * ε)` per-episode asymptotic regret with NO `log N` factor. -/
theorem misspecified_linear_regret_asymptotic_sqrt_d {X : Type*} {d N : ℕ} (hd : 0 < d)
    (φ : X → Fin d → ℝ) (R : X → ℝ) (θ_star : Fin d → ℝ)
    (x : Fin N → X) (θ_tilde : Fin N → Fin d → ℝ) (x_star : X)
    (S L ε Δ : ℝ)
    (hS : 0 < S) (hL : 0 ≤ L) (hε : 0 < ε) (hΔ : 0 ≤ Δ)
    (hφ : ∀ a : X, φ a ⬝ᵥ φ a ≤ L ^ 2)
    (hθ_star_norm : θ_star ⬝ᵥ θ_star ≤ S ^ 2)
    (hmisspec : ∀ a : X, |R a - θ_star ⬝ᵥ φ a| ≤ ε)
    (hrange : ∀ a : X, R x_star - R a ≤ Δ)
    (hcons : ∀ t : Fin N, θ_tilde t ∈ epsBandConsistent φ R x S ε t.val)
    (hopt : ∀ t : Fin N, θ_star ⬝ᵥ φ x_star ≤ θ_tilde t ⬝ᵥ φ (x t)) :
    ∑ t : Fin N, (R x_star - R (x t)) ≤
      ((2 * (d : ℝ) + 1) ^ 2 * S ^ 2 * L ^ 2 / ((d : ℝ) * ε ^ 2)) * Δ +
      (N : ℝ) * (2 * ε + Real.sqrt (8 * (d : ℝ) * ε ^ 2)) := by
  classical
  let ω : ℝ := Real.sqrt (8 * (d : ℝ) * ε ^ 2)
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hω_pos : 0 < ω := Real.sqrt_pos.mpr (by positivity)
  have hω_sq : 8 * (d : ℝ) * ε ^ 2 ≤ ω ^ 2 := le_of_eq (Real.sq_sqrt (by positivity)).symm
  let bad := Finset.univ.filter (fun t : Fin N => ω ≤ (θ_tilde t - θ_star) ⬝ᵥ φ (x t))
  have hbad_le : (bad.card : ℝ) ≤ (2 * (d : ℝ) + 1) ^ 2 * S ^ 2 * L ^ 2 / ((d : ℝ) * ε ^ 2) := by
    rcases finset_order_enum bad with ⟨e, he_mem, he_mono⟩
    let u : Fin bad.card → Fin d → ℝ := fun k => φ (x (e k))
    let δ : Fin bad.card → Fin d → ℝ := fun k => θ_tilde (e k) - θ_star
    apply subsequence_count_bound_two_d hd u δ S L ε ω hS hL hε hω_pos hω_sq
    · intro k; exact hφ (x (e k))
    · intro k
      have h1 : θ_tilde (e k) ⬝ᵥ θ_tilde (e k) ≤ S ^ 2 := (hcons (e k)).1
      have h2 : θ_star ⬝ᵥ θ_star ≤ S ^ 2 := hθ_star_norm
      have hsum_nonneg : 0 ≤ (θ_tilde (e k) + θ_star) ⬝ᵥ (θ_tilde (e k) + θ_star) :=
        Finset.sum_nonneg fun i _ => mul_self_nonneg _
      have hpar : (θ_tilde (e k) - θ_star) ⬝ᵥ (θ_tilde (e k) - θ_star) +
          (θ_tilde (e k) + θ_star) ⬝ᵥ (θ_tilde (e k) + θ_star) =
          2 * (θ_tilde (e k) ⬝ᵥ θ_tilde (e k)) + 2 * (θ_star ⬝ᵥ θ_star) := by
        simp only [sub_dotProduct, dotProduct_sub, add_dotProduct, dotProduct_add,
          dotProduct_comm θ_star (θ_tilde (e k))]
        ring
      dsimp only [δ]; nlinarith
    · intro j k hjk
      have hlt : (e j).val < (e k).val := he_mono j k hjk
      have h1 : |θ_tilde (e k) ⬝ᵥ φ (x (e j)) - R (x (e j))| ≤ ε := (hcons (e k)).2 (e j) hlt
      have h2 : |R (x (e j)) - θ_star ⬝ᵥ φ (x (e j))| ≤ ε := hmisspec (x (e j))
      have htri : |θ_tilde (e k) ⬝ᵥ φ (x (e j)) - θ_star ⬝ᵥ φ (x (e j))| ≤
          |θ_tilde (e k) ⬝ᵥ φ (x (e j)) - R (x (e j))| + |R (x (e j)) - θ_star ⬝ᵥ φ (x (e j))| := by
        have : θ_tilde (e k) ⬝ᵥ φ (x (e j)) - θ_star ⬝ᵥ φ (x (e j)) =
            (θ_tilde (e k) ⬝ᵥ φ (x (e j)) - R (x (e j))) +
            (R (x (e j)) - θ_star ⬝ᵥ φ (x (e j))) := by ring
        rw [this]; exact abs_add_le _ _
      dsimp only [δ, u]; rw [sub_dotProduct]; linarith
    · intro k; exact (Finset.mem_filter.mp (he_mem k)).2
  have hstep : ∀ t : Fin N,
      R x_star - R (x t) ≤ (if t ∈ bad then Δ else 0) + (2 * ε + ω) := by
    intro t
    by_cases ht : t ∈ bad
    · simp only [ht, ↓reduceIte]; linarith [hrange (x t)]
    · simp only [ht, ↓reduceIte, zero_add]
      have hlt : (θ_tilde t - θ_star) ⬝ᵥ φ (x t) < ω := by
        have : ¬ (ω ≤ (θ_tilde t - θ_star) ⬝ᵥ φ (x t)) := by simpa [bad] using ht
        linarith
      linarith [epsBand_per_step_regret φ R θ_star (θ_tilde t) x_star (x t) ε hmisspec (hopt t)]
  calc
    ∑ t : Fin N, (R x_star - R (x t))
        ≤ ∑ t : Fin N, ((if t ∈ bad then Δ else 0) + (2 * ε + ω)) :=
          Finset.sum_le_sum fun t _ => hstep t
    _ = (bad.card : ℝ) * Δ + (N : ℝ) * (2 * ε + ω) := by
          rw [Finset.sum_add_distrib, Finset.sum_ite, Finset.sum_const_zero, add_zero,
            Finset.sum_const, nsmul_eq_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
            nsmul_eq_mul, Finset.filter_mem_eq_inter, Finset.univ_inter]
    _ ≤ ((2 * (d : ℝ) + 1) ^ 2 * S ^ 2 * L ^ 2 / ((d : ℝ) * ε ^ 2)) * Δ +
          (N : ℝ) * (2 * ε + ω) := by gcongr

/-- **Logarithmic-`K₀` Finite-`N` Regret Bound (Pure Misspecification)**:
Setting `λ = ω² / (8 S²)` in `misspecified_linear_regret_bound`:
whenever `8 * (K₀ - 1) * ε² ≤ ω²` and `d * log(1 + 8 * K₀ * S² * L² / (d * ω²)) < K₀ * log 2`,
every term in the master sum is `≥ log 2`, so at most `K₀ - 1` steps ever exceed `ω`, giving
`Reg_N ≤ (K₀ - 1) * Δ + N * (2ε + ω)`.
This yields `K₀ = O(d log(1 + SL/(ε√d)))` and `ω = O(ε √(d log(1 + SL/(ε√d))))`, with ZERO `log N`. -/
theorem misspecified_linear_regret_log_K {X : Type*} {d N : ℕ} (hd : 0 < d)
    (φ : X → Fin d → ℝ) (R : X → ℝ) (θ_star : Fin d → ℝ)
    (x : Fin N → X) (θ_tilde : Fin N → Fin d → ℝ) (x_star : X)
    (S L ε Δ ω : ℝ) (K₀ : ℕ)
    (hS : 0 < S) (hL : 0 ≤ L) (hε : 0 ≤ ε) (hΔ : 0 ≤ Δ) (hω : 0 < ω)
    (hφ : ∀ a : X, φ a ⬝ᵥ φ a ≤ L ^ 2)
    (hθ_star_norm : θ_star ⬝ᵥ θ_star ≤ S ^ 2)
    (hmisspec : ∀ a : X, |R a - θ_star ⬝ᵥ φ a| ≤ ε)
    (hrange : ∀ a : X, R x_star - R a ≤ Δ)
    (hcons : ∀ t : Fin N, θ_tilde t ∈ epsBandConsistent φ R x S ε t.val)
    (hopt : ∀ t : Fin N, θ_star ⬝ᵥ φ x_star ≤ θ_tilde t ⬝ᵥ φ (x t))
    (hω_eps : 8 * ((K₀ - 1 : ℕ) : ℝ) * ε ^ 2 ≤ ω ^ 2)
    (hK₀_log : (d : ℝ) * Real.log (1 + 8 * (K₀ : ℝ) * S ^ 2 * L ^ 2 / ((d : ℝ) * ω ^ 2)) <
      (K₀ : ℝ) * Real.log 2) :
    ∑ t : Fin N, (R x_star - R (x t)) ≤ ((K₀ - 1 : ℕ) : ℝ) * Δ + (N : ℝ) * (2 * ε + ω) := by
  let lam : ℝ := ω ^ 2 / (8 * S ^ 2)
  have hlam : 0 < lam := by positivity
  apply misspecified_linear_regret_bound hd φ R θ_star x θ_tilde x_star S L ε Δ ω lam K₀
    (le_of_lt hS) hL hε hΔ hω hlam hφ hθ_star_norm hmisspec hrange hcons hopt
  have hlam_rhs : (K₀ : ℝ) * L ^ 2 / ((d : ℝ) * lam) =
      8 * (K₀ : ℝ) * S ^ 2 * L ^ 2 / ((d : ℝ) * ω ^ 2) := by
    dsimp only [lam]
    have hS0 : S ^ 2 ≠ 0 := ne_of_gt (sq_pos_of_pos hS)
    have hω0 : ω ^ 2 ≠ 0 := ne_of_gt (sq_pos_of_pos hω)
    have hd0 : (d : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr hd)
    field_simp [hS0, hω0, hd0]
  rw [hlam_rhs]
  have hsum_ge : (K₀ : ℝ) * Real.log 2 ≤
      ∑ k : Fin K₀, Real.log (1 + ω ^ 2 / (4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2)) := by
    calc
      (K₀ : ℝ) * Real.log 2 = ∑ _k : Fin K₀, Real.log 2 := by simp
      _ ≤ ∑ k : Fin K₀, Real.log (1 + ω ^ 2 / (4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2)) := by
            refine Finset.sum_le_sum fun k _ => ?_
            have h4lam : 4 * lam * S ^ 2 = ω ^ 2 / 2 := by
              dsimp only [lam]
              have hS0 : S ^ 2 ≠ 0 := ne_of_gt (sq_pos_of_pos hS)
              field_simp [hS0]
              ring
            have hk_le : (k.val : ℝ) ≤ ((K₀ - 1 : ℕ) : ℝ) := by
              exact_mod_cast Nat.le_sub_one_of_lt k.isLt
            have hden_le : 4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2 ≤ ω ^ 2 := by
              have h1 : 4 * (k.val : ℝ) * ε ^ 2 ≤ 4 * ((K₀ - 1 : ℕ) : ℝ) * ε ^ 2 := by
                have := mul_le_mul_of_nonneg_right hk_le (sq_nonneg ε)
                linarith
              linarith
            have hden_pos : 0 < 4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2 := by positivity
            have hfrac_ge : 1 ≤ ω ^ 2 / (4 * lam * S ^ 2 + 4 * (k.val : ℝ) * ε ^ 2) := by
              rwa [one_le_div hden_pos]
            apply Real.log_le_log (by norm_num)
            linarith
  linarith

/-- Concrete satisfiable instance of `misspecified_linear_regret_asymptotic_sqrt_d`
(`d = 1, N = 2, S = 1, L = 1, ε = 1/10, Δ = 2`). -/
example :
    let φ : Fin 2 → Fin 1 → ℝ := ![![1], ![-1]]
    let R : Fin 2 → ℝ := ![1 + 1 / 10, -1 + 1 / 10]
    let θ_star : Fin 1 → ℝ := ![1]
    let x : Fin 2 → Fin 2 := ![0, 0]
    let θ_tilde : Fin 2 → Fin 1 → ℝ := ![![1], ![1]]
    ∑ t : Fin 2, (R 0 - R (x t)) ≤
      ((2 * (1 : ℝ) + 1) ^ 2 * 1 ^ 2 * 1 ^ 2 / ((1 : ℝ) * (1 / 10) ^ 2)) * 2 +
      (2 : ℝ) * (2 * (1 / 10) + Real.sqrt (8 * (1 : ℝ) * (1 / 10) ^ 2)) := by
  intro φ R θ_star x θ_tilde
  exact misspecified_linear_regret_asymptotic_sqrt_d (d := 1) (N := 2) (by norm_num)
    φ R θ_star x θ_tilde 0 1 1 (1 / 10) 2 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (fun a => by fin_cases a <;> simp [φ, dotProduct])
    (by simp [θ_star, dotProduct])
    (fun a => by fin_cases a <;> simp [φ, R, θ_star, dotProduct])
    (fun a => by fin_cases a <;> (dsimp [R]; norm_num))
    (fun t => ⟨by fin_cases t <;> simp [θ_tilde, dotProduct],
      fun s hst => by fin_cases t <;> fin_cases s <;> simp_all [φ, R, x, θ_tilde, dotProduct]⟩)
    (fun t => by fin_cases t <;> simp [φ, θ_star, x, θ_tilde, dotProduct])

end MisspecifiedLinear

end RobustBandit

#print axioms RobustBandit.core_noiseless_regret_bound
#print axioms RobustBandit.exact_consistency_empty_under_tiny_misspec
#print axioms RobustBandit.exact_consistency_lever_arm_amplification
#print axioms RobustBandit.thompson_counterexample_exceeds_d_Delta
#print axioms RobustBandit.master_subsequence_det_ineq
#print axioms RobustBandit.subsequence_telescoping_bound
#print axioms RobustBandit.misspecified_linear_regret_bound
#print axioms RobustBandit.misspecified_linear_regret_log_K
#print axioms RobustBandit.misspecified_linear_regret_asymptotic_sqrt_d
