import Mathlib.Tactic
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.FiniteDimensional.Basic
import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.Algebra.Polynomial.Roots

open Finset

namespace NeonAdversary

/-! ## A. What `d` must be at least -/

/-- A1 (eluder sequence bound). If behaviors `v 0, …, v (m-1)` are such that for each `i` two worlds
(their difference is `f i`) agree on all earlier behaviors and differ on `v i`, then `m ≤ d`. -/
theorem eluder_le_finrank {V : Type*} [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V] {m : ℕ}
    (v : Fin m → V) (f : Fin m → V →ₗ[ℝ] ℝ)
    (h0 : ∀ i j, j < i → f i (v j) = 0) (h1 : ∀ i, f i (v i) ≠ 0) : m ≤ Module.finrank ℝ V := by
  have hli : LinearIndependent ℝ v := by
    rw [Fintype.linearIndependent_iff]
    intro c hc
    by_contra hne
    push Not at hne
    obtain ⟨i₀, hi₀⟩ := hne
    let S := univ.filter fun i => c i ≠ 0
    have hS : S.Nonempty := ⟨i₀, by simp [S, hi₀]⟩
    let i := S.max' hS
    have hi : c i ≠ 0 := (mem_filter.mp (S.max'_mem hS)).2
    have hlast : ∀ j, i < j → c j = 0 := by
      intro j hj
      by_contra hcj
      exact absurd (S.le_max' j (by simp [S, hcj])) (not_le.mpr hj)
    have := congrArg (f i) hc
    rw [map_sum, map_zero, Finset.sum_eq_single i] at this
    · rw [map_smul, smul_eq_mul] at this
      exact (mul_ne_zero hi (h1 i)) this
    · intro j _ hji
      rcases lt_or_gt_of_ne hji with h | h
      · rw [map_smul, h0 i j h, smul_zero]
      · rw [hlast j h, zero_smul, map_zero]
    · simp
  simpa using hli.fintype_card_le_finrank

/-- A2. One unknown SCALAR `w` in the linear system `s' = w s + a`, `s₀ = 0`, return = last state
`∑ k < H, w^k x_k` (behavior = action sequence). Any linear-return representation, with any feature map and
any (nonlinear) embedding of worlds, needs at least `H` features. -/
theorem scalar_lds_needs_H_features {V : Type*} [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    (H : ℕ) (φ : (Fin H → ℝ) → V) (ψ : ℝ → V →ₗ[ℝ] ℝ)
    (hrep : ∀ w x, ψ w (φ x) = ∑ k : Fin H, w ^ (k : ℕ) * x k) : H ≤ Module.finrank ℝ V := by
  have hli : LinearIndependent ℝ fun k : Fin H => φ (Pi.single k 1) := by
    rw [Fintype.linearIndependent_iff]
    intro c hc
    have hz : ∀ w : ℝ, ∑ k : Fin H, c k * w ^ (k : ℕ) = 0 := by
      intro w
      have := congrArg (ψ w) hc
      rw [map_sum, map_zero] at this
      rw [← this]
      refine sum_congr rfl fun k _ => ?_
      rw [map_smul, hrep, smul_eq_mul, Finset.sum_eq_single k]
      · simp
      · intro j _ hj; simp [hj]
      · simp
    let p : Polynomial ℝ := ∑ k : Fin H, Polynomial.C (c k) * Polynomial.X ^ (k : ℕ)
    have hp : p = 0 := by
      apply Polynomial.funext
      intro w
      simp only [p, Polynomial.eval_finsetSum, Polynomial.eval_mul, Polynomial.eval_C,
        Polynomial.eval_pow, Polynomial.eval_X, Polynomial.eval_zero]
      exact hz w
    intro i
    have := congrArg (fun q : Polynomial ℝ => q.coeff (i : ℕ)) hp
    simp only [p, Polynomial.finsetSum_coeff, Polynomial.coeff_C_mul, Polynomial.coeff_X_pow,
      Polynomial.coeff_zero] at this
    rw [Finset.sum_eq_single i] at this
    · simpa using this
    · intro j _ hj
      have : (i : ℕ) ≠ (j : ℕ) := fun h => hj (Fin.ext h.symm)
      simp [this]
    · simp
  simpa using hli.fintype_card_le_finrank

/-! ## B. The regret bound with an imperfect planner, and without optimism -/

/-- Rounds whose feature is new with respect to the earlier ones number at most `d`. -/
theorem card_new_le {V : Type*} [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    (v : ℕ → V) (N : ℕ) [DecidablePred fun t => v t ∉ Submodule.span ℝ (v '' {s | s < t})] :
    ((range N).filter fun t => v t ∉ Submodule.span ℝ (v '' {s | s < t})).card ≤ Module.finrank ℝ V := by
  suffices h : ((range N).filter fun t => v t ∉ Submodule.span ℝ (v '' {s | s < t})).card ≤
      Module.finrank ℝ (Submodule.span ℝ (v '' {s | s < N})) from h.trans (Submodule.finrank_le _)
  induction N with
  | zero => simp
  | succ n ih =>
    have hsub : Submodule.span ℝ (v '' {s | s < n}) ≤ Submodule.span ℝ (v '' {s | s < n + 1}) :=
      Submodule.span_mono (Set.image_mono fun s hs => Nat.lt_succ_of_lt hs)
    rw [range_add_one, filter_insert]
    by_cases hn : v n ∉ Submodule.span ℝ (v '' {s | s < n})
    · rw [ite_eq_left hn, card_insert_of_notMem (by simp)]
      have : Submodule.span ℝ (v '' {s | s < n}) < Submodule.span ℝ (v '' {s | s < n + 1}) := by
        refine lt_of_le_of_ne hsub fun heq => hn ?_
        rw [heq]
        exact Submodule.subset_span ⟨n, Nat.lt_succ_self n, rfl⟩
      exact Nat.succ_le_of_lt (lt_of_le_of_lt ih (Submodule.finrank_lt_finrank_of_lt this))
    · rw [ite_eq_right hn]
      exact ih.trans (Submodule.finrank_mono hsub)

/-- B1. Optimism with a planner that misses the optimistic optimum by `gap t` in episode `t`:
regret is at most `d Δ + ∑ gap t`. `est t` is the model used in episode `t`, consistent with all earlier returns.
The planner's failures are paid once per episode, forever. -/
theorem regret_with_planner_gap {V : Type*} [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    (θ : V →ₗ[ℝ] ℝ) (est : ℕ → V →ₗ[ℝ] ℝ) (v : ℕ → V) (best Δ : ℝ) (gap : ℕ → ℝ) (N : ℕ)
    (hcons : ∀ t s, s < t → est t (v s) = θ (v s))
    (hopt : ∀ t, best - gap t ≤ est t (v t))
    (hgap : ∀ t, 0 ≤ gap t) (hΔ0 : 0 ≤ Δ) (hΔ : ∀ t, best - θ (v t) ≤ Δ) :
    ∑ t ∈ range N, (best - θ (v t)) ≤ Module.finrank ℝ V * Δ + ∑ t ∈ range N, gap t := by
  classical
  let New := fun t => v t ∉ Submodule.span ℝ (v '' {s | s < t})
  have hstep : ∀ t, best - θ (v t) ≤ (if New t then Δ else 0) + gap t := by
    intro t
    by_cases h : New t
    · rw [ite_eq_left h]; linarith [hΔ t, hgap t]
    · rw [ite_eq_right h, zero_add]
      have hmem : v t ∈ Submodule.span ℝ (v '' {s | s < t}) := not_not.mp h
      have : Set.EqOn (est t) θ (Submodule.span ℝ (v '' {s | s < t}) : Set V) := by
        apply LinearMap.eqOn_span
        rintro _ ⟨s, hs, rfl⟩
        exact hcons t s hs
      linarith [hopt t, this hmem]
  calc ∑ t ∈ range N, (best - θ (v t)) ≤ ∑ t ∈ range N, ((if New t then Δ else 0) + gap t) :=
        sum_le_sum fun t _ => hstep t
    _ = ((range N).filter New).card * Δ + ∑ t ∈ range N, gap t := by
        rw [sum_add_distrib, ← sum_filter, sum_const, nsmul_eq_mul]
    _ ≤ _ := by
        have : (((range N).filter New).card : ℝ) ≤ Module.finrank ℝ V := by exact_mod_cast card_new_le v N
        nlinarith [mul_le_mul_of_nonneg_right this hΔ0]

/-- B2. The same constant needs no optimism, no prior and no adaptivity: play any `k` behaviors whose features
span everything, then for ever a behavior `x` that is best under ANY model `est` fitting those `k` returns. -/
theorem spanner_then_commit {V X : Type*} [AddCommGroup V] [Module ℝ V] (φ : X → V)
    (θ est : V →ₗ[ℝ] ℝ) {k : ℕ} (b : Fin k → X) (hspan : ∀ y, φ y ∈ Submodule.span ℝ (Set.range (φ ∘ b)))
    (hfit : ∀ i, est (φ (b i)) = θ (φ (b i))) (x : X) (hx : ∀ y, est (φ y) ≤ est (φ x))
    (best Δ : ℝ) (hbest : ∃ y, θ (φ y) = best) (hΔ : ∀ y, best - θ (φ y) ≤ Δ) (n : ℕ) :
    ∑ i, (best - θ (φ (b i))) + n * (best - θ (φ x)) ≤ k * Δ := by
  have hall : ∀ y, est (φ y) = θ (φ y) := by
    intro y
    have : Set.EqOn est θ (Submodule.span ℝ (Set.range (φ ∘ b)) : Set V) := by
      apply LinearMap.eqOn_span
      rintro _ ⟨i, rfl⟩
      exact hfit i
    exact this (hspan y)
  obtain ⟨y, hy⟩ := hbest
  have h1 : best - θ (φ x) ≤ 0 := by have := hx y; rw [hall, hall, hy] at this; linarith
  have h2 : ∑ i, (best - θ (φ (b i))) ≤ ∑ _i : Fin k, Δ := sum_le_sum fun i _ => hΔ _
  have h3 : ∑ _i : Fin k, Δ = k * Δ := by simp
  have h4 : (n : ℝ) * (best - θ (φ x)) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg n) h1
  linarith

/-- B3. ANY real function on ANY set is the `d = 1` problem with the world already known (`θ = 1`):
an exact optimistic planner for `d = 1` is therefore an exact global optimiser for `f`. -/
theorem d_one_planner_is_global_optimizer {X : Type*} (f : X → ℝ) :
    ∃ φ : X → ℝ, ∃ θ : ℝ →ₗ[ℝ] ℝ, (∀ x, θ (φ x) = f x) ∧
      ∀ x, (∀ y, θ (φ y) ≤ θ (φ x)) ↔ ∀ y, f y ≤ f x :=
  ⟨f, LinearMap.id, fun _ => rfl, fun _ => Iff.rfl⟩

/-- B4. … and a planner stuck at a local optimum `x` of a KNOWN world with gap `g` loses `g` per episode. -/
theorem stuck_planner_linear_loss (best g : ℝ) (r : ℕ → ℝ) (h : ∀ t, r t = best - g) (N : ℕ) :
    ∑ t ∈ range N, (best - r t) = N * g := by simp [h]

/-! ## C. Thompson sampling: the d Δ statement fails if Δ is the range within each world -/

/-- Two behaviors: a safe one with return 0 (feature 0) and a risky one with return θ (feature 1), so `d = 1`.
θ = 1 with probability `p`, else -1: in both worlds max R - min R = 1. While the risky one is untried the
posterior is the prior, so Thompson sampling plays it with probability `p`. Expected regret over N episodes
in the good and in the bad world: -/
noncomputable def tsGood (p : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => p * 0 + (1 - p) * (1 + tsGood p n)
noncomputable def tsBad (p : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => p * 1 + (1 - p) * (0 + tsBad p n)

theorem ts_bayes_regret (p : ℝ) (N : ℕ) :
    p * tsGood p N + (1 - p) * tsBad p N = 2 * (1 - p) * (1 - (1 - p) ^ N) := by
  have hg : ∀ n, p * tsGood p n = (1 - p) * (1 - (1 - p) ^ n) := by
    intro n
    induction n with
    | zero => simp [tsGood]
    | succ n ih => simp only [tsGood, pow_succ]; linear_combination (1 - p) * ih
  have hb : ∀ n, tsBad p n = 1 - (1 - p) ^ n := by
    intro n
    induction n with
    | zero => simp [tsBad]
    | succ n ih => simp only [tsBad, pow_succ]; rw [ih]; ring
  rw [hg, hb]; ring

/-- C1. With d = 1 and within-world range 1, ten episodes already cost Thompson sampling more than `d Δ = 1`. -/
theorem ts_exceeds_d_delta : (1 : ℝ) * 1 < 1 / 4 * tsGood (1 / 4) 10 + (1 - 1 / 4) * tsBad (1 / 4) 10 := by
  rw [ts_bayes_regret]; norm_num

/-- C2. In the good world itself there is no `d Δ` bound: the regret there is `(1-p)/p · (1-(1-p)^N)`. -/
theorem ts_good_world_regret (p : ℝ) (hp : p ≠ 0) (N : ℕ) :
    tsGood p N = (1 - p) / p * (1 - (1 - p) ^ N) := by
  induction N with
  | zero => simp [tsGood]
  | succ n ih => simp only [tsGood, pow_succ]; rw [ih]; field_simp; ring

end NeonAdversary

#print axioms NeonAdversary.eluder_le_finrank
#print axioms NeonAdversary.scalar_lds_needs_H_features
#print axioms NeonAdversary.regret_with_planner_gap
#print axioms NeonAdversary.spanner_then_commit
#print axioms NeonAdversary.d_one_planner_is_global_optimizer
#print axioms NeonAdversary.stuck_planner_linear_loss
#print axioms NeonAdversary.ts_bayes_regret
#print axioms NeonAdversary.ts_exceeds_d_delta
#print axioms NeonAdversary.ts_good_world_regret
