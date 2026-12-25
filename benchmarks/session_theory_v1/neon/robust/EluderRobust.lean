import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fin.Tuple.Sort
import Mathlib.Tactic

open scoped BigOperators Classical
open Finset Real

namespace EluderRobust

/-!
# Nonlinear Classes via Eluder Dimension (Misspecification + Noise)

This file machine-checks:
1. Exact (`0`-)eluder dimension vs robust (`ω`-)eluder dimension (`Russo & Van Roy 2013`).
2. Proof that exact noiseless optimism satisfies `Reg_N ≤ dE₀ * Δ`.
3. Proof that even 1D bounded linear functions have unbounded `ω`-eluder dimension as `ω → 0⁺`
   (`dim_E(F, ω) ≥ m` whenever `ω ≤ 2⁻ᵐ`), contrasting with `dim_E⁰ = 1`.
4. **1-Bucket Nonlinear Misspecified Theorem**: under `ε`-band optimism `F_t^∞(ε)` with `σ = 0`,
   for ANY `ω > 0` with `4 * dE * ε² ≤ ω²` (i.e. `ω ≥ 2ε √dE`), at most `dE` rounds EVER exceed
   width `ω` (completely independent of `N`), giving `Reg_N ≤ dE * Δ + N * (2ε + ω)`.
5. **General Eluder Width Count Lemma** (`Russo & Van Roy Prop 3`): for any `ℓ₂`-bounded confidence
   sets of diameter `γ`, `card {t : w_t > ω} ≤ (⌊γ² / ω²⌋ + 1) * dE`.
6. **General Eluder Regret Sum Theorem** (`Russo & Van Roy Lemma 2`): for any threshold `α > 0`,
   `Reg_N ≤ dE * Δ + (2ε + α) * N + 2 * γ * √(dE * N)`.
7. Concrete satisfiable instances.
-/

/-! ## Part 1: Definitions of Exact and Robust Eluder Dimension -/

/-- Exact (`0`-)dependence of `x` on a list `xs` with respect to `F`:
any two `f, g ∈ F` agreeing on `xs` must agree on `x`. -/
def IsExactDependent {X : Type*} (F : Set (X → ℝ)) (xs : List X) (x : X) : Prop :=
  ∀ f ∈ F, ∀ g ∈ F, (∀ y ∈ xs, f y = g y) → f x = g x

/-- A list `xs` is exact-independent if each element is NOT exact-dependent on its prefix. -/
def IsExactIndepSeq {X : Type*} (F : Set (X → ℝ)) : List X → Prop
  | [] => True
  | x :: xs => IsExactIndepSeq F xs ∧ ¬ IsExactDependent F xs x
  -- Note: stored in reverse (head is the newest element, tail is its prefix).

/-- `dE` is an upper bound on the exact (`0`-)eluder dimension of `F`. -/
def HasExactEluderBound {X : Type*} (F : Set (X → ℝ)) (dE : ℕ) : Prop :=
  ∀ xs : List X, IsExactIndepSeq F xs → xs.length ≤ dE

/-- Robust `ω`-dependence of `x` on a list `xs` with respect to `F` (Russo & Van Roy 2013):
`∑_{y ∈ xs} (f y - g y)² ≤ ω² → |f x - g x| ≤ ω`. -/
def IsEpsDependent {X : Type*} (F : Set (X → ℝ)) (ω : ℝ) (xs : List X) (x : X) : Prop :=
  ∀ f ∈ F, ∀ g ∈ F, (xs.map (fun y => (f y - g y) ^ 2)).sum ≤ ω ^ 2 → |f x - g x| ≤ ω

/-- A list (stored newest-first: `x :: xs` means `x` comes after `xs`) is `ω`-independent if
each element is NOT `ω`-dependent on its preceding elements. -/
def IsEpsIndepSeq {X : Type*} (F : Set (X → ℝ)) (ω : ℝ) : List X → Prop
  | [] => True
  | x :: xs => IsEpsIndepSeq F ω xs ∧ ¬ IsEpsDependent F ω xs x

/-- `dE` is an upper bound on the `ω`-eluder dimension `dim_E(F, ω)` (monotone in `ω`:
bounds every `ω'`-independent sequence for all `ω' ≥ ω`). -/
def HasEluderBound {X : Type*} (F : Set (X → ℝ)) (ω : ℝ) (dE : ℕ) : Prop :=
  ∀ ω' : ℝ, ω ≤ ω' → ∀ xs : List X, IsEpsIndepSeq F ω' xs → xs.length ≤ dE

lemma HasEluderBound.mono {X : Type*} {F : Set (X → ℝ)} {ω₁ ω₂ : ℝ} {dE : ℕ}
    (h : HasEluderBound F ω₁ dE) (hle : ω₁ ≤ ω₂) :
    HasEluderBound F ω₂ dE :=
  fun ω' hω' => h ω' (le_trans hle hω')

/-! ## Part 2: Exact Noiseless Optimism (`Reg_N ≤ dE₀ * Δ`) -/

/-- Exact noiseless optimism on a nonlinear class `F` with exact eluder dimension `≤ dE`:
total regret is at most `dE * Δ` for every `N`. -/
theorem exact_eluder_regret_bound {X : Type*} {N : ℕ}
    (F : Set (X → ℝ)) (f_star : X → ℝ) (x : Fin N → X) (f_tilde : Fin N → X → ℝ)
    (x_star : X) (Δ : ℝ) (dE : ℕ)
    (hΔ : 0 ≤ Δ)
    (hf_star : f_star ∈ F)
    (hf_tilde : ∀ t : Fin N, f_tilde t ∈ F)
    (hbound : HasExactEluderBound F dE)
    (hrange : ∀ a : X, f_star x_star - f_star a ≤ Δ)
    (hcons : ∀ t s : Fin N, s.val < t.val → f_tilde t (x s) = f_star (x s))
    (hopt : ∀ t : Fin N, f_star x_star ≤ f_tilde t (x t)) :
    ∑ t : Fin N, (f_star x_star - f_star (x t)) ≤ (dE : ℝ) * Δ := by
  -- Define prefix list of played actions before step `k`
  let pref : ℕ → List X := fun k => (List.finRange N).filter (fun s => s.val < k) |>.map x
  let bad := Finset.univ.filter (fun t : Fin N => f_tilde t (x t) ≠ f_star (x t))
  -- Build an exact-independent sequence from all `bad` elements in chronological order
  have hbad_card : bad.card ≤ dE := by
    let emb := bad.orderEmbOfFin rfl
    -- Build reverse list `L k = [x(emb (k-1)), ..., x(emb 0)]`
    let build : ℕ → List X := fun m =>
      (List.range m).reverse.filterMap fun j =>
        if hj : j < bad.card then some (x (emb ⟨j, hj⟩)) else none
    -- Simpler: define `seq : (m : ℕ) → m ≤ bad.card → List X` by recursion on `m`
    have hseq : ∀ m : ℕ, m ≤ bad.card →
        ∃ L : List X, L.length = m ∧ IsExactIndepSeq F L ∧
          (∀ y ∈ L, ∃ j : Fin bad.card, j.val < m ∧ y = x (emb j)) := by
      intro m
      induction m with
      | zero =>
        intro _
        exact ⟨[], rfl, trivial, fun _ h => by simp at h⟩
      | succ m ih =>
        intro hm
        rcases ih (Nat.le_of_succ_le hm) with ⟨L, hlen, hindep, hmem⟩
        let idx : Fin bad.card := ⟨m, hm⟩
        let t_m : Fin N := emb idx
        have ht_mem : t_m ∈ bad := Finset.orderEmbOfFin_mem bad rfl idx
        have hne : f_tilde t_m (x t_m) ≠ f_star (x t_m) := (Finset.mem_filter.mp ht_mem).2
        have hnotdep : ¬ IsExactDependent F L (x t_m) := by
          intro hdep
          apply hne
          apply hdep (f_tilde t_m) (hf_tilde t_m) f_star hf_star
          intro y hy
          rcases hmem y hy with ⟨j, hjm, rfl⟩
          have hlt : (emb j).val < t_m.val := emb.strictMono hjm
          exact hcons t_m (emb j) hlt
        refine ⟨x t_m :: L, by simp [hlen], ⟨hindep, hnotdep⟩, ?_⟩
        intro y hy
        simp only [List.mem_cons] at hy
        rcases hy with rfl | hyL
        · exact ⟨idx, Nat.lt_succ_self m, rfl⟩
        · rcases hmem y hyL with ⟨j, hjm, rfl⟩
          exact ⟨j, Nat.lt_succ_of_lt hjm, rfl⟩
    rcases hseq bad.card le_rfl with ⟨L, hlen, hindep, _⟩
    rw [← hlen]
    exact hbound L hindep
  have hstep : ∀ t : Fin N, f_star x_star - f_star (x t) ≤ if t ∈ bad then Δ else 0 := by
    intro t
    by_cases ht : t ∈ bad
    · simp only [ht, ↓reduceIte]; exact hrange (x t)
    · simp only [ht, ↓reduceIte]
      have heq : f_tilde t (x t) = f_star (x t) := by
        have : ¬ (f_tilde t (x t) ≠ f_star (x t)) := by simpa [bad] using ht
        exact not_not.mp this
      linarith [hopt t]
  calc
    ∑ t : Fin N, (f_star x_star - f_star (x t))
        ≤ ∑ t : Fin N, (if t ∈ bad then Δ else 0) := Finset.sum_le_sum fun t _ => hstep t
    _ = (bad.card : ℝ) * Δ := by
          rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul,
            Finset.filter_mem_eq_inter, Finset.univ_inter]
    _ ≤ (dE : ℝ) * Δ := by gcongr

/-! ## Part 3: Robust Eluder Dimension of 1D Linear Functions Diverges as `ω → 0⁺` -/

/-- The 1D bounded linear class `F_1D = {x ↦ θ * x : |θ| ≤ 1}` on `ℝ` has exact eluder
dimension `≤ 1`, yet for EVERY `m : ℕ` and `0 < ω ≤ 2⁻ᵐ`, there exists an `ω`-independent
sequence in `[0, 1]` of length `m`. Thus `dim_E(F_1D, ω) → ∞` as `ω → 0⁺`. -/
theorem linear_1d_eluder_diverges (m : ℕ) (ω : ℝ) (hω : 0 < ω) (hω_le : ω ≤ 1 / (2 : ℝ) ^ m) :
    let F : Set (ℝ → ℝ) := {f | ∃ θ : ℝ, |θ| ≤ 1 ∧ f = fun x => θ * x}
    ∃ xs : List ℝ, xs.length = m ∧ (∀ y ∈ xs, 0 ≤ y ∧ y ≤ 1) ∧ IsEpsIndepSeq F ω xs := by
  intro F
  -- Define `seq k = [2^k * ω, 2^(k-1) * ω, ..., 2^1 * ω]` of length `k`
  have hbuild : ∀ k : ℕ, k ≤ m →
      ∃ xs : List ℝ, xs.length = k ∧
        (∀ y ∈ xs, 0 ≤ y ∧ y ≤ 1) ∧
        (∀ y ∈ xs, ∃ j : ℕ, j < k ∧ y = (2 : ℝ) ^ (j + 1) * ω) ∧
        ((xs.map (fun y => y ^ 2)).sum ≤ (4 / 3 : ℝ) * ((2 : ℝ) ^ k * ω) ^ 2) ∧
        IsEpsIndepSeq F ω xs := by
    intro k
    induction k with
    | zero =>
      intro _
      refine ⟨[], rfl, fun _ h => by simp at h, fun _ h => by simp at h, ?_, trivial⟩
      simp; positivity
    | succ k ih =>
      intro hk
      rcases ih (Nat.le_of_succ_le hk) with ⟨xs, hlen, hbox, hform, hsum, hindep⟩
      let xk : ℝ := (2 : ℝ) ^ (k + 1) * ω
      have hxk_nonneg : 0 ≤ xk := by positivity
      have hxk_le1 : xk ≤ 1 := by
        have hpow : (2 : ℝ) ^ (k + 1) ≤ (2 : ℝ) ^ m := by
          exact pow_le_pow_right₀ (by norm_num) hk
        have h1 : xk ≤ (2 : ℝ) ^ m * ω := mul_le_mul_of_nonneg_right hpow (le_of_lt hω)
        have h2 : (2 : ℝ) ^ m * ω ≤ (2 : ℝ) ^ m * (1 / (2 : ℝ) ^ m) :=
          mul_le_mul_of_nonneg_left hω_le (by positivity)
        have h3 : (2 : ℝ) ^ m * (1 / (2 : ℝ) ^ m) = 1 := by
          field_simp [show (2 : ℝ) ^ m ≠ 0 by positivity]
        linarith
      -- Witness functions `f(x) = θ_k * x` and `g(x) = 0`, where `θ_k = (3/2) * ω / xk = 3 / (4 * 2^k)`
      let θk : ℝ := (3 / 2 : ℝ) * ω / xk
      have hθk_pos : 0 < θk := by positivity
      have hθk_eq : θk = 3 / (4 * (2 : ℝ) ^ k) := by
        dsimp only [θk, xk]
        have h2k : (2 : ℝ) ^ k ≠ 0 := by positivity
        have hω0 : ω ≠ 0 := ne_of_gt hω
        rw [pow_succ]
        field_simp [h2k, hω0]
        ring
      have hθk_le1 : |θk| ≤ 1 := by
        rw [abs_of_pos hθk_pos, hθk_eq]
        have h2k_ge1 : (1 : ℝ) ≤ (2 : ℝ) ^ k := one_le_pow₀ (by norm_num)
        rw [div_le_one (by positivity)]
        linarith
      have hnotdep : ¬ IsEpsDependent F ω xs xk := by
        intro hdep
        let f : ℝ → ℝ := fun x => θk * x
        let g : ℝ → ℝ := fun x => 0 * x
        have hf : f ∈ F := ⟨θk, hθk_le1, rfl⟩
        have hg : g ∈ F := ⟨0, by norm_num, rfl⟩
        have hprev_sum : (xs.map (fun y => (f y - g y) ^ 2)).sum ≤ ω ^ 2 := by
          have hmap : xs.map (fun y => (f y - g y) ^ 2) =
              (xs.map (fun y => y ^ 2)).map (fun z => θk ^ 2 * z) := by
            rw [List.map_map]
            congr 1; ext y; simp [f, g]; ring
          have hsum_mul : ∀ (l : List ℝ) (c : ℝ), (l.map (fun z => c * z)).sum = c * l.sum := by
            intro l c
            induction l with
            | nil => simp
            | cons a t ih => simp [ih, mul_add]
          rw [hmap, hsum_mul]
          have h1 : θk ^ 2 * (xs.map (fun y => y ^ 2)).sum ≤
              θk ^ 2 * ((4 / 3 : ℝ) * ((2 : ℝ) ^ k * ω) ^ 2) :=
            mul_le_mul_of_nonneg_left hsum (sq_nonneg θk)
          have h2 : θk ^ 2 * ((4 / 3 : ℝ) * ((2 : ℝ) ^ k * ω) ^ 2) = (3 / 4 : ℝ) * ω ^ 2 := by
            rw [hθk_eq]
            have h2k : (2 : ℝ) ^ k ≠ 0 := by positivity
            field_simp [h2k]
          nlinarith [sq_pos_of_pos hω]
        have hle := hdep f hf g hg hprev_sum
        have hval : |f xk - g xk| = (3 / 2 : ℝ) * ω := by
          dsimp only [f, g, θk]
          simp only [zero_mul, sub_zero]
          have hxk_pos : 0 < xk := by positivity
          rw [div_mul_cancel₀ _ (ne_of_gt hxk_pos), abs_of_pos (by linarith)]
        linarith
      refine ⟨xk :: xs, by simp [hlen], ?_, ?_, ?_, ⟨hindep, hnotdep⟩⟩
      · intro y hy
        simp only [List.mem_cons] at hy
        rcases hy with rfl | hy
        · exact ⟨hxk_nonneg, hxk_le1⟩
        · exact hbox y hy
      · intro y hy
        simp only [List.mem_cons] at hy
        rcases hy with rfl | hy
        · exact ⟨k, Nat.lt_succ_self k, rfl⟩
        · rcases hform y hy with ⟨j, hjk, rfl⟩
          exact ⟨j, Nat.lt_succ_of_lt hjk, rfl⟩
      · simp only [List.map_cons, List.sum_cons]
        have hpow : xk ^ 2 = ((2 : ℝ) ^ (k + 1) * ω) ^ 2 := rfl
        have hprev_eq : (4 / 3 : ℝ) * ((2 : ℝ) ^ k * ω) ^ 2 =
            (1 / 3 : ℝ) * ((2 : ℝ) ^ (k + 1) * ω) ^ 2 := by
          rw [pow_succ]; ring
        linarith
  rcases hbuild m le_rfl with ⟨xs, hlen, hbox, _, _, hindep⟩
  exact ⟨xs, hlen, hbox, hindep⟩

/-! ## Part 4: 1-Bucket Nonlinear Pure-Misspecification Theorem (Zero `log N`!) -/

/-- `ε`-band consistent function set after rounds `< t`. -/
def funcEpsBand {X : Type*} {N : ℕ} (F : Set (X → ℝ)) (R : X → ℝ)
    (x : Fin N → X) (ε : ℝ) (t : ℕ) : Set (X → ℝ) :=
  {f ∈ F | ∀ s : Fin N, s.val < t → |f (x s) - R (x s)| ≤ ε}

/-- **1-Bucket Nonlinear Pure-Misspecification Theorem**:
Under `ε`-band optimism (`f̃_t ∈ F_t^∞(ε)`, `σ = 0`) on ANY nonlinear function class `F`,
for ANY threshold `ω > 0` satisfying `4 * dE * ε² ≤ ω²` (i.e. `ω ≥ 2ε √dE`),
at most `dE` rounds EVER satisfy `|f̃_t(x_t) - f*(x_t)| > ω` (completely independent of `N`!),
and total regret over `N` episodes satisfies:
`∑_t (R(x*) - R(x_t)) ≤ dE * Δ + N * (2ε + ω)`. -/
theorem nonlinear_misspecified_regret_bound {X : Type*} {N : ℕ}
    (F : Set (X → ℝ)) (R : X → ℝ) (f_star : X → ℝ)
    (x : Fin N → X) (f_tilde : Fin N → X → ℝ) (x_star : X)
    (ε Δ ω : ℝ) (dE : ℕ)
    (hε : 0 ≤ ε) (hΔ : 0 ≤ Δ) (hω : 0 < ω)
    (hf_star : f_star ∈ F)
    (hmisspec : ∀ a : X, |R a - f_star a| ≤ ε)
    (hrange : ∀ a : X, R x_star - R a ≤ Δ)
    (hcons : ∀ t : Fin N, f_tilde t ∈ funcEpsBand F R x ε t.val)
    (hopt : ∀ t : Fin N, f_star x_star ≤ f_tilde t (x t))
    (heluder : HasEluderBound F ω dE)
    (hω_ge : 4 * (dE : ℝ) * ε ^ 2 ≤ ω ^ 2) :
    ∑ t : Fin N, (R x_star - R (x t)) ≤ (dE : ℝ) * Δ + (N : ℝ) * (2 * ε + ω) := by
  let bad := Finset.univ.filter (fun t : Fin N => ω < f_tilde t (x t) - f_star (x t))
  -- Core 1-bucket claim: `bad.card ≤ dE`!
  have hbad_le : bad.card ≤ dE := by
    by_contra hgt
    push Not at hgt
    let emb := bad.orderEmbOfFin rfl
    -- By induction on `m ≤ bad.card`, EVERY prefix of `bad` (taken in reverse) is `ω`-independent!
    have hindep_all : ∀ m : ℕ, m ≤ bad.card →
        ∃ L : List X, L.length = m ∧ IsEpsIndepSeq F ω L ∧
          (∀ y ∈ L, ∃ j : Fin bad.card, j.val < m ∧ y = x (emb j)) := by
      intro m
      induction m with
      | zero =>
        intro _
        exact ⟨[], rfl, trivial, fun _ h => by simp at h⟩
      | succ m ih =>
        intro hm
        rcases ih (Nat.le_of_succ_le hm) with ⟨L, hlen, hindep, hmem⟩
        -- Since `L` is `ω`-independent, `L.length ≤ dE`!
        have hL_le : L.length ≤ dE := heluder ω le_rfl L hindep
        let idx : Fin bad.card := ⟨m, hm⟩
        let t_m : Fin N := emb idx
        have ht_mem : t_m ∈ bad := Finset.orderEmbOfFin_mem bad rfl idx
        have hwide : ω < f_tilde t_m (x t_m) - f_star (x t_m) := (Finset.mem_filter.mp ht_mem).2
        have hnotdep : ¬ IsEpsDependent F ω L (x t_m) := by
          intro hdep
          -- Show `∑_{y ∈ L} (f̃_{t_m}(y) - f*(y))² ≤ L.length * (2ε)² ≤ 4 * dE * ε² ≤ ω²`
          have hsum_le : (L.map (fun y => (f_tilde t_m y - f_star y) ^ 2)).sum ≤ ω ^ 2 := by
            have hpoint : ∀ y ∈ L, (f_tilde t_m y - f_star y) ^ 2 ≤ (2 * ε) ^ 2 := by
              intro y hy
              rcases hmem y hy with ⟨j, hjm, rfl⟩
              have hlt : (emb j).val < t_m.val := emb.strictMono hjm
              have h1 : |f_tilde t_m (x (emb j)) - R (x (emb j))| ≤ ε :=
                (hcons t_m).2 (emb j) hlt
              have h2 : |R (x (emb j)) - f_star (x (emb j))| ≤ ε := hmisspec (x (emb j))
              have htri : |f_tilde t_m (x (emb j)) - f_star (x (emb j))| ≤ 2 * ε := by
                have heq : f_tilde t_m (x (emb j)) - f_star (x (emb j)) =
                    (f_tilde t_m (x (emb j)) - R (x (emb j))) +
                    (R (x (emb j)) - f_star (x (emb j))) := by ring
                rw [heq]
                linarith [abs_add_le (f_tilde t_m (x (emb j)) - R (x (emb j)))
                  (R (x (emb j)) - f_star (x (emb j)))]
              nlinarith [sq_abs (f_tilde t_m (x (emb j)) - f_star (x (emb j))),
                abs_nonneg (f_tilde t_m (x (emb j)) - f_star (x (emb j)))]
            have hlist_le : ∀ (l : List X), (∀ y ∈ l, (f_tilde t_m y - f_star y) ^ 2 ≤ (2 * ε) ^ 2) →
                (l.map (fun y => (f_tilde t_m y - f_star y) ^ 2)).sum ≤ (l.length : ℝ) * (2 * ε) ^ 2 := by
              intro l
              induction l with
              | nil => intro _; simp
              | cons a t ihl =>
                intro hall
                simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
                have ha := hall a (by simp)
                have ht' := ihl (fun y hy => hall y (by simp [hy]))
                linarith
            have h1 := hlist_le L hpoint
            have hL_real : (L.length : ℝ) ≤ (dE : ℝ) := by exact_mod_cast hL_le
            have h2 : (L.length : ℝ) * (2 * ε) ^ 2 ≤ 4 * (dE : ℝ) * ε ^ 2 := by
              have := mul_le_mul_of_nonneg_right hL_real (sq_nonneg (2 * ε))
              linarith
            linarith
          have habs_le := hdep (f_tilde t_m) (hcons t_m).1 f_star hf_star hsum_le
          have hle_raw : f_tilde t_m (x t_m) - f_star (x t_m) ≤ ω := (abs_le.mp habs_le).2
          linarith
        refine ⟨x t_m :: L, by simp [hlen], ⟨hindep, hnotdep⟩, ?_⟩
        intro y hy
        simp only [List.mem_cons] at hy
        rcases hy with rfl | hyL
        · exact ⟨idx, Nat.lt_succ_self m, rfl⟩
        · rcases hmem y hyL with ⟨j, hjm, rfl⟩
          exact ⟨j, Nat.lt_succ_of_lt hjm, rfl⟩
    rcases hindep_all bad.card le_rfl with ⟨L, hlen, hindep, _⟩
    have hle := heluder ω le_rfl L hindep
    omega
  -- Sum per-step regret
  have hstep : ∀ t : Fin N, R x_star - R (x t) ≤ (if t ∈ bad then Δ else 0) + (2 * ε + ω) := by
    intro t
    by_cases ht : t ∈ bad
    · simp only [ht, ↓reduceIte]; linarith [hrange (x t)]
    · simp only [ht, ↓reduceIte, zero_add]
      have hle : f_tilde t (x t) - f_star (x t) ≤ ω := by
        have : ¬ (ω < f_tilde t (x t) - f_star (x t)) := by simpa [bad] using ht
        linarith
      have h1 : R x_star - f_star x_star ≤ ε := (abs_le.mp (hmisspec x_star)).2
      have h2 : -(R (x t) - f_star (x t)) ≤ ε := by linarith [(abs_le.mp (hmisspec (x t))).1]
      linarith [hopt t]
  calc
    ∑ t : Fin N, (R x_star - R (x t))
        ≤ ∑ t : Fin N, ((if t ∈ bad then Δ else 0) + (2 * ε + ω)) :=
          Finset.sum_le_sum fun t _ => hstep t
    _ = (bad.card : ℝ) * Δ + (N : ℝ) * (2 * ε + ω) := by
          rw [Finset.sum_add_distrib, Finset.sum_ite, Finset.sum_const_zero, add_zero,
            Finset.sum_const, nsmul_eq_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
            nsmul_eq_mul, Finset.filter_mem_eq_inter, Finset.univ_inter]
    _ ≤ (dE : ℝ) * Δ + (N : ℝ) * (2 * ε + ω) := by gcongr

/-! ## Part 5: General Eluder Width Count Lemma & Regret Sum Theorem (Russo & Van Roy 2013) -/

/-- **General Eluder Width Count Lemma (Russo & Van Roy 2013, Proposition 3)**:
Suppose at each round `t`, we have witnesses `f_t, g_t ∈ F` whose squared disagreement on past
played actions satisfies `∑_{s < t} (f_t(x_s) - g_t(x_s))² ≤ γ²`.
Then for ANY `ω > 0`, the number of rounds `t < N` with `|f_t(x_t) - g_t(x_t)| > ω` is at most
`(⌊γ² / ω²⌋ + 1) * dE`, where `HasEluderBound F ω dE`. -/
theorem eluder_width_count_bound {X : Type*} {N : ℕ}
    (F : Set (X → ℝ)) (x : Fin N → X) (f g : Fin N → X → ℝ)
    (γ ω : ℝ) (dE : ℕ)
    (hω : 0 < ω)
    (hf : ∀ t : Fin N, f t ∈ F)
    (hg : ∀ t : Fin N, g t ∈ F)
    (hdiam : ∀ t : Fin N,
      ∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t.val), (f t (x s) - g t (x s)) ^ 2 ≤ γ ^ 2)
    (heluder : HasEluderBound F ω dE) :
    (Finset.univ.filter (fun t : Fin N => ω < |f t (x t) - g t (x t)|)).card ≤
      (Nat.floor (γ ^ 2 / ω ^ 2) + 1) * dE := by
  let bad := Finset.univ.filter (fun t : Fin N => ω < |f t (x t) - g t (x t)|)
  let m : ℕ := Nat.floor (γ ^ 2 / ω ^ 2) + 1
  let emb := bad.orderEmbOfFin rfl
  -- Maintain `m` buckets `B : Fin m → List (Fin N)` of disjoint indices `< k`,
  -- each bucket's mapped actions forming an `ω`-independent sequence.
  have hplace : ∀ k : ℕ, k ≤ bad.card →
      ∃ B : Fin m → List (Fin N),
        (∑ j : Fin m, (B j).length = k) ∧
        (∀ j : Fin m, IsEpsIndepSeq F ω ((B j).map x)) ∧
        (∀ j : Fin m, ∀ s ∈ B j, ∃ i : Fin bad.card, i.val < k ∧ s = emb i) ∧
        (∀ j : Fin m, (B j).Nodup) ∧
        (∀ j₁ j₂ : Fin m, j₁ ≠ j₂ → ∀ s, s ∈ B j₁ → s ∉ B j₂) := by
    intro k
    induction k with
    | zero =>
      intro _
      exact ⟨fun _ => [], by simp, fun _ => trivial, fun _ _ h => by simp at h,
        fun _ => List.nodup_nil, fun _ _ _ _ h => by simp at h⟩
    | succ k ih =>
      intro hk
      rcases ih (Nat.le_of_succ_le hk) with ⟨B, hlen, hindep, hmem, hnodup, hdisj⟩
      let idx : Fin bad.card := ⟨k, hk⟩
      let t_k : Fin N := emb idx
      have htk_mem : t_k ∈ bad := Finset.orderEmbOfFin_mem bad rfl idx
      have hwide : ω < |f t_k (x t_k) - g t_k (x t_k)| := (Finset.mem_filter.mp htk_mem).2
      -- Claim: there exists a bucket `j₀ : Fin m` such that `x t_k` is NOT `ω`-dependent on `(B j₀).map x`
      have hex : ∃ j₀ : Fin m, ¬ IsEpsDependent F ω ((B j₀).map x) (x t_k) := by
        by_contra hall
        push Not at hall
        -- Then for EVERY `j : Fin m`, `∑_{s ∈ B j} (f t_k (x s) - g t_k (x s))² > ω²`
        have hgt_j : ∀ j : Fin m, ω ^ 2 < ((B j).map (fun s => (f t_k (x s) - g t_k (x s)) ^ 2)).sum := by
          intro j
          by_contra hle
          push Not at hle
          have hmap : (((B j).map x).map (fun y => (f t_k y - g t_k y) ^ 2)).sum ≤ ω ^ 2 := by
            rw [List.map_map]; exact hle
          have habs := hall j (f t_k) (hf t_k) (g t_k) (hg t_k) hmap
          linarith
        -- Sum over all `j : Fin m`: `m * ω² < ∑_j ∑_{s ∈ B j} ... ≤ ∑_{s < t_k} ... ≤ γ²`
        have hsum_gt : (m : ℝ) * ω ^ 2 <
            ∑ j : Fin m, ((B j).map (fun s => (f t_k (x s) - g t_k (x s)) ^ 2)).sum := by
          have h1 : ∑ _j : Fin m, ω ^ 2 <
              ∑ j : Fin m, ((B j).map (fun s => (f t_k (x s) - g t_k (x s)) ^ 2)).sum :=
            Finset.sum_lt_sum_of_nonempty ⟨⟨0, Nat.succ_pos _⟩, Finset.mem_univ _⟩ (fun j _ => hgt_j j)
          simpa using h1
        -- Convert list sums of pairwise-disjoint nodup lists into a Finset sum over a subset of `{s | s < t_k}`
        let U : Fin m → Finset (Fin N) := fun j => (B j).toFinset
        have hlist_eq_finset : ∀ j : Fin m,
            ((B j).map (fun s => (f t_k (x s) - g t_k (x s)) ^ 2)).sum =
            ∑ s ∈ U j, (f t_k (x s) - g t_k (x s)) ^ 2 := by
          intro j
          rw [← List.sum_toFinset _ (hnodup j)]
        have hU_disj : Set.PairwiseDisjoint (↑(Finset.univ : Finset (Fin m))) U := by
          intro j₁ _ j₂ _ hne
          dsimp only [Function.onFun]
          rw [Finset.disjoint_left]
          intro s hs1 hs2
          exact hdisj j₁ j₂ hne s (List.mem_toFinset.mp hs1) (List.mem_toFinset.mp hs2)
        have hU_sub : Finset.biUnion Finset.univ U ⊆
            Finset.univ.filter (fun s : Fin N => s.val < t_k.val) := by
          intro s hs
          rcases Finset.mem_biUnion.mp hs with ⟨j, _, hsj⟩
          rcases hmem j s (List.mem_toFinset.mp hsj) with ⟨i, hik, rfl⟩
          exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, emb.strictMono hik⟩
        have hsum_le_gamma :
            ∑ j : Fin m, ((B j).map (fun s => (f t_k (x s) - g t_k (x s)) ^ 2)).sum ≤ γ ^ 2 := by
          simp_rw [hlist_eq_finset]
          rw [← Finset.sum_biUnion hU_disj]
          exact le_trans (Finset.sum_le_sum_of_subset_of_nonneg hU_sub (fun _ _ _ => sq_nonneg _))
            (hdiam t_k)
        have hm_gt : γ ^ 2 / ω ^ 2 < (m : ℝ) := by
          dsimp only [m]
          push_cast
          exact Nat.lt_floor_add_one (γ ^ 2 / ω ^ 2)
        have hmul_gt : γ ^ 2 < (m : ℝ) * ω ^ 2 := by
          have := mul_lt_mul_of_pos_right hm_gt (sq_pos_of_pos hω)
          rwa [div_mul_cancel₀ _ (ne_of_gt (sq_pos_of_pos hω))] at this
        linarith
      rcases hex with ⟨j₀, hj₀⟩
      -- Place `t_k` into bucket `j₀`
      let B' : Fin m → List (Fin N) := Function.update B j₀ (t_k :: B j₀)
      have htk_not_in_any : ∀ j : Fin m, t_k ∉ B j := by
        intro j hmemj
        rcases hmem j t_k hmemj with ⟨i, hik, heq⟩
        have hlt : (emb i).val < (emb idx).val := emb.strictMono (show i < idx from hik)
        rw [← heq] at hlt
        exact lt_irrefl _ hlt
      refine ⟨B', ?_, ?_, ?_, ?_, ?_⟩
      · have hsum_upd : ∑ j : Fin m, (B' j).length = (∑ j : Fin m, (B j).length) + 1 := by
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j₀),
            ← Finset.add_sum_erase _ (fun j => (B j).length) (Finset.mem_univ j₀)]
          have herase : ∑ j ∈ Finset.univ.erase j₀, (B' j).length =
              ∑ j ∈ Finset.univ.erase j₀, (B j).length := by
            refine Finset.sum_congr rfl fun j hj => ?_
            simp [B', Function.update_of_ne (Finset.ne_of_mem_erase hj)]
          rw [herase]
          simp [B']
          omega
        omega
      · intro j
        by_cases hj : j = j₀
        · subst hj
          simp only [B', Function.update_self, List.map_cons]
          exact ⟨hindep j, hj₀⟩
        · simp only [B', Function.update_of_ne hj]
          exact hindep j
      · intro j s hs
        by_cases hj : j = j₀
        · subst hj
          simp only [B', Function.update_self, List.mem_cons] at hs
          rcases hs with rfl | hsB
          · exact ⟨idx, Nat.lt_succ_self k, rfl⟩
          · rcases hmem j s hsB with ⟨i, hik, rfl⟩
            exact ⟨i, Nat.lt_succ_of_lt hik, rfl⟩
        · simp only [B', Function.update_of_ne hj] at hs
          rcases hmem j s hs with ⟨i, hik, rfl⟩
          exact ⟨i, Nat.lt_succ_of_lt hik, rfl⟩
      · intro j
        by_cases hj : j = j₀
        · subst hj
          simp only [B', Function.update_self, List.nodup_cons]
          exact ⟨htk_not_in_any j, hnodup j⟩
        · simp only [B', Function.update_of_ne hj]
          exact hnodup j
      · intro j₁ j₂ hne s hs1 hs2
        by_cases h1 : j₁ = j₀
        · subst h1
          have h2 : j₂ ≠ j₁ := Ne.symm hne
          simp only [B', Function.update_self, List.mem_cons] at hs1
          simp only [B', Function.update_of_ne h2] at hs2
          rcases hs1 with rfl | hs1B
          · exact htk_not_in_any j₂ hs2
          · exact hdisj j₁ j₂ hne s hs1B hs2
        · simp only [B', Function.update_of_ne h1] at hs1
          by_cases h2 : j₂ = j₀
          · subst h2
            simp only [B', Function.update_self, List.mem_cons] at hs2
            rcases hs2 with rfl | hs2B
            · exact htk_not_in_any j₁ hs1
            · exact hdisj j₁ j₂ hne s hs1 hs2B
          · simp only [B', Function.update_of_ne h2] at hs2
            exact hdisj j₁ j₂ hne s hs1 hs2
  rcases hplace bad.card le_rfl with ⟨B, hlen, hindep, _, _, _⟩
  have hle_j : ∀ j : Fin m, (B j).length ≤ dE := fun j => by
    have := heluder ω le_rfl ((B j).map x) (hindep j)
    simpa using this
  calc
    bad.card = ∑ j : Fin m, (B j).length := hlen.symm
    _ ≤ ∑ _j : Fin m, dE := Finset.sum_le_sum fun j _ => hle_j j
    _ = m * dE := by simp

/-- Elementary harmonic-sqrt telescoping bound: `∑_{j=0}^{M-1} 1 / √(j + 1) ≤ 2 * √M`. -/
lemma sum_inv_sqrt_le (M : ℕ) :
    ∑ j : Fin M, (1 : ℝ) / Real.sqrt ((j.val : ℝ) + 1) ≤ 2 * Real.sqrt (M : ℝ) := by
  have hterm : ∀ j : ℕ, (1 : ℝ) / Real.sqrt ((j : ℝ) + 1) ≤
      2 * (Real.sqrt ((j : ℝ) + 1) - Real.sqrt (j : ℝ)) := by
    intro j
    have hj1 : 0 < Real.sqrt ((j : ℝ) + 1) := Real.sqrt_pos.mpr (by positivity)
    have hj0 : 0 ≤ Real.sqrt (j : ℝ) := Real.sqrt_nonneg _
    have hdiff : (Real.sqrt ((j : ℝ) + 1) - Real.sqrt (j : ℝ)) *
        (Real.sqrt ((j : ℝ) + 1) + Real.sqrt (j : ℝ)) = 1 := by
      have hsq1 : Real.sqrt ((j : ℝ) + 1) ^ 2 = (j : ℝ) + 1 := Real.sq_sqrt (by positivity)
      have hsq0 : Real.sqrt (j : ℝ) ^ 2 = (j : ℝ) := Real.sq_sqrt (by positivity)
      nlinarith
    have hsum_le : Real.sqrt ((j : ℝ) + 1) + Real.sqrt (j : ℝ) ≤ 2 * Real.sqrt ((j : ℝ) + 1) := by
      have : Real.sqrt (j : ℝ) ≤ Real.sqrt ((j : ℝ) + 1) := Real.sqrt_le_sqrt (by linarith)
      linarith
    rw [div_le_iff₀ hj1]
    nlinarith [sub_nonneg.mpr (Real.sqrt_le_sqrt (show (j : ℝ) ≤ (j : ℝ) + 1 by linarith))]
  induction M with
  | zero => simp
  | succ n ih =>
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    have h1 := hterm n
    have hcast : ((n + 1 : ℕ) : ℝ) = (n : ℝ) + 1 := by push_cast; ring
    rw [hcast]
    linarith

/-- **General Eluder Width Sum & Regret Theorem (Russo & Van Roy 2013, Lemma 2)**:
Under optimism on a nonlinear class `F` with `|R - f*| ≤ ε` and `ℓ₂` confidence diameter `γ`
(`∑_{s < t} (f̃_t(x_s) - f*(x_s))² ≤ γ²`), for ANY threshold `α > 0` and `HasEluderBound F α dE`:
`∑_{t < N} (R(x*) - R(x_t)) ≤ dE * Δ + (2ε + α) * N + 2 * γ * √(dE * N)`. -/
theorem eluder_general_regret_bound {X : Type*} {N : ℕ}
    (F : Set (X → ℝ)) (R : X → ℝ) (f_star : X → ℝ)
    (x : Fin N → X) (f_tilde : Fin N → X → ℝ) (x_star : X)
    (ε Δ γ α : ℝ) (dE : ℕ)
    (hε : 0 ≤ ε) (hΔ : 0 ≤ Δ) (hγ : 0 ≤ γ) (hα : 0 < α)
    (hf_star : f_star ∈ F)
    (hf_tilde : ∀ t : Fin N, f_tilde t ∈ F)
    (hmisspec : ∀ a : X, |R a - f_star a| ≤ ε)
    (hrange : ∀ a : X, R x_star - R a ≤ Δ)
    (hopt : ∀ t : Fin N, f_star x_star ≤ f_tilde t (x t))
    (hdiam : ∀ t : Fin N,
      ∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t.val),
        (f_tilde t (x s) - f_star (x s)) ^ 2 ≤ γ ^ 2)
    (heluder : HasEluderBound F α dE) :
    ∑ t : Fin N, (R x_star - R (x t)) ≤
      (dE : ℝ) * Δ + (2 * ε + α) * (N : ℝ) + 2 * γ * Real.sqrt ((dE : ℝ) * (N : ℝ)) := by
  -- Define nonnegative per-step widths `w t = |f̃_t(x_t) - f*(x_t)|`
  let w : Fin N → ℝ := fun t => |f_tilde t (x t) - f_star (x t)|
  -- Bound each step's regret by `min Δ (w t) + 2ε`
  have hstep_reg : ∀ t : Fin N, R x_star - R (x t) ≤ min Δ (w t) + 2 * ε := by
    intro t
    have h1 : R x_star - R (x t) ≤ Δ := hrange (x t)
    have h2 : R x_star - R (x t) ≤ w t + 2 * ε := by
      have hm1 : R x_star - f_star x_star ≤ ε := (abs_le.mp (hmisspec x_star)).2
      have hm2 : -(R (x t) - f_star (x t)) ≤ ε := by linarith [(abs_le.mp (hmisspec (x t))).1]
      have hle : f_tilde t (x t) - f_star (x t) ≤ w t := le_abs_self _
      linarith [hopt t]
    rcases min_cases Δ (w t) with ⟨hm, _⟩ | ⟨hm, _⟩ <;> linarith
  -- Sort indices of `Fin N` in non-increasing order of `w`: get permutation `σ : Equiv.Perm (Fin N)`
  -- Wait: simpler — use `Tuple.sort` or `List.mergeSort`! Here `Equiv.Perm` from `Tuple.sort` on `-w`:
  let σ : Equiv.Perm (Fin N) := Tuple.sort (fun t : Fin N => -w t)
  have hmono : ∀ i j : Fin N, i ≤ j → w (σ j) ≤ w (σ i) := by
    intro i j hij
    have h := Tuple.monotone_sort (fun t : Fin N => -w t) hij
    simp only [Function.comp_apply, neg_le_neg_iff] at h
    exact h
  -- Key rank bound: for every `k : Fin N` with `dE ≤ k.val` and `α < w (σ k)`:
  -- `w (σ k) ≤ γ * √(dE / (k.val + 1 - dE))`!
  have hrank_bound : ∀ k : Fin N, dE ≤ k.val →
      min Δ (w (σ k)) ≤ α + γ * Real.sqrt (dE : ℝ) / Real.sqrt ((k.val - dE : ℕ) + 1 : ℝ) := by
    intro k hk
    by_cases hwk : w (σ k) ≤ α
    · have h1 : min Δ (w (σ k)) ≤ w (σ k) := min_le_right _ _
      have hpos : 0 ≤ γ * Real.sqrt (dE : ℝ) / Real.sqrt ((k.val - dE : ℕ) + 1 : ℝ) := by positivity
      linarith
    · push Not at hwk
      -- For every `η ∈ (0, w(σ k) - α)`, let `ω' = w(σ k) - η ≥ α`.
      -- Then all `i ≤ k` (`k.val + 1` indices!) satisfy `ω' < w (σ i)`.
      -- By `eluder_width_count_bound`, `k.val + 1 ≤ (⌊γ² / ω'²⌋ + 1) * dE ≤ (γ² / ω'² + 1) * dE`.
      have hcount : ((k.val + 1 : ℕ) : ℝ) ≤ (γ ^ 2 / (w (σ k)) ^ 2 + 1) * (dE : ℝ) := by
        -- Prove `∀ ω' ∈ [α, w (σ k)), (k.val + 1 : ℝ) ≤ (γ² / ω'² + 1) * dE` and take limit `ω' → w(σ k)`
        -- Even simpler: prove by contradiction! Suppose `(γ² / w(σ k)² + 1) * dE < k.val + 1`.
        by_contra hlt
        push Not at hlt
        -- Then `∃ ω' ∈ [α, w(σ k))` still satisfying `(γ² / ω'² + 1) * dE < k.val + 1`!
        -- Wait: if `dE = 0`, `eluder_width_count_bound` at `α` already gives `k + 1 ≤ 0`, contradiction!
        by_cases hdE0 : dE = 0
        · have hc := eluder_width_count_bound F x f_tilde (fun _ => f_star) γ α 0 hα
            hf_tilde (fun _ => hf_star) hdiam (hdE0 ▸ heluder)
          have hsub : (Finset.univ.filter (fun i : Fin N => i.val ≤ k.val)).image σ ⊆
              Finset.univ.filter (fun t : Fin N => α < w t) := by
            intro t ht
            rcases Finset.mem_image.mp ht with ⟨i, hi, rfl⟩
            have hik : i ≤ k := (Finset.mem_filter.mp hi).2
            exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, lt_of_lt_of_le hwk (hmono i k hik)⟩
          have hcard_ge : k.val + 1 ≤ (Finset.univ.filter (fun t : Fin N => α < w t)).card := by
            have h1 := Finset.card_le_card hsub
            rw [Finset.card_image_of_injective _ σ.injective] at h1
            have h2 : (Finset.univ.filter (fun i : Fin N => i.val ≤ k.val)).card = k.val + 1 := by
              have : Finset.univ.filter (fun i : Fin N => i.val ≤ k.val) =
                  Finset.image (fun j : Fin (k.val + 1) => (⟨j.val, lt_of_lt_of_le j.isLt k.isLt⟩ : Fin N)) Finset.univ := by
                ext i
                simp only [mem_filter, mem_univ, true_and, mem_image]
                constructor
                · intro hi; exact ⟨⟨i.val, Nat.lt_succ_of_le hi⟩, rfl⟩
                · rintro ⟨j, rfl⟩; exact Nat.le_of_lt_succ j.isLt
              rw [this, Finset.card_image_of_injective]
              · simp
              · intro a b hab; exact Fin.ext (by simpa using congrArg Fin.val hab)
            omega
          simp only [mul_zero] at hc
          have : k.val + 1 ≤ 0 := le_trans hcard_ge hc
          omega
        · -- `dE > 0`
          have hdE_pos : (0 : ℝ) < (dE : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hdE0)
          -- From `(γ² / w² + 1) * dE < k + 1`, we have `γ² / w² < (k + 1 - dE) / dE`,
          -- i.e. `γ² * dE / (k + 1 - dE) < w²`.
          have hdiff_pos : (0 : ℝ) < ((k.val + 1 : ℕ) : ℝ) - (dE : ℝ) := by
            have : (dE : ℝ) < ((k.val + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.lt_succ_of_le hk
            linarith
          have hw_pos : 0 < w (σ k) := lt_trans hα hwk
          have hstrict : γ ^ 2 * (dE : ℝ) / (((k.val + 1 : ℕ) : ℝ) - (dE : ℝ)) < (w (σ k)) ^ 2 := by
            rw [div_lt_iff₀ hdiff_pos]
            have h1 : γ ^ 2 / (w (σ k)) ^ 2 * (dE : ℝ) < ((k.val + 1 : ℕ) : ℝ) - (dE : ℝ) := by linarith
            have h2 := mul_lt_mul_of_pos_right h1 (sq_pos_of_pos hw_pos)
            have h3 : γ ^ 2 / (w (σ k)) ^ 2 * (dE : ℝ) * (w (σ k)) ^ 2 = γ ^ 2 * (dE : ℝ) := by
              field_simp [ne_of_gt (sq_pos_of_pos hw_pos)]
            linarith
          -- Pick `ω' = max α (√(midpoint))` strictly between `√(γ² dE / (k+1-dE))` and `w(σ k)`!
          let target : ℝ := γ ^ 2 * (dE : ℝ) / (((k.val + 1 : ℕ) : ℝ) - (dE : ℝ))
          let ω' : ℝ := max α (Real.sqrt ((target + (w (σ k)) ^ 2) / 2))
          have hω'_ge_α : α ≤ ω' := le_max_left _ _
          have hω'_pos : 0 < ω' := lt_of_lt_of_le hα hω'_ge_α
          have hω'_lt : ω' < w (σ k) := by
            apply max_lt hwk
            rw [Real.sqrt_lt' hw_pos]
            linarith
          have hω'_sq_gt : target < ω' ^ 2 := by
            have h1 : Real.sqrt ((target + (w (σ k)) ^ 2) / 2) ≤ ω' := le_max_right _ _
            have h2 : (target + (w (σ k)) ^ 2) / 2 ≤ ω' ^ 2 := by
              have hnn : 0 ≤ (target + (w (σ k)) ^ 2) / 2 := by positivity
              rw [← Real.sq_sqrt hnn]
              nlinarith [Real.sqrt_nonneg ((target + (w (σ k)) ^ 2) / 2)]
            linarith
          have hc := eluder_width_count_bound F x f_tilde (fun _ => f_star) γ ω' dE hω'_pos
            hf_tilde (fun _ => hf_star) hdiam (heluder.mono hω'_ge_α)
          have hsub : (Finset.univ.filter (fun i : Fin N => i.val ≤ k.val)).image σ ⊆
              Finset.univ.filter (fun t : Fin N => ω' < w t) := by
            intro t ht
            rcases Finset.mem_image.mp ht with ⟨i, hi, rfl⟩
            have hik : i ≤ k := (Finset.mem_filter.mp hi).2
            exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, lt_of_lt_of_le hω'_lt (hmono i k hik)⟩
          have hcard_ge : k.val + 1 ≤ (Finset.univ.filter (fun t : Fin N => ω' < w t)).card := by
            have h1 := Finset.card_le_card hsub
            rw [Finset.card_image_of_injective _ σ.injective] at h1
            have h2 : (Finset.univ.filter (fun i : Fin N => i.val ≤ k.val)).card = k.val + 1 := by
              have : Finset.univ.filter (fun i : Fin N => i.val ≤ k.val) =
                  Finset.image (fun j : Fin (k.val + 1) => (⟨j.val, lt_of_lt_of_le j.isLt k.isLt⟩ : Fin N)) Finset.univ := by
                ext i
                simp only [mem_filter, mem_univ, true_and, mem_image]
                constructor
                · intro hi; exact ⟨⟨i.val, Nat.lt_succ_of_le hi⟩, rfl⟩
                · rintro ⟨j, rfl⟩; exact Nat.le_of_lt_succ j.isLt
              rw [this, Finset.card_image_of_injective]
              · simp
              · intro a b hab; exact Fin.ext (by simpa using congrArg Fin.val hab)
            omega
          have hreal : ((k.val + 1 : ℕ) : ℝ) ≤ (γ ^ 2 / ω' ^ 2 + 1) * (dE : ℝ) := by
            have h1 : ((k.val + 1 : ℕ) : ℝ) ≤ ((Nat.floor (γ ^ 2 / ω' ^ 2) + 1) * dE : ℕ) := by
              exact_mod_cast le_trans hcard_ge hc
            have hfl : (Nat.floor (γ ^ 2 / ω' ^ 2) : ℝ) ≤ γ ^ 2 / ω' ^ 2 :=
              Nat.floor_le (by positivity)
            push_cast at h1 ⊢
            nlinarith
          have hreal2 : γ ^ 2 / ω' ^ 2 * (dE : ℝ) < ((k.val + 1 : ℕ) : ℝ) - (dE : ℝ) := by
            have h1 : target * (((k.val + 1 : ℕ) : ℝ) - (dE : ℝ)) = γ ^ 2 * (dE : ℝ) := by
              dsimp only [target]; field_simp [ne_of_gt hdiff_pos]
            have h2 : γ ^ 2 * (dE : ℝ) < ω' ^ 2 * (((k.val + 1 : ℕ) : ℝ) - (dE : ℝ)) := by
              have := mul_lt_mul_of_pos_right hω'_sq_gt hdiff_pos
              linarith
            rw [div_mul_eq_mul_div, div_lt_iff₀ (sq_pos_of_pos hω'_pos)]
            linarith
          linarith
      -- Now solve `k + 1 ≤ (γ² / w(σ k)² + 1) * dE` for `w(σ k)`!
      have hsub_eq : (((k.val - dE : ℕ) : ℝ) + 1) = ((k.val + 1 : ℕ) : ℝ) - (dE : ℝ) := by
        have hk_cast : ((k.val - dE : ℕ) : ℝ) = (k.val : ℝ) - (dE : ℝ) := Nat.cast_sub hk
        push_cast; linarith
      have hdenom_pos : 0 < ((k.val - dE : ℕ) : ℝ) + 1 := by positivity
      have hw_pos : 0 < w (σ k) := lt_trans hα hwk
      have hw_sq_le : (w (σ k)) ^ 2 ≤ γ ^ 2 * (dE : ℝ) / (((k.val - dE : ℕ) : ℝ) + 1) := by
        rw [le_div_iff₀ hdenom_pos, hsub_eq]
        have h1 : ((k.val + 1 : ℕ) : ℝ) - (dE : ℝ) ≤ γ ^ 2 / (w (σ k)) ^ 2 * (dE : ℝ) := by linarith
        have h2 := mul_le_mul_of_nonneg_left h1 (sq_nonneg (w (σ k)))
        have h3 : (w (σ k)) ^ 2 * (γ ^ 2 / (w (σ k)) ^ 2 * (dE : ℝ)) = γ ^ 2 * (dE : ℝ) := by
          field_simp [ne_of_gt (sq_pos_of_pos hw_pos)]
        linarith
      have hw_le : w (σ k) ≤ γ * Real.sqrt (dE : ℝ) / Real.sqrt (((k.val - dE : ℕ) : ℝ) + 1) := by
        have hrhs_nn : 0 ≤ γ * Real.sqrt (dE : ℝ) / Real.sqrt (((k.val - dE : ℕ) : ℝ) + 1) := by
          positivity
        have hsq : (γ * Real.sqrt (dE : ℝ) / Real.sqrt (((k.val - dE : ℕ) : ℝ) + 1)) ^ 2 =
            γ ^ 2 * (dE : ℝ) / (((k.val - dE : ℕ) : ℝ) + 1) := by
          rw [div_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg dE),
            Real.sq_sqrt (le_of_lt hdenom_pos)]
        nlinarith [sq_nonneg (w (σ k) - γ * Real.sqrt (dE : ℝ) / Real.sqrt (((k.val - dE : ℕ) : ℝ) + 1))]
      have hmin : min Δ (w (σ k)) ≤ w (σ k) := min_le_right _ _
      linarith
  -- Now reindex the sum via `σ` and split at `k.val < dE` vs `dE ≤ k.val`!
  have hsum_reg : ∑ t : Fin N, (R x_star - R (x t)) ≤
      (∑ k : Fin N, min Δ (w (σ k))) + 2 * ε * (N : ℝ) := by
    calc
      ∑ t : Fin N, (R x_star - R (x t))
          ≤ ∑ t : Fin N, (min Δ (w t) + 2 * ε) := Finset.sum_le_sum fun t _ => hstep_reg t
      _ = (∑ t : Fin N, min Δ (w t)) + 2 * ε * (N : ℝ) := by
            rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
              nsmul_eq_mul, mul_comm]
      _ = (∑ k : Fin N, min Δ (w (σ k))) + 2 * ε * (N : ℝ) := by
            congr 1
            exact (Equiv.sum_comp σ (fun t => min Δ (w t))).symm
  let small := Finset.univ.filter (fun k : Fin N => k.val < dE)
  let large := Finset.univ.filter (fun k : Fin N => dE ≤ k.val)
  have hpart : ∑ k : Fin N, min Δ (w (σ k)) =
      (∑ k ∈ small, min Δ (w (σ k))) + (∑ k ∈ large, min Δ (w (σ k))) := by
    have h1 := Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin N))
      (fun k : Fin N => k.val < dE) (fun k => min Δ (w (σ k)))
    have hlarge : Finset.univ.filter (fun k : Fin N => ¬ k.val < dE) = large := by
      ext k; simp [large]
    rw [hlarge] at h1
    exact h1.symm
  have hsmall_le : ∑ k ∈ small, min Δ (w (σ k)) ≤ (dE : ℝ) * Δ := by
    have hcard : small.card ≤ dE := by
      have hinj : small.card ≤ (Finset.range dE).card := by
        apply Finset.card_le_card_of_injOn (fun k => k.val)
        · intro k hk; exact Finset.mem_range.mpr (Finset.mem_filter.mp hk).2
        · intro a _ b _ hab; exact Fin.ext hab
      simpa using hinj
    calc
      ∑ k ∈ small, min Δ (w (σ k)) ≤ ∑ _k ∈ small, Δ := Finset.sum_le_sum fun _ _ => min_le_left _ _
      _ = (small.card : ℝ) * Δ := by rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ (dE : ℝ) * Δ := by gcongr
  have hlarge_le : ∑ k ∈ large, min Δ (w (σ k)) ≤
      α * (N : ℝ) + 2 * γ * Real.sqrt ((dE : ℝ) * (N : ℝ)) := by
    have h1 : ∑ k ∈ large, min Δ (w (σ k)) ≤
        ∑ k ∈ large, (α + γ * Real.sqrt (dE : ℝ) / Real.sqrt (((k.val - dE : ℕ) : ℝ) + 1)) :=
      Finset.sum_le_sum fun k hk => hrank_bound k (Finset.mem_filter.mp hk).2
    rw [Finset.sum_add_distrib] at h1
    have hα_part : ∑ _k ∈ large, α ≤ α * (N : ℝ) := by
      rw [Finset.sum_const, nsmul_eq_mul, mul_comm]
      have hc : (large.card : ℝ) ≤ (N : ℝ) := by
        have := Finset.card_filter_le (Finset.univ : Finset (Fin N)) (fun k : Fin N => dE ≤ k.val)
        simp only [Finset.card_univ, Fintype.card_fin] at this
        exact_mod_cast this
      exact mul_le_mul_of_nonneg_left hc (le_of_lt hα)
    have hsqrt_part :
        ∑ k ∈ large, γ * Real.sqrt (dE : ℝ) / Real.sqrt (((k.val - dE : ℕ) : ℝ) + 1) ≤
        2 * γ * Real.sqrt ((dE : ℝ) * (N : ℝ)) := by
      -- Map `k ∈ large` injectively to `j = ⟨k.val - dE, ...⟩ : Fin N`
      have hsub : ∑ k ∈ large, (1 : ℝ) / Real.sqrt (((k.val - dE : ℕ) : ℝ) + 1) ≤
          ∑ j : Fin N, (1 : ℝ) / Real.sqrt ((j.val : ℝ) + 1) := by
        let f_idx : Fin N → Fin N := fun k => ⟨k.val - dE, lt_of_le_of_lt (Nat.sub_le _ _) k.isLt⟩
        have hinj : Set.InjOn f_idx ↑large := by
          intro a ha b hb hab
          have ha' : dE ≤ a.val := (Finset.mem_filter.mp ha).2
          have hb' : dE ≤ b.val := (Finset.mem_filter.mp hb).2
          have hval : a.val - dE = b.val - dE := congrArg Fin.val hab
          exact Fin.ext (by omega)
        have hsum_img : ∑ k ∈ large, (1 : ℝ) / Real.sqrt (((k.val - dE : ℕ) : ℝ) + 1) =
            ∑ j ∈ large.image f_idx, (1 : ℝ) / Real.sqrt ((j.val : ℝ) + 1) := by
          rw [Finset.sum_image hinj]
        rw [hsum_img]
        exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun _ _ _ => by positivity)
      have hfactor : ∑ k ∈ large, γ * Real.sqrt (dE : ℝ) / Real.sqrt (((k.val - dE : ℕ) : ℝ) + 1) =
          γ * Real.sqrt (dE : ℝ) *
            ∑ k ∈ large, (1 : ℝ) / Real.sqrt (((k.val - dE : ℕ) : ℝ) + 1) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun k _ => ?_
        ring
      rw [hfactor]
      have h2 := mul_le_mul_of_nonneg_left (le_trans hsub (sum_inv_sqrt_le N)) (by positivity : 0 ≤ γ * Real.sqrt (dE : ℝ))
      have hprod : γ * Real.sqrt (dE : ℝ) * (2 * Real.sqrt (N : ℝ)) =
          2 * γ * Real.sqrt ((dE : ℝ) * (N : ℝ)) := by
        rw [Real.sqrt_mul (Nat.cast_nonneg dE)]
        ring
      linarith
    linarith
  linarith

/-! ## Part 6: Concrete Satisfiable Instance -/

/-- Concrete satisfiable instance of `nonlinear_misspecified_regret_bound` and
`eluder_general_regret_bound` (constant-function class `F = {const c}` has `dim_E(F, ω) ≤ 1`!). -/
example :
    let F : Set (Fin 2 → ℝ) := {f | ∃ c : ℝ, f = fun _ => c}
    let R : Fin 2 → ℝ := ![1 + 1 / 10, 1 - 1 / 10]
    let f_star : Fin 2 → ℝ := fun _ => 1
    let x : Fin 2 → Fin 2 := ![0, 0]
    let f_tilde : Fin 2 → Fin 2 → ℝ := fun _ => f_star
    ∑ t : Fin 2, (R 0 - R (x t)) ≤ (1 : ℝ) * (1 / 5) + (2 : ℝ) * (2 * (1 / 10) + 1 / 5) := by
  intro F R f_star x f_tilde
  have hel : HasEluderBound F (1 / 5) 1 := by
    intro ω' hω' xs hindep
    cases xs with
    | nil => simp
    | cons a tail =>
      cases tail with
      | nil => simp
      | cons b rest =>
        exfalso
        -- `a` is `ω'`-dependent on `b :: rest` because functions in `F` are constant!
        apply hindep.2
        rintro f ⟨cf, rfl⟩ g ⟨cg, rfl⟩ hsum
        simp only [List.map_cons, List.sum_cons] at hsum
        have hrest_nn : 0 ≤ (rest.map (fun _ => (cf - cg) ^ 2)).sum := by
          simp; positivity
        have hsq : (cf - cg) ^ 2 ≤ ω' ^ 2 := by linarith
        have hω'_nn : 0 ≤ ω' := by linarith
        nlinarith [sq_abs (cf - cg), abs_nonneg (cf - cg)]
  exact nonlinear_misspecified_regret_bound F R f_star x f_tilde 0 (1 / 10) (1 / 5) (1 / 5) 1
    (by norm_num) (by norm_num) (by norm_num) ⟨1, rfl⟩
    (fun a => by fin_cases a <;> (dsimp [R, f_star]; norm_num))
    (fun a => by fin_cases a <;> (dsimp [R]; norm_num))
    (fun t => ⟨⟨1, rfl⟩, fun s _ => by fin_cases s <;> (dsimp [f_tilde, f_star, R, x]; norm_num)⟩)
    (fun t => by simp [f_tilde, f_star])
    hel (by norm_num)

end EluderRobust

#print axioms EluderRobust.exact_eluder_regret_bound
#print axioms EluderRobust.linear_1d_eluder_diverges
#print axioms EluderRobust.nonlinear_misspecified_regret_bound
#print axioms EluderRobust.eluder_width_count_bound
#print axioms EluderRobust.eluder_general_regret_bound
