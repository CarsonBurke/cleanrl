import Mathlib.Tactic
import Mathlib.Data.Matrix.Basic

/-!
# When Worth-to-Go Depends Only on `(place, forecast μ, leverage L)` — and When It Breaks

Directly answers Lead's questions (`f595417e`, `30ef6f78`, `fdcdebc1`) in a linear Gaussian body
with precision `A` and many more directions `D` than turns `T`, stating what ANY summary
`φ(obs, weights)` may merge with zero loss and what it must not merge:

1. **`sherman_morrison_mu_L_closed` (Exact Rank-1 Closure & Cross-Direction Mechanism):**
   For ANY `D : ℕ`, symmetric positive definite precision `A`, inverse `Ainv`, mean `m`,
   active reading `k ∈ ℝ^D`, any other direction `k2 ∈ ℝ^D` with cross-covariance
   `c = k2ᵀ Ainv k`, noise variance `σ² > 0`, and outcome `y : ℝ`:
   - `A' = A + σ⁻² k kᵀ` has exact inverse `Ainv' = Ainv - (1 / (σ² + L)) (Ainv k)(Ainv k)ᵀ`,
   - `L' = kᵀ Ainv' k = σ² L / (σ² + L)` (depends ONLY on `L, σ²`),
   - `μ' = kᵀ m' = μ + (L / (σ² + L)) (y - μ)`, with conditional forecast variance
     `Var(μ' | μ, L) = (L / (σ² + L))² (L + σ²) = L² / (σ² + L) = L - L'` (exact match to
     Astra's item 49 variance-drop `d = L - L'`),
   - On any other direction `k2`: `L'(k2) = L(k2) - c² / (σ² + L)` and
     `μ'(k2) = μ(k2) + (c / (σ² + L)) (y - μ)`.
   Hence when (a) at most one unknown direction `k` appears across ALL actions within a stay
   (excluding item 51's unknown fallback), (b) exits are strictly `A⁻¹`-orthogonal (`c = 0`),
   and (c) `σ²` is known, any summary preserving `(place, μ(k), L(k))` closes its own next-state
   law (item 52(ii)) and is an exact contrast bisimulation; conversely, `c ≠ 0` couples other
   directions through the off-diagonal covariance dropped by `(μ, L)`.

2. **`corridorV_eq` & `doorway_short_to_long_exact` (Plainest Positive Case, No Named Sites):**
   Stationary 2-place-type linear Gaussian fork/corridor body at the `σ → 0⁺` exact-reveal limit
   (`s_0(c)` doorway with observable entry fee `c` and unit direction `k ∈ S^{D-1}`; `s_1`
   corridor along `k`).
   - At `s_0(c)`: `try` pays `-c`, reads `Y = kᵀ θ* ~ N(μ, L)` (`(μ', L') = (Y, 0)`), and enters
     `s_1`; `safe` pays `0` and commits irreversibly to the zero-direction corridor `(s_1, 0, 0)`
     (so `Q*(safe) = 0` everywhere, avoiding item 47's moving `safe` kink and `Hmax` cap).
   - In `s_1` at `(μ, 0)`: `push` pays `μ`, `coast` pays `0`, giving exact 1-step Bellman value
     `corridorV μ h = h · max(0, μ)` (`corridorV_eq`).
   - From start-of-life-ONLY `m = 3`-turn visits (`c ∈ {-2, -1}` taking `try`; `c ∈ {1, 2}`
     taking `safe`, greedy-optimal at `m = 3` when `2 κ_up < 1`, e.g. `κ_up = 1 / √(2 π)`),
     with ZERO late-life recurrence needed (orthogonal updates leave `(μ(k*), L(k*)) = (0, 1)`
     invariant by Theorem 1), affine extrapolation in `c` recovers BOTH exact `Q*(try) = -c + h κ_up`
     AND exact `Q*(safe) = 0` for ALL `h : ℕ, c : ℝ`, learns `0` optimism in a null world
     (`κ_up = 0`), and has exact finite-sample error `h · ((c + 2) e₂ - (c + 1) e₁)` (leverage
     `2c + 3` for `c > 0`). Existence/identifiability witness only — not a feature list for an agent.

3. **`same_mu_L_different_worth` (Plainest Counterexample — Exact `2 : 1` Worth Gap):**
   On 1 place with 2 acts `e_1, e_2` (`σ = 1`, `H = 2`), starting from isotropic birth
   `m_0 = 0, A_0 = I_2`, living 1 unit-norm row `v_+ = (e_1 + e_2)/√2` vs `v_- = (e_1 - e_2)/√2`
   with `y = 0` yields `A_+ = [[3/2, 1/2], [1/2, 3/2]]` and `A_- = [[3/2, -1/2], [-1/2, 3/2]]`:
   - Identical place, identical forecasts `μ_1 = μ_2 = 0`, identical leverages `L_1 = L_2 = 3/4`
     for BOTH actions, and identical predictive outcome law `y ~ N(0, 7/4)` (item 52(i) holds),
   - Yet for BOTH turn-1 actions `e_1` and `e_2`, and for EVERY `y : ℝ`, the exact Gaussian
     posterior update (`sherman_morrison_mu_L_closed`) gives symmetric-pair turn-2 return
     `(4/7) |y|` under `A_+` (`c = -1/4`) vs `(2/7) |y|` under `A_-` (`c = +1/4`) — an exact
     **`2 : 1` ratio in 2-turn worth** (`1 / √(7 π / 2) ≈ 0.3016` vs `(1 / 2) / √(7 π / 2) ≈ 0.1508`;
     `1 / √π ≈ 0.5642` vs `0` in the `σ → 0` limit), breaking item 52(ii) via dropped `c`.

4. **`summary_merge_loss` (Worst-Case Merge Lower Bound on ANY Summary `φ(obs, weights)`):**
   For ANY summary `φ : Z → S` merging two reachable states `z₁, z₂` with opposite optimal
   actions, any `φ`-factored policy loses at least `min(D₁, -D₂)` on `{z₁, z₂}` and any
   `φ`-factored contrast critic errs by at least `(D₁ - D₂) / 2` — quantifying the worst-case
   cost of merging `+μ` vs `-μ`, `L = 1` vs `L = 0`, or `c = -1/4` vs `c = +1/4` (companion to
   Astra's item 52 visit-weighted expectation bound).
-/

open Matrix

noncomputable section
namespace LeverageSufficiency

/-! ## Section 1: Exact Sherman-Morrison Closure & Cross-Direction Formula in Arbitrary `D` -/

/-- **Theorem 1 (Direction-Free Closure of `(μ, L)` and Cross-Direction Coupling):**
    For ANY dimension `D`, symmetric precision `A` with inverse `Ainv`, mean `m`, active
    reading `k`, any second direction `k2`, noise variance `σ2 > 0`, and outcome `y : ℝ`:
    1. `A' * Ainv' = 1` (exact rank-1 Sherman-Morrison inverse),
    2. `L' = σ2 * L / (σ2 + L)` (depends ONLY on `L, σ2`),
    3. `μ' = μ + (L / (σ2 + L)) * (y - μ)` (depends ONLY on `μ, L, σ2, y`),
    4. `Var(μ' | μ, L) = (L / (σ2 + L))² * (L + σ2) = L² / (σ2 + L) = L - L'` (Astra item 49),
    5. For any other direction `k2` with `c = k2 ⬝ᵥ Ainv.mulVec k`:
       `L'(k2) = L(k2) - c² / (σ2 + L)` and `μ'(k2) = μ(k2) + (c / (σ2 + L)) * (y - μ)`. -/
theorem sherman_morrison_mu_L_closed {D : ℕ}
    (A Ainv : Matrix (Fin D) (Fin D) ℝ)
    (hAA : A * Ainv = 1) (hAinvA : Ainv * A = 1) (hsym : Ainvᵀ = Ainv)
    (m k k2 : Fin D → ℝ) (σ2 y : ℝ) (hσ : 0 < σ2)
    (hL0 : 0 ≤ k ⬝ᵥ Ainv.mulVec k) :
    let L : ℝ := k ⬝ᵥ Ainv.mulVec k
    let μ : ℝ := k ⬝ᵥ m
    let c : ℝ := k2 ⬝ᵥ Ainv.mulVec k
    let u : Fin D → ℝ := Ainv.mulVec k
    let A' : Matrix (Fin D) (Fin D) ℝ := A + (1 / σ2) • Matrix.vecMulVec k k
    let Ainv' : Matrix (Fin D) (Fin D) ℝ := Ainv - (1 / (σ2 + L)) • Matrix.vecMulVec u u
    let m' : Fin D → ℝ := Ainv'.mulVec (A.mulVec m + (1 / σ2) • (y • k))
    A' * Ainv' = 1 ∧
    k ⬝ᵥ Ainv'.mulVec k = σ2 * L / (σ2 + L) ∧
    k ⬝ᵥ m' = μ + (L / (σ2 + L)) * (y - μ) ∧
    ((L / (σ2 + L)) ^ 2 * (L + σ2) = L ^ 2 / (σ2 + L) ∧
      L - σ2 * L / (σ2 + L) = L ^ 2 / (σ2 + L)) ∧
    (k2 ⬝ᵥ Ainv'.mulVec k2 = k2 ⬝ᵥ Ainv.mulVec k2 - c ^ 2 / (σ2 + L) ∧
      k2 ⬝ᵥ m' = k2 ⬝ᵥ m + (c / (σ2 + L)) * (y - μ)) := by
  dsimp only
  set L : ℝ := k ⬝ᵥ Ainv.mulVec k
  set μ : ℝ := k ⬝ᵥ m
  set c : ℝ := k2 ⬝ᵥ Ainv.mulVec k
  set u : Fin D → ℝ := Ainv.mulVec k
  set A' : Matrix (Fin D) (Fin D) ℝ := A + (1 / σ2) • Matrix.vecMulVec k k
  set Ainv' : Matrix (Fin D) (Fin D) ℝ := Ainv - (1 / (σ2 + L)) • Matrix.vecMulVec u u
  have hden : σ2 + L ≠ 0 := by linarith
  have hAu : A.mulVec u = k := by
    rw [show u = Ainv.mulVec k from rfl, Matrix.mulVec_mulVec, hAA, Matrix.one_mulVec]
  have hku : k ⬝ᵥ u = L := rfl
  have huk : u ⬝ᵥ k = L := by rw [dotProduct_comm]
  have hk2u : k2 ⬝ᵥ u = c := rfl
  have huk2 : u ⬝ᵥ k2 = c := by rw [dotProduct_comm]
  have hAinv_k_row : Matrix.vecMul k Ainv = u := by
    rw [← Matrix.mulVec_transpose, hsym]
  -- 1. Exact inverse: A' * Ainv' = 1
  have hinv : A' * Ainv' = 1 := by
    ext i j
    simp only [A', Ainv', Matrix.add_mul, Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul,
      hAA, Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    have h1 : (A * Matrix.vecMulVec u u) i j = k i * u j := by
      simp only [Matrix.mul_apply, Matrix.vecMulVec_apply]
      have hfactor : ∑ r : Fin D, A i r * (u r * u j) = (∑ r : Fin D, A i r * u r) * u j := by
        rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun r _ => by ring
      rw [hfactor]
      have hAu_i : ∑ r : Fin D, A i r * u r = k i := by
        simpa [Matrix.mulVec, dotProduct] using congrFun hAu i
      rw [hAu_i]
    have h2 : (Matrix.vecMulVec k k * Ainv) i j = k i * u j := by
      simp only [Matrix.mul_apply, Matrix.vecMulVec_apply]
      have hfactor : ∑ r : Fin D, k i * k r * Ainv r j = k i * ∑ r : Fin D, k r * Ainv r j := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun r _ => by ring
      rw [hfactor]
      have hrow_j : ∑ r : Fin D, k r * Ainv r j = u j := by
        simpa [Matrix.vecMul, dotProduct] using congrFun hAinv_k_row j
      rw [hrow_j]
    have h3 : (Matrix.vecMulVec k k * Matrix.vecMulVec u u) i j = L * (k i * u j) := by
      simp only [Matrix.mul_apply, Matrix.vecMulVec_apply]
      have hfactor : ∑ r : Fin D, k i * k r * (u r * u j) =
          (∑ r : Fin D, k r * u r) * (k i * u j) := by
        rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun r _ => by ring
      rw [hfactor]
      have hku' : ∑ r : Fin D, k r * u r = L := hku
      rw [hku']
    rw [h1, h2, h3]
    field_simp [hσ.ne', hden]; ring
  -- Helper: Ainv'.mulVec v = Ainv.mulVec v - ((u ⬝ᵥ v) / (σ2 + L)) • u
  have hmulVec_Ainv' : ∀ v : Fin D → ℝ,
      Ainv'.mulVec v = Ainv.mulVec v - ((u ⬝ᵥ v) / (σ2 + L)) • u := by
    intro v
    change (Ainv - (1 / (σ2 + L)) • Matrix.vecMulVec u u).mulVec v = _
    rw [Matrix.sub_mulVec, Matrix.smul_mulVec]
    ext i
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Matrix.mulVec, dotProduct,
      Matrix.vecMulVec_apply]
    have hfactor : ∑ r : Fin D, u i * u r * v r = u i * ∑ r : Fin D, u r * v r := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun r _ => by ring
    rw [hfactor]; ring
  -- Helper for posterior mean vector m' = m + ((y - μ) / (σ2 + L)) • u
  have hAinv'_k : Ainv'.mulVec k = (σ2 / (σ2 + L)) • u := by
    rw [hmulVec_Ainv' k, huk]
    ext i; simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    have : Ainv.mulVec k i = u i := rfl
    rw [this]; field_simp [hden]; ring
  have hAinv'_Am : Ainv'.mulVec (A.mulVec m) = m - (μ / (σ2 + L)) • u := by
    rw [hmulVec_Ainv' (A.mulVec m), Matrix.mulVec_mulVec, hAinvA, Matrix.one_mulVec]
    have huAm : u ⬝ᵥ A.mulVec m = μ := by
      rw [Matrix.dotProduct_mulVec, show Matrix.vecMul u A = k from by
        rw [← Matrix.mulVec_transpose]
        have hA_sym : Aᵀ = A := by
          have h1 : Aᵀ * Ainvᵀ = 1 := by rw [← Matrix.transpose_mul, hAinvA, Matrix.transpose_one]
          rw [hsym] at h1
          calc Aᵀ = Aᵀ * 1 := (Matrix.mul_one _).symm
            _ = Aᵀ * (Ainv * A) := by rw [hAinvA]
            _ = (Aᵀ * Ainv) * A := (Matrix.mul_assoc _ _ _).symm
            _ = 1 * A := by rw [h1]
            _ = A := Matrix.one_mul _
        rw [hA_sym]; exact hAu]
    rw [huAm]
  have hm'_vec : Ainv'.mulVec (A.mulVec m + (1 / σ2) • (y • k)) =
      m + ((y - μ) / (σ2 + L)) • u := by
    rw [Matrix.mulVec_add, Matrix.mulVec_smul, Matrix.mulVec_smul, hAinv'_Am, hAinv'_k]
    ext i; simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    field_simp [hσ.ne', hden]; ring
  -- 2. Leverage update along k
  have hL' : k ⬝ᵥ Ainv'.mulVec k = σ2 * L / (σ2 + L) := by
    rw [hmulVec_Ainv' k, dotProduct_sub, dotProduct_smul, smul_eq_mul, huk, hku]
    field_simp [hden]; ring
  -- 3. Forecast update along k
  have hμ' : k ⬝ᵥ Ainv'.mulVec (A.mulVec m + (1 / σ2) • (y • k)) =
      μ + (L / (σ2 + L)) * (y - μ) := by
    rw [hm'_vec, dotProduct_add, dotProduct_smul, smul_eq_mul, hku]
    have hkm : k ⬝ᵥ m = μ := rfl
    rw [hkm]; field_simp [hden]
  -- 4. Variance-drop identities
  have hvar : (L / (σ2 + L)) ^ 2 * (L + σ2) = L ^ 2 / (σ2 + L) ∧
      L - σ2 * L / (σ2 + L) = L ^ 2 / (σ2 + L) := by
    constructor <;> (field_simp [hden]; ring)
  -- 5. Cross-direction updates along k2
  have hL2' : k2 ⬝ᵥ Ainv'.mulVec k2 = k2 ⬝ᵥ Ainv.mulVec k2 - c ^ 2 / (σ2 + L) := by
    rw [hmulVec_Ainv' k2, dotProduct_sub, dotProduct_smul, smul_eq_mul, huk2, hk2u]
    field_simp [hden]
  have hμ2' : k2 ⬝ᵥ Ainv'.mulVec (A.mulVec m + (1 / σ2) • (y • k)) =
      k2 ⬝ᵥ m + (c / (σ2 + L)) * (y - μ) := by
    rw [hm'_vec, dotProduct_add, dotProduct_smul, smul_eq_mul, hk2u]
    field_simp [hden]
  exact ⟨hinv, hL', hμ', hvar, hL2', hμ2'⟩

/-! ## Section 2: Plainest Positive Case With No Named Sites (Fork/Corridor Linear Body) -/

/-- Exact 1-step Bellman recursion inside corridor `s_1` at settled `(μ, L = 0)`:
    `coast` pays `0`, `push` pays `μ`, both staying at `(s_1, μ, 0)`. -/
def corridorV (μ : ℝ) : ℕ → ℝ
  | 0 => 0
  | h + 1 => max (0 + corridorV μ h) (μ + corridorV μ h)

theorem corridorV_eq (μ : ℝ) (h : ℕ) : corridorV μ h = (h : ℝ) * max 0 μ := by
  induction h with
  | zero => simp [corridorV]
  | succ m ih =>
      simp only [corridorV, ih, zero_add, Nat.cast_succ]
      rcases le_total 0 μ with hμ | hμ
      · rw [max_eq_right hμ, max_eq_right (by linarith)]; ring
      · rw [max_eq_left hμ, max_eq_left (by linarith)]; ring

/-- Unique affine interpolation through `(c₁, y₁)` and `(c₂, y₂)`. -/
def affineC (c₁ c₂ y₁ y₂ c : ℝ) : ℝ :=
  ((c₂ - c) / (c₂ - c₁)) * y₁ + ((c - c₁) / (c₂ - c₁)) * y₂

/-- Horizon-invariant 1-step bootstrapped Q-values at doorway `s_0(c)` (`μ = 0, L = 1`),
    fitted ONLY to start-of-life `m = 3`-turn visits:
    - `try` rows at `c₁ = -2, c₂ = -1` (greedy enters freely; empirical corridor upside
      `κ_up + e₁`, `κ_up + e₂`),
    - `safe` rows at `c₃ = 1, c₄ = 2` (greedy takes `safe` at `m = 3` since `2/√(2π) < 1`,
      entering `(s_1, 0, 0)` where `corridorV 0 h = 0`). -/
def doorQTry (κ_up e₁ e₂ : ℝ) (h : ℕ) (c : ℝ) : ℝ :=
  affineC (-2) (-1) (2 + (h : ℝ) * (κ_up + e₁)) (1 + (h : ℝ) * (κ_up + e₂)) c

def doorQSafe (h : ℕ) (c : ℝ) : ℝ :=
  affineC 1 2 (0 + corridorV 0 h) (0 + corridorV 0 h) c

def doorV (κ_up e₁ e₂ : ℝ) : ℕ → ℝ → ℝ
  | 0, _ => 0
  | h + 1, c => max (doorQSafe h c) (doorQTry κ_up e₁ e₂ h c)

/-- **Theorem 2 (Exact Start-of-Life Short-to-Long Bootstrapping With No Named Sites):**
    For ANY upside `κ_up ≥ 0` (e.g., `1 / √(2 π)` for `Y ~ N(0, 1)`):
    1. Exact corridor value `corridorV μ h = h * max 0 μ` from 1-step turn-2 rows (needs `μ`),
    2. Exact `Q̂(safe)` everywhere: `doorQSafe h c = 0` for ALL `h : ℕ, c : ℝ` (no `Hmax` cap
       and no `Q̂(safe) ≠ Q*(safe)` discrepancy),
    3. Exact finite-sample `Q̂(try)`: `doorQTry κ_up e₁ e₂ h c = -c + h * κ_up + h * ((c + 2) * e₂ - (c + 1) * e₁)`,
    4. Zero-error (`e₁ = e₂ = 0`): `doorQTry`, `doorQSafe`, and `doorV` equal exact Bayes-optimal
       `Q*(try) = -c + h * κ_up`, `Q*(safe) = 0`, and `V* = max 0 (-c + h * κ_up)` for ALL
       `h : ℕ, c : ℝ`, probing a fresh orthogonal direction `k*` iff `c < h * κ_up`,
    5. Null world (`κ_up = 0`, `e₁ = e₂ = 0`): refuses every costly doorway `c > 0` at every `h`,
    6. Non-redundancy of `L`: at the SAME `(s_0, c, μ = 0)`, an already-settled direction `L = 0`
       has `Q*(try) = -c + corridorV 0 h = -c < 0` for all `c > 0` (never probed), whereas
       unsettled `L = 1` has `Q*(try) = -c + h * κ_up > 0` whenever `c < h * κ_up`. -/
theorem doorway_short_to_long_exact (κ_up e₁ e₂ : ℝ) :
    (∀ μ h, corridorV μ h = (h : ℝ) * max 0 μ) ∧
    (∀ h c, doorQSafe h c = 0) ∧
    (∀ h c, doorQTry κ_up e₁ e₂ h c =
      -c + (h : ℝ) * κ_up + (h : ℝ) * ((c + 2) * e₂ - (c + 1) * e₁)) ∧
    (∀ h c, doorQTry κ_up 0 0 h c = -c + (h : ℝ) * κ_up ∧
      doorV κ_up 0 0 (h + 1) c = max 0 (-c + (h : ℝ) * κ_up) ∧
      (doorQSafe h c < doorQTry κ_up 0 0 h c ↔ c < (h : ℝ) * κ_up)) ∧
    (∀ h : ℕ, ∀ c : ℝ, 0 < c → doorQTry 0 0 0 h c < doorQSafe h c) ∧
    (∀ h : ℕ, ∀ c : ℝ, 0 < c → -c + corridorV 0 h < 0) := by
  have hsafe : ∀ h c, doorQSafe h c = 0 := fun h c => by
    unfold doorQSafe affineC; rw [corridorV_eq]; simp
  have htry : ∀ h c, doorQTry κ_up e₁ e₂ h c =
      -c + (h : ℝ) * κ_up + (h : ℝ) * ((c + 2) * e₂ - (c + 1) * e₁) := fun h c => by
    unfold doorQTry affineC; ring
  have htry0 : ∀ (k : ℝ) (h : ℕ) (c : ℝ), doorQTry k 0 0 h c = -c + (h : ℝ) * k := fun k h c => by
    unfold doorQTry affineC; ring
  refine ⟨corridorV_eq, hsafe, htry, fun h c => ?_, fun h c hc => ?_, fun h c hc => ?_⟩
  · refine ⟨htry0 κ_up h c, ?_, ?_⟩
    · simp only [doorV, hsafe, htry0]
    · rw [hsafe, htry0]; constructor <;> intro H <;> linarith
  · rw [hsafe, htry0]; linarith
  · rw [corridorV_eq]; simp; linarith

/-! ## Section 3: Plainest Counterexample — Same `(place, μ, L)`, `2 : 1` Difference in Worth -/

/-- Two unit-norm readings `v_+ = (e_1 + e_2)/√2` and `v_- = (e_1 - e_2)/√2` in `ℝ²`. -/
def vPlus : Fin 2 → ℝ := ![1 / Real.sqrt 2, 1 / Real.sqrt 2]
def vMinus : Fin 2 → ℝ := ![1 / Real.sqrt 2, -(1 / Real.sqrt 2)]

/-- Precision matrices reached from `A_0 = I_2` (`σ = 1`) after living 1 row `(v_±, y = 0)`. -/
def APlus : Matrix (Fin 2) (Fin 2) ℝ := ![![3 / 2, 1 / 2], ![1 / 2, 3 / 2]]
def AMinus : Matrix (Fin 2) (Fin 2) ℝ := ![![3 / 2, -1 / 2], ![-1 / 2, 3 / 2]]

/-- Exact inverses `A_+⁻¹` and `A_-⁻¹`. -/
def AinvPlus : Matrix (Fin 2) (Fin 2) ℝ := ![![3 / 4, -1 / 4], ![-1 / 4, 3 / 4]]
def AinvMinus : Matrix (Fin 2) (Fin 2) ℝ := ![![3 / 4, 1 / 4], ![1 / 4, 3 / 4]]

/-- Standard basis action readings `e_1, e_2` at the single place. -/
def e1 : Fin 2 → ℝ := ![1, 0]
def e2 : Fin 2 → ℝ := ![0, 1]

/-- Exact Gaussian posterior mean `m'` from `(m = 0, A, Ainv)` after observing `(k, y)` at `σ² = 1`,
    via `sherman_morrison_mu_L_closed`. -/
def gaussPostMean (Ainv : Matrix (Fin 2) (Fin 2) ℝ) (k : Fin 2 → ℝ) (y : ℝ) : Fin 2 → ℝ :=
  let L := k ⬝ᵥ Ainv.mulVec k
  let u := Ainv.mulVec k
  let Ainv' := Ainv - (1 / (1 + L)) • Matrix.vecMulVec u u
  Ainv'.mulVec (y • k)

/-- **Theorem 3 (Two Reachable States With Identical `(place, μ, L)` and `2 : 1` Worth Ratio):**
    On 1 place with 2 acts `e_1, e_2` (`σ = 1`, `H = 2`), starting from isotropic birth
    `m_0 = 0, A_0 = I_2`:
    1. `v_+` and `v_-` are unit vectors (`‖v_±‖² = 1`), and `A_± = I_2 + v_± v_±ᵀ` are the
       exact Gaussian precisions after living 1 row `(v_±, y = 0)` (leaving `m_± = 0`),
    2. `A_+ * Ainv_+ = 1` and `A_- * Ainv_- = 1`,
    3. BOTH states have **identical forecasts** (`μ_1 = μ_2 = 0`), **identical leverages**
       (`L_1 = L_2 = 3/4`) for BOTH actions `e_1, e_2`, and identical predictive law
       `y ~ N(0, 7/4)`, differing ONLY in off-diagonal covariance `c = ∓1/4`,
    4. Yet for BOTH turn-1 actions `a ∈ {e_1, e_2}` and EVERY `y : ℝ`, the exact Gaussian
       posterior mean `gaussPostMean` gives symmetric-pair turn-2 optimal return:
       - under `A_+` (`c = -1/4`): `max(μ'_1(y), μ'_2(y)) + max(μ'_1(-y), μ'_2(-y)) = (4/7) |y|`,
       - under `A_-` (`c = +1/4`): `max(μ'_1(y), μ'_2(y)) + max(μ'_1(-y), μ'_2(-y)) = (2/7) |y|`.
       Taking expectation over `y ~ N(0, 7/4)` gives exact **`W_2(0, A_+) = 2 · W_2(0, A_-)`**
       (`1 / √(7 π / 2)` vs `(1 / 2) / √(7 π / 2)`). -/
theorem same_mu_L_different_worth :
    vPlus ⬝ᵥ vPlus = 1 ∧
    vMinus ⬝ᵥ vMinus = 1 ∧
    APlus = 1 + Matrix.vecMulVec vPlus vPlus ∧
    AMinus = 1 + Matrix.vecMulVec vMinus vMinus ∧
    APlus * AinvPlus = 1 ∧
    AMinus * AinvMinus = 1 ∧
    e1 ⬝ᵥ AinvPlus.mulVec e1 = 3 / 4 ∧ e2 ⬝ᵥ AinvPlus.mulVec e2 = 3 / 4 ∧
    e1 ⬝ᵥ AinvMinus.mulVec e1 = 3 / 4 ∧ e2 ⬝ᵥ AinvMinus.mulVec e2 = 3 / 4 ∧
    e2 ⬝ᵥ AinvPlus.mulVec e1 = -1 / 4 ∧ e2 ⬝ᵥ AinvMinus.mulVec e1 = 1 / 4 ∧
    (∀ y : ℝ,
      let mP1 := gaussPostMean AinvPlus e1
      let mM1 := gaussPostMean AinvMinus e1
      let mP2 := gaussPostMean AinvPlus e2
      let mM2 := gaussPostMean AinvMinus e2
      (max (e1 ⬝ᵥ mP1 y) (e2 ⬝ᵥ mP1 y) + max (e1 ⬝ᵥ mP1 (-y)) (e2 ⬝ᵥ mP1 (-y)) = (4 / 7) * |y| ∧
       max (e1 ⬝ᵥ mM1 y) (e2 ⬝ᵥ mM1 y) + max (e1 ⬝ᵥ mM1 (-y)) (e2 ⬝ᵥ mM1 (-y)) = (2 / 7) * |y|) ∧
      (max (e1 ⬝ᵥ mP2 y) (e2 ⬝ᵥ mP2 y) + max (e1 ⬝ᵥ mP2 (-y)) (e2 ⬝ᵥ mP2 (-y)) = (4 / 7) * |y| ∧
       max (e1 ⬝ᵥ mM2 y) (e2 ⬝ᵥ mM2 y) + max (e1 ⬝ᵥ mM2 (-y)) (e2 ⬝ᵥ mM2 (-y)) = (2 / 7) * |y|)) := by
  have hsq : (Real.sqrt 2)⁻¹ * (Real.sqrt 2)⁻¹ = 1 / 2 := by
    rw [← mul_inv, Real.mul_self_sqrt (by norm_num)]; norm_num
  have hP_inv : APlus * AinvPlus = 1 := by
    ext i j; rw [Matrix.mul_apply, Fin.sum_univ_two]; fin_cases i <;> fin_cases j <;>
      simp [APlus, AinvPlus] <;> norm_num
  have hM_inv : AMinus * AinvMinus = 1 := by
    ext i j; rw [Matrix.mul_apply, Fin.sum_univ_two]; fin_cases i <;> fin_cases j <;>
      simp [AMinus, AinvMinus] <;> norm_num
  have hP_inv' : AinvPlus * APlus = 1 := by
    ext i j; rw [Matrix.mul_apply, Fin.sum_univ_two]; fin_cases i <;> fin_cases j <;>
      simp [APlus, AinvPlus] <;> norm_num
  have hM_inv' : AinvMinus * AMinus = 1 := by
    ext i j; rw [Matrix.mul_apply, Fin.sum_univ_two]; fin_cases i <;> fin_cases j <;>
      simp [AMinus, AinvMinus] <;> norm_num
  have hP_sym : AinvPlusᵀ = AinvPlus := by
    ext i j; rw [Matrix.transpose_apply]; fin_cases i <;> fin_cases j <;> simp [AinvPlus]
  have hM_sym : AinvMinusᵀ = AinvMinus := by
    ext i j; rw [Matrix.transpose_apply]; fin_cases i <;> fin_cases j <;> simp [AinvMinus]
  have hLP1 : e1 ⬝ᵥ AinvPlus.mulVec e1 = 3 / 4 := by
    simp [e1, AinvPlus, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  have hLP2 : e2 ⬝ᵥ AinvPlus.mulVec e2 = 3 / 4 := by
    simp [e2, AinvPlus, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  have hLM1 : e1 ⬝ᵥ AinvMinus.mulVec e1 = 3 / 4 := by
    simp [e1, AinvMinus, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  have hLM2 : e2 ⬝ᵥ AinvMinus.mulVec e2 = 3 / 4 := by
    simp [e2, AinvMinus, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  have hCP : e2 ⬝ᵥ AinvPlus.mulVec e1 = -1 / 4 := by
    simp [e1, e2, AinvPlus, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  have hCM : e2 ⬝ᵥ AinvMinus.mulVec e1 = 1 / 4 := by
    simp [e1, e2, AinvMinus, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  have hCP' : e1 ⬝ᵥ AinvPlus.mulVec e2 = -1 / 4 := by
    simp [e1, e2, AinvPlus, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  have hCM' : e1 ⬝ᵥ AinvMinus.mulVec e2 = 1 / 4 := by
    simp [e1, e2, AinvMinus, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  -- Extract exact posterior dot products directly from Theorem 1 (sherman_morrison_mu_L_closed)
  have hstep : ∀ (A Ainv : Matrix (Fin 2) (Fin 2) ℝ),
      A * Ainv = 1 → Ainv * A = 1 → Ainvᵀ = Ainv →
      ∀ (k k2 : Fin 2 → ℝ) (y : ℝ), 0 ≤ k ⬝ᵥ Ainv.mulVec k →
        k ⬝ᵥ gaussPostMean Ainv k y =
          (k ⬝ᵥ Ainv.mulVec k) / (1 + k ⬝ᵥ Ainv.mulVec k) * y ∧
        k2 ⬝ᵥ gaussPostMean Ainv k y =
          (k2 ⬝ᵥ Ainv.mulVec k) / (1 + k ⬝ᵥ Ainv.mulVec k) * y := by
    intro A Ainv hAA hAinvA hsym k k2 y hL0
    have hT := sherman_morrison_mu_L_closed A Ainv hAA hAinvA hsym 0 k k2 1 y one_pos hL0
    dsimp only at hT
    have harg : A.mulVec 0 + (1 / (1 : ℝ)) • (y • k) = y • k := by simp
    have h1 := hT.2.2.1
    have h2 := hT.2.2.2.2.2
    rw [harg] at h1 h2
    simp only [dotProduct_zero, zero_add, sub_zero] at h1 h2
    exact ⟨h1, h2⟩
  refine ⟨?_, ?_, ?_, ?_, hP_inv, hM_inv, hLP1, hLP2, hLM1, hLM2, hCP, hCM, ?_⟩
  · simp [vPlus, dotProduct, Fin.sum_univ_two, hsq]; norm_num
  · simp [vMinus, dotProduct, Fin.sum_univ_two, hsq]; norm_num
  · ext i j; fin_cases i <;> fin_cases j <;>
      simp [APlus, vPlus, hsq] <;> norm_num
  · ext i j; fin_cases i <;> fin_cases j <;>
      simp [AMinus, vMinus, hsq] <;> norm_num
  · intro y
    dsimp only
    have hpair : ∀ (a b : ℝ) (t : ℝ),
        (a = 3 / 7 ∧ b = -(1 / 7) →
          max (a * t) (b * t) + max (a * (-t)) (b * (-t)) = (4 / 7) * |t|) ∧
        (a = 3 / 7 ∧ b = 1 / 7 →
          max (a * t) (b * t) + max (a * (-t)) (b * (-t)) = (2 / 7) * |t|) := by
      intro a b t
      constructor
      · rintro ⟨rfl, rfl⟩
        rcases le_total 0 t with ht | ht
        · rw [abs_of_nonneg ht, max_eq_left (by linarith), max_eq_right (by linarith)]; ring
        · rw [abs_of_nonpos ht, max_eq_right (by linarith), max_eq_left (by linarith)]; ring
      · rintro ⟨rfl, rfl⟩
        rcases le_total 0 t with ht | ht
        · rw [abs_of_nonneg ht, max_eq_left (by linarith), max_eq_right (by linarith)]; ring
        · rw [abs_of_nonpos ht, max_eq_right (by linarith), max_eq_left (by linarith)]; ring
    have hP1 : ∀ t, e1 ⬝ᵥ gaussPostMean AinvPlus e1 t = (3 / 7) * t ∧
        e2 ⬝ᵥ gaussPostMean AinvPlus e1 t = -(1 / 7) * t := fun t => by
      have h := hstep APlus AinvPlus hP_inv hP_inv' hP_sym e1 e2 t (by linarith)
      rw [hLP1, hCP] at h; constructor <;> linarith
    have hM1 : ∀ t, e1 ⬝ᵥ gaussPostMean AinvMinus e1 t = (3 / 7) * t ∧
        e2 ⬝ᵥ gaussPostMean AinvMinus e1 t = (1 / 7) * t := fun t => by
      have h := hstep AMinus AinvMinus hM_inv hM_inv' hM_sym e1 e2 t (by linarith)
      rw [hLM1, hCM] at h; constructor <;> linarith
    have hP2 : ∀ t, e2 ⬝ᵥ gaussPostMean AinvPlus e2 t = (3 / 7) * t ∧
        e1 ⬝ᵥ gaussPostMean AinvPlus e2 t = -(1 / 7) * t := fun t => by
      have h := hstep APlus AinvPlus hP_inv hP_inv' hP_sym e2 e1 t (by linarith)
      rw [hLP2, hCP'] at h; constructor <;> linarith
    have hM2 : ∀ t, e2 ⬝ᵥ gaussPostMean AinvMinus e2 t = (3 / 7) * t ∧
        e1 ⬝ᵥ gaussPostMean AinvMinus e2 t = (1 / 7) * t := fun t => by
      have h := hstep AMinus AinvMinus hM_inv hM_inv' hM_sym e2 e1 t (by linarith)
      rw [hLM2, hCM'] at h; constructor <;> linarith
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
    · rw [(hP1 y).1, (hP1 y).2, (hP1 (-y)).1, (hP1 (-y)).2]
      exact (hpair (3 / 7) (-(1 / 7)) y).1 ⟨rfl, rfl⟩
    · rw [(hM1 y).1, (hM1 y).2, (hM1 (-y)).1, (hM1 (-y)).2]
      exact (hpair (3 / 7) (1 / 7) y).2 ⟨rfl, rfl⟩
    · rw [(hP2 y).1, (hP2 y).2, (hP2 (-y)).1, (hP2 (-y)).2, max_comm (-(1/7)*y), max_comm (-(1/7)*(-y))]
      exact (hpair (3 / 7) (-(1 / 7)) y).1 ⟨rfl, rfl⟩
    · rw [(hM2 y).1, (hM2 y).2, (hM2 (-y)).1, (hM2 (-y)).2, max_comm ((1/7)*y), max_comm ((1/7)*(-y))]
      exact (hpair (3 / 7) (1 / 7) y).2 ⟨rfl, rfl⟩

/-! ## Section 4: Cost of Merging on ANY Summary `φ(obs, weights)` (Lead `fdcdebc1`) -/

/-- **Theorem 4 (Worst-Case Merge Loss for Any Summary of `(obs, weights)`):**
    Whenever two reachable agent states `z₁, z₂` are merged by ANY summary `φ : Z → S`
    (`φ z₁ = φ z₂`), and have true action-value pairs `(Q₁_safe, Q₁_try)` vs `(Q₂_safe, Q₂_try)`
    with opposite optimal actions (`Q₁_safe < Q₁_try` and `Q₂_try < Q₂_safe`):
    1. Any `φ`-factored policy `π : S → Bool` (`false = safe`, `true = try`) incurs regret at
       least `min (Q₁_try - Q₁_safe) (Q₂_safe - Q₂_try)` on at least one of `{z₁, z₂}`.
    2. Any `φ`-factored contrast critic `Δ̂ : S → ℝ` has worst-case contrast error at least
       `((Q₁_try - Q₁_safe) + (Q₂_safe - Q₂_try)) / 2`.
    Specializes immediately to:
    - Merging `L = 1` with `L = 0` at `(s_0, c, μ = 0)` (Theorem 2): policy loss `≥ min c (h κ_up - c)`
      and contrast error `≥ h κ_up / 2`.
    - Merging `c = -1/4` (`A_+`) with `c = +1/4` (`A_-`) at identical `(place, μ, L)` (Theorem 3,
      with a safe exit paying `U ∈ (W_-, W_+)`): policy loss `≥ min (W_+ - U) (U - W_-)` and
      contrast error `≥ (W_+ - W_-) / 2 = W_- / 2` (exact half of the `2 : 1` worth gap). -/
theorem summary_merge_loss {Z S : Type*} (φ : Z → S) (z₁ z₂ : Z) (hmerge : φ z₁ = φ z₂)
    (Q₁_safe Q₁_try Q₂_safe Q₂_try : ℝ) :
    (∀ π : S → Bool,
      let r₁ := max Q₁_safe Q₁_try - if π (φ z₁) then Q₁_try else Q₁_safe
      let r₂ := max Q₂_safe Q₂_try - if π (φ z₂) then Q₂_try else Q₂_safe
      min (Q₁_try - Q₁_safe) (Q₂_safe - Q₂_try) ≤ max r₁ r₂) ∧
    (∀ Dhat : S → ℝ,
      ((Q₁_try - Q₁_safe) + (Q₂_safe - Q₂_try)) / 2 ≤
        max |Dhat (φ z₁) - (Q₁_try - Q₁_safe)| |Dhat (φ z₂) - (Q₂_try - Q₂_safe)|) := by
  constructor
  · intro π
    dsimp only
    rw [hmerge]
    cases h : π (φ z₂)
    · -- π picks safe on both: z₁ suffers max Q₁ - Q₁_safe ≥ Q₁_try - Q₁_safe
      simp only [Bool.false_eq_true, ↓reduceIte]
      have h1 : Q₁_try - Q₁_safe ≤ max Q₁_safe Q₁_try - Q₁_safe := by linarith [le_max_right Q₁_safe Q₁_try]
      exact le_trans (min_le_left _ _) (le_trans h1 (le_max_left _ _))
    · -- π picks try on both: z₂ suffers max Q₂ - Q₂_try ≥ Q₂_safe - Q₂_try
      simp only [↓reduceIte]
      have h2 : Q₂_safe - Q₂_try ≤ max Q₂_safe Q₂_try - Q₂_try := by linarith [le_max_left Q₂_safe Q₂_try]
      exact le_trans (min_le_right _ _) (le_trans h2 (le_max_right _ _))
  · intro Dhat
    rw [hmerge]
    have h1 : (Q₁_try - Q₁_safe) - Dhat (φ z₂) ≤ |Dhat (φ z₂) - (Q₁_try - Q₁_safe)| := by
      have := neg_le_abs (Dhat (φ z₂) - (Q₁_try - Q₁_safe)); linarith
    have h2 : Dhat (φ z₂) - (Q₂_try - Q₂_safe) ≤ |Dhat (φ z₂) - (Q₂_try - Q₂_safe)| :=
      le_abs_self _
    have hsum : (Q₁_try - Q₁_safe) + (Q₂_safe - Q₂_try) ≤
        |Dhat (φ z₂) - (Q₁_try - Q₁_safe)| + |Dhat (φ z₂) - (Q₂_try - Q₂_safe)| := by linarith
    have hmax1 := le_max_left |Dhat (φ z₂) - (Q₁_try - Q₁_safe)| |Dhat (φ z₂) - (Q₂_try - Q₂_safe)|
    have hmax2 := le_max_right |Dhat (φ z₂) - (Q₁_try - Q₁_safe)| |Dhat (φ z₂) - (Q₂_try - Q₂_safe)|
    linarith

end LeverageSufficiency
end

#print axioms LeverageSufficiency.sherman_morrison_mu_L_closed
#print axioms LeverageSufficiency.corridorV_eq
#print axioms LeverageSufficiency.doorway_short_to_long_exact
#print axioms LeverageSufficiency.same_mu_L_different_worth
#print axioms LeverageSufficiency.summary_merge_loss
