import Instances

/-! # Which gates and which cheap channels recover the exact posterior -/

open Finset Matrix

namespace Necessity.Gates

/-! ### Gating -/

/-- **A KDA write along its own key is the Bayes write iff the key is an eigenvector of `P`.** Whatever scalar `β` is
computed from, input or state. Otherwise the erase key `k` and the write direction `P k` must be different vectors. -/
theorem kda_eq_bayes_iff {ι : Type*} [Fintype ι] {σ : ℝ} (hσ : 0 < σ) {P : Matrix ι ι ℝ} (hP : P.PosSemidef) (k : ι → ℝ) :
    (∃ β : ℝ, ∀ (S : ι → ℝ) (v : ℝ), S + (β * (v - k ⬝ᵥ S)) • k = S + ((v - k ⬝ᵥ S) / (σ + k ⬝ᵥ P *ᵥ k)) • P *ᵥ k) ↔
      ∃ c : ℝ, P *ᵥ k = c • k := by
  have hk : 0 ≤ k ⬝ᵥ P *ᵥ k := by simpa using hP.dotProduct_mulVec_nonneg k
  have hd : 0 < σ + k ⬝ᵥ P *ᵥ k := by positivity
  constructor
  · rintro ⟨β, h⟩
    refine ⟨β * (σ + k ⬝ᵥ P *ᵥ k), ?_⟩
    have := h 0 1
    simp only [dotProduct_zero, sub_zero, mul_one, zero_add] at this
    rw [mul_comm, mul_smul, this, smul_smul, mul_one_div_cancel hd.ne', one_smul]
  · rintro ⟨c, hc⟩
    refine ⟨c / (σ + k ⬝ᵥ P *ᵥ k), fun S v => ?_⟩
    have : ∀ D : ℝ, (c / D * (v - k ⬝ᵥ S)) • k = ((v - k ⬝ᵥ S) / D) • P *ᵥ k := fun D => by
      rw [hc, smul_smul]; congr 1; ring
    rw [this]

/-- Mean squared error of the readout of one repeated unit key after `n` visits with constant gain `β`, prior variance
`τ`, noise `σ`. Error recursion `e ← (1-β) e + β ε`. -/
noncomputable def mse (τ σ β : ℝ) : ℕ → ℝ
  | 0 => τ
  | n + 1 => (1 - β) ^ 2 * mse τ σ β n + β ^ 2 * σ

/-- **A gate that depends only on the key never converges.** For every constant `β ∈ [0,1]` and every number of visits the
error stays above `min τ (β σ / 2)`; the Bayes readout has error `1/(1/τ + n/σ) ≤ σ/n`. -/
theorem constant_gate_floor {τ σ β : ℝ} (hσ : 0 ≤ σ) (h0 : 0 ≤ β) (h1 : β ≤ 1) (n : ℕ) :
    min τ (β * σ / 2) ≤ mse τ σ β n := by
  induction n with
  | zero => exact min_le_left _ _
  | succ n ih =>
    set m := min τ (β * σ / 2) with hm
    have hm2 : m ≤ β * σ / 2 := min_le_right _ _
    have h3 : (1 - β) ^ 2 * m ≤ (1 - β) ^ 2 * mse τ σ β n := by gcongr
    rw [mse]
    -- `m (1 - (1-β)²) = m β (2-β) ≤ β² σ`
    have hb : 0 ≤ β * (2 - β) := by nlinarith
    have h4 : β * (2 - β) * m ≤ β * (2 - β) * (β * σ / 2) := by gcongr
    have h5 : β * (2 - β) * (β * σ / 2) ≤ β ^ 2 * σ := by
      have : 0 ≤ β ^ 2 * σ * β := by positivity
      nlinarith
    nlinarith

/-- **The loss is in the state, so no later layer can undo it.** With any constant gate `β ≠ 0`, the reward sequences
`(1, 0)` and `(0, 1-β)` at one key leave the same state after the same number of visits, but have different posterior means
`(v₁+v₂)/(2+c)`, on the two sides of some known alternative `m`: one memory state, two different best behaviours. -/
theorem constant_gate_merges_histories {β c : ℝ} (h0 : 0 < β) (hc : 0 ≤ c) :
    let step := fun S v : ℝ => S + β * (v - S)
    step (step 0 1) 0 = step (step 0 0) (1 - β) ∧ ∃ m, (0 + (1 - β)) / (2 + c) < m ∧ m < (1 + 0) / (2 + c) := by
  refine ⟨by simp only; ring, exists_between ?_⟩
  exact div_lt_div_of_pos_right (by linarith) (by linarith)

/-- **For orthogonal keys a familiarity channel plus a gate that reads it is exact.** `c = lam σ`. If after `n` visits the
channel reads `n/(n+c)` and the value readout is the posterior mean `s/(n+c)`, one KDA write with
`β = (1-f)/(c+1-f)` gives both exactly at `n+1`. The posterior variance is `(1-f)/lam` and the count is `c f/(1-f)`. -/
theorem familiarity_gate_exact {c : ℝ} (hc : 0 < c) (n : ℕ) (s v : ℝ) :
    let f := (n : ℝ) / (n + c)
    let β := (1 - f) / (c + (1 - f))
    f + β * (1 - f) = (n + 1 : ℕ) / ((n + 1 : ℕ) + c) ∧
      s / (n + c) + β * (v - s / (n + c)) = (s + v) / ((n + 1 : ℕ) + c) ∧ c * f / (1 - f) = n := by
  intro f β
  have hn : (0 : ℝ) < n + c := by positivity
  have hf : 1 - f = c / (n + c) := by simp only [f]; field_simp; ring
  have hβ : β = 1 / (n + 1 + c) := by
    simp only [β, hf]; field_simp; ring
  refine ⟨?_, ?_, ?_⟩
  · rw [hβ, hf]; simp only [f]; push_cast; field_simp; ring
  · rw [hβ]; push_cast; field_simp; ring
  · rw [hf]; simp only [f]; field_simp

/-! ### What a constant value channel keeps for general keys -/

variable {A ι : Type*} [Fintype A] [Fintype ι] [DecidableEq ι]

/-- **The channel `v = 1` is one column of `P`.** If some `u` has `x a · u = 1` on every behaviour (a bias feature; or the
all-ones vector for one-hot keys), the channel's state is `u - lam P u`: `dim` numbers out of the `dim(dim+1)/2` in `P`.
At features `φ` with `φ·u = 1` it reports novelty `lam φ·P u`, not the needed `φ·P φ`. One-hot keys: `P u = diag P`, so
nothing is lost. -/
theorem familiarity_is_one_column {lam σ : ℝ} (hl : 0 < lam) (hσ : 0 < σ) (x : A → ι → ℝ) (n : A → ℕ) (u : ι → ℝ)
    (hu : ∀ a, x a ⬝ᵥ u = 1) :
    readout lam σ x n (fun a => n a) = u - lam • cov lam σ x n *ᵥ u ∧
      ∀ φ : ι → ℝ, φ ⬝ᵥ u = 1 → 1 - φ ⬝ᵥ readout lam σ x n (fun a => n a) = lam * (φ ⬝ᵥ cov lam σ x n *ᵥ u) := by
  have pd := isUnit_precision hl hσ x n
  have h1 : precision lam σ x n *ᵥ u = lam • u + σ⁻¹ • ∑ a, (n a : ℝ) • x a := by
    rw [precision, add_mulVec, smul_mulVec, one_mulVec, smul_mulVec, sum_mulVec]
    congr 2; refine sum_congr rfl fun a _ => ?_
    rw [smul_mulVec, vecMulVec_mulVec, hu]; simp
  have h2 : cov lam σ x n *ᵥ (precision lam σ x n *ᵥ u) = u := by
    rw [cov, mulVec_mulVec, nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).1 pd.isUnit), one_mulVec]
  have h : readout lam σ x n (fun a => n a) = u - lam • cov lam σ x n *ᵥ u := by
    rw [readout, eq_sub_iff_add_eq, ← mulVec_smul, ← mulVec_add, add_comm, ← h1, h2]
  refine ⟨h, fun φ hφ => ?_⟩
  rw [h, dotProduct_sub, hφ, dotProduct_smul, smul_eq_mul]; ring

/-- **Repair: write zero-mean random values instead of 1.** `ξ` is any white sequence (e.g. independent random signs, one per
write) on a finite probability space `Ω`. The channel's mean square at `φ` is `σ⁻¹ (φ·P φ - lam |P φ|²)`: the wanted
quadratic form, minus a term that vanishes as `φ` is covered. `r` channels give an unbiased average of `r` samples. -/
theorem random_channel_reads_coverage {Ω : Type*} [Fintype Ω] (p : Ω → ℝ) (ξ : Ω → A → ℝ) [DecidableEq A]
    (white : ∀ a b, ∑ o, p o * (ξ o a * ξ o b) = if a = b then 1 else 0) {lam σ : ℝ} (hl : 0 < lam) (hσ : 0 < σ)
    (x : A → ι → ℝ) (φ : ι → ℝ) :
    let P := cov lam σ x fun _ => 1
    ∑ o, p o * (φ ⬝ᵥ readout lam σ x (fun _ => 1) (ξ o)) ^ 2 = σ⁻¹ * (φ ⬝ᵥ P *ᵥ φ - lam * (P *ᵥ φ ⬝ᵥ P *ᵥ φ)) := by
  intro P
  have pd := isUnit_precision hl hσ x fun _ => 1
  have hsym : Pᵀ = P := by
    have := pd.inv.isHermitian.eq
    rwa [conjTranspose_eq_transpose_of_trivial] at this
  set y := P *ᵥ φ with hy
  have hread : ∀ o, φ ⬝ᵥ readout lam σ x (fun _ => 1) (ξ o) = σ⁻¹ * ∑ a, ξ o a * (y ⬝ᵥ x a) := fun o => by
    rw [readout, dotProduct_mulVec, ← mulVec_transpose, show (cov lam σ x fun _ => 1)ᵀ = P from hsym, ← hy,
      dotProduct_smul, dotProduct_sum, smul_eq_mul]
    simp only [dotProduct_smul, smul_eq_mul]
  have hΛ : y ⬝ᵥ precision lam σ x (fun _ => 1) *ᵥ y = lam * (y ⬝ᵥ y) + σ⁻¹ * ∑ a, (y ⬝ᵥ x a) ^ 2 := by
    rw [precision, add_mulVec, dotProduct_add, smul_mulVec, one_mulVec, dotProduct_smul, smul_mulVec, dotProduct_smul,
      sum_mulVec, dotProduct_sum]
    simp only [Nat.cast_one, one_smul, vecMulVec_mulVec, smul_eq_mul]
    congr 2; refine sum_congr rfl fun a _ => ?_
    rw [op_smul_eq_smul, dotProduct_smul, smul_eq_mul, dotProduct_comm (x a) y]; ring
  have hΛ2 : y ⬝ᵥ precision lam σ x (fun _ => 1) *ᵥ y = φ ⬝ᵥ P *ᵥ φ := by
    have : precision lam σ x (fun _ => 1) *ᵥ y = φ := by
      rw [hy, mulVec_mulVec]
      show (precision lam σ x (fun _ => 1) * (precision lam σ x fun _ => 1)⁻¹) *ᵥ φ = φ
      rw [mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 pd.isUnit), one_mulVec]
    rw [this, dotProduct_comm]
  have hsq : ∑ o, p o * (∑ a, ξ o a * (y ⬝ᵥ x a)) ^ 2 = ∑ a, (y ⬝ᵥ x a) ^ 2 := by
    calc _ = ∑ o, ∑ a, ∑ b, (y ⬝ᵥ x a) * (y ⬝ᵥ x b) * (p o * (ξ o a * ξ o b)) := by
          refine sum_congr rfl fun o _ => ?_
          rw [sq, sum_mul_sum, mul_sum]
          refine sum_congr rfl fun a _ => ?_
          rw [mul_sum]; exact sum_congr rfl fun b _ => by ring
      _ = ∑ a, ∑ b, (y ⬝ᵥ x a) * (y ⬝ᵥ x b) * ∑ o, p o * (ξ o a * ξ o b) := by
          rw [sum_comm]; refine sum_congr rfl fun a _ => ?_
          rw [sum_comm]; exact sum_congr rfl fun b _ => by rw [mul_sum]
      _ = _ := by simp [white, sq]
  simp_rw [hread, mul_pow]
  have : ∀ o, p o * (σ⁻¹ ^ 2 * (∑ a, ξ o a * (y ⬝ᵥ x a)) ^ 2) = σ⁻¹ ^ 2 * (p o * (∑ a, ξ o a * (y ⬝ᵥ x a)) ^ 2) :=
    fun o => by ring
  simp_rw [this]
  rw [← mul_sum, hsq, ← hΛ2, hΛ]; ring

end Necessity.Gates

#print axioms Necessity.Gates.kda_eq_bayes_iff
#print axioms Necessity.Gates.constant_gate_floor
#print axioms Necessity.Gates.constant_gate_merges_histories
#print axioms Necessity.Gates.familiarity_gate_exact
#print axioms Necessity.Gates.familiarity_is_one_column
#print axioms Necessity.Gates.random_channel_reads_coverage
