import Needle

/-! # The same loss in the actual linear-Gaussian model: `S`, `diag P`, visit totals and a familiarity channel all fail -/

open MeasureTheory ProbabilityTheory Finset Matrix
open scoped NNReal ENNReal RealInnerProductSpace

namespace Necessity

variable {A ι : Type*} [Fintype A] [Fintype ι] [DecidableEq ι]

/-! ### Exact Bayes memory of a linear-Gaussian world -/

/-- Posterior precision after `n a` visits to behaviour `a` with features `x a`; prior precision `lam`, noise `σ`. -/
noncomputable def precision (lam σ : ℝ) (x : A → ι → ℝ) (n : A → ℕ) : Matrix ι ι ℝ :=
  lam • 1 + σ⁻¹ • ∑ a, (n a : ℝ) • vecMulVec (x a) (x a)

/-- Coverage `P`. -/
noncomputable def cov (lam σ : ℝ) (x : A → ι → ℝ) (n : A → ℕ) : Matrix ι ι ℝ := (precision lam σ x n)⁻¹

/-- Regression readout `S` for any target channel whose per-behaviour sums are `r`. Reward: `r a` = sum of rewards.
Familiarity channel (always write 1): `r a = n a`. -/
noncomputable def readout (lam σ : ℝ) (x : A → ι → ℝ) (n : A → ℕ) (r : A → ℝ) : ι → ℝ :=
  cov lam σ x n *ᵥ (σ⁻¹ • ∑ a, r a • x a)

omit [Fintype ι] in
lemma isUnit_precision {lam σ : ℝ} (hl : 0 < lam) (hσ : 0 < σ) (x : A → ι → ℝ) (n : A → ℕ) :
    (precision lam σ x n).PosDef := by
  unfold precision
  refine PosDef.add_posSemidef (PosDef.one.smul hl) ?_
  refine PosSemidef.smul (posSemidef_sum _ fun a _ => PosSemidef.smul ?_ (by positivity)) (by positivity)
  simpa using posSemidef_vecMulVec_self_star (x a)

/-- Prior times likelihood is Gaussian with mean `readout` and precision `precision` (exponents, times -2, up to a
constant in `w`). So `S` and `P` are the exact posterior. -/
theorem posterior_exponent {lam σ : ℝ} (hl : 0 < lam) (hσ : 0 < σ) (x : A → ι → ℝ) (n : A → ℕ) (r : A → ℝ) (w : ι → ℝ) :
    lam * (w ⬝ᵥ w) + σ⁻¹ * ∑ a, (n a * (x a ⬝ᵥ w) ^ 2 - 2 * r a * (x a ⬝ᵥ w)) =
      (w - readout lam σ x n r) ⬝ᵥ precision lam σ x n *ᵥ (w - readout lam σ x n r)
        - readout lam σ x n r ⬝ᵥ precision lam σ x n *ᵥ readout lam σ x n r := by
  set Λ := precision lam σ x n with hΛ
  set S := readout lam σ x n r with hS
  have pd := isUnit_precision hl hσ x n
  have hsym : Λᵀ = Λ := by simpa using pd.isHermitian.eq
  have hΛS : Λ *ᵥ S = σ⁻¹ • ∑ a, r a • x a := by
    rw [hS, readout, cov, ← hΛ, mulVec_mulVec, mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 pd.isUnit), one_mulVec]
  have hq : w ⬝ᵥ Λ *ᵥ w = lam * (w ⬝ᵥ w) + σ⁻¹ * ∑ a, n a * (x a ⬝ᵥ w) ^ 2 := by
    rw [hΛ, precision, add_mulVec, dotProduct_add, smul_mulVec, one_mulVec, dotProduct_smul, smul_mulVec, dotProduct_smul,
      sum_mulVec, dotProduct_sum]
    simp only [smul_eq_mul, smul_mulVec, dotProduct_smul, vecMulVec_mulVec]
    congr 2; refine sum_congr rfl fun a _ => ?_
    rw [dotProduct_comm w (x a), MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]; ring
  have hl' : w ⬝ᵥ Λ *ᵥ S = σ⁻¹ * ∑ a, r a * (x a ⬝ᵥ w) := by
    rw [hΛS, dotProduct_smul, dotProduct_sum]
    simp only [dotProduct_smul, smul_eq_mul]
    congr 1; exact sum_congr rfl fun a _ => by rw [dotProduct_comm]
  have hl2 : S ⬝ᵥ Λ *ᵥ w = w ⬝ᵥ Λ *ᵥ S := by
    rw [dotProduct_mulVec, ← mulVec_transpose, hsym, dotProduct_comm]
  rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, hl2, hq, hl', sum_sub_distrib]
  have : ∑ a, 2 * r a * (x a ⬝ᵥ w) = 2 * ∑ a, r a * (x a ⬝ᵥ w) := by rw [mul_sum]; simp only [mul_assoc]
  rw [this]; ring

/-- Belief about what each behaviour pays when the weights are `N(μ, P)`. -/
noncomputable def linBelief (x : A → ι → ℝ) (μ : ι → ℝ) (P : Matrix ι ι ℝ) : Measure (A → ℝ) :=
  (multivariateGaussian (WithLp.toLp 2 μ) P).map fun w a => x a ⬝ᵥ w.ofLp

/-! ### Orthogonal eigenbasis -/

section Ortho
variable (Φ : Matrix ι ι ℝ)

lemma spectral_apply (hΦ : Φ * Φᵀ = 1) (v : ι → ℝ) (i k : ι) : Φ i ⬝ᵥ (Φᵀ * diagonal v * Φ) *ᵥ Φ k = if i = k then v i else 0 := by
  have h : Φ * (Φᵀ * diagonal v * Φ) * Φᵀ = diagonal v := by
    calc _ = (Φ * Φᵀ) * diagonal v * (Φ * Φᵀ) := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [hΦ]; simp
  have := congrFun (congrFun h i) k
  rw [diagonal_apply] at this
  rw [← this, Matrix.mul_assoc Φ]
  simp only [Matrix.mul_apply, dotProduct, mulVec, transpose_apply]

lemma transpose_mul_self (hΦ : Φ * Φᵀ = 1) : Φᵀ * Φ = 1 := mul_eq_one_comm.1 hΦ

lemma spectral_diag (v : ι → ℝ) (p : ι) : (Φᵀ * diagonal v * Φ) p p = ∑ i, Φ i p ^ 2 * v i := by
  rw [Matrix.mul_apply]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_diagonal, transpose_apply]; ring

lemma spectral_posSemidef (v : ι → ℝ) (hv : ∀ i, 0 ≤ v i) : (Φᵀ * diagonal v * Φ).PosSemidef := by
  have := (PosSemidef.diagonal (d := v) hv).conjTranspose_mul_mul_same Φ
  simpa using this

lemma charpoly_spectral (hΦ : Φ * Φᵀ = 1) (v : ι → ℝ) :
    (Φᵀ * diagonal v * Φ).charpoly = ∏ i, (Polynomial.X - Polynomial.C (v i)) := by
  let U : (Matrix ι ι ℝ)ˣ := ⟨Φ, Φᵀ, hΦ, transpose_mul_self Φ hΦ⟩
  rw [← charpoly_diagonal]
  have := charpoly_units_conj' U (diagonal v)
  rwa [show ((U : Matrix ι ι ℝ))⁻¹ = Φᵀ from inv_eq_right_inv hΦ] at this

/-- With behaviours loading on an orthonormal basis, coverage is diagonal in that basis with entries
`1 / (lam + effective visits / σ)`. -/
lemma cov_spectral (hΦ : Φ * Φᵀ = 1) {lam σ : ℝ} (hl : 0 < lam) (hσ : 0 < σ) (c : A → ι) (s : A → ℝ) (n : A → ℕ) :
    cov lam σ (fun a => s a • Φ (c a)) n =
      Φᵀ * diagonal (fun i => (lam + (∑ a, if c a = i then (n a : ℝ) * s a ^ 2 else 0) / σ)⁻¹) * Φ := by
  set N : ι → ℝ := fun i => ∑ a, if c a = i then (n a : ℝ) * s a ^ 2 else 0 with hN
  have hN0 : ∀ i, 0 ≤ N i := fun i => sum_nonneg fun a _ => by split_ifs <;> positivity
  have hP : precision lam σ (fun a => s a • Φ (c a)) n = Φᵀ * diagonal (fun i => lam + N i / σ) * Φ := by
    have h1 : lam • (1 : Matrix ι ι ℝ) = Φᵀ * diagonal (fun _ => lam) * Φ := by
      rw [← smul_one_eq_diagonal]
      rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, transpose_mul_self Φ hΦ]
    have h2 : σ⁻¹ • ∑ a, (n a : ℝ) • vecMulVec (s a • Φ (c a)) (s a • Φ (c a)) =
        Φᵀ * diagonal (fun i => N i / σ) * Φ := by
      ext p q
      rw [Matrix.mul_apply]
      simp only [Matrix.smul_apply, Matrix.sum_apply, vecMulVec_apply, Pi.smul_apply, smul_eq_mul, mul_diagonal,
        transpose_apply, hN, mul_sum, sum_div, sum_mul]
      rw [sum_comm]
      refine sum_congr rfl fun a _ => ?_
      rw [sum_eq_single (c a)]
      · simp; field_simp
      · intro i _ hi; simp [hi.symm]
      · simp
    rw [precision, h1, h2, ← Matrix.add_mul, ← Matrix.mul_add, diagonal_add]
  rw [cov, hP]
  refine inv_eq_right_inv ?_
  calc Φᵀ * diagonal (fun i => lam + N i / σ) * Φ * (Φᵀ * diagonal (fun i => (lam + N i / σ)⁻¹) * Φ)
      = Φᵀ * diagonal (fun i => lam + N i / σ) * (Φ * Φᵀ) * diagonal (fun i => (lam + N i / σ)⁻¹) * Φ := by
        simp only [Matrix.mul_assoc]
    _ = Φᵀ * (diagonal (fun i => lam + N i / σ) * diagonal (fun i => (lam + N i / σ)⁻¹)) * Φ := by
        rw [hΦ]; simp only [Matrix.mul_assoc, Matrix.one_mul]
    _ = _ := by
        have : (fun i => (lam + N i / σ) * (lam + N i / σ)⁻¹) = fun _ => (1 : ℝ) := by
          funext i; exact mul_inv_cancel₀ (by have := hN0 i; positivity)
        rw [diagonal_mul_diagonal, this, diagonal_one, Matrix.mul_one, transpose_mul_self Φ hΦ]

/-- In the eigenbasis the coordinates of a Gaussian weight vector are independent. -/
lemma law_coords (hΦ : Φ * Φᵀ = 1) (μ : ι → ℝ) (v : ι → ℝ≥0) :
    (multivariateGaussian (WithLp.toLp 2 μ) (Φᵀ * diagonal (fun i => (v i : ℝ)) * Φ)).map
      (fun w i => Φ i ⬝ᵥ w.ofLp - Φ i ⬝ᵥ μ) = Measure.pi fun i => gaussianReal 0 (v i) := by
  set P := Φᵀ * diagonal (fun i => (v i : ℝ)) * Φ with hP
  have psd : P.PosSemidef := spectral_posSemidef Φ _ fun i => (v i).2
  set Q := multivariateGaussian (WithLp.toLp 2 μ) P with hQ
  let t : ι → EuclideanSpace ℝ ι := fun i => WithLp.toLp 2 (Φ i)
  have ht : ∀ i (w : EuclideanSpace ℝ ι), Φ i ⬝ᵥ w.ofLp = ⟪t i, w⟫ := fun i w => by
    rw [EuclideanSpace.inner_eq_star_dotProduct]; simp [t, dotProduct_comm]
  have hμ : ∀ i, Φ i ⬝ᵥ μ = ⟪t i, WithLp.toLp 2 μ⟫ := fun i => ht i (WithLp.toLp 2 μ)
  have hvar : ∀ i k, (t i).ofLp ⬝ᵥ P *ᵥ (t k).ofLp = if i = k then (v i : ℝ) else 0 := fun i k =>
    spectral_apply Φ hΦ (fun i => (v i : ℝ)) i k
  have law : ∀ i, HasLaw (fun w : EuclideanSpace ℝ ι => ⟪t i, w⟫ - ⟪t i, WithLp.toLp 2 μ⟫) (gaussianReal 0 (v i)) Q := by
    intro i
    have h := measurePreserving_inner_multivariateGaussian (μ := WithLp.toLp 2 μ) psd (t i)
    rw [hvar, ite_eq_left rfl, Real.toNNReal_coe] at h
    have h' := gaussianReal_sub_const h.hasLaw (⟪t i, WithLp.toLp 2 μ⟫)
    simpa using h'
  have gauss : HasGaussianLaw (fun w (i : ι) => ⟪t i, w⟫) Q := by
    have h0 : HasGaussianLaw (id : EuclideanSpace ℝ ι → _) Q := IsGaussian.hasGaussianLaw_id
    have := h0.map_fun (ContinuousLinearMap.pi fun i => innerSL ℝ (t i))
    simpa using this
  have hcov : Pairwise fun i k => cov[fun w => ⟪t i, w⟫, fun w => ⟪t k, w⟫; Q] = 0 := by
    intro i k hik
    rw [← covarianceBilin_apply_eq_cov IsGaussian.memLp_two_id, hQ, covarianceBilin_multivariateGaussian psd, hvar,
      ite_eq_right hik]
  have ind : iIndepFun (fun i (w : EuclideanSpace ℝ ι) => ⟪t i, w⟫) Q := gauss.iIndepFun_of_covariance_eq_zero hcov
  have ind' : iIndepFun (fun i (w : EuclideanSpace ℝ ι) => ⟪t i, w⟫ - ⟪t i, WithLp.toLp 2 μ⟫) Q :=
    ind.comp (fun i x => x - ⟪t i, WithLp.toLp 2 μ⟫) fun i => measurable_id.sub_const _
  have := (iIndepFun_iff_map_fun_eq_pi_map fun i => (law i).aemeasurable).1 ind'
  have e : (fun (w : EuclideanSpace ℝ ι) i => Φ i ⬝ᵥ w.ofLp - Φ i ⬝ᵥ μ) =
      fun w i => ⟪t i, w⟫ - ⟪t i, WithLp.toLp 2 μ⟫ := by funext w i; rw [ht, hμ]
  rw [e, this]
  congr 1; funext i; exact (law i).map_eq

end Ortho

/-! ### The histories -/

section Histories
variable {K D : Type*} [Fintype K] [Fintype D] [DecidableEq K] [DecidableEq D]

/-- Candidate directions can be used with either sign (moving left or right along a feature). Decoys `D` have been tried
and were bad. -/
abbrev Arm (K D : Type*) := (K × Bool) ⊕ D

instance : MeasurableSpace (Arm K D) := ⊤
instance : DiscreteMeasurableSpace (Arm K D) := ⟨fun _ => trivial⟩

def dir : Arm K D → K ⊕ D
  | .inl (k, _) => .inl k
  | .inr d => .inr d

def sgn : Arm K D → ℝ
  | .inl (_, b) => if b then 1 else -1
  | .inr _ => 1

def feat (Φ : Matrix (K ⊕ D) (K ⊕ D) ℝ) (a : Arm K D) : K ⊕ D → ℝ := sgn a • Φ (dir a)

/-- History `j`: both signs of candidate `j` tried `n1` times, of every other candidate `n` times, decoys `nD` times. -/
def visits (n1 n nD : ℕ) (j : K) : Arm K D → ℕ
  | .inl (k, _) => if k = j then n1 else n
  | .inr _ => nD

/-- Reward sums: zero for candidates, `-ρ` for decoys. The same in every history. -/
def sums (ρ : ℝ) : Arm K D → ℝ
  | .inl _ => 0
  | .inr _ => -ρ

/-- Eigenvalues of `P` after history `j`. -/
noncomputable def eig (lam σ : ℝ) (n1 n nD : ℕ) (j : K) : K ⊕ D → ℝ :=
  Function.update (Sum.elim (fun _ => (lam + 2 * n / σ)⁻¹) fun _ => (lam + nD / σ)⁻¹) (.inl j) (lam + 2 * n1 / σ)⁻¹

lemma cov_hist {Φ : Matrix (K ⊕ D) (K ⊕ D) ℝ} (hΦ : Φ * Φᵀ = 1) {lam σ : ℝ} (hl : 0 < lam) (hσ : 0 < σ) (n1 n nD : ℕ)
    (j : K) : Necessity.cov lam σ (feat Φ) (visits n1 n nD j) = Φᵀ * diagonal (eig (D := D) lam σ n1 n nD j) * Φ := by
  have h := cov_spectral Φ hΦ hl hσ (dir (K := K) (D := D)) sgn (visits n1 n nD j)
  unfold feat; rw [h]
  congr 3; funext i
  rcases i with k | d
  · by_cases hk : k = j
    · subst hk
      simp [eig, Fintype.sum_sum_type, Fintype.sum_prod_type, dir, sgn, visits]; ring
    · simp [eig, Fintype.sum_sum_type, Fintype.sum_prod_type, dir, sgn, visits, hk]; ring
  · simp [eig, Fintype.sum_sum_type, dir, sgn, visits]

/-- `S` after every history: nothing on the candidates, a bad mean on the decoys. -/
noncomputable def meanVec (Φ : Matrix (K ⊕ D) (K ⊕ D) ℝ) (lam σ ρ : ℝ) (nD : ℕ) : K ⊕ D → ℝ :=
  Φᵀ *ᵥ Sum.elim (fun _ => 0) fun _ => -(ρ / σ * (lam + nD / σ)⁻¹)

lemma transpose_mulVec_single (Φ : Matrix (K ⊕ D) (K ⊕ D) ℝ) (r : Arm K D → ℝ) :
    ∑ a, r a • feat Φ a = Φᵀ *ᵥ fun i => ∑ a, if dir a = i then r a * sgn a else 0 := by
  ext p
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, feat, mulVec, dotProduct, transpose_apply, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun a _ => ?_
  rw [sum_eq_single (dir a)]
  · simp; ring
  · intro i _ hi; simp [hi.symm]
  · simp

lemma readout_hist {Φ : Matrix (K ⊕ D) (K ⊕ D) ℝ} (hΦ : Φ * Φᵀ = 1) {lam σ : ℝ} (hl : 0 < lam) (hσ : 0 < σ)
    (n1 n nD : ℕ) (j : K) (r : Arm K D → ℝ) (y : ℝ) (h0 : ∀ k, r (.inl (k, true)) = r (.inl (k, false)))
    (hd : ∀ d, r (.inr d) = y) : readout lam σ (feat Φ) (visits n1 n nD j) r =
      Φᵀ *ᵥ Sum.elim (fun _ => 0) fun _ => y / σ * (lam + nD / σ)⁻¹ := by
  rw [readout, cov_hist hΦ hl hσ, transpose_mulVec_single, mulVec_smul, mulVec_mulVec, Matrix.mul_assoc, hΦ,
    Matrix.mul_one, ← mulVec_mulVec, ← mulVec_smul]
  congr 1
  funext i
  rw [Pi.smul_apply, mulVec_diagonal]
  rcases i with k | d
  · simp [Fintype.sum_sum_type, Fintype.sum_prod_type, dir, sgn, h0]
  · simp [Fintype.sum_sum_type, dir, sgn, hd, eig]; ring

/-- Same `S` after every history. -/
lemma readout_reward {Φ : Matrix (K ⊕ D) (K ⊕ D) ℝ} (hΦ : Φ * Φᵀ = 1) {lam σ : ℝ} (hl : 0 < lam) (hσ : 0 < σ)
    (n1 n nD : ℕ) (ρ : ℝ) (j : K) :
    readout lam σ (feat Φ) (visits n1 n nD j) (sums ρ) = meanVec Φ lam σ ρ nD := by
  rw [readout_hist hΦ hl hσ n1 n nD j _ (-ρ) (by simp [sums]) (by simp [sums]), meanVec]
  congr 2; funext; ring

noncomputable def loads (lam σ ρ : ℝ) (nD : ℕ) : Load (Arm K D) K D where
  c := dir
  s := sgn
  m := Sum.elim (fun _ => 0) fun _ => -(ρ / σ * (lam + nD / σ)⁻¹)
  hs a := by rcases a with ⟨k, b⟩ | d <;> [cases b; skip] <;> simp [sgn]
  hm a j h := by rcases a with ⟨k, b⟩ | d <;> simp_all [dir]

/-- Prior/posterior variances as nonnegative reals. -/
noncomputable def nn (x : ℝ) : ℝ≥0 := x.toNNReal

/-- The exact Gaussian posterior after history `j`, pushed to behaviour values, is the abstract belief. -/
lemma linBelief_hist {Φ : Matrix (K ⊕ D) (K ⊕ D) ℝ} (hΦ : Φ * Φᵀ = 1) {lam σ : ℝ} (hl : 0 < lam) (hσ : 0 < σ)
    (n1 n nD : ℕ) (ρ : ℝ) (j : K) :
    linBelief (feat Φ) (readout lam σ (feat Φ) (visits n1 n nD j) (sums ρ)) (Necessity.cov lam σ (feat Φ) (visits n1 n nD j)) =
      (loads (K := K) (D := D) lam σ ρ nD).belief
        (Sum.elim (fun _ => nn (lam + 2 * n / σ)⁻¹) fun _ => nn (lam + nD / σ)⁻¹) (nn (lam + 2 * n1 / σ)⁻¹) j := by
  rw [readout_reward hΦ hl hσ, cov_hist hΦ hl hσ]
  set v : K ⊕ D → ℝ≥0 := Function.update (Sum.elim (fun _ => nn (lam + 2 * n / σ)⁻¹) fun _ => nn (lam + nD / σ)⁻¹)
    (.inl j) (nn (lam + 2 * n1 / σ)⁻¹) with hv
  have ev : eig (K := K) (D := D) lam σ n1 n nD j = fun i => (v i : ℝ) := by
    funext i
    rcases i with k | d
    · by_cases hk : k = j
      · subst hk; simp only [eig, hv, Function.update_self, nn]; rw [Real.coe_toNNReal _ (by positivity)]
      · have : (Sum.inl k : K ⊕ D) ≠ .inl j := by simpa using hk
        simp only [eig, hv, Function.update_of_ne this, nn, Sum.elim_inl]; rw [Real.coe_toNNReal _ (by positivity)]
    · have : (Sum.inr d : K ⊕ D) ≠ .inl j := by simp
      simp only [eig, hv, Function.update_of_ne this, nn, Sum.elim_inr]; rw [Real.coe_toNNReal _ (by positivity)]
  rw [ev]
  have law := law_coords Φ hΦ (meanVec Φ lam σ ρ nD) v
  have hm : ∀ i, Φ i ⬝ᵥ meanVec Φ lam σ ρ nD =
      Sum.elim (fun _ => 0) (fun _ => -(ρ / σ * (lam + nD / σ)⁻¹)) i := by
    intro i
    have : Φ *ᵥ meanVec Φ lam σ ρ nD = Sum.elim (fun _ => 0) fun _ => -(ρ / σ * (lam + nD / σ)⁻¹) := by
      rw [meanVec, mulVec_mulVec, hΦ, one_mulVec]
    exact congrFun this i
  unfold Load.belief Load.coords linBelief
  rw [← hv, ← law, Measure.map_map (Load.measurable_val _) (by fun_prop)]
  congr 1
  funext w a
  simp only [Function.comp, Load.val, loads, hm]
  rcases a with ⟨k, b⟩ | d
  · simp [feat, dir]
  · simp [feat, dir, sgn]

/-- Keep only the part of `P` with eigenvalue above `τ` (best low-rank approximation at that rank). -/
noncomputable def keepAbove (Φ : Matrix (K ⊕ D) (K ⊕ D) ℝ) (τ : ℝ) (v : K ⊕ D → ℝ) : Matrix (K ⊕ D) (K ⊕ D) ℝ :=
  Φᵀ * diagonal (fun i => if τ < v i then v i else 0) * Φ

/-- **All the cheap summaries agree** across the `card K` histories: reward readout `S`, familiarity readout (value
channel 1), number of visits, diagonal of `P`, characteristic polynomial (spectrum) of `P`, and the low-rank `P`
obtained by keeping eigenvalues above the untried candidate's. -/
theorem summaries_agree {Φ : Matrix (K ⊕ D) (K ⊕ D) ℝ} (hΦ : Φ * Φᵀ = 1)
    (hflat : ∀ k k' p, Φ (.inl k) p ^ 2 = Φ (.inl k') p ^ 2) {lam σ : ℝ} (hl : 0 < lam) (hσ : 0 < σ) {n1 n : ℕ} (nD : ℕ)
    (hn : n1 ≤ n) (ρ : ℝ) (j j' : K) :
    let x := feat (K := K) (D := D) Φ
    let N := visits (K := K) (D := D) n1 n nD
    let P := fun j => Necessity.cov lam σ x (N j)
    readout lam σ x (N j) (sums ρ) = readout lam σ x (N j') (sums ρ) ∧
    readout lam σ x (N j) (fun a => N j a) = readout lam σ x (N j') (fun a => N j' a) ∧
    ∑ a, N j a = ∑ a, N j' a ∧
    (P j).diag = (P j').diag ∧
    (P j).charpoly = (P j').charpoly ∧
    ∀ τ, (lam + 2 * n1 / σ)⁻¹ ≤ τ → keepAbove Φ τ (eig (K := K) (D := D) lam σ n1 n nD j) =
      keepAbove Φ τ (eig (K := K) (D := D) lam σ n1 n nD j') := by
  have swapsum : ∀ (β : Type) [AddCommMonoid β] (a b : β), ∑ k : K, (if k = j then a else b) = ∑ k : K, if k = j' then a else b := by
    intro β _ a b
    rw [← Equiv.sum_comp (Equiv.swap j j')]
    refine sum_congr rfl fun k _ => ?_
    have : Equiv.swap j j' k = j ↔ k = j' := by rw [Equiv.swap_apply_eq_iff, Equiv.swap_apply_left]
    simp [this]
  intro x N P
  have hle : (lam + 2 * n / σ)⁻¹ ≤ (lam + 2 * n1 / σ)⁻¹ := by
    have : (n1 : ℝ) ≤ n := by exact_mod_cast hn
    gcongr
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [x, N, readout_reward hΦ hl hσ]
  · simp only [x, N]
    rw [readout_hist hΦ hl hσ n1 n nD j _ nD (by simp [visits]) (by simp [visits]),
      readout_hist hΦ hl hσ n1 n nD j' _ nD (by simp [visits]) (by simp [visits])]
  · simp only [N, Fintype.sum_sum_type, Fintype.sum_prod_type, visits, sum_const]
    congr 1
    rw [sum_comm]; conv_rhs => rw [sum_comm]
    exact sum_congr rfl fun _ _ => swapsum ℕ _ _
  · funext p
    simp only [P, x, N, diag_apply, cov_hist hΦ hl hσ, spectral_diag, Fintype.sum_sum_type]
    congr 1
    have e : ∀ i k, Φ (.inl k) p ^ 2 * eig (K := K) (D := D) lam σ n1 n nD i (.inl k) =
        if k = i then Φ (.inl j) p ^ 2 * (lam + 2 * n1 / σ)⁻¹ else Φ (.inl j) p ^ 2 * (lam + 2 * n / σ)⁻¹ := by
      intro i k
      rw [hflat k j]
      by_cases hk : k = i
      · subst hk; simp [eig]
      · simp [eig, hk]
    simp only [e]; exact swapsum ℝ _ _
  · have hc : ∀ i, (P i).charpoly = ∏ q, (Polynomial.X - Polynomial.C (eig (K := K) (D := D) lam σ n1 n nD i q)) := by
      intro i
      simp only [P, x, N, cov_hist hΦ hl hσ]
      exact charpoly_spectral Φ hΦ _
    rw [hc, hc, Fintype.prod_sum_type, Fintype.prod_sum_type]
    congr 1
    rw [← Equiv.prod_comp (Equiv.swap j j')]
    refine prod_congr rfl fun k _ => ?_
    have : Equiv.swap j j' k = j ↔ k = j' := by rw [Equiv.swap_apply_eq_iff, Equiv.swap_apply_left]
    by_cases hk : k = j'
    · simp [eig, hk]
    · simp [eig, hk, this]
  · intro τ hτ
    unfold keepAbove
    congr 3; funext i
    rcases i with k | d
    · have : ∀ i, ¬ τ < eig (K := K) (D := D) lam σ n1 n nD i (.inl k) := by
        intro i
        by_cases hk : k = i
        · subst hk; simpa [eig] using hτ
        · simpa [eig, hk] using hle.trans hτ
      simp [this]
    · simp [eig]

lemma max_neg_add_le {C : ℝ} (hC : 0 < C) (x : ℝ) : max (-C + x) 0 ≤ x ^ 2 / (4 * C) := by
  refine max_le ?_ (by positivity)
  rw [le_div_iff₀ (by positivity)]; nlinarith [sq_nonneg (x - 2 * C)]

omit [DecidableEq K] [DecidableEq D] in
lemma leak_hist {lam σ ρ : ℝ} (hl : 0 < lam) (hσ : 0 < σ) (hρ : 0 < ρ) (n nD : ℕ) :
    leak (loads (K := K) (D := D) lam σ ρ nD) (Sum.elim (fun _ => nn (lam + 2 * n / σ)⁻¹) fun _ => nn (lam + nD / σ)⁻¹) ≤
      2 * Fintype.card K * √(lam + 2 * n / σ)⁻¹ + Fintype.card D * (σ / (4 * ρ)) := by
  unfold leak
  rw [Fintype.sum_sum_type]
  set u := nn (lam + 2 * n / σ)⁻¹ with hu
  have hu' : (u : ℝ) = (lam + 2 * n / σ)⁻¹ := Real.coe_toNNReal _ (by positivity)
  gcongr
  · have : ∀ a : K × Bool, ∫ x, max ((loads (K := K) (D := D) lam σ ρ nD).m (.inl a) +
        (loads (K := K) (D := D) lam σ ρ nD).s (.inl a) * x) 0 ∂gaussianReal 0 u ≤ √(lam + 2 * n / σ)⁻¹ := by
      intro a
      refine le_trans ?_ (hu' ▸ integral_abs_gauss_le u)
      refine integral_mono_of_nonneg (.of_forall fun x => le_max_right _ _) (integrable_id_gauss 0 u).abs
        (.of_forall fun x => ?_)
      rcases a with ⟨k, b⟩
      cases b
      · simpa [loads, sgn] using neg_le_abs x
      · simpa [loads, sgn] using le_abs_self x
    refine (sum_le_sum fun a _ => this a).trans ?_
    simp [Fintype.card_prod]; linarith
  · have : ∀ d : D, ∫ x, max ((loads (K := K) (D := D) lam σ ρ nD).m (.inr d) +
        (loads (K := K) (D := D) lam σ ρ nD).s (.inr d) * x) 0 ∂gaussianReal 0 (nn (lam + nD / σ)⁻¹) ≤ σ / (4 * ρ) := by
      intro d
      set C := ρ / σ * (lam + nD / σ)⁻¹ with hC
      have hC0 : 0 < C := by positivity
      calc _ ≤ ∫ x, x ^ 2 / (4 * C) ∂gaussianReal 0 (nn (lam + nD / σ)⁻¹) := by
            refine integral_mono_of_nonneg (.of_forall fun x => le_max_right _ _) ((integrable_sq_gauss 0 _).div_const _)
              (.of_forall fun x => ?_)
            simpa [loads, sgn] using max_neg_add_le hC0 x
        _ = _ := by
            rw [integral_div, integral_sq_gauss, nn, Real.coe_toNNReal _ (by positivity), hC]; field_simp
    refine (sum_le_sum fun d _ => this d).trans ?_
    simp

/-- **Main lower bound.** Histories `j : K` have the same `S`, `diag P`, spectrum, visit total, familiarity readout
and low-rank `P` (`summaries_agree`). A memory adds any extra summary `mem` with `|M|` values and then remembers everything
perfectly for the remaining `4m` steps. If there are `≥ 32 m |M|` candidates and the untried one has less evidence than the
remaining life can add (`lam σ + 2 n1 ≤ m`), the average loss against a policy that only knows WHICH candidate is untried
is at least `4m * sqrt(v1) / 10`, `v1 = 1/(lam + 2 n1/σ)`: linear in the rest of life. -/
theorem no_coverage_linear_loss {M : Type*} [Fintype M] {Φ : Matrix (K ⊕ D) (K ⊕ D) ℝ} (hΦ : Φ * Φᵀ = 1) {lam σ ρ : ℝ}
    (hl : 0 < lam) (hσ : 0 < σ) (hρ : 0 < ρ) (n1 n nD : ℕ) (mem : K → M) (π : M → Policy (Arm K D)) (hπ : ∀ k, Meas (π k))
    (other : K → K) (hother : ∀ j, other j ≠ j) {m : ℕ} (hm : 0 < m) (hlife : lam * σ + 2 * n1 ≤ m)
    (hK : 32 * m * Fintype.card M ≤ Fintype.card K)
    (hrich : (2 * Fintype.card K + 1) * √(lam + 2 * n / σ)⁻¹ + Fintype.card D * (σ / (4 * ρ)) ≤
      √(lam + 2 * n1 / σ)⁻¹ / 25) :
    let post := fun j => linBelief (feat Φ) (readout lam σ (feat Φ) (visits n1 n nD j) (sums ρ))
      (Necessity.cov lam σ (feat Φ) (visits n1 n nD j))
    Fintype.card K * ((4 * m : ℕ) * √(lam + 2 * n1 / σ)⁻¹ / 10) ≤
      ∑ j, (value (post j) (nn σ) (4 * m) (probe (.inl (j, true)) (.inl (other j, true)) m)
        - value (post j) (nn σ) (4 * m) (π (mem j))) := by
  intro post
  simp only [post, linBelief_hist hΦ hl hσ]
  have c1 : ((nn (lam + 2 * n1 / σ)⁻¹ : ℝ≥0) : ℝ) = (lam + 2 * n1 / σ)⁻¹ := Real.coe_toNNReal _ (by positivity)
  have c2 : ((nn (lam + 2 * n / σ)⁻¹ : ℝ≥0) : ℝ) = (lam + 2 * n / σ)⁻¹ := Real.coe_toNNReal _ (by positivity)
  have c3 : ((nn σ : ℝ≥0) : ℝ) = σ := Real.coe_toNNReal _ hσ.le
  have h := coverage_loss_linear (loads (K := K) (D := D) lam σ ρ nD) mem π hπ
    (Sum.elim (fun _ => nn (lam + 2 * n / σ)⁻¹) fun _ => nn (lam + nD / σ)⁻¹) (nn (lam + 2 * n / σ)⁻¹)
    (nn (lam + 2 * n1 / σ)⁻¹) (nn σ) (by simpa [nn] using hσ) (fun k => rfl) (fun j => .inl (j, true)) (fun j => rfl)
    (fun j => by simp [loads, sgn]) other hother hm ?_ (by calc _ = 32 * m * Fintype.card M := by ring
                                                          _ ≤ _ := hK) ?_
  · rwa [c1] at h
  · rw [c1, c3, ← div_eq_mul_inv, le_div_iff₀ (by positivity)]
    calc σ * (lam + 2 * n1 / σ) = lam * σ + 2 * n1 := by field_simp
      _ ≤ m := hlife
  · rw [c1, c2]
    have := leak_hist (K := K) (D := D) hl hσ hρ n nD
    linarith

/-- Sylvester's matrices: orthogonal, every entry `±1`. -/
lemma sylvester (p : ℕ) : ∃ B : Matrix (Fin (2 ^ p)) (Fin (2 ^ p)) ℝ, B * Bᵀ = (2 ^ p : ℝ) • 1 ∧ ∀ i j, B i j ^ 2 = 1 := by
  induction p with
  | zero =>
    refine ⟨1, by simp, fun i j => ?_⟩
    have : i = j := Subsingleton.elim (α := Fin 1) i j
    subst this; simp
  | succ p ih =>
    obtain ⟨B, hB, hB1⟩ := ih
    let C : Matrix (Fin 2) (Fin 2) ℝ := !![1, 1; 1, -1]
    have hC : C * Cᵀ = (2 : ℝ) • 1 := by
      ext i j; fin_cases i <;> fin_cases j <;> simp [C, Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num
    let e : Fin (2 ^ (p + 1)) ≃ Fin (2 ^ p) × Fin 2 :=
      (finCongr (pow_succ 2 p)).trans finProdFinEquiv.symm
    refine ⟨(kroneckerMap (· * ·) B C).submatrix e e, ?_, fun i j => ?_⟩
    · rw [transpose_submatrix, submatrix_mul_equiv, ← kroneckerMap_transpose, ← mul_kronecker_mul, hB, hC]
      ext i j
      simp only [submatrix_apply, kroneckerMap_apply, Matrix.smul_apply, smul_eq_mul]
      by_cases h : i = j
      · subst h; simp; ring
      · have : ¬ ((e i).1 = (e j).1 ∧ (e i).2 = (e j).2) := fun h' => h (e.injective (Prod.ext h'.1 h'.2))
        by_cases h1 : (e i).1 = (e j).1
        · have h2 : (e i).2 ≠ (e j).2 := fun h2 => this ⟨h1, h2⟩
          simp [h, h2]
        · simp [h, h1]
    · simp only [submatrix_apply, kroneckerMap_apply, mul_pow, hB1, one_mul]
      generalize (e i).2 = a; generalize (e j).2 = b
      fin_cases a <;> fin_cases b <;> simp [C]

/-- **The instances exist**, for any prior precision, noise, remaining life `4m`, number `|M|` of values of the extra
summary and number `r` of large irrelevant eigenvalues. The memory keeps `S`, `diag P`, the spectrum, the visit total, the
familiarity channel AND the exact top-`r` part of `P`; it still loses `4m sqrt(v1)/10` on average, `v1 = 1/(lam + 2/σ)`. -/
theorem cheap_memories_fail {lam σ : ℝ} (hl : 0 < lam) (hσ : 0 < σ) (r p m : ℕ) (hm : lam * σ + 2 ≤ m) (M : Type*)
    [Fintype M] [Nonempty M] (hK : 32 * m * Fintype.card M ≤ 2 ^ p) :
    ∃ (Φ : Matrix (Fin (2 ^ p) ⊕ Fin r) (Fin (2 ^ p) ⊕ Fin r) ℝ) (n : ℕ) (ρ : ℝ),
      Φ * Φᵀ = 1 ∧ (∀ k k' q, Φ (.inl k) q ^ 2 = Φ (.inl k') q ^ 2) ∧ 1 ≤ n ∧
      (∀ (j : Fin (2 ^ p)) (d : Fin r), (lam + 2 / σ)⁻¹ < eig lam σ 1 n 1 j (.inr d)) ∧
      ∀ (mem : Fin (2 ^ p) → M) (π : M → Policy (Arm (Fin (2 ^ p)) (Fin r))), (∀ k, Meas (π k)) →
        ∃ other : Fin (2 ^ p) → Fin (2 ^ p),
        let post := fun j => linBelief (feat Φ) (readout lam σ (feat Φ) (visits 1 n 1 j) (sums ρ))
          (Necessity.cov lam σ (feat Φ) (visits 1 n 1 j))
        2 ^ p * ((4 * m : ℕ) * √(lam + 2 / σ)⁻¹ / 10) ≤
          ∑ j, (value (post j) (nn σ) (4 * m) (probe (.inl (j, true)) (.inl (other j, true)) m)
            - value (post j) (nn σ) (4 * m) (π (mem j))) := by
  obtain ⟨B, hB, hB1⟩ := sylvester p
  have hm0 : 0 < m := by
    rcases Nat.eq_zero_or_pos m with rfl | h
    · have : 0 < lam * σ := by positivity
      norm_num at hm; linarith
    · exact h
  have hM : 0 < Fintype.card M := Fintype.card_pos
  have hcard : 2 ≤ 2 ^ p := by nlinarith [Nat.mul_le_mul hm0 hM]
  set q := √(lam + 2 / σ)⁻¹ with hq
  have hq0 : 0 < q := by positivity
  set c := √((2 : ℝ) ^ p)⁻¹ with hc
  have hc2 : c * (c * 2 ^ p) = 1 := by
    rw [← mul_assoc, hc, Real.mul_self_sqrt (by positivity)]; field_simp
  set Kc : ℝ := 2 * 2 ^ p + 1 with hKc
  have hKc0 : 0 < Kc := by positivity
  obtain ⟨n, hn⟩ := exists_nat_ge (σ * (50 * Kc / q) ^ 2 + 1)
  have hn1 : 1 ≤ n := by
    have : (1 : ℝ) ≤ n := le_trans (by have : 0 ≤ σ * (50 * Kc / q) ^ 2 := by positivity
                                       linarith) hn
    exact_mod_cast this
  refine ⟨fromBlocks (c • B) 0 0 1, n, 50 * r * σ / (4 * q) + 1, ?_, ?_, hn1, ?_, ?_⟩
  · rw [fromBlocks_transpose, fromBlocks_multiply]
    simp only [transpose_smul, transpose_zero, transpose_one, Matrix.smul_mul, Matrix.mul_smul, hB, Matrix.mul_zero,
      Matrix.zero_mul, add_zero, zero_add, Matrix.mul_one, smul_smul, smul_zero]
    rw [hc2, one_smul, fromBlocks_one]
  · rintro k k' (i | d)
    · simp [mul_pow, hB1]
    · simp
  · intro j d
    simp only [eig, ne_eq, reduceCtorEq, not_false_eq_true, Function.update_of_ne, Sum.elim_inr, Nat.cast_one]
    gcongr; norm_num
  · intro mem π hπ
    have : Nontrivial (Fin (2 ^ p)) := Fin.nontrivial_iff_two_le.2 hcard
    choose other hother using fun j : Fin (2 ^ p) => exists_ne j
    refine ⟨other, ?_⟩
    have h := no_coverage_linear_loss (Φ := fromBlocks (c • B) 0 0 1) (lam := lam) (σ := σ)
      (ρ := 50 * r * σ / (4 * q) + 1) ?_ hl hσ (by positivity) 1 n 1 mem π hπ other hother hm0 (by simpa using hm)
      (by simpa using hK) ?_
    · simp only [Fintype.card_fin, Nat.cast_pow, Nat.cast_ofNat, Nat.cast_one, mul_one] at h
      exact h
    · rw [fromBlocks_transpose, fromBlocks_multiply]
      simp only [transpose_smul, transpose_zero, transpose_one, Matrix.smul_mul, Matrix.mul_smul, hB, Matrix.mul_zero,
        Matrix.zero_mul, add_zero, zero_add, Matrix.mul_one, smul_smul, smul_zero]
      rw [hc2, one_smul, fromBlocks_one]
    · simp only [Fintype.card_fin, Nat.cast_pow, Nat.cast_ofNat, Nat.cast_one, mul_one]
      rw [← hq, ← hKc]
      have h1 : √(lam + 2 * n / σ)⁻¹ ≤ q / (50 * Kc) := by
        refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
        rw [inv_le_comm₀ (by positivity) (by positivity)]
        calc ((q / (50 * Kc)) ^ 2)⁻¹ = (50 * Kc / q) ^ 2 := by field_simp
          _ = σ * (50 * Kc / q) ^ 2 / σ := by field_simp
          _ ≤ n / σ := by gcongr; linarith
          _ ≤ lam + 2 * n / σ := by
              have : (n : ℝ) / σ ≤ 2 * n / σ := by gcongr; linarith [Nat.cast_nonneg (α := ℝ) n]
              linarith
      have h2 : (r : ℝ) * (σ / (4 * (50 * r * σ / (4 * q) + 1))) ≤ q / 50 := by
        rw [← mul_div_assoc, div_le_iff₀ (by positivity)]
        have : q / 50 * (4 * (50 * r * σ / (4 * q) + 1)) = r * σ + q * 4 / 50 := by field_simp
        rw [this]; linarith
      have h3 : Kc * √(lam + 2 * n / σ)⁻¹ ≤ q / 50 := by
        calc _ ≤ Kc * (q / (50 * Kc)) := by gcongr
          _ = _ := by field_simp
      linarith

end Histories
end Necessity

#print axioms Necessity.summaries_agree
#print axioms Necessity.no_coverage_linear_loss
#print axioms Necessity.cheap_memories_fail
