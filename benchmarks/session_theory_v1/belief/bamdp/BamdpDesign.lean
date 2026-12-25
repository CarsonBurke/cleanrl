import BamdpPath

/-!
# Fewer episodes that show all that any episode shows

`design_ratio`: `path_ratio` with `d + L` episodes per draw in place of `T d²`, where `(1 + (L + 1) T) ^ d < 2 ^ (L + 1)`, so about `d log₂ (d T)`. The factor is `4 (d + L)(⌈log₂ N⌉ + 1)`. For `T = 1000` and 16 features 306 episodes
do in place of 256,000. `design_ratio_episodes`: the same when both play equally many episodes.
Why. `path_ratio` uses each episode for one step only, to keep the noise independent. `covers_joint` matches a whole episode at once and allows noise that is correlated over its steps. The list is built greedily: an episode that is
still left open doubles a determinant, and the determinant is bounded.
The other limits of `BamdpPath` stay: features of every behaviour known beforehand, no chance in the moves, no reaction within an episode, `N` known to within a factor 2. At `N = 1000` and `d = 16` the factor is 13,464, which is worse
than that of `greedy`; it first drops below `N` near `N = 19,600`. Comparing linear normal experiments by their information is old (Hansen and Torgersen 1974).
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal ProbabilityTheory
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Design

/-! ### A few episodes with as much information as any other -/
section Choice
variable {d : ℕ} {τ A : Type*} [Fintype τ] [DecidableEq τ]

lemma one_add_sum_le {ι : Type*} (s : Finset ι) (f : ι → ℝ) (h : ∀ i, 1 ≤ f i) : 1 + ∑ i ∈ s, (f i - 1) ≤ ∏ i ∈ s, f i ∧ 1 ≤ ∏ i ∈ s, f i := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.prod_insert ha]
    have := h a
    constructor <;> nlinarith [ih.1, ih.2]

/-- `1 + trace S ≤ det (1 + S)`. -/
lemma trace_le_det {S : Matrix τ τ ℝ} (hS : S.PosSemidef) : 1 + S.trace ≤ (1 + S).det := by
  have hH : (1 + S).IsHermitian := isHermitian_one.add hS.1
  have h1 : ∀ i, 1 ≤ hH.eigenvalues i := fun i => by
    set v := hH.eigenvectorBasis i with hv
    have e1 := hH.eigenvalues_eq i
    have n1 : star (v : τ → ℝ) ⬝ᵥ (v : τ → ℝ) = 1 := by
      have := hH.eigenvectorBasis.orthonormal.1 i
      have h2 := EuclideanSpace.real_norm_sq_eq v
      rw [← hv] at this
      rw [this] at h2
      simp only [dotProduct, Pi.star_apply, star_trivial]
      rw [one_pow] at h2; rw [h2]; exact Finset.sum_congr rfl fun j _ => by ring
    have h3 := hS.dotProduct_mulVec_nonneg (v : τ → ℝ)
    rw [e1, add_mulVec, one_mulVec, dotProduct_add]
    simp only [RCLike.re_to_real] at *
    linarith
  have h2 := hH.det_eq_prod_eigenvalues
  have h3 := hH.trace_eq_sum_eigenvalues
  simp only [RCLike.ofReal_real_eq_id, id_eq] at h2 h3
  rw [h2]
  refine le_trans (le_of_eq ?_) (one_add_sum_le Finset.univ _ h1).1
  rw [Finset.sum_sub_distrib, ← h3, trace_add, trace_one]; simp

lemma det_le_trace [NeZero d] {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : Q.PosSemidef) : Q.det ≤ (Q.trace / d) ^ d := by
  have hd : (d : ℝ) ≠ 0 := by exact_mod_cast NeZero.ne d
  have h2 := hQ.1.det_eq_prod_eigenvalues
  have h3 := hQ.1.trace_eq_sum_eigenvalues
  simp only [RCLike.ofReal_real_eq_id, id_eq] at h2 h3
  have h := Real.geom_mean_le_arith_mean_weighted Finset.univ (fun _ : Fin d => (d : ℝ)⁻¹) hQ.1.eigenvalues (fun _ _ => by positivity) (by simp [hd]) fun i _ => hQ.eigenvalues_nonneg i
  have h4 := pow_le_pow_left₀ (Finset.prod_nonneg fun i _ => Real.rpow_nonneg (hQ.eigenvalues_nonneg i) _) h d
  rw [← Finset.prod_pow] at h4
  have e : ∀ i, (hQ.1.eigenvalues i ^ (d : ℝ)⁻¹) ^ d = hQ.1.eigenvalues i := fun i => Real.rpow_inv_natCast_pow (hQ.eigenvalues_nonneg i) (NeZero.ne d)
  simp only [e] at h4
  rw [h2, h3]
  refine h4.trans (le_of_eq ?_)
  rw [← Finset.mul_sum]; congr 1; field_simp

/-- Information of a list of episodes, in the coordinates of the spanning members, plus one unit for each of these. -/
noncomputable def info (C : A → Matrix τ (Fin d) ℝ) (l : List A) : Matrix (Fin d) (Fin d) ℝ := 1 + (l.map fun a => (C a)ᵀ * C a).sum

variable (C : A → Matrix τ (Fin d) ℝ)

lemma gram_pos (a : A) : ((C a)ᵀ * C a).PosSemidef := by simpa using posSemidef_conjTranspose_mul_self (C a)

lemma info_pos (l : List A) : (info C l).PosDef := by
  refine PosDef.one.add_posSemidef ?_
  induction l with
  | nil => simpa using PosSemidef.zero
  | cons a l ih => simpa using (gram_pos C a).add ih

/-- How much of episode `b` the list leaves open. At most 1: the list shows all that `b` shows. -/
noncomputable def open' (l : List A) (b : A) : Matrix τ τ ℝ := C b * (info C l)⁻¹ * (C b)ᵀ

lemma open_pos (l : List A) (b : A) : (open' C l b).PosSemidef := by
  simpa [open'] using (info_pos C l).inv.posSemidef.mul_mul_conjTranspose_same (C b)

/-- An episode that is left open more than that doubles the determinant. -/
lemma double (l : List A) (b : A) (h : 1 < (open' C l b).trace) : 2 * (info C l).det ≤ (info C (b :: l)).det := by
  have hu : IsUnit (info C l).det := (info_pos C l).det_pos.ne'.isUnit
  have e : info C (b :: l) = info C l * (1 + (info C l)⁻¹ * (C b)ᵀ * C b) := by
    rw [mul_add, mul_one, Matrix.mul_assoc (info C l)⁻¹, ← Matrix.mul_assoc (info C l), mul_nonsing_inv _ hu, Matrix.one_mul]
    simp only [info, List.map_cons, List.sum_cons]; abel
  have e2 : (1 + (info C l)⁻¹ * (C b)ᵀ * C b).det = (1 + open' C l b).det := by
    rw [det_one_add_mul_comm, open', Matrix.mul_assoc]
  rw [e, det_mul, e2, mul_comm]
  exact mul_le_mul_of_nonneg_left (by linarith [trace_le_det (open_pos C l b)]) (info_pos C l).det_pos.le

lemma info_trace [NeZero d] (hC : ∀ a h i, |C a h i| ≤ 1) (l : List A) : (info C l).trace ≤ d * (1 + l.length * Fintype.card τ) := by
  induction l with
  | nil => simp [info]
  | cons a l ih =>
    have e : info C (a :: l) = info C l + (C a)ᵀ * C a := by simp only [info, List.map_cons, List.sum_cons]; abel
    have h1 : ((C a)ᵀ * C a).trace ≤ d * Fintype.card τ := by
      simp only [trace, diag]
      refine (Finset.sum_le_card_nsmul _ _ (Fintype.card τ : ℝ) fun i _ => (Finset.sum_le_card_nsmul _ _ 1 fun h _ => ?_).trans (by simp)).trans (by simp)
      have := (sq_le_one_iff_abs_le_one _).2 (hC a h i); change C a h i * C a h i ≤ 1; nlinarith
    rw [e, trace_add, List.length_cons]; push_cast; linarith

/-- More episodes leave less open. -/
lemma open_anti (l l' : List A) (b : A) (h : (open' C l b).trace ≤ 1) : (open' C (l' ++ l) b).trace ≤ 1 := by
  induction l' with
  | nil => exact h
  | cons a l' ih =>
    refine le_trans ?_ ih
    have hu : IsUnit (info C (l' ++ l)).det := (info_pos C _).det_pos.ne'.isUnit
    have hu' : IsUnit (info C (a :: (l' ++ l))).det := (info_pos C _).det_pos.ne'.isUnit
    set Q := info C (l' ++ l) with hQ
    set Q' := info C (a :: (l' ++ l)) with hQ'
    have e : Q' = Q + (C a)ᵀ * C a := by simp only [hQ, hQ', info, List.map_cons, List.sum_cons]; abel
    -- `Q⁻¹ - Q'⁻¹ = Q'⁻¹ (Q' Q⁻¹ Q' - Q') Q'⁻¹`, and `Q' Q⁻¹ Q' - Q' = G + G Q⁻¹ G`
    have key : (Q⁻¹ - Q'⁻¹).PosSemidef := by
      set K := (C a)ᵀ * C a with hK
      have hKs : Kᴴ = K := (gram_pos C a).1
      have h1 : (K + K * Q⁻¹ * K).PosSemidef := by
        have := (info_pos C (l' ++ l)).inv.posSemidef.mul_mul_conjTranspose_same K
        rw [hKs] at this; exact (gram_pos C a).add this
      have h2 := h1.mul_mul_conjTranspose_same Q'⁻¹
      have h3 : (Q'⁻¹)ᴴ = Q'⁻¹ := (info_pos C _).inv.1
      rw [h3] at h2
      have h4 : K + K * Q⁻¹ * K = Q' * Q⁻¹ * Q' - Q' := by
        have i1 := mul_nonsing_inv Q hu
        have i2 := nonsing_inv_mul Q hu
        calc K + K * Q⁻¹ * K = (Q * Q⁻¹) * Q + (Q * Q⁻¹) * K + K * (Q⁻¹ * Q) + K * Q⁻¹ * K - (Q + K) := by rw [i1, i2, one_mul, one_mul, mul_one]; abel
          _ = _ := by rw [e]; noncomm_ring
      have h5 : Q'⁻¹ * (K + K * Q⁻¹ * K) * Q'⁻¹ = Q⁻¹ - Q'⁻¹ := by
        rw [h4, mul_sub, sub_mul, nonsing_inv_mul _ hu', one_mul, mul_assoc, mul_assoc (Q' * Q⁻¹), mul_nonsing_inv _ hu', mul_one, ← mul_assoc, nonsing_inv_mul _ hu', one_mul]
      rwa [h5] at h2
    have h6 := (key.mul_mul_conjTranspose_same (C b)).trace_nonneg
    have h7 : C b * (Q⁻¹ - Q'⁻¹) * (C b)ᴴ = open' C (l' ++ l) b - open' C (a :: (l' ++ l)) b := by
      rw [conjTranspose_eq_transpose_of_trivial, Matrix.mul_sub, Matrix.sub_mul]; rfl
    rw [h7, trace_sub] at h6
    simpa using sub_nonneg.1 h6

/-- `L` members of `B` that leave no member of `B` open, if `(1 + (L + 1) T) ^ d < 2 ^ (L + 1)`. -/
theorem choose_list [NeZero d] (hC : ∀ a h i, |C a h i| ≤ 1) (B : Finset A) (hB : B.Nonempty) {L : ℕ} (hL : (1 + (L + 1) * Fintype.card τ) ^ d < 2 ^ (L + 1)) :
    ∃ l : List A, l.length = L ∧ (∀ a ∈ l, a ∈ B) ∧ ∀ b ∈ B, (open' C l b).trace ≤ 1 := by
  by_contra hcon
  push Not at hcon
  have grow : ∀ n ≤ L + 1, ∃ l : List A, l.length = n ∧ (∀ a ∈ l, a ∈ B) ∧ (2 : ℝ) ^ n ≤ (info C l).det := fun n => by
    induction n with
    | zero => exact fun _ => ⟨[], rfl, by simp, by simp [info]⟩
    | succ n ih =>
      intro hn
      obtain ⟨l, h1, h2, h3⟩ := ih (by omega)
      obtain ⟨a, ha⟩ := hB
      obtain ⟨b, hb, h4⟩ := hcon (List.replicate (L - n) a ++ l) (by simp [h1]; omega) (fun c hc => by
        rcases List.mem_append.1 hc with h | h
        · rw [List.eq_of_mem_replicate h]; exact ha
        · exact h2 c h)
      have h5 : 1 < (open' C l b).trace := not_le.1 fun h => absurd (open_anti C l _ b h) (not_le.2 h4)
      refine ⟨b :: l, by simp [h1], fun c hc => ?_, ?_⟩
      · rcases List.mem_cons.1 hc with h | h
        · rw [h]; exact hb
        · exact h2 c h
      · rw [pow_succ]; linarith [double C l b h5]
  obtain ⟨l, h1, -, h3⟩ := grow (L + 1) le_rfl
  have hd : (0 : ℝ) < d := by exact_mod_cast NeZero.pos d
  have h4 := info_trace C hC l
  have h5 : (info C l).det ≤ (1 + (L + 1) * Fintype.card τ : ℝ) ^ d := by
    refine (det_le_trace (info_pos C l).posSemidef).trans (pow_le_pow_left₀ (div_nonneg (info_pos C l).posSemidef.trace_nonneg hd.le) ?_ _)
    rw [div_le_iff₀ hd]; rw [h1] at h4; push_cast at h4; linarith
  have h6 : (1 + (L + 1) * Fintype.card τ : ℝ) ^ d < 2 ^ (L + 1) := by exact_mod_cast hL
  linarith
end Choice

section Mix
variable {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq κ]

lemma mix_meas (R : Matrix κ ι ℝ) : Measurable fun y : ι → ℝ => R *ᵥ y :=
  measurable_pi_iff.2 fun k => by simp only [mulVec, dotProduct]; fun_prop

/-- Orthonormal combinations of independent normal numbers of one variance are independent and normal with that variance. -/
theorem mix (R : Matrix κ ι ℝ) (hR : R * Rᵀ = 1) (μ : ι → ℝ) (v : ℝ≥0) :
    (Measure.pi fun i => gaussianReal (μ i) v).map (fun y => R *ᵥ y) = Measure.pi fun k => gaussianReal ((R *ᵥ μ) k) v := by
  have m1 : Measurable (WithLp.toLp 2 : (κ → ℝ) → EuclideanSpace ℝ κ) := (MeasurableEquiv.toLp 2 (κ → ℝ)).measurable
  have m2 : Measurable (WithLp.toLp 2 : (ι → ℝ) → EuclideanSpace ℝ ι) := (MeasurableEquiv.toLp 2 (ι → ℝ)).measurable
  have : IsProbabilityMeasure ((Measure.pi fun i => gaussianReal (μ i) v).map fun y => R *ᵥ y) := (Measure.isProbabilityMeasure_map_iff (mix_meas R).aemeasurable).2 inferInstance
  refine (MeasurableEquiv.toLp 2 (κ → ℝ)).map_measurableEquiv_injective ?_
  have := (Measure.isProbabilityMeasure_map_iff m1.aemeasurable).2 ‹IsProbabilityMeasure ((Measure.pi fun i => gaussianReal (μ i) v).map fun y => R *ᵥ y)›
  have := (Measure.isProbabilityMeasure_map_iff m1.aemeasurable).2 (inferInstance : IsProbabilityMeasure (Measure.pi fun k => gaussianReal ((R *ᵥ μ) k) v))
  change Measure.map (WithLp.toLp 2) _ = Measure.map (WithLp.toLp 2) _
  refine Measure.ext_of_charFun (funext fun t => ?_)
  have e1 : charFun (Measure.map (WithLp.toLp 2) ((Measure.pi fun i => gaussianReal (μ i) v).map fun y => R *ᵥ y)) t =
      charFun (Measure.map (WithLp.toLp 2) (Measure.pi fun i => gaussianReal (μ i) v)) (WithLp.toLp 2 (Rᵀ *ᵥ t.ofLp)) := by
    simp only [charFun_apply]
    rw [integral_map m1.aemeasurable (by fun_prop), integral_map (mix_meas R).aemeasurable (by fun_prop), integral_map m2.aemeasurable (by fun_prop)]
    refine integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
    have : inner ℝ (WithLp.toLp 2 (R *ᵥ y) : EuclideanSpace ℝ κ) t = inner ℝ (WithLp.toLp 2 y : EuclideanSpace ℝ ι) (WithLp.toLp 2 (Rᵀ *ᵥ t.ofLp)) := by
      simp only [EuclideanSpace.inner_eq_star_dotProduct, star_trivial]
      rw [dotProduct_mulVec, mulVec_transpose, dotProduct_comm _ y]
    simp only [this]
  rw [e1, charFun_pi, charFun_pi]
  simp only [charFun_gaussianReal]
  rw [← Complex.exp_sum, ← Complex.exp_sum]
  congr 1
  have h1 : ∑ i, (Rᵀ *ᵥ t.ofLp) i * μ i = ∑ k, t k * (R *ᵥ μ) k := by
    change (Rᵀ *ᵥ t.ofLp) ⬝ᵥ μ = t.ofLp ⬝ᵥ (R *ᵥ μ)
    rw [dotProduct_mulVec, mulVec_transpose]
  have h2 : ∑ i, (Rᵀ *ᵥ t.ofLp) i ^ 2 = ∑ k, t k ^ 2 := by
    have : (Rᵀ *ᵥ t.ofLp) ⬝ᵥ (Rᵀ *ᵥ t.ofLp) = t.ofLp ⬝ᵥ t.ofLp := by
      rw [dotProduct_mulVec, vecMul_transpose, mulVec_mulVec, hR, one_mulVec]
    simpa [dotProduct, sq] using this
  simp only [Finset.sum_sub_distrib]
  congr 1
  · have := congrArg (fun r : ℝ => (r : ℂ) * Complex.I) h1
    simp only [Complex.ofReal_sum, Complex.ofReal_mul, Finset.sum_mul] at this
    exact this
  · have := congrArg (fun r : ℝ => ((v : ℝ) : ℂ) * (r : ℂ) / 2) h2
    simp only [Complex.ofReal_sum, Complex.ofReal_pow, Finset.mul_sum, Finset.sum_div] at this
    exact this
end Mix

/-! ### Matching a whole episode with noise that is not independent over its steps -/
section Cover
open Gaussian Cover Feature
variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k] {S : Type*} [MeasurableSpace S]
  {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] [DecidableEq A] {T : ℕ} [NeZero T] {x : A × Fin T → k → ℝ}
  {G : Setup S (A × Fin T) k m} (hx : ∀ s a, G.φ s a = x a)

/-- The combination: outcomes of `M` episodes, weights `D`, and extra noise, weights `E`. -/
def combo {M : ℕ} (D : Fin T → Fin M → Fin T → ℝ) (E : Matrix (Fin T) (Fin T) ℝ) (q : (Fin M → Fin T → m → ℝ) × (Fin T → m → ℝ)) : Fin T → m → ℝ :=
  fun h j => ∑ n, ∑ h', D h n h' * q.1 n h' j + ∑ h', E h h' * q.2 h' j

/-- A list of `M` episodes covers episode `b` if each step of `b` is a weighted sum of all their steps, and the weights `D` have `D Dᵀ + E Eᵀ = 1` for some `E`. -/
theorem covers_joint {M : ℕ} (e : Fin M → A) (b : A) (D : Fin T → Fin M → Fin T → ℝ) (E : Matrix (Fin T) (Fin T) ℝ) (hb : ∀ h, x (b, h) = ∑ n, ∑ h', D h n h' • x (e n, h'))
    (hD : ∀ h g, ∑ n, ∑ h', D h n h' * D g n h' + ∑ h', E h h' * E g h' = if h = g then 1 else 0) :
    Covers ((path G hx).lists M) (path G hx).lik e b := by
  set v := G.v.toNNReal
  let Q : Measure (Fin T → m → ℝ) := Measure.pi fun _ => norm (0 : m → ℝ) v
  have mF : Measurable (combo (m := m) D E) := by unfold combo; fun_prop
  let κ : Kernel (Fin M → Fin T → m → ℝ) (Fin T → m → ℝ) := (Kernel.id ×ₖ Kernel.const _ Q).map (combo D E)
  refine ⟨κ, Kernel.IsMarkovKernel.map _ mF, fun W => ?_⟩
  let P : Measure (Fin M → Fin T → m → ℝ) := Measure.pi fun n => Measure.pi fun h' => norm (fun j => x (e n, h') ⬝ᵥ W j) v
  have hP : ((path G hx).lists M).lik e W = P := by
    refine ((path G hx).likM_pi W M e).trans (congrArg Measure.pi (funext fun n => (path_lik hx (e n) W).trans (congrArg Measure.pi (funext fun h' => show_eq _ _))))
  have hb' : (path G hx).lik b W = Measure.pi fun h => norm (fun j => x (b, h) ⬝ᵥ W j) v := (path_lik hx b W).trans (congrArg Measure.pi (funext fun h => show_eq _ _))
  have main : (P.prod Q).map (combo D E) = Measure.pi fun h => norm (fun j => x (b, h) ⬝ᵥ W j) v := by
    let R : Matrix (Fin T × m) ((Fin M × Fin T × m) ⊕ (Fin T × m)) ℝ := fun p i => Sum.elim (fun q : Fin M × Fin T × m => if p.2 = q.2.2 then D p.1 q.1 q.2.1 else 0) (fun q : Fin T × m => if p.2 = q.2 then E p.1 q.1 else 0) i
    let μ : (Fin M × Fin T × m) ⊕ (Fin T × m) → ℝ := Sum.elim (fun q => x (e q.1, q.2.1) ⬝ᵥ W q.2.2) fun _ => 0
    let flat : (Fin M → Fin T → m → ℝ) × (Fin T → m → ℝ) → (Fin M × Fin T × m) ⊕ (Fin T × m) → ℝ := fun q => Sum.elim (fun i => q.1 i.1 i.2.1 i.2.2) fun i => q.2 i.1 i.2
    let back : (Fin T × m → ℝ) → Fin T → m → ℝ := fun u h j => u (h, j)
    have mflat : Measurable flat := measurable_pi_iff.2 fun i => by rcases i with i | i <;> (dsimp only [flat, Sum.elim_inl, Sum.elim_inr]; fun_prop)
    have mback : Measurable back := by dsimp only [back]; fun_prop
    have h1 : (P.prod Q).map flat = Measure.pi fun i => gaussianReal (μ i) v := by
      refine (Measure.pi_eq fun s hs => ?_).symm
      have e1 : flat ⁻¹' Set.univ.pi s = (Set.univ.pi fun n => Set.univ.pi fun h' => Set.univ.pi fun j => s (Sum.inl (n, h', j))) ×ˢ (Set.univ.pi fun h' => Set.univ.pi fun j => s (Sum.inr (h', j))) := by
        ext q; simp [flat, Set.mem_pi]
      rw [Measure.map_apply mflat (MeasurableSet.univ_pi hs), e1, Measure.prod_prod]
      simp only [P, Q, Feature.norm, Measure.pi_pi, Fintype.prod_sum_type, Fintype.prod_prod_type]
      rfl
    have hR : R * Rᵀ = 1 := by
      ext ⟨h, i⟩ ⟨g, j⟩
      rw [Matrix.mul_apply, Matrix.one_apply]
      change ∑ i', R (h, i) i' * R (g, j) i' = _
      simp only [R, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, Fintype.sum_prod_type, Prod.mk.injEq]
      by_cases hij : i = j
      · subst hij
        have := hD h g
        simpa using this
      · have z : ∀ a c : ℝ, ∀ l : m, (if i = l then a else 0) * (if j = l then c else 0) = 0 := fun a c l => by
          by_cases h1 : i = l
          · rw [if_neg (fun h2 : j = l => hij (h1.trans h2.symm)), mul_zero]
          · rw [if_neg h1, zero_mul]
        simp [z, hij]
    have h2 := mix R hR μ v
    have h3 : (Measure.pi fun p : Fin T × m => gaussianReal ((R *ᵥ μ) p) v).map back = Measure.pi fun h => norm (fun j => x (b, h) ⬝ᵥ W j) v := by
      have e0 : ∀ h j, (R *ᵥ μ) (h, j) = x (b, h) ⬝ᵥ W j := fun h j => by
        simp only [mulVec, dotProduct, R, μ, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, Fintype.sum_prod_type, mul_zero, Finset.sum_const_zero, add_zero, ite_mul, zero_mul,
          Finset.sum_ite_eq, Finset.mem_univ, if_true]
        change _ = x (b, h) ⬝ᵥ W j
        rw [hb h, sum_dotProduct]
        refine Finset.sum_congr rfl fun n _ => ?_
        rw [sum_dotProduct]
        exact Finset.sum_congr rfl fun h' _ => by rw [smul_dotProduct, smul_eq_mul]; rfl
      let fl : (Fin T → m → ℝ) → Fin T × m → ℝ := fun u p => u p.1 p.2
      have mfl : Measurable fl := by dsimp only [fl]; fun_prop
      have e2 : (Measure.pi fun h => norm (fun j => x (b, h) ⬝ᵥ W j) v).map fl = Measure.pi fun p : Fin T × m => gaussianReal ((R *ᵥ μ) p) v := by
        refine (Measure.pi_eq fun s hs => ?_).symm
        have e1 : fl ⁻¹' Set.univ.pi s = Set.univ.pi fun h => Set.univ.pi fun j => s (h, j) := by ext q; simp [fl, Set.mem_pi]
        rw [Measure.map_apply mfl (MeasurableSet.univ_pi hs), e1]
        simp only [Feature.norm, Measure.pi_pi, Fintype.prod_prod_type, e0]
      rw [← e2, Measure.map_map mback mfl]; exact Measure.map_id
    have h4 : combo (m := m) D E = back ∘ (fun y => R *ᵥ y) ∘ flat := by
      funext q h j
      simp only [combo, back, flat, Function.comp, mulVec, dotProduct, R, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, Fintype.sum_prod_type, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, if_true]
    rw [h4, ← Measure.map_map mback ((mix_meas R).comp mflat), ← Measure.map_map (mix_meas R) mflat, h1, h2, h3]
  rw [hb', ← main]
  refine Measure.ext_of_lintegral _ fun g hg => ?_
  rw [Measure.lintegral_bind κ.aemeasurable hg.aemeasurable, hP, lintegral_map hg mF, lintegral_prod (fun q => g (combo D E q)) (hg.comp mF).aemeasurable]
  refine lintegral_congr fun y => ?_
  rw [Kernel.lintegral_map _ mF _ hg, Kernel.lintegral_prod _ _ _ (g := fun q => g (combo D E q)) (hg.comp mF), Kernel.const_apply, Kernel.id_apply]
  exact lintegral_dirac' y (f := fun y' => ∫⁻ w, g (combo D E (y', w)) ∂Q) (Measurable.lintegral_prod_right' (f := fun q => g (combo D E q)) (hg.comp mF))

lemma root {n : Type*} [Fintype n] [DecidableEq n] {Z : Matrix n n ℝ} : Z.PosSemidef ↔ ∃ B : Matrix n n ℝ, Z = Bᴴ * B := by
  refine ⟨fun h => ?_, fun ⟨B, h⟩ => h ▸ posSemidef_conjTranspose_mul_self B⟩
  open scoped MatrixOrder in
  exact CStarAlgebra.nonneg_iff_eq_star_mul_self.1 (nonneg_iff_posSemidef.2 h)

/-- A rest `1 - Z Zᵀ` with trace of `Z Zᵀ` at most 1 is itself of the form `E Eᵀ`. -/
lemma rest {Z : Matrix (Fin T) (Fin T) ℝ} (hZ : Z.PosSemidef) (h1 : Z.trace ≤ 1) : ∃ E : Matrix (Fin T) (Fin T) ℝ, Z + E * Eᵀ = 1 := by
  have hs := hZ.1.trace_eq_sum_eigenvalues
  simp only [RCLike.ofReal_real_eq_id, id_eq] at hs
  have h2 : (1 - Z).PosSemidef := by
    obtain ⟨B, hB⟩ := root.1 hZ
    rw [conjTranspose_eq_transpose_of_trivial] at hB
    refine PosSemidef.of_dotProduct_mulVec_nonneg (isHermitian_one.sub hZ.1) fun u => ?_
    have e1 : star u ⬝ᵥ ((1 - Z) *ᵥ u) = ∑ i, u i ^ 2 - ∑ i, (B *ᵥ u) i ^ 2 := by
      rw [star_trivial, sub_mulVec, one_mulVec, dotProduct_sub, hB, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]
      simp [dotProduct, pow_two]
    have e2 : ∑ i, ∑ h, B i h ^ 2 = Z.trace := by
      rw [hB]; simp only [trace, diag, Matrix.mul_apply, transpose_apply]; rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => pow_two _
    have e3 : ∑ i, (B *ᵥ u) i ^ 2 ≤ (∑ i, ∑ h, B i h ^ 2) * ∑ h, u h ^ 2 := by
      rw [Finset.sum_mul]; exact Finset.sum_le_sum fun i _ => Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun h => B i h) u
    have e4 : 0 ≤ ∑ h, u h ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    rw [e1]; rw [e2] at e3; nlinarith
  obtain ⟨B, hB⟩ := root.1 h2
  refine ⟨Bᵀ, ?_⟩
  rw [transpose_transpose, ← conjTranspose_eq_transpose_of_trivial, ← hB]; abel

/-- Loss of a list of episodes. -/
noncomputable def costs (cost : A → (m → k → ℝ) → ℝ≥0∞) {M : ℕ} (e : Fin M → A) (W : m → k → ℝ) : ℝ≥0∞ := ∑ i, cost (e i) W

/-- `d + L` members of `B` that show all that any member shows. -/
theorem exists_design (x : A × Fin T → k → ℝ) {L : ℕ} (hL : (1 + (L + 1) * T) ^ Fintype.card k < 2 ^ (L + 1)) (B : Finset A) (hB : B.Nonempty) :
    ∃ e : Fin (Fintype.card k + L) → A, (∀ i, e i ∈ B) ∧ ∀ b ∈ B, ∃ (D : Fin T → Fin (Fintype.card k + L) → Fin T → ℝ) (E : Matrix (Fin T) (Fin T) ℝ),
      (∀ h, x (b, h) = ∑ n, ∑ h', D h n h' • x (e n, h')) ∧ ∀ h g, ∑ n, ∑ h', D h n h' * D g n h' + ∑ h', E h h' * E g h' = if h = g then 1 else 0 := by
  classical
  have : NeZero (Fintype.card k) := ⟨Fintype.card_ne_zero⟩
  obtain ⟨f, hf, hc⟩ := exists_span x (B ×ˢ (Finset.univ : Finset (Fin T))) (hB.product Finset.univ_nonempty)
  have hc' : ∀ (b : B) (h : Fin T), ∃ c : Fin (Fintype.card k) → ℝ, (∀ i, |c i| ≤ 1) ∧ x (b, h) = ∑ i, c i • x (f i) := fun b h => hc (b, h) (Finset.mem_product.2 ⟨b.2, Finset.mem_univ _⟩)
  choose c hc1 hc2 using hc'
  let C : B → Matrix (Fin T) (Fin (Fintype.card k)) ℝ := fun b h i => c b h i
  have : Nonempty B := hB.to_subtype
  obtain ⟨l, hl, -, ho⟩ := choose_list C hc1 Finset.univ Finset.univ_nonempty (L := L) (by simpa using hL)
  subst hl
  refine ⟨Fin.addCases (fun i => (f i).1) fun i => (l.get i : A), fun i => ?_, fun b hb => ?_⟩
  · refine Fin.addCases (fun i => ?_) (fun i => ?_) i
    · simp only [Fin.addCases_left]; exact (Finset.mem_product.1 (hf i)).1
    · simp only [Fin.addCases_right]; exact (l.get i).2
  set Q := info C l with hQ
  have hu : IsUnit Q.det := (info_pos C l).det_pos.ne'.isUnit
  set K := C ⟨b, hb⟩ * Q⁻¹ with hK
  have sQ : Q = 1 + ∑ n : Fin l.length, (C (l.get n))ᵀ * C (l.get n) := by
    rw [hQ, info]; congr 1
    rw [← List.sum_ofFn]; congr 1
    rw [List.ofFn_comp' (fun i => l.get i) (fun a => (C a)ᵀ * C a)]; simp
  obtain ⟨E, hE⟩ := rest (open_pos C l ⟨b, hb⟩) (ho _ (Finset.mem_univ _))
  let D : Fin T → Fin (Fintype.card k + l.length) → Fin T → ℝ := fun h n h' => Fin.addCases (fun i => if h' = (f i).2 then K h i else 0) (fun n => (K * (C (l.get n))ᵀ) h h') n
  refine ⟨D, E, fun h => ?_, fun h g => ?_⟩
  · rw [Fin.sum_univ_add]
    simp only [D, Fin.addCases_left, Fin.addCases_right, ite_smul, zero_smul, Finset.sum_ite_eq', Finset.mem_univ, if_true]
    have e1 : ∀ n : Fin l.length, ∑ h', (K * (C (l.get n))ᵀ) h h' • x (((l.get n : B) : A), h') = ∑ i, (K * ((C (l.get n))ᵀ * C (l.get n))) h i • x (f i) := fun n => by
      simp only [hc2 (l.get n), Finset.smul_sum, smul_smul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← Finset.sum_smul, ← Matrix.mul_assoc]; rfl
    simp only [e1]
    rw [Finset.sum_comm, ← Finset.sum_add_distrib, show x (b, h) = _ from hc2 ⟨b, hb⟩ h]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_smul, ← add_smul]; congr 1
    have e2 : K * Q = C ⟨b, hb⟩ := by rw [hK, Matrix.mul_assoc, nonsing_inv_mul _ hu, Matrix.mul_one]
    have e3 := congrFun (congrFun e2 h) i
    rw [sQ, Matrix.mul_add, Matrix.mul_one, Matrix.mul_sum, Matrix.add_apply, Matrix.sum_apply] at e3
    exact e3.symm
  · have e1 : (K * Kᵀ + ∑ n : Fin l.length, (K * (C (l.get n))ᵀ) * (K * (C (l.get n))ᵀ)ᵀ) = open' C l ⟨b, hb⟩ := by
      have t1 : (Q⁻¹)ᵀ = Q⁻¹ := (conjTranspose_eq_transpose_of_trivial Q⁻¹).symm.trans (info_pos C l).inv.1
      have t2 : Kᵀ = Q⁻¹ * (C ⟨b, hb⟩)ᵀ := by rw [hK, transpose_mul, t1]
      have t3 : ∀ n : Fin l.length, (K * (C (l.get n))ᵀ) * (K * (C (l.get n))ᵀ)ᵀ = K * ((C (l.get n))ᵀ * C (l.get n)) * Kᵀ := fun n => by
        rw [transpose_mul, transpose_transpose]; simp only [Matrix.mul_assoc]
      simp only [t3]
      rw [← Matrix.sum_mul, ← Matrix.mul_sum, ← Matrix.add_mul]
      have t4 : K + K * ∑ n : Fin l.length, (C (l.get n))ᵀ * C (l.get n) = K * Q := by rw [sQ, Matrix.mul_add, Matrix.mul_one]
      rw [t4, t2, hK, Matrix.mul_assoc (C ⟨b, hb⟩), nonsing_inv_mul _ hu, Matrix.mul_one, open', Matrix.mul_assoc]
    have e2 := congrFun (congrFun hE h) g
    rw [← e1, Matrix.add_apply, Matrix.add_apply, Matrix.sum_apply, Matrix.one_apply] at e2
    rw [← e2, Fin.sum_univ_add]
    simp only [D, Fin.addCases_left, Fin.addCases_right, Matrix.mul_apply, transpose_apply]
    congr 2
    exact Finset.sum_congr rfl fun i _ => by simp

/-- **`path_ratio` without the factor `T d`.** `d + L` episodes per draw are enough when `(1 + (L + 1) T) ^ d < 2 ^ (L + 1)`, so about `d log₂ (d T)` instead of `T d²`. -/
theorem design_ratio (x : A × Fin T → k → ℝ) {L : ℕ} (hL : (1 + (L + 1) * T) ^ Fintype.card k < 2 ^ (L + 1)) : ∃ o : Finset A → Fin (Fintype.card k + L) → A, (∀ B : Finset A, B.Nonempty → ∀ i, o B i ∈ B) ∧
    ∀ {S m : Type} [MeasurableSpace S] [Fintype m] [DecidableEq m] (G : Setup S (A × Fin T) k m) (hx : ∀ s a, G.φ s a = x a) (cost : A → (m → k → ℝ) → ℝ≥0∞) (_ : ∀ a, Measurable (cost a))
      (N : ℕ) (_ : N ≠ 0) {K : Type} [MeasurableSpace K] (R : Rival A (Fin T → m → ℝ) K) (κ : K) (z : Mem S k m),
      ((path G hx).lists _).ruleLoss (costs cost) (levelRule ((path G hx).lists _) cost o (Nat.clog 2 N)) N z ≤
        4 * (Fintype.card k + L : ℕ) * (Nat.clog 2 N + 1 : ℕ) * ∫⁻ W, R.loss (path G hx).lik cost N κ W ∂(model G).postK z := by
  have h1 : ∀ B : Finset A, ∃ e : Fin (Fintype.card k + L) → A, B.Nonempty → (∀ i, e i ∈ B) ∧ ∀ b ∈ B, ∃ (D : Fin T → Fin (Fintype.card k + L) → Fin T → ℝ) (E : Matrix (Fin T) (Fin T) ℝ),
      (∀ h, x (b, h) = ∑ n, ∑ h', D h n h' • x (e n, h')) ∧ ∀ h g, ∑ n, ∑ h', D h n h' * D g n h' + ∑ h', E h h' * E g h' = if h = g then 1 else 0 := fun B => by
    by_cases hB : B.Nonempty
    · obtain ⟨e, he⟩ := exists_design x hL B hB; exact ⟨e, fun _ => he⟩
    · exact ⟨fun _ => Classical.arbitrary A, fun h => absurd h hB⟩
  choose o ho using h1
  refine ⟨o, fun B hB => (ho B hB).1, fun {S m} _ _ _ G hx cost hcost N hN {K} _ R κ z => ?_⟩
  refine levels_ratio (G := (path G hx).lists _) (lik := (path G hx).lik) (costE := costs cost) (cost := cost) (D := ((Fintype.card k + L : ℕ) : ℝ≥0∞))
    hcost (fun e => Finset.measurable_sum _ fun i _ => hcost _) _ (fun B b hb => ?_) (fun B z t hB ht => ?_) (Nat.le_pow_clog one_lt_two N) hN z κ
  · obtain ⟨D, E, h2, h3⟩ := (ho B ⟨b, hb⟩).2 b hb
    exact covers_joint hx _ b D E h2 h3
  · have e : ((path G hx).lists (Fintype.card k + L)).think (costs cost (o B)) z = ∑ i, (path G hx).think (cost (o B i)) z := lintegral_finsetSum _ fun i _ => hcost _
    rw [e]
    refine (Finset.sum_le_card_nsmul _ _ t fun i _ => ht _ ((ho B hB).1 i)).trans (le_of_eq ?_)
    rw [Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
/-- The same factor when both play `N (d + L)` episodes. -/
theorem design_ratio_episodes (x : A × Fin T → k → ℝ) {L : ℕ} (hL : (1 + (L + 1) * T) ^ Fintype.card k < 2 ^ (L + 1)) : ∃ o : Finset A → Fin (Fintype.card k + L) → A, (∀ B : Finset A, B.Nonempty → ∀ i, o B i ∈ B) ∧
    ∀ {S m : Type} [MeasurableSpace S] [Fintype m] [DecidableEq m] (G : Setup S (A × Fin T) k m) (hx : ∀ s a, G.φ s a = x a) (cost : A → (m → k → ℝ) → ℝ≥0∞) (_ : ∀ a, Measurable (cost a))
      (N : ℕ) (_ : N ≠ 0) {K : Type} [MeasurableSpace K] (R : Rival A (Fin T → m → ℝ) K) (κ : K) (z : Mem S k m),
      ((path G hx).lists _).ruleLoss (costs cost) (levelRule ((path G hx).lists _) cost o (Nat.clog 2 N)) N z ≤
        4 * (Fintype.card k + L : ℕ) * (Nat.clog 2 N + 1 : ℕ) * ∫⁻ W, R.loss (path G hx).lik cost (N * (Fintype.card k + L)) κ W ∂(model G).postK z := by
  obtain ⟨o, ho, h⟩ := design_ratio x hL
  refine ⟨o, ho, fun {S m} _ _ _ G hx cost hcost N hN {K} _ R κ z => (h G hx cost hcost N hN R κ z).trans (mul_le_mul_right (lintegral_mono fun W => ?_) _)⟩
  exact monotone_nat_of_le_succ (fun n => rival_mono W n κ) (Nat.le_mul_of_pos_right _ (Nat.add_pos_left Fintype.card_pos _))
end Cover

set_option exponentiation.threshold 400 in
/-- `T = 1000`, 16 features: 306 episodes per draw instead of 256,000. -/
example : (1 + (290 + 1) * 1000) ^ 16 < 2 ^ (290 + 1) := by norm_num
example : (1 + (110 + 1) * 1) ^ 16 < 2 ^ (110 + 1) := by norm_num
end Design
end Bamdp
#print axioms Bamdp.Design.design_ratio
#print axioms Bamdp.Design.design_ratio_episodes
#print axioms Bamdp.Design.exists_design
