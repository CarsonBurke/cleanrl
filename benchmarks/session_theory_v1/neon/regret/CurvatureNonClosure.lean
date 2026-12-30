import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Data.Finset.Basic
import Mathlib.Tactic

/-!
Exact first-order curvature correction for moving-center log-evidence and its non-closure
in any fixed finite derivative/moment store, even for 1D linear logistic regression.

1. `third_deriv_chain_decomp`: Exact 3-term chain rule for `-d^3/dθ^3 (y z(θ) - A(z(θ)))`:
   Term (I) `κ3 * g^3` is free from the first tangent `g = z'`; Term (II) `3 W g d` needs
   the second logit derivative `d = z''`; Term (III) `-(y - p) e` needs `e = z'''`.
2. `logistic_curvature_gap_witness`: In 1D linear logistic regression (`d = e = 0`), two
   finite balanced datasets (4 pairs at x = 1 vs 1 pair at x = 2) match gradient, Hessian,
   and 3rd derivative identically at θ = 0, yet satisfy `H_B(θ) < H_A(θ)` for every θ ≠ 0.
3. `no_polynomial_matches_shifted_curvature`: For every finite order M, no polynomial
   `∑_{k ≤ M} c_k x^k` matches `x^2 σ(x)(1 - σ(x))` on ℝ, so no fixed linear map of
   stored Taylor derivatives `E^(0)(0), …, E^(M)(0)` recovers shifted curvature `H(1)`.
-/

namespace CurvatureNonClosure
open Finset

noncomputable section

/-- Exact logistic curvature weight `σ(z) (1 - σ(z)) = e^z / (1 + e^z)^2`. -/
def sigCurv (z : ℝ) : ℝ := Real.exp z / (1 + Real.exp z) ^ 2

lemma sigCurv_pos (z : ℝ) : 0 < sigCurv z := by
  unfold sigCurv
  positivity

lemma sigCurv_neg (z : ℝ) : sigCurv (-z) = sigCurv z := by
  unfold sigCurv
  rw [Real.exp_neg]
  have h1 : 0 < Real.exp z := Real.exp_pos z
  field_simp
  ring

/-- Dataset A: 4 balanced pairs at x = 1; Dataset B: 1 balanced pair at x = 2. -/
def H_A (θ : ℝ) : ℝ := 8 * sigCurv θ
def H_B (θ : ℝ) : ℝ := 8 * sigCurv (2 * θ)

lemma H_A_eq_H_B_at_zero : H_A 0 = 2 ∧ H_B 0 = 2 := by
  unfold H_A H_B sigCurv
  norm_num

/-- Exact polynomial factorization of the curvature gap `H_A(θ) - H_B(θ)`. -/
theorem logistic_curvature_gap_factor (θ : ℝ) :
    H_A θ - H_B θ =
      8 * Real.exp θ * (Real.exp θ - 1) ^ 2 * (Real.exp (2 * θ) + Real.exp θ + 1) /
        ((1 + Real.exp θ) ^ 2 * (1 + Real.exp (2 * θ)) ^ 2) := by
  unfold H_A H_B sigCurv
  have h1 : (1 + Real.exp θ) ^ 2 ≠ 0 := by positivity
  have h2 : (1 + Real.exp (2 * θ)) ^ 2 ≠ 0 := by positivity
  have h2e : Real.exp (2 * θ) = Real.exp θ ^ 2 := by
    rw [two_mul, Real.exp_add, sq]
  rw [h2e]
  field_simp
  ring

/-- Concrete witness: matching gradient (0), Hessian (2), and 3rd derivative (0) at θ = 0,
yet `H_B(θ) < H_A(θ)` strictly for every moved center θ ≠ 0. -/
theorem logistic_curvature_gap_witness (θ : ℝ) (hθ : θ ≠ 0) :
    H_A 0 = H_B 0 ∧ H_B θ < H_A θ := by
  constructor
  · rcases H_A_eq_H_B_at_zero with ⟨ha, hb⟩; linarith
  · have hsub : 0 < H_A θ - H_B θ := by
      rw [logistic_curvature_gap_factor]
      have he : 0 < Real.exp θ := Real.exp_pos θ
      have hne : Real.exp θ ≠ 1 := by
        intro h
        exact hθ (Real.exp_injective (by simpa [Real.exp_zero] using h))
      have hsq : 0 < (Real.exp θ - 1) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
      have hpoly : 0 < Real.exp (2 * θ) + Real.exp θ + 1 := by positivity
      have hden : 0 < (1 + Real.exp θ) ^ 2 * (1 + Real.exp (2 * θ)) ^ 2 := by positivity
      exact div_pos (mul_pos (mul_pos (mul_pos (by norm_num) he) hsq) hpoly) hden
    linarith

/-- Exact 1st, 2nd, and 3rd derivative chain-rule decomposition of `ℓ(θ) = y z(θ) - A(z(θ))`.
Term (I) `κ3 * g^3` is free from `g = z'`; Term (II) `3 W g d` needs `d = z''`;
Term (III) `-(y - p) e` needs `e = z'''`. -/
theorem first_deriv_ell
    (z g A p : ℝ → ℝ) (y θ : ℝ)
    (hz : HasDerivAt z (g θ) θ) (hA : HasDerivAt A (p (z θ)) (z θ)) :
    HasDerivAt (fun t => y * z t - A (z t)) ((y - p (z θ)) * g θ) θ := by
  have h1 : HasDerivAt (fun t => y * z t) (y * g θ) θ := hz.const_mul y
  have h2 : HasDerivAt (fun t => A (z t)) (p (z θ) * g θ) θ := hA.comp θ hz
  convert h1.fun_sub h2 using 1
  ring

theorem second_deriv_ell
    (z g d p W : ℝ → ℝ) (y θ : ℝ)
    (hz : HasDerivAt z (g θ) θ) (hg : HasDerivAt g (d θ) θ)
    (hp : HasDerivAt p (W (z θ)) (z θ)) :
    HasDerivAt (fun t => (y - p (z t)) * g t) ((y - p (z θ)) * d θ - W (z θ) * g θ ^ 2) θ := by
  have hpz : HasDerivAt (fun t => p (z t)) (W (z θ) * g θ) θ := hp.comp θ hz
  have hsub : HasDerivAt (fun t => y - p (z t)) (-(W (z θ) * g θ)) θ := by
    simpa using (hasDerivAt_const θ y).fun_sub hpz
  convert hsub.fun_mul hg using 1
  ring

theorem third_deriv_chain_decomp
    (z g d e p W κ3 : ℝ → ℝ) (y θ0 : ℝ)
    (hz : ∀ θ, HasDerivAt z (g θ) θ)
    (hg : ∀ θ, HasDerivAt g (d θ) θ)
    (hd : HasDerivAt d (e θ0) θ0)
    (hp : ∀ u, HasDerivAt p (W u) u)
    (hW : HasDerivAt W (κ3 (z θ0)) (z θ0)) :
    HasDerivAt
      (fun θ => (y - p (z θ)) * d θ - W (z θ) * g θ ^ 2)
      (- (κ3 (z θ0) * g θ0 ^ 3 + 3 * W (z θ0) * g θ0 * d θ0 - (y - p (z θ0)) * e θ0))
      θ0 := by
  have hpz : HasDerivAt (fun θ => p (z θ)) (W (z θ0) * g θ0) θ0 :=
    (hp (z θ0)).comp θ0 (hz θ0)
  have hWz : HasDerivAt (fun θ => W (z θ)) (κ3 (z θ0) * g θ0) θ0 :=
    hW.comp θ0 (hz θ0)
  have h1 : HasDerivAt (fun θ => (y - p (z θ)) * d θ)
      ((-(W (z θ0) * g θ0)) * d θ0 + (y - p (z θ0)) * e θ0) θ0 := by
    have hsub : HasDerivAt (fun θ => y - p (z θ)) (-(W (z θ0) * g θ0)) θ0 := by
      simpa using (hasDerivAt_const θ0 y).fun_sub hpz
    exact hsub.fun_mul hd
  have hg2 : HasDerivAt (fun θ => g θ ^ 2) (2 * g θ0 * d θ0) θ0 := by
    have := (hg θ0).fun_pow 2
    convert this using 1
    ring
  have h2 : HasDerivAt (fun θ => W (z θ) * g θ ^ 2)
      ((κ3 (z θ0) * g θ0) * g θ0 ^ 2 + W (z θ0) * (2 * g θ0 * d θ0)) θ0 :=
    hWz.fun_mul hg2
  convert h1.fun_sub h2 using 1
  ring

/-- Shifted logistic curvature kernel at θ = 1: `f(x) = x^2 σ(x)(1 - σ(x))`. -/
def shiftedCurv (x : ℝ) : ℝ := x ^ 2 * sigCurv x

lemma exp_ge_half_sq_of_nonneg {x : ℝ} (hx : 0 ≤ x) : x ^ 2 / 2 ≤ Real.exp x := by
  have h := Real.sum_le_exp_of_nonneg hx 3
  simp [Finset.sum_range_succ, Nat.factorial] at h
  linarith

lemma shiftedCurv_nonneg (x : ℝ) : 0 ≤ shiftedCurv x := by
  unfold shiftedCurv
  exact mul_nonneg (sq_nonneg x) (le_of_lt (sigCurv_pos x))

lemma shiftedCurv_le_two (x : ℝ) : shiftedCurv x ≤ 2 := by
  have hnonneg : ∀ t : ℝ, 0 ≤ t → shiftedCurv t ≤ 2 := by
    intro t ht
    unfold shiftedCurv sigCurv
    have he : 0 < Real.exp t := Real.exp_pos t
    have h1 : Real.exp t ^ 2 ≤ (1 + Real.exp t) ^ 2 := by nlinarith
    have h2 : t ^ 2 / 2 ≤ Real.exp t := exp_ge_half_sq_of_nonneg ht
    have hden : 0 < (1 + Real.exp t) ^ 2 := by positivity
    rw [mul_div_assoc', div_le_iff₀ hden]
    nlinarith
  by_cases hx : 0 ≤ x
  · exact hnonneg x hx
  · have hneg : 0 ≤ -x := by linarith
    have heq : shiftedCurv (-x) = shiftedCurv x := by
      unfold shiftedCurv
      rw [neg_sq, sigCurv_neg]
    rw [← heq]
    exact hnonneg (-x) hneg

/-- Any polynomial bounded by 2 on ℝ must have all positive-degree coefficients zero. -/
lemma poly_bounded_const (M : ℕ) (c : Fin (M + 1) → ℝ)
    (hb : ∀ x : ℝ, |∑ k : Fin (M + 1), c k * x ^ (k : ℕ)| ≤ 2) :
    ∀ k : Fin (M + 1), 0 < (k : ℕ) → c k = 0 := by
  by_contra h
  push Not at h
  let S : Finset (Fin (M + 1)) := Finset.univ.filter (fun k => 0 < (k : ℕ) ∧ c k ≠ 0)
  have hSne : S.Nonempty := by
    rcases h with ⟨k, hk0, hck⟩
    exact ⟨k, Finset.mem_filter.mpr ⟨Finset.mem_univ k, hk0, hck⟩⟩
  let m : Fin (M + 1) := S.max' hSne
  have hm_mem : m ∈ S := Finset.max'_mem S hSne
  have hm_pos : 0 < (m : ℕ) := (Finset.mem_filter.mp hm_mem).2.1
  have hcm : c m ≠ 0 := (Finset.mem_filter.mp hm_mem).2.2
  have hcm_pos : 0 < |c m| := abs_pos.mpr hcm
  have hzero_above : ∀ k : Fin (M + 1), (m : ℕ) < (k : ℕ) → c k = 0 := by
    intro k hlt
    by_contra hck
    have hk_mem : k ∈ S := Finset.mem_filter.mpr ⟨Finset.mem_univ k, lt_trans hm_pos hlt, hck⟩
    have hle : k ≤ m := Finset.le_max' S k hk_mem
    exact not_lt_of_ge hle hlt
  let B : ℝ := ∑ k ∈ Finset.univ.filter (fun k : Fin (M + 1) => (k : ℕ) < (m : ℕ)), |c k|
  have hB : 0 ≤ B := Finset.sum_nonneg (fun _ _ => abs_nonneg _)
  let x : ℝ := 1 + (3 + B) / |c m|
  have hx1 : 1 ≤ x := by
    dsimp [x]
    have : 0 ≤ (3 + B) / |c m| := div_nonneg (by linarith) (le_of_lt hcm_pos)
    linarith
  have hxpos : 0 < x := by linarith
  -- Split sum into k = m and k < m (terms with k > m vanish)
  let Lset : Finset (Fin (M + 1)) := Finset.univ.filter (fun k => (k : ℕ) < (m : ℕ))
  have hsplit : ∑ k : Fin (M + 1), c k * x ^ (k : ℕ) =
      c m * x ^ (m : ℕ) + ∑ k ∈ Lset, c k * x ^ (k : ℕ) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ m)]
    congr 1
    symm
    apply Finset.sum_subset
    · intro k hk
      simp only [Lset, Finset.mem_filter, Finset.mem_univ, true_and] at hk
      exact Finset.mem_erase.mpr ⟨fun hkm => ne_of_lt hk (congrArg Fin.val hkm), Finset.mem_univ k⟩
    · intro k hk hnot
      have hne : k ≠ m := (Finset.mem_erase.mp hk).1
      have hnotlt : ¬ (k : ℕ) < (m : ℕ) := by
        intro hlt
        exact hnot (Finset.mem_filter.mpr ⟨Finset.mem_univ k, hlt⟩)
      have hgt : (m : ℕ) < (k : ℕ) := lt_of_le_of_ne (not_lt.mp hnotlt) (Ne.symm (fun hval => hne (Fin.ext hval)))
      rw [hzero_above k hgt, zero_mul]
  -- Bound lower-degree terms by B * x^(m-1)
  have hlow : |∑ k ∈ Lset, c k * x ^ (k : ℕ)| ≤ B * x ^ ((m : ℕ) - 1) := by
    calc |∑ k ∈ Lset, c k * x ^ (k : ℕ)|
        ≤ ∑ k ∈ Lset, |c k * x ^ (k : ℕ)| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ k ∈ Lset, |c k| * x ^ (k : ℕ) := by
          refine Finset.sum_congr rfl (fun k _ => ?_)
          rw [abs_mul, abs_of_nonneg (pow_nonneg (le_of_lt hxpos) _)]
      _ ≤ ∑ k ∈ Lset, |c k| * x ^ ((m : ℕ) - 1) := by
          refine Finset.sum_le_sum (fun k hk => ?_)
          have hklt : (k : ℕ) < (m : ℕ) := (Finset.mem_filter.mp hk).2
          have hkle : (k : ℕ) ≤ (m : ℕ) - 1 := Nat.le_sub_one_of_lt hklt
          exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hx1 hkle) (abs_nonneg _)
      _ = B * x ^ ((m : ℕ) - 1) := by rw [← Finset.sum_mul]
  have hxm : x ^ (m : ℕ) = x * x ^ ((m : ℕ) - 1) := by
    have hsucc : (m : ℕ) = ((m : ℕ) - 1) + 1 := (Nat.sub_add_cancel hm_pos).symm
    conv_lhs => rw [hsucc, pow_succ']
  have hpow1 : 1 ≤ x ^ ((m : ℕ) - 1) := one_le_pow₀ hx1
  have hlead : |c m * x ^ (m : ℕ)| = (|c m| + 3 + B) * x ^ ((m : ℕ) - 1) := by
    rw [abs_mul, abs_of_nonneg (pow_nonneg (le_of_lt hxpos) _), hxm]
    have hxmul : |c m| * x = |c m| + 3 + B := by
      dsimp [x]
      have hne0 : |c m| ≠ 0 := ne_of_gt hcm_pos
      field_simp
      ring
    calc |c m| * (x * x ^ ((m : ℕ) - 1)) = (|c m| * x) * x ^ ((m : ℕ) - 1) := by ring
      _ = (|c m| + 3 + B) * x ^ ((m : ℕ) - 1) := by rw [hxmul]
  have htri : |c m * x ^ (m : ℕ)| - |∑ k ∈ Lset, c k * x ^ (k : ℕ)| ≤
      |∑ k : Fin (M + 1), c k * x ^ (k : ℕ)| := by
    rw [hsplit]
    have h1 := abs_sub_abs_le_abs_sub (c m * x ^ (m : ℕ)) (-(∑ k ∈ Lset, c k * x ^ (k : ℕ)))
    simpa [sub_neg_eq_add, abs_neg] using h1
  have hbx := hb x
  nlinarith

/-- No fixed finite-order polynomial in x matches the shifted logistic curvature `x^2 σ(x)(1-σ(x))`.
Hence no fixed linear map of stored Taylor derivatives `E^(0)(0), …, E^(M)(0)` recovers `H(1)`. -/
theorem no_polynomial_matches_shifted_curvature (M : ℕ) (c : Fin (M + 1) → ℝ) :
    ∃ x : ℝ, ∑ k : Fin (M + 1), c k * x ^ (k : ℕ) ≠ shiftedCurv x := by
  by_contra hall
  push Not at hall
  have hb : ∀ x : ℝ, |∑ k : Fin (M + 1), c k * x ^ (k : ℕ)| ≤ 2 := by
    intro x
    rw [hall x, abs_of_nonneg (shiftedCurv_nonneg x)]
    exact shiftedCurv_le_two x
  have hconst := poly_bounded_const M c hb
  have hval : ∀ x : ℝ, ∑ k : Fin (M + 1), c k * x ^ (k : ℕ) = c ⟨0, Nat.succ_pos M⟩ := by
    intro x
    let z0 : Fin (M + 1) := ⟨0, Nat.succ_pos M⟩
    have hrest : ∑ k ∈ Finset.univ.erase z0, c k * x ^ (k : ℕ) = 0 := by
      refine Finset.sum_eq_zero (fun k hk => ?_)
      have hne : k ≠ z0 := (Finset.mem_erase.mp hk).1
      have hpos : 0 < (k : ℕ) := Nat.pos_of_ne_zero (fun h0 => hne (Fin.ext h0))
      rw [hconst k hpos, zero_mul]
    have hsplit0 : ∑ k : Fin (M + 1), c k * x ^ (k : ℕ) =
        c z0 * x ^ (z0 : ℕ) + ∑ k ∈ Finset.univ.erase z0, c k * x ^ (k : ℕ) :=
      (Finset.add_sum_erase _ _ (Finset.mem_univ z0)).symm
    rw [hsplit0, hrest]
    simp [z0]
  have h0 : shiftedCurv 0 = c ⟨0, Nat.succ_pos M⟩ := by rw [← hall 0, hval 0]
  have h1 : shiftedCurv 1 = c ⟨0, Nat.succ_pos M⟩ := by rw [← hall 1, hval 1]
  have hs0 : shiftedCurv 0 = 0 := by unfold shiftedCurv; norm_num
  have hs1 : 0 < shiftedCurv 1 := by
    unfold shiftedCurv
    have := sigCurv_pos 1
    positivity
  linarith

end
end CurvatureNonClosure

#print axioms CurvatureNonClosure.logistic_curvature_gap_witness
#print axioms CurvatureNonClosure.first_deriv_ell
#print axioms CurvatureNonClosure.second_deriv_ell
#print axioms CurvatureNonClosure.third_deriv_chain_decomp
#print axioms CurvatureNonClosure.no_polynomial_matches_shifted_curvature
