import BamdpEndless
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Checks on `BamdpEndless`, and on wants taken from the life's own episodes

1. `turned`, `up_to_sign`: the draw itself, not the matrix, being the same in every basis leaves `C⁻¹` only from three numbers on; with two there is another.
2. `weighs_what_never_moved`.
3. The rule `m = C⁻¹ S_e` with chance `~ q e`: `picked_moment`, `never_the_other_side`, `never_picked`, `locked`, `few_picks`.
4. The units of `q`: `units_matter`, `own_units`, `own_units_capped`.
-/
set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
set_option linter.unusedTactic false
set_option linter.unnecessarySeqFocus false
namespace Bamdp.EndlessChecks
open Finset Matrix

section Basis
variable {k : Type*} [Fintype k] [DecidableEq k]

lemma outer_eq {x y : k → ℝ} (h : vecMulVec x x = vecMulVec y y) : x = y ∨ x = -y := by
  have h' : ∀ i j, x i * x j = y i * y j := fun i j => by simpa [vecMulVec_apply] using congrFun (congrFun h i) j
  by_cases h0 : ∀ i, y i = 0
  · left; ext i; have := h' i i; rw [h0 i] at this ⊢; simpa using this
  · push Not at h0
    obtain ⟨i, hi⟩ := h0
    rcases mul_self_eq_mul_self_iff.1 (h' i i) with e | e
    · left; ext j; have := h' i j; rw [e] at this; exact mul_left_cancel₀ hi this
    · right; ext j; have := h' i j; rw [e] at this
      have : y i * (x j + y j) = 0 := by linarith
      have := (mul_eq_zero.1 this).resolve_left hi
      simp only [Pi.neg_apply]; linarith

/-- The draw from a record of one episode `s`, up to its length: the outer product of `A C s` with itself. It reads every change as before when changes are written as `P x`. -/
def SameDraw (A : Matrix k k ℝ → Matrix k k ℝ) : Prop := ∀ (P C : Matrix k k ℝ) (s : k → ℝ), IsUnit P.det →
  vecMulVec (A (P * C * Pᵀ) *ᵥ P *ᵥ s) (A (P * C * Pᵀ) *ᵥ P *ᵥ s) = vecMulVec (P⁻¹ᵀ *ᵥ A C *ᵥ s) (P⁻¹ᵀ *ᵥ A C *ᵥ s)

/-- The mirror across `v`. -/
lemma mirror (v : k → ℝ) (hv : v ⬝ᵥ v ≠ 0) : let U := (1 : Matrix k k ℝ) - (2 / v ⬝ᵥ v) • vecMulVec v v; Uᵀ = U ∧ U * U = 1 := by
  intro U
  constructor
  · simp [U, transpose_vecMulVec]
  · have : vecMulVec v v * vecMulVec v v = (v ⬝ᵥ v) • vecMulVec v v := by
      rw [vecMulVec_mul_vecMulVec]; ext i j; simp [vecMulVec_apply]; ring
    simp only [U, Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, smul_mul_assoc, mul_smul_comm, this, smul_smul]
    have : 2 / v ⬝ᵥ v * v ⬝ᵥ v = 2 := by field_simp
    rw [this]; module

/-- **From three numbers on, the claim holds for the draw, up to the sign**, and it is enough to ask it of records of one episode. -/
theorem up_to_sign (three : 3 ≤ Fintype.card k) (A : Matrix k k ℝ → Matrix k k ℝ) (same : SameDraw A) :
    ∃ c : ℝ, ∀ (P : Matrix k k ℝ) (s : k → ℝ), IsUnit P.det → A (P * Pᵀ) *ᵥ s = c • ((P * Pᵀ)⁻¹ *ᵥ s) ∨ A (P * Pᵀ) *ᵥ s = -(c • ((P * Pᵀ)⁻¹ *ᵥ s)) := by
  -- a direction at right angles to `s` is one that `A 1 s` doesn't have, or all of it
  have key : ∀ s v : k → ℝ, v ⬝ᵥ s = 0 → v ⬝ᵥ v ≠ 0 → v ⬝ᵥ A 1 *ᵥ s = 0 ∨ ∃ t : ℝ, A 1 *ᵥ s = t • v := fun s v h hv => by
    obtain ⟨hT, hU⟩ := mirror v hv
    set U := (1 : Matrix k k ℝ) - (2 / v ⬝ᵥ v) • vecMulVec v v with eU
    have hd : IsUnit U.det := (Matrix.isUnit_iff_isUnit_det U).1 (IsUnit.of_mul_eq_one _ hU)
    have act : ∀ y, U *ᵥ y = y - (2 / v ⬝ᵥ v * (v ⬝ᵥ y)) • v := fun y => by
      rw [eU, sub_mulVec, one_mulVec, smul_mulVec, vecMulVec_mulVec]; ext i; simp; ring
    have hs := same U 1 s hd
    rw [Matrix.mul_one, hT, hU, inv_eq_right_inv hU, hT] at hs
    have us : U *ᵥ s = s := by rw [act, h]; simp
    rw [us] at hs
    rcases outer_eq hs with e | e
    · left
      rw [act] at e
      have : (2 / v ⬝ᵥ v * (v ⬝ᵥ A 1 *ᵥ s)) • v = 0 := by rw [← sub_eq_self (a := A 1 *ᵥ s)]; exact e.symm
      have v0 : v ≠ 0 := fun h0 => hv (by simp [h0])
      have := (smul_eq_zero.1 this).resolve_right v0
      simpa [hv] using this
    · right
      rw [act] at e
      refine ⟨1 / v ⬝ᵥ v * (v ⬝ᵥ A 1 *ᵥ s), ?_⟩
      ext i
      have := congrFun e i
      simp only [Pi.neg_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul] at this ⊢
      have r : 2 / v ⬝ᵥ v = 2 * (1 / v ⬝ᵥ v) := by ring
      rw [r] at this; linarith
  have third : ∀ i j : k, ∃ l, l ≠ i ∧ l ≠ j := fun i j => by
    obtain ⟨l, -, hl⟩ := exists_mem_notMem_of_card_lt_card (s := ({i, j} : Finset k)) (t := univ) (lt_of_le_of_lt card_le_two (by rw [card_univ]; omega))
    simp only [mem_insert, mem_singleton, not_or] at hl; exact ⟨l, hl⟩
  have col : ∀ i j, (A 1 *ᵥ Pi.single j 1) i = A 1 i j := fun i j => by simp
  have off : ∀ i j, i ≠ j → A 1 i j = 0 := fun i j hij => by
    by_contra h0
    obtain ⟨l, hli, hlj⟩ := third i j
    have a := key (Pi.single j 1) (Pi.single i 1) (by simp [hij]) (by simp)
    have b := key (Pi.single j 1) (Pi.single i 1 + Pi.single l 1) (by simp [hij, hlj]) (by simp [add_dotProduct, dotProduct_add, hli, hli.symm])
    simp only [add_dotProduct, single_dotProduct, one_mul, col] at a b
    obtain ⟨t, ht⟩ := a.resolve_left h0
    have al : A 1 l j = 0 := by have := congrFun ht l; rw [col] at this; simpa [hli] using this
    obtain ⟨r, hr⟩ := b.resolve_left (by rw [al, add_zero]; exact h0)
    have r1 : A 1 i j = r := by have := congrFun hr i; rw [col] at this; simpa [hli, hli.symm] using this
    have r2 : A 1 l j = r := by have := congrFun hr l; rw [col] at this; simpa [hli, hli.symm] using this
    exact h0 (by rw [r1, ← r2, al])
  have eq : ∀ i j, A 1 i i = A 1 j j := fun i j => by
    by_cases hij : i = j
    · rw [hij]
    obtain ⟨l, hli, hlj⟩ := third i j
    have cc : ∀ a, (A 1 *ᵥ (Pi.single i 1 + Pi.single j 1)) a = A 1 a i + A 1 a j := fun a => by rw [mulVec_add, Pi.add_apply, col, col]
    have b := key (Pi.single i 1 + Pi.single j 1) (Pi.single i 1 - Pi.single j 1 + Pi.single l 1) (by
        simp [add_dotProduct, sub_dotProduct, hij, Ne.symm hij, hli, hlj, hli.symm, hlj.symm])
      (by simp [add_dotProduct, sub_dotProduct, dotProduct_add, dotProduct_sub, hij, Ne.symm hij, hli, hlj, hli.symm, hlj.symm]; norm_num)
    simp only [add_dotProduct, sub_dotProduct, single_dotProduct, one_mul, cc, off l i hli, off l j hlj, off i j hij, off j i (Ne.symm hij)] at b
    rcases b with b | ⟨t, ht⟩
    · linarith
    · have hl := congrFun ht l
      have hi := congrFun ht i
      have hj := congrFun ht j
      rw [cc] at hl hi hj
      simp [off l i hli, off l j hlj, off i j hij, off j i (Ne.symm hij), hij, Ne.symm hij, hli, hlj, hli.symm, hlj.symm] at hl hi hj
      rw [← hl] at hi hj; simp at hi hj; rw [hi, hj]
  have : Nonempty k := Fintype.card_pos_iff.1 (by omega)
  obtain ⟨o⟩ := this
  have one : A 1 = A 1 o o • (1 : Matrix k k ℝ) := by
    ext i j
    by_cases h : i = j
    · subst h; simp [eq i o]
    · simp [h, off i j h]
  refine ⟨A 1 o o, fun P s hP => ?_⟩
  have h := same P 1 (P⁻¹ *ᵥ s) hP
  rw [Matrix.mul_one, show P *ᵥ P⁻¹ *ᵥ s = s by rw [mulVec_mulVec, mul_nonsing_inv _ hP, one_mulVec], one] at h
  have r : P⁻¹ᵀ *ᵥ (A 1 o o • (1 : Matrix k k ℝ)) *ᵥ P⁻¹ *ᵥ s = A 1 o o • ((P * Pᵀ)⁻¹ *ᵥ s) := by
    rw [smul_mulVec, one_mulVec, mulVec_smul, mulVec_mulVec, Matrix.mul_inv_rev, transpose_nonsing_inv]
  rw [r] at h
  exact outer_eq h

/-- **With two numbers there is another**: turn `s` by a right angle, over the root of `det C`. The draw is the same in every basis, and every want drawn reads the very change it came from as nothing. -/
theorem turned : let A : Matrix (Fin 2) (Fin 2) ℝ → Matrix (Fin 2) (Fin 2) ℝ := fun C => (√|C.det|)⁻¹ • !![0, -1; 1, 0]
    SameDraw A ∧ (∀ C s, (A C *ᵥ s) ⬝ᵥ s = 0) ∧ A 1 ≠ 0 := by
  intro A
  refine ⟨fun P C s hP => ?_, fun C s => ?_, fun h => ?_⟩
  · have d0 : P.det ≠ 0 := hP.ne_zero
    have a0 : |P.det| ≠ 0 := abs_ne_zero.2 d0
    have e : √|(P * C * Pᵀ).det| = |P.det| * √|C.det| := by
      rw [det_mul, det_mul, det_transpose, show P.det * C.det * P.det = P.det ^ 2 * C.det by ring, abs_mul, abs_pow, Real.sqrt_mul (by positivity), Real.sqrt_sq (abs_nonneg _)]
    have t : (!![0, -1; 1, 0] : Matrix (Fin 2) (Fin 2) ℝ) *ᵥ P *ᵥ s = P.det • (P⁻¹ᵀ *ᵥ (!![0, -1; 1, 0] : Matrix (Fin 2) (Fin 2) ℝ) *ᵥ s) := by
      rw [Matrix.inv_def, Ring.inverse_eq_inv', adjugate_fin_two, transpose_smul, smul_mulVec, smul_smul, mul_inv_cancel₀ d0, one_smul]
      ext i; fin_cases i <;> simp [mulVec, dotProduct, Fin.sum_univ_two] <;> ring
    simp only [A]
    rw [e, smul_mulVec, t, smul_mulVec, mulVec_smul, smul_smul]
    ext i j
    simp only [vecMulVec_apply, Pi.smul_apply, smul_eq_mul, mul_inv]
    have q : (|P.det|⁻¹ * P.det) ^ 2 = 1 := by rw [mul_pow, inv_pow, sq_abs]; field_simp
    linear_combination ((√|C.det|)⁻¹ ^ 2 * (P⁻¹ᵀ *ᵥ (!![0, -1; 1, 0] : Matrix (Fin 2) (Fin 2) ℝ) *ᵥ s) i * (P⁻¹ᵀ *ᵥ (!![0, -1; 1, 0] : Matrix (Fin 2) (Fin 2) ℝ) *ᵥ s) j) * q
  · simp [A, smul_mulVec, mulVec, dotProduct, Fin.sum_univ_two]; ring
  · have := congrFun (congrFun h 1) 0; simp [A] at this

/-- **Not of `C` alone**: with the long spread `M` too, `M⁻¹` is the same in every basis as well, and draws most where least was gone. -/
theorem of_both (P M : Matrix k k ℝ) (hP : IsUnit P.det) (hM : IsUnit M.det) : (P * M * Pᵀ)⁻¹ * (P * M * Pᵀ) * (P * M * Pᵀ)⁻¹ = P⁻¹ᵀ * M⁻¹ * P⁻¹ := by
  rw [Endless.every_basis P M M hP, nonsing_inv_mul _ hM, Matrix.one_mul]

/-- **A want weighs a sensor that never went anywhere**: the net change is all in the first, and of `(1, -ρ)` the second has `ρ` of the first's weight. -/
theorem weighs_what_never_moved (ρ : ℝ) : (!![1, ρ; ρ, 1] : Matrix (Fin 2) (Fin 2) ℝ) *ᵥ ![1, -ρ] = (1 - ρ ^ 2) • ![1, 0] := by
  ext i; fin_cases i <;> simp [mulVec, dotProduct, Fin.sum_univ_two] <;> ring
end Basis

section Rule
variable {k J : Type*}

/-- **The second moment**: `m j` to length 1 in any measure `q`, picked with chance `~ q j`, has the second moment of all `m j` over `∑ q`. So any `q` keeps it, and `q` is the length it is brought to 1 in. -/
theorem picked_moment (e : Finset J) (m : J → k → ℝ) (q : J → ℝ) (hq : ∀ j ∈ e, 0 < q j) :
    ∑ j ∈ e, (q j / ∑ i ∈ e, q i) • vecMulVec ((√(q j))⁻¹ • m j) ((√(q j))⁻¹ • m j) = (∑ i ∈ e, q i)⁻¹ • ∑ j ∈ e, vecMulVec (m j) (m j) := by
  rw [smul_sum]
  refine sum_congr rfl fun j hj => ?_
  have h := hq j hj
  have r : (√(q j))⁻¹ * (√(q j))⁻¹ = (q j)⁻¹ := by rw [← mul_inv, Real.mul_self_sqrt h.le]
  ext a b
  simp only [Matrix.smul_apply, vecMulVec_apply, Pi.smul_apply, smul_eq_mul]
  rw [show (√(q j))⁻¹ * m j a * ((√(q j))⁻¹ * m j b) = (√(q j))⁻¹ * (√(q j))⁻¹ * (m j a * m j b) by ring, r]
  field_simp

/-- **Kept for ever.** `side n` is how far episode `n` went to one side. The first `n₀` went the other way; whatever is picked, the body goes to the side it is asked for, and an episode with no want goes where the last ones went. Then the side is never gone and never asked for, whatever it pays. -/
theorem never_the_other_side (side : ℕ → ℝ) (n₀ : ℕ) (first : ∀ n ≤ n₀, side n < 0) (answers : ∀ n, n₀ < n → ∃ e < n, side e < 0 → side n < 0) (n : ℕ) : side n < 0 := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    by_cases h : n ≤ n₀
    · exact first n h
    · obtain ⟨e, he, a⟩ := answers n (by omega); exact a (ih e he)

/-- The chance that an episode of weight `w` isn't picked in the first `n` picks, if the others weigh `W t` at pick `t` as long as it wasn't, is `∏ (1 - w / (w + W t))`. It is at least this. -/
theorem never_picked (x : ℕ → ℝ) (h0 : ∀ t, 0 ≤ x t) (h1 : ∀ t, x t ≤ 1) (n : ℕ) : 1 - ∑ t ∈ range n, x t ≤ ∏ t ∈ range n, (1 - x t) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, prod_range_succ]
    have p0 : 0 ≤ ∏ t ∈ range n, (1 - x t) := prod_nonneg fun t _ => by linarith [h1 t]
    have p1 : ∀ n, ∏ t ∈ range n, (1 - x t) ≤ 1 := fun n => by
      induction n with
      | zero => simp
      | succ n ih' => rw [prod_range_succ]; exact mul_le_one₀ ih' (by linarith [h1 n]) (by linarith [h0 n])
    have p1 := p1 n
    nlinarith [h0 n, h1 n]

/-- **Locked.** If what is practised gets better, so that the others' weight grows like the square of the picks or faster, the episode is never picked again at all, with chance at least `1 - w / B`. -/
theorem locked {w B : ℝ} (hw : 0 ≤ w) (hB : 0 < B) (W : ℕ → ℝ) (grows : ∀ t : ℕ, B * ((t + 1) * (t + 2)) ≤ W t) (n : ℕ) : 1 - w / B ≤ ∏ t ∈ range n, (1 - w / (w + W t)) := by
  have W0 : ∀ t, 0 < W t := fun t => lt_of_lt_of_le (by positivity) (grows t)
  refine le_trans ?_ (never_picked _ (fun t => div_nonneg hw (by linarith [W0 t])) (fun t => (div_le_one (by linarith [W0 t])).2 (by linarith [W0 t])) n)
  have s : ∀ n : ℕ, ∑ t ∈ range n, w / (B * ((t + 1) * (t + 2))) = w / B * (1 - 1 / (n + 1)) := fun n => by
    induction n with
    | zero => simp
    | succ n ih => rw [sum_range_succ, ih]; push_cast; field_simp; ring
  have a : ∑ t ∈ range n, w / (w + W t) ≤ w / B * (1 - 1 / (n + 1)) := by
    rw [← s]; refine sum_le_sum fun t _ => ?_
    gcongr; linarith [grows t]
  have : w / B * (1 - 1 / ((n:ℝ) + 1)) ≤ w / B := mul_le_of_le_one_right (by positivity) (by linarith [show (0:ℝ) ≤ 1 / (n + 1) by positivity])
  linarith

/-- **Few picks.** If each pick of the others adds at least `B`, the episode is picked at most `w / B * (1 + log n)` times in `n`, on average: it is picked again some day, but seldom. -/
theorem few_picks {w B : ℝ} (hw : 0 ≤ w) (hB : 0 < B) (W : ℕ → ℝ) (adds : ∀ t : ℕ, B * (t + 1) ≤ W t) (n : ℕ) : ∑ t ∈ range n, w / (w + W t) ≤ w / B * (1 + Real.log n) := by
  have h : ∀ n : ℕ, ∑ t ∈ range n, 1 / ((t:ℝ) + 1) ≤ 1 + Real.log n := fun n => by
    induction n with
    | zero => simp
    | succ n ih =>
      rcases Nat.eq_zero_or_pos n with rfl | n0
      · simp
      · have n0' : (0:ℝ) < n := by exact_mod_cast n0
        have := Real.one_sub_inv_le_log_of_pos (x := ((n:ℝ) + 1) / n) (by positivity)
        rw [Real.log_div (by positivity) n0'.ne', inv_div] at this
        have e : 1 - (n:ℝ) / (n + 1) = 1 / (n + 1) := by field_simp; ring
        rw [e] at this
        rw [sum_range_succ]; push_cast; linarith
  have a : ∑ t ∈ range n, w / (w + W t) ≤ w / B * ∑ t ∈ range n, 1 / ((t:ℝ) + 1) := by
    rw [mul_sum]
    refine sum_le_sum fun t _ => ?_
    rw [mul_one_div, div_div]
    gcongr; linarith [adds t]
  exact a.trans (by gcongr; exact h n)
end Rule

section Units
/-- **The units choose the episode.** Two sensors whose changes go together by 3/5; one episode went `(1, -1)`, one `(3, 3)`. `m` and `m'` are `C⁻¹ S`. In the critic's units the first is the likelier, `12.5` to `7.03`; in the same record written so that `C` is 1, where `|m|²` is `S · C⁻¹ S`, the second is, `5` to `11.25`. -/
theorem units_matter : let C : Matrix (Fin 2) (Fin 2) ℝ := !![1, 3/5; 3/5, 1]; let S : Fin 2 → ℝ := ![1, -1]; let S' : Fin 2 → ℝ := ![3, 3]; let m : Fin 2 → ℝ := ![5/2, -5/2]; let m' : Fin 2 → ℝ := ![15/8, 15/8]
    C *ᵥ m = S ∧ C *ᵥ m' = S' ∧ m' ⬝ᵥ m' < m ⬝ᵥ m ∧ m ⬝ᵥ S < m' ⬝ᵥ S' := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · ext i; fin_cases i <;> simp [mulVec, dotProduct, Fin.sum_univ_two] <;> norm_num
  · ext i; fin_cases i <;> simp [mulVec, dotProduct, Fin.sum_univ_two] <;> norm_num
  · simp [dotProduct, Fin.sum_univ_two]; norm_num
  · simp [dotProduct, Fin.sum_univ_two]; norm_num

variable {k J : Type*} [Fintype k] [DecidableEq k]

/-- **`S · C⁻¹ S` has no units.** -/
theorem own_units (P C : Matrix k k ℝ) (s : k → ℝ) (hP : IsUnit P.det) : (P *ᵥ s) ⬝ᵥ (P * C * Pᵀ)⁻¹ *ᵥ (P *ᵥ s) = s ⬝ᵥ C⁻¹ *ᵥ s := by
  have hP' : IsUnit Pᵀ.det := by rwa [det_transpose]
  have a : (P * C * Pᵀ)⁻¹ *ᵥ (P *ᵥ s) = Pᵀ⁻¹ *ᵥ C⁻¹ *ᵥ s := by
    rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev, mulVec_mulVec, mulVec_mulVec, Matrix.mul_assoc, Matrix.mul_assoc, nonsing_inv_mul _ hP, Matrix.mul_one]
  rw [a, dotProduct_comm, dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, mul_nonsing_inv _ hP', one_mulVec, dotProduct_comm]

/-- **And it can't be blown up by two sensors that nearly tell the same**: it is at most the episode's length times all acts lived. -/
theorem own_units_capped {e : Finset J} {T : J → ℕ} {x : J → ℕ → k → ℝ} (hC : (Endless.short e T x).PosDef) {j : J} (hj : j ∈ e) :
    let S := ∑ t ∈ range (T j), x j t; S ⬝ᵥ (Endless.short e T x)⁻¹ *ᵥ S ≤ T j * ∑ i ∈ e, (T i : ℝ) := by
  intro S
  set C := Endless.short e T x with eC
  set m := C⁻¹ *ᵥ S with em
  have u : IsUnit C.det := (Matrix.isUnit_iff_isUnit_det C).1 hC.isUnit
  have Cm : C *ᵥ m = S := by rw [em, mulVec_mulVec, mul_nonsing_inv _ u, one_mulVec]
  have q : m ⬝ᵥ C *ᵥ m = m ⬝ᵥ S := by rw [Cm]
  have N0 : (0:ℝ) ≤ ∑ i ∈ e, (T i : ℝ) := sum_nonneg fun _ _ => Nat.cast_nonneg _
  have cs := sum_mul_sq_le_sq_mul_sq (range (T j)) (fun _ => (1:ℝ)) fun t => m ⬝ᵥ x j t
  simp only [one_mul, one_pow, sum_const, card_range, nsmul_eq_mul, mul_one] at cs
  have mS : m ⬝ᵥ S = ∑ t ∈ range (T j), m ⬝ᵥ x j t := dotProduct_sum _ _ _
  have one : ∑ t ∈ range (T j), (m ⬝ᵥ x j t) ^ 2 ≤ (∑ i ∈ e, (T i : ℝ)) * (m ⬝ᵥ S) := by
    rw [← q, eC, Endless.short_form]
    rcases N0.eq_or_lt with h | h
    · have : T j = 0 := by exact_mod_cast (sum_eq_zero_iff_of_nonneg fun i _ => Nat.cast_nonneg (α := ℝ) (T i)).1 h.symm j hj
      rw [this, ← h]; simp
    · rw [mul_div_cancel₀ _ h.ne']
      exact single_le_sum (f := fun i => ∑ t ∈ range (T i), (m ⬝ᵥ x i t) ^ 2) (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) hj
  rw [← mS] at cs
  rw [dotProduct_comm]
  change m ⬝ᵥ S ≤ _
  have t0 : (0:ℝ) ≤ T j := Nat.cast_nonneg _
  by_contra h
  push Not at h
  have p : 0 < m ⬝ᵥ S := lt_of_le_of_lt (by positivity) h
  have := mul_le_mul_of_nonneg_left one t0
  nlinarith
end Units
end Bamdp.EndlessChecks

#print axioms Bamdp.EndlessChecks.up_to_sign
#print axioms Bamdp.EndlessChecks.turned
#print axioms Bamdp.EndlessChecks.of_both
#print axioms Bamdp.EndlessChecks.weighs_what_never_moved
#print axioms Bamdp.EndlessChecks.picked_moment
#print axioms Bamdp.EndlessChecks.never_the_other_side
#print axioms Bamdp.EndlessChecks.never_picked
#print axioms Bamdp.EndlessChecks.locked
#print axioms Bamdp.EndlessChecks.few_picks
#print axioms Bamdp.EndlessChecks.units_matter
#print axioms Bamdp.EndlessChecks.own_units
#print axioms Bamdp.EndlessChecks.own_units_capped
