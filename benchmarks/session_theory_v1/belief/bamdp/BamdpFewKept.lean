import BamdpHeldPlan

/-!
# The agent of `HeldPlan` with `m` directions kept

`HeldPlan.chancy` keeps a matrix of `d²` numbers. Here is the same agent with `m d + d + 1`: `m` rows, a mean, and a count of the nats told (and as much again for the memory its plan was made from). It is a KDA memory. The write goes along what is left unknown: inside the kept rows it is the filter's gain, across them the plain write. After a write there is a row too many, and the least is dropped: the rows are turned to right angles and the least one's square taken from each (frequent directions).

* `Keeps`, `Keeps.loss`: what `HeldPlan` asks of ANY memory. A hope never too low, a sum of what it hopes too much at the own acts, a count of new plans, and a stake for where the hope may fail.
* `few_keeps`, `kept`, `kept_near`: this memory meets it. `J = m log (1 + N B / (m v)) + (m + 1) / ((m + 1 - l) v) T`, where `T` is what of the keys of its own acts, squared and summed, lies outside `l ≤ m` directions: the tail of their spectrum if the best are taken (that last by hand). The agent is told neither `T` nor the directions; they are free in the bound. With `J₂ = J / log 2`: `2 √(2 v N far(J) J₂) + 2 N ζ + R J₂ + 2 D (J₂ + 1) + R`.
* `kept_in`: `T = 0` if the keys keep to `m` directions, and always if `m` is all of `d`. Then it has `chancy`'s form with `m` for `d`. Directions may come early or late.
* Why the doubt is never too small: a drop leaves the mean and only takes from what the rows are sure of, so the mean can't look more wrong (`energy_drop`). What a drop costs is width, and that is told again.
* `arms_lose`: `m` rows, `m + 1` arms at right angles, one pays `1`, no chance. The agent is paid `N / (m + 1) + 7 v + 1` at most. One arm is always wholly forgotten, its doubt is as at birth, and the agent goes back to it. `arms_whole`: the same agent with one row more is behind by about `√N log N` only, for `R` up to about `√N`. So what loses is a direction that is dropped and asked for again, more than `m` of them in turn; not that it comes late.
* **So it is this memory, not every memory of so many numbers**: on those arms a count for each would do, `m + 1` numbers.
* `span_needs`: ANY memory from which can be read, for every key, whether it lies in the span of those met needs `2 ^ (d / 2)²` states, `d² / 4` bits. So no small memory has the exact doubt for all keys.

What it does not say.
* **`T` grows with `N` if the spectrum has any tail, and then the bound is linear**: of the order of `√t N`, `t` the part of the squares outside. `arms_lose` shows a linear loss for one flat spectrum. For this agent that is the truth however thin the tail (the reader's `tail_true`, `review/untilwrong/UntilWrongKept.lean`), and it needs neither the wide range nor this way of dropping (`narrow`, `some_doubt`).
* What `d² / 4` bits cost in PAY isn't shown. With the same known acts always on offer and no chance they cost nothing: `d` pays and a clock lose `d R` (the reader's `by_clock`). `span_needs` is about reading off no doubt exactly, and numbers here are real, so "`m d` numbers" is no bound on bits. `LeastMemory.index_needs` says nothing: a sign for each of `d` directions is in the mean, and this memory has the mean.
* `T` is of the keys the agent itself chose, in the mean, and isn't bounded by anything here. It is not the spectrum of a stream given from outside.
* In `arms_lose` the agent is told a range of pay above its whole doubt, `√far(N / v) ≤ lo + R`. With a tight range both hopes are cut to the same top and the choice is open. Only the four properties in `drop_ex` are used of the drop, by all theorems.
* As in `HeldPlan`: moves known, the plan given and not found, pay linear in the keys up to `ζ`; `S B ζ Y N` and the range told; `Wide` assumed or `Near`. The held memory doubles the numbers. A write asks for the turning of `m + 1` rows, which isn't counted.
* **Sizes**, over `R N`, best `v` and `l` (`S = B = Y = 1`, `R = 2`, `τ = 10`, `ζ = 0`, `m = 16`, `N = 10⁶`; `T` put in as the tail times `N`). The trivial bound is `1`.

  | squares along the directions as | `d = 64` | `256` | matrix, `64` | `256` |
  |---|---|---|---|---|
  | `1/i` | 1.7 | 1.8 | 0.67 | 1.3 |
  | `1/i²` (weights `1/i`) | 0.81 | 0.85 | 0.67 | 1.3 |
  | `1/i⁴` | 0.29 | 0.29 | 0.67 | 1.3 |
  | none past 16 | 0.27 | 0.27 | 0.67 | 1.3 |

  At `N = 10⁸`, `d = 256`: 1.6, 0.67, 0.08, 0.04, the matrix 0.33. So for a spectrum like `1/i` the theorem says nothing, and for `1/i²` little; at `d = 64`, `N = 10⁸` it is 0.64 beside the matrix's 0.12. These are upper bounds and don't rank the agents. That 16 directions did nearly as well in the runs (jobs 47896 to 47899: squared error, not pay) isn't explained by it. The arms, over `N`, `m = 1`, `N = 10⁶`, `S = 2`, `Y = 0.1`, `v = 0.5`, `R = 200`: one row loses 0.50 at least, two rows 0.04 at most.

Not new: frequent directions (Liberty 2013), and in linear bandits with a loss that grows with the tail (Kuzborskij, Cella, Cesa-Bianchi 2019, seen in a search summary only). Here it is with known moves, one life and a held plan.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace FewKept
open Ladder LossyMemory Account HeldPlan

/-! ### Dropping the least -/

section Drop
variable {k : Type*} [Fintype k] [DecidableEq k] {m : ℕ} {v : ℝ}

/-- What the rows know, over the prior: `1 + SᵀS / v`. -/
noncomputable def info {j : Type*} [Fintype j] (v : ℝ) (S : Matrix j k ℝ) : Matrix k k ℝ := 1 + v⁻¹ • (Sᵀ * S)

lemma info_form {j : Type*} [Fintype j] (S : Matrix j k ℝ) (x : k → ℝ) : x ⬝ᵥ info v S *ᵥ x = x ⬝ᵥ x + v⁻¹ * (S *ᵥ x ⬝ᵥ S *ᵥ x) := by
  rw [info, add_mulVec, one_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose, transpose_transpose]

lemma info_pos {j : Type*} [Fintype j] (hv : 0 < v) (S : Matrix j k ℝ) : (info v S).PosDef := by
  have h := (Matrix.posSemidef_conjTranspose_mul_self S).smul (inv_nonneg.2 hv.le)
  rw [conjTranspose_eq_transpose_of_trivial] at h
  exact Matrix.PosDef.one.add_posSemidef h

lemma info_det {j : Type*} [Fintype j] [DecidableEq j] (S : Matrix j k ℝ) : (info v S).det = (1 + v⁻¹ • (S * Sᵀ)).det := by
  rw [info, ← Matrix.smul_mul, ← Matrix.mul_smul, det_one_add_mul_comm]

/-- `m + 1` rows made `m`: turned to right angles, and then the length of the least taken from all, squared. -/
lemma drop_ex (T : Matrix (Fin (m + 1)) k ℝ) : ∃ (S : Matrix (Fin m) k ℝ) (δ : ℝ), 0 ≤ δ ∧ (∀ z, S *ᵥ z ⬝ᵥ S *ᵥ z ≤ T *ᵥ z ⬝ᵥ T *ᵥ z) ∧ (∀ z, T *ᵥ z ⬝ᵥ T *ᵥ z ≤ S *ᵥ z ⬝ᵥ S *ᵥ z + δ * (z ⬝ᵥ z)) ∧
    size S + (m + 1) * δ = size T ∧ ∀ v : ℝ, 0 < v → Real.log (info v T).det ≤ Real.log (info v S).det + (m + 1) * δ / v := by
  have hG : (T * Tᵀ).PosSemidef := by simpa using Matrix.posSemidef_self_mul_conjTranspose T
  set U : Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ := (hG.isHermitian.eigenvectorUnitary).1 with hU
  set d := hG.isHermitian.eigenvalues with hd
  have d0 : ∀ i, 0 ≤ d i := hG.eigenvalues_nonneg
  have U1 : U * Uᵀ = 1 := by simpa [star_eq_conjTranspose] using Unitary.coe_mul_star_self hG.isHermitian.eigenvectorUnitary
  have U2 : Uᵀ * U = 1 := by simpa [star_eq_conjTranspose] using Unitary.coe_star_mul_self hG.isHermitian.eigenvectorUnitary
  have hsp : T * Tᵀ = U * diagonal d * Uᵀ := by
    have h := hG.isHermitian.spectral_theorem
    simpa [Unitary.conjStarAlgAut_apply, star_eq_conjTranspose, Function.comp_def] using h
  set V := Uᵀ * T with hV
  have VV : V * Vᵀ = diagonal d := by
    rw [hV, transpose_mul, transpose_transpose, Matrix.mul_assoc, ← Matrix.mul_assoc T, hsp]
    calc _ = (Uᵀ * U) * diagonal d * (Uᵀ * U) := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [U2, Matrix.one_mul, Matrix.mul_one]
  have TV : ∀ z, T *ᵥ z ⬝ᵥ T *ᵥ z = ∑ i, (V i ⬝ᵥ z) ^ 2 := fun z => by
    have h : V *ᵥ z ⬝ᵥ V *ᵥ z = T *ᵥ z ⬝ᵥ T *ᵥ z := by
      rw [hV, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose, transpose_transpose, mulVec_mulVec, U1, one_mulVec]
    rw [← h]; exact sum_congr rfl fun i _ => (sq _).symm
  have Vd : ∀ i j, V i ⬝ᵥ V j = if i = j then d i else 0 := fun i j => by
    have := congrFun (congrFun VV i) j
    rwa [diagonal_apply] at this
  obtain ⟨i₀, -, hi⟩ := exists_min_image univ d univ_nonempty
  set δ := d i₀ with hδ
  have dz : ∀ i, d i = 0 → δ = 0 := fun i h => le_antisymm (h ▸ hi i (mem_univ i)) (d0 i₀)
  have Vz : ∀ i, d i = 0 → V i = 0 := fun i h => dotProduct_self_eq_zero.1 (by rw [Vd, ite_eq_left rfl, h])
  set c : Fin (m + 1) → ℝ := fun i => 1 - δ / d i with hc
  have c0 : ∀ i, 0 ≤ c i := fun i => sub_nonneg.2 (div_le_one_of_le₀ (hi i (mem_univ i)) (d0 i))
  have c1 : ∀ i, c i ≤ 1 := fun i => sub_le_self _ (div_nonneg (d0 i₀) (d0 i))
  have cd : ∀ i, c i * d i = d i - δ := fun i => by
    rcases (d0 i).eq_or_lt with h | h
    · rw [dz i h.symm, ← h]; ring
    · simp only [hc]; field_simp
  set W : Matrix (Fin (m + 1)) k ℝ := diagonal (fun i => √(c i)) * V with hW
  have Wr : ∀ i, W i = √(c i) • V i := fun i => by ext x; simp [hW, diagonal_mul]
  have W0 : W i₀ = 0 := by
    rw [Wr]
    rcases (d0 i₀).eq_or_lt with h | h
    · rw [Vz i₀ h.symm, smul_zero]
    · have : c i₀ = 0 := by simp only [hc, hδ]; rw [div_self h.ne', sub_self]
      rw [this, Real.sqrt_zero, zero_smul]
  set S : Matrix (Fin m) k ℝ := fun j => W (i₀.succAbove j) with hS
  have SW : ∀ F : (k → ℝ) → ℝ, F 0 = 0 → ∑ j, F (S j) = ∑ i, F (W i) := fun F h0 => by rw [Fin.sum_univ_succAbove _ i₀, W0, h0, zero_add]
  have Sz : ∀ z, S *ᵥ z ⬝ᵥ S *ᵥ z = ∑ i, c i * (V i ⬝ᵥ z) ^ 2 := fun z => by
    calc _ = ∑ j, (fun x : k → ℝ => (x ⬝ᵥ z) ^ 2) (S j) := sum_congr rfl fun j _ => (sq _).symm
      _ = _ := by
        refine (SW (fun x : k → ℝ => (x ⬝ᵥ z) ^ 2) (by simp)).trans ?_
        refine sum_congr rfl fun i _ => ?_
        simp only [Wr, smul_dotProduct, smul_eq_mul, mul_pow, Real.sq_sqrt (c0 i)]
  have StS : Sᵀ * S = Wᵀ * W := by
    ext x y
    exact SW (fun r => r x * r y) (by simp)
  have WW : W * Wᵀ = diagonal fun i => d i - δ := by
    ext i j
    have : (W * Wᵀ) i j = W i ⬝ᵥ W j := rfl
    rw [this, Wr, Wr, smul_dotProduct, dotProduct_smul, Vd, diagonal_apply]
    split_ifs with h
    · subst h; rw [smul_eq_mul, smul_eq_mul, ← mul_assoc, Real.mul_self_sqrt (c0 i), cd]
    · simp
  have TtT : Tᵀ * T = Vᵀ * V := by
    rw [hV, transpose_mul, transpose_transpose, Matrix.mul_assoc, ← Matrix.mul_assoc U, U1, Matrix.one_mul]
  refine ⟨S, δ, d0 i₀, fun z => ?_, fun z => ?_, ?_, fun v hv => ?_⟩
  · rw [Sz, TV]; exact sum_le_sum fun i _ => mul_le_of_le_one_left (sq_nonneg _) (c1 i)
  · rw [Sz, TV, ← sub_le_iff_le_add', ← sum_sub_distrib]
    -- Bessel
    set y := ∑ i, (V i ⬝ᵥ z / d i) • V i with hy
    have hyz : y ⬝ᵥ z = ∑ i, (V i ⬝ᵥ z) ^ 2 / d i := by
      rw [hy, sum_dotProduct]; exact sum_congr rfl fun i _ => by rw [smul_dotProduct, smul_eq_mul]; ring
    have hyy : y ⬝ᵥ y = ∑ i, (V i ⬝ᵥ z) ^ 2 / d i := by
      conv_lhs => rw [hy]
      rw [sum_dotProduct]
      refine sum_congr rfl fun i _ => ?_
      rw [smul_dotProduct, dotProduct_sum, sum_eq_single i (fun j _ hj => by rw [dotProduct_smul, Vd, ite_eq_right (Ne.symm hj), smul_zero]) (fun h => absurd (mem_univ i) h), dotProduct_smul, Vd, ite_eq_left rfl, smul_eq_mul, smul_eq_mul]
      rcases (d0 i).eq_or_lt with h | h
      · rw [← h]; simp
      · field_simp
    have h1 := dot_nonneg (z - y)
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm z y, hyz, hyy] at h1
    calc _ = δ * ∑ i, (V i ⬝ᵥ z) ^ 2 / d i := by rw [mul_sum]; exact sum_congr rfl fun i _ => by simp only [hc]; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (d0 i₀)
  · have e1 : size S = ∑ i, (d i - δ) := by
      have := SW (fun x => x ⬝ᵥ x) (by simp)
      rw [size, this]
      exact sum_congr rfl fun i _ => by have := congrFun (congrFun WW i) i; rwa [diagonal_apply_eq] at this
    have e2 : size T = ∑ i, d i := by
      have h1 : (T * Tᵀ).trace = size T := rfl
      have h2 : (Vᵀ * V).trace = (T * Tᵀ).trace := by rw [← TtT, trace_mul_comm]
      rw [← h1, ← h2, trace_mul_comm, VV, trace_diagonal]
    rw [e1, e2, sum_sub_distrib]; simp
  · have e1 : (info v S).det = ∏ i, (1 + v⁻¹ * (d i - δ)) := by
      have : info v S = info v W := by rw [info, info, StS]
      rw [this, info_det, WW, ← diagonal_one, ← diagonal_smul, diagonal_add, det_diagonal]; rfl
    have e2 : (info v T).det = ∏ i, (1 + v⁻¹ * d i) := by
      have : info v T = info v V := by rw [info, info, TtT]
      rw [this, info_det, VV, ← diagonal_one, ← diagonal_smul, diagonal_add, det_diagonal]; rfl
    have hv' : 0 < v⁻¹ := inv_pos.2 hv
    have p1 : ∀ i, 1 ≤ 1 + v⁻¹ * (d i - δ) := fun i => le_add_of_nonneg_right (mul_nonneg hv'.le (sub_nonneg.2 (hi i (mem_univ i))))
    have p2 : ∀ i, 0 < 1 + v⁻¹ * d i := fun i => by have := d0 i; positivity
    rw [e1, e2, Real.log_prod fun i _ => (p2 i).ne', Real.log_prod fun i _ => (zero_lt_one.trans_le (p1 i)).ne']
    have : ∑ i, Real.log (1 + v⁻¹ * d i) ≤ ∑ i : Fin (m + 1), (Real.log (1 + v⁻¹ * (d i - δ)) + δ / v) := sum_le_sum fun i _ => by
      have h1 := zero_lt_one.trans_le (p1 i)
      rw [← sub_le_iff_le_add', ← Real.log_div (p2 i).ne' h1.ne']
      refine (Real.log_le_sub_one_of_pos (div_pos (p2 i) h1)).trans ?_
      rw [div_sub_one h1.ne', show 1 + v⁻¹ * d i - (1 + v⁻¹ * (d i - δ)) = δ / v by ring]
      exact div_le_self (div_nonneg (d0 i₀) hv.le) (p1 i)
    refine this.trans (le_of_eq ?_)
    rw [sum_add_distrib]; simp; ring

/-- The rows after a write. -/
noncomputable def drop (T : Matrix (Fin (m + 1)) k ℝ) : Matrix (Fin m) k ℝ := (drop_ex T).choose
/-- What was taken from each. -/
noncomputable def lost (T : Matrix (Fin (m + 1)) k ℝ) : ℝ := (drop_ex T).choose_spec.choose

lemma drop_spec (T : Matrix (Fin (m + 1)) k ℝ) : 0 ≤ lost T ∧ (∀ z, drop T *ᵥ z ⬝ᵥ drop T *ᵥ z ≤ T *ᵥ z ⬝ᵥ T *ᵥ z) ∧ (∀ z, T *ᵥ z ⬝ᵥ T *ᵥ z ≤ drop T *ᵥ z ⬝ᵥ drop T *ᵥ z + lost T * (z ⬝ᵥ z)) ∧
    size (drop T) + (m + 1) * lost T = size T ∧ ∀ v : ℝ, 0 < v → Real.log (info v T).det ≤ Real.log (info v (drop T)).det + (m + 1) * lost T / v := (drop_ex T).choose_spec.choose_spec

end Drop

section One
variable {k : Type*} [Fintype k] [DecidableEq k] {m : ℕ} {v : ℝ}

/-- What is left unknown by the rows: `1` across them. -/
noncomputable def cov {j : Type*} [Fintype j] (v : ℝ) (S : Matrix j k ℝ) : Matrix k k ℝ := (info v S)⁻¹

lemma cov_pos {j : Type*} [Fintype j] (hv : 0 < v) (S : Matrix j k ℝ) : (cov v S).PosDef := (info_pos hv S).inv

lemma cov_inv {j : Type*} [Fintype j] (hv : 0 < v) (S : Matrix j k ℝ) : (cov v S)⁻¹ = info v S := nonsing_inv_nonsing_inv _ ((info_pos hv S).det_pos.ne'.isUnit)

/-- One key more, before anything is dropped. -/
def more (S : Matrix (Fin m) k ℝ) (f : k → ℝ) : Matrix (Fin (m + 1)) k ℝ := Matrix.of (vecCons f S)

lemma more_sum (S : Matrix (Fin m) k ℝ) (f : k → ℝ) (F : (k → ℝ) → ℝ) : ∑ i, F (more S f i) = F f + ∑ i, F (S i) := by
  rw [Fin.sum_univ_succ]; rfl

lemma more_read (S : Matrix (Fin m) k ℝ) (f z : k → ℝ) : more S f *ᵥ z ⬝ᵥ more S f *ᵥ z = (f ⬝ᵥ z) ^ 2 + S *ᵥ z ⬝ᵥ S *ᵥ z :=
  (more_sum S f fun x => (x ⬝ᵥ z) * (x ⬝ᵥ z)).trans (by rw [sq]; rfl)

lemma more_info (S : Matrix (Fin m) k ℝ) (f : k → ℝ) : info v (more S f) = info v S + v⁻¹ • vecMulVec f f := by
  have : (more S f)ᵀ * more S f = Sᵀ * S + vecMulVec f f := by
    ext x y
    exact (more_sum S f fun r => r x * r y).trans (add_comm _ _)
  rw [info, info, this, smul_add, add_assoc]

lemma step_cov (hv : 0 < v) (S : Matrix (Fin m) k ℝ) (f : k → ℝ) : Belief.stepP v f (cov v S) = cov v (more S f) := by
  have h1 := Belief.stepP_inv (φ := f) hv (cov_pos hv S)
  rw [cov_inv hv, ← more_info] at h1
  rw [show cov v (more S f) = (info v (more S f))⁻¹ from rfl, ← h1]
  rw [nonsing_inv_nonsing_inv _ ((Belief.stepP_posDef hv (cov_pos hv S)).det_pos.ne'.isUnit)]

/-- Who knows less has the greater doubt, everywhere. -/
lemma cov_le {i j : Type*} [Fintype i] [Fintype j] (hv : 0 < v) (S : Matrix i k ℝ) (T : Matrix j k ℝ) (h : ∀ z, S *ᵥ z ⬝ᵥ S *ᵥ z ≤ T *ᵥ z ⬝ᵥ T *ᵥ z) (x : k → ℝ) : x ⬝ᵥ cov v T *ᵥ x ≤ x ⬝ᵥ cov v S *ᵥ x := by
  set y := cov v T *ᵥ x with hy
  set z := cov v S *ᵥ x with hz
  have e1 : info v T *ᵥ y = x := by rw [hy, cov, mulVec_mulVec, mul_nonsing_inv _ ((info_pos hv T).det_pos.ne'.isUnit), one_mulVec]
  have e2 : info v S *ᵥ z = x := by rw [hz, cov, mulVec_mulVec, mul_nonsing_inv _ ((info_pos hv S).det_pos.ne'.isUnit), one_mulVec]
  have h1 := Gaussian.form_nonneg (info_pos hv S) (z - y)
  rw [mulVec_sub, e2, dotProduct_sub, sub_dotProduct, sub_dotProduct] at h1
  have h2 : z ⬝ᵥ info v S *ᵥ y = x ⬝ᵥ y := by rw [Gaussian.symm_form (info_pos hv S), e2, dotProduct_comm]
  have h3 : y ⬝ᵥ info v S *ᵥ y ≤ y ⬝ᵥ info v T *ᵥ y := by
    rw [info_form, info_form]; have := mul_le_mul_of_nonneg_left (h y) (inv_nonneg.2 hv.le); linarith
  rw [e1] at h3
  rw [h2, dotProduct_comm z x, dotProduct_comm y x] at h1
  rw [dotProduct_comm y x] at h3; linarith

/-- What a key tells, in nats. -/
noncomputable def told (v : ℝ) (S : Matrix (Fin m) k ℝ) (f : k → ℝ) : ℝ := Real.log (1 + f ⬝ᵥ cov v S *ᵥ f / v)

lemma told_nonneg (hv : 0 < v) (S : Matrix (Fin m) k ℝ) (f : k → ℝ) : 0 ≤ told v S f :=
  Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (Gaussian.form_nonneg (cov_pos hv S) f) hv.le))

lemma told_det (hv : 0 < v) (S : Matrix (Fin m) k ℝ) (f : k → ℝ) : told v S f = Real.log (info v (more S f)).det - Real.log (info v S).det := by
  have h := Gaussian.logdet_step (φ := f) hv (cov_pos hv S)
  have h1 : Real.log (cov v S).det = -Real.log (info v S).det := by rw [cov, det_nonsing_inv, Ring.inverse_eq_inv, Real.log_inv]
  have h2 : Real.log (cov v (more S f)).det = -Real.log (info v (more S f)).det := by rw [cov, det_nonsing_inv, Ring.inverse_eq_inv, Real.log_inv]
  rw [step_cov hv, h1, h2] at h
  rw [told]; linarith

/-- One write narrows no doubt by more than what its key tells. -/
lemma width_step (hv : 0 < v) (S : Matrix (Fin m) k ℝ) (f x : k → ℝ) : x ⬝ᵥ cov v S *ᵥ x ≤ Real.exp (told v S f) * (x ⬝ᵥ cov v (drop (more S f)) *ᵥ x) := by
  have hP := cov_pos hv S
  have hz := Gaussian.form_nonneg hP f
  have hs : 0 < v + f ⬝ᵥ cov v S *ᵥ f := by linarith
  have h1 := Gaussian.form_sq_le hP f x
  have h2 := cov_le hv _ _ (drop_spec (more S f)).2.1 x
  have h3 : x ⬝ᵥ cov v S *ᵥ x * v ≤ x ⬝ᵥ cov v (more S f) *ᵥ x * (v + f ⬝ᵥ cov v S *ᵥ f) := by
    rw [← step_cov hv, step_form hP, sub_mul, show (v + f ⬝ᵥ cov v S *ᵥ f)⁻¹ * (f ⬝ᵥ cov v S *ᵥ x) ^ 2 * (v + f ⬝ᵥ cov v S *ᵥ f) = (f ⬝ᵥ cov v S *ᵥ x) ^ 2 by field_simp]
    linarith
  rw [told, Real.exp_log (by positivity)]
  refine le_of_mul_le_mul_right (h3.trans ?_) hv
  have := mul_le_mul_of_nonneg_right h2 hs.le
  refine this.trans (le_of_eq ?_)
  field_simp

/-- What is forgotten can't make the mean look more wrong than it is. -/
lemma energy_drop (hv : 0 < v) (S : Matrix (Fin m) k ℝ) (f μ w : k → ℝ) : Belief.energy (cov v (drop (more S f))) μ w ≤ Belief.energy (Belief.stepP v f (cov v S)) μ w := by
  rw [step_cov hv, Belief.energy, Belief.energy, cov_inv hv, cov_inv hv, info_form, info_form]
  have := mul_le_mul_of_nonneg_left ((drop_spec (more S f)).2.1 (w - μ)) (inv_nonneg.2 hv.le); linarith

/-! ### What the drop costs -/
section Rest
variable {j : Type*} [Fintype j] [DecidableEq j]

/-- What of `x` lies outside the directions `U`, squared. -/
def out (U : Matrix j k ℝ) (x : k → ℝ) : ℝ := x ⬝ᵥ x - U *ᵥ x ⬝ᵥ U *ᵥ x

lemma out_nonneg {U : Matrix j k ℝ} (hU : U * Uᵀ = 1) (x : k → ℝ) : 0 ≤ out U x := by
  have h := dot_nonneg (x - Uᵀ *ᵥ (U *ᵥ x))
  have e1 : x ⬝ᵥ Uᵀ *ᵥ (U *ᵥ x) = U *ᵥ x ⬝ᵥ U *ᵥ x := by rw [dotProduct_mulVec, ← mulVec_transpose, transpose_transpose]
  have e2 : Uᵀ *ᵥ (U *ᵥ x) ⬝ᵥ Uᵀ *ᵥ (U *ᵥ x) = U *ᵥ x ⬝ᵥ U *ᵥ x := by
    rw [dotProduct_mulVec, ← mulVec_transpose, transpose_transpose, mulVec_mulVec, hU, one_mulVec]
  rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm (Uᵀ *ᵥ (U *ᵥ x)) x, e1, e2] at h
  rw [out]; linarith

/-- What the rows hold outside `U`. -/
def rest {i : Type*} [Fintype i] (U : Matrix j k ℝ) (S : Matrix i k ℝ) : ℝ := ∑ r, out U (S r)

lemma rest_eq {i : Type*} [Fintype i] (U : Matrix j k ℝ) (S : Matrix i k ℝ) : rest U S = size S - ∑ l, S *ᵥ U l ⬝ᵥ S *ᵥ U l := by
  simp only [rest, out, sum_sub_distrib]
  congr 1
  simp only [dotProduct, mulVec]
  rw [sum_comm]
  exact sum_congr rfl fun l _ => sum_congr rfl fun r _ => by simp only [mul_comm]

lemma rest_drop {U : Matrix j k ℝ} (hU : U * Uᵀ = 1) (T : Matrix (Fin (m + 1)) k ℝ) : rest U (drop T) + (m + 1 - Fintype.card j) * lost T ≤ rest U T := by
  obtain ⟨-, -, h2, h3, -⟩ := drop_spec T
  rw [rest_eq, rest_eq]
  have hu : ∀ l, U l ⬝ᵥ U l = 1 := fun l => by have := congrFun (congrFun hU l) l; rwa [one_apply_eq] at this
  have := sum_le_sum fun (l : j) (_ : l ∈ univ) => h2 (U l)
  simp only [hu, mul_one, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul] at this
  linarith

/-- The most `m` rows can know, with squares `s`. -/
noncomputable def most (m : ℕ) (v s : ℝ) : ℝ := m * Real.log (1 + s / (m * v))

lemma most_mono (hv : 0 < v) {s t : ℝ} (hs : 0 ≤ s) (h : s ≤ t) : most m v s ≤ most m v t :=
  mul_le_mul_of_nonneg_left (Real.log_le_log (by positivity) (by gcongr)) (Nat.cast_nonneg _)

lemma know_le (hv : 0 < v) (S : Matrix (Fin m) k ℝ) : Real.log (info v S).det ≤ most m v (size S) := by
  rcases Nat.eq_zero_or_pos m with rfl | hm
  · rw [info_det]; simp [most]
  · have : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
    have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
    have hp : (1 + v⁻¹ • (S * Sᵀ) : Matrix (Fin m) (Fin m) ℝ).PosDef := by
      have h := (Matrix.posSemidef_self_mul_conjTranspose S).smul (inv_nonneg.2 hv.le)
      rw [conjTranspose_eq_transpose_of_trivial] at h
      exact Matrix.PosDef.one.add_posSemidef h
    have h := Gaussian.logdet_le_trace hp
    have ht : (1 + v⁻¹ • (S * Sᵀ) : Matrix (Fin m) (Fin m) ℝ).trace = m + v⁻¹ * size S := by
      rw [trace_add, trace_smul, trace_one, Fintype.card_fin]; rfl
    rw [ht, Fintype.card_fin] at h
    rw [info_det, most]; refine h.trans (le_of_eq ?_)
    congr 2; field_simp

lemma gap_pos (hj : Fintype.card j ≤ m) : (0 : ℝ) < m + 1 - Fintype.card j := by
  have : (Fintype.card j : ℝ) ≤ m := by exact_mod_cast hj
  linarith

/-- What is still to be told, with `n` keys to come. -/
noncomputable def room (U : Matrix j k ℝ) (v B : ℝ) (n : ℕ) (S : Matrix (Fin m) k ℝ) : ℝ :=
  most m v (size S + n * B) - Real.log (info v S).det + (m + 1) / ((m + 1 - Fintype.card j) * v) * rest U S

lemma room_nonneg {U : Matrix j k ℝ} (hU : U * Uᵀ = 1) (hj : Fintype.card j ≤ m) {B : ℝ} (hB : 0 ≤ B) (hv : 0 < v) (n : ℕ) (S : Matrix (Fin m) k ℝ) : 0 ≤ room U v B n S := by
  have h1 := (know_le hv S).trans (most_mono hv (size_nonneg S) (le_add_of_nonneg_right (mul_nonneg n.cast_nonneg hB)))
  have h2 : (0 : ℝ) < m + 1 - Fintype.card j := gap_pos hj
  have h3 : 0 ≤ rest U S := sum_nonneg fun _ _ => out_nonneg hU _
  have : 0 ≤ (m + 1) / ((m + 1 - Fintype.card j) * v) * rest U S := by positivity
  rw [room]; linarith

/-- **The account of the drop**: what a key tells is paid out of the room, but for its part outside `U`. -/
lemma room_step {U : Matrix j k ℝ} (hU : U * Uᵀ = 1) (hj : Fintype.card j ≤ m) {B : ℝ} (hv : 0 < v) (n : ℕ) (S : Matrix (Fin m) k ℝ) {f : k → ℝ} (hf : f ⬝ᵥ f ≤ B) :
    told v S f + room U v B n (drop (more S f)) ≤ room U v B (n + 1) S + (m + 1) / ((m + 1 - Fintype.card j) * v) * out U f := by
  obtain ⟨h0, -, -, h3, h4⟩ := drop_spec (more S f)
  have hc : (0 : ℝ) < m + 1 - Fintype.card j := gap_pos hj
  have hB : 0 ≤ B := (dot_nonneg f).trans hf
  have e1 : size (more S f) = f ⬝ᵥ f + size S := more_sum S f fun x => x ⬝ᵥ x
  have e2 : rest U (more S f) = out U f + rest U S := more_sum S f (out U)
  have h5 := rest_drop hU (more S f)
  have h6 : most m v (size (drop (more S f)) + n * B) ≤ most m v (size S + (n + 1 : ℕ) * B) := by
    refine most_mono hv (add_nonneg (size_nonneg _) (mul_nonneg n.cast_nonneg hB)) ?_
    have : 0 ≤ (m + 1 : ℝ) * lost (more S f) := by positivity
    push_cast; linarith
  have h7 : (m + 1 : ℝ) * lost (more S f) / v = (m + 1) / ((m + 1 - Fintype.card j) * v) * ((m + 1 - Fintype.card j) * lost (more S f)) := by field_simp
  have h8 := mul_le_mul_of_nonneg_left h5 (by positivity : 0 ≤ (m + 1) / ((m + 1 - Fintype.card j) * v))
  have h9 := h4 v hv
  rw [h7] at h9
  rw [e2] at h8
  rw [told_det hv, room, room]
  linarith
end Rest
end One

variable {G A X O M : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X}

/-! ### What is asked of a memory -/

/-- **What `HeldPlan` asks of a memory.** `F`: what is true of a memory while it is right. Its hope is then never too low (`high`); it hopes too much at its own acts by `own` at most (`near`), which adds up to `T` (`spent`); its plans are made anew `J` times at most (`few`); and `bad`, which no act raises in the mean, is above `1` where `F` fails and `b` at the start. How much is kept, and how, isn't asked. -/
structure Keeps (W : World Q O) (I : Mind G A M) (N : ℕ) (g₀ : G) (μ₀ : M) (F : M → Prop) (own bad : ℕ → G × M × M → ℝ) (T J b : ℝ) : Prop where
  high : ∀ μ, F μ → ∀ g a, W.r g a ≤ I.hope μ g a
  start : F μ₀
  near : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) (n + 1) h → 0 ≤ own n h ∧ (F h.2.2 → I.hope h.2.2 h.1 (agent Q I n h) - W.r h.1 (agent Q I n h) ≤ own n h)
  spent : toll (W.life I) (agent Q I) own N (g₀, μ₀, μ₀) ≤ T
  few : toll (W.life I) (agent Q I) (renew W I) N (g₀, μ₀, μ₀) ≤ J
  nn : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → 0 ≤ bad n h
  fails : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → ¬ F h.2.1 → 1 ≤ bad n h
  fair : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) (n + 1) h → ∑ o, W.p h.1 (agent Q I n h) o * bad n ((W.life I).next h (agent Q I n h) o) ≤ bad (n + 1) h
  seldom : bad N (g₀, μ₀, μ₀) ≤ b

/-- **Any memory that keeps this loses no more than** `T + 2 D (J + 1) + N R b`. -/
theorem Keeps.loss {W : World Q O} {I : Mind G A M} {N : ℕ} {g₀ : G} {μ₀ : M} {F : M → Prop} {own bad : ℕ → G × M × M → ℝ} {T J e D R : ℝ} (K : Keeps W I N g₀ μ₀ F own bad T J e)
    (hD : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → Wide Q N g₀ (I.hope h.2.2) D) (hr : Wide Q N g₀ W.r D) (hR : ∀ g a g' a', W.r g a ≤ W.r g' a' + R)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life I) (agent Q I) N (g₀, μ₀, μ₀) ≤ T + 2 * D * (J + 1) + N * R * e := by
  have hD0 : 0 ≤ D := by have := hr N g₀ g₀ .start .start; linarith
  have hR0 : 0 ≤ R := by have := hR g₀ (Classical.arbitrary A) g₀ (Classical.arbitrary A); linarith
  have h1 := held hD hr hR K.high K.start K.near K.nn K.fails K.fair C σ hx
  have h2 := mul_le_mul_of_nonneg_left K.few (by linarith : 0 ≤ 2 * D)
  have h3 := mul_le_mul_of_nonneg_left K.seldom (by positivity : 0 ≤ N * R)
  have := K.spent
  linarith

/-! ### The memory -/
section Kept
variable {k : Type*} [Fintype k] [DecidableEq k] {m : ℕ} {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B D lo R : ℝ} {N : ℕ} {g₀ : G}

/-- `m` rows, a mean, and how many nats were told: `m d + d + 1` numbers. -/
abbrev Mem (m : ℕ) (k : Type*) := Matrix (Fin m) k ℝ × (k → ℝ) × ℝ

/-- How far off the weights may be, squared, after `L` nats. -/
noncomputable def far (v ζ Y S : ℝ) (N : ℕ) (L : ℝ) : ℝ := S ^ 2 + ((Y + ζ) ^ 2 * L + 4 * Y ^ 2 * Real.log N + 2 * N * ζ ^ 2) / v

/-- **The mind with `m` rows kept.** The write: the filter's gain by the rows' own doubt, then the drop. The hope: the mean and the doubt. A plan is too old when `log 2` nats were told since. -/
noncomputable def few (m : ℕ) (φ : G → A → k → ℝ) (v ζ Y S lo R : ℝ) (N : ℕ) : Mind G A (Mem m k) where
  write μ g a y := (drop (more μ.1 (φ g a)), μ.2.1 + (y - φ g a ⬝ᵥ μ.2.1) • Belief.gain v (cov v μ.1) (φ g a), μ.2.2 + told v μ.1 (φ g a))
  hope μ g a := cut lo R (φ g a ⬝ᵥ μ.2.1 + √(far v ζ Y S N μ.2.2) * √(φ g a ⬝ᵥ cov v μ.1 *ᵥ φ g a) + ζ)
  old ν μ := ν.2.2 + Real.log 2 < μ.2.2

lemma far_mono (hv : 0 < v) {L L' : ℝ} (h : L ≤ L') : far v ζ Y S N L ≤ far v ζ Y S N L' := by
  have := mul_le_mul_of_nonneg_left h (sq_nonneg (Y + ζ))
  have := div_le_div_of_nonneg_right (show (Y + ζ) ^ 2 * L + 4 * Y ^ 2 * Real.log N + 2 * N * ζ ^ 2 ≤ (Y + ζ) ^ 2 * L' + 4 * Y ^ 2 * Real.log N + 2 * N * ζ ^ 2 by linarith) hv.le
  rw [far, far]; linarith

lemma far_nonneg (hv : 0 < v) (hN : 0 < N) {L : ℝ} (h : 0 ≤ L) : 0 ≤ far v ζ Y S N L := by
  have : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  rw [far]; positivity

/-- The stake of `Account`, on a memory that may forget: `E' ≤` is all that is asked of the write. -/
lemma stake_one (hv : 0 < v) (hY : 0 < Y) {p ξ : O → ℝ} (hp : ∀ o, 0 ≤ p o) (h1 : ∑ o, p o = 1) (h0 : ∑ o, p o * ξ o = 0) (hξ : ∀ o, 0 < p o → |ξ o| ≤ Y) {b : ℝ} (hb : |b| ≤ ζ)
    {P : Matrix k k ℝ} (hP : P.PosDef) (f μ : k → ℝ) (E' : O → ℝ) (hE : ∀ o, E' o ≤ Belief.energy (Belief.stepP v f P) (μ + (f ⬝ᵥ w + b + ξ o - f ⬝ᵥ μ) • Belief.gain v P f) w) :
    ∑ o, p o * Real.exp (v / (4 * Y ^ 2) * (E' o - (Y + ζ) ^ 2 / v * Real.log (1 + f ⬝ᵥ P *ᵥ f / v) - 2 * ζ ^ 2 / v)) ≤ Real.exp (v / (4 * Y ^ 2) * Belief.energy P μ w) := by
  set z := f ⬝ᵥ P *ᵥ f with hz
  have hz0 : 0 ≤ z := Gaussian.form_nonneg hP f
  have hs : 0 < v + z := by positivity
  have hζ : 0 ≤ ζ := (abs_nonneg b).trans hb
  set q := f ⬝ᵥ w - f ⬝ᵥ μ with hq
  set c := v / (4 * Y ^ 2) * ((v + z)⁻¹ * (2 * q)) with hc
  have key : ∀ o, 0 < p o → v / (4 * Y ^ 2) * (E' o - (Y + ζ) ^ 2 / v * Real.log (1 + z / v) - 2 * ζ ^ 2 / v) ≤ v / (4 * Y ^ 2) * Belief.energy P μ w + v / (4 * Y ^ 2) * ((v + z)⁻¹ * (-(q ^ 2) / 2)) + -c * ξ o := fun o ho => by
    have h1 := Belief.bayes_step (φ := f) hv hP μ w (f ⬝ᵥ w + b + ξ o)
    have hsp : Belief.spread v P f = v + z := rfl
    rw [hsp] at h1
    rw [show f ⬝ᵥ w + b + ξ o - f ⬝ᵥ w = b + ξ o by ring, show f ⬝ᵥ w + b + ξ o - f ⬝ᵥ μ = q + (b + ξ o) by simp only [hq]; ring] at h1
    have h5 := hE o
    rw [show f ⬝ᵥ w + b + ξ o - f ⬝ᵥ μ = q + (b + ξ o) by simp only [hq]; ring] at h5
    have hg : (b + ξ o) ^ 2 ≤ (Y + ζ) ^ 2 := by
      have h3 := abs_le.1 hb
      have h4 := abs_le.1 (hξ o ho)
      exact sq_le_sq' (by linarith) (by linarith)
    have hlog : z / (v + z) ≤ Real.log (1 + z / v) := by
      have h := Real.one_sub_inv_le_log_of_pos (show 0 < 1 + z / v by positivity)
      rwa [show 1 - (1 + z / v)⁻¹ = z / (v + z) by field_simp; ring] at h
    have a1 : v⁻¹ * (b + ξ o) ^ 2 - (v + z)⁻¹ * (b + ξ o) ^ 2 ≤ (Y + ζ) ^ 2 / v * Real.log (1 + z / v) := by
      rw [show v⁻¹ * (b + ξ o) ^ 2 - (v + z)⁻¹ * (b + ξ o) ^ 2 = (b + ξ o) ^ 2 / v * (z / (v + z)) by field_simp; ring]
      exact mul_le_mul (div_le_div_of_nonneg_right hg hv.le) hlog (by positivity) (by positivity)
    have a2 : (v + z)⁻¹ * (2 * b ^ 2) ≤ 2 * ζ ^ 2 / v := by
      rw [inv_mul_eq_div]
      exact div_le_div₀ (by positivity) (by nlinarith [abs_le.1 hb, sq_abs b, abs_nonneg b]) hv (by linarith)
    have a3 : (v + z)⁻¹ * (-(2 * q * b) - q ^ 2) ≤ (v + z)⁻¹ * (2 * b ^ 2 + -(q ^ 2) / 2) := mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg (q + 2 * b)]) (inv_nonneg.2 hs.le)
    have hE' : E' o - (Y + ζ) ^ 2 / v * Real.log (1 + z / v) - 2 * ζ ^ 2 / v ≤ Belief.energy P μ w + (v + z)⁻¹ * (-(q ^ 2) / 2) - (v + z)⁻¹ * (2 * q) * ξ o := by
      have : (v + z)⁻¹ * (q + (b + ξ o)) ^ 2 = (v + z)⁻¹ * (b + ξ o) ^ 2 - (v + z)⁻¹ * (-(2 * q * b) - q ^ 2) + (v + z)⁻¹ * (2 * q) * ξ o := by ring
      rw [this] at h1
      rw [mul_add] at a3
      linarith
    refine (mul_le_mul_of_nonneg_left hE' (by positivity : 0 ≤ v / (4 * Y ^ 2))).trans (le_of_eq ?_)
    rw [hc]; ring
  have h2 := tame hp h1 h0 hY hξ (-c)
  calc _ ≤ ∑ o, Real.exp (v / (4 * Y ^ 2) * Belief.energy P μ w + v / (4 * Y ^ 2) * ((v + z)⁻¹ * (-(q ^ 2) / 2))) * (p o * Real.exp (-c * ξ o)) := sum_le_sum fun o _ => by
        rcases (hp o).eq_or_lt with e | e
        · rw [← e]; simp
        · rw [mul_left_comm, ← Real.exp_add]; exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (key o e)) e.le
    _ ≤ Real.exp (v / (4 * Y ^ 2) * Belief.energy P μ w + v / (4 * Y ^ 2) * ((v + z)⁻¹ * (-(q ^ 2) / 2))) * Real.exp ((-c * Y) ^ 2 / 2) := by rw [← mul_sum]; exact mul_le_mul_of_nonneg_left h2 (Real.exp_pos _).le
    _ ≤ _ := by
        rw [← Real.exp_add]
        refine Real.exp_le_exp.2 ?_
        have e : (-c * Y) ^ 2 / 2 = v / (4 * Y ^ 2) * ((v + z)⁻¹ * (q ^ 2 / 2)) * (v / (v + z)) := by rw [hc]; field_simp; ring
        have h2 : v / (v + z) ≤ 1 := (div_le_one hs).2 (by linarith)
        have h3 : 0 ≤ v / (4 * Y ^ 2) * ((v + z)⁻¹ * (q ^ 2 / 2)) := by positivity
        rw [e]
        have := mul_le_of_le_one_right h3 h2
        have e2 : v / (4 * Y ^ 2) * ((v + z)⁻¹ * (-(q ^ 2) / 2)) = -(v / (4 * Y ^ 2) * ((v + z)⁻¹ * (q ^ 2 / 2))) := by ring
        rw [e2]; linarith

/-- The start: nothing known. -/
def bare (m : ℕ) (k : Type*) : Mem m k := (0, 0, 0)

/-- The held memory lags by `log 2` nats at most, and so its widths are at most twice too large, squared. -/
lemma few_inv (hv : 0 < v) {n h} (hh : Some (W.life (few m φ v ζ Y S lo R N)) N (g₀, bare m k, bare m k) n h) :
    0 ≤ h.2.2.2.2 ∧ h.2.2.2.2 ≤ h.2.1.2.2 ∧ h.2.1.2.2 ≤ h.2.2.2.2 + Real.log 2 ∧ ∀ x, x ⬝ᵥ cov v h.2.2.1 *ᵥ x ≤ Real.exp (h.2.1.2.2 - h.2.2.2.2) * (x ⬝ᵥ cov v h.2.1.1 *ᵥ x) := by
  classical
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  induction hh with
  | start => exact ⟨le_rfl, le_rfl, by simp [bare, hl2.le], fun x => by simp⟩
  | next _ _ hp ih =>
    rename_i n h a o _ _
    obtain ⟨i1, i2, i3, i4⟩ := ih
    set I := few m φ v ζ Y S lo R N with hI
    set f := φ h.1 a
    have ht := told_nonneg hv h.2.1.1 f
    set μ' := I.write h.2.1 h.1 a (W.pay h.1 a o) with hμ
    have e1 : ((W.life I).next h a o).2.1 = μ' := rfl
    have e3 : μ'.2.2 = h.2.1.2.2 + told v h.2.1.1 f := rfl
    by_cases ho : I.old h.2.2 μ'
    · have e2 : ((W.life I).next h a o).2.2 = μ' := ite_eq_left ho
      rw [e2, e1]
      exact ⟨by linarith, le_rfl, by linarith, fun x => by simp⟩
    · have e2 : ((W.life I).next h a o).2.2 = h.2.2 := ite_eq_right ho
      rw [e2, e1]
      refine ⟨i1, by linarith, not_lt.1 ho, fun x => (i4 x).trans ?_⟩
      have h1 := mul_le_mul_of_nonneg_left (width_step hv h.2.1.1 f x) (Real.exp_pos (h.2.1.2.2 - h.2.2.2.2)).le
      rw [← mul_assoc, ← Real.exp_add] at h1
      rwa [e3, show h.2.1.2.2 + told v h.2.1.1 f - h.2.2.2.2 = h.2.1.2.2 - h.2.2.2.2 + told v h.2.1.1 f by ring]

/-- `x ≤ √(p q)` if it is no more than any weighted mean of `p` and `q`. -/
lemma mean_root {x p q : ℝ} (hx : 0 ≤ x) (hp : 0 ≤ p) (hq : 0 ≤ q) (h : ∀ l, 0 < l → x ≤ (l * p + q / l) / 2) : x ≤ √(p * q) := by
  refine Real.le_sqrt_of_sq_le ?_
  have : ∀ l : ℝ, 0 ≤ p * (l * l) + -2 * x * l + q := fun l => by
    rcases le_or_gt l 0 with hl | hl
    · have := mul_nonneg hp (mul_self_nonneg l)
      have := mul_nonneg hx (neg_nonneg.2 hl)
      linarith
    · have h1 := mul_le_mul_of_nonneg_right (h l hl) hl.le
      have : (l * p + q / l) / 2 * l = (p * (l * l) + q) / 2 := by field_simp
      linarith
  have h1 := discrim_le_zero this
  rw [discrim] at h1; linarith

section Count
variable {j : Type*} [Fintype j] [DecidableEq j] {U : Matrix j k ℝ}

/-- What the own acts tell, and what of their keys lies outside `U`. -/
noncomputable def tells (I : Mind G A (Mem m k)) (Q : Map G A X) (φ : G → A → k → ℝ) (v : ℝ) (n : ℕ) (h : G × Mem m k × Mem m k) : ℝ := told v h.2.1.1 (φ h.1 (agent Q I n h))
noncomputable def strays (I : Mind G A (Mem m k)) (Q : Map G A X) (φ : G → A → k → ℝ) (U : Matrix j k ℝ) (n : ℕ) (h : G × Mem m k × Mem m k) : ℝ := out U (φ h.1 (agent Q I n h))

lemma tells_le (hU : U * Uᵀ = 1) (hj : Fintype.card j ≤ m) (hv : 0 < v) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B) (hB0 : 0 ≤ B) {I : Mind G A (Mem m k)} (hI : I = few m φ v ζ Y S lo R N) : ∀ n h,
    toll (W.life I) (agent Q I) (tells I Q φ v) n h ≤ room U v B n h.2.1.1 + (m + 1) / ((m + 1 - Fintype.card j) * v) * toll (W.life I) (agent Q I) (strays I Q φ U) n h
  | 0, h => by have := room_nonneg hU hj hB0 hv 0 h.2.1.1; simpa [toll] using this
  | n + 1, h => by
    have h1 := room_step hU hj hv n h.2.1.1 (hB h.1 (agent Q I n h))
    set c := (m + 1) / ((m + 1 - Fintype.card j) * v)
    have h2 : ∑ o, (W.life I).p h (agent Q I n h) o * toll (W.life I) (agent Q I) (tells I Q φ v) n ((W.life I).next h (agent Q I n h) o) ≤
        ∑ o, (W.life I).p h (agent Q I n h) o * (room U v B n (drop (more h.2.1.1 (φ h.1 (agent Q I n h)))) + c * toll (W.life I) (agent Q I) (strays I Q φ U) n ((W.life I).next h (agent Q I n h) o)) := sum_le_sum fun o _ => by
      refine mul_le_mul_of_nonneg_left ?_ ((W.life I).nn _ _ _)
      have := tells_le hU hj hv hB hB0 hI n ((W.life I).next h (agent Q I n h) o)
      have e : ((W.life I).next h (agent Q I n h) o).2.1.1 = drop (more h.2.1.1 (φ h.1 (agent Q I n h))) := by subst hI; rfl
      rwa [e] at this
    simp only [mul_add, sum_add_distrib, one_mean] at h2
    have e : ∑ o, (W.life I).p h (agent Q I n h) o * (c * toll (W.life I) (agent Q I) (strays I Q φ U) n ((W.life I).next h (agent Q I n h) o)) = c * ∑ o, (W.life I).p h (agent Q I n h) o * toll (W.life I) (agent Q I) (strays I Q φ U) n ((W.life I).next h (agent Q I n h) o) := by
      rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
    rw [e] at h2
    rw [toll, toll, mul_add]
    have e3 : tells I Q φ v n h = told v h.2.1.1 (φ h.1 (agent Q I n h)) := rfl
    have e4 : strays I Q φ U n h = out U (φ h.1 (agent Q I n h)) := rfl
    rw [e3, e4]; push_cast at h1; linarith

lemma tells_nonneg (hv : 0 < v) {I : Mind G A (Mem m k)} : ∀ n h, 0 ≤ toll (W.life I) (agent Q I) (tells I Q φ v) n h
  | 0, _ => le_rfl
  | n + 1, h => add_nonneg (told_nonneg hv _ _) (sum_nonneg fun o _ => mul_nonneg ((W.life I).nn _ _ _) (tells_nonneg hv n _))

/-- The nats on the count, added up over a life. -/
lemma count_le (hv : 0 < v) {I : Mind G A (Mem m k)} (hI : I = few m φ v ζ Y S lo R N) : ∀ n h, toll (W.life I) (agent Q I) (fun _ h => h.2.1.2.2) n h ≤ n * (h.2.1.2.2 + toll (W.life I) (agent Q I) (tells I Q φ v) n h)
  | 0, h => by simp [toll]
  | n + 1, h => by
    have h2 : ∑ o, (W.life I).p h (agent Q I n h) o * toll (W.life I) (agent Q I) (fun _ h => h.2.1.2.2) n ((W.life I).next h (agent Q I n h) o) ≤
        ∑ o, (W.life I).p h (agent Q I n h) o * (n * (h.2.1.2.2 + tells I Q φ v n h) + n * toll (W.life I) (agent Q I) (tells I Q φ v) n ((W.life I).next h (agent Q I n h) o)) := sum_le_sum fun o _ => by
      refine mul_le_mul_of_nonneg_left ?_ ((W.life I).nn _ _ _)
      have := count_le hv hI n ((W.life I).next h (agent Q I n h) o)
      have e : ((W.life I).next h (agent Q I n h) o).2.1.2.2 = h.2.1.2.2 + tells I Q φ v n h := by subst hI; rfl
      rw [e] at this; linarith
    simp only [mul_add, sum_add_distrib, one_mean] at h2
    have e : ∑ o, (W.life I).p h (agent Q I n h) o * (n * toll (W.life I) (agent Q I) (tells I Q φ v) n ((W.life I).next h (agent Q I n h) o)) = n * ∑ o, (W.life I).p h (agent Q I n h) o * toll (W.life I) (agent Q I) (tells I Q φ v) n ((W.life I).next h (agent Q I n h) o) := by
      rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
    rw [e] at h2
    have h3 := tells_nonneg (Q := Q) (W := W) (φ := φ) (I := I) hv (n + 1) h
    rw [toll] at h3 ⊢; rw [toll]; push_cast; linarith

/-- A plan is made anew only when `log 2` nats were told since the last. -/
lemma renew_le (hv : 0 < v) {I : Mind G A (Mem m k)} (hI : I = few m φ v ζ Y S lo R N) : ∀ n h, h.2.2.2.2 ≤ h.2.1.2.2 → toll (W.life I) (agent Q I) (fun n h => Real.log 2 * renew W I n h) n h ≤ toll (W.life I) (agent Q I) (tells I Q φ v) n h + (h.2.1.2.2 - h.2.2.2.2)
  | 0, h, hh => by simpa [toll] using hh
  | n + 1, h, hh => by
    have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
    set a := agent Q I n h with ha
    have ht : 0 ≤ tells I Q φ v n h := told_nonneg hv _ _
    have h2 : Real.log 2 * renew W I n h + ∑ o, (W.life I).p h a o * toll (W.life I) (agent Q I) (fun n h => Real.log 2 * renew W I n h) n ((W.life I).next h a o) ≤
        ∑ o, (W.life I).p h a o * (toll (W.life I) (agent Q I) (tells I Q φ v) n ((W.life I).next h a o) + (h.2.1.2.2 + tells I Q φ v n h - h.2.2.2.2)) := by
      rw [renew, mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun o _ => ?_
      change Real.log 2 * (W.p h.1 a o * _) + W.p h.1 a o * _ ≤ W.p h.1 a o * _
      rw [mul_left_comm, ← mul_add]
      refine mul_le_mul_of_nonneg_left ?_ (W.nn _ _ _)
      set μ' := I.write h.2.1 h.1 a (W.pay h.1 a o) with hμ
      have e1 : ((W.life I).next h a o).2.1 = μ' := rfl
      have e : μ'.2.2 = h.2.1.2.2 + tells I Q φ v n h := by subst hI; rfl
      by_cases ho : I.old h.2.2 μ'
      · have e2 : ((W.life I).next h a o).2.2 = μ' := ite_eq_left ho
        have h3 := renew_le hv hI n ((W.life I).next h a o) (by rw [e2, e1])
        rw [e2, e1] at h3
        have h4 : h.2.2.2.2 + Real.log 2 < μ'.2.2 := by subst hI; exact ho
        rw [ite_eq_left ho]; linarith
      · have e2 : ((W.life I).next h a o).2.2 = h.2.2 := ite_eq_right ho
        have h3 := renew_le hv hI n ((W.life I).next h a o) (by rw [e2, e1]; linarith)
        rw [e2, e1] at h3
        rw [ite_eq_right ho]; linarith
    simp only [mul_add, sum_add_distrib, one_mean] at h2
    rw [toll, toll, ← ha]; linarith
end Count

end Kept

section Kept
variable {k : Type*} [Fintype k] [DecidableEq k] {m : ℕ} {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B D lo R : ℝ} {N : ℕ} {g₀ : G}

/-- The nats a life can be told: what `m` rows can hold, and `T`, what of its own keys lies outside `l` directions. -/
noncomputable def nats (m l : ℕ) (v B T : ℝ) (N : ℕ) : ℝ := most m v (N * B) + (m + 1) / ((m + 1 - l) * v) * T

variable {j : Type*} [Fintype j] [DecidableEq j] {U : Matrix j k ℝ}

/-- **It keeps what is asked.** `U`: any `l ≤ m` directions, `T`: what of its own keys lies outside them. -/
theorem few_keeps (hv : 0 < v) (hY : 0 < Y) (hN : 0 < N) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (hU : U * Uᵀ = 1) (hj : Fintype.card j ≤ m) {T J : ℝ}
    (hT : toll (W.life (few m φ v ζ Y S lo R N)) (agent Q (few m φ v ζ Y S lo R N)) (strays (few m φ v ζ Y S lo R N) Q φ U) N (g₀, bare m k, bare m k) ≤ T) (hJ : J = nats m (Fintype.card j) v B T N) :
    Keeps W (few m φ v ζ Y S lo R N) N g₀ (bare m k) (fun μ => Belief.energy (cov v μ.1) μ.2.1 w ≤ far v ζ Y S N μ.2.2)
      (fun n h => R / Real.log 2 * tells (few m φ v ζ Y S lo R N) Q φ v n h + 2 * √(2 * v / Real.log 2) * √(far v ζ Y S N h.2.1.2.2 * tells (few m φ v ζ Y S lo R N) Q φ v n h) + 2 * ζ)
      (fun n h => 1 / N * Real.exp (v / (4 * Y ^ 2) * (Belief.energy (cov v h.2.1.1) h.2.1.2.1 w - S ^ 2 - (Y + ζ) ^ 2 / v * h.2.1.2.2 - 2 * ζ ^ 2 / v * ((N : ℝ) - n))))
      (R * (J / Real.log 2) + 2 * √(2 * v * N * far v ζ Y S N J * (J / Real.log 2)) + 2 * N * ζ) (J / Real.log 2) (1 / N) := by
  classical
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have hR0 : 0 ≤ R := by have := hlo g₀ (Classical.arbitrary A); have := hhi g₀ (Classical.arbitrary A); linarith
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  have hB0 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  set I := few m φ v ζ Y S lo R N with hI
  set π := agent Q I with hπ
  have ht0 : ∀ n h, 0 ≤ tells I Q φ v n h := fun n h => told_nonneg hv _ _
  have hz : info v (0 : Matrix (Fin m) k ℝ) = 1 := by simp [info]
  have hz' : cov v (0 : Matrix (Fin m) k ℝ) = 1 := by rw [cov, hz, inv_one]
  have hall : toll (W.life I) π (tells I Q φ v) N (g₀, bare m k, bare m k) ≤ J := by
    have h1 := tells_le (W := W) (Q := Q) hU hj hv hB hB0 hI N (g₀, bare m k, bare m k)
    have h2 := mul_le_mul_of_nonneg_left hT (by have := gap_pos hj; positivity : (0 : ℝ) ≤ (m + 1) / ((m + 1 - Fintype.card j) * v))
    have h3 : room U v B N (bare m k).1 = most m v (N * B) := by
      rw [show (bare m k).1 = 0 from rfl, room, hz, det_one, Real.log_one]
      have e1 : size (0 : Matrix (Fin m) k ℝ) = 0 := sum_eq_zero fun _ _ => zero_dotProduct (0 : k → ℝ)
      have e2 : rest U (0 : Matrix (Fin m) k ℝ) = 0 := sum_eq_zero fun _ _ => show out U (0 : k → ℝ) = 0 by simp [out]
      rw [e1, e2]; simp
    rw [hJ, nats, ← h3]; linarith
  have hJ0 : 0 ≤ J := (tells_nonneg hv _ _).trans hall
  have two : ∀ μ : Mem m k, Belief.energy (cov v μ.1) μ.2.1 w ≤ far v ζ Y S N μ.2.2 → ∀ g a, |φ g a ⬝ᵥ (μ.2.1 - w)| ≤ √(far v ζ Y S N μ.2.2) * √(φ g a ⬝ᵥ cov v μ.1 *ᵥ φ g a) := fun μ hμ g a =>
    (LifeList.off_le (cov_pos hv _) _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hμ) (Real.sqrt_nonneg _))
  refine ⟨fun μ hμ g a => ?_, ?_, fun n h hh => ⟨?_, fun hF => ?_⟩, ?_, ?_, fun n h _ => by positivity, fun n h hh hn => ?_, fun n h hh => ?_, ?_⟩
  · have h1 := (abs_le.1 (two μ hμ g a)).1
    have h2 := (abs_le.1 (hr' g a)).2
    rw [dotProduct_sub] at h1; exact le_cut (hhi g a) (by linarith)
  · have h1 : S ^ 2 ≤ far v ζ Y S N 0 := by rw [far]; exact le_add_of_nonneg_right (by positivity)
    change Belief.energy (cov v (0 : Matrix (Fin m) k ℝ)) 0 w ≤ far v ζ Y S N 0
    rw [hz']; simp only [Belief.energy, inv_one, one_mulVec, sub_zero]; exact hS.trans h1
  · have := ht0 n h; positivity
  · -- the own act
    obtain ⟨i1, i2, i3, i4⟩ := few_inv hv hh
    set f := φ h.1 (π n h) with hf
    set l := tells I Q φ v n h with hl
    have hl0 := ht0 n h
    rw [← hl] at hl0
    set z := f ⬝ᵥ cov v h.2.1.1 *ᵥ f with hzd
    have hz0 : 0 ≤ z := Gaussian.form_nonneg (cov_pos hv _) f
    have hlz : l = Real.log (1 + z / v) := rfl
    have hE0 := far_nonneg (v := v) (ζ := ζ) (Y := Y) (S := S) hv hN (i1.trans i2)
    rcases le_or_gt z v with hzv | hzv
    · -- `z ≤ v l / log 2`: the logarithm is above its chord
      have hch : z ≤ v * l / Real.log 2 := by
        have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (Set.mem_Ioi.2 one_pos) (Set.mem_Ioi.2 two_pos) (sub_nonneg.2 ((div_le_one hv).2 hzv)) (div_nonneg hz0 hv.le) (by ring)
        simp only [smul_eq_mul, Real.log_one, mul_zero, zero_add] at h1
        rw [show (1 - z / v) * 1 + z / v * 2 = 1 + z / v by ring, ← hlz] at h1
        rw [le_div_iff₀ hl2]
        calc z * Real.log 2 = v * (z / v * Real.log 2) := by field_simp
          _ ≤ _ := mul_le_mul_of_nonneg_left h1 hv.le
      have h1 := (abs_le.1 (two _ hF h.1 (π n h))).2
      have h2 := (abs_le.1 (hr' h.1 (π n h))).1
      have h3 : √(far v ζ Y S N h.2.2.2.2) * √(f ⬝ᵥ cov v h.2.2.1 *ᵥ f) ≤ √(2 * v / Real.log 2) * √(far v ζ Y S N h.2.1.2.2 * l) := by
        rw [← Real.sqrt_mul (far_nonneg hv hN i1), ← Real.sqrt_mul (by positivity)]
        refine Real.sqrt_le_sqrt ?_
        have h4 : Real.exp (h.2.1.2.2 - h.2.2.2.2) ≤ 2 := by
          rw [← Real.exp_log two_pos]; exact Real.exp_le_exp.2 (by linarith)
        have h5 : f ⬝ᵥ cov v h.2.2.1 *ᵥ f ≤ 2 * (v * l / Real.log 2) := (i4 f).trans (mul_le_mul h4 hch hz0 zero_le_two)
        calc _ ≤ far v ζ Y S N h.2.1.2.2 * (2 * (v * l / Real.log 2)) := mul_le_mul (far_mono hv i2) h5 (Gaussian.form_nonneg (cov_pos hv _) f) hE0
          _ = _ := by ring
      rw [dotProduct_sub] at h1
      have h6 : 0 ≤ R / Real.log 2 * l := by positivity
      exact cut_sub (hlo _ _) (by linarith) (by positivity)
    · have h1 : Real.log 2 ≤ l := Real.log_le_log two_pos (by have := (one_lt_div hv).2 hzv; linarith)
      have h2 : R ≤ R / Real.log 2 * l := by
        rw [div_mul_eq_mul_div, le_div_iff₀ hl2]; exact mul_le_mul_of_nonneg_left h1 hR0
      have h3 : I.hope h.2.2 h.1 (π n h) ≤ lo + R := cut_top hR0 _
      have := hlo h.1 (π n h)
      have : 0 ≤ 2 * √(2 * v / Real.log 2) * √(far v ζ Y S N h.2.1.2.2 * l) := by positivity
      linarith
  · -- the sum of the doubts
    have hP0 : 0 ≤ N * far v ζ Y S N J := mul_nonneg hN'.le (far_nonneg hv hN hJ0)
    have h1 : toll (W.life I) π (fun n h => √(far v ζ Y S N h.2.1.2.2 * tells I Q φ v n h)) N (g₀, bare m k, bare m k) ≤ √(N * far v ζ Y S N J * J) := by
      refine mean_root (toll_nonneg (N := N) (h₀ := (g₀, bare m k, bare m k)) (fun _ _ _ => Real.sqrt_nonneg _) _ _ .start) hP0 hJ0 fun l hl => ?_
      have h2 := toll_le (L := W.life I) (π := π) (N := N) (h₀ := (g₀, bare m k, bare m k)) (e := fun n h => √(far v ζ Y S N h.2.1.2.2 * tells I Q φ v n h)) (e' := fun n h => l / 2 * (far v ζ Y S N 0 + (Y + ζ) ^ 2 / v * h.2.1.2.2) + 1 / (2 * l) * tells I Q φ v n h) (fun n h hh => by
        have e : far v ζ Y S N 0 + (Y + ζ) ^ 2 / v * h.2.1.2.2 = far v ζ Y S N h.2.1.2.2 := by rw [far, far]; ring
        rw [e]
        have hE := far_nonneg (v := v) (ζ := ζ) (Y := Y) (S := S) hv hN ((few_inv hv (some_way hh)).1.trans (few_inv hv (some_way hh)).2.1)
        have ht := ht0 n h
        rw [Real.sqrt_mul hE]
        set x := far v ζ Y S N h.2.1.2.2
        set y := tells I Q φ v n h
        have h3 : 0 ≤ (l * √x - √y) ^ 2 / (2 * l) := by positivity
        have h4 : (l * √x - √y) ^ 2 / (2 * l) = l / 2 * √x ^ 2 + 1 / (2 * l) * √y ^ 2 - √x * √y := by field_simp; ring
        rw [Real.sq_sqrt hE, Real.sq_sqrt ht] at h4
        linarith) _ _ .start
      rw [toll_add, toll_mul, toll_add, toll_const, toll_mul, toll_mul] at h2
      have h3 := count_le (W := W) (Q := Q) (φ := φ) hv hI N (g₀, bare m k, bare m k)
      rw [show (g₀, bare m k, bare m k).2.1.2.2 = (0 : ℝ) from rfl, zero_add] at h3
      have h4 := h3.trans (mul_le_mul_of_nonneg_left hall hN'.le)
      have h5 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ (Y + ζ) ^ 2 / v)
      have h6 := mul_le_mul_of_nonneg_left hall (by positivity : 0 ≤ 1 / (2 * l))
      have h7 : N * far v ζ Y S N 0 + (Y + ζ) ^ 2 / v * (N * J) = N * far v ζ Y S N J := by rw [far, far]; ring
      have h8 := mul_le_mul_of_nonneg_left (add_le_add_right h5 (N * far v ζ Y S N 0)) (by positivity : 0 ≤ l / 2)
      rw [h7] at h8
      refine h2.trans ((add_le_add h8 h6).trans (le_of_eq ?_))
      field_simp
    have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ 2 * √(2 * v / Real.log 2))
    have h3 : 2 * √(2 * v / Real.log 2) * √(N * far v ζ Y S N J * J) = 2 * √(2 * v * N * far v ζ Y S N J * (J / Real.log 2)) := by
      rw [mul_assoc, ← Real.sqrt_mul (by positivity)]; congr 2; ring
    have h4 := mul_le_mul_of_nonneg_left hall (by positivity : 0 ≤ R / Real.log 2)
    rw [toll_add, toll_add, toll_mul, toll_mul, toll_const]
    rw [h3] at h2
    have : R / Real.log 2 * J = R * (J / Real.log 2) := by ring
    linarith
  · have h1 := renew_le (W := W) (Q := Q) (φ := φ) hv hI N (g₀, bare m k, bare m k) le_rfl
    rw [toll_mul, sub_self, add_zero] at h1
    rw [le_div_iff₀' hl2]; exact h1.trans hall
  · -- where the doubt fails the stake is above `1`
    have h1 := not_le.1 hn
    have h2 : 0 ≤ 2 * ζ ^ 2 / v * n := by positivity
    have h3 : Real.log N ≤ v / (4 * Y ^ 2) * (Belief.energy (cov v h.2.1.1) h.2.1.2.1 w - S ^ 2 - (Y + ζ) ^ 2 / v * h.2.1.2.2 - 2 * ζ ^ 2 / v * ((N : ℝ) - n)) := by
      refine le_of_mul_le_mul_left ?_ (by positivity : 0 < 4 * Y ^ 2 / v)
      rw [← mul_assoc, show 4 * Y ^ 2 / v * (v / (4 * Y ^ 2)) = 1 by field_simp, one_mul]
      have : far v ζ Y S N h.2.1.2.2 = S ^ 2 + (Y + ζ) ^ 2 / v * h.2.1.2.2 + 4 * Y ^ 2 / v * Real.log N + 2 * ζ ^ 2 / v * N := by rw [far]; ring
      linarith
    have h4 := Real.exp_le_exp.2 h3
    rw [Real.exp_log hN'] at h4
    rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h4
  · set f := φ h.1 (π n h) with hf
    have h0 : ∑ o, W.p h.1 (π n h) o * (W.pay h.1 (π n h) o - W.r h.1 (π n h)) = 0 := by
      simp only [mul_sub, sum_sub_distrib]; rw [← sum_mul, W.one, one_mul]; exact sub_self _
    have h1 := stake_one (w := w) hv hY (W.nn h.1 (π n h)) (W.one h.1 (π n h)) h0 (fun o ho => hc _ _ _ ho) (hr' h.1 (π n h)) (cov_pos hv h.2.1.1) f h.2.1.2.1
      (fun o => Belief.energy (cov v ((W.life I).next h (π n h) o).2.1.1) ((W.life I).next h (π n h) o).2.1.2.1 w) (fun o => by
        refine (energy_drop hv h.2.1.1 f _ w).trans (le_of_eq ?_)
        rw [show f ⬝ᵥ w + (W.r h.1 (π n h) - φ h.1 (π n h) ⬝ᵥ w) + (W.pay h.1 (π n h) o - W.r h.1 (π n h)) = W.pay h.1 (π n h) o by rw [hf]; ring]
        rfl)
    set c := v / (4 * Y ^ 2)
    set K := -(c * (S ^ 2 + (Y + ζ) ^ 2 / v * h.2.1.2.2 + 2 * ζ ^ 2 / v * ((N : ℝ) - (n + 1)))) with hK
    have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ 1 / N * Real.exp K)
    refine le_trans (le_of_eq ?_) (h2.trans (le_of_eq ?_))
    · rw [mul_sum]
      refine sum_congr rfl fun o _ => ?_
      rw [show ∀ a b c d : ℝ, a * b * (c * d) = c * (a * (b * d)) by intros; ring, ← Real.exp_add]
      have e : ((W.life I).next h (π n h) o).2.1.2.2 = h.2.1.2.2 + told v h.2.1.1 f := rfl
      rw [e, told, hK]
      congr 3; ring
    · rw [mul_assoc, ← Real.exp_add, hK]; push_cast; congr 2; ring
  · refine mul_le_of_le_one_right (by positivity) (Real.exp_le_one_iff.2 ?_)
    change v / (4 * Y ^ 2) * (Belief.energy (cov v (0 : Matrix (Fin m) k ℝ)) 0 w - S ^ 2 - (Y + ζ) ^ 2 / v * 0 - 2 * ζ ^ 2 / v * ((N : ℝ) - N)) ≤ 0
    rw [hz']; simp only [Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS)

end Kept

section Arms
variable {m : ℕ} {v Y S lo R : ℝ} {N : ℕ}

/-- One place to stand, and `m + 1` arms. -/
def still (m : ℕ) : Map Unit (Fin (m + 1)) Unit := ⟨fun _ _ _ => 1, fun _ _ _ => (), fun _ _ _ => zero_le_one, by simp⟩

/-- The first arm pays `1`, the others nothing. No chance. -/
def arms (m : ℕ) : World (still m) Unit where
  p _ _ _ := 1
  pay _ a _ := if a = 0 then 1 else 0
  come _ _ _ := ()
  nn _ _ _ := zero_le_one
  one _ _ := by simp
  moves _ _ f := by simp [still]

/-- Their keys: at right angles, of length one. -/
def axis (m : ℕ) (_ : Unit) (a : Fin (m + 1)) : Fin (m + 1) → ℝ := Pi.single a 1

/-- What the rows hold of an arm. -/
def holds (S : Matrix (Fin m) (Fin (m + 1)) ℝ) (i : Fin (m + 1)) : ℝ := (Sᵀ * S) i i

lemma held_nonneg (S : Matrix (Fin m) (Fin (m + 1)) ℝ) (i) : 0 ≤ holds S i := dot_nonneg fun r => S r i

lemma more_axis (S : Matrix (Fin m) (Fin (m + 1)) ℝ) (a : Fin (m + 1)) : (more S (axis m () a))ᵀ * more S (axis m () a) = Sᵀ * S + diagonal (Pi.single a 1) := by
  have h : (more S (axis m () a))ᵀ * more S (axis m () a) = Sᵀ * S + vecMulVec (axis m () a) (axis m () a) := by
    ext x y
    exact (more_sum S (axis m () a) fun r => r x * r y).trans (add_comm _ _)
  rw [h]; congr 1
  ext x y
  simp only [vecMulVec_apply, axis, diagonal_apply, Pi.single_apply]
  split_ifs <;> simp_all

/-- With one row fewer than directions the drop takes the same from every arm. -/
lemma drop_axis {S : Matrix (Fin m) (Fin (m + 1)) ℝ} (hS : Sᵀ * S = diagonal (holds S)) (a : Fin (m + 1)) :
    let S' := drop (more S (axis m () a))
    S'ᵀ * S' = diagonal (holds S') ∧ (∀ i, holds S' i = holds S i + (if i = a then 1 else 0) - lost (more S (axis m () a))) ∧ size S' = size S + 1 - (m + 1) * lost (more S (axis m () a)) := by
  intro S'
  set T := more S (axis m () a) with hT
  set δ := lost T
  obtain ⟨h0, -, h2, h3, -⟩ := drop_spec T
  have form : ∀ {i : ℕ} (T : Matrix (Fin i) (Fin (m + 1)) ℝ) z, z ⬝ᵥ (Tᵀ * T) *ᵥ z = T *ᵥ z ⬝ᵥ T *ᵥ z := fun T z => by
    rw [← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose, transpose_transpose]
  have tr : ∀ {i : ℕ} (T : Matrix (Fin i) (Fin (m + 1)) ℝ), (Tᵀ * T).trace = size T := fun T => by rw [trace_mul_comm]; rfl
  set Z := δ • (1 : Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ) - Tᵀ * T + S'ᵀ * S' with hZ
  have hp : Z.PosSemidef := by
    refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun z => ?_
    · rw [Matrix.IsHermitian, conjTranspose_eq_transpose_of_trivial, hZ]; simp [transpose_mul]
    · rw [star_trivial, hZ, add_mulVec, sub_mulVec, smul_mulVec, one_mulVec, dotProduct_add, dotProduct_sub, dotProduct_smul, smul_eq_mul, form, form]
      have := h2 z; linarith
  have h5 : Z = 0 := hp.trace_eq_zero_iff.1 (by
    rw [hZ, trace_add, trace_sub, trace_smul, trace_one, tr, tr, Fintype.card_fin, smul_eq_mul]; push_cast; linarith)
  have h6 : S'ᵀ * S' = diagonal fun i => holds S i + (if i = a then 1 else 0) - δ := by
    have h7 : S'ᵀ * S' = Tᵀ * T - δ • 1 := by rw [← sub_eq_zero, ← h5, hZ]; abel
    rw [h7, hT, more_axis, hS, ← diagonal_one, ← diagonal_smul, diagonal_add, diagonal_sub]
    congr 1; ext i; simp [Pi.single_apply]
  have h8 : ∀ i, holds S' i = holds S i + (if i = a then 1 else 0) - δ := fun i => by rw [holds, h6, diagonal_apply_eq]
  refine ⟨by rw [h6]; congr 1; ext i; rw [h8], h8, ?_⟩
  have e : size T = 1 + size S := (more_sum S _ fun x => x ⬝ᵥ x).trans (by simp [axis, size])
  linarith

/-- Some arm is always wholly forgotten. -/
lemma none_held {S : Matrix (Fin m) (Fin (m + 1)) ℝ} (hS : Sᵀ * S = diagonal (holds S)) : ∃ i, holds S i = 0 := by
  by_contra hc
  push Not at hc
  have h := LinearMap.ker_ne_bot_of_finrank_lt (f := S.mulVecLin) (by simp)
  obtain ⟨z, hz, hz0⟩ := Submodule.exists_mem_ne_zero_of_ne_bot h
  have h1 : S *ᵥ z = 0 := hz
  have h2 : diagonal (holds S) *ᵥ z = 0 := by rw [← hS, ← mulVec_mulVec, h1, mulVec_zero]
  refine hz0 (funext fun i => ?_)
  have := congrFun h2 i
  rw [mulVec_diagonal] at this
  exact (mul_eq_zero.1 this).resolve_left (hc i)

lemma cov_axis (hv : 0 < v) {S : Matrix (Fin m) (Fin (m + 1)) ℝ} (hS : Sᵀ * S = diagonal (holds S)) : cov v S = diagonal fun i => (1 + holds S i / v)⁻¹ := by
  have h : info v S = diagonal fun i => 1 + holds S i / v := by
    rw [info, hS, ← diagonal_one, ← diagonal_smul, diagonal_add]
    congr 1; ext i; simp; ring
  have h0 : ∀ i, 1 + holds S i / v ≠ 0 := fun i => by have := held_nonneg S i; positivity
  rw [cov, h]
  refine inv_eq_right_inv ?_
  rw [diagonal_mul_diagonal, ← diagonal_one]
  congr 1; ext i; exact mul_inv_cancel₀ (h0 i)

lemma width_axis (hv : 0 < v) {S : Matrix (Fin m) (Fin (m + 1)) ℝ} (hS : Sᵀ * S = diagonal (holds S)) (a) : axis m () a ⬝ᵥ cov v S *ᵥ axis m () a = (1 + holds S a / v)⁻¹ := by
  rw [cov_axis hv hS, axis]; simp

/-- What is true of any memory in this world. -/
structure Fit (μ : Mem m (Fin (m + 1))) : Prop where
  sq : μ.1ᵀ * μ.1 = diagonal (holds μ.1)
  lo : 0 ≤ μ.2.1 0
  hi : μ.2.1 0 ≤ 1
  no : ∀ i, i ≠ 0 → μ.2.1 i = 0
  nn : 0 ≤ μ.2.2

lemma fit_bare : Fit (bare m (Fin (m + 1))) := by
  refine ⟨?_, le_rfl, zero_le_one, fun _ _ => rfl, le_rfl⟩
  ext i j; simp [bare, holds, diagonal_apply]

lemma fit_step (hv : 0 < v) {μ : Mem m (Fin (m + 1))} (F : Fit μ) (a : Fin (m + 1)) :
    Fit ((few m (axis m) v 0 Y S lo R N).write μ () a (if a = 0 then 1 else 0)) ∧ ((few m (axis m) v 0 Y S lo R N).write μ () a (if a = 0 then 1 else 0)).2.2 ≤ μ.2.2 + 1 / v := by
  have hw := width_axis hv F.sq a
  have hc := cov_axis hv F.sq
  set q := (1 + holds μ.1 a / v)⁻¹ with hq
  have h1 : 1 ≤ 1 + holds μ.1 a / v := le_add_of_nonneg_right (div_nonneg (held_nonneg _ _) hv.le)
  have q0 : 0 < q := by positivity
  have q1 : q ≤ 1 := inv_le_one_of_one_le₀ h1
  have ht : told v μ.1 (axis m () a) ≤ 1 / v := by
    rw [told, hw]
    have := Real.log_le_sub_one_of_pos (show 0 < 1 + q / v by positivity)
    have := div_le_div_of_nonneg_right q1 hv.le
    linarith
  have hm : ∀ i, (μ.2.1 + ((if a = 0 then (1 : ℝ) else 0) - axis m () a ⬝ᵥ μ.2.1) • Belief.gain v (cov v μ.1) (axis m () a)) i = μ.2.1 i + if i = a then ((if a = 0 then (1 : ℝ) else 0) - μ.2.1 a) * (q / (v + q)) else 0 := fun i => by
    rw [Pi.add_apply, Pi.smul_apply, Belief.gain, Belief.spread, hw, Pi.smul_apply, hc, mulVec_diagonal, smul_eq_mul, smul_eq_mul]
    simp only [axis, single_one_dotProduct, Pi.single_apply]
    by_cases h : i = a
    · rw [ite_eq_left h, ite_eq_left h, h, ← hq]; ring
    · rw [ite_eq_right h, ite_eq_right h]; ring
  have k0 : 0 ≤ q / (v + q) := by positivity
  have k1 : q / (v + q) ≤ 1 := div_le_one_of_le₀ (by linarith) (by positivity)
  refine ⟨⟨(drop_axis F.sq a).1, ?_, ?_, fun i hi => ?_, add_nonneg F.nn (told_nonneg hv _ _)⟩, add_le_add_right ht _⟩
  · refine le_of_le_of_eq ?_ (hm 0).symm
    split_ifs with h h2
    · rw [← h]; have := mul_nonneg (sub_nonneg.2 F.hi) k0; linarith [F.lo]
    · exact absurd h.symm h2
    · linarith [F.lo]
  · refine le_of_eq_of_le (hm 0) ?_
    split_ifs with h h2
    · rw [← h]; have := mul_le_of_le_one_right (sub_nonneg.2 F.hi) k1; linarith
    · exact absurd h.symm h2
    · linarith [F.hi]
  · refine (hm i).trans ?_
    rw [F.no i hi, zero_add]
    split_ifs with h h2
    · exact absurd (h.trans h2) hi
    · rw [← h, F.no i hi]; ring
    · rfl

/-- While the good arm is well known the agent takes another: one is wholly forgotten, and its doubt is what it was at birth. -/
lemma goes_back (hv : 0 < v) (hS : 2 ≤ S) (hN : 0 < N) (hlo : lo ≤ 0) (hhi : √(far v 0 Y S N (N / v)) ≤ lo + R) {μ : Mem m (Fin (m + 1))} (F : Fit μ) (hL : μ.2.2 ≤ N / v) (hc : 3 * v < holds μ.1 0) (n : ℕ) :
    pick (still m) ((few m (axis m) v 0 Y S lo R N).hope μ) n () ≠ 0 := fun hp => by
  obtain ⟨i, hi⟩ := none_held F.sq
  have hi0 : i ≠ 0 := fun h => by rw [h] at hi; linarith
  set u := (few m (axis m) v 0 Y S lo R N).hope μ with hu
  have h1 := plan_ge (Q := still m) u n () i
  rw [plan_pick, hp] at h1
  have h2 : u () i ≤ u () 0 := by simpa [still] using h1
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  set E := far v 0 Y S N μ.2.2 with hE
  have E1 : 2 ≤ √E := by
    refine Real.le_sqrt_of_sq_le ?_
    have : S ^ 2 ≤ E := by rw [hE, far]; have := F.nn; exact le_add_of_nonneg_right (by positivity)
    nlinarith
  have E2 : √E ≤ lo + R := (Real.sqrt_le_sqrt (far_mono hv hL)).trans hhi
  have e1 : u () i = cut lo R (μ.2.1 i + √E * √((1 + holds μ.1 i / v)⁻¹) + 0) := by rw [← width_axis hv F.sq]; simp [hu, few, axis, hE]
  have e2 : u () 0 = cut lo R (μ.2.1 0 + √E * √((1 + holds μ.1 0 / v)⁻¹) + 0) := by rw [← width_axis hv F.sq]; simp [hu, few, axis, hE]
  have h3 : √E ≤ u () i := by rw [e1, F.no i hi0, hi]; exact le_cut E2 (by simp)
  have h4 : √((1 + holds μ.1 0 / v)⁻¹) ≤ 1 / 2 := by
    refine Real.sqrt_le_iff.2 ⟨by norm_num, ?_⟩
    have : 3 ≤ holds μ.1 0 / v := (le_div_iff₀ hv).2 hc.le
    rw [show (1 / 2 : ℝ) ^ 2 = 4⁻¹ by norm_num]
    exact inv_anti₀ (by norm_num) (by linarith)
  have h5 : √((1 + holds μ.1 0 / v)⁻¹) < 1 / 2 := by
    refine lt_of_le_of_ne h4 fun h => ?_
    have h6 := congrArg (· ^ 2) h
    have h8 : 3 < holds μ.1 0 / v := (lt_div_iff₀ hv).2 hc
    have h7 : (0 : ℝ) ≤ (1 + holds μ.1 0 / v)⁻¹ := by positivity
    simp only [Real.sq_sqrt h7] at h6
    rw [show (1 / 2 : ℝ) ^ 2 = 4⁻¹ by norm_num, _root_.inv_inj] at h6
    linarith
  have h6 : u () 0 ≤ max lo (μ.2.1 0 + √E * √((1 + holds μ.1 0 / v)⁻¹) + 0) := by rw [e2]; exact max_le_max le_rfl (min_le_right _ _)
  have h7 := mul_lt_mul_of_pos_left h5 (by linarith : 0 < √E)
  have := F.hi
  rcases max_cases lo (μ.2.1 0 + √E * √((1 + holds μ.1 0 / v)⁻¹) + 0) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] at h6 <;> linarith

/-- Always the good arm: `1` an act. -/
lemma arms_best {H : Type*} {L : Life H (Fin (m + 1)) Unit} {b : H → Unit} (C : Over (arms m) L b) : ∀ n h, earn L (fun _ _ => 0) n h = n
  | 0, _ => by simp [earn]
  | n + 1, h => by
    have h1 := C.p h 0 ()
    have h2 := C.pay h 0 ()
    simp only [earn, Fintype.sum_unique, h1, h2, arms_best C n]
    simp [arms]; ring

/-- **`m` rows, `m + 1` arms: paid for one act in `m + 1`**, where the good arm pays for all, whatever `v`, `Y` and `S ≥ 2` it was told. -/
theorem arms_lose (hv : 0 < v) (hS : 2 ≤ S) (hN : 0 < N) (hlo : lo ≤ 0) (hhi : √(far v 0 Y S N (N / v)) ≤ lo + R) :
    earn ((arms m).life (few m (axis m) v 0 Y S lo R N)) (agent (still m) (few m (axis m) v 0 Y S lo R N)) N ((), bare m _, bare m _) ≤ N / (m + 1) + (7 * v + 1) := by
  classical
  set I := few m (axis m) v 0 Y S lo R N with hI
  have key : ∀ n h, Some ((arms m).life I) N ((), bare m _, bare m _) n h → Fit h.2.1 → Fit h.2.2 → h.2.1.2.2 ≤ (N - n) / v → holds h.2.1.1 0 ≤ 7 * v + 1 →
      earn ((arms m).life I) (agent (still m) I) n h ≤ (n + size h.2.1.1) / (m + 1) + (7 * v + 1) - holds h.2.1.1 0 := by
    intro n
    induction n with
    | zero =>
      intro h _ _ _ _ h4
      have : 0 ≤ (((0 : ℕ) : ℝ) + size h.2.1.1) / (m + 1) := by have := size_nonneg h.2.1.1; positivity
      simp only [earn]; linarith
    | succ n ih =>
      intro h hh h1 h2 h3 h4
      set a := agent (still m) I n h with ha
      have hs := hh.next (a := a) (o := ()) trivial (show (0 : ℝ) < 1 from one_pos)
      obtain ⟨i1, i2, i3, i4⟩ := few_inv hv hh
      obtain ⟨j1, j2, j3, j4⟩ := few_inv hv hs
      set s := ((arms m).life I).next h a () with hsd
      have e1 : s.2.1 = I.write h.2.1 () a (if a = 0 then 1 else 0) := rfl
      obtain ⟨f1, f2⟩ := fit_step (Y := Y) (S := S) (lo := lo) (R := R) (N := N) hv h1 a
      rw [← hI, ← e1] at f1 f2
      have f3 : Fit s.2.2 := by
        by_cases ho : I.old h.2.2 s.2.1
        · rw [show s.2.2 = s.2.1 from ite_eq_left ho]; exact f1
        · rw [show s.2.2 = h.2.2 from ite_eq_right ho]; exact h2
      have f4 : s.2.1.2.2 ≤ (N - n) / v := by
        refine f2.trans ((add_le_add_left h3 _).trans (le_of_eq ?_)); push_cast; field_simp; ring
      obtain ⟨-, d2, d3⟩ := drop_axis h1.sq a
      set δ := lost (more h.2.1.1 (axis m () a))
      have hδ : 0 ≤ δ := (drop_spec _).1
      have d4 : holds s.2.1.1 0 = holds h.2.1.1 0 + (if a = 0 then 1 else 0) - δ := by
        have := d2 0; simp only [eq_comm (a := (0 : Fin (m + 1)))] at this; exact this
      have d5 : size s.2.1.1 = size h.2.1.1 + 1 - (m + 1) * δ := d3
      have f5 : holds s.2.1.1 0 ≤ 7 * v + 1 := by
        by_cases h0 : a = 0
        · have hc : holds h.2.2.1 0 ≤ 3 * v := by
            by_contra hc
            refine goes_back hv hS hN hlo hhi h2 (i2.trans (h3.trans ?_)) (not_le.1 hc) n h0
            exact div_le_div_of_nonneg_right (sub_le_self _ (Nat.cast_nonneg _)) hv.le
          have h5 := (i4 (axis m () 0)).trans (mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 (sub_le_iff_le_add'.2 i3)) (Gaussian.form_nonneg (cov_pos hv _) _))
          rw [Real.exp_log two_pos, width_axis hv h1.sq, width_axis hv h2.sq] at h5
          have g1 := held_nonneg h.2.1.1 0
          have g2 := held_nonneg h.2.2.1 0
          have h6 : 1 + holds h.2.1.1 0 / v ≤ 2 * (1 + holds h.2.2.1 0 / v) := by
            have p1 : 0 < 1 + holds h.2.1.1 0 / v := by positivity
            have p2 : 0 < 1 + holds h.2.2.1 0 / v := by positivity
            rwa [← div_eq_mul_inv, ← one_div, div_le_div_iff₀ p2 p1, one_mul] at h5
          have h7 := mul_le_mul_of_nonneg_right h6 hv.le
          rw [show (1 + holds h.2.1.1 0 / v) * v = v + holds h.2.1.1 0 by field_simp, show 2 * (1 + holds h.2.2.1 0 / v) * v = 2 * v + 2 * holds h.2.2.1 0 by field_simp] at h7
          rw [d4, ite_eq_left h0]; linarith
        · rw [d4, ite_eq_right h0]; linarith
      have h5 := ih s hs f1 f3 f4 f5
      have e : earn ((arms m).life I) (agent (still m) I) (n + 1) h = (if a = 0 then 1 else 0) + earn ((arms m).life I) (agent (still m) I) n s := by
        rw [earn, Fintype.sum_unique]; exact one_mul _
      rw [e]
      rw [d4, d5] at h5
      have : ((n : ℝ) + (size h.2.1.1 + 1 - (m + 1) * δ)) / (m + 1) = ((n + 1 : ℕ) + size h.2.1.1) / (m + 1) - δ := by push_cast; field_simp; ring
      rw [this] at h5; linarith
  have h1 := key N _ .start fit_bare fit_bare (by simp [bare]) (by simp [bare, holds]; positivity)
  have e1 : size (bare m (Fin (m + 1))).1 = 0 := sum_eq_zero fun _ _ => zero_dotProduct (0 : Fin (m + 1) → ℝ)
  have e2 : holds (bare m (Fin (m + 1))).1 0 = 0 := by simp [bare, holds]
  rw [show (((), bare m (Fin (m + 1)), bare m (Fin (m + 1))) : Unit × _ × _).2.1.1 = (bare m (Fin (m + 1))).1 from rfl, e1, e2] at h1
  simpa using h1
end Arms

section Kept
variable {k : Type*} [Fintype k] [DecidableEq k] {m : ℕ} {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B D lo R : ℝ} {N : ℕ} {g₀ : G}
variable {j : Type*} [Fintype j] [DecidableEq j] {U : Matrix j k ℝ}

/-- **One life with chance, `m` directions kept, the rest in `T`.** -/
theorem kept (hv : 0 < v) (hY : 0 < Y) (hN : 0 < N) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (hU : U * Uᵀ = 1) (hj : Fintype.card j ≤ m) {T J : ℝ}
    (hT : toll (W.life (few m φ v ζ Y S lo R N)) (agent Q (few m φ v ζ Y S lo R N)) (strays (few m φ v ζ Y S lo R N) Q φ U) N (g₀, bare m k, bare m k) ≤ T) (hJ : J = nats m (Fintype.card j) v B T N)
    (hD : ∀ n h, Some (W.life (few m φ v ζ Y S lo R N)) N (g₀, bare m k, bare m k) n h → Wide Q N g₀ ((few m φ v ζ Y S lo R N).hope h.2.2) D) (hr : Wide Q N g₀ W.r D)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life (few m φ v ζ Y S lo R N)) (agent Q (few m φ v ζ Y S lo R N)) N (g₀, bare m k, bare m k) ≤
      2 * √(2 * v * N * far v ζ Y S N J * (J / Real.log 2)) + 2 * N * ζ + R * (J / Real.log 2) + 2 * D * (J / Real.log 2 + 1) + R := by
  have h := (few_keeps hv hY hN hr' hc hS hB hlo hhi hU hj hT hJ).loss (R := R) hD hr (fun g a g' a' => by linarith [hhi g a, hlo g' a']) C σ hx
  have hN' : (N : ℝ) ≠ 0 := by exact_mod_cast hN.ne'
  rw [show (N : ℝ) * R * (1 / N) = R by field_simp] at h
  linarith

/-- The same with nothing asked of the plans, only of the body. -/
theorem kept_near {τ : ℝ} {f : G → G → ℝ} (K : Near Q τ f) (hv : 0 < v) (hY : 0 < Y) (hN : 0 < N) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (hU : U * Uᵀ = 1) (hj : Fintype.card j ≤ m) {T J : ℝ}
    (hT : toll (W.life (few m φ v ζ Y S lo R N)) (agent Q (few m φ v ζ Y S lo R N)) (strays (few m φ v ζ Y S lo R N) Q φ U) N (g₀, bare m k, bare m k) ≤ T) (hJ : J = nats m (Fintype.card j) v B T N)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life (few m φ v ζ Y S lo R N)) (agent Q (few m φ v ζ Y S lo R N)) N (g₀, bare m k, bare m k) ≤
      2 * √(2 * v * N * far v ζ Y S N J * (J / Real.log 2)) + 2 * N * ζ + R * (J / Real.log 2) + 2 * (τ * R) * (J / Real.log 2 + 1) + R :=
  have hR0 : 0 ≤ R := by have := hlo g₀ (Classical.arbitrary A); have := hhi g₀ (Classical.arbitrary A); linarith
  kept hv hY hN hr' hc hS hB hlo hhi hU hj hT hJ (fun _ _ _ => K.wide (fun _ _ => cut_low _ _ _) fun _ _ => cut_top hR0 _) (K.wide hlo hhi) C σ hx

/-- **Nothing is lost if the keys keep to `m` directions**, whichever they are; the agent isn't told them. `U = 1` if `m` is all of `d`. -/
theorem kept_in {τ : ℝ} {f : G → G → ℝ} (K : Near Q τ f) (hv : 0 < v) (hY : 0 < Y) (hN : 0 < N) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (hU : U * Uᵀ = 1) (hj : Fintype.card j ≤ m) (hin : ∀ g a, Uᵀ *ᵥ (U *ᵥ φ g a) = φ g a) {J : ℝ} (hJ : J = m * Real.log (1 + N * B / (m * v)))
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life (few m φ v ζ Y S lo R N)) (agent Q (few m φ v ζ Y S lo R N)) N (g₀, bare m k, bare m k) ≤
      2 * √(2 * v * N * far v ζ Y S N J * (J / Real.log 2)) + 2 * N * ζ + R * (J / Real.log 2) + 2 * (τ * R) * (J / Real.log 2 + 1) + R := by
  have h0 : ∀ g a, out U (φ g a) = 0 := fun g a => by
    have : φ g a ⬝ᵥ Uᵀ *ᵥ (U *ᵥ φ g a) = U *ᵥ φ g a ⬝ᵥ U *ᵥ φ g a := by rw [dotProduct_mulVec, ← mulVec_transpose, transpose_transpose]
    rw [out, ← this, hin, sub_self]
  refine kept_near K hv hY hN hr' hc hS hB hlo hhi hU hj (T := 0) ?_ (by rw [hJ, nats, mul_zero, add_zero, most]) C σ hx
  have e : strays (few m φ v ζ Y S lo R N) Q φ U = fun _ _ => 0 := by funext n h; exact h0 _ _
  rw [e, toll_const, mul_zero]
end Kept

/-! ### Any memory -/

/-- A key: which of `n`, and a word of `n` bits beside it. -/
def word {n : ℕ} (i : Fin n) (z : Fin n → Bool) : Fin n ⊕ Fin n → ℝ := Sum.elim (Pi.single i 1) fun l => if z l then 1 else 0

/-- **No small memory tells for every key if it is left unknown at all**, though it may see all keys at once and be read in any way: `n = d / 2`, `n²` bits. The keys are `(e i, Z i)`, and `(e i, z)` is in their span only if `z = Z i`. -/
theorem span_needs {n : ℕ} {M : Type*} [Fintype M] (mem : (Fin n → Fin n ⊕ Fin n → ℝ) → M) (sure : M → (Fin n ⊕ Fin n → ℝ) → Prop)
    (h : ∀ K x, sure (mem K) x ↔ x ∈ Submodule.span ℝ (Set.range K)) : 2 ^ (n * n) ≤ Fintype.card M := by
  have inj : Function.Injective fun Z : Fin n → Fin n → Bool => mem fun i => word i (Z i) := fun Z Z' e => by
    funext i
    have h1 : word i (Z i) ∈ Submodule.span ℝ (Set.range fun i => word i (Z' i)) := by
      rw [← h, ← show mem (fun i => word i (Z i)) = mem fun i => word i (Z' i) from e, h]
      exact Submodule.subset_span ⟨i, rfl⟩
    obtain ⟨c, hc⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 h1
    have h2 : ∀ l, c l = if l = i then 1 else 0 := fun l => by
      have := congrFun hc (.inl l)
      simpa [word, Finset.sum_apply, Pi.single_apply] using this
    funext l
    have h3 := congrFun hc (.inr l)
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, h2, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, ite_true, word, Sum.elim_inr] at h3
    cases hz : Z i l <;> cases hz' : Z' i l <;> simp_all
  simpa [← pow_mul] using Fintype.card_le_of_injective _ inj

section Arms
variable {m : ℕ} {v Y S lo R : ℝ} {N : ℕ}

/-- **One row more, and it is behind by a root of `N` only** (and logarithms): the same agent, told the same. -/
theorem arms_whole (hv : 0 < v) (hY : 0 < Y) (hS : 1 ≤ S) (hN : 0 < N) (hlo : lo ≤ 0) (hhi : 1 ≤ lo + R) {J : ℝ} (hJ : J = (m + 1) * Real.log (1 + N / ((m + 1) * v))) :
    N - earn ((arms m).life (few (m + 1) (axis m) v 0 Y S lo R N)) (agent (still m) (few (m + 1) (axis m) v 0 Y S lo R N)) N ((), bare (m + 1) _, bare (m + 1) _) ≤
      2 * √(2 * v * N * far v 0 Y S N J * (J / Real.log 2)) + R * (J / Real.log 2) + R := by
  have hr : ∀ g a, (arms m).r g a = if a = 0 then 1 else 0 := fun g a => by simp [World.r, arms]
  have wide : ∀ u : Unit → Fin (m + 1) → ℝ, Wide (still m) N () u 0 := fun u n g g' _ _ => by simp
  set I := few (m + 1) (axis m) v 0 Y S lo R N
  have h := kept (W := arms m) (Q := still m) (φ := axis m) (m := m + 1) (w := Pi.single 0 1) (ζ := 0) (Y := Y) (S := S) (B := 1) (D := 0) (lo := lo) (R := R) (g₀ := ()) (U := (1 : Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ)) (T := 0) (J := J) hv hY hN
    (fun g a => by rw [hr]; simp [axis, Pi.single_apply, eq_comm]) (fun g a o _ => by rw [hr]; simp [arms, hY.le]) (by simpa using one_le_pow₀ (n := 2) hS) (fun g a => by simp [axis])
    (fun g a => by rw [hr]; split_ifs <;> linarith) (fun g a => by rw [hr]; split_ifs <;> linarith) (by simp) (by simp)
    (by
      have e : strays I (still m) (axis m) (1 : Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ) = fun _ _ => 0 := by funext n h; simp [strays, out]
      rw [e, toll_const, mul_zero])
    (by rw [hJ, nats, most]; simp) (fun _ _ _ => wide _) (wide _) (over_life (arms m) I) (fun _ _ => 0) (x₀ := ((), bare (m + 1) _, bare (m + 1) _)) rfl
  rw [arms_best (over_life (arms m) I)] at h
  linarith
end Arms
#print axioms Keeps.loss
#print axioms drop_ex
#print axioms few_keeps
#print axioms kept
#print axioms kept_near
#print axioms kept_in
#print axioms arms_best
#print axioms arms_lose
#print axioms arms_whole
#print axioms span_needs
end FewKept
end Bamdp
