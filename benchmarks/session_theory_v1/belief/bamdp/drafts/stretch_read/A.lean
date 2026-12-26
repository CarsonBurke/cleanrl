import BamdpStretch
set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory Filter
open scoped ENNReal Topology
namespace Bamdp
namespace Stretch
namespace Checks
open NearBestMoves OnePrice LinearBody FullBelief FullBeliefAny Gaussian Body Delayed DelayedConstant

section Fair
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable (D : Slow s u k O)

/-- Where strays lead from `z`, off the best place's rest. -/
noncomputable def trail (z : s → ℝ) (e : ℕ → u → ℝ) : ℕ → s → ℝ
  | 0 => z
  | t + 1 => drive D (trail z e t) (e t)

/-- What `n` strays from `z` tell of the question `U`: a square matrix, its measure `E`. -/
noncomputable def asks (U : Matrix k k ℝ) (z : s → ℝ) (e : ℕ → u → ℝ) (n : ℕ) : ℝ := ∑ t ∈ range n, tl D U (D.H *ᵥ trail D z e (t + 1))

/-- No list of `n` strays from rest tells more of `U` than its price. -/
def FairTo (n : ℕ) (U : Matrix k k ℝ) : Prop := ∀ e, asks D U 0 e n ≤ price D e n
/-- **A fair question**: no strays, however many, tell more of it than their price. -/
def Fair (U : Matrix k k ℝ) : Prop := ∀ n, FairTo D n U

variable {D}

lemma trail_eq (z : s → ℝ) (e) (t) : trail D z e t = D.L ^ t *ᵥ z + str D e t := by
  induction t with
  | zero => simp [trail, str]
  | succ t ih => rw [trail, ih, str, drive, drive, mulVec_add, mulVec_mulVec, ← pow_succ']; abel

lemma trail_zero (e) (t) : trail D 0 e t = str D e t := by rw [trail_eq, mulVec_zero, zero_add]

lemma trail_shift (z : s → ℝ) (e) (t) : trail D z e (t + 1) = trail D (drive D z (e 0)) (fun j => e (j + 1)) t := by
  induction t with
  | zero => rfl
  | succ t ih => rw [trail, ih]; rfl

lemma asks_shift (U : Matrix k k ℝ) (z) (e) (n) : asks D U z e (n + 1) = tl D U (D.H *ᵥ drive D z (e 0)) + asks D U (drive D z (e 0)) (fun j => e (j + 1)) n := by
  rw [asks, sum_range_succ', add_comm, asks, trail_shift]
  refine congrArg₂ _ (by rw [trail]) (sum_congr rfl fun t _ => by rw [trail_shift])

lemma price_shift (e : ℕ → u → ℝ) (n) : price D e (n + 1) = e 0 ⬝ᵥ D.M *ᵥ e 0 + price D (fun j => e (j + 1)) n := by
  rw [price, sum_range_succ', add_comm]; rfl

lemma asks_nn (U : Matrix k k ℝ) (z e n) : 0 ≤ asks D U z e n := sum_nonneg fun _ _ => tl_nn _ _

lemma trail_congr (z : s → ℝ) {e f : ℕ → u → ℝ} (t) (h : ∀ j < t, e j = f j) : trail D z e t = trail D z f t := by
  induction t with
  | zero => rfl
  | succ t ih => rw [trail, trail, ih fun j hj => h j (by omega), h t (by omega)]

/-- Longer lists tell no less. -/
lemma FairTo.mono {m n : ℕ} (hmn : m ≤ n) {U : Matrix k k ℝ} (h : FairTo D n U) : FairTo D m U := fun e => by
  set f : ℕ → u → ℝ := fun j => if j < m then e j else 0 with hf
  have ef : ∀ j < m, e j = f j := fun j hj => by rw [hf]; simp only; rw [ite_eq_left hj]
  have h1 : asks D U 0 e m ≤ asks D U 0 f n := by
    refine le_trans (le_of_eq ?_) (sum_le_sum_of_subset_of_nonneg (range_mono hmn) fun _ _ _ => tl_nn _ _)
    exact sum_congr rfl fun t ht => by rw [trail_congr 0 (t + 1) fun j hj => ef j (by have := mem_range.1 ht; omega)]
  have h2 : price D f n = price D e m := by
    rw [price, price, ← sum_subset (range_mono hmn) fun j _ hj => by rw [hf]; simp only; rw [ite_eq_right (by simpa using hj)]; simp]
    exact sum_congr rfl fun j hj => by rw [ef j (mem_range.1 hj)]
  linarith [h f]

lemma tl_add (C : Matrix k k ℝ) (y z : k → ℝ) : tl D C (y + z) = tl D C y + 2 * ((C *ᵥ y) ⬝ᵥ D.E *ᵥ (C *ᵥ z)) + tl D C z := by
  simp only [tl, mulVec_add, add_dotProduct, dotProduct_add]; rw [symm_form D.E_pos (C *ᵥ z)]; ring

lemma tl_split (C : Matrix k k ℝ) (y z : k → ℝ) {δ : ℝ} (hδ : 0 < δ) : tl D C (y + z) ≤ (1 + δ) * tl D C y + (1 + 1 / δ) * tl D C z := by
  have h := form_two (V := D.E) D.E_pos (C *ᵥ y) (C *ᵥ z) hδ
  rw [← mulVec_add] at h; exact h

lemma tl_split' (B C : Matrix k k ℝ) (y : k → ℝ) {δ : ℝ} (hδ : 0 < δ) : tl D (B + C) y ≤ (1 + δ) * tl D B y + (1 + 1 / δ) * tl D C y := by
  have h := form_two (V := D.E) D.E_pos (B *ᵥ y) (C *ᵥ y) hδ
  rw [← add_mulVec] at h; exact h

lemma tl_times (a : ℝ) (C : Matrix k k ℝ) (y) : tl D (a • C) y = a ^ 2 * tl D C y := by
  simp only [tl, smul_mulVec, mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul]; ring

/-- How big a question is. -/
def size (U : Matrix k k ℝ) : ℝ := ∑ i, ∑ j, U i j ^ 2
lemma size_nn (U : Matrix k k ℝ) : 0 ≤ size U := sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _

lemma size_vec (U : Matrix k k ℝ) (y : k → ℝ) : (U *ᵥ y) ⬝ᵥ (U *ᵥ y) ≤ size U * (y ⬝ᵥ y) := by
  rw [size, sum_mul, dotProduct]
  refine sum_le_sum fun i _ => ?_
  have h := sum_mul_sq_le_sq_mul_sq univ (U i) y
  have e : ∑ j, y j ^ 2 = y ⬝ᵥ y := by simp only [dotProduct, sq]
  rw [e] at h; rw [← sq]; exact h

lemma size_mul (U X : Matrix k k ℝ) : size (U * X) ≤ size U * size X := by
  have e : ∀ Z : Matrix k k ℝ, size Z = ∑ j, (Z.col j) ⬝ᵥ (Z.col j) := fun Z => by
    rw [size, sum_comm]; exact sum_congr rfl fun j _ => by simp only [dotProduct, sq, Matrix.col_apply]
  rw [e (U * X), e X, mul_sum]
  exact sum_le_sum fun j _ => by
    have : (U * X).col j = U *ᵥ X.col j := by ext i; simp [Matrix.mul_apply, mulVec, dotProduct]
    rw [this]; exact size_vec _ _

/-- A form is held by the plain square. -/
lemma form_plain {n : Type*} [Fintype n] [DecidableEq n] {V : Matrix n n ℝ} (hV : V.PosDef) : ∃ a : ℝ, 0 < a ∧ ∀ x : n → ℝ, x ⬝ᵥ V *ᵥ x ≤ a * (x ⬝ᵥ x) := by
  obtain ⟨R, _, hR⟩ := Belief.exists_factor hV
  obtain ⟨a, a0, ha⟩ := held_by (V := (1 : Matrix n n ℝ)) Matrix.PosDef.one fun i => R i
  refine ⟨a, a0, fun x => ?_⟩
  have := ha x
  rw [one_mulVec] at this; rw [hR, root_form]; exact this
lemma plain_form {n : Type*} [Fintype n] [DecidableEq n] {V : Matrix n n ℝ} (hV : V.PosDef) : ∃ a : ℝ, 0 < a ∧ ∀ x : n → ℝ, x ⬝ᵥ x ≤ a * (x ⬝ᵥ V *ᵥ x) := by
  obtain ⟨a, a0, ha⟩ := held_by hV fun i : n => Pi.single i (1 : ℝ)
  refine ⟨a, a0, fun x => le_trans (le_of_eq ?_) (ha x)⟩
  rw [dotProduct]; exact sum_congr rfl fun i _ => by rw [single_dotProduct, one_mul, sq]

lemma tl_size (D : Slow s u k O) : ∃ a : ℝ, 0 < a ∧ ∀ (U : Matrix k k ℝ) y, tl D U y ≤ a * size U * (y ⬝ᵥ y) := by
  obtain ⟨a, a0, ha⟩ := form_plain D.E_pos
  exact ⟨a, a0, fun U y => (ha _).trans (by rw [mul_assoc]; exact mul_le_mul_of_nonneg_left (size_vec U y) a0.le)⟩

variable {V : Matrix s s ℝ} {ρ : ℝ}

/-- What a place tells as it settles. -/
lemma settling (H : Calms D V ρ) : ∃ a : ℝ, 0 < a ∧ ∀ (U : Matrix k k ℝ) (z : s → ℝ) (t : ℕ), tl D U (D.H *ᵥ (D.L ^ t *ᵥ z)) ≤ a * ρ ^ t * size U * (z ⬝ᵥ V *ᵥ z) := by
  obtain ⟨a, a0, ha⟩ := tl_size D
  obtain ⟨b, b0, hb⟩ := held_by H.psd fun i => D.H i
  have fade : ∀ z t, (D.L ^ t *ᵥ z) ⬝ᵥ V *ᵥ (D.L ^ t *ᵥ z) ≤ ρ ^ t * (z ⬝ᵥ V *ᵥ z) := fun z t => by
    induction t with
    | zero => simp
    | succ t ih =>
      have := H.falls (D.L ^ t *ᵥ z) 0
      rw [drive, mulVec_zero, add_zero, mulVec_mulVec _ D.L, ← pow_succ', zero_dotProduct, add_zero] at this
      refine this.trans ((mul_le_mul_of_nonneg_left ih H.r0).trans (le_of_eq (by ring)))
  refine ⟨a * b, by positivity, fun U z t => (ha U _).trans ?_⟩
  have h1 : (D.H *ᵥ (D.L ^ t *ᵥ z)) ⬝ᵥ (D.H *ᵥ (D.L ^ t *ᵥ z)) ≤ b * (ρ ^ t * (z ⬝ᵥ V *ᵥ z)) := by
    refine le_trans (le_of_eq ?_) ((hb _).trans (mul_le_mul_of_nonneg_left (fade z t) b0.le))
    rw [dotProduct]; exact sum_congr rfl fun i _ => (sq _).symm
  refine (mul_le_mul_of_nonneg_left h1 (mul_nonneg a0.le (size_nn U))).trans (le_of_eq (by ring))

/-- **Fair questions are of bounded size**: a stray held long enough asks each. -/
theorem fair_size [Nonempty k] (H : Calms D V ρ) : ∃ (n : ℕ) (R : ℝ), 0 ≤ R ∧ ∀ U, FairTo D n U → size U ≤ R := by
  obtain ⟨a, a0, ha⟩ := settling H
  obtain ⟨b, b0, hb⟩ := plain_form D.E_pos
  set f : k → k → ℝ := fun j => Pi.single j (1 : ℝ) with hf
  set c := size D.E⁻¹ with hc
  have c0 : 0 ≤ c := size_nn _
  set v := ∑ j, D.rest (f j) ⬝ᵥ V *ᵥ D.rest (f j) with hv
  have v0 : 0 ≤ v := sum_nonneg fun j _ => form_nonneg H.psd _
  set r := b * c * (2 * (a * v)) with hr
  have r0 : 0 ≤ r := by positivity
  obtain ⟨n, hn⟩ := (((tendsto_pow_atTop_nhds_zero_of_lt_one H.r0 H.r1).const_mul r).eventually (gt_mem_nhds (by rw [mul_zero]; norm_num : r * 0 < 1 / 2))).exists
  have big : ∀ U : Matrix k k ℝ, size U ≤ b * c * ∑ j, tl D U (D.E *ᵥ f j) := fun U => by
    have e1 : U = U * D.E * D.E⁻¹ := by rw [Matrix.mul_assoc, mul_nonsing_inv _ D.E_unit, Matrix.mul_one]
    have h1 := size_mul (U * D.E) D.E⁻¹
    rw [← e1] at h1
    have h2 : size (U * D.E) ≤ b * ∑ j, tl D U (D.E *ᵥ f j) := by
      rw [size, sum_comm, mul_sum]
      refine sum_le_sum fun j _ => le_trans (le_of_eq ?_) (hb (U *ᵥ (D.E *ᵥ f j)))
      rw [mulVec_mulVec, hf]; simp only [mulVec_single_one, dotProduct, sq, Matrix.col_apply]
    calc _ ≤ _ := h1
      _ ≤ (b * ∑ j, tl D U (D.E *ᵥ f j)) * c := mul_le_mul_of_nonneg_right h2 c0
      _ = _ := by ring
  set p := ∑ j, price D (fun _ => D.G *ᵥ f j) (n + 1) with hp
  have p0 : 0 ≤ p := sum_nonneg fun j _ => price_nn _ _
  refine ⟨n + 1, 2 * (b * c * (2 * p)), by positivity, fun U hU => ?_⟩
  have one : ∀ j, tl D U (D.E *ᵥ f j) ≤ 2 * price D (fun _ => D.G *ᵥ f j) (n + 1) + 2 * (a * ρ ^ n * size U * (D.rest (f j) ⬝ᵥ V *ᵥ D.rest (f j))) := fun j => by
    have h1 := hU fun _ => D.G *ᵥ f j
    have h2 : tl D U (D.H *ᵥ str D (fun _ => D.G *ᵥ f j) (n + 1)) ≤ asks D U 0 (fun _ => D.G *ᵥ f j) (n + 1) := by
      rw [← trail_zero]; exact single_le_sum (f := fun t => tl D U (D.H *ᵥ trail D 0 (fun _ => D.G *ᵥ f j) (t + 1))) (fun _ _ => tl_nn _ _) (mem_range.2 (Nat.lt_succ_self n))
    have h3 := ha U (D.rest (f j)) (n + 1)
    have e : D.E *ᵥ f j = D.H *ᵥ str D (fun _ => D.G *ᵥ f j) (n + 1) + D.H *ᵥ (D.L ^ (n + 1) *ᵥ D.rest (f j)) := by
      rw [str_held, mulVec_sub, D.rest_paid]; abel
    have h4 := tl_split (D := D) U (D.H *ᵥ str D (fun _ => D.G *ᵥ f j) (n + 1)) (D.H *ᵥ (D.L ^ (n + 1) *ᵥ D.rest (f j))) one_pos
    rw [← e] at h4
    have h5 : a * ρ ^ (n + 1) * size U * (D.rest (f j) ⬝ᵥ V *ᵥ D.rest (f j)) ≤ a * ρ ^ n * size U * (D.rest (f j) ⬝ᵥ V *ᵥ D.rest (f j)) := by
      have := size_nn U; have := form_nonneg H.psd (D.rest (f j)); have := H.r0
      gcongr ?_ * _ * _
      exact mul_le_mul_of_nonneg_left (pow_le_pow_of_le_one H.r0 H.r1.le (Nat.le_succ n)) a0.le
    rw [show (1 : ℝ) + 1 = 2 by norm_num, show (1 : ℝ) + 1 / 1 = 2 by norm_num] at h4; linarith
  have h1 := (big U).trans (mul_le_mul_of_nonneg_left (sum_le_sum fun j _ => one j) (by positivity))
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum, ← hp, ← hv] at h1
  have h2 : b * c * (2 * (a * ρ ^ n * size U * v)) = r * ρ ^ n * size U := by rw [hr]; ring
  have h3 := mul_le_mul_of_nonneg_right hn.le (size_nn U)
  rw [mul_add, h2] at h1
  linarith
end Fair
end Checks
end Stretch
end Bamdp
