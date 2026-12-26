import BamdpSecondHead

/-!
# A Kalman filter as the second head

For each claim a Kalman filter reads the record and foretells the claim's next target from features `f`. If the mean target is linear in `f`, the filter learns it in the sense of `SecondHead.Learns`, on every record:
`learns`. What it costs is `v |weights|²` and `4 Y²` a nat learned about the features, `Y` the largest target there can be; the filter's forecast is clipped to that range. The features are the second head's, not the bound's.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace SecondHead
open UntilWrong (Step World)

variable {X A O ι : Type*} [Fintype O] {k : Type*} [Fintype k] [DecidableEq k]

/-- The filter's coverage and weights after a record. -/
noncomputable def filter (c : Claims X A ι) (f : X → A → k → ℝ) (v : ℝ) (i : ι) : List (Step X A) → Matrix k k ℝ × (k → ℝ)
  | [] => (1, 0)
  | s :: R => (Belief.stepP v (f s.x s.a) (filter c f v i R).1,
      (filter c f v i R).2 + (c.target i s - f s.x s.a ⬝ᵥ (filter c f v i R).2) • Belief.gain v (filter c f v i R).1 (f s.x s.a))

/-- What it foretells, clipped to what a target can be. -/
noncomputable def kalman (c : Claims X A ι) (f : X → A → k → ℝ) (v Y : ℝ) : Head X A ι := fun i R x a => max (-Y) (min Y (f x a ⬝ᵥ (filter c f v i R).2))

variable {w : World X A O} {c : Claims X A ι} {f : X → A → k → ℝ} {v Y L : ℝ} {i : ι}

/-- Clipping brings a forecast no further from a target in range, and leaves it within the range's width. -/
lemma clip_sq {z y Y : ℝ} (hy : |y| ≤ Y) : (max (-Y) (min Y z) - y) ^ 2 ≤ (y - z) ^ 2 ∧ (max (-Y) (min Y z) - y) ^ 2 ≤ 4 * Y ^ 2 := by
  obtain ⟨h1, h2⟩ := abs_le.1 hy
  rcases le_total z Y with h | h
  · rw [min_eq_right h]
    rcases le_total (-Y) z with h' | h'
    · rw [max_eq_right h']; constructor <;> nlinarith
    · rw [max_eq_left h']; constructor <;> nlinarith
  · rw [min_eq_left h, max_eq_right (by linarith)]; constructor <;> nlinarith

lemma filter_pos (hv : 0 < v) : ∀ R, (filter c f v i R).1.PosDef
  | [] => Matrix.PosDef.one
  | _ :: R => Belief.stepP_posDef hv (filter_pos hv R)

/-- The filter's own squared error, whatever the record: no more than that of any fixed weights, and `4 Y²` a nat. -/
lemma head_le (hv : 0 < v) (W : k → ℝ) : ∀ R : List (Step X A), (∀ s ∈ R, |c.target i s| ≤ Y) →
    headSq c (kalman c f v Y) i R + v * Belief.energy (filter c f v i R).1 (filter c f v i R).2 W ≤
      v * (W ⬝ᵥ W) + along (fun _ s => (c.target i s - f s.x s.a ⬝ᵥ W) ^ 2) R + (4 * Y ^ 2) * -Real.log (filter c f v i R).1.det
  | [], _ => by simp [headSq, along, filter, Belief.energy]
  | s :: R, hY => by
    have ih := head_le hv W R fun t ht => hY t (List.mem_cons_of_mem _ ht)
    have hP := filter_pos (c := c) (f := f) (i := i) hv R
    have hs := Belief.spread_pos (φ := f s.x s.a) hv hP
    have hstep := Belief.bayes_step (φ := f s.x s.a) hv hP (filter c f v i R).2 W (c.target i s)
    have hdet := Gaussian.logdet_step (φ := f s.x s.a) hv hP
    have hw := Gaussian.form_nonneg hP (f s.x s.a)
    have hk := clip_sq (z := f s.x s.a ⬝ᵥ (filter c f v i R).2) (hY s List.mem_cons_self)
    simp only [headSq, along, filter] at ih ⊢
    unfold kalman at ih ⊢
    set P := (filter c f v i R).1
    set μ := (filter c f v i R).2
    set φ := f s.x s.a
    set z := φ ⬝ᵥ P *ᵥ φ
    set y := c.target i s
    have hS : Belief.spread v P φ = v + z := rfl
    rw [hS] at hstep hs
    -- `e² = v e² / (v + z) + z e² / (v + z)`, and `z / (v + z) ≤ log (1 + z / v)`
    have h1 : z / (v + z) ≤ Real.log (1 + z / v) := by
      have h := Real.one_sub_inv_le_log_of_pos (show 0 < 1 + z / v by positivity)
      rwa [show 1 - (1 + z / v)⁻¹ = z / (v + z) by field_simp; ring] at h
    have h2 : (max (-Y) (min Y (φ ⬝ᵥ μ)) - y) ^ 2 ≤ v * ((v + z)⁻¹ * (y - φ ⬝ᵥ μ) ^ 2) + (4 * Y ^ 2) * Real.log (1 + z / v) := by
      set q := (max (-Y) (min Y (φ ⬝ᵥ μ)) - y) ^ 2
      have hq : 0 ≤ q := sq_nonneg _
      have e : q = v * ((v + z)⁻¹ * q) + q * (z / (v + z)) := by field_simp
      have a1 := mul_le_mul hk.2 h1 (by positivity) (by positivity)
      have a2 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hk.1 (inv_pos.2 hs).le) hv.le
      linarith
    have h3 := congrArg (v * ·) hstep
    simp only [mul_add, ← mul_assoc, mul_inv_cancel₀ hv.ne', one_mul] at h3
    simp only [← mul_assoc] at h2
    have h4 : (4 * Y ^ 2) * -Real.log (Belief.stepP v φ P).det = (4 * Y ^ 2) * -Real.log P.det + (4 * Y ^ 2) * Real.log (1 + z / v) := by rw [← hdet]; ring
    rw [h4]
    linarith

lemma det_room [Nonempty k] (hv : 0 < v) (hL0 : 0 ≤ L) (hL : ∀ x a, f x a ⬝ᵥ f x a ≤ L) (R : List (Step X A)) :
    -Real.log (filter c f v i R).1.det ≤ Fintype.card k * Real.log (1 + R.length * L / (Fintype.card k * v)) := by
  have h : ∀ (R : List (Step X A)) n, -Real.log (filter c f v i R).1.det + Gaussian.room v L n (filter c f v i R).1 ≤ Gaussian.room v L (n + R.length) (1 : Matrix k k ℝ) := by
    intro R
    induction R with
    | nil => intro n; simp [filter]
    | cons s R ih =>
      intro n
      have h1 := Gaussian.room_step hv (hL s.x s.a) (filter_pos (c := c) (f := f) (i := i) hv R) n
      have h2 := ih (n + 1)
      have h3 := Gaussian.logdet_step (φ := f s.x s.a) hv (filter_pos (c := c) (f := f) (i := i) hv R)
      rw [List.length_cons, show n + (R.length + 1) = n + 1 + R.length by ring]
      simp only [filter]
      linarith
  have h1 := h R 0
  have h2 := Gaussian.room_nonneg hv hL0 (filter_pos (c := c) (f := f) (i := i) hv R) 0
  refine (by linarith : _ ≤ Gaussian.room v L (0 + R.length) (1 : Matrix k k ℝ)).trans (le_of_eq ?_)
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  rw [Gaussian.room, Matrix.det_one, Real.log_one, inv_one, Matrix.trace_one, zero_add, zero_add]
  congr 2
  field_simp

/-- **A Kalman filter learns the targets of every claim whose mean target is linear in its features.** So it is a second head as `one_life` wants it. -/
theorem learns [Nonempty k] (hv : 0 < v) (hL0 : 0 ≤ L) (hL : ∀ x a, f x a ⬝ᵥ f x a ≤ L) (hY : ∀ x a o, |c.target i (w.step x a o)| ≤ Y)
    {W : k → ℝ} (hW : ∀ x a, mid w c i x a = f x a ⬝ᵥ W) {N : ℕ} {R : List (Step X A)} (hN : R.length ≤ N) (hm : Made w R) :
    headSq c (kalman c f v Y) i R ≤ luckSq w c i R + (v * (W ⬝ᵥ W) + (4 * Y ^ 2) * (Fintype.card k * Real.log (1 + N * L / (Fintype.card k * v)))) := by
  have h1 := head_le (i := i) (c := c) (f := f) hv W R fun s hs => by obtain ⟨o, ho⟩ := hm s hs; rw [ho]; exact hY _ _ _
  have h2 := det_room (c := c) (i := i) hv hL0 hL R
  have h3 : 0 ≤ Belief.energy (filter c f v i R).1 (filter c f v i R).2 W := Gaussian.form_nonneg (filter_pos hv R).inv _
  have h4 : ∀ R : List (Step X A), along (fun _ s => (c.target i s - f s.x s.a ⬝ᵥ W) ^ 2) R = luckSq w c i R := by
    intro R
    induction R with
    | nil => rfl
    | cons s R ih =>
      simp only [luckSq, along, luck, hW] at ih ⊢
      rw [ih]; ring
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have h5 : Real.log (1 + R.length * L / (Fintype.card k * v)) ≤ Real.log (1 + N * L / (Fintype.card k * v)) :=
    Real.log_le_log (by positivity) (by have : (R.length : ℝ) ≤ N := Nat.cast_le.2 hN
                                        gcongr)
  have h6 := mul_le_mul_of_nonneg_left (h2.trans (mul_le_mul_of_nonneg_left h5 hd.le)) (by positivity : 0 ≤ 4 * Y ^ 2)
  have h7 := mul_nonneg hv.le h3
  rw [h4] at h1
  linarith

/-! ### What there is to learn about claims -/

/-- What the record leaves open along `f`, with prior weight `a / S`. Used in the bound only. -/
noncomputable def cov (f : X → A → k → ℝ) (a S : ℝ) : List (Step X A) → Matrix k k ℝ
  | [] => (S / a) • 1
  | s :: R => Belief.stepP 1 (f s.x s.a) (cov f a S R)

lemma cov_pos {a S : ℝ} (ha : 0 < a) (hS : 0 < S) : ∀ R, (cov f a S R).PosDef
  | [] => Matrix.PosDef.one.smul (div_pos hS ha)
  | _ :: R => Belief.stepP_posDef one_pos (cov_pos ha hS R)

lemma inv_unit {a S : ℝ} (ha : 0 < a) (hS : 0 < S) : ((S / a) • (1 : Matrix k k ℝ))⁻¹ = (a / S) • 1 := by
  refine Matrix.inv_eq_right_inv ?_
  rw [smul_mul_smul_comm, one_mul, div_mul_div_comm, mul_comm S a, div_self (by positivity), one_smul]

lemma cov_form {a S : ℝ} (ha : 0 < a) (hS : 0 < S) (V : k → ℝ) : ∀ R : List (Step X A),
    V ⬝ᵥ (cov f a S R)⁻¹ *ᵥ V = a / S * (V ⬝ᵥ V) + along (fun _ s => (f s.x s.a ⬝ᵥ V) ^ 2) R
  | [] => by simp [cov, inv_unit ha hS, Matrix.smul_mulVec, along]
  | s :: R => by
    have hv : vecMulVec (f s.x s.a) (f s.x s.a) *ᵥ V = (f s.x s.a ⬝ᵥ V) • f s.x s.a := by
      ext i; simp only [mulVec, dotProduct, vecMulVec_apply, Pi.smul_apply, smul_eq_mul, sum_mul]; exact sum_congr rfl fun _ _ => by ring
    rw [cov, Belief.stepP_inv one_pos (cov_pos ha hS R), Matrix.add_mulVec, dotProduct_add, cov_form ha hS V R, inv_one, one_smul, hv, dotProduct_smul, smul_eq_mul,
      dotProduct_comm V (f s.x s.a)]
    simp only [along]; ring

/-- Where claims are off linearly in `f`, an act is as new as `f` is wide under the record. -/
noncomputable def New.linear {a S : ℝ} (ha : 0 < a) (hS : 0 < S) (V : ι → k → ℝ) (hV : ∀ i, V i ⬝ᵥ V i ≤ S) (hf : ∀ i s, off w c i s = f s.x s.a ⬝ᵥ V i) : New w c a where
  u R x b := f x b ⬝ᵥ cov f a S R *ᵥ f x b
  pos R x b := Gaussian.form_nonneg (cov_pos ha hS R) _
  wide i R s := by
    have hP := (cov_pos (f := f) ha hS R).inv
    have hu := (Matrix.isUnit_iff_isUnit_det _).mp (cov_pos (f := f) ha hS R).isUnit
    have h := Gaussian.form_sq_le hP (cov f a S R *ᵥ f s.x s.a) (V i)
    have e1 : (cov f a S R)⁻¹ *ᵥ (cov f a S R *ᵥ f s.x s.a) = f s.x s.a := by rw [mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
    rw [Gaussian.symm_form hP, e1, cov_form ha hS] at h
    have h2 : a / S * (V i ⬝ᵥ V i) ≤ a := by
      have := mul_le_mul_of_nonneg_left (hV i) (div_pos ha hS).le
      rwa [div_mul_cancel₀ _ hS.ne'] at this
    have h3 : offSq w c i R = along (fun _ s => (f s.x s.a ⬝ᵥ V i) ^ 2) R := by simp only [offSq, hf]
    have h0 := Gaussian.form_nonneg (cov_pos (f := f) ha hS R) (f s.x s.a)
    rw [hf, h3, dotProduct_comm (f s.x s.a) (V i)]
    rw [dotProduct_comm (cov f a S R *ᵥ f s.x s.a) (f s.x s.a)] at h
    nlinarith

/-- A life of `N` acts can learn a logarithm for each feature. -/
lemma learned_le [Nonempty k] {a S : ℝ} (ha : 0 < a) (hS : 0 < S) (V : ι → k → ℝ) (hV : ∀ i, V i ⬝ᵥ V i ≤ S) (hf : ∀ i s, off w c i s = f s.x s.a ⬝ᵥ V i)
    (hL0 : 0 ≤ L) (hL : ∀ x a, f x a ⬝ᵥ f x a ≤ L) (R : List (Step X A)) :
    (New.linear ha hS V hV hf).learned R ≤ Fintype.card k * Real.log (1 + R.length * L * S / (Fintype.card k * a)) := by
  have h : ∀ (R : List (Step X A)) n, (New.linear ha hS V hV hf).learned R + Gaussian.room 1 L n (cov f a S R) ≤ Gaussian.room 1 L (n + R.length) ((S / a) • (1 : Matrix k k ℝ)) := by
    intro R
    induction R with
    | nil => intro n; simp [New.learned, cov, along]
    | cons s R ih =>
      intro n
      have h1 := Gaussian.room_step one_pos (hL s.x s.a) (cov_pos (f := f) ha hS R) n
      have h2 := ih (n + 1)
      rw [List.length_cons, show n + (R.length + 1) = n + 1 + R.length by ring]
      simp only [New.learned, New.linear, cov, along, div_one] at h1 h2 ⊢
      linarith
  have h1 := h R 0
  have h2 := Gaussian.room_nonneg one_pos hL0 (cov_pos (f := f) ha hS R) 0
  refine (by linarith : _ ≤ Gaussian.room 1 L (0 + R.length) ((S / a) • (1 : Matrix k k ℝ))).trans (le_of_eq ?_)
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  rw [Gaussian.room, inv_unit ha hS, Matrix.det_smul, Matrix.det_one, mul_one, Real.log_pow, Matrix.trace_smul, Matrix.trace_one, smul_eq_mul, zero_add, ← mul_add,
    ← Real.log_mul (by positivity) (by positivity)]
  congr 2
  field_simp

/-- **Claims, a Kalman filter beside them, one life.** `G` is what the filter pays to learn; nothing is left to assume of the second head but that mean targets are linear in its features. -/
theorem kalman_life [Fintype ι] [Nonempty k] {g : Head X A ι} (hg : g = kalman c f v Y) {p : ι → ℝ} {b D η ε ζ S : ℝ} {pick : List (Step X A) → ι} {N : ℕ} (hv : 0 < v) (hL0 : 0 ≤ L)
    (hL : ∀ x a, f x a ⬝ᵥ f x a ≤ L) (hY : ∀ i x a o, |c.target i (w.step x a o)| ≤ Y) {F : ι → k → ℝ} (hF : ∀ i x a, mid w c i x a = f x a ⬝ᵥ F i) (hS : ∀ i, F i ⬝ᵥ F i ≤ S)
    (hS0 : 0 ≤ S) (hp0 : ∀ i, 0 ≤ p i) {i₀ : ι} (h0 : ∀ s, |off w c i₀ s| ≤ ζ) {B M J : ℝ} (hB : 0 < B) (hM0 : 0 ≤ M) (hη : 0 < η) (hb : 0 < b) (hε : 0 ≤ ε)
    (hpi : ∑ i, Real.exp (-p i / (4 * B ^ 2)) ≤ 1) (hp : ∀ R j, score c g p η j R ≤ score c g p η (pick R) R + ε) (hl : ∀ i x a o, |luck w c i (w.step x a o)| ≤ B)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M)
    {G : ℝ} (hG : G = v * S + 4 * Y ^ 2 * (Fintype.card k * Real.log (1 + N * L / (Fintype.card k * v)))) (hr : ∀ i s, off w c i s ^ 2 ≤ b + G)
    (W : New w c (b + G)) (hJ : ∀ R : List (Step X A), R.length = N → W.learned R ≤ J) (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (UntilWrong.tot Step.r) N [] x₀ - w.mean (live c g p pick (b + G)) (UntilWrong.tot Step.r) N [] x₀
      ≤ D * (2 * J + 2) + N * (η * (25 / 12 * (b + G) + debt p b ζ N i₀) + ε + ζ) + 9 / 2 * J / η + N * (M + B) * (3 * Real.exp (-b / (4 * B ^ 2))) := by
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  refine one_life (fun R hN hm i => ?_) (by rw [hG]; have := Real.log_nonneg (show 1 ≤ 1 + N * L / (Fintype.card k * v) from le_add_of_nonneg_right (by positivity)); positivity)
    hp0 h0 hB hM0 hη hb hε hpi hp hl hD hM hr W hJ x₀ π
  have h1 := learns (i := i) hv hL0 hL (hY i) (hF i) hN hm
  have h2 := mul_le_mul_of_nonneg_left (hS i) hv.le
  rw [hg, hG]; linarith [hp0 i]

end SecondHead
end Bamdp

#print axioms Bamdp.SecondHead.kalman_life
#print axioms Bamdp.SecondHead.learned_le

#print axioms Bamdp.SecondHead.learns
