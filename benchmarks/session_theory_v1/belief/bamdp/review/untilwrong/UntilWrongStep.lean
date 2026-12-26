import BamdpOwnStep

/-!
# Reading `BamdpOwnStep`

* `true_error`: keys, steps and noise law all chosen on the record, any true weights. `|w - m|²` pays for the true errors at the keys taken. No prior, no `C`, no honest doubt.
* `fixed_true`: one small step `β`: `β ∑ E (f · (w - m))² ≤ |w - m₀|² + N β² B V`. `floor_true`: the same order for `own_step` with a floor `β` under it.
* `tuned`: a fixed step has the bound of `spent` too, without `C`, if `N` is known.
* `every_step`: on keys that turn, given beforehand, **every** choice of steps reads `√(c V N)` in all, up to a constant.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace UntilWrongStep
open HeldPlan OwnDoubt OwnStep

variable {k : Type*} [Fintype k] [DecidableEq k] {V B : ℝ}

/-! ### The true error, keys chosen on the record -/

/-- An agent on its record of pays: the key it takes, and the step, which may look at `C` too. The noise after each record is any law on finitely many points. -/
structure Agent (k Ω : Type*) where
  key : List ℝ → k → ℝ
  step : List ℝ → Matrix k k ℝ → (k → ℝ) → ℝ
  p : List ℝ → Ω → ℝ
  η : List ℝ → Ω → ℝ

variable {Ω : Type*} [Fintype Ω]

/-- The mean over noise of `∑ G (step) (key) (f · (w - m))` over the next `n` pays. `e = w - m` is what the memory has wrong, `r` the record, `C` what `moved` makes of the claim with the steps truly made. -/
noncomputable def mean (A : Agent k Ω) (w : k → ℝ) (V : ℝ) (G : ℝ → (k → ℝ) → ℝ → ℝ) : ℕ → List ℝ → (k → ℝ) → Matrix k k ℝ → ℝ
  | 0, _, _, _ => 0
  | n + 1, r, e, C =>
    let f := A.key r
    let β := A.step r C f
    G β f (f ⬝ᵥ e) + ∑ ω, A.p r ω * mean A w V G n ((f ⬝ᵥ w + A.η r ω) :: r) (e - (β * (f ⬝ᵥ e + A.η r ω)) • f) (moved β V C f)

/-- Noise of mean nought and mean square at most `V`, given the record. -/
structure Fair (A : Agent k Ω) (V : ℝ) : Prop where
  pos : ∀ r ω, 0 ≤ A.p r ω
  one : ∀ r, ∑ ω, A.p r ω = 1
  mid : ∀ r, ∑ ω, A.p r ω * A.η r ω = 0
  sq : ∀ r, ∑ ω, A.p r ω * A.η r ω ^ 2 ≤ V

/-- The write is the memory's own: `w - m'` for `m' = m + β (y - f · m) f`. -/
lemma write (w m f : k → ℝ) (β y : ℝ) : w - (m + (β * (y - f ⬝ᵥ m)) • f) = (w - m) - (β * (f ⬝ᵥ (w - m) + (y - f ⬝ᵥ w))) • f := by
  rw [dotProduct_sub, show f ⬝ᵥ w - f ⬝ᵥ m + (y - f ⬝ᵥ w) = y - f ⬝ᵥ m by ring]; abel

/-- One write, in the mean. -/
lemma one_write {A : Agent k Ω} (h : Fair A V) (r : List ℝ) (e f : k → ℝ) (β : ℝ) :
    ∑ ω, A.p r ω * ((e - (β * (f ⬝ᵥ e + A.η r ω)) • f) ⬝ᵥ (e - (β * (f ⬝ᵥ e + A.η r ω)) • f)) ≤ e ⬝ᵥ e - β * (2 - β * (f ⬝ᵥ f)) * (f ⬝ᵥ e) ^ 2 + β ^ 2 * (f ⬝ᵥ f) * V := by
  have e1 : ∀ ω, A.p r ω * ((e - (β * (f ⬝ᵥ e + A.η r ω)) • f) ⬝ᵥ (e - (β * (f ⬝ᵥ e + A.η r ω)) • f)) =
      (e ⬝ᵥ e - β * (2 - β * (f ⬝ᵥ f)) * (f ⬝ᵥ e) ^ 2) * A.p r ω + (2 * β ^ 2 * (f ⬝ᵥ f) * (f ⬝ᵥ e) - 2 * β * (f ⬝ᵥ e)) * (A.p r ω * A.η r ω) + β ^ 2 * (f ⬝ᵥ f) * (A.p r ω * A.η r ω ^ 2) := fun ω => by
    simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm e f]; ring
  rw [sum_congr rfl fun ω _ => e1 ω, sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum, h.one, h.mid]
  have := mul_le_mul_of_nonneg_left (h.sq r) (mul_nonneg (sq_nonneg β) (dot_nonneg f)); linarith

/-- A potential `|e|² + Q C` that pays `G` at each step but for `b` pays all of it but for `n b`. -/
lemma pot {A : Agent k Ω} (h : Fair A V) (w : k → ℝ) {G : ℝ → (k → ℝ) → ℝ → ℝ} {Q : Matrix k k ℝ → ℝ} {I : Matrix k k ℝ → Prop} {b : ℝ} (hQ : ∀ C, I C → 0 ≤ Q C)
    (hI : ∀ r C, I C → I (moved (A.step r C (A.key r)) V C (A.key r)))
    (hG : ∀ r C, I C → ∀ x, let f := A.key r; let β := A.step r C f; G β f x + (Q (moved β V C f) - Q C) + β ^ 2 * (f ⬝ᵥ f) * V ≤ β * (2 - β * (f ⬝ᵥ f)) * x ^ 2 + b) :
    ∀ n r e C, I C → mean A w V G n r e C ≤ e ⬝ᵥ e + Q C + n * b
  | 0, r, e, C, hC => by simpa [mean] using add_nonneg (dot_nonneg e) (hQ C hC)
  | n + 1, r, e, C, hC => by
    have h1 := hG r C hC (A.key r ⬝ᵥ e)
    have h2 := one_write h r e (A.key r) (A.step r C (A.key r))
    simp only [mean] at h1 ⊢
    set f := A.key r
    set β := A.step r C f
    have h3 : ∑ ω, A.p r ω * mean A w V G n ((f ⬝ᵥ w + A.η r ω) :: r) (e - (β * (f ⬝ᵥ e + A.η r ω)) • f) (moved β V C f) ≤
        ∑ ω, (A.p r ω * ((e - (β * (f ⬝ᵥ e + A.η r ω)) • f) ⬝ᵥ (e - (β * (f ⬝ᵥ e + A.η r ω)) • f)) + (Q (moved β V C f) + n * b) * A.p r ω) := sum_le_sum fun ω _ => by
      have := mul_le_mul_of_nonneg_left (pot h w hQ hI hG n ((f ⬝ᵥ w + A.η r ω) :: r) (e - (β * (f ⬝ᵥ e + A.η r ω)) • f) (moved β V C f) (hI r C hC)) (h.pos r ω)
      linarith
    rw [sum_add_distrib, ← mul_sum, h.one] at h3
    push_cast; linarith

/-- **The true error needs no honest doubt.** Any true `w`, keys and steps chosen on the record by whatever, noise of mean nought given the record: the true errors at the keys taken, each times `β (2 - β |f|²)`, come to at most `|w - m₀|²` and what the noise puts in, in the mean. -/
theorem true_error {A : Agent k Ω} (h : Fair A V) (w e : k → ℝ) (C : Matrix k k ℝ) (n : ℕ) :
    mean A w V (fun β f x => β * (2 - β * (f ⬝ᵥ f)) * x ^ 2 - β ^ 2 * (f ⬝ᵥ f) * V) n [] e C ≤ e ⬝ᵥ e := by
  have := pot h w (G := fun β f x => β * (2 - β * (f ⬝ᵥ f)) * x ^ 2 - β ^ 2 * (f ⬝ᵥ f) * V) (Q := fun _ => 0) (I := fun _ => True) (b := 0) (fun _ _ => le_rfl) (fun _ _ _ => trivial) (fun r C _ x => by simp) n [] e C trivial
  simpa using this

lemma mean_scale (A : Agent k Ω) (w : k → ℝ) (V a : ℝ) (G : ℝ → (k → ℝ) → ℝ → ℝ) : ∀ n r e C, mean A w V (fun β f x => a * G β f x) n r e C = a * mean A w V G n r e C
  | 0, _, _, _ => by simp [mean]
  | n + 1, r, e, C => by simp only [mean, mean_scale A w V a G n, mul_add, mul_sum]; congr 1; exact sum_congr rfl fun ω _ => by ring

/-- **One small step for all pays**, `β B ≤ 1`: `∑ E (f · (w - m))² ≤ |w - m₀|² / β + N β B V`, whoever picks the keys. At `β = |w - m₀| / √(B V N)` that is `2 √(B |w - m₀|² V N)`. -/
theorem fixed_true {A : Agent k Ω} (h : Fair A V) (hV : 0 ≤ V) {β : ℝ} (h0 : 0 < β) (h1 : β * B ≤ 1) (hs : ∀ r C f, A.step r C f = β) (hf : ∀ r, A.key r ⬝ᵥ A.key r ≤ B) (w e : k → ℝ) (C : Matrix k k ℝ) (n : ℕ) :
    mean A w V (fun _ _ x => x ^ 2) n [] e C ≤ e ⬝ᵥ e / β + n * (β * B * V) := by
  have := pot h w (G := fun _ _ x => β * x ^ 2) (Q := fun _ => 0) (I := fun _ => True) (b := β ^ 2 * B * V) (fun _ _ => le_rfl) (fun _ _ _ => trivial) (fun r C _ x => by
    simp only [hs]
    have h2 := mul_le_mul_of_nonneg_left (hf r) h0.le
    have h3 : 0 ≤ β * x ^ 2 * (1 - β * (A.key r ⬝ᵥ A.key r)) := mul_nonneg (by positivity) (by linarith)
    have h4 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hf r) (sq_nonneg β)) hV
    linarith) n [] e C trivial
  rw [mean_scale] at this
  rw [← mul_le_mul_iff_right₀ h0]; refine this.trans (le_of_eq ?_); field_simp; ring

/-- **`own_step` with a floor `β` under it**, `β B ≤ 1`: the doubt `C` may be as false as it likes about the error, its trace only pays for the steps above the floor. -/
theorem floor_true {A : Agent k Ω} (h : Fair A V) (hV : 0 < V) {β : ℝ} (h0 : 0 < β) (h1 : β * B ≤ 1) (hs : ∀ r C f, A.step r C f = max (pace V C f 1) β) (hf : ∀ r, A.key r ⬝ᵥ A.key r ≤ B) (w e : k → ℝ) {C : Matrix k k ℝ} (hC : Pos C) (n : ℕ) :
    mean A w V (fun _ _ x => x ^ 2) n [] e C ≤ (e ⬝ᵥ e + C.trace) / β + n * (2 * β * B * V) := by
  have := pot h w (G := fun _ _ x => β * x ^ 2) (Q := fun C => C.trace) (I := Pos) (b := 2 * (β ^ 2 * B * V)) (fun _ hC => hC.trace) (fun r C hC => hC.moved hV.le _ _) (fun r C hC x => by
    simp only [hs]
    set f := A.key r
    have hL : f ⬝ᵥ f ≤ B := hf r
    have hL0 : 0 ≤ f ⬝ᵥ f := dot_nonneg f
    have q0 := hC f
    have h4 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hL (sq_nonneg β)) hV.le
    have hb : 0 ≤ β ^ 2 * B * V := le_trans (by positivity) h4
    rw [trace_moved]
    have hp := pace_len (V := V) (C := C) (f := f)
    set q := f ⬝ᵥ C *ᵥ f
    rcases le_total β (pace V C f 1) with hm | hm
    · rw [max_eq_left hm]
      set b := pace V C f 1
      have hb0 : 0 < b := h0.trans_le hm
      have hf0 : f ≠ 0 := fun h => by
        have : b = 0 := by simp only [b, pace, h, zero_dotProduct, zero_mul, div_zero]
        exact hb0.ne' this
      have ht := hp hf0 1
      rw [one_mul] at ht
      have hK : 0 < V + q := by linarith
      have hle : b * (f ⬝ᵥ f) ≤ 1 := by rw [ht, div_le_one hK]; linarith
      have e1 : b ^ 2 * (f ⬝ᵥ f) * (V + q) = b * q := by
        calc _ = b * ((b * (f ⬝ᵥ f)) * (V + q)) := by ring
          _ = _ := by rw [ht, div_mul_cancel₀ _ hK.ne']
      have h5 : 0 ≤ x ^ 2 * (b * (1 - b * (f ⬝ᵥ f)) + (b - β)) := mul_nonneg (sq_nonneg x) (add_nonneg (mul_nonneg hb0.le (by linarith)) (by linarith))
      have h6 : 0 ≤ b ^ 2 * (f ⬝ᵥ f) * q := by positivity
      have h7 : b ^ 2 * (f ⬝ᵥ f) * (V + q) = b ^ 2 * (f ⬝ᵥ f) * V + b ^ 2 * (f ⬝ᵥ f) * q := by ring
      nlinarith
    · rw [max_eq_right hm]
      have hle := mul_le_mul_of_nonneg_left hL h0.le
      have h5 : 0 ≤ x ^ 2 * (β * (1 - β * (f ⬝ᵥ f))) := mul_nonneg (sq_nonneg x) (mul_nonneg h0.le (by linarith))
      have h6 : 0 ≤ β * q * (1 - β * (f ⬝ᵥ f)) := mul_nonneg (by positivity) (by linarith)
      have h8 : 0 ≤ β * q := by positivity
      nlinarith) n [] e C hC
  rw [mean_scale] at this
  rw [← mul_le_mul_iff_right₀ h0]; refine this.trans (le_of_eq ?_); field_simp

/-! ### Any steps, keys given beforehand -/

/-- What is read in all, for keys with any steps `(f, β)`. -/
noncomputable def reads (V : ℝ) : Matrix k k ℝ → List ((k → ℝ) × ℝ) → ℝ
  | _, [] => 0
  | C, f :: l => f.1 ⬝ᵥ C *ᵥ f.1 + reads V (moved f.2 V C f.1) l

/-- What is claimed after them. -/
noncomputable def left (V : ℝ) : Matrix k k ℝ → List ((k → ℝ) × ℝ) → Matrix k k ℝ
  | C, [] => C
  | C, f :: l => left V (moved f.2 V C f.1) l

/-- **A fixed step does what `spent` says**, if `N` is known: `β ∑ q ≤ tr C₀ + N β² B V`. At `β = √(tr C₀ / (B V N))` that is `2 √(T V N)`, and `C` isn't needed. -/
theorem tuned (hV : 0 ≤ V) {β : ℝ} (h0 : 0 ≤ β) (h1 : β * B ≤ 1) : ∀ (l : List ((k → ℝ) × ℝ)) (C : Matrix k k ℝ), Pos C → (∀ f ∈ l, f.1 ⬝ᵥ f.1 ≤ B ∧ f.2 = β) →
    β * reads V C l ≤ C.trace + l.length * (β ^ 2 * B * V)
  | [], C, hC, _ => by simpa [reads] using hC.trace
  | f :: l, C, hC, h => by
    obtain ⟨h2, h3⟩ := h f List.mem_cons_self
    have h4 := tuned hV h0 h1 l _ (hC.moved hV f.2 f.1) fun g hg => h g (List.mem_cons_of_mem _ hg)
    rw [trace_moved, h3] at h4
    have q0 := hC f.1
    have h5 := mul_le_mul_of_nonneg_left h2 h0
    have h6 : 0 ≤ β * (f.1 ⬝ᵥ C *ᵥ f.1) * (1 - β * (f.1 ⬝ᵥ f.1)) := mul_nonneg (by positivity) (by linarith)
    have h7 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h2 (sq_nonneg β)) hV
    rw [reads, h3]; simp only [List.length_cons]; push_cast; linarith

/-- What no plain write can hide: `‖L x‖²` is part of the claim at `x`. `L` is what the steps leave of the first doubt, the noise left out. -/
def Under (L : (k → ℝ) →ₗ[ℝ] EuclideanSpace ℝ k) (C : Matrix k k ℝ) : Prop := ∀ x, ‖L x‖ ^ 2 ≤ x ⬝ᵥ C *ᵥ x

lemma Under.pos {L : (k → ℝ) →ₗ[ℝ] EuclideanSpace ℝ k} {C : Matrix k k ℝ} (h : Under L C) : Pos C := fun x => (sq_nonneg _).trans (h x)

/-- `L` after one write. -/
noncomputable def pull (L : (k → ℝ) →ₗ[ℝ] EuclideanSpace ℝ k) (β : ℝ) (f : k → ℝ) : (k → ℝ) →ₗ[ℝ] EuclideanSpace ℝ k where
  toFun x := L (x - (β * (f ⬝ᵥ x)) • f)
  map_add' x y := by rw [← map_add]; congr 1; rw [dotProduct_add, mul_add, add_smul]; abel
  map_smul' a x := by rw [RingHom.id_apply, ← map_smul]; congr 1; rw [dotProduct_smul, smul_eq_mul, smul_sub, smul_smul]; congr 2; ring

lemma Under.moved {L : (k → ℝ) →ₗ[ℝ] EuclideanSpace ℝ k} {C : Matrix k k ℝ} (h : Under L C) (hV : 0 ≤ V) (β : ℝ) (f : k → ℝ) : Under (pull L β f) (moved β V C f) := fun x => by
  rw [moved_form]; have := h (x - (β * (f ⬝ᵥ x)) • f)
  have h2 : 0 ≤ β ^ 2 * V * (f ⬝ᵥ x) ^ 2 := by positivity
  simp only [pull, LinearMap.coe_mk, AddHom.coe_mk]; linarith

/-- One key, any steps from 0 to 2: what is left of the first doubt there was read each time; at right angles nothing was done. -/
lemma block {f : k → ℝ} (hV : 0 ≤ V) (hf : f ⬝ᵥ f = 1) : ∀ (l : List ((k → ℝ) × ℝ)) (L : (k → ℝ) →ₗ[ℝ] EuclideanSpace ℝ k) (C : Matrix k k ℝ), Under L C → (∀ u ∈ l, u.1 = f ∧ 0 ≤ u.2 ∧ u.2 ≤ 2) →
    ∃ L', Under L' (left V C l) ∧ (∀ g, f ⬝ᵥ g = 0 → L' g = L g) ∧ l.length * ‖L' f‖ ^ 2 ≤ reads V C l ∧ ‖L' f‖ ≤ ‖L f‖
  | [], L, C, h, _ => ⟨L, h, fun _ _ => rfl, by simp [reads], le_rfl⟩
  | u :: l, L, C, h, hu => by
    obtain ⟨h1, h2, h3⟩ := hu u List.mem_cons_self
    obtain ⟨L', h4, h5, h6, h7⟩ := block hV hf l _ _ (h.moved hV u.2 u.1) fun v hv => hu v (List.mem_cons_of_mem _ hv)
    have e : pull L u.2 u.1 f = (1 - u.2) • L f := by
      simp only [pull, LinearMap.coe_mk, AddHom.coe_mk, h1, hf, mul_one]; rw [← map_smul, sub_smul, one_smul]
    have h8 : ‖pull L u.2 u.1 f‖ ≤ ‖L f‖ := by
      rw [e, norm_smul, Real.norm_eq_abs]
      exact mul_le_of_le_one_left (norm_nonneg _) (abs_le.2 ⟨by linarith, by linarith⟩)
    refine ⟨L', h4, fun g hg => ?_, ?_, h7.trans h8⟩
    · rw [h5 g hg]; simp [pull, h1, hg]
    · have h9 := h f
      have h10 : ‖L' f‖ ^ 2 ≤ ‖L f‖ ^ 2 := pow_le_pow_left₀ (norm_nonneg _) (h7.trans h8) 2
      rw [reads, List.length_cons, h1]; rw [h1] at h6; push_cast; linarith

/-- One key, any steps at all: from `a` on `n` pays read `n a V / (V + n a)` at least. -/
lemma toll {f : k → ℝ} (hV : 0 < V) (hf : f ⬝ᵥ f = 1) : ∀ (l : List ((k → ℝ) × ℝ)) (C : Matrix k k ℝ) (a : ℝ), Pos C → 0 ≤ a → a ≤ f ⬝ᵥ C *ᵥ f → (∀ u ∈ l, u.1 = f) →
    l.length * a * V / (V + l.length * a) ≤ reads V C l
  | [], C, a, _, _, _, _ => by simp [reads]
  | u :: l, C, a, hC, ha, h, hu => by
    have h1 := hu u List.mem_cons_self
    have hK : 0 < V + a := by linarith
    have h2 : a * V / (V + a) ≤ f ⬝ᵥ OwnDoubt.moved u.2 V C u.1 *ᵥ f := by
      rw [h1, moved_form, hf, mul_one, show f - u.2 • f = (1 - u.2) • f by rw [sub_smul, one_smul], mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, div_le_iff₀ hK]
      have h3 := mul_le_mul_of_nonneg_left h (mul_nonneg (sq_nonneg (1 - u.2)) hK.le)
      nlinarith [sq_nonneg ((V + a) * u.2 - a)]
    have h3 := toll hV hf l _ (a * V / (V + a)) (hC.moved hV.le u.2 u.1) (by positivity) h2 fun v hv => hu v (List.mem_cons_of_mem _ hv)
    have hn : (0 : ℝ) ≤ l.length := Nat.cast_nonneg _
    rw [reads, h1]; rw [h1] at h3
    simp only [List.length_cons]; push_cast
    set n : ℝ := (l.length : ℝ)
    have e : n * (a * V / (V + a)) * V / (V + n * (a * V / (V + a))) = n * a * V / (V + (n + 1) * a) := by
      have h5 : V + n * (a * V / (V + a)) = V * (V + (n + 1) * a) / (V + a) := by field_simp; ring
      rw [h5]; field_simp
    rw [e] at h3
    have h6 : (n + 1) * a * V / (V + (n + 1) * a) ≤ a + n * a * V / (V + (n + 1) * a) := by
      have : 0 < V + (n + 1) * a := by positivity
      have e3 : (a + n * a * V / (V + (n + 1) * a)) * (V + (n + 1) * a) = a * (V + (n + 1) * a) + n * a * V := by rw [add_mul a, div_mul_cancel₀ _ this.ne']
      rw [div_le_iff₀ this, e3]; nlinarith [mul_nonneg ha (by positivity : 0 ≤ (n + 1) * a)]
    linarith

lemma reads_append : ∀ (l l' : List ((k → ℝ) × ℝ)) (C : Matrix k k ℝ), reads V C (l ++ l') = reads V C l + reads V (left V C l) l'
  | [], _, _ => by simp [reads, left]
  | _ :: l, l', _ => by simp only [List.cons_append, reads, left, reads_append l l']; ring

lemma reads_nonneg (hV : 0 ≤ V) : ∀ (l : List ((k → ℝ) × ℝ)) (C : Matrix k k ℝ), Pos C → 0 ≤ reads V C l
  | [], _, _ => le_rfl
  | f :: l, _, hC => add_nonneg (hC f.1) (reads_nonneg hV l _ (hC.moved hV _ _))

/-- The keys: `M` times one direction, then a small turn, `K` times over. -/
noncomputable def turns (M : ℕ) (s t : ℝ) : ℕ → (k → ℝ) → (k → ℝ) → List (k → ℝ)
  | 0, _, _ => []
  | K + 1, f, g => List.replicate M f ++ turns M s t K (t • f + s • g) (t • g - s • f)

lemma turns_length (M : ℕ) (s t : ℝ) : ∀ (K : ℕ) (f g : k → ℝ), (turns M s t K f g).length = K * M
  | 0, _, _ => by simp [turns]
  | K + 1, f, g => by rw [turns, List.length_append, List.length_replicate, turns_length M s t K]; ring

/-- Two directions of length 1 at right angles, turned. -/
lemma turned {s t : ℝ} (hst : s ^ 2 + t ^ 2 = 1) {f g : k → ℝ} (hf : f ⬝ᵥ f = 1) (hg : g ⬝ᵥ g = 1) (hfg : f ⬝ᵥ g = 0) :
    (t • f + s • g) ⬝ᵥ (t • f + s • g) = 1 ∧ (t • g - s • f) ⬝ᵥ (t • g - s • f) = 1 ∧ (t • f + s • g) ⬝ᵥ (t • g - s • f) = 0 := by
  have hgf : g ⬝ᵥ f = 0 := by rw [dotProduct_comm, hfg]
  refine ⟨?_, ?_, ?_⟩ <;> simp only [add_dotProduct, dotProduct_add, sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, hf, hg, hfg, hgf] <;> linarith

lemma turns_one {s t : ℝ} (M : ℕ) (hst : s ^ 2 + t ^ 2 = 1) : ∀ (K : ℕ) (f g : k → ℝ), f ⬝ᵥ f = 1 → g ⬝ᵥ g = 1 → f ⬝ᵥ g = 0 → ∀ u ∈ turns M s t K f g, u ⬝ᵥ u = 1
  | 0, _, _, _, _, _ => by simp [turns]
  | K + 1, f, g, hf, hg, hfg => fun u hu => by
    rcases List.mem_append.1 hu with h | h
    · rw [List.eq_of_mem_replicate h]; exact hf
    · obtain ⟨h1, h2, h3⟩ := turned hst hf hg hfg
      exact turns_one M hst K _ _ h1 h2 h3 u h

/-- The count. `r` is what is left of the first doubt at right angles to the key. Two blocks one after the other pay `V / 2` between them, or `r` has been paid down. -/
lemma turning_steps {c s t : ℝ} {M : ℕ} (hV : 0 < V) (hc : 0 < c) (hM : 0 < M) (hs : 0 < s) (ht : 1 - s ^ 2 ≤ t) (ht0 : 0 ≤ t) (hst : s ^ 2 + t ^ 2 = 1) (hsM : s ^ 2 * (c ^ 2 * M) = 16 * V) :
    ∀ (K : ℕ) (l : List ((k → ℝ) × ℝ)) (f g : k → ℝ) (L : (k → ℝ) →ₗ[ℝ] EuclideanSpace ℝ k) (C : Matrix k k ℝ) (r G : ℝ), l.map Prod.fst = turns M s t K f g → (∀ u ∈ l, 0 ≤ u.2 ∧ u.2 ≤ 2) →
      f ⬝ᵥ f = 1 → g ⬝ᵥ g = 1 → f ⬝ᵥ g = 0 → Under L C → r ≤ ‖L g‖ → r ≤ c → c / 2 + K * (3 / 2 * s ^ 2 * c) + G / (2 * c * M) ≤ r → reads V C l < G →
      K * (V / 4) - V / 4 ≤ reads V C l ∧ (V / M ≤ f ⬝ᵥ C *ᵥ f → K * (V / 4) ≤ reads V C l)
  | 0, l, f, g, L, C, r, G, _, _, _, _, _, hL, _, _, _, _ => by
    have := reads_nonneg hV.le l C hL.pos
    constructor <;> intros <;> push_cast <;> linarith
  | K + 1, l, f, g, L, C, r, G, hl, hu, hf, hg, hfg, hL, hr, hrc, hrG, hG => by
    obtain ⟨l₁, l₂, rfl, h1, h2⟩ := List.map_eq_append_iff.1 hl
    have hlen : l₁.length = M := by rw [← List.length_map (f := Prod.fst), h1, List.length_replicate]
    have hkey : ∀ u ∈ l₁, u.1 = f := fun u hu => List.eq_of_mem_replicate (h1 ▸ List.mem_map_of_mem hu)
    obtain ⟨L', h3, h4, h5, -⟩ := block hV.le hf l₁ L C hL fun u hv => ⟨hkey u hv, hu u (List.mem_append_left _ hv)⟩
    obtain ⟨h6, h7, h8⟩ := turned hst hf hg hfg
    have hMr : (0 : ℝ) < M := by exact_mod_cast hM
    rw [reads_append] at hG ⊢
    set P := reads V C l₁
    have hP : 0 ≤ P := reads_nonneg hV.le l₁ C hL.pos
    have hQ : 0 ≤ reads V (left V C l₁) l₂ := reads_nonneg hV.le l₂ _ h3.pos
    set e := ‖L' f‖
    have he : 0 ≤ e := norm_nonneg _
    rw [hlen] at h5
    have ht1 : t ≤ 1 := by nlinarith
    have hK0 : (0 : ℝ) ≤ K := Nat.cast_nonneg _
    -- what is left after the turn, at right angles and at the key
    have h9 : t * r - s * e ≤ ‖L' (t • g - s • f)‖ := by
      rw [map_sub, map_smul, map_smul, h4 g hfg]
      refine le_trans ?_ (norm_sub_norm_le _ _)
      rw [norm_smul, norm_smul, Real.norm_of_nonneg ht0, Real.norm_of_nonneg hs.le]
      have := mul_le_mul_of_nonneg_left hr ht0; linarith
    have h10 : s * r - e ≤ ‖L' (t • f + s • g)‖ := by
      rw [map_add, map_smul, map_smul, h4 g hfg, add_comm]
      refine le_trans ?_ (norm_sub_le_norm_add _ _)
      rw [norm_smul, norm_smul, Real.norm_of_nonneg ht0, Real.norm_of_nonneg hs.le]
      have := mul_le_mul_of_nonneg_left hr hs.le
      have := mul_le_of_le_one_left he ht1; linarith
    -- `s e` is paid for
    have h11 : s * e ≤ P / (2 * c * M) + s ^ 2 * c / 2 := by
      have h12 : e ^ 2 ≤ P / M := by rw [le_div_iff₀ hMr]; linarith
      have h13 : P / (2 * c * M) = P / M / (2 * c) := by field_simp
      rw [h13]
      have h14 : e ^ 2 / (2 * c) ≤ P / M / (2 * c) := by gcongr
      have h15 : s * e ≤ e ^ 2 / (2 * c) + s ^ 2 * c / 2 := by
        have : e ^ 2 / (2 * c) + s ^ 2 * c / 2 - s * e = (e - s * c) ^ 2 / (2 * c) := by field_simp; ring
        have : 0 ≤ (e - s * c) ^ 2 / (2 * c) := by positivity
        linarith
      linarith
    have hG0 : 0 < G := by linarith
    have hr2 : c / 2 ≤ r := by
      have : 0 ≤ ((K + 1 : ℕ) : ℝ) * (3 / 2 * s ^ 2 * c) + G / (2 * c * M) := by positivity
      linarith
    have h16 : r - s ^ 2 * c ≤ t * r := by nlinarith [mul_le_mul_of_nonneg_left hrc (sq_nonneg s), mul_le_mul_of_nonneg_right ht (by linarith : 0 ≤ r)]
    obtain ⟨h17, h18⟩ := turning_steps hV hc hM hs ht ht0 hst hsM K l₂ _ _ L' (left V C l₁) (t * r - s * e) (G - P) h2 (fun u hv => hu u (List.mem_append_right _ hv)) h6 h7 h8 h3 h9
      (by nlinarith [mul_nonneg hs.le he]) (by push_cast at hrG; rw [sub_div]; linarith) (by linarith)
    have h19 : V / M ≤ f ⬝ᵥ C *ᵥ f → V / 2 ≤ P := fun h => by
      have := toll hV hf l₁ C (V / M) hL.pos (by positivity) h hkey
      rw [hlen, mul_div_cancel₀ _ hMr.ne'] at this
      refine le_trans (le_of_eq ?_) this; field_simp; norm_num
    by_cases hP2 : V / 2 ≤ P
    · push_cast; exact ⟨by linarith, fun _ => by linarith⟩
    · push Not at hP2
      have h20 : V / M ≤ (t • f + s • g) ⬝ᵥ left V C l₁ *ᵥ (t • f + s • g) := by
        refine le_trans ?_ (h3 _)
        have h21 : e ^ 2 ≤ V / M / 2 := by rw [div_div, le_div_iff₀ (by positivity)]; linarith
        have h22 : 4 * (V / M) ≤ (s * r) ^ 2 := by
          have : (s * (c / 2)) ^ 2 = 4 * (V / M) := by field_simp; linarith
          rw [← this]; gcongr
        have hVM : 0 < V / M := by positivity
        have hsr : 0 ≤ s * r := by nlinarith
        have h23 : e ≤ s * r / 2 := by nlinarith
        have h24 : V / M ≤ (s * r - e) ^ 2 := by nlinarith
        exact h24.trans (pow_le_pow_left₀ (by linarith) h10 2)
      have := h18 h20
      push_cast; exact ⟨by linarith, fun h => by linarith [h19 h]⟩

/-- **`√N` is what every plain write pays where keys turn**, not `own_step` alone. For each `K` (`N = K ⌈96 V K / c⌉`, so for lives as long as one likes) there are `N` keys of length 1, given beforehand, at which any steps from 0 to 2, chosen with all of them known, read `√(c V N) / 56` in all. -/
theorem every_step {c : ℝ} (hc : 0 < c) (hV : 0 < V) (hk : 2 ≤ Fintype.card k) {K : ℕ} (hK : 0 < K) (hcK : c ≤ 96 * V * K) :
    ∃ keys : List (k → ℝ), keys.length = K * ⌈96 * V * K / c⌉₊ ∧ (∀ f ∈ keys, f ⬝ᵥ f = 1) ∧
      ∀ l : List ((k → ℝ) × ℝ), l.map Prod.fst = keys → (∀ u ∈ l, 0 ≤ u.2 ∧ u.2 ≤ 2) → √(c * V * keys.length) / 56 ≤ reads V (c • (1 : Matrix k k ℝ)) l := by
  have hK1 : (1 : ℝ) ≤ K := by exact_mod_cast hK
  obtain ⟨i, j, hij⟩ := Fintype.exists_pair_of_one_lt_card (by omega : 1 < Fintype.card k)
  set M := ⌈96 * V * K / c⌉₊ with hM
  have hM1 : 96 * V * K / c ≤ M := Nat.le_ceil _
  have hM0 : 0 < M := Nat.ceil_pos.2 (by positivity)
  have hMr : (0 : ℝ) < M := by exact_mod_cast hM0
  have hMc : 96 * V * K ≤ M * c := by rwa [div_le_iff₀ hc] at hM1
  have hM2 : (M : ℝ) * c ≤ 192 * V * K := by
    have h1 : (M : ℝ) < 96 * V * K / c + 1 := Nat.ceil_lt_add_one (by positivity)
    have h2 := mul_le_mul_of_nonneg_right h1.le hc.le
    rw [add_mul, div_mul_cancel₀ _ hc.ne'] at h2; linarith
  have hq : √c ^ 2 = c := Real.sq_sqrt hc.le
  have hq0 : 0 < √c := Real.sqrt_pos.2 hc
  set s := √(16 * V / (c * M)) with hs
  have hs0 : 0 < s := Real.sqrt_pos.2 (by positivity)
  have hs2 : s ^ 2 = 16 * V / (c * M) := Real.sq_sqrt (by positivity)
  have hsM : s ^ 2 * (c * M) = 16 * V := by rw [hs2]; field_simp
  have hsK : 6 * K * s ^ 2 ≤ 1 := by
    rw [hs2, mul_div_assoc', div_le_one (by positivity)]; linarith
  have hs1 : s ^ 2 ≤ 1 := by nlinarith [sq_nonneg s]
  set t := √(1 - s ^ 2) with ht
  have ht2 : t ^ 2 = 1 - s ^ 2 := Real.sq_sqrt (by linarith)
  have ht0 : 0 ≤ t := Real.sqrt_nonneg _
  have ht1 : 1 - s ^ 2 ≤ t := by nlinarith [sq_nonneg s]
  set f : k → ℝ := Pi.single i 1 with hf
  set g : k → ℝ := Pi.single j 1 with hg
  have hff : f ⬝ᵥ f = 1 := by simp [hf]
  have hgg : g ⬝ᵥ g = 1 := by simp [hg]
  have hfg : f ⬝ᵥ g = 0 := by simp [hf, hg, hij]
  have hst : s ^ 2 + t ^ 2 = 1 := by linarith
  refine ⟨turns M s t K f g, turns_length M s t K f g, turns_one M hst K f g hff hgg hfg, fun l hl hu => ?_⟩
  have form : ∀ x : k → ℝ, x ⬝ᵥ (c • (1 : Matrix k k ℝ)) *ᵥ x = c * (x ⬝ᵥ x) := fun x => by rw [smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
  set L : (k → ℝ) →ₗ[ℝ] EuclideanSpace ℝ k := √c • (WithLp.linearEquiv 2 ℝ (k → ℝ)).symm.toLinearMap with hL
  have hLn : ∀ x, ‖L x‖ ^ 2 = c * (x ⬝ᵥ x) := fun x => by
    rw [hL, LinearMap.smul_apply, norm_smul, mul_pow, Real.norm_of_nonneg hq0.le, hq, EuclideanSpace.norm_sq_eq]
    congr 1; simp [dotProduct, sq]
  have hU : Under L (c • (1 : Matrix k k ℝ)) := fun x => by rw [form, hLn]
  have hLg : ‖L g‖ = √c := by
    rw [← Real.sqrt_sq (norm_nonneg (L g)), hLn, hgg, mul_one]
  have key : K * (V / 4) ≤ reads V (c • (1 : Matrix k k ℝ)) l := by
    by_contra hcon
    push Not at hcon
    refine absurd ((turning_steps hV hq0 hM0 hs0 ht1 ht0 hst (by rw [hq]; exact hsM) K l f g L _ √c (√c ^ 2 * M / 2) hl hu hff hgg hfg hU hLg.ge le_rfl ?_ ?_).2 ?_) (not_le.2 hcon)
    · have e : √c ^ 2 * M / 2 / (2 * √c * M) = √c / 4 := by field_simp; norm_num
      rw [e]; nlinarith [mul_le_mul_of_nonneg_right hsK hq0.le]
    · rw [hq]; nlinarith
    · rw [form, hff, mul_one, div_le_iff₀ hMr]; nlinarith
  refine le_trans ?_ key
  rw [turns_length, div_le_iff₀ (by norm_num)]
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  push_cast
  have h1 := mul_le_mul_of_nonneg_left hM2 (by positivity : 0 ≤ V * K)
  nlinarith [sq_nonneg (V * K)]

#print axioms true_error
#print axioms fixed_true
#print axioms floor_true
#print axioms tuned
#print axioms every_step

end UntilWrongStep
end Bamdp
