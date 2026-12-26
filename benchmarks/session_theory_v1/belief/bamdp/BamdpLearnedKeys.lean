import BamdpPlainHead

/-!
# A second head whose keys are not given

`BamdpPlainHead` has one fixed key map. Here the keys may be chosen among many, may change over the life, and may be a little wrong.

* `blend_le`: a mean over countably many heads, each weighted by its prior and `exp (-its squared error so far / (8 Y²))`, is on every record within `8 Y² log (1 / P m)` of head `m`, whichever is best, for each claim by itself. `blend_learns`, `keys_learn`: so it is a second head in the sense of `Learns`, not told which keys are right.
* `moving_against`: one memory, its keys `f i R` any function of the record, its weights kept within length `r`. Against any weights `U` within `r` that change with the record it loses `(r² + 4 r · path) / β + 4 Y² β L N`. A change costs at most `8 r² / β`.
* `fit_sure`: if the keys leave out `ζ` of the mean target, that costs `ζ² + 2 B ζ` an act on every record, `B` the bound on luck. **`ζ²` alone is not enough for `Learns`** (`dear`): a head that can't tell two states apart may meet with a life on which chance always sides with what it leaves out.
* `fit_mostly`: where chance doesn't conspire so, it is `3/2` of what is left out, squared and summed, and `b + p i`. `one_life_mostly`: `one_life` needs no more, for twice its last term.
* `learned_life`: a blend of memories with moving keys beside the claims, for one life. `G = (r² + 4 r V) / β + 4 Y² β L N + 8 Y² Λ + 3/2 Z + b`: how far the best weights moved, the nats of the right member, what its keys left out.
* `left_le`: keys on their way to right ones leave out at most `r²` times their distance from them, squared and summed. So `Z` is the price of learning the keys.

What it does not say. **That any rule brings the keys to where `Z` is small**: `Z` is a hypothesis about the keys as they were, and nothing here is about gradients or a network. Only the member's own weights are shown to learn. A member of the blend costs a memory, and each claim has weights of its own. The path is that of the best weights for the keys as they are, so keys that keep turning are paid for as path; if it or `Z` grows like `N` the bound on the life says nothing. `β` is fixed and must know `N`. `dear` is about heads that read only the pay, on one world; `8 Y²` is for a mean, and another way to mix is known to pay less. Every limit of `one_life` stays, its size with chance too.
Not new: exponential weights for a loss that is exp-concave (Vovk; Kivinen and Warmuth), and online gradient descent against a moving aim (Zinkevich; Herbster and Warmuth).
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace SecondHead
open UntilWrong (Step World tot tot_nil tot_cons avg_le avg_const mean_le mean_add mean_mul mean_const)

variable {X A O ι : Type*} [Fintype O] {k : Type*} [Fintype k] [DecidableEq k] {κ : Type*}

/-! ### One memory whose keys move -/

/-- Weights are kept within length `r`. -/
noncomputable def pull (r : ℝ) (M : k → ℝ) : k → ℝ := if M ⬝ᵥ M ≤ r ^ 2 then M else (r / √(M ⬝ᵥ M)) • M

lemma dot_self_nonneg (a : k → ℝ) : 0 ≤ a ⬝ᵥ a := sum_nonneg fun _ _ => mul_self_nonneg _

lemma dot_sq_le (a b : k → ℝ) : (a ⬝ᵥ b) ^ 2 ≤ (a ⬝ᵥ a) * (b ⬝ᵥ b) := by
  have := sum_mul_sq_le_sq_mul_sq univ a b
  simpa only [dotProduct, sq] using this

lemma sub_sub (a b : k → ℝ) : (a - b) ⬝ᵥ (a - b) = a ⬝ᵥ a - 2 * (a ⬝ᵥ b) + b ⬝ᵥ b := by
  rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm b a]; ring

lemma pull_in {r : ℝ} (M : k → ℝ) : pull r M ⬝ᵥ pull r M ≤ r ^ 2 := by
  unfold pull; split_ifs with h
  · exact h
  · have h0 : 0 < M ⬝ᵥ M := lt_of_le_of_lt (sq_nonneg r) (not_le.1 h)
    rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq, div_pow, Real.sq_sqrt h0.le, div_mul_cancel₀ _ h0.ne']

/-- Pulling back brings the weights no further from any that are in range. -/
lemma pull_near {r : ℝ} (hr : 0 ≤ r) (M : k → ℝ) {W : k → ℝ} (hW : W ⬝ᵥ W ≤ r ^ 2) : (pull r M - W) ⬝ᵥ (pull r M - W) ≤ (M - W) ⬝ᵥ (M - W) := by
  unfold pull; split_ifs with h
  · exact le_rfl
  · have h0 : 0 < M ⬝ᵥ M := lt_of_le_of_lt (sq_nonneg r) (not_le.1 h)
    set m := √(M ⬝ᵥ M) with hm
    have m0 : 0 < m := Real.sqrt_pos.2 h0
    have mm : M ⬝ᵥ M = m ^ 2 := (Real.sq_sqrt h0.le).symm
    have rm : r < m := lt_of_pow_lt_pow_left₀ 2 m0.le (by rw [← mm]; exact not_le.1 h)
    have cs : M ⬝ᵥ W ≤ m * r := abs_le_of_sq_le_sq' (by rw [mul_pow, ← mm]; exact (dot_sq_le M W).trans (mul_le_mul_of_nonneg_left hW h0.le)) (by positivity) |>.2
    rw [sub_sub, sub_sub, smul_dotProduct, smul_dotProduct, dotProduct_smul, mm]
    simp only [smul_eq_mul]
    have e : r / m * (r / m * m ^ 2) = r ^ 2 := by field_simp
    have e2 : r / m * (M ⬝ᵥ W) = M ⬝ᵥ W - (1 - r / m) * (M ⬝ᵥ W) := by ring
    have q : 0 ≤ 1 - r / m := by rw [sub_nonneg, div_le_one m0]; exact rm.le
    have := mul_le_mul_of_nonneg_left cs q
    have e3 : (1 - r / m) * (m * r) = m * r - r ^ 2 := by field_simp
    rw [e, e2]; nlinarith

/-- The aim may move: both within `r`, that costs `4 r` times the way it went. -/
lemma aim_moves {r : ℝ} (hr : 0 ≤ r) {M W W' : k → ℝ} (hM : M ⬝ᵥ M ≤ r ^ 2) (hW : W ⬝ᵥ W ≤ r ^ 2) (hW' : W' ⬝ᵥ W' ≤ r ^ 2) :
    (M - W') ⬝ᵥ (M - W') ≤ (M - W) ⬝ᵥ (M - W) + 4 * r * √((W' - W) ⬝ᵥ (W' - W)) := by
  have two : ∀ a b : k → ℝ, a ⬝ᵥ a ≤ r ^ 2 → b ⬝ᵥ b ≤ r ^ 2 → (a - b) ⬝ᵥ (a - b) ≤ 4 * r ^ 2 := fun a b ha hb => by
    have h := dot_self_nonneg (a + b)
    rw [add_dotProduct, dotProduct_add, dotProduct_add, dotProduct_comm b a] at h
    rw [sub_sub]; linarith
  set u := (M - W) + (M - W') with hu
  have hu2 : u ⬝ᵥ u ≤ (4 * r) ^ 2 := by
    have h := dot_self_nonneg ((M - W) - (M - W'))
    rw [sub_sub] at h
    have h1 := two M W hM hW
    have h2 := two M W' hM hW'
    rw [hu, add_dotProduct, dotProduct_add, dotProduct_add, dotProduct_comm (M - W') (M - W)]; linarith
  have e : (M - W') ⬝ᵥ (M - W') = (M - W) ⬝ᵥ (M - W) - u ⬝ᵥ (W' - W) := by
    rw [hu, show W' - W = (M - W) - (M - W') by abel]
    generalize M - W = a, M - W' = b
    rw [add_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm b a]; ring
  have cs : |u ⬝ᵥ (W' - W)| ≤ 4 * r * √((W' - W) ⬝ᵥ (W' - W)) := by
    refine abs_le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, Real.sq_sqrt (dot_self_nonneg _)]
    exact (dot_sq_le _ _).trans (mul_le_mul_of_nonneg_right hu2 (dot_self_nonneg _))
  rw [e]; linarith [(abs_le.1 cs).1]

/-- The plain write, `f i R` being the keys as they are when the record is `R`: any function of it, so trained in any way. -/
noncomputable def roam (c : Claims X A ι) (f : ι → List (Step X A) → X → A → k → ℝ) (β r : ℝ) (i : ι) : List (Step X A) → k → ℝ
  | [] => 0
  | s :: R => pull r (roam c f β r i R + (β * (c.target i s - f i R s.x s.a ⬝ᵥ roam c f β r i R)) • f i R s.x s.a)

noncomputable def moving (c : Claims X A ι) (f : ι → List (Step X A) → X → A → k → ℝ) (β r Y : ℝ) : Head X A ι := fun i R x a => max (-Y) (min Y (f i R x a ⬝ᵥ roam c f β r i R))

/-- How far the best weights `U` moved along a record. -/
noncomputable def path (U : List (Step X A) → k → ℝ) : List (Step X A) → ℝ := along fun R s => √((U (s :: R) - U R) ⬝ᵥ (U (s :: R) - U R))

/-- Squared error of weights `U` that may change, on the keys as they were. -/
noncomputable def fitSq (c : Claims X A ι) (f : ι → List (Step X A) → X → A → k → ℝ) (U : List (Step X A) → k → ℝ) (i : ι) : List (Step X A) → ℝ :=
  along fun R s => (c.target i s - f i R s.x s.a ⬝ᵥ U R) ^ 2

variable {w : World X A O} {c : Claims X A ι} {f : ι → List (Step X A) → X → A → k → ℝ} {β r Y L : ℝ} {i : ι}

lemma roam_in (R : List (Step X A)) : roam c f β r i R ⬝ᵥ roam c f β r i R ≤ r ^ 2 := by
  cases R with
  | nil => simp [roam, sq_nonneg]
  | cons s R => exact pull_in _

lemma moving_le (hβ : 0 < β) (hr : 0 ≤ r) (hβL : β * L ≤ 1) (hL : ∀ R x a, f i R x a ⬝ᵥ f i R x a ≤ L) {U : List (Step X A) → k → ℝ} (hU : ∀ R, U R ⬝ᵥ U R ≤ r ^ 2) :
    ∀ R : List (Step X A), (∀ s ∈ R, |c.target i s| ≤ Y) →
    β * (1 - β * L) * headSq c (moving c f β r Y) i R + (roam c f β r i R - U R) ⬝ᵥ (roam c f β r i R - U R) ≤ r ^ 2 + 4 * r * path U R + β * fitSq c f U i R
  | [], _ => by have := hU []; simp [headSq, along, roam, path, fitSq]; linarith
  | s :: R, hY => by
    have ih := moving_le hβ hr hβL hL hU R fun t ht => hY t (List.mem_cons_of_mem _ ht)
    have h1 := write_step hβ.le (hL R s.x s.a) (roam c f β r i R) (U R) (c.target i s)
    have h2 := mul_le_mul_of_nonneg_left (clip_sq (z := f i R s.x s.a ⬝ᵥ roam c f β r i R) (hY s List.mem_cons_self)).1 (mul_nonneg hβ.le (sub_nonneg.2 hβL))
    have h3 := pull_near hr (roam c f β r i R + (β * (c.target i s - f i R s.x s.a ⬝ᵥ roam c f β r i R)) • f i R s.x s.a) (hU R)
    have h4 := aim_moves hr (roam_in (c := c) (f := f) (β := β) (i := i) (s :: R)) (hU R) (hU (s :: R))
    simp only [headSq, along, roam, path, fitSq] at ih h4 ⊢
    unfold moving at ih ⊢
    linarith

lemma moving_sq_le (hY : 0 ≤ Y) : ∀ R : List (Step X A), (∀ s ∈ R, |c.target i s| ≤ Y) → headSq c (moving c f β r Y) i R ≤ R.length * (4 * Y ^ 2)
  | [], _ => by simp [headSq, along]
  | s :: R, h => by
    have ih := moving_sq_le hY R fun t ht => h t (List.mem_cons_of_mem _ ht)
    have h2 := (clip_sq (z := f i R s.x s.a ⬝ᵥ roam c f β r i R) (h s List.mem_cons_self)).2
    simp only [headSq, along, List.length_cons] at ih ⊢
    unfold moving at ih ⊢
    push_cast; linarith

/-- **One memory whose keys move, against best weights that move**, on every record: the way these went costs `4 r / β`. -/
theorem moving_against (hβ : 0 < β) (hr : 0 ≤ r) (hβL : β * L ≤ 1) (hL0 : 0 ≤ L) (hY0 : 0 ≤ Y) (hL : ∀ R x a, f i R x a ⬝ᵥ f i R x a ≤ L) {U : List (Step X A) → k → ℝ} (hU : ∀ R, U R ⬝ᵥ U R ≤ r ^ 2)
    {R : List (Step X A)} (hY : ∀ s ∈ R, |c.target i s| ≤ Y) :
    headSq c (moving c f β r Y) i R ≤ fitSq c f U i R + ((r ^ 2 + 4 * r * path U R) / β + 4 * Y ^ 2 * (β * L * R.length)) := by
  have h1 := moving_le hβ hr hβL hL hU R hY
  have h2 := mul_le_mul_of_nonneg_left (moving_sq_le (f := f) (β := β) (r := r) hY0 R hY) (mul_nonneg hβ.le hL0)
  have h3 := dot_self_nonneg (roam c f β r i R - U R)
  have h4 : (1 - β * L) * headSq c (moving c f β r Y) i R ≤ (r ^ 2 + 4 * r * path U R) / β + fitSq c f U i R := by
    rw [← mul_le_mul_iff_right₀ hβ, mul_add, mul_div_cancel₀ _ hβ.ne']; linarith
  linarith

/-! ### A blend -/

/-- The mean over the members' forecasts, each weighted by its prior and its own squared error so far. The members are any heads. -/
noncomputable def blend (c : Claims X A ι) (P : κ → ℝ) (g : κ → Head X A ι) (Y : ℝ) : Head X A ι := fun i R x a =>
  (∑' m, P m * Real.exp (-headSq c (g m) i R / (8 * Y ^ 2)) * g m i R x a) / ∑' m, P m * Real.exp (-headSq c (g m) i R / (8 * Y ^ 2))

/-- `exp (-a²/2)` lies below its tangents on `[-1, 1]`. Outside it bends the other way: `8 Y²` is as small as this argument for a mean allows. -/
lemma tangent {a b : ℝ} (ha : |a| ≤ 1) (hb : |b| ≤ 1) : Real.exp (-(a ^ 2 / 2)) ≤ Real.exp (-(b ^ 2 / 2)) * (1 - b * (a - b)) := by
  obtain ⟨a1, a2⟩ := abs_le.1 ha
  obtain ⟨b1, b2⟩ := abs_le.1 hb
  let F : ℝ → ℝ := fun t => (1 - b * (t - b)) * Real.exp (t ^ 2 / 2)
  have dF : ∀ t, HasDerivAt F ((t - b) * (1 - t * b) * Real.exp (t ^ 2 / 2)) t := fun t => by
    have h1 : HasDerivAt (fun t : ℝ => 1 - b * (t - b)) (-(b * 1)) t := (((hasDerivAt_id t).sub_const b).const_mul b).const_sub 1
    have h2 : HasDerivAt (fun t : ℝ => Real.exp (t ^ 2 / 2)) (Real.exp (t ^ 2 / 2) * (2 * t / 2)) t := by
      have := ((hasDerivAt_pow 2 t).div_const 2).exp
      simpa using this
    refine (h1.mul h2).congr_deriv ?_
    ring
  have cF : Continuous F := continuous_iff_continuousAt.2 fun t => (dF t).continuousAt
  have key : F b ≤ F a := by
    rcases le_total a b with h | h
    · refine antitoneOn_of_deriv_nonpos (convex_Icc (-1) b) cF.continuousOn (fun t _ => (dF t).differentiableAt.differentiableWithinAt) (fun t ht => ?_) ⟨a1, h⟩ ⟨b1, le_rfl⟩ h
      rw [interior_Icc] at ht
      rw [(dF t).deriv]
      refine mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg (by linarith [ht.2]) ?_) (Real.exp_pos _).le
      nlinarith [ht.1, ht.2, mul_nonneg (by linarith [ht.1] : 0 ≤ 1 + t) (by linarith : 0 ≤ 1 - b), mul_nonneg (by linarith [ht.2] : 0 ≤ 1 - t) (by linarith : 0 ≤ 1 + b)]
    · refine monotoneOn_of_deriv_nonneg (convex_Icc b 1) cF.continuousOn (fun t _ => (dF t).differentiableAt.differentiableWithinAt) (fun t ht => ?_) ⟨le_rfl, b2⟩ ⟨h, a2⟩ h
      rw [interior_Icc] at ht
      rw [(dF t).deriv]
      refine mul_nonneg (mul_nonneg (by linarith [ht.1]) ?_) (Real.exp_pos _).le
      nlinarith [ht.1, ht.2, mul_nonneg (by linarith [ht.1] : 0 ≤ 1 + t) (by linarith : 0 ≤ 1 - b), mul_nonneg (by linarith [ht.2] : 0 ≤ 1 - t) (by linarith : 0 ≤ 1 + b)]
  have hb' : F b = Real.exp (b ^ 2 / 2) := by simp [F]
  rw [hb'] at key
  have e : ∀ t : ℝ, Real.exp (t ^ 2 / 2) * Real.exp (-(t ^ 2 / 2)) = 1 := fun t => by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  calc Real.exp (-(a ^ 2 / 2)) = Real.exp (-(b ^ 2 / 2)) * Real.exp (b ^ 2 / 2) * Real.exp (-(a ^ 2 / 2)) := by rw [mul_comm (Real.exp (-(b ^ 2 / 2))), e, one_mul]
    _ ≤ Real.exp (-(b ^ 2 / 2)) * F a * Real.exp (-(a ^ 2 / 2)) := by gcongr
    _ = Real.exp (-(b ^ 2 / 2)) * (1 - b * (a - b)) * (Real.exp (a ^ 2 / 2) * Real.exp (-(a ^ 2 / 2))) := by simp only [F]; ring
    _ = _ := by rw [e, mul_one]

lemma tangent' (hY : 0 < Y) {y z m : ℝ} (hy : |y| ≤ Y) (hz : |z| ≤ Y) (hm : |m| ≤ Y) :
    Real.exp (-(z - y) ^ 2 / (8 * Y ^ 2)) ≤ Real.exp (-(m - y) ^ 2 / (8 * Y ^ 2)) * (1 - (m - y) / (4 * Y ^ 2) * (z - m)) := by
  have half : ∀ {u : ℝ}, |u| ≤ Y → |(u - y) / (2 * Y)| ≤ 1 := fun {u} hu => by
    rw [abs_div, abs_of_pos (by positivity : 0 < 2 * Y), div_le_one (by positivity)]; linarith [abs_sub u y]
  have h := tangent (half hz) (half hm)
  have e : ∀ u : ℝ, -(((u - y) / (2 * Y)) ^ 2 / 2) = -(u - y) ^ 2 / (8 * Y ^ 2) := fun u => by field_simp; ring
  rw [e, e] at h
  refine h.trans (le_of_eq ?_)
  congr 1; field_simp; ring

variable {P : κ → ℝ} {g : κ → Head X A ι}

lemma headSq_nonneg (h : Head X A ι) (R : List (Step X A)) : 0 ≤ headSq c h i R := along_nonneg (fun _ _ => sq_nonneg _) R

lemma weights_summable (hP : ∀ m, 0 ≤ P m) (hs : Summable P) (R : List (Step X A)) : Summable fun m => P m * Real.exp (-headSq c (g m) i R / (8 * Y ^ 2)) :=
  hs.of_nonneg_of_le (fun m => mul_nonneg (hP m) (Real.exp_pos _).le) fun m =>
    mul_le_of_le_one_right (hP m) (Real.exp_le_one_iff.2 (div_nonpos_of_nonpos_of_nonneg (neg_nonpos.2 (headSq_nonneg _ _)) (by positivity)))

lemma mean_spec (hP : ∀ m, 0 ≤ P m) (hs : Summable P) (hg : ∀ m R x a, |g m i R x a| ≤ Y) {m₀ : κ} (h0 : 0 < P m₀) (R : List (Step X A)) (x : X) (a : A) :
    0 < (∑' m, P m * Real.exp (-headSq c (g m) i R / (8 * Y ^ 2))) ∧ Summable (fun m => P m * Real.exp (-headSq c (g m) i R / (8 * Y ^ 2)) * g m i R x a) ∧ |blend c P g Y i R x a| ≤ Y := by
  have hw := weights_summable (c := c) (g := g) (i := i) (Y := Y) hP hs R
  have w0 : ∀ m, 0 ≤ P m * Real.exp (-headSq c (g m) i R / (8 * Y ^ 2)) := fun m => mul_nonneg (hP m) (Real.exp_pos _).le
  have pos := hw.tsum_pos w0 m₀ (mul_pos h0 (Real.exp_pos _))
  have b : ∀ m, ‖P m * Real.exp (-headSq c (g m) i R / (8 * Y ^ 2)) * g m i R x a‖ ≤ P m * Real.exp (-headSq c (g m) i R / (8 * Y ^ 2)) * Y := fun m => by
    rw [norm_mul, Real.norm_of_nonneg (w0 m)]; exact mul_le_mul_of_nonneg_left (hg m R x a) (w0 m)
  refine ⟨pos, .of_norm_bounded (hw.mul_right Y) b, ?_⟩
  rw [blend, abs_div, abs_of_pos pos, div_le_iff₀ pos, mul_comm Y, ← tsum_mul_right]
  exact tsum_of_norm_bounded (hw.mul_right Y).hasSum b

/-- What the weights add up to is never more than the blend's own error allows. -/
lemma blend_step (hY : 0 < Y) (hP : ∀ m, 0 ≤ P m) (hs : Summable P) (h1 : ∑' m, P m ≤ 1) (hg : ∀ m R x a, |g m i R x a| ≤ Y) {m₀ : κ} (h0 : 0 < P m₀) :
    ∀ R : List (Step X A), (∀ s ∈ R, |c.target i s| ≤ Y) → ∑' m, P m * Real.exp (-headSq c (g m) i R / (8 * Y ^ 2)) ≤ Real.exp (-headSq c (blend c P g Y) i R / (8 * Y ^ 2))
  | [], _ => by simpa [headSq, along] using h1
  | s :: R, hy => by
    have ih := blend_step hY hP hs h1 hg h0 R fun t ht => hy t (List.mem_cons_of_mem _ ht)
    obtain ⟨pos, sz, hm⟩ := mean_spec (c := c) hP hs hg h0 R s.x s.a
    have hw := weights_summable (c := c) (g := g) (i := i) (Y := Y) hP hs R
    set W : κ → ℝ := fun m => P m * Real.exp (-headSq c (g m) i R / (8 * Y ^ 2)) with hW
    set z := blend c P g Y i R s.x s.a with hz
    set y := c.target i s
    set q := (z - y) / (4 * Y ^ 2)
    have w0 : ∀ m, 0 ≤ W m := fun m => mul_nonneg (hP m) (Real.exp_pos _).le
    have split : ∀ h : Head X A ι, Real.exp (-headSq c h i (s :: R) / (8 * Y ^ 2)) = Real.exp (-(h i R s.x s.a - y) ^ 2 / (8 * Y ^ 2)) * Real.exp (-headSq c h i R / (8 * Y ^ 2)) := fun h => by
      rw [← Real.exp_add]; congr 1; simp only [headSq, along]; ring
    have hzW : ∑' m, W m * g m i R s.x s.a = z * ∑' m, W m := by rw [hz, blend, div_mul_cancel₀ _ pos.ne']
    have lin : Summable fun m => Real.exp (-(z - y) ^ 2 / (8 * Y ^ 2)) * ((1 + q * z) * W m - q * (W m * g m i R s.x s.a)) := ((hw.mul_left _).sub (sz.mul_left _)).mul_left _
    calc ∑' m, P m * Real.exp (-headSq c (g m) i (s :: R) / (8 * Y ^ 2)) ≤ ∑' m, Real.exp (-(z - y) ^ 2 / (8 * Y ^ 2)) * ((1 + q * z) * W m - q * (W m * g m i R s.x s.a)) := by
          refine (weights_summable hP hs (s :: R)).tsum_le_tsum (fun m => ?_) lin
          have h := mul_le_mul_of_nonneg_left (tangent' hY (hy s List.mem_cons_self) (hg m R s.x s.a) hm) (w0 m)
          rw [split]
          calc _ = W m * Real.exp (-(g m i R s.x s.a - y) ^ 2 / (8 * Y ^ 2)) := by simp only [hW]; ring
            _ ≤ _ := h
            _ = _ := by ring
      _ = Real.exp (-(z - y) ^ 2 / (8 * Y ^ 2)) * ∑' m, W m := by
          rw [tsum_mul_left, (hw.mul_left _).tsum_sub (sz.mul_left _), tsum_mul_left, tsum_mul_left, hzW]; ring
      _ ≤ _ := by rw [split]; exact mul_le_mul_of_nonneg_left ih (Real.exp_pos _).le

/-- **The blend is as good as its best member, but for the nats of that one**, on every record, for each claim by itself. -/
theorem blend_le (hY : 0 < Y) (hP : ∀ m, 0 ≤ P m) (hs : Summable P) (h1 : ∑' m, P m ≤ 1) (hg : ∀ m R x a, |g m i R x a| ≤ Y) {m : κ} (h0 : 0 < P m)
    {R : List (Step X A)} (hy : ∀ s ∈ R, |c.target i s| ≤ Y) : headSq c (blend c P g Y) i R ≤ headSq c (g m) i R + 8 * Y ^ 2 * Real.log (1 / P m) := by
  have h := ((weights_summable (c := c) (g := g) (i := i) (Y := Y) hP hs R).le_tsum m fun j _ => mul_nonneg (hP j) (Real.exp_pos _).le).trans (blend_step hY hP hs h1 hg h0 R hy)
  have hY' : 0 < 8 * Y ^ 2 := by positivity
  have h2 := Real.log_le_log (mul_pos h0 (Real.exp_pos _)) h
  rw [Real.log_mul h0.ne' (Real.exp_pos _).ne', Real.log_exp, Real.log_exp] at h2
  have h3 := mul_le_mul_of_nonneg_left h2 hY'.le
  rw [mul_add, mul_div_cancel₀ _ hY'.ne', mul_div_cancel₀ _ hY'.ne'] at h3
  rw [one_div, Real.log_inv]; linarith

/-- **So if one member learns, the blend does**, and it needn't be told which. -/
theorem blend_learns (hY : 0 < Y) (hT : ∀ i x a o, |c.target i (w.step x a o)| ≤ Y) (hP : ∀ m, 0 ≤ P m) (hs : Summable P) (h1 : ∑' m, P m ≤ 1) (hg : ∀ m i R x a, |g m i R x a| ≤ Y)
    {p : ι → ℝ} {G : ℝ} {N : ℕ} (m : κ) (h0 : 0 < P m) (hL : Learns w c (g m) p G N) : Learns w c (blend c P g Y) p (G + 8 * Y ^ 2 * Real.log (1 / P m)) N := fun R hN hm i => by
  have h := blend_le (c := c) (i := i) hY hP hs h1 (fun m => hg m i) h0 (R := R) fun s hs => by obtain ⟨o, ho⟩ := hm s hs; rw [ho]; exact hT _ _ _ _
  linarith [hL R hN hm i]

lemma clip_abs (hY : 0 ≤ Y) (z : ℝ) : |max (-Y) (min Y z)| ≤ Y := abs_le.2 ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩

/-- **Key maps to choose from**, a plain write for each, of any widths: for each claim it is as good as if the right one, `m i`, had been given. -/
theorem keys_learn {K : κ → Type*} [∀ m, Fintype (K m)] [∀ m, DecidableEq (K m)] {F : ∀ m, X → A → K m → ℝ} {γ : κ → ℝ} (hY : 0 < Y) (hT : ∀ i x a o, |c.target i (w.step x a o)| ≤ Y) (hP : ∀ m, 0 ≤ P m) (hs : Summable P) (h1 : ∑' m, P m ≤ 1)
    {p : ι → ℝ} (hp0 : ∀ i, 0 ≤ p i) {ℓ : κ → ℝ} (hγ : ∀ m, 0 < γ m) (hγL : ∀ m, γ m * ℓ m ≤ 1) (hℓ : ∀ m, 0 ≤ ℓ m) (hF : ∀ m x a, F m x a ⬝ᵥ F m x a ≤ ℓ m)
    (m : ι → κ) (h0 : ∀ i, 0 < P (m i)) {V : ∀ i, K (m i) → ℝ} (hV : ∀ i x a, mid w c i x a = F (m i) x a ⬝ᵥ V i) {N : ℕ} {G : ℝ}
    (hG : ∀ i, (V i ⬝ᵥ V i) / γ (m i) + 4 * Y ^ 2 * (γ (m i) * ℓ (m i) * N) + 8 * Y ^ 2 * Real.log (1 / P (m i)) ≤ G) :
    Learns w c (blend c P (fun m => plain c (F m) (γ m) Y) Y) p G N := fun R hN hm i => by
  have a1 := blend_le (c := c) (i := i) (g := fun m => plain c (F m) (γ m) Y) hY hP hs h1 (fun m R x a => clip_abs hY.le _) (h0 i) (R := R) fun s hs => by obtain ⟨o, ho⟩ := hm s hs; rw [ho]; exact hT _ _ _ _
  have a2 := plain_learns (w := w) (hγ (m i)) (hγL _) (hℓ _) hY.le (hF (m i)) (hT i) (hV i) hN hm
  linarith [hG i, hp0 i]

/-! ### Mean targets that are not quite linear in the keys -/

/-- A head that is never lived by: its luck is that of what the keys leave out. -/
noncomputable def left (w : World X A O) (c : Claims X A ι) (f : ι → List (Step X A) → X → A → k → ℝ) (U : ι → List (Step X A) → k → ℝ) : Head X A ι :=
  fun i R x a => 2 * mid w c i x a - f i R x a ⬝ᵥ U i R

variable {U : ι → List (Step X A) → k → ℝ}

lemma fit_eq : ∀ R : List (Step X A), fitSq c f (U i) i R = luckSq w c i R + missSq w c (left w c f U) i R - missLuck w c (left w c f U) i R
  | [] => by simp [fitSq, luckSq, missSq, missLuck, along]
  | s :: R => by
    have ih := fit_eq R
    simp only [fitSq, luckSq, missSq, missLuck, along, miss, luck, left] at ih ⊢
    rw [ih]; ring

/-- **On every record**: what the keys leave out, `ζ` at most, costs `ζ² + 2 B ζ` an act. -/
lemma fit_sure {B ζ : ℝ} (hB : 0 ≤ B) (hl : ∀ x a o, |luck w c i (w.step x a o)| ≤ B) (hζ : ∀ R x a, |mid w c i x a - f i R x a ⬝ᵥ U i R| ≤ ζ) :
    ∀ R : List (Step X A), Made w R → fitSq c f (U i) i R ≤ luckSq w c i R + R.length * (ζ ^ 2 + 2 * B * ζ)
  | [], _ => by simp [fitSq, luckSq, along]
  | s :: R, hm => by
    have ih := fit_sure hB hl hζ R fun t ht => hm t (List.mem_cons_of_mem _ ht)
    obtain ⟨o, ho⟩ := hm s List.mem_cons_self
    have h1 : |luck w c i s| ≤ B := by rw [ho]; exact hl _ _ _
    have h2 := hζ R s.x s.a
    have e : c.target i s - f i R s.x s.a ⬝ᵥ U i R = (mid w c i s.x s.a - f i R s.x s.a ⬝ᵥ U i R) - luck w c i s := by rw [luck]; ring
    have h3 : |(mid w c i s.x s.a - f i R s.x s.a ⬝ᵥ U i R) * luck w c i s| ≤ ζ * B := by rw [abs_mul]; exact mul_le_mul h2 h1 (abs_nonneg _) ((abs_nonneg _).trans h2)
    have h4 := sq_le_sq' (abs_le.1 h2).1 (abs_le.1 h2).2
    simp only [fitSq, luckSq, along, List.length_cons] at ih ⊢
    rw [e]; push_cast; nlinarith [(abs_le.1 h3).1]

/-- **Unless chance conspires**: three halves of what the keys leave out, squared. -/
lemma fit_mostly {p : ι → ℝ} {b : ℝ} {R : List (Step X A)} (h : Good w c (left w c f U) p b R) : fitSq c f (U i) i R ≤ luckSq w c i R + 3 / 2 * missSq w c (left w c f U) i R + b + p i := by
  rw [fit_eq (w := w)]; linarith [(h i).2]

/-- Keys on their way to right ones `F` leave out `r²` times how far they are from them, squared. -/
lemma left_le {F : X → A → k → ℝ} {W : k → ℝ} (hW : W ⬝ᵥ W ≤ r ^ 2) (hF : ∀ x a, mid w c i x a = F x a ⬝ᵥ W) (hU : ∀ R, U i R = W) :
    ∀ R : List (Step X A), missSq w c (left w c f U) i R ≤ r ^ 2 * along (fun R s => (F s.x s.a - f i R s.x s.a) ⬝ᵥ (F s.x s.a - f i R s.x s.a)) R
  | [] => by simp [missSq, along]
  | s :: R => by
    have ih := left_le hW hF hU R
    have h := (dot_sq_le (F s.x s.a - f i R s.x s.a) W).trans (mul_le_mul_of_nonneg_left hW (dot_self_nonneg _))
    rw [sub_dotProduct] at h
    simp only [missSq, along, miss, left, hU, hF] at ih ⊢
    have e : (2 * (F s.x s.a ⬝ᵥ W) - f i R s.x s.a ⬝ᵥ W - F s.x s.a ⬝ᵥ W) ^ 2 = (F s.x s.a ⬝ᵥ W - f i R s.x s.a ⬝ᵥ W) ^ 2 := by ring
    rw [e]; linarith

/-- **Moving keys learn in the sense of `Learns`**, what they leave out paid for at the dear rate. -/
theorem moving_learns {p : ι → ℝ} {N : ℕ} {B ζ V : ℝ} (hp0 : ∀ i, 0 ≤ p i) (hβ : 0 < β) (hr : 0 ≤ r) (hβL : β * L ≤ 1) (hL0 : 0 ≤ L) (hY0 : 0 ≤ Y) (hL : ∀ i R x a, f i R x a ⬝ᵥ f i R x a ≤ L)
    (hU : ∀ i R, U i R ⬝ᵥ U i R ≤ r ^ 2) (hY : ∀ i x a o, |c.target i (w.step x a o)| ≤ Y) (hB : 0 ≤ B) (hl : ∀ i x a o, |luck w c i (w.step x a o)| ≤ B) (h0ζ : 0 ≤ ζ)
    (hζ : ∀ i R x a, |mid w c i x a - f i R x a ⬝ᵥ U i R| ≤ ζ) (hV : ∀ i (R : List (Step X A)), R.length ≤ N → path (U i) R ≤ V) :
    Learns w c (moving c f β r Y) p ((r ^ 2 + 4 * r * V) / β + 4 * Y ^ 2 * (β * L * N) + N * (ζ ^ 2 + 2 * B * ζ)) N := fun R hN hm i => by
  have h1 := moving_against (c := c) (i := i) hβ hr hβL hL0 hY0 (hL i) (hU i) (R := R) fun s hs => by obtain ⟨o, ho⟩ := hm s hs; rw [ho]; exact hY _ _ _ _
  have h2 := fit_sure (f := f) (U := U) hB (hl i) (hζ i) R hm
  have hn : (R.length : ℝ) ≤ N := Nat.cast_le.2 hN
  have h3 : (r ^ 2 + 4 * r * path (U i) R) / β ≤ (r ^ 2 + 4 * r * V) / β := by have := hV i R hN; gcongr
  have h4 : 4 * Y ^ 2 * (β * L * R.length) ≤ 4 * Y ^ 2 * (β * L * N) := by gcongr
  have h5 : R.length * (ζ ^ 2 + 2 * B * ζ) ≤ N * (ζ ^ 2 + 2 * B * ζ) := by gcongr
  linarith [hp0 i]

/-! ### One life, chance not conspiring -/

section Life
variable {g h : Head X A ι} {p : ι → ℝ} {b G D η ε ζ : ℝ} {pick : List (Step X A) → ι}

lemma fine_mostly {N : ℕ} (hb : 0 ≤ b) (hp0 : ∀ i, 0 ≤ p i) (hL : ∀ R : List (Step X A), R.length ≤ N → Made w R → Good w c h p b R → Learnt w c g p G R) :
    ∀ R : List (Step X A), R.length ≤ N → Made w R → Always w c g p b R → Always w c h p b R → Fine w c g p b G R
  | [], hn, hm, _, h2 => hL _ hn hm (h2.good hb hp0)
  | s :: R, hn, hm, h1, h2 => ⟨⟨h1.1, hL _ hn hm h2.1⟩, fine_mostly hb hp0 hL R (by simp only [List.length_cons] at hn; omega) (fun t ht => hm t (List.mem_cons_of_mem _ ht)) h1.2 h2.2⟩

variable [Fintype ι]

/-- **`one_life`, the second head learning only where chance didn't conspire** with some fixed other head `h`. That doubles the last term. -/
theorem one_life_mostly {N : ℕ} (hL : ∀ R : List (Step X A), R.length ≤ N → Made w R → Good w c h p b R → Learnt w c g p G R) (hG : 0 ≤ G) (hp0 : ∀ i, 0 ≤ p i) {i₀ : ι} (h0 : ∀ s, |off w c i₀ s| ≤ ζ) {B M J : ℝ}
    (hB : 0 < B) (hM0 : 0 ≤ M) (hη : 0 < η) (hb : 0 < b) (hε : 0 ≤ ε)
    (hpi : ∑ i, Real.exp (-p i / (4 * B ^ 2)) ≤ 1) (hp : ∀ R j, score c g p η j R ≤ score c g p η (pick R) R + ε) (hl : ∀ i x a o, |luck w c i (w.step x a o)| ≤ B)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M) (hr : ∀ i s, off w c i s ^ 2 ≤ b + G)
    (W : New w c (b + G)) (hJ : ∀ R : List (Step X A), R.length = N → W.learned R ≤ J) (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (live c g p pick (b + G)) (tot Step.r) N [] x₀
      ≤ D * (2 * J + 2) + N * (η * (25 / 12 * (b + G) + debt p b ζ N i₀) + ε + ζ) + 9 / 2 * J / η + N * (M + B) * (6 * Real.exp (-b / (4 * B ^ 2))) := by
  have hD0 : 0 ≤ D := by simpa using hD i₀ x₀ x₀
  have up := no_more h0 π (m := c.v i₀ x₀ - D) (fun y => by linarith [hD i₀ x₀ y]) N [] x₀
  have hdebt : 0 ≤ debt p b ζ N i₀ := by have := hp0 i₀; unfold debt; positivity
  have mis0 : ∀ (g : Head X A ι) R, 0 ≤ misled w c g p b R := fun g R => by unfold misled; split_ifs <;> norm_num
  have low : ∀ R x, R.length = N → w.Lived (live c g p pick (b + G)) x₀ R x →
      N * c.rate i₀ + -(D * (2 * J + 1) + N * (η * (25 / 12 * (b + G) + debt p b ζ N i₀) + ε) + 9 / 2 / η * J) + (-1 * lucks w c g p pick (b + G) R + (-(N * (M + B)) * misled w c g p b R + -(N * (M + B)) * misled w c h p b R)) ≤ tot Step.r R := by
    intro R x hN hR
    have hsum : ∀ R : List (Step X A), tot (fun s => c.rate i₀ - s.r) R = R.length * c.rate i₀ - tot Step.r R := by
      intro R
      induction R with
      | nil => simp
      | cons s R ih => simp only [tot_cons, ih, List.length_cons]; push_cast; ring
    have hJ0 : 0 ≤ J := (learned_nonneg W R).trans (hJ R hN)
    by_cases ha : Always w c g p b R ∧ Always w c h p b R
    · have hF := fine_mostly hb.le hp0 hL R hN.le (made_of_lived R x hR) ha.1 ha.2
      obtain ⟨y, hy⟩ := short_le hG hp0 hη hb hp h0 W hr hD R x hN.le hF hR
      have h1 := hD (held c g p pick (b + G) R).1 x y
      have h2 := mul_le_mul_of_nonneg_left ((given_up_le' (pick := pick) hG hp0 hb W hF).trans (by linarith [hJ R hN] : _ ≤ 2 * J)) hD0
      have h3 := mul_le_mul_of_nonneg_left (hJ R hN) (by positivity : 0 ≤ 9 / 2 / η)
      rw [hsum, hN] at hy
      simp only [misled, ite_eq_left ha.1, ite_eq_left ha.2]
      linarith
    · have hpt : ∀ R x, w.Lived (live c g p pick (b + G)) x₀ R x → tot (fun s => c.rate i₀ - s.r) R - lucks w c g p pick (b + G) R ≤ R.length * (M + B) := by
        intro R
        induction R with
        | nil => intro x _; simp [lucks, along]
        | cons s R ih =>
          rintro x ⟨hR, o, hs, -⟩
          have h1 := ih _ hR
          have h2 : c.rate i₀ - s.r ≤ M := by rw [hs]; exact hM _ _ _
          have h3 := (abs_le.1 (hs ▸ hl (held c g p pick (b + G) R).1 s.x (live c g p pick (b + G) R s.x) o : |luck w c (held c g p pick (b + G) R).1 s| ≤ B)).1
          simp only [tot_cons, lucks, along, List.length_cons] at h1 ⊢; push_cast; linarith
      have h1 := hpt R x hR
      rw [hsum, hN] at h1
      have h2 : 0 ≤ D * (2 * J + 1) := by positivity
      have h3 : 0 ≤ 9 / 2 / η * J := by positivity
      have h4 : 0 ≤ N * (η * (25 / 12 * (b + G) + debt p b ζ N i₀) + ε) := by positivity
      have one : 1 ≤ misled w c g p b R + misled w c h p b R := by
        rcases not_and_or.1 ha with h' | h'
        · have : misled w c g p b R = 1 := by simp only [misled, ite_eq_right h']
          linarith [mis0 h R]
        · have : misled w c h p b R = 1 := by simp only [misled, ite_eq_right h']
          linarith [mis0 g R]
      have h5 := mul_le_mul_of_nonneg_left one (by positivity : 0 ≤ N * (M + B))
      linarith
  have hh := mean_le N low N [] x₀ (by simp) rfl
  rw [mean_add, mean_const, mean_add, mean_add, mean_mul, mean_mul, mean_mul, lucks_mean] at hh
  have b1 := (misled_le (g := g) (p := p) (b := b) hB hl (live c g p pick (b + G)) N [] x₀ trivial).trans (bets_nil hpi)
  have b2 := (misled_le (g := h) (p := p) (b := b) hB hl (live c g p pick (b + G)) N [] x₀ trivial).trans (bets_nil hpi)
  have hl0 : lucks w c g p pick (b + G) [] = 0 := rfl
  rw [hl0] at hh
  simp only [tot_nil] at up
  have := mul_le_mul_of_nonneg_left (add_le_add b1 b2) (by positivity : 0 ≤ N * (M + B))
  have e : 9 / 2 * J / η = 9 / 2 / η * J := by ring
  rw [e]; linarith

/-- **Claims, a blend of memories with moving keys beside them, one life.** For each claim `i` some member `m i` has keys in which the mean targets are nearly linear: with weights `U i`, that moved no further than `V`, all it leaves out adds up to `Z`, squared.
Nobody is told which, nor when the keys were right. -/
theorem learned_life {f : κ → ι → List (Step X A) → X → A → k → ℝ} (hg : g = blend c P (fun m => moving c (f m) β r Y) Y) {N : ℕ} (hβ : 0 < β) (hr0 : 0 ≤ r) (hβL : β * L ≤ 1) (hL0 : 0 ≤ L) (hY0 : 0 < Y)
    (hL : ∀ m i R x a, f m i R x a ⬝ᵥ f m i R x a ≤ L) (hY : ∀ i x a o, |c.target i (w.step x a o)| ≤ Y) (hP : ∀ m, 0 ≤ P m) (hs : Summable P) (h1 : ∑' m, P m ≤ 1)
    (m : ι → κ) (hm : ∀ i, 0 < P (m i)) {Λ V Z : ℝ} (hΛ : ∀ i, Real.log (1 / P (m i)) ≤ Λ) (hΛ0 : 0 ≤ Λ) (hU : ∀ i R, U i R ⬝ᵥ U i R ≤ r ^ 2) (hV0 : 0 ≤ V) (hV : ∀ i (R : List (Step X A)), R.length ≤ N → path (U i) R ≤ V)
    (hZ0 : 0 ≤ Z) (hZ : ∀ i R, R.length ≤ N → Made w R → along (fun R s => (mid w c i s.x s.a - f (m i) i R s.x s.a ⬝ᵥ U i R) ^ 2) R ≤ Z)
    (hp0 : ∀ i, 0 ≤ p i) {i₀ : ι} (h0 : ∀ s, |off w c i₀ s| ≤ ζ) {B M J : ℝ} (hB : 0 < B) (hM0 : 0 ≤ M) (hη : 0 < η) (hb : 0 < b) (hε : 0 ≤ ε)
    (hpi : ∑ i, Real.exp (-p i / (4 * B ^ 2)) ≤ 1) (hp : ∀ R j, score c g p η j R ≤ score c g p η (pick R) R + ε) (hl : ∀ i x a o, |luck w c i (w.step x a o)| ≤ B)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M)
    (hG : G = (r ^ 2 + 4 * r * V) / β + 4 * Y ^ 2 * (β * L * N) + 8 * Y ^ 2 * Λ + 3 / 2 * Z + b) (hr : ∀ i s, off w c i s ^ 2 ≤ b + G)
    (W : New w c (b + G)) (hJ : ∀ R : List (Step X A), R.length = N → W.learned R ≤ J) (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (live c g p pick (b + G)) (tot Step.r) N [] x₀
      ≤ D * (2 * J + 2) + N * (η * (25 / 12 * (b + G) + debt p b ζ N i₀) + ε + ζ) + 9 / 2 * J / η + N * (M + B) * (6 * Real.exp (-b / (4 * B ^ 2))) := by
  refine one_life_mostly (h := left w c (fun i => f (m i) i) U) (fun R hN hR hgood i => ?_) (by rw [hG]; positivity) hp0 h0 hB hM0 hη hb hε hpi hp hl hD hM hr W hJ x₀ π
  have hy : ∀ s ∈ R, |c.target i s| ≤ Y := fun s hs => by obtain ⟨o, ho⟩ := hR s hs; rw [ho]; exact hY _ _ _ _
  have a1 := blend_le (c := c) (i := i) (g := fun m => moving c (f m) β r Y) hY0 hP hs h1 (fun m R x a => clip_abs hY0.le _) (hm i) hy
  have a2 := moving_against (c := c) (f := f (m i)) (i := i) hβ hr0 hβL hL0 hY0.le (hL (m i) i) (hU i) hy
  have a3 := fit_mostly (f := fun i => f (m i) i) (i := i) hgood
  have a4 : missSq w c (left w c (fun i => f (m i) i) U) i R ≤ Z := by
    refine le_trans (le_of_eq ?_) (hZ i R hN hR)
    unfold missSq; congr 1; funext R s; simp only [miss, left]; ring
  have a5 : fitSq c (fun i => f (m i) i) (U i) i R = fitSq c (f (m i)) (U i) i R := rfl
  have hn : (R.length : ℝ) ≤ N := Nat.cast_le.2 hN
  have a6 : (r ^ 2 + 4 * r * path (U i) R) / β ≤ (r ^ 2 + 4 * r * V) / β := by have := hV i R hN; gcongr
  have a7 : 4 * Y ^ 2 * (β * L * R.length) ≤ 4 * Y ^ 2 * (β * L * N) := by gcongr
  have a8 := mul_le_mul_of_nonneg_left (hΛ i) (by positivity : 0 ≤ 8 * Y ^ 2)
  rw [hg, hG]; linarith
end Life

/-! ### The dear rate is real -/

section Conspire

/-- Two states. The mean pay is `ζ` in one and `-ζ` in the other, a fair coin adds or takes `B`, and another says which state is next. -/
noncomputable def turns (ζ B : ℝ) : World Bool Unit (Bool × Bool) where
  p _ _ _ := 1 / 4
  pos _ _ _ := by norm_num
  one _ _ := by norm_num
  next _ _ o := o.2
  pay x _ o := (if x then ζ else -ζ) + if o.1 then B else -B

/-- One claim: nothing is worth anything. Its targets are the pay. -/
def naught : Claims Bool Unit Unit where
  q _ _ _ := 0
  rate _ := 0
  act _ _ := ()
  top _ _ _ := le_rfl

open Classical in
/-- State and coin always on the side the forecast `q` isn't. -/
noncomputable def plot (ζ B : ℝ) (q : List ℝ → ℝ) : ℕ → List (Step Bool Unit)
  | 0 => []
  | n + 1 =>
    let R := plot ζ B q n
    let s := decide (q (R.map Step.r) ≤ 0)
    (turns ζ B).step s () (s, decide (q ((if s then ζ + B else -(ζ + B)) :: R.map Step.r) ≤ 0)) :: R

lemma pay_eq (ζ B : ℝ) (s t : Bool) : (turns ζ B).pay s () (s, t) = if s then ζ + B else -(ζ + B) := by cases s <;> simp [turns]; ring

lemma naught_target (s : Step Bool Unit) : naught.target () s = s.r := by simp [Claims.target, Claims.v, naught]

lemma naught_mid (ζ B : ℝ) (x : Bool) : mid (turns ζ B) naught () x () = if x then ζ else -ζ := by
  simp only [mid, naught_target, Fintype.sum_prod_type, Fintype.sum_bool, turns, World.step]
  cases x <;> simp <;> ring

lemma plot_lived (ζ B : ℝ) (q : List ℝ → ℝ) (π : List (Step Bool Unit) → Bool → Unit) : ∀ n, (turns ζ B).Lived π (decide (q [] ≤ 0)) (plot ζ B q n) (decide (q ((plot ζ B q n).map Step.r) ≤ 0))
  | 0 => rfl
  | n + 1 => by
    refine ⟨plot_lived ζ B q π n, (_, _), rfl, ?_⟩
    simp only [plot, List.map_cons, World.step, pay_eq]
    simp only [turns]

/-- **A head that can't tell the two states apart**, reading only the pay so far, has a life that may come to it on which it is `N (ζ² + 2 B ζ)` worse than luck. -/
theorem conspired {ζ B : ℝ} (hζ : 0 ≤ ζ) (hB : 0 ≤ B) (q : List ℝ → ℝ) : ∀ n,
    luckSq (turns ζ B) naught () (plot ζ B q n) + n * (ζ ^ 2 + 2 * B * ζ) ≤ headSq naught (fun _ R _ _ => q (R.map Step.r)) () (plot ζ B q n)
  | 0 => by simp [plot, luckSq, headSq, along]
  | n + 1 => by
    have ih := conspired hζ hB q n
    simp only [plot, luckSq, headSq, along, luck, naught_target] at ih ⊢
    have hm := naught_mid ζ B (decide (q ((plot ζ B q n).map Step.r) ≤ 0))
    simp only [World.step, pay_eq] at hm ⊢
    rw [hm]; push_cast
    by_cases h : q ((plot ζ B q n).map Step.r) ≤ 0
    · simp only [h, decide_true, ite_true]; nlinarith [mul_nonneg (neg_nonneg.2 h) (add_nonneg hζ hB), sq_nonneg (q ((plot ζ B q n).map Step.r))]
    · simp only [h, decide_false, Bool.false_eq_true, ite_false]; nlinarith [mul_nonneg (not_le.1 h).le (add_nonneg hζ hB), sq_nonneg (q ((plot ζ B q n).map Step.r))]

lemma plot_length (ζ B : ℝ) (q : List ℝ → ℝ) : ∀ n, (plot ζ B q n).length = n
  | 0 => rfl
  | n + 1 => by simp [plot, plot_length ζ B q n]

/-- So no such head learns, in the sense of `Learns`, at the price of `ζ²` an act. -/
theorem dear {ζ B : ℝ} (hζ : 0 ≤ ζ) (hB : 0 ≤ B) (q : List ℝ → ℝ) {p : Unit → ℝ} {G : ℝ} {N : ℕ} (hL : Learns (turns ζ B) naught (fun _ R _ _ => q (R.map Step.r)) p G N) :
    N * (ζ ^ 2 + 2 * B * ζ) ≤ G + p () := by
  have h := hL _ (plot_length ζ B q N).le (made_of_lived _ _ (plot_lived ζ B q (fun _ _ => ()) N)) ()
  linarith [conspired hζ hB q N]

end Conspire
end SecondHead
end Bamdp

#print axioms Bamdp.SecondHead.moving_against
#print axioms Bamdp.SecondHead.moving_learns
#print axioms Bamdp.SecondHead.blend_le
#print axioms Bamdp.SecondHead.blend_learns
#print axioms Bamdp.SecondHead.keys_learn
#print axioms Bamdp.SecondHead.left_le
#print axioms Bamdp.SecondHead.one_life_mostly
#print axioms Bamdp.SecondHead.learned_life
#print axioms Bamdp.SecondHead.dear
