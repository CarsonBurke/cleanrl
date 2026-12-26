import BamdpFadingWrite

/-!
# A reading of `BamdpFadingWrite`

* `one_deep_any`: `one_deep` doesn't need hopes that never rise. `G` need only count the falls. `one_deep_steps`: with `g t` the most any target falls after episode `t`, `√(n ∑ g / c)`.
* `told_truth`, `real_lack`: what is needed for "never too little" is hopes never below the TRUTH on the day of the write. The loss in pay has a third part that `lacks_le` leaves out: what the hopes were too high at the act after the own one.
* `empty_until`: the bound of `one_deep_root` is above the trivial one, `n D`, up to `(2 |χ| + 1)² C` episodes.
* `deep`: `between` at any depth, for one plan kept whole. The lower side holds for any kept plan, so for next acts kept on different days.
* `elsewhere`: but only for keys that were WRITTEN. A key read from others by parts of both signs can be told too low, or above its old number, though nothing it leads to has moved. `read_off`: how much is owed then.
* `runs_low`: `two_days` as a run. Hopes only fall, the agent does what it is told most of, writes each target by today's hopes, lets go by its own errors; it loses an eighth every second episode for ever and sees no own error.
* `locks_in_any`: the lock needs only that the kept next act isn't changed. The doubt may grow as it likes, if the choice doesn't read it.
* `both`: `must_meet_next` in a form that passes to means, so to agents that draw. `sees`: one that reads its own hopes at the next place loses nothing.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace FadingWrite
namespace Checks
open LossyMemory hiding worth told
open Ladder Account HeldPlan
open Episodes hiding kept
open SlowActs (ahead ahead_mono ahead_const)

section OneDeep
variable {j : Type*} [Fintype j] [DecidableEq j]
variable {D c : ℝ} {θ : ℕ → j → ℝ} {x : ℕ → j → ℝ} {K : Set (j → ℝ)} {G : ℕ → ℝ}

/-- `Falls` without `falls`: targets may rise, `G` counts how far they fall. -/
structure Moves (K : Set (j → ℝ)) (D : ℝ) (θ : ℕ → j → ℝ) (G : ℕ → ℝ) : Prop where
  most : ∀ a ∈ K, ∀ t, a ⬝ᵥ θ t ≤ D
  least : ∀ a ∈ K, ∀ t, 0 ≤ a ⬝ᵥ θ t
  moves : ∀ a ∈ K, ∀ s t, s ≤ t → a ⬝ᵥ θ s - a ⬝ᵥ θ t ≤ G s - G t
  mono : ∀ s t, s ≤ t → G t ≤ G s

/-- `Right` without `0 ≤ w`. -/
structure Holds (c : ℝ) (θ : ℕ → j → ℝ) (G : ℕ → ℝ) (t : ℕ) (σ : Mem j) : Prop where
  symm : σ.Pᵀ = σ.P
  twice : σ.P * σ.P = σ.P
  reads : σ.P *ᵥ (θ σ.s - σ.m) = θ σ.s - σ.m
  past : σ.s ≤ t
  wc : σ.w < c
  moved : σ.w ≤ (t - σ.s : ℝ) * (G σ.s - G t)
  few : c * (σ.r : ℝ) ^ 2 ≤ σ.s * (G 0 - G σ.s)

lemma reads_day {t : ℕ} {σ : Mem j} (h : Holds c θ G t σ) {a : j → ℝ} (ha : a ⬝ᵥ σ.P *ᵥ a = 0) : a ⬝ᵥ σ.m = a ⬝ᵥ θ σ.s := by
  rw [form_sq h.symm h.twice] at ha
  have h1 : σ.P *ᵥ a = 0 := dotProduct_self_eq_zero.1 ha
  have h2 : a ⬝ᵥ (θ σ.s - σ.m) = 0 := by rw [← h.reads, dotProduct_mulVec, ← mulVec_transpose, h.symm, h1, zero_dotProduct]
  rw [dotProduct_sub] at h2; linarith

lemma told_le (F : Moves K D θ G) {t : ℕ} {σ : Mem j} (h : Holds c θ G t σ) {a : j → ℝ} (ha : a ∈ K) : told D σ a ≤ D := by
  unfold told; split_ifs with h1
  · rw [reads_day h h1]; exact F.most a ha _
  · exact le_rfl

/-- **Never less than the truth** `θ'`, if no day's hopes were: nothing is asked of how hopes move. -/
theorem told_truth (F : Moves K D θ G) {θ' : j → ℝ} {t : ℕ} {σ : Mem j} (h : Holds c θ G t σ) {a : j → ℝ} (ha : a ∈ K) (high : ∀ s, a ⬝ᵥ θ' ≤ a ⬝ᵥ θ s) : a ⬝ᵥ θ' ≤ told D σ a := by
  unfold told; split_ifs with h1
  · rw [reads_day h h1]; exact high _
  · exact (high 0).trans (F.most a ha 0)

lemma holds_write (F : Moves K D θ G) (hc : 0 < c) {t : ℕ} {σ : Mem j} (h : Holds c θ G t σ) {a : j → ℝ} (ha : a ∈ K) : Holds c θ G (t + 1) (write c θ t a σ) := by
  have p := h.past
  have p' : (σ.s : ℝ) ≤ t := by exact_mod_cast p
  unfold write; split_ifs with h1 h2
  · rw [reads_day h h1] at h2
    have e1 := F.moves a ha σ.s (t + 1) (by omega)
    have g1 := F.mono t (t + 1) (by omega); have g2 := F.mono σ.s t p; have g0 := F.mono 0 σ.s (by omega)
    have key : c ≤ ((t : ℝ) + 1 - σ.s) * (G σ.s - G (t + 1)) := by nlinarith [h.moved, mul_nonneg (sub_nonneg.2 p') (sub_nonneg.2 g1)]
    refine ⟨transpose_one, one_mul 1, by simp, le_rfl, hc, by simp, ?_⟩
    simp only; push_cast
    set s : ℝ := (σ.s : ℝ) with hs; set τ : ℝ := (t : ℝ) + 1 - s; set g := G 0 - G (Mem.s σ); set f := G (Mem.s σ) - G (t + 1); set r : ℝ := (σ.r : ℝ) with hr
    have s0 : 0 ≤ s := Nat.cast_nonneg _
    have τ0 : 0 ≤ τ := by simp only [τ]; linarith
    have g3 : 0 ≤ g := by simp only [g]; linarith
    have f0 : 0 ≤ f := by simp only [f]; linarith
    have r0 : 0 ≤ r := Nat.cast_nonneg _
    have few : c * r ^ 2 ≤ s * g := h.few
    have q : 2 * (c * r) ≤ s * f + τ * g := by
      refine abs_le_of_sq_le_sq' (a := 2 * (c * r)) ?_ (by positivity) |>.2
      have q1 : c * r ^ 2 * c ≤ s * g * (τ * f) := mul_le_mul few key hc.le (by positivity)
      nlinarith [sq_nonneg (s * f - τ * g)]
    have e : ((t : ℝ) + 1) * (G 0 - G (t + 1)) = (s + τ) * (g + f) := by simp only [τ, g, f]; ring
    rw [e]; nlinarith
  · rw [reads_day h h1] at h2 ⊢
    have e1 := F.moves a ha σ.s (t + 1) (by omega)
    have g1 := F.mono t (t + 1) (by omega)
    refine ⟨h.symm, h.twice, h.reads, by simp only; omega, by simpa using h2, ?_, h.few⟩
    simp only; push_cast
    nlinarith [h.moved, mul_nonneg (sub_nonneg.2 p') (sub_nonneg.2 g1)]
  · set q := a ⬝ᵥ σ.P *ᵥ a with hq
    set f := σ.P *ᵥ a with hf
    have ff : f ⬝ᵥ f = q := (form_sq h.symm h.twice a).symm
    have Pf : σ.P *ᵥ f = f := by rw [hf, mulVec_mulVec, h.twice]
    have fP : f ᵥ* σ.P = f := by rw [← mulVec_transpose, h.symm, Pf]
    have g1 := F.mono t (t + 1) (by omega); have g2 := F.mono σ.s t p
    have az : f ⬝ᵥ (θ σ.s - σ.m) = a ⬝ᵥ θ σ.s - a ⬝ᵥ σ.m := by
      rw [hf, ← dotProduct_sub, ← h.reads, dotProduct_mulVec a, ← mulVec_transpose, h.symm, dotProduct_mulVec, ← mulVec_transpose, h.symm, mulVec_mulVec, h.twice]
    refine ⟨?_, ?_, ?_, by simp only; omega, h.wc, ?_, h.few⟩
    · simp only [transpose_sub, transpose_smul, transpose_vecMulVec, h.symm]
    · simp only [sub_mul, mul_sub, h.twice, smul_mul_assoc, mul_smul_comm, mul_vecMulVec, vecMulVec_mul, Pf, fP]
      rw [vecMulVec_mulVec, ff]
      ext i i'; simp [vecMulVec_apply, h1]
    · simp only
      have e : θ σ.s - (σ.m + ((a ⬝ᵥ θ σ.s - a ⬝ᵥ σ.m) / q) • f) = (θ σ.s - σ.m) - ((a ⬝ᵥ θ σ.s - a ⬝ᵥ σ.m) / q) • f := by abel
      rw [e, sub_mulVec, mulVec_sub, mulVec_smul, h.reads, Pf, smul_mulVec, vecMulVec_mulVec, dotProduct_sub, dotProduct_smul, ff, az]
      ext i; simp [h1]
    · simp only; push_cast
      nlinarith [h.moved, mul_nonneg (sub_nonneg.2 p') (sub_nonneg.2 g1)]

theorem holds_kept (F : Moves K D θ G) (hc : 0 < c) (hx : ∀ t, x t ∈ K) : ∀ t, Holds c θ G t (kept c θ x t)
  | 0 => ⟨transpose_one, one_mul 1, by simp [kept], le_rfl, hc, by simp [kept], by simp [kept]⟩
  | t + 1 => holds_write F hc (holds_kept F hc hx t) (hx t)

lemma sum_le (F : Moves K D θ G) (hc : 0 < c) (hx : ∀ t, x t ∈ K) (n : ℕ) :
    tooMuch D c θ x n ≤ (Fintype.card j * D + c + D) * (kept c θ x n).r + (Fintype.card j - (kept c θ x n).P.trace) * D + (kept c θ x n).w := by
  induction n with
  | zero => simp [tooMuch, kept]
  | succ n ih =>
    have h := holds_kept (c := c) F hc hx n
    have t0 := trace_nn h.symm h.twice
    have D0 : 0 ≤ D := (F.least _ (hx n) 0).trans (F.most _ (hx n) 0)
    have b1 := told_le F h (hx n); have b2 := F.least _ (hx n) (n + 1)
    rw [tooMuch, sum_range_succ, ← tooMuch]
    set σ := kept c θ x n with hσ
    have e : kept c θ x (n + 1) = write c θ n (x n) σ := rfl
    rw [e]; unfold write told at *
    split_ifs with h1 h2
    · rw [ite_eq_left h1] at b1
      simp only [trace_one, sub_self, zero_mul, add_zero]; push_cast
      nlinarith [mul_nonneg t0 D0, h.wc]
    · simp only; linarith
    · rw [ite_eq_right h1] at b1
      have e2 : (σ.P - (x n ⬝ᵥ σ.P *ᵥ x n)⁻¹ • vecMulVec (σ.P *ᵥ x n) (σ.P *ᵥ x n)).trace = σ.P.trace - 1 := by
        rw [trace_sub, trace_smul, trace_vecMulVec, ← form_sq h.symm h.twice, smul_eq_mul, inv_mul_cancel₀ h1]
      simp only [e2]; linarith

/-- **`one_deep` for hopes that also rise.** The same rule, the same bound; `G 0 - G n` is all that targets FELL, rises not taken off. -/
theorem one_deep_any (F : Moves K D θ G) (hc : 0 < c) (hx : ∀ t, x t ∈ K) (n : ℕ) :
    tooMuch D c θ x n ≤ (Fintype.card j * D + c + D) * (1 + √(n * (G 0 - G n) / c)) := by
  have h := holds_kept (c := c) F hc hx n
  have D0 : 0 ≤ D := (F.least _ (hx n) 0).trans (F.most _ (hx n) 0)
  have t0 := trace_nn h.symm h.twice
  have r1 : ((kept c θ x n).r : ℝ) ≤ √(n * (G 0 - G n) / c) := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [le_div_iff₀ hc]
    have g1 := F.mono 0 (kept c θ x n).s (by omega); have g2 := F.mono _ _ h.past
    calc _ = c * ((kept c θ x n).r : ℝ) ^ 2 := by ring
      _ ≤ _ := h.few
      _ ≤ _ := mul_le_mul (by exact_mod_cast h.past) (by linarith) (by linarith) (Nat.cast_nonneg _)
  have h1 := sum_le (c := c) F hc hx n
  have h2 := mul_le_mul_of_nonneg_left r1 (by positivity : 0 ≤ Fintype.card j * D + c + D)
  nlinarith [h.wc, mul_nonneg t0 D0]

/-- With `g t ≥ 0` the most any target falls from `t` to `t + 1`. -/
theorem one_deep_steps {g : ℕ → ℝ} (g0 : ∀ t, 0 ≤ g t) (most : ∀ a ∈ K, ∀ t, a ⬝ᵥ θ t ≤ D) (least : ∀ a ∈ K, ∀ t, 0 ≤ a ⬝ᵥ θ t) (step : ∀ a ∈ K, ∀ t, a ⬝ᵥ θ t - a ⬝ᵥ θ (t + 1) ≤ g t)
    (hc : 0 < c) (hx : ∀ t, x t ∈ K) (n : ℕ) : tooMuch D c θ x n ≤ (Fintype.card j * D + c + D) * (1 + √(n * (∑ t ∈ range n, g t) / c)) := by
  have F : Moves K D θ (fun t => -∑ k ∈ range t, g k) := by
    refine ⟨most, least, fun a ha s t hst => ?_, fun s t hst => ?_⟩
    · induction t, hst using Nat.le_induction with
      | base => simp
      | succ t _ ih => rw [sum_range_succ]; linarith [step a ha t]
    · exact neg_le_neg (sum_le_sum_of_subset_of_nonneg (range_mono hst) fun k _ _ => g0 k)
  simpa using one_deep_any F hc hx n

/-- **What is lost in pay.** `r`, `θ'` the truth; `after` what the own act's next place pays the agent. Three parts: the hope at the own act, what the critic told too much of it, and what the hopes were too high at the act AFTER it. `lacks_le` has the first two only, since it takes what follows at its hope. -/
theorem real_lack {A : Type*} (F : Moves K D θ G) {t : ℕ} {σ : Mem j} (h : Holds c θ G t σ) {χ : A → j → ℝ} (hχ : ∀ a, χ a ∈ K) {u r : A → ℝ} (hu : ∀ a, r a ≤ u a) {θ' : j → ℝ} (high : ∀ a s, χ a ⬝ᵥ θ' ≤ χ a ⬝ᵥ θ s) {own : A}
    (best : ∀ a, u a + told D σ (χ a) ≤ u own + told D σ (χ own)) (after : ℝ) (a : A) :
    (r a + χ a ⬝ᵥ θ') - (r own + after) ≤ (u own - r own) + (told D σ (χ own) - χ own ⬝ᵥ θ (t + 1)) + (χ own ⬝ᵥ θ (t + 1) - after) := by
  linarith [best a, hu a, told_truth F h (hχ a) (high a)]

/-- **The bound says nothing** beyond `n D`, which is trivial, up to `(2 |χ| + 1)² C` episodes. -/
theorem empty_until {d D C : ℝ} {n : ℕ} (hd : 0 ≤ d) (hD : 0 ≤ D) (hC : 0 ≤ C) (hn : (n : ℝ) ≤ (2 * d + 1) ^ 2 * C) : n * D ≤ (2 * d + 1) * D * (1 + √(C * n)) := by
  have n0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have h : (n : ℝ) ≤ (2 * d + 1) * √(C * n) := by
    refine abs_le_of_sq_le_sq' (a := (n : ℝ)) ?_ (by positivity) |>.2
    rw [mul_pow, Real.sq_sqrt (by positivity)]; nlinarith [mul_le_mul_of_nonneg_right hn n0]
  nlinarith [mul_le_mul_of_nonneg_right h hD, mul_nonneg (by positivity : 0 ≤ 2 * d + 1) hD]
end OneDeep

section Depth
variable {P A X : Type*} [Fintype X] [Fintype A] [Nonempty A] {Q₀ : Map P A X}

/-- What acts are worth by the hopes `u`, `l` acts to come after. -/
noncomputable def best' (Q₀ : Map P A X) (u : ℕ → P → A → ℝ) : ℕ → P → A → ℝ
  | 0 => u 0
  | l + 1 => fun x a => u (l + 1) x a + ahead Q₀ (top (best' Q₀ u l)) x a

/-- What they are worth by `u` if the kept plan `π` is followed after them. -/
noncomputable def along (Q₀ : Map P A X) (π : ℕ → P → A) (u : ℕ → P → A → ℝ) : ℕ → P → A → ℝ
  | 0 => u 0
  | l + 1 => fun x a => u (l + 1) x a + ahead Q₀ (fun y => along Q₀ π u l y (π l y)) x a

/-- Whatever plan was kept, and of whatever days its acts: its word today is never above what is so by today's hopes. -/
theorem never_above (π : ℕ → P → A) (u : ℕ → P → A → ℝ) : ∀ l x a, along Q₀ π u l x a ≤ best' Q₀ u l x a
  | 0, _, _ => le_rfl
  | l + 1, x, a => add_le_add le_rfl (ahead_mono (fun y => (never_above π u l y _).trans (le_top _ y _)) x a)

/-- **`between` at any depth**, the plan `π` kept whole from one day, with hopes `u`; today's are `u'`. The gap is the fall of the hopes along the kept plan, summed over all its acts. -/
theorem deep {u u' : ℕ → P → A → ℝ} (h : ∀ l y b, u' l y b ≤ u l y b) {π : ℕ → P → A} (hπ : ∀ l y, best' Q₀ u l y (π l y) = top (best' Q₀ u l) y) (l : ℕ) (x : P) (a : A) :
    along Q₀ π u' l x a ≤ best' Q₀ u' l x a ∧ best' Q₀ u' l x a ≤ best' Q₀ u l x a ∧
      best' Q₀ u l x a - along Q₀ π u' l x a = along Q₀ π (fun l y b => u l y b - u' l y b) l x a := by
  refine ⟨never_above π u' l x a, ?_, ?_⟩
  · induction l generalizing x a with
    | zero => exact h 0 x a
    | succ l ih => exact add_le_add (h _ x a) (ahead_mono (fun y => sup'_le _ _ fun b _ => (ih y b).trans (le_top _ y b)) x a)
  · induction l generalizing x a with
    | zero => rfl
    | succ l ih =>
      have e : ahead Q₀ (fun y => along Q₀ π (fun l y b => u l y b - u' l y b) l y (π l y)) x a = ahead Q₀ (top (best' Q₀ u l)) x a - ahead Q₀ (fun y => along Q₀ π u' l y (π l y)) x a := by
        simp only [ahead, ← sum_sub_distrib, ← mul_sub, ← ih, hπ]
      simp only [best', along]; rw [e]; ring

/-- What the two rooms' acts are told to be worth. In the first room the first act falls from 1 to 0, the second stays a half. In the second room nothing moves. -/
noncomputable def was : Fin 2 → Fin 2 → ℝ := ![![1, 1 / 2], ![1 / 2, 0]]
noncomputable def now : Fin 2 → Fin 2 → ℝ := ![![0, 1 / 2], ![1 / 2, 0]]

/-- **Doubt IS owed for moves elsewhere, where keys are shared.** Keys are the chances of the two rooms: `a` leads to the first, `b` to either by halves, `c = 2 b - a` to the second, where nothing has moved, so its own best plan hasn't fallen. `b` was written before the fall, so by the first room's first act, and `a` after it, by the second. Today's word of `c` is then 0, a half too low, with no doubt left. The other way about it is 1, above its number of every day. -/
theorem elsewhere : let a : Fin 2 → ℝ := ![1, 0]; let b : Fin 2 → ℝ := ![1 / 2, 1 / 2]; let c : Fin 2 → ℝ := ![0, 1]
    c = 2 • b - a ∧ (∀ y k, now y k ≤ was y k) ∧ now 1 = was 1 ∧ c ⬝ᵥ (fun y => top now y) = 1 / 2 ∧ c ⬝ᵥ (fun y => top was y) = 1 / 2 ∧
      (∀ m : Fin 2 → ℝ, a ⬝ᵥ m = now 0 1 → b ⬝ᵥ m = (now 0 0 + now 1 0) / 2 → c ⬝ᵥ m = 0) ∧
      (∀ m : Fin 2 → ℝ, a ⬝ᵥ m = now 0 0 → b ⬝ᵥ m = (now 0 1 + now 1 0) / 2 → c ⬝ᵥ m = 1) := by
  have t : ∀ f : Fin 2 → Fin 2 → ℝ, f 1 = ![1 / 2, 0] → top f 1 = 1 / 2 := fun f hf => by
    refine le_antisymm (sup'_le _ _ fun k _ => ?_) ((le_of_eq (by simp [hf])).trans (le_top f 1 0))
    rw [hf]; fin_cases k <;> simp
  refine ⟨?_, ?_, rfl, ?_, ?_, fun m h1 h2 => ?_, fun m h1 h2 => ?_⟩
  · ext i; fin_cases i <;> simp
  · intro y k; fin_cases y <;> fin_cases k <;> simp [now, was]
  · simp [dotProduct, Fin.sum_univ_two, t now rfl]
  · simp [dotProduct, Fin.sum_univ_two, t was rfl]
  · simp [dotProduct, Fin.sum_univ_two, now] at h1 h2 ⊢; linarith
  · simp [dotProduct, Fin.sum_univ_two, now] at h1 h2 ⊢; linarith

/-- **How much is owed** for a key read from written ones with parts `p`: the gap `g i` of each written key, by the size of its part. `θ` is what is so by today's hopes, `m` the weights. -/
theorem read_off {j ι : Type*} [Fintype j] [Fintype ι] {B : ι → j → ℝ} {θ m : j → ℝ} {g p : ι → ℝ} (h : ∀ i, |B i ⬝ᵥ θ - B i ⬝ᵥ m| ≤ g i) :
    |(∑ i, p i • B i) ⬝ᵥ θ - (∑ i, p i • B i) ⬝ᵥ m| ≤ ∑ i, |p i| * g i := by
  rw [sum_dotProduct, sum_dotProduct, ← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
  rw [smul_dotProduct, smul_dotProduct, smul_eq_mul, smul_eq_mul, ← mul_sub, abs_mul]
  exact mul_le_mul_of_nonneg_left (h i) (abs_nonneg _)
end Depth

section Run

/-- The write of `one_deep`, but by TODAY's target. All else is the same: own errors are added up, at `c` all doubt comes back. -/
noncomputable def today (c : ℝ) (θ : ℕ → Fin 2 → ℝ) (t : ℕ) (a : Fin 2 → ℝ) (σ : Mem (Fin 2)) : Mem (Fin 2) := write c θ t a { σ with s := t + 1 }

/-- The numbers of `two_days`. One room is hoped to pay 1 and pays nothing, which the agent sees when it goes there in the first episode; the other pays a half. -/
noncomputable def hopes (t : ℕ) : Fin 2 → ℝ := if t ≤ 1 then ![1, 3 / 4] else ![0, 1 / 4]

/-- Two starts. At the first: `a`, to the room that is hoped to pay 1, or an act that ends. At the second: `b`, to either room by halves, or `c = 2 b - a`, to the other room. -/
noncomputable def key : Fin 2 → Fin 2 → Fin 2 → ℝ := ![![![1, 0], ![0, 0]], ![![0, 1], ![-1, 2]]]
/-- What the act itself is hoped to pay in episode `t`: `a` first 1, and nothing once it was done. The others are known. -/
noncomputable def fee (t : ℕ) : Fin 2 → Fin 2 → ℝ := ![![if t = 0 then 1 else 0, 3 / 2], ![1 / 8, 0]]
/-- The starts take turns. -/
def start (t : ℕ) : Fin 2 := if t % 2 = 0 then 0 else 1
/-- What is done. That it is what is told most of is shown below. -/
def own (t : ℕ) : Fin 2 := if t % 2 = 0 ∧ t ≠ 0 then 1 else 0

noncomputable def mem (c : ℝ) : ℕ → Mem (Fin 2)
  | 0 => ⟨1, 0, 0, 0, 0⟩
  | t + 1 => today c hopes t (key (start t) (own t)) (mem c t)

lemma mem1 (c : ℝ) : mem c 1 = ⟨!![0, 0; 0, 1], ![1, 0], 1, 0, 0⟩ := by
  have e : key (start 0) (own 0) = ![1, 0] := by simp [start, own, key]
  have q : (![1, 0] : Fin 2 → ℝ) ⬝ᵥ ![1, 0] = 1 := by simp [dotProduct, Fin.sum_univ_two]
  have h : (![1, 0] : Fin 2 → ℝ) ⬝ᵥ hopes 1 = 1 := by simp [hopes, dotProduct, Fin.sum_univ_two]
  simp only [mem, today, write, e, zero_add, one_mulVec, q, one_ne_zero, ite_false, h, dotProduct_zero, inv_one, one_smul, sub_zero, div_one]
  congr 1
  ext i k; fin_cases i <;> fin_cases k <;> simp

lemma mem2 (c : ℝ) : mem c 2 = ⟨0, ![1, 1 / 4], 2, 0, 0⟩ := by
  have e : key (start 1) (own 1) = ![0, 1] := by simp [start, own, key]
  have f : (!![0, 0; 0, 1] : Matrix (Fin 2) (Fin 2) ℝ) *ᵥ ![0, 1] = ![0, 1] := by ext i; fin_cases i <;> simp [mulVec, dotProduct, Fin.sum_univ_two]
  have q : (![0, 1] : Fin 2 → ℝ) ⬝ᵥ ![0, 1] = 1 := by simp [dotProduct, Fin.sum_univ_two]
  have h : (![0, 1] : Fin 2 → ℝ) ⬝ᵥ hopes 2 = 1 / 4 := by simp [hopes, dotProduct, Fin.sum_univ_two]
  have m : (![0, 1] : Fin 2 → ℝ) ⬝ᵥ ![1, 0] = 0 := by simp [dotProduct, Fin.sum_univ_two]
  rw [mem, mem1]
  simp only [today, write, e, f, q, one_ne_zero, ite_false, Nat.reduceAdd, h, m, inv_one, one_smul, sub_zero, div_one]
  congr 1
  · ext i k; fin_cases i <;> fin_cases k <;> simp
  · ext i; fin_cases i <;> simp

lemma mem_late {c : ℝ} (hc : 0 < c) (t : ℕ) : mem c (t + 2) = ⟨0, ![1, 1 / 4], t + 2, 0, 0⟩ := by
  induction t with
  | zero => exact mem2 c
  | succ t ih =>
    rw [show t + 1 + 2 = (t + 2) + 1 by ring, mem, ih]
    have e : key (start (t + 2)) (own (t + 2)) ⬝ᵥ ![1, 1 / 4] - key (start (t + 2)) (own (t + 2)) ⬝ᵥ hopes (t + 2 + 1) = 0 := by
      rcases Nat.mod_two_eq_zero_or_one t with h | h <;> simp [start, own, key, hopes, h, dotProduct, Fin.sum_univ_two]
    simp only [today, write, zero_mulVec, dotProduct_zero, ite_true, e, add_zero]
    rw [ite_eq_right (not_le.2 hc)]

/-- Hopes only fall there, by 1 in all: the premises of `one_deep` hold, with the least `D` there is. -/
theorem run_falls : Falls (Set.range fun e : Fin 2 × Fin 2 => key e.1 e.2) 1 hopes (fun t => if t ≤ 1 then 1 else 0) := by
  constructor
  · rintro _ ⟨⟨i, k⟩, rfl⟩ t
    unfold hopes; split_ifs <;> fin_cases i <;> fin_cases k <;> norm_num [key, dotProduct, Fin.sum_univ_two]
  · rintro _ ⟨⟨i, k⟩, rfl⟩ t
    unfold hopes; split_ifs <;> fin_cases i <;> fin_cases k <;> norm_num [key, dotProduct, Fin.sum_univ_two]
  · rintro _ ⟨⟨i, k⟩, rfl⟩ s t hst
    unfold hopes; split_ifs <;> first | omega | (fin_cases i <;> fin_cases k <;> norm_num [key, dotProduct, Fin.sum_univ_two])
  · rintro _ ⟨⟨i, k⟩, rfl⟩ s t hst
    simp only [hopes]; split_ifs <;> first | omega | (fin_cases i <;> fin_cases k <;> norm_num [key, dotProduct, Fin.sum_univ_two])
  · intro s t hst
    split_ifs <;> first | omega | norm_num

/-- **Targets of two days, in a run.** At every episode the own act is told strictly more than the other on offer. From the third episode on no own error is seen, so no doubt ever comes back, whatever `c`. And at every second start `c` pays an eighth more than what is done. -/
theorem runs_low {c : ℝ} (hc : 0 < c) :
    (∀ t, ∀ a ≠ own t, fee t (start t) a + told 1 (mem c t) (key (start t) a) < fee t (start t) (own t) + told 1 (mem c t) (key (start t) (own t))) ∧
    (∀ t, 2 ≤ t → told 1 (mem c t) (key (start t) (own t)) = key (start t) (own t) ⬝ᵥ hopes (t + 1) ∧ (mem c t).r = 0) ∧
    ∀ t, 2 ≤ t → t % 2 = 1 → (fee t (start t) 1 + key (start t) 1 ⬝ᵥ hopes (t + 1)) - (fee t (start t) (own t) + key (start t) (own t) ⬝ᵥ hopes (t + 1)) = 1 / 8 := by
  refine ⟨fun t a ha => ?_, fun t ht => ?_, fun t ht h => ?_⟩
  · match t with
    | 0 =>
      have : a = 1 := by fin_cases a <;> simp_all [own]
      subst this; norm_num [mem, told, start, own, key, fee, dotProduct, Fin.sum_univ_two]
    | 1 =>
      have : a = 1 := by fin_cases a <;> simp_all [own]
      subst this; rw [mem1]; norm_num [told, start, own, key, fee, dotProduct, mulVec, Fin.sum_univ_two]
    | t + 2 =>
      rw [mem_late hc]
      rcases Nat.mod_two_eq_zero_or_one t with h | h
      · have : a = 0 := by fin_cases a <;> simp_all [own]
        subst this; norm_num [told, start, own, key, fee, dotProduct, Fin.sum_univ_two, h, Nat.add_mod]
      · have : a = 1 := by fin_cases a <;> simp_all [own]
        subst this; norm_num [told, start, own, key, fee, dotProduct, Fin.sum_univ_two, h, Nat.add_mod]
  · obtain ⟨t, rfl⟩ := Nat.exists_eq_add_of_le' ht
    rw [mem_late hc]
    refine ⟨?_, rfl⟩
    rcases Nat.mod_two_eq_zero_or_one t with h | h <;> simp [told, start, own, key, hopes, h, dotProduct, Fin.sum_univ_two]
  · have h3 : ¬ t + 1 ≤ 1 := by omega
    norm_num [start, own, key, fee, hopes, h, h3, dotProduct, Fin.sum_univ_two]
end Run

section Lock
/-- **The lock asks less than `calm`.** Only the kept next act must stay when the other act is done; all else in the memory may change at every act, a doubt that grows with it. So process noise doesn't open it by itself: here the choice goes by the word alone. It must read the doubt. -/
theorem locks_in_any {M : Type*} (z : M → Fin 2) (wr : M → Fin 2 → M) (keep : ∀ μ, z μ = 0 → z (wr μ 1) = 0) {μ : M} (hμ : z μ = 0) (n : ℕ) :
    let own := fun μ => best (fun _ : Unit => word (z μ)) ()
    ∑ t ∈ range n, (top (fun _ : Unit => door false) () - door false (own ((fun μ => wr μ (own μ))^[t] μ))) = n * (1 / 4) := by
  intro own
  have o : ∀ μ, z μ = 0 → own μ = 1 := fun μ hμ => by
    by_contra e
    have h0 : own μ = 0 := by
      have := (own μ).isLt; ext; simp; have : (own μ).val ≠ 1 := fun h' => e (Fin.ext h')
      omega
    have h1 := Episodes.best_top (fun _ : Unit => word (z μ)) ()
    have h2 := le_top (fun _ : Unit => word (z μ)) () 1
    change word (z μ) (own μ) = _ at h1
    rw [← h1, h0, hμ] at h2; simp [word, room] at h2; norm_num at h2
  have st : ∀ t, z ((fun μ => wr μ (own μ))^[t] μ) = 0 := fun t => by
    induction t with
    | zero => exact hμ
    | succ t ih => rw [Function.iterate_succ_apply', o _ ih]; exact keep _ ih
  rw [sum_congr rfl fun t _ => by rw [o _ (st t), door_top], sum_const, card_range, nsmul_eq_mul]; simp [door]; norm_num

/-- `must_meet_next` in one line. It is linear in what is lacked, so it holds in the mean for agents that draw their rule. -/
theorem both (σ : List (Fin 2 × Option (Fin 2 × ℝ)) → Fin 2) (n : ℕ) (h : List (Fin 2 × Option (Fin 2 × ℝ))) : (n : ℝ) / 4 ≤ n * lacks true σ n h + lacks false σ n h := by
  have nn : ∀ t n h, 0 ≤ lacks t σ n h := fun t n => by
    induction n with
    | zero => intro h; exact le_rfl
    | succ n ih => intro h; exact add_nonneg (sub_nonneg.2 (le_top (fun _ : Unit => door t) () _)) (ih _)
  have n0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  rcases (must_meet_next σ n h).2 with h1 | h1
  · nlinarith [nn false n h, mul_le_mul_of_nonneg_left h1 n0]
  · nlinarith [mul_nonneg n0 (nn true n h)]

/-- In a lot of rules, drawn with chances `q`. -/
theorem both_drawn {ι : Type*} [Fintype ι] {q : ι → ℝ} (q0 : ∀ i, 0 ≤ q i) (q1 : ∑ i, q i = 1) (σ : ι → List (Fin 2 × Option (Fin 2 × ℝ)) → Fin 2) (n : ℕ) (h : List (Fin 2 × Option (Fin 2 × ℝ))) :
    (n : ℝ) / 4 ≤ n * (∑ i, q i * lacks true (σ i) n h) + ∑ i, q i * lacks false (σ i) n h := by
  calc (n : ℝ) / 4 = ∑ i, q i * (n / 4) := by rw [← sum_mul, q1, one_mul]
    _ ≤ ∑ i, q i * (n * lacks true (σ i) n h + lacks false (σ i) n h) := sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (both (σ i) n h) (q0 i)
    _ = _ := by rw [mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by ring

/-- **What isn't covered**: the two bodies differ in what the agent itself is told of the room's second act. One that looks there when it chooses lacks nothing in either, whatever the record. -/
theorem sees (t : Bool) (n : ℕ) : ∀ h, lacks t (fun _ => best (fun _ : Unit => door t) ()) n h = 0 := by
  induction n with
  | zero => intro h; rfl
  | succ n ih => intro h; rw [lacks, ih, ← Episodes.best_top (fun _ : Unit => door t) ()]; simp
end Lock
end Checks
end FadingWrite
end Bamdp

#print axioms Bamdp.FadingWrite.Checks.one_deep_any
#print axioms Bamdp.FadingWrite.Checks.one_deep_steps
#print axioms Bamdp.FadingWrite.Checks.told_truth
#print axioms Bamdp.FadingWrite.Checks.real_lack
#print axioms Bamdp.FadingWrite.Checks.empty_until
#print axioms Bamdp.FadingWrite.Checks.never_above
#print axioms Bamdp.FadingWrite.Checks.deep
#print axioms Bamdp.FadingWrite.Checks.elsewhere
#print axioms Bamdp.FadingWrite.Checks.read_off
#print axioms Bamdp.FadingWrite.Checks.run_falls
#print axioms Bamdp.FadingWrite.Checks.runs_low
#print axioms Bamdp.FadingWrite.Checks.locks_in_any
#print axioms Bamdp.FadingWrite.Checks.both
#print axioms Bamdp.FadingWrite.Checks.both_drawn
#print axioms Bamdp.FadingWrite.Checks.sees
