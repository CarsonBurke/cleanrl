import BamdpLinearFloor

/-!
# A reading of `BamdpLinearFloor`

**One dead direction alone: `N^(1/4)`.** `v = c + θ w`, `w · E w = 1`, `w · E c = 0`, no kick along `w`, `c` told.
* `two_sides`: worlds `± t` to either side. The best places themselves tell them apart by `t⁴` an act only, so they stay alike while `t⁴ N ≤ Y²`, and each act loses `t²` till then.
* `free_quarter`: any agent, any record, any prior of `θ` with density at least `g₀` near 0: the mean loss is at least `g₀ Y^(3/2) N^(1/4) / 132`. `free_worst`: in one of two worlds near 0 it is `Y √N / 40`.
* `felt_along`: the same for any body that is `Felt`. The question is put only to acts with `n₀` or more to go.
* `agent_at`, `agent_log`, `agent_quarter`: an agent that holds a guess, never nearer to 0 than `4⁻ⁱ`, till it has told `16ⁱ`. It loses `C N^(1/4)` in the mean over `|θ| ≤ 1`, and at one `θ ≠ 0` at most `2 + K (log₁₆ N + 3) / θ²`. `c` is told to it; that isn't shown for `c` not told.
* `quarter`: both sides in one body.
All but `felt_along` and `round_quarter` for `R = 0` and `B` with an inverse.

**The way there** (`T` of `level_floor`)
* `stay_cost`, `way_bounded`: bounded whatever `N`, by `κ g·Qg/2` with `Q g = Aᵀ ℓ`, `ℓ` the price of the settled place.

**A body with `R > 0`**
* `round_root`, `round_quarter`: `x' = α x + u + chance`, `0 ≤ α < 1`, pay `x'·v - q|x'|²/2 - r|u|²/2`: `Asks`, `Felt` and the bounded way there all hold, and the root and `N^(1/4)` with them.
-/

set_option linter.unusedSectionVars false

open Finset Matrix
namespace Bamdp
namespace LinearFloor
namespace Checks
open Ladder LossyMemory NearBest LinearBody
open Gait hiding life

section Dead
open MeasureTheory
variable {k u X H : Type*} [Fintype k] [Fintype u] [DecidableEq k] [DecidableEq u] [Fintype X] {D : Moves k u} {χ : Kicks k X} {G : (k → ℝ) → (u → ℝ) → ℝ} {b : H → k → ℝ} {nx : H → (u → ℝ) → X × Bool → H} {Y : ℝ}
variable {E : Matrix k k ℝ} {w c : k → ℝ} {l : ℕ → u → ℝ} {γ : ℝ}

/-- What an agent loses in the world `v`. -/
noncomputable def Lost (D : Moves k u) (χ : Kicks k X) (G : (k → ℝ) → (u → ℝ) → ℝ) (b : H → k → ℝ) (nx : H → (u → ℝ) → X × Bool → H) (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) (v : k → ℝ) : ℝ :=
  toll (life D χ G b nx v) σ (fun n h => loss D b v n h (σ n h)) N h₀

/-- How far from `E v` an act lands along `w`, squared. -/
noncomputable def off (D : Moves k u) (χ : Kicks k X) (b : H → k → ℝ) (E : Matrix k k ℝ) (w v : k → ℝ) (h : H) (a : u → ℝ) : ℝ := ∑ x, χ.c x * (w ⬝ᵥ (lands D χ (b h) a x - E *ᵥ v)) ^ 2

lemma toll_flat {O : Type*} [Fintype O] (L : Life H (u → ℝ) O) (σ : ℕ → H → u → ℝ) (q : ℝ) : ∀ n h, toll L σ (fun _ _ => q) n h = n * q := fun n => by
  induction n with
  | zero => intro h; simp [toll]
  | succ n ih => intro h; rw [toll]; simp only [ih]; rw [← sum_mul, L.one]; push_cast; ring

lemma off_nn (v h a) : 0 ≤ off D χ b E w v h a := sum_nonneg fun x _ => mul_nonneg (χ.nn x) (sq_nonneg _)

/-- Two worlds `t` to either side of `c`: the act tells of `t` by `t` itself, beside strays. -/
lemma seen_along (hw : w ⬝ᵥ E *ᵥ w = 1) (hc : w ⬝ᵥ E *ᵥ c = 0) {t s : ℝ} (hs : s ^ 2 = t ^ 2) (h : H) (a : u → ℝ) :
    ∑ x, χ.c x * (lands D χ (b h) a x ⬝ᵥ ((2 * t) • w)) ^ 2 ≤ 8 * t ^ 2 * (off D χ b E w (c + s • w) h a + t ^ 2) := by
  have e : 8 * t ^ 2 * (off D χ b E w (c + s • w) h a + t ^ 2) = ∑ x, χ.c x * (8 * t ^ 2 * ((w ⬝ᵥ (lands D χ (b h) a x - E *ᵥ (c + s • w))) ^ 2 + t ^ 2)) := by
    simp only [mul_add, sum_add_distrib, ← sum_mul, χ.one, one_mul]
    rw [off, mul_sum]; congr 1; exact sum_congr rfl fun x _ => by ring
  rw [e]
  refine sum_le_sum fun x _ => mul_le_mul_of_nonneg_left ?_ (χ.nn x)
  set z := lands D χ (b h) a x
  have e1 : w ⬝ᵥ (z - E *ᵥ (c + s • w)) = z ⬝ᵥ w - s := by
    rw [mulVec_add, mulVec_smul, dotProduct_sub, dotProduct_add, dotProduct_smul, hw, hc, dotProduct_comm]; simp
  rw [e1, dotProduct_smul, smul_eq_mul, ← hs]
  have : (2 * t * z ⬝ᵥ w) ^ 2 = 4 * s ^ 2 * (z ⬝ᵥ w) ^ 2 := by rw [hs]; ring
  rw [this]
  nlinarith [mul_nonneg (sq_nonneg s) (sq_nonneg (z ⬝ᵥ w - 2 * s))]

/-- **Two worlds, `t` to either side.** Any agent; `s₀ + s₁ Λ` bounds what it lands off its place along `w`. -/
theorem two_sides (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hM : ∀ n, (D.M n).PosDef) (hw : w ⬝ᵥ E *ᵥ w = 1) (hc : w ⬝ᵥ E *ᵥ c = 0)
    (hγ : 0 < γ) {n₀ : ℕ} (reads : ∀ n, n₀ ≤ n → l n ⬝ᵥ aims D n *ᵥ w = 1) (costs : ∀ n, n₀ ≤ n → ∀ e, γ * (l n ⬝ᵥ e) ^ 2 ≤ e ⬝ᵥ D.M n *ᵥ e)
    (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) {s₀ s₁ t : ℝ}
    (strays : ∀ s : ℝ, s ^ 2 = t ^ 2 → ∀ r, toll (life D χ G b nx (c + s • w)) σ (ere r fun n h => off D χ b E w (c + s • w) h (σ n h)) N h₀ ≤ s₀ + s₁ * Lost D χ G b nx σ N h₀ (c + s • w)) :
    2 * t ^ 2 * (N - n₀ : ℕ) ≤ (Lost D χ G b nx σ N h₀ (c + t • w) + Lost D χ G b nx σ N h₀ (c + (-t) • w)) * (2 / γ + 8 * t ^ 4 * N * s₁ / (3 * Y ^ 2)) + 16 * t ^ 4 * N / (3 * Y ^ 2) * (s₀ + t ^ 2 * N) := by
  set v := c + t • w with hv
  set v' := c + (-t) • w with hv'
  have hd : v - v' = (2 * t) • w := by rw [hv, hv', neg_smul, two_mul, add_smul]; abel
  set i : (k → ℝ) → H → (u → ℝ) → ℝ := fun v h a => 2 * t ^ 2 / (3 * Y ^ 2) * (off D χ b E w v h a + t ^ 2) with hi
  have i0 : ∀ v h a, 0 ≤ i v h a := fun v h a => mul_nonneg (by positivity) (add_nonneg (off_nn _ _ _) (sq_nonneg _))
  set Λ := Lost D χ G b nx σ N h₀ v with hΛ
  set Λ' := Lost D χ G b nx σ N h₀ v' with hΛ'
  -- what is told, over a life
  have told : ∀ s : ℝ, s ^ 2 = t ^ 2 → ∀ r, toll (life D χ G b nx (c + s • w)) σ (ere r fun n h => i (c + s • w) h (σ n h)) N h₀ ≤ 2 * t ^ 2 / (3 * Y ^ 2) * (s₀ + s₁ * Lost D χ G b nx σ N h₀ (c + s • w) + N * t ^ 2) := fun s hs r => by
    have h1 : toll (life D χ G b nx (c + s • w)) σ (ere r fun n h => i (c + s • w) h (σ n h)) N h₀ ≤
        toll (life D χ G b nx (c + s • w)) σ (fun n h => 2 * t ^ 2 / (3 * Y ^ 2) * (ere r (fun n h => off D χ b E w (c + s • w) h (σ n h)) n h + t ^ 2)) N h₀ :=
      toll_mono (fun n h => by
        unfold ere; split_ifs
        · exact le_rfl
        · positivity) _ _
    refine h1.trans ?_
    rw [toll_mul, toll_add, toll_flat]
    exact mul_le_mul_of_nonneg_left (by linarith [strays s hs r]) (by positivity)
  -- one act
  have act : ∀ r < N, n₀ ≤ r → 2 * t ^ 2 ≤ toll (life D χ G b nx v) σ (only r fun n h => (l r ⬝ᵥ (σ n h - D.best r (b h) v)) ^ 2) N h₀ + toll (life D χ G b nx v') σ (only r fun n h => (l r ⬝ᵥ (σ n h - D.best r (b h) v')) ^ 2) N h₀ +
      4 * t ^ 2 * (2 * t ^ 2 / (3 * Y ^ 2) * (2 * s₀ + s₁ * (Λ + Λ') + 2 * (N * t ^ 2))) := fun r hr hr' => by
    have h1 := pair_one (L := life D χ G b nx v) (L' := life D χ G b nx v') (σ := σ) rfl (e := fun h a => (l r ⬝ᵥ (a - D.best r (b h) v)) ^ 2) (e' := fun h a => (l r ⬝ᵥ (a - D.best r (b h) v')) ^ 2)
      (i := i v) (i' := i v') (D := 4 * t ^ 2) (by positivity) (fun _ _ => sq_nonneg _) (fun _ _ => sq_nonneg _) (i0 v) (i0 v')
      (fun h a p p' hp hp' => by
        have h1 := har_sq hp hp' (x := -(l r ⬝ᵥ (a - D.best r (b h) v))) (y := l r ⬝ᵥ (a - D.best r (b h) v'))
        have h2 : -(l r ⬝ᵥ (a - D.best r (b h) v)) + l r ⬝ᵥ (a - D.best r (b h) v') = 2 * t := by
          have h3 : l r ⬝ᵥ (D.best r (b h) v - D.best r (b h) v') = 2 * t := by rw [best_sub, hd, mulVec_smul, dotProduct_smul, reads r hr']; simp
          rw [← h3]; simp only [dotProduct_sub]; ring
        rw [h2, neg_sq] at h1; linarith)
      (fun h a p p' hp hp' => by
        refine le_trans ?_ (tells (D := D) (χ := χ) (b := b) (nx := nx) hY hG v v' h a hp hp')
        rw [hd]
        have b1 := seen_along (D := D) (χ := χ) (b := b) hw hc (t := t) (s := t) rfl h a
        have b2 := seen_along (D := D) (χ := χ) (b := b) hw hc (t := t) (s := -t) (neg_sq t) h a
        set S := ∑ x, χ.c x * (lands D χ (b h) a x ⬝ᵥ ((2 * t) • w)) ^ 2
        have S0 : 0 ≤ S := sum_nonneg fun x _ => mul_nonneg (χ.nn x) (sq_nonneg _)
        have h1 : har p p' * S ≤ p * (S / 4) + p' * (S / 4) := by have := mul_le_mul_of_nonneg_right (har_le hp hp') S0; linarith
        have h2 : har p p' * S ≤ p * (8 * t ^ 2 * (off D χ b E w v h a + t ^ 2) / 4) + p' * (8 * t ^ 2 * (off D χ b E w v' h a + t ^ 2) / 4) :=
          h1.trans (add_le_add (mul_le_mul_of_nonneg_left (by linarith) hp) (mul_le_mul_of_nonneg_left (by linarith) hp'))
        have h3 : har p p' * S / (3 * Y ^ 2) ≤ p * i v h a + p' * i v' h a := by
          rw [div_le_iff₀ (by positivity)]; refine h2.trans (le_of_eq ?_); simp only [hi]; field_simp; ring
        linarith)
      r (N - (r + 1)) h₀ 1 1 zero_le_one zero_le_one
    rw [show r + 1 + (N - (r + 1)) = N by omega] at h1
    have h2 := told t rfl r; have h3 := told (-t) (neg_sq t) r
    have h4 : har (1 : ℝ) 1 = 1 / 2 := by norm_num [har]
    rw [h4] at h1
    have h5 := mul_le_mul_of_nonneg_left (add_le_add h2 h3) (by positivity : 0 ≤ 4 * t ^ 2)
    simp only [one_mul] at h1
    refine (by linarith : 2 * t ^ 2 ≤ _).trans ((h1.trans (add_le_add_right h5 _)).trans (le_of_eq ?_))
    rw [← hΛ, ← hΛ']; ring
  -- all acts
  have ln : ∀ v n (h : H), 0 ≤ loss D b v n h (σ n h) := fun v n h => div_nonneg (by simpa [loss] using (hM n).posSemidef.dotProduct_mulVec_nonneg (σ n h - D.best n (b h) v)) zero_le_two
  have paid : ∀ v, ∑ r ∈ Ico n₀ N, toll (life D χ G b nx v) σ (only r fun n h => (l r ⬝ᵥ (σ n h - D.best r (b h) v)) ^ 2) N h₀ ≤ 2 / γ * Lost D χ G b nx σ N h₀ v := fun v => by
    have h1 : ∀ r, n₀ ≤ r → toll (life D χ G b nx v) σ (only r fun n h => (l r ⬝ᵥ (σ n h - D.best r (b h) v)) ^ 2) N h₀ ≤ 2 / γ * toll (life D χ G b nx v) σ (only r fun n h => loss D b v n h (σ n h)) N h₀ := fun r hr => by
      rw [← toll_mul]
      refine toll_mono (fun n h => ?_) _ _
      unfold only; split_ifs with hn
      · subst hn
        have := costs n hr (σ n h - D.best n (b h) v)
        change _ ≤ 2 / γ * ((σ n h - D.best n (b h) v) ⬝ᵥ D.M n *ᵥ (σ n h - D.best n (b h) v) / 2)
        rw [show 2 / γ * ((σ n h - D.best n (b h) v) ⬝ᵥ D.M n *ᵥ (σ n h - D.best n (b h) v) / 2) = (σ n h - D.best n (b h) v) ⬝ᵥ D.M n *ᵥ (σ n h - D.best n (b h) v) / γ by ring, le_div_iff₀ hγ]
        linarith
      · simp
    refine (sum_le_sum fun r hr => h1 r (mem_Ico.1 hr).1).trans ?_
    rw [← mul_sum, Lost, ← toll_acts _ σ (fun n h => loss D b v n h (σ n h))]
    refine mul_le_mul_of_nonneg_left (sum_le_sum_of_subset_of_nonneg (fun r hr => mem_range.2 (mem_Ico.1 hr).2) fun r _ _ => toll_nn (only_nn fun n h => ln v n h) _ _) (by positivity)
  have h1 := sum_le_sum fun r hr => act r (mem_Ico.1 hr).2 (mem_Ico.1 hr).1
  rw [sum_const, Nat.card_Ico, nsmul_eq_mul, sum_add_distrib, sum_add_distrib, sum_const, Nat.card_Ico, nsmul_eq_mul] at h1
  have h2 := paid v; have h3 := paid v'
  rw [← hΛ] at h2; rw [← hΛ'] at h3
  have L0 : ∀ v, 0 ≤ Lost D χ G b nx σ N h₀ v := fun v => toll_nn (ln v) _ _
  have k0 : 0 ≤ 2 * s₀ + s₁ * (Λ + Λ') + 2 * (N * t ^ 2) := by
    have a1 := (toll_nn (ere_nn (r := N) fun n h => off_nn (D := D) (χ := χ) (b := b) (E := E) (w := w) _ h (σ n h)) N h₀).trans (strays t rfl N)
    have a2 := (toll_nn (ere_nn (r := N) fun n h => off_nn (D := D) (χ := χ) (b := b) (E := E) (w := w) _ h (σ n h)) N h₀).trans (strays (-t) (neg_sq t) N)
    rw [← hΛ] at a1; rw [← hΛ'] at a2
    have : 0 ≤ (N : ℝ) * t ^ 2 := by positivity
    linarith
  have h4 : ((N - n₀ : ℕ) : ℝ) * (4 * t ^ 2 * (2 * t ^ 2 / (3 * Y ^ 2) * (2 * s₀ + s₁ * (Λ + Λ') + 2 * (N * t ^ 2)))) ≤ N * (4 * t ^ 2 * (2 * t ^ 2 / (3 * Y ^ 2) * (2 * s₀ + s₁ * (Λ + Λ') + 2 * (N * t ^ 2)))) :=
    mul_le_mul_of_nonneg_right (Nat.cast_le.2 (Nat.sub_le _ _)) (by positivity)
  have e : (Λ + Λ') * (2 / γ + 8 * t ^ 4 * N * s₁ / (3 * Y ^ 2)) + 16 * t ^ 4 * N / (3 * Y ^ 2) * (s₀ + t ^ 2 * N) = 2 / γ * Λ + 2 / γ * Λ' + N * (4 * t ^ 2 * (2 * t ^ 2 / (3 * Y ^ 2) * (2 * s₀ + s₁ * (Λ + Λ') + 2 * (N * t ^ 2)))) := by ring
  rw [e]; linarith

lemma Lost_nn (hM : ∀ n, (D.M n).PosDef) (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) (v) : 0 ≤ Lost D χ G b nx σ N h₀ v :=
  toll_nn (fun n h => div_nonneg (by simpa [loss] using (hM n).posSemidef.dotProduct_mulVec_nonneg (σ n h - D.best n (b h) v)) zero_le_two) _ _

/-- With `t` small enough that the best places can't tell the two worlds apart. -/
theorem two_sides' (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hM : ∀ n, (D.M n).PosDef) (hw : w ⬝ᵥ E *ᵥ w = 1) (hc : w ⬝ᵥ E *ᵥ c = 0)
    (hγ : 0 < γ) {n₀ : ℕ} (reads : ∀ n, n₀ ≤ n → l n ⬝ᵥ aims D n *ᵥ w = 1) (costs : ∀ n, n₀ ≤ n → ∀ e, γ * (l n ⬝ᵥ e) ^ 2 ≤ e ⬝ᵥ D.M n *ᵥ e)
    (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) (hN : 4 * n₀ ≤ N) {s₀ s₁ t : ℝ} (hs₀ : 0 ≤ s₀)
    (strays : ∀ s : ℝ, s ^ 2 = t ^ 2 → ∀ r, toll (life D χ G b nx (c + s • w)) σ (ere r fun n h => off D χ b E w (c + s • w) h (σ n h)) N h₀ ≤ s₀ + s₁ * Lost D χ G b nx σ N h₀ (c + s • w))
    (a1 : 64 * (t ^ 4 * N) ≤ 3 * Y ^ 2) (a2 : 4 * γ * s₁ * (t ^ 4 * N) ≤ 3 * Y ^ 2) :
    γ / 4 * (t ^ 2 * N - s₀) ≤ Lost D χ G b nx σ N h₀ (c + t • w) + Lost D χ G b nx σ N h₀ (c + (-t) • w) := by
  have L0 : 0 ≤ Lost D χ G b nx σ N h₀ (c + t • w) + Lost D χ G b nx σ N h₀ (c + (-t) • w) := add_nonneg (Lost_nn hM _ _ _ _) (Lost_nn hM _ _ _ _)
  rcases le_total (t ^ 2 * N) s₀ with h | h
  · refine le_trans ?_ L0
    have := mul_nonneg hγ.le (sub_nonneg.2 h); linarith
  have h1 := two_sides hY hG hM hw hc hγ reads costs σ N h₀ strays
  set L := Lost D χ G b nx σ N h₀ (c + t • w) + Lost D χ G b nx σ N h₀ (c + (-t) • w)
  have hY2 : 0 < 3 * Y ^ 2 := by positivity
  have hN' : 3 / 4 * (N : ℝ) ≤ (N - n₀ : ℕ) := by
    rw [Nat.cast_sub (by omega)]; have : (4 * n₀ : ℝ) ≤ N := by exact_mod_cast hN
    linarith
  have h2 := mul_le_mul_of_nonneg_left hN' (by positivity : 0 ≤ 2 * t ^ 2)
  have h3 : 16 * t ^ 4 * N / (3 * Y ^ 2) ≤ 1 / 4 := by rw [div_le_iff₀ hY2]; linarith
  have h4 : 8 * t ^ 4 * N * s₁ / (3 * Y ^ 2) ≤ 2 / γ := by rw [div_le_div_iff₀ hY2 hγ]; linarith
  have h5 := mul_le_mul_of_nonneg_right h3 (by positivity : 0 ≤ s₀ + t ^ 2 * N)
  have h6 := mul_le_mul_of_nonneg_left (add_le_add_right h4 (2 / γ)) L0
  have h7 : t ^ 2 * N ≤ L * (2 / γ + 2 / γ) := by linarith
  have h8 : t ^ 2 * N * γ ≤ L * 4 := by
    have := mul_le_mul_of_nonneg_right h7 hγ.le
    refine this.trans (le_of_eq ?_); field_simp; ring
  have := mul_nonneg hγ.le hs₀
  linarith

/-- The mean over `θ` near where the best place shows nothing. -/
theorem mean_along (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hM : ∀ n, (D.M n).PosDef) (hw : w ⬝ᵥ E *ᵥ w = 1) (hc : w ⬝ᵥ E *ᵥ c = 0)
    (hγ : 0 < γ) {n₀ : ℕ} (reads : ∀ n, n₀ ≤ n → l n ⬝ᵥ aims D n *ᵥ w = 1) (costs : ∀ n, n₀ ≤ n → ∀ e, γ * (l n ⬝ᵥ e) ^ 2 ≤ e ⬝ᵥ D.M n *ᵥ e)
    (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) (hN : 4 * n₀ ≤ N) {s₀ s₁ τ : ℝ} (hs₀ : 0 ≤ s₀) (hs₁ : 0 ≤ s₁) (hτ : 0 ≤ τ)
    (strays : ∀ s : ℝ, |s| ≤ τ → ∀ r, toll (life D χ G b nx (c + s • w)) σ (ere r fun n h => off D χ b E w (c + s • w) h (σ n h)) N h₀ ≤ s₀ + s₁ * Lost D χ G b nx σ N h₀ (c + s • w))
    (a1 : 64 * (τ ^ 4 * N) ≤ 3 * Y ^ 2) (a2 : 4 * γ * s₁ * (τ ^ 4 * N) ≤ 3 * Y ^ 2) :
    γ / 4 * (τ ^ 3 * N / 3 - τ * s₀) ≤ ∫ s in (-τ)..τ, Lost D χ G b nx σ N h₀ (c + s • w) := by
  have cL : Continuous fun s : ℝ => Lost D χ G b nx σ N h₀ (c + s • w) := by
    have hV : Continuous fun s : ℝ => c + s • w := by fun_prop
    exact toll_cont hV σ (e := fun s n h => loss D b (c + s • w) n h (σ n h)) (fun n h => by unfold loss Moves.best; fun_prop) N h₀
  have cL' : Continuous fun s : ℝ => Lost D χ G b nx σ N h₀ (c + (-s) • w) := cL.comp continuous_neg
  have e1 : ∫ s in (-τ)..τ, Lost D χ G b nx σ N h₀ (c + s • w) = ∫ s in (0 : ℝ)..τ, (Lost D χ G b nx σ N h₀ (c + s • w) + Lost D χ G b nx σ N h₀ (c + (-s) • w)) := by
    rw [intervalIntegral.integral_add (cL.intervalIntegrable _ _) (cL'.intervalIntegrable _ _), intervalIntegral.integral_comp_neg fun s => Lost D χ G b nx σ N h₀ (c + s • w), neg_zero, add_comm]
    exact (intervalIntegral.integral_add_adjacent_intervals (cL.intervalIntegrable _ _) (cL.intervalIntegrable _ _)).symm
  have e2 : ∫ s in (0 : ℝ)..τ, γ / 4 * (s ^ 2 * N - s₀) = γ / 4 * (τ ^ 3 * N / 3 - τ * s₀) := by
    rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_sub ((by fun_prop : Continuous fun s : ℝ => s ^ 2 * (N : ℝ)).intervalIntegrable _ _) (by simp), intervalIntegral.integral_mul_const, integral_pow]
    simp; left; ring
  rw [e1, ← e2]
  refine intervalIntegral.integral_mono_on hτ ((by fun_prop : Continuous fun s : ℝ => γ / 4 * (s ^ 2 * (N : ℝ) - s₀)).intervalIntegrable _ _) ((cL.add cL').intervalIntegrable _ _) fun s hs => ?_
  have h4 : s ^ 4 * N ≤ τ ^ 4 * N := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hs.1 hs.2 4) (Nat.cast_nonneg _)
  refine two_sides' hY hG hM hw hc hγ reads costs σ N h₀ hN hs₀ (fun s' h => strays s' ?_) (by linarith) ((mul_le_mul_of_nonneg_left h4 (by positivity)).trans a2)
  rw [(sq_eq_sq_iff_abs_eq_abs _ _).1 h, abs_of_nonneg hs.1]; exact hs.2

/-- One direction, as planes are written. -/
def sole (w : k → ℝ) : Fin 1 × Bool → k → ℝ := fun j => if j.2 then w else 0

lemma sole_sum (w x : k → ℝ) : ∑ j, (sole w j ⬝ᵥ x) ^ 2 = (w ⬝ᵥ x) ^ 2 := by simp [sole, Fintype.sum_prod_type]

lemma strange_sole (v h a) : strange D χ b E (sole w) v h a = off D χ b E w v h a := by simp only [strange, sole_sum]; rfl

/-- **One dead direction, any body that is `Felt`** with `ω = 0` and a bounded way there. With `τ⁴ N` held fixed and `s₀` bounded this grows as `τ³ N`, so as `N^(1/4)`. -/
theorem felt_along {Z : ℕ → Matrix k k ℝ} {θ κ : ℝ} (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hM : ∀ n, (D.M n).PosDef) (hb : ∀ h a o, b (nx h a o) = lands D χ (b h) a o.1) (hw : w ⬝ᵥ E *ᵥ w = 1) (hc : w ⬝ᵥ E *ᵥ c = 0)
    (hγ : 0 < γ) {n₀ : ℕ} (reads : ∀ n, n₀ ≤ n → l n ⬝ᵥ aims D n *ᵥ w = 1) (costs : ∀ n, n₀ ≤ n → ∀ e, γ * (l n ⬝ᵥ e) ^ 2 ≤ e ⬝ᵥ D.M n *ᵥ e)
    (F : Felt D χ (sole w) Z θ κ 0) (h0 : 0 ≤ θ) (h1 : θ < 1) (hκ : 0 ≤ κ)
    (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) (hN : 4 * n₀ ≤ N) {d₀ T τ : ℝ} (hτ : 0 ≤ τ)
    (hd : ∀ s : ℝ, |s| ≤ τ → (b h₀ - E *ᵥ (c + s • w)) ⬝ᵥ Z N *ᵥ (b h₀ - E *ᵥ (c + s • w)) ≤ d₀) (hT : ∀ s : ℝ, |s| ≤ τ → ∑ n ∈ range N, drift D E n (c + s • w) ⬝ᵥ Z n *ᵥ drift D E n (c + s • w) ≤ T)
    (a1 : 64 * (τ ^ 4 * N) ≤ 3 * Y ^ 2) (a2 : 4 * γ * (12 * κ / (1 - θ) ^ 2) * (τ ^ 4 * N) ≤ 3 * Y ^ 2) :
    γ / 4 * (τ ^ 3 * N / 3 - τ * (2 / (1 - θ) * (d₀ + 6 * T / (1 - θ)))) ≤ ∫ s in (-τ)..τ, Lost D χ G b nx σ N h₀ (c + s • w) := by
  have ht : 0 < 1 - θ := by linarith
  have nn : ∀ n (x : k → ℝ), 0 ≤ x ⬝ᵥ Z n *ᵥ x := fun n x => by simpa using (F.psd n).dotProduct_mulVec_nonneg x
  have d0 : 0 ≤ d₀ := (nn _ _).trans (hd 0 (by simpa using hτ))
  have T0 : 0 ≤ T := (sum_nonneg fun n _ => nn n _).trans (hT 0 (by simpa using hτ))
  refine mean_along hY hG hM hw hc hγ reads costs σ N h₀ hN (by positivity) (by positivity) hτ (fun s hs r => ?_) a1 a2
  set v := c + s • w
  have h2 := strays (G := G) (nx := nx) (b := b) (E := E) hb F h0 h1 hκ le_rfl hM σ v r N h₀
  simp only [strange_sole] at h2
  refine h2.trans ?_
  have a3 : (1 + θ) / 2 * ((b h₀ - E *ᵥ v) ⬝ᵥ Z N *ᵥ (b h₀ - E *ᵥ v)) ≤ d₀ :=
    (mul_le_mul_of_nonneg_right (by linarith : (1 + θ) / 2 ≤ 1) (nn _ _)).trans (by rw [one_mul]; exact hd s hs)
  have a4 : toll (life D χ G b nx v) σ (ere r fun n h => 6 / (1 - θ) * (κ * loss D b v n h (σ n h) + drift D E n v ⬝ᵥ Z n *ᵥ drift D E n v) + 0) N h₀ ≤ 6 / (1 - θ) * (κ * Lost D χ G b nx σ N h₀ v + T) := by
    have e2 : ∀ (g : ℕ → ℝ) n h, toll (life D χ G b nx v) σ (fun n _ => g n) n h = ∑ i ∈ range n, g i := fun g n => by
      induction n with
      | zero => intro h; simp [toll]
      | succ n ih => intro h; rw [toll, sum_range_succ]; simp only [ih]; rw [← sum_mul, (life D χ G b nx v).one]; ring
    refine le_trans ?_ (mul_le_mul_of_nonneg_left (add_le_add_right (hT s hs) _) (by positivity : 0 ≤ 6 / (1 - θ)))
    rw [← e2 (fun n => drift D E n v ⬝ᵥ Z n *ᵥ drift D E n v) N h₀, Lost, ← toll_mul, ← toll_add, ← toll_mul]
    refine toll_mono (fun n h => ?_) _ _
    have ln : 0 ≤ loss D b v n h (σ n h) := div_nonneg (by simpa [loss] using (hM n).posSemidef.dotProduct_mulVec_nonneg (σ n h - D.best n (b h) v)) zero_le_two
    have := nn n (drift D E n v)
    unfold ere; split_ifs
    · simp
    · positivity
  refine (mul_le_mul_of_nonneg_left (add_le_add a3 a4) (by positivity)).trans (le_of_eq ?_)
  field_simp; ring
end Dead

/-! ### The way there is always bounded -/

section Way
variable {k u : Type*} [Fintype k] [Fintype u] [DecidableEq k] [DecidableEq u] {D : Moves k u} {v y ℓ g : k → ℝ} {a₀ : u → ℝ}

/-- What an act pays beside the kept one, `ℓ` the price of the place. -/
lemma beside (keeps : y = D.A *ᵥ y + D.B *ᵥ a₀) (h1 : D.R *ᵥ a₀ = D.Bᵀ *ᵥ ℓ) (h2 : v - D.Q *ᵥ y = ℓ - D.Aᵀ *ᵥ ℓ) (x : k → ℝ) (a : u → ℝ) :
    D.pays v a (D.A *ᵥ x + D.B *ᵥ a) = D.pays v a₀ y + (x - y) ⬝ᵥ D.Aᵀ *ᵥ ℓ - (D.A *ᵥ x + D.B *ᵥ a - y) ⬝ᵥ D.Aᵀ *ᵥ ℓ - (D.A *ᵥ x + D.B *ᵥ a - y) ⬝ᵥ D.Q *ᵥ (D.A *ᵥ x + D.B *ᵥ a - y) / 2 - (a - a₀) ⬝ᵥ D.R *ᵥ (a - a₀) / 2 := by
  set z := D.A *ᵥ x + D.B *ᵥ a with hz
  have e1 : z - y = D.A *ᵥ (x - y) + D.B *ᵥ (a - a₀) := by
    conv_lhs => rw [keeps, hz]
    rw [mulVec_sub, mulVec_sub]; abel
  have e2 : (z - y) ⬝ᵥ ℓ = (x - y) ⬝ᵥ D.Aᵀ *ᵥ ℓ + (a - a₀) ⬝ᵥ D.R *ᵥ a₀ := by
    rw [e1, add_dotProduct, h1, dotProduct_mulVec (x - y), vecMul_transpose, dotProduct_mulVec (a - a₀), vecMul_transpose]
  have e3 : (z - y) ⬝ᵥ v - (z - y) ⬝ᵥ D.Q *ᵥ y = (z - y) ⬝ᵥ ℓ - (z - y) ⬝ᵥ D.Aᵀ *ᵥ ℓ := by rw [← dotProduct_sub, h2, dotProduct_sub]
  have e4 : z ⬝ᵥ D.Q *ᵥ z = (z - y) ⬝ᵥ D.Q *ᵥ (z - y) + 2 * ((z - y) ⬝ᵥ D.Q *ᵥ y) + y ⬝ᵥ D.Q *ᵥ y := by
    simp only [mulVec_sub, sub_dotProduct, dotProduct_sub]; rw [Moves.swap D.hQ y z]; ring
  have e5 : a ⬝ᵥ D.R *ᵥ a = (a - a₀) ⬝ᵥ D.R *ᵥ (a - a₀) + 2 * ((a - a₀) ⬝ᵥ D.R *ᵥ a₀) + a₀ ⬝ᵥ D.R *ᵥ a₀ := by
    simp only [mulVec_sub, sub_dotProduct, dotProduct_sub]; rw [Moves.swap D.hR a₀ a]; ring
  have e6 : z ⬝ᵥ v = (z - y) ⬝ᵥ v + y ⬝ᵥ v := by rw [sub_dotProduct]; ring
  rw [Moves.pays, Moves.pays, e4, e5, e6]; linarith

/-- No plan earns more than the kept place but for what the way brings, once. -/
lemma tells_le (hM : ∀ n, IsUnit (D.M n).det) (hQ : ∀ x : k → ℝ, 0 ≤ x ⬝ᵥ D.Q *ᵥ x) (hR : ∀ a : u → ℝ, 0 ≤ a ⬝ᵥ D.R *ᵥ a)
    (keeps : y = D.A *ᵥ y + D.B *ᵥ a₀) (h1 : D.R *ᵥ a₀ = D.Bᵀ *ᵥ ℓ) (h2 : v - D.Q *ᵥ y = ℓ - D.Aᵀ *ᵥ ℓ) (h3 : D.Q *ᵥ g = D.Aᵀ *ᵥ ℓ) :
    ∀ n x, D.tells 0 v (n + 1) x ≤ (n + 1) * D.pays v a₀ y + (x - y) ⬝ᵥ D.Aᵀ *ᵥ ℓ + g ⬝ᵥ D.Q *ᵥ g / 2 := by
  have step : ∀ n x, D.tells 0 v (n + 1) x = D.pays v (D.best n x v) (D.A *ᵥ x + D.B *ᵥ D.best n x v) + D.tells 0 v n (D.A *ᵥ x + D.B *ᵥ D.best n x v) := fun n x => by
    have h := D.square n (hM n) x v (D.best n x v)
    rw [sub_self, zero_dotProduct, zero_div, sub_zero] at h
    simp only [Moves.tells, Moves.pays, Matrix.mul_zero, trace_zero, zero_div, sub_zero, sum_range_succ]
    simp only [Moves.S, add_mulVec, one_mulVec, dotProduct_add] at h
    linarith
  intro n
  induction n with
  | zero =>
    intro x
    rw [step, beside keeps h1 h2]
    set z := D.A *ᵥ x + D.B *ᵥ D.best 0 x v - y
    have a1 := hQ (z + g)
    have a2 := hR (D.best 0 x v - a₀)
    simp only [mulVec_add, add_dotProduct, dotProduct_add] at a1
    rw [Moves.swap D.hQ g z, h3] at a1
    have a3 : D.tells 0 v 0 (D.A *ᵥ x + D.B *ᵥ D.best 0 x v) = 0 := by simp [Moves.tells, Moves.lead, Moves.ric]
    rw [a3, h3]; push_cast; linarith
  | succ n ih =>
    intro x
    rw [step, beside keeps h1 h2]
    have a0 := ih (D.A *ᵥ x + D.B *ᵥ D.best (n + 1) x v)
    have a1 := hQ (D.A *ᵥ x + D.B *ᵥ D.best (n + 1) x v - y)
    have a2 := hR (D.best (n + 1) x v - a₀)
    push_cast; linarith

/-- **Staying at the settled place costs a bounded sum, whatever `N`.** -/
theorem stay_cost (hM : ∀ n, IsUnit (D.M n).det) (hQ : ∀ x : k → ℝ, 0 ≤ x ⬝ᵥ D.Q *ᵥ x) (hR : ∀ a : u → ℝ, 0 ≤ a ⬝ᵥ D.R *ᵥ a)
    (keeps : y = D.A *ᵥ y + D.B *ᵥ a₀) (h1 : D.R *ᵥ a₀ = D.Bᵀ *ᵥ ℓ) (h2 : v - D.Q *ᵥ y = ℓ - D.Aᵀ *ᵥ ℓ) (h3 : D.Q *ᵥ g = D.Aᵀ *ᵥ ℓ) (N : ℕ) :
    ∑ n ∈ range N, (a₀ - D.best n y v) ⬝ᵥ D.M n *ᵥ (a₀ - D.best n y v) / 2 ≤ g ⬝ᵥ D.Q *ᵥ g / 2 := by
  have tele : ∀ N : ℕ, ∑ n ∈ range N, (a₀ - D.best n y v) ⬝ᵥ D.M n *ᵥ (a₀ - D.best n y v) / 2 = D.tells 0 v N y - N * D.pays v a₀ y := fun N => by
    induction N with
    | zero => simp [Moves.tells, Moves.lead, Moves.ric]
    | succ n ih =>
      have h := D.square n (hM n) y v a₀
      rw [← keeps] at h
      simp only [Moves.tells, Moves.pays, Matrix.mul_zero, trace_zero, zero_div, sub_zero] at ih ⊢
      rw [sum_range_succ, ih, sum_range_succ]
      simp only [Moves.S, add_mulVec, one_mulVec, dotProduct_add] at h
      push_cast; linarith
  rw [tele]
  cases N with
  | zero => have := hQ g; simp [Moves.tells, Moves.lead, Moves.ric]; positivity
  | succ n => have h := tells_le hM hQ hR keeps h1 h2 h3 n y; rw [sub_self, zero_dotProduct] at h; push_cast at h ⊢; linarith

variable {X : Type*} [Fintype X] {χ : Kicks k X} {m : ℕ} {f : Fin m × Bool → k → ℝ} {Z : ℕ → Matrix k k ℝ} {θ κ ω : ℝ} {E : Matrix k k ℝ}

/-- **So `T` of `level_floor` needn't be supposed**: `T = κ g·Qg/2`, `Q g = Aᵀ ℓ`, free of `N`. -/
theorem way_bounded (F : Felt D χ f Z θ κ ω) (hκ : 0 ≤ κ) (hM : ∀ n, IsUnit (D.M n).det) (hQ : ∀ x : k → ℝ, 0 ≤ x ⬝ᵥ D.Q *ᵥ x) (hR : ∀ a : u → ℝ, 0 ≤ a ⬝ᵥ D.R *ᵥ a)
    (keeps : E *ᵥ v = D.A *ᵥ (E *ᵥ v) + D.B *ᵥ a₀) (h1 : D.R *ᵥ a₀ = D.Bᵀ *ᵥ ℓ) (h2 : v - D.Q *ᵥ (E *ᵥ v) = ℓ - D.Aᵀ *ᵥ ℓ) (h3 : D.Q *ᵥ g = D.Aᵀ *ᵥ ℓ) (N : ℕ) :
    ∑ n ∈ range N, drift D E n v ⬝ᵥ Z n *ᵥ drift D E n v ≤ κ * (g ⬝ᵥ D.Q *ᵥ g / 2) := by
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (stay_cost hM hQ hR keeps h1 h2 h3 N) hκ)
  rw [mul_sum]
  refine sum_le_sum fun n _ => ?_
  have e : drift D E n v = -(D.B *ᵥ (a₀ - D.best n (E *ᵥ v) v)) := by
    have := D.goes n (E *ᵥ v) v
    rw [drift, aims, ← Matrix.mul_assoc, ← this, mulVec_sub]
    conv_lhs => rw [sub_eq_add_neg]; arg 2; rw [keeps]
    abel
  rw [e, mulVec_neg, neg_dotProduct_neg]
  exact F.push n _
end Way

/-! ### A body whose acts cost something -/

section Round
variable {k : Type*} [Fintype k] [DecidableEq k] {α q r : ℝ}

/-- One direction holds no more than all. -/
lemma bessel_one {u : Type*} [Fintype u] {D : Moves k u} {w : k → ℝ} (hQ : D.Q.PosDef) (hw : w ⬝ᵥ D.Q⁻¹ *ᵥ w = 1) (x : k → ℝ) : (w ⬝ᵥ x) ^ 2 ≤ x ⬝ᵥ D.Q *ᵥ x := by
  have uQ : IsUnit D.Q.det := (isUnit_iff_isUnit_det _).1 hQ.isUnit
  set y := D.Q⁻¹ *ᵥ w with hy
  have e1 : D.Q *ᵥ y = w := by rw [hy, mulVec_mulVec, mul_nonsing_inv _ uQ, one_mulVec]
  have h1 : 0 ≤ (x - (w ⬝ᵥ x) • y) ⬝ᵥ D.Q *ᵥ (x - (w ⬝ᵥ x) • y) := by simpa using hQ.posSemidef.dotProduct_mulVec_nonneg (x - (w ⬝ᵥ x) • y)
  have e2 : y ⬝ᵥ D.Q *ᵥ x = w ⬝ᵥ x := by rw [Moves.swap D.hQ, e1, dotProduct_comm]
  have e3 : y ⬝ᵥ w = 1 := by rw [dotProduct_comm]; exact hw
  rw [mulVec_sub, mulVec_smul, sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, smul_dotProduct, dotProduct_smul, dotProduct_smul, e2, e1, e3, dotProduct_comm x w] at h1
  simp only [smul_eq_mul] at h1
  nlinarith


/-- `x' = α x + u + chance`, pay `x'·v - q |x'|²/2 - r |u|²/2`. -/
noncomputable def round (k : Type*) [Fintype k] [DecidableEq k] (α q r : ℝ) : Moves k k where
  A := α • 1
  B := 1
  Q := q • 1
  R := r • 1
  hQ := by simp
  hR := by simp

variable (hα : 0 ≤ α) (hα1 : α < 1) (hq : 0 < q) (hr : 0 < r)
include hα hq hr

lemma round_all (n) : ∃ p g : ℝ, 0 ≤ p ∧ p ≤ α ^ 2 * r ∧ 0 ≤ g ∧ (round k α q r).ric n = p • 1 ∧ (round k α q r).lead n = g • 1 := by
  induction n with
  | zero => exact ⟨0, 0, le_rfl, by positivity, le_rfl, by simp [Moves.ric], by simp [Moves.lead]⟩
  | succ n ih =>
    obtain ⟨p, g, p0, p1, g0, e1, e2⟩ := ih
    have hs : 0 < q + p := by linarith
    have hd : 0 < r + (q + p) := by linarith
    have eM : ((round k α q r).R + (round k α q r).Bᵀ * ((round k α q r).Q + (round k α q r).ric n) * (round k α q r).B)⁻¹ = (r + (q + p))⁻¹ • (1 : Matrix k k ℝ) := by
      rw [e1]; simp only [round, transpose_one, Matrix.one_mul, Matrix.mul_one, ← add_smul]
      refine inv_eq_left_inv ?_
      rw [smul_mul_smul_comm, inv_mul_cancel₀ hd.ne', Matrix.one_mul, one_smul]
    refine ⟨α ^ 2 * r * ((q + p) / (r + (q + p))), α * r / (r + (q + p)) * (1 + g), by positivity, ?_, by positivity, ?_, ?_⟩
    · exact mul_le_of_le_one_right (by positivity) ((div_le_one hd).2 (by linarith))
    · rw [Moves.ric, eM, e1]
      simp only [round, transpose_one, transpose_smul, ← add_smul, smul_mul_smul_comm, Matrix.one_mul, Matrix.mul_one, ← sub_smul]
      congr 1; field_simp; ring
    · rw [Moves.lead, Moves.M, Moves.S, eM, e1, e2]
      have : (1 : Matrix k k ℝ) + g • 1 = (1 + g) • 1 := by rw [add_smul, one_smul]
      simp only [this, round, transpose_one, transpose_smul, ← add_smul, smul_mul_smul_comm, Matrix.one_mul, Matrix.mul_one, ← sub_smul]
      congr 1; field_simp; ring

/-- The settled slope. -/
noncomputable def slope (α q r : ℝ) : ℝ := (q + r * (1 - α) ^ 2)⁻¹

omit hα in
lemma slope_pos : 0 < slope α q r := by unfold slope; positivity

lemma round_acts (n) : ∃ s a : ℝ, q ≤ s ∧ s ≤ q + α ^ 2 * r ∧ 1 / (r + s) ≤ a ∧ (round k α q r).M n = (r + s) • 1 ∧ aims (round k α q r) n = a • 1 ∧ (round k α q r).left n = (α * r / (r + s)) • 1 := by
  obtain ⟨p, g, p0, p1, g0, e1, e2⟩ := round_all (k := k) hα hq hr n
  have hd : 0 < r + (q + p) := by linarith
  have eM : (round k α q r).M n = (r + (q + p)) • 1 := by
    rw [Moves.M, Moves.S, e1]; simp only [round, transpose_one, Matrix.one_mul, Matrix.mul_one, ← add_smul]
  have eI : ((round k α q r).M n)⁻¹ = (r + (q + p))⁻¹ • (1 : Matrix k k ℝ) := by
    rw [eM]; refine inv_eq_left_inv ?_
    rw [smul_mul_smul_comm, inv_mul_cancel₀ hd.ne', Matrix.one_mul, one_smul]
  refine ⟨q + p, (1 + g) / (r + (q + p)), by linarith, by linarith, by gcongr; linarith, eM, ?_, ?_⟩
  · have : (1 : Matrix k k ℝ) + g • 1 = (1 + g) • 1 := by rw [add_smul, one_smul]
    rw [aims, eI, e2, this]
    simp only [round, transpose_one, Matrix.one_mul, smul_mul_smul_comm]
    congr 1; field_simp
  · rw [Moves.left, eI, Moves.S, e1]
    simp only [round, transpose_one, Matrix.one_mul, Matrix.mul_one, ← add_smul, smul_mul_smul_comm, ← sub_smul]
    congr 1; field_simp; ring

lemma round_pos (n) : ((round k α q r).M n).PosDef := by
  obtain ⟨s, a, h1, -, -, e, -, -⟩ := round_acts (k := k) hα hq hr n
  rw [e]; exact PosDef.one.smul (by linarith)

variable {X : Type*} [Fintype X] {χ : Kicks k X} {m : ℕ} {f : Fin m × Bool → k → ℝ}
omit hα hq hr in
lemma bessel_round {e : ℝ} (he : 0 < e) {c : k → ℝ} (P : Planes (e • (1 : Matrix k k ℝ)) f c) (x : k → ℝ) : ∑ j, (f j ⬝ᵥ x) ^ 2 ≤ 1 / e * (x ⬝ᵥ x) := by
  have hQ : (round k 0 (1 / e) 1).Q.PosDef := PosDef.one.smul (by positivity)
  have hi : (round k 0 (1 / e) 1).Q⁻¹ = e • 1 := by
    refine inv_eq_left_inv ?_
    change (e • (1 : Matrix k k ℝ)) * ((1 / e) • 1) = 1
    rw [smul_mul_smul_comm, mul_one_div_cancel he.ne', Matrix.one_mul, one_smul]
  have := bessel (D := round k 0 (1 / e) 1) hQ (hi ▸ P) x
  simpa [round, smul_mulVec] using this

include hα1 in
/-- `Felt`, with dead directions. -/
lemma round_felt (B : ∀ x : k → ℝ, ∑ j, (f j ⬝ᵥ x) ^ 2 ≤ 1 / slope α q r * (x ⬝ᵥ x)) (dead : ∀ j, χ.W *ᵥ f j = 0) :
    Felt (round k α q r) χ f (fun _ => plane f) ((α * r / (r + q)) ^ 2) (2 / (slope α q r * (r + q))) 0 where
  psd _ := plane_psd f
  sees _ x := (plane_quad f x).ge
  calm n x := by
    obtain ⟨s, a, h1, -, -, -, -, e⟩ := round_acts (k := k) hα hq hr n
    rw [e, smul_mulVec, one_mulVec, mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq]
    refine mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by have : 0 < r + s := by linarith
                                                            positivity) (by gcongr) 2) (by rw [plane_quad]; exact sum_nonneg fun _ _ => sq_nonneg _)
  push n x := by
    obtain ⟨s, a, h1, -, -, e, -, -⟩ := round_acts (k := k) hα hq hr n
    have E0 := slope_pos (α := α) hq hr
    have x0 : 0 ≤ x ⬝ᵥ x := sum_nonneg fun i _ => mul_self_nonneg _
    have : (round k α q r).B *ᵥ x = x := one_mulVec x
    rw [this, plane_quad, e, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
    refine (B x).trans ?_
    have h2 : 1 / slope α q r * (x ⬝ᵥ x) = 2 / (slope α q r * (r + q)) * ((r + q) * (x ⬝ᵥ x) / 2) := by field_simp
    rw [h2]; gcongr
  free _ := by
    have : χ.W * plane f = 0 := Matrix.ext_of_mulVec_single fun j => by
      rw [← mulVec_mulVec, plane_mul, mulVec_sum, zero_mulVec]; exact sum_eq_zero fun i _ => by rw [mulVec_smul, dead, smul_zero]
    rw [trace_mul_comm, this, trace_zero]

/-- What the act is asked, for `x · E x = 1`. -/
lemma round_ask (n) : ∃ a : ℝ, 0 < a ∧ aims (round k α q r) n = a • 1 ∧ ∀ e : k → ℝ, 1 / (slope α q r * (r + q + α ^ 2 * r)) * ((slope α q r / a) ^ 2 * (1 / slope α q r * (e ⬝ᵥ e))) ≤ e ⬝ᵥ (round k α q r).M n *ᵥ e := by
  obtain ⟨s, a, h1, h2, h3, e1, e2, -⟩ := round_acts (k := k) hα hq hr n
  have E0 := slope_pos (α := α) hq hr
  have hs : 0 < r + s := by linarith
  have a0 : 0 < a := lt_of_lt_of_le (by positivity) h3
  refine ⟨a, a0, e2, fun e => ?_⟩
  have x0 : 0 ≤ e ⬝ᵥ e := sum_nonneg fun i _ => mul_self_nonneg _
  rw [e1, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
  have h4 : 1 / a ≤ r + s := by rw [div_le_iff₀ a0]; rw [div_le_iff₀ hs] at h3; linarith
  have h5 : 1 / (slope α q r * (r + q + α ^ 2 * r)) * ((slope α q r / a) ^ 2 * (1 / slope α q r * (e ⬝ᵥ e))) = (1 / a) ^ 2 / (r + q + α ^ 2 * r) * (e ⬝ᵥ e) := by field_simp
  rw [h5]
  refine mul_le_mul_of_nonneg_right ?_ x0
  rw [div_le_iff₀ (by positivity)]
  calc (1 / a) ^ 2 ≤ (r + s) ^ 2 := pow_le_pow_left₀ (by positivity) h4 2
    _ ≤ _ := by rw [sq]; exact mul_le_mul_of_nonneg_left (by linarith) hs.le

lemma round_asks {c : k → ℝ} (P : Planes (slope α q r • (1 : Matrix k k ℝ)) f c) : ∃ l, Asks (round k α q r) f l (1 / (slope α q r * (r + q + α ^ 2 * r))) := by
  have E0 := slope_pos (α := α) hq hr
  choose a a0 e1 e2 using round_ask (k := k) hα hq hr
  refine ⟨fun n j => (slope α q r / a n) • f j, fun n i j => ?_, fun n e => ?_⟩
  · have := P.unit i j
    rw [← this, e1, smul_mulVec, one_mulVec, smul_mulVec, one_mulVec, smul_dotProduct, dotProduct_smul, dotProduct_smul]
    simp only [smul_eq_mul]; have := (a0 n).ne'; field_simp
  · refine le_trans (mul_le_mul_of_nonneg_left (le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left (bessel_round E0 P e) (sq_nonneg (slope α q r / a n)))) (by positivity)) (e2 n e)
    rw [mul_sum]; exact sum_congr rfl fun j _ => by rw [smul_dotProduct, smul_eq_mul, mul_pow]

/-- The way there, bounded for each `v`. -/
lemma round_way {θ κ ω : ℝ} {Z : ℕ → Matrix k k ℝ} (F : Felt (round k α q r) χ f Z θ κ ω) (hκ : 0 ≤ κ) (v : k → ℝ) (N : ℕ) :
    ∑ n ∈ range N, drift (round k α q r) (slope α q r • 1) n v ⬝ᵥ Z n *ᵥ drift (round k α q r) (slope α q r • 1) n v ≤ κ * ((α * r * (1 - α) * slope α q r) ^ 2 / (2 * q)) * (v ⬝ᵥ v) := by
  have E0 := slope_pos (α := α) hq hr
  have eE : (slope α q r • (1 : Matrix k k ℝ)) *ᵥ v = slope α q r • v := by rw [smul_mulVec, one_mulVec]
  have s1 : slope α q r * (q + r * (1 - α) ^ 2) = 1 := inv_mul_cancel₀ (by positivity)
  refine (way_bounded (E := slope α q r • 1) (v := v) (a₀ := ((1 - α) * slope α q r) • v) (ℓ := (r * (1 - α) * slope α q r) • v) (g := (α * (r * (1 - α) * slope α q r) / q) • v) F hκ (fun n => (isUnit_iff_isUnit_det _).1 (round_pos hα hq hr n).isUnit) ?_ ?_ ?_ ?_ ?_ ?_ N).trans (le_of_eq ?_)
  · intro x; have : 0 ≤ x ⬝ᵥ x := sum_nonneg fun i _ => mul_self_nonneg _
    simp only [round, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]; positivity
  · intro x; have : 0 ≤ x ⬝ᵥ x := sum_nonneg fun i _ => mul_self_nonneg _
    simp only [round, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]; positivity
  · rw [eE]; simp only [round, smul_mulVec, one_mulVec, smul_smul, ← add_smul]; congr 1; ring
  · simp only [round, smul_mulVec, one_mulVec, smul_smul, transpose_one]; congr 1; ring
  · rw [eE]; simp only [round, smul_mulVec, one_mulVec, smul_smul, transpose_smul, transpose_one, ← sub_smul]
    conv_lhs => rw [← one_smul ℝ v, smul_smul, ← sub_smul]
    congr 1; linear_combination -s1
  · simp only [round, smul_mulVec, one_mulVec, smul_smul, transpose_smul, transpose_one]; congr 1; field_simp
  · simp only [round, smul_mulVec, one_mulVec, smul_dotProduct, dotProduct_smul, smul_eq_mul]; field_simp

section Lives
open MeasureTheory
variable {H : Type*} {G : (k → ℝ) → (k → ℝ) → ℝ} {b : H → k → ℝ} {nx : H → (k → ℝ) → X × Bool → H} {Y : ℝ} {c : k → ℝ}

include hα1 in
/-- **`level_root` met by a body whose acts cost something** (`R = r > 0`, `A = α`, `0 ≤ α < 1`), in as many directions as wanted and with any kicks that leave the planes alone. From some `N₁` on, for any agent. -/
theorem round_root (hm : 0 < m) (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) {ρ : ℝ} (hρ : 0 < ρ) (hb : ∀ h a o, b (nx h a o) = lands (round k α q r) χ (b h) a o.1)
    (P : Planes (slope α q r • (1 : Matrix k k ℝ)) f c) (dead : ∀ j, χ.W *ᵥ f j = 0) (d₀ : ℝ) :
    ∃ N₁ : ℕ, ∀ N ≥ N₁, ∀ (σ : ℕ → H → k → ℝ) (h₀ : H), (∀ t, (b h₀ - (slope α q r • (1 : Matrix k k ℝ)) *ᵥ world f c ρ t) ⬝ᵥ plane f *ᵥ (b h₀ - (slope α q r • (1 : Matrix k k ℝ)) *ᵥ world f c ρ t) ≤ d₀) →
      (1 - (α * r / (r + q)) ^ 2) * (m * Y) * √((r + q) / (r + q + α ^ 2 * r) * N / 512) ≤ lost (round k α q r) χ G b nx f c ρ σ N h₀ := by
  have E0 := slope_pos (α := α) hq hr
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  obtain ⟨l, A⟩ := round_asks hα hq hr P
  have F := round_felt (χ := χ) hα hα1 hq hr (bessel_round E0 P) dead
  have θ1 : (α * r / (r + q)) ^ 2 < 1 := by
    have : α * r / (r + q) < 1 := by rw [div_lt_one (by positivity)]; nlinarith
    exact pow_lt_one₀ (by positivity) this two_ne_zero
  set θ := (α * r / (r + q)) ^ 2
  set κ := 2 / (slope α q r * (r + q)) with hκ
  set γ := 1 / (slope α q r * (r + q + α ^ 2 * r)) with hγ
  have κ0 : 0 < κ := by positivity
  have γ0 : 0 < γ := by positivity
  obtain ⟨V, hV⟩ := (isCompact_univ (X := Fin m → Circle)).exists_bound_of_continuousOn (f := fun t => world f c ρ t ⬝ᵥ world f c ρ t) (by have := world_cont (f := f) (c := c) (ρ := ρ); fun_prop)
  set T := κ * ((α * r * (1 - α) * slope α q r) ^ 2 / (2 * q)) * V with hT
  obtain ⟨N₁, h1⟩ := exists_nat_ge (2 * (1 - θ) ^ 2 * (3 / 8 * (m * Y / ρ) ^ 2 + 2 / (1 - θ) * (d₀ + 6 * T / (1 - θ))) ^ 2 / (9 / 8 * κ * γ * (m * Y) ^ 2))
  refine ⟨N₁, fun N hN σ h₀ hd => ?_⟩
  have h2 := level_root (G := G) (nx := nx) hm hY hG hρ (round_pos hα hq hr) hb P γ0 A F (sq_nonneg _) θ1 κ0 σ N h₀ (d₀ := d₀) (T := T) hd (fun t => (round_way hα hq hr F κ0.le _ N).trans (mul_le_mul_of_nonneg_left ((le_abs_self _).trans (hV t trivial)) (by positivity))) (by
    rw [div_le_iff₀ (by positivity)] at h1
    refine h1.trans ?_
    have : (N₁ : ℝ) ≤ N := Nat.cast_le.2 hN
    rw [mul_comm]; exact mul_le_mul_of_nonneg_left this (by positivity))
  refine le_trans (le_of_eq ?_) h2
  congr 2; rw [hκ, hγ]; field_simp; ring

include hα1 in
/-- **And `N^(1/4)` there for one dead direction**, over `|θ| ≤ ℓ`. -/
theorem round_quarter (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) {w : k → ℝ} (hb : ∀ h a o, b (nx h a o) = lands (round k α q r) χ (b h) a o.1)
    (hw : w ⬝ᵥ (slope α q r • (1 : Matrix k k ℝ)) *ᵥ w = 1) (hc : w ⬝ᵥ (slope α q r • (1 : Matrix k k ℝ)) *ᵥ c = 0) (dead : χ.W *ᵥ w = 0) {ℓ : ℝ} (hℓ : 0 < ℓ) (d₀ : ℝ) :
    ∃ C > 0, ∃ N₁ : ℕ, ∀ N ≥ N₁, ∀ (σ : ℕ → H → k → ℝ) (h₀ : H), (∀ s : ℝ, |s| ≤ ℓ → (b h₀ - (slope α q r • (1 : Matrix k k ℝ)) *ᵥ (c + s • w)) ⬝ᵥ plane (sole w) *ᵥ (b h₀ - (slope α q r • (1 : Matrix k k ℝ)) *ᵥ (c + s • w)) ≤ d₀) →
      C * (N : ℝ) ^ (1 / 4 : ℝ) ≤ ∫ s in (-ℓ)..ℓ, Lost (round k α q r) χ G b nx σ N h₀ (c + s • w) := by
  have E0 := slope_pos (α := α) hq hr
  set e := slope α q r with he
  have Bw : ∀ x : k → ℝ, (w ⬝ᵥ x) ^ 2 ≤ 1 / e * (x ⬝ᵥ x) := fun x => by
    have hQ : (round k 0 (1 / e) 1).Q.PosDef := PosDef.one.smul (by positivity)
    have hi : (round k 0 (1 / e) 1).Q⁻¹ = e • 1 := by
      refine inv_eq_left_inv ?_
      change (e • (1 : Matrix k k ℝ)) * ((1 / e) • 1) = 1
      rw [smul_mul_smul_comm, mul_one_div_cancel E0.ne', Matrix.one_mul, one_smul]
    have := bessel_one (D := round k 0 (1 / e) 1) hQ (hi ▸ hw) x
    simpa [round, smul_mulVec] using this
  have F := round_felt (χ := χ) (f := sole w) hα hα1 hq hr (fun x => by rw [sole_sum]; exact Bw x) (fun j => by unfold sole; split_ifs; exacts [dead, mulVec_zero _])
  have θ1 : (α * r / (r + q)) ^ 2 < 1 := by
    have : α * r / (r + q) < 1 := by rw [div_lt_one (by positivity)]; nlinarith
    exact pow_lt_one₀ (by positivity) this two_ne_zero
  set θ := (α * r / (r + q)) ^ 2
  have ht : 0 < 1 - θ := by linarith
  set κ := 2 / (e * (r + q)) with hκ
  set γ := 1 / (e * (r + q + α ^ 2 * r)) with hγ
  have κ0 : 0 < κ := by positivity
  have γ0 : 0 < γ := by positivity
  choose a a0 e1 e2 using round_ask (k := k) hα hq hr
  obtain ⟨V, hV⟩ := (isCompact_Icc (a := -ℓ) (b := ℓ)).exists_bound_of_continuousOn (f := fun s : ℝ => (c + s • w) ⬝ᵥ (c + s • w)) (by fun_prop)
  set T := κ * ((α * r * (1 - α) * e) ^ 2 / (2 * q)) * V with hT
  set s₀ := 2 / (1 - θ) * (d₀ + 6 * T / (1 - θ)) with hs₀
  set s₁ := 12 * κ / (1 - θ) ^ 2 with hs₁
  have s10 : 0 < s₁ := by positivity
  set A := (3 * Y ^ 2 / (64 + 4 * γ * s₁)) ^ (1 / 4 : ℝ) with hA
  have A0 : 0 < A := by positivity
  have A4 : A ^ 4 * (64 + 4 * γ * s₁) = 3 * Y ^ 2 := by
    rw [hA, ← Real.rpow_natCast, ← Real.rpow_mul (by positivity)]; norm_num; field_simp
  have g0 : 0 < 4 * γ * s₁ := by positivity
  set K := max 1 (max (A / ℓ) (6 * s₀ / A ^ 2)) with hK
  obtain ⟨N₁, h1⟩ := exists_nat_ge (K ^ 4)
  refine ⟨γ * A ^ 3 / 24, by positivity, N₁, fun N hN σ h₀ hd => ?_⟩
  have K1 : 1 ≤ K := le_max_left _ _
  have K4 : K ^ 4 ≤ N := h1.trans (Nat.cast_le.2 hN)
  have N0 : (0 : ℝ) < N := lt_of_lt_of_le (by positivity) K4
  set p := (N : ℝ) ^ (1 / 4 : ℝ) with hp
  have p0 : 0 < p := Real.rpow_pos_of_pos N0 _
  have p4 : p ^ 4 = N := by rw [hp, ← Real.rpow_natCast, ← Real.rpow_mul N0.le]; norm_num
  have Kp : K ≤ p := le_of_pow_le_pow_left₀ four_ne_zero p0.le (by rw [p4]; exact K4)
  have p1 : A / ℓ ≤ p := ((le_max_left _ _).trans (le_max_right _ _)).trans Kp
  have p2 : 6 * s₀ / A ^ 2 ≤ p := ((le_max_right _ _).trans (le_max_right _ _)).trans Kp
  set τ := A / p with hτ
  have τ0 : 0 < τ := by positivity
  have τl : τ ≤ ℓ := by rw [hτ, div_le_iff₀ p0]; rw [div_le_iff₀ hℓ] at p1; linarith
  have t4 : τ ^ 4 * N = A ^ 4 := by rw [hτ, ← p4]; field_simp
  have t3 : τ ^ 3 * N = A ^ 3 * p := by rw [hτ, ← p4]; field_simp
  have A40 : 0 < A ^ 4 := by positivity
  have h := felt_along (G := G) (nx := nx) (b := b) (w := w) (c := c) (l := fun n => (e / a n) • w) (n₀ := 0) hY hG (round_pos hα hq hr) hb hw hc γ0
    (fun n _ => by
      rw [← hw, e1, smul_mulVec, one_mulVec, smul_mulVec, one_mulVec, smul_dotProduct, dotProduct_smul, dotProduct_smul]
      simp only [smul_eq_mul]; have := (a0 n).ne'; field_simp)
    (fun n _ x => by
      refine le_trans (mul_le_mul_of_nonneg_left ?_ γ0.le) (e2 n x)
      rw [smul_dotProduct, smul_eq_mul, mul_pow]; exact mul_le_mul_of_nonneg_left (Bw x) (sq_nonneg _))
    F (sq_nonneg _) θ1 κ0.le σ N h₀ (by simp) (d₀ := d₀) (T := T) τ0.le (fun s hs => hd s (hs.trans τl))
    (fun s hs => (round_way hα hq hr F κ0.le _ N).trans (mul_le_mul_of_nonneg_left ((le_abs_self _).trans (hV s (abs_le.1 (hs.trans τl)))) (by positivity)))
    (by rw [t4]; nlinarith) (by rw [t4]; nlinarith)
  have L0 := Lost_nn (G := G) (χ := χ) (b := b) (nx := nx) (round_pos (k := k) hα hq hr) σ N h₀
  have cL : Continuous fun s : ℝ => Lost (round k α q r) χ G b nx σ N h₀ (c + s • w) := by
    have hV : Continuous fun s : ℝ => c + s • w := by fun_prop
    exact toll_cont hV σ (e := fun s n h => loss (round k α q r) b (c + s • w) n h (σ n h)) (fun n h => by unfold loss Moves.best; fun_prop) N h₀
  refine le_trans ?_ (h.trans (intervalIntegral.integral_mono_interval (neg_le_neg τl) (by linarith) τl (Filter.Eventually.of_forall fun s => L0 _) (cL.intervalIntegrable _ _)))
  rw [t3, ← hs₀]
  have h5 : 6 * (τ * s₀) ≤ A ^ 3 * p := by
    rw [div_le_iff₀ (by positivity)] at p2
    have : 6 * (τ * s₀) ≤ τ * (p * A ^ 2) := by have := mul_le_mul_of_nonneg_left p2 τ0.le; linarith
    refine this.trans ?_
    have e5 : τ * (p * A ^ 2) = A ^ 3 := by rw [hτ]; field_simp
    rw [e5]; exact le_mul_of_one_le_right (by positivity) (K1.trans Kp)
  have := mul_le_mul_of_nonneg_left h5 γ0.le
  linarith
end Lives
end Round

/-! ### Acts that reach everywhere for nothing -/

section Free
open MeasureTheory
variable {k X H : Type*} [Fintype k] [DecidableEq k] [Fintype X] {D : Moves k k} {χ : Kicks k X} {G : (k → ℝ) → (k → ℝ) → ℝ} {b : H → k → ℝ} {nx : H → (k → ℝ) → X × Bool → H} {Y : ℝ} {w c : k → ℝ}

/-- Off the best place only by strays, each paid for on the spot. -/
lemma free_off (hR : D.R = 0) (hB : IsUnit D.B.det) (hQ : D.Q.PosDef) (hw : w ⬝ᵥ D.Q⁻¹ *ᵥ w = 1) (dead : χ.W *ᵥ w = 0) (n) (v : k → ℝ) (h : H) (a : k → ℝ) : off D χ b D.Q⁻¹ w v h a ≤ 2 * loss D b v n h a := by
  set e := a - D.best n (b h) v with he
  have e1 : ∀ x, lands D χ (b h) a x - D.Q⁻¹ *ᵥ v = D.B *ᵥ e + χ.ε x := fun x => by
    have g := D.goes n (b h) v
    rw [free_left hR hB hQ, zero_mulVec, zero_add] at g
    have g2 : (D.B * (D.M n)⁻¹ * (D.Bᵀ * (1 + D.lead n))) = D.Q⁻¹ := by rw [← free_goes hR hB hQ n, aims, Matrix.mul_assoc]
    rw [g2] at g
    rw [lands, ← g, he, mulVec_sub]; abel
  have sZ : (vecMulVec w w)ᵀ = vecMulVec w w := by ext i j; simp [vecMulVec_apply, mul_comm]
  have q : ∀ z : k → ℝ, (w ⬝ᵥ z) ^ 2 = z ⬝ᵥ vecMulVec w w *ᵥ z := fun z => by rw [vecMulVec_mulVec]; simp [dotProduct_comm z w, sq]
  have tr : (vecMulVec w w * χ.W).trace = 0 := by rw [trace_mul_comm, mul_vecMulVec, dead]; simp [vecMulVec, Matrix.trace]
  simp only [off, e1, q]
  rw [kicked χ sZ, tr, add_zero, ← q]
  refine (bessel_one hQ hw _).trans (le_of_eq ?_)
  change _ = 2 * (e ⬝ᵥ D.M n *ᵥ e / 2)
  rw [free_M hR hB hQ, Matrix.mul_assoc, ← mulVec_mulVec, dotProduct_mulVec e, vecMul_transpose, ← mulVec_mulVec]; ring

variable (hR : D.R = 0) (hB : IsUnit D.B.det) (hQ : D.Q.PosDef) (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a)
  (hw : w ⬝ᵥ D.Q⁻¹ *ᵥ w = 1) (hc : w ⬝ᵥ D.Q⁻¹ *ᵥ c = 0) (dead : χ.W *ᵥ w = 0) (σ : ℕ → H → k → ℝ) (N : ℕ) (h₀ : H)
include hR hB hQ hY hG hw hc dead

lemma free_data (t : ℝ) : (∀ n, 0 ≤ n → (D.Bᵀ *ᵥ w) ⬝ᵥ aims D n *ᵥ w = 1) ∧ (∀ n, 0 ≤ n → ∀ e, 1 * ((D.Bᵀ *ᵥ w) ⬝ᵥ e) ^ 2 ≤ e ⬝ᵥ D.M n *ᵥ e) ∧
    ∀ r, toll (life D χ G b nx (c + t • w)) σ (ere r fun n h => off D χ b D.Q⁻¹ w (c + t • w) h (σ n h)) N h₀ ≤ 0 + 2 * Lost D χ G b nx σ N h₀ (c + t • w) := by
  refine ⟨fun n _ => ?_, fun n _ e => ?_, fun r => ?_⟩
  · rw [← hw, ← free_goes hR hB hQ n, ← mulVec_mulVec, dotProduct_mulVec w, ← mulVec_transpose]
  · rw [one_mul, mulVec_transpose, ← dotProduct_mulVec, free_M hR hB hQ, Matrix.mul_assoc, ← mulVec_mulVec e, dotProduct_mulVec e, vecMul_transpose, ← mulVec_mulVec]
    exact bessel_one hQ hw _
  · rw [zero_add, Lost, ← toll_mul]
    refine toll_mono (fun n h => ?_) _ _
    unfold ere; split_ifs
    · exact free_off hR hB hQ hw dead n _ h _
    · exact mul_nonneg zero_le_two (div_nonneg (by simpa [loss] using (free_pos hR hB hQ n).posSemidef.dotProduct_mulVec_nonneg (σ n h - D.best n (b h) (c + t • w))) zero_le_two)

/-- **In one of two worlds the root**: `Y √N / 20`, however the agent acts, and told all of `v` but the side. -/
theorem free_worst {t : ℝ} (ht : 64 * (t ^ 4 * N) = 3 * Y ^ 2) : Y * √N / 40 ≤ Lost D χ G b nx σ N h₀ (c + t • w) ∨ Y * √N / 40 ≤ Lost D χ G b nx σ N h₀ (c + (-t) • w) := by
  have d := fun t => free_data hR hB hQ hY hG hw hc dead σ N h₀ (b := b) (nx := nx) t
  have h := two_sides' hY hG (free_pos hR hB hQ) hw hc one_pos (d t).1 (d t).2.1 σ N h₀ (n₀ := 0) (by simp) le_rfl (fun s _ => (d s).2.2) ht.le (by linarith [sq_nonneg Y, (by positivity : 0 ≤ t ^ 4 * (N : ℝ))])
  have h1 : Y * √N / 5 ≤ t ^ 2 * N := by
    refine abs_le_of_sq_le_sq' ?_ (by positivity) |>.2
    rw [div_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
    have := mul_le_mul_of_nonneg_right ht.ge (Nat.cast_nonneg (α := ℝ) N)
    nlinarith [mul_nonneg (sq_nonneg Y) (Nat.cast_nonneg (α := ℝ) N)]
  by_contra! h2
  linarith [h2.1, h2.2]

/-- **One dead direction, `|v|` not known: `N^(1/4)` in the mean.** `v = c + θ w`, `c` told, `θ` from any prior with density at least `g₀` where `|θ| ≤ ℓ`. Any agent. -/
theorem free_quarter {ℓ g₀ : ℝ} (hN : 0 < N) (hℓ : 0 < ℓ) (long : Y ^ 2 ≤ 16 * ℓ ^ 4 * N) {g : ℝ → ℝ} (hg : ∀ θ, 0 ≤ g θ) (hg₀ : 0 ≤ g₀) (low : ∀ θ, |θ| ≤ ℓ → g₀ ≤ g θ)
    (fine : Integrable fun θ => g θ * Lost D χ G b nx σ N h₀ (c + θ • w)) :
    g₀ * (Y ^ (3 / 2 : ℝ) * (N : ℝ) ^ (1 / 4 : ℝ) / 132) ≤ ∫ θ, g θ * Lost D χ G b nx σ N h₀ (c + θ • w) := by
  have N0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  set y := Y ^ (1 / 2 : ℝ) with hy
  set q := (N : ℝ) ^ (1 / 4 : ℝ) with hq
  have y0 : 0 < y := Real.rpow_pos_of_pos hY _
  have q0 : 0 < q := Real.rpow_pos_of_pos N0 _
  have y2 : y ^ 2 = Y := by rw [hy, ← Real.rpow_natCast, ← Real.rpow_mul hY.le]; norm_num
  have q4 : q ^ 4 = N := by rw [hq, ← Real.rpow_natCast, ← Real.rpow_mul N0.le]; norm_num
  have y3 : Y ^ (3 / 2 : ℝ) = y ^ 3 := by rw [hy, ← Real.rpow_natCast, ← Real.rpow_mul hY.le]; norm_num
  set τ := 9 / 20 * (y / q) with hτ
  have τ0 : 0 < τ := by positivity
  have t4 : τ ^ 4 * N = (9 / 20) ^ 4 * Y ^ 2 := by rw [hτ, ← q4, ← y2]; field_simp
  have t3 : τ ^ 3 * N = (9 / 20) ^ 3 * (y ^ 3 * q) := by rw [hτ, ← q4]; field_simp
  have tl : τ ≤ ℓ := by
    refine le_of_pow_le_pow_left₀ four_ne_zero hℓ.le (le_of_mul_le_mul_right ?_ N0)
    rw [t4]; nlinarith [sq_nonneg Y]
  have d := fun t => free_data hR hB hQ hY hG hw hc dead σ N h₀ (b := b) (nx := nx) t
  have h := mean_along hY hG (free_pos hR hB hQ) hw hc one_pos (d 0).1 (d 0).2.1 σ N h₀ (n₀ := 0) (by simp) le_rfl zero_le_two τ0.le (fun s _ => (d s).2.2) (by rw [t4]; nlinarith [sq_nonneg Y]) (by rw [t4]; nlinarith [sq_nonneg Y])
  have L0 := Lost_nn (G := G) (χ := χ) (b := b) (nx := nx) (free_pos hR hB hQ) σ N h₀
  have cL : Continuous fun s : ℝ => Lost D χ G b nx σ N h₀ (c + s • w) := by
    have hV : Continuous fun s : ℝ => c + s • w := by fun_prop
    exact toll_cont hV σ (e := fun s n h => loss D b (c + s • w) n h (σ n h)) (fun n h => by unfold loss Moves.best; fun_prop) N h₀
  have h1 : g₀ * ∫ s in (-τ)..τ, Lost D χ G b nx σ N h₀ (c + s • w) ≤ ∫ θ, g θ * Lost D χ G b nx σ N h₀ (c + θ • w) := by
    rw [intervalIntegral.integral_of_le (by linarith), ← integral_const_mul]
    refine (setIntegral_mono_on ((cL.const_mul g₀).integrableOn_Ioc) fine.integrableOn measurableSet_Ioc fun s hs => ?_).trans (setIntegral_le_integral fine (Filter.Eventually.of_forall fun s => mul_nonneg (hg s) (L0 _)))
    exact mul_le_mul_of_nonneg_right (low s ((abs_le.2 ⟨hs.1.le, hs.2⟩).trans tl)) (L0 _)
  refine le_trans (mul_le_mul_of_nonneg_left (le_trans ?_ h) hg₀) h1
  rw [y3, t3]
  have : 0 < y ^ 3 * q := by positivity
  linarith
end Free
/-! ### One dead direction: an agent that meets `N^(1/4)` -/

section Rungs
/-- What rung `i` is to have told of `θ`. -/
def rung (i : ℕ) : ℝ := 16 ^ i
/-- How many acts that takes at the place `p`. -/
noncomputable def cnt (i : ℕ) (p : ℝ) : ℕ := ⌈rung i / p ^ 2⌉₊
/-- The guess, never nearer to 0 than `s`, nor beyond 1. -/
noncomputable def held (s x : ℝ) : ℝ := if 0 ≤ x then max s (min 1 x) else min (-s) (max (-1) x)

lemma rung_pos (i) : 0 < rung i := by unfold rung; positivity
lemma rung_ge (i) : 1 ≤ rung i := one_le_pow₀ (by norm_num)
lemma rung_succ (i) : rung (i + 1) = 16 * rung i := by unfold rung; rw [pow_succ]; ring

lemma held_is {s x θ : ℝ} (s0 : 0 < s) (s1 : s ≤ 1) (hθ : |θ| ≤ 1) : s ^ 2 ≤ held s x ^ 2 ∧ held s x ^ 2 ≤ 1 ∧ |held s x - θ| ≤ |x - θ| + s := by
  obtain ⟨a1, a2⟩ := abs_le.1 hθ
  have b1 := le_abs_self (x - θ); have b2 := neg_abs_le (x - θ)
  have key : s ≤ |held s x| ∧ |held s x| ≤ 1 ∧ |held s x - θ| ≤ |x - θ| + s := by
    unfold held; split_ifs with h
    · have h1 : 0 ≤ max s (min 1 x) := s0.le.trans (le_max_left _ _)
      rw [abs_of_nonneg h1]
      refine ⟨le_max_left _ _, max_le s1 (min_le_left _ _), abs_le.2 ⟨?_, ?_⟩⟩
      · have : min 1 x ≤ max s (min 1 x) := le_max_right _ _
        rcases min_cases 1 x with h2 | h2 <;> linarith [h2.1]
      · rcases max_cases s (min 1 x) with h2 | h2
        · rw [h2.1]; rcases le_total x 0 with h3 | h3 <;> linarith
        · rw [h2.1]; have := min_le_right 1 x; linarith
    · have h0 := not_le.1 h
      have h1 : min (-s) (max (-1) x) ≤ 0 := (min_le_left _ _).trans (by linarith)
      rw [abs_of_nonpos h1]
      refine ⟨by have := min_le_left (-s) (max (-1) x); linarith, by have : -1 ≤ min (-s) (max (-1) x) := le_min (by linarith) (le_max_left _ _); linarith, abs_le.2 ⟨?_, ?_⟩⟩
      · rcases min_cases (-s) (max (-1) x) with h2 | h2
        · rw [h2.1]; linarith
        · rw [h2.1]; have := le_max_right (-1) x; linarith
      · have : min (-s) (max (-1) x) ≤ max (-1) x := min_le_right _ _
        rcases max_cases (-1) x with h2 | h2 <;> linarith [h2.1]
  refine ⟨?_, ?_, key.2.2⟩
  · rw [← sq_abs (held s x)]; exact pow_le_pow_left₀ s0.le key.1 2
  · rw [← sq_abs (held s x)]; exact pow_le_one₀ (abs_nonneg _) key.2.1

lemma cnt_ge {i : ℕ} {p : ℝ} (hp : 0 < p ^ 2) : rung i ≤ cnt i p * p ^ 2 := by
  rw [← div_le_iff₀ hp]; exact Nat.le_ceil _

lemma cnt_le {i : ℕ} {p : ℝ} (hp : 0 < p ^ 2) (h1 : p ^ 2 ≤ 1) : cnt i p * p ^ 2 ≤ 2 * rung i := by
  have h := (Nat.ceil_lt_add_one (div_pos (rung_pos i) hp).le).le
  have h2 := mul_le_mul_of_nonneg_right h hp.le
  rw [add_mul, div_mul_cancel₀ _ hp.ne'] at h2
  have := rung_ge i
  change (cnt i p : ℝ) * p ^ 2 ≤ _ at h2
  linarith

variable (N : ℕ) (θ L : ℝ)
/-- A stage costs no more than this, but for a constant. -/
noncomputable def cap (i : ℕ) : ℝ := min (rung i) (N / rung i)
noncomputable def owed (i : ℕ) : ℝ := cap N i / (1 + cap N i * θ ^ 2)

lemma cap_nn (i) : 0 ≤ cap N i := le_min (rung_pos i).le (div_nonneg (Nat.cast_nonneg _) (rung_pos i).le)
lemma owed_nn (i) : 0 ≤ owed N θ i := by have := cap_nn N i; unfold owed; positivity

variable {N θ L}
/-- One stage, whatever the guess it starts from. -/
lemma stage_cost {i t : ℕ} {p x : ℝ} (ht : t ≤ N) (hp : 1 / rung i ≤ p ^ 2) (h1 : p ^ 2 ≤ 1) (hx : |p - θ| ≤ |x| + √(1 / rung i)) :
    (min (cnt i p) t : ℕ) * (p - θ) ^ 2 / 2 ≤ owed N θ i * (6 * rung i * x ^ 2 + 16 * rung i ^ 2 * x ^ 4 + 22) := by
  have R := rung_pos i
  have p0 : 0 < p ^ 2 := lt_of_lt_of_le (by positivity) hp
  set y := ((min (cnt i p) t : ℕ) : ℝ) * (p - θ) ^ 2 / 2 with hy
  set X := (p - θ) ^ 2 with hX
  have X0 : 0 ≤ X := sq_nonneg _
  have y0 : 0 ≤ y := by positivity
  have c1 : ((min (cnt i p) t : ℕ) : ℝ) ≤ cnt i p := Nat.cast_le.2 (min_le_left _ _)
  have c2 : ((min (cnt i p) t : ℕ) : ℝ) ≤ N := Nat.cast_le.2 ((min_le_right _ _).trans ht)
  have y1 : y * p ^ 2 ≤ rung i * X := by
    have h2 := mul_le_mul_of_nonneg_right c1 p0.le
    have h3 := mul_le_mul_of_nonneg_right (h2.trans (cnt_le (i := i) p0 h1)) X0
    rw [hy]; linarith
  have y2 : y ≤ rung i * (rung i * X) := by
    have h2 := mul_le_mul_of_nonneg_left hp y0
    rw [mul_one_div, div_le_iff₀ R] at h2
    have := mul_le_mul_of_nonneg_right y1 R.le
    linarith
  have y3 : y ≤ N / rung i * (rung i * X) := by
    have : (N : ℝ) / rung i * (rung i * X) = N * X := by field_simp
    rw [this, hy]; have := mul_le_mul_of_nonneg_right c2 X0; have : 0 ≤ (N : ℝ) * X := by positivity
    linarith
  have y4 : y ≤ cap N i * (rung i * X) := by
    rcases min_cases (rung i) ((N : ℝ) / rung i) with h | h <;> rw [cap, h.1] <;> assumption
  have y5 : y * θ ^ 2 ≤ 2 * (rung i * X) + 2 * (rung i ^ 2 * X ^ 2) := by
    have h2 : θ ^ 2 ≤ 2 * p ^ 2 + 2 * X := by rw [hX]; nlinarith [sq_nonneg (2 * p - θ)]
    have h3 := mul_le_mul_of_nonneg_left h2 y0
    have h4 := mul_le_mul_of_nonneg_right y2 X0
    nlinarith
  have C0 := cap_nn N i
  have y6 : y * (1 + cap N i * θ ^ 2) ≤ cap N i * (3 * (rung i * X) + 2 * (rung i ^ 2 * X ^ 2)) := by
    have := mul_le_mul_of_nonneg_left y5 C0; linarith
  have X1 : X ≤ 2 * x ^ 2 + 2 * (1 / rung i) := by
    have h2 : X ≤ (|x| + √(1 / rung i)) ^ 2 := by rw [hX, ← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hx 2
    have h3 := Real.sq_sqrt (by positivity : 0 ≤ 1 / rung i)
    have h4 := sq_abs x
    nlinarith [sq_nonneg (|x| - √(1 / rung i))]
  have X2 : rung i * X ≤ 2 * (rung i * x ^ 2) + 2 := by
    have := mul_le_mul_of_nonneg_left X1 R.le
    have e : rung i * (1 / rung i) = 1 := by field_simp
    nlinarith
  have X3 : rung i ^ 2 * X ^ 2 ≤ 8 * (rung i ^ 2 * x ^ 4) + 8 := by
    have h2 : (rung i * X) ^ 2 ≤ (2 * (rung i * x ^ 2) + 2) ^ 2 := pow_le_pow_left₀ (by positivity) X2 2
    nlinarith [sq_nonneg (rung i * x ^ 2 - 1)]
  have D0 : 0 < 1 + cap N i * θ ^ 2 := by positivity
  rw [owed, div_mul_eq_mul_div, le_div_iff₀ D0]
  refine y6.trans (mul_le_mul_of_nonneg_left (by linarith) C0)

/-- What is yet to be lost, at most. `t` acts to go, on rung `i`, `m` acts into it at the place `p`, `d` the sum of the noise so far. -/
noncomputable def yet (N : ℕ) (θ L : ℝ) (I t i m : ℕ) (p d : ℝ) : ℝ :=
  (min (cnt i p - m) t : ℕ) * (p - θ) ^ 2 / 2 +
    owed N θ (i + 1) * (6 * rung (i + 1) * ((d ^ 2 + (cnt i p - m : ℕ) * L ^ 2) / (cnt i p * p) ^ 2) + 16 * rung (i + 1) ^ 2 * ((d ^ 4 + 8 * (cnt i p - m : ℕ) * L ^ 2 * d ^ 2 + 8 * (cnt i p - m : ℕ) ^ 2 * L ^ 4) / (cnt i p * p) ^ 4) + 22) +
    (22 + 96 * L ^ 2 + 32768 * L ^ 4) * ∑ j ∈ Ico (i + 2) (I + 2), owed N θ j

lemma yet_nn (I t i m : ℕ) (p d : ℝ) : 0 ≤ yet N θ L I t i m p d := by
  have := owed_nn N θ (i + 1); have := rung_pos (i + 1)
  have : 0 ≤ ∑ j ∈ Ico (i + 2) (I + 2), owed N θ j := sum_nonneg fun j _ => owed_nn N θ j
  unfold yet; positivity

/-- A stage begun. -/
lemma yet_start {I t i : ℕ} (hi : i ≤ I) {p x : ℝ} (ht : t ≤ N) (hp : 1 / rung i ≤ p ^ 2) (h1 : p ^ 2 ≤ 1) (hx : |p - θ| ≤ |x| + √(1 / rung i)) :
    yet N θ L I t i 0 p 0 ≤ owed N θ i * (6 * rung i * x ^ 2 + 16 * rung i ^ 2 * x ^ 4 + 22) + (22 + 96 * L ^ 2 + 32768 * L ^ 4) * ∑ j ∈ Ico (i + 1) (I + 2), owed N θ j := by
  have R := rung_pos i
  have p0 : 0 < p ^ 2 := lt_of_lt_of_le (by positivity) hp
  have h2 := stage_cost (θ := θ) ht hp h1 hx
  have c1 := cnt_ge (i := i) p0
  have n0 : (0 : ℝ) < cnt i p := by by_contra h; nlinarith [mul_nonneg (neg_nonneg.2 (not_lt.1 h)) p0.le]
  have pn : p ≠ 0 := fun h => by rw [h] at p0; simp at p0
  have e1 : 6 * rung (i + 1) * (((0 : ℝ) ^ 2 + (cnt i p - 0 : ℕ) * L ^ 2) / (cnt i p * p) ^ 2) ≤ 96 * L ^ 2 := by
    have : 6 * rung (i + 1) * (((0 : ℝ) ^ 2 + (cnt i p - 0 : ℕ) * L ^ 2) / (cnt i p * p) ^ 2) = 96 * L ^ 2 * (rung i / (cnt i p * p ^ 2)) := by rw [rung_succ, Nat.sub_zero]; field_simp; ring
    rw [this]; exact mul_le_of_le_one_right (by positivity) ((div_le_one (by positivity)).2 c1)
  have e2 : 16 * rung (i + 1) ^ 2 * (((0 : ℝ) ^ 4 + 8 * (cnt i p - 0 : ℕ) * L ^ 2 * 0 ^ 2 + 8 * (cnt i p - 0 : ℕ) ^ 2 * L ^ 4) / (cnt i p * p) ^ 4) ≤ 32768 * L ^ 4 := by
    have : 16 * rung (i + 1) ^ 2 * (((0 : ℝ) ^ 4 + 8 * (cnt i p - 0 : ℕ) * L ^ 2 * 0 ^ 2 + 8 * (cnt i p - 0 : ℕ) ^ 2 * L ^ 4) / (cnt i p * p) ^ 4) = 32768 * L ^ 4 * (rung i / (cnt i p * p ^ 2)) ^ 2 := by rw [rung_succ, Nat.sub_zero]; field_simp; ring
    rw [this]; exact mul_le_of_le_one_right (by positivity) (pow_le_one₀ (by positivity) ((div_le_one (by positivity)).2 c1))
  have h3 := mul_le_mul_of_nonneg_left (add_le_add_left (add_le_add e1 e2) 22) (owed_nn N θ (i + 1))
  rw [sum_eq_sum_Ico_succ_bot (by omega : i + 1 < I + 2)]
  unfold yet
  rw [Nat.sub_zero] at h3 ⊢
  linarith

variable {O : Type*} [Fintype O] {P ξ : O → ℝ}
lemma mean_two (P0 : ∀ o, 0 ≤ P o) (P1 : ∑ o, P o = 1) (mid : ∑ o, P o * ξ o = 0) (hξ : ∀ o, |ξ o| ≤ L) (d : ℝ) : ∑ o, P o * (d + ξ o) ^ 2 ≤ d ^ 2 + L ^ 2 := by
  have h : ∑ o, P o * (d + ξ o) ^ 2 ≤ ∑ o, (P o * (d ^ 2 + L ^ 2) + 2 * d * (P o * ξ o)) := sum_le_sum fun o _ => by
    have h1 : ξ o ^ 2 ≤ L ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hξ o) 2
    have := mul_le_mul_of_nonneg_left h1 (P0 o); nlinarith
  rw [sum_add_distrib, ← sum_mul, ← mul_sum, P1, mid] at h; linarith

lemma mean_four (P0 : ∀ o, 0 ≤ P o) (P1 : ∑ o, P o = 1) (mid : ∑ o, P o * ξ o = 0) (hξ : ∀ o, |ξ o| ≤ L) (d : ℝ) : ∑ o, P o * (d + ξ o) ^ 4 ≤ d ^ 4 + 8 * L ^ 2 * d ^ 2 + 8 * L ^ 4 := by
  have h : ∑ o, P o * (d + ξ o) ^ 4 ≤ ∑ o, (P o * (d ^ 4 + 8 * L ^ 2 * d ^ 2 + 8 * L ^ 4) + 4 * d ^ 3 * (P o * ξ o)) := sum_le_sum fun o _ => by
    have h1 : ξ o ^ 2 ≤ L ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hξ o) 2
    have h2 : (d + ξ o) ^ 4 ≤ d ^ 4 + 8 * L ^ 2 * d ^ 2 + 8 * L ^ 4 + 4 * d ^ 3 * ξ o := by
      have h3 : 4 * d * ξ o ^ 3 ≤ 2 * d ^ 2 * ξ o ^ 2 + 2 * ξ o ^ 4 := by nlinarith [mul_nonneg (sq_nonneg (ξ o)) (sq_nonneg (d - ξ o))]
      have h4 : ξ o ^ 4 ≤ L ^ 4 := by nlinarith [sq_nonneg (ξ o), sq_nonneg L]
      have h5 := mul_le_mul_of_nonneg_left h1 (sq_nonneg d)
      nlinarith [sq_nonneg L, pow_nonneg (sq_nonneg L) 2]
    have := mul_le_mul_of_nonneg_left h2 (P0 o); linarith
  rw [sum_add_distrib, ← sum_mul, ← mul_sum, P1, mid] at h; linarith

/-- An act within a stage. -/
lemma yet_on {I t i m : ℕ} {p d : ℝ} (hm : m < cnt i p) (P0 : ∀ o, 0 ≤ P o) (P1 : ∑ o, P o = 1) (mid : ∑ o, P o * ξ o = 0) (hξ : ∀ o, |ξ o| ≤ L) :
    (p - θ) ^ 2 / 2 + ∑ o, P o * yet N θ L I t i (m + 1) p (d + ξ o) ≤ yet N θ L I (t + 1) i m p d := by
  obtain ⟨j, hj⟩ : ∃ j, cnt i p - m = j + 1 := ⟨cnt i p - m - 1, by omega⟩
  have hj' : cnt i p - (m + 1) = j := by omega
  have g0 := owed_nn N θ (i + 1); have R := rung_pos (i + 1)
  have h2 := mean_two P0 P1 mid hξ d
  have h4 := mean_four P0 P1 mid hξ d
  set K := (22 + 96 * L ^ 2 + 32768 * L ^ 4) * ∑ j ∈ Ico (i + 2) (I + 2), owed N θ j with hK
  set a := owed N θ (i + 1) * (6 * rung (i + 1)) / (cnt i p * p) ^ 2 with ha
  set c := owed N θ (i + 1) * (16 * rung (i + 1) ^ 2) / (cnt i p * p) ^ 4 with hc
  have a0 : 0 ≤ a := by positivity
  have c0 : 0 ≤ c := by positivity
  have e : ∀ o, P o * yet N θ L I t i (m + 1) p (d + ξ o) = P o * ((min j t : ℕ) * (p - θ) ^ 2 / 2 + a * (j * L ^ 2) + c * (8 * j ^ 2 * L ^ 4) + owed N θ (i + 1) * 22 + K) + a * (P o * (d + ξ o) ^ 2) + c * (P o * (d + ξ o) ^ 4) + c * (8 * j * L ^ 2) * (P o * (d + ξ o) ^ 2) := fun o => by
    rw [yet, hj', ← hK, ha, hc]; ring
  simp only [e, sum_add_distrib, ← sum_mul, ← mul_sum, P1]
  have e' : yet N θ L I (t + 1) i m p d = ((min j t : ℕ) + 1) * (p - θ) ^ 2 / 2 + a * (d ^ 2 + (j + 1) * L ^ 2) + c * (d ^ 4 + 8 * (j + 1) * L ^ 2 * d ^ 2 + 8 * (j + 1) ^ 2 * L ^ 4) + owed N θ (i + 1) * 22 + K := by
    rw [yet, hj, ← hK, ha, hc, show min (j + 1) (t + 1) = min j t + 1 by omega]; push_cast; ring
  rw [e']
  have b1 := mul_le_mul_of_nonneg_left h2 a0
  have b2 := mul_le_mul_of_nonneg_left h4 c0
  have b3 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ c * (8 * j * L ^ 2))
  have b4 : 0 ≤ c * (8 * j * L ^ 4) := by positivity
  nlinarith

/-- The last act of a stage. -/
lemma yet_next {I t i m : ℕ} {p d : ℝ} (hm : m + 1 = cnt i p) (P0 : ∀ o, 0 ≤ P o) (P1 : ∑ o, P o = 1) (mid : ∑ o, P o * ξ o = 0) (hξ : ∀ o, |ξ o| ≤ L) :
    (p - θ) ^ 2 / 2 + ∑ o, P o * (owed N θ (i + 1) * (6 * rung (i + 1) * ((d + ξ o) / (cnt i p * p)) ^ 2 + 16 * rung (i + 1) ^ 2 * ((d + ξ o) / (cnt i p * p)) ^ 4 + 22) + (22 + 96 * L ^ 2 + 32768 * L ^ 4) * ∑ j ∈ Ico (i + 2) (I + 2), owed N θ j) ≤ yet N θ L I (t + 1) i m p d := by
  refine le_trans (le_of_eq ?_) (yet_on (I := I) (t := t) (by omega : m < cnt i p) P0 P1 mid hξ)
  congr 1; refine sum_congr rfl fun o _ => ?_
  rw [yet, hm, Nat.sub_self]; simp only [Nat.zero_min, Nat.cast_zero, zero_mul, zero_div, mul_zero, zero_add, add_zero, div_pow]; norm_num

/-- The rungs add up to `N^(1/4)`. -/
lemma rungs_sum {ρ : ℝ} (hρ : 0 < ρ) : ∀ n : ℕ, ∑ i ∈ range n, min ((4 : ℝ) ^ i) (ρ ^ 2 / 4 ^ i) ≤ 4 ^ n / 3 ∧ (ρ ≤ 4 ^ n → ∑ i ∈ range n, min ((4 : ℝ) ^ i) (ρ ^ 2 / 4 ^ i) ≤ 3 * ρ - 4 / 3 * (ρ ^ 2 / 4 ^ n)) := fun n => by
  have low : ∀ {S x : ℝ}, 0 < x → S ≤ x / 3 → ρ ≤ x → x ≤ 4 * ρ → S ≤ 3 * ρ - 4 / 3 * (ρ ^ 2 / x) := fun {S x} x0 h1 h2 h3 => by
    refine h1.trans ?_
    rw [← sub_nonneg, show 3 * ρ - 4 / 3 * (ρ ^ 2 / x) - x / 3 = (9 * ρ * x - 4 * ρ ^ 2 - x ^ 2) / (3 * x) by field_simp; ring]
    exact div_nonneg (by nlinarith [mul_nonneg (sub_nonneg.2 h2) (sub_nonneg.2 h3)]) (by positivity)
  induction n with
  | zero => 
    refine ⟨by simp, fun h => ?_⟩
    simp only [range_zero, sum_empty, pow_zero, div_one] at h ⊢; nlinarith
  | succ n ih =>
    have x0 : (0 : ℝ) < 4 ^ n := by positivity
    have h1 : ∑ i ∈ range (n + 1), min ((4 : ℝ) ^ i) (ρ ^ 2 / 4 ^ i) ≤ 4 ^ (n + 1) / 3 := by
      rw [sum_range_succ, pow_succ (4 : ℝ) n]; have := ih.1; have := min_le_left ((4 : ℝ) ^ n) (ρ ^ 2 / 4 ^ n); linarith
    refine ⟨h1, fun h => ?_⟩
    rcases le_total ρ (4 ^ n) with h2 | h2
    · rw [sum_range_succ]; have := ih.2 h2; have := min_le_right ((4 : ℝ) ^ n) (ρ ^ 2 / 4 ^ n)
      have e : 4 / 3 * (ρ ^ 2 / 4 ^ (n + 1)) = 1 / 3 * (ρ ^ 2 / 4 ^ n) := by rw [pow_succ (4 : ℝ) n]; field_simp
      rw [e]; linarith
    · exact low (by positivity) h1 h (by rw [pow_succ]; linarith)

lemma rungs_all {ρ : ℝ} (hρ : 0 < ρ) (n : ℕ) : ∑ i ∈ range n, min ((4 : ℝ) ^ i) (ρ ^ 2 / 4 ^ i) ≤ 3 * ρ := by
  rcases le_total ρ (4 ^ n) with h | h
  · have := (rungs_sum hρ n).2 h; have : 0 ≤ ρ ^ 2 / 4 ^ n := by positivity
    linarith
  · have := (rungs_sum hρ n).1; linarith

lemma owed_area (i : ℕ) : ∫ θ in (-1 : ℝ)..1, owed N θ i ≤ 4 * √(cap N i) := by
  have c0 := cap_nn N i
  rcases c0.eq_or_lt with h | h
  · simp [owed, ← h]
  have s0 := Real.sqrt_pos.2 h
  have e : ∀ θ, owed N θ i = cap N i * (1 / (1 + (√(cap N i) * θ) ^ 2)) := fun θ => by rw [owed, mul_pow, Real.sq_sqrt c0, mul_one_div]
  simp only [e]
  rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_comp_mul_left (fun x => 1 / (1 + x ^ 2)) s0.ne', integral_one_div_one_add_sq, smul_eq_mul, ← mul_assoc]
  have e1 : cap N i * (√(cap N i))⁻¹ = √(cap N i) := by rw [← div_eq_mul_inv, Real.div_sqrt]
  rw [e1, mul_comm]
  refine mul_le_mul_of_nonneg_right ?_ s0.le
  have h1 := Real.arctan_lt_pi_div_two (√(cap N i) * 1); have h2 := Real.neg_pi_div_two_lt_arctan (√(cap N i) * -1)
  linarith [Real.pi_le_four]

lemma cap_root (i : ℕ) : √(cap N i) = min ((4 : ℝ) ^ i) (((N : ℝ) ^ (1 / 4 : ℝ)) ^ 2 / 4 ^ i) := by
  have e1 : √(rung i) = 4 ^ i := by rw [rung, show (16 : ℝ) = 4 ^ 2 by norm_num, ← pow_mul, mul_comm, pow_mul, Real.sqrt_sq (by positivity)]
  have e2 : √((N : ℝ) / rung i) = ((N : ℝ) ^ (1 / 4 : ℝ)) ^ 2 / 4 ^ i := by
    rw [Real.sqrt_div (Nat.cast_nonneg _), e1, ← Real.rpow_natCast ((N : ℝ) ^ (1 / 4 : ℝ)), ← Real.rpow_mul (Nat.cast_nonneg _), Real.sqrt_eq_rpow]; norm_num
  rw [cap, Monotone.map_min fun _ _ h => Real.sqrt_le_sqrt h, e1, e2]
end Rungs

section Agent
open MeasureTheory
variable {k X : Type*} [Fintype k] [DecidableEq k] [Fintype X] {D : Moves k k} {χ : Kicks k X} {w c : k → ℝ} {Y : ℝ}

/-- What the agent keeps: its rung, how many acts into it, the place it holds, and the sum of what it saw. -/
structure Note where
  i : ℕ
  m : ℕ
  p : ℝ
  s : ℝ

/-- A size with room for every `c + θ w`, `|θ| ≤ 1`. -/
noncomputable def wide (D : Moves k k) (c w : k → ℝ) (Y : ℝ) (z : k → ℝ) (_ : k → ℝ) : ℝ := Y + 2 * (|z ⬝ᵥ c| + |z ⬝ᵥ w| + |z ⬝ᵥ D.Q *ᵥ z| / 2)

/-- The pay seen, less what is known of it: `θ p` in the mean. -/
noncomputable def heard (D : Moves k k) (c w : k → ℝ) (Y : ℝ) (z : k → ℝ) (s : Bool) : ℝ := (if s then 1 else -1) * wide D c w Y z 0 - (z ⬝ᵥ c - z ⬝ᵥ D.Q *ᵥ z / 2)

noncomputable def Note.up (o : Note) (y : ℝ) : Note :=
  if o.m + 1 < cnt o.i o.p then ⟨o.i, o.m + 1, o.p, o.s + y⟩ else ⟨o.i + 1, 0, held (√(1 / rung (o.i + 1))) ((o.s + y) / (cnt o.i o.p * o.p)), 0⟩

/-- How its record goes on. -/
noncomputable def keep (D : Moves k k) (χ : Kicks k X) (c w : k → ℝ) (Y : ℝ) (h : Note × (k → ℝ)) (a : k → ℝ) (o : X × Bool) : Note × (k → ℝ) :=
  (h.1.up (heard D c w Y (lands D χ h.2 a o.1) o.2), lands D χ h.2 a o.1)

/-- **The agent**: the best act for `c + p w`, `p` the guess it holds. It needs neither `N` nor anything of the noise. -/
noncomputable def holds (D : Moves k k) (c w : k → ℝ) (n : ℕ) (h : Note × (k → ℝ)) : k → ℝ := D.best n h.2 (c + h.1.p • w)

variable (hR : D.R = 0) (hB : IsUnit D.B.det) (hQ : D.Q.PosDef) (hw : w ⬝ᵥ D.Q⁻¹ *ᵥ w = 1)
include hR hB hQ

lemma holds_lands (n h x) : lands D χ h.2 (holds D c w n h) x = D.Q⁻¹ *ᵥ (c + h.1.p • w) + χ.ε x := by
  have g := D.goes n h.2 (c + h.1.p • w)
  rw [free_left hR hB hQ, zero_mulVec, zero_add, Matrix.mul_assoc] at g
  have g2 := free_goes hR hB hQ n
  rw [aims] at g2; rw [g2] at g
  rw [lands, holds, g]

include hw in
lemma holds_loss (n h) (θ : ℝ) : loss D Prod.snd (c + θ • w) n h (holds D c w n h) = (h.1.p - θ) ^ 2 / 2 := by
  have e : holds D c w n h - D.best n h.2 (c + θ • w) = (h.1.p - θ) • aims D n *ᵥ w := by
    rw [holds, best_sub, add_sub_add_left_eq_sub, ← sub_smul, mulVec_smul]
  have e2 : (aims D n *ᵥ w) ⬝ᵥ D.M n *ᵥ (aims D n *ᵥ w) = 1 := by
    have uQ : IsUnit D.Q.det := (isUnit_iff_isUnit_det _).1 hQ.isUnit
    have g : D.B *ᵥ (aims D n *ᵥ w) = D.Q⁻¹ *ᵥ w := by rw [mulVec_mulVec, free_goes hR hB hQ]
    rw [free_M hR hB hQ, Matrix.mul_assoc, ← mulVec_mulVec, dotProduct_mulVec _ D.Bᵀ, vecMul_transpose, ← mulVec_mulVec, g, mulVec_mulVec, mul_nonsing_inv _ uQ, one_mulVec, dotProduct_comm]; exact hw
  change (holds D c w n h - D.best n h.2 (c + θ • w)) ⬝ᵥ D.M n *ᵥ (holds D c w n h - D.best n h.2 (c + θ • w)) / 2 = _
  rw [e, mulVec_smul, smul_dotProduct, dotProduct_smul, e2]; simp only [smul_eq_mul]; ring

omit hB hQ in
lemma wide_room {θ : ℝ} (hY : 0 < Y) (hθ : |θ| ≤ 1) : Room D (wide D c w Y) (c + θ • w) := fun z a => by
  have h1 : |z ⬝ᵥ c + θ * (z ⬝ᵥ w) - z ⬝ᵥ D.Q *ᵥ z / 2| ≤ |z ⬝ᵥ c| + |z ⬝ᵥ w| + |z ⬝ᵥ D.Q *ᵥ z| / 2 := by
    refine (abs_sub _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add_right ?_ _)) (by rw [abs_div, abs_two]))
    rw [abs_mul]; exact mul_le_of_le_one_left (abs_nonneg _) hθ
  rw [Moves.pays, hR, zero_mulVec, dotProduct_zero, zero_div, sub_zero, dotProduct_add, dotProduct_smul, smul_eq_mul, wide]
  linarith

/-- The noise in what is heard has mean 0. -/
lemma heard_mid {b : Note × (k → ℝ) → k → ℝ} {nx} {θ : ℝ} (hw : w ⬝ᵥ D.Q⁻¹ *ᵥ w = 1) (hc : w ⬝ᵥ D.Q⁻¹ *ᵥ c = 0) (hY : 0 < Y) (hθ : |θ| ≤ 1) (n h) (hb : b h = h.2) :
    ∑ o, (life D χ (wide D c w Y) b nx (c + θ • w)).p h (holds D c w n h) o * (heard D c w Y (lands D χ h.2 (holds D c w n h) o.1) o.2 - θ * h.1.p) = 0 := by
  have wd : ∀ z a, 0 < wide D c w Y z a := fun z a => by unfold wide; positivity
  have key : ∀ x, ∑ s : Bool, (life D χ (wide D c w Y) b nx (c + θ • w)).p h (holds D c w n h) (x, s) * (heard D c w Y (lands D χ h.2 (holds D c w n h) x) s - θ * h.1.p) = θ * ∑ i, w i * (χ.c x * χ.ε x i) := fun x => by
    set z := lands D χ h.2 (holds D c w n h) x with hz
    have h1 : lean D (wide D c w Y) (c + θ • w) z (holds D c w n h) = D.pays (c + θ • w) (holds D c w n h) z / wide D c w Y z 0 := by
      have h0 := wd z 0
      have h2 := abs_le.1 (wide_room (D := D) hR hY hθ (c := c) (w := w) z (holds D c w n h))
      have h3 : wide D c w Y z (holds D c w n h) = wide D c w Y z 0 := rfl
      rw [h3] at h2
      rw [lean, h3, min_eq_right (by rw [div_le_iff₀ h0]; linarith), max_eq_right (by rw [le_div_iff₀ h0]; linarith)]
    have h4 : D.pays (c + θ • w) (holds D c w n h) z = z ⬝ᵥ c + θ * (z ⬝ᵥ w) - z ⬝ᵥ D.Q *ᵥ z / 2 := by
      rw [Moves.pays, hR, zero_mulVec, dotProduct_zero, zero_div, sub_zero, dotProduct_add, dotProduct_smul, smul_eq_mul]
    have h5 : z ⬝ᵥ w = h.1.p + ∑ i, w i * χ.ε x i := by
      rw [hz, holds_lands hR hB hQ, add_dotProduct, dotProduct_comm _ w, dotProduct_comm _ w, mulVec_add, mulVec_smul, dotProduct_add, dotProduct_smul, hw, hc]; simp [dotProduct]
    have h6 : ∑ i, w i * (χ.c x * χ.ε x i) = χ.c x * ∑ i, w i * χ.ε x i := by rw [mul_sum]; exact sum_congr rfl fun i _ => by ring
    have h0 := (wd z 0).ne'
    rw [Fintype.sum_bool, h6]
    simp only [life, hb, ← hz, h1, h4, h5, heard, ite_true, Bool.false_eq_true, ite_false]
    field_simp; ring
  rw [Fintype.sum_prod_type]; simp only [key]
  rw [← mul_sum, sum_comm]; simp only [← mul_sum, χ.mid, mul_zero, sum_const_zero]

/-- **What the agent loses at `θ`.** -/
lemma climb {N I : ℕ} {θ L : ℝ} (hw : w ⬝ᵥ D.Q⁻¹ *ᵥ w = 1) (hc : w ⬝ᵥ D.Q⁻¹ *ᵥ c = 0) (hY : 0 < Y) (hθ : |θ| ≤ 1)
    (hL : ∀ p : ℝ, p ^ 2 ≤ 1 → ∀ x s, |heard D c w Y (D.Q⁻¹ *ᵥ (c + p • w) + χ.ε x) s - θ * p| ≤ L) (hI : (N : ℝ) ≤ rung I) :
    ∀ t ≤ N, ∀ h : Note × (k → ℝ), h.1.m < cnt h.1.i h.1.p → 1 / rung h.1.i ≤ h.1.p ^ 2 → h.1.p ^ 2 ≤ 1 → h.1.i ≤ I → (h.1.i = I → t ≤ cnt h.1.i h.1.p - h.1.m) →
      toll (life D χ (wide D c w Y) Prod.snd (keep D χ c w Y) (c + θ • w)) (holds D c w) (fun n h => loss D Prod.snd (c + θ • w) n h (holds D c w n h)) t h ≤ yet N θ L I t h.1.i h.1.m h.1.p (h.1.s - h.1.m * (θ * h.1.p)) := by
  intro t
  induction t with
  | zero => intro _ h _ _ _ _ _; exact yet_nn _ _ _ _ _ _
  | succ t ih =>
    intro ht h h1 h2 h3 h4 h5
    set ℒ := life D χ (wide D c w Y) Prod.snd (keep D χ c w Y) (c + θ • w) with hℒ
    set a := holds D c w t h with ha
    set ξ : X × Bool → ℝ := fun o => heard D c w Y (lands D χ h.2 a o.1) o.2 - θ * h.1.p with hξ
    have bd : ∀ o, |ξ o| ≤ L := fun o => by simp only [hξ, ha]; rw [holds_lands hR hB hQ]; exact hL _ h3 _ _
    have mid : ∑ o, ℒ.p h a o * ξ o = 0 := heard_mid hR hB hQ hw hc hY hθ t h rfl
    have p0 : 0 < h.1.p ^ 2 := lt_of_lt_of_le (by have := rung_pos h.1.i; positivity) h2
    rw [toll, holds_loss hR hB hQ hw]
    by_cases hm : h.1.m + 1 < cnt h.1.i h.1.p
    · refine le_trans (add_le_add_right (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left ?_ (ℒ.nn h a o)) _) (yet_on (I := I) (t := t) h1 (ℒ.nn h a) (ℒ.one h a) mid bd)
      have e : (ℒ.next h a o).1 = ⟨h.1.i, h.1.m + 1, h.1.p, h.1.s + heard D c w Y (lands D χ h.2 a o.1) o.2⟩ := by
        change h.1.up _ = _; rw [Note.up, ite_eq_left hm]
      have := ih (by omega) (ℒ.next h a o)
      rw [e] at this
      refine (this hm h2 h3 h4 (fun h7 => by have := h5 h7; dsimp only; omega)).trans (le_of_eq ?_)
      congr 1; simp only [hξ]; push_cast; ring
    · have hm' : h.1.m + 1 = cnt h.1.i h.1.p := by omega
      refine le_trans (add_le_add_right (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left ?_ (ℒ.nn h a o)) _) (yet_next (I := I) (t := t) hm' (ℒ.nn h a) (ℒ.one h a) mid bd)
      set y := (h.1.s - h.1.m * (θ * h.1.p) + ξ o) / (cnt h.1.i h.1.p * h.1.p) with hy
      by_cases hII : h.1.i = I
      · have : t = 0 := by have := h5 hII; omega
        subst this
        have g0 := owed_nn N θ (h.1.i + 1); have := rung_pos (h.1.i + 1)
        have : 0 ≤ ∑ j ∈ Ico (h.1.i + 2) (I + 2), owed N θ j := sum_nonneg fun j _ => owed_nn N θ j
        change (0 : ℝ) ≤ _; positivity
      set p' := held (√(1 / rung (h.1.i + 1))) ((h.1.s + heard D c w Y (lands D χ h.2 a o.1) o.2) / (cnt h.1.i h.1.p * h.1.p)) with hp'
      have e : (ℒ.next h a o).1 = ⟨h.1.i + 1, 0, p', 0⟩ := by
        change h.1.up _ = _; rw [Note.up, ite_eq_right hm]
      have R := rung_pos (h.1.i + 1)
      have pn : h.1.p ≠ 0 := fun h => by rw [h] at p0; simp at p0
      have n0 : (cnt h.1.i h.1.p : ℝ) ≠ 0 := by rw [← hm']; positivity
      obtain ⟨b1, b2, b3⟩ := held_is (s := √(1 / rung (h.1.i + 1))) (x := (h.1.s + heard D c w Y (lands D χ h.2 a o.1) o.2) / (cnt h.1.i h.1.p * h.1.p)) (θ := θ) (by positivity)
        (Real.sqrt_le_one.2 (by rw [div_le_one R]; exact rung_ge _)) hθ
      rw [Real.sq_sqrt (by positivity)] at b1
      have b4 : (h.1.s + heard D c w Y (lands D χ h.2 a o.1) o.2) / (cnt h.1.i h.1.p * h.1.p) - θ = y := by
        rw [hy]; simp only [hξ]; rw [← hm'] at n0 ⊢; push_cast at n0 ⊢; field_simp; ring
      rw [b4] at b3
      have q0 : 0 < p' ^ 2 := lt_of_lt_of_le (by positivity) b1
      have c1 := cnt_ge (i := h.1.i + 1) q0
      have := ih (by omega) (ℒ.next h a o)
      rw [e] at this
      dsimp only at this
      refine (this ?_ b1 b2 (by omega) (fun h7 => ?_)).trans ?_
      · by_contra h6
        have : cnt (h.1.i + 1) p' = 0 := by omega
        rw [this] at c1; simp at c1; linarith
      · have h6 : (N : ℝ) ≤ cnt (h.1.i + 1) p' := by
          rw [← h7] at hI
          exact hI.trans (c1.trans (mul_le_of_le_one_right (Nat.cast_nonneg _) b2))
        have : N ≤ cnt (h.1.i + 1) p' := by exact_mod_cast h6
        omega
      · rw [Nat.cast_zero, zero_mul, sub_zero]
        exact yet_start (by omega) (by omega) b1 b2 b3

/-- The record it starts with. -/
def fresh (x : k → ℝ) : Note × (k → ℝ) := (⟨0, 0, 1, 0⟩, x)

omit hR hB hQ in
lemma heard_held : ∃ L, ∀ θ : ℝ, |θ| ≤ 1 → ∀ p : ℝ, p ^ 2 ≤ 1 → ∀ x s, |heard D c w Y (D.Q⁻¹ *ᵥ (c + p • w) + χ.ε x) s - θ * p| ≤ L := by
  have h1 : ∀ x s, ∃ L, ∀ p ∈ Set.Icc (-1 : ℝ) 1, ‖heard D c w Y (D.Q⁻¹ *ᵥ (c + p • w) + χ.ε x) s‖ ≤ L := fun x s =>
    isCompact_Icc.exists_bound_of_continuousOn (by unfold heard wide; fun_prop)
  choose L hL using h1
  refine ⟨∑ x, ∑ s, |L x s| + 1, fun θ hθ p hp x s => ?_⟩
  have hp' : |p| ≤ 1 := by rw [← sq_abs] at hp; exact (sq_le_one_iff₀ (abs_nonneg _)).1 hp
  refine (abs_sub _ _).trans (add_le_add ?_ (by rw [abs_mul]; exact (mul_le_of_le_one_left (abs_nonneg _) hθ).trans hp'))
  refine (hL x s p (abs_le.1 hp')).trans ((le_abs_self _).trans ?_)
  exact (single_le_sum (f := fun s => |L x s|) (fun _ _ => abs_nonneg _) (mem_univ s)).trans (single_le_sum (f := fun x => ∑ s, |L x s|) (fun _ _ => sum_nonneg fun _ _ => abs_nonneg _) (mem_univ x))

/-- **What the agent loses at each `θ`**, for all `N` at once. `v = c + θ w`, `c` told, `|θ| ≤ 1`; any kicks. -/
theorem agent_at (hw : w ⬝ᵥ D.Q⁻¹ *ᵥ w = 1) (hc : w ⬝ᵥ D.Q⁻¹ *ᵥ c = 0) (hY : 0 < Y) :
    ∃ K, 0 ≤ K ∧ ∀ N I : ℕ, 0 < N → (N : ℝ) < 16 ^ I → ∀ (x : k → ℝ) (θ : ℝ), |θ| ≤ 1 →
      toll (life D χ (wide D c w Y) Prod.snd (keep D χ c w Y) (c + θ • w)) (holds D c w) (fun n h => loss D Prod.snd (c + θ • w) n h (holds D c w n h)) N (fresh x) ≤ 2 + K * ∑ j ∈ range (I + 2), owed N θ j := by
  obtain ⟨L, hL⟩ := heard_held (χ := χ) (Y := Y) (w := w) (c := c) (D := D)
  set K := 22 + 96 * L ^ 2 + 32768 * L ^ 4 with hK
  have K0 : 0 ≤ K := by positivity
  refine ⟨K, K0, fun N I hN hI x θ hθ' => ?_⟩
  have N1 : (1 : ℝ) ≤ N := Nat.one_le_cast.2 hN
  have c1 : cnt 0 1 = 1 := by simp [cnt, rung]
  have r0 : rung 0 = 1 := pow_zero _
  have hθ := abs_le.1 hθ'
  have h := climb (χ := χ) (I := I) hR hB hQ hw hc hY hθ' (hL θ hθ') hI.le N le_rfl (fresh x) (by simp [fresh, c1]) (by simp [fresh, r0]) (by simp [fresh]) (Nat.zero_le _) (fun h => by
    have h0 : (0 : ℕ) = I := h
    rw [← h0, pow_zero] at hI; linarith)
  refine h.trans ?_
  have g0 := owed_nn N θ 1
  have r1 : rung 1 = 16 := by norm_num [rung]
  simp only [fresh, yet, c1]
  rw [show (0 : ℕ) + 1 = 1 from rfl, r1, Nat.sub_zero, Nat.cast_one, Nat.cast_zero, show min 1 N = 1 by omega, range_eq_Ico, sum_eq_sum_Ico_succ_bot (by omega : 0 < I + 2), sum_eq_sum_Ico_succ_bot (by omega : 0 + 1 < I + 2)]
  have g1 := mul_nonneg K0 (owed_nn N θ 0)
  have g2 : (1 - θ) ^ 2 / 2 ≤ 2 := by obtain ⟨a1, a2⟩ := hθ; nlinarith
  have g3 : owed N θ 1 * (6 * 16 * L ^ 2 + 16 * 16 ^ 2 * (8 * L ^ 4) + 22) = K * owed N θ 1 := by rw [hK]; ring
  norm_num at g3 ⊢
  linarith

/-- **At one `θ` that isn't 0 it loses a log.** -/
theorem agent_log (hw : w ⬝ᵥ D.Q⁻¹ *ᵥ w = 1) (hc : w ⬝ᵥ D.Q⁻¹ *ᵥ c = 0) (hY : 0 < Y) :
    ∃ K, 0 ≤ K ∧ ∀ N : ℕ, 0 < N → ∀ (x : k → ℝ) (θ : ℝ), |θ| ≤ 1 → θ ≠ 0 →
      toll (life D χ (wide D c w Y) Prod.snd (keep D χ c w Y) (c + θ • w)) (holds D c w) (fun n h => loss D Prod.snd (c + θ • w) n h (holds D c w n h)) N (fresh x) ≤ 2 + K * (Nat.log 16 N + 3) / θ ^ 2 := by
  obtain ⟨K, K0, h⟩ := agent_at (χ := χ) hR hB hQ hw hc hY
  refine ⟨K, K0, fun N hN x θ hθ h0 => (h N (Nat.log 16 N + 1) hN (by exact_mod_cast Nat.lt_pow_succ_log_self (by norm_num) N) x θ hθ).trans ?_⟩
  have t0 : 0 < θ ^ 2 := by positivity
  have h1 : ∑ j ∈ range (Nat.log 16 N + 1 + 2), owed N θ j ≤ ∑ j ∈ range (Nat.log 16 N + 1 + 2), 1 / θ ^ 2 := sum_le_sum fun j _ => by
    have := cap_nn N j
    rw [owed, div_le_div_iff₀ (by positivity) t0]; linarith
  rw [sum_const, card_range, nsmul_eq_mul] at h1
  have h2 := mul_le_mul_of_nonneg_left h1 K0
  refine (add_le_add_right h2 2).trans (le_of_eq ?_)
  push_cast; ring

/-- **An agent that loses no more than `C N^(1/4)` in the mean over `θ`**, for all `N` at once. `v = c + θ w`, `c` told, `|θ| ≤ 1`. -/
theorem agent_quarter (hw : w ⬝ᵥ D.Q⁻¹ *ᵥ w = 1) (hc : w ⬝ᵥ D.Q⁻¹ *ᵥ c = 0) (hY : 0 < Y) :
    ∃ C, ∀ N : ℕ, 0 < N → ∀ x : k → ℝ, ∫ θ in (-1 : ℝ)..1, toll (life D χ (wide D c w Y) Prod.snd (keep D χ c w Y) (c + θ • w)) (holds D c w) (fun n h => loss D Prod.snd (c + θ • w) n h (holds D c w n h)) N (fresh x) ≤ C * (N : ℝ) ^ (1 / 4 : ℝ) := by
  obtain ⟨K, K0, at'⟩ := agent_at (χ := χ) hR hB hQ hw hc hY
  refine ⟨4 + K * 12, fun N hN x => ?_⟩
  have N0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have N1 : (1 : ℝ) ≤ N := Nat.one_le_cast.2 hN
  set ρ := (N : ℝ) ^ (1 / 4 : ℝ) with hρ
  have ρ0 : 0 < ρ := Real.rpow_pos_of_pos N0 _
  have ρ1 : 1 ≤ ρ := Real.one_le_rpow N1 (by norm_num)
  obtain ⟨I, hI⟩ := pow_unbounded_of_one_lt (N : ℝ) (by norm_num : (1 : ℝ) < 16)
  have pt : ∀ θ ∈ Set.Icc (-1 : ℝ) 1, toll (life D χ (wide D c w Y) Prod.snd (keep D χ c w Y) (c + θ • w)) (holds D c w) (fun n h => loss D Prod.snd (c + θ • w) n h (holds D c w n h)) N (fresh x) ≤ 2 + K * ∑ j ∈ range (I + 2), owed N θ j := fun θ hθ => at' N I hN hI x θ (abs_le.2 hθ)
  have cg : ∀ j, Continuous fun θ => owed N θ j := fun j => by
    have h0 := cap_nn N j
    have h1 : Continuous fun θ : ℝ => 1 + cap N j * θ ^ 2 := by fun_prop
    have h2 : ∀ θ : ℝ, 1 + cap N j * θ ^ 2 ≠ 0 := fun θ => by positivity
    exact continuous_const.div h1 h2
  have cL : Continuous fun θ : ℝ => toll (life D χ (wide D c w Y) Prod.snd (keep D χ c w Y) (c + θ • w)) (holds D c w) (fun n h => loss D Prod.snd (c + θ • w) n h (holds D c w n h)) N (fresh x) :=
    toll_cont (V := fun θ : ℝ => c + θ • w) (by fun_prop) _ (e := fun θ n h => loss D Prod.snd (c + θ • w) n h (holds D c w n h)) (fun n h => by unfold loss Moves.best; fun_prop) _ _
  have cS : Continuous fun θ : ℝ => 2 + K * ∑ j ∈ range (I + 2), owed N θ j := by fun_prop
  refine (intervalIntegral.integral_mono_on (by norm_num) (cL.intervalIntegrable _ _) (cS.intervalIntegrable _ _) pt).trans ?_
  rw [intervalIntegral.integral_add (by simp) ((by fun_prop : Continuous fun θ : ℝ => K * ∑ j ∈ range (I + 2), owed N θ j).intervalIntegrable _ _), intervalIntegral.integral_const_mul, intervalIntegral.integral_finsetSum fun j _ => (cg j).intervalIntegrable _ _]
  have h1 : ∑ j ∈ range (I + 2), ∫ θ in (-1 : ℝ)..1, owed N θ j ≤ 4 * (3 * ρ) := by
    refine (sum_le_sum fun j _ => owed_area (N := N) j).trans ?_
    rw [← mul_sum]; simp only [cap_root]
    exact mul_le_mul_of_nonneg_left (rungs_all ρ0 _) (by norm_num)
  have h2 := mul_le_mul_of_nonneg_left h1 K0
  have h3 : ∫ _ in (-1 : ℝ)..1, (2 : ℝ) = 4 := by simp; norm_num
  rw [h3]; nlinarith
/-- **`N^(1/4)` it is, on both sides**, in one body and with one way of seeing the pay: the agent above is under `C N^(1/4)`, and none that acts on its record is under `c N^(1/4)`. (`free_quarter` has the second for any record.) -/
theorem quarter (hw : w ⬝ᵥ D.Q⁻¹ *ᵥ w = 1) (hc : w ⬝ᵥ D.Q⁻¹ *ᵥ c = 0) (hY : 0 < Y) (dead : χ.W *ᵥ w = 0) :
    (∃ C, ∀ N : ℕ, 0 < N → ∀ x, ∫ θ in (-1 : ℝ)..1, Lost D χ (wide D c w Y) Prod.snd (keep D χ c w Y) (holds D c w) N (fresh x) (c + θ • w) ≤ C * (N : ℝ) ^ (1 / 4 : ℝ)) ∧
      ∀ (σ : ℕ → Note × (k → ℝ) → k → ℝ) (N : ℕ) (h₀ : Note × (k → ℝ)), 0 < N → Y ^ 2 ≤ 16 * N →
        Y ^ (3 / 2 : ℝ) * (N : ℝ) ^ (1 / 4 : ℝ) / 132 ≤ ∫ θ in (-1 : ℝ)..1, Lost D χ (wide D c w Y) Prod.snd (keep D χ c w Y) σ N h₀ (c + θ • w) := by
  refine ⟨agent_quarter hR hB hQ hw hc hY, fun σ N h₀ hN long => ?_⟩
  have hG : ∀ z a, Y ≤ wide D c w Y z a := fun z a => by unfold wide; linarith [(by positivity : 0 ≤ 2 * (|z ⬝ᵥ c| + |z ⬝ᵥ w| + |z ⬝ᵥ D.Q *ᵥ z| / 2))]
  have cL : Continuous fun s : ℝ => Lost D χ (wide D c w Y) Prod.snd (keep D χ c w Y) σ N h₀ (c + s • w) :=
    toll_cont (V := fun s : ℝ => c + s • w) (by fun_prop) σ (e := fun s n h => loss D Prod.snd (c + s • w) n h (σ n h)) (fun n h => by unfold loss Moves.best; fun_prop) N h₀
  have e : (fun θ : ℝ => (Set.Icc (-1 : ℝ) 1).indicator (fun _ => (1 : ℝ)) θ * Lost D χ (wide D c w Y) Prod.snd (keep D χ c w Y) σ N h₀ (c + θ • w)) = (Set.Icc (-1 : ℝ) 1).indicator fun θ => Lost D χ (wide D c w Y) Prod.snd (keep D χ c w Y) σ N h₀ (c + θ • w) := by
    funext θ; by_cases h : θ ∈ Set.Icc (-1 : ℝ) 1 <;> simp [h]
  have h := free_quarter (b := Prod.snd) (nx := keep D χ c w Y) hR hB hQ hY hG hw hc dead σ N h₀ (ℓ := 1) (g₀ := 1) hN one_pos (by linarith) (g := (Set.Icc (-1 : ℝ) 1).indicator fun _ => 1) (fun θ => Set.indicator_nonneg (fun _ _ => zero_le_one) θ) zero_le_one
    (fun θ hθ => by rw [Set.indicator_of_mem (abs_le.1 hθ)]) (by rw [e, integrable_indicator_iff measurableSet_Icc]; exact cL.continuousOn.integrableOn_Icc)
  rw [e, integral_indicator measurableSet_Icc, integral_Icc_eq_integral_Ioc, ← intervalIntegral.integral_of_le (by norm_num), one_mul] at h
  exact h
end Agent
end Checks
end LinearFloor
end Bamdp

#print axioms Bamdp.LinearFloor.Checks.two_sides
#print axioms Bamdp.LinearFloor.Checks.felt_along
#print axioms Bamdp.LinearFloor.Checks.free_worst
#print axioms Bamdp.LinearFloor.Checks.free_quarter
#print axioms Bamdp.LinearFloor.Checks.stay_cost
#print axioms Bamdp.LinearFloor.Checks.way_bounded
#print axioms Bamdp.LinearFloor.Checks.round_all
#print axioms Bamdp.LinearFloor.Checks.round_root
#print axioms Bamdp.LinearFloor.Checks.round_quarter
#print axioms Bamdp.LinearFloor.Checks.agent_at
#print axioms Bamdp.LinearFloor.Checks.agent_log
#print axioms Bamdp.LinearFloor.Checks.agent_quarter
#print axioms Bamdp.LinearFloor.Checks.quarter
