import BamdpHeldPlan

/-!
# A policy moved a little at every act by its own critic

One record: the place, a memory, and a number for each act at each place. At EVERY act the memory is written, and to the numbers is added what the critic tells each act is worth, for the way in force and paid by the hope (pay and doubt, cut to the range). The act is drawn by weights `exp (η number)`. No plan, no phase, no count of changes; nothing is held still.

**The small step is for the critic's errors.** With an exact critic, and ways that all come to one place in common, any step does and the second line of `one_state` gives way to `log |A| / η` and a multiple of `R T`, once (`swift` in `review/untilwrong/UntilWrongSlow.lean`, `rise` in `BamdpOneVector.lean`). Without a common place the small step is what the proof here uses.

* `one_state`: moves known, `d` weights unknown, chance in the pay. Against ANY agent, on any record and told the world, with `J = d log (1 + N B / (d v))`, `J₂ = J / log 2`: loss at most
  `R J₂ + 2 √(v E N J₂) + 2 N ζ` (the doubt at its own acts),
  `+ R (1 + T) √(N (1/2 + T) log |A|)` (its ways are moved, not chosen),
  `+ 2 T (√B (Y + ζ) √(N J / v) + 3/2 √(E B) J)` (the hope moves under it, as it is written at every act),
  `+ 4 R T + 2 R`. The other need not keep to one way.
* `slow`, `filtered`: the same for any memory with a hope, and for a critic with errors.
* **What is asked of the ways** (`Settles`): each pay has under the way in force one mean and a lead of each place, and leads differ by `T` times what the pay spreads by at most. That is all the proof uses. Two ways to have it, each over many acts and not one:
  `Home`, `home_in`: from anywhere the way comes to some place within `m` acts by a chance `q`; `T = m / q`. Sure moves and rounds are let in (`road_settles`).
  `Mixes`: `m` acts take a part `q` off what any reading of the places spreads by; `T = m / q`. Many places by chance are let in.
  The place, `m` and `q` may be others for each way; only `T` is common.
* **What that shuts out** (`no_rest`): two places the way leaves by a chance `ε` at most have `1 ≤ 2 ε T`. One trap that every way falls into is let in, two aren't. By hand: nor two rooms the way seldom goes between, nor places that hold a clock or the whole past.
* **What a critic's error costs**: `δ`, in the worths, up to a number at each place, and the worst over all places and acts: `2 + T η κ` times its sum along the life (`κ` what the told worths spread by), so about twice, with no factor for time or changes. But an error `ε` over ONE act is `(1 + T) ε` in the worths (`one_act`). So time comes in there.
* **It can't be weakened to the places met** (`unmet`): the pay known, the critic exact where the agent stays, wrong at a far place that is met `1 + 4 / η` times at most in any number of acts. The loss is `N / 4 - 1`.

What it does not say.
* **`T` is asked of the ways the agent itself comes to have, all along its life**, and that isn't shown from the map, but where all ways settle. `HeldPlan.chancy_near` asks something else, of the body: from any place some way comes near any other within `τ` acts. Weights are never `0` but may be as small as `exp (-η N κ)`, so on a map where some way rests at two places `T` may have no useful bound.
* The numbers are moved at ALL places at every act, by a critic asked at all places. An agent as run moves its policy at places met only, or by one set of weights for all places; nothing here covers that, and `unmet` shows what is in the way. `one_state` takes the exact critic: the moves are known and the worths are solved anew at every act. That work, and the size of the table, aren't counted.
* The step is told `N`, `T`, `R` and `|A|`; the width `S B ζ Y N`; the hope is cut to a range that is told. These are put in by hand.
* The pay is linear in the keys up to `ζ`, and the moves are known. It draws its acts. Losses are in the mean. That the condition is needed for a small loss isn't shown.
* **Sizes**, over `R N`, best `v`, `S = B = Y = 1`, `R = 2`, `ζ = 0`, `d = 10`, `|A| = 10`. Trivial is `1`; the bound is below it from about `N = 3 · 10⁴` on for `T = 10`.

  | | `10⁴` | `10⁵` | `10⁶` | `10⁷` |
  |---|---|---|---|---|
  | `one_state`, `T = 10` | 1.4 | 0.56 | 0.21 | 0.08 |
  | `HeldPlan.chancy_near`, `τ = 10` | 1.1 | 0.49 | 0.20 | 0.08 |
  | `one_state`, `T = 30` | | 1.3 | 0.44 | 0.15 |
  | `one_state`, `T = 10`, `Y = 0.1` | 0.88 | 0.27 | 0.09 | 0.03 |
  | `chancy_near`, `Y = 0.1` | 0.42 | 0.11 | 0.03 | 0.01 |

  At `10⁵`, `T = 10`: doubt 0.34, the slow move 0.17, the hope moving 0.04. `T` and `τ` aren't the same number: `τ` is of the body, any two places near by some way, `T` of all ways in force. These are upper bounds and don't rank the agents.

Not new in kind: Even-Dar, Kakade, Mansour (2004; read in the conference text) have the weights and a loss of `8 τ² √(log |A| / N)` for each act and more, for a list of pays fixed beforehand and moves that mix at every single act. Here the pays come of the agent's own record, and what that costs is the third line. Policies moved so with an added hope are known too (Efroni et al. 2020, seen in a search summary only).
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace SlowActs
open Ladder LossyMemory Account HeldPlan

/-! ### Weights, moved a little -/

section Tilt
variable {A : Type*} [Fintype A] {p f q : A → ℝ} {κ r η : ℝ}

/-- Two readings that spread by `r` and `κ` go together by `r κ / 4` at most. -/
lemma cov_le (hp : ∀ a, 0 ≤ p a) (h1 : ∑ a, p a = 1) (hf : ∀ a b, f a - f b ≤ r) (hq : ∀ a b, q a - q b ≤ κ) :
    |∑ a, p a * (f a * q a) - (∑ a, p a * f a) * ∑ a, p a * q a| ≤ r * κ / 4 := by
  have hA : Nonempty A := by
    by_contra h; rw [not_nonempty_iff] at h; simp at h1
  have var : ∀ (g : A → ℝ) (s : ℝ), (∀ a b, g a - g b ≤ s) → ∑ a, p a * (g a - ∑ b, p b * g b) ^ 2 ≤ (s / 2) ^ 2 := fun g s hs => by
    obtain ⟨b, -, hb⟩ := exists_min_image univ g univ_nonempty
    set c := g b + s / 2
    set m := ∑ b, p b * g b
    have e : ∑ a, p a * (g a - c) ^ 2 = ∑ a, p a * (g a - m) ^ 2 + (m - c) ^ 2 := by
      have e1 : ∀ a, p a * (g a - c) ^ 2 = p a * (g a - m) ^ 2 + (2 * (m - c) * (p a * g a) - 2 * (m - c) * m * p a + (m - c) ^ 2 * p a) := fun a => by ring
      simp only [e1, sum_add_distrib, sum_sub_distrib, ← mul_sum, h1]
      simp only [m]; ring
    have h2 : ∑ a, p a * (g a - c) ^ 2 ≤ ∑ a, p a * (s / 2) ^ 2 := sum_le_sum fun a _ => by
      refine mul_le_mul_of_nonneg_left (sq_le_sq' ?_ ?_) (hp a)
      · have := hb a (mem_univ a); simp only [c]; linarith
      · have := hs a b; simp only [c]; linarith
    rw [← sum_mul, h1, one_mul] at h2
    have := sq_nonneg (m - c); linarith
  have hr : 0 ≤ r := by have := hf hA.some hA.some; linarith
  have hκ : 0 ≤ κ := by have := hq hA.some hA.some; linarith
  set mf := ∑ a, p a * f a with hmf
  set mq := ∑ a, p a * q a with hmq
  have e : ∑ a, p a * (f a * q a) - mf * mq = ∑ a, (√(p a) * (f a - mf)) * (√(p a) * (q a - mq)) := by
    have e1 : ∀ a, (√(p a) * (f a - mf)) * (√(p a) * (q a - mq)) = p a * (f a * q a) - mq * (p a * f a) - mf * (p a * q a) + mf * mq * p a := fun a => by
      rw [show (√(p a) * (f a - mf)) * (√(p a) * (q a - mq)) = (√(p a) * √(p a)) * ((f a - mf) * (q a - mq)) by ring, Real.mul_self_sqrt (hp a)]; ring
    simp only [e1, sum_add_distrib, sum_sub_distrib, ← mul_sum, h1, ← hmf, ← hmq]; ring
  have h2 := sum_mul_sq_le_sq_mul_sq univ (fun a => √(p a) * (f a - mf)) fun a => √(p a) * (q a - mq)
  rw [← e] at h2
  simp only [mul_pow, Real.sq_sqrt (hp _)] at h2
  have h3 := h2.trans (mul_le_mul (var f r hf) (var q κ hq) (sum_nonneg fun a _ => mul_nonneg (hp a) (sq_nonneg _)) (sq_nonneg _))
  rw [← mul_pow] at h3
  have h4 := abs_le_of_sq_le_sq h3 (by positivity)
  exact h4.trans (le_of_eq (by ring))

/-- `p` tilted along `q`. -/
noncomputable def tilt (p q : A → ℝ) (s : ℝ) (a : A) : ℝ := p a * Real.exp (s * q a) / ∑ b, p b * Real.exp (s * q b)

lemma mass_pos (hp : ∀ a, 0 ≤ p a) (h1 : ∑ a, p a = 1) (q : A → ℝ) (s : ℝ) : 0 < ∑ b, p b * Real.exp (s * q b) := by
  obtain ⟨a, -, ha⟩ : ∃ a ∈ univ, 0 < p a := by
    by_contra h; push Not at h
    have := sum_nonpos h; linarith
  exact sum_pos' (fun b _ => mul_nonneg (hp b) (Real.exp_pos _).le) ⟨a, mem_univ a, mul_pos ha (Real.exp_pos _)⟩

lemma tilt_nn (hp : ∀ a, 0 ≤ p a) (s : ℝ) (a : A) : 0 ≤ tilt p q s a :=
  div_nonneg (mul_nonneg (hp a) (Real.exp_pos _).le) (sum_nonneg fun b _ => mul_nonneg (hp b) (Real.exp_pos _).le)

lemma tilt_one (hp : ∀ a, 0 ≤ p a) (h1 : ∑ a, p a = 1) (s : ℝ) : ∑ a, tilt p q s a = 1 := by
  simp only [tilt, ← sum_div]; exact div_self (mass_pos hp h1 q s).ne'

lemma tilt_zero (h1 : ∑ a, p a = 1) (a : A) : tilt p q 0 a = p a := by simp [tilt, h1]

lemma tilt_deriv (hp : ∀ a, 0 ≤ p a) (h1 : ∑ a, p a = 1) (f q : A → ℝ) (s : ℝ) :
    HasDerivAt (fun s => ∑ a, tilt p q s a * f a) (∑ a, tilt p q s a * (f a * q a) - (∑ a, tilt p q s a * f a) * ∑ a, tilt p q s a * q a) s := by
  have hZ := (mass_pos hp h1 q s).ne'
  have e : ∀ (g : A → ℝ) s, ∑ a, tilt p q s a * g a = (∑ a, p a * Real.exp (s * q a) * g a) / ∑ b, p b * Real.exp (s * q b) := fun g s => by
    simp only [tilt, sum_div]; exact sum_congr rfl fun a _ => by ring
  have d : ∀ g : A → ℝ, HasDerivAt (fun s => ∑ a, p a * Real.exp (s * q a) * g a) (∑ a, p a * Real.exp (s * q a) * (g a * q a)) s := fun g => by
    refine HasDerivAt.fun_sum fun a _ => ?_
    have h2 : HasDerivAt (fun s => Real.exp (s * q a)) (Real.exp (s * q a) * q a) s := by simpa using ((hasDerivAt_id s).mul_const (q a)).exp
    exact ((h2.const_mul (p a)).mul_const (g a)).congr_deriv (by ring)
  have d1 := d fun _ => 1
  simp only [mul_one, one_mul] at d1
  have h3 := (d f).fun_div d1 hZ
  simp only [e]
  refine h3.congr_deriv ?_
  field_simp

/-- What a tilt changes in any reading. -/
lemma turn (hp : ∀ a, 0 ≤ p a) (h1 : ∑ a, p a = 1) (hf : ∀ a b, f a - f b ≤ r) (hq : ∀ a b, q a - q b ≤ κ) (hη : 0 ≤ η) :
    |∑ a, tilt p q η a * f a - ∑ a, p a * f a| ≤ r * κ / 4 * η := by
  have h := norm_image_sub_le_of_norm_deriv_le_segment' (f := fun s => ∑ a, tilt p q s a * f a) (a := 0) (b := η) (C := r * κ / 4) (fun s _ => (tilt_deriv hp h1 f q s).hasDerivWithinAt)
    (fun s _ => cov_le (tilt_nn hp s) (tilt_one hp h1 s) hf hq) η ⟨hη, le_rfl⟩
  simpa only [tilt_zero h1, Real.norm_eq_abs, sub_zero] using h

/-- Tilted along `q` they read more of `q`. -/
lemma turn_up (hp : ∀ a, 0 ≤ p a) (h1 : ∑ a, p a = 1) (hη : 0 ≤ η) : ∑ a, p a * q a ≤ ∑ a, tilt p q η a * q a := by
  have h : Monotone fun s => ∑ a, tilt p q s a * q a := monotone_of_hasDerivAt_nonneg (fun s => tilt_deriv hp h1 q q s) fun s => by
    have t0 := tilt_nn (q := q) hp s
    have t1 := tilt_one (q := q) hp h1 s
    set m := ∑ a, tilt p q s a * q a with hm
    have e : ∑ a, tilt p q s a * (q a * q a) - m * m = ∑ a, tilt p q s a * (q a - m) ^ 2 := by
      have e1 : ∀ a, tilt p q s a * (q a - m) ^ 2 = tilt p q s a * (q a * q a) - 2 * m * (tilt p q s a * q a) + m ^ 2 * tilt p q s a := fun a => by ring
      simp only [e1, sum_add_distrib, sum_sub_distrib, ← mul_sum, t1, ← hm]; ring
    rw [Pi.zero_apply, e]; exact sum_nonneg fun a _ => mul_nonneg (t0 a) (sq_nonneg _)
  simpa only [tilt_zero h1] using h hη

/-- Hoeffding's, for a reading that spreads by `κ`. -/
lemma mass_le (hp : ∀ a, 0 ≤ p a) (h1 : ∑ a, p a = 1) (hq : ∀ a b, q a - q b ≤ κ) (hη : 0 ≤ η) :
    Real.log (∑ a, p a * Real.exp (η * q a)) ≤ η * ∑ a, p a * q a + η ^ 2 * κ ^ 2 / 8 := by
  set m := ∑ a, p a * q a with hm
  have d : ∀ s, HasDerivAt (fun s => s * m + s ^ 2 * κ ^ 2 / 8 - Real.log (∑ a, p a * Real.exp (s * q a))) (m + s * κ ^ 2 / 4 - ∑ a, tilt p q s a * q a) s := fun s => by
    have h2 : HasDerivAt (fun s => ∑ a, p a * Real.exp (s * q a)) (∑ a, p a * (Real.exp (s * q a) * q a)) s :=
      HasDerivAt.fun_sum fun a _ => HasDerivAt.const_mul (p a) (by simpa using ((hasDerivAt_id s).mul_const (q a)).exp)
    have h3 := h2.log (mass_pos hp h1 q s).ne'
    have h4 : HasDerivAt (fun s : ℝ => s * m + s ^ 2 * κ ^ 2 / 8) (m + s * κ ^ 2 / 4) s := by
      have a1 := (hasDerivAt_id s).mul_const m
      have a2 := (((hasDerivAt_pow 2 s).mul_const (κ ^ 2)).div_const 8)
      exact (a1.add a2).congr_deriv (by push_cast; ring)
    refine (h4.sub h3).congr_deriv ?_
    simp only [tilt, sum_div]; congr 1; exact sum_congr rfl fun a _ => by ring
  have h := monotoneOn_of_deriv_nonneg (convex_Ici (0 : ℝ)) (fun s _ => (d s).continuousAt.continuousWithinAt) (fun s _ => (d s).differentiableAt.differentiableWithinAt) (fun s hs => by
    rw [interior_Ici] at hs
    have h2 := (abs_le.1 (turn hp h1 hq hq (le_of_lt hs))).2
    rw [(d s).deriv]; rw [← hm] at h2; nlinarith)
  have := h (Set.mem_Ici.2 le_rfl) (Set.mem_Ici.2 hη) hη
  simp only [zero_mul, Real.exp_zero, mul_one, h1, Real.log_one] at this
  norm_num at this; linarith
end Tilt

/-! ### Acts drawn -/

section Drawn
variable {H A O : Type*} [Fintype A] [Fintype O]

/-- The life of one who draws its act by weights. -/
def drawn (L : Life H A O) (π : H → A → ℝ) (h0 : ∀ h a, 0 ≤ π h a) (h1 : ∀ h, ∑ a, π h a = 1) : Life H Unit (A × O) where
  p h _ z := π h z.1 * L.p h z.1 z.2
  next h _ z := L.next h z.1 z.2
  pay h _ z := L.pay h z.1 z.2
  nn _ _ _ := mul_nonneg (h0 _ _) (L.nn _ _ _)
  one h _ := by rw [Fintype.sum_prod_type]; simp only [← mul_sum, L.one, mul_one, h1]

lemma drawn_some {L : Life H A O} {π : H → A → ℝ} {h0 h1} {N : ℕ} {x : H} {n h} (hh : Some (drawn L π h0 h1) N x n h) : Some L N x n h := by
  induction hh with
  | start => exact .start
  | next _ _ hp ih => exact ih.next trivial (pos_of_mul_pos_right hp (h0 _ _))
end Drawn

/-! ### Coming home -/

section Push
variable {G A X : Type*} [Fintype X] [Fintype A] (Q : Map G A X)

/-- What `f` will be after an act. -/
def ahead (f : G → ℝ) (g : G) (a : A) : ℝ := ∑ x, Q.c g a x * f (Q.go g a x)

/-- And after an act drawn by a way. -/
def push (π : G → A → ℝ) (f : G → ℝ) (g : G) : ℝ := ∑ a, π g a * ahead Q f g a

/-- Weights over acts at each place. -/
structure IsWay (π : G → A → ℝ) : Prop where
  nn : ∀ g a, 0 ≤ π g a
  one : ∀ g, ∑ a, π g a = 1

open Classical in
/-- `f`, but nought at home. -/
noncomputable def off (b : G) (f : G → ℝ) (g : G) : ℝ := if g = b then 0 else f g

/-- **The way comes home**: there is a place it comes to from any place in `T` acts at most, in the mean. `t` is the time, or anything above it. -/
def Home (π : G → A → ℝ) (T : ℝ) : Prop := ∃ (b : G) (t : G → ℝ), (∀ g, 0 ≤ t g ∧ t g ≤ T) ∧ ∀ g, 1 + push Q π (off b t) g ≤ t g

variable {Q} {π : G → A → ℝ} {T : ℝ}

lemma ahead_mono {f f' : G → ℝ} (h : ∀ g, f g ≤ f' g) (g a) : ahead Q f g a ≤ ahead Q f' g a := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (h _) (Q.nn _ _ _)
lemma ahead_add (f f' : G → ℝ) (g a) : ahead Q (fun g => f g + f' g) g a = ahead Q f g a + ahead Q f' g a := by simp only [ahead, mul_add, sum_add_distrib]
lemma ahead_mul (c : ℝ) (f : G → ℝ) (g a) : ahead Q (fun g => c * f g) g a = c * ahead Q f g a := by simp only [ahead, mul_sum]; exact sum_congr rfl fun _ _ => by ring
lemma ahead_const (c : ℝ) (g : G) (a : A) : ahead Q (fun _ => c) g a = c := by simp only [ahead, ← sum_mul, Q.one, one_mul]

lemma push_mono (hπ : IsWay π) {f f' : G → ℝ} (h : ∀ g, f g ≤ f' g) (g) : push Q π f g ≤ push Q π f' g := sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (ahead_mono h g a) (hπ.nn g a)
lemma push_add (f f' : G → ℝ) (g) : push Q π (fun g => f g + f' g) g = push Q π f g + push Q π f' g := by simp only [push, ahead_add, mul_add, sum_add_distrib]
lemma push_mul (c : ℝ) (f : G → ℝ) (g) : push Q π (fun g => c * f g) g = c * push Q π f g := by simp only [push, ahead_mul, mul_sum]; exact sum_congr rfl fun _ _ => by ring
lemma push_const (hπ : IsWay π) (c : ℝ) (g : G) : push Q π (fun _ => c) g = c := by simp only [push, ahead_const, ← sum_mul, hπ.one, one_mul]

lemma off_mono {b : G} {f f' : G → ℝ} (h : ∀ g, f g ≤ f' g) (g) : off b f g ≤ off b f' g := by unfold off; split_ifs; exacts [le_rfl, h g]
lemma off_mul (b : G) (c : ℝ) (f : G → ℝ) : off b (fun g => c * f g) = fun g => c * off b f g := by funext g; unfold off; split_ifs <;> simp
lemma off_add (b : G) (f f' : G → ℝ) : off b (fun g => f g + f' g) = fun g => off b f g + off b f' g := by funext g; unfold off; split_ifs <;> simp
lemma off_self {b : G} {f : G → ℝ} (h : f b = 0) : off b f = f := by funext g; unfold off; split_ifs with e; exacts [(e ▸ h).symm, rfl]

section Of
variable {b : G} {t : G → ℝ}

lemma time_one (hπ : IsWay π) (ht : ∀ g, 0 ≤ t g ∧ t g ≤ T) (hs : ∀ g, 1 + push Q π (off b t) g ≤ t g) (g : G) : 1 ≤ t g := by
  have : 0 ≤ push Q π (off b t) g := by
    rw [← push_const (Q := Q) hπ 0 g]; exact push_mono hπ (fun g => by unfold off; split_ifs; exacts [le_rfl, (ht g).1]) g
  linarith [hs g]

/-- An act takes a part `1 / T` off all that is held against the time to home. -/
lemma shrink (hT : 0 < T) (ht : ∀ g, 0 ≤ t g ∧ t g ≤ T) (hs : ∀ g, 1 + push Q π (off b t) g ≤ t g) (g : G) : push Q π (off b t) g ≤ (1 - 1 / T) * t g := by
  have h1 : t g / T ≤ 1 := div_le_one_of_le₀ (ht g).2 hT.le
  have := hs g
  rw [sub_mul, one_mul, one_div_mul_eq_div]; linarith

/-- What is no more than it will be, but for home, is nowhere above nought. -/
lemma quiet (hπ : IsWay π) (ht : ∀ g, 0 ≤ t g ∧ t g ≤ T) (hs : ∀ g, 1 + push Q π (off b t) g ≤ t g) {w : G → ℝ} {M : ℝ} (hM : ∀ g, w g ≤ M) (hw : ∀ g, w g ≤ push Q π (off b w) g) (g : G) : w g ≤ 0 := by
  have h1 := time_one hπ ht hs
  have hT1 : 1 ≤ T := (h1 g).trans (ht g).2
  have hT : 0 < T := by linarith
  have r0 : 0 ≤ 1 - 1 / T := sub_nonneg.2 (by rw [div_le_one hT]; exact hT1)
  have r1 : 1 - 1 / T < 1 := by have : 0 < 1 / T := by positivity
                                linarith
  have key : ∀ (n : ℕ) g, w g ≤ |M| * (1 - 1 / T) ^ n * t g := fun n => by
    induction n with
    | zero => intro g; rw [pow_zero, mul_one]; exact (hM g).trans ((le_abs_self M).trans (le_mul_of_one_le_right (abs_nonneg _) (h1 g)))
    | succ n ih =>
      intro g
      refine (hw g).trans ((push_mono hπ (off_mono ih) g).trans ?_)
      rw [off_mul, push_mul, pow_succ, ← mul_assoc, mul_assoc _ (1 - 1 / T)]
      exact mul_le_mul_of_nonneg_left (shrink hT ht hs g) (mul_nonneg (abs_nonneg _) (pow_nonneg r0 _))
  have lim : Filter.Tendsto (fun n : ℕ => |M| * (1 - 1 / T) ^ n * t g) Filter.atTop (nhds 0) := by
    simpa using ((tendsto_pow_atTop_nhds_zero_of_lt_one r0 r1).const_mul |M|).mul_const (t g)
  exact ge_of_tendsto' lim fun n => key n g

/-- What `f` adds up to until home. -/
lemma until_home (hπ : IsWay π) (ht : ∀ g, 0 ≤ t g ∧ t g ≤ T) (hs : ∀ g, 1 + push Q π (off b t) g ≤ t g) {f : G → ℝ} {K : ℝ} (hf : ∀ g, |f g| ≤ K) :
    ∃ S : G → ℝ, (∀ g, S g = f g + push Q π (off b S) g) ∧ ∀ g, |S g| ≤ K * T := by
  have h1 := time_one hπ ht hs
  have hT1 : 1 ≤ T := (h1 b).trans (ht b).2
  have hT : 0 < T := by linarith
  have hK : 0 ≤ K := (abs_nonneg _).trans (hf b)
  set r := 1 - 1 / T with hr
  have r0 : 0 ≤ r := sub_nonneg.2 (by rw [div_le_one hT]; exact hT1)
  have r1 : r < 1 := by have : 0 < 1 / T := by positivity
                        linarith
  let s : ℕ → G → ℝ := fun n => Nat.rec (fun _ => 0) (fun _ S g => f g + push Q π (off b S) g) n
  have s1 : ∀ n g, s (n + 1) g = f g + push Q π (off b (s n)) g := fun _ _ => rfl
  have step : ∀ (n : ℕ) g, |s (n + 1) g - s n g| ≤ K * r ^ n * t g := fun n => by
    induction n with
    | zero =>
      intro g
      have : push Q π (off b (s 0)) g = 0 := by
        have e : off b (s 0) = fun _ => 0 := by funext g; unfold off; split_ifs <;> rfl
        rw [e, push_const hπ]
      rw [s1, this, show s 0 g = 0 from rfl, pow_zero, mul_one, add_zero, sub_zero]
      exact (hf g).trans (le_mul_of_one_le_right hK (h1 g))
    | succ n ih =>
      intro g
      have up : ∀ g, off b (s (n + 1)) g ≤ off b (s n) g + K * r ^ n * off b t g := fun g => by
        unfold off; split_ifs
        · simp
        · linarith [(abs_le.1 (ih g)).2]
      have dn : ∀ g, off b (s n) g ≤ off b (s (n + 1)) g + K * r ^ n * off b t g := fun g => by
        unfold off; split_ifs
        · simp
        · linarith [(abs_le.1 (ih g)).1]
      have h2 := push_mono (Q := Q) hπ up g
      have h3 := push_mono (Q := Q) hπ dn g
      rw [push_add, push_mul] at h2 h3
      have h4 := mul_le_mul_of_nonneg_left (shrink hT ht hs g) (by positivity : 0 ≤ K * r ^ n)
      rw [s1 (n + 1), s1 n, pow_succ, abs_le]
      constructor <;> linarith
  have cau : ∀ g, CauchySeq fun n => s n g := fun g => cauchySeq_of_le_geometric r (K * t g) r1 fun n => by
    rw [dist_comm, Real.dist_eq]; exact (step n g).trans (le_of_eq (by ring))
  choose S hS using fun g => cauchySeq_tendsto_of_complete (cau g)
  have e : ∀ g, S g = f g + push Q π (off b S) g := fun g => by
    refine tendsto_nhds_unique ((Filter.tendsto_add_atTop_iff_nat 1).2 (hS g)) ?_
    simp only [s1]
    refine Filter.Tendsto.const_add _ ?_
    refine tendsto_finsetSum _ fun a _ => Filter.Tendsto.const_mul _ (tendsto_finsetSum _ fun x _ => Filter.Tendsto.const_mul _ ?_)
    unfold off; split_ifs
    · exact tendsto_const_nhds
    · exact hS _
  have big : ∀ n g, |s n g| ≤ K * t g := fun n => by
    induction n with
    | zero => intro g; rw [show s 0 g = 0 from rfl, abs_zero]; exact mul_nonneg hK (ht g).1
    | succ n ih =>
      intro g
      have up : ∀ g, off b (s n) g ≤ K * off b t g := fun g => by
        unfold off; split_ifs
        · simp
        · exact (abs_le.1 (ih g)).2
      have dn : ∀ g, -K * off b t g ≤ off b (s n) g := fun g => by
        unfold off; split_ifs
        · simp
        · linarith [(abs_le.1 (ih g)).1]
      have h2 := push_mono (Q := Q) hπ up g
      have h3 := push_mono (Q := Q) hπ dn g
      rw [push_mul] at h2 h3
      have h4 := mul_le_mul_of_nonneg_left (hs g) hK
      have := abs_le.1 (hf g)
      rw [s1, abs_le]
      constructor <;> linarith
  refine ⟨S, e, fun g => ?_⟩
  exact le_of_tendsto' (hS g).abs fun n => (big n g).trans (mul_le_mul_of_nonneg_left (ht g).2 hK)
end Of

/-- **What a pay leaves uneven**: a way that comes home has, for each pay, one mean `c` and a lead `h` of each place, and leads differ by `T` times what the pay spreads by. -/
lemma even (hπ : IsWay π) (hH : Home Q π T) {e h : G → ℝ} {c lo s M : ℝ} (hM : ∀ g, |h g| ≤ M) (h1 : ∀ g, h g + c = e g + push Q π h g) (hlo : ∀ g, lo ≤ e g) (hhi : ∀ g, e g ≤ lo + s) (g g' : G) : h g - h g' ≤ s * T := by
  obtain ⟨b, t, ht, hs⟩ := hH
  set k : G → ℝ := fun g => h g - h b with hk
  have kb : k b = 0 := sub_self _
  have k1 : ∀ g, k g + c = e g + push Q π k g := fun g => by
    have : push Q π k g = push Q π h g - h b := by
      have e1 := push_add (Q := Q) (π := π) h (fun _ => -h b) g
      rw [push_const hπ] at e1; simpa only [hk, sub_eq_add_neg] using e1
    rw [this]; linarith [h1 g]
  have kM : ∀ g, |k g| ≤ 2 * M := fun g => (abs_sub _ _).trans (by linarith [hM g, hM b])
  have T0 : ∀ g, 0 ≤ T := fun g => (ht g).1.trans (ht g).2
  have hhi' : c ≤ lo + s := by
    by_contra hc; push Not at hc
    have h2 : ∀ g, k g ≤ 0 := quiet hπ ht hs (fun g => (abs_le.1 (kM g)).2) fun g => by rw [off_self kb]; linarith [k1 g, hhi g]
    have h3 := push_mono (Q := Q) hπ h2 b
    rw [push_const hπ] at h3
    linarith [k1 b, hhi b]
  have hlo' : lo ≤ c := by
    by_contra hc; push Not at hc
    have h2 : ∀ g, -1 * k g ≤ 0 := quiet hπ ht hs (M := 2 * M) (fun g => by linarith [(abs_le.1 (kM g)).1]) fun g => by rw [off_mul, off_self kb, push_mul]; linarith [k1 g, hlo g]
    have h3 := push_mono (Q := Q) hπ h2 b
    rw [push_mul, push_const hπ] at h3
    linarith [k1 b, hlo b]
  have up : ∀ g, k g ≤ (lo + s - c) * t g := fun g => by
    have := quiet hπ ht hs (w := fun g => k g + -(lo + s - c) * t g) (M := 2 * M) (fun g => by
      have := mul_nonneg (sub_nonneg.2 hhi') (ht g).1; linarith [(abs_le.1 (kM g)).2]) (fun g => by
        rw [off_add, off_self kb, off_mul, push_add, push_mul]
        have := mul_le_mul_of_nonneg_left (hs g) (sub_nonneg.2 hhi'); linarith [k1 g, hhi g]) g
    linarith
  have dn : ∀ g, -(c - lo) * t g ≤ k g := fun g => by
    have := quiet hπ ht hs (w := fun g => -1 * k g + -(c - lo) * t g) (M := 2 * M) (fun g => by
      have := mul_nonneg (sub_nonneg.2 hlo') (ht g).1; linarith [(abs_le.1 (kM g)).1]) (fun g => by
        rw [off_add, off_mul, off_self kb, off_mul, push_add, push_mul, push_mul]
        have := mul_le_mul_of_nonneg_left (hs g) (sub_nonneg.2 hlo'); linarith [k1 g, hlo g]) g
    linarith
  have a1 := mul_le_mul_of_nonneg_left (ht g).2 (sub_nonneg.2 hhi')
  have a2 := mul_le_mul_of_nonneg_left (ht g').2 (sub_nonneg.2 hlo')
  have : h g - h g' = k g - k g' := by simp only [hk]; ring
  rw [this]; linarith [up g, dn g']

/-- And there is such a mean and such a lead, for any pay that is bounded. -/
lemma even_ex (hπ : IsWay π) (hH : Home Q π T) {e : G → ℝ} {K : ℝ} (he : ∀ g, |e g| ≤ K) (g₀ : G) : ∃ h : G → ℝ, (∃ M, ∀ g, |h g| ≤ M) ∧ h g₀ = 0 ∧ ∃ c, ∀ g, h g + c = e g + push Q π h g := by
  obtain ⟨b, t, ht, hs⟩ := hH
  obtain ⟨S, S1, S2⟩ := until_home hπ ht hs he
  obtain ⟨I, I1, I2⟩ := until_home hπ ht hs (f := fun _ => 1) (K := 1) fun _ => by simp
  have hIb : 0 < I b := by
    have h2 : ∀ g, -1 * I g ≤ 0 := quiet hπ ht hs (M := 1 * T) (fun g => by linarith [(abs_le.1 (I2 g)).1]) fun g => by rw [off_mul, push_mul]; linarith [I1 g]
    have h3 := push_mono (Q := Q) hπ (off_mono (b := b) (f := fun _ => 0) (f' := I) fun g => by linarith [h2 g]) b
    have e1 : off b (fun _ => (0 : ℝ)) = fun _ => 0 := by funext g; unfold off; split_ifs <;> rfl
    rw [e1, push_const hπ] at h3; linarith [I1 b]
  set c := S b / I b with hc
  set k : G → ℝ := fun g => S g + -c * I g with hk
  have kb : k b = 0 := by simp only [hk, hc]; field_simp; ring
  have k1 : ∀ g, k g + c = e g + push Q π k g := fun g => by
    have h2 : push Q π k g = push Q π (off b S) g + -c * push Q π (off b I) g := by
      rw [← push_mul, ← push_add, ← off_self kb, off_add, off_mul]
    rw [h2]; simp only [hk]; linarith [S1 g, congrArg (c * ·) (I1 g)]
  refine ⟨fun g => k g - k g₀, ⟨2 * (K * T + |c| * (1 * T)), fun g => ?_⟩, sub_self _, c, fun g => ?_⟩
  · have b1 : ∀ g, |k g| ≤ K * T + |c| * (1 * T) := fun g => (abs_add_le _ _).trans (add_le_add (S2 g) (by rw [abs_mul, abs_neg]; exact mul_le_mul_of_nonneg_left (I2 g) (abs_nonneg _)))
    exact (abs_sub _ _).trans (by linarith [b1 g, b1 g₀])
  · have e1 := push_add (Q := Q) (π := π) k (fun _ => -k g₀) g
    rw [push_const hπ] at e1
    simp only [← sub_eq_add_neg] at e1
    rw [e1]; linarith [k1 g]
/-- **What is asked of a way**: every pay has under it one mean and a lead of each place, and leads differ by at most `T` times what the pay spreads by. -/
structure Settles (Q : Map G A X) (π : G → A → ℝ) (T : ℝ) : Prop where
  lead : ∀ {e : G → ℝ} {K : ℝ}, (∀ g, |e g| ≤ K) → ∀ g₀, ∃ h : G → ℝ, (∃ M, ∀ g, |h g| ≤ M) ∧ h g₀ = 0 ∧ ∃ c, ∀ g, h g + c = e g + push Q π h g
  even : ∀ {e h : G → ℝ} {c lo s M : ℝ}, (∀ g, |h g| ≤ M) → (∀ g, h g + c = e g + push Q π h g) → (∀ g, lo ≤ e g) → (∀ g, e g ≤ lo + s) → ∀ g g', h g - h g' ≤ s * T

/-- A way that comes home settles. -/
theorem Home.settles (hπ : IsWay π) (hH : Home Q π T) : Settles Q π T := ⟨fun he g₀ => even_ex hπ hH he g₀, fun hM h1 hlo hhi => even hπ hH hM h1 hlo hhi⟩

lemma Settles.nonneg (hS : Settles Q π T) (g : G) : 0 ≤ T := by
  obtain ⟨h, ⟨M, h1⟩, -, c, h3⟩ := hS.lead (e := fun _ => 0) (K := 0) (fun _ => by simp) g
  have := hS.even (lo := 0) (s := 1) h1 h3 (fun _ => le_rfl) (fun _ => by norm_num) g g
  linarith

/-- `n` acts of the way. -/
def pushes (Q : Map G A X) (π : G → A → ℝ) (f : G → ℝ) : ℕ → G → ℝ
  | 0 => f
  | n + 1 => push Q π (pushes Q π f n)

lemma pushes_add (f : G → ℝ) (m : ℕ) : ∀ n, pushes Q π f (m + n) = pushes Q π (pushes Q π f m) n
  | 0 => rfl
  | n + 1 => by rw [← add_assoc, pushes, pushes_add f m n]; rfl

/-- **Mixing over `m` acts**: they take off a part `q` of what any reading of the places spreads by. No single act need. -/
def Mixes (Q : Map G A X) (π : G → A → ℝ) (m : ℕ) (q : ℝ) : Prop := ∀ (f : G → ℝ) (s : ℝ), (∀ g g', f g - f g' ≤ s) → ∀ g g', pushes Q π f m g - pushes Q π f m g' ≤ (1 - q) * s

lemma push_spread (hπ : IsWay π) {f : G → ℝ} {s : ℝ} (h : ∀ g g', f g - f g' ≤ s) (g g') : push Q π f g - push Q π f g' ≤ s := by
  have h1 : ∀ z, push Q π f g ≤ f z + s := fun z => by
    rw [← push_const (Q := Q) hπ (f z + s) g]; exact push_mono hπ (fun y => by linarith [h y z]) g
  have h2 := push_mono (Q := Q) hπ (f := fun _ => push Q π f g + -s) (f' := f) (fun z => by linarith [h1 z]) g'
  rw [push_const hπ] at h2; linarith

/-- **A way that mixes over `m` acts settles**, with `T = m / q`. -/
theorem Mixes.settles (hπ : IsWay π) {m : ℕ} {q : ℝ} (hm : 0 < m) (hq : 0 < q) (hq1 : q ≤ 1) (hX : Mixes Q π m q) : Settles Q π (m / q) where
  even {e h c lo s M} hM h1 hlo hhi g g' := by
    have p1 : ∀ n g, 0 ≤ s ∧ h g + n * c ≤ n * (lo + s) + pushes Q π h n g ∧ n * lo + pushes Q π h n g ≤ h g + n * c := by
      intro n
      induction n with
      | zero => intro g; simp only [Nat.cast_zero, zero_mul, pushes]; exact ⟨by linarith [hlo g, hhi g], by linarith, by linarith⟩
      | succ n ih =>
        intro g
        have a1 := push_mono (Q := Q) hπ (f := fun g => h g + n * c) (f' := fun g => pushes Q π h n g + n * (lo + s)) (fun g => by linarith [(ih g).2.1]) g
        have a2 := push_mono (Q := Q) hπ (f := fun g => pushes Q π h n g + n * lo) (f' := fun g => h g + n * c) (fun g => by linarith [(ih g).2.2]) g
        rw [push_add, push_add, push_const hπ, push_const hπ] at a1 a2
        simp only [pushes]; push_cast
        exact ⟨(ih g).1, by linarith [h1 g, hhi g], by linarith [h1 g, hlo g]⟩
    have : Nonempty G := ⟨g⟩
    have bd : BddAbove (Set.range fun z : G × G => h z.1 - h z.2) := ⟨2 * M, by rintro _ ⟨z, rfl⟩; linarith [(abs_le.1 (hM z.1)).2, (abs_le.1 (hM z.2)).1]⟩
    set D := ⨆ z : G × G, h z.1 - h z.2 with hD
    have d1 : ∀ g g', h g - h g' ≤ D := fun g g' => le_ciSup bd (g, g')
    have d2 : D ≤ m * s + (1 - q) * D := ciSup_le fun z => by
      have := hX h D d1 z.1 z.2; linarith [(p1 m z.1).2.1, (p1 m z.2).2.2]
    have d3 : D ≤ s * (m / q) := by rw [← mul_div_assoc, le_div_iff₀ hq]; linarith
    exact (d1 g g').trans d3
  lead {e K} he g₀ := by
    set u := pushes Q π e with hu
    set r : ℕ → ℝ := fun n => (1 - q) ^ (n / m) * (2 * K) with hr
    have K0 : 0 ≤ K := (abs_nonneg _).trans (he g₀)
    have hq0 : 0 ≤ 1 - q := by linarith
    have r0 : ∀ n, 0 ≤ r n := fun n => by simp only [hr]; positivity
    have r1 : ∀ n, r (m + n) = (1 - q) * r n := fun n => by simp only [hr]; rw [Nat.add_div_left _ hm, pow_succ]; ring
    have sp : ∀ n g g', u n g - u n g' ≤ r n := by
      have low : ∀ n g g', u n g - u n g' ≤ 2 * K := by
        intro n
        induction n with
        | zero => intro g g'; change e g - e g' ≤ _; linarith [(abs_le.1 (he g)).2, (abs_le.1 (he g')).1]
        | succ n ih => exact push_spread hπ ih
      intro n
      induction n using Nat.strong_induction_on with
      | _ n ih =>
        rcases lt_or_ge n m with h | h
        · simpa only [hr, Nat.div_eq_of_lt h, pow_zero, one_mul] using low n
        · obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le h
          intro g g'
          rw [r1, hu, add_comm m j, pushes_add]
          exact hX _ _ (ih j (by omega)) g g'
    have rs : Summable r := by
      refine summable_of_sum_range_le (c := m * (2 * K) / q) r0 fun n => ?_
      rw [le_div_iff₀ hq]
      have a1 : ∑ i ∈ range n, r i ≤ ∑ i ∈ range (m + n), r i := sum_le_sum_of_subset_of_nonneg (range_mono (by omega)) fun i _ _ => r0 i
      rw [sum_range_add] at a1
      have a2 : ∑ i ∈ range m, r i ≤ m * (2 * K) := by
        refine (sum_le_sum fun i hi => ?_).trans (by simp : ∑ _i ∈ range m, 2 * K ≤ m * (2 * K))
        simp only [hr, Nat.div_eq_of_lt (mem_range.1 hi), pow_zero, one_mul, le_refl]
      simp only [r1, ← mul_sum] at a1
      linarith
    have near : ∀ n g g', |u n g - u n g'| ≤ r n := fun n g g' => abs_le.2 ⟨by linarith [sp n g' g], sp n g g'⟩
    have sm : ∀ g g', Summable fun n => u n g - u n g' := fun g g' => Summable.of_norm_bounded rs (near · g g')
    have mv : ∀ n g, |u (n + 1) g - u n g₀| ≤ r n := fun n g => by
      have a1 := push_mono (Q := Q) hπ (f := u n) (f' := fun _ => u n g₀ + r n) (fun z => by linarith [sp n z g₀]) g
      have a2 := push_mono (Q := Q) hπ (f := fun _ => u n g₀ + -r n) (f' := u n) (fun z => by linarith [sp n g₀ z]) g
      rw [push_const hπ] at a1 a2
      exact abs_le.2 ⟨by change _ ≤ push Q π (u n) g - _; linarith, by change push Q π (u n) g - _ ≤ _; linarith⟩
    have smv : ∀ g, Summable fun n => u (n + 1) g - u n g₀ := fun g => Summable.of_norm_bounded rs (mv · g)
    set h : G → ℝ := fun g => ∑' n, (u n g - u n g₀) with hh
    refine ⟨h, ⟨∑' n, r n, fun g => ?_⟩, by simp [hh], ∑' n, (u (n + 1) g₀ - u n g₀) + e g₀, fun g => ?_⟩
    · exact tsum_of_norm_bounded (f := fun n => u n g - u n g₀) rs.hasSum (near · g g₀)
    · have e1 : push Q π h g = ∑' n, (u (n + 1) g - u n g₀) := by
        have e2 : ∀ n, u (n + 1) g - u n g₀ = ∑ a, ∑ x, π g a * (Q.c g a x * (u n (Q.go g a x) - u n g₀)) := fun n => by
          have := push_add (Q := Q) (π := π) (u n) (fun _ => -u n g₀) g
          rw [push_const hπ] at this
          change push Q π (u n) g - _ = _
          rw [sub_eq_add_neg, ← this]; simp only [push, ahead, mul_sum, sub_eq_add_neg]
        simp only [e2]
        rw [Summable.tsum_finsetSum fun a _ => summable_sum fun x _ => ((sm _ _).mul_left _).mul_left _]
        refine sum_congr rfl fun a _ => ?_
        rw [Summable.tsum_finsetSum fun x _ => ((sm _ _).mul_left _).mul_left _, ahead, mul_sum]
        exact sum_congr rfl fun x _ => by rw [tsum_mul_left, tsum_mul_left]
      have e3 : h g = e g - e g₀ + ∑' n, (u (n + 1) g - u (n + 1) g₀) := (sm g g₀).tsum_eq_zero_add
      have e4 : ∑' n, (u (n + 1) g - u (n + 1) g₀) + ∑' n, (u (n + 1) g₀ - u n g₀) = ∑' n, (u (n + 1) g - u n g₀) := by
        rw [← Summable.tsum_add ((summable_nat_add_iff 1).2 (sm g g₀)) (smv g₀)]
        exact tsum_congr fun n => by ring
      rw [e1, e3]; linarith
end Push

/-! ### The agent -/

section Soft
variable {A : Type*} [Fintype A] [Nonempty A] {η : ℝ}

/-- Weights by what was told so far. -/
noncomputable def soft (η : ℝ) (z : A → ℝ) (a : A) : ℝ := Real.exp (η * z a) / ∑ b, Real.exp (η * z b)
lemma soft_mass (z : A → ℝ) : 0 < ∑ b, Real.exp (η * z b) := sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty
lemma soft_pos (z : A → ℝ) (a) : 0 < soft η z a := div_pos (Real.exp_pos _) (soft_mass z)
lemma soft_one (z : A → ℝ) : ∑ a, soft η z a = 1 := by simp only [soft, ← sum_div]; exact div_self (soft_mass z).ne'

lemma soft_ratio (z q : A → ℝ) : ∑ b, soft η z b * Real.exp (η * q b) = (∑ b, Real.exp (η * (z b + q b))) / ∑ b, Real.exp (η * z b) := by
  rw [sum_div]; exact sum_congr rfl fun b _ => by rw [soft, mul_add, Real.exp_add]; ring

lemma soft_tilt (z q : A → ℝ) (a) : soft η (fun a => z a + q a) a = tilt (soft η z) q η a := by
  rw [tilt, soft_ratio, soft, soft, mul_add, Real.exp_add]
  have := (soft_mass (η := η) z).ne'
  have := (soft_mass (η := η) fun a => z a + q a).ne'
  field_simp

/-- The most that was told of any act, made smooth. -/
noncomputable def crest (η : ℝ) (z : A → ℝ) : ℝ := Real.log (∑ b, Real.exp (η * z b)) / η

lemma le_crest (hη : 0 < η) (z : A → ℝ) (a) : z a ≤ crest η z := by
  rw [crest, le_div_iff₀ hη, mul_comm, ← Real.log_exp (η * z a)]
  exact Real.log_le_log (Real.exp_pos _) (single_le_sum (f := fun b => Real.exp (η * z b)) (fun _ _ => (Real.exp_pos _).le) (mem_univ a))

lemma crest_zero : crest η (fun _ : A => 0) = Real.log (Fintype.card A) / η := by simp [crest]

lemma crest_step (hη : 0 < η) (z q : A → ℝ) {κ : ℝ} (hq : ∀ a b, q a - q b ≤ κ) : crest η (fun a => z a + q a) ≤ crest η z + ∑ a, soft η z a * q a + η * κ ^ 2 / 8 := by
  have h := mass_le (fun a => (soft_pos (η := η) z a).le) (soft_one z) hq hη.le
  rw [soft_ratio, Real.log_div (soft_mass fun a => z a + q a).ne' (soft_mass z).ne'] at h
  have h2 := div_le_div_of_nonneg_right h hη.le
  rw [sub_div] at h2
  have e : (η * ∑ a, soft η z a * q a + η ^ 2 * κ ^ 2 / 8) / η = ∑ a, soft η z a * q a + η * κ ^ 2 / 8 := by field_simp
  rw [e] at h2; simp only [crest]; linarith
end Soft

variable {G A X O M : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X}

/-- A record: the place, the memory, and for each place what was told of each act so far. -/
abbrev Rec (G A M : Type*) := G × M × (G → A → ℝ)

/-- The way in force. -/
noncomputable def force (η : ℝ) (θ : G → A → ℝ) (g : G) : A → ℝ := soft η (θ g)
lemma force_way (η : ℝ) (θ : G → A → ℝ) : IsWay (force η θ) := ⟨fun _ _ => (soft_pos _ _).le, fun _ => soft_one _⟩

/-- A critic: told a way and a pay, it tells what each act is worth. It has no world in its type. -/
abbrev Critic (G A : Type*) := (G → A → ℝ) → (G → A → ℝ) → G → A → ℝ

/-- The record that comes of an act: the memory is written, and what the critic tells of the way in force under the hope is added. At EVERY act; nothing is held. -/
noncomputable def acts (W : World Q O) (I : Mind G A M) (tell : Critic G A) (η : ℝ) : Life (Rec G A M) A O where
  p h := W.p h.1
  pay h := W.pay h.1
  next h a o := (W.come h.1 a o, I.write h.2.1 h.1 a (W.pay h.1 a o), fun g a => h.2.2 g a + tell (force η h.2.2) (I.hope h.2.1) g a)
  nn _ _ _ := W.nn _ _ _
  one _ _ := W.one _ _

/-- **The agent's life**: it draws its act by the way in force. -/
noncomputable def life (W : World Q O) (I : Mind G A M) (tell : Critic G A) (η : ℝ) : Life (Rec G A M) Unit (A × O) :=
  drawn (acts W I tell η) (fun h => force η h.2.2 h.1) (fun _ _ => (soft_pos _ _).le) (fun _ => soft_one _)

/-! ### What an act is worth under a way -/

open Classical in
/-- The lead of each place over `g₀`, for a way and a pay. -/
noncomputable def lead (Q : Map G A X) (g₀ : G) (π u : G → A → ℝ) : G → ℝ :=
  if H : ∃ h : G → ℝ, (∃ M, ∀ g, |h g| ≤ M) ∧ h g₀ = 0 ∧ ∃ c, ∀ g, h g + c = ∑ a, π g a * u g a + push Q π h g then H.choose else 0

/-- **The worth**: the pay, and the lead of the places it leads to. -/
noncomputable def worth (Q : Map G A X) (g₀ : G) (π u : G → A → ℝ) (g : G) (a : A) : ℝ := u g a + ahead Q (lead Q g₀ π u) g a

section Lead
variable {π u : G → A → ℝ} {T lo R : ℝ} {g₀ : G}

lemma mean_mem (hπ : IsWay π) (h1 : ∀ g a, lo ≤ u g a) (h2 : ∀ g a, u g a ≤ lo + R) (g) : lo ≤ ∑ a, π g a * u g a ∧ ∑ a, π g a * u g a ≤ lo + R := by
  have e : ∀ c : ℝ, ∑ a, π g a * c = c := fun c => by rw [← sum_mul, hπ.one, one_mul]
  exact ⟨by rw [← e lo]; exact sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (h1 g a) (hπ.nn g a), by rw [← e (lo + R)]; exact sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (h2 g a) (hπ.nn g a)⟩

lemma lead_spec (hπ : IsWay π) (hH : Settles Q π T) (h1 : ∀ g a, lo ≤ u g a) (h2 : ∀ g a, u g a ≤ lo + R) :
    (∃ M, ∀ g, |lead Q g₀ π u g| ≤ M) ∧ lead Q g₀ π u g₀ = 0 ∧ (∃ c, ∀ g, lead Q g₀ π u g + c = ∑ a, π g a * u g a + push Q π (lead Q g₀ π u) g) ∧ ∀ g g', lead Q g₀ π u g - lead Q g₀ π u g' ≤ R * T := by
  have H := hH.lead (e := fun g => ∑ a, π g a * u g a) (K := max |lo| |lo + R|) (fun g => by
    have := mean_mem hπ h1 h2 g; exact abs_le_max_abs_abs this.1 this.2) g₀
  have e : lead Q g₀ π u = H.choose := by simp only [lead]; exact dite_eq_left H
  have h3 := H.choose_spec
  rw [← e] at h3
  obtain ⟨⟨M, a1⟩, a2, c, a3⟩ := h3
  exact ⟨⟨M, a1⟩, a2, ⟨c, a3⟩, hH.even a1 a3 (fun g => (mean_mem hπ h1 h2 g).1) fun g => (mean_mem hπ h1 h2 g).2⟩

/-- A small turn of the way and a small change of the pay move no lead by much. -/
lemma lead_moves {π' u' : G → A → ℝ} (hπ : IsWay π) (hπ' : IsWay π') (hH : Settles Q π T) (hH' : Settles Q π' T) (h1 : ∀ g a, lo ≤ u g a) (h2 : ∀ g a, u g a ≤ lo + R) (h1' : ∀ g a, lo ≤ u' g a) (h2' : ∀ g a, u' g a ≤ lo + R)
    {s d d' : ℝ} (hs : ∀ g a, |u' g a - u g a| ≤ s) (hd : ∀ g, -d ≤ ∑ a, (π g a - π' g a) * worth Q g₀ π u g a) (hd' : ∀ g, ∑ a, (π g a - π' g a) * worth Q g₀ π u g a ≤ d') (g : G) :
    lead Q g₀ π u g ≤ lead Q g₀ π' u' g + (2 * s + d + d') * T := by
  obtain ⟨⟨M, a1⟩, a2, ⟨c, a3⟩, -⟩ := lead_spec (g₀ := g₀) hπ hH h1 h2
  obtain ⟨⟨M', b1⟩, b2, ⟨c', b3⟩, -⟩ := lead_spec (g₀ := g₀) hπ' hH' h1' h2'
  set h := lead Q g₀ π u
  set h' := lead Q g₀ π' u'
  have h3 := hH'.even (h := fun g => h g + -1 * h' g) (c := c - c') (e := fun g => ∑ a, π' g a * (u g a - u' g a) + ∑ a, (π g a - π' g a) * worth Q g₀ π u g a) (lo := -s - d) (s := 2 * s + d + d') (M := M + M')
    (fun g => (abs_add_le _ _).trans (add_le_add (a1 g) (by rw [abs_mul, abs_neg, abs_one, one_mul]; exact b1 g)))
    (fun g => by
      have e1 : ∑ a, (π g a - π' g a) * worth Q g₀ π u g a = (∑ a, π g a * u g a + push Q π h g) - (∑ a, π' g a * u g a + push Q π' h g) := by
        simp only [push, worth, ← sum_add_distrib, ← sum_sub_distrib]; exact sum_congr rfl fun a _ => by ring
      have e2 : ∑ a, π' g a * (u g a - u' g a) = ∑ a, π' g a * u g a - ∑ a, π' g a * u' g a := by rw [← sum_sub_distrib]; exact sum_congr rfl fun a _ => by ring
      rw [push_add, push_mul, e1, e2]; linarith [a3 g, b3 g])
    (fun g => by
      have := (mean_mem hπ' (u := fun g a => u g a - u' g a) (lo := -s) (R := 2 * s) (fun g a => by have := (abs_le.1 (hs g a)).2; linarith) (fun g a => by have := (abs_le.1 (hs g a)).1; linarith) g).1
      linarith [hd g])
    (fun g => by
      have := (mean_mem hπ' (u := fun g a => u g a - u' g a) (lo := -s) (R := 2 * s) (fun g a => by have := (abs_le.1 (hs g a)).2; linarith) (fun g a => by have := (abs_le.1 (hs g a)).1; linarith) g).2
      linarith [hd' g]) g g₀
  simp only [a2, b2] at h3; linarith
end Lead

/-! ### The other's life, as a measure of places and acts -/

section Other
variable {W : World Q O} {H : Type*} {L : Life H A O} {b : H → G} {σ : ℕ → H → A}

/-- What a reading of places and acts comes to over the other's life. -/
noncomputable def sums (L : Life H A O) (b : H → G) (σ : ℕ → H → A) (N : ℕ) (x : H) (F : G → A → ℝ) : ℝ := toll L σ (fun n y => F (b y) (σ n y)) N x

lemma sums_pay (C : Over W L b) : ∀ N x, sums L b σ N x W.r = earn L σ N x
  | 0, _ => rfl
  | N + 1, x => by
    have := sums_pay C N
    simp only [sums] at this
    simp only [sums, toll, earn, this, mul_add, sum_add_distrib]
    congr 1; simp only [World.r, C.p, C.pay]

lemma sums_mono {N x} {F F' : G → A → ℝ} (h : ∀ g a, F g a ≤ F' g a) : sums L b σ N x F ≤ sums L b σ N x F' := toll_le (N := N) (h₀ := x) (fun _ _ _ => h _ _) N x .start
lemma sums_add {N x} (F F' : G → A → ℝ) : sums L b σ N x (fun g a => F g a + F' g a) = sums L b σ N x F + sums L b σ N x F' := toll_add _ _
lemma sums_mul {N x} (c : ℝ) (F : G → A → ℝ) : sums L b σ N x (fun g a => c * F g a) = c * sums L b σ N x F := toll_mul c _ _
lemma sums_const {N x} (c : ℝ) : sums L b σ N x (fun _ _ => c) = N * c := toll_const c _ _

/-- The leads it passes through cancel, all but the last. -/
lemma sums_lead (C : Over W L b) {f : G → ℝ} {l : ℝ} (hl : ∀ g, l ≤ f g) : ∀ N x, sums L b σ N x (fun g a => f g + -1 * ahead Q f g a) ≤ f (b x) - l
  | 0, x => by simp only [sums, toll]; linarith [hl (b x)]
  | N + 1, x => by
    have h2 : ∑ o, L.p x (σ N x) o * sums L b σ N (L.next x (σ N x) o) (fun g a => f g + -1 * ahead Q f g a) ≤ ∑ o, L.p x (σ N x) o * (f (W.come (b x) (σ N x) o) + -l) := sum_le_sum fun o _ => by
      refine mul_le_mul_of_nonneg_left ?_ (L.nn _ _ _)
      have := sums_lead C hl N (L.next x (σ N x) o); rw [C.come] at this; linarith
    simp only [mul_add, sum_add_distrib, one_mean] at h2
    simp only [C.p] at h2
    rw [W.moves] at h2
    have e : sums L b σ (N + 1) x (fun g a => f g + -1 * ahead Q f g a) = (f (b x) + -1 * ahead Q f (b x) (σ N x)) + ∑ o, L.p x (σ N x) o * sums L b σ N (L.next x (σ N x) o) (fun g a => f g + -1 * ahead Q f g a) := rfl
    rw [e]; simp only [C.p]
    have : ahead Q f (b x) (σ N x) = ∑ y, Q.c (b x) (σ N x) y * f (Q.go (b x) (σ N x) y) := rfl
    linarith
end Other

/-- A turn along what was told, read by the worth it was told of. -/
lemma turn_worth {p tell q : A → ℝ} {κ δ η b : ℝ} (hp : ∀ a, 0 ≤ p a) (h1 : ∑ a, p a = 1) (hη : 0 ≤ η) (hκ : ∀ a a', tell a - tell a' ≤ κ) (hδ : ∀ a, |tell a - q a - b| ≤ δ) :
    -(η * κ ^ 2 / 4 + η * κ * δ / 2) ≤ ∑ a, (p a - tilt p tell η a) * q a ∧ ∑ a, (p a - tilt p tell η a) * q a ≤ η * κ * δ / 2 := by
  have a1 := abs_le.1 (turn hp h1 hκ hκ hη)
  have a2 := turn_up (q := tell) hp h1 hη
  have a3 := abs_le.1 (turn (f := fun a => tell a - q a - b) (r := 2 * δ) hp h1 (fun a a' => by linarith [(abs_le.1 (hδ a)).2, (abs_le.1 (hδ a')).1]) hκ hη)
  have e1 : ∀ w : A → ℝ, ∑ a, w a * (tell a - q a - b) = ∑ a, w a * tell a - ∑ a, w a * q a - (∑ a, w a) * b := fun w => by
    rw [sum_mul, ← sum_sub_distrib, ← sum_sub_distrib]; exact sum_congr rfl fun a _ => by ring
  have e : ∑ a, (p a - tilt p tell η a) * q a = ∑ a, p a * q a - ∑ a, tilt p tell η a * q a := by rw [← sum_sub_distrib]; exact sum_congr rfl fun a _ => by ring
  rw [e1, e1, h1, tilt_one hp h1] at a3
  rw [e]; constructor <;> linarith [a1.1, a1.2, a3.1, a3.2]

section Slow
variable {W : World Q O} {I : Mind G A M} {tell : Critic G A} {η T κ lo R : ℝ} {N : ℕ} {g₀ : G} {μ₀ : M} {ex low stir δ : ℕ → Rec G A M → ℝ}

lemma next_told (h : Rec G A M) (a : A) (o : O) : ((life W I tell η).next h () (a, o)).2.2 = fun g a => h.2.2 g a + tell (force η h.2.2) (I.hope h.2.1) g a := rfl
lemma next_place (h : Rec G A M) (a : A) (o : O) : ((life W I tell η).next h () (a, o)).1 = W.come h.1 a o := rfl
lemma next_mem (h : Rec G A M) (a : A) (o : O) : ((life W I tell η).next h () (a, o)).2.1 = I.write h.2.1 h.1 a (W.pay h.1 a o) := rfl

theorem slow (hη : 0 < η) (hN : 0 < N) (hT0 : 0 ≤ T)
    (hH : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) n h → Settles Q (force η h.2.2) T)
    (hlo : ∀ μ g a, lo ≤ I.hope μ g a) (hhi : ∀ μ g a, I.hope μ g a ≤ lo + R)
    (hκ : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g a a', tell (force η h.2.2) (I.hope h.2.1) g a - tell (force η h.2.2) (I.hope h.2.1) g a' ≤ κ)
    (hδ : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g, ∃ b, ∀ a, |tell (force η h.2.2) (I.hope h.2.1) g a - worth Q g₀ (force η h.2.2) (I.hope h.2.1) g a - b| ≤ δ n h)
    (hlow : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g a, W.r g a ≤ I.hope h.2.1 g a + low n h)
    (hex : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∑ a, force η h.2.2 h.1 a * (I.hope h.2.1 h.1 a - W.r h.1 a) ≤ ex n h)
    {s : ℕ → Rec G A M → A → ℝ} (hs : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ a o, 0 < W.p h.1 a o → ∀ g a', |I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a' - I.hope h.2.1 g a'| ≤ s n h a)
    (hstir : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∑ a, force η h.2.2 h.1 a * s n h a ≤ stir n h)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (life W I tell η) (fun _ _ => ()) N (g₀, μ₀, 0) ≤
      toll (life W I tell η) (fun _ _ => ()) (fun n h => ex n h + low n h + 2 * T * stir n h + (2 + T * η * κ) * δ n h) N (g₀, μ₀, 0) + (Real.log (Fintype.card A) / η + N * (η * κ ^ 2 * (1 / 8 + T / 4))) + 2 * (R * T) := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  set l := life W I tell η with hl
  set cost := fun n h => ex n h + low n h + 2 * T * stir n h + (2 + T * η * κ) * δ n h with hcost
  set K := earn L σ N x₀ / N with hK
  set c := η * κ ^ 2 * (1 / 8 + T / 4) with hc
  -- how far what was told of the other's acts is below the crest
  set Ψ : (G → A → ℝ) → ℝ := fun θ => sums L b σ N x₀ (fun g a => crest η (θ g) + -1 * θ g a) / N with hΨ
  have Ψ0 : ∀ θ, 0 ≤ Ψ θ := fun θ => by
    have h1 := sums_mono (L := L) (b := b) (σ := σ) (N := N) (x := x₀) (F := fun _ _ => 0) (F' := fun g a => crest η (θ g) + -1 * θ g a) fun g a => by linarith [le_crest hη (θ g) a]
    rw [sums_const, mul_zero] at h1; exact div_nonneg h1 hN'.le
  have key : ∀ n h, Some l N (g₀, μ₀, 0) n h → n * K - earn l (fun _ _ => ()) n h ≤ Ψ h.2.2 - lead Q g₀ (force η h.2.2) (I.hope h.2.1) h.1 + toll l (fun _ _ => ()) cost n h + n * (c + R * T / N) + R * T := by
    intro n
    induction n with
    | zero =>
      intro h hh
      obtain ⟨-, a2, -, a4⟩ := lead_spec (g₀ := g₀) (force_way η h.2.2) (hH _ h hh) (hlo h.2.1) (hhi h.2.1)
      have := a4 h.1 g₀
      rw [a2] at this
      simp only [earn, toll]; have := Ψ0 h.2.2; push_cast; linarith
    | succ n ih =>
      intro h hh
      set π := force η h.2.2 with hπd
      set u := I.hope h.2.1 with hu
      set q := worth Q g₀ π u with hq
      set tl := tell π u with htl
      have hπ : IsWay π := force_way η h.2.2
      obtain ⟨-, a2, ⟨ρ, a3⟩, a4⟩ := lead_spec (g₀ := g₀) hπ (hH _ h hh) (hlo h.2.1) (hhi h.2.1)
      set f := lead Q g₀ π u with hf
      have mean : ∀ g, ∑ a, π g a * q g a = f g + ρ := fun g => by
        rw [a3]; simp only [push, ← sum_add_distrib, hq, worth]; exact sum_congr rfl fun a _ => by ring
      choose bb hb using hδ n h hh
      -- the other's pay, by the hope, by the worth, by what was told
      have h1 : ∀ g a, W.r g a ≤ (ρ + low n h + 2 * δ n h) + ((tl g a + -1 * ∑ a, π g a * tl g a) + (f g + -1 * ahead Q f g a)) := fun g a => by
        have b1 := hlow n h hh g a
        have b2 : ∑ a, π g a * tl g a ≤ ∑ a, π g a * q g a + bb g + δ n h := by
          have : ∀ a, π g a * tl g a ≤ π g a * q g a + π g a * (bb g + δ n h) := fun a => by
            rw [← mul_add]; exact mul_le_mul_of_nonneg_left (by linarith [(abs_le.1 (hb g a)).2]) (hπ.nn g a)
          have h2 := sum_le_sum fun a (_ : a ∈ univ) => this a
          rw [sum_add_distrib, ← sum_mul, hπ.one, one_mul] at h2; linarith
        have b3 := (abs_le.1 (hb g a)).1
        have b4 : q g a = u g a + ahead Q f g a := rfl
        rw [mean] at b2
        linarith
      have h2 : K ≤ ρ + low n h + 2 * δ n h + (sums L b σ N x₀ (fun g a => tl g a + -1 * ∑ a, π g a * tl g a) + sums L b σ N x₀ (fun g a => f g + -1 * ahead Q f g a)) / N := by
        have := sums_mono (L := L) (b := b) (σ := σ) (N := N) (x := x₀) h1
        rw [sums_pay C, sums_add, sums_const, sums_add] at this
        rw [hK, div_le_iff₀ hN', add_mul, div_mul_cancel₀ _ hN'.ne']; linarith
      have h3 : sums L b σ N x₀ (fun g a => f g + -1 * ahead Q f g a) / N ≤ R * T / N := by
        refine div_le_div_of_nonneg_right ?_ hN'.le
        have := sums_lead C (f := f) (l := -(R * T)) (σ := σ) (fun g => by have := a4 g₀ g; rw [a2] at this; linarith) N x₀
        rw [hx, a2] at this; linarith
      set θ' : G → A → ℝ := fun g a => h.2.2 g a + tl g a with hθ
      have h4 : sums L b σ N x₀ (fun g a => tl g a + -1 * ∑ a, π g a * tl g a) / N ≤ Ψ h.2.2 - Ψ θ' + η * κ ^ 2 / 8 := by
        have := sums_mono (L := L) (b := b) (σ := σ) (N := N) (x := x₀) (F := fun g a => (tl g a + -1 * ∑ a, π g a * tl g a) + (crest η (θ' g) + -1 * θ' g a)) (F' := fun g a => (crest η (h.2.2 g) + -1 * h.2.2 g a) + η * κ ^ 2 / 8) fun g a => by
          have := crest_step hη (h.2.2 g) (tl g) (hκ n h hh g)
          simp only [hθ]
          have e : ∑ a, π g a * tl g a = ∑ a, soft η (h.2.2 g) a * tl g a := rfl
          rw [e]; linarith
        rw [sums_add (fun g a => tl g a + -1 * ∑ a, π g a * tl g a) (fun g a => crest η (θ' g) + -1 * θ' g a), sums_add (fun g a => crest η (h.2.2 g) + -1 * h.2.2 g a) (fun _ _ => η * κ ^ 2 / 8), sums_const] at this
        have := div_le_div_of_nonneg_right this hN'.le
        rw [add_div, add_div, mul_div_cancel_left₀ _ hN'.ne'] at this
        simp only [hΨ]; linarith
      -- the next leads
      have δ0 : 0 ≤ δ n h := (abs_nonneg _).trans (hb g₀ (Classical.arbitrary A))
      have h5 : ∀ a o, 0 < W.p h.1 a o → f (W.come h.1 a o) ≤ lead Q g₀ (force η θ') (I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o))) (W.come h.1 a o) + (2 * s n h a + (η * κ ^ 2 / 4 + η * κ * δ n h / 2) + η * κ * δ n h / 2) * T := fun a o ho => by
        have hs' := hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) ho)
        have e : ∀ g a, force η θ' g a = tilt (π g) (tl g) η a := fun g a => soft_tilt (h.2.2 g) (tl g) a
        have t : ∀ g, -(η * κ ^ 2 / 4 + η * κ * δ n h / 2) ≤ ∑ a, (π g a - tilt (π g) (tl g) η a) * q g a ∧ ∑ a, (π g a - tilt (π g) (tl g) η a) * q g a ≤ η * κ * δ n h / 2 := fun g =>
          turn_worth (p := π g) (tell := tl g) (q := q g) (κ := κ) (δ := δ n h) (η := η) (b := bb g) (hπ.nn g) (hπ.one g) hη.le (hκ n h hh g) (hb g)
        have k1 : Settles Q (force η θ') T := by have := hH _ _ hs'; rwa [next_told] at this
        have k2 : ∀ g, -(η * κ ^ 2 / 4 + η * κ * δ n h / 2) ≤ ∑ a, (π g a - force η θ' g a) * worth Q g₀ π u g a := fun g => by simp only [e]; exact (t g).1
        have k3 : ∀ g, ∑ a, (π g a - force η θ' g a) * worth Q g₀ π u g a ≤ η * κ * δ n h / 2 := fun g => by simp only [e]; exact (t g).2
        have k4 := hs n h hh a o ho
        exact lead_moves (s := s n h a) hπ (force_way η θ') (hH _ h hh) k1 (hlo _) (hhi _) (hlo _) (hhi _) k4 k2 k3 _
      -- one act of its own
      have h6 : ∑ a, π h.1 a * ∑ o, W.p h.1 a o * f (W.come h.1 a o) = push Q π f h.1 := by
        simp only [W.moves]; rfl
      have h7 : ∑ z, l.p h () z * ((n * K - earn l (fun _ _ => ()) n (l.next h () z)) - toll l (fun _ _ => ()) cost n (l.next h () z)) ≤
          ∑ a, π h.1 a * ∑ o, W.p h.1 a o * ((Ψ θ' + n * (c + R * T / N) + R * T + (η * κ ^ 2 / 4 + η * κ * δ n h) * T + 2 * T * s n h a) + -1 * f (W.come h.1 a o)) := by
        rw [Fintype.sum_prod_type]
        refine sum_le_sum fun a _ => ?_
        rw [mul_sum]
        refine sum_le_sum fun o _ => ?_
        change π h.1 a * W.p h.1 a o * _ ≤ _
        rw [mul_assoc]
        refine mul_le_mul_of_nonneg_left ?_ (hπ.nn _ _)
        rcases (W.nn h.1 a o).eq_or_lt with e | e
        · rw [← e, zero_mul, zero_mul]
        · refine mul_le_mul_of_nonneg_left ?_ e.le
          have b1 := ih _ (hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) e))
          have b2 := h5 a o e
          have e1 : (l.next h () (a, o)).2.2 = θ' := next_told h a o
          have e2 : (l.next h () (a, o)).1 = W.come h.1 a o := next_place h a o
          have e3 : (l.next h () (a, o)).2.1 = I.write h.2.1 h.1 a (W.pay h.1 a o) := next_mem h a o
          rw [e1, e2, e3] at b1
          linarith
      have h8 : ∑ a, π h.1 a * ∑ o, W.p h.1 a o * ((Ψ θ' + n * (c + R * T / N) + R * T + (η * κ ^ 2 / 4 + η * κ * δ n h) * T + 2 * T * s n h a) + -1 * f (W.come h.1 a o)) =
          Ψ θ' + n * (c + R * T / N) + R * T + (η * κ ^ 2 / 4 + η * κ * δ n h) * T + 2 * T * ∑ a, π h.1 a * s n h a - push Q π f h.1 := by
        rw [← h6]
        simp only [mul_add, sum_add_distrib, ← sum_mul, W.one, hπ.one, one_mul, mul_left_comm _ (-1 : ℝ), ← mul_sum]
        have : ∑ a, π h.1 a * (2 * T * s n h a) = 2 * T * ∑ a, π h.1 a * s n h a := by rw [mul_sum]; exact sum_congr rfl fun a _ => by ring
        rw [this]; ring
      have e1 : earn l (fun _ _ => ()) (n + 1) h = ∑ a, π h.1 a * W.r h.1 a + ∑ z, l.p h () z * earn l (fun _ _ => ()) n (l.next h () z) := by
        simp only [earn, mul_add, sum_add_distrib]; congr 1
        rw [Fintype.sum_prod_type]
        refine sum_congr rfl fun a _ => ?_
        rw [World.r, mul_sum]; exact sum_congr rfl fun o _ => mul_assoc _ _ _
      have e2 : ∑ z, l.p h () z * ((n * K - earn l (fun _ _ => ()) n (l.next h () z)) - toll l (fun _ _ => ()) cost n (l.next h () z)) = n * K - ∑ z, l.p h () z * earn l (fun _ _ => ()) n (l.next h () z) - ∑ z, l.p h () z * toll l (fun _ _ => ()) cost n (l.next h () z) := by
        simp only [mul_sub, sum_sub_distrib]; rw [← sum_mul, l.one, one_mul]
      have h9 := hex n h hh
      have h10 : ∑ a, π h.1 a * (u h.1 a - W.r h.1 a) = f h.1 + ρ - push Q π f h.1 - ∑ a, π h.1 a * W.r h.1 a := by
        rw [a3]; simp only [mul_sub, sum_sub_distrib]; ring
      have h11 := mul_le_mul_of_nonneg_left (hstir n h hh) (by linarith : 0 ≤ 2 * T)
      rw [h10] at h9
      rw [e2, h8] at h7
      have e3 : toll l (fun _ _ => ()) cost (n + 1) h = cost n h + ∑ z, l.p h () z * toll l (fun _ _ => ()) cost n (l.next h () z) := rfl
      have e4 : cost n h = ex n h + low n h + 2 * T * stir n h + (2 + T * η * κ) * δ n h := rfl
      have e5 : c = η * κ ^ 2 / 8 + η * κ ^ 2 / 4 * T := by rw [hc]; ring
      rw [add_div] at h2
      rw [e1, e3, e4]; push_cast; linarith
  have h1 : N * K - earn l (fun _ _ => ()) N (g₀, μ₀, 0) ≤ Ψ 0 - lead Q g₀ (force η 0) (I.hope μ₀) g₀ + toll l (fun _ _ => ()) cost N (g₀, μ₀, 0) + N * (c + R * T / N) + R * T := key N _ .start
  have h2 : Ψ 0 = Real.log (Fintype.card A) / η := by
    have : (fun (g : G) (a : A) => crest η ((0 : G → A → ℝ) g) + -1 * (0 : G → A → ℝ) g a) = fun _ _ => Real.log (Fintype.card A) / η := by
      funext g a
      have e : crest η ((0 : G → A → ℝ) g) = Real.log (Fintype.card A) / η := crest_zero
      rw [e, Pi.zero_apply, Pi.zero_apply]; ring
    simp only [hΨ]; rw [this, sums_const, mul_div_cancel_left₀ _ hN'.ne']
  have hs0 : Settles Q (force η (0 : G → A → ℝ)) T := hH N (g₀, μ₀, 0) .start
  have h3 : lead Q g₀ (force η 0) (I.hope μ₀) g₀ = 0 := (lead_spec (g₀ := g₀) (force_way η 0) hs0 (hlo μ₀) (hhi μ₀)).2.1
  rw [h2, h3] at h1
  have e1 : (N : ℝ) * K = earn L σ N x₀ := by rw [hK]; field_simp
  have e2 : (N : ℝ) * (c + R * T / N) = N * c + R * T := by field_simp
  rw [e1, e2] at h1; linarith
end Slow

/-! ### The hope of a filter that is written at every act -/

section Hope
variable {k : Type*} [Fintype k] [DecidableEq k]

lemma cut_near (lo R x y : ℝ) : |cut lo R x - cut lo R y| ≤ |x - y| := by
  have h1 := abs_max_sub_max_le_abs (min (lo + R) x) (min (lo + R) y) lo
  have h2 := abs_min_sub_min_le_max (lo + R) x (lo + R) y
  rw [sub_self, abs_zero, max_eq_right (abs_nonneg _)] at h2
  rw [cut, cut, max_comm lo, max_comm lo]; exact h1.trans h2

lemma nat_part {v z : ℝ} (hv : 0 < v) (hz : 0 ≤ z) : z / (v + z) ≤ Real.log (1 + z / v) := by
  have h := Real.one_sub_inv_le_log_of_pos (show 0 < 1 + z / v by positivity)
  rwa [show 1 - (1 + z / v)⁻¹ = z / (v + z) by field_simp; ring] at h

/-- **One write moves the hope of no act by much**: `Y + ζ` by the root of the nats it told, the doubt by the nats. -/
lemma hope_moves {P : Matrix k k ℝ} (hP : P.PosDef) {v E B y₀ : ℝ} (hv : 0 < v) {m w f x : k → ℝ} (hE : Belief.energy P m w ≤ E) {y : ℝ} (hy : |y - f ⬝ᵥ w| ≤ y₀) (hx : x ⬝ᵥ P *ᵥ x ≤ B) (lo R ζ : ℝ) :
    |cut lo R (x ⬝ᵥ (m + (y - f ⬝ᵥ m) • Belief.gain v P f) + √E * √(x ⬝ᵥ Belief.stepP v f P *ᵥ x) + ζ) - cut lo R (x ⬝ᵥ m + √E * √(x ⬝ᵥ P *ᵥ x) + ζ)| ≤
      √B * y₀ * √(Real.log (1 + f ⬝ᵥ P *ᵥ f / v) / v) + 3 / 2 * (√E * √B) * Real.log (1 + f ⬝ᵥ P *ᵥ f / v) := by
  refine (cut_near _ _ _ _).trans ?_
  set z := f ⬝ᵥ P *ᵥ f with hz
  set q := x ⬝ᵥ P *ᵥ x with hq
  set l := Real.log (1 + z / v) with hl
  have z0 : 0 ≤ z := Gaussian.form_nonneg hP f
  have q0 : 0 ≤ q := Gaussian.form_nonneg hP x
  have hs : 0 < v + z := by linarith
  have l1 := nat_part hv z0
  have l0 : 0 ≤ l := (div_nonneg z0 hs.le).trans l1
  have y0 : 0 ≤ y₀ := (abs_nonneg _).trans hy
  have cs : |f ⬝ᵥ P *ᵥ x| ≤ √B * √z := by
    rw [← Real.sqrt_mul (q0.trans hx)]
    refine Real.abs_le_sqrt ((Gaussian.form_sq_le hP f x).trans ?_)
    have := mul_le_mul_of_nonneg_right hx z0
    rw [← hz, ← hq]; linarith
  have e1 : x ⬝ᵥ Belief.gain v P f = (f ⬝ᵥ P *ᵥ x) / (v + z) := by
    rw [Belief.gain, dotProduct_smul, smul_eq_mul, Belief.spread, inv_mul_eq_div, Gaussian.symm_form hP]
  have e2 : |y - f ⬝ᵥ m| ≤ y₀ + √E * √z := by
    have h1 := (LifeList.off_le hP m w f).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hE) (Real.sqrt_nonneg _))
    have h2 : √(f ⬝ᵥ P *ᵥ f) = √z := rfl
    rw [show LifeList.width P f = √z from rfl] at h1
    rw [show y - f ⬝ᵥ m = (y - f ⬝ᵥ w) - f ⬝ᵥ (m - w) by rw [dotProduct_sub]; ring]
    exact (abs_sub _ _).trans (add_le_add hy h1)
  have r1 : √z / (v + z) ≤ √(l / v) := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [div_pow, Real.sq_sqrt z0, sq, ← div_div]
    exact (div_le_div_of_nonneg_right l1 hs.le).trans (div_le_div_of_nonneg_left l0 hv (by linarith))
  have t1 : |(y - f ⬝ᵥ m) * (x ⬝ᵥ Belief.gain v P f)| ≤ √B * y₀ * √(l / v) + √E * √B * l := by
    rw [abs_mul, e1, abs_div, abs_of_pos hs]
    calc _ ≤ (y₀ + √E * √z) * (√B * √z / (v + z)) := mul_le_mul e2 (div_le_div_of_nonneg_right cs hs.le) (by positivity) (by positivity)
      _ = √B * y₀ * (√z / (v + z)) + √E * √B * (√z * √z / (v + z)) := by ring
      _ ≤ _ := by
        rw [Real.mul_self_sqrt z0]
        exact add_le_add (mul_le_mul_of_nonneg_left r1 (by positivity)) (mul_le_mul_of_nonneg_left l1 (by positivity))
  set q' := x ⬝ᵥ Belief.stepP v f P *ᵥ x with hq'
  have s1 : q' = q - (v + z)⁻¹ * (f ⬝ᵥ P *ᵥ x) ^ 2 := step_form hP f x
  have s2 : q' ≤ q := by rw [s1]; have : 0 ≤ (v + z)⁻¹ * (f ⬝ᵥ P *ᵥ x) ^ 2 := by positivity
                         linarith
  have s3 : q * Real.exp (-l) ≤ q' := by
    rw [hl, Real.exp_neg, Real.exp_log (by positivity), s1]
    have h1 := Gaussian.form_sq_le hP f x
    rw [← hz, ← hq] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 (inv_nonneg.2 hs.le)
    have h3 : q * (1 + z / v)⁻¹ = q - (v + z)⁻¹ * (q * z) := by field_simp; ring
    rw [h3]; linarith [mul_comm z q]
  have s4 : √q * (1 - l / 2) ≤ √q' := by
    have h1 := Real.sqrt_le_sqrt s3
    rw [Real.sqrt_mul q0, ← Real.exp_half] at h1
    refine le_trans (mul_le_mul_of_nonneg_left ?_ (Real.sqrt_nonneg _)) h1
    have := Real.add_one_le_exp (-l / 2); linarith
  have t2 : |√E * √q' - √E * √q| ≤ √E * √B * (l / 2) := by
    rw [← mul_sub, abs_mul, abs_of_nonneg (Real.sqrt_nonneg _), mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ (Real.sqrt_nonneg _)
    have h1 := Real.sqrt_le_sqrt s2
    have h2 := mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hx) (by positivity : 0 ≤ l / 2)
    rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.2 h1)]; linarith
  rw [dotProduct_add, dotProduct_smul, smul_eq_mul]
  rw [show x ⬝ᵥ m + (y - f ⬝ᵥ m) * (x ⬝ᵥ Belief.gain v P f) + √E * √q' + ζ - (x ⬝ᵥ m + √E * √q + ζ) = (y - f ⬝ᵥ m) * (x ⬝ᵥ Belief.gain v P f) + (√E * √q' - √E * √q) by ring]
  refine (abs_add_le _ _).trans ((add_le_add t1 t2).trans (le_of_eq (by ring)))
end Hope

lemma root_mean {p l : A → ℝ} (hp : ∀ a, 0 ≤ p a) (h1 : ∑ a, p a = 1) (hl : ∀ a, 0 ≤ l a) : ∑ a, p a * √(l a) ≤ √(∑ a, p a * l a) := by
  refine Real.le_sqrt_of_sq_le ?_
  have h := sum_mul_sq_le_sq_mul_sq univ (fun a => √(p a)) fun a => √(p a) * √(l a)
  have e : ∀ a, √(p a) * (√(p a) * √(l a)) = p a * √(l a) := fun a => by rw [← mul_assoc, Real.mul_self_sqrt (hp a)]
  simpa only [e, mul_pow, Real.sq_sqrt (hp _), Real.sq_sqrt (hl _), h1, one_mul] using h

section Filter
variable {k : Type*} [Fintype k] [DecidableEq k] {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B lo R E η T κ : ℝ} {N : ℕ} {g₀ : G} {tell : Critic G A}

/-- A record of the filter's agent. -/
abbrev FRec (G A k : Type*) := Rec G A (Matrix k k ℝ × (k → ℝ))

/-- What an act tells, in nats, and in the mean over the way in force. -/
noncomputable def nat (φ : G → A → k → ℝ) (v : ℝ) (h : FRec G A k) (a : A) : ℝ := Real.log (1 + φ h.1 a ⬝ᵥ h.2.1.1 *ᵥ φ h.1 a / v)
noncomputable def told (φ : G → A → k → ℝ) (v η : ℝ) (_ : ℕ) (h : FRec G A k) : ℝ := ∑ a, force η h.2.2 h.1 a * nat φ v h a

theorem filtered [Nonempty k] (hη : 0 < η) (hN : 0 < N) (hv : 0 < v) (hY : 0 < Y) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    (hH : ∀ n h, Some (life W (filter φ v ζ E lo R) tell η) N (g₀, (1, 0), 0) n h → Settles Q (force η h.2.2) T) {δ : ℕ → FRec G A k → ℝ}
    (hκ : ∀ n h, Some (life W (filter φ v ζ E lo R) tell η) N (g₀, (1, 0), 0) (n + 1) h → ∀ g a a', tell (force η h.2.2) ((filter φ v ζ E lo R).hope h.2.1) g a - tell (force η h.2.2) ((filter φ v ζ E lo R).hope h.2.1) g a' ≤ κ)
    (hδ : ∀ n h, Some (life W (filter φ v ζ E lo R) tell η) N (g₀, (1, 0), 0) (n + 1) h → ∀ g, ∃ b, ∀ a, |tell (force η h.2.2) ((filter φ v ζ E lo R).hope h.2.1) g a - worth Q g₀ (force η h.2.2) ((filter φ v ζ E lo R).hope h.2.1) g a - b| ≤ δ n h)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (life W (filter φ v ζ E lo R) tell η) (fun _ _ => ()) N (g₀, (1, 0), 0) ≤
      (R * (nats k B v N / Real.log 2) + 2 * √(N * (v * E * (nats k B v N / Real.log 2))) + 2 * N * ζ) + 2 * T * (√B * (Y + ζ) * √(N * (nats k B v N / v)) + 3 / 2 * (√E * √B) * nats k B v N)
      + (Real.log (Fintype.card A) / η + N * (η * κ ^ 2 * (1 / 8 + T / 4))) + (2 + T * η * κ) * toll (life W (filter φ v ζ E lo R) tell η) (fun _ _ => ()) δ N (g₀, (1, 0), 0) + (4 * (R * T) + 2 * R) := by
  classical
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have hR0 : 0 ≤ R := by have := hlo g₀ (Classical.arbitrary A); have := hhi g₀ (Classical.arbitrary A); linarith
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  have hB0 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  have hJ := nats_nonneg (k := k) hv hB0 N
  have hE0 : 0 ≤ E := by rw [hE, reach]; positivity
  have hT0 : 0 ≤ T := (hH _ _ .start).nonneg g₀
  set J := nats k B v N with hJd
  set I := filter φ v ζ E lo R with hI
  set l := life W I tell η with hl
  set x₁ : FRec G A k := (g₀, (1, 0), 0) with hx₁
  set L' := acts W I tell η with hL'
  have toL : ∀ {n h}, Some l N x₁ n h → Some L' N x₁ n h := fun hh => drawn_some hh
  -- the filter's own account, whatever act is taken
  have Mm : Memory L' (fun _ _ => 0) (fun _ h a => -φ h.1 a) v N x₁ (fun _ h => h.2.1.1) (fun _ h => h.2.1.2) :=
    { P0 := rfl, m0 := rfl
      writeP := fun n h a o _ _ => by rw [stepP_neg]; rfl
      writem := fun n h a o _ _ => by
        rw [gain_neg]; simp only [shown, neg_dotProduct, add_zero, zero_sub, smul_neg, ← neg_smul]
        change h.2.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) • _ = h.2.1.2 + (-(-W.pay h.1 a o - -(φ h.1 a ⬝ᵥ h.2.1.2))) • _
        congr 2; ring }
  have hpr : ∀ n h a, price L' (fun _ _ => 0) n h a = -W.r h.1 a := fun n h a => by simp only [price, add_zero, zero_sub]; rfl
  have Rd : Reads L' (fun _ _ => 0) (fun _ h a => -φ h.1 a) N x₁ w ζ Y S B :=
    ⟨fun n h a _ => by rw [hpr, neg_dotProduct, ← abs_neg, neg_sub_neg, neg_sub]; exact hr' _ _, fun n h a o _ hp => by
      rw [hpr, shown, add_zero, zero_sub, ← abs_neg, neg_sub_neg, neg_sub]; exact hc _ _ _ hp, hS, fun n h a => by rw [neg_dotProduct_neg]; exact hB _ _⟩
  set st := stake (fun (_ : ℕ) (h : FRec G A k) => h.2.1.1) (fun _ h => h.2.1.2) w ζ Y S v N with hst
  set F : FRec G A k → Prop := fun h => Belief.energy h.2.1.1 h.2.1.2 w ≤ E with hF
  set bad : ℕ → FRec G A k → ℝ := fun n h => 1 / N * Real.exp (st (n + 1) h) with hbad
  have bad0 : ∀ n h, 0 ≤ bad n h := fun n h => by simp only [hbad]; positivity
  have pos : ∀ {n h}, Some l N x₁ n h → h.2.1.1.PosDef := fun hh => Mm.pos hv (toL hh)
  have bad1 : ∀ n h, Some l N x₁ (n + 1) h → ¬F h → 1 ≤ bad n h := fun n h hh hn => by
    have h1 := not_le.1 hn
    have h2 := Mm.nats_le hv hB0 Rd.key (toL hh)
    have h3 : 4 * Y ^ 2 / v * st (n + 1) h = Belief.energy h.2.1.1 h.2.1.2 w - S ^ 2 + (Y + ζ) ^ 2 / v * Real.log h.2.1.1.det - 2 * ζ ^ 2 / v * ((N : ℝ) - (n + 1 : ℕ)) := by
      rw [hst, stake, ← mul_assoc, show 4 * Y ^ 2 / v * (v / (4 * Y ^ 2)) = 1 by field_simp, one_mul]
    have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (Y + ζ) ^ 2 / v)
    have h5 : 0 ≤ 2 * ζ ^ 2 / v * (n + 1 : ℕ) := by positivity
    have h6 : E = S ^ 2 + (Y + ζ) ^ 2 / v * J + 4 * Y ^ 2 / v * Real.log N + 2 * ζ ^ 2 / v * N := by rw [hE, reach]; ring
    have h7 : Real.log N ≤ st (n + 1) h := le_of_mul_le_mul_left (by linarith : 4 * Y ^ 2 / v * Real.log N ≤ 4 * Y ^ 2 / v * st (n + 1) h) (by positivity)
    have h8 := Real.exp_le_exp.2 h7
    rw [Real.exp_log hN'] at h8
    simp only [hbad]; rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8
  have badsum : ∀ n h, Some l N x₁ n h → toll l (fun _ _ => ()) bad n h ≤ n * (1 / N * Real.exp (st n h)) := by
    intro n
    induction n with
    | zero => intro h _; simp [toll]
    | succ n ih =>
      intro h hh
      have h1 : ∑ z, l.p h () z * toll l (fun _ _ => ()) bad n (l.next h () z) ≤ n * (1 / N * Real.exp (st (n + 1) h)) := by
        calc _ ≤ ∑ a, force η h.2.2 h.1 a * ∑ o, W.p h.1 a o * (n * (1 / N) * Real.exp (st n (L'.next h a o))) := by
              rw [Fintype.sum_prod_type]
              refine sum_le_sum fun a _ => ?_
              rw [mul_sum]
              refine sum_le_sum fun o _ => ?_
              change force η h.2.2 h.1 a * W.p h.1 a o * _ ≤ _
              rw [mul_assoc]
              refine mul_le_mul_of_nonneg_left ?_ (soft_pos _ _).le
              rcases (W.nn h.1 a o).eq_or_lt with e | e
              · rw [← e, zero_mul, zero_mul]
              · refine mul_le_mul_of_nonneg_left ?_ e.le
                have := ih _ (hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) e))
                rw [mul_assoc]; exact this
          _ ≤ ∑ a, force η h.2.2 h.1 a * (n * (1 / N) * Real.exp (st (n + 1) h)) := sum_le_sum fun a _ => by
              refine mul_le_mul_of_nonneg_left ?_ (soft_pos _ _).le
              have h2 := stake_step Mm hv hY hζ Rd (toL hh) a
              have e : ∑ o, W.p h.1 a o * (n * (1 / N) * Real.exp (st n (L'.next h a o))) = n * (1 / N) * ∑ o, W.p h.1 a o * Real.exp (st n (L'.next h a o)) := by
                rw [mul_sum]; exact sum_congr rfl fun o _ => by ring
              rw [e]; exact mul_le_mul_of_nonneg_left h2 (by positivity)
          _ = _ := by rw [← sum_mul, (force_way η h.2.2).one, one_mul]; ring
      have e : toll l (fun _ _ => ()) bad (n + 1) h = bad n h + ∑ z, l.p h () z * toll l (fun _ _ => ()) bad n (l.next h () z) := rfl
      rw [e]; simp only [hbad] at h1 ⊢; push_cast; linarith
  have badall : toll l (fun _ _ => ()) bad N x₁ ≤ 1 := by
    refine (badsum N _ .start).trans ?_
    rw [← mul_assoc, mul_one_div_cancel hN'.ne', one_mul]
    refine Real.exp_le_one_iff.2 ?_
    simp only [hst, hx₁, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS)
  -- the nats
  have nat0 : ∀ {n h}, Some l N x₁ n h → ∀ a, 0 ≤ nat φ v h a := fun hh a => Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (Gaussian.form_nonneg (pos hh) _) hv.le))
  have told0 : ∀ {n h}, Some l N x₁ n h → ∀ m, 0 ≤ told φ v η m h := fun hh m => sum_nonneg fun a _ => mul_nonneg (soft_pos _ _).le (nat0 hh a)
  have toldsum : ∀ n h, Some l N x₁ n h → toll l (fun _ _ => ()) (told φ v η) n h ≤ Gaussian.room v B n h.2.1.1 := by
    intro n
    induction n with
    | zero => intro h hh; exact Gaussian.room_nonneg hv hB0 (pos hh) 0
    | succ n ih =>
      intro h hh
      have h1 : ∑ z, l.p h () z * toll l (fun _ _ => ()) (told φ v η) n (l.next h () z) ≤ ∑ a, force η h.2.2 h.1 a * (Gaussian.room v B (n + 1) h.2.1.1 - nat φ v h a) := by
        rw [Fintype.sum_prod_type]
        refine sum_le_sum fun a _ => ?_
        have h2 := Gaussian.room_step hv (hB h.1 a) (pos hh) n
        rw [← one_mul (_ - _), ← W.one h.1 a, sum_mul, mul_sum]
        refine sum_le_sum fun o _ => ?_
        change force η h.2.2 h.1 a * W.p h.1 a o * _ ≤ _
        rw [mul_assoc]
        refine mul_le_mul_of_nonneg_left ?_ (soft_pos _ _).le
        rcases (W.nn h.1 a o).eq_or_lt with e | e
        · rw [← e, zero_mul, zero_mul]
        · refine mul_le_mul_of_nonneg_left ?_ e.le
          have h3 : toll l (fun _ _ => ()) (told φ v η) n (l.next h () (a, o)) ≤ Gaussian.room v B n (Belief.stepP v (φ h.1 a) h.2.1.1) := ih _ (hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) e))
          rw [nat]; linarith
      simp only [mul_sub, sum_sub_distrib] at h1
      rw [← sum_mul, (force_way η h.2.2).one, one_mul] at h1
      have e : toll l (fun _ _ => ()) (told φ v η) (n + 1) h = told φ v η n h + ∑ z, l.p h () z * toll l (fun _ _ => ()) (told φ v η) n (l.next h () z) := rfl
      rw [e, told]; linarith
  have toldall : toll l (fun _ _ => ()) (told φ v η) N x₁ ≤ J := by
    have h1 := toldsum N _ .start
    have h2 := Mm.room_le hv Rd.key (.start (N := N))
    rw [Mm.P0, det_one, Real.log_one, neg_zero, zero_add] at h2
    exact h1.trans h2
  have rootall := toll_root (L := l) (π := fun _ _ => ()) (N := N) (h₀ := x₁) (g := told φ v η) (fun n h hh => told0 (some_way hh) n) toldall hJ
  -- one record
  have wide : ∀ {n h}, Some l N x₁ n h → ∀ g a, φ g a ⬝ᵥ h.2.1.1 *ᵥ φ g a ≤ B := fun hh g a => (Mm.form_le hv _ (toL hh)).trans (hB g a)
  have two : ∀ {n h}, Some l N x₁ n h → F h → ∀ g a, |φ g a ⬝ᵥ (h.2.1.2 - w)| ≤ √E * √(φ g a ⬝ᵥ h.2.1.1 *ᵥ φ g a) := fun hh hF g a =>
    (LifeList.off_le (pos hh) _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hF) (Real.sqrt_nonneg _))
  have cutlo : ∀ μ g a, lo ≤ I.hope μ g a := fun _ _ _ => cut_low _ _ _
  have cuthi : ∀ μ g a, I.hope μ g a ≤ lo + R := fun _ _ _ => cut_top hR0 _
  have hs0 := slow (Q := Q) (W := W) (I := I) (tell := tell) (η := η) (T := T) (κ := κ) (lo := lo) (R := R) (N := N) (g₀ := g₀) (μ₀ := ((1 : Matrix k k ℝ), (0 : k → ℝ)))
    (ex := fun n h => (R / Real.log 2 * told φ v η n h + 2 * √(v * E / Real.log 2) * √(told φ v η n h) + 2 * ζ) + R * bad n h) (low := fun n h => R * bad n h) (δ := δ)
    (stir := fun n h => √B * (Y + ζ) * √(1 / v) * √(told φ v η n h) + 3 / 2 * (√E * √B) * told φ v η n h + R * bad n h)
    (s := fun n h a => √B * (Y + ζ) * √(1 / v) * √(nat φ v h a) + 3 / 2 * (√E * √B) * nat φ v h a + R * bad n h)
    hη hN hT0 hH cutlo cuthi hκ hδ
    (fun n h hh g a => by
      by_cases hF : F h
      · have h1 := (abs_le.1 (two hh hF g a)).1
        have h2 := (abs_le.1 (hr' g a)).2
        rw [dotProduct_sub] at h1
        have h3 : W.r g a ≤ I.hope h.2.1 g a := le_cut (hhi g a) (by linarith)
        have := mul_nonneg hR0 (bad0 n h); linarith
      · have := mul_le_mul_of_nonneg_left (bad1 n h hh hF) hR0
        linarith [hhi g a, cutlo h.2.1 g a])
    (fun n h hh => by
      have h1 : ∀ a, I.hope h.2.1 h.1 a - W.r h.1 a ≤ (R / Real.log 2 * nat φ v h a + 2 * √(v * E / Real.log 2) * √(nat φ v h a) + 2 * ζ) + R * bad n h := fun a => by
        have n0 := nat0 hh a
        have c1 : 0 ≤ R / Real.log 2 * nat φ v h a := by positivity
        have c2 : 0 ≤ 2 * √(v * E / Real.log 2) * √(nat φ v h a) := by positivity
        have c3 := mul_nonneg hR0 (bad0 n h)
        by_cases hF : F h
        · set z := φ h.1 a ⬝ᵥ h.2.1.1 *ᵥ φ h.1 a with hz
          have hz0 : 0 ≤ z := Gaussian.form_nonneg (pos hh) _
          have hlz : nat φ v h a = Real.log (1 + z / v) := rfl
          rcases le_or_gt z v with hzv | hzv
          · have hch : z ≤ v * nat φ v h a / Real.log 2 := by
              have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (Set.mem_Ioi.2 one_pos) (Set.mem_Ioi.2 two_pos) (sub_nonneg.2 ((div_le_one hv).2 hzv)) (div_nonneg hz0 hv.le) (by ring)
              simp only [smul_eq_mul, Real.log_one, mul_zero, zero_add] at h1
              rw [show (1 - z / v) * 1 + z / v * 2 = 1 + z / v by ring, ← hlz] at h1
              rw [le_div_iff₀ hl2]
              calc z * Real.log 2 = v * (z / v * Real.log 2) := by field_simp
                _ ≤ _ := mul_le_mul_of_nonneg_left h1 hv.le
            have h1 := (abs_le.1 (two hh hF h.1 a)).2
            have h2 := (abs_le.1 (hr' h.1 a)).1
            have h3 : √E * √z ≤ √(v * E / Real.log 2) * √(nat φ v h a) := by
              rw [← Real.sqrt_mul hE0, ← Real.sqrt_mul (by positivity)]
              refine Real.sqrt_le_sqrt ((mul_le_mul_of_nonneg_left hch hE0).trans (le_of_eq (by ring)))
            rw [dotProduct_sub] at h1
            have h4 : I.hope h.2.1 h.1 a - W.r h.1 a ≤ 2 * √(v * E / Real.log 2) * √(nat φ v h a) + 2 * ζ := cut_sub (hlo _ _) (by linarith) (by positivity)
            linarith
          · have h1 : Real.log 2 ≤ nat φ v h a := Real.log_le_log two_pos (by have := (one_lt_div hv).2 hzv; linarith)
            have h2 : R ≤ R / Real.log 2 * nat φ v h a := by
              rw [div_mul_eq_mul_div, le_div_iff₀ hl2]; exact mul_le_mul_of_nonneg_left h1 hR0
            linarith [cuthi h.2.1 h.1 a, hlo h.1 a]
        · have := mul_le_mul_of_nonneg_left (bad1 n h hh hF) hR0
          linarith [cuthi h.2.1 h.1 a, hlo h.1 a]
      have h2 := sum_le_sum fun a (_ : a ∈ univ) => mul_le_mul_of_nonneg_left (h1 a) ((force_way η h.2.2).nn h.1 a)
      have h3 := root_mean ((force_way η h.2.2).nn h.1) ((force_way η h.2.2).one h.1) (nat0 hh)
      have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ 2 * √(v * E / Real.log 2))
      refine h2.trans ?_
      simp only [mul_add, sum_add_distrib, ← sum_mul, (force_way η h.2.2).one, one_mul, mul_left_comm _ (R / Real.log 2), mul_left_comm _ (2 * √(v * E / Real.log 2)), ← mul_sum]
      simp only [told]; linarith)
    (fun n h hh a o ho g a' => by
      by_cases hF : F h
      · have hy : |W.pay h.1 a o - φ h.1 a ⬝ᵥ w| ≤ Y + ζ := by
          rw [show W.pay h.1 a o - φ h.1 a ⬝ᵥ w = (W.pay h.1 a o - W.r h.1 a) + (W.r h.1 a - φ h.1 a ⬝ᵥ w) by ring]
          exact (abs_add_le _ _).trans (add_le_add (hc _ _ _ ho) (hr' _ _))
        have h1 := hope_moves (pos hh) hv hF hy (wide hh g a') lo R ζ
        have e : √(nat φ v h a / v) = √(1 / v) * √(nat φ v h a) := by rw [← Real.sqrt_mul (by positivity)]; congr 1; ring
        have h2 : |I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a' - I.hope h.2.1 g a'| ≤ √B * (Y + ζ) * √(nat φ v h a / v) + 3 / 2 * (√E * √B) * nat φ v h a := h1
        rw [e] at h2
        have := mul_nonneg hR0 (bad0 n h); linarith
      · have := mul_le_mul_of_nonneg_left (bad1 n h hh hF) hR0
        have n0 := nat0 hh a
        have c1 : 0 ≤ √B * (Y + ζ) * √(1 / v) * √(nat φ v h a) := by positivity
        have c2 : 0 ≤ 3 / 2 * (√E * √B) * nat φ v h a := by positivity
        have := cuthi h.2.1 g a'; have := cutlo h.2.1 g a'
        have := cuthi (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a'; have := cutlo (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a'
        rw [abs_le]; constructor <;> linarith)
    (fun n h hh => by
      have h3 := root_mean ((force_way η h.2.2).nn h.1) ((force_way η h.2.2).one h.1) (nat0 hh)
      have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ √B * (Y + ζ) * √(1 / v))
      generalize √B * (Y + ζ) * √(1 / v) = c₁ at h4 ⊢
      generalize 3 / 2 * (√E * √B) = c₂
      simp only [mul_add, sum_add_distrib, ← sum_mul, (force_way η h.2.2).one, one_mul, mul_left_comm _ c₁, mul_left_comm _ c₂, ← mul_sum]
      simp only [told]; linarith) C σ hx
  refine hs0.trans ?_
  have e : (fun (n : ℕ) (h : FRec G A k) => (R / Real.log 2 * told φ v η n h + 2 * √(v * E / Real.log 2) * √(told φ v η n h) + 2 * ζ) + R * bad n h + R * bad n h + 2 * T * (√B * (Y + ζ) * √(1 / v) * √(told φ v η n h) + 3 / 2 * (√E * √B) * told φ v η n h + R * bad n h) + (2 + T * η * κ) * δ n h) =
      fun n h => (((R / Real.log 2 + 2 * T * (3 / 2 * (√E * √B))) * told φ v η n h + (2 * √(v * E / Real.log 2) + 2 * T * (√B * (Y + ζ) * √(1 / v))) * √(told φ v η n h)) + ((2 * R + 2 * T * R) * bad n h + 2 * ζ)) + (2 + T * η * κ) * δ n h := by
    funext n h; ring
  rw [e, toll_add, toll_add, toll_add, toll_mul (R / Real.log 2 + _), toll_mul (2 * √_ + _), toll_add, toll_mul (2 * R + _), toll_const, toll_mul (2 + _)]
  have a1 := mul_le_mul_of_nonneg_left toldall (by positivity : 0 ≤ R / Real.log 2 + 2 * T * (3 / 2 * (√E * √B)))
  have a2 := mul_le_mul_of_nonneg_left rootall (by positivity : 0 ≤ 2 * √(v * E / Real.log 2) + 2 * T * (√B * (Y + ζ) * √(1 / v)))
  have a3 := mul_le_mul_of_nonneg_left badall (by positivity : 0 ≤ 2 * R + 2 * T * R)
  have e1 : √(v * E / Real.log 2) * √(N * J) = √(N * (v * E * (J / Real.log 2))) := by rw [← Real.sqrt_mul (by positivity)]; congr 1; ring
  have e2 : √(1 / v) * √(N * J) = √(N * (J / v)) := by rw [← Real.sqrt_mul (by positivity)]; congr 1; ring
  rw [← e1, ← e2]
  have e3 : R * (J / Real.log 2) = R / Real.log 2 * J := by ring
  rw [e3]
  have e4 : (2 * √(v * E / Real.log 2) + 2 * T * (√B * (Y + ζ) * √(1 / v))) * √(N * J) = 2 * (√(v * E / Real.log 2) * √(N * J)) + 2 * T * (√B * (Y + ζ) * (√(1 / v) * √(N * J))) := by ring
  rw [e4] at a2
  linarith
end Filter

section Worths
variable {π u : G → A → ℝ} {T lo R ε c : ℝ} {g₀ : G}

lemma ahead_within {f : G → ℝ} {m e : ℝ} (h : ∀ g, |f g - m| ≤ e) (g : G) (a : A) : |ahead Q f g a - m| ≤ e := by
  have h1 := ahead_mono (Q := Q) (f := f) (f' := fun _ => m + e) (fun g => by linarith [(abs_le.1 (h g)).2]) g a
  have h2 := ahead_mono (Q := Q) (f := fun _ => m - e) (f' := f) (fun g => by linarith [(abs_le.1 (h g)).1]) g a
  rw [ahead_const] at h1 h2
  exact abs_le.2 ⟨by linarith, by linarith⟩

/-- Exact worths spread by the range, `1 + T` times. -/
lemma worth_spread (hπ : IsWay π) (hH : Settles Q π T) (h1 : ∀ g a, lo ≤ u g a) (h2 : ∀ g a, u g a ≤ lo + R) (g : G) (a a' : A) : worth Q g₀ π u g a - worth Q g₀ π u g a' ≤ R * (1 + T) := by
  obtain ⟨-, -, -, h⟩ := lead_spec (g₀ := g₀) hπ hH h1 h2
  have h3 : ahead Q (lead Q g₀ π u) g a ≤ ahead Q (lead Q g₀ π u) g a' + R * T := by
    calc _ = ∑ x, Q.c g a' x * ahead Q (lead Q g₀ π u) g a := by rw [← sum_mul, Q.one, one_mul]
      _ ≤ ∑ x, Q.c g a' x * (lead Q g₀ π u (Q.go g a' x) + R * T) := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (by
          have := ahead_mono (Q := Q) (f := lead Q g₀ π u) (f' := fun _ => lead Q g₀ π u (Q.go g a' x) + R * T) (fun g' => by linarith [h g' (Q.go g a' x)]) g a
          rwa [ahead_const] at this) (Q.nn _ _ _)
      _ = _ := by simp only [ahead, mul_add, sum_add_distrib, ← sum_mul, Q.one, one_mul]
  have := h1 g a'; have := h2 g a
  simp only [worth]; linarith

/-- **A critic wrong by `ε` over one act is wrong by `(1 + T) ε` in the worths**, up to a number at each place. -/
theorem one_act (hπ : IsWay π) (hH : Settles Q π T) (h1 : ∀ g a, lo ≤ u g a) (h2 : ∀ g a, u g a ≤ lo + R) {q : G → A → ℝ} {K : ℝ} (hK : ∀ g, |∑ a, π g a * q g a| ≤ K)
    (hq : ∀ g a, |q g a + c - (u g a + ahead Q (fun g => ∑ a, π g a * q g a) g a)| ≤ ε) : ∃ b, ∀ g a, |q g a - worth Q g₀ π u g a - b| ≤ (1 + T) * ε := by
  haveI : Nonempty G := ⟨g₀⟩
  obtain ⟨⟨M, m1⟩, -, ⟨c', m3⟩, -⟩ := lead_spec (g₀ := g₀) hπ hH h1 h2
  set V : G → ℝ := fun g => ∑ a, π g a * q g a with hV
  set ld := lead Q g₀ π u with hld
  have hd : ∀ g, (V g + -1 * ld g) + (c - c') = ∑ a, π g a * (q g a + c - (u g a + ahead Q V g a)) + push Q π (fun g => V g + -1 * ld g) g := fun g => by
    have h := m3 g
    have e : ∑ a, π g a * (q g a + c - (u g a + ahead Q V g a)) = V g + c - (∑ a, π g a * u g a + push Q π V g) := by
      simp only [mul_sub, mul_add, sum_sub_distrib, sum_add_distrib, ← sum_mul, hπ.one, one_mul, push, hV]
    rw [push_add, push_mul, e]; linarith
  have he := fun g => mean_mem (lo := -ε) (R := 2 * ε) hπ (fun g a => (abs_le.1 (hq g a)).1) (fun g a => by linarith [(abs_le.1 (hq g a)).2]) g
  have hs := hH.even (M := K + M) (fun g => by
    have := abs_le.1 (hK g); have := abs_le.1 (m1 g); exact abs_le.2 ⟨by linarith, by linarith⟩) hd (fun g => (he g).1) (fun g => (he g).2)
  set d : G → ℝ := fun g => V g + -1 * ld g with hdd
  have bd : BddAbove (Set.range d) := ⟨d g₀ + 2 * ε * T, by rintro _ ⟨g, rfl⟩; linarith [hs g g₀]⟩
  have mid : ∀ g, |d g - ((⨆ g, d g) - ε * T)| ≤ ε * T := fun g => by
    have a1 := le_ciSup bd g
    have a2 : (⨆ g, d g) ≤ d g + 2 * ε * T := ciSup_le fun g' => by linarith [hs g' g]
    exact abs_le.2 ⟨by linarith, by linarith⟩
  refine ⟨(⨆ g, d g) - ε * T - c, fun g a => ?_⟩
  have a1 := abs_le.1 (ahead_within (Q := Q) mid g a)
  have a2 := abs_le.1 (hq g a)
  rw [hdd, ahead_add, ahead_mul] at a1
  simp only [worth]
  exact abs_le.2 ⟨by linarith [a1.1, a2.1], by linarith [a1.2, a2.2]⟩

/-- Not come home in `n` acts. -/
noncomputable def away (Q : Map G A X) (π : G → A → ℝ) (b : G) : ℕ → G → ℝ
  | 0 => fun _ => 1
  | n + 1 => push Q π (off b (away Q π b n))

/-- **Mixing over `m` acts is enough**: home within `m` acts by a chance `q`, from anywhere, and the time is `m / q`. No single act need mix. -/
theorem home_in (hπ : IsWay π) {b : G} {m : ℕ} {q : ℝ} (hq : 0 < q) (h : ∀ g, away Q π b m g ≤ 1 - q) : Home Q π (m / q) := by
  have w : ∀ n g, 0 ≤ away Q π b n g ∧ away Q π b n g ≤ 1 := by
    intro n
    induction n with
    | zero => exact fun _ => ⟨zero_le_one, le_rfl⟩
    | succ n ih => exact fun g => ⟨by rw [← push_const (Q := Q) hπ 0 g]; exact push_mono hπ (fun g => by unfold off; split_ifs; exacts [le_rfl, (ih g).1]) g, by
        rw [← push_const (Q := Q) hπ 1 g]; exact push_mono hπ (fun g => by unfold off; split_ifs; exacts [zero_le_one, (ih g).2]) g⟩
  have s : ∀ n g, 1 + push Q π (off b fun g => ∑ i ∈ range n, away Q π b i g) g = (∑ i ∈ range n, away Q π b i g) + away Q π b n g := by
    intro n
    induction n with
    | zero => intro g; simp only [range_zero, sum_empty, away, zero_add]; rw [show off b (fun _ : G => (0 : ℝ)) = fun _ => 0 by funext g; simp [off], push_const hπ, add_zero]
    | succ n ih => intro g; simp only [sum_range_succ]; rw [off_add, push_add, ← add_assoc, ih]; rfl
  refine ⟨b, fun g => q⁻¹ * ∑ i ∈ range m, away Q π b i g, fun g => ⟨mul_nonneg (inv_nonneg.2 hq.le) (sum_nonneg fun i _ => (w i g).1), ?_⟩, fun g => ?_⟩
  · rw [div_eq_inv_mul]
    refine mul_le_mul_of_nonneg_left ((sum_le_sum fun i _ => (w i g).2).trans (by simp)) (inv_nonneg.2 hq.le)
  · rw [off_mul, push_mul]
    have h1 := s m g
    have h2 := mul_le_mul_of_nonneg_left (h g) (inv_nonneg.2 hq.le)
    have e : q⁻¹ * (1 - q) = q⁻¹ - 1 := by rw [mul_sub, inv_mul_cancel₀ hq.ne', mul_one]
    have h3 : push Q π (off b fun g => ∑ i ∈ range m, away Q π b i g) g = (∑ i ∈ range m, away Q π b i g) + away Q π b m g - 1 := by linarith
    rw [h3, mul_sub, mul_add, mul_one]; linarith

open Classical in
/-- The chance that the way leaves a place by its next act. -/
noncomputable def leaves (Q : Map G A X) (π : G → A → ℝ) (g : G) : ℝ := push Q π (fun z => if z = g then 0 else 1) g

/-- **What it shuts out**: two places the way seldom leaves. If each is left by a chance `ε` at most, `T` is `1 / (2 ε)` at least; if never, there is no `T`. -/
theorem no_rest (hπ : IsWay π) (hS : Settles Q π T) {g g' : G} (hne : g ≠ g') {ε : ℝ} (h : leaves Q π g ≤ ε) (h' : leaves Q π g' ≤ ε) : 1 ≤ 2 * ε * T := by
  classical
  obtain ⟨f, ⟨M, fM⟩, -, c, hf⟩ := hS.lead (e := fun z => if z = g then 1 else 0) (K := 1) (fun z => by split_ifs <;> norm_num) g
  have hT := hS.nonneg g
  have hs := hS.even (lo := 0) (s := 1) fM hf (fun z => by split_ifs <;> norm_num) (fun z => by split_ifs <;> norm_num)
  have up : ∀ z, push Q π f z ≤ f z + T * leaves Q π z := fun z => by
    rw [leaves, ← push_mul, ← push_const (Q := Q) hπ (f z) z, ← push_add]
    refine push_mono hπ (fun y => ?_) z
    split_ifs with e
    · rw [e]; linarith
    · linarith [hs y z]
  have dn : ∀ z, f z ≤ push Q π f z + T * leaves Q π z := fun z => by
    rw [leaves, ← push_mul, ← push_add]
    nth_rw 1 [← push_const (Q := Q) hπ (f z) z]
    refine push_mono hπ (fun y => ?_) z
    split_ifs with e
    · rw [e]; linarith
    · linarith [hs z y]
  have h1 := hf g; have h2 := hf g'
  rw [ite_eq_left rfl] at h1; rw [ite_eq_right hne.symm] at h2
  linarith [up g', dn g, mul_le_mul_of_nonneg_left h hT, mul_le_mul_of_nonneg_left h' hT]
end Worths

section One
variable {k : Type*} [Fintype k] [DecidableEq k] {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B lo R E η T : ℝ} {N : ℕ} {g₀ : G}

/-- **One policy, moved at every act by its own critic.** Paid by the hope, whose memory is written at every act; the step of the weights is told `N` and `T`. The other is any agent, on any record, told the world. -/
theorem one_state [Nonempty k] (hN : 0 < N) (hA : 2 ≤ Fintype.card A) (hv : 0 < v) (hY : 0 < Y) (hR : 0 < R) (hT : 0 ≤ T) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    (hη : η = 2 * √(Real.log (Fintype.card A) / (N * (1 / 2 + T))) / (R * (1 + T)))
    (hH : ∀ n h, Some (life W (filter φ v ζ E lo R) (worth Q g₀) η) N (g₀, (1, 0), 0) n h → Settles Q (force η h.2.2) T)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (life W (filter φ v ζ E lo R) (worth Q g₀) η) (fun _ _ => ()) N (g₀, (1, 0), 0) ≤
      (R * (nats k B v N / Real.log 2) + 2 * √(N * (v * E * (nats k B v N / Real.log 2))) + 2 * N * ζ) + 2 * T * (√B * (Y + ζ) * √(N * (nats k B v N / v)) + 3 / 2 * (√E * √B) * nats k B v N)
      + R * (1 + T) * √(N * (1 / 2 + T) * Real.log (Fintype.card A)) + (4 * (R * T) + 2 * R) := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hl : 0 < Real.log (Fintype.card A) := Real.log_pos (by exact_mod_cast hA)
  have hη0 : 0 < η := by rw [hη]; positivity
  have cl : ∀ μ g a, lo ≤ (filter φ v ζ E lo R).hope μ g a := fun _ _ _ => cut_low _ _ _
  have ch : ∀ μ g a, (filter φ v ζ E lo R).hope μ g a ≤ lo + R := fun _ _ _ => cut_top hR.le _
  have h := filtered (tell := worth Q g₀) (κ := R * (1 + T)) (δ := fun _ _ => 0) hη0 hN hv hY hr' hc hS hB hE hlo hhi hH
    (fun n h hh g a a' => worth_spread (force_way _ _) (hH _ _ hh) (cl _) (ch _) g a a') (fun n h _ g => ⟨0, fun a => by simp⟩) C σ hx
  refine h.trans (le_of_eq ?_)
  rw [toll_const, mul_zero, mul_zero, add_zero]
  have e : Real.log (Fintype.card A) / η + N * (η * (R * (1 + T)) ^ 2 * (1 / 8 + T / 4)) = R * (1 + T) * √(N * (1 / 2 + T) * Real.log (Fintype.card A)) := by
    set l := Real.log (Fintype.card A) with hld
    set z := √(l / (N * (1 / 2 + T))) with hz
    have hz0 : 0 < z := by positivity
    have z1 : l = z ^ 2 * (N * (1 / 2 + T)) := by rw [hz, Real.sq_sqrt (by positivity)]; field_simp
    have z2 : √(N * (1 / 2 + T) * l) = z * (N * (1 / 2 + T)) := by
      rw [z1, show N * (1 / 2 + T) * (z ^ 2 * (N * (1 / 2 + T))) = (z * (N * (1 / 2 + T))) ^ 2 by ring]; exact Real.sqrt_sq (by positivity)
    rw [z2, hη]; nth_rw 1 [z1]; field_simp; ring
  rw [e]
end One

/-! ### A critic wrong only where the agent all but never is -/

section Unmet

/-- Two places. At `false` one act stays, the other goes to `true`; from there every act leads back. No chance. -/
def road : Map Bool Bool Unit := ⟨fun _ _ _ => 1, fun g a _ => !g && a, fun _ _ _ => zero_le_one, fun _ _ => by simp⟩
/-- Staying pays `3/4`, going nothing; at the far place one act pays `2` and the other nothing. -/
noncomputable def fare (g a : Bool) : ℝ := if g then (if a then 2 else 0) else if a then 0 else 3 / 4
noncomputable def town : World road Unit := ⟨fun _ _ _ => 1, fun g a _ => fare g a, fun g a _ => !g && a, fun _ _ _ => zero_le_one, fun _ _ => by simp, fun _ _ _ => rfl⟩
/-- A mind that knows the pay from birth. -/
noncomputable def sure : Mind Bool Bool Unit := ⟨fun _ _ _ _ => (), fun _ => fare, fun _ _ => False⟩
/-- A critic told the worths, exact at the first place; at the far one it takes all acts for the same. -/
noncomputable def blind : Critic Bool Bool := fun π u g a => if g then 0 else worth road false π u g a

variable {η : ℝ}
local notation "lf" => life town sure blind η
local notation "go" => fun (_ : ℕ) (_ : Rec Bool Bool Unit) => ()

lemma road_push (π : Bool → Bool → ℝ) (f : Bool → ℝ) (g) : push road π f g = π g true * f (!g) + π g false * f false := by
  cases g <;> simp [push, ahead, road]

lemma road_ahead (f : Bool → ℝ) (g a) : ahead road f g a = f (!g && a) := by simp [ahead, road]

/-- Moves that are sure, and every way settles: no way gets lost on this road. One act does not mix it: who always goes changes places for ever. -/
lemma road_settles {π : Bool → Bool → ℝ} (w : IsWay π) : Settles road π 2 := by
  refine Home.settles w ⟨false, fun g => if g then 1 else 2, fun g => by cases g <;> norm_num, fun g => ?_⟩
  have h := w.one g
  rw [Fintype.sum_bool] at h
  rw [road_push]; cases g <;> simp [off]; linarith [w.nn false false]

lemma blind_gap {θ : Bool → Bool → ℝ} (h : θ true true = θ true false) : blind (force η θ) fare false true + 1 / 4 ≤ blind (force η θ) fare false false := by
  set π := force η θ with hπ
  have w := force_way η θ
  have p1 : ∀ g, π g true + π g false = 1 := fun g => by have := w.one g; rwa [Fintype.sum_bool] at this
  have p0 := w.nn false true; have p0' := w.nn false false
  have half : π true true = π true false := by simp only [hπ, force, soft, h]
  obtain ⟨-, -, ⟨c, hc⟩, -⟩ := lead_spec (g₀ := false) (u := fare) (lo := 0) (R := 2) w (road_settles w) (fun g a => by cases g <;> cases a <;> norm_num [fare]) (fun g a => by cases g <;> cases a <;> norm_num [fare])
  have c0 := hc false; have c1 := hc true
  rw [road_push, Fintype.sum_bool] at c0 c1
  simp only [fare, Bool.not_true, Bool.not_false, ite_true, ite_false, Bool.false_eq_true] at c0 c1
  have e1 : π true true = 1 / 2 := by linarith [p1 true]
  have e2 : π true false = 1 / 2 := by linarith [p1 true]
  have e3 := p1 false
  simp only [blind, Bool.false_eq_true, ite_false, worth, fare, ite_true, road_ahead, Bool.not_false, Bool.false_and, Bool.and_false, Bool.and_true]
  rw [← hπ] at c0 c1
  set x := lead road false π fare false
  set y := lead road false π fare true
  rw [e1, e2] at c1
  have e4 : π false false = 1 - π false true := by linarith
  rw [e4] at c0
  have e5 : y - x = 1 - c := by linarith
  have e6 : c * (1 + π false true) = 3 / 4 + π false true / 4 := by
    have : c = (1 - π false true) * (3 / 4) + π false true * (y - x) := by linarith
    rw [e5] at this; linarith
  have e7 : 1 / 2 ≤ c := by nlinarith
  linarith

lemma lf_toll (e : ℕ → Rec Bool Bool Unit → ℝ) (n : ℕ) (h : Rec Bool Bool Unit) : toll lf go e (n + 1) h =
    e n h + (force η h.2.2 h.1 true * toll lf go e n (!h.1, (), fun g a => h.2.2 g a + blind (force η h.2.2) fare g a) + force η h.2.2 h.1 false * toll lf go e n (false, (), fun g a => h.2.2 g a + blind (force η h.2.2) fare g a)) := by
  change e n h + ∑ z : Bool × Unit, _ = _
  rw [Fintype.sum_prod_type, Fintype.sum_bool]
  simp only [Finset.univ_unique, sum_singleton]
  congr 2
  · change force η h.2.2 h.1 true * 1 * _ = _
    rw [mul_one]; congr 2; change ((!h.1 && true), _, _) = _; rw [Bool.and_true]; rfl
  · change force η h.2.2 h.1 false * 1 * _ = _
    rw [mul_one]; congr 2; change ((!h.1 && false), _, _) = _; rw [Bool.and_false]; rfl

/-- It is almost never at the far place: about `4 / η` acts of any number. -/
lemma seldom (hη : 0 < η) : ∀ n (h : Rec Bool Bool Unit), h.2.2 true true = h.2.2 true false →
    toll lf go (fun _ h => if h.1 then 1 else 0) n h ≤ (if h.1 then 1 else 0) + (1 + 4 / η) * Real.exp (-(η * (h.2.2 false false - h.2.2 false true)))
  | 0, h, _ => by
    have : (0 : ℝ) ≤ if h.1 then 1 else 0 := by split_ifs <;> norm_num
    simp only [toll]; positivity
  | n + 1, h, hh => by
    rw [lf_toll]
    set h₁ : Rec Bool Bool Unit := (!h.1, (), fun g a => h.2.2 g a + blind (force η h.2.2) fare g a) with e1
    set h₂ : Rec Bool Bool Unit := (false, (), fun g a => h.2.2 g a + blind (force η h.2.2) fare g a) with e2
    have i1 := seldom hη n h₁ (by simp [e1, blind, hh])
    have i2 := seldom hη n h₂ (by simp [e2, blind, hh])
    set z := h.2.2 false false - h.2.2 false true with hz
    have gap := blind_gap (η := η) hh
    have K0 : 0 < 1 + 4 / η := by positivity
    have q1 : (1 + 4 / η) * Real.exp (-(η / 4)) ≤ 4 / η := by
      have := Real.add_one_le_exp (η / 4)
      rw [Real.exp_neg, ← div_eq_mul_inv, div_le_iff₀ (Real.exp_pos _)]
      calc 1 + 4 / η = 4 / η * (η / 4 + 1) := by field_simp
        _ ≤ _ := mul_le_mul_of_nonneg_left this (by positivity)
    have down : ∀ h' : Rec Bool Bool Unit, h'.2.2 = (fun g a => h.2.2 g a + blind (force η h.2.2) fare g a) → (1 + 4 / η) * Real.exp (-(η * (h'.2.2 false false - h'.2.2 false true))) ≤ 4 / η * Real.exp (-(η * z)) := fun h' e => by
      rw [e]
      have h1 : Real.exp (-(η * (h.2.2 false false + blind (force η h.2.2) fare false false - (h.2.2 false true + blind (force η h.2.2) fare false true)))) ≤ Real.exp (-(η / 4)) * Real.exp (-(η * z)) := by
        rw [← Real.exp_add]; refine Real.exp_le_exp.2 ?_
        have := mul_le_mul_of_nonneg_left gap hη.le
        rw [hz]; linarith
      refine (mul_le_mul_of_nonneg_left h1 K0.le).trans ?_
      rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right q1 (Real.exp_pos _).le
    have d1 := down h₁ rfl; have d2 := down h₂ rfl
    have w := force_way η h.2.2
    have p1 : force η h.2.2 h.1 true + force η h.2.2 h.1 false = 1 := by have := w.one h.1; rwa [Fintype.sum_bool] at this
    have p2 := w.nn h.1 true; have p3 := w.nn h.1 false
    have j1 := mul_le_mul_of_nonneg_left (i1.trans (add_le_add_right d1 _)) p2
    have j2 := mul_le_mul_of_nonneg_left (i2.trans (add_le_add_right d2 _)) p3
    simp only [e1, e2] at j1 j2 ⊢
    set D := 4 / η * Real.exp (-(η * z)) with hD
    have hD' : (1 + 4 / η) * Real.exp (-(η * z)) = Real.exp (-(η * z)) + D := by rw [hD]; ring
    rw [hD']
    have e4 : force η h.2.2 h.1 false = 1 - force η h.2.2 h.1 true := by linarith
    rcases hg : h.1 with _ | _
    · have p : force η h.2.2 false true ≤ Real.exp (-(η * z)) := by
        rw [force, soft, Fintype.sum_bool, div_le_iff₀ (by positivity), mul_add, ← Real.exp_add, ← Real.exp_add]
        have : -(η * z) + η * h.2.2 false false = η * h.2.2 false true := by rw [hz]; ring
        rw [this]; linarith [Real.exp_pos (-(η * z) + η * h.2.2 false true)]
      rw [hg] at j1 j2 e4
      simp only [Bool.not_false, ite_true, Bool.false_eq_true, ite_false] at j1 j2 ⊢
      rw [e4] at j2 ⊢; linarith
    · rw [hg] at j1 j2 e4
      simp only [Bool.not_true, ite_true, Bool.false_eq_true, ite_false] at j1 j2 ⊢
      rw [e4] at j2 ⊢; linarith [Real.exp_pos (-(η * z))]

lemma poor : ∀ n (h : Rec Bool Bool Unit), h.2.2 true true = h.2.2 true false → earn lf go n h ≤ 3 / 4 * n + if h.1 then 1 / 4 else 0
  | 0, h, _ => by simp only [earn]; split_ifs <;> norm_num
  | n + 1, h, hh => by
    have i1 := poor n (!h.1, (), fun g a => h.2.2 g a + blind (force η h.2.2) fare g a) (by simp [blind, hh])
    have i2 := poor n (false, (), fun g a => h.2.2 g a + blind (force η h.2.2) fare g a) (by simp [blind, hh])
    have w := force_way η h.2.2
    have p1 : force η h.2.2 h.1 true + force η h.2.2 h.1 false = 1 := by have := w.one h.1; rwa [Fintype.sum_bool] at this
    have p2 := w.nn h.1 true; have p3 := w.nn h.1 false
    have e : earn lf go (n + 1) h = force η h.2.2 h.1 true * (fare h.1 true + earn lf go n (!h.1, (), fun g a => h.2.2 g a + blind (force η h.2.2) fare g a)) + force η h.2.2 h.1 false * (fare h.1 false + earn lf go n (false, (), fun g a => h.2.2 g a + blind (force η h.2.2) fare g a)) := by
      change ∑ z : Bool × Unit, _ = _
      rw [Fintype.sum_prod_type, Fintype.sum_bool]
      simp only [Finset.univ_unique, sum_singleton]
      congr 1
      · change force η h.2.2 h.1 true * 1 * (fare h.1 true + _) = _
        rw [mul_one]; congr 3; change ((!h.1 && true), _, _) = _; rw [Bool.and_true]; rfl
      · change force η h.2.2 h.1 false * 1 * (fare h.1 false + _) = _
        rw [mul_one]; congr 3; change ((!h.1 && false), _, _) = _; rw [Bool.and_false]; rfl
    rw [e]
    have j1 := mul_le_mul_of_nonneg_left (add_le_add_left i1 (fare h.1 true)) p2
    have j2 := mul_le_mul_of_nonneg_left (add_le_add_left i2 (fare h.1 false)) p3
    have e4 : force η h.2.2 h.1 false = 1 - force η h.2.2 h.1 true := by linarith
    push_cast
    rcases hg : h.1 with _ | _
    · rw [hg] at j1 j2 e4 p2 p3
      simp only [fare, Bool.not_false, ite_true, Bool.false_eq_true, ite_false] at j1 j2 ⊢
      rw [e4] at j2 ⊢; linarith
    · have half : force η h.2.2 true true = force η h.2.2 true false := by simp only [force, soft, hh]
      rw [hg] at j1 j2 e4 p2 p3
      simp only [fare, Bool.not_true, ite_true, Bool.false_eq_true, ite_false] at j1 j2 ⊢
      have h5 : force η h.2.2 true true = 1 / 2 := by linarith
      have h6 : force η h.2.2 true false = 1 / 2 := by linarith
      rw [h5] at j1 ⊢; rw [h6] at j2 ⊢; linarith

/-- The same places, for one who goes back and forth. -/
noncomputable def walk : Life Bool Bool Unit := { p := town.p, pay := town.pay, next := town.come, nn := town.nn, one := town.one }
lemma walk_earn : ∀ (n : ℕ) (g : Bool), (n : ℝ) - (if g then 0 else 1) ≤ earn walk (fun _ _ => true) n g
  | 0, g => by simp only [earn]; split_ifs <;> norm_num
  | n + 1, g => by
    have h := walk_earn n (!g)
    have e : earn walk (fun _ _ => true) (n + 1) g = fare g true + earn walk (fun _ _ => true) n (!g) := by
      change ∑ z : Unit, _ = _
      simp only [Finset.univ_unique, sum_singleton]
      change 1 * (fare g true + _) = _
      rw [one_mul]; congr 2; change (!g && true) = _; rw [Bool.and_true]
    rw [e]; push_cast
    cases g <;> simp only [Bool.not_true, Bool.not_false, ite_true, Bool.false_eq_true, ite_false, fare] at h ⊢ <;> linarith

/-- **Errors where one all but never is can cost a part of every act.** The pay is known, the critic is exact at the place the agent stays at, and the far place, where it is wrong, is met `1 + 4 / η` times at most; the loss is `N / 4 - 1` at least. -/
theorem unmet (hη : 0 < η) (N : ℕ) :
    toll lf go (fun _ h => if h.1 then 1 else 0) N (false, (), 0) ≤ 1 + 4 / η ∧ (N : ℝ) / 4 - 1 ≤ earn walk (fun _ _ => true) N false - earn lf go N (false, (), 0) := by
  constructor
  · simpa using seldom hη N (false, (), 0) rfl
  · have h1 := walk_earn N false
    have h2 := poor (η := η) N (false, (), 0) rfl
    simp only [Bool.false_eq_true, ite_false] at h1 h2; linarith
end Unmet
end SlowActs
end Bamdp

#print axioms Bamdp.SlowActs.slow
#print axioms Bamdp.SlowActs.filtered
#print axioms Bamdp.SlowActs.one_state
#print axioms Bamdp.SlowActs.Home.settles
#print axioms Bamdp.SlowActs.Mixes.settles
#print axioms Bamdp.SlowActs.home_in
#print axioms Bamdp.SlowActs.no_rest
#print axioms Bamdp.SlowActs.one_act
#print axioms Bamdp.SlowActs.road_settles
#print axioms Bamdp.SlowActs.unmet
