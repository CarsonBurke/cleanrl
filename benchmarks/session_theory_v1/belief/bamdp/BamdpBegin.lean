import BamdpCourse

/-!
# When practice has to begin

The earner makes `u k` in its `k`-th episode and rises only by its own episodes. An episode earns, uses the best skill found, or practises.

* `practise_first`: if a find pays at least what the earner ever makes, every episode of the earner before the find costs `G - u k`; if nothing is found, the order does not matter. So earning first is worth nothing in itself. Its only use is to learn how much can be risked.
* `slowed`: on a course that rises by less and less (`Slowing`), `x` of `N` episodes make at least the share `x (x - 1) / (N (N - 1))` of the pay, with equality on a line from 0.
* `thirds`: earning, practising and using the best find in equal shares, from the start, is within a factor 12 of never practising and within 5 of `G N` if `12 n ≤ N`, for all `N ≥ 60`, without knowing the course, `N`, `n` or `G`.
* `safe`, `begins`, `one_rule`: leave the earner when all episodes away from it, each charged at the most the earner may still come to as seen now, are at most `α` times what is sure in the time left. Never practising then makes at most `(1 + α)` times as much, and the rule
  begins by itself after about `3 / α` episodes of the earner (for `t ≤ N / 2`), without a set start. `N` is known here.

**From below.**
* `late_earner`: without some assumption on the earner's course one episode away can cost everything.
* `rising_price`: on a line from 0, keeping `1 / c` of never practising leaves room for a share of about `1 - 1 / √c` of the life, and a find that takes more is missed, whatever it pays.

What it does not say.
* The factors on the side of the find need `n` to be a small share of `N`. By `rising_price` some such limit cannot be avoided; the constants are crude.
* Skills do not move by the earner's episodes. If they do, `BamdpIncumbent`'s `looks` is the case, and earning first is worth more than here.
* No noise, no lots, a find is kept.
No claim that anything here is new.
-/

open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace Begin
open Incumbent Course
variable {I O : Type*}

/-- Earn with the earner, use the best skill found, or practise. -/
inductive Do where | earn | use | practise
  deriving DecidableEq

/-- Episodes of the earner, practices with what they showed, uses of the best skill found, pay. -/
structure Life (I O : Type*) where
  own : ℕ
  seen : List (I × O)
  used : ℕ
  got : ℝ

/-- Episodes away from the earner. -/
def Life.away (s : Life I O) : ℕ := s.seen.length + s.used

variable (u : ℕ → ℝ) (val : O → ℝ) (R : List (I × O) → I) (ω : I → ℕ → O)

/-- One episode. The earner makes `u k` in its `k`-th episode; `R` names the skill to practise. -/
noncomputable def step (s : Life I O) : Do → Life I O
  | .earn => ⟨s.own + 1, s.seen, s.used, s.got + u s.own⟩
  | .use => ⟨s.own, s.seen, s.used + 1, s.got + best val s.seen⟩
  | .practise => ⟨s.own, (R s.seen, ω (R s.seen) (tries (R s.seen) s.seen)) :: s.seen, s.used, s.got + val (ω (R s.seen) (tries (R s.seen) s.seen))⟩

/-- The life of the agent `act`. -/
noncomputable def live (act : ℕ → Life I O → Do) : ℕ → Life I O
  | 0 => ⟨0, [], 0, 0⟩
  | t + 1 => step u val R ω (live act t) (act t (live act t))

variable {u val R ω} {act : ℕ → Life I O → Do} {N : ℕ}

lemma clock : ∀ t, (live u val R ω act t).own + (live u val R ω act t).away = t
  | 0 => rfl
  | t + 1 => by
    have := clock t
    rw [live]; cases act t (live u val R ω act t) <;> simp only [step, Life.away, List.length_cons] at this ⊢ <;> omega

lemma live_hist : ∀ t, (live u val R ω act t).seen = hist tape R ω (live u val R ω act t).seen.length
  | 0 => rfl
  | t + 1 => by
    have ih := live_hist t
    rw [live]; cases act t (live u val R ω act t) with
    | earn => exact ih
    | use => exact ih
    | practise => simp only [step, List.length_cons, hist]; rw [← ih]; rfl

lemma live_got (hu : ∀ k, 0 ≤ u k) (hv : ∀ o, 0 ≤ val o) : ∀ t, ∑ k ∈ Finset.range (live u val R ω act t).own, u k ≤ (live u val R ω act t).got
  | 0 => by simp [live]
  | t + 1 => by
    have ih := live_got hu hv t
    rw [live]; cases act t (live u val R ω act t) with
    | earn => simp only [step, Finset.sum_range_succ]; linarith
    | use => exact ih.trans (le_add_of_nonneg_right (best_nonneg _))
    | practise => exact ih.trans (le_add_of_nonneg_right (hv _))

/-- Pay grows. -/
lemma got_mono (hu : ∀ k, 0 ≤ u k) (hv : ∀ o, 0 ≤ val o) : Monotone fun t => (live u val R ω act t).got := monotone_nat_of_le_succ fun t => by
  rw [live]; cases act t (live u val R ω act t) with
  | earn => exact le_add_of_nonneg_right (hu _)
  | use => exact le_add_of_nonneg_right (best_nonneg _)
  | practise => exact le_add_of_nonneg_right (hv _)

/-! ### Which first -/

/-- **Practise first, if a find pays more than the earner ever makes.** Let nothing have paid until time `T`, and nothing ever pay more than `G`. Practising
first, with as many practices, makes `G` in all other episodes. The agent makes less than that by at least `G - u k` for each of the earner's episodes before `T`. If nothing is ever found the order does not matter: the earner has had the same number of episodes. -/
theorem practise_first (hu : ∀ k, 0 ≤ u k) {G : ℝ} (hG : ∀ k, u k ≤ G) (hv : ∀ o, val o ≤ G) {T : ℕ} (hT : T ≤ N) (h0 : best val (live u val R ω act T).seen = 0) (hv0 : ∀ o, 0 ≤ val o) :
    (live u val R ω act N).got + ∑ k ∈ Finset.range (live u val R ω act T).own, (G - u k) ≤ G * (N - (live u val R ω act T).seen.length) := by
  have hG0 : 0 ≤ G := (hu 0).trans (hG 0)
  have hbest : ∀ H : List (I × O), best val H ≤ G := by
    intro H; induction H with
    | nil => exact hG0
    | cons e H ih => exact max_le ih (hv _)
  have h1 : ∀ t, best val (live u val R ω act t).seen = 0 → (live u val R ω act t).got = ∑ k ∈ Finset.range (live u val R ω act t).own, u k := by
    intro t
    induction t with
    | zero => intro _; simp [live]
    | succ t ih =>
      rw [live]; cases act t (live u val R ω act t) with
      | earn => intro h; simp only [step, Finset.sum_range_succ]; rw [ih h]
      | use => intro h; simp only [step] at h ⊢; rw [ih h, h, add_zero]
      | practise =>
        intro h; simp only [step, best] at h ⊢
        have h2 := le_antisymm ((le_max_left _ _).trans h.le) (best_nonneg _)
        have h3 := le_antisymm ((le_max_right _ _).trans h.le) (hv0 _)
        rw [ih h2, h3, add_zero]
  have h2 : ∀ n, (live u val R ω act (T + n)).got ≤ (live u val R ω act T).got + G * n := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [← add_assoc, live]; push_cast
      cases act (T + n) (live u val R ω act (T + n)) with
      | earn => simp only [step]; linarith [hG (live u val R ω act (T + n)).own]
      | use => simp only [step]; linarith [hbest (live u val R ω act (T + n)).seen]
      | practise => simp only [step]; linarith [hv (ω (R (live u val R ω act (T + n)).seen) (tries (R (live u val R ω act (T + n)).seen) (live u val R ω act (T + n)).seen))]
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le hT
  have h3 := h2 n
  rw [h1 T h0] at h3
  have h4 := clock (u := u) (val := val) (R := R) (ω := ω) (act := act) T
  have h5 : ((live u val R ω act T).own : ℝ) + (live u val R ω act T).seen.length ≤ T := by rw [Life.away] at h4; exact_mod_cast (by omega : (live u val R ω act T).own + (live u val R ω act T).seen.length ≤ T)
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul]; push_cast
  have := mul_le_mul_of_nonneg_left h5 hG0
  linarith

/-! ### What the earner loses by having fewer episodes -/

lemma last_step {u : ℕ → ℝ} (h0 : 0 ≤ u 0) (hu : u ∈ Slowing) : ∀ n : ℕ, (n + 1) * (u (n + 1) - u n) ≤ u (n + 1)
  | 0 => by simpa using h0
  | n + 1 => by
    have ih := last_step h0 hu n
    have := hu.2 (Nat.le_succ n)
    simp only at this; push_cast
    have := mul_le_mul_of_nonneg_left this (by positivity : (0 : ℝ) ≤ n + 1); linarith

/-- **The slowed earner.** On a course that rises by less and less, `x` of `N` episodes make at least the share `x (x - 1) / (N (N - 1))` of the pay. Equality for a course that rises evenly from 0. -/
theorem slowed {u : ℕ → ℝ} (h0 : 0 ≤ u 0) (hu : u ∈ Slowing) {x : ℕ} : ∀ n, x ≤ n → (x : ℝ) * (x - 1) * ∑ k ∈ Finset.range n, u k ≤ n * (n - 1) * ∑ k ∈ Finset.range x, u k := by
  have hnn : ∀ k, 0 ≤ u k := fun k => h0.trans (hu.1 (Nat.zero_le _))
  have key : ∀ n : ℕ, ((n : ℝ) - 1) * u n ≤ 2 * ∑ k ∈ Finset.range n, u k := by
    intro n; induction n with
    | zero => simp; exact h0
    | succ n ih =>
      have := last_step h0 hu n
      rw [Finset.sum_range_succ]; push_cast; linarith
  intro n
  induction n with
  | zero => intro h; obtain rfl := Nat.le_zero.1 h; simp
  | succ n ih =>
    intro h
    rcases Nat.le_succ_iff.1 h with h1 | rfl
    · have ih := ih h1
      have hs : 0 ≤ ∑ k ∈ Finset.range x, u k := Finset.sum_nonneg fun k _ => hnn k
      rcases Nat.lt_or_ge n 2 with h2 | h2
      · have hx : (x : ℝ) * (x - 1) = 0 := by have : x = 0 ∨ x = 1 := by omega
                                              rcases this with rfl | rfl <;> simp
        rw [hx, zero_mul]; push_cast; exact mul_nonneg (by rw [add_sub_cancel_right]; positivity) hs
      · have h3 : (2 : ℝ) ≤ n := by exact_mod_cast h2
        have hx : (0 : ℝ) ≤ x * (x - 1) := by
          rcases Nat.eq_zero_or_pos x with rfl | hx
          · simp
          · have : (1 : ℝ) ≤ x := by exact_mod_cast hx
            exact mul_nonneg (by linarith) (by linarith)
        have h4 : ((n : ℝ) - 1) * ∑ k ∈ Finset.range (n + 1), u k ≤ (n + 1) * ∑ k ∈ Finset.range n, u k := by rw [Finset.sum_range_succ]; linarith [key n]
        have h5 := mul_le_mul_of_nonneg_left h4 hx
        have h6 := mul_le_mul_of_nonneg_left ih (by linarith : (0 : ℝ) ≤ n + 1)
        refine le_of_mul_le_mul_left ?_ (by linarith : (0 : ℝ) < n - 1)
        push_cast; linarith
    · exact le_rfl

/-! ### Thirds -/

/-- Earn, practise and use the best find in equal shares: always what was done least. -/
def Thirds (act : ℕ → Life I O → Do) : Prop := ∀ t s,
  (act t s = .earn → s.own ≤ s.seen.length ∧ s.own ≤ s.used) ∧ (act t s = .practise → s.seen.length ≤ s.own ∧ s.seen.length ≤ s.used) ∧ (act t s = .use → s.used ≤ s.own ∧ s.used ≤ s.seen.length)

theorem thirds_exists : ∃ act : ℕ → Life I O → Do, Thirds act := by
  refine ⟨fun _ s => if s.own ≤ s.seen.length ∧ s.own ≤ s.used then .earn else if s.seen.length ≤ s.used then .practise else .use, fun t s => ?_⟩
  simp only; split_ifs <;> simp <;> omega

lemma thirds_close (h : Thirds act) (t : ℕ) : (live u val R ω act t).own ≤ (live u val R ω act t).seen.length + 1 ∧ (live u val R ω act t).own ≤ (live u val R ω act t).used + 1 ∧
    (live u val R ω act t).seen.length ≤ (live u val R ω act t).own + 1 ∧ (live u val R ω act t).seen.length ≤ (live u val R ω act t).used + 1 ∧
    (live u val R ω act t).used ≤ (live u val R ω act t).own + 1 ∧ (live u val R ω act t).used ≤ (live u val R ω act t).seen.length + 1 := by
  induction t with
  | zero => simp [live]
  | succ t ih =>
    obtain ⟨h1, h2, h3⟩ := h t (live u val R ω act t)
    rw [live]
    cases hc : act t (live u val R ω act t) with
    | earn => have := h1 hc; simp only [step]; omega
    | use => have := h3 hc; simp only [step]; omega
    | practise => have := h2 hc; simp only [step, List.length_cons]; omega

/-- Uses of a find: all but the first `b`. -/
lemma uses {G : ℝ} (hG : 0 ≤ G) (hu : ∀ k, 0 ≤ u k) (hv : ∀ o, 0 ≤ val o) {n b : ℕ} (hf : ∃ s < n, Hit (fun o => G ≤ val o) R ω s)
    (hb : ∀ t, act t (live u val R ω act t) = .use → (live u val R ω act t).seen.length < n → (live u val R ω act t).used + 1 ≤ b) :
    ∀ t, G * ((live u val R ω act t).used - b) ≤ (live u val R ω act t).got
  | 0 => by simp only [live]; push_cast; have := mul_nonneg hG (b.cast_nonneg (α := ℝ)); linarith
  | t + 1 => by
    have ih := uses hG hu hv hf hb t
    have h1 := hb t
    have h2 := live_hist (u := u) (val := val) (R := R) (ω := ω) (act := act) t
    have h3 := live_got (u := u) (val := val) (R := R) (ω := ω) (act := act) hu hv t
    rw [live]
    set s := live u val R ω act t
    cases hc : act t s with
    | earn => exact ih.trans (le_add_of_nonneg_right (hu _))
    | practise => exact ih.trans (le_add_of_nonneg_right (hv _))
    | use =>
      simp only [step]; push_cast
      rcases Nat.lt_or_ge s.seen.length n with h4 | h4
      · have h5 : (s.used : ℝ) + 1 ≤ b := by exact_mod_cast h1 hc h4
        have h6 : 0 ≤ s.got := (Finset.sum_nonneg fun k _ => hu k).trans h3
        exact (mul_nonpos_of_nonneg_of_nonpos hG (by linarith)).trans (add_nonneg h6 (best_nonneg _))
      · obtain ⟨j, hj, h5⟩ := hf
        have : G ≤ best val s.seen := by rw [h2]; exact best_hist (hj.trans_le h4) h5
        linarith

/-- **Both within a fixed factor, with nothing known.** The earner's course rises by less and less; a skill pays `G` within the first `n` practices; both are unknown, and so are `N` and `G`. In equal shares the agent makes at least a twelfth of what never
practising makes, and, if `12 n ≤ N`, a fifth of `G N`, which no agent gets more of from the skill. For every `N ≥ 60`, by one and the same rule. -/
theorem thirds (h : Thirds act) (h0 : 0 ≤ u 0) (hu : u ∈ Slowing) (hv : ∀ o, 0 ≤ val o) (hN : 60 ≤ N) : ∑ k ∈ Finset.range N, u k ≤ 12 * (live u val R ω act N).got ∧
    ∀ (G : ℝ) (n : ℕ), 0 ≤ G → 12 * n ≤ N → (∃ s < n, Hit (fun o => G ≤ val o) R ω s) → G * N ≤ 5 * (live u val R ω act N).got := by
  have hnn : ∀ k, 0 ≤ u k := fun k => h0.trans (hu.1 (Nat.zero_le _))
  have h1 := thirds_close (u := u) (val := val) (R := R) (ω := ω) h N
  have h2 := clock (u := u) (val := val) (R := R) (ω := ω) (act := act) N
  rw [Life.away] at h2
  constructor
  · have h3 := live_got (R := R) (ω := ω) (act := act) hnn hv N
    have hx : N ≤ 3 * (live u val R ω act N).own + 2 := by omega
    set x := (live u val R ω act N).own
    have h4 := slowed h0 hu N (by omega : x ≤ N)
    have hN' : (60 : ℝ) ≤ N := by exact_mod_cast hN
    have hx' : (N : ℝ) ≤ 3 * x + 2 := by exact_mod_cast hx
    have h5 : (N : ℝ) * (N - 1) ≤ 12 * (x * (x - 1)) := by nlinarith
    have hs : 0 ≤ ∑ k ∈ Finset.range N, u k := Finset.sum_nonneg fun k _ => hnn k
    have hp : (0 : ℝ) < N * (N - 1) := by nlinarith
    refine le_of_mul_le_mul_left ?_ hp
    calc (N : ℝ) * (N - 1) * ∑ k ∈ Finset.range N, u k ≤ 12 * (x * (x - 1)) * ∑ k ∈ Finset.range N, u k := mul_le_mul_of_nonneg_right h5 hs
      _ = 12 * (x * (x - 1) * ∑ k ∈ Finset.range N, u k) := by ring
      _ ≤ 12 * (N * (N - 1) * (live u val R ω act N).got) := by have := h4.trans (mul_le_mul_of_nonneg_left h3 hp.le); linarith
      _ = _ := by ring
  · intro G n hG hn hf
    have h3 := uses (act := act) (b := n + 1) hG hnn hv hf (fun t _ h4 => by have := thirds_close (u := u) (val := val) (R := R) (ω := ω) h t; omega) N
    have h4 : N ≤ 5 * ((live u val R ω act N).used - (n + 1)) := by omega
    have h5 : n + 1 ≤ (live u val R ω act N).used := by omega
    have h6 : (N : ℝ) ≤ 5 * ((live u val R ω act N).used - (n + 1 : ℕ)) := by rw [← Nat.cast_sub h5]; exact_mod_cast h4
    have := mul_le_mul_of_nonneg_left h6 hG; linarith

/-! ### One rule that begins by itself -/

/-- **The test, on present knowledge.** All episodes away from the earner so far, with this one, each charged at the most that the earner may still come to as seen now. -/
def Test (v : ℕ → ℝ) (N : ℕ) (α C : ℝ) (t : ℕ) (s : Life I O) : Prop := (s.away + 1) * (rising v N).hi s.own ≤ C + α * (v (s.own + 1) * ((N : ℝ) - t - 1))

variable {v : ℕ → ℝ} {α C : ℝ}

/-- **Safe beside a rising earner.** If every episode away from the earner passes the test, never practising makes at most `(1 + α)` times what the agent makes, plus `C`. -/
theorem safe (h0 : 0 ≤ v 0) (hs : v ∈ Slowing) (hv : ∀ o, 0 ≤ val o) (hα : 0 ≤ α) (hC : 0 ≤ C) (ha : ∀ t s, act t s ≠ .earn → Test v N α C t s) :
    ∑ k ∈ Finset.range N, v (k + 1) ≤ (1 + α) * (live (fun k => v (k + 1)) val R ω act N).got + C := by
  have hE := rising_fair h0 hs.1 hs.2 N
  have hnn : ∀ k, 0 ≤ v (k + 1) := fun k => h0.trans (hs.1 (Nat.zero_le _))
  set L := live (fun k => v (k + 1)) val R ω act with hL
  have hg : ∀ t, 0 ≤ (L t).got := fun t => (Finset.sum_nonneg fun k _ => hnn k).trans (live_got (u := fun k => v (k + 1)) hnn hv t)
  have key : ∀ t ≤ N, ∃ k ≤ (L t).own, (L t).away * (rising v N).hi k ≤ C + α * ((L t).got + v (k + 1) * ((N : ℝ) - t)) := by
    intro t
    induction t with
    | zero => intro _; exact ⟨0, le_rfl, by simp only [hL, live, Life.away]; have := hnn 0; simp; positivity⟩
    | succ t ih =>
      intro ht
      obtain ⟨k, hk, h1⟩ := ih (by omega)
      have h2 := hg (t + 1)
      have h3 := ha t (L t)
      have hr : (0 : ℝ) ≤ (N : ℝ) - t - 1 := by have : ((t : ℝ) + 1) ≤ N := by exact_mod_cast ht
                                                linarith
      have haway : ∀ d, d ≠ Do.earn → act t (L t) = d → (L (t + 1)).own = (L t).own ∧ (L (t + 1)).away = (L t).away + 1 := by
        intro d hd hc
        rw [hL, live, ← hL, hc]; cases d with
        | earn => exact absurd rfl hd
        | use => exact ⟨rfl, by simp only [step, Life.away]; omega⟩
        | practise => exact ⟨rfl, by simp only [step, Life.away, List.length_cons]; omega⟩
      by_cases hc : act t (L t) = .earn
      · refine ⟨k, ?_, ?_⟩
        · rw [hL, live, ← hL, hc]; exact hk.trans (Nat.le_succ _)
        · have h4 : L (t + 1) = step (fun k => v (k + 1)) val R ω (L t) .earn := by rw [hL, live, ← hL, hc]
          rw [h4]; simp only [step, Life.away] at h1 ⊢; push_cast at h1 ⊢
          refine h1.trans (add_le_add_right (mul_le_mul_of_nonneg_left ?_ hα) C)
          have := hs.1 (show k + 1 ≤ (L t).own + 1 by omega)
          linarith
      · obtain ⟨h5, h6⟩ := haway _ hc rfl
        refine ⟨(L t).own, h5.ge, ?_⟩
        rw [h6]; push_cast
        refine (h3 hc).trans (add_le_add_right (mul_le_mul_of_nonneg_left ?_ hα) C)
        linarith
  obtain ⟨k, hk, h1⟩ := key N le_rfl
  have h2 := live_got (u := fun k => v (k + 1)) (R := R) (ω := ω) (act := act) hnn hv N
  have h3 := clock (u := fun k => v (k + 1)) (val := val) (R := R) (ω := ω) (act := act) N
  rw [← hL] at h2 h3
  have h4 : ∑ j ∈ Finset.Ico (L N).own N, v (j + 1) ≤ (L N).away * (rising v N).hi k := by
    refine (Finset.sum_le_card_nsmul _ _ ((rising v N).hi k) fun j hj => ?_).trans (le_of_eq ?_)
    · rw [Finset.mem_Ico] at hj; exact hE.le_hi k j (hk.trans hj.1) hj.2
    · rw [Nat.card_Ico, nsmul_eq_mul, show N - (L N).own = (L N).away by omega]
  rw [← Finset.sum_range_add_sum_Ico _ (by omega : (L N).own ≤ N)]
  rw [sub_self, mul_zero, add_zero] at h1
  linarith

/-- **It begins by itself.** An agent that leaves the earner whenever the test allows it has, at every time `t`, left it for at least about `α k (N - t) / (N + k)` episodes, `k` those of the earner. For `t ≤ N / 2` that is `α k / 3`, so the first practice comes
after about `3 / α` episodes of the earner, and a share of about `α / (3 + α)` of the time goes away from it. Nothing is known of the course but that it slows down. -/
theorem begins (h0 : 0 ≤ v 0) (hs : v ∈ Slowing) (hα : 0 ≤ α) (hC : 0 ≤ C) (ha : ∀ t s, Test v N α C t s → act t s ≠ .earn) :
    ∀ t ≤ N, α * ((live (fun k => v (k + 1)) val R ω act t).own * ((N : ℝ) - t)) ≤ ((live (fun k => v (k + 1)) val R ω act t).away + 1) * (N + (live (fun k => v (k + 1)) val R ω act t).own)
  | 0, _ => by simp only [live, Life.away]; simp
  | t + 1, ht => by
    have ih := begins h0 hs hα hC ha t (by omega)
    have h1 := ha t (live (fun k => v (k + 1)) val R ω act t)
    have hr : (0 : ℝ) ≤ (N : ℝ) - t - 1 := by have : ((t : ℝ) + 1) ≤ N := by exact_mod_cast ht
                                              linarith
    rw [live]
    set s := live (fun k => v (k + 1)) val R ω act t
    have hback : ∀ b : ℝ, (s.away : ℝ) + 1 ≤ b → α * (s.own * ((N : ℝ) - (t + 1 : ℕ))) ≤ b * (N + s.own) := by
      intro b hb
      have e1 : α * ((s.own : ℝ) * ((N : ℝ) - (t + 1 : ℕ))) ≤ α * (s.own * ((N : ℝ) - t)) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (by push_cast; linarith) (Nat.cast_nonneg _)) hα
      exact e1.trans (ih.trans (mul_le_mul_of_nonneg_right hb (by positivity)))
    cases hc : act t s with
    | use => simp only [step, Life.away] at hback ⊢; push_cast at hback ⊢; exact hback _ (by linarith)
    | practise => simp only [step, Life.away, List.length_cons] at hback ⊢; push_cast at hback ⊢; exact hback _ (by linarith)
    | earn =>
      have h2 : ¬ Test v N α C t s := fun h => h1 h hc
      rw [Test, not_le] at h2
      simp only [step, Life.away] at h2 ⊢; push_cast at h2 ⊢
      set k := s.own
      have h3 := last_step h0 hs k
      have hvk : 0 ≤ v (k + 1) := h0.trans (hs.1 (Nat.zero_le _))
      have hk : (0 : ℝ) < k + 1 := by positivity
      have h4 : (k + 1) * (rising v N).hi k ≤ v (k + 1) * (N + (k + 1)) := by
        simp only [rising]; have := mul_le_mul_of_nonneg_left h3 (N.cast_nonneg : (0 : ℝ) ≤ N); linarith
      by_contra h5
      push Not at h5
      have h6 := mul_le_mul_of_nonneg_left h4 (by positivity : (0 : ℝ) ≤ (s.seen.length : ℝ) + s.used + 1)
      have h7 := mul_le_mul_of_nonneg_left h5.le hvk
      have h8 := mul_lt_mul_of_pos_left h2 hk
      have h9 : 0 ≤ (k + 1) * C := by positivity
      linarith

/-- There is an agent as `safe` and `one_rule` ask for. -/
theorem rule_exists (v : ℕ → ℝ) (N : ℕ) (α C : ℝ) : ∃ act : ℕ → Life I O → Do, (∀ t s, act t s ≠ .earn ↔ Test v N α C t s) ∧
    ∀ t s, (act t s = .practise → s.seen.length ≤ s.used) ∧ (act t s = .use → s.used < s.seen.length) := by
  refine ⟨fun t s => if Test v N α C t s then if s.seen.length ≤ s.used then .practise else .use else .earn, fun t s => ?_, fun t s => ?_⟩
  · simp only; split_ifs <;> simp_all
  · simp only; split_ifs <;> simp_all

/-- **One rule for both.** The agent leaves the earner whenever the test allows it, and away from it takes practice and uses of the best find in turn. By `safe` never practising makes at most `(1 + α)` times as much, plus `C`. If a skill pays `G` within the first
`n` practices, twice its pay is at least `G ((α t - 3) / (3 + α) - 1 - 2 n)` for every `t ≤ N / 2`: a fixed share of `G N`, as long as `n` is a small enough share of `N`. -/
theorem one_rule (h0 : 0 ≤ v 0) (hs : v ∈ Slowing) (hv : ∀ o, 0 ≤ val o) (hα : 0 ≤ α) (hC : 0 ≤ C) (ha : ∀ t s, Test v N α C t s → act t s ≠ .earn)
    (hturn : ∀ t s, (act t s = .practise → s.seen.length ≤ s.used) ∧ (act t s = .use → s.used < s.seen.length)) {G : ℝ} (hG : 0 ≤ G) {n t : ℕ} (hf : ∃ s < n, Hit (fun o => G ≤ val o) R ω s) (ht : 2 * t ≤ N) :
    G * ((α * t - 3) / (3 + α) - 1 - 2 * n) ≤ 2 * (live (fun k => v (k + 1)) val R ω act N).got := by
  have hnn : ∀ k, 0 ≤ v (k + 1) := fun k => h0.trans (hs.1 (Nat.zero_le _))
  have h1 := begins (val := val) (R := R) (ω := ω) (act := act) h0 hs hα hC ha t (by omega)
  have h2 := uses (u := fun k => v (k + 1)) (act := act) (b := n) hG hnn hv hf (fun t h3 h4 => by have := (hturn t _).2 h3; omega) t
  have h3 : (live (fun k => v (k + 1)) val R ω act t).got ≤ _ := got_mono (R := R) (ω := ω) (act := act) hnn hv (by omega : t ≤ N)
  have h4 := clock (u := fun k => v (k + 1)) (val := val) (R := R) (ω := ω) (act := act) t
  have h5 : ∀ t, (live (fun k => v (k + 1)) val R ω act t).seen.length ≤ (live (fun k => v (k + 1)) val R ω act t).used + 1 := by
    intro t; induction t with
    | zero => simp [live]
    | succ t ih =>
      have := (hturn t (live (fun k => v (k + 1)) val R ω act t)).1
      rw [live]; cases hc : act t (live (fun k => v (k + 1)) val R ω act t) with
      | earn => exact ih
      | use => simp only [step]; omega
      | practise => have := this hc; simp only [step, List.length_cons]; omega
  have h5 := h5 t
  set s := live (fun k => v (k + 1)) val R ω act t
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · obtain rfl : t = 0 := by omega
    have : (live (fun k => v (k + 1)) val R ω act 0).got = 0 := rfl
    rw [this, mul_zero]
    refine mul_nonpos_of_nonneg_of_nonpos hG ?_
    have : (α * ((0 : ℕ) : ℝ) - 3) / (3 + α) ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by simp) (by linarith)
    have := n.cast_nonneg (α := ℝ); linarith
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have ht' : 2 * (t : ℝ) ≤ N := by exact_mod_cast ht
  have h4' : (s.own : ℝ) + s.away = t := by exact_mod_cast h4
  have hown : (s.own : ℝ) ≤ t := by have := s.away.cast_nonneg (α := ℝ); linarith
  have h6 : α * s.own ≤ 3 * (s.away + 1) := by
    refine le_of_mul_le_mul_right ?_ hN'
    have e1 : α * (s.own * N) ≤ α * (s.own * (2 * ((N : ℝ) - t))) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (by linarith) (Nat.cast_nonneg _)) hα
    have e2 : ((s.away : ℝ) + 1) * (2 * (N + s.own)) ≤ (s.away + 1) * (3 * N) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    linarith
  have h7 : (α * t - 3) / (3 + α) ≤ s.away := by rw [div_le_iff₀ (by linarith), ← h4']; linarith
  have h8 : (s.away : ℝ) ≤ 2 * s.used + 1 := by rw [Life.away]; exact_mod_cast (by omega : s.seen.length + s.used ≤ 2 * s.used + 1)
  have h9 := mul_le_mul_of_nonneg_left (show (α * t - 3) / (3 + α) - 1 - 2 * n ≤ 2 * (s.used - n) by linarith) hG
  linarith

/-! ### What no rule can do -/

section Below
variable [Fintype I] {𝒞 : I → Set (ℕ → O)} {good : O → Prop} {M : ℕ}

omit [Fintype I] in
/-- Where nothing pays the agent has what the earner's episodes make. -/
lemma empty_got (h0 : ∀ i k, val (ω i k) = 0) : ∀ t, best val (live u val R ω act t).seen = 0 ∧ (live u val R ω act t).got = ∑ k ∈ Finset.range (live u val R ω act t).own, u k
  | 0 => by simp [live, best]
  | t + 1 => by
    obtain ⟨h1, h2⟩ := empty_got h0 t
    rw [live]; cases act t (live u val R ω act t) with
    | earn => exact ⟨h1, by simp only [step, Finset.sum_range_succ, h2]⟩
    | use => exact ⟨h1, by simp only [step, h1, h2, add_zero]⟩
    | practise => exact ⟨by simp [step, best, h1, h0], by simp only [step, h0, h2, add_zero]⟩

omit [Fintype I] in
/-- **An earner that breaks through late.** Its course is flat until its last episode. Whoever leaves it for a single episode makes nothing where no skill pays; never practising makes 1. So some assumption such as `Slowing` is needed for a factor. -/
theorem late_earner (h0 : ∀ i k, val (ω i k) = 0) (h1 : 1 ≤ (live (fun k => if k + 1 < N then 0 else 1) val R ω act N).away) (hN : 0 < N) :
    (live (fun k => if k + 1 < N then 0 else 1) val R ω act N).got = 0 ∧ ∑ k ∈ Finset.range N, (if k + 1 < N then (0 : ℝ) else 1) = 1 := by
  have h2 := clock (u := fun k => if k + 1 < N then 0 else 1) (val := val) (R := R) (ω := ω) (act := act) N
  constructor
  · rw [(empty_got h0 N).2]
    exact Finset.sum_eq_zero fun k hk => ite_eq_left (by have := Finset.mem_range.1 hk; omega)
  · obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hN.ne'
    rw [Finset.sum_range_succ, Finset.sum_eq_zero fun k hk => ite_eq_left (by have := Finset.mem_range.1 hk; omega)]; simp

/-- **The price beside an earner that rises evenly from 0.** An agent that makes at least the part `1 / c` of never practising where nothing pays has less than `n` practices there, if `c (N - n) (N - n - 1) < N (N - 1)`. If it takes `n = ∑ tested` practices to rule the skills out,
some skill has a course in its class that pays by practice number `M`, and there the agent makes no more than the earner. The share of life that care allows is about `1 - 1 / √c`, against `1 - 1 / c` beside an earner that stays as it is. -/
theorem rising_price {c : ℝ} (hc0 : 0 ≤ c) (h0 : ∀ i k, val (ω i k) = 0) (hbad : ∀ i k, ¬ good (ω i k)) (hc : ∑ k ∈ Finset.range N, (k : ℝ) ≤ c * (live (fun k => (k : ℝ)) val R ω act N).got)
    (hn : ∑ i, tested (𝒞 i) good (ω i) M ≤ N) (hW : c * ((N - ∑ i, tested (𝒞 i) good (ω i) M : ℕ) * ((N - ∑ i, tested (𝒞 i) good (ω i) M : ℕ) - 1)) < (N : ℝ) * (N - 1)) :
    ∃ i, ∃ c' ∈ 𝒞 i, (∃ j ≤ M, good (c' j)) ∧ (live (fun k => (k : ℝ)) val R (Function.update ω i c') act N).got ≤ ∑ k ∈ Finset.range N, (k : ℝ) := by
  have hsum : ∀ n : ℕ, 2 * ∑ k ∈ Finset.range n, (k : ℝ) = n * (n - 1) := by
    intro n; induction n with
    | zero => simp
    | succ n ih => rw [Finset.sum_range_succ, mul_add, ih]; push_cast; ring
  set L := live (fun k => (k : ℝ)) val R ω act with hL
  have hck : ∀ t, (L t).own + (L t).away = t := clock
  have hlen : (L N).seen.length < ∑ i, tested (𝒞 i) good (ω i) M := by
    by_contra h
    push Not at h
    have h1 : (L N).own ≤ N - ∑ i, tested (𝒞 i) good (ω i) M := by have := hck N; rw [Life.away] at this; omega
    have h2 : ∑ k ∈ Finset.range (L N).own, (k : ℝ) ≤ ∑ k ∈ Finset.range (N - ∑ i, tested (𝒞 i) good (ω i) M), (k : ℝ) := Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono h1) fun k _ _ => Nat.cast_nonneg k
    rw [(empty_got h0 N).2] at hc
    have h3 := mul_le_mul_of_nonneg_left h2 hc0
    have h4 := hsum N
    have h5 := hsum (N - ∑ i, tested (𝒞 i) good (ω i) M)
    rw [← h5, ← h4] at hW; linarith
  obtain ⟨i, c', h1, h2, h3, -⟩ := tested_needed R ω hbad hlen
  refine ⟨i, c', h1, h2, ?_⟩
  have hmono : Monotone fun t => (L t).seen.length := monotone_nat_of_le_succ fun t => by
    rw [hL, live]; cases act t (live (fun k => (k : ℝ)) val R ω act t) <;> simp [step]
  have key : ∀ t ≤ N, live (fun k => (k : ℝ)) val R (Function.update ω i c') act t = L t := by
    intro t
    induction t with
    | zero => intro _; rfl
    | succ t ih =>
      intro ht
      have ih := ih (by omega)
      have hl : (L (t + 1)).seen.length ≤ (L N).seen.length := hmono ht
      have hs : (L t).seen = hist tape R ω (L t).seen.length := live_hist t
      rw [hL, live] at hl
      rw [hL, live, live, ih, ← hL]
      rw [← hL] at hl
      cases hc : act t (L t) with
      | earn => rfl
      | use => rfl
      | practise =>
        rw [hc] at hl
        simp only [step, List.length_cons] at hl
        have h5 := hist_prefix h3 _ hl
        rw [hist, hist, hist_prefix h3 _ (by omega), ← hs] at h5
        have h6 : Function.update ω i c' (R (L t).seen) (tries (R (L t).seen) (L t).seen) = ω (R (L t).seen) (tries (R (L t).seen) (L t).seen) := congrArg Prod.snd (List.cons.inj h5).1
        simp only [step]; rw [h6]
  rw [key N le_rfl, (empty_got h0 N).2]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (show (L N).own ≤ N by have := hck N; omega)) fun k _ _ => Nat.cast_nonneg k

end Below

end Begin
end Practice
end Bamdp

#print axioms Bamdp.Practice.Begin.practise_first
#print axioms Bamdp.Practice.Begin.slowed
#print axioms Bamdp.Practice.Begin.thirds_exists
#print axioms Bamdp.Practice.Begin.thirds
#print axioms Bamdp.Practice.Begin.safe
#print axioms Bamdp.Practice.Begin.begins
#print axioms Bamdp.Practice.Begin.rule_exists
#print axioms Bamdp.Practice.Begin.one_rule
#print axioms Bamdp.Practice.Begin.late_earner
#print axioms Bamdp.Practice.Begin.rising_price
