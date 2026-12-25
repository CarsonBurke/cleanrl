import BamdpRollout

/-!
# Practice beside a self that already earns

There is an earner with a course of its own: `u k` in its `k`-th episode, moved only by its own episodes. An episode earns, with the earner or with the best skill found, or practises a skill. A practice shows its pay; what
practices do to the skills may depend on the time and on all practices so far, unless a theorem says otherwise. All statements are about each single world, without a prior and without forecasts.

**The rule.** The debt grows with each practice by the level (the most the earner may still come to, or the best pay found) less what the practice paid. Practise only if the debt, with the next practice charged in full, is
at most `α` times the pay that is sure in the episodes left, plus an amount `C` (`Test`). There is no stopping time in it: the right side falls as the life runs out.

**Both wishes.**
* `never_much_worse`: the earner left alone for the whole life makes at most `(1 + α)` times what the agent makes, plus `C`, whatever the skills do and whichever are practised. The improvement that the earner misses is counted.
* `taken_up`: if a practice has paid `G` by time `T`, at least what the earner may still come to, then `G (N - T)` is at most `(1 + α)` times what the agent makes, plus `C`.
* `practises`: the rule practises in each of the first `n` episodes if `n (h + α) ≤ α N`; `h = 1` for an earner that stays as it is, else how much more than its sure pay it may come to.
* `signs`: with the two piles of `BamdpRollout`, `m` practices to a signal, `M` to the pay and `F` skills that signal, a skill is found within `2 K (m + 1) + 2 F (M + 1) + 4` practices if the allowance reaches for them.

**What cannot be had together.**
* `share_spent`: who makes at least `(a N - C) / (1 + α)` where nothing pays, practises there at most `(α a N + C) / (a (1 + α))` times. It holds for every `N`, so also at every time if the promise is made at every time.
* `price_of_care`, `signs_needed`: if this allowance does not reach (`K Z / (c₁ + (K - 1) c₂)` practices, or `(K - F) m + F M` with signals), some skill is never found, however much it would pay.
* `too_late`: after the share `α / (1 + α)` of the life, a find of `(1 + α)` times the earner's pay no longer makes up for a search that earned nothing. So `1 + α` is the smallest rise worth a full search, and is to be chosen.

**Shared growth.** Skill `g` moves `c₁` per practice of its own, `c₂` per practice of another, `c₀` per episode of earning, and pays from `Z` on.
* `shared_found`, `rounds`: practice in turn finds it within `K Z / (c₁ + (K - 1) c₂) + 2 K` practices, at most `Z / c₂ + 2 K`. `missed`: fewer than `K Z / (c₁ + (K - 1) c₂)` do not find it (`c₀ = 0`), whoever chooses.
* `looks`: if life itself moves the skills, practice every `r` episodes finds the skill within `2 r K` episodes after it can pay, for about `T / r` practices.
* `numbers`: an instance of the rule and the lower bound: found at 74, missed at 77.

What it does not say.
* Pay is seen without noise, and a skill once found keeps the best pay it has shown. Both are needed for `best` to be sure pay.
* The agents of the lower bounds act without lots, and see of a practice its pay (and in `signs_needed` the signal). One that sees how far a skill has come, and knows what that means, is not covered. In `signs_needed` the choice of skill
  may depend on the practices so far only; when to practise is free.
* `N` is known, and all practice may come first. `practises` gives nothing if the earner has no sure pay at the start; the rule then earns first.
* `never_much_worse` needs an upper estimate of the earner's course that holds (`Earner.Fair`; `rising_fair` for a course that rises by less and less). With a loose one the rule practises less.
* `c₁, c₂, c₀` are the same for all skills and do not change. `Z`, the way to go until pay, is not measured by a rate.
* Between the bounds with signals there is a factor of about 2 if few skills show the sign and up to about 4 otherwise, as in `BamdpRollout`.

The promise against a known earner and the additive price for it are those of conservative bandits (Wu, Shariff, Lattimore, Szepesvari, arXiv 1602.04282), there with noise, arms that stay as they are, and the promise at every time.
No claim that anything here is new.
-/

open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace Incumbent
variable {I O : Type*}

/-- A life so far: episodes of the earner, practices with what they showed (newest first), debt, pay. -/
structure State (I O : Type*) where
  own : ℕ
  seen : List (I × O)
  debt : ℝ
  got : ℝ

/-- What the earner makes after `k` episodes of its own (`u k`), and what the agent holds for sure (`lo k`) and possible (`hi k`) of its pay from then on. -/
structure Earner where
  u : ℕ → ℝ
  lo : ℕ → ℝ
  hi : ℕ → ℝ

variable (E : Earner) (val : O → ℝ) (w : ℕ → List (I × O) → I → O)

/-- The best pay that any practice has shown. -/
noncomputable def best : List (I × O) → ℝ
  | [] => 0
  | e :: H => max (best H) (val e.2)

/-- Pay per episode that is sure from now on without practice. -/
noncomputable def hand (s : State I O) : ℝ := if E.hi s.own ≤ best val s.seen then best val s.seen else E.lo s.own

/-- What a practice is charged against: the most that the earner may still come to, or the best skill found. -/
noncomputable def level (s : State I O) : ℝ := max (E.hi s.own) (best val s.seen)

/-- One episode. `none`: earn, with the best skill found if it pays at least what the earner may still come to, otherwise with the earner, which then has one more episode of its own. `some i`: practise `i`. -/
noncomputable def step (t : ℕ) (s : State I O) : Option I → State I O
  | none => if E.hi s.own ≤ best val s.seen then ⟨s.own, s.seen, s.debt, s.got + best val s.seen⟩ else ⟨s.own + 1, s.seen, s.debt, s.got + E.u s.own⟩
  | some i => ⟨s.own, (i, w t s.seen i) :: s.seen, s.debt + max 0 (level E val s - val (w t s.seen i)), s.got + val (w t s.seen i)⟩

/-- The life of the agent `act` in world `w`. -/
noncomputable def life (act : ℕ → State I O → Option I) : ℕ → State I O
  | 0 => ⟨0, [], 0, 0⟩
  | t + 1 => step E val w t (life act t) (act t (life act t))

/-- **The rule's test.** Practise only if the debt, with this practice charged in full, is at most `α` times what is sure in the episodes left after it, plus an amount `C`. -/
def Test (N : ℕ) (α C : ℝ) (t : ℕ) (s : State I O) : Prop := s.debt + level E val s ≤ C + α * (hand E val s * ((N : ℝ) - t - 1))

/-- The test is kept; which skill is practised, and whether every chance is used, is free. -/
def Careful (N : ℕ) (α C : ℝ) (act : ℕ → State I O → Option I) : Prop := ∀ t s i, act t s = some i → Test E val N α C t s

/-- The estimates hold for the first `N` episodes of the earner. -/
structure Earner.Fair (E : Earner) (N : ℕ) : Prop where
  lo_nonneg : ∀ k, 0 ≤ E.lo k
  lo_mono : Monotone E.lo
  lo_le : ∀ k, E.lo k ≤ E.u k
  lo_hi : ∀ k, E.lo k ≤ E.hi k
  le_hi : ∀ k j, k ≤ j → j < N → E.u j ≤ E.hi k

variable {E val w} {N : ℕ} {α C : ℝ} {act : ℕ → State I O → Option I}

lemma best_nonneg : ∀ H : List (I × O), 0 ≤ best val H
  | [] => le_rfl
  | _ :: H => (best_nonneg H).trans (le_max_left _ _)

lemma hand_nonneg (hE : E.Fair N) (s : State I O) : 0 ≤ hand E val s := by
  rw [hand]; split_ifs; exacts [best_nonneg _, hE.lo_nonneg _]

lemma level_nonneg (s : State I O) : 0 ≤ level E val s := (best_nonneg _).trans (le_max_right _ _)

lemma lo_hand (hE : E.Fair N) (s : State I O) : E.lo s.own ≤ hand E val s := by
  rw [hand]; split_ifs with h; exacts [(hE.lo_hi _).trans h, le_rfl]

lemma hand_step (hE : E.Fair N) (t : ℕ) (s : State I O) (c : Option I) : hand E val s ≤ hand E val (step E val w t s c) := by
  cases c with
  | none =>
    by_cases h : E.hi s.own ≤ best val s.seen
    · simp [step, hand, h]
    · simp only [step, h, ite_false]
      refine le_trans ?_ (lo_hand hE _)
      simp only [hand, h, ite_false]; exact hE.lo_mono (Nat.le_succ _)
  | some i =>
    by_cases h : E.hi s.own ≤ best val s.seen
    · have h1 : E.hi s.own ≤ best val ((i, w t s.seen i) :: s.seen) := h.trans (le_max_left _ _)
      simp only [step, hand, h, h1, ite_true]; exact le_max_left _ _
    · have : hand E val s = E.lo s.own := by simp [hand, h]
      rw [this]; exact lo_hand hE (step E val w t s (some i))

lemma own_le : ∀ t, (life E val w act t).own ≤ t
  | 0 => le_rfl
  | t + 1 => by
    have := own_le t
    rw [life]; cases act t (life E val w act t) with
    | none => rw [step]; split_ifs <;> simp only <;> omega
    | some i => simp only [step]; omega

lemma got_nonneg (hE : E.Fair N) (hv : ∀ o, 0 ≤ val o) : ∀ t, 0 ≤ (life E val w act t).got
  | 0 => le_rfl
  | t + 1 => by
    have ih := got_nonneg hE hv t
    rw [life]; cases act t (life E val w act t) with
    | none =>
      rw [step]; split_ifs
      · exact add_nonneg ih (best_nonneg _)
      · exact add_nonneg ih ((hE.lo_nonneg _).trans (hE.lo_le _))
    | some i => exact add_nonneg ih (hv _)

/-- An episode without practice pays at least what was in hand. -/
lemma earn_ge (hE : E.Fair N) (t : ℕ) (s : State I O) : s.got + hand E val s ≤ (step E val w t s none).got ∧ (step E val w t s none).debt = s.debt := by
  rw [step, hand]; split_ifs
  · exact ⟨le_rfl, rfl⟩
  · exact ⟨add_le_add_right (hE.lo_le _) _, rfl⟩

/-- The debt is covered by what is earned, with what is still sure to come. -/
lemma covered (hE : E.Fair N) (hv : ∀ o, 0 ≤ val o) (hα : 0 ≤ α) (hC : 0 ≤ C) (ha : Careful E val N α C act) : ∀ t ≤ N,
    (life E val w act t).debt ≤ C + α * ((life E val w act t).got + hand E val (life E val w act t) * ((N : ℝ) - t))
  | 0, _ => by
    have h1 := hand_nonneg (val := val) hE (⟨0, [], 0, 0⟩ : State I O)
    have h2 : (0 : ℝ) ≤ N := N.cast_nonneg
    simp only [life, Nat.cast_zero, sub_zero, zero_add]; positivity
  | t + 1, ht => by
    have ih := covered hE hv hα hC ha t (by omega)
    have hm := hand_step (val := val) (w := w) hE t (life E val w act t) (act t (life E val w act t))
    have h3 := got_nonneg (w := w) (act := act) hE hv (t + 1)
    rw [life] at h3 ⊢
    set s := life E val w act t with hs
    have hr : (0 : ℝ) ≤ (N : ℝ) - ((t + 1 : ℕ) : ℝ) := by rw [sub_nonneg]; exact_mod_cast ht
    have hm' := mul_le_mul_of_nonneg_right hm hr
    push_cast at hr hm' ⊢
    cases hc : act t s with
    | none =>
      rw [hc] at hm'
      obtain ⟨h1, h2⟩ := earn_ge (val := val) (w := w) hE t s
      rw [h2]; refine ih.trans (add_le_add_right (mul_le_mul_of_nonneg_left ?_ hα) C)
      linarith
    | some i =>
      rw [hc] at hm' h3
      have h1 := ha t s i hc
      rw [Test] at h1
      have h2 : max 0 (level E val s - val (w t s.seen i)) ≤ level E val s := max_le (level_nonneg _) (by linarith [hv (w t s.seen i)])
      have h4 : (step E val w t s (some i)).debt ≤ s.debt + level E val s := add_le_add_right h2 _
      refine (h4.trans h1).trans (add_le_add_right (mul_le_mul_of_nonneg_left ?_ hα) C)
      linarith

/-- What is earned and the debt make up for never practising, at every time. -/
lemma made_up (hE : E.Fair N) : ∀ t ≤ N, ∑ k ∈ Finset.range (life E val w act t).own, E.u k + ∑ j ∈ Finset.Ico (N - (t - (life E val w act t).own)) N, E.u j ≤
    (life E val w act t).got + (life E val w act t).debt
  | 0, _ => by simp [life]
  | t + 1, ht => by
    have ih := made_up hE t (by omega)
    have ho := own_le (E := E) (val := val) (w := w) (act := act) t
    rw [life]
    set s := life E val w act t with hs
    have hnew : ∀ x, E.hi s.own ≤ x → ∑ k ∈ Finset.range s.own, E.u k + ∑ j ∈ Finset.Ico (N - (t + 1 - s.own)) N, E.u j ≤ s.got + s.debt + x := by
      intro x hx
      have h1 : N - (t - s.own) = N - (t + 1 - s.own) + 1 := by omega
      rw [Finset.sum_eq_sum_Ico_succ_bot (by omega : N - (t + 1 - s.own) < N), ← h1]
      have := hE.le_hi s.own (N - (t + 1 - s.own)) (by omega) (by omega)
      linarith
    cases act t s with
    | none =>
      rw [step]; split_ifs with h
      · have := hnew _ h; simp only; linarith
      · simp only
        rw [Finset.sum_range_succ, show t + 1 - (s.own + 1) = t - s.own by omega]; linarith
    | some i =>
      simp only [step]
      have h1 := hnew (val (w t s.seen i) + max 0 (level E val s - val (w t s.seen i))) (by
        have := le_max_right 0 (level E val s - val (w t s.seen i))
        have h2 : E.hi s.own ≤ level E val s := le_max_left _ _
        linarith)
      linarith

/-- **Never much worse than never practising.** Whatever the skills do, whichever are practised and when: the earner, left alone for the whole life, makes at most `(1 + α)` times what the agent makes, plus `C`.
The earner's own improvement, lost while practising, is counted. -/
theorem never_much_worse (hE : E.Fair N) (hv : ∀ o, 0 ≤ val o) (hα : 0 ≤ α) (hC : 0 ≤ C) (ha : Careful E val N α C act) :
    ∑ k ∈ Finset.range N, E.u k ≤ (1 + α) * (life E val w act N).got + C := by
  have h1 := covered (w := w) hE hv hα hC ha N le_rfl
  have h2 := made_up (val := val) (w := w) (act := act) hE N le_rfl
  have ho := own_le (E := E) (val := val) (w := w) (act := act) N
  rw [show N - (N - (life E val w act N).own) = (life E val w act N).own by omega, Finset.range_eq_Ico, Finset.sum_Ico_consecutive _ (Nat.zero_le _) ho, ← Finset.range_eq_Ico] at h2
  rw [sub_self, mul_zero, add_zero] at h1
  linarith

/-- **A find is taken up.** If by time `T` a practice has paid `G`, and the earner cannot come to more, then `G` in every episode after `T` is at most `(1 + α)` times what the agent makes, plus `C`. -/
theorem taken_up (hE : E.Fair N) (hv : ∀ o, 0 ≤ val o) (hα : 0 ≤ α) (hC : 0 ≤ C) (ha : Careful E val N α C act) {T : ℕ} (hT : T ≤ N) {G : ℝ}
    (hG : G ≤ best val (life E val w act T).seen) (hG' : E.hi (life E val w act T).own ≤ G) : G * (N - T) ≤ (1 + α) * (life E val w act N).got + C := by
  have key : ∀ n, T + n ≤ N → G ≤ best val (life E val w act (T + n)).seen ∧ E.hi (life E val w act (T + n)).own ≤ G ∧
      G * n ≤ (life E val w act (T + n)).got + (life E val w act (T + n)).debt := by
    intro n
    induction n with
    | zero =>
      intro _
      have h0 : ∀ t, 0 ≤ (life E val w act t).debt := by
        intro t; induction t with
        | zero => exact le_rfl
        | succ t ih =>
          rw [life]; cases act t (life E val w act t) with
          | none => rw [(earn_ge (w := w) hE t _).2]; exact ih
          | some i => exact add_nonneg ih (le_max_left _ _)
      exact ⟨hG, hG', by simpa using add_nonneg (got_nonneg hE hv T) (h0 T)⟩
    | succ n ih =>
      intro hn
      obtain ⟨h1, h2, h3⟩ := ih (by omega)
      rw [← add_assoc, life]
      set s := life E val w act (T + n)
      push_cast
      cases act (T + n) s with
      | none =>
        rw [step, ite_eq_left (h2.trans h1)]
        exact ⟨h1, h2, by simp only; linarith⟩
      | some i =>
        refine ⟨h1.trans (le_max_left _ _), h2, ?_⟩
        simp only [step]
        have h4 := le_max_right 0 (level E val s - val (w (T + n) s.seen i))
        have h5 : best val s.seen ≤ level E val s := le_max_right _ _
        linarith
  have h1 := covered (w := w) hE hv hα hC ha N le_rfl
  obtain ⟨-, -, h3⟩ := key (N - T) (by omega)
  rw [Nat.add_sub_cancel' hT, Nat.cast_sub hT] at h3
  rw [sub_self, mul_zero, add_zero] at h1
  linarith

/-! ### The rule uses its chances -/

/-- Practise whenever it is due and the test allows it, the skill that `R` names. -/
noncomputable def rule (E : Earner) (val : O → ℝ) (N : ℕ) (α C : ℝ) (due : ℕ → Prop) (R : List (I × O) → I) (t : ℕ) (s : State I O) : Option I :=
  if due t ∧ Test E val N α C t s then some (R s.seen) else none

lemma rule_careful (due : ℕ → Prop) (R : List (I × O) → I) : Careful E val N α C (rule E val N α C due R) := by
  intro t s i h
  rw [rule] at h; split_ifs at h with h1; exact h1.2

lemma best_mono (t : ℕ) (s : State I O) (c : Option I) : best val s.seen ≤ best val (step E val w t s c).seen := by
  cases c with
  | none => rw [step]; split_ifs <;> exact le_rfl
  | some i => exact le_max_left _ _

/-- If the earner never comes to more than `h` times what is sure at the start, a practice is charged at most `h` times what is in hand. -/
lemma level_le (hE : E.Fair N) {h : ℝ} (hh : 1 ≤ h) (hB : ∀ k, E.hi k ≤ h * E.lo 0) (s : State I O) : level E val s ≤ h * hand E val s := by
  have h0 := hand_nonneg (val := val) hE s
  have h1 : h * E.lo 0 ≤ h * hand E val s := mul_le_mul_of_nonneg_left ((hE.lo_mono (Nat.zero_le _)).trans (lo_hand hE s)) (by linarith)
  refine max_le ((hB _).trans h1) ?_
  by_cases h3 : E.hi s.own ≤ best val s.seen
  · rw [hand, ite_eq_left h3]; exact le_mul_of_one_le_left (best_nonneg _) hh
  · exact ((not_le.1 h3).le.trans (hB _)).trans h1

lemma debt_le (hE : E.Fair N) (hv : ∀ o, 0 ≤ val o) {h : ℝ} (hh : 1 ≤ h) (hB : ∀ k, E.hi k ≤ h * E.lo 0) :
    ∀ t, (life E val w act t).debt ≤ (life E val w act t).seen.length * (h * hand E val (life E val w act t))
  | 0 => by simp [life]
  | t + 1 => by
    have ih := debt_le hE hv hh hB t
    have hl := mul_le_mul_of_nonneg_left (hand_step (val := val) (w := w) hE t (life E val w act t) (act t (life E val w act t))) (by linarith : 0 ≤ h)
    rw [life]
    set s := life E val w act t
    cases hc : act t s with
    | none =>
      rw [hc] at hl
      have h1 : (step E val w t s none).seen = s.seen := by rw [step]; split_ifs <;> rfl
      rw [h1, (earn_ge (w := w) hE t s).2]; exact ih.trans (mul_le_mul_of_nonneg_left hl (Nat.cast_nonneg _))
    | some i =>
      rw [hc] at hl
      have h2 : max 0 (level E val s - val (w t s.seen i)) ≤ level E val s := max_le (level_nonneg _) (by linarith [hv (w t s.seen i)])
      have h3 : ((step E val w t s (some i)).seen.length : ℝ) = s.seen.length + 1 := by simp [step]
      have h4 := level_le (val := val) hE hh hB s
      rw [h3]
      calc (step E val w t s (some i)).debt ≤ s.debt + level E val s := add_le_add_right h2 _
        _ ≤ (s.seen.length + 1) * (h * hand E val s) := by linarith
        _ ≤ _ := mul_le_mul_of_nonneg_left hl (by positivity)

/-- When the test surely allows a practice. -/
lemma allowed (hE : E.Fair N) (hv : ∀ o, 0 ≤ val o) (hC : 0 ≤ C) {h : ℝ} (hh : 1 ≤ h) (hB : ∀ k, E.hi k ≤ h * E.lo 0) {t : ℕ}
    (ht : ((life E val w act t).seen.length + 1) * h ≤ α * ((N : ℝ) - t - 1)) : Test E val N α C t (life E val w act t) := by
  have h1 := debt_le (w := w) (act := act) hE hv hh hB t
  set s := life E val w act t
  have h0 := hand_nonneg (val := val) hE s
  have h2 := level_le (val := val) hE hh hB s
  have h3 := mul_le_mul_of_nonneg_right ht h0
  rw [Test]; linarith

/-- **How long the rule practises.** If the earner never comes to more than `h` times what is sure at the start, the rule practises in each of the first `n` episodes, for every `n` with `n (h + α) ≤ α N`. -/
theorem practises (hE : E.Fair N) (hv : ∀ o, 0 ≤ val o) (hα : 0 ≤ α) (hC : 0 ≤ C) {h : ℝ} (hh : 1 ≤ h) (hB : ∀ k, E.hi k ≤ h * E.lo 0) (R : List (I × O) → I) :
    ∀ n : ℕ, n * (h + α) ≤ α * N → (life E val w (rule E val N α C (fun _ => True) R) n).seen.length = n ∧ (life E val w (rule E val N α C (fun _ => True) R) n).own = 0
  | 0, _ => ⟨rfl, rfl⟩
  | n + 1, hn => by
    push_cast at hn
    obtain ⟨h2, h1⟩ := practises hE hv hα hC hh hB R n (by linarith)
    have h3 := allowed (α := α) (C := C) (w := w) (act := rule E val N α C (fun _ => True) R) hE hv hC hh hB (t := n) (by rw [h2]; linarith)
    rw [life]
    set s := life E val w (rule E val N α C (fun _ => True) R) n
    rw [show rule E val N α C (fun _ => True) R n s = some (R s.seen) from ite_eq_left ⟨trivial, h3⟩]
    exact ⟨by simp [step, h2], h1⟩

/-! ### Finding: skills taken in turn -/

section Turn
variable [Fintype I]

/-- Practise a skill that was practised least. -/
def InTurn (R : List (I × O) → I) : Prop := ∀ H j, tries (R H) H ≤ tries j H

lemma turn_exists [Nonempty I] : ∃ R : List (I × O) → I, InTurn R := by
  choose R hR using fun H : List (I × O) => Finite.exists_min fun j : I => tries j H
  exact ⟨R, hR⟩

/-- A list of practices that `R` could have made. -/
def By (R : List (I × O) → I) : List (I × O) → Prop
  | [] => True
  | e :: H => By R H ∧ e.1 = R H

lemma life_by (due : ℕ → Prop) (R : List (I × O) → I) : ∀ t, By R (life E val w (rule E val N α C due R) t).seen
  | 0 => trivial
  | t + 1 => by
    have ih := life_by due R t
    rw [life]
    set s := life E val w (rule E val N α C due R) t
    rw [rule]; split_ifs
    · exact ⟨ih, rfl⟩
    · rw [step]; split_ifs <;> exact ih

lemma turn_close {R : List (I × O) → I} (hR : InTurn R) : ∀ {H : List (I × O)}, By R H → ∀ i j, tries i H ≤ tries j H + 1
  | [], _, _, _ => Nat.zero_le _
  | e :: H, h, i, j => by
    have ih := turn_close hR h.1 i j
    have h1 := hR H j
    simp only [tries, h.2]
    split_ifs with h2 h3 h3 <;> first | omega | (subst h2; omega)

/-- After `(q + 1) K` practices in turn every skill had `q + 1`. -/
lemma turn_count {R : List (I × O) → I} (hR : InTurn R) {H : List (I × O)} (h : By R H) {q : ℕ} (hq : (q + 1) * Fintype.card I ≤ H.length) (i : I) : q + 1 ≤ tries i H := by
  by_contra h1
  have h2 : ∑ j, tries j H < ∑ _j : I, (q + 1) := Finset.sum_lt_sum (fun j _ => by have := turn_close hR h j i; omega) ⟨i, Finset.mem_univ _, by omega⟩
  rw [sum_tries] at h2; simp at h2; linarith [Nat.mul_comm (q + 1) (Fintype.card I)]

/-- What `g` shows when it comes to be practised with every skill at `q` practices or more. -/
lemma turn_found (hv : ∀ o, 0 ≤ val o) {due : ℕ → Prop} {R : List (I × O) → I} (hR : InTurn R) {g : I} {q : ℕ} {G : ℝ}
    (hw : ∀ t H, (∀ j, q ≤ tries j H) → G ≤ val (w t H g)) : ∀ t, q + 1 ≤ tries g (life E val w (rule E val N α C due R) t).seen → G ≤ best val (life E val w (rule E val N α C due R) t).seen
  | 0, h => absurd h (Nat.not_succ_le_zero _)
  | t + 1, h => by
    have ih := turn_found hv hR hw t (due := due)
    rw [life] at h ⊢
    set s := life E val w (rule E val N α C due R) t
    refine if h0 : q + 1 ≤ tries g s.seen then (ih h0).trans (best_mono t s _) else ?_
    by_cases hc : due t ∧ Test E val N α C t s
    · rw [rule, ite_eq_left hc] at h ⊢
      simp only [step, tries] at h
      split_ifs at h with h1
      · subst h1
        exact (hw t s.seen fun j => le_trans (by omega) (hR s.seen j)).trans (le_max_right _ _)
      · omega
    · rw [rule, ite_eq_right hc] at h
      have : (step E val w t s none).seen = s.seen := by rw [step]; split_ifs <;> rfl
      rw [this] at h; exact absurd h h0

/-- **Found and taken up.** Let some skill pay `G` as soon as every skill had `q` practices; how practices act on each other is free. If the allowance reaches for `(q + 1) K` practices, then `G` in every later episode
is at most `(1 + α)` times what the rule makes, plus `C`. The rule knows neither `q` nor `G` nor the skill. -/
theorem found (hE : E.Fair N) (hv : ∀ o, 0 ≤ val o) (hα : 0 ≤ α) (hC : 0 ≤ C) {h : ℝ} (hh : 1 ≤ h) (hB : ∀ k, E.hi k ≤ h * E.lo 0) {R : List (I × O) → I} (hR : InTurn R) {g : I} {q : ℕ} {G : ℝ}
    (hw : ∀ t H, (∀ j, q ≤ tries j H) → G ≤ val (w t H g)) (hG : E.hi 0 ≤ G) (hn : ((q + 1) * Fintype.card I : ℕ) * (h + α) ≤ α * N) :
    G * (N - ((q + 1) * Fintype.card I : ℕ)) ≤ (1 + α) * (life E val w (rule E val N α C (fun _ => True) R) N).got + C := by
  obtain ⟨h1, h2⟩ := practises (w := w) hE hv hα hC hh hB R _ hn
  have hN : (q + 1) * Fintype.card I ≤ N := by
    have : (((q + 1) * Fintype.card I : ℕ) : ℝ) * (h + α) ≤ N * (h + α) := hn.trans (by nlinarith [(N.cast_nonneg : (0 : ℝ) ≤ N)])
    exact_mod_cast le_of_mul_le_mul_right this (by linarith)
  exact taken_up hE hv hα hC (rule_careful _ R) hN (turn_found hv hR hw _ (turn_count hR (life_by _ R _) h1.ge g)) (by rw [h2]; exact hG)

end Turn

/-- An earner that always makes `a`, and is known to. -/
def flat (a : ℝ) : Earner := ⟨fun _ => a, fun _ => a, fun _ => a⟩

lemma flat_fair {a : ℝ} (ha : 0 ≤ a) (N : ℕ) : (flat a).Fair N := ⟨fun _ => ha, monotone_const, fun _ => le_rfl, fun _ => le_rfl, fun _ _ _ _ => le_rfl⟩

/-- An earner on a course `v` that rises by less and less: what it made last is sure, and it cannot rise faster than it just did. -/
def rising (v : ℕ → ℝ) (N : ℕ) : Earner := ⟨fun k => v (k + 1), fun k => v (k + 1), fun k => v (k + 1) + N * (v (k + 1) - v k)⟩

lemma rising_fair {v : ℕ → ℝ} (h0 : 0 ≤ v 0) (hv : Monotone v) (hc : Antitone fun k => v (k + 1) - v k) (N : ℕ) : (rising v N).Fair N := by
  refine ⟨fun k => h0.trans (hv (Nat.zero_le _)), fun i j h => hv (by omega), fun k => le_rfl, fun k => ?_, fun k j hkj hj => ?_⟩
  · have := mul_nonneg (N.cast_nonneg : (0 : ℝ) ≤ N) (sub_nonneg.2 (hv (Nat.le_succ k)))
    simp only [rising]; linarith
  · obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le hkj
    have key : ∀ n, v (k + n + 1) ≤ v (k + 1) + n * (v (k + 1) - v k) := by
      intro n; induction n with
      | zero => simp
      | succ n ih => have := hc (show k ≤ k + n + 1 by omega); push_cast; simp only [← add_assoc] at this ⊢; linarith
    have h1 : (n : ℝ) ≤ N := by exact_mod_cast (by omega : n ≤ N)
    have := mul_le_mul_of_nonneg_right h1 (sub_nonneg.2 (hv (Nat.le_succ k)))
    simp only [rising]; linarith [key n]

/-! ### Shared growth -/

/-- How far skill `g` has come at time `t` after the practices `H`: `c₁` per practice of its own, `c₂` per practice of another skill, `c₀` per episode of earning. -/
noncomputable def moved (c₁ c₂ c₀ : ℝ) (g : I) (t : ℕ) (H : List (I × Bool)) : ℝ := c₁ * tries g H + c₂ * (H.length - tries g H : ℕ) + c₀ * (t - H.length : ℕ)

/-- Only `g` ever pays, and once it has come as far as `Z`. The agent sees whether a practice paid. -/
noncomputable def shared (c₁ c₂ c₀ Z : ℝ) (g : I) (t : ℕ) (H : List (I × Bool)) (i : I) : Bool := decide (i = g ∧ Z ≤ moved c₁ c₂ c₀ g t H)

/-- What a practice pays. -/
def pays (G : ℝ) (o : Bool) : ℝ := if o then G else 0

lemma pays_nonneg {G : ℝ} (hG : 0 ≤ G) (o : Bool) : 0 ≤ pays G o := by cases o <;> simp [pays, hG]

section Shared
variable [Fintype I] {c₁ c₂ c₀ Z G a : ℝ}

/-- **Shared growth, the rule.** `K` skills in turn. `q` rounds with `q (c₁ + (K - 1) c₂) ≥ Z` and one more to look are enough. -/
theorem shared_found (hE : E.Fair N) (hα : 0 ≤ α) (hC : 0 ≤ C) {h : ℝ} (hh : 1 ≤ h) (hB : ∀ k, E.hi k ≤ h * E.lo 0) {R : List (I × Bool) → I} (hR : InTurn R) (h1 : 0 ≤ c₁) (h2 : 0 ≤ c₂) (h0 : 0 ≤ c₀) (g : I) {q : ℕ}
    (hG0 : 0 ≤ G) (hG : E.hi 0 ≤ G) (hq : Z ≤ q * (c₁ + (Fintype.card I - 1) * c₂)) (hn : ((q + 1) * Fintype.card I : ℕ) * (h + α) ≤ α * N) :
    G * (N - ((q + 1) * Fintype.card I : ℕ)) ≤ (1 + α) * (life E (pays G) (shared c₁ c₂ c₀ Z g) (rule E (pays G) N α C (fun _ => True) R) N).got + C := by
  refine found hE (pays_nonneg hG0) hα hC hh hB hR (g := g) (fun t H hH => ?_) hG hn
  have h3 : (Fintype.card I - 1) * q ≤ H.length - tries g H := by
    have h4 := sum_tries (H := H)
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ g)] at h4
    have h5 := Finset.card_nsmul_le_sum (Finset.univ.erase g) (fun i => tries i H) q fun i _ => hH i
    rw [Finset.card_erase_of_mem (Finset.mem_univ g), Finset.card_univ, smul_eq_mul] at h5
    omega
  have hK : 1 ≤ Fintype.card I := Fintype.card_pos_iff.2 ⟨g⟩
  have h3' : ((Fintype.card I : ℝ) - 1) * q ≤ (H.length - tries g H : ℕ) := by have := (Nat.cast_le (α := ℝ)).2 h3; push_cast [Nat.cast_sub hK] at this; exact this
  have h6 : (q : ℝ) ≤ tries g H := by exact_mod_cast hH g
  have h7 := mul_le_mul_of_nonneg_left h3' h2
  have h8 := mul_le_mul_of_nonneg_left h6 h1
  have h9 : 0 ≤ c₀ * (t - H.length : ℕ) := by positivity
  have : shared c₁ c₂ c₀ Z g t H g = true := by simp only [shared, decide_eq_true_eq, true_and, moved]; linarith
  rw [this]; exact le_of_eq (by simp [pays])

/-- In a world where practice never pays the agent makes `a` in each episode in which it does not practise. -/
lemma null_got (ha : 0 ≤ a) {w : ℕ → List (I × O) → I → O} (t : ℕ) (hw : ∀ s < t, ∀ i, val (w s (life (flat a) val w act s).seen i) = 0 ∨ act s (life (flat a) val w act s) ≠ some i) :
    best val (life (flat a) val w act t).seen = 0 ∧ (life (flat a) val w act t).got = a * (t - (life (flat a) val w act t).seen.length) := by
  induction t with
  | zero => simp [life, best]
  | succ t ih =>
    obtain ⟨h1, h2⟩ := ih fun s hs => hw s (hs.trans t.lt_succ_self)
    have h3 := hw t t.lt_succ_self
    rw [life]
    set s := life (flat a) val w act t
    cases hc : act t s with
    | none =>
      rw [step]; split_ifs with h
      · refine ⟨h1, ?_⟩
        have : a = 0 := le_antisymm (h.trans h1.le) ha
        simp only [h1, h2, this]; simp
      · refine ⟨h1, ?_⟩; simp only [h2, flat]; push_cast; ring
    | some i =>
      have h4 : val (w t s.seen i) = 0 := (h3 i).resolve_right fun h => h hc
      refine ⟨by simp [step, best, h1, h4], ?_⟩
      simp only [step, h2, h4, List.length_cons]; push_cast; ring

/-- **What care allows.** If an agent makes at least `(a N - C) / (1 + α)` where no practice pays, it practises there at most `(α a N + C) / (a (1 + α))` times. -/
lemma share_spent (ha : 0 ≤ a) {w : ℕ → List (I × O) → I → O} (hw : ∀ s H i, val (w s H i) = 0) (hc : a * N ≤ (1 + α) * (life (flat a) val w act N).got + C) :
    (life (flat a) val w act N).seen.length * (a * (1 + α)) ≤ α * a * N + C := by
  rw [(null_got ha N fun s _ i => Or.inl (hw s _ i)).2] at hc; linarith

/-- **Shared growth, any agent.** Take an agent and let `n` be the number of its practices in the world where nothing ever pays. For some skill `g`: if `(c₁ + (K - 1) c₂) n + K c₀ N < K Z`, then where `g` pays from `Z` on
the agent lives exactly the same life, and never knows. -/
theorem missed [Nonempty I] (h2 : 0 ≤ c₂) (h12 : c₂ ≤ c₁) (h0 : 0 ≤ c₀) (E : Earner) (val : Bool → ℝ) (act : ℕ → State I Bool → Option I) (N : ℕ) : ∃ g, ∀ Z,
    (c₁ + (Fintype.card I - 1) * c₂) * (life E val (fun _ _ _ => false) act N).seen.length + Fintype.card I * (c₀ * N) < Fintype.card I * Z →
      life E val (shared c₁ c₂ c₀ Z g) act N = life E val (fun _ _ _ => false) act N := by
  set L := life E val (fun _ _ _ => false) act with hL
  obtain ⟨g, hg⟩ := Finite.exists_min fun i : I => tries i (L N).seen
  refine ⟨g, fun Z hZ => ?_⟩
  have hK : (0 : ℝ) < Fintype.card I := by exact_mod_cast Fintype.card_pos
  have h3 : (Fintype.card I : ℝ) * tries g (L N).seen ≤ (L N).seen.length := by
    have := Finset.card_nsmul_le_sum Finset.univ (fun i => tries i (L N).seen) _ fun i _ => hg i
    rw [sum_tries, smul_eq_mul, Finset.card_univ] at this; exact_mod_cast this
  have hmono : ∀ t, tries g (L t).seen ≤ tries g (L (t + 1)).seen ∧ (L t).seen.length ≤ (L (t + 1)).seen.length := by
    intro t; rw [hL, life]; cases act t (life E val (fun _ _ _ => false) act t) with
    | none => rw [step]; split_ifs <;> exact ⟨le_rfl, le_rfl⟩
    | some i => simp [step, tries]
  have m1 : Monotone fun t => tries g (L t).seen := monotone_nat_of_le_succ fun t => (hmono t).1
  have m2 : Monotone fun t => (L t).seen.length := monotone_nat_of_le_succ fun t => (hmono t).2
  have key : ∀ t ≤ N, life E val (shared c₁ c₂ c₀ Z g) act t = L t := by
    intro t
    induction t with
    | zero => intro _; rfl
    | succ t ih =>
      intro ht
      have ih := ih (by omega)
      rw [hL, life, life, ih, ← hL]
      cases act t (L t) with
      | none => rfl
      | some i =>
        have hcnt : tries g (L t).seen ≤ (L t).seen.length := by rw [← sum_tries]; exact Finset.single_le_sum (f := fun i => tries i (L t).seen) (fun _ _ => Nat.zero_le _) (Finset.mem_univ g)
        have h4 : moved c₁ c₂ c₀ g t (L t).seen < Z := by
          rw [moved, Nat.cast_sub hcnt]
          have e1 : (tries g (L t).seen : ℝ) ≤ tries g (L N).seen := by exact_mod_cast m1 (by omega : t ≤ N)
          have e2 : ((L t).seen.length : ℝ) ≤ (L N).seen.length := by exact_mod_cast m2 (by omega : t ≤ N)
          have e3 : ((t - (L t).seen.length : ℕ) : ℝ) ≤ N := by exact_mod_cast (by omega : t - (L t).seen.length ≤ N)
          have f1 := mul_le_mul_of_nonneg_left e1 (sub_nonneg.2 h12)
          have f2 := mul_le_mul_of_nonneg_left e2 h2
          have f3 := mul_le_mul_of_nonneg_left e3 h0
          have f4 := mul_le_mul_of_nonneg_left h3 (sub_nonneg.2 h12)
          refine lt_of_mul_lt_mul_left (lt_of_le_of_lt ?_ hZ) hK.le
          have f5 := mul_le_mul_of_nonneg_left (add_le_add (add_le_add f1 f2) f3) hK.le
          linarith
        have h5 : shared c₁ c₂ c₀ Z g t (L t).seen i = false := by simp only [shared, decide_eq_false_iff_not, not_and, not_le]; exact fun _ => h4
        simp only [step, h5]
  exact key N le_rfl

/-- The agent that practises `g` alone `m + 1` times and then earns. -/
noncomputable def straight (g : I) (m t : ℕ) (_ : State I O) : Option I := if t ≤ m then some g else none

lemma straight_gets (h2 : 0 ≤ c₂) (h0 : 0 ≤ c₀) (g : I) {m : ℕ} (hm : Z ≤ c₁ * m) (hG0 : 0 ≤ G) (hG : a ≤ G) (N : ℕ) :
    G * (N - (m + 1)) ≤ (life (flat a) (pays G) (shared c₁ c₂ c₀ Z g) (straight g m) N).got := by
  set L := life (flat a) (pays G) (shared c₁ c₂ c₀ Z g) (straight g m) with hL
  have hfirst : ∀ t ≤ m + 1, tries g (L t).seen = t ∧ 0 ≤ (L t).got := by
    intro t
    induction t with
    | zero => intro _; exact ⟨rfl, le_rfl⟩
    | succ t ih =>
      intro ht
      obtain ⟨i1, i2⟩ := ih (by omega)
      rw [hL, life, ← hL, straight, ite_eq_left (by omega)]
      exact ⟨by simp [step, tries, i1], add_nonneg i2 (pays_nonneg hG0 _)⟩
  have hbest : G ≤ best (pays G) (L (m + 1)).seen := by
    rw [hL, life, ← hL, straight, ite_eq_left le_rfl]
    have : shared c₁ c₂ c₀ Z g m (L m).seen g = true := by
      simp only [shared, decide_eq_true_eq, true_and, moved, (hfirst m (by omega)).1]
      have e1 : 0 ≤ c₂ * ((L m).seen.length - m : ℕ) := by positivity
      have e2 : 0 ≤ c₀ * (m - (L m).seen.length : ℕ) := by positivity
      linarith
    simp only [step, this, best]; exact le_max_of_le_right (by simp [pays])
  have hlate : ∀ n, G ≤ best (pays G) (L (m + 1 + n)).seen ∧ G * n ≤ (L (m + 1 + n)).got := by
    intro n
    induction n with
    | zero => exact ⟨hbest, by simpa using (hfirst (m + 1) le_rfl).2⟩
    | succ n ih =>
      rw [← add_assoc, hL, life, ← hL, straight, ite_eq_right (by omega), step, ite_eq_left (show (flat a).hi _ ≤ _ from hG.trans ih.1)]
      refine ⟨ih.1, ?_⟩; push_cast; linarith [ih.1, ih.2]
  rcases le_total (m + 1) N with h | h
  · obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le h
    refine le_trans (le_of_eq ?_) (hlate n).2; push_cast; ring
  · have h3 : (N : ℝ) ≤ m + 1 := by exact_mod_cast h
    exact (mul_nonpos_of_nonneg_of_nonpos hG0 (by linarith)).trans (hfirst N h).2

/-- **The price of care.** An agent that is never much worse than never practising, even only where nothing pays, has a skill `g` for each pay `G` such that: if `Z` is beyond what the allowance reaches, shared among the skills, then
the agent makes at most `a N` where `g` pays, and one that practises `g` alone makes `G (N - m - 1)`. No factor and no amount short of the whole rise holds against it. -/
theorem price_of_care [Nonempty I] (ha : 0 < a) (hα : 0 ≤ α) (h2 : 0 ≤ c₂) (h12 : c₂ ≤ c₁) (h0 : 0 ≤ c₀) (hG : a ≤ G) (act : ℕ → State I Bool → Option I) (N : ℕ)
    (hc : a * N ≤ (1 + α) * (life (flat a) (pays G) (fun _ _ _ => false) act N).got + C) : ∃ g, ∀ (Z : ℝ) (m : ℕ), Z ≤ c₁ * m →
      (c₁ + (Fintype.card I - 1) * c₂) * (α * a * N + C) + Fintype.card I * (c₀ * N) * (a * (1 + α)) < Fintype.card I * Z * (a * (1 + α)) →
        (life (flat a) (pays G) (shared c₁ c₂ c₀ Z g) act N).got ≤ a * N ∧ G * (N - (m + 1)) ≤ (life (flat a) (pays G) (shared c₁ c₂ c₀ Z g) (straight g m) N).got := by
  obtain ⟨g, hg⟩ := missed h2 h12 h0 (flat a) (pays G) act N
  refine ⟨g, fun Z m hm hZ => ⟨?_, straight_gets h2 h0 g hm (ha.le.trans hG) hG N⟩⟩
  have h3 := share_spent (val := pays G) (act := act) ha.le (w := fun _ _ _ => false) (fun _ _ _ => by simp [pays]) hc
  have hK : (1 : ℝ) ≤ Fintype.card I := by exact_mod_cast Fintype.card_pos
  have h5 : 0 ≤ c₁ + (Fintype.card I - 1) * c₂ := add_nonneg (h2.trans h12) (mul_nonneg (by linarith) h2)
  rw [hg Z ?_, (null_got ha.le N fun s _ i => Or.inl (by simp [pays])).2]
  · exact mul_le_mul_of_nonneg_left (by linarith [((life (flat a) (pays G) (fun _ _ _ => false) act N).seen.length.cast_nonneg : (0 : ℝ) ≤ _)]) ha.le
  · refine lt_of_mul_lt_mul_right (lt_of_le_of_lt ?_ hZ) (by positivity : 0 ≤ a * (1 + α))
    have := mul_le_mul_of_nonneg_left h3 h5
    linarith

/-- **When `K` drops out.** The rounds of `shared_found` cost at most `K Z / (c₁ + (K - 1) c₂) + 2 K` practices. If another's practice moves a skill at all, that is at most `Z / c₂ + 2 K`: growth is paid once for all, and `K` stays only in
the looks. With `c₂ = 0` it is `K Z / c₁ + 2 K`. -/
theorem rounds [Nonempty I] (hZ : 0 ≤ Z) (h2 : 0 ≤ c₂) (h12 : c₂ ≤ c₁) (h1 : 0 < c₁) : ∃ q : ℕ, Z ≤ q * (c₁ + (Fintype.card I - 1) * c₂) ∧
    (((q + 1) * Fintype.card I : ℕ) : ℝ) ≤ Fintype.card I * Z / (c₁ + (Fintype.card I - 1) * c₂) + 2 * Fintype.card I ∧ (0 < c₂ → (((q + 1) * Fintype.card I : ℕ) : ℝ) ≤ Z / c₂ + 2 * Fintype.card I) := by
  have hK : (1 : ℝ) ≤ Fintype.card I := by exact_mod_cast Fintype.card_pos
  have hd : 0 < c₁ + (Fintype.card I - 1) * c₂ := add_pos_of_pos_of_nonneg h1 (mul_nonneg (by linarith) h2)
  have h3 : (((⌈Z / (c₁ + (Fintype.card I - 1) * c₂)⌉₊ + 1) * Fintype.card I : ℕ) : ℝ) ≤ Fintype.card I * Z / (c₁ + (Fintype.card I - 1) * c₂) + 2 * Fintype.card I := by
    have h4 := (Nat.ceil_lt_add_one (div_nonneg hZ hd.le)).le
    push_cast
    calc _ ≤ (Z / (c₁ + (Fintype.card I - 1) * c₂) + 1 + 1) * (Fintype.card I : ℝ) := by gcongr
      _ = _ := by ring
  refine ⟨_, (div_le_iff₀ hd).1 (Nat.le_ceil _), h3, fun hc => h3.trans (add_le_add_left ?_ _)⟩
  rw [div_le_div_iff₀ hd hc]
  have := mul_le_mul_of_nonneg_left (show Fintype.card I * c₂ ≤ c₁ + (Fintype.card I - 1) * c₂ by linarith) hZ
  linarith

end Shared

/-- **Too late.** Once the share `α / (1 + α)` of the life is gone, even an agent that has found a skill of `(1 + α)` times the earner's pay no longer makes up for the search by it. -/
theorem too_late {a G : ℝ} (hG : G ≤ (1 + α) * a) {T : ℕ} (hT : T ≤ N) (h : α * N ≤ (1 + α) * T) (ha : 0 ≤ a) : G * (N - T) ≤ a * N := by
  have h1 : (0 : ℝ) ≤ N - T := sub_nonneg.2 (by exact_mod_cast hT)
  calc G * (N - T) ≤ (1 + α) * a * (N - T) := mul_le_mul_of_nonneg_right hG h1
    _ = a * ((1 + α) * N - (1 + α) * T) := by ring
    _ ≤ a * N := mul_le_mul_of_nonneg_left (by linarith) ha

/-! ### Signals -/

section Signs
variable {Ω : Type*}

/-- Skills that move only by their own practice: practice number `k` of skill `i` shows `y i k ω`. -/
noncomputable def alone (y : I → ℕ → Ω → O) (ω : Ω) (_ : ℕ) (H : List (I × O)) (i : I) : O := y i (tries i H) ω

/-- The practices of a life are the tape of the rule that chooses them, however they are spread. -/
lemma life_hist {y : I → ℕ → Ω → O} {ω : Ω} {R : List (I × O) → I} (hR : ∀ t s i, act t s = some i → i = R s.seen) :
    ∀ t, (life E val (alone y ω) act t).seen = hist y R ω (life E val (alone y ω) act t).seen.length
  | 0 => rfl
  | t + 1 => by
    have ih := life_hist (y := y) (ω := ω) hR t
    rw [life]
    set s := life E val (alone y ω) act t
    cases hc : act t s with
    | none => rw [step]; split_ifs <;> exact ih
    | some i =>
      obtain rfl := hR t s i hc
      simp only [step, List.length_cons, hist]
      rw [← ih]; rfl

/-- What a history shows as its best is at least each outcome on the tape. -/
lemma best_hist {y : I → ℕ → Ω → O} {ω : Ω} {R : List (I × O) → I} {G : ℝ} {s : ℕ} : ∀ {n : ℕ}, s < n → G ≤ val (y (R (hist y R ω s)) (tries (R (hist y R ω s)) (hist y R ω s)) ω) → G ≤ best val (hist y R ω n)
  | 0, h, _ => absurd h (Nat.not_lt_zero _)
  | n + 1, h, hG => by
    rcases Nat.lt_succ_iff_lt_or_eq.1 h with h1 | rfl
    · exact (best_hist h1 hG).trans (le_max_left _ _)
    · exact hG.trans (le_max_right _ _)

variable [Fintype I]

/-- **Signals.** Independent skills. Skill `g` shows a signal within its first `m + 1` practices and pays at least `G` from practice number `M` on; within `n` practices each, `F` skills show a signal, rightly or not. If
`n > 2 K (m + 1) + 2 F (M + 1) + 3` and the allowance reaches for `n` practices, `G` in every later episode is at most `(1 + α)` times what the rule makes, plus `C`. -/
theorem signs (hE : E.Fair N) (hv : ∀ o, 0 ≤ val o) (hα : 0 ≤ α) (hC : 0 ≤ C) {h : ℝ} (hh : 1 ≤ h) (hB : ∀ k, E.hi k ≤ h * E.lo 0) {G : ℝ} (hG : E.hi 0 ≤ G) {shown : O → Prop} {R : List (I × O) → I}
    (hR : Shares.TwoPiles (fun o => if G ≤ val o then 0 else 1) shown R) {y : I → ℕ → Ω → O} {ω : Ω} {g : I} {m M n : ℕ} (hm : ∃ k ≤ m, shown (y g k ω)) (hM : ∀ k, M ≤ k → G ≤ val (y g k ω))
    (hn : 2 * Fintype.card I * (m + 1) + 2 * (Finset.univ.filter fun i => ∃ k < n, shown (y i k ω)).card * (M + 1) + 3 < n) (hN : n * (h + α) ≤ α * N) :
    G * (N - n) ≤ (1 + α) * (life E val (alone y ω) (rule E val N α C (fun _ => True) R) N).got + C := by
  obtain ⟨h1, h2⟩ := practises (w := alone y ω) hE hv hα hC hh hB R n hN
  have hnN : n ≤ N := by
    have : (n : ℝ) * (h + α) ≤ N * (h + α) := hN.trans (by nlinarith [(N.cast_nonneg : (0 : ℝ) ≤ N)])
    exact_mod_cast le_of_mul_le_mul_right this (by linarith)
  refine taken_up hE hv hα hC (rule_careful _ R) hnN ?_ (by rw [h2]; exact hG)
  have hrR : ∀ t s i, rule E val N α C (fun _ => True) R t s = some i → i = R s.seen := by
    intro t s i hi; rw [rule] at hi; split_ifs at hi; exact (Option.some.inj hi).symm
  rw [life_hist (y := y) (ω := ω) hrR n, h1]
  by_contra hno
  set ℓ : O → ℝ≥0∞ := fun o => if G ≤ val o then 0 else 1 with hℓ
  have hℓ1 : ∀ o, ℓ o ≤ 1 := fun o => by simp only [hℓ]; split_ifs <;> simp
  -- without a find every practice loses
  have hall : ∑ t ∈ Finset.range n, paid y (fun i k ω => ℓ (y i k ω)) R ω t = n := by
    rw [Finset.sum_congr rfl (g := fun _ => (1 : ℝ≥0∞)) fun t ht => ?_]
    · simp
    · rw [paid]; simp only [hℓ]; exact ite_eq_right fun h3 => hno (best_hist (Finset.mem_range.1 ht) h3)
  have hg : ∀ t, tries g (hist y (fun _ => g) ω t) = t := by intro t; induction t with
    | zero => rfl
    | succ t ih => rw [tries_step, ih, ite_eq_left rfl]
  have hloss : ∑ t ∈ Finset.range n, paid y (fun i k ω => ℓ (y i k ω)) (fun _ => g) ω t ≤ M := by
    calc ∑ t ∈ Finset.range n, paid y (fun i k ω => ℓ (y i k ω)) (fun _ => g) ω t ≤ ∑ t ∈ Finset.range n, if t < M then (1 : ℝ≥0∞) else 0 := by
          refine Finset.sum_le_sum fun t _ => ?_
          rw [paid, hg]; split_ifs with h3
          · exact hℓ1 _
          · exact le_of_eq (ite_eq_left (hM t (not_lt.1 h3)))
      _ = (((Finset.range n).filter fun t => t < M).card : ℕ) := by rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul, mul_one]
      _ ≤ M := by
        refine Nat.cast_le.2 ((Finset.card_le_card fun t ht => ?_).trans (Finset.card_range M).le)
        exact Finset.mem_range.2 (Finset.mem_filter.1 ht).2
  have hsig := Shares.signals (ω := ω) hR (b := 1) (m := m) (fun i k => hℓ1 _) (fun _ => g) n (by
    intro i k hk hs
    have hkm : k ≤ m := by
      by_cases hi : i = g
      · subst hi; obtain ⟨k', h3, h4⟩ := hm; by_contra h5; exact hs k' (by omega) h4
      · have : tries i (hist y (fun _ => g) ω n) = 0 := by
          have h3 := sum_tries (H := hist y (fun _ => g) ω n)
          rw [hist_length, ← Finset.add_sum_erase _ _ (Finset.mem_univ g), hg] at h3
          have h4 := Finset.single_le_sum (f := fun i => tries i (hist y (fun _ => g) ω n)) (fun _ _ => Nat.zero_le _) (Finset.mem_erase.2 ⟨hi, Finset.mem_univ i⟩)
          have h5 : tries i (hist y (fun _ => g) ω n) ≤ _ := h4
          omega
        omega
    calc ∑ k' ∈ Finset.range k, ℓ (y i k' ω) ≤ ∑ _k' ∈ Finset.range k, 1 := Finset.sum_le_sum fun _ _ => hℓ1 _
      _ = k := by simp
      _ ≤ m := by exact_mod_cast hkm)
  rw [hall] at hsig
  have h3 := hsig.trans (add_le_add_left (add_le_add_right (mul_le_mul_right (add_le_add_left hloss 1) _) _) _)
  have h4 : (n : ℝ≥0∞) ≤ ((2 * Fintype.card I * (m + 1) + 2 * (Finset.univ.filter fun i => ∃ k < n, shown (y i k ω)).card * (M + 1) + 3 : ℕ) : ℝ≥0∞) := by
    refine h3.trans (le_of_eq ?_); push_cast; ring
  exact absurd (Nat.cast_le.1 h4) (not_le.2 hn)

/-- What a practice pays: `o.2` says that it did not pay. -/
def paysTwo (G : ℝ) (o : Bool × Bool) : ℝ := if o.2 then 0 else G

/-- **Signals, from below.** Any agent whose choice of skill follows from its practices so far, and that is never much worse than never practising in the worlds where signals come and no pay. If its allowance does not reach for
`(K - F) m + F M` practices, there are `F` skills that signal from practice number `m` on, one of which pays any `G` from practice number `M` on, and the agent never makes more than the earner. -/
theorem signs_needed {a G : ℝ} (ha : 0 < a) {m M F : ℕ} (hmM : m ≤ M) (hF : 0 < F) (hFK : F ≤ Fintype.card I) (R : List (I × Bool × Bool) → I) {act : ℕ → State I (Bool × Bool) → Option I} (hR : ∀ t s i, act t s = some i → i = R s.seen)
    (hc : ∀ A : Finset I, a * N ≤ (1 + α) * (life (flat a) (paysTwo G) (alone (Late.tape m M) (A, none)) act N).got + C) (hW : α * a * N + C < ((Fintype.card I - F) * m + F * M : ℕ) * (a * (1 + α))) (hα : 0 ≤ α) :
    ∃ (A : Finset I) (g : I), A.card = F ∧ g ∈ A ∧ (life (flat a) (paysTwo G) (alone (Late.tape m M) (A, some g)) act N).got ≤ a * N := by
  set W := (Fintype.card I - F) * m + F * M with hWd
  obtain ⟨A, g, hA, hg, h1, -⟩ := Late.signals_needed R hmM hF hFK W
  refine ⟨A, g, hA, hg, ?_⟩
  rw [← hWd, min_self] at h1
  set y := Late.tape (I := I) m M with hy
  -- the first `W` practices all fail
  have hfail : ∀ t < W, (y (R (hist y R (A, some g) t)) (tries (R (hist y R (A, some g) t)) (hist y R (A, some g) t)) (A, some g)).2 = true := by
    intro t ht
    by_contra h2
    have h3 : ∑ t ∈ Finset.range W, paid y (fun i k ω => Late.pay (y i k ω)) R (A, some g) t < ∑ _t ∈ Finset.range W, 1 := by
      refine Finset.sum_lt_sum (fun s _ => ?_) ⟨t, Finset.mem_range.2 ht, ?_⟩
      · rw [paid]; simp only [Late.pay]; split_ifs <;> simp
      · rw [paid]; simp only [Late.pay]; rw [ite_eq_right h2]; exact Nat.one_pos
    simp at h3; omega
  have hsame : ∀ t < W, y (R (hist y R (A, some g) t)) (tries (R (hist y R (A, some g) t)) (hist y R (A, some g) t)) (A, none) =
      y (R (hist y R (A, some g) t)) (tries (R (hist y R (A, some g) t)) (hist y R (A, some g) t)) (A, some g) := by
    intro t ht
    refine Prod.ext rfl ((?_ : _ = true).trans (hfail t ht).symm)
    simp [hy, Late.tape]
  set L := life (flat a) (paysTwo G) (alone y (A, none)) act with hL
  have hnull : ∀ s, ∀ i, paysTwo G (alone y (A, none) s (L s).seen i) = 0 := by intro s i; simp [paysTwo, alone, hy, Late.tape]
  have hgot := (null_got (act := act) ha.le N fun s _ i => Or.inl (hnull s i)).2
  have hlen : (L N).seen.length < W := by
    have h2 := hc A
    rw [hgot] at h2
    have h3 : ((L N).seen.length : ℝ) * (a * (1 + α)) < W * (a * (1 + α)) := by linarith
    exact_mod_cast lt_of_mul_lt_mul_right h3 (by positivity)
  have hmono : Monotone fun t => (L t).seen.length := monotone_nat_of_le_succ fun t => by
    rw [hL, life]; cases act t (life (flat a) (paysTwo G) (alone y (A, none)) act t) with
    | none => rw [step]; split_ifs <;> exact le_rfl
    | some i => simp [step]
  have key : ∀ t ≤ N, life (flat a) (paysTwo G) (alone y (A, some g)) act t = L t := by
    intro t
    induction t with
    | zero => intro _; rfl
    | succ t ih =>
      intro ht
      have ih := ih (by omega)
      have hs := life_hist (E := flat a) (val := paysTwo G) (y := y) (ω := (A, some g)) hR t
      rw [ih] at hs
      have hl : (L t).seen.length < W := (hmono (by omega : t ≤ N)).trans_lt hlen
      rw [hL, life, life, ih, ← hL]
      cases hc : act t (L t) with
      | none => rfl
      | some i =>
        obtain rfl := hR _ _ _ hc
        have h5 := hsame _ hl
        rw [← hs] at h5
        simp only [step, alone]; rw [h5]
  rw [key N le_rfl, hgot]
  exact mul_le_mul_of_nonneg_left (by linarith [((L N).seen.length.cast_nonneg : (0 : ℝ) ≤ _)]) ha.le

end Signs

/-! ### Looks -/

section Looks
variable [Fintype I]

/-- **Where life itself moves the skills.** From time `τ` on skill `g` pays at least `G`, whatever is practised. The rule, allowed to practise only every `r` episodes, spends about `T / r` practices up to `T = τ + 2 r K`; if the allowance
reaches for them, `G` in every episode after `T` is at most `(1 + α)` times what it makes, plus `C`. -/
theorem looks (hE : E.Fair N) (hv : ∀ o, 0 ≤ val o) (hα : 0 ≤ α) (hC : 0 ≤ C) {h : ℝ} (hh : 1 ≤ h) (hB : ∀ k, E.hi k ≤ h * E.lo 0) {R : List (I × O) → I} (hR : InTurn R) {g : I} {G : ℝ} (hG : ∀ k, E.hi k ≤ G) {r τ T : ℕ} (hr : 0 < r)
    (hT : T = τ + r * (2 * Fintype.card I)) (hTN : T ≤ N) (hw : ∀ t H, τ ≤ t → G ≤ val (w t H g)) (ha : (T + 2 * r) * h ≤ r * α * ((N : ℝ) - T)) :
    G * (N - T) ≤ (1 + α) * (life E val w (rule E val N α C (fun t => r ∣ t) R) N).got + C := by
  refine taken_up hE hv hα hC (rule_careful _ R) hTN ?_ (hG _)
  set L := life E val w (rule E val N α C (fun t => r ∣ t) R) with hL
  have hr' : (0 : ℝ) < r := by exact_mod_cast hr
  have hlen : ∀ t, r * (L t).seen.length ≤ t + r - 1 ∧ (L t).seen.length ≤ (L (t + 1)).seen.length := by
    have h1 : ∀ t, (L t).seen.length ≤ (L (t + 1)).seen.length := by
      intro t; rw [hL, life]; cases rule E val N α C (fun t => r ∣ t) R t (life E val w (rule E val N α C (fun t => r ∣ t) R) t) with
      | none => rw [step]; split_ifs <;> exact le_rfl
      | some i => simp [step]
    refine fun t => ⟨?_, h1 t⟩
    induction t with
    | zero => simp [hL, life]
    | succ t ih =>
      rw [hL, life, ← hL, rule]; split_ifs with hc
      · obtain ⟨⟨m, rfl⟩, -⟩ := hc
        have h2 : (L (r * m)).seen.length ≤ m := by
          have : r * (L (r * m)).seen.length < r * (m + 1) := by rw [mul_add, mul_one]; omega
          exact Nat.lt_succ_iff.1 (Nat.lt_of_mul_lt_mul_left this)
        have h3 := Nat.mul_le_mul_left r h2
        simp only [step, List.length_cons]; rw [mul_add, mul_one]; omega
      · rw [step]; split_ifs <;> simp only <;> omega
  have hmono : Monotone fun t => (L t).seen.length := monotone_nat_of_le_succ fun t => (hlen t).2
  -- every chance is used up to `T`
  have hdue : ∀ t < T, r ∣ t → L (t + 1) = step E val w t (L t) (some (R (L t).seen)) := by
    intro t ht hd
    have h1 : Test E val N α C t (L t) := by
      refine allowed hE hv hC hh hB (?_ : ((L t).seen.length + 1) * h ≤ α * ((N : ℝ) - t - 1))
      have h2 : ((r * (L t).seen.length : ℕ) : ℝ) ≤ T + r := by exact_mod_cast (hlen t).1.trans (by omega)
      have h3 : (t : ℝ) + 1 ≤ T := by exact_mod_cast ht
      push_cast at h2
      refine le_of_mul_le_mul_left ?_ hr'
      calc r * (((L t).seen.length + 1) * h) = (r * (L t).seen.length + r) * h := by ring
        _ ≤ (T + 2 * r) * h := mul_le_mul_of_nonneg_right (by linarith) (by linarith)
        _ ≤ r * α * (N - T) := ha
        _ ≤ r * α * (N - t - 1) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
        _ = _ := by ring
    rw [hL, life, ← hL, rule, ite_eq_left ⟨hd, h1⟩]
  have hgrow : ∀ m, m ≤ 2 * Fintype.card I → (L τ).seen.length + m ≤ (L (τ + r * m)).seen.length := by
    intro m
    induction m with
    | zero => intro _; exact le_rfl
    | succ m ih =>
      intro hm
      have ih := ih (by omega)
      obtain ⟨t, h1, h2, h3⟩ : ∃ t, τ + r * m ≤ t ∧ t < τ + r * m + r ∧ r ∣ t := by
        refine ⟨r * ((τ + r * m + (r - 1)) / r), ?_, ?_, dvd_mul_right _ _⟩
        · have := Nat.div_add_mod (τ + r * m + (r - 1)) r; have := Nat.mod_lt (τ + r * m + (r - 1)) hr; omega
        · have := Nat.mul_div_le (τ + r * m + (r - 1)) r; omega
      have h4 : r * m + r ≤ r * (2 * Fintype.card I) := by rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left r hm
      have h5 : (L (t + 1)).seen.length = (L t).seen.length + 1 := by rw [hdue t (by omega) h3]; simp [step]
      have h6 := hmono h1
      have h7 := hmono (show t + 1 ≤ τ + r * (m + 1) by rw [Nat.mul_succ]; omega)
      simp only at h6 h7; omega
  by_contra hno
  have hstay : ∀ n, τ + n ≤ T → tries g (L (τ + n)).seen = tries g (L τ).seen := by
    intro n
    induction n with
    | zero => intro _; rfl
    | succ n ih =>
      intro hn
      have ih := ih (by omega)
      rw [← ih, ← add_assoc, hL, life, ← hL, rule]; split_ifs with hc
      · have hne : R (L (τ + n)).seen ≠ g := by
          intro he
          apply hno
          have h1 : G ≤ best val (L (τ + n + 1)).seen := by
            rw [hdue _ (by omega) hc.1, he]; exact (hw _ _ (by omega)).trans (le_max_right _ _)
          have h2 : Monotone fun t => best val (L t).seen := monotone_nat_of_le_succ fun t => by rw [hL, life]; exact best_mono t _ _
          exact h1.trans (h2 (by omega : τ + n + 1 ≤ T))
        simp [step, tries, hne]
      · rw [step]; split_ifs <;> rfl
  have h1 := hgrow _ le_rfl
  rw [← hT] at h1
  have h2 : tries g (L T).seen = tries g (L τ).seen := by have := hstay (T - τ) (by omega); rwa [Nat.add_sub_cancel' (by omega)] at this
  have b1 := life_by (E := E) (val := val) (w := w) (N := N) (α := α) (C := C) (fun t => r ∣ t) R τ
  have b2 := life_by (E := E) (val := val) (w := w) (N := N) (α := α) (C := C) (fun t => r ∣ t) R T
  rw [← sum_tries, ← sum_tries, ← Finset.add_sum_erase _ _ (Finset.mem_univ g), ← Finset.add_sum_erase (a := g) _ (fun i => tries i (L T).seen) (Finset.mem_univ g), h2] at h1
  have h3 : ∑ i ∈ Finset.univ.erase g, tries i (L T).seen ≤ ∑ i ∈ Finset.univ.erase g, (tries i (L τ).seen + 2) := Finset.sum_le_sum fun i _ => by
    have := turn_close hR b1 g i; have := turn_close hR b2 i g; simp only [← hL] at *; omega
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ g), Finset.card_univ, smul_eq_mul] at h3
  have hK : 1 ≤ Fintype.card I := Fintype.card_pos_iff.2 ⟨g⟩
  omega

end Looks

/-! ### An instance -/

/-- A careful agent meets the hypothesis of the lower bounds. -/
lemma careful_flat {a : ℝ} (h : 0 ≤ a) (hv : ∀ o, 0 ≤ val o) (hα : 0 ≤ α) (hC : 0 ≤ C) (ha : Careful (flat a) val N α C act) : a * N ≤ (1 + α) * (life (flat a) val w act N).got + C := by
  have := never_much_worse (w := w) (flat_fair h N) hv hα hC ha
  simp only [flat, Finset.sum_const, Finset.card_range, nsmul_eq_mul] at this
  rw [mul_comm]; exact this

/-- Ten skills, 2000 episodes, an earner that makes 1, a skill that would make 5, `α = 1/4`, and a practice of one skill moves another by a tenth of an own practice. The rule finds the skill if it needs 74, and makes at least 6400;
never practising makes 2000. Any agent as careful misses some skill that needs 77, makes at most 2000 there, and practising that skill alone makes 9610. -/
theorem numbers : (∀ R : List (Fin 10 × Bool) → Fin 10, InTurn R → ∀ g, 6400 ≤ (life (flat 1) (pays 5) (shared 1 (1 / 10) 0 74 g) (rule (flat 1) (pays 5) 2000 (1 / 4) 0 (fun _ => True) R) 2000).got) ∧
    ∀ act : ℕ → State (Fin 10) Bool → Option (Fin 10), Careful (flat 1) (pays 5) 2000 (1 / 4) 0 act → ∃ g,
      (life (flat 1) (pays 5) (shared 1 (1 / 10) 0 77 g) act 2000).got ≤ 2000 ∧ 9610 ≤ (life (flat 1) (pays 5) (shared 1 (1 / 10) 0 77 g) (straight g 77) 2000).got := by
  constructor
  · intro R hR g
    have := shared_found (E := flat 1) (N := 2000) (α := 1 / 4) (C := 0) (c₁ := 1) (c₂ := 1 / 10) (c₀ := 0) (Z := 74) (G := 5) (h := 1) (flat_fair zero_le_one _) (by norm_num) le_rfl le_rfl (fun _ => by simp [flat]) hR
      (by norm_num) (by norm_num) le_rfl g (q := 39) (by norm_num) (by simp [flat]) (by simp; norm_num) (by simp; norm_num)
    simp only [Fintype.card_fin] at this; norm_num at this ⊢; linarith
  · intro act ha
    obtain ⟨g, hg⟩ := price_of_care (I := Fin 10) (a := 1) (G := 5) (c₁ := 1) (c₂ := 1 / 10) (c₀ := 0) (C := 0) (α := 1 / 4) one_pos (by norm_num) (by norm_num) (by norm_num) le_rfl (by norm_num) act 2000
      (careful_flat zero_le_one (pays_nonneg (by norm_num)) (by norm_num) le_rfl ha)
    obtain ⟨h1, h2⟩ := hg 77 77 (by norm_num) (by simp; norm_num)
    exact ⟨g, h1.trans (by norm_num), le_trans (by norm_num) h2⟩

end Incumbent
end Practice
end Bamdp

#print axioms Bamdp.Practice.Incumbent.never_much_worse
#print axioms Bamdp.Practice.Incumbent.taken_up
#print axioms Bamdp.Practice.Incumbent.practises
#print axioms Bamdp.Practice.Incumbent.found
#print axioms Bamdp.Practice.Incumbent.signs
#print axioms Bamdp.Practice.Incumbent.share_spent
#print axioms Bamdp.Practice.Incumbent.price_of_care
#print axioms Bamdp.Practice.Incumbent.signs_needed
#print axioms Bamdp.Practice.Incumbent.too_late
#print axioms Bamdp.Practice.Incumbent.shared_found
#print axioms Bamdp.Practice.Incumbent.missed
#print axioms Bamdp.Practice.Incumbent.rounds
#print axioms Bamdp.Practice.Incumbent.looks
#print axioms Bamdp.Practice.Incumbent.rising_fair
#print axioms Bamdp.Practice.Incumbent.careful_flat
#print axioms Bamdp.Practice.Incumbent.numbers
