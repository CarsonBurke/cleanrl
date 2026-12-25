import BamdpBegin
import BamdpKept
import BamdpIncumbentLots
import BamdpLifeNoise

/-!
# One agent for one life: a memory over wants, beside an earner, with a floor

**The agent.** `rule` shares out the time between an earner that starts at any pay, exploring, and using the best find. `choice` says what to explore: every `b`-th explored episode goes to `K` wants in turn (the floor), the others to whatever a memory picks. One KDA memory for all wants is one such `pick`. The floor's episodes are written into the memory too.
All rests on one account: time away from the earner is charged at the most the earner could have made of it, less what it paid, and must be covered by `C`, by the share `α` of the pay so far, and by the share `α` of what the earner still makes for sure. No phases, horizons or stopping times are given, but `N`, `α`, `b` are, and the memory knows how many episodes are left to it.

**The theorem** (`one_life`), one statement about this one rule. Pay is never negative; the earner's pay rises by less and less.
* (i) *Safe.* Never practising makes at most `(1 + α)` times as much, plus `C`. Nothing is assumed about the memory, nor that a find can be had again.
* (ii) *If the memory is right* (`Right`: the pay to come is linear in fixed features, the estimate is never off by more than `β` widths) *and the allowance covers what is open* (`Covers`), the life is within `lost` of staying with any want for the memory's episodes. `lost` is noise, unforeseen moves, `2 β √(H e^ℓ (s + X) room)`
  and `(room / ℓ + 1) D` for broken promises: the bound of `LifeList.life_rate` with one `D` more, because it holds at every time. The number of wants is not in it. (ii') Wants that stay as they are: without the `D` term, against the best want in all `N` episodes, for `n0 + (N - n0) / b` episodes more, `n0 ≤ 4 / α`.
* (iii) *If the memory is wrong in any way*, and a find can be had again (`Again`): with `m = b K (M + 1)` and `4 (1 + α) (m + 1) ≤ α N`, a want of the floor that pays `h` after `M` practices is found within `m` explored episodes and at most `2 (m + 1) / α` others, and the life makes, up to `1 + α` and `C`, `h (N / 2 - m)`.
`together`: all hypotheses hold at once with `C = 0`, for every prior and every life that is long enough. `right_exists`: also for wants that change with time. `covers`: when `Covers` holds.

**Where the parts work against each other.**
* The floor does not disturb the memory. The memory counts only its own episodes, and what the floor sees and moves is data and, at worst, a surprise (`stray`). It is no wrong pick.
* The allowance does. A memory is compared with staying to the end, so it must never be stopped on the way. That needs its bound at every time (`linear_behind`), and an allowance for the open gamble, `(1 + α) (2 p + L + M p)` (`covers`), charged at the pay `p` of the best want, not of the earner. It also needs `α b > 1 + α`: the floor must fit into the allowance.
  Without `Covers` (ii) is false for every agent that keeps (i): if the best want is silent for longer than the allowance, an agent that is safe gets to it with a chance of at most the allowance over its silence (`Incumbent.price_with_lots`).
* **Finding silent wants has a price in the worlds where they stay silent** (`floor_needed`, any agent, lots allowed). It conflicts with (ii) only when that price is above the loss (ii) allows; `together` has both, with the price in the separate term `N / b`. Whoever finds a silent want with chance `q` loses at least `q K (M + 1)` episodes where the memory was right. So with a fixed share `1 / b`, (ii) keeps a factor: `1 - 1 / b`. With `b` about `√N` the floor costs `√N` episodes, no more than the learning,
  and (iii) then holds only for `K (M + 1)` up to about `√N α / (4 (1 + α))`.

**What cannot be dropped, and how far apart the bounds are.**
* *Allowance.* Beside an earner that stays as it is, while nothing pays: this agent explores `m` episodes if `(1 + α) (m + 1) ≤ α N` (`flat_reach`), and no safe agent more than `m (1 + α) ≤ α N` (`Incumbent.share_spent`): one episode apart. Beside a rising earner the promise is 4 times less than that; the worst found in 20,000 runs was 2.
  There less than that is possible for anyone, as `Begin.rising_price` shows.
* *Floor.* At least `q K (M + 1)`. Here `N / b`, which by the condition of (iii) is at least `4 (1 + 1 / α) K (M + 1)`, and about that for the largest `b` allowed. So `4 (1 + 1 / α)` apart if `b` is set with `K (M + 1)` known, and any factor apart if not. For finding times, shares `1 / b` and `1 - 1 / b` are exactly the best trade (`Course.prior_price`).
* *Broken promises.* At least `M / 2` in one of two worlds, `M / 3` with lots (`LifeList.wall`, `LifeList.wall_lots`). Here `(room / ℓ + 1) D`, with `D` at least of the order of `M c` there (by hand). So a factor of about `room / ℓ`, of the order `d log N`, is open.
* *Learning.* `√N` times about `d log N`. No lower bound is proved here. For linear bandits `d √N` is known from the literature.
* *After the find.* The factor 2 in (iii) comes from an earner that promises to reach `h` only at the end. The worst found in 17,000 cases was 0.56 of `h N`, so the bound is nearly reached by this rule. Whether another needs it is open.

**How far this is from the Bayes optimum, in plain words.** "Approximately optimal for a BAMDP" is justified for one class of worlds only, and not for BAMDPs in general. In that class, whatever world the prior draws, one single want, practised from the start to the end, pays nearly as much as anything an agent could do that was *told* the world; what a want still has to pay is
linear in features that were fixed beforehand; no want stays silent for longer than the allowance covers. There the agent is, on average over the prior, within `lost`, the floor's episodes, the first few, and that "nearly" of the Bayes-optimal agent (`bayes`). The assumption that carries this is the first one: **one want is enough** (`one_want` in `bayes`). It is an assumption about the
set of wants, nothing here proves it for any learner, and it fails wherever the best plan changes wants on the way, because of what it has learned or because one skill prepares another. For such worlds nothing is claimed here about the Bayes optimum. What is left is a comparison with two simple agents: at most the factor `1 + α` behind one that never practises, and about `2 (1 + α)` behind one that knew
which of `K` wants to practise. The first says nothing about the optimum, and the second only if that want is close to it.
The bound is also weak where it holds. With a fixed `b` the loss does not vanish: a share `1 / b` of the life remains. And with noise of size 0.1 to 1 (variance), a prior of size 1 and pay at most 1, the learning term alone is more than the whole life until about `N = 700` for 1 feature, 9,000 for 4, `2 · 10⁵` for 16 and `3 · 10⁶` for 64, and more than a tenth of it until `1.4 · 10⁵`, `2 · 10⁶`, `4 · 10⁷` and `7 · 10⁸`.
`Covers` asks for more still. With `C = 0`, `α = 1/2`, `b = 6`, an earner at half the best pay and noise 0.1 it holds from about `N = 4 · 10⁴` for 1 feature, `6 · 10⁵` for 4 and `10⁷` for 16; without noise from 1,700, 6,700 and 26,000 (all computed from the formulas, job 46972, the bound before it in job 46920).
At `N = 1000` and 16 features (ii) says nothing unless the prior is already sharp; (i) and (iii) do not depend on that.

What it does not say.
* The memory's part is about one course of events in which the estimate is within `β` widths. With normal noise that has chance `1 - δ` (`LifeList.life_likely`, `LifeList.noisy_lived`); it is not proved again for a memory that also learns from a floor, though the argument there does not ask who chose the episodes. Pay has to be at least 0, so normal noise is covered only as far as it does not take pay below 0.
* `Slowing` is needed for the earner (`Begin.late_earner`). `Again` is needed for (iii), not for (i).
* The agent knows `N`. `κ` is the margin between what a find paid once and what it is credited with; that it is enough is the assumption `Again` (`Kept.estimates_hold` for the noise).
* `D` may be large for wants that grow. `LifeList.life_luck` would replace the charge for unforeseen moves by its mean; that is not done here.
* The floor's wants are a finite list, and (iii) is about those. A want outside the list is found by the memory or not at all.
No claim that anything here is new.
-/

open Finset
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace OneLife
open Practice.Course (Slowing slowing_line)
open Practice.Begin (Do)

/-! ### The rule -/

/-- What the agent keeps: episodes earned, episodes a find was used, episodes explored; what all time away paid, what exploring paid, all pay; and `ref`, what the best saved find is known to pay. -/
structure Book where
  (own used seen : ℕ)
  (paid dug got ref : ℝ)

namespace Book
/-- Episodes lived. -/
def clock (s : Book) : ℕ := s.own + s.used + s.seen
end Book

section Rule
variable (v : ℕ → ℝ) (N : ℕ) (α C κ : ℝ)

/-- The most the earner can come to in the `N` episodes, after `n` of its own: its last step, taken again and again. -/
noncomputable def reach (n : ℕ) : ℝ := v (n + 1) + ((N - (n + 1) : ℕ) : ℝ) * (v (n + 1) - v n)

/-- An episode away from the earner can be afforded even if it pays nothing: all time away, at the most the earner could have made of it, is covered by what that time paid, `C`, and the share `α` of the pay so far and of what the earner makes for sure from now on. -/
def Affords (s : Book) : Prop := (s.seen + s.used + 1) * reach v N s.own ≤ C + s.paid + α * (s.got + v (s.own + 1) * (N - (s.clock + 1) : ℕ))

/-- Exploring asks for more: one more episode away can be afforded after it, and all time explored is covered at what the best find pays, too. -/
def Room (s : Book) : Prop := (s.seen + s.used + 2) * reach v N s.own ≤ C + s.paid + α * (s.got + v (s.own + 1) * (N - (s.clock + 2) : ℕ)) ∧
  (s.seen + 2) * s.ref ≤ C + s.dug + α * (s.got + s.ref * (N - (s.clock + 2) : ℕ))

/-- **The rule for the time.** Explore if there is room. If not, use the best find if it pays at least what the earner can still come to. If not, earn. -/
noncomputable def rule (s : Book) : Do := if Room v N α C s then .practise else if Affords v N α C s ∧ reach v N s.own ≤ s.ref then .use else .earn

/-- One episode. `y x`: pay of the `x`-th explored episode. `z t`: pay if the find is used in episode `t`, whatever it is; a find that pays less than it did is worth less from then on. A new find is credited with its pay less `κ`. -/
noncomputable def step (y z : ℕ → ℝ) (t : ℕ) (s : Book) : Do → Book
  | .earn => { s with own := s.own + 1, got := s.got + v (s.own + 1) }
  | .use => { s with used := s.used + 1, paid := s.paid + z t, got := s.got + z t, ref := min s.ref (z t) }
  | .practise => { s with seen := s.seen + 1, paid := s.paid + y s.seen, dug := s.dug + y s.seen, got := s.got + y s.seen, ref := max s.ref (y s.seen - κ) }

noncomputable def live (y z : ℕ → ℝ) (act : ℕ → Book → Do) : ℕ → Book
  | 0 => ⟨0, 0, 0, 0, 0, 0, 0⟩
  | t + 1 => step v κ y z t (live y z act t) (act t (live y z act t))

/-- The life of the rule. -/
noncomputable abbrev life (y z : ℕ → ℝ) : ℕ → Book := live v κ y z fun _ => rule v N α C
end Rule

variable {v : ℕ → ℝ} {N : ℕ} {α C κ : ℝ} {y z : ℕ → ℝ} {act : ℕ → Book → Do}

/-! ### Part (i): safe, whatever the memory believes -/

section Safe

lemma live_clock : ∀ t, (live v κ y z act t).clock = t
  | 0 => rfl
  | t + 1 => by
    have h := live_clock t
    rw [live]; cases act t (live v κ y z act t) <;> simp only [step, Book.clock] at h ⊢ <;> omega

lemma live_got : ∀ t, (live v κ y z act t).got = ∑ k ∈ range (live v κ y z act t).own, v (k + 1) + (live v κ y z act t).paid
  | 0 => by simp [live]
  | t + 1 => by
    have h := live_got t
    rw [live]; cases act t (live v κ y z act t) <;> simp only [step]
    · rw [sum_range_succ]; linarith
    · linarith
    · linarith

lemma reach_le (hv : v ∈ Slowing) {n k : ℕ} (h : n ≤ k) (hk : k < N) : v (k + 1) ≤ reach v N n := by
  have h1 := slowing_line hv n (k - n)
  rw [show n + 1 + (k - n) = k + 1 by omega] at h1
  refine h1.trans (add_le_add_right (mul_le_mul_of_nonneg_right (Nat.cast_le.2 (by omega)) (sub_nonneg.2 (hv.1 n.le_succ))) _)

lemma reach_nonneg (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (n : ℕ) : 0 ≤ reach v N n :=
  add_nonneg (h0.trans (hv.1 (Nat.zero_le _))) (mul_nonneg (Nat.cast_nonneg _) (sub_nonneg.2 (hv.1 n.le_succ)))

lemma reach_self (hv : v ∈ Slowing) (n : ℕ) : v (n + 1) ≤ reach v N n := le_add_of_nonneg_right (mul_nonneg (Nat.cast_nonneg _) (sub_nonneg.2 (hv.1 n.le_succ)))

lemma reach_down (hv : v ∈ Slowing) {n : ℕ} (hn : n + 2 ≤ N) : reach v N (n + 1) ≤ reach v N n := by
  have h1 := hv.2 n.le_succ
  simp only at h1
  have h2 : ((N - (n + 1) : ℕ) : ℝ) = (N - (n + 1 + 1) : ℕ) + 1 := by exact_mod_cast (by omega : N - (n + 1) = N - (n + 1 + 1) + 1)
  have h3 := mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg (N - (n + 1 + 1)) : (0 : ℝ) ≤ _)
  unfold reach; rw [h2, Nat.succ_eq_add_one] at *; linarith

lemma sure_nonneg (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (k : ℕ) : 0 ≤ v k := h0.trans (hv.1 (Nat.zero_le _))

/-- The account at every time. -/
lemma covered (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hy : ∀ x, 0 ≤ y x) (hz : ∀ t, 0 ≤ z t) (ha : ∀ t s, act t s ≠ .earn → Affords v N α C s) : ∀ t ≤ N,
    0 ≤ (live v κ y z act t).paid ∧ ((live v κ y z act t).seen + (live v κ y z act t).used) * reach v N (live v κ y z act t).own ≤
      C + (live v κ y z act t).paid + α * ((live v κ y z act t).got + v ((live v κ y z act t).own + 1) * (N - t : ℕ))
  | 0, _ => by
    have := mul_nonneg hα (mul_nonneg (sure_nonneg hv h0 1) (Nat.cast_nonneg N : (0 : ℝ) ≤ N))
    simp only [live, Nat.sub_zero, Nat.cast_zero, zero_add, zero_mul, add_zero, le_refl, true_and]; linarith
  | t + 1, ht => by
    obtain ⟨ih0, ih⟩ := covered hv h0 hα hC hy hz ha t (by omega)
    have hc := live_clock (v := v) (κ := κ) (y := y) (z := z) (act := act) t
    have hg := live_got (v := v) (κ := κ) (y := y) (z := z) (act := act) t
    have hA := ha t (live v κ y z act t)
    rw [live]
    set s := live v κ y z act t
    have hr : ((N - t : ℕ) : ℝ) = (N - (t + 1) : ℕ) + 1 := by exact_mod_cast (by omega : N - t = N - (t + 1) + 1)
    have hr0 : (0 : ℝ) ≤ (N - (t + 1) : ℕ) := Nat.cast_nonneg _
    cases h : act t s with
    | earn =>
      simp only [step]
      refine ⟨ih0, ?_⟩
      have h1 : ((s.seen : ℝ) + s.used) * reach v N (s.own + 1) ≤ (s.seen + s.used) * reach v N s.own := by
        by_cases h2 : s.seen + s.used = 0
        · rw [show (s.seen : ℝ) + s.used = 0 by exact_mod_cast h2]; simp
        · exact mul_le_mul_of_nonneg_left (reach_down hv (by simp only [Book.clock] at hc; omega)) (by positivity)
      have h2 := mul_le_mul_of_nonneg_right (hv.1 (s.own + 1).le_succ) hr0
      have h3 : s.got + v (s.own + 1) * (N - t : ℕ) ≤ s.got + v (s.own + 1) + v (s.own + 1 + 1) * (N - (t + 1) : ℕ) := by rw [hr, Nat.succ_eq_add_one] at *; linarith
      have h4 := mul_le_mul_of_nonneg_left h3 hα
      linarith
    | use =>
      have h1 := hA (by rw [h]; simp)
      rw [Affords, hc] at h1
      have h2 := mul_nonneg hα (hz t)
      simp only [step]; push_cast
      exact ⟨add_nonneg ih0 (hz t), by linarith [hz t]⟩
    | practise =>
      have h1 := hA (by rw [h]; simp)
      rw [Affords, hc] at h1
      have h2 := mul_nonneg hα (hy s.seen)
      simp only [step]; push_cast
      exact ⟨add_nonneg ih0 (hy _), by linarith [hy s.seen]⟩

/-- **Safe.** If every episode away can be afforded, then never practising makes at most `(1 + α)` times as much, plus `C`: whatever is explored and why, and whether or not a find can be had again. -/
theorem safe (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hy : ∀ x, 0 ≤ y x) (hz : ∀ t, 0 ≤ z t) (ha : ∀ t s, act t s ≠ .earn → Affords v N α C s) :
    ∑ k ∈ range N, v (k + 1) ≤ (1 + α) * (live v κ y z act N).got + C := by
  obtain ⟨-, h1⟩ := covered (κ := κ) hv h0 hα hC hy hz ha N le_rfl
  have hc := live_clock (v := v) (κ := κ) (y := y) (z := z) (act := act) N
  have hg := live_got (v := v) (κ := κ) (y := y) (z := z) (act := act) N
  set s := live v κ y z act N
  have ho : s.own ≤ N := by simp only [Book.clock] at hc; omega
  have h2 : ∑ k ∈ Ico s.own N, v (k + 1) ≤ (N - s.own : ℕ) * reach v N s.own := by
    rw [← Nat.card_Ico, ← nsmul_eq_mul]
    exact sum_le_card_nsmul _ _ _ fun k hk => reach_le hv (mem_Ico.1 hk).1 (mem_Ico.1 hk).2
  have h3 : ((N - s.own : ℕ) : ℝ) = s.seen + s.used := by
    simp only [Book.clock] at hc; exact_mod_cast (by omega : N - s.own = s.seen + s.used)
  rw [← sum_range_add_sum_Ico _ ho]
  rw [h3] at h2
  simp only [Nat.sub_self, Nat.cast_zero, mul_zero, add_zero] at h1
  linarith

lemma room_affords (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) {s : Book} (h : Room v N α C s) : Affords v N α C s := by
  have h1 := h.1
  have h2 : ((N - (s.clock + 2) : ℕ) : ℝ) ≤ (N - (s.clock + 1) : ℕ) := Nat.cast_le.2 (by omega)
  have h3 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h2 (sure_nonneg hv h0 (s.own + 1))) hα
  have h4 := reach_nonneg (N := N) hv h0 s.own
  unfold Affords; linarith

lemma rule_affords (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (s : Book) (h : rule v N α C s ≠ .earn) : Affords v N α C s := by
  unfold rule at h; split_ifs at h with h1 h2
  · exact room_affords hv h0 hα h1
  · exact h2.1
  · exact absurd rfl h
end Safe

/-! ### Part (iii): the time it takes to explore, and what a find is worth -/

section Find

/-- **A find can be had again**: whenever the rule uses its best find, that pays at least what it is credited with. Saved weights that are put back do this. -/
def Again (v : ℕ → ℝ) (N : ℕ) (α C κ : ℝ) (y z : ℕ → ℝ) : Prop := ∀ t < N, rule v N α C (life v N α C κ y z t) = .use → (life v N α C κ y z t).ref ≤ z t

lemma half_sum (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) : ∀ n : ℕ, (n : ℝ) / 2 * v (n + 1) ≤ ∑ k ∈ range n, v (k + 1)
  | 0 => by simp
  | n + 1 => by
    have ih := half_sum hv h0 n
    have h1 := Practice.Begin.last_step h0 hv n
    have h2 := hv.2 n.le_succ
    simp only [Nat.succ_eq_add_one] at h2
    rw [sum_range_succ]
    have h3 := mul_le_mul_of_nonneg_left h2 (by positivity : (0 : ℝ) ≤ n + 1)
    push_cast; linarith

lemma reach_ratio (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) {n : ℕ} (hn : n + 1 ≤ N) : reach v N n * (n + 1) ≤ v (n + 1) * N := by
  have h1 := Practice.Begin.last_step h0 hv n
  have h2 : ((N - (n + 1) : ℕ) : ℝ) = N - (n + 1) := by push_cast [Nat.cast_sub hn]; ring
  have h3 : (0 : ℝ) ≤ N - (n + 1) := by rw [← h2]; exact Nat.cast_nonneg _
  have h4 := mul_le_mul_of_nonneg_left h1 h3
  rw [reach, h2]; linarith

lemma reach_anti (hv : v ∈ Slowing) {n : ℕ} (hn : n + 1 ≤ N) : ∀ k ≤ n, reach v N n ≤ reach v N k := by
  induction n with
  | zero => intro k hk; rw [Nat.le_zero.1 hk]
  | succ n ih =>
    intro k hk
    rcases hk.eq_or_lt with h | h
    · rw [h]
    · exact (reach_down hv hn).trans (ih (by omega) k (by omega))

/-- If the earner may still come to `h` after `n` episodes, it is by then on or above the line from 0 to `h` at `N`. -/
lemma line_up (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) {h : ℝ} {n : ℕ} (hn : n + 1 ≤ N) (hr : h ≤ reach v N n) : ∀ k ≤ n + 1, h * k ≤ N * v k
  | 0, _ => by simpa using mul_nonneg (Nat.cast_nonneg N : (0 : ℝ) ≤ N) h0
  | k + 1, hk => by
    have ih := line_up hv h0 hn hr k (by omega)
    have h1 := hr.trans (reach_anti hv hn k (by omega))
    have h2 : ((N - (k + 1) : ℕ) : ℝ) = N - (k + 1) := by push_cast [Nat.cast_sub (by omega : k + 1 ≤ N)]; ring
    rw [reach, h2] at h1
    have h3 : (0 : ℝ) ≤ N - (k + 1) := by rw [← h2]; exact Nat.cast_nonneg _
    have hN : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
    have h4 := mul_le_mul_of_nonneg_left h1 hN.le
    have h5 := mul_le_mul_of_nonneg_left ih h3
    have h6 : (0 : ℝ) < N - k := by linarith
    refine le_of_mul_le_mul_left ?_ h6
    push_cast; linarith

lemma line_sum (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) {h : ℝ} {n : ℕ} (hn : n + 1 ≤ N) (hr : h ≤ reach v N n) : ∀ k ≤ n + 1, h * (k * (k + 1)) ≤ 2 * N * ∑ j ∈ range k, v (j + 1)
  | 0, _ => by simp
  | k + 1, hk => by
    have ih := line_sum hv h0 hn hr k (by omega)
    have h1 := line_up hv h0 hn hr (k + 1) hk
    rw [sum_range_succ]; push_cast at h1 ⊢; linarith

/-- What holds at every time if a find can be had again. -/
structure Books (v : ℕ → ℝ) (N : ℕ) (α C κ : ℝ) (y : ℕ → ℝ) (s : Book) : Prop where
  ref0 : 0 ≤ s.ref
  dug0 : 0 ≤ s.dug
  best : ∀ i < s.seen, y i - κ ≤ s.ref
  paid : s.dug + s.used * reach v N s.own ≤ s.paid
  high : 0 < s.used → reach v N s.own ≤ s.ref
  same : s.used = 0 → s.paid = s.dug
  free : 0 < s.seen → Affords v N α C s
  none : s.seen = 0 → s.used = 0 ∧ s.ref = 0

lemma got_nonneg (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hy : ∀ x, 0 ≤ y x) (hz : ∀ t, 0 ≤ z t) : ∀ t, 0 ≤ (live v κ y z act t).got
  | 0 => le_rfl
  | t + 1 => by
    have h := got_nonneg hv h0 hy hz t
    rw [live]; cases act t (live v κ y z act t) <;> simp only [step]
    · exact add_nonneg h (sure_nonneg hv h0 _)
    · exact add_nonneg h (hz _)
    · exact add_nonneg h (hy _)

variable (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C)
include hv h0 hα hC

/-- The rule earns only while the earner can still come to more than the best find pays. -/
lemma earns {s : Book} (hs : Books v N α C κ y s) (hg : 0 ≤ s.got) (h : rule v N α C s = .earn) : s.ref < reach v N s.own ∧ ¬ Room v N α C s := by
  unfold rule at h; split_ifs at h with h1 h2
  refine ⟨?_, h1⟩
  by_contra h3
  push Not at h3
  rcases Nat.eq_zero_or_pos s.seen with h4 | h4
  · obtain ⟨h5, h6⟩ := hs.none h4
    have h7 : reach v N s.own = 0 := le_antisymm (h6 ▸ h3) (reach_nonneg hv h0 _)
    refine h1 ⟨?_, ?_⟩
    · have h8 := hs.same h5
      have h9 := mul_nonneg hα (add_nonneg hg (mul_nonneg (sure_nonneg hv h0 (s.own + 1)) (Nat.cast_nonneg (N - (s.clock + 2)) : (0 : ℝ) ≤ _)))
      rw [h7, h8]; linarith [hs.dug0]
    · rw [h6, zero_mul, add_zero, mul_zero]; linarith [hs.dug0, mul_nonneg hα hg]
  · exact h2 ⟨hs.free h4, h3⟩

lemma uses {s : Book} (h : rule v N α C s = .use) : reach v N s.own ≤ s.ref ∧ ¬ Room v N α C s := by
  unfold rule at h; split_ifs at h with h1 h2
  exact ⟨h2.2, h1⟩

lemma explores {s : Book} (h : rule v N α C s = .practise) : Room v N α C s := by
  unfold rule at h; split_ifs at h with h1 h2
  exact h1

lemma books (hκ : 0 ≤ κ) (hy : ∀ x, 0 ≤ y x) (hz : ∀ t, 0 ≤ z t) (keeps : Again v N α C κ y z) : ∀ t ≤ N, Books v N α C κ y (life v N α C κ y z t)
  | 0, _ => ⟨le_rfl, le_rfl, fun i hi => absurd hi (Nat.not_lt_zero _), by simp [live], fun h => absurd h (lt_irrefl _), fun _ => rfl, fun h => absurd h (lt_irrefl _), fun _ => ⟨rfl, rfl⟩⟩
  | t + 1, ht => by
    have ih := books hκ hy hz keeps t (by omega)
    have hc := live_clock (v := v) (κ := κ) (y := y) (z := z) (act := fun _ => rule v N α C) t
    have hg := got_nonneg (κ := κ) (act := fun _ => rule v N α C) hv h0 hy hz t
    have hk := keeps t (by omega)
    rw [life, live]
    rw [life] at ih hk
    set s := live v κ y z (fun _ => rule v N α C) t
    have hr : ((N - (s.clock + 1) : ℕ) : ℝ) ≤ (N - (s.clock + 2) : ℕ) + 1 := by exact_mod_cast (by omega : N - (s.clock + 1) ≤ N - (s.clock + 2) + 1)
    have hr0 : (0 : ℝ) ≤ (N - (s.clock + 2) : ℕ) := Nat.cast_nonneg _
    have hv1 := sure_nonneg hv h0 (s.own + 1)
    cases h : rule v N α C s with
    | earn =>
      obtain ⟨h1, -⟩ := earns hv h0 hα hC ih hg h
      have hu : s.used = 0 := by
        by_contra hu; exact absurd (ih.high (Nat.pos_of_ne_zero hu)) (not_le.2 h1)
      have hp := ih.same hu
      simp only [step]
      refine ⟨ih.ref0, ih.dug0, ih.best, by rw [hu, hp]; simp, fun h => by simp only [hu] at h; omega, ih.same, fun h2 => ?_, ih.none⟩
      have h3 := ih.free h2
      simp only at h2
      have hd := reach_down hv (n := s.own) (N := N) (by simp only [Book.clock] at hc; omega)
      unfold Affords at h3 ⊢
      rw [show Book.clock { s with own := s.own + 1, got := s.got + v (s.own + 1) } + 1 = s.clock + 2 by simp only [Book.clock]; omega]
      simp only
      have h4 := mul_le_mul_of_nonneg_left hd (by positivity : (0 : ℝ) ≤ s.seen + s.used + 1)
      have h5 := mul_le_mul_of_nonneg_right (hv.1 (s.own + 1).le_succ) hr0
      have h6 := mul_le_mul_of_nonneg_left hr hv1
      rw [Nat.succ_eq_add_one] at h5
      have h7 := mul_le_mul_of_nonneg_left (by linarith : s.got + v (s.own + 1) * (N - (s.clock + 1) : ℕ) ≤ s.got + v (s.own + 1) + v (s.own + 1 + 1) * (N - (s.clock + 2) : ℕ)) hα
      linarith
    | use =>
      obtain ⟨h1, h1'⟩ := uses hv h0 hα hC h
      have h2 := hk h
      have hs : 0 < s.seen := by
        by_contra hs
        obtain ⟨h5, h6⟩ := ih.none (by omega)
        have h7 : reach v N s.own = 0 := le_antisymm (h6 ▸ h1) (reach_nonneg hv h0 _)
        refine h1' ⟨?_, ?_⟩
        · have h8 := ih.same h5
          have h9 := mul_nonneg hα (add_nonneg hg (mul_nonneg hv1 hr0))
          rw [h7, h8]; linarith [ih.dug0]
        · rw [h6, zero_mul, add_zero, mul_zero]; linarith [ih.dug0, mul_nonneg hα hg]
      simp only [step, min_eq_left h2]
      refine ⟨ih.ref0, ih.dug0, ih.best, ?_, fun _ => h1, fun h => by simp at h, fun _ => ?_, fun h => by simp only at h; omega⟩
      · push_cast; linarith [ih.paid]
      · have h3 := ih.free hs
        unfold Affords at h3 ⊢
        rw [show Book.clock { s with used := s.used + 1, paid := s.paid + z t, got := s.got + z t, ref := s.ref } + 1 = s.clock + 2 by simp only [Book.clock]; omega]
        simp only
        have h4 := (reach_self (N := N) hv s.own).trans (h1.trans h2)
        have h6 := mul_le_mul_of_nonneg_left hr hv1
        have h7 := mul_le_mul_of_nonneg_left (by linarith : s.got + v (s.own + 1) * (N - (s.clock + 1) : ℕ) ≤ s.got + z t + v (s.own + 1) * (N - (s.clock + 2) : ℕ)) hα
        push_cast; linarith
    | practise =>
      have h1 := explores hv h0 hα hC h
      simp only [step]
      refine ⟨ih.ref0.trans (le_max_left _ _), add_nonneg ih.dug0 (hy _), fun i hi => ?_, by linarith [ih.paid], fun h => (ih.high h).trans (le_max_left _ _), fun h => by rw [ih.same h], fun _ => ?_, fun h => by simp at h⟩
      · rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h2 | h2
        · exact (ih.best i h2).trans (le_max_left _ _)
        · rw [h2]; exact le_max_right _ _
      · have h3 := h1.1
        unfold Affords
        rw [show Book.clock { s with seen := s.seen + 1, paid := s.paid + y s.seen, dug := s.dug + y s.seen, got := s.got + y s.seen, ref := max s.ref (y s.seen - κ) } + 1 = s.clock + 2 by simp only [Book.clock]; omega]
        simp only
        have := mul_nonneg hα (hy s.seen)
        push_cast; linarith [hy s.seen]

/-- Why the rule may have to wait: while exploring has no room, little time has passed. -/
lemma no_room {s : Book} (hs : Books v N α C κ y s) (hg : s.got = ∑ k ∈ range s.own, v (k + 1) + s.paid) (hN : s.clock < N) (hq : 4 * (1 + α) * (s.seen + 2) ≤ α * N) (hw : 2 * ((s.own : ℝ) + s.used) ≤ N) (h : ¬ Room v N α C s) :
    α * (s.own + s.used + 1) < 2 * (s.seen + 2) := by
  by_contra hno
  push Not at hno
  have hNp : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
  have hαp : 0 < α := by
    rcases hα.eq_or_lt with h1 | h1
    · rw [← h1] at hq; have : (0 : ℝ) ≤ s.seen := Nat.cast_nonneg _
      linarith
    · exact h1
  set q : ℝ := s.seen + 2 with hq'
  have hq2 : 2 ≤ q := by rw [hq']; linarith [(Nat.cast_nonneg s.seen : (0 : ℝ) ≤ s.seen)]
  set r : ℝ := ((N - (s.clock + 2) : ℕ) : ℝ) with hr
  have hr0 : 0 ≤ r := Nat.cast_nonneg _
  have hr1 : (N : ℝ) - s.own - s.used - q ≤ r := by
    have : N ≤ (N - (s.clock + 2)) + (s.own + s.used + s.seen + 2) := by simp only [Book.clock]; omega
    have : (N : ℝ) ≤ r + (s.own + s.used + s.seen + 2) := by rw [hr]; exact_mod_cast this
    rw [hq']; linarith
  have hn0 : (0 : ℝ) ≤ s.own := Nat.cast_nonneg _
  have hu0 : (0 : ℝ) ≤ s.used := Nat.cast_nonneg _
  have hq4 : 4 * q ≤ N := by
    have h1 : α * (4 * q) ≤ α * N := by linarith
    exact le_of_mul_le_mul_left h1 hαp
  have hE := half_sum hv h0 s.own
  set E := ∑ k ∈ range s.own, v (k + 1)
  have hv1 := sure_nonneg hv h0 (s.own + 1)
  have hR := reach_nonneg (N := N) hv h0 s.own
  have hrat := reach_ratio hv h0 (n := s.own) (N := N) (by simp only [Book.clock] at hN; omega)
  have hp := hs.paid
  have hd := hs.dug0
  have hE0 : 0 ≤ E := (mul_nonneg (by positivity) hv1).trans hE
  have hup := mul_nonneg hu0 hR
  rw [Room, not_and_or] at h
  rcases h with h | h
  · push Not at h
    rw [← hr] at h
    set R := reach v N s.own
    set n : ℝ := (s.own : ℝ)
    set u : ℝ := (s.used : ℝ)
    set V := v (s.own + 1)
    have h1 : C + s.paid + α * (n / 2 * V + u * R + V * r) < (q + u) * R := by
      have := mul_le_mul_of_nonneg_left (by linarith : n / 2 * V + u * R + V * r ≤ s.got + V * r) hα
      linarith
    have h2 : α * (n / 2 * V + u * R + V * r) < q * R := by linarith
    have hRp : 0 < R := by
      rcases hR.eq_or_lt with h3 | h3
      · rw [← h3] at h2
        have := mul_nonneg hα (add_nonneg (add_nonneg (mul_nonneg (by positivity : 0 ≤ n / 2) hv1) (by rw [mul_zero] : (0 : ℝ) ≤ u * 0)) (mul_nonneg hv1 hr0))
        linarith
      · exact h3
    have h3 : R * (α * ((n + 1) * (n / 2 + r) + u * N)) < R * (q * N) := by
      have a1 := mul_le_mul_of_nonneg_left hrat (mul_nonneg hα (by positivity : 0 ≤ n / 2 + r))
      have a2 := mul_lt_mul_of_pos_right h2 hNp
      linarith
    have h4 := lt_of_mul_lt_mul_left h3 hR
    have h5 : (n + u + 1) * (N / 2) ≤ (n + 1) * (n / 2 + r) + u * N := by
      have b1 := mul_le_mul_of_nonneg_left hr1 (by positivity : 0 ≤ n + 1)
      have b2 := mul_nonneg hu0 (by linarith : 0 ≤ u / 2 - 1 / 2 + q)
      have b3 := mul_nonneg (by positivity : 0 ≤ n + u + 1) (by linarith : 0 ≤ N / 2 - (n + u) / 2 - q)
      linarith
    have h6 := mul_le_mul_of_nonneg_left h5 hα
    have h7 := mul_le_mul_of_nonneg_right hno (by positivity : (0 : ℝ) ≤ N / 2)
    linarith
  · push Not at h
    rw [← hr, ← hq'] at h
    have hgot : 0 ≤ s.got := by rw [hg]; linarith
    have h1 : α * s.ref * r < q * s.ref := by linarith [mul_nonneg hα hgot]
    have h2 : 0 < s.ref := by
      rcases hs.ref0.eq_or_lt with h3 | h3
      · rw [← h3] at h1; simp at h1
      · exact h3
    have h3 : α * r < q := lt_of_mul_lt_mul_right (by linarith : α * r * s.ref < q * s.ref) h2.le
    have h4 := mul_le_mul_of_nonneg_left hr1 hα
    have h5 := mul_le_mul_of_nonneg_left hw hα
    linarith [mul_pos hαp hNp]

variable (hκ : 0 ≤ κ) (hy : ∀ x, 0 ≤ y x) (hz : ∀ t, 0 ≤ z t) (keeps : Again v N α C κ y z)
include hκ hy hz keeps

lemma waits {m : ℕ} (hm : 4 * (1 + α) * (m + 1) ≤ α * N) : ∀ t ≤ N, (life v N α C κ y z t).seen < m → α * ((life v N α C κ y z t).own + (life v N α C κ y z t).used) ≤ 2 * (m + 1)
  | 0, _, _ => by simp only [life, live, Nat.cast_zero, add_zero, mul_zero]; positivity
  | t + 1, ht, h => by
    have ih := waits hm t (by omega)
    have hb := books hv h0 hα hC hκ hy hz keeps t (by omega)
    have hc := live_clock (v := v) (κ := κ) (y := y) (z := z) (act := fun _ => rule v N α C) t
    have hg := live_got (v := v) (κ := κ) (y := y) (z := z) (act := fun _ => rule v N α C) t
    have hg0 := got_nonneg (κ := κ) (act := fun _ => rule v N α C) hv h0 hy hz t
    rw [life, live] at h ⊢
    rw [life] at ih hb
    set s := live v κ y z (fun _ => rule v N α C) t
    have hNp : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
    have hαp : 0 < α := by
      rcases hα.eq_or_lt with h1 | h1
      · rw [← h1] at hm; have : (0 : ℝ) ≤ m := Nat.cast_nonneg _
        linarith
      · exact h1
    have key : ¬ Room v N α C s → s.seen < m → α * (s.own + s.used + 1) ≤ 2 * (m + 1) := fun h1 h2 => by
      have h3 : (s.seen : ℝ) + 2 ≤ m + 1 := by exact_mod_cast (by omega : s.seen + 2 ≤ m + 1)
      have h4 := ih h2
      refine (no_room hv h0 hα hC hb hg (by omega) ?_ ?_ h1).le.trans (by linarith)
      · exact (mul_le_mul_of_nonneg_left h3 (by positivity)).trans hm
      · refine le_of_mul_le_mul_left (?_ : α * (2 * ((s.own : ℝ) + s.used)) ≤ α * N) hαp
        have : 0 ≤ α * ((m : ℝ) + 1) := by positivity
        linarith
    cases hr : rule v N α C s with
    | earn =>
      rw [hr] at h
      have := key (earns hv h0 hα hC hb hg0 hr).2 h
      simp only [step]; push_cast; linarith
    | use =>
      rw [hr] at h
      have := key (uses hv h0 hα hC hr).2 h
      simp only [step]; push_cast; linarith
    | practise =>
      rw [hr] at h
      exact ih (by simp only [step] at h; omega)

lemma seen_step (t : ℕ) : (life v N α C κ y z t).seen ≤ (life v N α C κ y z (t + 1)).seen ∧ (life v N α C κ y z (t + 1)).seen ≤ (life v N α C κ y z t).seen + 1 := by
  simp only [life, live]; cases rule v N α C (live v κ y z (fun _ => rule v N α C) t) <;> simp [step]

/-- **The allowance reaches `m` explored episodes** if `4 (1 + α) (m + 1) ≤ α N`, and soon: at most `2 (m + 1) / α` other episodes come before. -/
theorem reached {m : ℕ} (hm : 4 * (1 + α) * (m + 1) ≤ α * N) : ∃ T ≤ N, (life v N α C κ y z T).seen = m ∧ α * ((T : ℝ) - m) ≤ 2 * (m + 1) := by
  have hαN : 0 < α * N := lt_of_lt_of_le (by positivity) hm
  have hex : ∃ t, t ≤ N ∧ m ≤ (life v N α C κ y z t).seen := by
    refine ⟨N, le_rfl, ?_⟩
    by_contra h
    push Not at h
    have h1 := waits hv h0 hα hC hκ hy hz keeps hm N le_rfl h
    have hc := live_clock (v := v) (κ := κ) (y := y) (z := z) (act := fun _ => rule v N α C) N
    have h2 : (N : ℝ) ≤ (life v N α C κ y z N).own + (life v N α C κ y z N).used + m := by simp only [Book.clock] at hc; exact_mod_cast (by simp only [life] at h ⊢; omega)
    have h3 := mul_le_mul_of_nonneg_left h2 hα
    have h4 : 0 ≤ α * (m : ℝ) := by positivity
    linarith [(Nat.cast_nonneg m : (0 : ℝ) ≤ m)]
  classical
  obtain ⟨hT, hs⟩ := Nat.find_spec hex
  set T := Nat.find hex with hTd
  have hc := live_clock (v := v) (κ := κ) (y := y) (z := z) (act := fun _ => rule v N α C) T
  rcases Nat.eq_zero_or_pos T with h1 | h1
  · rw [h1] at hs
    have h2 : m = 0 := by simpa [life, live] using hs
    refine ⟨0, Nat.zero_le _, by rw [h2]; rfl, ?_⟩
    rw [h2]; norm_num
  · obtain ⟨t, ht⟩ : ∃ t, T = t + 1 := ⟨T - 1, by omega⟩
    have h2 : (life v N α C κ y z t).seen < m := by
      by_contra h3
      exact Nat.find_min hex (show t < Nat.find hex by omega) ⟨by omega, by omega⟩
    have h3 := seen_step hv h0 hα hC hκ hy hz keeps t
    rw [← ht] at h3
    have h4 := waits hv h0 hα hC hκ hy hz keeps hm t (by omega) h2
    have hc' := live_clock (v := v) (κ := κ) (y := y) (z := z) (act := fun _ => rule v N α C) t
    refine ⟨T, hT, by omega, ?_⟩
    have h5 : T - m = t + 1 - m := by rw [ht]
    have h6 : (T : ℝ) = (life v N α C κ y z t).own + (life v N α C κ y z t).used + m := by
      simp only [Book.clock] at hc'; exact_mod_cast (by simp only [life] at h2 h3 hs ⊢; omega)
    rw [h6]; linarith

lemma seen_mono : Monotone fun t => (life v N α C κ y z t).seen := monotone_nat_of_le_succ fun t => (seen_step hv h0 hα hC hκ hy hz keeps t).1

/-- What an episode at home pays: the find if it beats all that the earner can still come to, the earner if not. -/
noncomputable def home (v : ℕ → ℝ) (N : ℕ) (s : Book) : ℝ := if reach v N s.own ≤ s.ref then s.ref else v (s.own + 1)

lemma home_ge (s : Book) : v (s.own + 1) ≤ home v N s := by
  unfold home; split_ifs with h
  · exact (reach_self hv _).trans h
  · exact le_rfl

/-- Time explored after the find is paid for at what the find pays. -/
lemma dug_for {h : ℝ} (hh : 0 ≤ h) {m j : ℕ} (hj : j < m) (hf : h ≤ y j - κ) : ∀ t ≤ N,
    (((life v N α C κ y z t).seen : ℝ) - m) * h ≤ C + (life v N α C κ y z t).dug + α * ((life v N α C κ y z t).got + home v N (life v N α C κ y z t) * (N - t : ℕ))
  | 0, _ => by
    have h1 := home_ge hv h0 hα hC hκ hy hz keeps (life v N α C κ y z 0)
    have h2 := mul_nonneg hα (mul_nonneg ((sure_nonneg hv h0 _).trans h1) (Nat.cast_nonneg (N - 0) : (0 : ℝ) ≤ _))
    have h3 := mul_nonneg (Nat.cast_nonneg m : (0 : ℝ) ≤ m) hh
    simp only [life, live, Nat.cast_zero, zero_add, zero_sub, add_zero] at h2 ⊢; linarith
  | t + 1, ht => by
    have ih := dug_for hh hj hf t (by omega)
    have hb := books hv h0 hα hC hκ hy hz keeps t (by omega)
    have hb' := books hv h0 hα hC hκ hy hz keeps (t + 1) ht
    have hc := live_clock (v := v) (κ := κ) (y := y) (z := z) (act := fun _ => rule v N α C) t
    have hg0 := got_nonneg (κ := κ) (act := fun _ => rule v N α C) hv h0 hy hz t
    have hg0' := got_nonneg (κ := κ) (act := fun _ => rule v N α C) hv h0 hy hz (t + 1)
    have hk := keeps t (by omega)
    have hH := home_ge hv h0 hα hC hκ hy hz keeps (life v N α C κ y z (t + 1))
    rw [life, live] at hb' hH ⊢
    rw [live] at hg0'
    rw [life] at ih hb hk
    set s := live v κ y z (fun _ => rule v N α C) t
    have hr : ((N - t : ℕ) : ℝ) = (N - (t + 1) : ℕ) + 1 := by exact_mod_cast (by omega : N - t = N - (t + 1) + 1)
    have hr0 : (0 : ℝ) ≤ (N - (t + 1) : ℕ) := Nat.cast_nonneg _
    cases hru : rule v N α C s with
    | earn =>
      have h1 := (earns hv h0 hα hC hb hg0 hru).1
      rw [hru] at hH
      have e1 : home v N s = v (s.own + 1) := ite_eq_right (not_le.2 h1)
      have h2 := (hv.1 (s.own + 1).le_succ).trans hH
      rw [e1, hr] at ih
      have h3 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h2 hr0) hα
      simp only [step] at h3 ⊢; linarith
    | use =>
      have h1 := (uses hv h0 hα hC hru).1
      have h2 := hk hru
      have e1 : home v N s = s.ref := ite_eq_left h1
      have e2 : home v N (step v κ y z t s .use) = s.ref := by simp only [home, step, min_eq_left h2]; exact ite_eq_left h1
      rw [e2]; rw [e1, hr] at ih
      have h3 := mul_le_mul_of_nonneg_left h2 hα
      simp only [step]; linarith
    | practise =>
      have h1 := explores hv h0 hα hC hru
      rw [hru] at hH hb' hg0'
      have hH0 := mul_nonneg hα (add_nonneg hg0' (mul_nonneg ((sure_nonneg hv h0 _).trans hH) hr0))
      by_cases hsm : s.seen < m
      · have h2 : ((step v κ y z t s .practise).seen : ℝ) - m ≤ 0 := by
          simp only [step]; rw [sub_nonpos]; exact_mod_cast hsm
        have h3 := mul_nonneg (by linarith : 0 ≤ -(((step v κ y z t s .practise).seen : ℝ) - m)) hh
        have h4 := hb'.dug0
        linarith
      · have hF : h ≤ s.ref := hf.trans (hb.best j (by omega))
        have hm0 : (0 : ℝ) ≤ m := Nat.cast_nonneg _
        have hs0 : (0 : ℝ) ≤ s.seen := Nat.cast_nonneg _
        have hr2 : ((N - (s.clock + 2) : ℕ) : ℝ) ≤ (N - (t + 1) : ℕ) := Nat.cast_le.2 (by omega)
        have hr20 : (0 : ℝ) ≤ (N - (s.clock + 2) : ℕ) := Nat.cast_nonneg _
        have hαy := mul_nonneg hα (hy s.seen)
        have hmh := mul_nonneg hm0 hh
        by_cases hR : reach v N s.own ≤ s.ref
        · have h2 := h1.2
          have h3 : s.ref ≤ home v N (step v κ y z t s .practise) := by
            have e : home v N (step v κ y z t s .practise) = max s.ref (y s.seen - κ) := ite_eq_left (hR.trans (le_max_left _ _))
            rw [e]; exact le_max_left _ _
          have h4 := mul_le_mul h3 hr2 hr20 (hb.ref0.trans h3)
          have h5 := mul_le_mul_of_nonneg_left h4 hα
          have h6 := mul_le_mul_of_nonneg_left hF (by positivity : (0 : ℝ) ≤ s.seen + 2)
          simp only [step] at h5 ⊢; push_cast; linarith [hy s.seen]
        · have hu : s.used = 0 := by
            by_contra hu; exact hR (hb.high (Nat.pos_of_ne_zero hu))
          have h2 := h1.1
          rw [hb.same hu, hu] at h2
          have h4 := mul_le_mul hH hr2 hr20 ((sure_nonneg hv h0 _).trans hH)
          have h5 := mul_le_mul_of_nonneg_left h4 hα
          have h6 := mul_le_mul_of_nonneg_left (hF.trans (not_le.1 hR).le) (by positivity : (0 : ℝ) ≤ s.seen + 2)
          simp only [step] at h5 ⊢; push_cast at h2 ⊢; linarith [hy s.seen]

/-- After the find at time `T`: uses pay what it pays, and the earner is kept only while it is on its way to more. -/
lemma after {h : ℝ} (hh : 0 ≤ h) {m j T : ℕ} (hj : j < m) (hf : h ≤ y j - κ) (hT : (life v N α C κ y z T).seen = m) : ∀ d, T + d ≤ N →
    (life v N α C κ y z (T + d)).dug + h * (((life v N α C κ y z (T + d)).used : ℝ) - (life v N α C κ y z T).used) ≤ (life v N α C κ y z (T + d)).paid ∧
      (life v N α C κ y z T).used ≤ (life v N α C κ y z (T + d)).used ∧
      ((life v N α C κ y z (T + d)).own = (life v N α C κ y z T).own ∨ (life v N α C κ y z T).used = 0 ∧
        h * ((life v N α C κ y z (T + d)).own * ((life v N α C κ y z (T + d)).own + 1)) ≤ 2 * N * ∑ k ∈ range (life v N α C κ y z (T + d)).own, v (k + 1))
  | 0, ht => by
    have hb := books hv h0 hα hC hκ hy hz keeps T ht
    have := hb.paid
    have h1 := mul_nonneg (Nat.cast_nonneg (life v N α C κ y z T).used : (0 : ℝ) ≤ _) (reach_nonneg (N := N) hv h0 (life v N α C κ y z T).own)
    exact ⟨by simp only [add_zero, sub_self, mul_zero]; linarith, le_rfl, Or.inl rfl⟩
  | d + 1, ht => by
    have ih := after hh hj hf hT d (by omega)
    have hb := books hv h0 hα hC hκ hy hz keeps (T + d) (by omega)
    have hc := live_clock (v := v) (κ := κ) (y := y) (z := z) (act := fun _ => rule v N α C) (T + d)
    have hg0 := got_nonneg (κ := κ) (act := fun _ => rule v N α C) hv h0 hy hz (T + d)
    have hk := keeps (T + d) (by omega)
    have hF : h ≤ (life v N α C κ y z (T + d)).ref := hf.trans (hb.best j (lt_of_lt_of_le hj (hT ▸ seen_mono hv h0 hα hC hκ hy hz keeps (Nat.le_add_right T d))))
    obtain ⟨ih1, ih0, ih2⟩ := ih
    rw [← add_assoc, show life v N α C κ y z (T + d + 1) = step v κ y z (T + d) (life v N α C κ y z (T + d)) (rule v N α C (life v N α C κ y z (T + d))) from rfl]
    set s := life v N α C κ y z (T + d)
    set s0 := life v N α C κ y z T
    cases hru : rule v N α C s with
    | earn =>
      have h1 := (earns hv h0 hα hC hb hg0 hru).1
      have hu : s.used = 0 := by
        by_contra hu; exact absurd (hb.high (Nat.pos_of_ne_zero hu)) (not_le.2 h1)
      refine ⟨by simpa only [step] using ih1, ih0, Or.inr ⟨by omega, ?_⟩⟩
      have hn : s.own + 1 ≤ N := by
        have : s.clock = T + d := hc
        simp only [Book.clock] at this; omega
      exact line_sum hv h0 hn (hF.trans h1.le) (s.own + 1) le_rfl
    | use =>
      have h2 := hF.trans (hk hru)
      simp only [step]; push_cast
      exact ⟨by linarith, by omega, ih2⟩
    | practise =>
      simp only [step]
      exact ⟨by linarith, ih0, ih2⟩

/-- **What the find is worth.** Some episode among the first `m` explored shows pay of at least `h`, after `κ`. If the allowance reaches `m`, then half of what `h` pays in `N - 2 m` episodes is made, up to the factor `1 + α` and `C`. -/
theorem worth {h : ℝ} (hh : 0 ≤ h) {m j : ℕ} (hj : j < m) (hf : h ≤ y j - κ) (hm : 4 * (1 + α) * (m + 1) ≤ α * N) : h * (N / 2 - m) ≤ (1 + α) * (life v N α C κ y z N).got + C := by
  obtain ⟨T, hT, hTm, hTw⟩ := reached hv h0 hα hC hκ hy hz keeps hm
  obtain ⟨d, hd⟩ : ∃ d, N = T + d := ⟨N - T, by omega⟩
  obtain ⟨h1, h2, h3⟩ := after hv h0 hα hC hκ hy hz keeps hh hj hf hTm d hd.ge
  have h4 := dug_for hv h0 hα hC hκ hy hz keeps hh hj hf N le_rfl
  have hc := live_clock (v := v) (κ := κ) (y := y) (z := z) (act := fun _ => rule v N α C) N
  have hcT := live_clock (v := v) (κ := κ) (y := y) (z := z) (act := fun _ => rule v N α C) T
  have hg := live_got (v := v) (κ := κ) (y := y) (z := z) (act := fun _ => rule v N α C) N
  rw [← hd] at h1 h2 h3
  rw [Nat.sub_self, Nat.cast_zero, mul_zero, add_zero] at h4
  rw [← life] at hc hcT hg
  set s := life v N α C κ y z N
  set s0 := life v N α C κ y z T
  have hNr : (N : ℝ) = s.own + s.used + s.seen := by simp only [Book.clock] at hc; exact_mod_cast hc.symm
  have hTr : (T : ℝ) - m = s0.own + s0.used := by
    simp only [Book.clock] at hcT; rw [hTm] at hcT; rw [sub_eq_iff_eq_add]; exact_mod_cast hcT.symm
  have hNp : 0 < α * N := lt_of_lt_of_le (by positivity) hm
  have hαp : 0 < α := by
    rcases hα.eq_or_lt with h5 | h5
    · rw [← h5, zero_mul] at hNp; exact absurd hNp (lt_irrefl _)
    · exact h5
  have hN0 : (0 : ℝ) < N := (mul_pos_iff_of_pos_left hαp).1 hNp
  have hE : 0 ≤ ∑ k ∈ range s.own, v (k + 1) := sum_nonneg fun k _ => sure_nonneg hv h0 _
  rcases h3 with h3 | ⟨h3, h5⟩
  · have h6 : (s0.own : ℝ) + s0.used ≤ N / 2 := by
      refine le_of_mul_le_mul_left (?_ : α * ((s0.own : ℝ) + s0.used) ≤ α * (N / 2)) hαp
      rw [← hTr]; have : 0 ≤ α * ((m : ℝ) + 1) := by positivity
      linarith
    have h7 := mul_le_mul_of_nonneg_left (show (N : ℝ) / 2 - m ≤ (s.used - s0.used) + (s.seen - m) by rw [← h3] at h6; linarith) hh
    linarith
  · rw [h3, Nat.cast_zero, sub_zero] at h1
    have h6 : h * (s.own ^ 2 / (2 * N)) ≤ ∑ k ∈ range s.own, v (k + 1) := by
      rw [mul_div_assoc', div_le_iff₀ (by positivity)]
      linarith [mul_nonneg hh (Nat.cast_nonneg s.own : (0 : ℝ) ≤ s.own)]
    have h7 : (N : ℝ) / 2 ≤ s.own ^ 2 / (2 * N) + s.used + s.seen := by
      have : (s.own : ℝ) ^ 2 / (2 * N) + s.used + s.seen - N / 2 = (N - s.own) ^ 2 / (2 * N) := by
        rw [show (s.used : ℝ) = N - s.own - s.seen by linarith]; field_simp; ring
      have h8 : 0 ≤ ((N : ℝ) - s.own) ^ 2 / (2 * N) := by positivity
      linarith
    have h8 := mul_le_mul_of_nonneg_left h7 hh
    linarith
end Find

/-! ### Part (ii): when the allowance never stops the memory -/

section Stays

/-- The books of a life that has only earned, for `n` episodes. -/
def earning (v : ℕ → ℝ) (n : ℕ) : Book := ⟨n, 0, 0, 0, 0, ∑ k ∈ range n, v (k + 1), 0⟩

/-- Exploring begins after `n0` episodes: the first time there is room for it. This depends on the earner, `N`, `α` and `C` only. -/
def Begins (v : ℕ → ℝ) (N : ℕ) (α C : ℝ) (n0 : ℕ) : Prop := n0 < N ∧ (∀ n < n0, ¬ Room v N α C (earning v n)) ∧ Room v N α C (earning v n0)

variable (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C)
include hv h0 hα hC

lemma earning_books (n : ℕ) : Books v N α C κ y (earning v n) :=
  ⟨le_rfl, le_rfl, fun i hi => absurd hi (Nat.not_lt_zero _), by simp [earning], fun h => absurd h (lt_irrefl _), fun _ => rfl, fun h => absurd h (lt_irrefl _), fun _ => ⟨rfl, rfl⟩⟩

lemma earning_got (n : ℕ) : 0 ≤ (earning v n).got := show 0 ≤ ∑ k ∈ range n, v (k + 1) from sum_nonneg fun _ _ => sure_nonneg hv h0 _

/-- Exploring begins soon: after at most `4 / α` episodes. -/
theorem begins_soon (hN : 8 * (1 + α) ≤ α * N) : ∃ n0, Begins v N α C n0 ∧ α * n0 ≤ 4 := by
  have hNp : 0 < α * N := by linarith
  have hαp : 0 < α := by
    rcases hα.eq_or_lt with h | h
    · rw [← h, zero_mul] at hNp; exact absurd hNp (lt_irrefl _)
    · exact h
  have hN8 : (8 : ℝ) ≤ N := le_of_mul_le_mul_left (by linarith : α * 8 ≤ α * N) hαp
  have hN8' : 8 ≤ N := by exact_mod_cast hN8
  have key : ∀ n, 2 * n ≤ N → ¬ Room v N α C (earning v n) → α * ((n : ℝ) + 1) < 4 := fun n hn h => by
    have h1 := no_room (κ := 0) (y := 0) hv h0 hα hC (earning_books hv h0 hα hC n) (by simp [earning]) (by simp only [earning, Book.clock]; omega) (by simp only [earning, Nat.cast_zero]; linarith)
      (by simp only [earning, Nat.cast_zero, add_zero]; exact_mod_cast hn) h
    simp only [earning, Nat.cast_zero, add_zero, zero_add] at h1; linarith
  have hex : ∃ n, Room v N α C (earning v n) := by
    refine ⟨N / 2, ?_⟩
    by_contra h
    have h1 := key (N / 2) (by omega) h
    have h2 : (N : ℝ) / 2 ≤ ((N / 2 : ℕ) : ℝ) + 1 := by
      rw [div_le_iff₀ (by norm_num)]; exact_mod_cast (by omega : N ≤ (N / 2 + 1) * 2)
    have := mul_le_mul_of_nonneg_left h2 hα
    linarith
  classical
  have hle : ∀ n < Nat.find hex, 2 * n ≤ N := fun n hn => by
    by_contra h
    have h1 : ¬ Room v N α C (earning v (N / 2)) := Nat.find_min hex (by omega)
    have h2 := key (N / 2) (by omega) h1
    have h3 : (N : ℝ) / 2 ≤ ((N / 2 : ℕ) : ℝ) + 1 := by
      rw [div_le_iff₀ (by norm_num)]; exact_mod_cast (by omega : N ≤ (N / 2 + 1) * 2)
    have := mul_le_mul_of_nonneg_left h3 hα
    linarith
  refine ⟨Nat.find hex, ⟨?_, fun n hn => Nat.find_min hex hn, Nat.find_spec hex⟩, ?_⟩
  · rcases Nat.eq_zero_or_pos (Nat.find hex) with h | h
    · omega
    · have := hle (Nat.find hex - 1) (by omega); omega
  · rcases Nat.eq_zero_or_pos (Nat.find hex) with h | h
    · rw [h]; norm_num
    · have h1 := key (Nat.find hex - 1) (hle _ (by omega)) (Nat.find_min hex (by omega))
      rw [Nat.cast_sub h] at h1; push_cast at h1; linarith

lemma earns_first {n0 : ℕ} (hn : Begins v N α C n0) : ∀ t ≤ n0, life v N α C κ y z t = earning v t
  | 0, _ => rfl
  | t + 1, ht => by
    have ih := earns_first hn t (by omega)
    have hr := hn.2.1 t (by omega)
    have hru : rule v N α C (earning v t) = .earn := by
      cases h : rule v N α C (earning v t) with
      | earn => rfl
      | practise => exact absurd (explores hv h0 hα hC h) hr
      | use =>
        have h1 := (uses hv h0 hα hC h).1
        have h2 : reach v N t = 0 := le_antisymm h1 (reach_nonneg hv h0 _)
        refine absurd ⟨?_, ?_⟩ hr
        · have h9 := mul_nonneg hα (add_nonneg (earning_got hv h0 hα hC t) (mul_nonneg (sure_nonneg hv h0 (t + 1)) (Nat.cast_nonneg (N - ((earning v t).clock + 2)) : (0 : ℝ) ≤ _)))
          rw [show (earning v t).own = t from rfl, h2, mul_zero, show (earning v t).paid = 0 from rfl]; linarith
        · have h9 := mul_nonneg hα (earning_got hv h0 hα hC t)
          rw [show (earning v t).ref = 0 from rfl, zero_mul, mul_zero, add_zero, show (earning v t).dug = 0 from rfl]; linarith
    rw [life] at ih ⊢
    rw [live, ih, hru]; simp only [step, earning, sum_range_succ]

/-- **The memory is never stopped.** Up to `L`, exploring has paid `A x` after `x` episodes, no episode pays more than `p`, and `afford` says that the allowance covers what is open at every time. Then the rule explores from `n0` to the end. -/
theorem stays (hκ : 0 ≤ κ) (hy : ∀ x, 0 ≤ y x) {n0 : ℕ} (hn : Begins v N α C n0) {A : ℕ → ℝ} {L p : ℝ} (hp : reach v N n0 ≤ p) (hyp : ∀ x < N - n0, y x ≤ p) (behind : ∀ x ≤ N - n0, A x - L ≤ ∑ i ∈ range x, y i)
    (afford : ∀ x < N - n0, ((x : ℝ) + 2) * p ≤ C + (1 + α) * (A x - L) + α * (∑ k ∈ range n0, v (k + 1) + v (n0 + 1) * (N - (n0 + x + 2) : ℕ))) :
    (life v N α C κ y z N).got = ∑ k ∈ range n0, v (k + 1) + ∑ i ∈ range (N - n0), y i ∧ (life v N α C κ y z N).seen = N - n0 := by
  have hp0 : 0 ≤ p := (reach_nonneg hv h0 _).trans hp
  have hvp : v (n0 + 1) ≤ p := (reach_self hv _).trans hp
  have key : ∀ x ≤ N - n0, ∃ R, 0 ≤ R ∧ R ≤ p ∧ life v N α C κ y z (n0 + x) = ⟨n0, 0, x, ∑ i ∈ range x, y i, ∑ i ∈ range x, y i, ∑ k ∈ range n0, v (k + 1) + ∑ i ∈ range x, y i, R⟩ := by
    intro x
    induction x with
    | zero => intro _; exact ⟨0, le_rfl, hp0, by rw [add_zero, earns_first hv h0 hα hC hn n0 le_rfl]; simp [earning]⟩
    | succ x ih =>
      intro hx
      obtain ⟨R, hR0, hRp, hs⟩ := ih (by omega)
      have h1 := behind x (by omega)
      have h2 := afford x (by omega)
      have hD : 0 ≤ ∑ i ∈ range x, y i := sum_nonneg fun i _ => hy i
      set D := ∑ i ∈ range x, y i
      have hE : 0 ≤ ∑ k ∈ range n0, v (k + 1) := sum_nonneg fun k _ => sure_nonneg hv h0 _
      set E := ∑ k ∈ range n0, v (k + 1)
      have hroom : Room v N α C ⟨n0, 0, x, D, D, E + D, R⟩ := by
        unfold Room
        rw [show Book.clock ⟨n0, 0, x, D, D, E + D, R⟩ + 2 = n0 + x + 2 by simp only [Book.clock]; omega]
        simp only [Nat.cast_zero, add_zero]
        set r : ℝ := ((N - (n0 + x + 2) : ℕ) : ℝ)
        have hr : 0 ≤ r := Nat.cast_nonneg _
        have h3 := mul_le_mul_of_nonneg_left h1 (by linarith : 0 ≤ 1 + α)
        have hαD := mul_nonneg hα hD
        have hαE := mul_nonneg hα hE
        constructor
        · have := mul_le_mul_of_nonneg_left hp (by positivity : (0 : ℝ) ≤ x + 2); linarith
        · rcases le_total ((x : ℝ) + 2) (α * r) with h4 | h4
          · have := mul_le_mul_of_nonneg_right h4 hR0; linarith
          · have h5 := mul_le_mul_of_nonneg_left hRp (sub_nonneg.2 h4)
            have h6 := mul_le_mul_of_nonneg_left hvp (mul_nonneg hα hr)
            linarith
      refine ⟨max R (y x - κ), hR0.trans (le_max_left _ _), max_le hRp (by linarith [hyp x (by omega)]), ?_⟩
      have hru : rule v N α C ⟨n0, 0, x, D, D, E + D, R⟩ = .practise := ite_eq_left hroom
      rw [life] at hs ⊢
      rw [← add_assoc, live, hs, hru]; simp only [step, sum_range_succ, add_assoc]; rfl
  obtain ⟨R, -, -, h⟩ := key (N - n0) le_rfl
  rw [Nat.add_sub_cancel' hn.1.le] at h
  rw [h]; exact ⟨rfl, rfl⟩
end Stays

/-! ### The floor -/

section Floor
variable {W : Type*} (b K : ℕ) (skill : ℕ → W) (pick : List (W × ℝ) → W) (pay : List W → W → ℝ)

/-- **What to explore.** Every `b`-th explored episode goes to the wants `skill 0 … skill (K - 1)` in turn. All others go to the memory, `pick`, any function of what was explored and paid. -/
noncomputable def choice (x : ℕ) (l : List (W × ℝ)) : W := if (x + 1) % b = 0 then skill (x / b % K) else pick l

/-- The explored episodes, newest first. `pay l a`: what want `a` pays after the wants `l` were practised, so practice of one may move all. -/
noncomputable def tale : ℕ → List (W × ℝ)
  | 0 => []
  | x + 1 => (choice b K skill pick x (tale x), pay ((tale x).map Prod.fst) (choice b K skill pick x (tale x))) :: tale x

/-- Pay of the `x`-th explored episode. -/
noncomputable def came (x : ℕ) : ℝ := pay ((tale b K skill pick pay x).map Prod.fst) (choice b K skill pick x (tale b K skill pick pay x))

variable {b K skill pick pay}

lemma tale_length : ∀ x, (tale b K skill pick pay x).length = x
  | 0 => rfl
  | x + 1 => by rw [tale, List.length_cons, tale_length x]

lemma count_mono (a : W) : Monotone fun x => ((tale b K skill pick pay x).map Prod.fst).count a :=
  monotone_nat_of_le_succ fun x => by simp only [tale, List.map_cons]; exact List.count_le_count_cons

lemma floor_turn (hb : 0 < b) (f : ℕ) (l : List (W × ℝ)) : choice b K skill pick (b * f + (b - 1)) l = skill (f % K) := by
  have h1 : b * f + (b - 1) + 1 = b * (f + 1) := by rw [Nat.mul_succ]; omega
  have h2 : (b * f + (b - 1)) / b = f := by rw [Nat.mul_add_div hb, Nat.div_eq_of_lt (by omega), add_zero]
  rw [choice, h1, Nat.mul_mod_right, h2]; simp

/-- **The floor finds.** If want `skill i` pays at least `h` once it has been practised `M` times, by whomever, some episode among the first `b K (M + 1)` explored pays that, whatever the memory does. -/
theorem floor_finds (hb : 0 < b) {i M : ℕ} (hi : i < K) {h : ℝ} (good : ∀ l : List W, M ≤ l.count (skill i) → h ≤ pay l (skill i)) : ∃ j < b * (K * (M + 1)), h ≤ came b K skill pick pay j := by
  have hin : ∀ r, choice b K skill pick (b * (K * r + i) + (b - 1)) (tale b K skill pick pay (b * (K * r + i) + (b - 1))) = skill i := fun r => by
    rw [floor_turn hb, Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
  have hcnt : ∀ r, r ≤ ((tale b K skill pick pay (b * (K * r + i) + (b - 1))).map Prod.fst).count (skill i) := by
    intro r
    induction r with
    | zero => exact Nat.zero_le _
    | succ r ih =>
      have h1 : b * (K * r + i) + (b - 1) + 1 ≤ b * (K * (r + 1) + i) + (b - 1) := by
        have : b * (K * r + i) + b * 1 ≤ b * (K * (r + 1) + i) := by rw [← Nat.mul_add]; exact Nat.mul_le_mul_left _ (by rw [Nat.mul_succ]; omega)
        omega
      refine le_trans ?_ (count_mono (b := b) (K := K) (skill := skill) (pick := pick) (pay := pay) (skill i) h1)
      simp only [tale, List.map_cons, hin r, List.count_cons_self]; omega
  refine ⟨b * (K * M + i) + (b - 1), ?_, ?_⟩
  · have : b * (K * M + i) + b * 1 ≤ b * (K * (M + 1)) := by rw [← Nat.mul_add]; exact Nat.mul_le_mul_left _ (by rw [Nat.mul_succ]; omega)
    omega
  · rw [came, hin M]; exact good _ (hcnt M)
end Floor

/-! ### The memory at every time, with a floor beside it -/

section Memory
open Matrix LifeList
open Bamdp.Gaussian
variable {k W : Type*} [Fintype k] [DecidableEq k] {s ℓ β c ζ X Λ D J Z : ℝ} {P0 : Matrix k k ℝ} {θ : k → ℝ} {H : ℕ} {ψ : ℕ → W → k → ℝ} {φ : ℕ → k → ℝ} {V : ℕ → W → ℝ} {w : ℕ → W} {S : ℕ → k → ℝ} {y : ℕ → ℝ} {fl : ℕ → Prop} {a : W}

/-- What an episode was foreseen to give of the pay to come: its features, and nothing in an episode of the floor. -/
noncomputable def base (fl : ℕ → Prop) (φ : ℕ → k → ℝ) (t : ℕ) : k → ℝ := if fl t then 0 else φ t

/-- What the state of the want that the memory follows did in episode `t` that was not foreseen. In an episode of the floor: all that it did. -/
noncomputable def stray (fl : ℕ → Prop) (ψ : ℕ → W → k → ℝ) (φ : ℕ → k → ℝ) (w : ℕ → W) (t : ℕ) : k → ℝ := ψ t (w t) - ψ (t + 1) (w t) - base fl φ t

/-- What is open at the end of episode `t`: the claim that is being followed, less the true pay to come of `a`, and never more than `c` per episode since the ranking memory was renewed. -/
noncomputable def owed (s ℓ β c ζ : ℝ) (P0 : Matrix k k ℝ) (ψ : ℕ → W → k → ℝ) (φ : ℕ → k → ℝ) (V : ℕ → W → ℝ) (w : ℕ → W) (S : ℕ → k → ℝ) (a : W) (t : ℕ) : ℝ :=
  min (((t + 1 : ℕ) - (fresh s ℓ P0 φ t : ℕ) : ℝ) * c) (claim β (cov s P0 φ) S ψ (fresh s ℓ P0 φ t) (t + 1) (w t) - V (t + 1) a + ζ)

/-- The memory's part of the hypotheses, for the `H` explored episodes of a life with floor `fl`: `LifeList.Lived` (the memory follows the want with the largest claim, the pay to come is linear in `θ`, an episode delays a want by at most `c`), an estimate that is never off by more than `β` widths,
and bounds: `D` on a broken promise, `J` on what the followed want's state does unforeseen, `Z` on noise. All episodes, the floor's too, are written into the memory. -/
structure Right (s ℓ β c ζ X Λ D J Z : ℝ) (P0 : Matrix k k ℝ) (θ : k → ℝ) (H : ℕ) (ψ : ℕ → W → k → ℝ) (φ : ℕ → k → ℝ) (V : ℕ → W → ℝ) (w : ℕ → W) (S : ℕ → k → ℝ) (y : ℕ → ℝ) (fl : ℕ → Prop) (a : W) : Prop where
  lived : Lived s ℓ β c ζ P0 θ H ψ φ V w S
  sure : Sure β (cov s P0 φ) S θ H
  unit : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X
  size : ∀ t, φ t ⬝ᵥ φ t ≤ Λ
  promise0 : 0 ≤ D
  promise : ∀ t < H, owed s ℓ β c ζ P0 ψ φ V w S a t ≤ D
  moves : ∀ x ≤ H, ∑ t ∈ range x, (stray fl ψ φ w t ⬝ᵥ θ + 2 * β * width (cov s P0 φ (fresh s ℓ P0 φ t)) (stray fl ψ φ w t)) ≤ J
  noise : ∀ x ≤ H, ∑ t ∈ range x, (base fl φ t ⬝ᵥ θ - y t) ≤ Z

/-- **What the memory may lose**: noise, unforeseen moves, the learning, and one broken promise per renewal of the ranking memory and one more. No number of wants in it. -/
noncomputable def lost (s ℓ β X Λ D J Z : ℝ) (P0 : Matrix k k ℝ) (H : ℕ) : ℝ :=
  Z + J + 2 * β * √(H * (Real.exp ℓ * ((s + X) * room s Λ H P0))) + (room s Λ H P0 / ℓ + 1) * D

lemma width_nonneg (P : Matrix k k ℝ) (x : k → ℝ) : 0 ≤ width P x := Real.sqrt_nonneg _

lemma width_base (P : Matrix k k ℝ) (t : ℕ) : width P (base fl φ t) ≤ width P (φ t) := by
  unfold base; split_ifs
  · rw [show width P (0 : k → ℝ) = 0 by simp [LifeList.width]]; exact width_nonneg _ _
  · exact le_rfl

/-- The learning term, at every time and for any part of the episodes. -/
lemma learning [Nonempty k] (hs : 0 < s) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hX : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X) (hL : ∀ t, φ t ⬝ᵥ φ t ≤ Λ) {x : ℕ} (hx : x ≤ H) :
    ∑ t ∈ range x, width (cov s P0 φ (fresh s ℓ P0 φ t)) (φ t) ≤ √(H * (Real.exp ℓ * ((s + X) * room s Λ H P0))) := by
  have hL0 : 0 ≤ Λ := (dotProduct_self_star_nonneg (φ 0)).trans (hL 0)
  have hX0 : 0 ≤ X := (form_nonneg hP _).trans (hX 0)
  refine (sum_le_sum_of_subset_of_nonneg (range_mono hx) fun t _ _ => width_nonneg _ _).trans ((widths hs hP hℓ hX H).trans (Real.sqrt_le_sqrt ?_))
  have := bits_le (φ := φ) hs hP hL0 hL H
  gcongr

/-- **At every time, not only at the end**, exploring has paid what want `a` would have given up by then, up to `lost`. The floor's episodes are used as data and cost nothing here but themselves: `V` counts the episodes of the memory only. -/
theorem linear_behind [Nonempty k] (hs : 0 < s) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) (h : Right s ℓ β c ζ X Λ D J Z P0 θ H ψ φ V w S y fl a) :
    ∀ x ≤ H, V 0 a - V x a - lost s ℓ β X Λ D J Z P0 H ≤ ∑ t ∈ range x, y t := by
  intro x hx
  have hlearn := learning (H := H) hs hP hℓ h.unit h.size hx
  have hL0 : 0 ≤ Λ := (dotProduct_self_star_nonneg (φ 0)).trans (h.size 0)
  have hbits := (refreshes (ℓ := ℓ) (φ := φ) hs hP H).trans (bits_le (φ := φ) hs hP hL0 h.size H)
  have hroom : 0 ≤ room s Λ H P0 := (mul_nonneg (Nat.cast_nonneg _) hℓ.le).trans hbits
  have hcard : (((range H).filter fun t => fresh s ℓ P0 φ (t + 1) = t + 1).card : ℝ) ≤ room s Λ H P0 / ℓ := (le_div_iff₀ hℓ).2 hbits
  rcases Nat.eq_zero_or_pos x with hx0 | hx0
  · have h1 := h.moves 0 (Nat.zero_le _)
    have h2 := h.noise 0 (Nat.zero_le _)
    rw [range_zero, sum_empty] at h1 h2
    rw [hx0, range_zero, sum_empty, lost]
    have h3 := mul_nonneg (add_nonneg (div_nonneg hroom hℓ.le) zero_le_one) h.promise0
    have h4 := mul_nonneg (mul_nonneg zero_le_two hβ) (Real.sqrt_nonneg (H * (Real.exp ℓ * ((s + X) * room s Λ H P0))))
    linarith
  -- as if the ranking memory were renewed at time `x`, with the truth
  let τ : ℕ → ℕ := fun t => if t < x then fresh s ℓ P0 φ t else t
  let U : ℕ → ℕ → W → ℝ := fun r t b => if x ≤ r then V t a - ζ else claim β (cov s P0 φ) S ψ r t b
  have hle : ∀ t, fresh s ℓ P0 φ t ≤ t := fresh_le hs hP
  have hτ1 : ∀ t, t < x → τ t = fresh s ℓ P0 φ t := fun t ht => ite_eq_left ht
  have hτ2 : ∀ t, x ≤ t → τ t = t := fun t ht => ite_eq_right (not_lt.2 ht)
  have hU1 : ∀ t b, t < x → ∀ t', U (τ t) t' b = claim β (cov s P0 φ) S ψ (fresh s ℓ P0 φ t) t' b := fun t b ht t' => by
    rw [hτ1 t ht]; exact ite_eq_right (not_le.2 (lt_of_le_of_lt (hle t) ht))
  have hU2 : ∀ t b, x ≤ t → U (τ t) t b = V t a - ζ := fun t b ht => by rw [hτ2 t ht]; exact ite_eq_left ht
  have hp := phases (U := U) (V := V) (w := w) (τ := τ) (g := fun t => (ψ t (w t) - ψ (t + 1) (w t)) ⬝ᵥ θ) (ε := fun _ => 0) (N := x)
    (err := fun t => 2 * β * width (cov s P0 φ (fresh s ℓ P0 φ t)) (φ t) + 2 * β * width (cov s P0 φ (fresh s ℓ P0 φ t)) (stray fl ψ φ w t)) (c := c) (ζ := ζ) a
    (by rw [hτ1 0 hx0]; rfl) (fun t => ?_) (fun t b => ?_) (fun t ht => ?_) (fun t ht h1 => ?_) (fun t => h.lived.wait t a) (fun t => by unfold width; positivity) (fun _ => le_rfl)
  · rw [hU2 x _ le_rfl] at hp
    have e1 : ∀ t, (ψ t (w t) - ψ (t + 1) (w t)) ⬝ᵥ θ = base fl φ t ⬝ᵥ θ + stray fl ψ φ w t ⬝ᵥ θ := fun t => by rw [← add_dotProduct, stray]; congr 1; abel
    simp only [e1, sum_add_distrib, sum_const_zero] at hp
    rw [← mul_sum] at hp
    have h1 := h.moves x hx
    have h2 := h.noise x hx
    rw [sum_add_distrib, ← mul_sum] at h1
    rw [sum_sub_distrib] at h2
    have h3 := mul_le_mul_of_nonneg_left hlearn (mul_nonneg zero_le_two hβ)
    have h4 : ∑ t ∈ range x, broken U V w τ c ζ a t ≤ (room s Λ H P0 / ℓ + 1) * D := by
      have hb : ∀ t ∈ range x, broken U V w τ c ζ a t ≤ (if fresh s ℓ P0 φ (t + 1) = t + 1 then D else 0) + if t = x - 1 then D else 0 := fun t ht => by
        have ht := mem_range.1 ht
        have hbr : τ (t + 1) = t + 1 → broken U V w τ c ζ a t = owed s ℓ β c ζ P0 ψ φ V w S a t := fun h5 => by
          rw [broken, ite_eq_left h5, hU1 t _ ht, hτ1 t ht]; rfl
        have hD := h.promise t (by omega)
        by_cases h6 : t = x - 1
        · rw [hbr (hτ2 _ (by omega)), ite_eq_left h6]
          have : 0 ≤ if fresh s ℓ P0 φ (t + 1) = t + 1 then D else 0 := by split_ifs <;> [exact h.promise0; exact le_rfl]
          linarith
        · rw [ite_eq_right h6, add_zero]
          have h7 := hτ1 (t + 1) (by omega)
          split_ifs with h8
          · rw [hbr (h7.trans h8)]; exact hD
          · rw [broken, ite_eq_right (by rw [h7]; exact h8)]
      refine (sum_le_sum hb).trans ?_
      rw [sum_add_distrib, sum_ite_eq' (range x) (x - 1), ite_eq_left (mem_range.2 (by omega)), ← sum_filter, sum_const, nsmul_eq_mul, add_mul, one_mul]
      have h9 : (((range x).filter fun t => fresh s ℓ P0 φ (t + 1) = t + 1).card : ℝ) ≤ room s Λ H P0 / ℓ :=
        (Nat.cast_le.2 (card_le_card (filter_subset_filter _ (range_mono hx)))).trans hcard
      exact add_le_add_left (mul_le_mul_of_nonneg_right h9 h.promise0) _
    rw [lost]
    rw [← mul_sum] at hp
    linarith
  · by_cases h1 : t + 1 < x
    · rw [hτ1 _ h1, hτ1 t (by omega)]; exact fresh_or hs hP t
    · exact Or.inr (hτ2 _ (by omega))
  · by_cases h1 : t < x
    · rw [hU1 t b h1, hU1 t _ h1, add_zero]; exact h.lived.pick t b
    · rw [hU2 t b (by omega), hU2 t _ (by omega), add_zero]
  · rw [hU1 t _ ht, hU1 t _ ht]
    set r := fresh s ℓ P0 φ t
    have hr := (hle t).trans (ht.le.trans hx)
    have h1 := (abs_le.1 (h.sure r hr (base fl φ t))).2
    have h3 := (abs_le.1 (h.sure r hr (stray fl ψ φ w t))).2
    have hC := cov_pos (φ := φ) hs hP r
    have e : ψ t (w t) - ψ (t + 1) (w t) = base fl φ t + stray fl ψ φ w t := by rw [stray]; abel
    have h2 := mul_le_mul_of_nonneg_left (width_tri hC (ψ t (w t)) (ψ (t + 1) (w t))) hβ
    have h4 := mul_le_mul_of_nonneg_left (width_tri hC (base fl φ t + stray fl ψ φ w t) (base fl φ t)) hβ
    have h5 := mul_le_mul_of_nonneg_left (width_base (fl := fl) (φ := φ) (cov s P0 φ r) t) hβ
    rw [add_sub_cancel_left] at h4
    rw [e] at h2 ⊢
    rw [dotProduct_sub] at h1 h3
    have e2 : ψ t (w t) ⬝ᵥ S r = ψ (t + 1) (w t) ⬝ᵥ S r + base fl φ t ⬝ᵥ S r + stray fl ψ φ w t ⬝ᵥ S r := by rw [← add_dotProduct, ← add_dotProduct, stray]; congr 1; abel
    simp only [claim, add_dotProduct]; linarith
  · rcases ht.eq_or_lt with h2 | h2
    · rw [h2] at h1 ⊢
      have := hU2 x a le_rfl
      rw [h1] at this; rw [this, sub_add_cancel]
    · have h3 := hτ1 t h2
      rw [h1] at h3
      have h4 := hU1 t a h2 t
      rw [h1, ← h3] at h4
      rw [h4]
      have h5 := (abs_le.1 (h.sure t (ht.trans hx) (ψ t a))).1
      have h6 := h.lived.close t a
      rw [dotProduct_sub] at h5
      simp only [claim]; linarith

/-- The hypotheses for wants that stay as they are: want `a` always pays `q a ⬝ᵥ θ`, and the memory follows the largest claim about one episode. -/
structure Still (s ℓ β X Λ Z : ℝ) (P0 : Matrix k k ℝ) (θ : k → ℝ) (H : ℕ) (q : W → k → ℝ) (φ : ℕ → k → ℝ) (w : ℕ → W) (S : ℕ → k → ℝ) (y : ℕ → ℝ) (fl : ℕ → Prop) : Prop where
  pick : ∀ t < H, ¬ fl t → ∀ b, q b ⬝ᵥ S (fresh s ℓ P0 φ t) + β * width (cov s P0 φ (fresh s ℓ P0 φ t)) (q b) ≤ q (w t) ⬝ᵥ S (fresh s ℓ P0 φ t) + β * width (cov s P0 φ (fresh s ℓ P0 φ t)) (q (w t))
  shown : ∀ t < H, ¬ fl t → φ t = q (w t)
  sure : Sure β (cov s P0 φ) S θ H
  unit : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X
  size : ∀ t, φ t ⬝ᵥ φ t ≤ Λ
  noise : ∀ x ≤ H, ∑ t ∈ range x, (base fl φ t ⬝ᵥ θ - y t) ≤ Z

/-- **Wants that stay as they are break no promise** (`LifeList.life_still`), here at every time and with a floor. -/
theorem still_behind [Nonempty k] {q : W → k → ℝ} (hs : 0 < s) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) (h : Still s ℓ β X Λ Z P0 θ H q φ w S y fl) (a : W) :
    ∀ x ≤ H, ((range x).filter fun t => ¬ fl t).card * (q a ⬝ᵥ θ) - lost s ℓ β X Λ 0 0 Z P0 H ≤ ∑ t ∈ range x, y t := by
  intro x hx
  have hlearn := mul_le_mul_of_nonneg_left (learning (H := H) hs hP hℓ h.unit h.size hx) (mul_nonneg zero_le_two hβ)
  have key : ∀ t ∈ range x, (if ¬ fl t then q a ⬝ᵥ θ else 0) ≤ base fl φ t ⬝ᵥ θ + 2 * β * width (cov s P0 φ (fresh s ℓ P0 φ t)) (φ t) := fun t ht => by
    have ht := (mem_range.1 ht).trans_le hx
    by_cases hf : fl t
    · simp only [base, hf, not_true_eq_false, ite_false, ite_true, zero_dotProduct, zero_add]
      exact mul_nonneg (mul_nonneg zero_le_two hβ) (width_nonneg _ _)
    · have h1 := h.pick t ht hf a
      rw [← h.shown t ht hf] at h1
      have hr := (fresh_le (ℓ := ℓ) (φ := φ) hs hP t).trans ht.le
      have h2 := (abs_le.1 (h.sure _ hr (q a))).1
      have h3 := (abs_le.1 (h.sure _ hr (φ t))).2
      rw [dotProduct_sub] at h2 h3
      simp only [base, hf, not_false_eq_true, ite_true, ite_false]; linarith
  have h1 := sum_le_sum key
  rw [← sum_filter, sum_const, nsmul_eq_mul, sum_add_distrib, ← mul_sum] at h1
  have h2 := h.noise x hx
  rw [sum_sub_distrib] at h2
  rw [lost]; linarith
end Memory

/-! ### The theorem -/

section Main
open Matrix
variable {k W : Type*} [Fintype k] [DecidableEq k] [Nonempty k]
variable {v : ℕ → ℝ} {N : ℕ} {α C κ : ℝ} {b K : ℕ} {skill : ℕ → W} {pick : List (W × ℝ) → W} {pay : List W → W → ℝ} {z : ℕ → ℝ}

/-- One life of the agent: `rule` shares out the time, `choice` says what to explore, `z` is what the best find pays when it is used. -/
noncomputable abbrev agent (v : ℕ → ℝ) (N : ℕ) (α C κ : ℝ) (b K : ℕ) (skill : ℕ → W) (pick : List (W × ℝ) → W) (pay : List W → W → ℝ) (z : ℕ → ℝ) : ℕ → Book := life v N α C κ (came b K skill pick pay) z

/-- The episodes of the floor. -/
def onFloor (b t : ℕ) : Prop := (t + 1) % b = 0

/-- The want that the memory would follow in explored episode `x`. In an episode of the floor it is not followed. -/
noncomputable def wants (b K : ℕ) (skill : ℕ → W) (pick : List (W × ℝ) → W) (pay : List W → W → ℝ) (x : ℕ) : W := pick (tale b K skill pick pay x)

lemma floor_count (b n : ℕ) : ((range n).filter fun t => onFloor b t).card = n / b := by
  rw [← Nat.card_multiples n b]; congr 1; ext t; rw [mem_filter, mem_filter, onFloor, Nat.dvd_iff_mod_eq_zero]

lemma memory_count (b n : ℕ) : (((range n).filter fun t => ¬ onFloor b t).card : ℝ) = n - (n / b : ℕ) := by
  have h := card_filter_add_card_filter_not (s := range n) (onFloor b)
  rw [floor_count, card_range] at h
  rw [eq_sub_iff_add_eq]; exact_mod_cast (by omega : _ + n / b = n)

/-- **The allowance covers what is open.** `A x`: what exploring has paid for sure after `x` episodes, up to `L`. `p`: the most any episode pays. At every time the allowance, with what was made and what the earner makes for sure, covers all time explored, and two episodes, at the pay `p`. -/
def Covers (v : ℕ → ℝ) (N : ℕ) (α C : ℝ) (n0 : ℕ) (A : ℕ → ℝ) (L p : ℝ) : Prop :=
  ∀ x < N - n0, ((x : ℝ) + 2) * p ≤ C + (1 + α) * (A x - L) + α * (∑ k ∈ range n0, v (k + 1) + v (n0 + 1) * (N - (n0 + x + 2) : ℕ))

/-- **One life, one rule.** The agent of `rule` and `choice`, for an earner whose pay rises by less and less from any start, and wants that pay at least 0. One episode in `b` that it explores is the floor's.

`(i)` Safe. Whatever `pick` is, right or wrong, and whether or not a find can be had again: never practising makes at most `(1 + α)` times as much, plus `C`.

`(ii)` The memory is right about the pay to come (`Right`), and the allowance covers what is open (`Covers`): the life is within `lost` of staying with any want `a` for the episodes of the memory. `V 0 a` is that pay, `lost` does not know how many wants there are.

`(ii')` The same for wants that stay as they are (`Still`), without broken promises, against `a` in all `N` episodes: the floor's episodes and the first `n0` are the only others that are lost.

`(iii)` `pick` is anything, a find can be had again (`Again`), and one of the `K` wants of the floor pays `h` once it was practised `M` times. If the allowance is `4 (1 + α) (m + 1) ≤ α N` with `m = b K (M + 1)`, the find comes within `m` explored episodes, before which there are at most `2 (m + 1) / α` others,
and the life makes, up to `1 + α` and `C`, what the find pays in `N / 2 - m` episodes. -/
theorem one_life (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hκ : 0 ≤ κ) (hb : 0 < b) (hpay : ∀ l a, 0 ≤ pay l a) (hz : ∀ t, 0 ≤ z t) :
    (∑ k ∈ range N, v (k + 1) ≤ (1 + α) * (agent v N α C κ b K skill pick pay z N).got + C) ∧
    (∀ {n0 : ℕ} {p : ℝ}, Begins v N α C n0 → reach v N n0 ≤ p → (∀ l a, pay l a ≤ p) →
      ∀ {s ℓ β X Λ Z : ℝ} {P0 : Matrix k k ℝ} {θ : k → ℝ} {φ : ℕ → k → ℝ} {S : ℕ → k → ℝ}, 0 < s → P0.PosDef → 0 < ℓ → 0 ≤ β →
      (∀ {c ζ D J : ℝ} {ψ : ℕ → W → k → ℝ} {V : ℕ → W → ℝ} {a : W}, Right s ℓ β c ζ X Λ D J Z P0 θ (N - n0) ψ φ V (wants b K skill pick pay) S (came b K skill pick pay) (onFloor b) a →
        Covers v N α C n0 (fun x => V 0 a - V x a) (lost s ℓ β X Λ D J Z P0 (N - n0)) p →
        ∑ k ∈ range n0, v (k + 1) + V 0 a ≤ (agent v N α C κ b K skill pick pay z N).got + lost s ℓ β X Λ D J Z P0 (N - n0) + ζ) ∧
      (∀ {q : W → k → ℝ} {a : W}, Still s ℓ β X Λ Z P0 θ (N - n0) q φ (wants b K skill pick pay) S (came b K skill pick pay) (onFloor b) →
        Covers v N α C n0 (fun x => (x - (x / b : ℕ)) * (q a ⬝ᵥ θ)) (lost s ℓ β X Λ 0 0 Z P0 (N - n0)) p →
        N * (q a ⬝ᵥ θ) ≤ (agent v N α C κ b K skill pick pay z N).got + lost s ℓ β X Λ 0 0 Z P0 (N - n0) + (n0 + ((N - n0) / b : ℕ)) * (q a ⬝ᵥ θ))) ∧
    (Again v N α C κ (came b K skill pick pay) z → ∀ {i M : ℕ} {h : ℝ}, i < K → κ ≤ h → (∀ l : List W, M ≤ l.count (skill i) → h ≤ pay l (skill i)) →
      4 * (1 + α) * ((b * (K * (M + 1)) : ℕ) + 1) ≤ α * N →
      (∃ T ≤ N, (agent v N α C κ b K skill pick pay z T).seen = b * (K * (M + 1)) ∧ α * ((T : ℝ) - (b * (K * (M + 1)) : ℕ)) ≤ 2 * ((b * (K * (M + 1)) : ℕ) + 1) ∧ h - κ ≤ (agent v N α C κ b K skill pick pay z T).ref) ∧
      (h - κ) * (N / 2 - (b * (K * (M + 1)) : ℕ)) ≤ (1 + α) * (agent v N α C κ b K skill pick pay z N).got + C) := by
  have hy : ∀ x, 0 ≤ came b K skill pick pay x := fun x => hpay _ _
  refine ⟨safe hv h0 hα hC hy hz fun _ s => rule_affords hv h0 hα s, fun {n0 p} hn hp hpp {s ℓ β X Λ Z P0 θ φ S} hs hP hℓ hβ => ⟨fun {c ζ D J ψ V a} h hc => ?_, fun {q a} h hc => ?_⟩, fun keeps {i M h} hi hh good hm => ?_⟩
  · have h1 := linear_behind hs hP hℓ hβ h
    obtain ⟨h2, -⟩ := stays (z := z) hv h0 hα hC hκ hy hn hp (fun x _ => hpp _ _) h1 hc
    have h3 := h1 _ le_rfl
    have h4 := h.lived.close (N - n0) a
    rw [h.lived.last, zero_dotProduct] at h4
    rw [h2]; linarith
  · have h1 := still_behind hs hP hℓ hβ h a
    simp only [memory_count] at h1
    obtain ⟨h2, -⟩ := stays (z := z) hv h0 hα hC hκ hy hn hp (fun x _ => hpp _ _) h1 hc
    have h3 := h1 _ le_rfl
    have h4 : 0 ≤ ∑ k ∈ range n0, v (k + 1) := sum_nonneg fun k _ => sure_nonneg hv h0 _
    rw [h2]; rw [Nat.cast_sub hn.1.le] at h3; linarith
  · obtain ⟨j, hj, hjh⟩ := floor_finds (b := b) (K := K) (skill := skill) (pick := pick) (pay := pay) hb hi good
    have hf : h - κ ≤ came b K skill pick pay j - κ := by linarith
    refine ⟨?_, worth hv h0 hα hC hκ hy hz keeps (sub_nonneg.2 hh) hj hf hm⟩
    obtain ⟨T, hT, h1, h2⟩ := reached hv h0 hα hC hκ hy hz keeps hm
    exact ⟨T, hT, h1, h2, hf.trans ((books hv h0 hα hC hκ hy hz keeps T hT).best j (by rw [h1]; exact hj))⟩

/-- **When the allowance covers it.** Exploring pays `p` in every episode of the memory but for `B` in all (for a want that pays only after `M` practices, `B = M p`). Then `Covers` holds if two numbers cover `(1 + α) (2 p + L + B)`: `α` times what the earner makes for sure in the time that is left, and what the share `1 / b` of the floor leaves of the allowance on the pay itself. -/
theorem covers (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) {n0 : ℕ} (hn : n0 < N) {A : ℕ → ℝ} {L B p : ℝ} (hp : v (n0 + 1) ≤ p) (hA : ∀ x : ℕ, ((x : ℝ) - (x / b : ℕ)) * p - B ≤ A x)
    (h1 : (1 + α) * (2 * p + L + B) ≤ C + α * (v (n0 + 1) * (N - n0))) (h2 : (1 + α) * (2 * p + L + B) ≤ C + ((1 + α) * (1 - 1 / b) - 1) * (p * (N - n0))) : Covers v N α C n0 A L p := by
  intro x hx
  have hH : (0 : ℝ) < N - n0 := sub_pos.2 (by exact_mod_cast hn)
  have hxH : (x : ℝ) ≤ N - n0 := by rw [← Nat.cast_sub hn.le]; exact_mod_cast hx.le
  have hp0 : 0 ≤ p := (sure_nonneg hv h0 _).trans hp
  have hE : 0 ≤ ∑ k ∈ range n0, v (k + 1) := sum_nonneg fun k _ => sure_nonneg hv h0 _
  have hr : (N : ℝ) - n0 - x - 2 ≤ (N - (n0 + x + 2) : ℕ) := by
    have : (N : ℝ) ≤ (N - (n0 + x + 2) : ℕ) + (n0 + x + 2) := by exact_mod_cast (by omega : N ≤ (N - (n0 + x + 2)) + (n0 + x + 2))
    linarith
  have hv1 := sure_nonneg hv h0 (n0 + 1)
  have a1 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hr hv1) hα
  have a2 := mul_le_mul_of_nonneg_left hp hα
  have a3 := mul_le_mul_of_nonneg_left (hA x) (by linarith : 0 ≤ 1 + α)
  have a4 : (1 + α) * (((x : ℝ) - x * (1 / b)) * p) ≤ (1 + α) * ((x - (x / b : ℕ)) * p) := by
    have : ((x / b : ℕ) : ℝ) ≤ x * (1 / b) := by rw [mul_one_div]; exact Nat.cast_div_le
    gcongr
  -- the condition is linear in `x`, and holds at both ends
  have a5 : (1 + α) * (2 * p + L + B) ≤ C + α * (v (n0 + 1) * (N - n0 - x)) + ((1 + α) * (1 - 1 / b) - 1) * (p * x) := by
    refine le_of_mul_le_mul_left ?_ hH
    have b1 := mul_le_mul_of_nonneg_left h1 (sub_nonneg.2 hxH)
    have b2 := mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg x : (0 : ℝ) ≤ x)
    linarith
  have a6 := mul_nonneg hα hE
  linarith

end Main

/-! ### The hypotheses hold together -/

section Instance
open Matrix LifeList
open Bamdp.Gaussian
variable {v : ℕ → ℝ} {N : ℕ} {α C κ : ℝ} {y z : ℕ → ℝ}

lemma life_congr {z' : ℕ → ℝ} : ∀ {t : ℕ}, (∀ u < t, z u = z' u) → life v N α C κ y z t = life v N α C κ y z' t
  | 0, _ => rfl
  | t + 1, h => by
    have ih := life_congr (t := t) fun u hu => h u (by omega)
    rw [life] at ih ⊢
    rw [life, live, live, ih]
    cases rule v N α C (live v κ y z' (fun _ => rule v N α C) t) <;> simp only [step, h t (by omega)]

/-- **A find that is saved can be had again**: pay for its use that is just what it is credited with exists beside any stream of explored pay. -/
theorem again_exists (v : ℕ → ℝ) (N : ℕ) (α C κ : ℝ) (y : ℕ → ℝ) : ∃ z : ℕ → ℝ, (∀ t, 0 ≤ z t) ∧ (∀ t, z t = (life v N α C κ y z t).ref) ∧ Again v N α C κ y z := by
  obtain ⟨z, hz⟩ := exists_seq (W := ℝ) (fun z t => (life v N α C κ y z t).ref) fun f f' t h => by simp only [life_congr h]
  have h0 : ∀ t, 0 ≤ (life v N α C κ y z t).ref := by
    intro t
    induction t with
    | zero => exact le_rfl
    | succ t ih =>
      have h1 := hz t
      rw [life] at ih h1 ⊢
      rw [live]; cases rule v N α C (live v κ y z (fun _ => rule v N α C) t) <;> simp only [step]
      · exact ih
      · rw [h1, min_self]; exact ih
      · exact ih.trans (le_max_left _ _)
  exact ⟨z, fun t => by rw [hz t]; exact h0 t, hz, fun t _ _ => (hz t).ge⟩

variable {k W : Type*} [Fintype k] [DecidableEq k] {s ℓ X Λ c : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ} {b K : ℕ} {skill : ℕ → W} {H : ℕ}

/-- **The memory's hypotheses hold**, floor included, for finitely many wants whose pay changes from episode to episode, without noise: episode `t` of want `a` pays `g t a ⬝ᵥ θ`. `β` is the distance of the prior from the world, `D = H c`, and nothing moves unforeseen.
`pick` is one function, that chooses the want with the largest claim. -/
theorem right_exists [Finite W] [Nonempty W] (hs : 0 < s) (hP : P0.PosDef) (g : ℕ → W → k → ℝ) (hg : ∀ t a, 0 ≤ g t a ⬝ᵥ θ) (hc : ∀ t a a', g t a ⬝ᵥ θ - g t a' ⬝ᵥ θ ≤ c) (hc0 : 0 ≤ c) (hX : ∀ t a, g t a ⬝ᵥ P0 *ᵥ g t a ≤ X) (hX0 : 0 ≤ X)
    (hL : ∀ t a, g t a ⬝ᵥ g t a ≤ Λ) (hL0 : 0 ≤ Λ) : ∃ pick : List (W × ℝ) → W, ∃ φ : ℕ → k → ℝ,
      let pay : List W → W → ℝ := fun l a => g l.length a ⬝ᵥ θ
      let ψ : ℕ → W → k → ℝ := fun t a => ∑ u ∈ (Ico t H).filter (fun u => ¬ onFloor b u), g u a
      (∀ t < H, φ t = g t (choice b K skill pick t (tale b K skill pick pay t))) ∧
      (∀ a, Right s ℓ √(Belief.energy P0 S0 θ) c 0 X Λ (H * c) 0 0 P0 θ H ψ φ (fun t a => ψ t a ⬝ᵥ θ) (wants b K skill pick pay) (center s P0 S0 φ fun t => φ t ⬝ᵥ θ) (came b K skill pick pay) (onFloor b) a) := by
  let ψ : ℕ → W → k → ℝ := fun t a => ∑ u ∈ (Ico t H).filter (fun u => ¬ onFloor b u), g u a
  let Φ : (ℕ → W) → ℕ → k → ℝ := fun w t => if t < H then g t (if (t + 1) % b = 0 then skill (t / b % K) else w t) else 0
  obtain ⟨w, hw⟩ := rule_exists (β := √(Belief.energy P0 S0 θ)) (ℓ := ℓ) (S0 := S0) hs hP (fun _ => ψ) Φ (fun w t => Φ w t ⬝ᵥ θ) (fun _ _ _ _ => rfl) (fun f f' t h => by simp only [Φ, h t le_rfl]) (fun f f' t h => by simp only [Φ, h t le_rfl])
  let pick : List (W × ℝ) → W := fun l => w l.length
  refine ⟨pick, Φ w, ?_⟩
  intro pay ψ'
  have hwant : ∀ t, wants b K skill pick pay t = w t := fun t => by simp only [wants, pick, tale_length]
  have hch : ∀ t, choice b K skill pick t (tale b K skill pick pay t) = if (t + 1) % b = 0 then skill (t / b % K) else w t := fun t => by simp only [choice, pick, tale_length]
  have hφ : ∀ t < H, Φ w t = g t (choice b K skill pick t (tale b K skill pick pay t)) := fun t ht => by rw [hch]; exact ite_eq_left ht
  have hcame : ∀ t < H, came b K skill pick pay t = Φ w t ⬝ᵥ θ := fun t ht => by
    rw [hφ t ht]; simp only [came, pay, List.length_map, tale_length]
  have hψ : ∀ t < H, ∀ a, ψ t a = (if onFloor b t then 0 else g t a) + ψ (t + 1) a := fun t ht a => by
    simp only [ψ, sum_filter]
    rw [sum_eq_sum_Ico_succ_bot ht]
    by_cases h : onFloor b t <;> simp [h]
  have hψ0 : ∀ t, H ≤ t → ∀ a, ψ t a = 0 := fun t ht a => by simp only [ψ]; rw [Ico_eq_empty_of_le ht]; simp
  have hstray : ∀ t, stray (onFloor b) ψ (Φ w) w t = 0 := fun t => by
    unfold stray base
    by_cases ht : t < H
    · rw [hψ t ht]
      by_cases h : onFloor b t
      · simp [h]
      · have h' : ¬ (t + 1) % b = 0 := h
        simp only [h, ite_false, Φ, ht, h', ite_true]; abel
    · rw [hψ0 t (by omega), hψ0 (t + 1) (by omega)]
      by_cases h : onFloor b t <;> simp [h, Φ, ht]
  have hfun : wants b K skill pick pay = w := funext hwant
  refine ⟨hφ, fun a => ?_⟩
  rw [hfun]
  refine ⟨⟨hw, fun t a => (add_zero _).ge, fun t a => ?_, fun a => hψ0 H le_rfl a⟩, sure_exact hs hP (Φ w) H, fun t => ?_, fun t => ?_, by positivity, fun t ht => ?_, fun x _ => ?_, fun x hx => ?_⟩
  · change ψ t a ⬝ᵥ θ - ψ (t + 1) a ⬝ᵥ θ ≤ (ψ t (w t) - ψ (t + 1) (w t)) ⬝ᵥ θ + c
    by_cases ht : t < H
    · rw [← sub_dotProduct, hψ t ht, hψ t ht, add_sub_cancel_right, add_sub_cancel_right]
      split_ifs
      · linarith
      · linarith [hc t a (w t)]
    · rw [hψ0 t (by omega), hψ0 (t + 1) (by omega), hψ0 t (by omega), hψ0 (t + 1) (by omega)]; simpa using hc0
  · by_cases ht : t < H
    · simp only [Φ, ht, ite_true]; exact hX _ _
    · simp only [Φ, ht, ite_false]; simpa using hX0
  · by_cases ht : t < H
    · simp only [Φ, ht, ite_true]; exact hL _ _
    · simp only [Φ, ht, ite_false]; simpa using hL0
  · refine (min_le_left _ _).trans (mul_le_mul_of_nonneg_right ?_ hc0)
    have : ((t + 1 : ℕ) : ℝ) ≤ H := by exact_mod_cast ht
    have : (0 : ℝ) ≤ (LifeList.fresh s ℓ P0 (Φ w) t : ℕ) := Nat.cast_nonneg _
    linarith
  · have : ∀ t, stray (onFloor b) ψ' (Φ w) w t = 0 := hstray
    simp [this, LifeList.width]
  · refine sum_nonpos fun t ht => ?_
    have ht := (mem_range.1 ht).trans_le hx
    rw [hcame t ht, sub_nonpos]
    unfold base; split_ifs
    · rw [zero_dotProduct, hφ t ht]; exact hg _ _
    · exact le_rfl

/-- The same for wants that stay as they are. -/
theorem still_exists [Finite W] [Nonempty W] (hs : 0 < s) (hP : P0.PosDef) (q : W → k → ℝ) (hg : ∀ a, 0 ≤ q a ⬝ᵥ θ) (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ) :
    ∃ pick : List (W × ℝ) → W, ∃ φ : ℕ → k → ℝ, Still s ℓ √(Belief.energy P0 S0 θ) X Λ 0 P0 θ H q φ (wants b K skill pick fun _ a => q a ⬝ᵥ θ) (center s P0 S0 φ fun t => φ t ⬝ᵥ θ) (came b K skill pick fun _ a => q a ⬝ᵥ θ) (onFloor b) := by
  let Φ : (ℕ → W) → ℕ → k → ℝ := fun w t => q (if (t + 1) % b = 0 then skill (t / b % K) else w t)
  obtain ⟨w, hw⟩ := rule_exists (β := √(Belief.energy P0 S0 θ)) (ℓ := ℓ) (S0 := S0) hs hP (fun _ _ a => q a) Φ (fun w t => Φ w t ⬝ᵥ θ) (fun _ _ _ _ => rfl) (fun f f' t h => by simp only [Φ, h t le_rfl]) (fun f f' t h => by simp only [Φ, h t le_rfl])
  let pick : List (W × ℝ) → W := fun l => w l.length
  let pay : List W → W → ℝ := fun _ a => q a ⬝ᵥ θ
  have hfun : wants b K skill pick pay = w := funext fun t => by simp only [wants, pick, tale_length]
  refine ⟨pick, Φ w, ?_⟩
  change Still s ℓ _ X Λ 0 P0 θ H q (Φ w) (wants b K skill pick pay) _ (came b K skill pick pay) (onFloor b)
  rw [hfun]
  refine ⟨fun t _ _ a => hw t a, fun t _ h => ?_, sure_exact hs hP (Φ w) H, fun t => hX _, fun t => hL _, fun x _ => sum_nonpos fun t _ => ?_⟩
  · have h' : ¬ (t + 1) % b = 0 := h
    simp only [Φ, h', ite_false]
  · have hcame : came b K skill pick pay t = Φ w t ⬝ᵥ θ := by simp only [came, pay, choice, pick, tale_length, Φ]
    rw [hcame, sub_nonpos]
    unfold base; split_ifs
    · rw [zero_dotProduct]; exact hg _
    · exact le_rfl
end Instance

/-! ### What cannot be dropped -/

section Prices
open Practice
variable {ι : Type*} [Fintype ι]

/-- Beside a want that always pays 1 there are wants that pay nothing; want `g` pays `h` after `M` practices. -/
noncomputable def silent (M : ℕ) (h : ℝ) (g : Option ι) (o : Option ι) (n : ℕ) : ℝ := if o = none then 1 else if g = o ∧ M ≤ n then h else 0

/-- All pay of agent `R` in world `ω`. -/
noncomputable def total (R : List (Option ι × ℝ) → Option ι) (ω : Option ι → ℕ → ℝ) (N : ℕ) : ℝ := ((hist Course.tape R ω N).map Prod.snd).sum

variable {M N : ℕ} {h : ℝ}

lemma silent_same (R : List (Option ι × ℝ) → Option ι) (i : ι) : ∀ t, tries (some i) (hist Course.tape R (silent M h none) t) ≤ M → hist Course.tape R (silent M h (some i)) t = hist Course.tape R (silent M h none) t
  | 0, _ => rfl
  | t + 1, ht => by
    have hmono : tries (some i) (hist Course.tape R (silent M h none) t) ≤ tries (some i) (hist Course.tape R (silent M h none) (t + 1)) := tries_mono (some i) t.le_succ
    have ih := silent_same R i t (hmono.trans ht)
    rw [hist, hist, ih]
    congr 2
    simp only [Course.tape, silent]
    by_cases h1 : R (hist Course.tape R (silent M h none) t) = none
    · simp [h1]
    · rw [ite_eq_right h1, ite_eq_right h1, show (if none = R (hist Course.tape R (silent M h none) t) ∧ M ≤ tries (R (hist Course.tape R (silent M h none) t)) (hist Course.tape R (silent M h none) t) then h else 0) = 0 from ite_eq_right fun h2 => h1 h2.1.symm]
      refine ite_eq_right ?_
      rintro ⟨h2, h3⟩
      rw [tries_step, ite_eq_left h2.symm] at ht
      rw [← h2] at h3; omega

lemma total_step (R : List (Option ι × ℝ) → Option ι) (ω : Option ι → ℕ → ℝ) (t : ℕ) : total R ω (t + 1) = ω (R (hist Course.tape R ω t)) (tries (R (hist Course.tape R ω t)) (hist Course.tape R ω t)) + total R ω t := by
  simp only [total, hist, List.map_cons, List.sum_cons, Course.tape]

lemma total_none (R : List (Option ι × ℝ) → Option ι) : ∀ t, total R (silent M h none) t = t - ∑ i : ι, (tries (some i) (hist Course.tape R (silent M h none) t) : ℝ)
  | 0 => by simp [total, hist, tries]
  | t + 1 => by
    rw [total_step, total_none R t]
    simp only [tries_step, silent]
    push_cast
    rw [sum_add_distrib]
    cases h1 : R (hist Course.tape R (silent M h none) t) with
    | none => simp; ring
    | some j => simp

lemma total_le (hh : 1 ≤ h) (R : List (Option ι × ℝ) → Option ι) (g : Option ι) : ∀ t, total R (silent M h g) t ≤ h * t
  | 0 => by simp [total, hist]
  | t + 1 => by
    have ih := total_le hh R g t
    have : silent M h g (R (hist Course.tape R (silent M h g) t)) (tries (R (hist Course.tape R (silent M h g) t)) (hist Course.tape R (silent M h g) t)) ≤ h := by
      unfold silent; split_ifs <;> linarith
    rw [total_step]; push_cast; linarith

/-- **The floor and the bound without a number of wants exclude each other.** Any agent, with lots (`p ξ`). `c`: what it loses on average against the best want where the silent wants stay silent, a world in which a memory may be right about everything. For one silent want `g`, in the world where `g` pays `h` after `M` practices,
it makes at most `N`, what it makes without ever finding, and the share `c / (K (M + 1))` of the rest. So finding with a fixed chance costs at least that chance of `K (M + 1)` where the memory was right. -/
theorem floor_needed [Nonempty ι] {Ξ : Type*} [Fintype Ξ] {p : Ξ → ℝ} (hp : ∀ ξ, 0 ≤ p ξ) (hp1 : ∑ ξ, p ξ = 1) (hh : 1 ≤ h) (R : Ξ → List (Option ι × ℝ) → Option ι) :
    ∃ g : ι, ∑ ξ, p ξ * total (R ξ) (silent M h (some g)) N ≤ N + (∑ ξ, p ξ * (N - total (R ξ) (silent M h none) N)) / (Fintype.card ι * (M + 1)) * ((h - 1) * N) := by
  let n : Ξ → ι → ℕ := fun ξ i => tries (some i) (hist Course.tape (R ξ) (silent M h none) N)
  let q : ι → ℝ := fun i => ∑ ξ, p ξ * if M < n ξ i then 1 else 0
  have hK : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hM : (0 : ℝ) < M + 1 := by positivity
  have h1 : ∑ i, q i * (M + 1) ≤ ∑ ξ, p ξ * (N - total (R ξ) (silent M h none) N) := by
    calc _ = ∑ i, ∑ ξ, p ξ * ((if M < n ξ i then 1 else 0) * (M + 1)) := sum_congr rfl fun i _ => by simp only [q]; rw [sum_mul]; exact sum_congr rfl fun ξ _ => mul_assoc _ _ _
      _ = ∑ ξ, ∑ i, p ξ * ((if M < n ξ i then 1 else 0) * (M + 1)) := sum_comm
      _ ≤ _ := sum_le_sum fun ξ _ => by
        rw [total_none, sub_sub_cancel, ← mul_sum]
        refine mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => ?_) (hp ξ)
        split_ifs with h2
        · rw [one_mul]; exact_mod_cast h2
        · rw [zero_mul]; exact Nat.cast_nonneg _
  obtain ⟨g, -, hg⟩ : ∃ g ∈ (univ : Finset ι), q g ≤ (∑ ξ, p ξ * (N - total (R ξ) (silent M h none) N)) / (Fintype.card ι * (M + 1)) := by
    refine exists_le_of_sum_le univ_nonempty ?_
    rw [sum_const, nsmul_eq_mul, card_univ, mul_div_assoc', mul_div_mul_left _ _ hK.ne', le_div_iff₀ hM, sum_mul]; exact h1
  refine ⟨g, ?_⟩
  have h2 : ∀ ξ, p ξ * total (R ξ) (silent M h (some g)) N ≤ p ξ * N + (p ξ * if M < n ξ g then 1 else 0) * ((h - 1) * N) := fun ξ => by
    rw [mul_assoc, ← mul_add]
    refine mul_le_mul_of_nonneg_left ?_ (hp ξ)
    split_ifs with h3
    · have := total_le (M := M) hh (R ξ) (some g) N; linarith
    · have h4 : total (R ξ) (silent M h (some g)) N = total (R ξ) (silent M h none) N := by rw [total, silent_same (R ξ) g N (not_lt.1 h3)]; rfl
      rw [h4, total_none]
      have : (0 : ℝ) ≤ ∑ i : ι, (tries (some i) (hist Course.tape (R ξ) (silent M h none) N) : ℝ) := sum_nonneg fun _ _ => Nat.cast_nonneg _
      linarith
  refine (sum_le_sum fun ξ _ => h2 ξ).trans ?_
  rw [sum_add_distrib, ← sum_mul, ← sum_mul, hp1, one_mul]
  exact add_le_add_right (mul_le_mul_of_nonneg_right hg (mul_nonneg (by linarith) (Nat.cast_nonneg _))) _

/-- **What the allowance reaches beside an earner that stays as it is**, while nothing pays: the first `m` episodes all explore if `(1 + α) (m + 1) ≤ α N`. By `Incumbent.share_spent` no safe agent does more than `m (1 + α) ≤ α N` there (`C = 0`): a difference of one episode. -/
theorem flat_reach {a α C κ : ℝ} {y z : ℕ → ℝ} (ha : 0 ≤ a) (hα : 0 ≤ α) (hC : 0 ≤ C) (hκ : 0 ≤ κ) {m : ℕ} (hy : ∀ x < m, y x = 0) (hm : (1 + α) * (m + 1) ≤ α * N) :
    ∀ t ≤ m, life (fun _ => a) N α C κ y z t = ⟨0, 0, t, 0, 0, 0, 0⟩
  | 0, _ => rfl
  | t + 1, ht => by
    have ih := flat_reach (C := C) (z := z) ha hα hC hκ hy hm t (by omega)
    have hroom : Room (fun _ => a) N α C ⟨0, 0, t, 0, 0, 0, 0⟩ := by
      have h1 : (N : ℝ) ≤ (N - (Book.clock ⟨0, 0, t, 0, 0, 0, 0⟩ + 2) : ℕ) + (t + 2) := by simp only [Book.clock]; exact_mod_cast (by omega : N ≤ N - (0 + 0 + t + 2) + (t + 2))
      have h2 : (t : ℝ) + 1 ≤ m := by exact_mod_cast ht
      refine ⟨?_, by simpa using hC⟩
      simp only [reach, sub_self, mul_zero, add_zero, Nat.cast_zero, zero_add]
      have h3 := mul_le_mul_of_nonneg_left h2 (by linarith : 0 ≤ 1 + α)
      have h4 := mul_le_mul_of_nonneg_left h1 hα
      have h5 := mul_le_mul_of_nonneg_left (by linarith : (t : ℝ) + 2 ≤ α * (N - (Book.clock ⟨0, 0, t, 0, 0, 0, 0⟩ + 2) : ℕ)) ha
      linarith
    rw [life] at ih ⊢
    rw [live, ih, show rule (fun _ => a) N α C ⟨0, 0, t, 0, 0, 0, 0⟩ = .practise from ite_eq_left hroom]
    simp only [step, hy t (by omega), add_zero, zero_sub]
    rw [max_eq_left (by linarith)]
end Prices

/-! ### The distance to the Bayes optimum -/

section Bayes
open MeasureTheory
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- **What the bounds say about the Bayes optimum.** Worlds `ω` are drawn by the prior `μ`. `Q ω`: pay of any other agent in world `ω`, the Bayes-optimal one, or one that is told the world. `B ω`: pay of the best single want. `e` is how much more than the best single want that agent makes: **this is the assumption that carries the claim.** `U` is the most a life can pay.
Off a set `A` of chance at most `δ` the agent is within `L` of the best want. Then it is within `L + e + δ U` of the other agent, on average over the prior. -/
theorem bayes {Q B got : Ω → ℝ} {L e U δ : ℝ} {A : Set Ω} (mA : MeasurableSet A) (hA : μ.real A ≤ δ) (hU : 0 ≤ U) (iQ : Integrable Q μ) (ig : Integrable got μ) (g0 : ∀ ω, 0 ≤ got ω) (hL0 : 0 ≤ L) (he : 0 ≤ e) (hQU : ∀ ω, Q ω ≤ U) (one_want : ∀ ω, Q ω ≤ B ω + e) (hL : ∀ ω ∉ A, B ω ≤ got ω + L) :
    ∫ ω, Q ω ∂μ ≤ ∫ ω, got ω ∂μ + L + e + δ * U := by
  have iA : Integrable (A.indicator fun _ => U) μ := (integrable_const U).indicator mA
  have h1 : ∫ ω, Q ω ∂μ ≤ ∫ ω, (got ω + (L + e) + A.indicator (fun _ => U) ω) ∂μ := by
    refine integral_mono iQ ((ig.add (integrable_const _)).add iA) fun ω => ?_
    by_cases h : ω ∈ A
    · simp only [Set.indicator_of_mem h]; linarith [hQU ω, g0 ω]
    · simp only [Set.indicator_of_notMem h]; linarith [one_want ω, hL ω h]
  have e1 : ∫ ω, (got ω + (L + e) + A.indicator (fun _ => U) ω) ∂μ = ∫ ω, (got ω + (L + e)) ∂μ + ∫ ω, A.indicator (fun _ => U) ω ∂μ := integral_add (ig.add (integrable_const _)) iA
  have e2 : ∫ ω, (got ω + (L + e)) ∂μ = ∫ ω, got ω ∂μ + ∫ _, (L + e) ∂μ := integral_add ig (integrable_const _)
  rw [e1, e2, integral_const, integral_indicator_const _ mA] at h1
  simp only [probReal_univ, smul_eq_mul, one_mul] at h1
  linarith [mul_le_mul_of_nonneg_right hA hU]
end Bayes

/-! ### An instance without a stake -/

section Together
open Matrix LifeList
open Bamdp.Gaussian
open Filter Topology
variable {k : Type*} [Fintype k] [DecidableEq k]

lemma log_small {A B : ℝ} (hA : 0 < A) (hB : 0 ≤ B) : Tendsto (fun H : ℕ => Real.log (A + H * B) / H) atTop (𝓝 0) := by
  have h1 : Tendsto (fun H : ℕ => Real.log (H : ℝ) / H) atTop (𝓝 0) := by
    simpa [Function.comp_def] using (Real.isLittleO_log_id_atTop.tendsto_div_nhds_zero).comp tendsto_natCast_atTop_atTop
  have h2 : Tendsto (fun H : ℕ => Real.log (A + B) / (H : ℝ) + Real.log (H : ℝ) / H) atTop (𝓝 0) := by simpa using (tendsto_const_div_atTop_nhds_zero_nat (Real.log (A + B))).add h1
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (tendsto_const_div_atTop_nhds_zero_nat (Real.log A)) h2 ?_ ?_
  · refine Eventually.of_forall fun H => div_le_div_of_nonneg_right (Real.log_le_log hA ?_) (Nat.cast_nonneg H)
    linarith [mul_nonneg (Nat.cast_nonneg H : (0 : ℝ) ≤ H) hB]
  · filter_upwards [eventually_ge_atTop 1] with H hH
    have hH' : (1 : ℝ) ≤ H := by exact_mod_cast hH
    rw [← add_div, ← Real.log_mul (by positivity) (by positivity)]
    refine div_le_div_of_nonneg_right (Real.log_le_log (by positivity) ?_) (Nat.cast_nonneg H)
    linarith [mul_nonneg hA.le (sub_nonneg.2 hH')]

/-- What the memory may lose is a vanishing part of a long life, if nothing is broken, moves unforeseen or is noisy. -/
lemma lost_small [Nonempty k] {s ℓ β X Λ : ℝ} {P0 : Matrix k k ℝ} (hs : 0 < s) (hP : P0.PosDef) (hL : 0 ≤ Λ) : Tendsto (fun H : ℕ => lost s ℓ β X Λ 0 0 0 P0 H / H) atTop (𝓝 0) := by
  have hd : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  have h1 : Tendsto (fun H : ℕ => room s Λ H P0 / H) atTop (𝓝 0) := by
    have h2 := log_small (A := P0⁻¹.trace / Fintype.card k) (B := Λ / s / Fintype.card k) (div_pos (trace_inv_pos hP) hd) (by positivity)
    have h3 := (tendsto_const_div_atTop_nhds_zero_nat (Real.log P0.det)).add (h2.const_mul (Fintype.card k : ℝ))
    rw [mul_zero, add_zero] at h3
    refine h3.congr fun H => ?_
    rw [room, add_div, mul_div_assoc', add_div, mul_div_assoc']
  have h4 : Tendsto (fun H : ℕ => 2 * β * √(Real.exp ℓ * (s + X) * (room s Λ H P0 / H))) atTop (𝓝 0) := by
    have := ((h1.const_mul (Real.exp ℓ * (s + X))).sqrt).const_mul (2 * β)
    simpa using this
  refine h4.congr' ?_
  filter_upwards [eventually_ge_atTop 1] with H hH
  have hH' : (0 : ℝ) < H := by exact_mod_cast hH
  rw [lost, mul_zero, zero_add, zero_add, add_zero, mul_div_assoc]
  congr 1
  rw [← Real.sqrt_sq hH'.le, ← Real.sqrt_div' _ (by positivity), Real.sqrt_sq hH'.le]
  congr 1
  field_simp

/-- **Everything at once, without a stake.** The wants `0 … K - 1` pay `q a ⬝ᵥ θ`, all at most `p`, as `a0` does, without noise; the earner makes `e` all the time, `0 < e ≤ p`; the floor has a share `1 / b` with `1 + α < α b`. For every prior of the memory, and `C = 0`, in every life that is long enough there is a memory with which all hypotheses of `(ii')` and of `(iii)` hold,
and so all conclusions of `one_life`. -/
theorem together [Nonempty k] {K : ℕ} [NeZero K] {s ℓ X Λ α e p : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ} {b : ℕ} (hs : 0 < s) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hα : 0 < α) (he : 0 < e) (hep : e ≤ p) (hb : 1 + α < α * b)
    (q : Fin K → k → ℝ) (hq0 : ∀ a, 0 ≤ q a ⬝ᵥ θ) (hqp : ∀ a, q a ⬝ᵥ θ ≤ p) {a0 : Fin K} (ha0 : q a0 ⬝ᵥ θ = p) (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ) :
    ∃ N0 : ℕ, ∀ N ≥ N0, ∃ (pick : List (Fin K × ℝ) → Fin K) (φ : ℕ → k → ℝ) (z : ℕ → ℝ),
      let pay : List (Fin K) → Fin K → ℝ := fun _ a => q a ⬝ᵥ θ
      let L := lost s ℓ √(Belief.energy P0 S0 θ) X Λ 0 0 0 P0 N
      Begins (fun _ => e) N α 0 0 ∧ reach (fun _ => e) N 0 ≤ p ∧ (∀ t, 0 ≤ z t) ∧
      Still s ℓ √(Belief.energy P0 S0 θ) X Λ 0 P0 θ N q φ (wants b K (Fin.ofNat K) pick pay) (center s P0 S0 φ fun t => φ t ⬝ᵥ θ) (came b K (Fin.ofNat K) pick pay) (onFloor b) ∧
      Covers (fun _ => e) N α 0 0 (fun x => (x - (x / b : ℕ)) * (q a0 ⬝ᵥ θ)) L p ∧ Again (fun _ => e) N α 0 0 (came b K (Fin.ofNat K) pick pay) z ∧
      4 * (1 + α) * ((b * (K * (0 + 1)) : ℕ) + 1) ≤ α * N ∧
      N * p ≤ (agent (fun _ => e) N α 0 0 b K (Fin.ofNat K) pick pay z N).got + L + (N / b : ℕ) * p := by
  have hb0 : 0 < b := by
    rcases Nat.eq_zero_or_pos b with h | h
    · rw [h, Nat.cast_zero, mul_zero] at hb; linarith
    · exact h
  have hb' : (0 : ℝ) < b := by exact_mod_cast hb0
  have hp : 0 < p := he.trans_le hep
  have hL0 : 0 ≤ Λ := (dotProduct_self_star_nonneg (q a0)).trans (hL a0)
  have hX0 : 0 ≤ X := (form_nonneg hP _).trans (hX a0)
  have hv : (fun _ : ℕ => e) ∈ Slowing := ⟨fun _ _ _ => le_rfl, fun _ _ _ => le_rfl⟩
  have hR : ∀ N, reach (fun _ => e) N 0 = e := fun N => by simp [reach]
  -- the two numbers of `covers`
  set r2 := ((1 + α) * (1 - 1 / b) - 1) * p with hr2
  have hr2p : 0 < r2 := by
    refine mul_pos ?_ hp
    have : (1 + α) * (1 - 1 / b) - 1 = (α * b - (1 + α)) / b := by field_simp; ring
    rw [this]; exact div_pos (by linarith) hb'
  set r := min (α * e) r2 with hr
  have hrp : 0 < r := lt_min (mul_pos hα he) hr2p
  have hsmall := (lost_small (ℓ := ℓ) (β := √(Belief.energy P0 S0 θ)) (X := X) hs hP hL0).eventually (gt_mem_nhds (show (0 : ℝ) < r / (2 * (1 + α)) by positivity))
  obtain ⟨N1, hN1⟩ := eventually_atTop.1 hsmall
  obtain ⟨N2, hN2⟩ := exists_nat_ge (4 * (1 + α) * p / r + 4 * (1 + α) * ((b * (K * (0 + 1)) : ℕ) + 1) / α + 1)
  refine ⟨max N1 N2, fun N hN => ?_⟩
  have hNN2 : (4 * (1 + α) * p / r + 4 * (1 + α) * ((b * (K * (0 + 1)) : ℕ) + 1) / α + 1) ≤ (N : ℝ) := hN2.trans (by exact_mod_cast (le_max_right _ _).trans hN)
  have a1 : 0 ≤ 4 * (1 + α) * p / r := by positivity
  have a2 : 0 ≤ 4 * (1 + α) * (((b * (K * (0 + 1)) : ℕ) : ℝ) + 1) / α := by positivity
  have hNp : (0 : ℝ) < N := by linarith
  have hN0 : 0 < N := by exact_mod_cast hNp
  have hfl : 4 * (1 + α) * ((b * (K * (0 + 1)) : ℕ) + 1) ≤ α * N := by
    have : 4 * (1 + α) * (((b * (K * (0 + 1)) : ℕ) : ℝ) + 1) / α ≤ N := by linarith
    rwa [div_le_iff₀ hα, mul_comm (N : ℝ)] at this
  have hlost := hN1 N ((le_max_left _ _).trans hN)
  rw [div_lt_iff₀ hNp] at hlost
  obtain ⟨pick, φ, hS⟩ := still_exists (S0 := S0) (ℓ := ℓ) (b := b) (K := K) (skill := Fin.ofNat K) (H := N) hs hP q hq0 hX hL
  obtain ⟨z, hz0, -, hz⟩ := again_exists (fun _ => e) N α 0 0 (came b K (Fin.ofNat K) pick fun _ a => q a ⬝ᵥ θ)
  set L := lost s ℓ √(Belief.energy P0 S0 θ) X Λ 0 0 0 P0 N with hLd
  have hbig : (1 + α) * (2 * p + L) ≤ r * N := by
    have c1 : 4 * (1 + α) * p ≤ r * N := by
      have : 4 * (1 + α) * p / r ≤ N := by linarith
      rwa [div_le_iff₀ hrp, mul_comm (N : ℝ)] at this
    have c2 : (1 + α) * L ≤ r * N / 2 := by
      have := mul_le_mul_of_nonneg_left hlost.le (by linarith : 0 ≤ 1 + α)
      calc _ ≤ _ := this
        _ = _ := by field_simp
    linarith
  have hr1 : r * N ≤ α * (e * N) := by rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right (min_le_left _ _) hNp.le
  have hr2' : r * N ≤ ((1 + α) * (1 - 1 / b) - 1) * (p * N) := by rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right (min_le_right _ _) hNp.le
  have hcov : Covers (fun _ => e) N α 0 0 (fun x => (x - (x / b : ℕ)) * (q a0 ⬝ᵥ θ)) L p :=
    covers (B := 0) hv he.le hα.le hN0 hep (fun x => by rw [ha0, sub_zero]) (by simp only [Nat.cast_zero, sub_zero]; linarith) (by simp only [Nat.cast_zero, sub_zero]; linarith)
  have hbeg : Begins (fun _ => e) N α 0 0 := by
    refine ⟨hN0, fun n hn => absurd hn (Nat.not_lt_zero n), ?_, by simp [earning]⟩
    have d1 : (N : ℝ) ≤ (N - ((earning (fun _ => e) 0).clock + 2) : ℕ) + 2 := by exact_mod_cast (by simp only [earning, Book.clock]; omega : N ≤ N - ((earning (fun _ => e) 0).clock + 2) + 2)
    have d2 : 4 * (1 + α) * 1 ≤ α * N := le_trans (mul_le_mul_of_nonneg_left (by linarith [(Nat.cast_nonneg (b * (K * (0 + 1))) : (0 : ℝ) ≤ _)]) (by linarith)) hfl
    have d3 := mul_le_mul_of_nonneg_left d1 hα.le
    have d4 := mul_le_mul_of_nonneg_left (by linarith : (2 : ℝ) ≤ α * (N - ((earning (fun _ => e) 0).clock + 2) : ℕ)) he.le
    rw [show (earning (fun _ => e) 0).own = 0 from rfl, hR]
    simp only [show (earning (fun _ => e) 0).seen = 0 from rfl, show (earning (fun _ => e) 0).used = 0 from rfl, show (earning (fun _ => e) 0).paid = 0 from rfl, show (earning (fun _ => e) 0).got = 0 from by simp [earning], Nat.cast_zero, zero_add]
    linarith
  refine ⟨pick, φ, z, hbeg, by rw [hR]; exact hep, hz0, hS, hcov, hz, hfl, ?_⟩
  obtain ⟨-, h2, -⟩ := one_life (v := fun _ => e) (N := N) (α := α) (C := 0) (κ := 0) (b := b) (K := K) (skill := Fin.ofNat K) (pick := pick) (pay := fun _ a => q a ⬝ᵥ θ) (z := z) (k := k) hv he.le hα.le le_rfl le_rfl hb0 (fun _ a => hq0 a) hz0
  obtain ⟨-, h3⟩ := @h2 0 p hbeg (by rw [hR]; exact hep) (fun _ a => hqp a) s ℓ _ X Λ 0 P0 θ φ _ hs hP hℓ (Real.sqrt_nonneg (Belief.energy P0 S0 θ))
  have hmain := @h3 q a0 hS hcov
  rw [ha0, Nat.sub_zero, Nat.cast_zero, zero_add] at hmain
  exact hmain
end Together

end OneLife
end Bamdp

#print axioms Bamdp.OneLife.safe
#print axioms Bamdp.OneLife.reached
#print axioms Bamdp.OneLife.worth
#print axioms Bamdp.OneLife.begins_soon
#print axioms Bamdp.OneLife.stays
#print axioms Bamdp.OneLife.floor_finds
#print axioms Bamdp.OneLife.linear_behind
#print axioms Bamdp.OneLife.still_behind
#print axioms Bamdp.OneLife.one_life
#print axioms Bamdp.OneLife.covers
#print axioms Bamdp.OneLife.again_exists
#print axioms Bamdp.OneLife.right_exists
#print axioms Bamdp.OneLife.still_exists
#print axioms Bamdp.OneLife.floor_needed
#print axioms Bamdp.OneLife.flat_reach
#print axioms Bamdp.OneLife.together
#print axioms Bamdp.OneLife.bayes
