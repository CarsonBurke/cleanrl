import BamdpLossyMemory
import BamdpUntoldPrior

/-!
# When is bettering single acts enough?

An agent betters one act at a time, by what its own later acts make of it (`gain`). What that is, is taken as given here, up to an error; how a critic comes by it is not in this file.

**What is missing is being asked at places one doesn't meet, not that changes are single.**
* `rounds`: if what an act betters is given at EVERY place, met or not, `k` rounds make the agent best for the last `k` acts, in any life. No factor, no chance needed. (`mend` in review/untilwrong/UntilWrongUntold.lean is this for the room.) But who is told that much has been told the world where it hasn't been.
* `covered`, `covered_own`: asked on the own way only. Any other agent, on the whole record, is ahead by at most `C` times what single acts still better there, one act for each value of the memory. `C` is how much more often the other meets a value of the memory, with the same acts left, than the own way does. For any `Life`, so for one that goes on without a break.
* `doors`: behind a door for good there is no `C`: the one is inside for sure, the other never.

**What merging needs.** `coarser`: a memory that keeps less has no larger `C`; the ratio is over values of the memory, not over records. The price of it is `δ` an act, and is one thing exactly: what the other's act betters at a record IT meets is at most `δ` more than at the own records held for the same. That is by the OWN later acts. `memory_enough` and `merged'` ask it by the best later acts; so a memory may be enough for the best agent and not for getting there, and the condition moves with the agent. `forgets`: it can't be left out. A memory that keeps nothing has `C = 1` in the room, nothing is left to better, and half of the pay is lacking.

**Acts of its own by chance.** `shake`: with chance `ε` an act is drawn from all.
* `met_off`: then whatever another agent, trembling too, meets is met at least `(ε / |A|) ^ h` times as often. `h` counts only changes that alter where one gets, and that come off (`Off`); all other acts are free, there is no factor for the length. `met` is the same by a simpler count, `Changes`, where a change that fails counts too: behind a door that opens half of the times that is all the life (`UntilWrongActs.failed`), and by `Off` it is one. `Off` and `met_off` are the reader's.
* `tremble`: so one lacks at most `ε N D + (|A| / ε) ^ h` times what single acts still better on the own trembling way. `D` is what a drawn act costs the other agent, so how much acts differ, not the pay of a stretch.
* `healed`: the room, `h = 1`, for any agent: `ε / 2` an act and `2 / ε` times what is left. In stretches (by hand, for a pay without noise, seen once and kept): with `ε = 2 / T` the shy one goes in and then happens on the right act in 1 stretch of 4, and after that finds going in better in 2 of 3. About 5 stretches in all, and one act's pay a stretch for as long as it trembles.

**From below.** A stretch pays only if all acts in it were right, and shows nothing before.
* `lock`, `changes_lock`: `h` changes among `h l` acts: who isn't told loses `((l (|A| - 1)) ^ h - 1) / 2` stretches in the mean, whatever it does, act by act or not. For 50 acts out of 4: 2,812 stretches for 2 changes in blocks of 25, about 210,000 for 3 in blocks of 25 (75 acts). With `ε = 1 / T` trembling has `(T |A|) ^ h` there, the same but for a factor of about `(2 h) ^ h`: both where to change and to what must be found.
* The lock costs no stretch to who has a critic that is right everywhere: as many rounds as a stretch has acts, by `rounds`. So its price is that of NOT BEING TOLD: `rounds` is given the worth at every place, met or not. It stands for all who have only what was lived.
* `shown`: 50 acts out of 4 where each right one pays its part at once: `4 ^ 50` ways, and an agent that keeps what paid and drops what didn't loses 3 stretches.

**So what is the measure?** Not the number of ways, and not the number of changes in all either: in `shown` that is up to 50, and `tremble`, taken from the first way to the last, would say `(|A| / ε) ^ 50` if they altered where one gets. `stairs`: it is the WIDEST GAP on the way up, the most changes that must be made at once before anything shows as better. If from every agent short by more than `κ` some agent within `h` changes is better by `γ`, only `γ (ε / |A|) ^ h` needs to be seen.

**One life without a break.** `C` is over visits with the same acts left, so where all come back to one place at one moment it starts afresh (by hand). `h` in `met_off` doesn't: it counts over all the life, and grows with the rooms in it. There `C` itself is the thing to bound, and `tremble` is empty.

**What shared weights save.** `shared`: if what acts better reads keys, and the keys of the other's whole way, summed, are those of acts at own places weighted by `c`, of any sign, it is ahead by the own betterments weighted by `c`, exactly. No place of its need be met: `C` gives way to the size of `c`. That size isn't bounded by the number of keys (`UntilWrongLossy.sized` for what lies outside). Behind a lock no keys save anything: `lock` holds for whatever agent.

What it does not say.
* **`C` is for moving among places, not for what is known.** `UntilWrongActs.untried`: if the memory tells whether an act was ever tried, who would lose at most `R` where that act is good has `C ≥ Δ N / R` where it isn't. So learning well makes `C` large, and `covered_own` can't be read as a plan for a memory that holds what is known. `BamdpBetween` keeps the two apart.
* How betterments are learnt from draws, what errors they have after how many stretches, or that mending on the own way comes to an end with nothing left. `left` and `g` are what is left, whoever leaves it. An error in them counts `C` times.
* That trembling is the way to do it. It is one way to have a `C`.
* The memory's values are held apart by the acts left. Pooling over moments isn't here.
* `covered_own` needs finitely many values of memory; `met_off`, `tremble` don't.
* `lock` is a mean over the locks, each as likely as the next. Told more likely ones, one loses less.

Beside the older files. `BamdpSmallSteps.small_steps` has the ratio of whole lives `M` for small steps, `stuck` a row of acts each at a cost; `LossyMemory.vouched` weighs own errors by `c` for a critic that should bound all agents. New here against them: values of memory in place of lives, what merging needs for the way up, the count of changes that matter, and the lock.
Known in kind: the difference of two agents, ratio of visits (Kakade, Langford 2002); combination locks and drawn acts (Kearns, Singh 2002; Kakade 2003); keep what pays, else change (Robbins 1952).
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace ActByAct
open Ladder LossyMemory

/-! ### What one act betters, and where it is met -/

section Covered
variable {H A O M M' : Type*} [Fintype O] {L : Life H A O} {α σ : ℕ → H → A} {N : ℕ} {h₀ : H} {e e' : ℕ → H → ℝ} {m : H → M}

/-- By how much `a` betters the own act of `α` at `h`, with `n` acts left after it, if `α` acts as ever from there on. -/
noncomputable def gain (L : Life H A O) (α : ℕ → H → A) (n : ℕ) (h : H) (a : A) : ℝ := -price L (earn L α) n h a

lemma gain_own (n h) : gain L α n h (α n h) = 0 := by simp [gain, price, earn]

lemma toll_gain (n h) : toll L σ (fun n h => gain L α n h (σ n h)) n h = earn L σ n h - earn L α n h := by
  have := toll_mul (L := L) (π := σ) (e := fun n h => price L (earn L α) n h (σ n h)) (-1) n h
  simp only [neg_one_mul] at this
  rw [show (fun n h => gain L α n h (σ n h)) = fun n h => -price L (earn L α) n h (σ n h) from rfl, this, toll_price fun _ => rfl]; ring

lemma toll_congr : ∀ (N : ℕ) h, (∀ n < N, ∀ h, e n h = e' n h) → toll L σ e N h = toll L σ e' N h
  | 0, _, _ => rfl
  | N + 1, h, H => by rw [toll, toll, H N N.lt_succ_self]; congr 1; exact sum_congr rfl fun o _ => by rw [toll_congr N _ fun n hn => H n (hn.trans N.lt_succ_self)]

lemma toll_sum {ι : Type*} (s : Finset ι) (f : ι → ℕ → H → ℝ) : ∀ (n : ℕ) h, toll L σ (fun n h => ∑ i ∈ s, f i n h) n h = ∑ i ∈ s, toll L σ (f i) n h
  | 0, h => by simp [toll]
  | n + 1, h => by simp only [toll, toll_sum s f n, sum_add_distrib, mul_sum]; congr 1; exact sum_comm

lemma toll_nonneg (he : ∀ n h, 0 ≤ e n h) : ∀ (n : ℕ) h, 0 ≤ toll L σ e n h
  | 0, _ => le_rfl
  | n + 1, h => add_nonneg (he n h) (sum_nonneg fun _ _ => mul_nonneg (L.nn _ _ _) (toll_nonneg he n _))

lemma toll_const (c : ℝ) : ∀ (n : ℕ) h, toll L σ (fun _ _ => c) n h = n * c
  | 0, _ => by simp [toll]
  | n + 1, h => by simp only [toll, toll_const c n, ← sum_mul, L.one]; push_cast; ring

/-- What is met counts. -/
lemma toll_pos (he : ∀ n h, 0 ≤ e n h) {n h} (hw : Way L σ N h₀ (n + 1) h) (hp : 0 < e n h) : 0 < toll L σ e N h₀ := by
  have : ∀ k x, Way L σ N h₀ k x → 0 < toll L σ e k x → 0 < toll L σ e N h₀ := fun k x hx => by
    induction hx with
    | start => exact id
    | @next n x a o _ ha hp ih =>
      intro h1
      subst ha
      refine ih (add_pos_of_nonneg_of_pos (he _ _) (sum_pos' (fun o _ => mul_nonneg (L.nn _ _ _) (toll_nonneg he n _)) ⟨o, mem_univ _, mul_pos hp h1⟩))
  exact this _ _ hw (add_pos_of_pos_of_nonneg hp (sum_nonneg fun o _ => mul_nonneg (L.nn _ _ _) (toll_nonneg he n _)))

variable [DecidableEq M]

/-- The chance that `σ` comes to act with `n` acts left after it at a record that the memory holds as `μ`. -/
noncomputable def meets (L : Life H A O) (σ : ℕ → H → A) (m : H → M) (N : ℕ) (h₀ : H) (n : ℕ) (μ : M) : ℝ := toll L σ (fun n' h => if n' = n ∧ m h = μ then 1 else 0) N h₀

/-- What act `a` betters where the memory holds `μ`, on the own way of `α`, in the mean: each record counts as often as it is met. -/
noncomputable def betters (L : Life H A O) (α : ℕ → H → A) (m : H → M) (N : ℕ) (h₀ : H) (n : ℕ) (μ : M) (a : A) : ℝ := toll L α (fun n' h => if n' = n ∧ m h = μ then gain L α n' h a else 0) N h₀

lemma meets_nonneg (n) (μ : M) : 0 ≤ meets L σ m N h₀ n μ := toll_nonneg (fun _ _ => by split_ifs <;> norm_num) _ _

lemma by_memory [Fintype M] (g : ℕ → M → ℝ) : toll L σ (fun n h => g n (m h)) N h₀ = ∑ n ∈ range N, ∑ μ, g n μ * meets L σ m N h₀ n μ := by
  rw [toll_congr (e' := fun n h => ∑ n' ∈ range N, ∑ μ, g n' μ * if n = n' ∧ m h = μ then 1 else 0) N h₀ fun n hn h => ?_, toll_sum]
  · refine sum_congr rfl fun n _ => ?_
    rw [toll_sum]; exact sum_congr rfl fun μ _ => toll_mul (e := fun n' h => if n' = n ∧ m h = μ then 1 else 0) (g n μ) N h₀
  · rw [sum_eq_single n (fun n' _ hn' => by simp [Ne.symm hn']) fun h => absurd (mem_range.2 hn) h, sum_eq_single (m h) (fun μ _ hμ => by simp [Ne.symm hμ]) fun h => absurd (mem_univ _) h]
    simp

/-- **Coarser memories are met more evenly.** What holds for the ratio of a memory holds for anything read off it. -/
theorem coarser [Fintype M] [DecidableEq M'] (f : M → M') {C : ℝ} (hC : ∀ n μ, meets L σ m N h₀ n μ ≤ C * meets L α m N h₀ n μ) (n ν) : meets L σ (f ∘ m) N h₀ n ν ≤ C * meets L α (f ∘ m) N h₀ n ν := by
  have h : ∀ π : ℕ → H → A, meets L π (f ∘ m) N h₀ n ν = ∑ μ with f μ = ν, meets L π m N h₀ n μ := fun π => by
    simp only [meets]; rw [← toll_sum]; congr 1; funext n' h
    by_cases h1 : n' = n <;> simp [h1, sum_ite_eq]
  rw [h, h, mul_sum]; exact sum_le_sum fun μ _ => hC n μ

/-- **By any bound `g` on what an act betters, read off the memory.** It has to hold at the records `σ` meets, for the acts `σ` takes, up to `δ`; it is paid for where `α` goes. -/
theorem covered [Fintype M] {C : ℝ} {g : ℕ → M → ℝ} {δ : ℕ → H → ℝ} (hg : ∀ n μ, 0 ≤ g n μ) (hC : ∀ n μ, meets L σ m N h₀ n μ ≤ C * meets L α m N h₀ n μ)
    (h : ∀ n h, Way L σ N h₀ (n + 1) h → gain L α n h (σ n h) ≤ g n (m h) + δ n h) :
    earn L σ N h₀ - earn L α N h₀ ≤ C * toll L α (fun n h => g n (m h)) N h₀ + toll L σ δ N h₀ := by
  have h1 := toll_le h N h₀ .start
  rw [toll_gain, toll_add, by_memory] at h1
  refine h1.trans (add_le_add ?_ le_rfl)
  rw [by_memory, mul_sum]
  refine sum_le_sum fun n _ => ?_
  rw [mul_sum]
  refine sum_le_sum fun μ _ => ?_
  have := mul_le_mul_of_nonneg_left (hC n μ) (hg n μ); linarith

variable [Fintype A] [Nonempty A]

/-- All that single acts still better on the own way, one act for each value of the memory. -/
noncomputable def left [Fintype M] (L : Life H A O) (α : ℕ → H → A) (m : H → M) (N : ℕ) (h₀ : H) : ℝ := ∑ n ∈ range N, ∑ μ, max 0 (univ.sup' univ_nonempty (betters L α m N h₀ n μ))

/-- **What is left on the own way, `C` times.** `σ` may read the whole record. Asked of the merging: what `σ`'s act betters at a record `σ` meets is, up to `δ`, what it betters at the records the own way holds for the same. -/
theorem covered_own [Fintype M] {C δ : ℝ} (hC0 : 0 ≤ C) (hC : ∀ n μ, meets L σ m N h₀ n μ ≤ C * meets L α m N h₀ n μ)
    (like : ∀ n h h', Way L σ N h₀ (n + 1) h → Way L α N h₀ (n + 1) h' → m h = m h' → gain L α n h (σ n h) ≤ gain L α n h' (σ n h) + δ) :
    earn L σ N h₀ - earn L α N h₀ ≤ C * left L α m N h₀ + N * δ := by
  set t : ℕ → M → ℝ := fun n μ => max 0 (univ.sup' univ_nonempty (betters L α m N h₀ n μ)) with ht
  set g : ℕ → M → ℝ := fun n μ => t n μ / meets L α m N h₀ n μ with hg
  have g0 : ∀ n μ, 0 ≤ g n μ := fun n μ => div_nonneg (le_max_left _ _) (meets_nonneg _ _)
  have key : ∀ n h, Way L σ N h₀ (n + 1) h → gain L α n h (σ n h) ≤ g n (m h) + δ := fun n h hh => by
    have p1 : 0 < meets L σ m N h₀ n (m h) := toll_pos (fun _ _ => by split_ifs <;> norm_num) hh (by simp)
    have p2 : 0 < meets L α m N h₀ n (m h) := by
      refine (meets_nonneg _ _).lt_of_ne fun h0 => ?_
      have := hC n (m h); rw [← h0, mul_zero] at this; linarith
    rw [← sub_le_iff_le_add, hg, le_div_iff₀ p2]
    refine le_trans ?_ (le_max_right _ _)
    refine le_trans ?_ (le_sup' (betters L α m N h₀ n (m h)) (mem_univ (σ n h)))
    rw [meets, ← toll_mul]
    refine toll_le (fun n' h' hh' => ?_) N h₀ .start
    by_cases hc : n' = n ∧ m h' = m h
    · obtain ⟨rfl, h2⟩ := hc
      have := like _ h h' hh hh' h2.symm
      simp only [h2, and_self, ite_true]; linarith
    · simp [hc]
  refine (covered g0 hC key).trans (add_le_add (mul_le_mul_of_nonneg_left ?_ hC0) (toll_const δ N h₀).le)
  rw [by_memory, left]
  refine sum_le_sum fun n _ => sum_le_sum fun μ _ => ?_
  rw [hg]; rcases (meets_nonneg (L := L) (σ := α) (m := m) (N := N) (h₀ := h₀) n μ).lt_or_eq with h | h
  · exact (div_mul_cancel₀ _ h.ne').le
  · rw [← h]; simp

/-- `α'` takes, at every place, met or not, what betters `α` most. -/
def Mends (L : Life H A O) (α α' : ℕ → H → A) : Prop := ∀ n h a, gain L α n h a ≤ gain L α n h (α' n h)

/-- **Asked everywhere, single acts are enough, and no `C` comes in.** If what an act betters is given at every place, met or not, then after `k` rounds of mending the agent is best for the last `k` acts, from everywhere. -/
theorem rounds {α : ℕ → ℕ → H → A} (h : ∀ k, Mends L (α k) (α (k + 1))) : ∀ k, ∀ n ≤ k, ∀ (σ : ℕ → H → A) x, earn L σ n x ≤ earn L (α k) n x
  | 0, n, hn, σ, x => by obtain rfl : n = 0 := by omega
                         exact le_rfl
  | k + 1, n, hn, σ, x => by
    induction n generalizing σ x with
    | zero => exact le_rfl
    | succ n ih =>
      have same : ∀ y, earn L (α (k + 1)) n y = earn L (α k) n y := fun y => le_antisymm (rounds h k n (by omega) _ y) (ih (by omega) _ y)
      have h1 := h k n x (σ n x)
      simp only [gain, price] at h1
      have h2 : earn L σ (n + 1) x ≤ ∑ o, L.p x (σ n x) o * (L.pay x (σ n x) o + earn L (α k) n (L.next x (σ n x) o)) :=
        sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (add_le_add le_rfl (rounds h k n (by omega) σ _)) (L.nn _ _ _)
      have h3 : earn L (α (k + 1)) (n + 1) x = ∑ o, L.p x (α (k + 1) n x) o * (L.pay x (α (k + 1) n x) o + earn L (α k) n (L.next x (α (k + 1) n x) o)) := by
        rw [earn]; exact sum_congr rfl fun o _ => by rw [same]
      linarith

/-- **Shared weights.** What acts better reads keys, `φ · w`, and the keys of `σ`'s whole way are those of the acts at the own places weighted by some `c`, of any sign. Then what `σ` is ahead by is what is bettered on the own way, weighted by `c`. No place of `σ`'s need be met. -/
theorem shared {k : Type*} [Fintype k] {φ : ℕ → H → A → k → ℝ} {w : k → ℝ} {c : ℕ → H → A → ℝ} (hσ : ∀ n h, Way L σ N h₀ (n + 1) h → gain L α n h (σ n h) = ∑ i, φ n h (σ n h) i * w i)
    (hα : ∀ n h a, Way L α N h₀ (n + 1) h → gain L α n h a = ∑ i, φ n h a i * w i) (span : ∀ i, toll L σ (fun n h => φ n h (σ n h) i) N h₀ = toll L α (fun n h => ∑ a, c n h a * φ n h a i) N h₀) :
    earn L σ N h₀ - earn L α N h₀ = toll L α (fun n h => ∑ a, c n h a * gain L α n h a) N h₀ := by
  have eq : ∀ {τ : ℕ → H → A} {e e' : ℕ → H → ℝ}, (∀ n h, Way L τ N h₀ (n + 1) h → e n h = e' n h) → toll L τ e N h₀ = toll L τ e' N h₀ := fun h =>
    le_antisymm (toll_le (fun n x hx => (h n x hx).le) N h₀ .start) (toll_le (fun n x hx => (h n x hx).ge) N h₀ .start)
  have dot : ∀ (τ : ℕ → H → A) (f : k → ℕ → H → ℝ), toll L τ (fun n h => ∑ i, f i n h * w i) N h₀ = ∑ i, w i * toll L τ (f i) N h₀ := fun τ f => by
    rw [toll_sum]; exact sum_congr rfl fun i _ => by rw [← toll_mul]; congr 1; funext n h; ring
  rw [← toll_gain, eq hσ, dot σ fun i n h => φ n h (σ n h) i, eq (τ := α) (e' := fun n h => ∑ i, (∑ a, c n h a * φ n h a i) * w i) fun n h hh => ?_, dot α fun i n h => ∑ a, c n h a * φ n h a i]
  · exact sum_congr rfl fun i _ => by rw [span]
  · simp only [hα n h _ hh, mul_sum, sum_mul]; rw [sum_comm]; exact sum_congr rfl fun i _ => sum_congr rfl fun a _ => by ring
end Covered

/-! ### Acts of its own by chance -/

section Tremble
variable {H A O : Type*} [Fintype O] [Fintype A] [Nonempty A] [DecidableEq A] {L : Life H A O} {α σ : ℕ → H → A} {ε : ℝ}

/-- Where one gets by `a`, in the mean of `f`. -/
noncomputable def step (L : Life H A O) (h : H) (a : A) (f : H → ℝ) : ℝ := ∑ o, L.p h a o * f (L.next h a o)

lemma card_pos' : (0 : ℝ) < Fintype.card A := by exact_mod_cast Fintype.card_pos

/-- The same life, but with chance `ε` the act is drawn evenly from all. Which it was is seen. -/
noncomputable def shake (L : Life H A O) (ε : ℝ) (h0 : 0 ≤ ε) (h1 : ε ≤ 1) : Life H A (A × O) where
  p h a x := ((if x.1 = a then 1 - ε else 0) + ε / Fintype.card A) * L.p h x.1 x.2
  next h _ x := L.next h x.1 x.2
  pay h _ x := L.pay h x.1 x.2
  nn h a x := mul_nonneg (add_nonneg (by split_ifs <;> linarith) (div_nonneg h0 (Nat.cast_nonneg _))) (L.nn _ _ _)
  one h a := by
    have e : ∀ b, ∑ o, ((if b = a then 1 - ε else 0) + ε / Fintype.card A) * L.p h b o = (if b = a then 1 - ε else 0) + ε / Fintype.card A := fun b => by rw [← mul_sum, L.one, mul_one]
    have := card_pos' (A := A)
    rw [Fintype.sum_prod_type]; simp only [e, sum_add_distrib, sum_ite_eq', mem_univ, ite_true]
    simp; field_simp; ring

variable {h0 : 0 ≤ ε} {h1 : ε ≤ 1}

lemma shake_sum (h a) (F : A → O → ℝ) : ∑ x : A × O, (shake L ε h0 h1).p h a x * F x.1 x.2 = (1 - ε) * ∑ o, L.p h a o * F a o + ε / Fintype.card A * ∑ b, ∑ o, L.p h b o * F b o := by
  rw [Fintype.sum_prod_type]
  have : ∀ b, ∑ o, (shake L ε h0 h1).p h a (b, o) * F b o = (if b = a then (1 - ε) * ∑ o, L.p h b o * F b o else 0) + ε / Fintype.card A * ∑ o, L.p h b o * F b o := fun b => by
    split_ifs with hb <;> simp only [shake, hb, ite_true, ite_false, mul_sum, ← sum_add_distrib, zero_add] <;> exact sum_congr rfl fun o _ => by ring
  simp only [this, sum_add_distrib, sum_ite_eq', mem_univ, ite_true, mul_sum]

/-- **How many changes it takes.** `b n h` bounds in how many acts to come `σ` still differs from `α` in a way that matters for where it gets. An act that leads to the same places with the same chances doesn't count, whatever it pays. One that may lead elsewhere counts, whether it comes off or not (`UntilWrongActs.failed`); for that see `Off`. -/
structure Changes (L : Life H A O) (α σ : ℕ → H → A) (b : ℕ → H → ℕ) : Prop where
  keep : ∀ n h a o, b n (L.next h a o) ≤ b (n + 1) h
  count : ∀ n h, (∀ f, step L h (σ n h) f = step L h (α n h) f) ∨ ∀ o, b n (L.next h (σ n h) o) < b (n + 1) h

/-- **Only what comes off counts** (by the reader, `UntilWrongActs.Off`): beside the outcomes that use up a change, the other's act leads nowhere more often than the own does. -/
structure Off (L : Life H A O) (α σ : ℕ → H → A) (b : ℕ → H → ℕ) : Prop where
  keep : ∀ n h a o, b n (L.next h a o) ≤ b (n + 1) h
  count : ∀ n h (f : H → ℝ), (∀ x, 0 ≤ f x) → step L h (σ n h) f ≤ step L h (α n h) f + ∑ o, if b n (L.next h (σ n h) o) < b (n + 1) h then L.p h (σ n h) o * f (L.next h (σ n h) o) else 0

lemma Off.of {b : ℕ → H → ℕ} (hb : Changes L α σ b) : Off L α σ b := ⟨hb.keep, fun n h f hf => by
  rcases hb.count n h with h1 | h1
  · rw [h1]; exact le_add_of_nonneg_right (sum_nonneg fun o _ => by split_ifs; exacts [mul_nonneg (L.nn _ _ _) (hf _), le_rfl])
  · simp only [h1, ite_true]; exact le_add_of_nonneg_left (sum_nonneg fun o _ => mul_nonneg (L.nn _ _ _) (hf _))⟩

/-- **`(|A| / ε)` for each change that comes off, and nothing for all else.** Whatever is met: a place, a value of the memory, or `f` there. By the reader, `UntilWrongActs.met_off`. -/
theorem met_off {b : ℕ → H → ℕ} (hb : Off L α σ b) (hε : 0 < ε) {f : ℕ → H → ℝ} (hf : ∀ n h, 0 ≤ f n h) : ∀ n h,
    toll (shake L ε h0 h1) σ f n h ≤ (Fintype.card A / ε) ^ b n h * toll (shake L ε h0 h1) α f n h
  | 0, h => by simp [toll]
  | n + 1, h => by
    have hA := card_pos' (A := A)
    have hA1 : (1 : ℝ) ≤ Fintype.card A := by exact_mod_cast Fintype.card_pos
    set r : ℝ := Fintype.card A / ε with hr
    have r1 : 1 ≤ r := by rw [hr, one_le_div hε]; linarith
    have rε : r * (ε / Fintype.card A) = 1 := by rw [hr]; field_simp
    set S := shake L ε h0 h1
    set B := b (n + 1) h with hB
    set T := toll S α f n with hT
    set s := σ n h with hs
    have T0 : ∀ x, 0 ≤ T x := toll_nonneg hf n
    have ih : ∀ x, toll S σ f n x ≤ r ^ b n x * T x := fun x => met_off hb hε hf n x
    have q0 : 0 ≤ ε / Fintype.card A := div_nonneg h0 hA.le
    have rB : 0 ≤ r ^ B := by positivity
    have e : ∀ τ a, ∑ x, S.p h a x * toll S τ f n (S.next h a x) = (1 - ε) * step L h a (toll S τ f n) + ε / Fintype.card A * ∑ b, step L h b (toll S τ f n) := fun τ a => shake_sum h a fun b o => toll S τ f n (L.next h b o)
    -- what the changes that come off are worth
    set X := ∑ o, if b n (L.next h s o) < B then L.p h s o * T (L.next h s o) else 0 with hX
    have X0 : 0 ≤ X := sum_nonneg fun o _ => by split_ifs; exacts [mul_nonneg (L.nn _ _ _) (T0 _), le_rfl]
    have all : ∀ a, step L h a (toll S σ f n) ≤ r ^ B * step L h a T := fun a => by
      rw [step, step, mul_sum]
      refine sum_le_sum fun o _ => ?_
      have := mul_le_mul_of_nonneg_left ((ih (L.next h a o)).trans (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ r1 (hb.keep n h a o)) (T0 _))) (L.nn h a o)
      linarith
    -- at the other's own act: what comes off counts `1 / r` of that
    have own : step L h s (toll S σ f n) ≤ r ^ B * step L h s T - r ^ B * X + r ^ B * (ε / Fintype.card A) * X := by
      rw [step, step, hX, mul_sum, mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
      refine sum_le_sum fun o _ => ?_
      have pn := L.nn h s o
      split_ifs with hd
      · obtain ⟨j, hj⟩ : ∃ j, B = j + 1 := ⟨B - 1, by omega⟩
        have h2 := mul_le_mul_of_nonneg_left ((ih (L.next h s o)).trans (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ r1 (show b n (L.next h s o) ≤ j by omega)) (T0 _))) pn
        have h3 : r ^ B * (ε / Fintype.card A) = r ^ j := by rw [hj, pow_succ, mul_assoc, rε, mul_one]
        rw [h3]; linarith
      · have h2 := mul_le_mul_of_nonneg_left ((ih (L.next h s o)).trans (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ r1 (hb.keep n h s o)) (T0 _))) pn
        linarith
    have cnt := mul_le_mul_of_nonneg_left (hb.count n h T T0) rB
    rw [← hB, ← hs, ← hX] at cnt
    rw [toll, toll, e, e, mul_add]
    refine add_le_add (le_mul_of_one_le_left (hf _ _) (one_le_pow₀ r1)) ?_
    have rest := sum_le_sum fun a (_ : a ∈ univ.erase s) => all a
    rw [← mul_sum] at rest
    rw [← hs, ← add_sum_erase univ (fun a => step L h a (toll S σ f n)) (mem_univ s), ← add_sum_erase univ (fun a => step L h a T) (mem_univ s)]
    have h2 := mul_le_mul_of_nonneg_left own (sub_nonneg.2 h1)
    have h3 := mul_le_mul_of_nonneg_left own q0
    have h4 := mul_le_mul_of_nonneg_left rest q0
    have h5 := mul_le_mul_of_nonneg_left cnt (sub_nonneg.2 h1)
    -- the change costs `(1 - ε + ε / |A|) (ε / |A|)` of it, and a drawn act gives `ε / |A|`
    have c1 : 1 - ε + ε / Fintype.card A ≤ 1 := by have : ε / Fintype.card A ≤ ε := div_le_self h0 hA1
                                                   linarith
    have h6 := mul_le_mul_of_nonneg_right c1 (mul_nonneg q0 (mul_nonneg rB X0))
    linarith

/-- The same by `Changes`. -/
theorem met {b : ℕ → H → ℕ} (hb : Changes L α σ b) (hε : 0 < ε) {f : ℕ → H → ℝ} (hf : ∀ n h, 0 ≤ f n h) (n : ℕ) (h : H) :
    toll (shake L ε h0 h1) σ f n h ≤ (Fintype.card A / ε) ^ b n h * toll (shake L ε h0 h1) α f n h := met_off (.of hb) hε hf n h

/-- What trembling costs `σ` itself: `ε` an act, times what a drawn act costs it. -/
lemma shaken {D : ℝ} (hD : ∀ n h, ∑ a, price L (earn L σ) n h a ≤ Fintype.card A * D) (N h) : earn L σ N h - earn (shake L ε h0 h1) σ N h ≤ ε * N * D := by
  have hA := card_pos' (A := A)
  rw [← toll_price (L := shake L ε h0 h1) (Φ := earn L σ) (fun _ => rfl)]
  refine (toll_le (N := N) (h₀ := h) (e' := fun _ _ => ε * D) (fun n x _ => ?_) N h .start).trans (le_of_eq (by rw [toll_const]; ring))
  have e1 : ∀ a, price (shake L ε h0 h1) (earn L σ) n x a = (1 - ε) * price L (earn L σ) n x a + ε / Fintype.card A * ∑ b, price L (earn L σ) n x b := fun a => by
    simp only [price]
    rw [show ∑ y, (shake L ε h0 h1).p x a y * ((shake L ε h0 h1).pay x a y + earn L σ n ((shake L ε h0 h1).next x a y)) = _ from shake_sum x a fun b o => L.pay x b o + earn L σ n (L.next x b o), sum_sub_distrib]
    simp; field_simp; ring
  have e2 : price L (earn L σ) n x (σ n x) = 0 := by simp [price, earn]
  rw [e1, e2, mul_zero, zero_add]
  calc _ ≤ ε / Fintype.card A * (Fintype.card A * D) := mul_le_mul_of_nonneg_left (hD n x) (div_nonneg h0 hA.le)
    _ = ε * D := by field_simp

/-- **Trembling.** Against any `σ` that acts without trembling: `ε N D` for the trembling, `D` what a drawn act costs `σ`, and what single acts still better on the own trembling way, `(|A| / ε) ^ h` times. `h` is the number of changes that matter. -/
theorem tremble {b : ℕ → H → ℕ} (hb : Off L α σ b) (hε : 0 < ε) {D : ℝ} (hD : ∀ n h, ∑ a, price L (earn L σ) n h a ≤ Fintype.card A * D) {g : ℕ → H → ℝ} (g0 : ∀ n h, 0 ≤ g n h)
    (N h) (hg : ∀ n x, Way (shake L ε h0 h1) σ N h (n + 1) x → gain (shake L ε h0 h1) α n x (σ n x) ≤ g n x) :
    earn L σ N h - earn (shake L ε h0 h1) α N h ≤ ε * N * D + (Fintype.card A / ε) ^ b N h * toll (shake L ε h0 h1) α g N h := by
  have t1 := shaken (h0 := h0) (h1 := h1) hD N h
  have t2 := (toll_le hg N h .start).trans (met_off hb hε g0 N h)
  rw [toll_gain] at t2; linarith

/-- **The widest gap on the way up, not all of the way.** If whoever is short by more than `κ` has some better agent, by `γ`, within `h` changes, then nothing but what single acts still better has to fall below `γ (ε / |A|) ^ h`. -/
theorem stairs (hε : 0 < ε) {κ γ : ℝ} {h : ℕ} {N : ℕ} {x : H} {β : ℕ → H → A} (up : κ < earn (shake L ε h0 h1) β N x - earn (shake L ε h0 h1) α N x → ∃ σ b, Off L α σ b ∧ b N x ≤ h ∧ γ ≤ earn (shake L ε h0 h1) σ N x - earn (shake L ε h0 h1) α N x)
    {g : ℕ → H → ℝ} (g0 : ∀ n h, 0 ≤ g n h) (hg : ∀ n x a, gain (shake L ε h0 h1) α n x a ≤ g n x) (few : toll (shake L ε h0 h1) α g N x < γ * (ε / Fintype.card A) ^ h) :
    earn (shake L ε h0 h1) β N x - earn (shake L ε h0 h1) α N x ≤ κ := by
  by_contra hc
  obtain ⟨σ, b, hb, hh, hγ⟩ := up (not_le.1 hc)
  have hA := card_pos' (A := A)
  have hA1 : (1 : ℝ) ≤ Fintype.card A := by exact_mod_cast Fintype.card_pos
  have t := (toll_le (L := shake L ε h0 h1) (fun n y _ => hg n y (σ n y)) N x .start).trans (met_off (h0 := h0) (h1 := h1) hb hε g0 N x)
  rw [toll_gain] at t
  have r1 : (1 : ℝ) ≤ Fintype.card A / ε := by rw [one_le_div hε]; linarith
  have t3 := mul_le_mul_of_nonneg_right (pow_le_pow_right₀ r1 hh) (toll_nonneg (L := shake L ε h0 h1) (σ := α) g0 N x)
  have t4 := mul_lt_mul_of_pos_left few (show (0 : ℝ) < (Fintype.card A / ε) ^ h by positivity)
  have t5 : (Fintype.card A / ε) ^ h * (γ * (ε / Fintype.card A) ^ h) = γ := by
    rw [mul_left_comm, ← mul_pow, div_mul_div_cancel₀ hε.ne', div_self hA.ne', one_pow, mul_one]
  linarith
end Tremble

/-! ### The room -/

section Room
open UntoldPrior (gives)

/-- The room of `UntoldPrior.act_by_act`: outside every act pays 1/2, `true` goes in for good; inside `true` pays 1, `false` nothing. A place is only: inside or not. -/
noncomputable def den : Life Bool Bool Unit := ⟨fun _ _ _ => 1, fun i a _ => i || a, fun i a _ => gives i a, fun _ _ _ => zero_le_one, fun _ _ => by simp⟩

def shy : ℕ → Bool → Bool := fun _ _ => false
def bold : ℕ → Bool → Bool := fun _ _ => true

lemma den_step (σ n i) : earn den σ (n + 1) i = gives i (σ n i) + earn den σ n (i || σ n i) := by simp [earn, den]

lemma bold_in : ∀ n : ℕ, earn den bold n true = n
  | 0 => by simp [earn]
  | n + 1 => by rw [den_step, Bool.true_or, bold_in n]; simp [gives, bold]; ring

lemma bold_out (n : ℕ) : earn den bold (n + 1) false = n + 1 / 2 := by
  rw [den_step, show bold n false = true from rfl, Bool.or_true, bold_in]; simp [gives]; ring

lemma shy_in : ∀ n : ℕ, earn den shy n true = 0
  | 0 => by simp [earn]
  | n + 1 => by rw [den_step, Bool.true_or, shy_in n]; simp [gives, shy]

lemma shy_out : ∀ n : ℕ, earn den shy n false = n / 2
  | 0 => by simp [earn]
  | n + 1 => by rw [den_step, show shy n false = false from rfl, Bool.or_false, shy_out n]; simp [gives]; ring

/-- To go in is the one change that counts, whatever the agent does now. -/
lemma one_change (α : ℕ → Bool → Bool) : Changes den α bold fun _ i => if i then 0 else 1 where
  keep n i a o := by cases i <;> cases a <;> simp [den]
  count n i := by cases i
                  · right; intro o; simp [den, bold]
                  · left; intro f; simp [step, den]

/-- **Behind a door for good there is no `C`.** The bold one is inside for sure, the shy one never. -/
theorem doors (n : ℕ) : meets den bold id (n + 2) false n true = 1 ∧ meets den shy id (n + 2) false n true = 0 := by
  have z : ∀ k : ℕ, k ≤ n → ∀ (σ : ℕ → Bool → Bool) i, toll den σ (fun n' h => if n' = n ∧ id h = true then 1 else 0) k i = 0 := fun k => by
    induction k with
    | zero => intro _ _ _; rfl
    | succ k ih => intro hk σ i; simp only [toll, ih (by omega)]; simp; omega
  have out : ∀ k : ℕ, toll den shy (fun n' h => if n' = n ∧ id h = true then 1 else 0) k false = 0 := fun k => by
    induction k with
    | zero => rfl
    | succ k ih => rw [toll, univ_unique, sum_singleton, show den.next false (shy k false) default = false from rfl, ih]; simp
  refine ⟨?_, out _⟩
  rw [meets, toll, univ_unique, sum_singleton, show den.next false (bold (n + 1) false) default = true from rfl, toll]
  simp only [z n le_rfl]; simp [den]

/-- **Healed.** In the room, for ANY agent that trembles: what it lacks to the best is at most `ε / 2` an act, and `2 / ε` times what single acts still better on its own way. Without trembling the shy one has nothing left to better there and lacks `n / 2`, `UntoldPrior.act_by_act`. -/
theorem healed {ε : ℝ} (hε : 0 < ε) (h1 : ε ≤ 1) (α : ℕ → Bool → Bool) {g : ℕ → Bool → ℝ} (g0 : ∀ n h, 0 ≤ g n h) (hg : ∀ n x a, gain (shake den ε hε.le h1) α n x a ≤ g n x) (n : ℕ) :
    (n + 1 / 2 : ℝ) - earn (shake den ε hε.le h1) α (n + 1) false ≤ ε * (n + 1) / 2 + 2 / ε * toll (shake den ε hε.le h1) α g (n + 1) false := by
  have hD : ∀ n i, ∑ a, price den (earn den bold) n i a ≤ Fintype.card Bool * (1 / 2 : ℝ) := fun n i => by
    have p : ∀ a, price den (earn den bold) n i a = earn den bold (n + 1) i - (gives i a + earn den bold n (i || a)) := fun a => by simp [price, den]
    rw [Fintype.sum_bool, p, p]
    cases i
    · rw [bold_out]; cases n with
      | zero => simp [gives, earn]
      | succ n => rw [Bool.or_true, Bool.or_false, bold_in, bold_out]; simp [gives]; linarith
    · simp only [Bool.true_or, bold_in]; simp [gives]; linarith
  have := tremble (h0 := hε.le) (h1 := h1) (.of (one_change α)) hε hD g0 (n + 1) false fun n x _ => hg n x _
  rw [bold_out] at this; simp at this ⊢; linarith

/-- **What merging needs, and that it can't be left out.** The memory keeps nothing. It is met as often by the one as by the other, so `C = 1`, and on the own way no act betters anything: nothing is left. The shy one still lacks `n / 2`: inside, the act of the bold one betters by 1, and the memory holds that for the same as outside. -/
theorem forgets (n : ℕ) : (∀ k, meets den bold (fun _ => ()) (n + 1) false k () = meets den shy (fun _ => ()) (n + 1) false k ()) ∧ left den shy (fun _ => ()) (n + 1) false = 0 ∧
    earn den bold (n + 1) false - earn den shy (n + 1) false = n / 2 := by
  refine ⟨fun k => ?_, ?_, by rw [bold_out, shy_out]; push_cast; ring⟩
  · have : ∀ (σ : ℕ → Bool → Bool) (n : ℕ) i j, toll den σ (fun n' _ => if n' = k ∧ () = () then 1 else 0) n i = toll den shy (fun n' _ => if n' = k ∧ () = () then 1 else 0) n j := fun σ n => by
      induction n with
      | zero => intro _ _; rfl
      | succ n ih => intro i j; rw [toll, toll, univ_unique, sum_singleton, sum_singleton, ih _ (den.next j (shy n j) default)]; rfl
    exact this _ _ _ _
  · have out : ∀ (k n : ℕ) (a : Bool), toll den shy (fun n' h => if n' = k ∧ () = () then gain den shy n' h a else 0) n false ≤ 0 := fun k n a => by
      induction n with
      | zero => exact le_rfl
      | succ n ih =>
        rw [toll]
        have h1 : gain den shy n false a ≤ 0 := by
          have p : price den (earn den shy) n false a = earn den shy (n + 1) false - (gives false a + earn den shy n (false || a)) := by simp [price, den]
          rw [gain, p, shy_out]; have := (Nat.cast_nonneg n : (0 : ℝ) ≤ n)
          cases a
          · rw [Bool.or_false, shy_out]; simp [gives]; linarith
          · rw [Bool.or_true, shy_in]; simp [gives]; linarith
        have h2 : ∑ o, den.p false (shy n false) o * toll den shy (fun n' h => if n' = k ∧ () = () then gain den shy n' h a else 0) n (den.next false (shy n false) o) ≤ 0 := by simpa [den, shy] using ih
        have h3 : (if n = k ∧ () = () then gain den shy n false a else 0) ≤ 0 := by split_ifs <;> [exact h1; exact le_rfl]
        linarith
    exact sum_eq_zero fun k _ => sum_eq_zero fun _ _ => max_eq_left (sup'_le _ _ fun a _ => out k _ a)
end Room

/-! ### From below: changes that show nothing before all are made -/

section Lock
open UntoldPrior (Coin Past right sure mean_const Law)
variable {C G : Type*} [Fintype C] [DecidableEq G]

/-- A stretch that pays 1 if all acts in it were those of `θ`, else nothing. Nothing shows before its end, so a stretch is one guess, act by act or not. -/
def shut (θ g : G) : Law Bool := sure (decide (g = θ))

lemma guesses (μ : Coin C Bool) (does : Past C Bool → C → G) : ∀ (n : ℕ) R (S : Finset G), ∑ k ∈ range n, ((#S - (k + 1) : ℕ) : ℝ) ≤ ∑ θ ∈ S, (n - UntoldPrior.lived (fun R c => shut θ (does R c)) right μ n R)
  | 0, R, S => by simp [UntoldPrior.lived]
  | n + 1, R, S => by
    have hle : ∀ θ n R, UntoldPrior.lived (fun R c => shut θ (does R c)) right μ n R ≤ n := fun θ n => by
      induction n with
      | zero => intro R; simp [UntoldPrior.lived]
      | succ n ih =>
        intro R
        rw [UntoldPrior.lived, ← mean_const μ R ((n + 1 : ℕ) : ℝ)]
        refine sum_le_sum fun c _ => mul_le_mul_of_nonneg_left ?_ (μ.nn R c)
        have : right (decide (does R c = θ)) ≤ 1 := by unfold right; split_ifs <;> norm_num
        change right _ + UntoldPrior.lived _ _ _ _ _ ≤ _; push_cast; linarith [ih ((c, decide (does R c = θ)) :: R)]
    have each : ∀ c, ∑ k ∈ range (n + 1), ((#S - (k + 1) : ℕ) : ℝ) ≤ ∑ θ ∈ S, (((n + 1 : ℕ) : ℝ) - (right (decide (does R c = θ)) + UntoldPrior.lived (fun R c => shut θ (does R c)) right μ n ((c, decide (does R c = θ)) :: R))) := fun c => by
      set S' := S.erase (does R c)
      have c1 : #S - 1 ≤ #S' := pred_card_le_card_erase
      have h1 := guesses μ does n ((c, false) :: R) S'
      have h2 : ∑ θ ∈ S', (((n + 1 : ℕ) : ℝ) - (right (decide (does R c = θ)) + UntoldPrior.lived (fun R c => shut θ (does R c)) right μ n ((c, decide (does R c = θ)) :: R))) = #S' + ∑ θ ∈ S', (n - UntoldPrior.lived (fun R c => shut θ (does R c)) right μ n ((c, false) :: R)) := by
        rw [show (#S' : ℝ) = ∑ _θ ∈ S', 1 by simp, ← sum_add_distrib]
        refine sum_congr rfl fun θ hθ => ?_
        have : does R c ≠ θ := (ne_of_mem_erase hθ).symm
        simp [this, right]; ring
      have h3 : ∑ k ∈ range (n + 1), ((#S - (k + 1) : ℕ) : ℝ) ≤ #S' + ∑ k ∈ range n, ((#S' - (k + 1) : ℕ) : ℝ) := by
        rw [sum_range_succ', add_comm]
        exact add_le_add (by exact_mod_cast c1) (sum_le_sum fun k _ => by exact_mod_cast (by omega : #S - (k + 1 + 1) ≤ #S' - (k + 1)))
      refine h3.trans (((add_le_add_iff_left _).2 h1).trans (h2.symm.le.trans (sum_le_sum_of_subset_of_nonneg (erase_subset _ _) fun θ _ _ => ?_)))
      have := hle θ n ((c, decide (does R c = θ)) :: R)
      have : right (decide (does R c = θ)) ≤ 1 := by unfold right; split_ifs <;> norm_num
      push_cast; linarith
    have h2 := sum_le_sum fun c (_ : c ∈ univ) => mul_le_mul_of_nonneg_left (each c) (μ.nn R c)
    rw [mean_const] at h2
    refine h2.trans (le_of_eq ?_)
    simp only [mul_sum]; rw [sum_comm]
    refine sum_congr rfl fun θ _ => ?_
    simp only [mul_sub, sum_sub_distrib, mean_const]; rfl

/-- **Half of all that may be, in stretches.** `θ` is one of `S`. Who is told loses nothing. Who isn't, with coins of its own or without, reading all that was lived, loses the pay of `(|S| - 1) / 2` stretches in the mean over `S`. -/
theorem lock {S : Finset G} (μ : Coin C Bool) (does : Past C Bool → C → G) {K : ℕ} (hK : #S ≤ K) : (#S : ℝ) * ((#S - 1) / 2) ≤ ∑ θ ∈ S, (K - UntoldPrior.lived (fun R c => shut θ (does R c)) right μ K []) := by
  refine le_trans ?_ (guesses μ does K [] S)
  refine le_trans (le_of_eq ?_) (sum_le_sum_of_subset_of_nonneg (range_mono hK) fun _ _ _ => Nat.cast_nonneg _)
  have h1 : ∑ k ∈ range #S, ((#S - (k + 1) : ℕ) : ℝ) = ∑ k ∈ range #S, (k : ℝ) := by
    rw [← sum_range_reflect (fun k => (k : ℝ))]; exact sum_congr rfl fun k _ => by congr 1; omega
  have h2 : ((∑ k ∈ range #S, k : ℕ) : ℝ) * 2 = #S * ((#S - 1 : ℕ) : ℝ) := by exact_mod_cast sum_range_id_mul_two #S
  rw [h1]; push_cast at h2
  rcases (#S).eq_zero_or_pos with h | h
  · simp [h]
  · rw [Nat.cast_sub h] at h2; push_cast at h2; linarith

variable {A : Type*} [Fintype A] [DecidableEq A]

/-- The ways that differ from always `a₀` in one act of each of `h` blocks of `l`. -/
def apart (h l : ℕ) (a₀ : A) : Finset (Fin h × Fin l → A) := univ.image fun (c : Fin h → Fin l × {a // a ≠ a₀}) x => if x.2 = (c x.1).1 then ((c x.1).2 : A) else a₀

/-- **`h` changes that show nothing before all are made: `(l (|A| - 1)) ^ h`**, among `h l` acts. Where and what: both have to be found. -/
theorem changes_lock (h l : ℕ) (a₀ : A) : (∀ θ ∈ apart h l a₀, #{x | θ x ≠ a₀} = h) ∧ #(apart h l a₀) = (l * (Fintype.card A - 1)) ^ h ∧
    ∀ (μ : Coin C Bool) (does : Past C Bool → C → Fin h × Fin l → A) (K : ℕ), (l * (Fintype.card A - 1)) ^ h ≤ K →
      (#(apart h l a₀) : ℝ) * ((((l * (Fintype.card A - 1)) ^ h : ℕ) - 1) / 2) ≤ ∑ θ ∈ apart h l a₀, (K - UntoldPrior.lived (fun R c => shut θ (does R c)) right μ K []) := by
  have hc : #(apart h l a₀) = (l * (Fintype.card A - 1)) ^ h := by
    rw [apart, card_image_of_injective]
    · simp [Fintype.card_subtype_compl]
    · intro c c' hh
      funext i
      have h1 := congrFun hh (i, (c i).1)
      have h2 : (c i).1 = (c' i).1 := by
        by_contra hn; simp [hn] at h1; exact (c i).2.2 h1
      refine Prod.ext h2 (Subtype.ext ?_)
      simpa [h2] using h1
  refine ⟨fun θ hθ => ?_, hc, fun μ does K hK => ?_⟩
  · obtain ⟨c, -, rfl⟩ := mem_image.1 hθ
    have : (univ.filter fun x : Fin h × Fin l => (if x.2 = (c x.1).1 then ((c x.1).2 : A) else a₀) ≠ a₀) = univ.image fun i => (i, (c i).1) := by
      ext ⟨i, t⟩
      simp only [mem_filter, mem_univ, true_and, mem_image, Prod.mk.injEq]
      constructor
      · intro h1; by_cases h2 : t = (c i).1
        · exact ⟨i, rfl, h2.symm⟩
        · simp [h2] at h1
      · rintro ⟨j, rfl, rfl⟩; simpa using (c j).2.2
    rw [this, card_image_of_injective _ fun i j hij => (Prod.mk.inj hij).1]; simp
  · rw [← hc]; exact lock μ does (hc ▸ hK)
end Lock

/-! ### As many ways, but each change shows -/

section Shown
open UntoldPrior (Coin Past sure Law)
variable {I A : Type*} [Fintype I] [Fintype A] [DecidableEq A] [Nonempty I]

/-- Each act that is right pays its part at once. -/
noncomputable def part (e : I → Bool) : ℝ := ∑ i, (if e i then 1 else 0) / Fintype.card I

/-- How often the act at `i` was wrong. -/
def misses (i : I) : Past Unit (I → Bool) → ℕ
  | [] => 0
  | s :: R => misses i R + if s.2 i then 0 else 1

/-- **It betters single acts by its own pay**: what paid is kept, what didn't gives way to the next. -/
def mend (e : Fin (Fintype.card A) ≃ A) [NeZero (Fintype.card A)] (R : Past Unit (I → Bool)) (i : I) : A := e (Fin.ofNat _ (misses i R))

/-- **`|A| - 1` stretches, however many places there are.** There are `|A| ^ |I|` ways, as many as behind a lock with `|I|` changes and more. -/
theorem shown (e : Fin (Fintype.card A) ≃ A) [NeZero (Fintype.card A)] (θ : I → A) (K : ℕ) :
    K - UntoldPrior.lived (fun R (_ : Unit) => sure fun i => decide (mend e R i = θ i)) part ⟨fun _ _ => 1, fun _ _ => zero_le_one, fun _ => by simp⟩ K [] ≤ Fintype.card A - 1 := by
  have hI : (0 : ℝ) < Fintype.card I := by exact_mod_cast Fintype.card_pos
  have key : ∀ (n : ℕ) (R : Past Unit (I → Bool)), (∀ i, misses i R ≤ (e.symm (θ i) : ℕ)) →
      n - UntoldPrior.lived (fun R (_ : Unit) => sure fun i => decide (mend e R i = θ i)) part ⟨fun _ _ => 1, fun _ _ => zero_le_one, fun _ => by simp⟩ n R ≤ ∑ i, (((e.symm (θ i) : ℕ) : ℝ) - misses i R) / Fintype.card I := by
    intro n
    induction n with
    | zero => intro R h; simp only [UntoldPrior.lived, Nat.cast_zero, sub_zero]; exact sum_nonneg fun i _ => div_nonneg (sub_nonneg.2 (by exact_mod_cast h i)) hI.le
    | succ n ih =>
      intro R h
      have step : ∀ i, mend e R i ≠ θ i → misses i R + 1 ≤ (e.symm (θ i) : ℕ) := fun i hi => by
        refine Nat.lt_of_le_of_ne (h i) fun hc => hi ?_
        rw [mend, hc, Fin.ofNat_eq_cast, Fin.cast_val_eq_self, Equiv.apply_symm_apply]
      have h1 := ih (((), fun i => decide (mend e R i = θ i)) :: R) fun i => by
        by_cases hi : mend e R i = θ i
        · simpa [misses, hi] using h i
        · simpa [misses, hi] using step i hi
      simp only [UntoldPrior.lived, sure, univ_unique, sum_singleton, one_mul]
      have h2 : (1 : ℝ) - part (fun i => decide (mend e R i = θ i)) = ∑ i, (if mend e R i = θ i then (0 : ℝ) else 1) / Fintype.card I := by
        have : (1 : ℝ) = ∑ _i : I, 1 / (Fintype.card I : ℝ) := by simp
        rw [part]; nth_rw 1 [this]; rw [← sum_sub_distrib]; exact sum_congr rfl fun i _ => by by_cases hi : mend e R i = θ i <;> simp [hi]
      have h3 : ∑ i, (((e.symm (θ i) : ℕ) : ℝ) - misses i (((), fun i => decide (mend e R i = θ i)) :: R)) / Fintype.card I = ∑ i, (((e.symm (θ i) : ℕ) : ℝ) - misses i R) / Fintype.card I - ∑ i, (if mend e R i = θ i then (0 : ℝ) else 1) / Fintype.card I := by
        rw [← sum_sub_distrib]; exact sum_congr rfl fun i _ => by by_cases hi : mend e R i = θ i <;> simp [misses, hi]; ring
      rw [h3, ← h2] at h1; push_cast; simp only [sure] at h1; linarith
  refine (key K [] fun i => Nat.zero_le _).trans ?_
  refine (sum_le_sum (g := fun _ => ((Fintype.card A : ℝ) - 1) / Fintype.card I) fun i _ => div_le_div_of_nonneg_right ?_ hI.le).trans (le_of_eq (by simp; field_simp))
  have : ((e.symm (θ i) : ℕ) : ℝ) + 1 ≤ Fintype.card A := by exact_mod_cast (e.symm (θ i)).2
  simp [misses]; linarith
end Shown
end ActByAct
end Bamdp
#print axioms Bamdp.ActByAct.coarser
#print axioms Bamdp.ActByAct.covered
#print axioms Bamdp.ActByAct.covered_own
#print axioms Bamdp.ActByAct.rounds
#print axioms Bamdp.ActByAct.doors
#print axioms Bamdp.ActByAct.shared
#print axioms Bamdp.ActByAct.met_off
#print axioms Bamdp.ActByAct.met
#print axioms Bamdp.ActByAct.tremble
#print axioms Bamdp.ActByAct.stairs
#print axioms Bamdp.ActByAct.healed
#print axioms Bamdp.ActByAct.forgets
#print axioms Bamdp.ActByAct.lock
#print axioms Bamdp.ActByAct.changes_lock
#print axioms Bamdp.ActByAct.shown
