import BamdpLadder
import Mathlib.Analysis.LocallyConvex.Separation

/-!
# The ladder on a lossy memory

Critics that read what is left of a record. When do errors seen on the own way speak for acts not taken, which records may a memory merge, and what can't a ladder of such critics do? `best` is the value of the best agent that reads the whole record; `toll π e` is the sum of `e` on the way of `π`, in the mean. That errors of `pays` count on the own way and those of `below` on the best agent's, and that `below` can't be asked on the own way only, is the reader's (`review/untilwrong/UntilWrongLadder.lean`: `tolls`, `unseen`, `slip`).

**1. Shared keys.** The errors of the critic `Ψ` read keys: `price Ψ n h a = φ h a · w`, `w` unknown.
* `told`: if the keys of `σ`'s whole life, summed, are those of the own life weighted by some `c`, the own errors weighted by `c` are `Ψ - earn σ`, exactly. `c` may have any sign; no act of `σ` need have been taken.
* `vouched`, `rung_vouched`: for "no act beats `Ψ`" to carry over from the own acts to `σ`, `c ≥ 0` is needed: **a mix, not only the span.** The own errors `e` count `c` times. Two things stay that no own act shows: `δ · w`, for the part `δ` of the keys that is no mix (a bound on `w`, a prior or a doubt, has to pay for it), and `b`, by how much the errors on `σ`'s way don't read the keys.
* `not_vouched`: **and only then.** If the keys of `σ`'s life aren't a mix of own ones (limits of mixes are mixes, `UntilWrongLossy.mixes_closed`; with `|w| ≤ R` what is hidden is exactly `R |δ|`, `sized`; a critic that is right and not only never too low needs the span alone, `right_is_right`), some pay that reads the keys is never above nought at an own act and gives `σ` as much as one likes. With keys of its own for each act that is every act not taken.
* `all_mixed`: a condition that doesn't name `σ`: the keys of every act there is are mixes of own ones.
* `unseen_high`: with no keys shared: no act at an own record beats the critic, and one act off the way it isn't too low. A piece that takes nothing off there does that, if the first critic was high.
* `seen_not_enough`: where a memory merges what was seen with what wasn't, that fails, and nothing on the own way shows it, not even for the acts not taken there. In one world the agent is best, in the other it earns nothing where `N` is to be had. This is `b`.
* `close_not_enough`: a critic within the part `δ` of the best value everywhere, and an agent best by it, that loses `N δ - 1` where `1` was to be lost. Errors must be small against the price, not against the value.

**2. What may be forgotten.**
* `merged`, `memory_enough`, `memory_bayes`: an agent may act at a record as is best at another, if what the acts are worth *beside each other* (pay and what is still to be had after it) differs by at most the part `ε` of the act's own price: it falls short by at most `ε / (1 - ε)` times what the first critic was too high by, whatever `N` is. Additive differences add up on the own way. No posterior in it, and what all acts share is free.
* `ladder_stops`, `ladder_reads`: **for critics it isn't free.** Pieces that read the memory and fit up to `κ` can go on only until `(1 - 1/κ)^k` of the way is what the best values of two merged records differ by. If they fit for good, `best` reads the memory.
* `posterior_needs_more`: three values of memory lose nothing where the posterior needs `2 ^ (n + 1)`.
* `close_in_nats_dear`: all there is to know is at most `η` nats, one bit of it forgotten costs `1` in place of `η`.
* `rough_odds`: closeness that does carry over: odds right to factors `a` and `b` in every world cost `a b`, once, whatever `N` is.

**3. Doors.** `one_door`: a memory that holds one door, one of `d`, and any prior. The order of trying is by odds right to `a` and `b`. Loss at most `a b` times any agent's, plus `a D`, for every `N ≥ 2 d`. `fewer_fail`: with fewer than `d` values some door is never opened, and the loss grows with `N`.

What it does not say.
* The agent can't check `c`: it depends on the best agent's way. `b` can't be seen either. So a memory with shared keys vouches as far as its errors read its keys, and that is an assumption about the world.
* Prices are means over the exact posterior, tolls means over lives. How many draws it takes to know the own errors, and what one life shows of them, isn't here. Keys met rarely make `c` large.
* How keys or a memory come to be right. `unseen_high` still asks `below` of the acts not taken at the own records.
* That the memory is written step by step (`keep`) isn't used in 2: any map will do.
* In `one_door` the order lies in the write, not in the memory, and the critics have no part. Doors ask for no more than this; other worlds may.
* In `close_in_nats_dear` one act costs `1 / q ^ 2`. With bounded prices close posteriors are cheap to merge, once.

Beside the older files. `BamdpNoChance` and `BamdpInNats` have the span and its dimension: a claim without fault on the record has none at an act in the span of the keys shown. New here against them: one-sided errors need a mix, only the sum over the other's whole life counts, how much own errors weigh, and the converse. `BamdpLearnedKeys` prices keys that are off on the own record, not what they say elsewhere.
Only telescoping, and linear: `toll_price`, `own_way`, `told`, `vouched`, `merged`. Not new in kind: performance differences (Kakade, Langford 2002), judging one agent from another's life by weights on features (Uehara, Huang, Jiang 2020; Duan, Jia, Wang 2020), Farkas' lemma, merging records by the best values of acts (Hutter 2014; Abel, Hershkowitz, Littman 2016), approximate information states (Subramanian, Sinha, Seraj, Mahajan 2022; additive errors, of pay and of the next state), high until seen (R-max, Brafman and Tennenholtz 2002). Additive errors of a model on the memory: `BamdpCritic.memory_errors`, `BamdpLatent.lossy`.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace LossyMemory
open Ladder

variable {H A O M : Type*} [Fintype O]

/-! ### Ways, and what adds up on them -/

section Defs
variable (L : Life H A O)

/-- Records that may be met with `n` acts left, by acts that `α` allows. -/
inductive Met (α : ℕ → H → A → Prop) (N : ℕ) (h₀ : H) : ℕ → H → Prop
  | start : Met α N h₀ N h₀
  | next {n h a o} : Met α N h₀ (n + 1) h → α n h a → 0 < L.p h a o → Met α N h₀ n (L.next h a o)

/-- The own way of `π`. -/
abbrev Way (π : ℕ → H → A) : ℕ → H → ℕ → H → Prop := Met L fun n h a => a = π n h

/-- What `e` adds up to on the way of `π`, in the mean. -/
noncomputable def toll (π : ℕ → H → A) (e : ℕ → H → ℝ) : ℕ → H → ℝ
  | 0, _ => 0
  | n + 1, h => e n h + ∑ o, L.p h (π n h) o * toll π e n (L.next h (π n h) o)
end Defs

variable {L : Life H A O} {Φ Ψ U : ℕ → H → ℝ} {κ ε : ℝ} {π σ : ℕ → H → A} {e e' : ℕ → H → ℝ} {N : ℕ} {h₀ : H}

lemma toll_drop (h0 : ∀ h, U 0 h = 0) : ∀ n h, toll L π (fun n h => drop L U n h (π n h)) n h = U n h
  | 0, h => (h0 h).symm
  | n + 1, h => by rw [toll]; simp only [toll_drop h0 n]; rw [drop]; ring

/-- Telescoping: what `Φ` promised and `π` doesn't earn is the sum of its own temporal difference errors. -/
lemma toll_price (h0 : ∀ h, Φ 0 h = 0) : ∀ n h, toll L π (fun n h => price L Φ n h (π n h)) n h = Φ n h - earn L π n h
  | 0, h => by simp [toll, earn, h0]
  | n + 1, h => by rw [toll]; simp only [toll_price h0 n]; simp only [price, earn, mul_add, mul_sub, sum_add_distrib, sum_sub_distrib]; ring

lemma toll_add : ∀ n h, toll L π (fun n h => e n h + e' n h) n h = toll L π e n h + toll L π e' n h
  | 0, h => by simp [toll]
  | n + 1, h => by simp only [toll, toll_add n, mul_add, sum_add_distrib]; ring

lemma toll_mul (b : ℝ) : ∀ n h, toll L π (fun n h => b * e n h) n h = b * toll L π e n h
  | 0, h => by simp [toll]
  | n + 1, h => by simp only [toll, toll_mul b n, mul_add, mul_sum]; congr 1; exact sum_congr rfl fun o _ => by ring

lemma toll_le (h : ∀ n h, Way L π N h₀ (n + 1) h → e n h ≤ e' n h) : ∀ n h, Way L π N h₀ n h → toll L π e n h ≤ toll L π e' n h
  | 0, _, _ => le_rfl
  | n + 1, x, hx => add_le_add (h n x hx) (sum_le_sum fun o _ => by
      rcases (L.nn x (π n x) o).lt_or_eq with hp | hp
      · exact mul_le_mul_of_nonneg_left (toll_le h n _ (hx.next rfl hp)) hp.le
      · rw [← hp, zero_mul, zero_mul])

/-- Own way: what is paid is what `U` was, up to `κ`, and what `e` adds up to. -/
lemma own_way (h0 : ∀ h, Φ 0 h = 0) (hU : ∀ h, U 0 h = 0) (h : ∀ n h, Way L π N h₀ (n + 1) h → price L Φ n h (π n h) ≤ κ * drop L U n h (π n h) + e n h) :
    Φ N h₀ - earn L π N h₀ ≤ κ * U N h₀ + toll L π e N h₀ := by
  have := toll_le h N h₀ .start
  rwa [toll_price h0, toll_add, toll_mul κ (e := fun n h => drop L U n h (π n h)), toll_drop hU] at this

section Best
variable [Fintype A] [Nonempty A]

lemma earn_best (n h) : earn L π n h ≤ best L n h := earn_le best_top π n h

/-- A critic that no act beats on the own way, and that is high enough one act off it, is high enough. -/
lemma one_off (h0 : ∀ h, Ψ 0 h = 0) (seen : ∀ n h a, Way L π N h₀ (n + 1) h → 0 ≤ price L Ψ n h a) (off : ∀ n h a o, Way L π N h₀ (n + 1) h → a ≠ π n h → 0 < L.p h a o → best L n (L.next h a o) ≤ Ψ n (L.next h a o)) :
    ∀ n h, Way L π N h₀ n h → best L n h ≤ Ψ n h
  | 0, h, _ => (h0 h).ge
  | n + 1, h, hh => by
    rw [best]
    refine sup'_le _ _ fun a _ => ?_
    have h1 := seen n h a hh
    have h2 : ∑ o, L.p h a o * (L.pay h a o + best L n (L.next h a o)) ≤ ∑ o, L.p h a o * (L.pay h a o + Ψ n (L.next h a o)) := sum_le_sum fun o _ => by
      rcases (L.nn h a o).lt_or_eq with hp | hp
      · refine mul_le_mul_of_nonneg_left (add_le_add le_rfl ?_) hp.le
        by_cases hc : a = π n h
        · exact one_off h0 seen off n _ (hh.next hc hp)
        · exact off n h a o hh hc hp
      · rw [← hp, zero_mul, zero_mul]
    unfold price at h1; linarith

/-- **What is seen and the unseen left high.** `U` fits at the own records, for all acts, and takes nothing off one act beside the way. Then `Φ - U` is still above the best, and the agent is within `κ - 1` times `U`. -/
theorem unseen_high (hΦ : Top L Φ) (hU : ∀ h, U 0 h = 0) (off : ∀ n h a o, Way L π N h₀ (n + 1) h → a ≠ π n h → 0 < L.p h a o → U n (L.next h a o) ≤ 0)
    (seen : ∀ n h a, Way L π N h₀ (n + 1) h → drop L U n h a ≤ price L Φ n h a) (own : ∀ n h, Way L π N h₀ (n + 1) h → price L Φ n h (π n h) ≤ κ * drop L U n h (π n h)) :
    best L N h₀ ≤ Φ N h₀ - U N h₀ ∧ best L N h₀ - earn L π N h₀ ≤ (κ - 1) * U N h₀ := by
  have h1 := one_off (L := L) (π := π) (N := N) (h₀ := h₀) (Ψ := fun n h => Φ n h - U n h) (fun h => by simp [hΦ.1, hU]) (fun n h a hh => by rw [price_sub]; exact sub_nonneg.2 (seen n h a hh))
    (fun n h a o hh ha hp => by linarith [off n h a o hh ha hp, best_le hΦ n (L.next h a o)]) N h₀ .start
  have h2 := own_way (e := fun _ _ => 0) hΦ.1 hU (fun n h hh => by simpa using own n h hh)
  have h3 : toll L π (fun _ _ => 0) N h₀ = 0 := by simpa using toll_mul (L := L) (π := π) (e := fun _ _ => 0) 0 N h₀
  rw [h3] at h2
  exact ⟨h1, by linarith⟩
end Best

/-! ### Shared keys: when the own way vouches for acts not taken -/

section Keys
variable {k : Type*} [Fintype k] {φ : H → A → k → ℝ} {w δ : k → ℝ} {c b d : ℕ → H → ℝ}

lemma toll_dot (g : k → ℕ → H → ℝ) (w : k → ℝ) : ∀ n h, toll L π (fun n h => ∑ i, g i n h * w i) n h = ∑ i, toll L π (g i) n h * w i
  | 0, h => by simp [toll]
  | n + 1, h => by
    simp only [toll, toll_dot g w n, mul_sum, add_mul, sum_add_distrib, sum_mul]
    congr 1; rw [sum_comm]; exact sum_congr rfl fun i _ => sum_congr rfl fun o _ => by ring

/-- **What the own errors tell of another agent.** The errors of `Ψ` read keys, and the keys of `σ`'s whole life are those of the own life weighted by `c`, of any sign, but for `δ`. -/
theorem told (h0 : ∀ h, Ψ 0 h = 0) (hπ : ∀ n h, Way L π N h₀ (n + 1) h → price L Ψ n h (π n h) = ∑ i, φ h (π n h) i * w i) (hσ : ∀ n h, Way L σ N h₀ (n + 1) h → price L Ψ n h (σ n h) = ∑ i, φ h (σ n h) i * w i)
    (mix : ∀ i, toll L σ (fun n h => φ h (σ n h) i) N h₀ = toll L π (fun n h => c n h * φ h (π n h) i) N h₀ + δ i) :
    Ψ N h₀ - earn L σ N h₀ = toll L π (fun n h => c n h * price L Ψ n h (π n h)) N h₀ + ∑ i, δ i * w i := by
  have eq : ∀ {τ : ℕ → H → A} {e e' : ℕ → H → ℝ}, (∀ n h, Way L τ N h₀ (n + 1) h → e n h = e' n h) → toll L τ e N h₀ = toll L τ e' N h₀ := fun h =>
    le_antisymm (toll_le (fun n x hx => (h n x hx).le) N h₀ .start) (toll_le (fun n x hx => (h n x hx).ge) N h₀ .start)
  rw [← toll_price h0, eq hσ, toll_dot (fun i n h => φ h (σ n h) i), eq (e' := fun n h => ∑ i, c n h * φ h (π n h) i * w i) fun n h hh => by rw [hπ n h hh, mul_sum]; exact sum_congr rfl fun i _ => by ring,
    toll_dot (fun i n h => c n h * φ h (π n h) i), ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by rw [mix]; ring

/-- **When the own way vouches.** No act of the own life beats `Ψ` by more than `e`, the errors read the keys but for `b` on `σ`'s way, and the keys of `σ`'s whole life are a mix of the own ones, with weights `c ≥ 0`, but for `δ`. Then `σ` doesn't beat `Ψ` by more than what is seen, weighted, and two things that aren't seen. -/
theorem vouched (h0 : ∀ h, Ψ 0 h = 0) (hc : ∀ n h, 0 ≤ c n h) (own : ∀ n h, Way L π N h₀ (n + 1) h → -e n h ≤ ∑ i, φ h (π n h) i * w i) (hσ : ∀ n h, Way L σ N h₀ (n + 1) h → ∑ i, φ h (σ n h) i * w i ≤ price L Ψ n h (σ n h) + b n h)
    (mix : ∀ i, toll L σ (fun n h => φ h (σ n h) i) N h₀ = toll L π (fun n h => c n h * φ h (π n h) i) N h₀ + δ i) :
    earn L σ N h₀ ≤ Ψ N h₀ + toll L π (fun n h => c n h * e n h) N h₀ - ∑ i, δ i * w i + toll L σ b N h₀ := by
  have h1 := toll_le hσ N h₀ .start
  rw [toll_dot (fun i n h => φ h (σ n h) i), toll_add, toll_price h0] at h1
  have h2 := toll_le (L := L) (π := π) (N := N) (h₀ := h₀) (e := fun n h => -1 * (c n h * e n h)) (e' := fun n h => ∑ i, c n h * φ h (π n h) i * w i) (fun n h hh => by
    have := mul_le_mul_of_nonneg_left (own n h hh) (hc n h)
    rw [mul_sum] at this
    simp only [mul_assoc]; linarith) N h₀ .start
  rw [toll_mul (-1) (e := fun n h => c n h * e n h), toll_dot (fun i n h => c n h * φ h (π n h) i)] at h2
  have h3 : ∑ i, toll L σ (fun n h => φ h (σ n h) i) N h₀ * w i = ∑ i, toll L π (fun n h => c n h * φ h (π n h) i) N h₀ * w i + ∑ i, δ i * w i := by
    rw [← sum_add_distrib]; exact sum_congr rfl fun i _ => by rw [mix]; ring
  linarith

/-- So for the agent that acts by a piece `U`: `Fits` is asked for on its own way, and the rest is `vouched`'s. -/
theorem rung_vouched (h0 : ∀ h, Φ 0 h = 0) (hU : ∀ h, U 0 h = 0) (pays : ∀ n h, Way L π N h₀ (n + 1) h → price L Φ n h (π n h) ≤ κ * drop L U n h (π n h) + d n h)
    (hc : ∀ n h, 0 ≤ c n h) (own : ∀ n h, Way L π N h₀ (n + 1) h → -e n h ≤ ∑ i, φ h (π n h) i * w i) (hσ : ∀ n h, Way L σ N h₀ (n + 1) h → ∑ i, φ h (σ n h) i * w i ≤ price L Φ n h (σ n h) - drop L U n h (σ n h) + b n h)
    (mix : ∀ i, toll L σ (fun n h => φ h (σ n h) i) N h₀ = toll L π (fun n h => c n h * φ h (π n h) i) N h₀ + δ i) :
    earn L σ N h₀ - earn L π N h₀ ≤ (κ - 1) * U N h₀ + toll L π d N h₀ + toll L π (fun n h => c n h * e n h) N h₀ - ∑ i, δ i * w i + toll L σ b N h₀ := by
  have h1 := own_way h0 hU pays
  have h2 := vouched (Ψ := fun n h => Φ n h - U n h) (fun h => by simp [h0, hU]) hc own (fun n h hh => by rw [price_sub]; exact hσ n h hh) mix
  linarith

variable (L π φ N h₀) in
/-- The mixes of keys met on the own way. -/
def Mixes : Set (k → ℝ) := {v | ∃ c : ℕ → H → ℝ, (∀ n h, 0 ≤ c n h) ∧ ∀ i, v i = toll L π (fun n h => c n h * φ h (π n h) i) N h₀}

lemma mixes_zero : (0 : k → ℝ) ∈ Mixes L π N h₀ φ := ⟨fun _ _ => 0, fun _ _ => le_rfl, fun i => by simpa using (toll_mul (L := L) (π := π) (e := fun _ _ => 0) 0 N h₀).symm⟩

lemma mixes_add {u v : k → ℝ} : u ∈ Mixes L π N h₀ φ → v ∈ Mixes L π N h₀ φ → u + v ∈ Mixes L π N h₀ φ := by
  rintro ⟨c, hc, hu⟩ ⟨c', hc', hv⟩
  exact ⟨fun n h => c n h + c' n h, fun n h => add_nonneg (hc n h) (hc' n h), fun i => by simp only [add_mul]; rw [toll_add, Pi.add_apply, hu, hv]⟩

lemma mixes_smul {u : k → ℝ} {t : ℝ} (ht : 0 ≤ t) : u ∈ Mixes L π N h₀ φ → t • u ∈ Mixes L π N h₀ φ := by
  rintro ⟨c, hc, hu⟩
  exact ⟨fun n h => t * c n h, fun n h => mul_nonneg ht (hc n h), fun i => by simp only [mul_assoc]; rw [toll_mul, Pi.smul_apply, hu, smul_eq_mul]⟩

/-- If the keys of every act there is are mixes of the own ones, so are those of any agent's whole life. -/
theorem all_mixed (h : ∀ n h a, Met L (fun _ _ _ => True) N h₀ (n + 1) h → φ h a ∈ Mixes L π N h₀ φ) (σ : ℕ → H → A) :
    ∀ n h, Met L (fun _ _ _ => True) N h₀ n h → (fun i => toll L σ (fun n h => φ h (σ n h) i) n h) ∈ Mixes L π N h₀ φ
  | 0, _, _ => mixes_zero
  | n + 1, x, hx => by
    classical
    have h1 : ∀ s : Finset O, (∑ o ∈ s, L.p x (σ n x) o • fun i => toll L σ (fun n h => φ h (σ n h) i) n (L.next x (σ n x) o)) ∈ Mixes L π N h₀ φ := fun s => by
      induction s using Finset.induction_on with
      | empty => exact mixes_zero
      | insert o s ho ih =>
        rw [sum_insert ho]
        refine mixes_add ?_ ih
        rcases (L.nn x (σ n x) o).lt_or_eq with hp | hp
        · exact mixes_smul hp.le (all_mixed h σ n _ (hx.next trivial hp))
        · rw [← hp, zero_smul]; exact mixes_zero
    have h2 := mixes_add (h n x (σ n x) hx) (h1 univ)
    convert h2 using 1
    funext i
    simp [toll, Finset.sum_apply]

/-- What is nowhere below nought and adds up to nothing is nothing on the way. -/
lemma toll_zero (he : ∀ n h, 0 ≤ e n h) (h : toll L π e N h₀ ≤ 0) {n x} (hx : Way L π N h₀ (n + 1) x) : e n x = 0 := by
  have pos : ∀ n h, 0 ≤ toll L π e n h := fun n => by
    induction n with
    | zero => exact fun _ => le_rfl
    | succ n ih => exact fun h => add_nonneg (he n h) (sum_nonneg fun o _ => mul_nonneg (L.nn _ _ _) (ih _))
  have all : ∀ n x, Way L π N h₀ n x → toll L π e n x ≤ 0 := fun n x hx => by
    induction hx with
    | start => exact h
    | @next n x a o _ ha hp ih =>
      subst ha
      simp only [toll] at ih
      have h1 := single_le_sum (f := fun o => L.p x (π n x) o * toll L π e n (L.next x (π n x) o)) (fun o _ => mul_nonneg (L.nn _ _ _) (pos _ _)) (mem_univ o)
      exact nonpos_of_mul_nonpos_right (by linarith [he n x] : L.p x (π n x) o * toll L π e n (L.next x (π n x) o) ≤ 0) hp
  have h1 := all _ _ hx
  simp only [toll] at h1
  exact le_antisymm (by linarith [sum_nonneg fun o (_ : o ∈ univ) => mul_nonneg (L.nn x (π n x) o) (pos n (L.next x (π n x) o))]) (he n x)

/-- The same life with other pay. -/
def repaid (L : Life H A O) (r : H → A → ℝ) : Life H A O := { L with pay := fun h a _ => r h a }

lemma repaid_way {r : H → A → ℝ} {n h} (hh : Way (repaid L r) π N h₀ n h) : Way L π N h₀ n h := by
  induction hh with
  | start => exact .start
  | next _ ha hp ih => exact ih.next ha hp

lemma repaid_earn (r : H → A → ℝ) : ∀ n h, earn (repaid L r) σ n h = toll L σ (fun n h => r h (σ n h)) n h
  | 0, _ => rfl
  | n + 1, h => by
    simp only [earn, repaid_earn r n, toll]
    simp only [repaid, mul_add, sum_add_distrib, ← sum_mul, L.one, one_mul]

/-- **And only then.** If the keys of `σ`'s life aren't a mix of the own ones, nor a limit of such, there is a pay that reads the keys, never above nought at an act of the own life, by which `σ` earns `B`, as much as one likes. -/
theorem not_vouched (h : (fun i => toll L σ (fun n h => φ h (σ n h) i) N h₀) ∉ closure (Mixes L π N h₀ φ)) (B : ℝ) (hB : 0 ≤ B) :
    ∃ w : k → ℝ, let L' := repaid L fun h a => ∑ i, φ h a i * w i
      (∀ n h, Way L' π N h₀ (n + 1) h → 0 ≤ price L' (fun _ _ => 0) n h (π n h)) ∧ earn L' σ N h₀ = B := by
  classical
  have conv : Convex ℝ (Mixes L π N h₀ φ) := fun u hu v hv a b ha hb _ => mixes_add (mixes_smul ha hu) (mixes_smul hb hv)
  obtain ⟨f, t, h1, h2⟩ := geometric_hahn_banach_closed_point conv.closure isClosed_closure h
  have h3 : ∀ v ∈ Mixes L π N h₀ φ, f v < t := fun v hv => h1 v (subset_closure hv)
  have t0 : 0 < t := by simpa using h3 0 mixes_zero
  have h4 : ∀ v ∈ Mixes L π N h₀ φ, f v ≤ 0 := fun v hv => by
    by_contra hc
    push Not at hc
    have := h3 _ (mixes_smul (div_pos t0 hc).le hv)
    rw [map_smul, smul_eq_mul, div_mul_cancel₀ _ hc.ne'] at this
    exact lt_irrefl _ this
  set ψ : k → ℝ := fun i => toll L σ (fun n h => φ h (σ n h) i) N h₀
  have f0 : 0 < f ψ := t0.trans h2
  let v : k → ℝ := fun i => f fun j => if i = j then 1 else 0
  have fv : ∀ u : k → ℝ, f u = ∑ i, u i * v i := fun u => by
    have := (f : (k → ℝ) →ₗ[ℝ] ℝ).pi_apply_eq_sum_univ u
    simpa [v] using this
  refine ⟨fun i => B / f ψ * v i, fun n x hx => ?_, ?_⟩
  · have g : ∀ h a, ∑ i, φ h a i * (B / f ψ * v i) = B / f ψ * ∑ i, φ h a i * v i := fun h a => by rw [mul_sum]; exact sum_congr rfl fun i _ => by ring
    have h5 : max (∑ i, φ x (π n x) i * v i) 0 = 0 := toll_zero (L := L) (π := π) (N := N) (h₀ := h₀) (e := fun n h => max (∑ i, φ h (π n h) i * v i) 0) (fun _ _ => le_max_right _ _) (by
      let c : ℕ → H → ℝ := fun n h => if 0 ≤ ∑ i, φ h (π n h) i * v i then 1 else 0
      have h6 := h4 (fun i => toll L π (fun n h => c n h * φ h (π n h) i) N h₀) ⟨c, fun n h => by simp only [c]; split_ifs <;> norm_num, fun _ => rfl⟩
      rw [fv, ← toll_dot (fun i n h => c n h * φ h (π n h) i)] at h6
      refine le_trans (le_of_eq ?_) h6
      congr 1; funext n h
      simp only [mul_assoc, ← mul_sum, c]
      split_ifs with h7
      · rw [max_eq_left h7, one_mul]
      · rw [max_eq_right (not_le.1 h7).le, zero_mul]) (repaid_way hx)
    have h7 : ∑ i, φ x (π n x) i * v i ≤ 0 := h5 ▸ le_max_left _ _
    have h8 := mul_nonpos_of_nonneg_of_nonpos (div_nonneg hB f0.le) h7
    simp only [price, repaid, g, add_zero, ← sum_mul, L.one, one_mul]; linarith
  · rw [repaid_earn, toll_dot (fun i n h => φ h (σ n h) i)]
    have : ∑ i, ψ i * (B / f ψ * v i) = B / f ψ * f ψ := by rw [fv ψ, mul_sum]; exact sum_congr rfl fun i _ => by ring
    exact this.trans (div_mul_cancel₀ _ f0.ne')
end Keys

/-! ### A memory that merges the unseen with the seen -/

section Fork

inductive Place | home | far | rest

/-- From home one act leads to rest, which pays nothing, the other far off, where every act pays `C`. -/
noncomputable def fork (C : ℝ) : Life Place Bool Unit where
  p _ _ _ := 1
  next h a _ := match h, a with
    | .home, true => .rest
    | .home, false => .far
    | .far, _ => .far
    | .rest, _ => .rest
  pay h _ _ := match h with
    | .far => C
    | _ => 0
  nn _ _ _ := zero_le_one
  one _ _ := by simp

lemma fork_way {C : ℝ} {N n h} (hh : Way (fork C) (fun _ _ => true) N .home n h) : h = .home ∨ h = .rest := by
  induction hh with
  | start => exact .inl rfl
  | next hm ha _ ih => subst ha; rcases ih with rfl | rfl <;> exact .inr rfl

/-- **Asked where the agent goes only, it isn't enough.** `Φ = n` is a first critic no act beats in either world, the piece takes all of it off. On the own way it fits without error, all acts, both worlds. If far off pays nothing it fits everywhere; if it pays `1`, the agent has nothing and could have `N`. -/
theorem seen_not_enough : ∃ (π : ℕ → Place → Bool) (U : ℕ → ℝ), (∀ C : ℝ, C ≤ 1 → Top (fork C) (fun n _ => n) ∧ ∀ N n h a, Way (fork C) π N .home (n + 1) h → price (fork C) (fun n _ => n) n h a = drop (fork C) (fun n _ => U n) n h a) ∧
    Fits (fork 0) (fun n _ => n) (fun n _ => U n) 1 π ∧ ∀ N, earn (fork 1) π N .home = 0 ∧ earn (fork 1) (fun _ _ => false) (N + 1) .home = N := by
  have rest : ∀ C N, earn (fork C) (fun _ _ => true) N .rest = 0 := fun C N => by
    induction N with
    | zero => rfl
    | succ N ih => simp only [earn, univ_unique, sum_singleton]; exact (congrArg (fun z : ℝ => 1 * (0 + z)) ih).trans (by simp)
  have far : ∀ N, earn (fork 1) (fun _ _ => false) N .far = N := fun N => by
    induction N with
    | zero => simp [earn]
    | succ N ih => simp only [earn, univ_unique, sum_singleton]; exact (congrArg (fun z : ℝ => 1 * (1 + z)) ih).trans (by push_cast; ring)
  refine ⟨fun _ _ => true, fun n => n, fun C hC => ⟨⟨fun _ => by simp, fun n h a => ?_⟩, fun N n h a hh => ?_⟩, ⟨fun _ => by simp, fun n h a => ?_, fun n h => ?_⟩, fun N => ⟨?_, ?_⟩⟩
  · cases h <;> simp [price, fork] <;> linarith
  · rcases fork_way hh with rfl | rfl <;> simp [price, drop, fork]
  · cases h <;> simp [price, drop, fork]
  · cases h <;> simp [price, drop, fork]
  · cases N with
    | zero => rfl
    | succ N => simp only [earn, univ_unique, sum_singleton]; exact (congrArg (fun z : ℝ => 1 * (0 + z)) (rest 1 N)).trans (by simp)
  · simp only [earn, univ_unique, sum_singleton]; exact (congrArg (fun z : ℝ => 1 * (0 + z)) (far N)).trans (by simp)

/-- One act ends it for `1`, the other costs `δ` and leaves all as it is. -/
noncomputable def linger (δ : ℝ) : Life Bool Bool Unit where
  p _ _ _ := 1
  next h a _ := h && a
  pay h a _ := if h then (if a then -δ else -1) else 0
  nn _ _ _ := zero_le_one
  one _ _ := by simp

/-- **Close to the best value isn't enough.** The critic is right to the part `δ` everywhere and lingering is best by it, or as good. Each act costs `δ`, and `1` would have ended it. -/
theorem close_not_enough {δ : ℝ} (h1 : δ ≤ 1) : ∃ V : ℕ → Bool → ℝ, (∀ n h, V n h = (1 - δ) * best (linger δ) n h) ∧
    (∀ n h a, price (linger δ) V n h true ≤ price (linger δ) V n h a) ∧ ∀ N, earn (linger δ) (fun _ _ => true) N true = -(N * δ) ∧ -1 ≤ best (linger δ) N true := by
  have gone : ∀ n, best (linger δ) n false = 0 := fun n => by
    induction n with
    | zero => rfl
    | succ n ih => simp [best, linger] at ih ⊢; simp [ih]
  have most : ∀ n, -1 ≤ best (linger δ) n true := fun n => by
    cases n with
    | zero => simp [best]
    | succ n =>
      rw [best]
      refine le_trans ?_ (le_sup' _ (mem_univ false))
      have := gone n
      simp [linger] at this ⊢; simp [this]
  refine ⟨_, fun _ _ => rfl, fun n h a => ?_, fun N => ⟨?_, most N⟩⟩
  · have o := gone n
    have m := most n
    cases h <;> cases a <;> simp [price, linger] at o m ⊢
    rw [o]; nlinarith
  · induction N with
    | zero => simp [earn]
    | succ N ih => simp [earn, linger] at ih ⊢; rw [ih]; ring
end Fork

/-! ### Which records may be merged -/

section Merge
variable [Fintype A] [Nonempty A] {m : H → M}

/-- **A critic that reads a memory** and that no act beats stands above the best there is at one record by what it is less there than at another with the same memory. -/
theorem spread (hΨ : Top L Ψ) (hm : ∀ n h h', m h = m h' → Ψ n h = Ψ n h') {n h h'} (h1 : m h = m h') : best L n h' - best L n h ≤ Ψ n h - best L n h := by
  rw [hm n h h' h1]; linarith [best_le hΨ n h']

/-- **So the ladder stops.** Pieces that read a memory and fit up to `κ` can go on only while `(1 - 1/κ)^k` of the way is more than the best values of two merged records differ by. -/
theorem ladder_stops {U : ℕ → ℕ → H → ℝ} {π : ℕ → ℕ → H → A} (hκ : 1 ≤ κ) (hΦ : Top L Φ) (hf : ∀ k, Fits L (after Φ U k) (U k) κ (π k)) (h0 : ∀ n h h', m h = m h' → Φ n h = Φ n h') (hm : ∀ k n h h', m h = m h' → U k n h = U k n h') {h h'} (h1 : m h = m h') (k n : ℕ) :
    best L n h' - best L n h ≤ (1 - 1 / κ) ^ k * (Φ n h - best L n h) := by
  have a3 := (ladder hκ hΦ hf k n h').1
  rw [after_eq, h0 n h' h h1.symm, sum_congr rfl fun i _ => hm i n h' h h1.symm, ← after_eq] at a3
  linarith [(ladder hκ hΦ hf k n h).2.1]

/-- If they fit for good, the best value reads the memory as well. -/
theorem ladder_reads {U : ℕ → ℕ → H → ℝ} {π : ℕ → ℕ → H → A} (hκ : 1 ≤ κ) (hΦ : Top L Φ) (hf : ∀ k, Fits L (after Φ U k) (U k) κ (π k)) (h0 : ∀ n h h', m h = m h' → Φ n h = Φ n h') (hm : ∀ k n h h', m h = m h' → U k n h = U k n h') {h h'} (h1 : m h = m h') (n : ℕ) :
    best L n h = best L n h' := by
  have q1 : 1 - 1 / κ < 1 := sub_lt_self _ (by positivity)
  have one : ∀ h h', m h = m h' → best L n h' ≤ best L n h := fun h h' h1 => by
    refine le_of_forall_pos_le_add fun δ hδ => ?_
    have hc := best_le hΦ n h
    obtain ⟨k, hk⟩ := exists_pow_lt_of_lt_one (div_pos hδ (by linarith : 0 < Φ n h - best L n h + 1)) q1
    rw [lt_div_iff₀ (by linarith)] at hk
    linarith [ladder_stops hκ hΦ hf h0 hm h1 k n, pow_nonneg (sub_nonneg.2 ((div_le_one (by linarith)).2 hκ) : 0 ≤ 1 - 1 / κ) k]
  exact le_antisymm (one h' h h1.symm) (one h h' h1)

/-- What an act is worth if all goes best after it. -/
noncomputable def worth (L : Life H A O) (n : ℕ) (h : H) (a : A) : ℝ := ∑ o, L.p h a o * (L.pay h a o + best L n (L.next h a o))

lemma worth_best (n h) : ∃ a, best L (n + 1) h = worth L n h a ∧ ∀ b, worth L n h b ≤ worth L n h a := by
  obtain ⟨a, -, ha⟩ := exists_mem_eq_sup' (univ_nonempty (α := A)) (worth L n h)
  have : best L (n + 1) h = worth L n h a := by rw [best]; exact ha
  exact ⟨a, this, fun b => by rw [← this, best]; exact le_sup' (worth L n h) (mem_univ b)⟩

/-- **Acting as is best at another record** `h'`. What counts is by how much more the acts differ among each other here than there: `ε` times the act's own price by the critic `Φ`, and `e`. -/
theorem merged (h0 : ∀ h, Φ 0 h = 0) (hm : ∀ n h, Way L π N h₀ (n + 1) h → ∃ h', (∀ b, worth L n h' b ≤ worth L n h' (π n h)) ∧
      ∀ b, worth L n h b - worth L n h (π n h) ≤ worth L n h' b - worth L n h' (π n h) + (ε * price L Φ n h (π n h) + e n h)) :
    (1 - ε) * (best L N h₀ - earn L π N h₀) ≤ ε * (Φ N h₀ - best L N h₀) + toll L π e N h₀ := by
  have h1 := toll_le (L := L) (π := π) (N := N) (h₀ := h₀) (e := fun n h => price L (best L) n h (π n h)) (e' := fun n h => ε * price L Φ n h (π n h) + e n h) (fun n h hh => by
    obtain ⟨h', a1, a2⟩ := hm n h hh
    obtain ⟨b, hb, -⟩ := worth_best (L := L) n h
    have : price L (best L) n h (π n h) = worth L n h b - worth L n h (π n h) := by rw [price, hb]; rfl
    linarith [a1 b, a2 b]) N h₀ .start
  rw [toll_price (fun _ => rfl), toll_add, toll_mul ε (e := fun n h => price L Φ n h (π n h)), toll_price h0] at h1
  linarith

/-- **When a memory is enough**: if that holds for any two records it merges, there is an agent that reads the memory and the acts left. -/
theorem memory_enough (h0 : ∀ h, Φ 0 h = 0) (hm : ∀ n h h' a, Met L (fun _ _ _ => True) N h₀ (n + 1) h → Met L (fun _ _ _ => True) N h₀ (n + 1) h' → m h = m h' → (∀ b, worth L n h' b ≤ worth L n h' a) →
      ∀ b, worth L n h b - worth L n h a ≤ worth L n h' b - worth L n h' a + (ε * price L Φ n h a + e n h)) :
    ∃ act : ℕ → M → A, (1 - ε) * (best L N h₀ - earn L (fun n h => act n (m h)) N h₀) ≤ ε * (Φ N h₀ - best L N h₀) + toll L (fun n h => act n (m h)) e N h₀ := by
  classical
  have ex : ∀ n μ, ∃ a, ∀ h, Met L (fun _ _ _ => True) N h₀ (n + 1) h → m h = μ → ∃ h', Met L (fun _ _ _ => True) N h₀ (n + 1) h' ∧ m h' = μ ∧ ∀ b, worth L n h' b ≤ worth L n h' a := fun n μ => by
    by_cases hc : ∃ h', Met L (fun _ _ _ => True) N h₀ (n + 1) h' ∧ m h' = μ
    · obtain ⟨h', a1, a2⟩ := hc
      obtain ⟨a, -, ha⟩ := worth_best (L := L) n h'
      exact ⟨a, fun _ _ _ => ⟨h', a1, a2, ha⟩⟩
    · exact ⟨Classical.arbitrary A, fun h a1 a2 => absurd ⟨h, a1, a2⟩ hc⟩
  choose act hact using ex
  refine ⟨act, merged h0 fun n h hh => ?_⟩
  have all : ∀ n h, Way L (fun n h => act n (m h)) N h₀ n h → Met L (fun _ _ _ => True) N h₀ n h := fun n h hh => by
    induction hh with
    | start => exact .start
    | next _ _ hp ih => exact ih.next trivial hp
  obtain ⟨h', a1, a2, a3⟩ := hact n (m h) h (all _ _ hh) rfl
  exact ⟨h', a3, hm n h h' _ (all _ _ hh) a1 a2.symm a3⟩
end Merge

/-! ### Worlds, odds and nats -/

section Worlds
open UntilWrong (Step World tot tot_nil tot_cons)
open PriceOfNats
open NoChance (Body ask doors loss Falling)
variable {X Θ : Type*} [Fintype Θ]

/-- What is left of a record: one state, one write. -/
def keep (upd : M → Step X A → M) (m₀ : M) : List (Step X A) → M
  | [] => m₀
  | s :: R => upd (keep upd m₀ R) s

/-- **Odds wrong by a factor cost the factor, once.** `F` is what is lost in a world. Who is within `κ` of `σ` by the odds `ρ'` is within `κ a b` by the true ones, however long the life. -/
theorem rough_odds {w : Θ → World X A O} {ρ ρ' : Θ → ℝ} {F : Θ → List (Step X A) → ℝ} {π σ : List (Step X A) → X → A} {x₀ : X} {N : ℕ} {a b κ : ℝ} (hF : ∀ θ R, 0 ≤ F θ R) (ha : 0 ≤ a) (hκ : 0 ≤ κ) (h1 : ∀ θ, ρ θ ≤ a * ρ' θ) (h2 : ∀ θ, ρ' θ ≤ b * ρ θ)
    (h : bar w ρ' π x₀ F N ≤ κ * bar w ρ' σ x₀ F N) : bar w ρ π x₀ F N ≤ κ * (a * b) * bar w ρ σ x₀ F N := by
  have pos : ∀ (τ : List (Step X A) → X → A) θ n R x, 0 ≤ (w θ).mean τ (F θ) n R x := fun τ θ n => by
    induction n with
    | zero => exact fun R _ => hF θ R
    | succ n ih => exact fun R x => sum_nonneg fun o _ => mul_nonneg ((w θ).pos _ _ _) (ih _ _)
  have move : ∀ (ρ ρ' : Θ → ℝ) (a : ℝ) (τ : List (Step X A) → X → A), (∀ θ, ρ θ ≤ a * ρ' θ) → bar w ρ τ x₀ F N ≤ a * bar w ρ' τ x₀ F N := fun ρ ρ' a τ h => by
    simp only [bar, mul_sum, ← mul_assoc]
    exact sum_le_sum fun θ _ => mul_le_mul_of_nonneg_right (h θ) (pos τ θ N [] x₀)
  have a1 := move ρ ρ' a π h1
  have a2 := mul_le_mul_of_nonneg_left (move ρ' ρ b σ h2) (mul_nonneg ha hκ)
  have a3 := mul_le_mul_of_nonneg_left h ha
  linarith

/-- The same for the Bayes-adaptive problem: an agent that reads the acts left, a memory and the place, against any agent. -/
theorem memory_bayes [Fintype A] [Nonempty A] {w : Θ → World X A O} {ρ : Θ → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {upd : M → Step X A → M} {m₀ : M} {Φ : ℕ → List (Step X A) × X → ℝ} {ε : ℝ} {N : ℕ} {x₀ : X} (h0 : ∀ h, Φ 0 h = 0) (hε : ε ≤ 1)
    (hm : ∀ n R R' x a, Met (bayes w ρ hρ hρ1) (fun _ _ _ => True) N ([], x₀) (n + 1) (R, x) → Met (bayes w ρ hρ hρ1) (fun _ _ _ => True) N ([], x₀) (n + 1) (R', x) → keep upd m₀ R = keep upd m₀ R' → (∀ b, worth (bayes w ρ hρ hρ1) n (R', x) b ≤ worth (bayes w ρ hρ hρ1) n (R', x) a) →
      ∀ b, worth (bayes w ρ hρ hρ1) n (R, x) b - worth (bayes w ρ hρ hρ1) n (R, x) a ≤ worth (bayes w ρ hρ hρ1) n (R', x) b - worth (bayes w ρ hρ hρ1) n (R', x) a + ε * price (bayes w ρ hρ hρ1) Φ n (R, x) a) :
    ∃ act : ℕ → M → X → A, ∀ σ : List (Step X A) → X → A,
      (1 - ε) * (paid w ρ σ x₀ N - paid w ρ (fun R x => act (N - R.length - 1) (keep upd m₀ R) x) x₀ N) ≤ ε * (Φ N ([], x₀) - best (bayes w ρ hρ hρ1) N ([], x₀)) := by
  obtain ⟨act, h⟩ := memory_enough (L := bayes w ρ hρ hρ1) (m := fun h => (keep upd m₀ h.1, h.2)) (e := fun _ _ => 0) (ε := ε) h0 (fun n h h' a a1 a2 a3 a4 b => by
    obtain ⟨R, x⟩ := h
    obtain ⟨R', x'⟩ := h'
    obtain ⟨a5, rfl⟩ := Prod.mk.inj a3
    simpa using hm n R R' x a a1 a2 a5 a4 b)
  refine ⟨fun n μ x => act n (μ, x), fun σ => ?_⟩
  rw [paid_eq hρ hρ1 x₀ (σ := fun _ h => σ h.1 h.2) fun _ _ _ _ => rfl, paid_eq hρ hρ1 x₀ (σ := fun n h => act n (keep upd m₀ h.1, h.2)) fun n R x hn => by rw [show N - R.length - 1 = n by omega]]
  have h2 := earn_best (L := bayes w ρ hρ hρ1) (π := fun _ h => σ h.1 h.2) N ([], x₀)
  have h3 : ∀ π, toll (bayes w ρ hρ hρ1) π (fun _ _ => 0) N ([], x₀) = 0 := fun π => by simpa using toll_mul (L := bayes w ρ hρ hρ1) (π := π) (e := fun _ _ => 0) 0 N ([], x₀)
  rw [h3, add_zero] at h
  exact (mul_le_mul_of_nonneg_left (sub_le_sub_right h2 _) (by linarith)).trans h

/-! #### Bits that change nothing -/

/-- `n + 1` hidden bits, one shown after each act, whatever the act. An act pays `1` if it names the first. -/
def bits (n : ℕ) (z : Fin (n + 1) → Bool) : Body (ℕ × Bool) Bool where
  pay _ a := if a = z 0 then 1 else 0
  next x _ := (x.1 + 1, if h : x.1 < n + 1 then z ⟨x.1, h⟩ else false)

lemma bits_pay (n z x a) : (bits n z).pay x a = if a = z 0 then 1 else 0 := rfl
lemma bits_next (n z x a) : (bits n z).next x a = (x.1 + 1, if h : x.1 < n + 1 then z ⟨x.1, h⟩ else false) := rfl
lemma life_rec (w : Body X A) (π : List (Step X A) → X → A) (x₀ : X) (n : ℕ) : (w.life π x₀ (n + 1)).1 = w.step (w.life π x₀ n).2 (π (w.life π x₀ n).1 (w.life π x₀ n).2) :: (w.life π x₀ n).1 := rfl
lemma life_at (w : Body X A) (π : List (Step X A) → X → A) (x₀ : X) (n : ℕ) : (w.life π x₀ (n + 1)).2 = w.next (w.life π x₀ n).2 (π (w.life π x₀ n).1 (w.life π x₀ n).2) := rfl

/-- Keep the first bit seen. -/
def first : Option Bool → Step (ℕ × Bool) Bool → Option Bool
  | none, s => some s.y.2
  | some b, _ => some b

def namer (R : List (Step (ℕ × Bool) Bool)) (_ : ℕ × Bool) : Bool := (keep first none R).getD true

lemma namer_earns (n z) : ∀ N, keep first none ((bits n z).life namer (0, false) (N + 1)).1 = some (z 0) ∧ (bits n z).earns namer (0, false) (N + 1) = N + if true = z 0 then 1 else 0
  | 0 => by simp [Body.life, Body.earns, keep, first, Body.step, bits, namer]
  | N + 1 => by
    obtain ⟨h1, h2⟩ := namer_earns n z N
    unfold Body.earns at h2 ⊢
    rw [life_rec]
    refine ⟨by simp only [keep, h1, first], ?_⟩
    rw [tot_cons, h2, show namer ((bits n z).life namer (0, false) (N + 1)).1 ((bits n z).life namer (0, false) (N + 1)).2 = z 0 by rw [namer, h1]; rfl, Body.step, bits_pay, ite_eq_left rfl]; push_cast; ring

lemma bits_most (n z) (σ : List (Step (ℕ × Bool) Bool) → ℕ × Bool → Bool) : ∀ N, (bits n z).earns σ (0, false) (N + 1) ≤ N + if σ [] (0, false) = z 0 then 1 else 0
  | 0 => by simp [Body.life, Body.earns, Body.step, bits]
  | N + 1 => by
    have h := bits_most n z σ N
    unfold Body.earns at h ⊢
    rw [Body.life]
    simp only [tot_cons, Body.step]
    have : (bits n z).pay ((bits n z).life σ (0, false) (N + 1)).2 (σ ((bits n z).life σ (0, false) (N + 1)).1 ((bits n z).life σ (0, false) (N + 1)).2) ≤ 1 := by simp only [bits]; split_ifs <;> norm_num
    push_cast; linarith

lemma half (n : ℕ) (a : Bool) : ∑ z : Fin (n + 1) → Bool, even (Fin (n + 1) → Bool) z * (if a = z 0 then (1 : ℝ) else 0) = 1 / 2 := by
  have h1 : ∑ z : Fin (n + 1) → Bool, (if a = z 0 then (1 : ℝ) else 0) = ∑ z : Fin (n + 1) → Bool, (if a = !z 0 then (1 : ℝ) else 0) :=
    ((Equiv.piCongrRight fun _ : Fin (n + 1) => (Function.Involutive.toPerm not Bool.not_not)).sum_comp fun z => if a = z 0 then (1 : ℝ) else 0).symm
  have h2 : ∑ z : Fin (n + 1) → Bool, (if a = z 0 then (1 : ℝ) else 0) + ∑ z : Fin (n + 1) → Bool, (if a = !z 0 then (1 : ℝ) else 0) = Fintype.card (Fin (n + 1) → Bool) := by
    rw [← sum_add_distrib, Fintype.card_eq_sum_ones, Nat.cast_sum]
    exact sum_congr rfl fun z _ => by cases a <;> cases z 0 <;> simp
  have h3 : (0 : ℝ) < Fintype.card (Fin (n + 1) → Bool) := by exact_mod_cast Fintype.card_pos
  rw [← h1] at h2
  unfold even
  rw [← mul_sum, show ∑ z : Fin (n + 1) → Bool, (if a = z 0 then (1 : ℝ) else 0) = Fintype.card (Fin (n + 1) → Bool) / 2 by linarith]
  field_simp

lemma still_paid {b : Θ → Body X A} {ρ : Θ → ℝ} (π : List (Step X A) → X → A) (x₀ : X) (N : ℕ) : paid (still b) ρ π x₀ N = ∑ θ, ρ θ * (b θ).earns π x₀ N :=
  sum_congr rfl fun θ _ => by
    have h := still_life (b := b) π x₀ θ (tot fun s => s.r) N 0
    simp only [Nat.zero_add] at h
    exact congrArg _ h

lemma bits_open (n z) (π : List (Step (ℕ × Bool) Bool) → ℕ × Bool → Bool) : ∀ k, ((bits n z).life π (0, false) k).2.1 = k ∧ z ∈ opens (bits n) ((bits n z).life π (0, false) k).1 ∧
    ∀ z' ∈ opens (bits n) ((bits n z).life π (0, false) k).1, ∀ i : Fin (n + 1), (i : ℕ) < k → z' i = z i
  | 0 => by simp [Body.life, opens]
  | k + 1 => by
    obtain ⟨h1, h2, h3⟩ := bits_open n z π k
    rw [life_rec, life_at]
    refine ⟨by rw [bits_next, h1], (opens_cons _ _ _).2 ⟨h2, rfl⟩, fun z' hz i hi => ?_⟩
    obtain ⟨a1, a2⟩ := (opens_cons _ _ _).1 hz
    rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hc | hc
    · exact h3 z' a1 i hc
    · have a3 := congrArg (fun s => s.y.2) a2
      have hk : k < n + 1 := hc ▸ i.2
      simp only [Body.step, bits_next, h1, hk, dite_true] at a3
      rw [show i = ⟨k, hk⟩ from Fin.ext hc]; exact a3

/-- **The posterior needs far more than the loss.** Keeping the first bit seen earns the most there is. Any memory from which the posterior after `n + 1` acts can be read has `2 ^ (n + 1)` values. -/
theorem posterior_needs_more (n : ℕ) : (∀ N, paid (still (bits n)) (even _) namer (0, false) (N + 1) = N + 1 / 2 ∧ ∀ σ, paid (still (bits n)) (even _) σ (0, false) (N + 1) ≤ N + 1 / 2) ∧
    ∀ (π : List (Step (ℕ × Bool) Bool) → ℕ × Bool → Bool) (M : Type) [Fintype M] (g : List (Step (ℕ × Bool) Bool) → M),
      (∀ z z', g ((bits n z).life π (0, false) (n + 1)).1 = g ((bits n z').life π (0, false) (n + 1)).1 → post (still (bits n)) (even _) ((bits n z).life π (0, false) (n + 1)).1 = post (still (bits n)) (even _) ((bits n z').life π (0, false) (n + 1)).1) → 2 ^ (n + 1) ≤ Fintype.card M := by
  classical
  have sum : ∀ (N : ℕ) (a : Bool), ∑ z : Fin (n + 1) → Bool, even (Fin (n + 1) → Bool) z * (N + if a = z 0 then (1 : ℝ) else 0) = N + 1 / 2 := fun N a => by
    simp only [mul_add, sum_add_distrib]; rw [half, ← sum_mul, PriceOfNats.even_sum, one_mul]
  refine ⟨fun N => ⟨?_, fun σ => ?_⟩, fun π M _ g h => ?_⟩
  · rw [still_paid, ← sum N true]; exact sum_congr rfl fun z _ => by rw [(namer_earns n z N).2]
  · rw [still_paid, ← sum N (σ [] (0, false))]; exact sum_le_sum fun z _ => mul_le_mul_of_nonneg_left (bits_most n z σ N) (even_nonneg z)
  · have inj : Function.Injective fun z => g ((bits n z).life π (0, false) (n + 1)).1 := fun z z' hz => by
      have h1 := congrFun (h z z' hz) z
      obtain ⟨-, a1, -⟩ := bits_open n z π (n + 1)
      obtain ⟨-, -, a2⟩ := bits_open n z' π (n + 1)
      by_contra hc
      have h2 : z ∉ opens (bits n) ((bits n z').life π (0, false) (n + 1)).1 := fun h2 => hc (funext fun i => a2 z h2 i i.2)
      rw [post_even, post_even, ite_eq_left a1, ite_eq_right h2] at h1
      have h3 : (0 : ℝ) < #(opens (bits n) ((bits n z).life π (0, false) (n + 1)).1) := Nat.cast_pos.2 (card_pos.2 ⟨z, a1⟩)
      exact (inv_pos.2 h3).ne' h1
    simpa using Fintype.card_le_of_injective _ inj

/-! #### Close in nats, dear to merge -/

inductive Spot | start | saw (b : Bool) | gate

/-- A flag is shown, always in the bad world (`true`), with chance `q` in the good one. It is gone when one comes to the gate. There `false` costs `1`, `true` costs `B` in the bad world and nothing in the good one. -/
noncomputable def flag (q B : ℝ) (h0 : 0 ≤ q) (h1 : q ≤ 1) (θ : Bool) : World Spot Bool Bool where
  p x _ o := match x with
    | .start => if θ then (if o then 1 else 0) else (if o then q else 1 - q)
    | _ => if o then 1 else 0
  pay x a _ := match x with
    | .gate => if a then (if θ then -B else 0) else -1
    | _ => 0
  next x _ o := match x with
    | .start => .saw o
    | _ => .gate
  pos x _ o := by cases x <;> cases θ <;> cases o <;> simp <;> linarith
  one x _ := by cases x <;> cases θ <;> simp

/-- What has been lived when the gate is reached and the flag was `b`. -/
def lived (π : List (Step Spot Bool) → Spot → Bool) (b : Bool) : List (Step Spot Bool) :=
  let s : Step Spot Bool := ⟨.start, π [] .start, 0, .saw b⟩
  [⟨.saw b, π [s] (.saw b), 0, .gate⟩, s]

/-- Bad with chance `q ^ 2`. -/
def rare (q : ℝ) (θ : Bool) : ℝ := if θ then q ^ 2 else 1 - q ^ 2

lemma flag_paid {q B : ℝ} (h0 : 0 ≤ q) (h1 : q ≤ 1) (π) : paid (flag q B h0 h1) (rare q) π .start 3 =
    q ^ 2 * (if π (lived π true) .gate then -B else -1) + (1 - q ^ 2) * (q * (if π (lived π true) .gate then 0 else -1) + (1 - q) * (if π (lived π false) .gate then 0 else -1)) := by
  cases h1 : π (lived π true) .gate <;> cases h2 : π (lived π false) .gate <;> simp only [lived] at h1 h2 <;>
    simp [paid, bar, rare, World.mean, flag, World.step, lived, tot, h1, h2]

/-- **Close in nats, dear to merge.** All there is to know is at most `η` nats. Who acts alike at the gate whatever the flag was pays `1`, however well; who keeps the flag at most `η`. -/
theorem close_in_nats_dear {η : ℝ} (hη : 0 < η) : ∃ (w : Bool → World Spot Bool Bool) (ρ : Bool → ℝ), (∀ θ, 0 ≤ ρ θ) ∧ ∑ θ, ρ θ = 1 ∧ unknown w ρ [] ≤ η ∧
    (∀ π, π (lived π true) .gate = π (lived π false) .gate → paid w ρ π .start 3 = -1) ∧ ∃ π, -η ≤ paid w ρ π .start 3 := by
  have c : Filter.Tendsto (fun q : ℝ => Real.negMulLog (q ^ 2) + Real.negMulLog (1 - q ^ 2)) (nhds 0) (nhds 0) := by
    have : Continuous fun q : ℝ => Real.negMulLog (q ^ 2) + Real.negMulLog (1 - q ^ 2) := by
      have := Real.continuous_negMulLog; fun_prop
    simpa using this.tendsto 0
  obtain ⟨r, hr, hc⟩ := Metric.eventually_nhds_iff.1 (c.eventually (gt_mem_nhds hη))
  set q := min (r / 2) (min 1 (η / 2)) with hq
  have q0 : 0 < q := by positivity
  have q1 : q ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
  have q2 : q ≤ η / 2 := (min_le_right _ _).trans (min_le_right _ _)
  have q3 : q ≤ r / 2 := min_le_left _ _
  have sum : ∑ θ, rare q θ = 1 := by simp [rare]
  refine ⟨flag q (1 / q ^ 2) q0.le q1, rare q, fun θ => ?_, sum, ?_, fun π h => ?_, fun R x => !(R.any fun s => match s.y with | .saw b => b | _ => false), ?_⟩
  · cases θ
    · simp only [rare, Bool.false_eq_true, ite_false]; nlinarith
    · simp only [rare, ite_true]; positivity
  · rw [unknown_nil sum]
    have := hc (y := q) (by rw [Real.dist_eq, sub_zero, abs_of_pos q0]; linarith)
    simpa [rare] using this.le
  · rw [flag_paid, h]
    have : q ^ 2 * -(1 / q ^ 2) = -1 := by field_simp
    split_ifs
    · rw [this]; ring
    · ring
  · rw [flag_paid]
    simp [lived]
    nlinarith [mul_nonneg q0.le q0.le, mul_nonneg (mul_nonneg q0.le q0.le) q0.le]

/-! ### Doors: the memory holds one door -/

section Doors
variable [DecidableEq Θ] [Nonempty Θ] {D : ℝ}

abbrev Doing (Θ : Type*) := Step (Option Unit) (Θ ⊕ Empty)

/-- The write: on to the next door if this one was wrong. -/
def onward (i : Fin (Fintype.card Θ)) (s : Doing Θ) : Fin (Fintype.card Θ) := if h : s.y = none ∧ (i : ℕ) + 1 < Fintype.card Θ then ⟨i + 1, h.2⟩ else i

/-- Open the door in memory. -/
def opener (e : Θ ≃ Fin (Fintype.card Θ)) (R : List (Doing Θ)) (_ : Option Unit) : Θ ⊕ Empty := .inl (e.symm (keep onward ⟨0, Fintype.card_pos⟩ R))

lemma opener_life (hD : 0 ≤ D) (e : Θ ≃ Fin (Fintype.card Θ)) (θ : Θ) : ∀ n, let z := (plain Θ D θ).life (opener e) (some ()) n
    let i := keep (onward (Θ := Θ)) ⟨0, Fintype.card_pos⟩ z.1
    i ≤ e θ ∧ (if z.2 = none then D else 0) ≤ tot Step.r z.1 + D * (i : ℕ)
  | 0 => by simp [Body.life, keep]
  | n + 1 => by
    obtain ⟨h1, h2⟩ := opener_life hD e θ n
    rw [Body.life]
    set z := (plain Θ D θ).life (opener e) (some ()) n
    set i := keep (onward (Θ := Θ)) ⟨0, Fintype.card_pos⟩ z.1 with hi
    have hact : opener e z.1 z.2 = .inl (e.symm i) := rfl
    simp only [keep, ← hi, hact, tot_cons]
    rcases hx : z.2 with _ | u
    · rw [hx, ite_eq_left rfl] at h2
      simp only [Body.step, ask, onward]
      simp only [reduceCtorEq, false_and, dite_false, ite_false]
      exact ⟨h1, by linarith⟩
    · rw [hx, ite_eq_right (by simp)] at h2
      by_cases hc : e.symm i = θ
      · simp only [Body.step, ask, onward, hc, ite_true, reduceCtorEq, false_and, dite_false, ite_false]
        exact ⟨h1, by linarith⟩
      · have hlt : i < e θ := lt_of_le_of_ne h1 fun h => hc (by rw [h, e.symm_apply_apply])
        have h3 : (i : ℕ) + 1 < Fintype.card Θ := lt_of_le_of_lt (Nat.succ_le_of_lt hlt) (e θ).2
        simp only [Body.step, ask, onward, hc, ite_true, ite_false, true_and, h3, dite_true]
        refine ⟨Nat.succ_le_of_lt hlt, ?_⟩
        push_cast; linarith

lemma door_pay (hD : 0 ≤ D) (θ : Θ) (π) : ∀ n, (plain Θ D θ).earns π (some ()) n ≤ 0
  | 0 => by simp [Body.earns, Body.life]
  | n + 1 => by
    have h := door_pay hD θ π n
    unfold Body.earns at h ⊢
    rw [Body.life]
    simp only [tot_cons, Body.step]
    have : ∀ x a, (plain Θ D θ).pay x a ≤ 0 := fun x a => by rcases x with _ | x <;> rcases a with a | a <;> simp [ask, hD]
    linarith [this ((plain Θ D θ).life π (some ()) n).2 (π ((plain Θ D θ).life π (some ()) n).1 ((plain Θ D θ).life π (some ()) n).2)]

lemma told_door (hD : 0 ≤ D) (θ : Θ) : ∀ n, ((plain Θ D θ).life (NoChance.told (doors hD hD) θ) (some ()) n).2 = some () ∧ (plain Θ D θ).earns (NoChance.told (doors hD hD) θ) (some ()) n = 0
  | 0 => by simp [Body.earns, Body.life]
  | n + 1 => by
    obtain ⟨h1, h2⟩ := told_door hD θ n
    unfold Body.earns at h2 ⊢
    rw [Body.life]
    simp only [tot_cons, h1, h2]
    simp [Body.step, NoChance.told, doors, ask]

lemma opener_loses (hD : 0 ≤ D) (e : Θ ≃ Fin (Fintype.card Θ)) (θ : Θ) (N : ℕ) : loss (plain Θ D) (doors hD hD) (opener e) (some ()) N θ ≤ D * (e θ : ℕ) := by
  obtain ⟨h1, h2⟩ := opener_life hD e θ N
  rw [loss, (told_door hD θ N).2, Body.earns]
  have h3 : D * (((keep (onward (Θ := Θ)) ⟨0, Fintype.card_pos⟩ ((plain Θ D θ).life (opener e) (some ()) N).1 : Fin (Fintype.card Θ)) : ℕ) : ℝ) ≤ D * (e θ : ℕ) := mul_le_mul_of_nonneg_left (by exact_mod_cast h1) hD
  have h4 : (0 : ℝ) ≤ if ((plain Θ D θ).life (opener e) (some ()) N).2 = none then D else 0 := by split_ifs <;> simp [hD]
  linarith

/-- **A memory of one door**, the next one if it was wrong, in an order falling by the odds `ρ'`, which are right to the factors `a` and `b`. -/
theorem one_door (hD : 0 ≤ D) {ρ ρ' : Θ → ℝ} {a b : ℝ} (hρ' : ∀ θ, 0 ≤ ρ' θ) (hρ1 : ∑ θ, ρ' θ = 1) {e : Θ ≃ Fin (Fintype.card Θ)} (he : Falling ρ' e) (ha : 0 ≤ a) (h1 : ∀ θ, ρ θ ≤ a * ρ' θ) (h2 : ∀ θ, ρ' θ ≤ b * ρ θ)
    {N : ℕ} (hN : 2 * Fintype.card Θ ≤ N) (σ : List (Doing Θ) → Option Unit → Θ ⊕ Empty) :
    ∑ θ, ρ θ * loss (plain Θ D) (doors hD hD) (opener e) (some ()) N θ ≤ a * b * ∑ θ, ρ θ * loss (plain Θ D) (doors hD hD) σ (some ()) N θ + a * D := by
  have pos : ∀ τ θ, 0 ≤ loss (plain Θ D) (doors hD hD) τ (some ()) N θ := fun τ θ => by rw [loss, (told_door hD θ N).2]; linarith [door_pay hD θ τ N]
  have h := NoChance.everyone_loses (Ω := Unit) (μ := fun _ => 1) (fun _ => zero_le_one) (by simp) (π := fun _ => σ) hD le_rfl
    (fun _ => NoChance.ask_dear (b₀ := ()) (tell := fun (k : Empty) (_ : Θ) => k.elim) (m := 1) hD hD hD le_rfl le_rfl (by simp) (fun k => k.elim) (some ()) σ) (NoChance.ask_true hD hD) (NoChance.ask_spread hD hD) hN hρ' hρ1 he
  simp only [univ_unique, sum_singleton, one_mul, Nat.cast_one, sub_self, sub_zero] at h
  calc ∑ θ, ρ θ * loss (plain Θ D) (doors hD hD) (opener e) (some ()) N θ
      ≤ ∑ θ, a * ρ' θ * (D * (e θ : ℕ)) := sum_le_sum fun θ _ => mul_le_mul (h1 θ) (opener_loses hD e θ N) (pos _ θ) (mul_nonneg ha (hρ' θ))
    _ = a * (D * ∑ θ, ρ' θ * (e θ : ℕ)) := by rw [mul_sum, mul_sum]; exact sum_congr rfl fun θ _ => by ring
    _ ≤ a * (∑ θ, ρ' θ * loss (plain Θ D) (doors hD hD) σ (some ()) N θ + D) := mul_le_mul_of_nonneg_left (by linarith) ha
    _ ≤ a * (b * ∑ θ, ρ θ * loss (plain Θ D) (doors hD hD) σ (some ()) N θ + D) := mul_le_mul_of_nonneg_left (add_le_add (by
        rw [mul_sum]; exact sum_le_sum fun θ _ => by rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right (h2 θ) (pos σ θ)) le_rfl) ha
    _ = _ := by ring

/-- **Fewer won't do.** With fewer values of memory than doors some door is never opened. In its world every other act costs `D`, for good. -/
theorem fewer_fail (hD : 0 ≤ D) [Fintype M] (hM : Fintype.card M < Fintype.card Θ) (upd : M → Doing Θ → M) (m₀ : M) (act : M → Option Unit → Θ ⊕ Empty) :
    ∃ θ, ∀ k, D * k ≤ loss (plain Θ D) (doors hD hD) (fun R => act (keep upd m₀ R)) (some ()) (2 * k) θ := by
  obtain ⟨θ, hθ⟩ : ∃ θ, ∀ m, act m (some ()) ≠ .inl θ := by
    by_contra hc
    push Not at hc
    choose g hg using hc
    exact absurd (Fintype.card_le_of_injective g fun θ θ' h => Sum.inl_injective ((hg θ).symm.trans ((congrArg (act · (some ())) h).trans (hg θ')))) (by omega)
  refine ⟨θ, fun k => ?_⟩
  rw [loss, (told_door hD θ _).2]
  suffices h : ((plain Θ D θ).life (fun R => act (keep upd m₀ R)) (some ()) (2 * k)).2 = some () ∧ (plain Θ D θ).earns (fun R => act (keep upd m₀ R)) (some ()) (2 * k) = -(D * k) by rw [h.2]; linarith
  induction k with
  | zero => simp [Body.earns, Body.life]
  | succ k ih =>
    obtain ⟨h1, h2⟩ := ih
    unfold Body.earns at h2 ⊢
    rw [show 2 * (k + 1) = 2 * k + 1 + 1 by ring, life_rec, life_at, life_rec, life_at, h1]
    set z := (plain Θ D θ).life (fun R => act (keep upd m₀ R)) (some ()) (2 * k)
    rcases ha : act (keep upd m₀ z.1) (some ()) with j | j
    · have hj : j ≠ θ := fun h => hθ _ (h ▸ ha)
      simp only [ask, hj, ite_false, Body.step, tot_cons, h2, true_and]; push_cast; ring
    · exact j.elim
end Doors
end Worlds

end LossyMemory
end Bamdp

#print axioms Bamdp.LossyMemory.told
#print axioms Bamdp.LossyMemory.rung_vouched
#print axioms Bamdp.LossyMemory.all_mixed
#print axioms Bamdp.LossyMemory.not_vouched
#print axioms Bamdp.LossyMemory.unseen_high
#print axioms Bamdp.LossyMemory.seen_not_enough
#print axioms Bamdp.LossyMemory.close_not_enough
#print axioms Bamdp.LossyMemory.memory_bayes
#print axioms Bamdp.LossyMemory.ladder_reads
#print axioms Bamdp.LossyMemory.posterior_needs_more
#print axioms Bamdp.LossyMemory.close_in_nats_dear
#print axioms Bamdp.LossyMemory.rough_odds
#print axioms Bamdp.LossyMemory.one_door
#print axioms Bamdp.LossyMemory.fewer_fail
