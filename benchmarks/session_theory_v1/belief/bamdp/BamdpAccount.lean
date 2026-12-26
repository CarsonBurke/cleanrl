import BamdpOneCourse
import BamdpLossyMemory
import BamdpLifeList

/-!
# One account for one agent and one life

A critic `Ψ` over the record, `price Ψ` read by shared keys `φ · w` but for `ζ` (`Reads`), `w` unknown, and an agent that learns `w` by a filter from the draws of its own life (`Memory`; there is one for any world, `memory_exists`). What is it behind the best agent by? No ladder is used. `Life` is throughout the TRUE world with its true chances, not a mean over a prior: `L` knows `w`, `Memory` and what is written in the record don't.

**What one life says of any agent `σ`.**
* `account`: exactly, for any critic and any `w`: `w` along the summed keys of the own life less those of `σ`'s, and what isn't read on either way. Telescoping.
* `Memory.wide`, `wide_met`: **seen, chance and doubt are one length.** The filter's width squared of any `x` is the least of `|x - Σ c φ|² + v Σ c²`, `φ` the keys met, `c` of any sign. The first part is the way from `x` to the keys met, the second the weight put on own draws.
* `life_says`: what the memory at the end says `σ` is paid is off, in the mean, by `√off · (that length for the summed keys of σ)` and `N ζ`. `off = S² + ((Y + ζ)² J + 2 N ζ²) / v`, `J = d log(1 + N B / (d v))` nats, `S` the size of `w`, `Y` the chance in a draw. As chance and `v` go to nought it is `S` times the distance (`UntilWrongLossy.sized`).

**Whoever acts on critic and doubt with the record's own future in view** (`Raised`). **This is no agent on the record: it is told `w`.** `D` looks ahead over the true next record, the memory as it will be written there included, and so over what the world will pay. `review/untilwrong/UntilWrongAccount.Trap`: two doors for good, where every agent on the record loses `N` in one of two worlds and `Raised` loses 4 at most in both. So `one_life`, `sure_life`, `plain_life` say how fast the doubt at the acts of ONE life is used up, and bound the loss of no agent that has only its record. `BamdpHeldPlan` does that, with the memory held still while planning, and a spread for each plan. What stands without it: the part above, `new_keys`, `widths`, `spent`.
* `raised_behind`: behind ANY agent by twice the doubt at its OWN acts, if the doubt is a bound. So what speaks for acts not taken turns into own error, and has to be paid for only where the agent goes. For any memory with such a doubt.
* `one_life`: with the filter, at most `√(E B) (2 J / log 2 + 1) + 2 √(N E v J / log 2) + 2 N ζ`, `E v = v S² + (Y + ζ)² J + 4 Y² (1 + log N) + 2 N ζ²`. Whole doubt once for each nat, chance like `√N`, and what isn't read.
* `sure_life`: no chance: `2 d S √B`, once for each direction, no length in it. `Fitted` is the filter for `v → 0`.
* `plain_life`: the plain write with a doubt of its own, no chance: `2 S √(N d / β)`. On keys that turn by `1 / √N` an act, its doubts do add up to about `0.4 S √N` (by hand), the fit's to `2 S`.

**What can't be avoided**, against being TOLD the world.
* Chance: `OneCourse.root_dims`, `√(d N) / 12`, all read, one key a coin.
* Doubt: `signs`, no chance, `d / 2` for `d` signs, whoever acts and for any length. `NoChance`'s doors (`Doors.spread_per_feature_lost`) say it with a spread.
* Not read: `signs` again, with `m = 1` and keys that don't tell the signs apart: `N ζ`. So it is doubt about keys that weren't named; naming them makes `N ζ` into `d` directions, a gain if they come back.
* Seen: nothing of its own. Where `σ`'s keys are a mix of own ones only `v Σ c²` is left, and that is chance.

What it does not say.
* That any term must be paid against the Bayes-optimal agent. That agent pays them too and is met exactly by itself (`best_met`). Being told is stronger; the bounds from above hold against both.
* How `D` in `Raised` is found: it is a best way to live, and asks for the moves. So only pay may be unknown here, and it is known to `D` all the same (above). If the moves are unknown too the keys must read the next value of every claim: `LittleChance`, `InNats`.
* The agent is told `S`, `Y`, `ζ`, `B` and `N`. For a Gaussian prior on `w`, `life_says` holds in its mean with `S²` the mean of `|w|²` (by hand).
* **At real sizes `one_life` is all but empty.** Best `v`, `S = B = Y = 1`, `ζ = 0`: for `d = 10` it is 1.5 `N` at `N = 10⁴`, 0.7 `N` at `10⁵`, 0.28 `N` at `10⁶`. Against the floor it is `√d` and logarithms and a large constant too much.
* Chance counts by the largest it can be, `Y² N`, not by its variance along the life; `LittleChance.So.one_life_root` weighs it. The misfit comes back multiplied by about `√J`.
* `plain_life` has no chance in it. With chance the plain write is known here on the own way only (`UntilWrongCourse.small_step`, `Biased`), and its doubt `T` is a matrix it doesn't hold, as dear as the filter's.
* `sure_life` has `2 d S √B` for a ball `|w| ≤ S`, `signs` `d / 2` for a box. For the ball `UntilWrongAccount.ball_needs` has `S (d - 1) / 2` with `B = 1`: they are a factor of about 4 apart, and no `√d`.

Beside the older files. `NoChance`, `InNats`, `LittleChance` live by one claim out of a finite class and pay a spread `D` at each change. Here there are no claims and no class, but the moves are given; that there is no spread `D` is the flaw above and no gain. New: `wide` as a statement on the own life, `life_says` for acts never taken with chance in the draws, `raised_behind` for any doubt, `plain_life`, `signs`. The rest is bookkeeping: `one_life` is the bandit argument along a `Life`, which is sound where acts don't move the place, and else not without a spread.
Not new in kind: ellipsoids and their potential (Dani, Hayes, Kakade 2008; Abbasi-Yadkori, Pal, Szepesvari 2011), the width as a least mix (kriging, ridge regression), optimism, a direction at a time (Wen, Van Roy 2013), misfit times `√d` (Lattimore, Szepesvari, Weisz 2020).
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace Account
open Ladder LossyMemory

variable {H A O : Type*} [Fintype O]

/-! ### The account, for any critic -/

section Any
variable {L : Life H A O} {Ψ D : ℕ → H → ℝ} {π σ : ℕ → H → A} {N : ℕ} {h₀ : H}

lemma one_mean (h : H) (a : A) (b : ℝ) : ∑ o, L.p h a o * b = b := by rw [← sum_mul, L.one, one_mul]

lemma toll_sub (e e' : ℕ → H → ℝ) (n h) : toll L π (fun n h => e n h - e' n h) n h = toll L π e n h - toll L π e' n h := by
  have h1 := toll_add (L := L) (π := π) (e := e) (e' := fun n h => -1 * e' n h) n h
  rw [toll_mul] at h1
  simpa [sub_eq_add_neg] using h1

lemma toll_const (b : ℝ) : ∀ n h, toll L π (fun _ _ => b) n h = n * b
  | 0, _ => by simp [toll]
  | n + 1, h => by simp only [toll, toll_const b n, one_mean]; push_cast; ring

/-- **What one agent is behind another by**: what any critic misses at its own acts, less what it misses at the other's. Telescoping only. -/
theorem behind (h0 : ∀ h, Ψ 0 h = 0) (N : ℕ) (h₀ : H) : earn L σ N h₀ - earn L π N h₀ = toll L π (fun n h => price L Ψ n h (π n h)) N h₀ - toll L σ (fun n h => price L Ψ n h (σ n h)) N h₀ := by
  rw [toll_price h0, toll_price h0]; ring

/-- **With shared keys two things are left**: `w` along the keys of the one whole life less those of the other, and what the keys don't read. For any `w`; what isn't read is what is left by it. -/
theorem account {k : Type*} [Fintype k] (φ : ℕ → H → A → k → ℝ) (w : k → ℝ) (h0 : ∀ h, Ψ 0 h = 0) (N : ℕ) (h₀ : H) :
    earn L σ N h₀ - earn L π N h₀ = ∑ i, (toll L π (fun n h => φ n h (π n h) i) N h₀ - toll L σ (fun n h => φ n h (σ n h) i) N h₀) * w i
      + (toll L π (fun n h => price L Ψ n h (π n h) - φ n h (π n h) ⬝ᵥ w) N h₀ - toll L σ (fun n h => price L Ψ n h (σ n h) - φ n h (σ n h) ⬝ᵥ w) N h₀) := by
  have e : ∀ τ : ℕ → H → A, toll L τ (fun n h => φ n h (τ n h) ⬝ᵥ w) N h₀ = ∑ i, toll L τ (fun n h => φ n h (τ n h) i) N h₀ * w i := fun τ => toll_dot (fun i n h => φ n h (τ n h) i) w N h₀
  rw [behind h0, toll_sub, toll_sub, e, e]
  simp only [sub_mul, sum_sub_distrib]; ring

lemma price_add (n h a) : price L (fun n h => Ψ n h + D n h) n h a = price L Ψ n h a + drop L D n h a := by
  have : ∑ o, L.p h a o * (L.pay h a o + (Ψ n (L.next h a o) + D n (L.next h a o))) = ∑ o, L.p h a o * (L.pay h a o + Ψ n (L.next h a o)) + ∑ o, L.p h a o * D n (L.next h a o) := by
    rw [← sum_add_distrib]; exact sum_congr rfl fun o _ => by ring
  simp only [price, drop, this]; ring

/-- The records that may be met at all. -/
abbrev Some (L : Life H A O) : ℕ → H → ℕ → H → Prop := Met L fun _ _ _ => True

lemma some_way : ∀ {n h}, Way L π N h₀ n h → Some L N h₀ n h
  | _, _, .start => .start
  | _, _, .next h _ hp => (some_way h).next trivial hp

/-- **To act on a critic and a doubt.** `g`: what the agent forecasts an act's price to be; `q`: its doubt. NOT an agent on the record: `D` is over the true next record (see above). `D` raises the critic so far that no act beats it even if the forecast is too high by the doubt, and the agent's own acts just reach it. -/
structure Raised (L : Life H A O) (g q : ℕ → H → A → ℝ) (D : ℕ → H → ℝ) (π : ℕ → H → A) : Prop where
  last : ∀ h, D 0 h = 0
  top : ∀ n h a, q n h a ≤ g n h a + drop L D n h a
  own : ∀ n h, g n h (π n h) + drop L D n h (π n h) = q n h (π n h)

/-- There is one for any forecast and any doubt. Nothing is said on how to find it: it is a best way to live, under known moves AND known chances of the next record, so of the pay: not a thing an agent on the record can have. -/
lemma raised_exists [Fintype A] [Nonempty A] (g q : ℕ → H → A → ℝ) : ∃ D π, Raised L g q D π := by
  let D : ℕ → H → ℝ := fun n => Nat.rec (fun _ => 0) (fun n D h => univ.sup' univ_nonempty fun a => q n h a - g n h a + ∑ o, L.p h a o * D (L.next h a o)) n
  have hD : ∀ n h, D (n + 1) h = univ.sup' univ_nonempty fun a => q n h a - g n h a + ∑ o, L.p h a o * D n (L.next h a o) := fun _ _ => rfl
  have ex : ∀ n h, ∃ a, D (n + 1) h = q n h a - g n h a + ∑ o, L.p h a o * D n (L.next h a o) := fun n h => by
    obtain ⟨a, -, ha⟩ := exists_mem_eq_sup' (univ_nonempty (α := A)) fun a => q n h a - g n h a + ∑ o, L.p h a o * D n (L.next h a o)
    exact ⟨a, ha⟩
  choose π hπ using ex
  refine ⟨D, π, fun _ => rfl, fun n h a => ?_, fun n h => ?_⟩
  · have := le_sup' (fun a => q n h a - g n h a + ∑ o, L.p h a o * D n (L.next h a o)) (mem_univ a)
    rw [← hD] at this; simp only [drop]; linarith
  · simp only [drop, hπ n h]; ring

/-- **The doubt becomes the agent's own error.** If the forecast is off by at most the doubt and `ε` beside, anywhere, the shortfall against any agent is what was doubted at the OWN acts, twice, and `ε` on both ways. What the other does that the agent never did costs nothing by itself. Any memory will do that has such a doubt. -/
theorem raised_behind {g q : ℕ → H → A → ℝ} {ε : ℕ → H → ℝ} (h0 : ∀ h, Ψ 0 h = 0) (hR : Raised L g q D π) (hε : ∀ n h a, Some L N h₀ (n + 1) h → |price L Ψ n h a - g n h a| ≤ q n h a + ε n h) :
    earn L σ N h₀ - earn L π N h₀ ≤ 2 * toll L π (fun n h => q n h (π n h)) N h₀ + toll L π ε N h₀ + toll L σ ε N h₀ := by
  have h1 := behind (L := L) (Ψ := fun n h => Ψ n h + D n h) (π := π) (σ := σ) (fun h => by simp [h0, hR.last]) N h₀
  have h2 := toll_le (L := L) (π := π) (N := N) (h₀ := h₀) (e := fun n h => price L (fun n h => Ψ n h + D n h) n h (π n h)) (e' := fun n h => 2 * q n h (π n h) + ε n h) (fun n h hh => by
    rw [price_add]; have := (abs_le.1 (hε n h (π n h) (some_way hh))).2; linarith [hR.own n h]) N h₀ .start
  have h3 := toll_le (L := L) (π := σ) (N := N) (h₀ := h₀) (e := fun n h => -1 * ε n h) (e' := fun n h => price L (fun n h => Ψ n h + D n h) n h (σ n h)) (fun n h hh => by
    rw [price_add]; have := (abs_le.1 (hε n h (σ n h) (some_way hh))).1; linarith [hR.top n h (σ n h)]) N h₀ .start
  rw [toll_add, toll_mul 2 (e := fun n h => q n h (π n h))] at h2
  rw [toll_mul] at h3
  linarith
end Any

/-! ### The filter's doubt, from the draws of the one life -/

section Filter
variable {k : Type*} [Fintype k] [DecidableEq k]

/-- What an act shows of its price by `Ψ`. -/
def shown (L : Life H A O) (Ψ : ℕ → H → ℝ) (n : ℕ) (h : H) (a : A) (o : O) : ℝ := Ψ (n + 1) h - (L.pay h a o + Ψ n (L.next h a o))

/-- **The record holds a filter** (`Belief.stepP`, `Belief.gain`): coverage `P` and weights `m`, written at each act with what the act showed. -/
structure Memory (L : Life H A O) (Ψ : ℕ → H → ℝ) (φ : ℕ → H → A → k → ℝ) (v : ℝ) (N : ℕ) (h₀ : H) (P : ℕ → H → Matrix k k ℝ) (m : ℕ → H → k → ℝ) : Prop where
  P0 : P N h₀ = 1
  m0 : m N h₀ = 0
  writeP : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → P n (L.next h a o) = Belief.stepP v (φ n h a) (P (n + 1) h)
  writem : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → m n (L.next h a o) = m (n + 1) h + (shown L Ψ n h a o - φ n h a ⬝ᵥ m (n + 1) h) • Belief.gain v (P (n + 1) h) (φ n h a)

/-- What is so of the world and the keys. `w`: the weights by which keys read prices. `ζ`: what they don't read, `Y`: chance in one draw, `S`: size of `w`, `B`: of keys. -/
structure Reads (L : Life H A O) (Ψ : ℕ → H → ℝ) (φ : ℕ → H → A → k → ℝ) (N : ℕ) (h₀ : H) (w : k → ℝ) (ζ Y S B : ℝ) : Prop where
  read : ∀ n h a, Some L N h₀ (n + 1) h → |price L Ψ n h a - φ n h a ⬝ᵥ w| ≤ ζ
  chance : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → |shown L Ψ n h a o - price L Ψ n h a| ≤ Y
  weight : w ⬝ᵥ w ≤ S ^ 2
  key : ∀ n h a, φ n h a ⬝ᵥ φ n h a ≤ B

variable (k) in
/-- The nats `N` acts can teach about `d` keys, at most: `d log (1 + N B / (d v))`. -/
noncomputable def nats (B v : ℝ) (N : ℕ) : ℝ := Fintype.card k * Real.log (1 + N * B / (Fintype.card k * v))

variable (k) in
/-- How far off the weights are held to be, in the filter's own measure: size, chance, and what the keys don't read. -/
noncomputable def far (ζ Y S B v : ℝ) (N : ℕ) : ℝ := S ^ 2 + ((Y + ζ) ^ 2 * nats k B v N + 4 * Y ^ 2 * (1 + Real.log N) + 2 * N * ζ ^ 2) / v

/-- The filter's doubt on an act. -/
noncomputable def doubt (E : ℝ) (φ : ℕ → H → A → k → ℝ) (P : ℕ → H → Matrix k k ℝ) (n : ℕ) (h : H) (a : A) : ℝ := √E * √(φ n h a ⬝ᵥ P (n + 1) h *ᵥ φ n h a)

variable {L : Life H A O} {Ψ : ℕ → H → ℝ} {φ : ℕ → H → A → k → ℝ} {v ζ Y S B : ℝ} {N : ℕ} {h₀ : H} {P : ℕ → H → Matrix k k ℝ} {m : ℕ → H → k → ℝ} {w : k → ℝ} {π σ τ : ℕ → H → A}

lemma Memory.pos (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) : ∀ {n h}, Some L N h₀ n h → (P n h).PosDef
  | _, _, .start => by rw [M.P0]; exact .one
  | _, _, .next h _ hp => by rw [M.writeP _ _ _ _ h hp]; exact Belief.stepP_posDef hv (M.pos hv h)

lemma Memory.form_le (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) (x : k → ℝ) : ∀ {n h}, Some L N h₀ n h → x ⬝ᵥ P n h *ᵥ x ≤ x ⬝ᵥ x
  | _, _, .start => by rw [M.P0, one_mulVec]
  | _, _, .next h _ hp => by rw [M.writeP _ _ _ _ h hp]; exact (Gaussian.step_form_le hv (M.pos hv h) x).trans (M.form_le hv x h)

lemma Memory.room_le [Nonempty k] (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) (hB : ∀ n h a, φ n h a ⬝ᵥ φ n h a ≤ B) : ∀ {n h}, Some L N h₀ n h →
    -Real.log (P n h).det + Gaussian.room v B n (P n h) ≤ nats k B v N
  | _, _, .start => by
    have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
    rw [M.P0, Gaussian.room, Matrix.det_one, Real.log_one, inv_one, Matrix.trace_one, neg_zero, zero_add, zero_add, nats]
    refine le_of_eq ?_
    congr 2; field_simp
  | _, _, .next (n := n) (h := h) (a := a) hh _ hp => by
    have h1 := M.room_le hv hB hh
    have h2 := Gaussian.room_step hv (hB n h a) (M.pos hv hh) n
    have h3 := Gaussian.logdet_step (φ := φ n h a) hv (M.pos hv hh)
    rw [M.writeP _ _ _ _ hh hp]; linarith

lemma Memory.nats_le [Nonempty k] (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) (hB0 : 0 ≤ B) (hB : ∀ n h a, φ n h a ⬝ᵥ φ n h a ≤ B) {n h} (hh : Some L N h₀ n h) : -Real.log (P n h).det ≤ nats k B v N := by
  linarith [M.room_le hv hB hh, Gaussian.room_nonneg hv hB0 (M.pos hv hh) n]

/-- What the own acts teach adds up to `nats` at most. -/
lemma Memory.taught [Nonempty k] (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) (hB0 : 0 ≤ B) (hB : ∀ n h a, φ n h a ⬝ᵥ φ n h a ≤ B) : ∀ n h, Some L N h₀ n h →
    toll L π (fun n h => Real.log (1 + φ n h (π n h) ⬝ᵥ P (n + 1) h *ᵥ φ n h (π n h) / v)) n h ≤ Gaussian.room v B n (P n h)
  | 0, h, hh => Gaussian.room_nonneg hv hB0 (M.pos hv hh) 0
  | n + 1, h, hh => by
    have h1 := Gaussian.room_step hv (hB n h (π n h)) (M.pos hv hh) n
    have h2 : ∑ o, L.p h (π n h) o * toll L π (fun n h => Real.log (1 + φ n h (π n h) ⬝ᵥ P (n + 1) h *ᵥ φ n h (π n h) / v)) n (L.next h (π n h) o) ≤ Gaussian.room v B n (Belief.stepP v (φ n h (π n h)) (P (n + 1) h)) := by
      rw [← one_mean (L := L) h (π n h) (Gaussian.room v B n _)]
      refine sum_le_sum fun o _ => ?_
      rcases (L.nn h (π n h) o).eq_or_lt with e | e
      · rw [← e, zero_mul, zero_mul]
      · have := M.taught hv hB0 hB n _ (hh.next trivial e)
        rw [M.writeP _ _ _ _ hh e] at this
        exact mul_le_mul_of_nonneg_left this e.le
    rw [toll]; linarith

/-- Stake on how far the weights are off, in units of chance. -/
noncomputable def stake (P : ℕ → H → Matrix k k ℝ) (m : ℕ → H → k → ℝ) (w : k → ℝ) (ζ Y S v : ℝ) (N : ℕ) (n : ℕ) (h : H) : ℝ :=
  v / (4 * Y ^ 2) * (Belief.energy (P n h) (m n h) w - S ^ 2 + (Y + ζ) ^ 2 / v * Real.log (P n h).det - 2 * ζ ^ 2 / v * ((N : ℝ) - n))

lemma tame {p ξ : O → ℝ} (hp : ∀ o, 0 ≤ p o) (h1 : ∑ o, p o = 1) (h0 : ∑ o, p o * ξ o = 0) {b : ℝ} (hb : 0 < b) (hξ : ∀ o, 0 < p o → |ξ o| ≤ b) (t : ℝ) : ∑ o, p o * Real.exp (t * ξ o) ≤ Real.exp ((t * b) ^ 2 / 2) := by
  classical
  have e : ∀ (F : ℝ → ℝ) o, p o * F (if 0 < p o then ξ o else 0) = p o * F (ξ o) := fun F o => by
    rcases (hp o).eq_or_lt with h | h
    · rw [← h, zero_mul, zero_mul]
    · rw [ite_eq_left h]
  have h := UntilWrong.hoeffding (ξ := fun o => if 0 < p o then ξ o else 0) hp h1 ((sum_congr rfl fun o _ => e id o).trans h0) hb (fun o => by
    split_ifs with h
    · exact hξ o h
    · simpa using hb.le) t
  rwa [sum_congr rfl fun o _ => e (fun z => Real.exp (t * z)) o] at h

/-- No act raises the mean of `exp stake`, whoever acts. -/
lemma stake_step (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) (hY : 0 < Y) (hζ : 0 ≤ ζ) (R : Reads L Ψ φ N h₀ w ζ Y S B) {n h} (hh : Some L N h₀ (n + 1) h) (a : A) :
    ∑ o, L.p h a o * Real.exp (stake P m w ζ Y S v N n (L.next h a o)) ≤ Real.exp (stake P m w ζ Y S v N (n + 1) h) := by
  set f := φ n h a with hf
  set Q := P (n + 1) h with hQ
  set μ := m (n + 1) h with hμ
  have hP : Q.PosDef := M.pos hv hh
  set z := f ⬝ᵥ Q *ᵥ f with hz
  have hz0 : 0 ≤ z := Gaussian.form_nonneg hP f
  have hs : 0 < v + z := by positivity
  set b := price L Ψ n h a - f ⬝ᵥ w with hb
  have hbζ : |b| ≤ ζ := R.read n h a hh
  set q := f ⬝ᵥ w - f ⬝ᵥ μ with hq
  set l := fun o => shown L Ψ n h a o - price L Ψ n h a with hl
  have l0 : ∑ o, L.p h a o * l o = 0 := by
    simp only [hl, shown, price, mul_sub, sum_sub_distrib, one_mean]; ring
  have key : ∀ o, 0 < L.p h a o → stake P m w ζ Y S v N n (L.next h a o) ≤ stake P m w ζ Y S v N (n + 1) h + v / (4 * Y ^ 2) * ((v + z)⁻¹ * (-(q ^ 2) / 2)) + -(v / (4 * Y ^ 2) * ((v + z)⁻¹ * (2 * q))) * l o := fun o ho => by
    have h1 := Belief.bayes_step (φ := f) hv hP μ w (shown L Ψ n h a o)
    have h2 := Gaussian.logdet_step (φ := f) hv hP
    have hsp : Belief.spread v Q f = v + z := rfl
    rw [hsp] at h1
    have e1 : shown L Ψ n h a o - f ⬝ᵥ w = b + l o := by simp only [hb, hl]; ring
    have e2 : shown L Ψ n h a o - f ⬝ᵥ μ = q + (b + l o) := by simp only [hb, hl, hq]; ring
    rw [e1, e2] at h1
    have hg : (b + l o) ^ 2 ≤ (Y + ζ) ^ 2 := by
      have h3 := abs_le.1 hbζ
      have h4 := abs_le.1 (R.chance n h a o hh ho)
      exact sq_le_sq' (by simp only [hl]; linarith) (by simp only [hl]; linarith)
    have hlog : z / (v + z) ≤ Real.log (1 + z / v) := by
      have h := Real.one_sub_inv_le_log_of_pos (show 0 < 1 + z / v by positivity)
      rwa [show 1 - (1 + z / v)⁻¹ = z / (v + z) by field_simp; ring] at h
    have a1 : v⁻¹ * (b + l o) ^ 2 - (v + z)⁻¹ * (b + l o) ^ 2 ≤ (Y + ζ) ^ 2 / v * Real.log (1 + z / v) := by
      rw [show v⁻¹ * (b + l o) ^ 2 - (v + z)⁻¹ * (b + l o) ^ 2 = (b + l o) ^ 2 / v * (z / (v + z)) by field_simp; ring]
      exact mul_le_mul (div_le_div_of_nonneg_right hg hv.le) hlog (by positivity) (by positivity)
    have a2 : (v + z)⁻¹ * (2 * b ^ 2) ≤ 2 * ζ ^ 2 / v := by
      rw [inv_mul_eq_div]
      exact div_le_div₀ (by positivity) (by nlinarith [abs_le.1 hbζ, sq_abs b, abs_nonneg b]) hv (by linarith)
    have a3 : (v + z)⁻¹ * (-(2 * q * b) - q ^ 2) ≤ (v + z)⁻¹ * (2 * b ^ 2 + -(q ^ 2) / 2) := mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg (q + 2 * b)]) (inv_nonneg.2 hs.le)
    have hE : Belief.energy (Belief.stepP v f Q) (μ + (q + (b + l o)) • Belief.gain v Q f) w ≤ Belief.energy Q μ w + (Y + ζ) ^ 2 / v * Real.log (1 + z / v) + 2 * ζ ^ 2 / v + (v + z)⁻¹ * (-(q ^ 2) / 2) - (v + z)⁻¹ * (2 * q) * l o := by
      have : (v + z)⁻¹ * (q + (b + l o)) ^ 2 = (v + z)⁻¹ * (b + l o) ^ 2 - (v + z)⁻¹ * (-(2 * q * b) - q ^ 2) + (v + z)⁻¹ * (2 * q) * l o := by ring
      rw [this] at h1
      rw [mul_add] at a3
      linarith
    simp only [stake]
    rw [M.writeP _ _ _ _ hh ho, M.writem _ _ _ _ hh ho, ← hf, ← hQ, ← hμ, e2, ← h2]
    have := mul_le_mul_of_nonneg_left hE (by positivity : 0 ≤ v / (4 * Y ^ 2))
    push_cast
    rw [← sub_nonneg] at this ⊢
    refine this.trans (le_of_eq ?_)
    ring
  set c := v / (4 * Y ^ 2) * ((v + z)⁻¹ * (2 * q)) with hc
  have h1 := tame (L.nn h a) (L.one h a) l0 hY (fun o ho => R.chance n h a o hh ho) (-c)
  calc _ ≤ ∑ o, Real.exp (stake P m w ζ Y S v N (n + 1) h + v / (4 * Y ^ 2) * ((v + z)⁻¹ * (-(q ^ 2) / 2))) * (L.p h a o * Real.exp (-c * l o)) := sum_le_sum fun o _ => by
        rcases (L.nn h a o).eq_or_lt with e | e
        · rw [← e]; simp
        · rw [mul_left_comm, ← Real.exp_add]; exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (key o e)) e.le
    _ ≤ Real.exp (stake P m w ζ Y S v N (n + 1) h + v / (4 * Y ^ 2) * ((v + z)⁻¹ * (-(q ^ 2) / 2))) * Real.exp ((-c * Y) ^ 2 / 2) := by rw [← mul_sum]; exact mul_le_mul_of_nonneg_left h1 (Real.exp_pos _).le
    _ ≤ _ := by
        rw [← Real.exp_add]
        refine Real.exp_le_exp.2 ?_
        have e : (-c * Y) ^ 2 / 2 = v / (4 * Y ^ 2) * ((v + z)⁻¹ * (q ^ 2 / 2)) * (v / (v + z)) := by rw [hc]; field_simp; ring
        have h2 : v / (v + z) ≤ 1 := (div_le_one hs).2 (by linarith)
        have h3 : 0 ≤ v / (4 * Y ^ 2) * ((v + z)⁻¹ * (q ^ 2 / 2)) := by positivity
        rw [e]
        have := mul_le_of_le_one_right h3 h2
        have e2 : v / (4 * Y ^ 2) * ((v + z)⁻¹ * (-(q ^ 2) / 2)) = -(v / (4 * Y ^ 2) * ((v + z)⁻¹ * (q ^ 2 / 2))) := by ring
        rw [e2]; linarith

lemma stakes (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) (hY : 0 < Y) (hζ : 0 ≤ ζ) (R : Reads L Ψ φ N h₀ w ζ Y S B) : ∀ n h, Some L N h₀ n h →
    toll L τ (fun n h => Real.exp (stake P m w ζ Y S v N (n + 1) h)) n h ≤ n * Real.exp (stake P m w ζ Y S v N n h)
  | 0, h, _ => by simp [toll]
  | n + 1, h, hh => by
    have h1 := stake_step M hv hY hζ R hh (τ n h)
    have h2 : ∑ o, L.p h (τ n h) o * toll L τ (fun n h => Real.exp (stake P m w ζ Y S v N (n + 1) h)) n (L.next h (τ n h) o) ≤ n * ∑ o, L.p h (τ n h) o * Real.exp (stake P m w ζ Y S v N n (L.next h (τ n h) o)) := by
      rw [mul_sum]
      refine sum_le_sum fun o _ => ?_
      rcases (L.nn h (τ n h) o).eq_or_lt with e | e
      · rw [← e]; simp
      · rw [mul_left_comm]; exact mul_le_mul_of_nonneg_left (stakes M hv hY hζ R n _ (hh.next trivial e)) e.le
    have h3 := mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg (α := ℝ) n)
    rw [toll]; push_cast; linarith

lemma nats_nonneg (hv : 0 < v) (hB0 : 0 ≤ B) (N : ℕ) : 0 ≤ nats k B v N :=
  mul_nonneg (Nat.cast_nonneg _) (Real.log_nonneg (le_add_of_nonneg_right (by positivity)))

/-- The forecast is off by the doubt at most, but for a little that is seldom more. -/
lemma Memory.near [Nonempty k] (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) (hY : 0 < Y) (hζ : 0 ≤ ζ) (hN : 0 < N) (hB0 : 0 ≤ B) (R : Reads L Ψ φ N h₀ w ζ Y S B) {n h} (hh : Some L N h₀ (n + 1) h) (a : A) :
    |price L Ψ n h a - φ n h a ⬝ᵥ m (n + 1) h| ≤ doubt (far k ζ Y S B v N) φ P n h a + (ζ + √B / (2 * √(far k ζ Y S B v N)) * (4 * Y ^ 2 / v / N) * Real.exp (stake P m w ζ Y S v N (n + 1) h)) := by
  set E := far k ζ Y S B v N with hE
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have hJ := nats_nonneg (k := k) hv hB0 N
  have hE0 : 0 < E := by rw [hE, far]; positivity
  set c := 4 * Y ^ 2 / v with hc
  have hc0 : 0 < c := by positivity
  set g := stake P m w ζ Y S v N (n + 1) h with hg
  set e := Belief.energy (P (n + 1) h) (m (n + 1) h) w with he
  have hP := M.pos hv hh
  have h1 : e ≤ E + c / N * Real.exp g := by
    have h2 := M.nats_le hv hB0 R.key hh
    have h3 : c * g = e - S ^ 2 + (Y + ζ) ^ 2 / v * Real.log (P (n + 1) h).det - 2 * ζ ^ 2 / v * ((N : ℝ) - (n + 1 : ℕ)) := by rw [hg, stake, hc, ← mul_assoc, show 4 * Y ^ 2 / v * (v / (4 * Y ^ 2)) = 1 by field_simp, one_mul]
    have h4 : (Y + ζ) ^ 2 / v * -Real.log (P (n + 1) h).det ≤ (Y + ζ) ^ 2 / v * nats k B v N := mul_le_mul_of_nonneg_left h2 (by positivity)
    have h5 : 0 ≤ 2 * ζ ^ 2 / v * (n + 1 : ℕ) := by positivity
    have h6 : g - Real.log N ≤ Real.exp g / N := by
      have := Real.add_one_le_exp (g - Real.log N)
      rw [Real.exp_sub, Real.exp_log hN'] at this; linarith
    have h7 := mul_le_mul_of_nonneg_left h6 hc0.le
    have h8 : E = S ^ 2 + (Y + ζ) ^ 2 / v * nats k B v N + c * (1 + Real.log N) + 2 * ζ ^ 2 / v * N := by rw [hE, far, hc]; ring
    have h9 : c / N * Real.exp g = c * (Real.exp g / N) := by ring
    rw [h8, h9]
    nlinarith
  set x := φ n h a ⬝ᵥ P (n + 1) h *ᵥ φ n h a with hx
  have hx0 : 0 ≤ x := Gaussian.form_nonneg hP _
  have hxB : √x ≤ √B := Real.sqrt_le_sqrt ((M.form_le hv _ hh).trans (R.key n h a))
  have h2 : |φ n h a ⬝ᵥ (m (n + 1) h - w)| ≤ √e * √x := LifeList.off_le hP _ _ _
  have hrE : 0 < √E := Real.sqrt_pos.2 hE0
  have h3 : √e ≤ √E + c / N * Real.exp g / (2 * √E) := by
    have h4 : 0 ≤ e := Gaussian.form_nonneg hP.inv _
    have h5 := two_mul_le_add_sq (√e) (√E)
    rw [Real.sq_sqrt h4, Real.sq_sqrt hE0.le] at h5
    rw [show √E + c / N * Real.exp g / (2 * √E) = (2 * √E ^ 2 + c / N * Real.exp g) / (2 * √E) by field_simp, le_div_iff₀ (by positivity), Real.sq_sqrt hE0.le]
    linarith
  have h6 : √e * √x ≤ √E * √x + c / N * Real.exp g / (2 * √E) * √B := by
    have h7 := mul_le_mul_of_nonneg_right h3 (Real.sqrt_nonneg x)
    have h8 := mul_le_mul_of_nonneg_left hxB (by positivity : 0 ≤ c / N * Real.exp g / (2 * √E))
    linarith
  have h9 := R.read n h a hh
  have e1 : price L Ψ n h a - φ n h a ⬝ᵥ m (n + 1) h = (price L Ψ n h a - φ n h a ⬝ᵥ w) - φ n h a ⬝ᵥ (m (n + 1) h - w) := by rw [dotProduct_sub]; ring
  rw [e1, doubt]
  refine (abs_sub _ _).trans ?_
  rw [show √B / (2 * √E) * (c / N) * Real.exp g = c / N * Real.exp g / (2 * √E) * √B by ring]
  linarith

/-- Cauchy along a way. -/
lemma toll_root {g : ℕ → H → ℝ} {T : ℝ} (hg : ∀ n h, Way L π N h₀ (n + 1) h → 0 ≤ g n h) (hT : toll L π g N h₀ ≤ T) (hT0 : 0 ≤ T) : toll L π (fun n h => √(g n h)) N h₀ ≤ √(N * T) := by
  have key : ∀ a, 0 < a → toll L π (fun n h => √(g n h)) N h₀ ≤ 1 / (2 * a) * T + N * (a / 2) := fun a ha => by
    have h1 := toll_le (L := L) (π := π) (N := N) (h₀ := h₀) (e := fun n h => √(g n h)) (e' := fun n h => 1 / (2 * a) * g n h + a / 2) (fun n h hh => by
      have h3 : 0 ≤ (√(g n h) - a) ^ 2 / (2 * a) := by positivity
      have h4 : (√(g n h) - a) ^ 2 / (2 * a) = 1 / (2 * a) * √(g n h) ^ 2 - √(g n h) + a / 2 := by field_simp; ring
      rw [Real.sq_sqrt (hg n h hh)] at h4; linarith) N h₀ .start
    rw [toll_add, toll_mul, toll_const] at h1
    have := mul_le_mul_of_nonneg_left hT (by positivity : 0 ≤ 1 / (2 * a))
    linarith
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · simp [toll]
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  refine le_of_forall_pos_le_add fun ε hε => ?_
  have h2 := key (√(T / N) + ε / N) (by positivity)
  set r := √(T / N) with hr
  have hr2 : r ^ 2 = T / N := Real.sq_sqrt (by positivity)
  have hs : √(N * T) = N * r := by
    rw [show (N : ℝ) * T = (N * r) ^ 2 by rw [mul_pow, hr2]; field_simp]; exact Real.sqrt_sq (by positivity)
  have hE' : T = N * r ^ 2 := by rw [hr2]; field_simp
  have h3 : 1 / (2 * (r + ε / N)) * T ≤ N * (r + ε / N) / 2 := by
    have h4 : r ^ 2 ≤ (r + ε / N) ^ 2 := pow_le_pow_left₀ (Real.sqrt_nonneg _) (by linarith [div_pos hε hN']) 2
    rw [hE', div_mul_eq_mul_div, one_mul, div_le_iff₀ (by positivity)]
    nlinarith
  have h5 : (N : ℝ) * (ε / N) = ε := by field_simp
  rw [hs]; nlinarith

/-- **Doubt is spent.** The widths at the own acts add up to: the whole width of a key, once for each nat there is to learn, and beside that no more than chance would make them. -/
lemma Memory.widths [Nonempty k] (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) (hB0 : 0 ≤ B) (hB : ∀ n h a, φ n h a ⬝ᵥ φ n h a ≤ B) :
    toll L π (fun n h => √(φ n h (π n h) ⬝ᵥ P (n + 1) h *ᵥ φ n h (π n h))) N h₀ ≤ √B * (nats k B v N / Real.log 2) + √(N * (v * (nats k B v N / Real.log 2))) := by
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hJ := nats_nonneg (k := k) hv hB0 N
  have hT : toll L π (fun n h => Real.log (1 + φ n h (π n h) ⬝ᵥ P (n + 1) h *ᵥ φ n h (π n h) / v)) N h₀ ≤ nats k B v N := by
    have h1 := M.taught hv hB0 hB (π := π) N h₀ .start
    have h2 := M.room_le hv hB .start
    rw [M.P0, Matrix.det_one, Real.log_one, neg_zero, zero_add] at h2
    rw [M.P0] at h1; exact h1.trans h2
  have key := toll_le (L := L) (π := π) (N := N) (h₀ := h₀) (e := fun n h => √(φ n h (π n h) ⬝ᵥ P (n + 1) h *ᵥ φ n h (π n h)))
    (e' := fun n h => √B / Real.log 2 * Real.log (1 + φ n h (π n h) ⬝ᵥ P (n + 1) h *ᵥ φ n h (π n h) / v) + √(v / Real.log 2 * Real.log (1 + φ n h (π n h) ⬝ᵥ P (n + 1) h *ᵥ φ n h (π n h) / v))) (fun n h hh => by
      set x := φ n h (π n h) ⬝ᵥ P (n + 1) h *ᵥ φ n h (π n h) with hx
      have hx0 : 0 ≤ x := Gaussian.form_nonneg (M.pos hv (some_way hh)) _
      have hxB : x ≤ B := (M.form_le hv _ (some_way hh)).trans (hB _ _ _)
      have hl : 0 ≤ Real.log (1 + x / v) := Real.log_nonneg (le_add_of_nonneg_right (by positivity))
      rcases le_total v x with h1 | h1
      · have h2 : Real.log 2 ≤ Real.log (1 + x / v) := Real.log_le_log (by norm_num) (by linarith [(one_le_div hv).2 h1])
        have h3 : √B ≤ √B / Real.log 2 * Real.log (1 + x / v) := by
          rw [div_mul_eq_mul_div, le_div_iff₀ hl2]; exact mul_le_mul_of_nonneg_left h2 (Real.sqrt_nonneg _)
        linarith [Real.sqrt_le_sqrt hxB, Real.sqrt_nonneg (v / Real.log 2 * Real.log (1 + x / v))]
      · have h2 : x ≤ v / Real.log 2 * Real.log (1 + x / v) := by
          -- `z log 2 ≤ log (1 + z)` on `[0, 1]`: the log is concave
          have hz1 : x / v ≤ 1 := (div_le_one hv).2 h1
          have h3 := strictConcaveOn_log_Ioi.concaveOn.2 (show (1 : ℝ) ∈ Set.Ioi 0 by simp) (show (2 : ℝ) ∈ Set.Ioi 0 by simp) (sub_nonneg.2 hz1) (by positivity : 0 ≤ x / v) (by ring)
          simp only [smul_eq_mul, Real.log_one, mul_zero, zero_add] at h3
          rw [show (1 - x / v) * 1 + x / v * 2 = 1 + x / v by ring] at h3
          calc x = v / Real.log 2 * (x / v * Real.log 2) := by field_simp
            _ ≤ _ := mul_le_mul_of_nonneg_left h3 (by positivity)
        have : 0 ≤ √B / Real.log 2 * Real.log (1 + x / v) := by positivity
        linarith [Real.sqrt_le_sqrt h2]) N h₀ .start
  rw [toll_add, toll_mul] at key
  have h1 := toll_root (L := L) (π := π) (N := N) (h₀ := h₀) (g := fun n h => v / Real.log 2 * Real.log (1 + φ n h (π n h) ⬝ᵥ P (n + 1) h *ᵥ φ n h (π n h) / v)) (T := v * (nats k B v N / Real.log 2))
    (fun n h hh => mul_nonneg (by positivity) (Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (Gaussian.form_nonneg (M.pos hv (some_way hh)) _) hv.le))))
    (by rw [toll_mul]; calc _ ≤ v / Real.log 2 * nats k B v N := mul_le_mul_of_nonneg_left hT (by positivity)
          _ = _ := by ring) (by positivity)
  have h2 : √B / Real.log 2 * toll L π (fun n h => Real.log (1 + φ n h (π n h) ⬝ᵥ P (n + 1) h *ᵥ φ n h (π n h) / v)) N h₀ ≤ √B * (nats k B v N / Real.log 2) := by
    calc _ ≤ √B / Real.log 2 * nats k B v N := mul_le_mul_of_nonneg_left hT (by positivity)
      _ = _ := by ring
  linarith

/-- **The doubt of one life**, for a `Raised` agent, which is told `w`; for one on the record see `HeldPlan.chancy`. It holds a filter written with its own draws and acts on the critic and the filter's doubt. Against any agent, the best over the record and one that is told `w` included, it falls short in the mean by at most
* the doubt, once for each nat there is to learn of the keys: `√(E B) (2 J / log 2 + 1)`;
* what chance leaves open, `2 √(N E v J / log 2)`;
* what the keys don't read, `2 N ζ` (and through `E`).
`J = d log (1 + N B / (d v))`, `E v = v S² + (Y + ζ)² J + 4 Y² (1 + log N) + 2 N ζ²`. -/
theorem one_life [Nonempty k] (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) (hY : 0 < Y) (hζ : 0 ≤ ζ) (hN : 0 < N) (hB0 : 0 ≤ B) (R : Reads L Ψ φ N h₀ w ζ Y S B) (h0 : ∀ h, Ψ 0 h = 0) {D : ℕ → H → ℝ}
    (hR : Raised L (fun n h a => φ n h a ⬝ᵥ m (n + 1) h) (doubt (far k ζ Y S B v N) φ P) D π) (σ : ℕ → H → A) :
    earn L σ N h₀ - earn L π N h₀ ≤ √(far k ζ Y S B v N * B) * (2 * (nats k B v N / Real.log 2) + 1) + 2 * √(N * (far k ζ Y S B v N * v) * (nats k B v N / Real.log 2)) + 2 * N * ζ := by
  have h1 := raised_behind (N := N) (h₀ := h₀) (σ := σ) h0 hR (fun n h a hh => M.near hv hY hζ hN hB0 R hh a)
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have hJ := nats_nonneg (k := k) hv hB0 N
  have hEc : 4 * Y ^ 2 / v ≤ far k ζ Y S B v N := by
    have : 0 ≤ S ^ 2 + ((Y + ζ) ^ 2 * nats k B v N + 4 * Y ^ 2 * Real.log N + 2 * N * ζ ^ 2) / v := by positivity
    have e : far k ζ Y S B v N = S ^ 2 + ((Y + ζ) ^ 2 * nats k B v N + 4 * Y ^ 2 * Real.log N + 2 * N * ζ ^ 2) / v + 4 * Y ^ 2 / v := by rw [far]; ring
    linarith
  set E := far k ζ Y S B v N with hE
  set J := nats k B v N / Real.log 2 with hJd
  have hJ0 : 0 ≤ J := by positivity
  have hE0 : 0 < E := lt_of_lt_of_le (by positivity) hEc
  have hrE : 0 < √E := Real.sqrt_pos.2 hE0
  have ht : ∀ τ : ℕ → H → A, toll L τ (fun n h => ζ + √B / (2 * √E) * (4 * Y ^ 2 / v / N) * Real.exp (stake P m w ζ Y S v N (n + 1) h)) N h₀ ≤ N * ζ + √E * √B / 2 := fun τ => by
    rw [toll_add, toll_const, toll_mul]
    have h2 := stakes (τ := τ) M hv hY hζ R N h₀ .start
    have h3 : Real.exp (stake P m w ζ Y S v N N h₀) ≤ 1 := Real.exp_le_one_iff.2 (by
      simp only [stake, M.P0, M.m0, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
      exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 R.weight))
    have h4 := h2.trans (mul_le_mul_of_nonneg_left h3 hN'.le)
    have h5 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ √B / (2 * √E) * (4 * Y ^ 2 / v / N))
    have h6 : √B / (2 * √E) * (4 * Y ^ 2 / v / N) * (N * 1) = √B / (2 * √E) * (4 * Y ^ 2 / v) := by field_simp
    have h7 := mul_le_mul_of_nonneg_left hEc (by positivity : 0 ≤ √B / (2 * √E))
    have h8 : √B / (2 * √E) * E = √E * √B / 2 := by
      nth_rw 2 [← Real.sq_sqrt hE0.le]; field_simp
    linarith
  have hw := mul_le_mul_of_nonneg_left (M.widths (π := π) hv hB0 R.key) hrE.le
  have hq : toll L π (fun n h => doubt E φ P n h (π n h)) N h₀ = √E * toll L π (fun n h => √(φ n h (π n h) ⬝ᵥ P (n + 1) h *ᵥ φ n h (π n h))) N h₀ := toll_mul _ _ _
  have e1 : √E * √(N * (v * J)) = √(N * (E * v) * J) := by rw [← Real.sqrt_mul hE0.le]; congr 1; ring
  have e2 : √(E * B) = √E * √B := Real.sqrt_mul hE0.le _
  rw [mul_add, ← hJd, e1] at hw
  rw [hq] at h1
  rw [e2]
  linarith [ht π, ht σ]

/-! ### What one life says of any agent -/

/-- What `P` has of `x` after a write: `x` less any part of the key, and the price of that part. The least of these is it. -/
lemma step_form {Q : Matrix k k ℝ} (hP : Q.PosDef) (f x : k → ℝ) : x ⬝ᵥ Belief.stepP v f Q *ᵥ x = x ⬝ᵥ Q *ᵥ x - (v + f ⬝ᵥ Q *ᵥ f)⁻¹ * (f ⬝ᵥ Q *ᵥ x) ^ 2 := by
  have e : Belief.stepP v f Q *ᵥ x = Q *ᵥ x - (f ⬝ᵥ Q *ᵥ x) • Belief.gain v Q f := by
    ext i
    have h : Belief.stepP v f Q = Q - vecMulVec (Belief.gain v Q f) (f ᵥ* Q) := by
      rw [Belief.stepP, Belief.kda, Matrix.sub_mul, Matrix.one_mul, vecMulVec_mul]; ext; simp [vecMulVec_apply]
    rw [h, Matrix.sub_mulVec, dotProduct_mulVec]
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, mulVec, dotProduct, vecMulVec_apply, Finset.sum_mul]
    congr 1
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [e, dotProduct_sub, dotProduct_smul, Belief.gain, dotProduct_smul, Gaussian.symm_form hP f x]
  simp only [smul_eq_mul, Belief.spread]; ring

lemma part_form {Q : Matrix k k ℝ} (hP : Q.PosDef) (f x : k → ℝ) (c : ℝ) : (x - c • f) ⬝ᵥ Q *ᵥ (x - c • f) = x ⬝ᵥ Q *ᵥ x - 2 * c * (f ⬝ᵥ Q *ᵥ x) + c ^ 2 * (f ⬝ᵥ Q *ᵥ f) := by
  simp only [mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, Gaussian.symm_form hP f x]; ring

lemma step_least {Q : Matrix k k ℝ} (hv : 0 < v) (hP : Q.PosDef) (f x : k → ℝ) (c : ℝ) : x ⬝ᵥ Belief.stepP v f Q *ᵥ x ≤ (x - c • f) ⬝ᵥ Q *ᵥ (x - c • f) + v * c ^ 2 := by
  have hs : 0 < v + f ⬝ᵥ Q *ᵥ f := add_pos_of_pos_of_nonneg hv (Gaussian.form_nonneg hP f)
  have h : 0 ≤ (v + f ⬝ᵥ Q *ᵥ f) * (c - (v + f ⬝ᵥ Q *ᵥ f)⁻¹ * (f ⬝ᵥ Q *ᵥ x)) ^ 2 := by positivity
  have e : (v + f ⬝ᵥ Q *ᵥ f) * (c - (v + f ⬝ᵥ Q *ᵥ f)⁻¹ * (f ⬝ᵥ Q *ᵥ x)) ^ 2 = (v + f ⬝ᵥ Q *ᵥ f) * c ^ 2 - 2 * c * (f ⬝ᵥ Q *ᵥ x) + (v + f ⬝ᵥ Q *ᵥ f)⁻¹ * (f ⬝ᵥ Q *ᵥ x) ^ 2 := by field_simp; ring
  rw [step_form hP, part_form hP]; linarith

lemma step_met {Q : Matrix k k ℝ} (hv : 0 < v) (hP : Q.PosDef) (f x : k → ℝ) : ∃ c : ℝ, x ⬝ᵥ Belief.stepP v f Q *ᵥ x = (x - c • f) ⬝ᵥ Q *ᵥ (x - c • f) + v * c ^ 2 := by
  have hs : 0 < v + f ⬝ᵥ Q *ᵥ f := add_pos_of_pos_of_nonneg hv (Gaussian.form_nonneg hP f)
  refine ⟨(v + f ⬝ᵥ Q *ᵥ f)⁻¹ * (f ⬝ᵥ Q *ᵥ x), ?_⟩
  rw [step_form hP, part_form hP]; field_simp; ring

/-- `y` is made of the keys met on the way to a record, in parts of either sign whose squares add up to `s`. -/
inductive Mix (L : Life H A O) (φ : ℕ → H → A → k → ℝ) (N : ℕ) (h₀ : H) : ℕ → H → (k → ℝ) → ℝ → Prop
  | start : Mix L φ N h₀ N h₀ 0 0
  | next {n h a o y s} (c : ℝ) : Mix L φ N h₀ (n + 1) h y s → 0 < L.p h a o → Mix L φ N h₀ n (L.next h a o) (y + c • φ n h a) (s + c ^ 2)

lemma Mix.met : ∀ {n h y s}, Mix L φ N h₀ n h y s → Some L N h₀ n h
  | _, _, _, _, .start => .start
  | _, _, _, _, .next _ h hp => h.met.next trivial hp

/-- **Seen, chance and doubt are one length.** The filter's width squared of any `x` is at most `|x - y|² + v s`, `y` made of own keys with parts `c`, `s = Σ c²`. -/
theorem Memory.wide (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) : ∀ {n h y s}, Mix L φ N h₀ n h y s → ∀ x, x ⬝ᵥ P n h *ᵥ x ≤ (x - y) ⬝ᵥ (x - y) + v * s
  | _, _, _, _, .start, x => by rw [M.P0, one_mulVec]; simp
  | _, _, _, _, .next (n := n) (h := h) (a := a) (y := y) c hm hp, x => by
    have h1 := step_least hv (M.pos hv hm.met) (φ n h a) x c
    have h2 := M.wide hv hm (x - c • φ n h a)
    rw [M.writeP _ _ _ _ hm.met hp, show x - (y + c • φ n h a) = x - c • φ n h a - y by abel]
    linarith

/-- And some mix meets it: it is the least of them. -/
theorem Memory.wide_met (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) : ∀ {n h}, Some L N h₀ n h → ∀ x, ∃ y s, Mix L φ N h₀ n h y s ∧ x ⬝ᵥ P n h *ᵥ x = (x - y) ⬝ᵥ (x - y) + v * s
  | _, _, .start, x => ⟨0, 0, .start, by rw [M.P0, one_mulVec]; simp⟩
  | _, _, .next (n := n) (h := h) (a := a) hh _ hp, x => by
    obtain ⟨c, hc⟩ := step_met hv (M.pos hv hh) (φ n h a) x
    obtain ⟨y, s, hy, e⟩ := M.wide_met hv hh (x - c • φ n h a)
    refine ⟨_, _, hy.next c hp, ?_⟩
    rw [M.writeP _ _ _ _ hh hp, hc, e, show x - (y + c • φ n h a) = x - c • φ n h a - y by abel]; ring

/-- The keys of an agent's whole life, summed, in the mean. -/
noncomputable def keys (L : Life H A O) (φ : ℕ → H → A → k → ℝ) (N : ℕ) (h₀ : H) (σ : ℕ → H → A) (i : k) : ℝ := toll L σ (fun n h => φ n h (σ n h) i) N h₀

/-- What the memory at the end of a life says agent `σ` is paid. -/
noncomputable def said (L : Life H A O) (Ψ : ℕ → H → ℝ) (φ : ℕ → H → A → k → ℝ) (N : ℕ) (h₀ : H) (m : ℕ → H → k → ℝ) (σ : ℕ → H → A) (h : H) : ℝ := Ψ N h₀ - keys L φ N h₀ σ ⬝ᵥ m 0 h

lemma keys_dot (x : k → ℝ) : keys L φ N h₀ σ ⬝ᵥ x = toll L σ (fun n h => φ n h (σ n h) ⬝ᵥ x) N h₀ := (toll_dot (fun i n h => φ n h (σ n h) i) x N h₀).symm

/-- **One life on any agent, acts taken or not.** What is wrong with what it says of `σ` is at most how far off the weights are, times the length of `σ`'s summed keys beside the own ones; and what the keys don't read. -/
theorem way_says (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) (R : Reads L Ψ φ N h₀ w ζ Y S B) (h0 : ∀ h, Ψ 0 h = 0) (σ : ℕ → H → A) {h : H} (hh : Some L N h₀ 0 h) :
    |earn L σ N h₀ - said L Ψ φ N h₀ m σ h| ≤ √(Belief.energy (P 0 h) (m 0 h) w) * √(keys L φ N h₀ σ ⬝ᵥ P 0 h *ᵥ keys L φ N h₀ σ) + N * ζ := by
  have h1 := toll_price (L := L) (π := σ) h0 N h₀
  have h2 := toll_sub (L := L) (π := σ) (fun n h => price L Ψ n h (σ n h)) (fun n h => φ n h (σ n h) ⬝ᵥ w) N h₀
  rw [h1, ← keys_dot] at h2
  have h3 : |toll L σ (fun n h => price L Ψ n h (σ n h) - φ n h (σ n h) ⬝ᵥ w) N h₀| ≤ N * ζ := by
    have u := toll_le (L := L) (π := σ) (N := N) (h₀ := h₀) (e := fun n h => price L Ψ n h (σ n h) - φ n h (σ n h) ⬝ᵥ w) (e' := fun _ _ => ζ) (fun n h hh => (abs_le.1 (R.read n h _ (some_way hh))).2) N h₀ .start
    have l := toll_le (L := L) (π := σ) (N := N) (h₀ := h₀) (e := fun _ _ => -ζ) (e' := fun n h => price L Ψ n h (σ n h) - φ n h (σ n h) ⬝ᵥ w) (fun n h hh => (abs_le.1 (R.read n h _ (some_way hh))).1) N h₀ .start
    rw [toll_const] at u l; exact abs_le.2 ⟨by linarith, u⟩
  have h4 := LifeList.off_le (M.pos hv hh) (m 0 h) w (keys L φ N h₀ σ)
  rw [h2] at h3
  rw [show earn L σ N h₀ - said L Ψ φ N h₀ m σ h = keys L φ N h₀ σ ⬝ᵥ (m 0 h - w) - (Ψ N h₀ - earn L σ N h₀ - keys L φ N h₀ σ ⬝ᵥ w) by rw [said, dotProduct_sub]; ring]
  exact (abs_sub _ _).trans (add_le_add h4 h3)

/-- The mean of what is read off the record when the life is over. -/
noncomputable def atEnd (L : Life H A O) (π : ℕ → H → A) (F : H → ℝ) : ℕ → H → ℝ
  | 0, h => F h
  | n + 1, h => ∑ o, L.p h (π n h) o * atEnd L π F n (L.next h (π n h) o)

lemma atEnd_le {F G : H → ℝ} (hF : ∀ h, Some L N h₀ 0 h → F h ≤ G h) : ∀ n h, Some L N h₀ n h → atEnd L π F n h ≤ atEnd L π G n h
  | 0, h, hh => hF h hh
  | n + 1, h, hh => sum_le_sum fun o _ => by
    rcases (L.nn h (π n h) o).eq_or_lt with e | e
    · rw [← e, zero_mul, zero_mul]
    · exact mul_le_mul_of_nonneg_left (atEnd_le hF n _ (hh.next trivial e)) e.le

lemma atEnd_lin (F : H → ℝ) (a b : ℝ) : ∀ n h, atEnd L π (fun h => a * F h + b) n h = a * atEnd L π F n h + b
  | 0, _ => rfl
  | n + 1, h => by
    simp only [atEnd, atEnd_lin F a b n, mul_add, sum_add_distrib, one_mean, mul_sum]
    congr 1; exact sum_congr rfl fun o _ => by ring

lemma atEnd_nonneg {F : H → ℝ} (hF : ∀ h, Some L N h₀ 0 h → 0 ≤ F h) (n h) (hh : Some L N h₀ n h) : 0 ≤ atEnd L π F n h := by
  have h1 := atEnd_le (π := π) hF n h hh
  have h2 := atEnd_lin (L := L) (π := π) (fun _ => 0) 0 0 n h
  simp only [mul_zero, add_zero, zero_mul] at h2
  rwa [h2] at h1

lemma atEnd_root {F G : H → ℝ} (hF : ∀ h, Some L N h₀ 0 h → 0 ≤ F h) (hG : ∀ h, Some L N h₀ 0 h → 0 ≤ G h) : ∀ n h, Some L N h₀ n h → atEnd L π (fun h => √(F h) * √(G h)) n h ≤ √(atEnd L π F n h) * √(atEnd L π G n h)
  | 0, h, _ => le_rfl
  | n + 1, h, hh => by
    have nn : ∀ {F : H → ℝ}, (∀ h, Some L N h₀ 0 h → 0 ≤ F h) → ∀ o, 0 ≤ L.p h (π n h) o * atEnd L π F n (L.next h (π n h) o) := fun hF o => by
      rcases (L.nn h (π n h) o).eq_or_lt with e | e
      · rw [← e, zero_mul]
      · exact mul_nonneg e.le (atEnd_nonneg hF n _ (hh.next trivial e))
    refine le_trans (sum_le_sum fun o _ => ?_) (Real.sum_sqrt_mul_sqrt_le univ (nn hF) (nn hG))
    rcases (L.nn h (π n h) o).eq_or_lt with e | e
    · rw [← e]; simp
    · rw [Real.sqrt_mul e.le, Real.sqrt_mul e.le, mul_mul_mul_comm, Real.mul_self_sqrt e.le]
      exact mul_le_mul_of_nonneg_left (atEnd_root hF hG n _ (hh.next trivial e)) e.le

variable (k) in
/-- How far off the weights are in the mean, in the filter's measure: their size, chance once for each nat, and what isn't read. -/
noncomputable def off (ζ Y S B v : ℝ) (N : ℕ) : ℝ := S ^ 2 + ((Y + ζ) ^ 2 * nats k B v N + 2 * N * ζ ^ 2) / v

/-- Whoever acts. -/
lemma Memory.energy_mean [Nonempty k] (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) (hY : 0 < Y) (hζ : 0 ≤ ζ) (hB0 : 0 ≤ B) (R : Reads L Ψ φ N h₀ w ζ Y S B) (π : ℕ → H → A) :
    atEnd L π (fun h => Belief.energy (P 0 h) (m 0 h) w) N h₀ ≤ off k ζ Y S B v N := by
  have h1 : ∀ n h, Some L N h₀ n h → atEnd L π (fun h => Real.exp (stake P m w ζ Y S v N 0 h)) n h ≤ Real.exp (stake P m w ζ Y S v N n h) := by
    intro n
    induction n with
    | zero => exact fun h _ => le_rfl
    | succ n ih =>
      intro h hh
      refine le_trans (sum_le_sum fun o _ => ?_) (stake_step M hv hY hζ R hh (π n h))
      rcases (L.nn h (π n h) o).eq_or_lt with e | e
      · rw [← e, zero_mul, zero_mul]
      · exact mul_le_mul_of_nonneg_left (ih _ (hh.next trivial e)) e.le
  have h2 : Real.exp (stake P m w ζ Y S v N N h₀) ≤ 1 := Real.exp_le_one_iff.2 (by
    simp only [stake, M.P0, M.m0, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 R.weight))
  have hc : 0 < 4 * Y ^ 2 / v := by positivity
  have h3 := atEnd_le (π := π) (F := fun h => Belief.energy (P 0 h) (m 0 h) w) (G := fun h => 4 * Y ^ 2 / v * Real.exp (stake P m w ζ Y S v N 0 h) + (off k ζ Y S B v N - 4 * Y ^ 2 / v)) (fun h hh => by
    have a1 := Real.add_one_le_exp (stake P m w ζ Y S v N 0 h)
    have a2 := mul_le_mul_of_nonneg_left (M.nats_le hv hB0 R.key hh) (by positivity : 0 ≤ (Y + ζ) ^ 2 / v)
    have a3 : 4 * Y ^ 2 / v * stake P m w ζ Y S v N 0 h = Belief.energy (P 0 h) (m 0 h) w - S ^ 2 + (Y + ζ) ^ 2 / v * Real.log (P 0 h).det - 2 * ζ ^ 2 / v * N := by
      rw [stake, ← mul_assoc, show 4 * Y ^ 2 / v * (v / (4 * Y ^ 2)) = 1 by field_simp, one_mul]; push_cast; ring
    have a4 := mul_le_mul_of_nonneg_left a1 hc.le
    have a5 : off k ζ Y S B v N = S ^ 2 + (Y + ζ) ^ 2 / v * nats k B v N + 2 * ζ ^ 2 / v * N := by rw [off]; ring
    rw [a5]; linarith) N h₀ .start
  rw [atEnd_lin] at h3
  have := mul_le_mul_of_nonneg_left ((h1 N h₀ .start).trans h2) hc.le
  linarith

/-- **One life on any agent, in the mean.** One product: `off` times the length left (`Memory.wide`: the least of `|keys σ - y|² + v s` over mixes `y` of the keys met), and what isn't read. -/
theorem life_says [Nonempty k] (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) (hY : 0 < Y) (hζ : 0 ≤ ζ) (hB0 : 0 ≤ B) (R : Reads L Ψ φ N h₀ w ζ Y S B) (h0 : ∀ h, Ψ 0 h = 0) (π σ : ℕ → H → A) :
    atEnd L π (fun h => |earn L σ N h₀ - said L Ψ φ N h₀ m σ h|) N h₀ ≤ √(off k ζ Y S B v N) * √(atEnd L π (fun h => keys L φ N h₀ σ ⬝ᵥ P 0 h *ᵥ keys L φ N h₀ σ) N h₀) + N * ζ := by
  have h1 := atEnd_le (π := π) (F := fun h => |earn L σ N h₀ - said L Ψ φ N h₀ m σ h|) (G := fun h => 1 * (√(Belief.energy (P 0 h) (m 0 h) w) * √(keys L φ N h₀ σ ⬝ᵥ P 0 h *ᵥ keys L φ N h₀ σ)) + N * ζ)
    (fun h hh => by rw [one_mul]; exact way_says M hv R h0 σ hh) N h₀ .start
  rw [atEnd_lin, one_mul] at h1
  have h2 := atEnd_root (π := π) (F := fun h => Belief.energy (P 0 h) (m 0 h) w) (G := fun h => keys L φ N h₀ σ ⬝ᵥ P 0 h *ᵥ keys L φ N h₀ σ)
    (fun h hh => Gaussian.form_nonneg (M.pos hv hh).inv _) (fun h hh => Gaussian.form_nonneg (M.pos hv hh) _) N h₀ .start
  have h3 := mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt (M.energy_mean hv hY hζ hB0 R π)) (Real.sqrt_nonneg (atEnd L π (fun h => keys L φ N h₀ σ ⬝ᵥ P 0 h *ᵥ keys L φ N h₀ σ) N h₀))
  linarith

/-- Such a record is there for any world and keys: write the memory beside it. Chances, pay and what comes next stay as they were. -/
theorem memory_exists (L : Life H A O) (Ψ : ℕ → H → ℝ) (φ : ℕ → H → A → k → ℝ) (v : ℝ) (N : ℕ) (h₀ : H) : ∃ (L' : Life (H × ℕ × Matrix k k ℝ × (k → ℝ)) A O) (x₀ : H × ℕ × Matrix k k ℝ × (k → ℝ)) (P : ℕ → H × ℕ × Matrix k k ℝ × (k → ℝ) → Matrix k k ℝ) (m : ℕ → H × ℕ × Matrix k k ℝ × (k → ℝ) → k → ℝ),
    x₀.1 = h₀ ∧ (∀ x a o, L'.p x a o = L.p x.1 a o ∧ L'.pay x a o = L.pay x.1 a o ∧ (L'.next x a o).1 = L.next x.1 a o) ∧ Memory L' (fun n x => Ψ n x.1) (fun n x => φ n x.1) v N x₀ P m := by
  let L' : Life (H × ℕ × Matrix k k ℝ × (k → ℝ)) A O :=
    { p := fun x => L.p x.1, pay := fun x => L.pay x.1, nn := fun x => L.nn x.1, one := fun x => L.one x.1
      next := fun x a o => (L.next x.1 a o, x.2.1 - 1, Belief.stepP v (φ (x.2.1 - 1) x.1 a) x.2.2.1,
        x.2.2.2 + (shown L Ψ (x.2.1 - 1) x.1 a o - φ (x.2.1 - 1) x.1 a ⬝ᵥ x.2.2.2) • Belief.gain v x.2.2.1 (φ (x.2.1 - 1) x.1 a)) }
  have clock : ∀ {n x}, Some L' N (h₀, N, 1, 0) n x → x.2.1 = n := fun h => by
    induction h with
    | start => rfl
    | next _ _ _ ih => change _ - 1 = _; rw [ih]; rfl
  refine ⟨L', (h₀, N, 1, 0), fun _ x => x.2.2.1, fun _ x => x.2.2.2, rfl, fun _ _ _ => ⟨rfl, rfl, rfl⟩, rfl, rfl, fun n x a o hx _ => ?_, fun n x a o hx _ => ?_⟩
  · change Belief.stepP v (φ (x.2.1 - 1) x.1 a) x.2.2.1 = _; rw [clock hx]; rfl
  · change x.2.2.2 + (shown L Ψ (x.2.1 - 1) x.1 a o - φ (x.2.1 - 1) x.1 a ⬝ᵥ x.2.2.2) • Belief.gain v x.2.2.1 (φ (x.2.1 - 1) x.1 a) = _; rw [clock hx]; rfl
end Filter

/-! ### No chance: doubt alone, and what it must cost -/

section Sure
variable {k : Type*} [Fintype k]

/-- The keys met span `U`; `m` fits all that was shown and holds nothing that wasn't met. The record settles it. The filter's limit as `v` goes to nought. -/
structure Fitted (L : Life H A O) (Ψ : ℕ → H → ℝ) (φ : ℕ → H → A → k → ℝ) (N : ℕ) (h₀ : H) (U : ℕ → H → Submodule ℝ (k → ℝ)) (m : ℕ → H → k → ℝ) : Prop where
  U0 : U N h₀ = ⊥
  grow : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → U n (L.next h a o) = U (n + 1) h ⊔ ℝ ∙ φ n h a
  only : ∀ n h, Some L N h₀ n h → m n h ∈ U n h
  keep : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → ∀ x ∈ U (n + 1) h, x ⬝ᵥ m n (L.next h a o) = x ⬝ᵥ m (n + 1) h
  fit : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → φ n h a ⬝ᵥ m n (L.next h a o) = shown L Ψ n h a o

variable {L : Life H A O} {Ψ : ℕ → H → ℝ} {φ : ℕ → H → A → k → ℝ} {S B : ℝ} {N : ℕ} {h₀ : H} {U : ℕ → H → Submodule ℝ (k → ℝ)} {m : ℕ → H → k → ℝ} {w : k → ℝ} {π σ : ℕ → H → A}

lemma sure_price (hw : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → shown L Ψ n h a o = φ n h a ⬝ᵥ w) {n h a} (hh : Some L N h₀ (n + 1) h) : price L Ψ n h a = φ n h a ⬝ᵥ w := by
  rw [show price L Ψ n h a = ∑ o, L.p h a o * shown L Ψ n h a o by simp only [shown, price, mul_sub, sum_sub_distrib, one_mean], ← one_mean (L := L) h a (φ n h a ⬝ᵥ w)]
  refine sum_congr rfl fun o _ => ?_
  rcases (L.nn h a o).eq_or_lt with e | e
  · rw [← e, zero_mul, zero_mul]
  · rw [hw n h a o hh e]

lemma Fitted.right (M : Fitted L Ψ φ N h₀ U m) (hw : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → shown L Ψ n h a o = φ n h a ⬝ᵥ w) : ∀ {n h}, Some L N h₀ n h → ∀ x ∈ U n h, x ⬝ᵥ m n h = x ⬝ᵥ w
  | _, _, .start, x, hx => by rw [M.U0, Submodule.mem_bot] at hx; simp [hx]
  | _, _, .next (n := n) (h := h) (a := a) (o := o) hh _ hp, x, hx => by
    rw [M.grow _ _ _ _ hh hp, Submodule.mem_sup] at hx
    obtain ⟨y, hy, z, hz, rfl⟩ := hx
    obtain ⟨c, rfl⟩ := Submodule.mem_span_singleton.1 hz
    rw [add_dotProduct, add_dotProduct, smul_dotProduct, smul_dotProduct, M.keep _ _ _ _ hh hp y hy, M.right hw hh y hy, M.fit _ _ _ _ hh hp, hw _ _ _ _ hh hp]

open Classical in
/-- **A key is new at most `d` times in a life.** -/
lemma Fitted.new_keys (M : Fitted L Ψ φ N h₀ U m) : ∀ n h, Some L N h₀ n h → toll L π (fun n h => if φ n h (π n h) ∈ U (n + 1) h then 0 else 1) n h ≤ (Fintype.card k : ℝ) - Module.finrank ℝ (U n h)
  | 0, h, _ => by
    have := Submodule.finrank_le (U 0 h); rw [Module.finrank_fintype_fun_eq_card] at this
    rw [toll, sub_nonneg]; exact_mod_cast this
  | n + 1, h, hh => by
    set V := U (n + 1) h ⊔ ℝ ∙ φ n h (π n h) with hV
    have h2 : ∑ o, L.p h (π n h) o * toll L π (fun n h => if φ n h (π n h) ∈ U (n + 1) h then 0 else 1) n (L.next h (π n h) o) ≤ (Fintype.card k : ℝ) - Module.finrank ℝ V := by
      rw [← one_mean (L := L) h (π n h) ((Fintype.card k : ℝ) - _)]
      refine sum_le_sum fun o _ => ?_
      rcases (L.nn h (π n h) o).eq_or_lt with e | e
      · rw [← e, zero_mul, zero_mul]
      · have := M.new_keys n _ (hh.next trivial e)
        rw [M.grow _ _ _ _ hh e] at this
        exact mul_le_mul_of_nonneg_left this e.le
    rw [toll]
    split_ifs with hi
    · rw [hV, sup_eq_left.2 ((Submodule.span_singleton_le_iff_mem _ _).2 hi)] at h2; linarith
    · have h3 : U (n + 1) h < V := lt_of_le_of_ne le_sup_left fun e => hi (by rw [e]; exact Submodule.mem_sup_right (Submodule.mem_span_singleton_self _))
      have h4 : (Module.finrank ℝ (U (n + 1) h) : ℝ) + 1 ≤ Module.finrank ℝ V := by exact_mod_cast Submodule.finrank_lt_finrank_of_lt h3
      linarith

open Classical in
/-- For a `Raised` agent, which is told `w`; on the record: `HeldPlan.sure`. **Without chance doubt is paid once for each direction of keys**, not for each act, and no length of life is in it. The doubt is `S √B` on a key that is no mix of those met, nought on the others. -/
theorem sure_life (M : Fitted L Ψ φ N h₀ U m) (h0 : ∀ h, Ψ 0 h = 0) (hw : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → shown L Ψ n h a o = φ n h a ⬝ᵥ w) (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S) (hB : ∀ n h a, φ n h a ⬝ᵥ φ n h a ≤ B)
    {D : ℕ → H → ℝ} (hR : Raised L (fun n h a => φ n h a ⬝ᵥ m (n + 1) h) (fun n h a => S * √B * if φ n h a ∈ U (n + 1) h then 0 else 1) D π) (σ : ℕ → H → A) :
    earn L σ N h₀ - earn L π N h₀ ≤ 2 * (S * √B * Fintype.card k) := by
  have h1 := raised_behind (ε := fun _ _ => 0) (N := N) (h₀ := h₀) (σ := σ) h0 hR (fun n h a hh => by
    rw [sure_price hw hh, add_zero]
    split_ifs with hi
    · rw [M.right hw hh _ hi]; simp
    · rw [mul_one, ← dotProduct_sub]
      have a1 := M.right hw hh _ (M.only _ _ hh)
      have a2 : (w - m (n + 1) h) ⬝ᵥ (w - m (n + 1) h) ≤ S ^ 2 := by
        have a3 : (0 : ℝ) ≤ m (n + 1) h ⬝ᵥ m (n + 1) h := sum_nonneg fun _ _ => mul_self_nonneg _
        simp only [dotProduct_sub, sub_dotProduct, dotProduct_comm w (m (n + 1) h)]; linarith
      have a4 := sum_mul_sq_le_sq_mul_sq univ (φ n h a) (w - m (n + 1) h)
      have a5 : (0 : ℝ) ≤ φ n h a ⬝ᵥ φ n h a := sum_nonneg fun _ _ => mul_self_nonneg _
      have hB0 := a5.trans (hB n h a)
      refine abs_le_of_sq_le_sq ?_ (by positivity)
      rw [mul_pow, Real.sq_sqrt hB0]
      have a6 := mul_le_mul (hB n h a) a2 (sum_nonneg fun _ _ => mul_self_nonneg _) hB0
      simp only [dotProduct, ← sq] at a4 a6 ⊢; linarith)
  have h2 := M.new_keys (π := π) N h₀ .start
  rw [M.U0, finrank_bot, Nat.cast_zero, sub_zero] at h2
  have z : ∀ τ : ℕ → H → A, toll L τ (fun _ _ => (0 : ℝ)) N h₀ = 0 := fun τ => by rw [toll_const, mul_zero]
  rw [z, z, toll_mul (S * √B) (e := fun n h => if φ n h (π n h) ∈ U (n + 1) h then 0 else 1)] at h1
  have := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ S * √B)
  linarith

/-! ### The plain write -/

section Plain
variable [DecidableEq k] {β : ℝ} {T : ℕ → H → Matrix k k ℝ}

/-- **The plain write**: weights move along the key by `β` times what the act showed amiss. `T` is what is left of a key after the writes; the plain write doesn't hold it, a doubt has to. -/
structure Plain (L : Life H A O) (Ψ : ℕ → H → ℝ) (φ : ℕ → H → A → k → ℝ) (β : ℝ) (N : ℕ) (h₀ : H) (T : ℕ → H → Matrix k k ℝ) (m : ℕ → H → k → ℝ) : Prop where
  T0 : T N h₀ = 1
  m0 : m N h₀ = 0
  writeT : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → T n (L.next h a o) = T (n + 1) h - β • vecMulVec (T (n + 1) h *ᵥ φ n h a) (φ n h a)
  writem : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → m n (L.next h a o) = m (n + 1) h + (β * (shown L Ψ n h a o - φ n h a ⬝ᵥ m (n + 1) h)) • φ n h a

lemma less_key (Q : Matrix k k ℝ) (f x : k → ℝ) (β : ℝ) : (Q - β • vecMulVec (Q *ᵥ f) f) *ᵥ x = Q *ᵥ (x - (β * (f ⬝ᵥ x)) • f) := by
  rw [Matrix.sub_mulVec, mulVec_sub, mulVec_smul]
  congr 1
  ext i; simp only [mulVec, dotProduct, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul, Pi.smul_apply, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun l _ => by ring

lemma Plain.off (M : Plain L Ψ φ β N h₀ T m) (hw : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → shown L Ψ n h a o = φ n h a ⬝ᵥ w) : ∀ {n h}, Some L N h₀ n h → ∀ x, x ⬝ᵥ (w - m n h) = T n h *ᵥ x ⬝ᵥ w
  | _, _, .start, x => by rw [M.m0, M.T0, sub_zero, one_mulVec]
  | _, _, .next (n := n) (h := h) (a := a) (o := o) hh _ hp, x => by
    rw [M.writeT _ _ _ _ hh hp, less_key, ← M.off hw hh, M.writem _ _ _ _ hh hp, hw _ _ _ _ hh hp]
    simp only [dotProduct_sub, dotProduct_add, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_comm x (φ n h a)]; ring

/-- What is left of all keys, squared. -/
noncomputable def left (Q : Matrix k k ℝ) : ℝ := ∑ i, Q i ⬝ᵥ Q i

lemma left_step (Q : Matrix k k ℝ) (f : k → ℝ) (hβ : 0 ≤ β) (hf : β * (f ⬝ᵥ f) ≤ 1) : left (Q - β • vecMulVec (Q *ᵥ f) f) + β * (Q *ᵥ f ⬝ᵥ Q *ᵥ f) ≤ left Q := by
  have h1 : left (Q - β • vecMulVec (Q *ᵥ f) f) = left Q - 2 * β * (Q *ᵥ f ⬝ᵥ Q *ᵥ f) + β * (β * (f ⬝ᵥ f)) * (Q *ᵥ f ⬝ᵥ Q *ᵥ f) := by
    have : ∀ i, (Q - β • vecMulVec (Q *ᵥ f) f) i = Q i - (β * (Q *ᵥ f) i) • f := fun i => by ext j; simp [vecMulVec_apply, mul_assoc]
    simp only [left, this, sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm f]
    rw [show (Q *ᵥ f ⬝ᵥ Q *ᵥ f) = ∑ i, (Q *ᵥ f) i * (Q *ᵥ f) i from rfl, mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    rw [show Q i ⬝ᵥ f = (Q *ᵥ f) i from rfl]; ring
  have h2 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hf hβ) (sum_nonneg fun i _ => mul_self_nonneg ((Q *ᵥ f) i) : 0 ≤ Q *ᵥ f ⬝ᵥ Q *ᵥ f)
  rw [mul_one] at h2; change β * (β * (f ⬝ᵥ f)) * (Q *ᵥ f ⬝ᵥ Q *ᵥ f) ≤ β * (Q *ᵥ f ⬝ᵥ Q *ᵥ f) at h2
  rw [h1]; linarith

lemma Plain.spent (M : Plain L Ψ φ β N h₀ T m) (hβ : 0 ≤ β) (hf : ∀ n h a, β * (φ n h a ⬝ᵥ φ n h a) ≤ 1) : ∀ n h, Some L N h₀ n h → toll L π (fun n h => β * (T (n + 1) h *ᵥ φ n h (π n h) ⬝ᵥ T (n + 1) h *ᵥ φ n h (π n h))) n h ≤ left (T n h)
  | 0, h, _ => sum_nonneg fun _ _ => sum_nonneg fun _ _ => mul_self_nonneg _
  | n + 1, h, hh => by
    have h1 := left_step (T (n + 1) h) (φ n h (π n h)) hβ (hf n h (π n h))
    have h2 : ∑ o, L.p h (π n h) o * toll L π (fun n h => β * (T (n + 1) h *ᵥ φ n h (π n h) ⬝ᵥ T (n + 1) h *ᵥ φ n h (π n h))) n (L.next h (π n h) o) ≤ left (T (n + 1) h - β • vecMulVec (T (n + 1) h *ᵥ φ n h (π n h)) (φ n h (π n h))) := by
      rw [← one_mean (L := L) h (π n h) (left _)]
      refine sum_le_sum fun o _ => ?_
      rcases (L.nn h (π n h) o).eq_or_lt with e | e
      · rw [← e, zero_mul, zero_mul]
      · have := M.spent hβ hf n _ (hh.next trivial e)
        rw [M.writeT _ _ _ _ hh e] at this
        exact mul_le_mul_of_nonneg_left this e.le
    rw [toll]; linarith

/-- For a `Raised` agent, which is told `w`; on the record: `HeldPlan.by_clock`. **The plain write, no chance, with its own doubt beside it**: `√N` where the fit has `d`. The doubt is what is left of the key, `S |T x|`. -/
theorem plain_life (M : Plain L Ψ φ β N h₀ T m) (h0 : ∀ h, Ψ 0 h = 0) (hw : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → shown L Ψ n h a o = φ n h a ⬝ᵥ w) (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S) (hβ : 0 < β) (hf : ∀ n h a, β * (φ n h a ⬝ᵥ φ n h a) ≤ 1)
    {D : ℕ → H → ℝ} (hR : Raised L (fun n h a => φ n h a ⬝ᵥ m (n + 1) h) (fun n h a => S * √(T (n + 1) h *ᵥ φ n h a ⬝ᵥ T (n + 1) h *ᵥ φ n h a)) D π) (σ : ℕ → H → A) :
    earn L σ N h₀ - earn L π N h₀ ≤ 2 * (S * √(N * (Fintype.card k / β))) := by
  have nn : ∀ x : k → ℝ, 0 ≤ x ⬝ᵥ x := fun x => sum_nonneg fun _ _ => mul_self_nonneg _
  have h1 := raised_behind (ε := fun _ _ => 0) (N := N) (h₀ := h₀) (σ := σ) h0 hR (fun n h a hh => by
    rw [sure_price hw hh, add_zero, ← dotProduct_sub, M.off hw hh]
    refine abs_le_of_sq_le_sq ?_ (mul_nonneg hS0 (Real.sqrt_nonneg _))
    rw [mul_pow, Real.sq_sqrt (nn _), mul_comm]
    refine le_trans ?_ (mul_le_mul_of_nonneg_left hS (nn _))
    have := sum_mul_sq_le_sq_mul_sq univ (T (n + 1) h *ᵥ φ n h a) w
    simpa only [dotProduct, sq] using this)
  have h2 := M.spent (π := π) hβ.le hf N h₀ .start
  rw [toll_mul, M.T0, show left (1 : Matrix k k ℝ) = Fintype.card k by simp [left, dotProduct, Matrix.one_apply], ← le_div_iff₀' hβ] at h2
  have h3 := toll_root (L := L) (π := π) (N := N) (h₀ := h₀) (fun n h _ => nn (T (n + 1) h *ᵥ φ n h (π n h))) h2 (by positivity)
  have z : ∀ τ : ℕ → H → A, toll L τ (fun _ _ => (0 : ℝ)) N h₀ = 0 := fun τ => by rw [toll_const, mul_zero]
  rw [z, z, toll_mul S] at h1
  have := mul_le_mul_of_nonneg_left h3 hS0
  linarith
end Plain
end Sure

section Signs
open UntilWrong OneCourse

/-- Pay is 1 at most. -/
lemma signs_most {m : ℕ} (hm : 0 < m) (π : List (Step ℕ Bool) → ℕ → Bool) (k : ℕ) (hk : ∀ R θ, ave k (fun θ => (coins m (1 / 2) (by norm_num) le_rfl θ).mean π (tot Step.r) (k * m) R (k * m)) θ ≤ tot Step.r R + (k * m : ℕ) - k / 2) :
    ∀ i, i ≤ m → ∀ R θ, ave k (fun θ => (coins m (1 / 2) (by norm_num) le_rfl θ).mean π (tot Step.r) (k * m + i) R (k * m + i)) θ ≤ tot Step.r R + (k * m + i : ℕ) - k / 2 ∧
      (0 < i → ave k (fun θ => (coins m (1 / 2) (by norm_num) le_rfl θ).mean π (tot Step.r) (k * m + i) R (k * m + i)) θ ≤ tot Step.r R + (k * m + i : ℕ) - k / 2 - if π R (k * m + i) = θ k then 0 else 1)
  | 0, _, R, θ => ⟨by simpa using hk R θ, fun h => absurd h (lt_irrefl 0)⟩
  | i + 1, hi, R, θ => by
    have hc : (k * m + (i + 1) - 1) / m = k := by
      rw [show k * m + (i + 1) - 1 = i + k * m by omega, Nat.add_mul_div_right _ _ hm, Nat.div_eq_of_lt (by omega), zero_add]
    have hc' : (k * m + i) / m = k := hc
    set a := π R (k * m + (i + 1)) with ha
    obtain ⟨r, hr⟩ : ∃ r : ℝ, r = 1 - if a = θ k then 0 else 1 := ⟨_, rfl⟩
    have hstep : ave k (fun θ => (coins m (1 / 2) (by norm_num) le_rfl θ).mean π (tot Step.r) (k * m + (i + 1)) R (k * m + (i + 1))) θ =
        ave k (fun θ => (coins m (1 / 2) (by norm_num) le_rfl θ).mean π (tot Step.r) (k * m + i) (⟨k * m + (i + 1), a, r, k * m + i⟩ :: R) (k * m + i)) θ := by
      refine ave_congr k _ fun θ' h' => ?_
      rw [show k * m + (i + 1) = (k * m + i) + 1 by ring, World.mean]
      have ha' : π R (k * m + i + 1) = a := rfl
      simp only [Fintype.sum_bool, World.step, coins, hc', ha', Nat.add_sub_cancel, h' k le_rfl]
      by_cases hs : a = θ k
      · rw [hr]; simp only [hs, ite_true, Bool.false_eq_true, ite_false]; norm_num
      · rw [hr]; simp only [hs, ite_true, Bool.false_eq_true, ite_false]; norm_num
    have h1 := (signs_most hm π k hk i (by omega) (⟨k * m + (i + 1), a, r, k * m + i⟩ :: R) θ).1
    rw [tot_cons] at h1
    rw [hstep]; push_cast at h1 ⊢
    have h2 : ave k (fun θ => (coins m (1 / 2) (by norm_num) le_rfl θ).mean π (tot Step.r) (k * m + i) (⟨k * m + (i + 1), a, r, k * m + i⟩ :: R) (k * m + i)) θ ≤ tot Step.r R + (k * m + (i + 1)) - k / 2 - if a = θ k then 0 else 1 := by
      linarith
    refine ⟨h2.trans ?_, fun _ => h2⟩
    split_ifs <;> linarith

lemma signs_all {m : ℕ} (hm : 0 < m) (π : List (Step ℕ Bool) → ℕ → Bool) : ∀ (d : ℕ) R θ,
    ave d (fun θ => (coins m (1 / 2) (by norm_num) le_rfl θ).mean π (tot Step.r) (d * m) R (d * m)) θ ≤ tot Step.r R + (d * m : ℕ) - d / 2
  | 0, R, θ => by simp [ave, World.mean]
  | d + 1, R, θ => by
    have h := fun b => (signs_most hm π d (signs_all hm π d) m le_rfl R (Function.update θ d b)).2 hm
    have h1 := h true
    have h2 := h false
    rw [Function.update_self] at h1 h2
    rw [ave, show (d + 1) * m = d * m + m by ring]
    push_cast at h1 h2 ⊢
    cases hb : π R (d * m + m) <;> simp only [hb, ite_true, ite_false, reduceCtorEq] at h1 h2 <;> linarith

/-- **What doubt must cost, without any chance.** `d` signs, `m` acts for each, 1 for the right call and 0 for the wrong. Whoever acts and however large `m`, half of what a wrong call costs is lost for each sign, against an agent that is told.
Read with a key for each sign this is doubt. Read with keys that don't tell the signs apart, and `m = 1`, it is what isn't read: `N ζ` with `ζ = 1/2`. -/
theorem signs {m : ℕ} (hm : 0 < m) (π : List (Step ℕ Bool) → ℕ → Bool) (d : ℕ) (θ₀ : ℕ → Bool) :
    (d : ℝ) / 2 ≤ ave d (fun θ => (coins m (1 / 2) (by norm_num) le_rfl θ).mean (fun _ x => θ ((x - 1) / m)) (tot Step.r) (d * m) [] (d * m) - (coins m (1 / 2) (by norm_num) le_rfl θ).mean π (tot Step.r) (d * m) [] (d * m)) θ₀ := by
  have h := signs_all hm π d [] θ₀
  have e : (fun θ => (coins m (1 / 2) (by norm_num) le_rfl θ).mean (fun _ x => θ ((x - 1) / m)) (tot Step.r) (d * m) [] (d * m) - (coins m (1 / 2) (by norm_num) le_rfl θ).mean π (tot Step.r) (d * m) [] (d * m)) =
      fun θ => 1 * (fun _ => ((d * m : ℕ) : ℝ)) θ + -1 * (coins m (1 / 2) (by norm_num) le_rfl θ).mean π (tot Step.r) (d * m) [] (d * m) := by
    funext θ; rw [told_coins]; simp; ring
  rw [e, ave_lin, ave_const]
  rw [tot_nil] at h; linarith
end Signs
end Account
end Bamdp

#print axioms Bamdp.Account.account
#print axioms Bamdp.Account.behind
#print axioms Bamdp.Account.raised_exists
#print axioms Bamdp.Account.raised_behind
#print axioms Bamdp.Account.one_life
#print axioms Bamdp.Account.Memory.wide
#print axioms Bamdp.Account.Memory.wide_met
#print axioms Bamdp.Account.way_says
#print axioms Bamdp.Account.Memory.energy_mean
#print axioms Bamdp.Account.life_says
#print axioms Bamdp.Account.memory_exists
#print axioms Bamdp.Account.Fitted.new_keys
#print axioms Bamdp.Account.sure_life
#print axioms Bamdp.Account.plain_life
#print axioms Bamdp.Account.signs
