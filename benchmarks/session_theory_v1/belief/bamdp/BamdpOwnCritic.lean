import BamdpLists

/-!
# An agent that is its own plan

The agent takes one way now, and then goes on as itself. What stands for the tree is one function of the record and of the episodes lived, `W m h`: a critic, of what is still to be lost. The agent goes by the way with the least of `lacks now + the mean of W after` (`now`, `Follows`). All about known moves. `cert` is what isn't known at a record: what the way that is best by the mean loses. `N` is how long it lives; the agent isn't told.

**In short.** Let the critic be the least of two: what living as long again by the mean loses, and what its own best way now and itself next lose (`Own`). There is one such critic (`own_one` in `review/untilwrong/UntilWrongOwnCritic.lean`), and every agent that takes its least way is within a log of every agent, in every body with finitely many ways. An agent that counts on its later selves alone can be as bad as one likes. An error of the critic can add up over the whole life where it is too low by as much as isn't known at the record, however small a factor of the critic that is; one factor too high costs that factor at most.

## 1. The agent that counts on itself

* `goes_at_once`, `own_fails`: **to count on the later selves alone is bad.** The selves look as far ahead as they have lived, so the horizon moves. The failure isn't that no one asks as each leaves it to the next. It is the other way: each knows that the next will go, and pay for it, so it is no dearer to go now. In a `dare` that seems bad enough all go in the first episode, where to stay would have cost next to nothing. For any `K`, `L` all such agents lose more than `K` times what another does, for all lengths up to `L`. There are such agents (`selves_are`). They count on no one after some last episode `S`, any `S` from some on.
* `Own`, `own_near`, `own_agent`: **the least change that mends it**: `W` is the least of `(m + 1) cert` and of its own best way. The solution gives an agent within `9 e² (log₂ N + 3)` of any agent. No tree, no list; the depth is in `(m + 1) cert`. One exists (`own_is`): use the equation again and again on a critic that says `0`.
* `one_end`, `ends_at_doublings`, `ends_at_losses`: **or let the horizon stand still.** Selves with one end in common live the best plan to it, all of them; that is backward induction. With ends at the doublings of the length they are within `log₂ N + 3` of any agent, with ends where the least loss from the start has doubled within `4`, with no log. `ends_are`: they exist. The price is that the stretches must be held beside the belief, and for the `4` be set by the record at the start; it is assumed there that the least loss has no bound, so that it doubles again and again. (The `4` for one agent is `four`, in the reading of `BamdpOneLine`; here it is for every agent of such selves.)

## 2. A critic that is wrong

* `near_by_critic`: any `W` does that is `Sound` with `η < 1` and `Sees` with a small `δ`.
  `Sound`: at each record `W` says no less than its best way now and `W` next, but for a part `r / (m + 1)` of itself and a part `η` of `cert`.
  `Sees`: `W` says no more than `R` times what the best agent loses in `m + 1` more episodes, and `δ` of what living them by the mean does.
  The agent is then within `3 R exp (r + e + r e) / s * (log₂ N + 3)`, `s = 1 - (1 + e) η`. The first is needed only for the agent's own ways, at every record (`Falls`).
* `falls`, `account` are only telescoping, as in `BamdpLossToGo` and `BamdpLadder`. What isn't is `by_critic`: a critic held against `m + 1` more episodes, and not against the true length, is enough, and a share `δ` of living by the mean does not add up over the doublings. It asks nothing about what the critic says after something ELSE was told, for no critic and no class of plans. (For the least own critic that holds as well: `least_own`. For selves that count on themselves alone it isn't settled, and it isn't what fails them: what they say at the start is itself too much, by any factor.)
* `too_low`: **an error by one factor adds up.** The least own critic times any `θ < 1`, the same at every record, has `η = 1` (`least_own`) and is nowhere gloomy. In one and the same `dare`, with any noise up to `1`, each agent that goes by it puts going off for ever, and loses in the end more than any power of the log times what another does. To choose anew does not stop it: each choice is made with the same error. So `η < 1` can't be `η ≤ 1`, and an error of the critic itself may not pass one `cert` (`short_fails` in the review; under `cert / 4`, of either sign, does: `near_own`).
* `too_high`: the same factor `κ ≥ 1` everywhere costs that factor at most.
* `δ` can't be `1` either: one ask of the line is the critic `(m + 1) cert`, which is `Sound` (`ahead_sound`, depth `0`) and has `δ = 1`, `R = 0`, and `OneLine.one_ask_fails`.
* `class_sound`: the least over any class of plans that is closed under what is left of a plan is `Sound`. So are lists (`lists_sound`) and trees of any depth (`ahead_sound`). What such an agent can lack is `Sees` alone: it is too gloomy, never too hopeful.

## 3. How many steps

* `steps_fail`: **for every `k` there is a body where `k` steps fail beside `k + 1`.** A prize behind `k + 1` veils: `k + 2` questions, and until all are asked nothing worth while is known. Every agent that plans `k` ways after the one at hand never asks; every one that plans `k + 1` loses little more, a log beside, than to ask all once (`unveiled`). The first loses more than any power of the log times what the second does. So no fixed number of steps does for all bodies; `Own` has none to set.

## Limits

* In `own_fails` and `steps_fail` the bodies change with `K`: it is over bodies, not for one body as `N` grows. `too_low` is one body for all `K` and `N`.
* Whether selves that count on themselves with no last episode exist isn't settled here.
* The log is real for this agent in a model without chance (computed); not proved for a body. That a horizon of `m + 1` episodes has a real log is by hand and computed, for other agents.
* `Own` is an equation, and `W` a function of the whole record. Nothing is said on how to find it, nor how near a learned one comes. `Sound` is what an error of it has to be held to.
* By hand only: selves that look as far as they have lived and then live by the mean go at once too; a critic that is too high at some records and not at others can keep the agent from going for ever.
* Finitely many ways where a least one or a best critic must exist. The rest asks only that the functions be measurable.

Not new in kind: one step of bettering and optimal stopping (`Own` is a stopping problem), bounds by the Bellman error, plans that aren't kept as the horizon moves.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OwnCritic
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone OneLine Lists

/-! ### A critic, and the agent that goes by it -/

section Critic
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ)

/-- One way now, and then what the critic says. `W m h` is any function of the record `h` and of the episodes done, `m`. -/
noncomputable def now (W : ℕ → H → ℝ≥0∞) (m : ℕ) (h : H) (u : U) : ℝ≥0∞ := lacks B M top h u + next B M (W (m + 1)) h u

/-- **The agent**: the way with the least `now`, or within one part in `(m + 1) / e` of it. It isn't told how long it lives. -/
def Follows (W : ℕ → H → ℝ≥0∞) (e : ℝ≥0) (act : ℕ → H → U) : Prop :=
  ∀ m h, now B M top W m h (act m h) ≤ (1 + e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * ⨅ u, now B M top W m h u

/-- **The critic isn't too hopeful**: it says no less than what the best way now and the critic itself next would lose, but for a part `r / (m + 1)` of what it says, and a part `η` of what isn't known. -/
def Sound (W : ℕ → H → ℝ≥0∞) (r η : ℝ≥0) : Prop :=
  ∀ m h, ⨅ u, now B M top W m h u ≤ (1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * W m h + η * cert B M top h

/-- **The critic isn't too gloomy**: after `m ≤ S` episodes it says no more than `R` times what the best agent loses in `m + 1` more, and `δ` of what living them by the mean would. -/
def Sees (W : ℕ → H → ℝ≥0∞) (R δ : ℝ≥0∞) (S : ℕ) : Prop :=
  ∀ m ≤ S, ∀ h, W m h ≤ R * ahead B M top (m + 1) 0 h + δ * ((m + 1 : ℕ) * cert B M top h)

/-- Along the agent's own ways the critic falls by a part `s` of what is lost, but for a part `q / (m + 1)` of itself. -/
def Falls (W : ℕ → H → ℝ≥0∞) (q s : ℝ≥0) (act : ℕ → H → U) : Prop :=
  ∀ m h, s * lacks B M top h (act m h) + next B M (W (m + 1)) h (act m h) ≤ (1 + q * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * W m h

variable {B M top} {W : ℕ → H → ℝ≥0∞} {act : ℕ → H → U} {e r η q s : ℝ≥0} {R δ : ℝ≥0∞}

lemma part_le (m : ℕ) : ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≤ 1 := ENNReal.inv_le_one.2 (by exact_mod_cast Nat.succ_le_succ (Nat.zero_le m))

/-- Who goes by a critic that isn't too hopeful finds that it falls. -/
theorem falls (hc : ∀ h, cert B M top h ≠ ⊤) (hf : Follows B M top W e act) (hs : Sound B M top W r η) (h1 : (1 + e) * η + s ≤ 1) : Falls B M top W (r + e + r * e) s act := fun m h => by
  set i := ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ with hi
  have i1 : i ≤ 1 := part_le m
  set c := cert B M top h with hcd
  set l := lacks B M top h (act m h)
  set N := next B M (W (m + 1)) h (act m h)
  have cl : c ≤ l := iInf_le _ _
  have a1 : l + N ≤ (1 + (r + e + r * e : ℝ≥0) * i) * W m h + (1 + e) * η * c := by
    refine ((hf m h).trans (mul_le_mul_right (hs m h) _)).trans ?_
    have ei : (e : ℝ≥0∞) * i ≤ e := mul_le_of_le_one_right' i1
    have k1 : (1 + e * i) * ((1 + r * i) * W m h + η * c) = (1 + e * i) * (1 + r * i) * W m h + (1 + e * i) * η * c := by ring
    rw [k1]
    refine add_le_add (mul_le_mul_left ?_ _) (by gcongr)
    have : (1 + e * i) * (1 + r * i) = 1 + (r + e + r * e * i) * i := by ring
    have rei : (r : ℝ≥0∞) * e * i ≤ r * e := mul_le_of_le_one_right' i1
    rw [this]; push_cast; gcongr
  obtain ⟨t, ht⟩ : ∃ t : ℝ≥0, s + t = 1 := ⟨1 - s, add_tsub_cancel_of_le (le_trans le_add_self h1)⟩
  have ht' : (s : ℝ≥0∞) + t = 1 := by exact_mod_cast ht
  have h2 : (1 + e) * η ≤ t := by
    have : (1 + e) * η + s ≤ t + s := by rw [add_comm t, ht]; exact h1
    exact (add_le_add_iff_right s).1 this
  have h3 : ((1 : ℝ≥0∞) + e) * η ≤ t := by exact_mod_cast h2
  refine (ENNReal.add_le_add_iff_right (ENNReal.mul_ne_top ENNReal.coe_ne_top (hc h) : (t : ℝ≥0∞) * c ≠ ⊤)).1 ?_
  calc s * l + N + t * c ≤ s * l + N + t * l := by gcongr
    _ = (s + t) * l + N := by ring
    _ = l + N := by rw [ht', one_mul]
    _ ≤ _ := a1.trans (by gcongr)

/-- **The account.** Only telescoping: what is lost, and what the critic says at the end, is what it said at the start, but for its parts. -/
lemma account (ht : Measurable top) (ha : ∀ m, Measurable (act m)) (hF : Falls B M top W q s act) {m₀ : ℕ} (n) : ∀ m, m₀ ≤ m → ∀ h,
    s * lost B M top act n m h + along B M act (W (m + n)) n m h ≤ (1 + q * ((m₀ + 1 : ℕ) : ℝ≥0∞)⁻¹) ^ n * W m h := by
  set c := 1 + q * ((m₀ + 1 : ℕ) : ℝ≥0∞)⁻¹ with hcd
  have ct : c ≠ ⊤ := by have := part_le m₀; finiteness
  have c1 : 1 ≤ c := le_self_add
  induction n with
  | zero => intro m _ h; simp [lost, along]
  | succ n ih =>
    intro m hm h
    have e1 : next B M (fun h => s * lost B M top act n (m + 1) h + along B M act (W (m + 1 + n)) n (m + 1) h) h (act m h) = s * next B M (lost B M top act n (m + 1)) h (act m h) + next B M (along B M act (W (m + 1 + n)) n (m + 1)) h (act m h) := by
      rw [next_add B M ((lost_meas ht ha n (m + 1)).const_mul _), next_mul B M ENNReal.coe_ne_top]
    rw [lost, along, show m + (n + 1) = m + 1 + n by ring, mul_add, add_assoc, ← e1]
    calc _ ≤ c ^ n * (s * lacks B M top h (act m h)) + c ^ n * next B M (W (m + 1)) h (act m h) := by
          refine add_le_add (le_mul_of_one_le_left' (one_le_pow₀ c1)) ?_
          rw [← next_mul B M (ENNReal.pow_ne_top ct)]
          exact next_mono B M (fun h => ih (m + 1) (by omega) h) h _
      _ ≤ c ^ n * (c * W m h) := by
          rw [← mul_add]
          refine mul_le_mul_right ((hF m h).trans (mul_le_mul_left ?_ _)) _
          rw [hcd]; gcongr
      _ = _ := by ring

lemma pow_part (q : ℝ≥0) {m : ℕ} (hm : 0 < m) : (1 + q * ((m : ℕ) : ℝ≥0∞)⁻¹) ^ m ≤ ENNReal.ofReal (Real.exp q) := by
  have m0 : (0 : ℝ) < m := by exact_mod_cast hm
  have e1 : 1 + (q : ℝ≥0∞) * (m : ℝ≥0∞)⁻¹ = ENNReal.ofReal (1 + q / m) := by
    rw [ENNReal.ofReal_add zero_le_one (by positivity), ENNReal.ofReal_one, div_eq_mul_inv, ENNReal.ofReal_mul (p := (q : ℝ)) q.2, ENNReal.ofReal_coe_nnreal, ENNReal.ofReal_inv_of_pos m0, ENNReal.ofReal_natCast]
  rw [e1, ← ENNReal.ofReal_pow (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  calc _ ≤ Real.exp (q / m) ^ m := by gcongr; linarith [Real.add_one_le_exp ((q : ℝ) / m)]
    _ = _ := by rw [← Real.exp_natCast_mul]; congr 1; field_simp

lemma ahead_none (h : H) : ahead B M top 0 0 h = 0 := zero_mul _

lemma ahead_one (hY : 0 < Y) (h : H) : ahead B M top 1 0 h = cert B M top h := by
  change (⨅ u, lacks B M top h u + next B M (ahead B M top 0 0) h u) = ⨅ u, _
  refine iInf_congr fun u => ?_
  have : ahead B M top 0 0 = fun _ => 0 := funext fun h => ahead_none h
  rw [this, next_const B M hY, add_zero]

lemma ahead_grow {n n' : ℕ} (hn : n ≤ n') (h : H) : ahead B M top n 0 h ≤ ahead B M top n' 0 h := by
  refine monotone_nat_of_le_succ (f := fun n => ahead B M top n 0 h) (fun n => ?_) hn
  induction n generalizing h with
  | zero => simp only [ahead_none]; exact zero_le
  | succ n ih => exact iInf_mono fun u => add_le_add le_rfl (next_mono B M (fun h => ih h) h u)

/-- The doublings of what the best agent loses, beside what any one loses. -/
lemma doublings (hY : 0 < Y) (ht : Measurable top) (hA : ∀ d, Measurable (ahead B M top d 0)) {N : ℕ} (hN : 0 < N) (ha : ∀ m, Measurable (act m)) (h : H) :
    ∑ i ∈ range (Nat.log 2 N + 2), ahead B M top (2 ^ i) 0 h ≤ (Nat.log 2 N + 3 : ℕ) * lost B M top act N 0 h := by
  set V := lost B M top act N 0 h with hV
  set n := Nat.log 2 N
  have n1 : 2 ^ n ≤ N := Nat.pow_log_le_self 2 hN.ne'
  have h1 : ∀ i ≤ n, ahead B M top (2 ^ i) 0 h ≤ V := fun i hi => by
    refine (ahead_any (B := B) (M := M) ht ha ENNReal.zero_ne_top (2 ^ i) 0 h).trans ?_
    rw [zero_mul, add_zero]
    exact lost_mono' ((Nat.pow_le_pow_right (by norm_num) hi).trans n1) 0 h
  rw [sum_range_succ]
  have h2 : ∑ i ∈ range (n + 1), ahead B M top (2 ^ i) 0 h ≤ (n + 1 : ℕ) * V := by
    refine (sum_le_sum fun i hi => h1 i (Nat.lt_succ_iff.1 (mem_range.1 hi))).trans (le_of_eq ?_)
    rw [sum_const, card_range, nsmul_eq_mul]
  have h3 : ahead B M top (2 ^ (n + 1)) 0 h ≤ V + V := by
    rw [show 2 ^ (n + 1) = 2 ^ n + 2 ^ n by ring]
    exact (ahead_double hY ht hA _ _ h).trans (add_le_add (h1 n le_rfl) (h1 n le_rfl))
  refine (add_le_add h2 h3).trans (le_of_eq ?_)
  push_cast; ring

/-- **Near the best by any critic** that falls by a part `s` of what is lost and isn't too gloomy: over `2 ^ n` episodes at most `3 exp q R / s` times the sum over the doublings of what the best agent loses in each. -/
theorem by_critic (hY : 0 < Y) (ht : Measurable top) (hA : ∀ d, Measurable (ahead B M top d 0)) (ha : ∀ m, Measurable (act m))
    (hR : R ≠ ⊤) (h1R : 1 ≤ R) (s0 : 0 < s) (s1 : s ≤ 1) (hδ : 16 * ENNReal.ofReal (Real.exp q) * δ ≤ s) (hF : Falls B M top W q s act) (n : ℕ) (hS : Sees B M top W R δ (2 ^ n)) (h : H) :
    lost B M top act (2 ^ n) 0 h ≤ 3 * (ENNReal.ofReal (Real.exp q) * R * (s : ℝ≥0∞)⁻¹) * ∑ i ∈ range (n + 1), ahead B M top (2 ^ i) 0 h := by
  set E := ENNReal.ofReal (Real.exp q) with hE
  have Et : E ≠ ⊤ := ENNReal.ofReal_ne_top
  have E1 : 1 ≤ E := by rw [hE, ← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (Real.one_le_exp q.2)
  have sz : (s : ℝ≥0∞) ≠ 0 := by exact_mod_cast s0.ne'
  have st : (s : ℝ≥0∞) ≠ ⊤ := ENNReal.coe_ne_top
  have ss : (s : ℝ≥0∞) * (s : ℝ≥0∞)⁻¹ = 1 := ENNReal.mul_inv_cancel sz st
  have dt : δ ≠ ⊤ := by rintro rfl; rw [ENNReal.mul_top (by simp [hE, Real.exp_pos])] at hδ; exact st (top_le_iff.1 hδ)
  have un : ∀ x y : ℝ≥0∞, s * x ≤ y → x ≤ (s : ℝ≥0∞)⁻¹ * y := fun x y k => by
    calc x = (s : ℝ≥0∞)⁻¹ * (s * x) := by rw [← mul_assoc, mul_comm (s : ℝ≥0∞)⁻¹, ss, one_mul]
      _ ≤ _ := mul_le_mul_right k _
  set G := E * R * (s : ℝ≥0∞)⁻¹ with hG
  have G1 : 1 ≤ G := by
    calc (1 : ℝ≥0∞) = 1 * 1 * 1 := by ring
      _ ≤ _ := mul_le_mul' (mul_le_mul' E1 h1R) (ENNReal.one_le_inv.2 (by exact_mod_cast s1))
  set b : ℕ → ℝ≥0∞ := fun i => along B M act (lost B M top act (2 ^ i) (2 ^ i)) (2 ^ i) 0 h with hb
  set x : ℕ → ℝ≥0∞ := fun i => (2 ^ i : ℕ) * rest B M top act (2 ^ i) 0 h with hx
  have h1 : ∀ i < n, x (i + 1) ≤ 2 * b i := fun i _ => by
    have : (2 ^ i : ℕ) * rest B M top act (2 * 2 ^ i) 0 h ≤ b i := by
      rw [two_mul, rest_cut, Nat.zero_add, ← along_mul (ENNReal.natCast_ne_top _)]
      exact along_mono (fun h => rest_lost hY ht _ _ h) _ 0 h
    refine le_trans (le_of_eq ?_) (mul_le_mul_right this 2)
    simp only [hx]; rw [show 2 ^ (i + 1) = 2 * 2 ^ i by ring]; push_cast; ring
  have h2 : ∀ i < n, b i ≤ G * ahead B M top (2 ^ (i + 1)) 0 h + x i / 8 := fun i hi => by
    set m := 2 ^ i with hm
    have m0 : 0 < m := pow_pos two_pos i
    have a1 : ∀ h, s * lost B M top act m m h ≤ E * (R * ahead B M top (2 ^ (i + 1)) 0 h + δ * (2 * (m * cert B M top h))) := fun h => by
      obtain ⟨m', hm'⟩ : ∃ m', m = m' + 1 := ⟨m - 1, by omega⟩
      have a2 := le_self_add.trans (account (m₀ := m') ht ha hF m m (by omega) h)
      rw [← hm'] at a2
      refine a2.trans (mul_le_mul' (pow_part q m0) ((hS m (Nat.pow_le_pow_right two_pos hi.le) h).trans (add_le_add (mul_le_mul_right ?_ _) (mul_le_mul_right ?_ _))))
      · exact ahead_grow (by rw [pow_succ, ← hm]; omega) h
      · rw [← mul_assoc]; gcongr; exact_mod_cast (by omega : m + 1 ≤ 2 * m)
    have a3 : s * b i ≤ E * (R * ahead B M top (2 ^ (i + 1)) 0 h + δ * (2 * x i)) := by
      rw [hb, ← along_mul st]
      refine (along_mono a1 m 0 h).trans ?_
      rw [along_mul Et, along_add ha ((hA _).const_mul R), along_mul hR, along_mul dt, along_mul ENNReal.ofNat_ne_top, along_mul (ENNReal.natCast_ne_top _), ← rest_along]
      gcongr
      exact along_down (ahead_next hY ht ENNReal.zero_ne_top hA _) m 0 h
    refine (un _ _ a3).trans ?_
    have a4 : (s : ℝ≥0∞)⁻¹ * (E * (R * ahead B M top (2 ^ (i + 1)) 0 h + δ * (2 * x i))) = G * ahead B M top (2 ^ (i + 1)) 0 h + (s : ℝ≥0∞)⁻¹ * (2 * E * δ * x i) := by rw [hG]; ring
    rw [a4]
    refine add_le_add le_rfl ?_
    rw [ENNReal.le_div_iff_mul_le (Or.inl (by norm_num)) (Or.inl (by norm_num))]
    calc _ = (s : ℝ≥0∞)⁻¹ * (16 * E * δ) * x i := by ring
      _ ≤ (s : ℝ≥0∞)⁻¹ * s * x i := by gcongr
      _ = x i := by rw [mul_comm (s : ℝ≥0∞)⁻¹, ss, one_mul]
  have h3 : lost B M top act (2 ^ n) 0 h = lost B M top act 1 0 h + ∑ i ∈ range n, b i := by
    clear hS h1 h2
    clear_value x
    induction n with
    | zero => simp
    | succ n ih => rw [sum_range_succ, ← add_assoc, ← ih, show 2 ^ (n + 1) = 2 ^ n + 2 ^ n by ring, lost_cut ht ha, Nat.zero_add]
  have e1 : ahead B M top (2 ^ 0) 0 h = cert B M top h := ahead_one hY h
  have h4 : lost B M top act 1 0 h ≤ G * cert B M top h + cert B M top h := by
    have e2 : lost B M top act 1 0 h = lacks B M top h (act 0 h) := by
      rw [lost]; have : lost B M top act 0 (0 + 1) = fun _ => 0 := rfl
      rw [this, next_const B M hY, add_zero]
    rw [e2]
    have a1 := le_self_add.trans (hF 0 h)
    have a2 := hS 0 (Nat.zero_le _) h
    have a3 := pow_part q one_pos
    rw [pow_one, Nat.cast_one] at a3
    rw [zero_add, Nat.cast_one] at a1
    rw [zero_add, Nat.cast_one, one_mul, show ahead B M top 1 0 h = _ from e1] at a2
    refine (un _ _ (a1.trans (mul_le_mul' a3 a2))).trans ?_
    have a4 : (s : ℝ≥0∞)⁻¹ * (E * (R * cert B M top h + δ * cert B M top h)) = G * cert B M top h + (s : ℝ≥0∞)⁻¹ * (E * δ) * cert B M top h := by rw [hG]; ring
    rw [a4]
    refine add_le_add le_rfl (mul_le_of_le_one_left' ?_)
    calc _ ≤ (s : ℝ≥0∞)⁻¹ * (16 * E * δ) := by gcongr; exact le_mul_of_one_le_left' (by norm_num)
      _ ≤ (s : ℝ≥0∞)⁻¹ * s := by gcongr
      _ = 1 := by rw [mul_comm, ss]
  have h5 : x 0 / 4 ≤ cert B M top h := by
    refine le_trans ?_ (rest_le (act := act) (B := B) (M := M) hY ht (2 ^ 0) 0 h)
    simp only [hx, pow_zero, Nat.cast_one, one_mul]
    exact ENNReal.div_le_of_le_mul (le_mul_of_one_le_right' (by norm_num))
  have h6 := le_self_add.trans (halves n h1 h2)
  rw [h3, sum_range_succ', e1]
  calc _ ≤ (G * cert B M top h + cert B M top h) + (2 * ∑ i ∈ range n, G * ahead B M top (2 ^ (i + 1)) 0 h + cert B M top h) := add_le_add h4 (h6.trans (add_le_add le_rfl h5))
    _ = 2 * G * ∑ i ∈ range n, ahead B M top (2 ^ (i + 1)) 0 h + (G + 1 + 1) * cert B M top h := by rw [← mul_sum]; ring
    _ ≤ 3 * G * ∑ i ∈ range n, ahead B M top (2 ^ (i + 1)) 0 h + (G + G + G) * cert B M top h := by gcongr; norm_num
    _ = _ := by ring

/-- **Beside any agent**, for any number of episodes. The agent isn't told `N`. -/
theorem near_by_critic (hY : 0 < Y) (ht : Measurable top) (hA : ∀ d, Measurable (ahead B M top d 0)) (ha : ∀ m, Measurable (act m))
    (hR : R ≠ ⊤) (h1R : 1 ≤ R) (s0 : 0 < s) (s1 : s ≤ 1) (hδ : 16 * ENNReal.ofReal (Real.exp q) * δ ≤ s) (hF : Falls B M top W q s act) {N : ℕ} (hN : 0 < N) (hS : Sees B M top W R δ (2 * N))
    {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 3 * (ENNReal.ofReal (Real.exp q) * R * (s : ℝ≥0∞)⁻¹) * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have ha' : ∀ m, Measurable ((fun m => σ' (N - 1 - m)) m) := fun m => hσ' _
  have e1 := lost_is (B := B) (M := M) hY ht ha' N N le_rfl h
  simp only [lose_run N N le_rfl] at e1
  rw [lost_is hY ht ha N N le_rfl, e1, Nat.sub_self]
  have n1 : 2 ^ Nat.log 2 N ≤ N := Nat.pow_log_le_self 2 hN.ne'
  have n2 : N ≤ 2 ^ (Nat.log 2 N + 1) := (Nat.lt_pow_succ_log_self (by norm_num) N).le
  refine (lost_mono' n2 0 h).trans ((by_critic hY ht hA ha hR h1R s0 s1 hδ hF (Nat.log 2 N + 1) (fun m hm => hS m (hm.trans (by rw [pow_succ']; omega))) h).trans ?_)
  rw [mul_assoc _ ((Nat.log 2 N + 3 : ℕ) : ℝ≥0∞)]
  exact mul_le_mul_right (doublings hY ht hA hN ha' h) _
end Critic

/-! ### Critics that aren't too hopeful -/

section Sounds
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {W : ℕ → H → ℝ≥0∞} {act : ℕ → H → U}

lemma part_mul (r : ℝ≥0∞) (m : ℕ) (x : ℝ≥0∞) : (1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * ((m + 1 : ℕ) * x) = ((m + 1 : ℕ) + r) * x := by
  have : ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (m + 1 : ℕ) = 1 := ENNReal.inv_mul_cancel (by simp) (ENNReal.natCast_ne_top _)
  calc _ = ((m + 1 : ℕ) + r * (((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (m + 1 : ℕ))) * x := by ring
    _ = _ := by rw [this, mul_one]

/-- **The least over any class of plans closed under what is left of them**: if after the first way of each plan `p` some plan of the class loses no more than what `p` promised, but for a part `r / (m + 1)`, the least over the class isn't too hopeful. -/
theorem class_sound {P : Type*} (V : ℕ → P → H → ℝ≥0∞) (r : ℝ≥0)
    (hV : ∀ m p h, ⨅ u, ⨅ p', lacks B M top h u + next B M (V (m + 1) p') h u ≤ (1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * V m p h) : Sound B M top (fun m h => ⨅ p, V m p h) r 0 := fun m h => by
  have ct : 1 + (r : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≠ ⊤ := by have := part_le m; finiteness
  rw [ENNReal.coe_zero, zero_mul, add_zero, ENNReal.mul_iInf_of_ne (by simp) ct]
  refine le_iInf fun p => le_trans (iInf_mono fun u => le_iInf fun p' => add_le_add le_rfl (next_mono B M (fun h => iInf_le _ p') h u)) (hV m p h)

/-- **Planning ahead is never too hopeful**, however deep, also as deep as `0`, that is one ask. What it can be is too gloomy. -/
theorem ahead_sound (hY : 0 < Y) (ht : Measurable top) (d : ℕ) : Sound B M top (fun m => ahead B M top d (m + 1 : ℕ)) 2 0 := fun m h => by
  have ct : 1 + (2 : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≠ ⊤ := by have := part_le m; finiteness
  have e1 : ((m + 1 + 1 : ℕ) : ℝ≥0∞) + 1 = (1 + 2 * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * (m + 1 : ℕ) := by
    have := part_mul 2 m 1; rw [mul_one, mul_one] at this; rw [this]; push_cast; ring
  rw [ENNReal.coe_zero, zero_mul, add_zero]
  change ahead B M top (d + 1) (m + 1 + 1 : ℕ) h ≤ _
  refine (ahead_more hY ht (ENNReal.natCast_ne_top _) d h).trans ?_
  rw [e1]
  exact ahead_scale ct le_self_add _ d h

/-! ### The agent's own critic -/

variable (B M top) in
/-- **The agent's own critic**: what it says is the least of what living `m + 1` episodes by the mean loses, and what the best way now and the critic itself next lose. An equation in the record alone: no tree, no list, no depth. -/
def Own (W : ℕ → H → ℝ≥0∞) : Prop := ∀ m h, W m h = min ((m + 1 : ℕ) * cert B M top h) (⨅ u, now B M top W m h u)

/-- Every own critic is no more hopeful than what follows it. -/
theorem own_sound (hY : 0 < Y) (ht : Measurable top) (hO : Own B M top W) : Sound B M top W 2 0 := fun m h => by
  rw [ENNReal.coe_zero, zero_mul, add_zero]
  rcases min_choice ((m + 1 : ℕ) * cert B M top h) (⨅ u, now B M top W m h u) with g | g
  · rw [hO m h, g, ENNReal.coe_ofNat, part_mul, show ((m + 1 : ℕ) : ℝ≥0∞) + 2 = (m + 1 + 1 : ℕ) + 1 by push_cast; ring, add_mul, one_mul, add_comm]
    have : ∀ u, now B M top W m h u ≤ lacks B M top h u + (m + 1 + 1 : ℕ) * cert B M top h := fun u => by
      refine add_le_add le_rfl ((next_mono B M (g := fun h => (m + 1 + 1 : ℕ) * cert B M top h) (fun h => (hO (m + 1) h).trans_le (min_le_left _ _)) h u).trans ?_)
      rw [next_mul B M (ENNReal.natCast_ne_top _)]
      exact mul_le_mul_right (cert_next hY ht h u) _
    refine (iInf_mono this).trans ?_
    rw [← ENNReal.iInf_add]; exact le_rfl
  · rw [hO m h, g]; exact le_mul_of_one_le_left' le_self_add

/-- Every own critic is no more than any plan of any depth. -/
lemma own_ahead (hO : Own B M top W) (d) : ∀ m h, W m h ≤ ahead B M top d (m + 1 + d : ℕ) h := by
  induction d with
  | zero => exact fun m h => (hO m h).trans_le (min_le_left _ _)
  | succ d ih => exact fun m h => ((hO m h).trans_le (min_le_right _ _)).trans (iInf_mono fun u => add_le_add le_rfl (next_mono B M (fun h => (ih (m + 1) h).trans_eq (by rw [show m + 1 + 1 + d = m + 1 + (d + 1) by ring])) h u))

/-- To live `X` more by the mean after the best `d` episodes adds no more than `X / d` of what they lose. -/
lemma ahead_end (hY : 0 < Y) (ht : Measurable top) (d X : ℕ) : ∀ h, d * ahead B M top d X h ≤ (d + X) * ahead B M top d 0 h := by
  induction d with
  | zero => intro h; simp
  | succ d ih =>
    intro h
    have ct : ((d + 1 : ℕ) : ℝ≥0∞) + X ≠ ⊤ := by finiteness
    rw [ahead_succ, ahead_succ, ENNReal.mul_iInf_of_ne (by positivity) ct, ENNReal.mul_iInf_of_ne (by simp) (ENNReal.natCast_ne_top _)]
    refine iInf_mono fun u => ?_
    set l := lacks B M top h u
    set A := next B M (ahead B M top d X) h u
    set Z := next B M (ahead B M top d 0) h u
    have h1 : d * A ≤ (d + X) * Z := by
      rw [← next_mul B M (ENNReal.natCast_ne_top _), ← next_mul B M (by finiteness)]
      exact next_mono B M ih h u
    have cl : cert B M top h ≤ l := iInf_le _ _
    rcases Nat.eq_zero_or_pos d with rfl | hd
    · have h2 : A ≤ X * l := by
        change next B M (fun h => X * cert B M top h) h u ≤ _
        rw [next_mul B M (ENNReal.natCast_ne_top _)]
        exact mul_le_mul_right ((cert_next hY ht h u).trans cl) _
      change ((0 + 1 : ℕ) : ℝ≥0∞) * (l + A) ≤ ((0 + 1 : ℕ) + X) * (l + Z)
      calc _ = l + A := by simp
        _ ≤ l + X * l := by gcongr
        _ = ((0 + 1 : ℕ) + X) * l := by push_cast; ring
        _ ≤ _ := by gcongr; exact le_self_add
    · have h2 : Z ≤ d * l := by
        have : ∀ h, ahead B M top d 0 h ≤ d * cert B M top h := fun h => by
          have := ahead_far (B := B) (M := M) hY ht 0 d ENNReal.zero_ne_top h
          rwa [zero_add, zero_add] at this
        refine (next_mono B M this h u).trans ?_
        rw [next_mul B M (ENNReal.natCast_ne_top _)]
        exact mul_le_mul_right ((cert_next hY ht h u).trans cl) _
      have d0 : (d : ℝ≥0∞) ≠ 0 := by simpa using hd.ne'
      refine (ENNReal.mul_le_mul_iff_right d0 (ENNReal.natCast_ne_top d)).1 ?_
      change (d : ℝ≥0∞) * (((d + 1 : ℕ) : ℝ≥0∞) * (l + A)) ≤ d * (((d + 1 : ℕ) + X) * (l + Z))
      calc _ = d * (d + 1) * l + (d + 1) * (d * A) := by push_cast; ring
        _ ≤ d * (d + 1) * l + (d + 1) * ((d + X) * Z) := by gcongr
        _ = d * (d + 1) * l + d * (d + 1 + X) * Z + X * Z := by ring
        _ ≤ d * (d + 1) * l + d * (d + 1 + X) * Z + X * (d * l) := by gcongr
        _ = _ := by push_cast; ring

/-- Every own critic says at most `3` times what the best agent loses in `m + 1` more episodes. -/
theorem own_sees (hY : 0 < Y) (ht : Measurable top) (hO : Own B M top W) (S) : Sees B M top W 3 0 S := fun m _ h => by
  rw [zero_mul, add_zero]
  refine (own_ahead hO (m + 1) m h).trans ?_
  refine (ENNReal.mul_le_mul_iff_right (a := ((m + 1 : ℕ) : ℝ≥0∞)) (by simp) (ENNReal.natCast_ne_top _)).1 ((ahead_end hY ht (m + 1) (m + 1 + (m + 1)) h).trans (le_of_eq ?_))
  push_cast; ring

/-- **Every agent that goes by an own critic is near the best**: whichever solution of the equation it holds, for every length `N`, not told, beside every other agent. -/
theorem own_near (hY : 0 < Y) (ht : Measurable top) (hO : Own B M top W) (fin : ∀ h, cert B M top h ≠ ⊤) (hA : ∀ d, Measurable (ahead B M top d 0))
    (ha : ∀ m, Measurable (act m)) (hf : Follows B M top W 0 act) {N : ℕ} (hN : 0 < N) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 9 * ENNReal.ofReal (Real.exp 2) * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have hF := falls (s := 1) fin hf (own_sound hY ht hO) (by simp)
  refine (near_by_critic hY ht hA ha (R := 3) (δ := 0) (by norm_num) (by norm_num) one_pos le_rfl (by simp) hF hN (own_sees hY ht hO _) hσ' h).trans (le_of_eq ?_)
  have e1 : ((2 + 0 + 2 * 0 : ℝ≥0) : ℝ) = 2 := by norm_num
  rw [e1, ENNReal.coe_one, inv_one, mul_one]; ring

/-! ### There is one -/

lemma tell_sup {f : ℕ → H → ℝ≥0∞} (hf : ∀ n, Measurable (f n)) (mono : Monotone f) (u o l) : ∀ w h, B.tell M (fun _ h => ⨆ n, f n h) u o l w h = ⨆ n, B.tell M (fun _ h => f n h) u o l w h := by
  induction l with
  | zero => exact fun _ _ => rfl
  | succ l ih =>
    intro w h
    have mt : ∀ n, Measurable fun y => nrm Y (B.key l u o ⬝ᵥ w) y * B.tell M (fun _ h => f n h) u o l w (M.nx h (B.key l u o) y) := fun n =>
      (nrm_meas _).mul ((B.tell_meas M (f := fun _ h => f n h) (snd_meas (hf n)) o l).comp ((measurable_const (a := u)).prodMk ((measurable_const (a := w)).prodMk (M.mnx.comp ((measurable_const (a := h)).prodMk ((measurable_const (a := B.key l u o)).prodMk measurable_id))))))
    simp only [Body.tell, ih, ENNReal.mul_iSup]
    exact lintegral_iSup mt fun n n' hn y => mul_le_mul_right (tell_goes B M u o l w _ fun h' _ => mono hn h') _

lemma next_sup {f : ℕ → H → ℝ≥0∞} (hf : ∀ n, Measurable (f n)) (mono : Monotone f) (h u) : next B M (fun h => ⨆ n, f n h) h u = ⨆ n, next B M (f n) h u := by
  have mt : ∀ o n, Measurable fun w => M.bel h w * B.tell M (fun _ h => f n h) u o L w h := fun o n =>
    (M.bel_meas h).mul ((B.tell_meas M (f := fun _ h => f n h) (snd_meas (hf n)) o L).comp ((measurable_const (a := u)).prodMk (measurable_id.prodMk (measurable_const (a := h)))))
  have mm : ∀ o, Monotone fun n => ∫⁻ w, M.bel h w * B.tell M (fun _ h => f n h) u o L w h := fun o n n' hn => lintegral_mono fun w => mul_le_mul_right (tell_goes B M u o L w h fun h' _ => mono hn h') _
  simp only [next, after]
  rw [← ENNReal.finsetSum_iSup_of_monotone (f := fun o n => ENNReal.ofReal (B.p u o) * ∫⁻ w, M.bel h w * B.tell M (fun _ h => f n h) u o L w h) fun o n n' hn => mul_le_mul_right (mm o hn) _]
  refine Finset.sum_congr rfl fun o _ => ?_
  rw [← ENNReal.mul_iSup]
  congr 1
  simp only [tell_sup hf mono, ENNReal.mul_iSup]
  exact lintegral_iSup (mt o) fun n n' hn w => mul_le_mul_right (tell_goes B M u o L w h fun h' _ => mono hn h') _

variable (B M top) in
/-- The equation used `d` times on a critic that says nothing is ever lost. -/
noncomputable def used : ℕ → ℕ → H → ℝ≥0∞
  | 0, _, _ => 0
  | d + 1, m, h => min ((m + 1 : ℕ) * cert B M top h) (⨅ u, now B M top (used d) m h u)

lemma used_up (d) : ∀ m h, used B M top d m h ≤ used B M top (d + 1) m h := by
  induction d with
  | zero => exact fun _ _ => zero_le
  | succ d ih => exact fun m h => min_le_min le_rfl (iInf_mono fun u => add_le_add le_rfl (next_mono B M (fun h => ih (m + 1) h) h u))

lemma used_mono (m : ℕ) : Monotone fun d => used B M top d m := monotone_nat_of_le_succ fun d h => used_up d m h

lemma used_meas [Countable U] (ht : Measurable top) (d) : ∀ m, Measurable (used B M top d m) := by
  induction d with
  | zero => exact fun _ => measurable_const
  | succ d ih => exact fun m => ((cert_meas_of ht).const_mul _).min (Measurable.iInf fun u => (lacks_meas ht u).add (next_meas B M (ih (m + 1)) u))

/-- **An own critic exists**, with finitely many ways. -/
theorem own_is [Finite U] [Nonempty U] (ht : Measurable top) : ∃ W, Own B M top W ∧ (∀ m, Measurable (W m)) ∧ W = fun m h => ⨆ d, used B M top d m h := by
  refine ⟨fun m h => ⨆ d, used B M top d m h, fun m h => ?_, fun m => Measurable.iSup fun d => used_meas ht d m, rfl⟩
  have e1 : ⨆ d, used B M top d m h = ⨆ d, used B M top (d + 1) m h := by
    refine le_antisymm (iSup_mono fun d => used_up d m h) (iSup_le fun d => le_iSup (fun d => used B M top d m h) (d + 1))
  have e2 : ∀ u, now B M top (fun m h => ⨆ d, used B M top d m h) m h u = ⨆ d, now B M top (used B M top d) m h u := fun u => by
    simp only [now]
    rw [next_sup (used_meas ht · (m + 1)) (used_mono (m + 1)), ENNReal.add_iSup]
  simp only [e1, e2]
  rw [← iSup_iInf_of_monotone (f := fun u d => now B M top (used B M top d) m h u) fun u d d' hd => add_le_add le_rfl (next_mono B M (fun h => used_mono (m + 1) hd h) h u)]
  change ⨆ d, min _ (⨅ u, now B M top (used B M top d) m h u) = _
  exact (inf_iSup_eq _ _).symm

/-- **There is an agent that goes by it**, or by any critic, with finitely many ways. -/
theorem goes_by [Finite U] [Nonempty U] (ht : Measurable top) (hW : ∀ m, Measurable (W m)) : ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ Follows B M top W 0 act := by
  classical
  obtain ⟨a, sa⟩ := exists_surjective_nat U
  have ml : ∀ m u, Measurable fun h => now B M top W m h u := fun m u => (lacks_meas ht u).add (next_meas B M (hW _) u)
  have ex : ∀ m h, ∃ i, now B M top W m h (a i) ≤ ⨅ u, now B M top W m h u := fun m h => by
    obtain ⟨u, hu⟩ := exists_eq_ciInf_of_finite (f := fun u => now B M top W m h u)
    obtain ⟨i, rfl⟩ := sa u
    exact ⟨i, hu.le⟩
  refine ⟨fun m h => a (Nat.find (ex m h)), fun m => measurable_from_nat.comp (measurable_find (ex m) fun i => measurableSet_le (ml m _) (Measurable.iInf (ml m))), fun m h => ?_⟩
  simpa using Nat.find_spec (ex m h)
end Sounds

section More
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {W : ℕ → H → ℝ≥0∞} {act act' : ℕ → H → U} {r η : ℝ≥0}

/-! ### Lists as such a class -/

/-- The least over all lists, chosen anew after what was told, isn't too hopeful. -/
theorem lists_sound (hY : 0 < Y) (ht : Measurable top) : Sound B M top (fun m h => ⨅ l : List U, Lists.plan B M top l (m + 1 : ℕ) h) 2 0 := by
  refine class_sound (fun m (l : List U) h => Lists.plan B M top l (m + 1 : ℕ) h) 2 fun m l h => ?_
  have ct : 1 + (2 : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≠ ⊤ := by have := part_le m; finiteness
  have e1 : ((m + 1 + 1 : ℕ) : ℝ≥0∞) + 1 = (1 + 2 * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * (m + 1 : ℕ) := by
    have := part_mul 2 m 1; rw [mul_one, mul_one] at this; rw [this]; push_cast; ring
  rw [ENNReal.coe_ofNat]
  cases l with
  | nil =>
    have h1 : ∀ u, lacks B M top h u + next B M (Lists.plan B M top [] (m + 1 + 1 : ℕ)) h u ≤ lacks B M top h u + (m + 1 + 1 : ℕ) * cert B M top h := fun u =>
      add_le_add le_rfl ((next_mul B M (ENNReal.natCast_ne_top _) h u).le.trans (mul_le_mul_right (cert_next hY ht h u) _))
    refine (iInf_mono fun u => (iInf_le _ []).trans (h1 u)).trans ?_
    rw [← ENNReal.iInf_add, Lists.plan, ← mul_assoc, ← e1, add_mul, one_mul, add_comm]; exact le_rfl
  | cons a l =>
    refine ((iInf_le _ a).trans (iInf_le _ l)).trans ?_
    rw [Lists.plan, mul_add, ← next_mul B M ct]
    refine add_le_add (le_mul_of_one_le_left' le_self_add) (next_mono B M (fun h => ?_) h a)
    have h2 : ∀ {c X : ℝ≥0∞}, c ≠ ⊤ → 1 ≤ c → ∀ (l : List U) h, Lists.plan B M top l (c * X) h ≤ c * Lists.plan B M top l X h := fun {c X} hc h1 l => by
      induction l with
      | nil => exact fun h => (mul_assoc _ _ _).le
      | cons a l ih => exact fun h => by rw [Lists.plan, Lists.plan, mul_add, ← next_mul B M hc]; exact add_le_add (le_mul_of_one_le_left' h1) (next_mono B M ih h a)
    have h3 : ∀ {X X' : ℝ≥0∞}, X ≤ X' → ∀ (l : List U) h, Lists.plan B M top l X h ≤ Lists.plan B M top l X' h := fun {X X'} hX l => by
      induction l with
      | nil => exact fun h => mul_le_mul_left hX _
      | cons a l ih => exact fun h => add_le_add le_rfl (next_mono B M ih h a)
    exact (h3 (by rw [← e1]; exact le_self_add) l h).trans (h2 ct le_self_add l h)

/-! ### Errors by a constant factor -/

/-- To hold what isn't too hopeful for `κ ≥ 1` times as much isn't too hopeful either. -/
lemma sound_mul (hs : Sound B M top W r 0) {κ : ℝ≥0} (h1 : 1 ≤ κ) : Sound B M top (fun m h => κ * W m h) r 0 := fun m h => by
  have := hs m h
  rw [ENNReal.coe_zero, zero_mul, add_zero] at this ⊢
  have k0 : (κ : ℝ≥0∞) ≠ 0 := by exact_mod_cast (zero_lt_one.trans_le h1).ne'
  calc _ ≤ ⨅ u, κ * now B M top W m h u := iInf_mono fun u => by
        rw [now, now, next_mul B M ENNReal.coe_ne_top, mul_add]; exact add_le_add (le_mul_of_one_le_left' (by exact_mod_cast h1)) le_rfl
    _ = κ * ⨅ u, now B M top W m h u := (ENNReal.mul_iInf_of_ne k0 ENNReal.coe_ne_top).symm
    _ ≤ κ * _ := mul_le_mul_right this _
    _ = _ := by ring

/-- **Too much by one factor at every record does no harm but that factor.** -/
theorem too_high (hY : 0 < Y) (ht : Measurable top) (hO : Own B M top W) (fin : ∀ h, cert B M top h ≠ ⊤) (hA : ∀ d, Measurable (ahead B M top d 0)) {κ : ℝ≥0} (h1 : 1 ≤ κ)
    (ha : ∀ m, Measurable (act m)) (hf : Follows B M top (fun m h => κ * W m h) 0 act) {N : ℕ} (hN : 0 < N) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 9 * κ * ENNReal.ofReal (Real.exp 2) * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have hF := falls (s := 1) fin hf (sound_mul (own_sound hY ht hO) h1) (by simp)
  have k1 : (1 : ℝ≥0∞) ≤ κ := by exact_mod_cast h1
  have hS : Sees B M top (fun m h => κ * W m h) (κ * 3) 0 (2 * N) := fun m hm h => by
    have := own_sees hY ht hO _ m hm h
    rw [zero_mul, add_zero] at this ⊢
    rw [mul_assoc]; exact mul_le_mul_right this _
  refine (near_by_critic hY ht hA ha (by finiteness) (le_mul_of_one_le_of_le k1 (by norm_num)) one_pos le_rfl (by simp) hF hN hS hσ' h).trans (le_of_eq ?_)
  have e1 : ((2 + 0 + 2 * 0 : ℝ≥0) : ℝ) = 2 := by norm_num
  rw [e1, ENNReal.coe_one, inv_one, mul_one]; ring

lemma now_flat (hf : Flat M (W (m + 1))) (u : U) : Flat M fun h => now B M top W m h u := fun h h' s => congrArg₂ (· + ·) (lacks_flat u h h' s) (next_flat B M hf u h h' s)

lemma used_flat (d) : ∀ m, Flat M (used B M top d m) := by
  induction d with
  | zero => exact fun _ _ _ _ => rfl
  | succ d ih => exact fun m h h' s => congrArg₂ min (by rw [cert_flat h h' s]) (iInf_congr fun u => now_flat (ih (m + 1)) u h h' s)

lemma used_next [Countable U] (hY : 0 < Y) (ht : Measurable top) (d) : ∀ m h a, next B M (used B M top d m) h a ≤ used B M top d m h := by
  induction d with
  | zero => exact fun m h a => (next_const B M hY 0 h a).le
  | succ d ih =>
    refine fun m h a => le_min ?_ (le_iInf fun u => ?_)
    · refine (next_mono B M (fun h => min_le_left _ _) h a).trans ?_
      rw [next_mul B M (ENNReal.natCast_ne_top _)]; exact mul_le_mul_right (cert_next hY ht h a) _
    · refine (next_mono B M (g := fun h => lacks B M top h u + next B M (used B M top d (m + 1)) h u) (fun h => (min_le_right _ _).trans (iInf_le _ u)) h a).trans ?_
      rw [next_add B M (lacks_meas ht u), lacks_next hY ht, next_swap B M hY (used_meas ht d (m + 1)) (used_flat d (m + 1))]
      exact add_le_add le_rfl (next_mono B M (fun h => ih (m + 1) h a) h u)

/-- **One agent, not told how long it lives, near every other**, with finitely many ways: it holds an own critic, a function of the record and the count, and goes by it. -/
theorem own_agent [Finite U] [Nonempty U] (hY : 0 < Y) (ht : Measurable top) (fin : ∀ h, cert B M top h ≠ ⊤) : ∃ (W : ℕ → H → ℝ≥0∞) (act : ℕ → H → U), Own B M top W ∧ (∀ m, Measurable (act m)) ∧ Follows B M top W 0 act ∧
    ∀ N, 0 < N → ∀ σ' : ℕ → H → U, (∀ n, Measurable (σ' n)) → ∀ h, ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 9 * ENNReal.ofReal (Real.exp 2) * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  obtain ⟨W, hO, hW, -⟩ := own_is (B := B) (M := M) (top := top) ht
  obtain ⟨act, ha, hf⟩ := goes_by (B := B) (M := M) (top := top) ht hW
  have hc := cert_meas_of (B := B) (M := M) (top := top) ht
  exact ⟨W, act, hO, ha, hf, fun N hN σ' hσ' h => own_near hY ht hO fin (fun d => ahead_meas ht (hc.const_mul _) d) ha hf hN hσ' h⟩

lemma part_down (m : ℕ) : ((m + 1 + 1 : ℕ) : ℝ≥0∞)⁻¹ ≤ ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ := ENNReal.inv_le_inv.2 (by exact_mod_cast Nat.le_succ _)

lemma used_later (d) : ∀ m h, used B M top d (m + 1) h ≤ (1 + ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * used B M top d m h := by
  induction d with
  | zero => exact fun _ _ => zero_le
  | succ d ih =>
    intro m h
    have c1 : (1 : ℝ≥0∞) ≤ 1 + ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ := le_self_add
    have ct : 1 + ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≠ ⊤ := by have := part_le m; finiteness
    have e1 : (1 + ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * ((m + 1 : ℕ) * cert B M top h) = (m + 1 + 1 : ℕ) * cert B M top h := by
      have := part_mul 1 m (cert B M top h); rw [one_mul] at this; rw [this]; push_cast; ring
    have h2 : ⨅ u, now B M top (used B M top d) (m + 1) h u ≤ (1 + ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * ⨅ u, now B M top (used B M top d) m h u := by
      rw [ENNReal.mul_iInf_of_ne (zero_lt_one.trans_le c1).ne' ct]
      refine iInf_mono fun u => ?_
      rw [now, now, mul_add, ← next_mul B M ct]
      exact add_le_add (le_mul_of_one_le_left' c1) (next_mono B M (fun h => (ih (m + 1) h).trans (mul_le_mul_left (add_le_add le_rfl (part_down m)) _)) h u)
    change min _ _ ≤ _ * min _ _
    rcases min_choice ((m + 1 : ℕ) * cert B M top h) (⨅ u, now B M top (used B M top d) m h u) with g | g
    · rw [g, e1]; exact min_le_left _ _
    · rw [g]; exact (min_le_right _ _).trans h2

/-- **What the least own critic says** is no more in the mean after something was told, whatever was asked; it grows by no more than `cert` with an episode more lived; and too little of it by one factor, the same at every record, is off by no more than `cert`, that is `η = 1`. See `too_low`. -/
theorem least_own [Finite U] [Nonempty U] (hY : 0 < Y) (ht : Measurable top) : ∃ W, Own B M top W ∧ (∀ m, Measurable (W m)) ∧ (∀ m h a, next B M (W m) h a ≤ W m h) ∧ (∀ m h, W (m + 1) h ≤ W m h + cert B M top h) ∧ ∀ θ : ℝ≥0, Sound B M top (fun m h => θ * W m h) 1 1 := by
  obtain ⟨W, hO, hW, rfl⟩ := own_is (B := B) (M := M) (top := top) ht
  have later : ∀ m h a, next B M (fun h => ⨆ d, used B M top d m h) h a ≤ ⨆ d, used B M top d m h := fun m h a => by
    rw [next_sup (used_meas ht · m) (used_mono m)]
    exact iSup_mono fun d => used_next hY ht d m h a
  have grows : ∀ m h, ⨆ d, used B M top d (m + 1) h ≤ (1 + ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * ⨆ d, used B M top d m h := fun m h => by
    rw [ENNReal.mul_iSup]; exact iSup_mono fun d => used_later d m h
  refine ⟨_, hO, hW, later, fun m h => (grows m h).trans ?_, fun θ m h => ?_⟩
  · rw [add_mul, one_mul]
    refine add_le_add le_rfl ((mul_le_mul_right ((hO m h).trans_le (min_le_left _ _)) _).trans (le_of_eq ?_))
    rw [← mul_assoc, ENNReal.inv_mul_cancel (by simp) (ENNReal.natCast_ne_top _), one_mul]
  have h2 : ∀ u, now B M top (fun m h => θ * ⨆ d, used B M top d m h) m h u ≤ lacks B M top h u + θ * ((1 + ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * ⨆ d, used B M top d m h) := fun u => by
    rw [now, next_mul B M ENNReal.coe_ne_top]; exact add_le_add le_rfl (mul_le_mul_right ((later (m + 1) h u).trans (grows m h)) _)
  refine (iInf_mono h2).trans (le_of_eq ?_)
  rw [← ENNReal.iInf_add, ENNReal.coe_one, one_mul, one_mul, add_comm, cert]; ring

/-! ### Selves that count on each other -/

variable (B M top) in
/-- **An agent that counts on its own later selves and on nothing else**: after `m` episodes it weighs each way by what it loses now, and by what the agent itself, as it is, loses in the `n m` episodes after. -/
def Selves (n : ℕ → ℕ) (act : ℕ → H → U) : Prop :=
  ∀ m h u, lacks B M top h (act m h) + next B M (lost B M top act (n m) (m + 1)) h (act m h) ≤ lacks B M top h u + next B M (lost B M top act (n m) (m + 1)) h u

/-- **Selves with one end in common live the best plan to that end**, every such agent. Backward induction, nothing more. -/
theorem one_end {n : ℕ → ℕ} (hs : Selves B M top n act) (E : ℕ) (d) : ∀ m, m + d = E → (∀ m', m ≤ m' → m' < E → n m' = E - 1 - m') → ∀ h, lost B M top act d m h = ahead B M top d 0 h := by
  induction d with
  | zero => exact fun m _ _ h => (ahead_none h).symm
  | succ d ih =>
    intro m hm hn h
    have e1 : n m = d := by rw [hn m le_rfl (by omega)]; omega
    have e2 : lost B M top act d (m + 1) = ahead B M top d 0 := funext (ih (m + 1) (by omega) fun m' a b => hn m' (by omega) b)
    have := hs m h
    rw [e1, e2] at this
    rw [lost, e2]
    exact le_antisymm (le_iInf this) (iInf_le _ (act m h))

/-- Where the stretches begin, of lengths `l 0, l 1, …`. -/
def begins (l : ℕ → ℕ) (i : ℕ) : ℕ := ∑ j ∈ range i, l j

/-- Each self looks to the end of the stretch it is in. -/
def Ends (l n : ℕ → ℕ) : Prop := ∀ i m, begins l i ≤ m → m < begins l (i + 1) → n m = begins l (i + 1) - 1 - m

/-- What selves with ends lose: no more than the best plan of each stretch, planned from the start. -/
theorem by_stretches (hY : 0 < Y) (ht : Measurable top) (hA : ∀ d, Measurable (ahead B M top d 0)) {l n : ℕ → ℕ} (hn : Ends l n) (ha : ∀ m, Measurable (act m)) (hs : Selves B M top n act) (j h) :
    lost B M top act (begins l j) 0 h ≤ ∑ i ∈ range j, ahead B M top (l i) 0 h := by
  induction j with
  | zero => simp [begins, lost]
  | succ j ih =>
    have e1 : begins l (j + 1) = begins l j + l j := sum_range_succ _ _
    rw [sum_range_succ, e1, lost_cut ht ha, Nat.zero_add]
    refine add_le_add ih ?_
    rw [show lost B M top act (l j) (begins l j) = ahead B M top (l j) 0 from funext (one_end hs (begins l (j + 1)) (l j) _ e1.symm fun m' a b => hn j m' a b)]
    exact along_down (ahead_next hY ht ENNReal.zero_ne_top hA _) _ 0 h

/-- **Ends at the doublings of the length**: every agent of such selves is within a log of any agent. It isn't told `N`. -/
theorem ends_at_doublings (hY : 0 < Y) (ht : Measurable top) (hA : ∀ d, Measurable (ahead B M top d 0)) {n : ℕ → ℕ} (hn : Ends (fun i => 2 ^ i) n) (ha : ∀ m, Measurable (act m)) (hs : Selves B M top n act)
    {N : ℕ} (hN : 0 < N) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have ha' : ∀ m, Measurable ((fun m => σ' (N - 1 - m)) m) := fun m => hσ' _
  have e1 := lost_is (B := B) (M := M) hY ht ha' N N le_rfl h
  simp only [lose_run N N le_rfl] at e1
  rw [lost_is hY ht ha N N le_rfl, e1, Nat.sub_self]
  have n2 : N ≤ begins (fun i => 2 ^ i) (Nat.log 2 N + 2) := by
    have h1 := Nat.lt_pow_succ_log_self (b := 2) (by norm_num) N
    refine h1.le.trans ?_
    exact single_le_sum (f := fun i => 2 ^ i) (fun _ _ => Nat.zero_le _) (mem_range.2 (Nat.lt_succ_self _))
  exact (lost_mono' n2 0 h).trans ((by_stretches hY ht hA hn ha hs _ h).trans (doublings hY ht hA hN ha' h))

/-- **Ends where the least loss from the start has doubled**: every agent of such selves loses at most `4` times what any agent does, at every length. The stretches are set by the record it starts from. -/
theorem ends_at_losses (hY : 0 < Y) (ht : Measurable top) (hA : ∀ d, Measurable (ahead B M top d 0)) {l n : ℕ → ℕ} (hn : Ends l n) (ha : ∀ m, Measurable (act m)) (hs : Selves B M top n act)
    (h : H) (hl : ∀ i, 0 < l i ∧ ahead B M top (l i) 0 h ≤ 2 ^ i * cert B M top h ∧ 2 ^ i * cert B M top h ≤ ahead B M top (l i + 1) 0 h)
    {N : ℕ} (hN : 0 < N) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 4 * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  classical
  have ha' : ∀ m, Measurable ((fun m => σ' (N - 1 - m)) m) := fun m => hσ' _
  have e1 := lost_is (B := B) (M := M) hY ht ha' N N le_rfl h
  simp only [lose_run N N le_rfl] at e1
  rw [lost_is hY ht ha N N le_rfl, e1, Nat.sub_self]
  set V := lost B M top (fun m => σ' (N - 1 - m)) N 0 h
  have any : ∀ d ≤ N, ahead B M top d 0 h ≤ V := fun d hd => by
    refine (ahead_any (B := B) (M := M) ht ha' ENNReal.zero_ne_top d 0 h).trans ?_
    rw [zero_mul, add_zero]; exact lost_mono' hd 0 h
  have far : ∀ i, i ≤ begins l i := fun i => by
    calc i = ∑ _j ∈ range i, 1 := by simp
      _ ≤ _ := sum_le_sum fun j _ => (hl j).1
  have ex : ∃ j, N ≤ begins l j := ⟨N, far N⟩
  obtain ⟨j, hj⟩ : ∃ j, Nat.find ex = j + 1 := ⟨Nat.find ex - 1, by
    have : Nat.find ex ≠ 0 := fun e => by have := Nat.find_spec ex; rw [e] at this; simp [begins] at this; omega
    omega⟩
  have h1 : N ≤ begins l (j + 1) := hj ▸ Nat.find_spec ex
  have h2 : ¬ N ≤ begins l j := Nat.find_min ex (by omega)
  have h3 : ∀ j, ∑ i ∈ range j, (2 : ℝ≥0∞) ^ i * cert B M top h ≤ 2 ^ j * cert B M top h := fun j => by
    induction j with
    | zero => simp
    | succ j ih => rw [sum_range_succ]; refine (add_le_add ih le_rfl).trans (le_of_eq ?_); ring
  have h4 : lost B M top act N 0 h ≤ 2 ^ (j + 1) * cert B M top h :=
    (lost_mono' h1 0 h).trans ((by_stretches hY ht hA hn ha hs _ h).trans ((sum_le_sum fun i _ => (hl i).2.1).trans (h3 _)))
  refine h4.trans ?_
  cases j with
  | zero =>
    have := any 1 hN; rw [ahead_one hY] at this
    exact mul_le_mul' (by norm_num) this
  | succ j =>
    have h5 : l j + 1 ≤ N := by
      have : begins l (j + 1) = begins l j + l j := sum_range_succ _ _
      omega
    calc _ = 4 * (2 ^ j * cert B M top h) := by ring
      _ ≤ _ := mul_le_mul_right ((hl j).2.2.trans (any _ h5)) _

lemma lost_same (n) : ∀ m, (∀ m', m ≤ m' → act m' = act' m') → ∀ h, lost B M top act n m h = lost B M top act' n m h := by
  induction n with
  | zero => exact fun _ _ _ => rfl
  | succ n ih => exact fun m hm h => by rw [lost, lost, hm m le_rfl, funext (ih (m + 1) fun m' a => hm m' (by omega))]

/-- **There are such selves** if after some episode `S` each looks no further than its own way. -/
theorem selves_are [Finite U] [Nonempty U] (ht : Measurable top) (n : ℕ → ℕ) (S : ℕ) (hS : ∀ m, S ≤ m → n m = 0) : ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ Selves B M top n act := by
  have key : ∀ d ≤ S, ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ ∀ m, S - d ≤ m → ∀ h u, lacks B M top h (act m h) + next B M (lost B M top act (n m) (m + 1)) h (act m h) ≤ lacks B M top h u + next B M (lost B M top act (n m) (m + 1)) h u := fun d => by
    induction d with
    | zero =>
      intro _
      obtain ⟨act, ha, hf⟩ := goes_by (B := B) (M := M) (top := top) (W := fun _ _ => 0) ht fun _ => measurable_const
      refine ⟨act, ha, fun m hm h u => ?_⟩
      have := (hf m h)
      rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul] at this
      rw [hS m hm]
      exact this.trans (iInf_le _ u)
    | succ d ih =>
      intro hd
      obtain ⟨act, ha, hf⟩ := ih (by omega)
      obtain ⟨a, ha', hf'⟩ := goes_by (B := B) (M := M) (top := top) (W := fun m => lost B M top act (n (m - 1)) m) ht fun m => lost_meas ht ha _ _
      refine ⟨Function.update act (S - (d + 1)) (a (S - (d + 1))), fun m => ?_, fun m hm h u => ?_⟩
      · by_cases e : m = S - (d + 1)
        · subst e; rw [Function.update_self]; exact ha' _
        · rw [Function.update_of_ne e]; exact ha m
      · have e2 : lost B M top (Function.update act (S - (d + 1)) (a (S - (d + 1)))) (n m) (m + 1) = lost B M top act (n m) (m + 1) :=
          funext (lost_same _ _ fun m' h' => Function.update_of_ne (by omega) _ _)
        rw [e2]
        by_cases e : m = S - (d + 1)
        · rw [e, Function.update_self]
          have := hf' (S - (d + 1)) h
          rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul] at this
          exact this.trans (iInf_le _ u)
        · rw [Function.update_of_ne e]; exact hf m (by omega) h u
  obtain ⟨act, ha, hf⟩ := key S le_rfl
  exact ⟨act, ha, fun m h u => hf m (by omega) h u⟩
/-- **There are selves with ends**, for any stretches. -/
theorem ends_are [Finite U] [Nonempty U] (ht : Measurable top) (hA : ∀ d, Measurable (ahead B M top d 0)) {l n : ℕ → ℕ} (hl : ∀ i, 0 < l i) (hn : Ends l n) : ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ Selves B M top n act := by
  classical
  obtain ⟨act, ha, hf⟩ := goes_by (B := B) (M := M) (top := top) (W := fun m => ahead B M top (n (m - 1)) 0) ht fun m => hA _
  have hf' : ∀ m h u, lacks B M top h (act m h) + next B M (ahead B M top (n m) 0) h (act m h) ≤ lacks B M top h u + next B M (ahead B M top (n m) 0) h u := fun m h u => by
    have := hf m h
    rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul] at this
    exact this.trans (iInf_le _ u)
  have key : ∀ E d m, m + d = E → (∀ m', m ≤ m' → m' < E → n m' = E - 1 - m') → ∀ h, lost B M top act d m h = ahead B M top d 0 h := fun E d => by
    induction d with
    | zero => exact fun m _ _ h => (ahead_none h).symm
    | succ d ih =>
      intro m hm hn h
      have e1 : n m = d := by rw [hn m le_rfl (by omega)]; omega
      have := hf' m h
      rw [e1] at this
      rw [lost, funext (ih (m + 1) (by omega) fun m' a b => hn m' (by omega) b)]
      exact le_antisymm (le_iInf this) (iInf_le _ (act m h))
  refine ⟨act, ha, fun m h u => ?_⟩
  have far : ∀ i, i ≤ begins l i := fun i => by
    calc i = ∑ _j ∈ range i, 1 := by simp
      _ ≤ _ := sum_le_sum fun j _ => hl j
  have ex : ∃ j, m < begins l j := ⟨m + 1, far _⟩
  obtain ⟨j, hj⟩ : ∃ j, Nat.find ex = j + 1 := ⟨Nat.find ex - 1, by
    have : Nat.find ex ≠ 0 := fun e => by have := Nat.find_spec ex; rw [e] at this; simp [begins] at this
    omega⟩
  have h1 : m < begins l (j + 1) := hj ▸ Nat.find_spec ex
  have h2 : ¬ m < begins l j := Nat.find_min ex (by omega)
  have e1 := hn j m (not_lt.1 h2) h1
  rw [funext (key (begins l (j + 1)) (n m) (m + 1) (by omega) fun m' a b => hn j m' (by omega) b)]
  exact hf' m h u
end More

/-! ### Where they fail: a dare that seems bad -/

section Dares
variable {H : Type*} [MeasurableSpace H] {Y : ℝ} {M : Mind Unit H Y} {act : ℕ → H → Bool} {n : ℕ → ℕ} {z : ℝ} {h : H}

/-- The record it starts from: width 1, and going seems to lose `z`. -/
def Far (M : Mind Unit H Y) (z : ℝ) (h : H) : Prop := M.C h = 1 ∧ M.mean h = fun _ => -z

/-- What isn't known there. -/
noncomputable def slight (z : ℝ) : ℝ≥0∞ := ∫⁻ w : Unit → ℝ, ENNReal.ofReal (Belief.normalVec 1 (fun _ => -z) w) * ENNReal.ofReal (better w)

lemma far_same {h h' : H} (f : Far M z h) (s : Same M h h') : Far M z h' := ⟨s.1.symm.trans f.1, s.2.symm.trans f.2⟩

lemma far_stay (f : Far M z h) : lacks dare M better h false = slight z := by
  simp only [lacks, Mind.bel, f.1, f.2, dare_pay, slight]; simp

lemma far_cert (hY : 0 < Y) (hz : 0 ≤ z) (f : Far M z h) : cert dare M better h = slight z := by
  have := lacks_is (B := dare) (M := M) hY dare_up dare_best better_meas h false
  rw [far_stay f, f.2] at this
  simpa [better, dare_pay, hz] using this.symm

lemma far_go (hY : 0 < Y) (hz : 0 ≤ z) (f : Far M z h) : lacks dare M better h true = slight z + ENNReal.ofReal z := by
  rw [lacks_is (B := dare) (M := M) hY dare_up dare_best better_meas h true, far_cert hY hz f, f.2]
  simp [better, dare_pay, hz]

lemma slight_pos (z : ℝ) : 0 < slight z := by
  rw [pos_iff_ne_zero]
  intro h0
  have c1 : Continuous fun w : Unit → ℝ => Belief.normalVec (1 : Matrix Unit Unit ℝ) (fun _ => -z) w * better w := (normalVec_cont _ _).mul (continuous_const.max (continuous_apply _))
  have e : slight z = ∫⁻ w : Unit → ℝ, ENNReal.ofReal (Belief.normalVec 1 (fun _ => -z) w * better w) := lintegral_congr fun w => (ENNReal.ofReal_mul (normalVec_nonneg _ _ _)).symm
  rw [e, lintegral_eq_zero_iff c1.measurable.ennreal_ofReal] at h0
  have h1 := (ENNReal.continuous_ofReal.comp c1).ae_eq_iff_eq volume (g := fun _ => 0) continuous_const |>.1 h0
  have h2 := congrFun h1 fun _ => 1
  simp only [Function.comp, ENNReal.ofReal_eq_zero] at h2
  have : 0 < Belief.normalVec (1 : Matrix Unit Unit ℝ) (fun _ => -z) (fun _ => 1) := by unfold Belief.normalVec; simp; positivity
  simp [better] at h2; linarith

/-- It is slight: `exp (1/2 - z)` at most. -/
lemma slight_le (f : Far M z h) : slight z ≤ ENNReal.ofReal (Real.exp (1 / 2 - z)) := by
  have h1 := tilt_is (M := M) (fun _ => 1) h
  have e : (fun _ => 1 : Unit → ℝ) ⬝ᵥ M.mean h + (fun _ => 1 : Unit → ℝ) ⬝ᵥ M.C h *ᵥ (fun _ => 1) / 2 = 1 / 2 - z := by
    rw [f.1, f.2]; simp [dotProduct]; ring
  rw [e] at h1
  rw [← h1, ← far_stay f]
  refine lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
  rw [dare_pay, better]
  have : (fun _ => 1 : Unit → ℝ) ⬝ᵥ w = w () := by simp [dotProduct]
  rw [this]
  simp only [Bool.false_eq_true, ite_false, sub_zero]
  exact max_le (Real.exp_pos _).le (by linarith [Real.add_one_le_exp (w ())])

/-- After it went once, not to know costs `Y` an episode at most. -/
lemma went_cert (hY : 0 < Y) {h h' : H} (g : Goes dare M true () 1 h h') : cert dare M better h' ≤ ENNReal.ofReal Y := by
  refine (iInf_le _ _).trans (near_mean hY h' hY ?_)
  obtain ⟨k0, k1⟩ := known_one (M := M) h'
  have e := told_go hY g
  rw [ite_eq_left rfl] at e
  rw [k1, div_le_iff₀ k0, e]
  have := (known_one (M := M) h).1
  have : Y ^ 2 * (Y ^ 2)⁻¹ = 1 := mul_inv_cancel₀ (by positivity)
  nlinarith [mul_pos (pow_pos hY 2) (known_one (M := M) h).1]

/-- Selves that count on no one after `S` lose no more than they would by the mean. -/
lemma selves_up {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ} {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {act : ℕ → H → U}
    (hY : 0 < Y) (ht : Measurable top) (hs : Selves B M top n act) {S : ℕ} (hS : n S = 0) (hn : ∀ m, n m ≤ n (m + 1) + 1) (i) : ∀ m, m + i = S → ∀ j ≤ n m + 1, ∀ h, lost B M top act j m h ≤ (i + 1 : ℕ) * cert B M top h := by
  have base : ∀ m j, j ≤ n m + 1 → ∀ h u, lost B M top act j m h ≤ lacks B M top h u + next B M (lost B M top act (n m) (m + 1)) h u := fun m j hj h u =>
    (lost_mono' hj m h).trans (hs m h u)
  induction i with
  | zero =>
    intro m hm j hj h
    rw [zero_add, Nat.cast_one, one_mul]
    refine le_iInf fun u => (base m j hj h u).trans (le_of_eq ?_)
    rw [show n m = 0 by rw [← hS, ← hm, add_zero]]
    change _ + next B M (fun _ => 0) h u = _
    rw [next_const B M hY, add_zero]
  | succ i ih =>
    intro m hm j hj h
    have h1 : ∀ u, lost B M top act j m h ≤ lacks B M top h u + (i + 1 : ℕ) * cert B M top h := fun u => by
      refine (base m j hj h u).trans (add_le_add le_rfl ((next_mono B M (ih (m + 1) (by omega) (n m) (hn m)) h u).trans ?_))
      rw [next_mul B M (ENNReal.natCast_ne_top _)]; exact mul_le_mul_right (cert_next hY ht h u) _
    refine (le_iInf h1).trans (le_of_eq ?_)
    rw [← ENNReal.iInf_add]; change cert B M top h + _ = _
    push_cast; ring

/-- From the far record whoever goes at any time loses `z`, and whoever doesn't loses the slight amount each episode. -/
lemma far_loses (hY : 0 < Y) (hz : 0 ≤ z) (j : ℕ) : ∀ m h, Far M z h → min (j * slight z) (slight z + ENNReal.ofReal z) ≤ lost dare M better act j m h := by
  induction j with
  | zero => intro m h _; simp
  | succ j ih =>
    intro m h f
    rw [lost]
    cases g : act m h with
    | true => rw [far_go hY hz f]; exact (min_le_right _ _).trans le_self_add
    | false =>
      rw [far_stay f]
      have h1 : min (j * slight z) (slight z + ENNReal.ofReal z) ≤ next dare M (lost dare M better act j (m + 1)) h false := by
        refine (next_stay M hY (f := fun _ => min (j * slight z) (slight z + ENNReal.ofReal z)) (h := h) fun _ _ => rfl).ge.trans ?_
        exact next_goes dare M (f := fun _ => min (j * slight z) (slight z + ENNReal.ofReal z)) fun o h' g => by
          obtain ⟨y, rfl⟩ : ∃ y, h' = M.nx h (dare.key 0 false ()) y := by obtain ⟨y, e⟩ := g; exact ⟨y, by cases o; exact e⟩
          exact ih _ _ (far_same f (stay M h y))
      refine le_trans ?_ (add_le_add le_rfl h1)
      rw [← min_add_add_left]
      refine min_le_min (le_of_eq (by push_cast; ring)) le_add_self

/-- **Selves that count on each other go at once**, since each knows that the next would. -/
theorem goes_at_once (hY : 0 < Y) (hz : 0 ≤ z) (hs : Selves dare M better n act) {S J : ℕ} (hJS : J < S) (hS : n S = 0) (hn : ∀ m, n m ≤ n (m + 1) + 1) (hn1 : ∀ m ≤ J, 1 ≤ n m)
    (h1 : (S + 1 : ℕ) * ENNReal.ofReal Y < slight z) (h2 : ENNReal.ofReal z + (S + 1 : ℕ) * ENNReal.ofReal Y < n J * slight z) (i) : ∀ m, m + i = J → ∀ h, Far M z h → act m h = true := by
  have ts : slight z + ENNReal.ofReal z ≠ ⊤ → ∀ m ≤ J, ∀ h, Far M z h → ENNReal.ofReal z + (S + 1 : ℕ) * ENNReal.ofReal Y < next dare M (lost dare M better act (n m) (m + 1)) h false → act m h = true := fun tt m hm h f hl => by
    by_contra g
    rw [Bool.not_eq_true] at g
    have := hs m h true
    rw [g, far_stay f, far_go hY hz f, add_assoc] at this
    have ct : slight z ≠ ⊤ := ne_top_of_le_ne_top tt le_self_add
    have h3 := (ENNReal.add_le_add_iff_left ct).1 this
    have h4 : next dare M (lost dare M better act (n m) (m + 1)) h true ≤ (S + 1 : ℕ) * ENNReal.ofReal Y := by
      refine (next_goes dare M (g := fun _ => (S + 1 : ℕ) * ENNReal.ofReal Y) fun o h' g => ?_).trans (next_const dare M hY _ h _).le
      cases o
      refine (selves_up hY better_meas hs hS hn (S - (m + 1)) (m + 1) (by omega) (n m) (hn m) h').trans ?_
      refine mul_le_mul' (by exact_mod_cast (by omega)) (went_cert hY g)
    exact absurd (h3.trans (add_le_add le_rfl h4)) (not_le.2 hl)
  have next_far : ∀ (m j : ℕ) (h : H) (c : ℝ≥0∞), Far M z h → (∀ h', Far M z h' → c ≤ lost dare M better act j m h') → c ≤ next dare M (lost dare M better act j m) h false := fun m j h c f hc => by
    refine (next_const dare M hY c h false).ge.trans (next_goes dare M (f := fun _ => c) fun o h' g => ?_)
    obtain ⟨y, rfl⟩ : ∃ y, h' = M.nx h (dare.key 0 false ()) y := by obtain ⟨y, e⟩ := g; exact ⟨y, by cases o; exact e⟩
    exact hc _ (far_same f (stay M h y))
  have h3 : ENNReal.ofReal z + (S + 1 : ℕ) * ENNReal.ofReal Y < slight z + ENNReal.ofReal z := by
    rw [add_comm (slight z)]; exact (ENNReal.add_lt_add_iff_left ENNReal.ofReal_ne_top).2 h1
  induction i with
  | zero =>
    intro m hm h f
    rw [add_zero] at hm; subst hm
    exact ts (by have := slight_le f; exact ENNReal.add_ne_top.2 ⟨ne_top_of_le_ne_top ENNReal.ofReal_ne_top this, ENNReal.ofReal_ne_top⟩) m le_rfl h f
      ((lt_min h2 h3).trans_le (next_far _ _ _ _ f fun h' f' => far_loses hY hz _ _ _ f'))
  | succ i ih =>
    intro m hm h f
    refine ts (by have := slight_le f; exact ENNReal.add_ne_top.2 ⟨ne_top_of_le_ne_top ENNReal.ofReal_ne_top this, ENNReal.ofReal_ne_top⟩) m (by omega) h f (h3.trans_le (next_far _ _ _ _ f fun h' f' => ?_))
    obtain ⟨j, hj⟩ : ∃ j, n m = j + 1 := ⟨n m - 1, by have := hn1 m (by omega); omega⟩
    rw [hj, lost, ih (m + 1) (by omega) h' f', far_go hY hz f']; exact le_self_add
end Dares

section Fails
variable {H : Type*} [MeasurableSpace H] {Y : ℝ} {M : Mind Unit H Y} {act : ℕ → H → Bool} {z : ℝ} {h : H}

/-- To stay for ever loses the slight amount each episode. -/
lemma stay_loses (hY : 0 < Y) (j : ℕ) : ∀ (m : ℕ) (h : H), Far M z h → (∀ m' < m + j, m ≤ m' → ∀ h, Far M z h → act m' h = false) → lost dare M better act j m h = j * slight z := by
  induction j with
  | zero => intro m h _ _; simp [lost]
  | succ j ih =>
    intro m h f ha
    rw [lost, ha m (by omega) le_rfl h f, far_stay f, next_stay M hY fun h' s => ih (m + 1) h' (far_same f s) fun m' a b => ha m' (by omega) (by omega)]
    push_cast; ring

/-- As far as the episode count, but counting on no one after `S`. -/
def window (S m : ℕ) : ℕ := min (m + 1) (S - 1 - m)

/-- **To count on the later selves alone can be as bad as one likes.** For any `K` and `L` there is a dare that seems bad enough, for every last episode `S` from some on: there are such selves, and all of them lose more than `K` times what another agent does, for all lengths up to `L`. -/
theorem own_fails (K L : ℕ) : ∃ z : ℝ, 0 < z ∧ ∃ S₀ : ℕ, ∀ S ≥ S₀, ∃ (Y : ℝ) (hY : 0 < Y) (h : {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ)), Far (plain hY) z h ∧
    (∃ act : ℕ → {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ) → Bool, (∀ m, Measurable (act m)) ∧ Selves dare (plain hY) better (window S) act) ∧
    ∃ σ' : ℕ → {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ) → Bool, (∀ n, Measurable (σ' n)) ∧ ∀ act, (∀ m, Measurable (act m)) → Selves dare (plain hY) better (window S) act → ∀ N, 0 < N → N ≤ L →
      K * ∫⁻ w, (plain hY).bel h w * dare.lose (plain hY) better σ' N w h < ∫⁻ w, (plain hY).bel h w * dare.lose (plain hY) better (run act N) N w h := by
  set z : ℝ := 1 + K * L with hzd
  have z1 : 1 ≤ z := by rw [hzd]; linarith [show (0 : ℝ) ≤ K * L by positivity]
  have z0 : 0 < z := by linarith
  have ex : ∀ {Y : ℝ} (hY : 0 < Y), Far (plain hY) z (⟨1, PosDef.one⟩, fun _ => -z) := fun hY => ⟨rfl, rfl⟩
  have c1 : slight z ≤ 1 := (slight_le (ex one_pos)).trans (by rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (Real.exp_le_one_iff.2 (by linarith)))
  have ct : slight z ≠ ⊤ := ne_top_of_le_ne_top ENNReal.one_ne_top c1
  have cp := ENNReal.toReal_pos (slight_pos z).ne' ct
  obtain ⟨J, hJ⟩ := ENNReal.exists_nat_mul_gt (a := slight z) (b := ENNReal.ofReal z + 1) (slight_pos z).ne' (by finiteness)
  refine ⟨z, z0, 2 * J + 2, fun S hS => ?_⟩
  have S0 : (0 : ℝ) < (S + 1 : ℕ) := by positivity
  set Y : ℝ := (slight z).toReal / 2 / (S + 1 : ℕ) with hYd
  have hY : 0 < Y := by positivity
  have hSY : (S + 1 : ℕ) * ENNReal.ofReal Y = ENNReal.ofReal ((slight z).toReal / 2) := by
    rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul S0.le, hYd]; congr 1; field_simp
  have h1 : (S + 1 : ℕ) * ENNReal.ofReal Y < slight z := by
    rw [hSY, ENNReal.ofReal_lt_iff_lt_toReal (by positivity) ct]; linarith
  have hn : ∀ m, window S m ≤ window S (m + 1) + 1 := fun m => by unfold window; omega
  have hS0 : ∀ m, S ≤ m → window S m = 0 := fun m hm => by unfold window; omega
  refine ⟨Y, hY, _, ex hY, selves_are better_meas _ S hS0, fun _ _ => false, fun _ => measurable_const, fun act ha hs N N0 NL => ?_⟩
  have e1 := lost_is (B := dare) (M := plain hY) hY better_meas (act := fun _ _ => false) (fun _ => measurable_const) N N le_rfl (⟨1, PosDef.one⟩, fun _ => -z)
  rw [show run (fun _ _ => false) N = fun _ _ => false from rfl] at e1
  rw [e1, lost_is hY better_meas ha N N le_rfl, Nat.sub_self, stay_loses hY N 0 _ (ex hY) fun _ _ _ _ _ => rfl]
  have go := goes_at_once hY z0.le hs (S := S) (J := J) (by omega) (hS0 S le_rfl) hn (fun m hm => by unfold window; omega) h1 (by
    refine (add_le_add le_rfl (h1.le.trans c1)).trans_lt (hJ.trans_le (mul_le_mul_left (by exact_mod_cast (by unfold window; omega)) _))) J 0 (zero_add _) _ (ex hY)
  obtain ⟨N', rfl⟩ : ∃ N', N = N' + 1 := ⟨N - 1, by omega⟩
  rw [lost, go, far_go hY z0.le (ex hY)]
  calc (K : ℝ≥0∞) * ((N' + 1 : ℕ) * slight z) ≤ K * (L * 1) := by gcongr
    _ = ENNReal.ofReal (K * L) := by rw [mul_one, ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast, ENNReal.ofReal_natCast]
    _ < ENNReal.ofReal z := (ENNReal.ofReal_lt_ofReal_iff z0).2 (by rw [hzd]; linarith)
    _ ≤ _ := le_add_self.trans le_self_add

/-- **A critic too low by one factor never goes**, where going seems to lose enough. -/
lemma low_stays (hY : 0 < Y) (hz : 0 ≤ z) {W : ℕ → H → ℝ≥0∞} (hO : Own dare M better W) (hW : ∀ m, Measurable (W m)) (later : ∀ m h a, next dare M (W m) h a ≤ W m h) (grows : ∀ m h, W (m + 1) h ≤ W m h + cert dare M better h)
    {θ : ℝ≥0} (hf : Follows dare M better (fun m h => θ * W m h) 0 act) (hN : θ * (slight z + ENNReal.ofReal z + ENNReal.ofReal Y) < ENNReal.ofReal z) (m : ℕ) (h : H) (f : Far M z h) : act m h = false := by
  by_contra g
  rw [Bool.not_eq_false] at g
  have h0 := hf m h
  rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul, g] at h0
  set G := next dare M (W (m + 1)) h true with hG
  have ct : slight z ≠ ⊤ := ne_top_of_le_ne_top ENNReal.ofReal_ne_top (slight_le f)
  have Gt : G ≠ ⊤ := by
    refine ne_top_of_le_ne_top (b := (m + 1 + 1 : ℕ) * cert dare M better h) (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) (by rw [far_cert hY hz f]; exact ct)) ?_
    exact (later _ _ _).trans ((hO _ _).trans_le (min_le_left _ _))
  have h2 : W (m + 1) h ≤ slight z + ENNReal.ofReal z + (G + ENNReal.ofReal Y) := by
    refine ((hO _ _).trans_le (min_le_right _ _)).trans ((iInf_le _ true).trans ?_)
    rw [now, far_go hY hz f]
    refine add_le_add le_rfl ((next_mono dare M (grows (m + 1)) h true).trans ?_)
    rw [next_add dare M (hW _)]
    refine add_le_add le_rfl ((next_goes dare M (g := fun _ => ENNReal.ofReal Y) fun o h' g => ?_).trans (next_const dare M hY _ _ _).le)
    cases o; exact went_cert hY g
  have h1 : slight z + (ENNReal.ofReal z + θ * G) ≤ slight z + (θ * (slight z + ENNReal.ofReal z + ENNReal.ofReal Y) + θ * G) := by
    calc _ = now dare M better (fun m h => θ * W m h) m h true := by rw [now, far_go hY hz f, next_mul dare M ENNReal.coe_ne_top, add_assoc]
      _ ≤ now dare M better (fun m h => θ * W m h) m h false := h0.trans (iInf_le _ false)
      _ = slight z + θ * next dare M (W (m + 1)) h false := by rw [now, far_stay f, next_mul dare M ENNReal.coe_ne_top]
      _ ≤ slight z + θ * (slight z + ENNReal.ofReal z + (G + ENNReal.ofReal Y)) := by gcongr; exact (later _ _ _).trans h2
      _ = _ := by ring
  exact absurd ((ENNReal.add_le_add_iff_right (ENNReal.mul_ne_top ENNReal.coe_ne_top Gt)).1 ((ENNReal.add_le_add_iff_left ct).1 h1)) (not_le.2 hN)

lemma beats_logs {a : ℝ} (a0 : 0 < a) (p : ℕ) : ∃ N : ℕ, 0 < N ∧ (1 + Real.log N) ^ p ≤ a * N := by
  have h1 := (Real.isLittleO_pow_log_id_atTop (n := p)).bound (show 0 < a / Real.exp 1 by positivity)
  obtain ⟨N, h2, h3⟩ := (((tendsto_natCast_atTop_atTop (R := ℝ)).const_mul_atTop (Real.exp_pos 1)).eventually h1 |>.and (Filter.eventually_ge_atTop 1)).exists
  have N0 : (0 : ℝ) < N := by exact_mod_cast h3
  refine ⟨N, h3, ?_⟩
  rw [Real.log_mul (Real.exp_pos 1).ne' N0.ne', Real.log_exp, id, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos (by positivity : 0 < Real.exp 1 * (N : ℝ))] at h2
  refine (le_abs_self _).trans (h2.trans (le_of_eq ?_))
  field_simp

/-- **An error by one factor adds up over the life, and choosing anew doesn't stop it.** Take what the least own critic says, at every record too little by the same factor `θ < 1`, as near to `1` as one likes. It is off from its equation by no more than what isn't known, and it is nowhere too gloomy. In one and the same `dare`, with any noise up to `1`, every agent that goes by it stays for ever, and loses in the end more than any power of the log times what another does. -/
theorem too_low {θ : ℝ≥0} (hθ : θ < 1) : ∃ z : ℝ, 0 < z ∧ ∀ (Y : ℝ) (hY : 0 < Y), Y ≤ 1 → ∃ W, Own dare (plain hY) better W ∧ Sound dare (plain hY) better (fun m h => θ * W m h) 1 1 ∧ (∀ S, Sees dare (plain hY) better (fun m h => θ * W m h) 3 0 S) ∧
    (∃ act, (∀ m, Measurable (act m)) ∧ Follows dare (plain hY) better (fun m h => θ * W m h) 0 act) ∧ (∃ h, Far (plain hY) z h) ∧
    ∀ act, (∀ m, Measurable (act m)) → Follows dare (plain hY) better (fun m h => θ * W m h) 0 act → ∀ h, Far (plain hY) z h → ∀ K : ℝ, 0 ≤ K → ∀ p : ℕ,
      ∃ (N : ℕ) (σ' : ℕ → {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ) → Bool), 0 < N ∧ (∀ n, Measurable (σ' n)) ∧
        ENNReal.ofReal (K * (1 + Real.log N) ^ p) * ∫⁻ w, (plain hY).bel h w * dare.lose (plain hY) better σ' N w h < ∫⁻ w, (plain hY).bel h w * dare.lose (plain hY) better (run act N) N w h := by
  have t1 : (θ : ℝ) < 1 := by exact_mod_cast hθ
  have t0 : (0 : ℝ) ≤ θ := θ.2
  set z : ℝ := 2 / (1 - θ) with hzd
  have hz1 : z * (1 - θ) = 2 := div_mul_cancel₀ _ (by linarith)
  have z2 : 2 ≤ z := by nlinarith [show 0 < z from div_pos two_pos (by linarith)]
  have z0 : 0 ≤ z := by linarith
  refine ⟨z, by linarith, fun Y hY Y1 => ?_⟩
  obtain ⟨W, hO, hW, later, grows, hs⟩ := least_own (B := dare) (M := plain hY) hY better_meas
  refine ⟨W, hO, hs θ, fun S m hm h => (mul_le_of_le_one_left' (by exact_mod_cast hθ.le)).trans (own_sees hY better_meas hO S m hm h), goes_by better_meas fun m => (hW m).const_mul _, ⟨(⟨1, PosDef.one⟩, fun _ => -z), rfl, rfl⟩, fun act ha hf h f K hK p => ?_⟩
  have c1 : slight z ≤ 1 := (slight_le f).trans (by rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (Real.exp_le_one_iff.2 (by linarith)))
  have ct : slight z ≠ ⊤ := ne_top_of_le_ne_top ENNReal.one_ne_top c1
  have cp := ENNReal.toReal_pos (slight_pos z).ne' ct
  set c := (slight z).toReal with hc
  have ec : slight z = ENNReal.ofReal c := (ENNReal.ofReal_toReal ct).symm
  have key : θ * (slight z + ENNReal.ofReal z + ENNReal.ofReal Y) < ENNReal.ofReal z := by
    calc _ ≤ (θ : ℝ≥0∞) * (1 + ENNReal.ofReal z + ENNReal.ofReal 1) := by gcongr
      _ = ENNReal.ofReal (θ * (1 + z + 1)) := by rw [ENNReal.ofReal_mul t0, ENNReal.ofReal_add (by positivity) one_pos.le, ENNReal.ofReal_add one_pos.le z0, ENNReal.ofReal_one, ENNReal.ofReal_coe_nnreal]
      _ < _ := (ENNReal.ofReal_lt_ofReal_iff (by linarith)).2 (by nlinarith)
  obtain ⟨t, tp, ht⟩ := beats_logs (a := c / ((K + 1) * 3 ^ p * (2 * (z + 2)))) (by positivity) p
  have t0' : (0 : ℝ) < t := by exact_mod_cast tp
  have t1' : (1 : ℝ) ≤ t := by exact_mod_cast tp
  refine ⟨t ^ 3, run (bold (plain hY) (t ^ 2)) (t ^ 3), pow_pos tp 3, fun n => bold_meas _ _, ?_⟩
  rw [lost_is hY better_meas (fun m => bold_meas _ m) _ _ le_rfl, lost_is hY better_meas ha _ _ le_rfl, Nat.sub_self, stay_loses hY _ 0 _ f fun m _ _ h f => low_stays hY z0 hO hW later grows hf key m h f]
  have h1 : lost dare (plain hY) better (bold (plain hY) (t ^ 2)) (t ^ 3) 0 h ≤ ENNReal.ofReal (t ^ 2 * (z + 2)) := by
    have e : t ^ 3 = t ^ 2 + (t ^ 3 - t ^ 2) := (Nat.add_sub_cancel' (Nat.pow_le_pow_right tp (by norm_num))).symm
    rw [e]
    refine (bold_before hY (s := Y / t) (by positivity) _ _ 0 (zero_add _) h ?_).trans ?_
    · rw [f.1]
      have : 1 / (Y / (t : ℝ)) ^ 2 = (t : ℝ) ^ 2 * (Y ^ 2)⁻¹ := by field_simp
      rw [this]; push_cast; simp
    · rw [far_go hY z0 f]
      have h2 : ((t ^ 3 - t ^ 2 : ℕ) : ℝ≥0∞) * ENNReal.ofReal (Y / t) ≤ (t ^ 2 : ℕ) := by
        rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
        refine ENNReal.ofReal_le_ofReal ?_
        calc _ ≤ ((t ^ 3 : ℕ) : ℝ) * (1 / t) := by gcongr; exact Nat.sub_le _ _
          _ = _ := by push_cast; field_simp
      calc _ ≤ ((t ^ 2 : ℕ) : ℝ≥0∞) * (1 + ENNReal.ofReal z) + (t ^ 2 : ℕ) := by gcongr
        _ = ((t ^ 2 : ℕ) : ℝ≥0∞) * (1 + ENNReal.ofReal z + 1) := by ring
        _ = _ := by rw [← ENNReal.ofReal_natCast, show z + 2 = 1 + z + 1 by ring, ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_add (by positivity) one_pos.le, ENNReal.ofReal_add one_pos.le z0, ENNReal.ofReal_one]; push_cast; rfl
  refine (mul_le_mul_right h1 _).trans_lt ?_
  have l0 : 0 ≤ Real.log t := Real.log_natCast_nonneg t
  have l3 : Real.log ((t ^ 3 : ℕ) : ℝ) = 3 * Real.log t := by push_cast; rw [Real.log_pow]; norm_num
  rw [ec, ← ENNReal.ofReal_natCast, l3, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_lt_ofReal_iff (by positivity)]
  have h2 : (1 + 3 * Real.log t) ^ p ≤ 3 ^ p * (1 + Real.log t) ^ p := by rw [← mul_pow]; exact pow_le_pow_left₀ (by positivity) (by linarith) p
  have h3 : (1 + Real.log t) ^ p * ((K + 1) * 3 ^ p * (2 * (z + 2))) ≤ c * t := by
    calc _ ≤ c / ((K + 1) * 3 ^ p * (2 * (z + 2))) * t * ((K + 1) * 3 ^ p * (2 * (z + 2))) := by gcongr
      _ = _ := by field_simp
  set Q := 3 ^ p * (1 + Real.log t) ^ p * (z + 2) with hQ
  have Q0 : 0 < Q := by positivity
  calc _ ≤ K * (3 ^ p * (1 + Real.log t) ^ p) * (t ^ 2 * (z + 2)) := by gcongr
    _ = t ^ 2 * (K * Q) := by rw [hQ]; ring
    _ < t ^ 2 * ((K + 1) * Q * 2) := mul_lt_mul_of_pos_left (by linarith [mul_nonneg hK Q0.le]) (by positivity)
    _ = t ^ 2 * ((1 + Real.log t) ^ p * ((K + 1) * 3 ^ p * (2 * (z + 2)))) := by rw [hQ]; ring
    _ ≤ t ^ 2 * (c * t) := by gcongr
    _ = _ := by push_cast; ring
end Fails

/-! ### A prize behind veils: each step ahead counts -/

/-- To stay, to go, or to ask one of the questions. -/
inductive Move (ι : Type*) | stay | go | ask (i : Option ι)
deriving DecidableEq, Fintype

instance (ι : Type*) : MeasurableSpace (Move ι) := ⊤
instance (ι : Type*) : DiscreteMeasurableSpace (Move ι) := ⟨fun _ => trivial⟩
instance (ι : Type*) : Nonempty (Move ι) := ⟨.stay⟩

section Veils
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The prize is the number `none`. The others are veils. -/
def prize : Option ι → ℝ := Pi.single none 1

/-- What a question tells: the prize and all veils in one sum, or one veil. -/
def answer : Option ι → Option ι → ℝ
  | none => fun _ => 1
  | some j => Pi.single (some j) 1

/-- What isn't told as long as a question isn't asked. -/
def hid : Option ι → Option ι → ℝ
  | none => prize
  | some j => prize - Pi.single (some j) 1

lemma answer_hid {i i' : Option ι} (h : i ≠ i') : answer i ⬝ᵥ hid i' = 0 := by
  rcases i with _ | i <;> rcases i' with _ | i'
  · exact absurd rfl h
  · simp [answer, hid, prize, dotProduct, sum_sub_distrib]
  · simp [answer, hid, prize]
  · have : i ≠ i' := fun e => h (by rw [e])
    simp [answer, hid, prize, dotProduct_sub, this]

lemma prize_hid (i : Option ι) : (prize : Option ι → ℝ) ⬝ᵥ hid i = 1 := by
  rcases i with _ | i <;> simp [hid, prize, dotProduct_sub]

lemma hid_hid (i : Option ι) : hid i ⬝ᵥ hid i ≤ 2 := by
  rcases i with _ | i
  · simp [hid, prize]
  · simp [hid, prize, dotProduct_sub]; norm_num

lemma prize_is : (prize : Option ι → ℝ) = answer none - ∑ j : ι, answer (some j) := by
  ext i
  rcases i with _ | i <;> simp [prize, answer, Finset.sum_apply, Pi.single_apply]

def moveKey : ℕ → Move ι → Option ι → ℝ
  | 0, .go => prize
  | 0, .ask i => answer i
  | 1, .ask i => -answer i
  | _, _ => 0

/-- **Veils.** To stay pays nothing and tells nothing. To go pays the prize less `T` and tells it. To ask costs `a`, and tells one of the veils, or the sum of the prize and all veils. The prize is known when all has been asked, and hardly at all before. -/
noncomputable def veils (ι : Type*) [Fintype ι] [DecidableEq ι] (T a : ℝ) : Body (Option ι) (Move ι) Unit 2 where
  p _ _ := 1
  key l u _ := moveKey l u
  fare u := match u with | .stay => 0 | .go => T | .ask _ => a
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey _ _ := .of_discrete
  mfare := .of_discrete

/-- The best pay. -/
def won (T : ℝ) (w : Option ι → ℝ) : ℝ := max 0 (prize ⬝ᵥ w - T)

variable {H : Type*} [MeasurableSpace H] {Y T a : ℝ}

lemma won_meas : Measurable (won (ι := ι) T) := measurable_const.max ((meas_dot measurable_const measurable_id).sub_const _)

lemma veils_pay (w : Option ι → ℝ) (u) : (veils ι T a).pay w u = match u with | .stay => 0 | .go => prize ⬝ᵥ w - T | .ask _ => -a := by
  cases u <;> simp [Body.pay, Body.keys, veils, moveKey, sum_range_succ]

lemma veils_up (ha : 0 ≤ a) (w : Option ι → ℝ) (u) : (veils ι T a).pay w u ≤ won T w := by
  rw [veils_pay, won]
  cases u
  exacts [le_max_left _ _, le_max_right _ _, (neg_nonpos.2 ha).trans (le_max_left _ _)]

lemma veils_best (m : Option ι → ℝ) : ∃ u, (veils ι T a).pay m u = won T m := by
  rcases le_total (prize ⬝ᵥ m - T) 0 with h | h
  · exact ⟨.stay, by rw [veils_pay, won, max_eq_left h]⟩
  · exact ⟨.go, by rw [veils_pay, won, max_eq_right h]⟩

variable {M : Mind (Option ι) H Y}

lemma veils_lacks (hY : 0 < Y) (ha : 0 ≤ a) (h : H) (u) : lacks (veils ι T a) M (won T) h u = cert (veils ι T a) M (won T) h + ENNReal.ofReal (won T (M.mean h) - (veils ι T a).pay (M.mean h) u) :=
  lacks_is hY (veils_up ha) veils_best won_meas h u

/-- What the prize is held to bring over `T`: what staying loses. -/
noncomputable def held (M : Mind (Option ι) H Y) (T : ℝ) (h : H) : ℝ≥0∞ := mean M (fun w _ => ENNReal.ofReal (won T w)) h

lemma held_is (h : H) : lacks (veils ι T a) M (won T) h .stay = held M T h := by simp only [lacks, veils_pay, sub_zero, held, mean]

lemma held_next (hY : 0 < Y) (h : H) (u) : next (veils ι T a) M (held M T) h u = held M T h := by
  have := lacks_next (B := veils ι T a) (M := M) hY (won_meas (T := T)) h .stay u
  simpa only [held_is] using this

lemma held_meas : Measurable (held M T) := by
  have := lacks_meas (B := veils ι T 0) (M := M) (won_meas (T := T)) .stay
  simpa only [held_is] using this

lemma veil_ask (ha : 0 ≤ a) (h : H) (i) : lacks (veils ι T a) M (won T) h (.ask i) = held M T h + ENNReal.ofReal a := by
  have m1 : Measurable fun w => M.bel h w * ENNReal.ofReal (won T w) := (M.bel_meas h).mul won_meas.ennreal_ofReal
  simp only [held, mean, lacks, veils_pay, sub_neg_eq_add]
  simp only [fun w => ENNReal.ofReal_add (p := won T w) (le_max_left _ _) ha, mul_add]
  rw [lintegral_add_left m1, bel_const]

lemma cert_held (h : H) : cert (veils ι T a) M (won T) h ≤ held M T h := held_is (a := a) (M := M) h ▸ iInf_le _ _

/-- Where the mean of the prize is `T` at most, by the mean one stays. -/
lemma held_cert (hY : 0 < Y) (ha : 0 ≤ a) {h : H} (hm : prize ⬝ᵥ M.mean h ≤ T) : cert (veils ι T a) M (won T) h = held M T h := by
  have := veils_lacks (T := T) (M := M) hY ha h .stay
  rw [held_is, veils_pay, won, max_eq_left (by linarith)] at this
  simpa using this.symm

lemma held_go (hY : 0 < Y) (ha : 0 ≤ a) {h : H} (hm : prize ⬝ᵥ M.mean h ≤ T) : lacks (veils ι T a) M (won T) h .go = held M T h + ENNReal.ofReal (T - prize ⬝ᵥ M.mean h) := by
  rw [veils_lacks hY ha, held_cert hY ha hm, veils_pay, won, max_eq_left (by linarith)]; congr 2; ring

lemma held_tilt {s : ℝ} (hs : 1 ≤ s) (h : H) : held M T h ≤ tilt M (s • prize) h * ENNReal.ofReal (Real.exp (-(s * T))) := by
  have m1 : Measurable fun w : Option ι → ℝ => M.bel h w * ENNReal.ofReal (Real.exp ((s • prize) ⬝ᵥ w)) := (M.bel_meas h).mul (Real.measurable_exp.comp (meas_dot measurable_const measurable_id)).ennreal_ofReal
  rw [held, tilt, mean, mean, ← lintegral_mul_const _ m1]
  refine lintegral_mono fun w => ?_
  rw [mul_assoc, ← ENNReal.ofReal_mul (Real.exp_pos _).le]
  refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
  rw [← Real.exp_add, smul_dotProduct, smul_eq_mul, won]
  have := Real.add_one_le_exp (s * (prize ⬝ᵥ w) + -(s * T))
  refine max_le (Real.exp_pos _).le ?_
  rcases le_total (prize ⬝ᵥ w - T) 0 with h | h
  · exact h.trans (Real.exp_pos _).le
  · nlinarith

/-- And no less than an exponential, for the record at the start. -/
lemma held_ge {h : H} (hC : M.C h = 1) (hm : M.mean h = 0) (T0 : 0 ≤ T) : ENNReal.ofReal (Real.exp (-((T + 3) ^ 2 / 2 + 2 * (T + 3))) / 8) ≤ held M T h := by
  set s := T + 3 with hs
  have pp : (prize : Option ι → ℝ) ⬝ᵥ prize = 1 := by simp [prize]
  have t1 : ∀ x : ℝ, tilt M (x • prize) h = ENNReal.ofReal (Real.exp (x ^ 2 / 2)) := fun x => by
    rw [tilt_is, hC, hm]; simp only [one_mulVec, dotProduct_zero, smul_dotProduct, dotProduct_smul, pp, smul_eq_mul, mul_one, zero_add]; ring_nf
  have pt : ∀ w : Option ι → ℝ, 4 * Real.exp ((s • prize) ⬝ᵥ w) ≤ 4 * Real.exp (s ^ 2 + 2 * s) * won T w + (Real.exp (((s + 1) • prize) ⬝ᵥ w) * Real.exp (-s) + Real.exp (((s - 1) • prize) ⬝ᵥ w) * Real.exp s) := fun w => by
    simp only [smul_dotProduct, smul_eq_mul]
    obtain ⟨x, hx⟩ : ∃ x, prize ⬝ᵥ w = s + x := ⟨prize ⬝ᵥ w - s, by ring⟩
    have e1 : Real.exp ((s + 1) * (s + x)) * Real.exp (-s) = Real.exp (s * (s + x)) * Real.exp x := by rw [← Real.exp_add, ← Real.exp_add]; ring_nf
    have e2 : Real.exp ((s - 1) * (s + x)) * Real.exp s = Real.exp (s * (s + x)) * Real.exp (-x) := by rw [← Real.exp_add, ← Real.exp_add]; ring_nf
    rw [hx, e1, e2, ← mul_add]
    have w0 : 0 ≤ won T w := le_max_left _ _
    have E0 := Real.exp_pos (s * (s + x))
    have four : ∀ y : ℝ, 2 ≤ y → 4 ≤ Real.exp y := fun y hy => by
      have h1 := Real.add_one_le_exp (y / 2)
      have h2 : Real.exp y = Real.exp (y / 2) ^ 2 := by rw [← Real.exp_natCast_mul]; congr 1; push_cast; ring
      rw [h2]; nlinarith
    rcases le_total 2 x with k | k
    · have := four x k; have := Real.exp_pos (-x)
      have : 0 ≤ 4 * Real.exp (s ^ 2 + 2 * s) * won T w := by positivity
      nlinarith
    rcases le_total x (-2) with k' | k'
    · have := four (-x) (by linarith); have := Real.exp_pos x
      have : 0 ≤ 4 * Real.exp (s ^ 2 + 2 * s) * won T w := by positivity
      nlinarith
    · have h1 : 1 ≤ won T w := le_trans (by rw [hx]; linarith) (le_max_right _ _)
      have h2 : Real.exp (s * (s + x)) ≤ Real.exp (s ^ 2 + 2 * s) := Real.exp_le_exp.2 (by nlinarith)
      have h3 : 0 ≤ Real.exp (s * (s + x)) * (Real.exp x + Real.exp (-x)) := by positivity
      nlinarith [Real.exp_pos (s ^ 2 + 2 * s)]
  have mt : ∀ x : ℝ, Measurable fun w : Option ι → ℝ => M.bel h w * ENNReal.ofReal (Real.exp ((x • prize) ⬝ᵥ w)) := fun x => (M.bel_meas h).mul (Real.measurable_exp.comp (meas_dot measurable_const measurable_id)).ennreal_ofReal
  have mw : Measurable fun w => M.bel h w * ENNReal.ofReal (won T w) := (M.bel_meas h).mul won_meas.ennreal_ofReal
  have big : ENNReal.ofReal 4 * tilt M (s • prize) h ≤ ENNReal.ofReal (4 * Real.exp (s ^ 2 + 2 * s)) * held M T h + (tilt M ((s + 1) • prize) h * ENNReal.ofReal (Real.exp (-s)) + tilt M ((s - 1) • prize) h * ENNReal.ofReal (Real.exp s)) := by
    rw [tilt, tilt, tilt, held, mean, mean, mean, mean, ← lintegral_const_mul _ (mt s), ← lintegral_const_mul _ mw, ← lintegral_mul_const _ (mt _), ← lintegral_mul_const _ (mt _), ← lintegral_add_left ((mt _).mul_const _), ← lintegral_add_left (mw.const_mul _)]
    refine lintegral_mono fun w => ?_
    have w0 : 0 ≤ won T w := le_max_left _ _
    calc _ = M.bel h w * ENNReal.ofReal (4 * Real.exp ((s • prize) ⬝ᵥ w)) := by rw [ENNReal.ofReal_mul (p := 4) (by norm_num)]; ring
      _ ≤ M.bel h w * ENNReal.ofReal _ := mul_le_mul_right (ENNReal.ofReal_le_ofReal (pt w)) _
      _ = _ := by
        rw [ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_mul (p := 4 * Real.exp (s ^ 2 + 2 * s)) (by positivity), ENNReal.ofReal_mul (Real.exp_pos (((s + 1) • prize) ⬝ᵥ w)).le, ENNReal.ofReal_mul (Real.exp_pos (((s - 1) • prize) ⬝ᵥ w)).le]; ring
  have hf : held M T h ≠ ⊤ := by
    refine ne_top_of_le_ne_top ?_ (held_tilt (M := M) (T := T) le_rfl h)
    rw [t1]; exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top ENNReal.ofReal_ne_top
  obtain ⟨x, x0, ex⟩ : ∃ x : ℝ, 0 ≤ x ∧ held M T h = ENNReal.ofReal x := ⟨_, ENNReal.toReal_nonneg, (ENNReal.ofReal_toReal hf).symm⟩
  rw [t1, t1, t1, ex, ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_le_ofReal_iff (by positivity)] at big
  rw [ex]
  refine ENNReal.ofReal_le_ofReal ?_
  have e1 : Real.exp ((s + 1) ^ 2 / 2) * Real.exp (-s) = Real.exp (s ^ 2 / 2) * Real.exp (1 / 2) := by rw [← Real.exp_add, ← Real.exp_add]; ring_nf
  have e2 : Real.exp ((s - 1) ^ 2 / 2) * Real.exp s = Real.exp (s ^ 2 / 2) * Real.exp (1 / 2) := by rw [← Real.exp_add, ← Real.exp_add]; ring_nf
  have half : Real.exp (1 / 2) ≤ 7 / 4 := by
    have h1 := Real.add_one_le_exp (-(1 / 8 : ℝ))
    have h2 : Real.exp (-(1 / 2)) = Real.exp (-(1 / 8 : ℝ)) ^ 4 := by rw [← Real.exp_natCast_mul]; congr 1; norm_num
    have h3 : (7 / 8 : ℝ) ^ 4 ≤ Real.exp (-(1 / 2)) := by rw [h2]; exact pow_le_pow_left₀ (by norm_num) (by linarith) 4
    have h4 : Real.exp (-(1 / 2)) * Real.exp (1 / 2 : ℝ) = 1 := by rw [← Real.exp_add]; simp
    nlinarith [Real.exp_pos (1 / 2 : ℝ)]
  rw [e1, e2] at big
  have e3 : Real.exp (s ^ 2 + 2 * s) = Real.exp (s ^ 2 / 2) * Real.exp (s ^ 2 / 2 + 2 * s) := by rw [← Real.exp_add]; ring_nf
  rw [e3] at big
  have E := Real.exp_pos (s ^ 2 / 2)
  have h5 : 1 / 8 ≤ Real.exp (s ^ 2 / 2 + 2 * s) * x := by
    have : Real.exp (s ^ 2 / 2) * 4 ≤ Real.exp (s ^ 2 / 2) * (4 * (Real.exp (s ^ 2 / 2 + 2 * s) * x) + 2 * Real.exp (1 / 2)) := by linarith
    have := le_of_mul_le_mul_left this E
    linarith
  rw [Real.exp_neg, div_le_iff₀ (by norm_num), inv_le_iff_one_le_mul₀ (Real.exp_pos _)]
  linarith
end Veils

section Behind
variable {ι : Type*} [Fintype ι] [DecidableEq ι] {H : Type*} [MeasurableSpace H] {Y T a : ℝ} {M : Mind (Option ι) H Y}

/-- What isn't told by any question outside `A` is as it was at the start. -/
def Open (M : Mind (Option ι) H Y) (A : Finset (Option ι)) (h : H) : Prop := ∀ i ∉ A, M.C h *ᵥ hid i = hid i

lemma Open.nx {A : Finset (Option ι)} {h : H} (s : Open M A h) {z : Option ι → ℝ} (hz : ∀ i ∉ A, z ⬝ᵥ hid i = 0) (y) : Open M A (M.nx h z y) := fun i hi => by
  rw [M.C_nx, step_vec, s i hi, hz i hi, zero_smul, sub_zero]

lemma open_goes {A : Finset (Option ι)} {u : Move ι} (hu : ∀ l, ∀ i ∉ A, (veils ι T a).key l u () ⬝ᵥ hid i = 0) (l) : ∀ h h', Goes (veils ι T a) M u () l h h' → Open M A h → Open M A h' := by
  induction l with
  | zero => rintro h _ rfl s; exact s
  | succ l ih => rintro h h' ⟨y, hy⟩ s; exact ih _ _ hy (s.nx (hu l) y)

lemma open_stay {A : Finset (Option ι)} {h h' : H} (g : Goes (veils ι T a) M .stay () 2 h h') (s : Open M A h) : Open M A h' :=
  open_goes (fun l i _ => by match l with | 0 | 1 | l + 2 => simp [veils, moveKey]) 2 h h' g s

lemma open_ask {A : Finset (Option ι)} {j : Option ι} {h h' : H} (g : Goes (veils ι T a) M (.ask j) () 2 h h') (s : Open M A h) : Open M (insert j A) h' :=
  open_goes (fun l i hi => by
    have : j ≠ i := fun e => hi (by simp [e])
    match l with
    | 0 => simpa [veils, moveKey] using answer_hid this
    | 1 => simpa [veils, moveKey] using answer_hid this
    | l + 2 => simp [veils, moveKey]) 2 h h' g fun i hi => s i fun k => hi (mem_insert_of_mem k)

/-- With a question open, half of the prize's width is left. -/
lemma open_width {A : Finset (Option ι)} {h : H} (s : Open M A h) (hA : A.card ≤ Fintype.card ι) : 1 / 2 ≤ prize ⬝ᵥ M.C h *ᵥ prize := by
  obtain ⟨i, hi⟩ : ∃ i, i ∉ A := by
    by_contra k; push Not at k
    have : A = univ := eq_univ_iff_forall.2 k
    rw [this, card_univ, Fintype.card_option] at hA; omega
  have e1 := s i hi
  have h1 := form_nonneg (M.pos h) (prize - (1 / 2 : ℝ) • hid i)
  have e2 : hid i ⬝ᵥ M.C h *ᵥ prize = 1 := by rw [sym_form (M.pos h), e1, prize_hid]
  simp only [mulVec_sub, mulVec_smul, e1, sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, prize_hid, e2] at h1
  linarith [hid_hid i]

/-- What a part of the answers could bring by the mean. -/
noncomputable def part (M : Mind (Option ι) H Y) (T : ℝ) (h : H) : ℝ≥0∞ := tilt M ((2 * T) • prize) h * ENNReal.ofReal (Real.exp (-(3 * T ^ 2 - 2 * T + 3 / 4)))

/-- What a part of the answers could make of going, though it seems bad. -/
noncomputable def rise (M : Mind (Option ι) H Y) (T : ℝ) (h : H) : ℝ≥0∞ := tilt M ((4 / 3 * T) • prize) h * ENNReal.ofReal (Real.exp (-(14 / 9 * T ^ 2)) / 4)

lemma part_meas : Measurable (part M T) := (tilt_meas M _).mul_const _
lemma rise_meas : Measurable (rise M T) := (tilt_meas M _).mul_const _

lemma part_next (hY : 0 < Y) (h : H) (u) : next (veils ι T a) M (part M T) h u = part M T h := by
  have e : part M T = fun h => ENNReal.ofReal (Real.exp (-(3 * T ^ 2 - 2 * T + 3 / 4))) * tilt M ((2 * T) • prize) h := funext fun h => mul_comm _ _
  rw [e, next_mul _ M ENNReal.ofReal_ne_top, tilt_next M _ hY]

lemma rise_next (hY : 0 < Y) (h : H) (u) : next (veils ι T a) M (rise M T) h u = rise M T h := by
  have e : rise M T = fun h => ENNReal.ofReal (Real.exp (-(14 / 9 * T ^ 2)) / 4) * tilt M ((4 / 3 * T) • prize) h := funext fun h => mul_comm _ _
  rw [e, next_mul _ M ENNReal.ofReal_ne_top, tilt_next M _ hY]

lemma form_smul (h : H) (x : ℝ) : (x • prize) ⬝ᵥ M.C h *ᵥ (x • prize) = x ^ 2 * (prize ⬝ᵥ M.C h *ᵥ prize) := by
  simp only [mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul]; ring

/-- Where going seems nearly right, a part of the answers accounts for it. -/
lemma held_part (hT : 1 ≤ T) {h : H} (hC : 1 / 2 ≤ prize ⬝ᵥ M.C h *ᵥ prize) (hm : T - 1 ≤ prize ⬝ᵥ M.mean h) : held M T h ≤ part M T h := by
  refine (held_tilt le_rfl h).trans ?_
  rw [part, tilt_is, tilt_is, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add, ← Real.exp_add, form_smul, form_smul, smul_dotProduct, smul_dotProduct, smul_eq_mul, smul_eq_mul]
  refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
  set C := prize ⬝ᵥ M.C h *ᵥ prize
  set μ := prize ⬝ᵥ M.mean h
  nlinarith [mul_le_mul_of_nonneg_left hm (by linarith : 0 ≤ 2 * T - 1), mul_le_mul_of_nonneg_left hC (by nlinarith : 0 ≤ 4 * T ^ 2 - 1)]

/-- And elsewhere going costs more than it could bring. -/
lemma held_rise (hT : 2 ≤ T) {h : H} (hC : 1 / 2 ≤ prize ⬝ᵥ M.C h *ᵥ prize) {X : ℝ≥0∞} : X * held M T h ≤ 1 + X ^ 2 * rise M T h := by
  have h1 : held M T h * held M T h ≤ 4 * rise M T h := by
    refine (mul_le_mul' (held_tilt (s := 2 / 3 * T) (by linarith) h) (held_tilt (s := 2 / 3 * T) (by linarith) h)).trans ?_
    rw [rise, tilt_is, tilt_is, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← ENNReal.ofReal_mul (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le), form_smul, form_smul, smul_dotProduct, smul_dotProduct, smul_eq_mul, smul_eq_mul,
      show (4 : ℝ≥0∞) = ENNReal.ofReal 4 by simp, ← ENNReal.ofReal_mul (by norm_num)]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [show ∀ x y : ℝ, 4 * (x * (y / 4)) = x * y from fun x y => by ring]
    simp only [← Real.exp_add]
    refine Real.exp_le_exp.2 ?_
    set C := prize ⬝ᵥ M.C h *ᵥ prize
    nlinarith [mul_le_mul_of_nonneg_left hC (sq_nonneg T)]
  have amgm : ∀ x : ℝ≥0∞, x ≤ 1 + x * x / 4 := fun x => by
    rcases eq_or_ne x ⊤ with rfl | hx
    · rw [ENNReal.top_mul_top, ENNReal.top_div_of_ne_top (by norm_num)]; simp
    · obtain ⟨r, rfl⟩ : ∃ r : ℝ≥0, x = r := ⟨x.toNNReal, (ENNReal.coe_toNNReal hx).symm⟩
      have : r ≤ 1 + r * r / 4 := by
        rw [← NNReal.coe_le_coe]; push_cast; nlinarith [sq_nonneg ((r : ℝ) - 2)]
      have h4 : ((r * r / 4 : ℝ≥0) : ℝ≥0∞) = r * r / 4 := by rw [ENNReal.coe_div (by norm_num)]; push_cast; rfl
      rw [← h4]; exact_mod_cast this
  refine (amgm _).trans (add_le_add le_rfl (ENNReal.div_le_of_le_mul ?_))
  calc _ = X ^ 2 * (held M T h * held M T h) := by ring
    _ ≤ X ^ 2 * (4 * rise M T h) := mul_le_mul_right h1 _
    _ = _ := by ring

/-- **A plan that leaves a question open saves next to nothing**, whatever it does: `A` has been asked, `d` ways are to come, and that isn't enough for all. -/
theorem open_plans (hY : 0 < Y) (ha : 0 ≤ a) (hT : 2 ≤ T) {X : ℝ≥0∞} (hX : X ≠ ⊤) (d) : ∀ (A : Finset (Option ι)) (h : H), Open M A h → A.card + d ≤ Fintype.card ι →
    X * held M T h ≤ ahead (veils ι T a) M (won T) d X h + (X * part M T h + X ^ 2 * rise M T h) := by
  induction d with
  | zero =>
    intro A h s hA
    have w := open_width s hA
    rcases le_total (prize ⬝ᵥ M.mean h) T with hm | hm
    · change _ ≤ X * cert _ M _ h + _
      rw [held_cert hY ha hm]; exact le_self_add
    · exact (mul_le_mul_right (held_part (by linarith) w (by linarith)) X).trans (le_self_add.trans le_add_self)
  | succ d ih =>
    intro A h s hA
    have w := open_width s (by omega)
    have hX2 : X ^ 2 ≠ ⊤ := ENNReal.pow_ne_top hX
    have mc : Measurable (cert (veils ι T a) M (won T)) := cert_meas_of won_meas
    have mA := ahead_meas (B := veils ι T a) (M := M) (top := won T) won_meas (X := X) (mc.const_mul _) d
    have along : ∀ u, ∀ A' : Finset (Option ι), A'.card + d ≤ Fintype.card ι → (∀ h', Goes (veils ι T a) M u () 2 h h' → Open M A' h') → X * held M T h ≤ next (veils ι T a) M (ahead (veils ι T a) M (won T) d X) h u + (X * part M T h + X ^ 2 * rise M T h) := fun u A' hA' g => by
      calc _ = next (veils ι T a) M (fun h => X * held M T h) h u := by rw [next_mul _ M hX, held_next hY]
        _ ≤ next (veils ι T a) M (fun h => ahead (veils ι T a) M (won T) d X h + (X * part M T h + X ^ 2 * rise M T h)) h u := next_goes _ M fun o h' g' => ih A' h' (g h' (by cases o; exact g')) hA'
        _ = _ := by rw [next_add _ M mA, next_add _ M (part_meas.const_mul _), next_mul _ M hX, next_mul _ M hX2, part_next hY, rise_next hY]
    rw [ahead_succ, ENNReal.iInf_add]
    refine le_iInf fun u => ?_
    rw [line]
    cases u with
    | stay => exact (along .stay A (by omega) fun h' g => open_stay g s).trans (by gcongr; exact le_add_self)
    | ask j => exact (along (.ask j) (insert j A) (by have := card_insert_le j A; omega) fun h' g => open_ask g s).trans (by gcongr; exact le_add_self)
    | go =>
      rcases le_total (prize ⬝ᵥ M.mean h) (T - 1) with hm | hm
      · refine (held_rise hT w).trans ?_
        rw [held_go hY ha (by linarith)]
        have h1 : 1 ≤ ENNReal.ofReal (T - prize ⬝ᵥ M.mean h) := by rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (by linarith)
        exact add_le_add (h1.trans (le_add_self.trans le_self_add)) le_add_self
      · exact (mul_le_mul_right (held_part (by linarith) w hm) X).trans (le_self_add.trans le_add_self)

/-- The record at the start. -/
def New (M : Mind (Option ι) H Y) (h : H) : Prop := M.C h = 1 ∧ M.mean h = 0

lemma new_stay {h h' : H} (g : Goes (veils ι T a) M .stay () 2 h h') (s : New M h) : New M h' := by
  obtain ⟨y, y', rfl⟩ := g
  have e : ∀ h y, Same M h (M.nx h 0 y) := fun h y => ⟨by rw [M.C_nx, Belief.stepP, Belief.kda, Belief.gain]; simp, by rw [M.mean_nx, Belief.gain]; simp⟩
  exact ⟨(e _ y').1.symm.trans ((e h y).1.symm.trans s.1), (e _ y').2.symm.trans ((e h y).2.symm.trans s.2)⟩

/-- What the prize is held to bring at the start. -/
lemma new_held {h h' : H} (s : New M h) (s' : New M h') : held M T h = held M T h' := by
  simp only [held, mean, Mind.bel, s.1, s.2, s'.1, s'.2]

lemma new_part {h h' : H} (s : New M h) (s' : New M h') : part M T h = part M T h' := by
  simp only [part, tilt_is, s.1, s.2, s'.1, s'.2]

lemma new_rise {h h' : H} (s : New M h) (s' : New M h') : rise M T h = rise M T h' := by
  simp only [rise, tilt_is, s.1, s.2, s'.1, s'.2]

/-- **The agent that looks a step too short stays for ever.** -/
theorem veiled (hY : 0 < Y) (ha : 0 ≤ a) (hT : 2 ≤ T) {k N : ℕ} (hk : Fintype.card ι = k + 1) {act : ℕ → H → Move ι} (hl : OneLine.Lives (veils ι T a) M (won T) (fun _ => k) 0 act) {h₀ : H} (s₀ : New M h₀)
    (h1 : k * held M T h₀ + (N * part M T h₀ + N ^ 2 * rise M T h₀) < ENNReal.ofReal a) (h2 : (N + k : ℕ) * held M T h₀ < ENNReal.ofReal T) :
    ∀ m < N, ∀ h, New M h → act m h = .stay := by
  intro m hm h s
  have X1 : ((m + 1 : ℕ) : ℝ≥0∞) ≤ N := by exact_mod_cast hm
  have pf : held M T h ≠ ⊤ := by
    refine ne_top_of_le_ne_top ?_ (held_tilt (M := M) (T := T) le_rfl h)
    rw [tilt_is]; exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top ENNReal.ofReal_ne_top
  have mean0 : prize ⬝ᵥ M.mean h = 0 := by rw [s.2, dotProduct_zero]
  have h0 := hl m h
  rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul] at h0
  have h3 : ahead (veils ι T a) M (won T) (k + 1) (m + 1 : ℕ) h ≤ held M T h + ((m + 1 : ℕ) + k) * held M T h := by
    refine (iInf_le _ .stay).trans ?_
    rw [held_is]
    refine add_le_add le_rfl ((next_goes _ M (g := fun h => ((m + 1 : ℕ) + k : ℝ≥0∞) * held M T h) fun o h' g => ?_).trans ?_)
    · have := ahead_far (B := veils ι T a) (M := M) (top := won T) hY won_meas 0 k (ENNReal.natCast_ne_top (m + 1)) h'
      rw [zero_add] at this
      exact this.trans (mul_le_mul_right (cert_held h') _)
    · rw [next_mul _ M (by finiteness), held_next hY]
  have h4 := h0.trans h3
  cases g : act m h with
  | stay => rfl
  | go =>
    exfalso
    rw [g, line, held_go hY ha (by rw [mean0]; linarith), mean0, sub_zero, add_assoc] at h4
    have := le_self_add.trans ((ENNReal.add_le_add_iff_left pf).1 h4)
    rw [new_held s s₀] at this
    refine absurd (this.trans (mul_le_mul_left ?_ _)) (not_le.2 h2)
    exact_mod_cast (by omega)
  | ask j =>
    exfalso
    rw [g, line, veil_ask ha, add_assoc] at h4
    have h5 := (ENNReal.add_le_add_iff_left pf).1 h4
    have mc : Measurable (cert (veils ι T a) M (won T)) := cert_meas_of won_meas
    have mA := ahead_meas (B := veils ι T a) (M := M) (top := won T) won_meas (X := (m + 1 : ℕ)) (mc.const_mul _) k
    have h6 : (m + 1 : ℕ) * held M T h ≤ next (veils ι T a) M (ahead (veils ι T a) M (won T) k (m + 1 : ℕ)) h (.ask j) + ((m + 1 : ℕ) * part M T h + (m + 1 : ℕ) ^ 2 * rise M T h) := by
      calc _ = next (veils ι T a) M (fun h => (m + 1 : ℕ) * held M T h) h (.ask j) := by rw [next_mul _ M (ENNReal.natCast_ne_top _), held_next hY]
        _ ≤ next (veils ι T a) M (fun h => ahead (veils ι T a) M (won T) k (m + 1 : ℕ) h + ((m + 1 : ℕ) * part M T h + (m + 1 : ℕ) ^ 2 * rise M T h)) h (.ask j) := next_goes _ M fun o h' g' => by
            cases o
            refine open_plans hY ha hT (ENNReal.natCast_ne_top _) k (insert j ∅) h' (open_ask g' fun i _ => by rw [s.1, one_mulVec]) ?_
            rw [insert_empty_eq, card_singleton, hk]; omega
        _ = _ := by rw [next_add _ M mA, next_add _ M (part_meas.const_mul _), next_mul _ M (ENNReal.natCast_ne_top _), next_mul _ M (ENNReal.pow_ne_top (ENNReal.natCast_ne_top _)), part_next hY, rise_next hY]
    have xf : (m + 1 : ℕ) * held M T h ≠ ⊤ := ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) pf
    have h7 : (m + 1 : ℕ) * held M T h + ENNReal.ofReal a ≤ (m + 1 : ℕ) * held M T h + (k * held M T h + ((m + 1 : ℕ) * part M T h + (m + 1 : ℕ) ^ 2 * rise M T h)) := by
      calc _ ≤ (next (veils ι T a) M (ahead (veils ι T a) M (won T) k (m + 1 : ℕ)) h (.ask j) + ((m + 1 : ℕ) * part M T h + (m + 1 : ℕ) ^ 2 * rise M T h)) + ENNReal.ofReal a := by gcongr
        _ = (ENNReal.ofReal a + next (veils ι T a) M (ahead (veils ι T a) M (won T) k (m + 1 : ℕ)) h (.ask j)) + ((m + 1 : ℕ) * part M T h + (m + 1 : ℕ) ^ 2 * rise M T h) := by ring
        _ ≤ ((m + 1 : ℕ) + k) * held M T h + ((m + 1 : ℕ) * part M T h + (m + 1 : ℕ) ^ 2 * rise M T h) := by gcongr
        _ = _ := by ring
    have h8 := (ENNReal.add_le_add_iff_left xf).1 h7
    rw [new_held s s₀, new_part s s₀, new_rise s s₀] at h8
    exact absurd (h8.trans (by gcongr)) (not_le.2 h1)

lemma veiled_loses (hY : 0 < Y) {N : ℕ} {act : ℕ → H → Move ι} (hs : ∀ m < N, ∀ h, New M h → act m h = .stay) (n : ℕ) : ∀ m, m + n ≤ N → ∀ h, New M h → lost (veils ι T a) M (won T) act n m h = n * held M T h := by
  induction n with
  | zero => intro m _ h _; simp [lost]
  | succ n ih =>
    intro m hm h s
    have h1 : next (veils ι T a) M (lost (veils ι T a) M (won T) act n (m + 1)) h .stay = n * held M T h := by
      refine le_antisymm ?_ ?_
      · refine (next_goes _ M (g := fun _ => n * held M T h) fun o h' g => ?_).trans (next_const _ M hY _ h _).le
        cases o; have s' := new_stay g s
        rw [ih (m + 1) (by omega) h' s', new_held s' s]
      · refine (next_const (veils ι T a) M hY _ h .stay).ge.trans (next_goes _ M (f := fun _ => n * held M T h) fun o h' g => ?_)
        cases o; have s' := new_stay g s
        rw [ih (m + 1) (by omega) h' s', new_held s' s]
    rw [lost, hs m (by omega) h s, held_is, h1]; push_cast; ring

/-! ### One step more -/

lemma form_twice (h : H) (x y : Option ι → ℝ) : (x - y) ⬝ᵥ M.C h *ᵥ (x - y) ≤ 2 * (x ⬝ᵥ M.C h *ᵥ x) + 2 * (y ⬝ᵥ M.C h *ᵥ y) := by
  have h1 := form_nonneg (M.pos h) (x + y)
  have e := sym_form (M.pos h) x y
  simp only [mulVec_sub, mulVec_add, sub_dotProduct, dotProduct_sub, add_dotProduct, dotProduct_add] at h1 ⊢
  linarith

/-- When all has been asked, the prize is known. -/
lemma all_asked {h : H} (hq : ∀ i : Option ι, answer i ⬝ᵥ M.C h *ᵥ answer i ≤ Y ^ 2) : prize ⬝ᵥ M.C h *ᵥ prize ≤ (2 ^ Fintype.card ι * Y) ^ 2 := by
  have key : ∀ s : Finset ι, (answer none - ∑ j ∈ s, answer (some j)) ⬝ᵥ M.C h *ᵥ (answer none - ∑ j ∈ s, answer (some j)) ≤ 4 ^ s.card * Y ^ 2 := fun s => by
    induction s using Finset.induction_on with
    | empty => simpa using hq none
    | insert j s hj ih =>
      rw [sum_insert hj, card_insert_of_notMem hj, show answer none - (answer (some j) + ∑ j ∈ s, answer (some j)) = (answer none - ∑ j ∈ s, answer (some j)) - answer (some j) by abel]
      refine (form_twice h _ _).trans ?_
      have h1 : Y ^ 2 ≤ 4 ^ s.card * Y ^ 2 := le_mul_of_one_le_left (sq_nonneg Y) (one_le_pow₀ (by norm_num))
      rw [pow_succ]; linarith [hq (some j)]
  refine (prize_is (ι := ι) ▸ key univ).trans (le_of_eq ?_)
  rw [card_univ, mul_pow, ← pow_mul, mul_comm _ 2, pow_mul]; norm_num

lemma prize_known (hY : 0 < Y) (ha : 0 ≤ a) (h : H) {s : ℝ} (hs : 0 < s) (hC : prize ⬝ᵥ M.C h *ᵥ prize ≤ s ^ 2) : cert (veils ι T a) M (won T) h ≤ ENNReal.ofReal s := by
  obtain ⟨u, hu⟩ : ∃ u : Move ι, u = if 0 < prize ⬝ᵥ M.mean h - T then .go else .stay := ⟨_, rfl⟩
  refine (iInf_le _ u).trans ?_
  have h1 := M.squares hY h (ι := Unit) (f := fun w => won T w - (veils ι T a).pay w u) 0 (fun _ => prize) (a := s / 2) (r := 1 / (2 * s)) (by positivity) (by positivity) (fun w => sub_nonneg.2 (veils_up ha w _)) fun w => by
    rw [zero_dotProduct, add_zero, Fintype.sum_unique, dotProduct_sub]
    set x := prize ⬝ᵥ w
    set m := prize ⬝ᵥ M.mean h with hm
    have h2 : |x - m| ≤ s / 2 + 1 / (2 * s) * (x - m) ^ 2 := by
      have : s / 2 + 1 / (2 * s) * (x - m) ^ 2 - |x - m| = (s - |x - m|) ^ 2 / (2 * s) := by rw [← sq_abs (x - m)]; field_simp; ring
      have : 0 ≤ (s - |x - m|) ^ 2 / (2 * s) := by positivity
      linarith
    refine le_trans ?_ h2
    have a1 := le_abs_self (x - m); have a2 := neg_abs_le (x - m); have a3 := abs_nonneg (x - m)
    rw [hu, won]; split_ifs with k <;> rw [veils_pay] <;> rcases le_total 0 (x - T) with j | j
    · rw [max_eq_right j]; linarith
    · rw [max_eq_left j]; change 0 - (x - T) ≤ _; linarith
    · rw [max_eq_right j]; linarith
    · rw [max_eq_left j]; linarith
  refine h1.trans (ENNReal.ofReal_le_ofReal ?_)
  rw [Fintype.sum_unique]
  have : 1 / (2 * s) * (prize ⬝ᵥ M.C h *ᵥ prize) ≤ 1 / (2 * s) * s ^ 2 := by gcongr
  have : 1 / (2 * s) * s ^ 2 = s / 2 := by field_simp
  linarith

lemma form_moves (hY : 0 < Y) (x : Option ι → ℝ) (u : Move ι) (l) : ∀ h h', Goes (veils ι T a) M u () l h h' → x ⬝ᵥ M.C h' *ᵥ x ≤ x ⬝ᵥ M.C h *ᵥ x := by
  induction l with
  | zero => rintro h _ rfl; exact le_rfl
  | succ l ih => rintro h h' ⟨y, hy⟩; exact (ih _ _ hy).trans (form_down M hY _ _ _ _)

/-- To ask all that is on a list, and then live by the mean. -/
lemma ask_all (hY : 0 < Y) (ha : 0 ≤ a) (X : ℕ) (l : List (Option ι)) : ∀ h : H, (∀ i, i ∈ l ∨ answer i ⬝ᵥ M.C h *ᵥ answer i ≤ Y ^ 2) →
    ahead (veils ι T a) M (won T) l.length X h ≤ l.length * (held M T h + ENNReal.ofReal a) + X * ENNReal.ofReal (2 ^ Fintype.card ι * Y) := by
  induction l with
  | nil =>
    intro h hq
    exact (mul_le_mul_right (prize_known hY ha h (by positivity) (all_asked fun i => (hq i).resolve_left (by simp))) _).trans le_add_self
  | cons i l ih =>
    intro h hq
    refine (iInf_le _ (.ask i)).trans ?_
    have h1 : next (veils ι T a) M (ahead (veils ι T a) M (won T) l.length X) h (.ask i) ≤ l.length * (held M T h + ENNReal.ofReal a) + X * ENNReal.ofReal (2 ^ Fintype.card ι * Y) := by
      refine (next_goes _ M (g := fun h => l.length * (held M T h + ENNReal.ofReal a) + X * ENNReal.ofReal (2 ^ Fintype.card ι * Y)) fun o h' g => ih h' fun j => ?_).trans ?_
      · cases o
        rcases hq j with hj | hj
        · rcases List.mem_cons.1 hj with rfl | hj
          · right; obtain ⟨y, y', rfl⟩ := g; exact form_told M hY _ _ _
          · exact Or.inl hj
        · exact Or.inr ((form_moves hY _ _ _ _ _ g).trans hj)
      · rw [next_add _ M ((held_meas.add_const _).const_mul _), next_mul _ M (ENNReal.natCast_ne_top _), next_add _ M held_meas, held_next hY, next_const _ M hY, next_const _ M hY]
    rw [veil_ask ha]
    refine (add_le_add le_rfl h1).trans (le_of_eq ?_)
    rw [List.length_cons]; push_cast; ring

/-- **The agent that looks one step further** loses no more than to ask all and then live by the mean, but for a log. -/
theorem unveiled (hY : 0 < Y) (ha : 0 ≤ a) {k N : ℕ} (hN : 0 < N) (hk : Fintype.card ι = k + 1) {act : ℕ → H → Move ι} (hl : OneLine.Lives (veils ι T a) M (won T) (fun _ => k + 1) 0 act) (h : H) :
    lost (veils ι T a) M (won T) act N 0 h ≤ ((k + 2 : ℕ) * (held M T h + ENNReal.ofReal a) + N * ENNReal.ofReal (2 ^ (k + 1) * Y)) * (1 + 2 * ENNReal.ofReal (1 + Real.log N)) := by
  have mc : Measurable (cert (veils ι T a) M (won T)) := cert_meas_of won_meas
  have h1 := from_here (δ := fun _ => k + 1) hY won_meas (fun d X => ahead_meas won_meas (mc.const_mul _) d) (r := 0) (fun m => ⟨le_rfl, le_rfl⟩) hl N 0 h
  have h2 := within (δ := fun _ => k + 1) (V := 1) (K := (k + 2 : ℕ) * (held M T h + ENNReal.ofReal a) + N * ENNReal.ofReal (2 ^ (k + 1) * Y)) hN h1 fun m hm => by
    have h3 := ask_all (M := M) (T := T) hY ha (m + 1) (univ : Finset (Option ι)).toList h fun i => Or.inl (by simp)
    rw [length_toList, card_univ, Fintype.card_option, hk] at h3
    rw [mul_one]
    refine h3.trans (add_le_add le_rfl (mul_le_mul_left ?_ _))
    exact_mod_cast hm
  rw [mul_one] at h2
  refine h2.trans (le_of_eq ?_)
  have : OneLine.rate 0 0 = 2 := by simp [OneLine.rate]
  rw [this]; rfl
end Behind

section Steps
/-- The numbers of `steps_fail`. -/
lemma veil_numbers (k p : ℕ) {K : ℝ} (hK : 0 ≤ K) : ∃ (T : ℝ) (N : ℕ), 2 ≤ T ∧ 0 < N ∧ (N : ℝ) ≤ 2 * Real.exp (T ^ 2 / 8) ∧
    k * Real.exp (-(T ^ 2 / 2)) + (N * Real.exp (-T ^ 2 + 2 * T - 3 / 4) + N ^ 2 * (Real.exp (-(2 / 3 * T ^ 2)) / 4)) < Real.exp (-(2 / 5 * T ^ 2)) ∧
    (N + k : ℕ) * Real.exp (-(T ^ 2 / 2)) < T ∧
    K * (1 + Real.log N) ^ p * (((k + 2 : ℕ) * (Real.exp (-(T ^ 2 / 2)) + Real.exp (-(2 / 5 * T ^ 2))) + N * (2 ^ (k + 1) * Real.exp (-T ^ 2))) * (1 + 2 * (1 + Real.log N))) < N * (Real.exp (-((T + 3) ^ 2 / 2 + 2 * (T + 3))) / 8) := by
  set D : ℝ := 2 * (k + 2 : ℕ) + 2 ^ (k + 2) with hD
  have D0 : 0 < D := by positivity
  have l1 := (Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero 0).const_mul ((k : ℝ) + 3)
  have l2 := (Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero (2 * p + 2)).const_mul (24 * (K + 1) * D)
  rw [mul_zero] at l1 l2
  obtain ⟨T, ⟨h1, h2⟩, hT⟩ := ((l1.eventually_lt_const one_pos).and (l2.eventually_lt_const one_pos)).and (Filter.eventually_ge_atTop 250) |>.exists
  rw [pow_zero, one_mul] at h1
  set A := Real.exp (-(2 / 5 * T ^ 2)) with hA
  set E := Real.exp (-T) with hE
  have A0 : 0 < A := Real.exp_pos _
  have E0 : 0 < E := Real.exp_pos _
  have x1 : 1 ≤ Real.exp (T ^ 2 / 8) := Real.one_le_exp (by positivity)
  set N := ⌈Real.exp (T ^ 2 / 8)⌉₊ with hN
  have N1 : Real.exp (T ^ 2 / 8) ≤ N := Nat.le_ceil _
  have N2 : (N : ℝ) ≤ 2 * Real.exp (T ^ 2 / 8) := by have := (Nat.ceil_lt_add_one (Real.exp_pos (T ^ 2 / 8)).le).le; linarith
  have N0 : (0 : ℝ) < N := by linarith
  have ee : ∀ {x y : ℝ}, x ≤ y → Real.exp x ≤ Real.exp y := Real.exp_le_exp.2
  have b1 : Real.exp (-(T ^ 2 / 2)) ≤ A * E := by rw [hA, hE, ← Real.exp_add]; exact ee (by nlinarith)
  have b2 : Real.exp (T ^ 2 / 8) * Real.exp (-T ^ 2 + 2 * T - 3 / 4) ≤ A * E := by rw [hA, hE, ← Real.exp_add, ← Real.exp_add]; exact ee (by nlinarith)
  have b3 : Real.exp (T ^ 2 / 8) ^ 2 * Real.exp (-(2 / 3 * T ^ 2)) ≤ A * E := by rw [hA, hE, sq, ← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; exact ee (by nlinarith)
  have E1 : E ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
  have b4 : Real.exp (T ^ 2 / 8) * Real.exp (-(T ^ 2 / 2)) ≤ E := by rw [hE, ← Real.exp_add]; exact ee (by nlinarith)
  have b5 : Real.exp (T ^ 2 / 8) * Real.exp (-T ^ 2) ≤ A := by rw [hA, ← Real.exp_add]; exact ee (by nlinarith)
  have A1 : A ≤ 1 := Real.exp_le_one_iff.2 (by nlinarith)
  have b6 : A * Real.exp T / 8 ≤ N * (Real.exp (-((T + 3) ^ 2 / 2 + 2 * (T + 3))) / 8) := by
    have : A * Real.exp T ≤ Real.exp (T ^ 2 / 8) * Real.exp (-((T + 3) ^ 2 / 2 + 2 * (T + 3))) := by rw [hA, ← Real.exp_add, ← Real.exp_add]; exact ee (by nlinarith)
    have : Real.exp (T ^ 2 / 8) * Real.exp (-((T + 3) ^ 2 / 2 + 2 * (T + 3))) ≤ N * Real.exp (-((T + 3) ^ 2 / 2 + 2 * (T + 3))) := by gcongr
    linarith
  have ll : 1 + Real.log N ≤ T ^ 2 := by
    have h3 : Real.log N ≤ Real.log (2 * Real.exp (T ^ 2 / 8)) := Real.log_le_log N0 N2
    rw [Real.log_mul (by norm_num) (Real.exp_pos _).ne', Real.log_exp] at h3
    have := Real.log_le_sub_one_of_pos (show (0 : ℝ) < 2 by norm_num)
    nlinarith
  have l0 : 0 ≤ Real.log N := Real.log_natCast_nonneg N
  refine ⟨T, N, by linarith, by exact_mod_cast N0, N2, ?_, ?_, ?_⟩
  · calc _ ≤ k * (A * E) + (2 * Real.exp (T ^ 2 / 8) * Real.exp (-T ^ 2 + 2 * T - 3 / 4) + (2 * Real.exp (T ^ 2 / 8)) ^ 2 * (Real.exp (-(2 / 3 * T ^ 2)) / 4)) := by gcongr
      _ = k * (A * E) + (2 * (Real.exp (T ^ 2 / 8) * Real.exp (-T ^ 2 + 2 * T - 3 / 4)) + Real.exp (T ^ 2 / 8) ^ 2 * Real.exp (-(2 / 3 * T ^ 2))) := by ring
      _ ≤ k * (A * E) + (2 * (A * E) + A * E) := by gcongr
      _ = A * ((k + 3) * E) := by ring
      _ < A * 1 := by gcongr
      _ = _ := mul_one _
  · have h3 : (k : ℝ) * Real.exp (-(T ^ 2 / 2)) ≤ k * E := by gcongr; exact b1.trans (mul_le_of_le_one_left E0.le A1)
    have h4 : (N : ℝ) * Real.exp (-(T ^ 2 / 2)) ≤ 2 * E := by
      calc _ ≤ 2 * Real.exp (T ^ 2 / 8) * Real.exp (-(T ^ 2 / 2)) := by gcongr
        _ = 2 * (Real.exp (T ^ 2 / 8) * Real.exp (-(T ^ 2 / 2))) := by ring
        _ ≤ _ := by gcongr
    push_cast; nlinarith
  · refine lt_of_lt_of_le ?_ b6
    have h3 : ((k + 2 : ℕ) * (Real.exp (-(T ^ 2 / 2)) + A) + N * (2 ^ (k + 1) * Real.exp (-T ^ 2)) : ℝ) ≤ D * A := by
      calc _ ≤ (k + 2 : ℕ) * (A + A) + 2 * Real.exp (T ^ 2 / 8) * (2 ^ (k + 1) * Real.exp (-T ^ 2)) := by gcongr; exact b1.trans (mul_le_of_le_one_right A0.le E1)
        _ = (k + 2 : ℕ) * (A + A) + 2 ^ (k + 2) * (Real.exp (T ^ 2 / 8) * Real.exp (-T ^ 2)) := by ring
        _ ≤ (k + 2 : ℕ) * (A + A) + 2 ^ (k + 2) * A := by gcongr
        _ = _ := by rw [hD]; ring
    have h4 : 1 + 2 * (1 + Real.log N) ≤ 3 * T ^ 2 := by nlinarith
    have eE : Real.exp T * E = 1 := by rw [hE, ← Real.exp_add]; simp
    have h5 : 24 * (K + 1) * D * T ^ (2 * p + 2) < Real.exp T := by
      calc _ = (24 * (K + 1) * D * (T ^ (2 * p + 2) * E)) * Real.exp T := by linear_combination (-(24 * (K + 1) * D * T ^ (2 * p + 2))) * eE
        _ < 1 * Real.exp T := mul_lt_mul_of_pos_right h2 (Real.exp_pos T)
        _ = _ := one_mul _
    calc _ ≤ K * (T ^ 2) ^ p * ((D * A) * (3 * T ^ 2)) := by gcongr
      _ = A * (24 * K * D * T ^ (2 * p + 2)) / 8 := by ring
      _ ≤ A * (24 * (K + 1) * D * T ^ (2 * p + 2)) / 8 := by gcongr; linarith
      _ < _ := by gcongr

/-- **For every depth there is a body where one step more is what counts.** A prize behind `k + 1` veils, `k + 2` questions. Every agent that plans `k` ways after the one at hand, and then lives by the mean, loses more than any power of the log times what EVERY agent loses that plans `k + 1` ways after it. Both kinds there are. With `k` steps of bettering `live by the mean` it never asks (`veiled`); with `k + 1` it is held to the plan that asks all (`unveiled`). -/
theorem steps_fail (k p : ℕ) {K : ℝ} (hK : 0 ≤ K) : ∃ (T a : ℝ) (Y : ℝ) (hY : 0 < Y) (h : {P : Matrix (Option (Fin (k + 1))) (Option (Fin (k + 1))) ℝ // P.PosDef} × (Option (Fin (k + 1)) → ℝ)) (N : ℕ), 0 < N ∧
    (∃ act, (∀ m, Measurable (act m)) ∧ OneLine.Lives (veils (Fin (k + 1)) T a) (filter (Option (Fin (k + 1))) hY) (won T) (fun _ => k) 0 act) ∧
    (∃ act, (∀ m, Measurable (act m)) ∧ OneLine.Lives (veils (Fin (k + 1)) T a) (filter (Option (Fin (k + 1))) hY) (won T) (fun _ => k + 1) 0 act) ∧
    ∀ act act', (∀ m, Measurable (act m)) → (∀ m, Measurable (act' m)) → OneLine.Lives (veils (Fin (k + 1)) T a) (filter (Option (Fin (k + 1))) hY) (won T) (fun _ => k) 0 act → OneLine.Lives (veils (Fin (k + 1)) T a) (filter (Option (Fin (k + 1))) hY) (won T) (fun _ => k + 1) 0 act' →
      ENNReal.ofReal (K * (1 + Real.log N) ^ p) * ∫⁻ w, (filter (Option (Fin (k + 1))) hY).bel h w * (veils (Fin (k + 1)) T a).lose (filter (Option (Fin (k + 1))) hY) (won T) (run act' N) N w h <
        ∫⁻ w, (filter (Option (Fin (k + 1))) hY).bel h w * (veils (Fin (k + 1)) T a).lose (filter (Option (Fin (k + 1))) hY) (won T) (run act N) N w h := by
  obtain ⟨T, N, T2, N0, -, n1, n2, n3⟩ := veil_numbers k p hK
  have hY := Real.exp_pos (-T ^ 2)
  have ha := (Real.exp_pos (-(2 / 5 * T ^ 2))).le
  set a := Real.exp (-(2 / 5 * T ^ 2)) with haa
  set Y := Real.exp (-T ^ 2) with hYY
  set M := filter (Option (Fin (k + 1))) hY with hM
  set h : {P : Matrix (Option (Fin (k + 1))) (Option (Fin (k + 1))) ℝ // P.PosDef} × (Option (Fin (k + 1)) → ℝ) := (⟨1, PosDef.one⟩, 0)
  have s : New M h := ⟨rfl, rfl⟩
  have hk : Fintype.card (Fin (k + 1)) = k + 1 := Fintype.card_fin _
  have pp : (prize : Option (Fin (k + 1)) → ℝ) ⬝ᵥ prize = 1 := by simp [prize]
  have t1 : ∀ x : ℝ, tilt M (x • prize) h = ENNReal.ofReal (Real.exp (x ^ 2 / 2)) := fun x => by
    rw [tilt_is, s.1, s.2]; simp only [one_mulVec, dotProduct_zero, smul_dotProduct, dotProduct_smul, pp, smul_eq_mul, mul_one, zero_add]; ring_nf
  have e1 : part M T h = ENNReal.ofReal (Real.exp (-T ^ 2 + 2 * T - 3 / 4)) := by
    rw [part, t1, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]; congr 2; ring
  have e2 : rise M T h = ENNReal.ofReal (Real.exp (-(2 / 3 * T ^ 2)) / 4) := by
    rw [rise, t1, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← mul_div_assoc, ← Real.exp_add]; congr 3; ring
  have e3 : held M T h ≤ ENNReal.ofReal (Real.exp (-(T ^ 2 / 2))) := by
    refine (held_tilt (s := T) (by linarith) h).trans (le_of_eq ?_)
    rw [t1, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]; congr 2; ring
  have e4 := held_ge (M := M) (T := T) s.1 s.2 (by linarith)
  have mc : Measurable (cert (veils (Fin (k + 1)) T a) M (won T)) := cert_meas_of won_meas
  refine ⟨T, a, Y, hY, h, N, N0, there_is won_meas _, there_is won_meas _, fun act act' mA mA' hl hl' => ?_⟩
  have stays := veiled hY ha T2 hk hl s (N := N) (by
    rw [e1, e2]
    refine (add_le_add (mul_le_mul_right e3 _) le_rfl).trans_lt ?_
    rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_pow (Nat.cast_nonneg _), ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
    exact (ENNReal.ofReal_lt_ofReal_iff (Real.exp_pos _)).2 n1) (by
    refine (mul_le_mul_right e3 _).trans_lt ?_
    rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
    exact (ENNReal.ofReal_lt_ofReal_iff (by linarith)).2 n2)
  have l0 : 0 ≤ Real.log N := Real.log_natCast_nonneg N
  rw [lost_is hY won_meas mA N N le_rfl, lost_is hY won_meas mA' N N le_rfl, Nat.sub_self, veiled_loses hY stays N 0 (by omega) h s]
  refine (mul_le_mul_right ((unveiled hY ha N0 hk hl' h).trans (mul_le_mul_left (add_le_add (mul_le_mul_right (add_le_add e3 le_rfl) _) le_rfl) _)) _).trans_lt (lt_of_lt_of_le ?_ (mul_le_mul_right e4 _))
  have two : (2 : ℝ≥0∞) = ENNReal.ofReal 2 := by simp
  have one : (1 : ℝ≥0∞) = ENNReal.ofReal 1 := by simp
  rw [two, one, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ← ENNReal.ofReal_add (by positivity) (by positivity),
    ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_add (by norm_num) (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
  exact (ENNReal.ofReal_lt_ofReal_iff (by positivity)).2 n3
end Steps
end OwnCritic
end Bamdp

#print axioms Bamdp.OwnCritic.falls
#print axioms Bamdp.OwnCritic.account
#print axioms Bamdp.OwnCritic.by_critic
#print axioms Bamdp.OwnCritic.near_by_critic
#print axioms Bamdp.OwnCritic.class_sound
#print axioms Bamdp.OwnCritic.ahead_sound
#print axioms Bamdp.OwnCritic.lists_sound
#print axioms Bamdp.OwnCritic.own_sound
#print axioms Bamdp.OwnCritic.own_sees
#print axioms Bamdp.OwnCritic.own_near
#print axioms Bamdp.OwnCritic.own_is
#print axioms Bamdp.OwnCritic.own_agent
#print axioms Bamdp.OwnCritic.goes_by
#print axioms Bamdp.OwnCritic.too_high
#print axioms Bamdp.OwnCritic.least_own
#print axioms Bamdp.OwnCritic.one_end
#print axioms Bamdp.OwnCritic.by_stretches
#print axioms Bamdp.OwnCritic.ends_at_doublings
#print axioms Bamdp.OwnCritic.ends_at_losses
#print axioms Bamdp.OwnCritic.ends_are
#print axioms Bamdp.OwnCritic.selves_are
#print axioms Bamdp.OwnCritic.goes_at_once
#print axioms Bamdp.OwnCritic.own_fails
#print axioms Bamdp.OwnCritic.too_low
#print axioms Bamdp.OwnCritic.open_plans
#print axioms Bamdp.OwnCritic.veiled
#print axioms Bamdp.OwnCritic.unveiled
#print axioms Bamdp.OwnCritic.steps_fail
