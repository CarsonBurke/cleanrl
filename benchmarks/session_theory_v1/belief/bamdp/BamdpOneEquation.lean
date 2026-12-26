import BamdpOneLineMemory

/-!
# One equation for the way, the write and what is forgotten

In short. An agent does an episode, is shown something, and writes a state, which is all it has of its past. A **critic** says, after `m` episodes and by the law of world and state together, what is still to be lost. The equation is

  `C m = min ((m + 1) · cert) (least over way and write of: loss now + C (m + 1) of the state held next)`,

`cert` being the least an episode can lose in the mean if the way hangs on the state. The agent takes the way and the write with the least of the right side.

1. **Beside any agent on the same states nothing is added for forgetting** (`near_states`): within `3 (1 + 2 (1 + log N))` of whatever ways and writes. Beginning anew after 1, 2, 4, … episodes does as much (`restart` in `review/untilwrong/UntilWrongOneEquation.lean`): the bound shows that the equation does no harm, not that it is better.
2. **Beside any agent with the whole record** the price of a memory is what its writes must raise the critic of the whole record by, `gives`, counted once and not times `m + 1`. Whoever goes by that critic at its own states loses at most `3 (1 + 2 (1 + log N)) · full N + Σ gives` (`near_whole_gives`). And **every** agent on such states, whatever it goes by, loses at least `Σ gives - 3 full (N + 1)`, each sum along the agent's own life (`no_less`). For the agent that goes by that critic both bounds speak of one sum. It is the price along its own life, not the price of the memory: another on the same states may lose far less (`astray` in the review).
3. **A memory is large enough** if at every law of world and state it must give away at most `η · cert`, `η < 1`, and a part `r / (m + 1)` of the critic (`Enough`). Then whoever goes by the equation for states is within one log of any agent with the whole record, and no sum is added (`enough`). `η = 1` says nothing: every memory that may leave its state as it is passes with it (`always`), and one that does loses half an episode in each for ever (`unit_fails`).
4. **Errors of critic and memory add up in that one place** (`both`): too low by `α · cert`, too high by `ε · cert`, a write that gives away `κ · cert`: with `3 α + ε + κ < 1` nothing is added (`α + ε + κ < 1` does too, with a larger factor at the log: `both_once` in the review).

## The laws

* **What is held is judged by its law with the world.** What a state tells hangs on the write for all states together, so a critic here is a function of the law, and the agent chooses rules. The law goes from episode to episode without chance. So the first part is about anything that goes from place to place (`Play`), and all sums are plain ones. The laws are one list, known before the life, so the agent is a table of ways and writes by `m` and the state (`a_program` in the review). A critic by the state alone isn't given.
* **There is a solution, in any body, with any number of ways** (`own_solves`, `solution`): the best of all plans that end by living as they are for as long again. `critic` is this one for the whole record. Whichever solution, it lies between what the best agent loses in the next `m + 1` episodes and three times that (`best_le`, `le_best`, `critic_full`).
* **To forget never lowers the critic** (`critic_left`).
* `gives` is a difference of two least values: with the state as it is now, the best way and write, less the best way with nothing forgotten this once. It is no more than the rise of the critic by the best write after each way (`gives_le`).

## Rise of `cert`, or rise of the critic

`BamdpOneLineMemory` prices a write by `(m + 1) ·` the rise of `cert`. That is wrong both ways, in one small body (`pair`): the world is two bits, a look at either loses one, and only whether they differ is of use.
* **Too dear.** Once all is known, to forget it raises `cert` to a half, priced `(m + 1) / 2`. The critic never rises above 6, at any `m`: it can be looked up again (`forget_cheap`).
* **Too cheap.** After one look `cert` is still a half, with all that was shown (`looks_vain`). So to forget the bit seen costs nothing by `cert`. But with one state every agent loses `N / 2` (`unit_fails`), where the best loses 2, and by the critic such a state must give away `N / 2` but for a log (`unit_gives`). In `BamdpOneLineMemory.near` the test `Helps` is what stands against this.
* **One bit is enough** (`bit_two`, `bit_near`): it holds the bit seen, which is of no use yet, and then writes over it whether the two differ. Neither bit is ever held together with the other.

**`Enough` is met** in a body of another kind (`settle`): any number of things to do, one of them without loss in each world, and an ask that loses one and shows which. There a state that is **one thing to do** and nothing else is enough at every law, with `η = 0`, `r = 2` (`way_enough`, `way_near`). How sure it is needn't be held.

## Which part is only telescoping

* `one_number`: if at the agent's own places the loss and the critic's next word come to no more than its last word, a part `q / (m + 1)` of that and `d m`, the life loses what the critic said first, `Σ q C m / (m + 1)` and `Σ d m`. This is a sum of the equation, for any numbers at all. So are `by_critic` and `all_give`.
* **Not** telescoping: that a solution is no more than three times the best loss of as many episodes again; that the best way and write come to hardly more than a solution says, even where it is the other side of the `min` that is least (`solves_sound`); that from a blank start no place of a life is worse to go on from than the start (`states_blank`, `full_blank`), which bounds the critic all along the life; and that the solution for states says no more than a fixed multiple of the critic for the whole record if the memory is large enough (`solves_short`), without which `enough` would have two logs.

## The log

It is `Σ full (m + 1) / (m + 1)` (`near_whole_sum`), and so a log only where the best agent's loss stands still. If that grows like the root of the episodes there is no log (`near_whole_root`). Whether a log is needed where it stands still isn't known here. No horizon that follows the losses was needed for this.

## Limits

* The start is blank: the state says nothing of the world. From a start that knows something `near_states` and `enough` are FALSE (`knows` in the review); beside agents from the blank start the bound holds (`any_start`): what holds the critic down all along the life is that no forgetting leaves less than the blank start had. In `near_states` and `enough` the writes must include to leave the state as it is, and in `near_states` to write as if from the blank state. In 2 and 4 nothing is asked of the writes.
* The critic for the whole record is a function of all laws of all records. `near_whole` is a bound for an agent that has it. How to find it, or the best choice, isn't treated.
* One life that meets it is enough (`enough_on_life` in the review), but as stated `Enough` asks for every law of world and state, also for ones no sensible agent would come to. `near_whole` asks only along its own life. Whether one bit is `Enough` for `pair` isn't shown.
* In `both` the errors are shares of `cert` at the state the agent is in now. The write named there must also leave no more unknown than is unknown now. Without that an error counted by the state after the write may be larger than `cert` now, and the bound isn't shown.
* `3 α + ε + κ < 1` is enough. That it is the least isn't shown, but for `κ` alone, where 1 is too much.
* The agent may miss the least by `z m > 0`, and pays about `2 Σ z m`. `full` is the best agent with the whole record, without chance of its own; what is shown may hold a draw.
* Moves are known: nothing on moves that must be learnt.

**Not new in kind**, from memory and not looked up: loss as the sum of a critic's errors along the agent's own path; approximate information states; garbling (Blackwell). The names of the parts are mine.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OneEquation
open OneLineMemory

/-! ## Numbers -/

lemma part_le (m : ℕ) : ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≤ 1 := ENNReal.inv_le_one.2 (by exact_mod_cast Nat.succ_le_succ (Nat.zero_le m))

lemma part_mul (r : ℝ≥0∞) (m : ℕ) (x : ℝ≥0∞) : (1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * ((m + 1 : ℕ) * x) = ((m + 1 : ℕ) + r) * x := by
  have : ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (m + 1 : ℕ) = 1 := ENNReal.inv_mul_cancel (by simp) (ENNReal.natCast_ne_top _)
  calc _ = ((m + 1 : ℕ) + r * (((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (m + 1 : ℕ))) * x := by ring
    _ = _ := by rw [this, mul_one]

lemma pow_part (q : ℝ≥0) {m n : ℕ} (hm : 0 < m) (hn : n ≤ m) : (1 + q * ((m : ℕ) : ℝ≥0∞)⁻¹) ^ n ≤ ENNReal.ofReal (Real.exp q) := by
  refine (pow_le_pow_right₀ le_self_add hn).trans ?_
  have m0 : (0 : ℝ) < m := by exact_mod_cast hm
  have e1 : 1 + (q : ℝ≥0∞) * (m : ℝ≥0∞)⁻¹ = ENNReal.ofReal (1 + q / m) := by
    rw [ENNReal.ofReal_add zero_le_one (by positivity), ENNReal.ofReal_one, div_eq_mul_inv, ENNReal.ofReal_mul (p := (q : ℝ)) q.2, ENNReal.ofReal_coe_nnreal, ENNReal.ofReal_inv_of_pos m0, ENNReal.ofReal_natCast]
  rw [e1, ← ENNReal.ofReal_pow (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  calc _ ≤ Real.exp (q / m) ^ m := by gcongr; linarith [Real.add_one_le_exp ((q : ℝ) / m)]
    _ = _ := by rw [← Real.exp_natCast_mul]; congr 1; field_simp

lemma exp_one (q : ℝ≥0) : 1 ≤ ENNReal.ofReal (Real.exp q) := by rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (Real.one_le_exp q.2)

/-- What an episode loses can pay for a share of itself. -/
lemma shave {l c x y : ℝ≥0∞} {κ s : ℝ≥0} (hc : c ≠ ⊤) (cl : c ≤ l) (h1 : κ + s ≤ 1) (h : l + x ≤ y + κ * c) : s * l + x ≤ y := by
  obtain ⟨t, ht⟩ : ∃ t : ℝ≥0, s + t = 1 := ⟨1 - s, add_tsub_cancel_of_le (le_trans le_add_self h1)⟩
  have ht' : (s : ℝ≥0∞) + t = 1 := by exact_mod_cast ht
  have h2 : κ ≤ t := (add_le_add_iff_right s).1 (by rw [add_comm t, ht]; exact h1)
  refine (ENNReal.add_le_add_iff_right (ENNReal.mul_ne_top ENNReal.coe_ne_top hc : (t : ℝ≥0∞) * c ≠ ⊤)).1 ?_
  calc s * l + x + t * c ≤ s * l + x + t * l := by gcongr
    _ = (s + t) * l + x := by ring
    _ = l + x := by rw [ht', one_mul]
    _ ≤ _ := h.trans (by gcongr)

section Sums
variable {C l d : ℕ → ℝ≥0∞} {q s : ℝ≥0}

/-- **One number for the whole life.** `C m` is what a critic says at the agent's own place after `m` episodes, `l m` what the episode loses, `d m` the shortfall: what the loss and the critic's next word come to over its last word, but for a part `q / (m + 1)` of that. Only telescoping. -/
theorem one_number {N : ℕ} (h : ∀ m < N, s * l m + C (m + 1) ≤ (1 + q * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * C m + d m) :
    s * ∑ m ∈ range N, l m + C N ≤ C 0 + q * ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * C m + ∑ m ∈ range N, d m := by
  induction N with
  | zero => simp
  | succ N ih =>
    rw [sum_range_succ, sum_range_succ, sum_range_succ]
    calc _ = s * ∑ m ∈ range N, l m + (s * l N + C (N + 1)) := by ring
      _ ≤ s * ∑ m ∈ range N, l m + ((1 + q * ((N + 1 : ℕ) : ℝ≥0∞)⁻¹) * C N + d N) := add_le_add le_rfl (h N (by omega))
      _ = (s * ∑ m ∈ range N, l m + C N) + (q * (((N + 1 : ℕ) : ℝ≥0∞)⁻¹ * C N) + d N) := by ring
      _ ≤ (C 0 + q * ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * C m + ∑ m ∈ range N, d m) + (q * (((N + 1 : ℕ) : ℝ≥0∞)⁻¹ * C N) + d N) := add_le_add (ih fun m hm => h m (by omega)) le_rfl
      _ = _ := by ring

/-- `1 + log N`, or nearly: what the shares `1 / (m + 1)` come to. -/
noncomputable def logs (N : ℕ) : ℝ≥0∞ := ENNReal.ofReal (1 + Real.log N)

/-- Where the critic never says more than `V` along the life. -/
theorem one_number_log {N : ℕ} {V : ℝ≥0∞} (h : ∀ m < N, s * l m + C (m + 1) ≤ (1 + q * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * C m + d m) (hV : ∀ m < N, C m ≤ V) :
    s * ∑ m ∈ range N, l m ≤ (1 + q * logs N) * V + ∑ m ∈ range N, d m := by
  rcases N.eq_zero_or_pos with rfl | hN
  · simp
  refine le_self_add.trans ((one_number h).trans ?_)
  have h1 : ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * C m ≤ logs N * V := by
    refine (sum_le_sum fun m hm => mul_le_mul_right (hV m (mem_range.1 hm)) _).trans ?_
    rw [← sum_mul]; exact mul_le_mul_left (OneLineMemory.shares N) _
  calc _ ≤ V + q * (logs N * V) + ∑ m ∈ range N, d m := by gcongr; exact hV 0 hN
    _ = _ := by ring
end Sums

/-! ## The equation, for anything that goes from place to place -/

/-- Places, ways from each, what a way loses, and where it leads. The places will be laws of the world and the state held together: which law comes next is no matter of chance. -/
structure Play (P : Type*) (A : P → Type*) where
  cost : ∀ p, A p → ℝ≥0∞
  next : ∀ p, A p → P

namespace Play
variable {P : Type*} {A : P → Type*} (Q : Play P A)

/-- The least an episode can lose here. -/
noncomputable def least (p : P) : ℝ≥0∞ := ⨅ a, Q.cost p a

/-- What `n` episodes lose at best. -/
noncomputable def best : ℕ → P → ℝ≥0∞
  | 0, _ => 0
  | n + 1, p => ⨅ a, Q.cost p a + best n (Q.next p a)

/-- `n` episodes at best, and then `X` as they come. -/
noncomputable def plan : ℕ → ℝ≥0∞ → P → ℝ≥0∞
  | 0, X, p => X * Q.least p
  | n + 1, X, p => ⨅ a, Q.cost p a + plan n X (Q.next p a)

/-- **The one equation.** -/
def Solves (W : ℕ → P → ℝ≥0∞) : Prop := ∀ m p, W m p = min ((m + 1 : ℕ) * Q.least p) (⨅ a, Q.cost p a + W (m + 1) (Q.next p a))

/-- A solution, written out: the best of all plans that end by living as they are, as long again as they have lived by then. -/
noncomputable def own (m : ℕ) (p : P) : ℝ≥0∞ := ⨅ n : ℕ, Q.plan n (m + 1 + n : ℕ) p

variable {Q} {W C : ℕ → P → ℝ≥0∞}

/-- **There is a solution, always.** -/
theorem own_solves : Q.Solves Q.own := fun m p => by
  have e1 : ∀ a, Q.cost p a + Q.own (m + 1) (Q.next p a) = ⨅ n : ℕ, Q.cost p a + Q.plan n (m + 1 + 1 + n : ℕ) (Q.next p a) := fun a => by rw [own, ENNReal.add_iInf]
  simp only [e1]
  rw [iInf_comm]
  refine le_antisymm (le_min (iInf_le _ 0) (le_iInf fun n => ?_)) (le_iInf fun n => ?_)
  · refine (iInf_le _ (n + 1)).trans ?_
    rw [show m + 1 + (n + 1) = m + 1 + 1 + n by ring]; exact le_rfl
  · cases n with
    | zero => exact min_le_left _ _
    | succ n =>
      refine (min_le_right _ _).trans ((iInf_le _ n).trans ?_)
      rw [show m + 1 + 1 + n = m + 1 + (n + 1) by ring]; exact le_rfl

lemma plan_scale {c X X' : ℝ≥0∞} (h1 : 1 ≤ c) (hc : c ≠ ⊤) (hX : X' ≤ c * X) (n) : ∀ p, Q.plan n X' p ≤ c * Q.plan n X p := by
  induction n with
  | zero => intro p; rw [plan, plan, ← mul_assoc]; gcongr
  | succ n ih =>
    intro p
    rw [plan, plan, ENNReal.mul_iInf_of_ne (zero_lt_one.trans_le h1).ne' hc]
    refine iInf_mono fun a => ?_
    rw [mul_add]
    exact add_le_add (le_mul_of_one_le_left' h1) (ih _)

/-- With an episode more lived it says little more. -/
lemma own_grows (m p) : Q.own (m + 1) p ≤ (1 + (1 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * Q.own m p := by
  have ct : 1 + ((1 : ℝ≥0) : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≠ ⊤ := by have := part_le m; finiteness
  rw [own, own, ENNReal.mul_iInf_of_ne (by simp) ct]
  refine iInf_mono fun n => plan_scale le_self_add ct ?_ n p
  have e : ((m + 1 + n : ℕ) : ℝ≥0∞) = (m + 1 : ℕ) * 1 + n := by push_cast; ring
  rw [e, mul_add, part_mul]
  calc ((m + 1 + 1 + n : ℕ) : ℝ≥0∞) = ((m + 1 : ℕ) + (1 : ℝ≥0)) * 1 + 1 * n := by push_cast; ring
    _ ≤ _ := by gcongr; exact le_self_add

lemma best_up (n) : ∀ p, Q.best n p ≤ Q.best (n + 1) p := by
  induction n with
  | zero => exact fun _ => zero_le
  | succ n ih => exact fun p => iInf_mono fun a => add_le_add le_rfl (ih _)

lemma best_mono (p) : Monotone fun n => Q.best n p := monotone_nat_of_le_succ fun n => best_up n p

/-- From each place some way that loses no more than a given one leads where the least isn't more. -/
def Stays (Q : Play P A) : Prop := ∀ p a, ∃ a', Q.cost p a' ≤ Q.cost p a ∧ Q.least (Q.next p a') ≤ Q.least p

lemma best_least (hk : Q.Stays) (n : ℕ) : ∀ p, Q.best n p ≤ n * Q.least p := by
  induction n with
  | zero => intro p; simp [best]
  | succ n ih =>
    intro p
    have : ∀ a, Q.best (n + 1) p ≤ Q.cost p a + n * Q.least p := fun a => by
      obtain ⟨a', h1, h2⟩ := hk p a
      exact (iInf_le _ a').trans (add_le_add h1 ((ih _).trans (by gcongr)))
    refine (le_iInf this).trans (le_of_eq ?_)
    rw [← ENNReal.iInf_add, ← least]; push_cast; ring

/-- **What a solution is**, whichever: no less than what the best loses in as many episodes again as were lived … -/
theorem best_le (hk : Q.Stays) (hW : Q.Solves W) (n : ℕ) : ∀ m p, n ≤ m + 1 → Q.best n p ≤ W m p := by
  induction n with
  | zero => exact fun _ _ _ => zero_le
  | succ n ih =>
    intro m p hn
    rw [hW m p]
    refine le_min ((best_least hk _ p).trans (by gcongr)) (iInf_mono fun a => add_le_add le_rfl (ih (m + 1) _ (by omega)))

/-- … **and no more than three times that.** It stops where least is open along the best plan. -/
theorem le_best (hW : Q.Solves W) (m p) : W m p ≤ 3 * Q.best (m + 1) p := by
  have key : ∀ (x : ℝ≥0∞) (n : ℕ) m p, min (W m p) ((m + n : ℕ) * x + n * x) ≤ Q.best n p + (m + n : ℕ) * x := fun x n => by
    induction n with
    | zero => intro m p; refine (min_le_right _ _).trans (le_of_eq ?_); simp [best]
    | succ n ih =>
      intro m p
      rcases le_total (Q.least p) x with k | k
      · refine (min_le_left _ _).trans (((hW m p).trans_le (min_le_left _ _)).trans (le_trans ?_ le_add_self))
        gcongr; omega
      · rw [best, ENNReal.iInf_add]
        refine le_iInf fun a => ?_
        have h1 := ih (m + 1) (Q.next p a)
        rw [show m + 1 + n = m + (n + 1) by ring] at h1
        rcases min_le_iff.1 h1 with h2 | h2
        · refine (min_le_left _ _).trans (((hW m p).trans_le (min_le_right _ _)).trans ((iInf_le _ a).trans ?_))
          rw [add_assoc]; exact add_le_add le_rfl h2
        · refine (min_le_right _ _).trans ?_
          calc _ = x + ((m + (n + 1) : ℕ) * x + n * x) := by push_cast; ring
            _ ≤ Q.cost p a + (Q.best n (Q.next p a) + (m + (n + 1) : ℕ) * x) := add_le_add (k.trans (iInf_le _ a)) h2
            _ = _ := by ring
  set v := Q.best (m + 1) p with hv
  rcases eq_or_ne v ⊤ with t | t
  · rw [t]; simp
  have M0 : ((m + 1 : ℕ) : ℝ≥0∞) ≠ 0 := by simp
  have Mt : ((m + 1 : ℕ) : ℝ≥0∞) ≠ ⊤ := ENNReal.natCast_ne_top _
  have sm : ∀ ε : ℝ≥0, 0 < ε → W m p ≤ 3 * v + (2 * (m + 1 : ℕ)) * ε := fun ε hε => by
    set x := ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * v + ε with hx
    have e1 : ((m + 1 : ℕ) : ℝ≥0∞) * x = v + (m + 1 : ℕ) * ε := by rw [hx, mul_add, ← mul_assoc, ENNReal.mul_inv_cancel M0 Mt, one_mul]
    have xt : x ≠ ⊤ := by rw [hx]; exact ENNReal.add_ne_top.2 ⟨ENNReal.mul_ne_top (ENNReal.inv_ne_top.2 M0) t, ENNReal.coe_ne_top⟩
    have h2 : W m p ≤ v + (m + (m + 1) : ℕ) * x := by
      refine (min_le_iff.1 (key x (m + 1) m p)).resolve_right (not_le.2 ?_)
      rw [add_comm v]
      refine (ENNReal.add_lt_add_iff_left (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) xt)).2 ?_
      rw [e1]
      exact ENNReal.lt_add_right t (by simp [hε.ne'])
    refine h2.trans ?_
    calc _ ≤ v + 2 * ((m + 1 : ℕ) * x) := by
          rw [← mul_assoc]; gcongr; exact_mod_cast (by omega : m + (m + 1) ≤ 2 * (m + 1))
      _ = _ := by rw [e1]; ring
  refine ENNReal.le_of_forall_pos_le_add fun ε hε _ => ?_
  have h1 := sm (ε / (2 * (m + 1 : ℕ))) (by positivity)
  refine h1.trans (add_le_add le_rfl (le_of_eq ?_))
  have : (2 * (m + 1 : ℕ) : ℝ≥0) * (ε / (2 * (m + 1 : ℕ))) = ε := by field_simp
  exact_mod_cast this

/-- A solution isn't too hopeful. -/
theorem solves_sound (hk : Q.Stays) (hW : Q.Solves W) (m p) : ⨅ a, Q.cost p a + W (m + 1) (Q.next p a) ≤ (1 + (2 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * W m p := by
  rcases min_choice ((m + 1 : ℕ) * Q.least p) (⨅ a, Q.cost p a + W (m + 1) (Q.next p a)) with g | g
  · rw [hW m p, g, part_mul]
    have : ∀ a, ⨅ a, Q.cost p a + W (m + 1) (Q.next p a) ≤ Q.cost p a + (m + 1 + 1 : ℕ) * Q.least p := fun a => by
      obtain ⟨a', h1, h2⟩ := hk p a
      exact (iInf_le _ a').trans (add_le_add h1 (((hW _ _).trans_le (min_le_left _ _)).trans (by gcongr)))
    refine (le_iInf this).trans (le_of_eq ?_)
    rw [← ENNReal.iInf_add, ← least]; push_cast; ring
  · rw [hW m p, g]; exact le_mul_of_one_le_left' le_self_add

/-! ### An agent, and any critic -/

/-- A life: places, and the ways taken. -/
def Life (Q : Play P A) (p : ℕ → P) (a : ∀ m, A (p m)) : Prop := ∀ m, p (m + 1) = Q.next (p m) (a m)

/-- **The agent**: at each of its places the way with the least of `loss now + what the critic says next`, but for a factor `1 + e / (m + 1)` and `z m`. -/
def Goes (Q : Play P A) (C : ℕ → P → ℝ≥0∞) (e : ℝ≥0) (z : ℕ → ℝ≥0∞) (p : ℕ → P) (a : ∀ m, A (p m)) : Prop :=
  ∀ m x, Q.cost (p m) (a m) + C (m + 1) (p (m + 1)) ≤ (1 + e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * (Q.cost (p m) x + C (m + 1) (Q.next (p m) x)) + z m

/-- **The equation's shortfall** at the place `p` after `m` episodes: some way and what the critic says after it come to no more than what the critic says now, but for a part `r / (m + 1)` of that, a share `η` of the least an episode loses here, and `b`. -/
def Short (Q : Play P A) (C : ℕ → P → ℝ≥0∞) (r η : ℝ≥0) (b : ℝ≥0∞) (m : ℕ) (p : P) : Prop :=
  ∃ x, Q.cost p x + C (m + 1) (Q.next p x) ≤ (1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * C m p + η * Q.least p + b

variable {p : ℕ → P} {a : ∀ m, A (p m)} {e r η s : ℝ≥0} {z b : ℕ → ℝ≥0∞}

lemma goes_short (hg : Q.Goes C e z p a) (h1 : (1 + e) * η + s ≤ 1) {m : ℕ} (fin : Q.least (p m) ≠ ⊤) (hs : Q.Short C r η (b m) m (p m)) :
    s * Q.cost (p m) (a m) + C (m + 1) (p (m + 1)) ≤ (1 + (r + e + r * e : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * C m (p m) + ((1 + e) * b m + z m) := by
  obtain ⟨x, hx⟩ := hs
  set i := ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ with hi
  have i1 : i ≤ 1 := part_le m
  refine shave (κ := (1 + e) * η) fin (iInf_le _ _) h1 (((hg m x).trans (add_le_add (mul_le_mul_right hx _) le_rfl)).trans ?_)
  have k1 : (1 + e * i) * ((1 + r * i) * C m (p m) + η * Q.least (p m) + b m) + z m = (1 + (r + e + r * (e * i)) * i) * C m (p m) + (1 + e * i) * η * Q.least (p m) + ((1 + e * i) * b m + z m) := by ring
  have ei : (e : ℝ≥0∞) * i ≤ e := mul_le_of_le_one_right' i1
  rw [k1, add_right_comm]
  push_cast
  gcongr

/-- **Any critic.** What the errors of the critic, of the memory and of the choice do to a life is in `b` and `z`. The critic must not say more than `V` along the life. -/
theorem by_critic (hg : Q.Goes C e z p a) (h1 : (1 + e) * η + s ≤ 1) {N : ℕ} (fin : ∀ m < N, Q.least (p m) ≠ ⊤) (hs : ∀ m < N, Q.Short C r η (b m) m (p m)) {V : ℝ≥0∞} (hV : ∀ m < N, C m (p m) ≤ V) :
    s * ∑ m ∈ range N, Q.cost (p m) (a m) ≤ (1 + (r + e + r * e : ℝ≥0) * logs N) * V + ∑ m ∈ range N, ((1 + e) * b m + z m) :=
  one_number_log (C := fun m => C m (p m)) (l := fun m => Q.cost (p m) (a m)) (d := fun m => (1 + e) * b m + z m) (fun m hm => goes_short hg h1 (fin m hm) (hs m hm)) hV

lemma best_life (hl : Q.Life p a) (n) : ∀ m, Q.best n (p m) ≤ ∑ j ∈ range n, Q.cost (p (m + j)) (a (m + j)) := by
  induction n with
  | zero => intro m; simp [best]
  | succ n ih =>
    intro m
    rw [sum_range_succ', add_zero]
    refine ((iInf_le (fun x => Q.cost (p m) x + Q.best n (Q.next (p m) x)) (a m)).trans (add_le_add le_rfl ?_)).trans (add_comm _ _).le
    rw [← hl m]
    refine (ih (m + 1)).trans (le_of_eq (sum_congr rfl fun j _ => ?_))
    rw [show m + 1 + j = m + (j + 1) by ring]

/-- **Whoever goes by any solution is near whoever goes from the same start**, where no later place of its life is worse to go on from than the start. -/
theorem near_same (hk : Q.Stays) (hW : Q.Solves W) (hg : Q.Goes W e z p a) {N : ℕ} (fin : ∀ m < N, Q.least (p m) ≠ ⊤) (later : ∀ m < N, ∀ n, Q.best n (p m) ≤ Q.best n (p 0)) (hz : ∀ m < N, 0 < z m) :
    ∑ m ∈ range N, Q.cost (p m) (a m) ≤ (1 + (2 + e + 2 * e : ℝ≥0) * logs N) * (3 * Q.best N (p 0)) + ∑ m ∈ range N, ((1 + e) * z m + z m) := by
  have hs : ∀ m < N, Q.Short W 2 0 (z m) m (p m) := fun m hm => by
    have h1 := solves_sound hk hW m (p m)
    rcases eq_or_ne (⨅ a, Q.cost (p m) a + W (m + 1) (Q.next (p m) a)) ⊤ with t | t
    · rw [t] at h1
      exact ⟨a m, le_top.trans (h1.trans (le_self_add.trans le_self_add))⟩
    · obtain ⟨x, hx⟩ := iInf_lt_iff.1 (ENNReal.lt_add_right t (hz m hm).ne')
      exact ⟨x, by simp only [ENNReal.coe_zero, zero_mul, add_zero]; exact hx.le.trans (add_le_add h1 le_rfl)⟩
  have := by_critic (s := 1) hg (by simp) fin hs (V := 3 * Q.best N (p 0)) fun m hm => (le_best hW m _).trans (mul_le_mul_right ((later m hm _).trans (best_mono _ (by omega))) _)
  rwa [ENNReal.coe_one, one_mul] at this

/-- Where a critic falls short nowhere by much, the best agent loses no more than it says, but for that. `I`: the places that can be reached. -/
lemma best_short {I : P → Prop} (hI : ∀ p a, I p → I (Q.next p a)) (h1 : η + s ≤ 1) (fin : ∀ p, I p → Q.least p ≠ ⊤) (hs : ∀ m p, I p → Q.Short C r η (b m) m p) (m₀ n : ℕ) : ∀ m p, I p → m₀ ≤ m →
    s * Q.best n p ≤ (1 + r * ((m₀ + 1 : ℕ) : ℝ≥0∞)⁻¹) ^ n * (C m p + ∑ j ∈ range n, b (m + j)) := by
  set c := 1 + r * ((m₀ + 1 : ℕ) : ℝ≥0∞)⁻¹ with hc
  have c1 : 1 ≤ c := le_self_add
  induction n with
  | zero => intro m p _ _; simp [best]
  | succ n ih =>
    intro m p i hm
    obtain ⟨x, hx⟩ := hs m p i
    have h2 := shave (s := s) (κ := η) (fin p i) (iInf_le _ x) h1 (hx.trans (le_of_eq (add_right_comm _ _ _)))
    have h3 : (1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * C m p ≤ c * C m p := by rw [hc]; gcongr
    have e : ∑ j ∈ range n, b (m + (j + 1)) = ∑ j ∈ range n, b (m + 1 + j) := sum_congr rfl fun j _ => congrArg b (by ring)
    rw [sum_range_succ', e, add_zero]
    calc _ ≤ s * (Q.cost p x + Q.best n (Q.next p x)) := mul_le_mul_right (iInf_le _ x) _
      _ = s * Q.cost p x + s * Q.best n (Q.next p x) := mul_add _ _ _
      _ ≤ c ^ n * (s * Q.cost p x) + c ^ n * (C (m + 1) (Q.next p x) + ∑ j ∈ range n, b (m + 1 + j)) := add_le_add (le_mul_of_one_le_left' (one_le_pow₀ c1)) (ih _ _ (hI p x i) (by omega))
      _ = c ^ n * ((s * Q.cost p x + C (m + 1) (Q.next p x)) + ∑ j ∈ range n, b (m + 1 + j)) := by ring
      _ ≤ c ^ n * ((c * C m p + c * b m) + c * ∑ j ∈ range n, b (m + 1 + j)) := by
          refine mul_le_mul_right (add_le_add (h2.trans (add_le_add h3 (le_mul_of_one_le_left' c1))) (le_mul_of_one_le_left' c1)) _
      _ = _ := by ring

/-- **No solution says much more than a critic that falls short nowhere by much**, and with no log: what a solution says after `m` episodes is about the next `m + 1`. -/
theorem solves_short {I : P → Prop} (hI : ∀ p a, I p → I (Q.next p a)) (h1 : η + s ≤ 1) (fin : ∀ p, I p → Q.least p ≠ ⊤) (hW : Q.Solves W) (hs : ∀ ε : ℝ≥0, 0 < ε → ∀ m p, I p → Q.Short C r η ε m p) (m p) (i : I p) :
    s * W m p ≤ 3 * ENNReal.ofReal (Real.exp r) * C m p := by
  set E := ENNReal.ofReal (Real.exp r) with hE
  have Et : E ≠ ⊤ := ENNReal.ofReal_ne_top
  have h2 : ∀ ε : ℝ≥0, 0 < ε → s * Q.best (m + 1) p ≤ E * (C m p + (m + 1 : ℕ) * ε) := fun ε hε => by
    have h := best_short (b := fun _ => (ε : ℝ≥0∞)) hI h1 fin (hs ε hε) m (m + 1) m p i le_rfl
    rw [sum_const, card_range, nsmul_eq_mul] at h
    exact h.trans (mul_le_mul_left (pow_part r (Nat.succ_pos m) le_rfl) _)
  have h3 : s * Q.best (m + 1) p ≤ E * C m p := ENNReal.le_of_forall_pos_le_add fun δ hδ _ => by
    have E' : E = ((Real.toNNReal (Real.exp r) : ℝ≥0) : ℝ≥0∞) := rfl
    have p0 : 0 < Real.toNNReal (Real.exp r) := Real.toNNReal_pos.2 (Real.exp_pos _)
    refine (h2 (δ / (Real.toNNReal (Real.exp r) * (m + 1 : ℕ))) (by positivity)).trans ?_
    rw [mul_add]
    refine add_le_add le_rfl (le_of_eq ?_)
    rw [E']
    have : Real.toNNReal (Real.exp r) * ((m + 1 : ℕ) * (δ / (Real.toNNReal (Real.exp r) * (m + 1 : ℕ)))) = δ := by field_simp
    exact_mod_cast this
  calc _ ≤ s * (3 * Q.best (m + 1) p) := mul_le_mul_right (le_best hW m p) _
    _ = 3 * (s * Q.best (m + 1) p) := by ring
    _ ≤ 3 * (E * C m p) := by gcongr
    _ = _ := by ring

/-- There is an agent that goes by a critic, whatever the critic, up to any `z m > 0`. -/
theorem goes_exists (C : ℕ → P → ℝ≥0∞) (hz : ∀ m, 0 < z m) (hA : ∀ p, Nonempty (A p)) (p₀ : P) : ∃ (p : ℕ → P) (a : ∀ m, A (p m)), p 0 = p₀ ∧ Q.Life p a ∧ Q.Goes C 0 z p a := by
  have pick : ∀ m p, ∃ a, ∀ x, Q.cost p a + C (m + 1) (Q.next p a) ≤ Q.cost p x + C (m + 1) (Q.next p x) + z m := fun m p => by
    rcases eq_or_ne (⨅ x, Q.cost p x + C (m + 1) (Q.next p x)) ⊤ with t | t
    · obtain ⟨a⟩ := hA p
      exact ⟨a, fun x => by rw [iInf_eq_top.1 t x]; simp⟩
    · obtain ⟨a, ha⟩ := iInf_lt_iff.1 (ENNReal.lt_add_right t (hz m).ne')
      exact ⟨a, fun x => ha.le.trans (add_le_add_left (iInf_le _ x) _)⟩
  choose f hf using pick
  let p : ℕ → P := fun m => Nat.rec p₀ (fun m p => Q.next p (f m p)) m
  exact ⟨p, fun m => f m (p m), rfl, fun m => rfl, fun m x => by simpa using hf m (p m) x⟩
end Play

/-! ## Bodies and memories -/

section Any
universe v
variable {W U : Type*} {O S H H' H'' : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S] [MeasurableSpace H] [MeasurableSpace H'] [MeasurableSpace H'']

/-- What is held, of whatever kind, and its law together with the world. -/
structure Held (W : Type*) [MeasurableSpace W] where
  H : Type v
  mH : MeasurableSpace H
  law : Measure (W × H)
  one : IsProbabilityMeasure law

instance (p : Held.{v} W) : MeasurableSpace p.H := p.mH
instance (p : Held.{v} W) : IsProbabilityMeasure p.law := p.one

/-- Nothing is forgotten: what is held next is what was held, and what was shown. -/
noncomputable def whole (B : Body W U O) : Play (Held.{v} W) (fun p => Rule p.H U) where
  cost p u := lacks B p.law u
  next p u := ⟨p.H × O, inferInstance, told B p.law u, inferInstance⟩

/-- **The critic**: the equation's solution for an agent that keeps all it is shown, at whatever is held by now. -/
noncomputable def critic (B : Body W U O) (m : ℕ) (ν : Measure (W × H)) [h : IsProbabilityMeasure ν] : ℝ≥0∞ := (whole B).own m ⟨H, inferInstance, ν, h⟩

/-- States of one kind, and the writes `G` there are. -/
noncomputable def states (B : Body W U O) (G : Set (Rule (S × O) S)) : Play {ν : Measure (W × S) // IsProbabilityMeasure ν} (fun _ => Rule S U × G) where
  cost p x := lacks B p.1 x.1
  next p x := have := p.2; ⟨left (told B p.1 x.1) x.2.1, inferInstance⟩

/-- A critic of states: what it says hangs on the law of world and state together, not on the state alone. -/
abbrev Says (W S : Type*) [MeasurableSpace W] [MeasurableSpace S] := ℕ → ∀ ν : Measure (W × S), [IsProbabilityMeasure ν] → ℝ≥0∞

variable {B : Body W U O} {G : Set (Rule (S × O) S)} {μ : Measure (W × S)} {act act' : ℕ → Rule S U} {wr wr' : ℕ → Rule (S × O) S} {z b : ℕ → ℝ≥0∞} {C : Says W S} {η r s κ ε : ℝ≥0}

/-! ### The critic, and forgetting -/

lemma whole_best (n : ℕ) : ∀ p : Held.{v} W, (whole B).best n p = full B n p.law := by
  induction n with
  | zero => intro p; rfl
  | succ n ih => exact fun p => iInf_congr fun u => congrArg _ (ih _)

lemma kept_cert (ν : Measure (W × H)) [IsProbabilityMeasure ν] (u : Rule H U) : cert B (told B ν u) ≤ cert B ν := by
  have := cert_left (B := B) (told B ν u) (keep (S := H) (O := O)); rwa [kept] at this

lemma whole_stays : (whole B).Stays := fun p u => ⟨u, le_rfl, kept_cert p.law u⟩

theorem critic_eq (m : ℕ) (ν : Measure (W × H)) [IsProbabilityMeasure ν] : critic B m ν = min ((m + 1 : ℕ) * cert B ν) (⨅ u, lacks B ν u + critic B (m + 1) (told B ν u)) := Play.own_solves (Q := whole B) m _

lemma critic_ways (m : ℕ) (ν : Measure (W × H)) [IsProbabilityMeasure ν] : critic B m ν ≤ ⨅ u, lacks B ν u + critic B (m + 1) (told B ν u) := (critic_eq m ν).trans_le (min_le_right _ _)

/-- About what the best agent loses in as many episodes again as were lived. -/
theorem critic_full (m : ℕ) (ν : Measure (W × H)) [h : IsProbabilityMeasure ν] : full B (m + 1) ν ≤ critic B m ν ∧ critic B m ν ≤ 3 * full B (m + 1) ν := by
  have h1 := Play.best_le whole_stays (Play.own_solves (Q := whole B)) (m + 1) m ⟨H, inferInstance, ν, h⟩ le_rfl
  have h2 := Play.le_best (Play.own_solves (Q := whole B)) m ⟨H, inferInstance, ν, h⟩
  rw [whole_best] at h1 h2
  exact ⟨h1, h2⟩

lemma critic_sound (m : ℕ) (ν : Measure (W × H)) [h : IsProbabilityMeasure ν] : ⨅ u, lacks B ν u + critic B (m + 1) (told B ν u) ≤ (1 + (2 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * critic B m ν :=
  Play.solves_sound whole_stays (Play.own_solves (Q := whole B)) m ⟨H, inferInstance, ν, h⟩

lemma plan_left (n : ℕ) : ∀ {H H' : Type v} [MeasurableSpace H] [MeasurableSpace H'] (X : ℝ≥0∞) (ν : Measure (W × H)) [h : IsProbabilityMeasure ν] (g : Rule H H'),
    (whole B).plan n X ⟨H, inferInstance, ν, h⟩ ≤ (whole B).plan n X ⟨H', inferInstance, left ν g, inferInstance⟩ := by
  induction n with
  | zero => exact fun X ν _ g => mul_le_mul_right (cert_left ν g) X
  | succ n ih =>
    intro H H' _ _ X ν h g
    refine le_iInf fun u => ?_
    have h1 := ih X (told B ν (u.after g)) ⟨Prod.map g.1 id, g.2.prodMap measurable_id⟩
    have e : (whole B).next ⟨H', inferInstance, left ν g, inferInstance⟩ u = ⟨H' × O, inferInstance, left (told B ν (u.after g)) ⟨Prod.map g.1 id, g.2.prodMap measurable_id⟩, inferInstance⟩ := by
      have := told_left (B := B) ν g u
      unfold whole; dsimp only; congr
    rw [e]
    refine (iInf_le (fun x => (whole B).cost _ x + (whole B).plan n X ((whole B).next _ x)) (u.after g)).trans ?_
    exact add_le_add (a := lacks B ν (u.after g)) (b := lacks B (left ν g) u) (lacks_left ν g u).ge h1

/-- **To forget never lowers the critic.** -/
theorem critic_left (m : ℕ) (ν : Measure (W × H)) [IsProbabilityMeasure ν] (g : Rule H H') : critic B m ν ≤ critic B m (left ν g) := iInf_mono fun n => plan_left n _ ν g

lemma critic_congr {ν ν' : Measure (W × H)} [IsProbabilityMeasure ν] [IsProbabilityMeasure ν'] (h : ν = ν') (m : ℕ) : critic B m ν = critic B m ν' := by subst h; rfl

/-- **What a memory must give away** after `m` episodes at the law `ν` of world and state: how much more the best way and write come to than the best way with nothing forgotten this once, by the critic for the whole record. -/
noncomputable def gives (B : Body W U O) (G : Set (Rule (S × O) S)) (m : ℕ) (ν : Measure (W × S)) [IsProbabilityMeasure ν] : ℝ≥0∞ :=
  (⨅ x : Rule S U × G, lacks B ν x.1 + critic B (m + 1) (left (told B ν x.1) x.2.1)) - ⨅ u, lacks B ν u + critic B (m + 1) (told B ν u)

/-- **It is the rise of the critic by the write, and no more**: if after every way some write raises the critic by no more than `d`, then no more than `d` is given away. -/
theorem gives_le {m : ℕ} {ν : Measure (W × S)} [IsProbabilityMeasure ν] {d : ℝ≥0∞} (h : ∀ u, ∃ g ∈ G, critic B (m + 1) (left (told B ν u) g) ≤ critic B (m + 1) (told B ν u) + d) : gives B G m ν ≤ d := by
  refine tsub_le_iff_left.2 ?_
  rw [ENNReal.iInf_add]
  refine le_iInf fun u => ?_
  obtain ⟨g, hg, h1⟩ := h u
  refine (iInf_le _ (u, ⟨g, hg⟩)).trans ?_
  rw [add_assoc]; exact add_le_add le_rfl h1

/-- **A memory that may leave its state as it is gives away no more than what an episode loses by the state**, and a part `1 / (m + 1)` of the critic. -/
theorem always (hk : keep ∈ G) (m : ℕ) (ν : Measure (W × S)) [h : IsProbabilityMeasure ν] : gives B G m ν ≤ cert B ν + (1 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * critic B m ν := by
  refine tsub_le_iff_right.2 ?_
  have g1 : critic B (m + 1) ν ≤ (1 + (1 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * critic B m ν := Play.own_grows (Q := whole B) m ⟨S, inferInstance, ν, h⟩
  calc _ ≤ ⨅ u, lacks B ν u + critic B (m + 1) ν := le_iInf fun u => (iInf_le _ (u, ⟨keep, hk⟩)).trans (add_le_add le_rfl (critic_congr (kept ν u) _).le)
    _ = cert B ν + critic B (m + 1) ν := by rw [← ENNReal.iInf_add]; rfl
    _ ≤ cert B ν + (1 + (1 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * critic B m ν := by gcongr
    _ = cert B ν + (1 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * critic B m ν + critic B m ν := by ring
    _ ≤ _ := by gcongr; exact critic_ways m ν

/-! ### Every agent pays it -/

/-- What this way and this write raise the critic by. -/
noncomputable def rise (B : Body W U O) (m : ℕ) (ν : Measure (W × S)) [IsProbabilityMeasure ν] (u : Rule S U) (g : Rule (S × O) S) : ℝ≥0∞ := critic B (m + 1) (left (told B ν u) g) - critic B (m + 1) (told B ν u)

/-- **Every agent, however it chooses, loses what its writes raise the critic by**, but for what the critic says in the end. Only telescoping. -/
theorem all_pay [IsProbabilityMeasure μ] (act : ℕ → Rule S U) (wr : ℕ → Rule (S × O) S) (N : ℕ) :
    critic B 0 μ + ∑ m ∈ range N, rise B m (lived B μ act wr m) (act m) (wr m) ≤ loses B μ act wr N + critic B N (lived B μ act wr N) := by
  induction N with
  | zero => simp [loses, lived]
  | succ N ih =>
    set ν := lived B μ act wr N with hν
    have h1 : critic B N ν + rise B N ν (act N) (wr N) ≤ lacks B ν (act N) + critic B (N + 1) (lived B μ act wr (N + 1)) := by
      calc _ ≤ lacks B ν (act N) + critic B (N + 1) (told B ν (act N)) + rise B N ν (act N) (wr N) := by gcongr; exact (critic_ways N ν).trans (iInf_le _ _)
        _ = _ := by rw [add_assoc, rise, add_tsub_cancel_of_le (critic_left _ _ _)]; rfl
    rw [sum_range_succ, loses, sum_range_succ, ← loses]
    calc _ = (critic B 0 μ + ∑ m ∈ range N, rise B m (lived B μ act wr m) (act m) (wr m)) + rise B N ν (act N) (wr N) := by ring
      _ ≤ loses B μ act wr N + critic B N ν + rise B N ν (act N) (wr N) := by gcongr
      _ = loses B μ act wr N + (critic B N ν + rise B N ν (act N) (wr N)) := by ring
      _ ≤ loses B μ act wr N + (lacks B ν (act N) + critic B (N + 1) (lived B μ act wr (N + 1))) := by gcongr
      _ = _ := by ring

/-- **And what its states must give away.** -/
theorem all_give [IsProbabilityMeasure μ] (hw : ∀ m, wr m ∈ G) (N : ℕ) :
    critic B 0 μ + ∑ m ∈ range N, gives B G m (lived B μ act wr m) ≤ loses B μ act wr N + critic B N (lived B μ act wr N) := by
  induction N with
  | zero => simp [loses, lived]
  | succ N ih =>
    set ν := lived B μ act wr N with hν
    have h1 : critic B N ν + gives B G N ν ≤ lacks B ν (act N) + critic B (N + 1) (lived B μ act wr (N + 1)) := by
      calc _ ≤ (⨅ u, lacks B ν u + critic B (N + 1) (told B ν u)) + gives B G N ν := by gcongr; exact critic_ways N ν
        _ = ⨅ x : Rule S U × G, lacks B ν x.1 + critic B (N + 1) (left (told B ν x.1) x.2.1) := add_tsub_cancel_of_le (le_iInf fun x => (iInf_le _ x.1).trans (add_le_add le_rfl (critic_left _ _ _)))
        _ ≤ _ := iInf_le _ (act N, ⟨wr N, hw N⟩)
    rw [sum_range_succ, loses, sum_range_succ, ← loses]
    calc _ = (critic B 0 μ + ∑ m ∈ range N, gives B G m (lived B μ act wr m)) + gives B G N ν := by ring
      _ ≤ loses B μ act wr N + critic B N ν + gives B G N ν := by gcongr
      _ = loses B μ act wr N + (critic B N ν + gives B G N ν) := by ring
      _ ≤ loses B μ act wr N + (lacks B ν (act N) + critic B (N + 1) (lived B μ act wr (N + 1))) := by gcongr
      _ = _ := by ring

/-! ### The agent -/

/-- **The agent**: after `m` episodes the way and the write with the least of `loss now + what the critic says of the state held next`, up to `z m`. -/
def Goes (B : Body W U O) (G : Set (Rule (S × O) S)) (C : Says W S) (z : ℕ → ℝ≥0∞) (μ : Measure (W × S)) [IsProbabilityMeasure μ] (act : ℕ → Rule S U) (wr : ℕ → Rule (S × O) S) : Prop :=
  ∀ m, wr m ∈ G ∧ ∀ u, ∀ g ∈ G, lacks B (lived B μ act wr m) (act m) + C (m + 1) (lived B μ act wr (m + 1)) ≤ lacks B (lived B μ act wr m) u + C (m + 1) (left (told B (lived B μ act wr m) u) g) + z m

/-- **The one equation, for states**: ways and writes in it. -/
def Solves (B : Body W U O) (G : Set (Rule (S × O) S)) (C : Says W S) : Prop :=
  ∀ m ν [IsProbabilityMeasure ν], C m ν = min ((m + 1 : ℕ) * cert B ν) (⨅ x : Rule S U × G, lacks B ν x.1 + C (m + 1) (left (told B ν x.1) x.2.1))

lemma states_least (hG : G.Nonempty) (p : {ν : Measure (W × S) // IsProbabilityMeasure ν}) : (states B G).least p = cert B p.1 := by
  obtain ⟨g, hg⟩ := hG
  exact le_antisymm (le_iInf fun u => iInf_le (fun x : Rule S U × G => lacks B p.1 x.1) (u, ⟨g, hg⟩)) (le_iInf fun x => iInf_le _ x.1)

/-- It has a solution. -/
theorem solution (B : Body W U O) (hG : G.Nonempty) : ∃ C : Says W S, Solves B G C := ⟨fun m ν h => (states B G).own m ⟨ν, h⟩, fun m ν h => by
  have := Play.own_solves (Q := states B G) m ⟨ν, h⟩
  rw [states_least hG] at this; exact this⟩

def asPlay (C : Says W S) : ℕ → {ν : Measure (W × S) // IsProbabilityMeasure ν} → ℝ≥0∞ := fun m p => @C m p.1 p.2
noncomputable def place (B : Body W U O) (μ : Measure (W × S)) [IsProbabilityMeasure μ] (act : ℕ → Rule S U) (wr : ℕ → Rule (S × O) S) (m : ℕ) : {ν : Measure (W × S) // IsProbabilityMeasure ν} := ⟨lived B μ act wr m, inferInstance⟩

lemma goes_play [IsProbabilityMeasure μ] (hw : ∀ m, wr m ∈ G) (h : Goes B G C z μ act wr) : (states B G).Goes (asPlay C) 0 z (place B μ act wr) (fun m => (act m, ⟨wr m, hw m⟩)) := fun m x => by
  simp only [ENNReal.coe_zero, zero_mul, add_zero, one_mul]; exact (h m).2 x.1 x.2.1 x.2.2

lemma solves_play (hG : G.Nonempty) (h : Solves B G C) : (states B G).Solves (asPlay C) := fun m p => by
  rw [states_least hG]; exact @h m p.1 p.2

lemma states_stays (hk : keep ∈ G) : (states B G).Stays := fun p x => ⟨(x.1, ⟨keep, hk⟩), le_rfl, by
  have := p.2
  rw [states_least ⟨keep, hk⟩, states_least ⟨keep, hk⟩]
  change cert B (left (told B p.1 x.1) keep) ≤ cert B p.1
  rw [kept]⟩

theorem agent_exists (B : Body W U O) (G : Set (Rule (S × O) S)) (C : Says W S) (hG : G.Nonempty) [Nonempty (Rule S U)] (hz : ∀ m, 0 < z m) (μ : Measure (W × S)) [i : IsProbabilityMeasure μ] : ∃ act wr, Goes B G C z μ act wr := by
  have : Nonempty G := hG.to_subtype
  obtain ⟨p, a, h0, hl, hg⟩ := Play.goes_exists (Q := states B G) (asPlay C) hz (fun _ => inferInstance) ⟨μ, i⟩
  have e : ∀ m, place B μ (fun m => (a m).1) (fun m => (a m).2.1) m = p m := fun m => by
    induction m with
    | zero => exact h0.symm
    | succ m ih => rw [hl m, ← ih]; rfl
  refine ⟨fun m => (a m).1, fun m => (a m).2.1, fun m => ⟨(a m).2.2, fun u g hg' => ?_⟩⟩
  have h1 := hg m (u, ⟨g, hg'⟩)
  simp only [ENNReal.coe_zero, zero_mul, add_zero, one_mul] at h1
  rw [← e (m + 1), ← e m] at h1
  exact h1
end Any

section Life
universe v
variable {W U : Type*} {O S H H' H'' : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S] [MeasurableSpace H] [MeasurableSpace H'] [MeasurableSpace H'']
variable {B : Body W U O} {G : Set (Rule (S × O) S)} {μ : Measure (W × S)} {act act' : ℕ → Rule S U} {wr wr' : ℕ → Rule (S × O) S} {z b : ℕ → ℝ≥0∞} {C : Says W S} {η r s κ α ε : ℝ≥0}

/-! ### From a blank start -/

/-- The write that does as `g` would from the state `s`, whatever the state. -/
def asIf (s₀ : S) (g : Rule (S × O) S) : Rule (S × O) S := ⟨fun x => g.1 (s₀, x.2), g.2.comp (by fun_prop)⟩

lemma forget_all {π : Measure W} {ν : Measure (W × S)} (hν : ν.map Prod.fst = π) (s₀ : S) : left ν (⟨fun _ => s₀, measurable_const⟩ : Rule S S) = blank π s₀ := by
  rw [blank, ← hν, Measure.map_map (by fun_prop) measurable_fst]; rfl

lemma blank_fst (π : Measure W) (s₀ : S) : (blank π s₀).map Prod.fst = π := by
  rw [blank, Measure.map_map measurable_fst (by fun_prop)]; exact Measure.map_id

lemma lived_world {π : Measure W} (hμ : μ.map Prod.fst = π) [IsProbabilityMeasure μ] (m : ℕ) : (lived B μ act wr m).map Prod.fst = π := by
  induction m with
  | zero => exact hμ
  | succ m ih => rw [lived, told_fst, ih]

/-- **On the same states too no place is worse to go on from than the blank one**, if the writes may do as from the blank state. -/
lemma states_blank {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (ha : ∀ g ∈ G, asIf s₀ g ∈ G) {ν : Measure (W × S)} [i : IsProbabilityMeasure ν] (hν : ν.map Prod.fst = π) (n : ℕ) :
    (states B G).best n ⟨ν, i⟩ ≤ (states B G).best n ⟨blank π s₀, inferInstance⟩ := by
  cases n with
  | zero => exact le_rfl
  | succ n =>
    refine le_iInf fun x => ?_
    obtain ⟨u, g, hg⟩ := x
    let c : Rule S S := ⟨fun _ => s₀, measurable_const⟩
    have e1 : lacks B (blank π s₀) u = lacks B ν (u.after c) := by rw [← forget_all hν, lacks_left]
    have e2 : left (told B (blank π s₀) u) g = left (told B ν (u.after c)) (asIf s₀ g) := by
      have h1 : told B (blank π s₀) u = left (told B ν (u.after c)) ⟨Prod.map c.1 id, c.2.prodMap measurable_id⟩ := by
        rw [← told_left]
        congr 1
        exact (forget_all hν s₀).symm
      rw [h1, left, left, Measure.map_map (left_meas _) (left_meas _)]; rfl
    have e3 : (states B G).next ⟨ν, i⟩ (u.after c, ⟨asIf s₀ g, ha g hg⟩) = (states B G).next ⟨blank π s₀, inferInstance⟩ (u, ⟨g, hg⟩) := Subtype.ext e2.symm
    refine (iInf_le (fun x => (states B G).cost ⟨ν, i⟩ x + (states B G).best n ((states B G).next ⟨ν, i⟩ x)) (u.after c, ⟨asIf s₀ g, ha g hg⟩)).trans ?_
    rw [e3]
    exact add_le_add (a := lacks B ν (u.after c)) (b := lacks B (blank π s₀) u) e1.ge le_rfl

lemma full_blank {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] {ν : Measure (W × S)} [IsProbabilityMeasure ν] (hν : ν.map Prod.fst = π) (n : ℕ) : cert B ν ≤ cert B (blank π s₀) ∧ full B n ν ≤ full B n (blank π s₀) :=
  ⟨(cert_left _ _).trans (congrArg _ (forget_all hν s₀)).le, (full_left n _ _).trans (congrArg _ (forget_all hν s₀)).le⟩

lemma full_up (ν : Measure (W × H)) : Monotone fun n => full B n ν := monotone_nat_of_le_succ fun n => full_mono n ν

lemma critic_blank {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] {ν : Measure (W × S)} [IsProbabilityMeasure ν] (hν : ν.map Prod.fst = π) {m n : ℕ} (hn : m < n) : critic B m ν ≤ 3 * full B n (blank π s₀) :=
  (critic_full m ν).2.trans (mul_le_mul_right ((full_blank hν _).2.trans (full_up _ hn)) _)

/-- A bound that holds with what isn't known finite holds without. -/
lemma without {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] {N : ℕ} {x c y : ℝ≥0∞} (hN : 0 < N) (hc : c ≠ 0) (h : cert B (blank π s₀) ≠ ⊤ → x ≤ c * full B N (blank π s₀) + y) : x ≤ c * full B N (blank π s₀) + y := by
  by_cases t : cert B (blank π s₀) = ⊤
  · have : full B N (blank π s₀) = ⊤ := top_unique (t.ge.trans ((cert_full _).trans (full_up _ hN)))
    rw [this, ENNReal.mul_top hc]; simp
  · exact h t

lemma best_loses [IsProbabilityMeasure μ] (hw : ∀ m, wr m ∈ G) (N : ℕ) : (states B G).best N ⟨μ, inferInstance⟩ ≤ loses B μ act wr N := by
  have h := Play.best_life (Q := states B G) (p := place B μ act wr) (a := fun m => (act m, ⟨wr m, hw m⟩)) (fun _ => rfl) N 0
  simp only [zero_add] at h
  exact h

/-! ### 1. Beside any agent on the same states -/

/-- **Whoever goes by the equation for states, ways and writes in it, is near ANY agent on the same states**, whatever ways and writes that one takes. Nothing is added for forgetting. -/
theorem near_states {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (hk : keep ∈ G) (ha : ∀ g ∈ G, asIf s₀ g ∈ G) (hC : Solves B G C) (hz : ∀ m, 0 < z m)
    (h : Goes B G C z (blank π s₀) act wr) (hw' : ∀ m, wr' m ∈ G) (N : ℕ) :
    loses B (blank π s₀) act wr N ≤ (1 + (2 : ℝ≥0) * logs N) * (3 * loses B (blank π s₀) act' wr' N) + ∑ m ∈ range N, (z m + z m) := by
  rcases N.eq_zero_or_pos with rfl | hN
  · simp [loses]
  have hG : G.Nonempty := ⟨keep, hk⟩
  have b1 := best_loses (B := B) (μ := blank π s₀) (act := act') hw' N
  by_cases t : cert B (blank π s₀) = ⊤
  · have : loses B (blank π s₀) act' wr' N = ⊤ := top_unique (t.ge.trans ((iInf_le _ (act' 0)).trans (single_le_sum (f := fun m => lacks B (lived B (blank π s₀) act' wr' m) (act' m)) (fun _ _ => zero_le) (mem_range.2 hN))))
    rw [this, ENNReal.mul_top (by norm_num), ENNReal.mul_top (by simp)]; simp
  have hw := fun m => (h m).1
  have w := lived_world (B := B) (act := act) (wr := wr) (blank_fst π s₀)
  have := Play.near_same (states_stays hk) (solves_play hG hC) (goes_play hw h) (N := N) (fun m _ => by rw [states_least hG]; exact ne_top_of_le_ne_top t (full_blank (w m) 0).1) (fun m _ n => states_blank ha (w m) n) (fun m _ => hz m)
  simp only [ENNReal.coe_zero, add_zero, mul_zero, one_mul] at this
  refine this.trans ?_
  gcongr
  exact b1

/-! ### 1. Beside any agent with the whole record -/

lemma gives_short [IsProbabilityMeasure μ] {m : ℕ} {ν : Measure (W × S)} [i : IsProbabilityMeasure ν] (hG : G.Nonempty) [Nonempty (Rule S U)] {δ d : ℝ≥0∞} (hδ : 0 < δ) (h : gives B G m ν ≤ η * cert B ν + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * critic B m ν + d) :
    (states B G).Short (asPlay (fun m ν _ => critic B m ν)) (2 + r) η (d + δ) m ⟨ν, i⟩ := by
  have : Nonempty G := hG.to_subtype
  have h1 := critic_sound (B := B) m ν
  set I := ⨅ x : Rule S U × G, lacks B ν x.1 + critic B (m + 1) (left (told B ν x.1) x.2.1) with hI
  have h2 : I ≤ (1 + (2 + r : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * critic B m ν + η * cert B ν + d := by
    calc I ≤ (⨅ u, lacks B ν u + critic B (m + 1) (told B ν u)) + gives B G m ν := le_add_tsub
      _ ≤ (1 + (2 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * critic B m ν + (η * cert B ν + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * critic B m ν + d) := add_le_add h1 h
      _ = _ := by push_cast; ring
  rcases eq_or_ne I ⊤ with t | t
  · rw [t] at h2
    refine ⟨Classical.arbitrary _, le_top.trans ?_⟩
    rw [states_least hG, ← add_assoc]
    exact h2.trans le_self_add
  · obtain ⟨x, hx⟩ := iInf_lt_iff.1 (ENNReal.lt_add_right t hδ.ne')
    refine ⟨x, ?_⟩
    rw [states_least hG, ← add_assoc]
    exact hx.le.trans (add_le_add h2 le_rfl)

/-- **Whoever goes by the critic for the whole record, at its own states, is near ANY agent with the whole record, but for what its states must give away**; that is counted once, and not times `m + 1`. A part of it may be a share `η` of what an episode loses at the least, `η + s ≤ 1`, or a part `r / (m + 1)` of the critic: then it costs a factor and no sum. -/
theorem near_whole {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (h1 : η + s ≤ 1) (hz : ∀ m, 0 < z m)
    (h : Goes B G (fun m ν _ => critic B m ν) z (blank π s₀) act wr) {N : ℕ} (hN : 0 < N)
    (hg : ∀ m < N, gives B G m (lived B (blank π s₀) act wr m) ≤ η * cert B (lived B (blank π s₀) act wr m) + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * critic B m (lived B (blank π s₀) act wr m) + b m) :
    s * loses B (blank π s₀) act wr N ≤ 3 * (1 + (2 + r : ℝ≥0) * logs N) * full B N (blank π s₀) + ∑ m ∈ range N, (b m + 2 * z m) := by
  refine without hN (by simp) fun t => ?_
  have hw := fun m => (h m).1
  have hG : G.Nonempty := ⟨_, hw 0⟩
  have : Nonempty (Rule S U) := ⟨act 0⟩
  have w := lived_world (B := B) (act := act) (wr := wr) (blank_fst π s₀)
  have := Play.by_critic (η := η) (s := s) (r := 2 + r) (b := fun m => b m + z m) (goes_play hw h) (by simpa using h1) (N := N) (fun m _ => by rw [states_least hG]; exact ne_top_of_le_ne_top t (full_blank (w m) 0).1)
    (fun m hm => gives_short (μ := blank π s₀) hG (hz m) (hg m hm)) (V := 3 * full B N (blank π s₀)) fun m hm => critic_blank (w m) hm
  simp only [ENNReal.coe_zero, add_zero, mul_zero, one_mul] at this
  refine this.trans (le_of_eq ?_)
  congr 1
  · ring
  · exact sum_congr rfl fun m _ => by ring

/-- With what must be given away as it is, and nothing asked of the memory. -/
theorem near_whole_gives {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (hz : ∀ m, 0 < z m)
    (h : Goes B G (fun m ν _ => critic B m ν) z (blank π s₀) act wr) {N : ℕ} (hN : 0 < N) :
    loses B (blank π s₀) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * full B N (blank π s₀) + ∑ m ∈ range N, (gives B G m (lived B (blank π s₀) act wr m) + 2 * z m) := by
  have := near_whole (η := 0) (s := 1) (r := 0) (by simp) hz h hN (b := fun m => gives B G m (lived B (blank π s₀) act wr m)) fun m _ => le_add_self
  simpa using this

/-- **And no agent on such states does with less**: what its states must give away it loses, but for three times what the best agent with the whole record does. -/
theorem no_less {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (hw : ∀ m, wr m ∈ G) (N : ℕ) :
    ∑ m ∈ range N, gives B G m (lived B (blank π s₀) act wr m) ≤ loses B (blank π s₀) act wr N + 3 * full B (N + 1) (blank π s₀) :=
  (le_add_self.trans (all_give hw N)).trans (add_le_add le_rfl (critic_blank (lived_world (blank_fst π s₀) N) (Nat.lt_succ_self N)))

/-- **The log, only where the best agent's loss stands still**: in place of `log N · full N` stands `Σ full (m + 1) / (m + 1)`. -/
theorem near_whole_sum {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (hz : ∀ m, 0 < z m)
    (h : Goes B G (fun m ν _ => critic B m ν) z (blank π s₀) act wr) (N : ℕ) :
    loses B (blank π s₀) act wr N ≤ 3 * full B 1 (blank π s₀) + 6 * ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * full B (m + 1) (blank π s₀) + ∑ m ∈ range N, (gives B G m (lived B (blank π s₀) act wr m) + 2 * z m) := by
  have hw := fun m => (h m).1
  have hG : G.Nonempty := ⟨_, hw 0⟩
  have : Nonempty (Rule S U) := ⟨act 0⟩
  have w := lived_world (B := B) (act := act) (wr := wr) (blank_fst π s₀)
  have := one_number (C := fun m => critic B m (lived B (blank π s₀) act wr m)) (l := fun m => lacks B (lived B (blank π s₀) act wr m) (act m)) (d := fun m => gives B G m (lived B (blank π s₀) act wr m) + 2 * z m) (q := 2) (s := 1) (N := N) fun m _ => by
    obtain ⟨x, hx⟩ := gives_short (μ := blank π s₀) (η := 0) (r := 0) (d := gives B G m (lived B (blank π s₀) act wr m)) hG (hz m) le_add_self
    simp only [add_zero, ENNReal.coe_zero, zero_mul] at hx
    rw [ENNReal.coe_one, one_mul]
    calc _ ≤ _ := (h m).2 x.1 x.2.1 x.2.2
      _ ≤ _ := add_le_add hx le_rfl
      _ = _ := by simp only [asPlay]; ring
  rw [ENNReal.coe_one, one_mul] at this
  refine (le_self_add.trans this).trans (add_le_add (add_le_add (critic_blank (w 0) one_pos) ?_) le_rfl)
  calc _ ≤ ((2 : ℝ≥0) : ℝ≥0∞) * ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (3 * full B (m + 1) (blank π s₀)) := by
        gcongr with m _; exact critic_blank (w m) (Nat.lt_succ_self m)
    _ = _ := by rw [mul_sum, mul_sum]; refine sum_congr rfl fun m _ => ?_; push_cast; ring

lemma roots (N : ℕ) : ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * ENNReal.ofReal √(m + 1 : ℕ) ≤ 2 * ENNReal.ofReal √N := by
  have e : ∀ m : ℕ, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * ENNReal.ofReal √(m + 1 : ℕ) = ENNReal.ofReal (((m + 1 : ℕ) : ℝ)⁻¹ * √(m + 1 : ℕ)) := fun m => by
    rw [ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_inv_of_pos (by positivity), ENNReal.ofReal_natCast]
  have k : ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ)⁻¹ * √(m + 1 : ℕ) ≤ 2 * √N := by
    induction N with
    | zero => simp
    | succ N ih =>
      rw [sum_range_succ]
      have a0 : 0 < √((N + 1 : ℕ) : ℝ) := Real.sqrt_pos.2 (by positivity)
      have a1 : √((N + 1 : ℕ) : ℝ) ^ 2 = N + 1 := by rw [Real.sq_sqrt (by positivity)]; push_cast; rfl
      have b1 : √(N : ℝ) ^ 2 = N := Real.sq_sqrt (by positivity)
      have : ((N + 1 : ℕ) : ℝ)⁻¹ * √(N + 1 : ℕ) ≤ 2 * √(N + 1 : ℕ) - 2 * √N := by
        have e1 : ((N + 1 : ℕ) : ℝ)⁻¹ * √(N + 1 : ℕ) = 1 / √(N + 1 : ℕ) := by
          field_simp; rw [a1]; push_cast; rfl
        rw [e1, div_le_iff₀ a0]
        nlinarith [sq_nonneg (√((N + 1 : ℕ) : ℝ) - √(N : ℝ))]
      linarith
  simp only [e]
  rw [← ENNReal.ofReal_sum_of_nonneg fun _ _ => by positivity]
  refine (ENNReal.ofReal_le_ofReal k).trans (le_of_eq ?_)
  rw [ENNReal.ofReal_mul (by norm_num)]; simp

/-- **No log where the best agent's loss grows like the root of the episodes**, or like it: `K` holds it between. -/
theorem near_whole_root {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (hz : ∀ m, 0 < z m)
    (h : Goes B G (fun m ν _ => critic B m ν) z (blank π s₀) act wr) {N : ℕ} (hN : 0 < N) {a K : ℝ≥0∞}
    (up : ∀ m < N, full B (m + 1) (blank π s₀) ≤ K * (a * ENNReal.ofReal √(m + 1 : ℕ))) (low : a * ENNReal.ofReal √N ≤ full B N (blank π s₀)) :
    loses B (blank π s₀) act wr N ≤ (3 + 12 * K) * full B N (blank π s₀) + ∑ m ∈ range N, (gives B G m (lived B (blank π s₀) act wr m) + 2 * z m) := by
  refine (near_whole_sum hz h N).trans (add_le_add ?_ le_rfl)
  rw [add_mul]
  refine add_le_add (mul_le_mul_right (full_up _ hN) _) ?_
  calc _ ≤ 6 * ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (K * (a * ENNReal.ofReal √(m + 1 : ℕ))) := by
        refine mul_le_mul_right (sum_le_sum fun m hm => mul_le_mul_right (up m (mem_range.1 hm)) _) _
    _ = 6 * (K * a) * ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * ENNReal.ofReal √(m + 1 : ℕ) := by
        rw [mul_sum, mul_sum]; exact sum_congr rfl fun m _ => by ring
    _ ≤ 6 * (K * a) * (2 * ENNReal.ofReal √N) := mul_le_mul_right (roots N) _
    _ = 12 * K * (a * ENNReal.ofReal √N) := by ring
    _ ≤ _ := by gcongr

/-! ### 2. When a memory is large enough -/

/-- **A memory is large enough** for the world's law `π`: at whatever law of world and state, what it must give away is no more than a share `η` of what an episode loses there at the least, and a part `r / (m + 1)` of the critic. With `η = 1`, `r = 1` every memory that may leave its state as it is passes (`always`). -/
def Enough (B : Body W U O) (G : Set (Rule (S × O) S)) (η r : ℝ≥0) (π : Measure W) : Prop :=
  ∀ m (ν : Measure (W × S)) [IsProbabilityMeasure ν], ν.map Prod.fst = π → gives B G m ν ≤ η * cert B ν + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * critic B m ν

/-- **Then whoever goes by the equation for states is within a log of ANY agent with the whole record, and nothing is added**, `s = 1 - η`. -/
theorem enough {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (hE : Enough B G η r π) (h1 : η + s ≤ 1) (s0 : 0 < s) (hk : keep ∈ G) (hC : Solves B G C) (hz : ∀ m, 0 < z m)
    (h : Goes B G C z (blank π s₀) act wr) {N : ℕ} (hN : 0 < N) :
    loses B (blank π s₀) act wr N ≤ (1 + (2 : ℝ≥0) * logs N) * ((s : ℝ≥0∞)⁻¹ * (9 * ENNReal.ofReal (Real.exp (2 + r : ℝ≥0)))) * full B N (blank π s₀) + ∑ m ∈ range N, 2 * z m := by
  have s0' : (s : ℝ≥0∞) ≠ 0 := by exact_mod_cast s0.ne'
  set E := ENNReal.ofReal (Real.exp (2 + r : ℝ≥0)) with hEE
  have E0 : E ≠ 0 := (zero_lt_one.trans_le (exp_one _)).ne'
  refine without hN (mul_ne_zero (by simp) (mul_ne_zero (ENNReal.inv_ne_zero.2 ENNReal.coe_ne_top) (mul_ne_zero (by norm_num) E0))) fun t => ?_
  have hw := fun m => (h m).1
  have hG : G.Nonempty := ⟨_, hk⟩
  have : Nonempty (Rule S U) := ⟨act 0⟩
  have w := lived_world (B := B) (act := act) (wr := wr) (blank_fst π s₀)
  let I : {ν : Measure (W × S) // IsProbabilityMeasure ν} → Prop := fun p => p.1.map Prod.fst = π
  have hI : ∀ p a, I p → I ((states B G).next p a) := fun p a hp => by
    have := p.2; exact (told_fst p.1 a.1 a.2.1).trans hp
  have fin : ∀ p, I p → (states B G).least p ≠ ⊤ := fun p hp => by
    have := p.2; rw [states_least hG]; exact ne_top_of_le_ne_top t (full_blank hp 0).1
  have up : ∀ m p, I p → s * asPlay C m p ≤ 3 * E * asPlay (fun m ν _ => critic B m ν) m p := fun m p hp =>
    Play.solves_short (Q := states B G) (r := 2 + r) hI h1 fin (solves_play hG hC) (fun ε hε m p hp => by
      have i := p.2
      have := gives_short (μ := blank π s₀) (d := 0) hG (δ := ε) (by exact_mod_cast hε) (by rw [add_zero]; exact hE m p.1 hp)
      rwa [zero_add] at this) m p hp
  have hV : ∀ m < N, asPlay C m (place B (blank π s₀) act wr m) ≤ (s : ℝ≥0∞)⁻¹ * (9 * E) * full B N (blank π s₀) := fun m hm => by
    have h2 := up m (place B (blank π s₀) act wr m) (w m)
    have h3 : asPlay (fun m ν _ => critic B m ν) m (place B (blank π s₀) act wr m) ≤ 3 * full B N (blank π s₀) := critic_blank (w m) hm
    calc _ = (s : ℝ≥0∞)⁻¹ * (s * asPlay C m (place B (blank π s₀) act wr m)) := by rw [← mul_assoc, ENNReal.inv_mul_cancel s0' ENNReal.coe_ne_top, one_mul]
      _ ≤ (s : ℝ≥0∞)⁻¹ * (3 * E * (3 * full B N (blank π s₀))) := mul_le_mul_right (h2.trans (mul_le_mul_right h3 _)) _
      _ = _ := by ring
  have hs : ∀ m < N, (states B G).Short (asPlay C) 2 0 (z m) m (place B (blank π s₀) act wr m) := fun m _ => by
    have h1 := Play.solves_sound (states_stays hk) (solves_play hG hC) m (place B (blank π s₀) act wr m)
    set J := ⨅ a, (states B G).cost (place B (blank π s₀) act wr m) a + asPlay C (m + 1) ((states B G).next (place B (blank π s₀) act wr m) a) with hJ
    rcases eq_or_ne J ⊤ with t | t
    · rw [t] at h1
      exact ⟨(act m, ⟨wr m, hw m⟩), le_top.trans (h1.trans (le_self_add.trans le_self_add))⟩
    · obtain ⟨x, hx⟩ := iInf_lt_iff.1 (ENNReal.lt_add_right t (hz m).ne')
      exact ⟨x, by simp only [ENNReal.coe_zero, zero_mul, add_zero]; exact hx.le.trans (add_le_add h1 le_rfl)⟩
  have := Play.by_critic (s := 1) (goes_play hw h) (by simp) (N := N) (fun m _ => fin _ (w m)) hs hV
  simp only [ENNReal.coe_zero, add_zero, mul_zero, one_mul, ENNReal.coe_one] at this
  refine this.trans (le_of_eq ?_)
  congr 1
  · ring
  · exact sum_congr rfl fun m _ => by ring

/-! ### 3. Errors of the critic and of the memory -/

/-- **One condition for both.** Any critic `C` of states. At the agent's own states it is too low by no more than `α` of what an episode loses there at the least, and too high by no more than `ε`; and some way and write, by the critic for the whole record, come to no more than `κ` of that over the best way with nothing forgotten, leave no more unknown than is unknown now, and `C` isn't too high after them by more than `ε`. If `3 α + ε + κ < 1`, nothing is added. -/
theorem both {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (h1 : 3 * α + ε + κ + s ≤ 1)
    (h : Goes B G C z (blank π s₀) act wr) {N : ℕ} (hN : 0 < N)
    (low : ∀ m < N, critic B m (lived B (blank π s₀) act wr m) ≤ C m (lived B (blank π s₀) act wr m) + α * cert B (lived B (blank π s₀) act wr m))
    (high : ∀ m < N, C m (lived B (blank π s₀) act wr m) ≤ critic B m (lived B (blank π s₀) act wr m) + ε * cert B (lived B (blank π s₀) act wr m))
    (some : ∀ m < N, ∃ u, ∃ g ∈ G, lacks B (lived B (blank π s₀) act wr m) u + critic B (m + 1) (left (told B (lived B (blank π s₀) act wr m) u) g) ≤ (⨅ u, lacks B (lived B (blank π s₀) act wr m) u + critic B (m + 1) (told B (lived B (blank π s₀) act wr m) u)) + κ * cert B (lived B (blank π s₀) act wr m) + b m
      ∧ cert B (left (told B (lived B (blank π s₀) act wr m) u) g) ≤ cert B (lived B (blank π s₀) act wr m)
      ∧ C (m + 1) (left (told B (lived B (blank π s₀) act wr m) u) g) ≤ critic B (m + 1) (left (told B (lived B (blank π s₀) act wr m) u) g) + ε * cert B (left (told B (lived B (blank π s₀) act wr m) u) g)) :
    s * loses B (blank π s₀) act wr N ≤ (3 + ε) * (1 + (2 : ℝ≥0) * logs N) * full B N (blank π s₀) + ∑ m ∈ range N, (b m + z m) := by
  refine without hN (by simp) fun t => ?_
  have hw := fun m => (h m).1
  have hG : G.Nonempty := ⟨_, hw 0⟩
  have w := lived_world (B := B) (act := act) (wr := wr) (blank_fst π s₀)
  have hs : ∀ m < N, (states B G).Short (asPlay C) 2 (3 * α + ε + κ) (b m) m (place B (blank π s₀) act wr m) := fun m hm => by
    obtain ⟨u, g, hg, a1, a2, a3⟩ := some m hm
    have l1 := low m hm
    have so := critic_sound (B := B) m (lived B (blank π s₀) act wr m)
    refine ⟨(u, ⟨g, hg⟩), ?_⟩
    rw [states_least hG]
    set ν := lived B (blank π s₀) act wr m with hν
    set i := ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ with hi
    have i1 : i ≤ 1 := part_le m
    change lacks B ν u + C (m + 1) (left (told B ν u) g) ≤ (1 + ((2 : ℝ≥0) : ℝ≥0∞) * i) * C m ν + ((3 * α + ε + κ : ℝ≥0) : ℝ≥0∞) * cert B ν + b m
    calc _ ≤ lacks B ν u + (critic B (m + 1) (left (told B ν u) g) + ε * cert B ν) := by gcongr; exact a3.trans (by gcongr)
      _ = (lacks B ν u + critic B (m + 1) (left (told B ν u) g)) + ε * cert B ν := by ring
      _ ≤ ((1 + ((2 : ℝ≥0) : ℝ≥0∞) * i) * (C m ν + α * cert B ν) + κ * cert B ν + b m) + ε * cert B ν := by
          refine add_le_add (a1.trans (add_le_add (add_le_add (so.trans (mul_le_mul_right l1 _)) le_rfl) le_rfl)) le_rfl
      _ = (1 + ((2 : ℝ≥0) : ℝ≥0∞) * i) * C m ν + ((1 + ((2 : ℝ≥0) : ℝ≥0∞) * i) * α + κ + ε) * cert B ν + b m := by ring
      _ ≤ (1 + ((2 : ℝ≥0) : ℝ≥0∞) * i) * C m ν + ((1 + ((2 : ℝ≥0) : ℝ≥0∞) * 1) * α + κ + ε) * cert B ν + b m := by gcongr
      _ = _ := by push_cast; ring
  have := Play.by_critic (η := 3 * α + ε + κ) (s := s) (goes_play hw h) (by simpa using h1) (N := N) (fun m _ => by rw [states_least hG]; exact ne_top_of_le_ne_top t (full_blank (w m) 0).1) hs (V := (3 + ε) * full B N (blank π s₀)) fun m hm => by
    refine (high m hm).trans ?_
    rw [add_mul]
    refine add_le_add (critic_blank (w m) hm) (mul_le_mul_right ((full_blank (w m) 0).1.trans ((cert_full _).trans (full_up _ hN))) _)
  simp only [ENNReal.coe_zero, add_zero, mul_zero, one_mul] at this
  refine this.trans (le_of_eq ?_)
  congr 1; ring
end Life

section More
universe v
variable {W U : Type*} {O S : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S]
variable {B : Body W U O}

/-- No agent on states does better than the best with the whole record. -/
lemma full_loses (μ : Measure (W × S)) [IsProbabilityMeasure μ] (act : ℕ → Rule S U) (wr : ℕ → Rule (S × O) S) (N : ℕ) : full B N μ ≤ loses B μ act wr N := by
  have key : ∀ n m, full B n (lived B μ act wr m) ≤ ∑ j ∈ range n, lacks B (lived B μ act wr (m + j)) (act (m + j)) := fun n => by
    induction n with
    | zero => intro m; simp [full]
    | succ n ih =>
      intro m
      rw [sum_range_succ', add_zero]
      refine ((iInf_le (fun u => lacks B (lived B μ act wr m) u + full B n (told B (lived B μ act wr m) u)) (act m)).trans (add_le_add le_rfl ((full_left n _ (wr m)).trans ((ih (m + 1)).trans (le_of_eq (sum_congr rfl fun j _ => ?_)))))).trans (add_comm _ _).le
      rw [show m + 1 + j = m + (j + 1) by ring]
  have := key N 0
  simpa [loses, lived] using this
end More

/-! ## An example: two bits that tell nothing one by one -/

/-- What an episode loses: a look at either bit loses one, a guess whether the two differ loses one if it is wrong. -/
def miss (x : (Bool × Bool) × (Bool × Bool)) : ℕ := if x.2.1 then 1 else if x.2.2 = xor x.1.1 x.1.2 then 0 else 1

/-- What an episode shows: the bit looked at. A guess shows nothing. -/
def shown (x : (Bool × Bool) × (Bool × Bool)) : Bool := if x.2.1 then (if x.2.2 then x.1.2 else x.1.1) else false

/-- **The body**: the world is two bits. The way `(true, i)` looks at bit `i`, the way `(false, b)` guesses `b` for whether they differ. -/
noncomputable def pair : Body (Bool × Bool) (Bool × Bool) Bool where
  lack x := miss x
  meas := Measurable.of_discrete
  see := Kernel.deterministic shown Measurable.of_discrete
  one := inferInstance

/-- Any two bits alike. -/
noncomputable def fair : Measure (Bool × Bool) := (4 : ℝ≥0∞)⁻¹ • (Measure.dirac (true, true) + Measure.dirac (true, false) + Measure.dirac (false, true) + Measure.dirac (false, false))

lemma lint_fair (F : Bool × Bool → ℝ≥0∞) : ∫⁻ w, F w ∂fair = 4⁻¹ * (F (true, true) + F (true, false) + F (false, true) + F (false, false)) := by
  rw [fair]; simp only [lintegral_smul_measure, lintegral_add_measure, lintegral_dirac, smul_eq_mul]

lemma four : (4 : ℝ≥0∞)⁻¹ * 4 = 1 := ENNReal.inv_mul_cancel (by norm_num) (by norm_num)

instance : IsProbabilityMeasure fair := ⟨by
  have := lint_fair fun _ => 1
  rw [lintegral_one] at this
  rw [this, show (1 : ℝ≥0∞) + 1 + 1 + 1 = 4 by norm_num, four]⟩

lemma half {a b c d : ℕ} (h : 2 ≤ a + b + c + d) : (2 : ℝ≥0∞)⁻¹ ≤ 4⁻¹ * ((a : ℝ≥0∞) + b + c + d) := by
  have h' : (2 : ℝ≥0∞) ≤ (a : ℝ≥0∞) + b + c + d := by exact_mod_cast h
  refine le_trans (le_of_eq ?_) (mul_le_mul_right h' _)
  rw [show (4 : ℝ≥0∞) = 2 * 2 by norm_num, ENNReal.mul_inv (by simp) (by simp), mul_assoc, ENNReal.inv_mul_cancel (by simp) (by simp), mul_one]

section Pair
variable {S : Type} [MeasurableSpace S]

instance (s : S) : IsProbabilityMeasure (blank fair s) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance

/-- Blank, an episode loses a half at the least … -/
lemma blank_half (s : S) : 2⁻¹ ≤ cert pair (blank fair s) := le_iInf fun u => by
  have m1 : Measurable fun x : (Bool × Bool) × S => pair.lack (x.1, u.1 x.2) := pair.meas.comp (way_meas u)
  rw [lacks, blank, lintegral_map m1 (by fun_prop), lint_fair]
  have key : ∀ x, 2 ≤ miss ((true, true), x) + miss ((true, false), x) + miss ((false, true), x) + miss ((false, false), x) := by decide
  exact half (key (u.1 s))

lemma blank_is (s : S) : cert pair (blank fair s) = 2⁻¹ := le_antisymm (by
  refine (iInf_le _ ⟨fun _ => (false, true), measurable_const⟩).trans (le_of_eq ?_)
  have m1 : Measurable fun x : (Bool × Bool) × S => pair.lack (x.1, (false, true)) := pair.meas.comp (by fun_prop)
  rw [lacks, blank, lintegral_map m1 (by fun_prop), lint_fair]
  simp only [pair, miss]
  norm_num
  rw [show (4 : ℝ≥0∞) = 2 * 2 by norm_num, ENNReal.mul_inv (by simp) (by simp), mul_assoc, ENNReal.inv_mul_cancel (by simp) (by simp), mul_one]) (blank_half s)

lemma told_half (s : S) (u : Rule S (Bool × Bool)) : 2⁻¹ ≤ cert pair (told pair (blank fair s) u) := le_iInf fun v => by
  have m1 : Measurable fun x : (Bool × Bool) × (S × Bool) => pair.lack (x.1, v.1 x.2) := pair.meas.comp (way_meas v)
  have e : ∀ x : (Bool × Bool) × S, ∫⁻ o, pair.lack (x.1, v.1 (x.2, o)) ∂pair.see (x.1, u.1 x.2) = pair.lack (x.1, v.1 (x.2, shown (x.1, u.1 x.2))) := fun x => by
    change ∫⁻ o, _ ∂(Kernel.deterministic shown Measurable.of_discrete (x.1, u.1 x.2)) = _
    rw [Kernel.deterministic_apply, lintegral_dirac]
  have m2 : Measurable fun x : (Bool × Bool) × S => pair.lack (x.1, v.1 (x.2, shown (x.1, u.1 x.2))) := by
    have h1 : Measurable shown := Measurable.of_discrete
    exact pair.meas.comp (measurable_fst.prodMk (v.2.comp (measurable_snd.prodMk (h1.comp (way_meas u)))))
  rw [lacks, lint_told _ _ m1]
  simp only [e]
  rw [blank, lintegral_map m2 (by fun_prop), lint_fair]
  have key : ∀ (x : Bool × Bool) (a b : Bool × Bool), 2 ≤ miss ((true, true), if shown ((true, true), x) then a else b) + miss ((true, false), if shown ((true, false), x) then a else b) + miss ((false, true), if shown ((false, true), x) then a else b) + miss ((false, false), if shown ((false, false), x) then a else b) := by decide
  have e2 : ∀ o : Bool, v.1 (s, o) = if o then v.1 (s, true) else v.1 (s, false) := fun o => by cases o <;> rfl
  refine half ?_
  rw [e2 (shown ((true, true), _)), e2 (shown ((true, false), _)), e2 (shown ((false, true), _)), e2 (shown ((false, false), _))]
  exact key _ _ _

/-- … **and just as much after any one episode, with all it showed.** -/
theorem looks_vain (s : S) (u : Rule S (Bool × Bool)) : cert pair (blank fair s) = 2⁻¹ ∧ cert pair (told pair (blank fair s) u) = 2⁻¹ :=
  ⟨blank_is s, le_antisymm ((kept_cert _ u).trans (blank_is s).le) (told_half s u)⟩

/-- The world, and a state that is some way of the two bits. -/
noncomputable def holding (f : Bool × Bool → Bool) : Measure ((Bool × Bool) × Bool) := fair.map fun w => (w, f w)
instance (f : Bool × Bool → Bool) : IsProbabilityMeasure (holding f) := (Measure.isProbabilityMeasure_map_iff (Measurable.of_discrete.aemeasurable)).2 inferInstance

lemma holds_next (f : Bool × Bool → Bool) (u : Rule Bool (Bool × Bool)) (g : Rule (Bool × Bool) Bool) : left (told pair (holding f) u) g = holding fun w => g.1 (f w, shown (w, u.1 (f w))) := by
  refine Measure.ext_of_lintegral _ fun F hF => ?_
  rw [lint_left _ _ hF, lint_told _ _ Measurable.of_discrete, holding, holding, lintegral_map Measurable.of_discrete Measurable.of_discrete, lintegral_map hF Measurable.of_discrete]
  refine lintegral_congr fun w => ?_
  change ∫⁻ o, _ ∂(Kernel.deterministic shown Measurable.of_discrete (w, u.1 (f w))) = _
  rw [Kernel.deterministic_apply, lintegral_dirac]

lemma holds_lacks (f : Bool × Bool → Bool) (u : Rule Bool (Bool × Bool)) : lacks pair (holding f) u = 4⁻¹ * ((miss ((true, true), u.1 (f (true, true))) : ℝ≥0∞) + miss ((true, false), u.1 (f (true, false))) + miss ((false, true), u.1 (f (false, true))) + miss ((false, false), u.1 (f (false, false)))) := by
  rw [lacks, holding, lintegral_map Measurable.of_discrete Measurable.of_discrete, lint_fair]; rfl

def bitAct (m : ℕ) : Rule Bool (Bool × Bool) := ⟨fun s => if m = 0 then (true, false) else if m = 1 then (true, true) else (false, s), Measurable.of_discrete⟩
def bitWr (m : ℕ) : Rule (Bool × Bool) Bool := ⟨fun x => if m = 0 then x.2 else if m = 1 then xor x.1 x.2 else x.1, Measurable.of_discrete⟩

lemma bit_lived : ∀ m, lived pair (blank fair false) bitAct bitWr (m + 2) = holding fun w => xor w.1 w.2
  | 0 => by
    have h0 : blank fair false = holding fun _ => false := rfl
    rw [lived, lived, lived, h0, holds_next, holds_next]
    congr 1
  | m + 1 => by
    rw [lived, bit_lived m, holds_next]
    congr 1

/-- **One bit of memory is enough**: it holds the one bit seen, then whether the two differ. -/
theorem bit_two (N : ℕ) : loses pair (blank fair false) bitAct bitWr N ≤ 2 := by
  have h0 : lacks pair (lived pair (blank fair false) bitAct bitWr 0) (bitAct 0) = 1 := by
    have h0 : blank fair false = holding fun _ => false := rfl
    rw [lived, h0, holds_lacks]
    simp only [bitAct, miss, ite_true, Nat.cast_one]
    rw [show (1 : ℝ≥0∞) + 1 + 1 + 1 = 4 by norm_num, four]
  have h1 : lacks pair (lived pair (blank fair false) bitAct bitWr 1) (bitAct 1) = 1 := by
    have h0 : blank fair false = holding fun _ => false := rfl
    rw [lived, lived, h0, holds_next, holds_lacks]
    simp only [bitAct, miss, ite_true, one_ne_zero, ite_false, Nat.cast_one]
    rw [show (1 : ℝ≥0∞) + 1 + 1 + 1 = 4 by norm_num, four]
  have h2 : ∀ m, lacks pair (lived pair (blank fair false) bitAct bitWr (m + 2)) (bitAct (m + 2)) = 0 := fun m => by
    rw [bit_lived, holds_lacks]; simp [bitAct, miss]
  have up : loses pair (blank fair false) bitAct bitWr N ≤ loses pair (blank fair false) bitAct bitWr (N + 2) := sum_le_sum_of_subset (range_mono (by omega))
  refine up.trans (le_of_eq ?_)
  rw [loses, sum_range_succ', sum_range_succ', h0]
  simp only [h2, zero_add, h1, sum_const_zero]; norm_num

lemma pair_full (N : ℕ) (s : S) : full pair N (blank fair s) ≤ 2 := by
  let c : Rule S Bool := ⟨fun _ => false, measurable_const⟩
  have : left (blank fair s) c = blank fair false := by
    rw [left, blank, Measure.map_map (left_meas c) (by fun_prop)]; rfl
  exact (full_left N _ c).trans (this ▸ (full_loses _ _ _ N).trans (bit_two N))

/-- **To forget here never costs more than six**, however many episodes were done and whatever was known, though what isn't known rises to a half and would have been priced `(m + 1) / 2`: it can be looked up again. -/
theorem forget_cheap (m : ℕ) (ν : Measure ((Bool × Bool) × S)) [IsProbabilityMeasure ν] (h : ν.map Prod.fst = fair) (s : S) : critic pair m ν ≤ 6 ∧ (m + 1 : ℕ) * (2 : ℝ≥0∞)⁻¹ ≤ (m + 1 : ℕ) * cert pair (blank fair s) :=
  ⟨(critic_blank (s₀ := s) h (Nat.lt_succ_self m)).trans ((mul_le_mul_right (pair_full _ s) _).trans (by norm_num)), mul_le_mul_right (blank_half s) _⟩

lemma one_state (ν : Measure ((Bool × Bool) × Unit)) (h : ν.map Prod.fst = fair) : ν = blank fair () := by
  rw [← forget_all h (), left]
  conv_lhs => rw [← Measure.map_id (μ := ν)]
  rfl

/-- **With one state only, every agent loses half an episode in each**, … -/
theorem unit_fails (act : ℕ → Rule Unit (Bool × Bool)) (wr : ℕ → Rule (Unit × Bool) Unit) (N : ℕ) : N * (2 : ℝ≥0∞)⁻¹ ≤ loses pair (blank fair ()) act wr N := by
  rw [loses, ← nsmul_eq_mul, ← card_range N, ← sum_const, card_range]
  refine sum_le_sum fun m _ => ?_
  rw [one_state _ (lived_world (blank_fst fair ()) m)]
  exact (blank_half ()).trans (iInf_le _ _)

/-- … **so what it must give away is about that**, though by what isn't known (`looks_vain`) no write of it gives anything away. -/
theorem unit_gives {N : ℕ} (hN : 0 < N) : N * (2 : ℝ≥0∞)⁻¹ ≤ 6 * (1 + (2 : ℝ≥0) * logs N) + ∑ m ∈ range N, gives pair Set.univ m (blank fair ()) := by
  refine ENNReal.le_of_forall_pos_le_add fun δ hδ _ => ?_
  have : Nonempty (Rule Unit (Bool × Bool)) := ⟨⟨fun _ => (true, true), measurable_const⟩⟩
  have dp : 0 < δ / (2 * N) := by have : (0 : ℝ≥0) < N := by exact_mod_cast hN
                                  positivity
  obtain ⟨act, wr, h⟩ := agent_exists pair Set.univ (fun m ν _ => critic pair m ν) ⟨keep, trivial⟩ (z := fun _ => ((δ / (2 * N) : ℝ≥0) : ℝ≥0∞)) (fun _ => by exact_mod_cast dp) (blank fair ())
  refine (unit_fails act wr N).trans ((near_whole_gives (fun _ => by exact_mod_cast dp) h hN).trans ?_)
  have e : ∀ m, gives pair Set.univ m (lived pair (blank fair ()) act wr m) = gives pair Set.univ m (blank fair ()) := fun m => by
    have := one_state (lived pair (blank fair ()) act wr m) (lived_world (blank_fst fair ()) m)
    simp only [this]
  simp only [e]
  rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, ← add_assoc]
  refine add_le_add (add_le_add ?_ le_rfl) (le_of_eq ?_)
  · calc _ ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * 2 := mul_le_mul_right (pair_full N ()) _
      _ = _ := by ring
  · have : (N : ℝ≥0) * (2 * (δ / (2 * N))) = δ := by
      have : (0 : ℝ≥0) < N := by exact_mod_cast hN
      field_simp
    exact_mod_cast this

/-- **With one bit whoever goes by the equation for states loses of the order of a log.** -/
theorem bit_near {C : Says (Bool × Bool) Bool} (hC : Solves pair Set.univ C) {z : ℕ → ℝ≥0∞} (hz : ∀ m, 0 < z m) {act : ℕ → Rule Bool (Bool × Bool)} {wr : ℕ → Rule (Bool × Bool) Bool} (h : Goes pair Set.univ C z (blank fair false) act wr) (N : ℕ) :
    loses pair (blank fair false) act wr N ≤ 6 * (1 + (2 : ℝ≥0) * logs N) + ∑ m ∈ range N, (z m + z m) := by
  refine (near_states trivial (fun _ _ => trivial) hC hz h (act' := bitAct) (wr' := bitWr) (fun _ => trivial) N).trans (add_le_add ?_ le_rfl)
  calc _ ≤ (1 + (2 : ℝ≥0) * logs N) * (3 * 2) := by gcongr; exact bit_two N
    _ = _ := by ring
end Pair

/-! ## A memory that is large enough: where one ask settles it, to hold a way -/

section Settle
universe v
variable {W : Type*} {A H : Type v} [MeasurableSpace W] [MeasurableSpace A] [MeasurableSpace H]

/-- To ask, or to do `a`: what it loses, over `X` episodes where it is done and one where it is asked. -/
noncomputable def way (l : W × A → ℝ≥0∞) (X : ℝ≥0∞) (x : W × (Bool × A)) : ℝ≥0∞ := if x.2.1 then 1 else X * l (x.1, x.2.2)

def answer (f : W → A) (a₀ : A) (x : W × (Bool × A)) : A := if x.2.1 then f x.1 else a₀

variable {l : W × A → ℝ≥0∞} {f : W → A}

lemma lost_meas (hl : Measurable l) (X : ℝ≥0∞) : Measurable (way l X) :=
  Measurable.ite (measurable_fst.comp measurable_snd (measurableSet_singleton true)) measurable_const (by fun_prop)

lemma answer_meas (hf : Measurable f) (a₀ : A) : Measurable (answer f a₀) :=
  Measurable.ite (measurable_fst.comp measurable_snd (measurableSet_singleton true)) (by fun_prop) measurable_const

/-- **The body**: things to do, any number, `a` losing `l (w, a)` in the world `w`; and an ask that loses one and shows what is best to do, `f w`. Doing shows nothing. -/
noncomputable def settle (l : W × A → ℝ≥0∞) (hl : Measurable l) (f : W → A) (hf : Measurable f) (a₀ : A) : Body W (Bool × A) A where
  lack := way l 1
  meas := lost_meas hl 1
  see := Kernel.deterministic (answer f a₀) (answer_meas hf a₀)
  one := inferInstance

variable {hl : Measurable l} {hf : Measurable f} {a₀ : A}

lemma settle_see (x : W × (Bool × A)) {F : A → ℝ≥0∞} (hF : Measurable F) : ∫⁻ o, F o ∂(settle l hl f hf a₀).see x = F (answer f a₀ x) := by
  change ∫⁻ o, _ ∂(Kernel.deterministic (answer f a₀) (answer_meas hf a₀) x) = _
  rw [Kernel.deterministic_apply, lintegral_dirac' _ hF]

noncomputable def ways (l : W × A → ℝ≥0∞) (X : ℝ≥0∞) (ν : Measure (W × H)) (v : Rule H (Bool × A)) : ℝ≥0∞ := ∫⁻ x, way l X (x.1, v.1 x.2) ∂ν

/-- No plan does better than to ask or to do one thing for good, chosen by the record. -/
lemma ways_plan {X : ℝ≥0∞} (X1 : 1 ≤ X) (Xt : X ≠ ⊤) (n : ℕ) : ∀ {H : Type v} [MeasurableSpace H] (ν : Measure (W × H)) [h : IsProbabilityMeasure ν],
    ⨅ v, ways l X ν v ≤ (whole (settle l hl f hf a₀)).plan n X ⟨H, inferInstance, ν, h⟩ := by
  induction n with
  | zero =>
    intro H _ ν _
    change _ ≤ X * ⨅ u, lacks (settle l hl f hf a₀) ν u
    rw [ENNReal.mul_iInf_of_ne (zero_lt_one.trans_le X1).ne' Xt]
    refine iInf_mono fun v => ?_
    rw [lacks, ← lintegral_const_mul' _ _ Xt]
    refine lintegral_mono fun x => ?_
    simp only [settle, way]
    split_ifs <;> simp [X1]
  | succ n ih =>
    intro H _ ν h
    refine le_iInf fun u => ?_
    refine le_trans ?_ (add_le_add (le_refl (lacks (settle l hl f hf a₀) ν u)) (ih (told (settle l hl f hf a₀) ν u)))
    rw [ENNReal.add_iInf]
    refine le_iInf fun v => ?_
    have m0 : Measurable fun h : H => v.1 (h, a₀) := v.2.comp (by fun_prop)
    have mu := u.2
    let r : Rule H (Bool × A) := ⟨fun h => if (u.1 h).1 = true then (true, a₀) else v.1 (h, a₀), Measurable.ite (mu.fst (measurableSet_singleton true)) measurable_const m0⟩
    refine (iInf_le _ r).trans ?_
    have m1 : Measurable fun x : W × (H × A) => way l X (x.1, v.1 x.2) := (lost_meas hl X).comp (measurable_fst.prodMk (v.2.comp measurable_snd))
    have m2 : Measurable fun x : W × H => (settle l hl f hf a₀).lack (x.1, u.1 x.2) := (settle l hl f hf a₀).meas.comp (way_meas u)
    rw [ways, ways, lint_told ν u m1, lacks, ← lintegral_add_left m2]
    refine lintegral_mono fun x => ?_
    rw [settle_see _ (F := fun o => way l X (x.1, v.1 (x.2, o))) (m1.comp (f := fun o => (x.1, (x.2, o))) (by fun_prop))]
    simp only [r]
    split_ifs with k
    · simp only [settle, way, k, ite_true]; exact le_self_add
    · simp only [answer, k]; exact le_add_self

/-- **A state that is a way to do is large enough**, at every law of world and state: `η = 0`, `r = 2`. It holds what it would do, and nothing of how sure that is. -/
theorem way_enough (hb : ∀ w, l (w, f w) = 0) (π : Measure W) : Enough (S := A) (settle l hl f hf a₀) Set.univ 0 2 π := fun m ν i _ => by
  set B := settle l hl f hf a₀ with hB
  refine tsub_le_iff_right.2 ?_
  have ct : 1 + ((2 : ℝ≥0) : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≠ ⊤ := by have := part_le m; finiteness
  have low : ⨅ v, ways l (m + 1 : ℕ) ν v ≤ critic B m ν := le_iInf fun n => by
    refine le_trans (iInf_mono fun v => lintegral_mono fun x => ?_) (ways_plan (hl := hl) (hf := hf) (a₀ := a₀) (X := (m + 1 + n : ℕ)) (by exact_mod_cast (by omega : 1 ≤ m + 1 + n)) (ENNReal.natCast_ne_top _) n ν)
    simp only [way]
    split_ifs
    · exact le_rfl
    · exact mul_le_mul_left (by exact_mod_cast (by omega : m + 1 ≤ m + 1 + n)) _
  have up : ⨅ x : Rule A (Bool × A) × (Set.univ : Set (Rule (A × A) A)), lacks B ν x.1 + critic B (m + 1) (left (told B ν x.1) x.2.1) ≤ (1 + ((2 : ℝ≥0) : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * ⨅ v, ways l (m + 1 : ℕ) ν v := by
    rw [ENNReal.mul_iInf_of_ne (by simp) ct]
    refine le_iInf fun v => ?_
    have mv := v.2
    let g : Rule (A × A) A := ⟨fun x => if (v.1 x.1).1 = true then x.2 else (v.1 x.1).2, Measurable.ite ((mv.comp measurable_fst).fst (measurableSet_singleton true)) measurable_snd (mv.comp measurable_fst).snd⟩
    let doit : Rule A (Bool × A) := ⟨fun a => (false, a), by fun_prop⟩
    refine (iInf_le _ (v, ⟨g, trivial⟩)).trans ?_
    have m3 : Measurable fun x : W × A => B.lack (x.1, doit.1 x.2) := B.meas.comp (way_meas doit)
    have m4 : Measurable fun x : W × (A × A) => B.lack (x.1, doit.1 (g.1 x.2)) := m3.comp (left_meas g)
    have m2 : Measurable fun x : W × A => B.lack (x.1, v.1 x.2) := B.meas.comp (way_meas v)
    have c1 : critic B (m + 1) (left (told B ν v) g) ≤ (m + 1 + 1 : ℕ) * ∫⁻ x, B.lack (x.1, doit.1 (g.1 (x.2, answer f a₀ (x.1, v.1 x.2)))) ∂ν := by
      refine ((critic_eq _ _).trans_le (min_le_left _ _)).trans (mul_le_mul_right ((iInf_le _ doit).trans (le_of_eq ?_)) _)
      rw [lacks, lint_left _ _ m3, lint_told ν v m4]
      exact lintegral_congr fun x => settle_see _ (F := fun o => B.lack (x.1, doit.1 (g.1 (x.2, o)))) (m4.comp (f := fun o => (x.1, (x.2, o))) (by fun_prop))
    refine (add_le_add le_rfl c1).trans ?_
    rw [lacks, ways, ← lintegral_const_mul' _ _ (ENNReal.natCast_ne_top _), ← lintegral_add_left m2, ← lintegral_const_mul' _ _ ct]
    refine lintegral_mono fun x => ?_
    simp only [hB, settle, way, doit, g, answer]
    by_cases k : (v.1 x.2).1 = true
    · simp [k, hb]
    · simp only [k, ite_false, Bool.false_eq_true, one_mul]
      rw [part_mul]
      refine le_of_eq ?_
      push_cast; ring
  calc _ ≤ (1 + ((2 : ℝ≥0) : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * critic B m ν := up.trans (mul_le_mul_right low _)
    _ = ((2 : ℝ≥0) : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * critic B m ν + critic B m ν := by ring
    _ ≤ _ := by
        rw [ENNReal.coe_zero, zero_mul, zero_add]; gcongr; exact critic_ways m ν

/-- So the agent whose whole state is a way to do is within a log of any agent with the whole record. -/
theorem way_near (hb : ∀ w, l (w, f w) = 0) {π : Measure W} {s₀ : A} [IsProbabilityMeasure (blank π s₀)] {C : Says W A} (hC : Solves (settle l hl f hf a₀) Set.univ C) {z : ℕ → ℝ≥0∞} (hz : ∀ m, 0 < z m)
    {act : ℕ → Rule A (Bool × A)} {wr : ℕ → Rule (A × A) A} (h : Goes (settle l hl f hf a₀) Set.univ C z (blank π s₀) act wr) {N : ℕ} (hN : 0 < N) :
    loses (settle l hl f hf a₀) (blank π s₀) act wr N ≤ (1 + (2 : ℝ≥0) * logs N) * (9 * ENNReal.ofReal (Real.exp 4)) * full (settle l hl f hf a₀) N (blank π s₀) + ∑ m ∈ range N, 2 * z m := by
  have := enough (s := 1) (way_enough hb π) (by simp) one_pos trivial hC hz h hN
  rw [ENNReal.coe_one, inv_one, one_mul] at this
  convert this using 6
  push_cast; norm_num
end Settle
end OneEquation
end Bamdp

#print axioms Bamdp.OneEquation.one_number
#print axioms Bamdp.OneEquation.one_number_log
#print axioms Bamdp.OneEquation.Play.own_solves
#print axioms Bamdp.OneEquation.Play.best_le
#print axioms Bamdp.OneEquation.Play.le_best
#print axioms Bamdp.OneEquation.Play.solves_sound
#print axioms Bamdp.OneEquation.Play.by_critic
#print axioms Bamdp.OneEquation.Play.near_same
#print axioms Bamdp.OneEquation.Play.solves_short
#print axioms Bamdp.OneEquation.critic_eq
#print axioms Bamdp.OneEquation.critic_full
#print axioms Bamdp.OneEquation.critic_left
#print axioms Bamdp.OneEquation.gives_le
#print axioms Bamdp.OneEquation.always
#print axioms Bamdp.OneEquation.all_pay
#print axioms Bamdp.OneEquation.all_give
#print axioms Bamdp.OneEquation.solution
#print axioms Bamdp.OneEquation.agent_exists
#print axioms Bamdp.OneEquation.near_states
#print axioms Bamdp.OneEquation.near_whole
#print axioms Bamdp.OneEquation.near_whole_gives
#print axioms Bamdp.OneEquation.no_less
#print axioms Bamdp.OneEquation.near_whole_sum
#print axioms Bamdp.OneEquation.near_whole_root
#print axioms Bamdp.OneEquation.enough
#print axioms Bamdp.OneEquation.both
#print axioms Bamdp.OneEquation.looks_vain
#print axioms Bamdp.OneEquation.bit_two
#print axioms Bamdp.OneEquation.forget_cheap
#print axioms Bamdp.OneEquation.unit_fails
#print axioms Bamdp.OneEquation.unit_gives
#print axioms Bamdp.OneEquation.bit_near
#print axioms Bamdp.OneEquation.way_enough
#print axioms Bamdp.OneEquation.way_near
