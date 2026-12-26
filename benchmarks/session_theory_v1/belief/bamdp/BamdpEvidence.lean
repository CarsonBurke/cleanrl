import BamdpShares

/-!
# What a dud costs when every practice gives evidence

Skills are of two kinds, good and dud, with any laws of their courses. What a practice shows (progress, pay, anything) has another law for a good skill than for a dud. The belief is a law of the kinds of all skills together (`drawn m ν`), so an unknown share may be learned on the way; the rule is least price under it (`Keeps`, `news`).
One skill is steady and loses `a`; a dud loses at least `d > a` in every practice. All losses are counted in a true world with fixed kinds `b`, not in a mean over worlds.

* `asks`: a skill priced at `a` or less, whose saved state is worse than `a`, must promise: the mean loss of the next practice is at most `a` plus what its best state saves against `a` in the life after it.
* `let_go`: so a dud is dropped once the likelihood ratio against it is above `limit` = `a (N + 1) o / (d - a)`, with `o` the best odds of the skill. In chances: a practised skill is believed good with chance about `(d - a) / (a N)` at least. The rule may thus go on far below `e L / (a N)`, since a price counts that one may stop early.
* `tell`: a plan that stops when the log of the ratio passes `log C` makes in the mean at most `(log C + u) / v` practices of a dud. `Tells`: whatever was seen, one more practice adds in the mean `v` or more to the log of the ratio, if no practice counts for more than `u`. No independence and no equal steps are asked. The overshoot is the `u`.
* `mistaken`: such a plan ever drops a good skill with chance at most `1 / C`.
* `told_apart`: the loss of least price is at most the sum over duds of `min (L i) (B (log limit + u i) / v i)`, over good skills of `L i`, and for giving a good one up by mistake `exp (T i / N) (L i + tell C / lo i) + a N / C`, for any `C` (it is not in the rule). `lo` is the least odds of the skill; with a uniform share among `n` skills `1 / lo = n` (`evens_odds`).
* `dropped_belief`: under the belief, an episode is lived by the steady skill while skill `j` would save `g` with chance at most `exp (T / N) L / (g N)`. That is the chance of both. Given that the skill is good it is larger by one over its chance. `dropped_true` is the like in a true world, with the odds and `1 / C`.
* `must_pay`, `no_better`: for any agent. If it loses at most `R` in the world without a good skill and in each world with one, where a good skill saves `g` after `n` practices, then `R ≥ (d - a) ∑ j, min (n j / 2) ((log (g N / (2 R)) / 2 - 1 / e) / J j)`, with `J` the most evidence a practice gives in the mean (`Hides`).
* `coins`, `coins_must`: a case with no hypothesis left. Practices toss a coin, `p` for a good skill and `q` for a dud; `v = J = nats q p`, the information in a toss.

What each excludes. `told_apart`: that a dud is paid for in full where practices tell, that this grows faster than the log of the life, and that the unknown share multiplies it (it enters in the log). `no_better`: an agent that pays less than order `1 / J` for each dud and loses little in every world.
The two agree up to constants, but for what is in the log: `N K` above, `N / R` with `R` of order `K / J` below. So the log is needed only as far as good skills must be missed seldom; to miss one with chance below .2, say, `must_pay` asks only for order `1 / J` for each dud and no log of the life. For few skills and much evidence what is left to gain is `J`.

## Is there a plainer rule?
Yes: practise skill after skill, drop each when the log of its likelihood ratio passes `log (a N)`, stop at the first that comes good. By `tell` and `mistaken` it loses about `min (L i) (B (log (a N) + u) / v)` for a dud and `L i + 1` for a good skill, by hand, which is a better bound than `told_apart`. It needs the same two laws as the belief, and the level set by hand; `let_go` is where the belief finds it.

## Computed (`benchmarks/bamdp_reference_v1/evidence.py`, jobs 47358 and 47369, 600 simulated lives each, forecasts written first)
`K` = 34 with one good skill, `a` = .5, uniform share, signals from two normal laws, `I` nats a practice. Loss of least price for `I` = 0, .1, .3, 1, 3:
* `N` = 500, `L` = 20: 315, 220, 144, 71, 47; `L` = 50: 400, 266, 176, 102, 77. Never trying loses 250. Searching pays from `I` of about .05 and .12.
* `N` = 1,000: `L` = 20: 330, 234, 151, 76, 46; `L` = 50: 699, 331, 198, 108, 79. Never trying loses 500.
* The plain rule with the best of five levels: at most 1.3 times that.
* `told_apart` says 1261, 1096, 698, 337 for `N` = 500, `L` = 20 and `I` = .1 to 3: true, and more than there is to lose. `no_better` says 38, 25, 13, 6.
* A dud in a world without a good skill gets 8.5, 5.7, 3.0, 1.6 practices for `I` = .1 to 3 (`L` = 20, `N` = 500). When the last is dropped the believed chance is .040, .020, .010, .005, .003 for `I` = 0 to 3. The two bounds are .083 (`dropped_belief`) and .002 (`let_go`): it falls from the first towards the second as evidence grows.

## Limits
Signals are countable (finitely many in the lower bounds), losses in `[0, B]`, and `Hides` stops before the practice at which a good skill comes good, since that shows it for certain. The belief's two laws are taken to be the true ones: if real duds give less evidence than the belief thinks, nothing here holds. A dud loses more than `a` in every practice.
`1 / lo` in front of the cost of telling makes the bound weak at a known size; the numbers show no such cost, and whether it can go is open. Practice of one skill that improves another is not covered. No claim that anything here is new.
-/

open MeasureTheory
open scoped BigOperators
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false

namespace Bamdp
namespace Practice
namespace Evidence
open Finset Price CommonLaw Grain Shares

/-! ### One skill -/

section One
variable {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] {B : ℝ}

/-- 1 while a plan that goes on where `go` holds has not stopped in its first `k` practices, else 0. -/
noncomputable def on (S : Skill E O B) (go : List O → Prop) (e : E) (k : ℕ) : ℝ := ∏ j ∈ range k, if go (shown S e j) then 1 else 0

/-- `go` held at every history before `h`. -/
def gone (go : List O → Prop) : List O → Prop
  | [] => True
  | _ :: h => go h ∧ gone go h

/-- What the plan loses on course `e`, from practice `n` on. -/
noncomputable def spend (S : Skill E O B) (go : List O → Prop) (T n : ℕ) (e : E) : ℝ := ∑ k ∈ Ico n T, S.loss k e * on S go e (k + 1)

variable {S : Skill E O B} {best : List O → ℝ} {T : ℕ} {L : ℝ} {go : List O → Prop}

lemma on_mem (e : E) (k : ℕ) : 0 ≤ on S go e k ∧ on S go e k ≤ 1 :=
  ⟨prod_nonneg fun _ _ => by split_ifs <;> norm_num, by
    rw [on, prod_ite_zero]; split_ifs <;> simp⟩

lemma on_anti (e : E) {k l : ℕ} (h : k ≤ l) : on S go e l ≤ on S go e k :=
  antitone_nat_of_succ_le (f := on S go e) (fun k => by
    rw [on, prod_range_succ]; exact mul_le_of_le_one_right (on_mem e k).1 (by split_ifs <;> norm_num)) h

lemma on_at {h : List O} {e : E} (he : e ∈ S.at_ h) : on S go e h.length = if gone go h then 1 else 0 := by
  induction h with
  | nil => simp [on, gone]
  | cons o h ih =>
    rw [List.length_cons, on, prod_range_succ, shown_at he.1]
    have := ih he.1
    rw [on] at this; rw [this, gone]
    by_cases h1 : go h <;> by_cases h2 : gone go h <;> simp [h1, h2]

lemma on_next {h : List O} {e : E} (he : e ∈ S.at_ h) : on S go e (h.length + 1) = if go h ∧ gone go h then 1 else 0 := by
  have : e ∈ S.at_ (S.out h.length e :: h) := ⟨he, rfl⟩
  have h2 := on_at (go := go) this
  rw [List.length_cons] at h2; rw [h2]; by_cases h3 : go h ∧ gone go h
  · rw [ite_eq_left h3, ite_eq_left (show gone go (S.out h.length e :: h) from h3)]
  · rw [ite_eq_right h3, ite_eq_right (show ¬ gone go (S.out h.length e :: h) from h3)]

lemma on_off {h : List O} {e : E} (he : e ∈ S.at_ h) (hg : ¬ (go h ∧ gone go h)) {k : ℕ} (hk : h.length < k) : on S go e k = 0 :=
  le_antisymm ((on_anti e hk).trans (by rw [on_next he, ite_eq_right hg])) (on_mem e k).1

lemma all_on {e : E} {k : ℕ} (h : ∀ j < k, go (shown S e j)) : on S go e k = 1 := prod_eq_one fun j hj => ite_eq_left (h j (mem_range.1 hj))

variable [MeasurableSingletonClass O] [Countable O] {β : ℝ}

lemma on_nice (k : ℕ) : Nice fun e => on S go e k :=
  ⟨Finset.measurable_prod _ fun j _ => shown_meas (S := S) (fun h => if go h then (1 : ℝ) else 0) j, 1, fun e => by rw [abs_of_nonneg (on_mem e k).1]; exact (on_mem e k).2⟩

lemma nice_mul {f g : E → ℝ} (hf : Nice f) (hg : Nice g) : Nice fun e => f e * g e := by
  obtain ⟨C, hC⟩ := hf.2; obtain ⟨C', hC'⟩ := hg.2
  exact ⟨hf.1.mul hg.1, C * C', fun e => by rw [abs_mul]; exact mul_le_mul (hC e) (hC' e) (abs_nonneg _) ((abs_nonneg _).trans (hC e))⟩

lemma loss_nice (k : ℕ) : Nice (S.loss k) := ⟨S.loss_meas k, B, fun e => by rw [abs_of_nonneg (S.loss_nonneg k e)]; exact S.loss_le k e⟩

lemma spend_nice (n : ℕ) : Nice (spend S go T n) := Nice.sum fun _ _ => nice_mul (loss_nice _) (on_nice _)

lemma spend_nonneg (n : ℕ) (e : E) : 0 ≤ spend S go T n e := sum_nonneg fun k _ => mul_nonneg (S.loss_nonneg k e) (on_mem e _).1

lemma spend_le (hS : Course S best T L) (n : ℕ) (e : E) : spend S go T n e ≤ L :=
  (sum_le_sum fun k _ => mul_le_of_le_one_right (S.loss_nonneg k e) (on_mem e _).2).trans
    ((sum_le_sum_of_subset_of_nonneg (fun _ hk => mem_range.2 (mem_Ico.1 hk).2) fun k _ _ => S.loss_nonneg k e).trans (hS.cost e))

lemma spend_all (n : ℕ) (e : E) : spend S go T n e ≤ spend S go T 0 e :=
  sum_le_sum_of_subset_of_nonneg (fun _ hk => mem_Ico.2 ⟨Nat.zero_le _, (mem_Ico.1 hk).2⟩) fun k _ _ => mul_nonneg (S.loss_nonneg k e) (on_mem e _).1

/-- To compare two laws after `h`, compare them after each next outcome. -/
lemma split_two {μ μ' : Measure E} {f g : E → ℝ} (h : List O) (hf : IntegrableOn f (S.at_ h) μ) (hg : IntegrableOn g (S.at_ h) μ')
    (hle : ∀ o, ∫ e in S.at_ (o :: h), f e ∂μ ≤ ∫ e in S.at_ (o :: h), g e ∂μ') : ∫ e in S.at_ h, f e ∂μ ≤ ∫ e in S.at_ h, g e ∂μ' := by
  have h1 : (⋃ o, S.at_ (o :: h)) = S.at_ h := by ext e; simp [Skill.at_]
  have hd : Pairwise (Function.onFun Disjoint fun o => S.at_ (o :: h)) := fun o o' hne => Set.disjoint_left.2 fun e h2 h3 => hne (h2.2.symm.trans h3.2)
  rw [← h1] at hf hg ⊢
  exact hasSum_le hle (hasSum_integral_iUnion (fun o => Skill.at_meas _) hd hf) (hasSum_integral_iUnion (fun o => Skill.at_meas _) hd hg)

/-- Any plan bounds what is owed: go on where `go` holds, and stop for good elsewhere. -/
lemma plan_le (hS : Course S best T L) (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {x : ℝ} (hx : 0 ≤ x) (hxB : x ≤ B) (go : List O → Prop) (d : ℕ) (h : List O) (hd : h.length + d = T) :
    S.law.real (S.at_ h) * owe S β best d x h ≤ ∫ e in S.at_ h, (spend S go T h.length e - β ^ d / (1 - β) * (on S go e T * max 0 (x - Grain.low S best T e))) ∂S.law := by
  have hprob := S.prob
  have hb : 0 < 1 - β := by linarith
  have nM : Nice fun e => on S go e T * max 0 (x - Grain.low S best T e) := nice_mul (on_nice T) (low_nice hS hx)
  have nG : ∀ (m d : ℕ), Nice fun e => spend S go T m e - β ^ d / (1 - β) * (on S go e T * max 0 (x - Grain.low S best T e)) := fun m d => (spend_nice m).sub (nM.smul _)
  induction d generalizing h with
  | zero =>
    rw [← smul_eq_mul, ← setIntegral_const]
    refine setIntegral_mono_on (Nice.const _).int.integrableOn (nG _ _).int.integrableOn (Skill.at_meas _) fun e he => ?_
    have h3 : 1 / (1 - β) * (on S go e T * max 0 (x - Grain.low S best T e)) ≤ 1 / (1 - β) * max 0 (x - Grain.low S best T e) :=
      mul_le_mul_of_nonneg_left (mul_le_of_le_one_left (le_max_left _ _) (on_mem e T).2) (by positivity)
    rw [spend, show h.length = T by omega, Ico_self, sum_empty, owe, base, low_eq hS he (by omega), pow_zero]
    refine le_trans (le_of_eq ?_) (sub_le_sub_left h3 0)
    rcases le_total x (Grain.low S best T e) with h2 | h2
    · rw [max_eq_left (by linarith), min_eq_left (div_nonneg (by linarith) hb.le)]; ring
    · rw [max_eq_right (by linarith), min_eq_right (div_nonpos_of_nonpos_of_nonneg (by linarith) hb.le)]; ring
  | succ d ih =>
    by_cases hg : go h ∧ gone go h
    swap
    · have h2 : owe S β best (d + 1) x h ≤ 0 := (min_le_left _ _).trans (min_le_left _ _)
      refine (mul_nonpos_of_nonneg_of_nonpos measureReal_nonneg h2).trans (le_of_eq ?_)
      refine (setIntegral_eq_zero_of_forall_eq_zero fun e he => ?_).symm
      rw [spend, sum_eq_zero fun k hk => by rw [on_off he hg (Nat.lt_succ_of_le (mem_Ico.1 hk).1), mul_zero], on_off he hg (by omega)]; ring
    have hV := owe_plans (A := S) h0 h1 hB hS.mem
    have nO : Nice fun e => owe S β best d x (S.out h.length e :: h) :=
      ⟨(measurable_of_countable fun o => owe S β best d x (o :: h)).comp (S.out_meas _), B / (1 - β), fun e => (hV.good d).abs h1 hx hxB _⟩
    have step : ∫ e in S.at_ h, owe S β best d x (S.out h.length e :: h) ∂S.law ≤ ∫ e in S.at_ h, (spend S go T (h.length + 1) e - β ^ d / (1 - β) * (on S go e T * max 0 (x - Grain.low S best T e))) ∂S.law := by
      refine split_out nO (nG _ _) h fun o => ?_
      refine le_trans (le_of_eq ?_) (ih (o :: h) (by rw [List.length_cons]; omega))
      rw [← smul_eq_mul, ← setIntegral_const]
      exact setIntegral_congr_fun (Skill.at_meas _) fun e he => by rw [show S.out h.length e = o from he.2]
    have nL : Nice fun e => S.loss h.length e := loss_nice _
    calc S.law.real (S.at_ h) * owe S β best (d + 1) x h ≤ S.law.real (S.at_ h) * S.next β (owe S β best d x) x h := mul_le_mul_of_nonneg_left (min_le_right _ _) measureReal_nonneg
      _ = ∫ e in S.at_ h, (S.loss h.length e - x + β * owe S β best d x (S.out h.length e :: h)) ∂S.law := Skill.avg_mul _ _
      _ ≤ ∫ e in S.at_ h, (S.loss h.length e + β * owe S β best d x (S.out h.length e :: h)) ∂S.law :=
        integral_mono ((nL.sub (Nice.const x)).add (nO.smul β)).int.integrableOn (nL.add (nO.smul β)).int.integrableOn fun e => by dsimp only; linarith
      _ = ∫ e in S.at_ h, S.loss h.length e ∂S.law + β * ∫ e in S.at_ h, owe S β best d x (S.out h.length e :: h) ∂S.law := by
        rw [integral_add nL.int.integrableOn (nO.smul β).int.integrableOn, integral_const_mul]
      _ ≤ ∫ e in S.at_ h, S.loss h.length e ∂S.law + β * ∫ e in S.at_ h, (spend S go T (h.length + 1) e - β ^ d / (1 - β) * (on S go e T * max 0 (x - Grain.low S best T e))) ∂S.law := by gcongr
      _ = ∫ e in S.at_ h, (S.loss h.length e + β * (spend S go T (h.length + 1) e - β ^ d / (1 - β) * (on S go e T * max 0 (x - Grain.low S best T e)))) ∂S.law := by
        rw [integral_add nL.int.integrableOn ((nG _ _).smul β).int.integrableOn, integral_const_mul]
      _ ≤ _ := setIntegral_mono_on (nL.add ((nG _ _).smul β)).int.integrableOn (nG _ _).int.integrableOn (Skill.at_meas _) fun e he => by
        have h4 : spend S go T h.length e = S.loss h.length e + spend S go T (h.length + 1) e := by
          rw [spend, sum_eq_sum_Ico_succ_bot (by omega : h.length < T), on_next he, ite_eq_left hg, mul_one]; rfl
        have h2 : β * spend S go T (h.length + 1) e ≤ spend S go T (h.length + 1) e := mul_le_of_le_one_left (spend_nonneg _ e) h1.le
        rw [h4, pow_succ]
        have h3 : β * (β ^ d / (1 - β) * (on S go e T * max 0 (x - Grain.low S best T e))) = β ^ d * β / (1 - β) * (on S go e T * max 0 (x - Grain.low S best T e)) := by ring
        rw [mul_sub, h3]; linarith

/-- **What a price has ruled out, by any plan.** Up to its price, the mean of what the best state would save per episode, where the plan reaches it, is at most what the plan loses, spread over the episodes left. -/
theorem plan_hope (hS : Course S best T L) (h0 : 0 < β) (h1 : β < 1) (hB : 0 ≤ B) {x : ℝ} (hx : 0 ≤ x) {h : List O} (hxp : x ≤ keptPrice S β best h) (go : List O → Prop) :
    ∫ e in S.at_ h, on S go e T * max 0 (x - Grain.low S best T e) ∂S.law ≤ (1 - β) / β ^ T * ∫ e in S.at_ h, spend S go T 0 e ∂S.law := by
  have hprob := S.prob
  have hb : 0 < 1 - β := by linarith
  have hV := owe_plans (A := S) h0.le h1 hB hS.mem
  have hxb : x ≤ best h := hxp.trans (priceOf_mem h0.le h1 hB hS.mem hV h).2
  have hxB : x ≤ B := hxb.trans (hS.mem h).2
  have nM : Nice fun e => on S go e T * max 0 (x - Grain.low S best T e) := nice_mul (on_nice T) (low_nice hS hx)
  have hs : 0 ≤ ∫ e in S.at_ h, spend S go T 0 e ∂S.law := integral_nonneg fun e => spend_nonneg 0 e
  have h7 : 0 < β ^ T := pow_pos h0 T
  rcases le_or_gt T h.length with hT | hT
  · refine le_trans (le_of_eq (setIntegral_eq_zero_of_forall_eq_zero fun e he => ?_)) (mul_nonneg (by positivity) hs)
    rw [← low_eq hS he hT, max_eq_left (by linarith), mul_zero]
  · obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le hT.le
    have h2 : 0 ≤ owe S β best d x h := (saved_below h0.le h1 hB hS.mem hV hx hxp).ge.trans ((min_le_right _ _).trans (inf_le h0.le h1 hB hS.mem hV hx hxB h d))
    have h3 := (mul_nonneg measureReal_nonneg h2).trans (plan_le hS h0.le h1 hB hx hxB go d h hd.symm)
    rw [integral_sub (spend_nice _).int.integrableOn (nM.smul _).int.integrableOn, integral_const_mul] at h3
    have h4 : ∫ e in S.at_ h, spend S go T h.length e ∂S.law ≤ ∫ e in S.at_ h, spend S go T 0 e ∂S.law := integral_mono (spend_nice _).int.integrableOn (spend_nice _).int.integrableOn fun e => spend_all _ e
    set J := ∫ e in S.at_ h, on S go e T * max 0 (x - Grain.low S best T e) ∂S.law
    have hJ : 0 ≤ J := integral_nonneg fun e => mul_nonneg (on_mem e T).1 (le_max_left _ _)
    have h5 : β ^ T ≤ β ^ d := pow_le_pow_of_le_one h0.le h1.le (by omega)
    have h6 : β ^ T / (1 - β) * J ≤ ∫ e in S.at_ h, spend S go T 0 e ∂S.law := (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right h5 hb.le) hJ).trans (by linarith)
    calc J = (1 - β) / β ^ T * (β ^ T / (1 - β) * J) := by field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_left h6 (by positivity)

/-- A charge at which no plan saves anything is not above the price. -/
lemma le_kept (hS : Course S best T L) (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {x : ℝ} (hx : 0 ≤ x) (hxB : x ≤ B) {h : List O} (h2 : ∀ n, 0 ≤ owe S β best n x h) : x ≤ keptPrice S β best h :=
  le_csSup ⟨B, fun _ hx => hx.2.1⟩ ⟨hx, hxB, le_antisymm (saved_nonpos h0 h1 hB hS.mem (owe_plans h0 h1 hB hS.mem) _ _) (le_min (h2 0) (le_ciInf h2))⟩

/-- No plan is owed more than what the best state saves for ever. -/
lemma owe_ge (hS : Course S best T L) (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {x : ℝ} (hx : 0 ≤ x) (hxB : x ≤ B) (n : ℕ) (h : List O) :
    ∫ e in S.at_ h, -(1 / (1 - β)) * max 0 (x - Grain.low S best T e) ∂S.law ≤ S.law.real (S.at_ h) * owe S β best n x h := by
  have hprob := S.prob
  have hb : 0 < 1 - β := by linarith
  have nM : ∀ c : ℝ, Nice fun e => c * max 0 (x - Grain.low S best T e) := fun c => (low_nice hS hx).smul c
  have hbase : ∀ h : List O, ∫ e in S.at_ h, -(1 / (1 - β)) * max 0 (x - Grain.low S best T e) ∂S.law ≤ S.law.real (S.at_ h) * base β best x h := fun h => by
    rw [← smul_eq_mul, ← setIntegral_const]
    refine setIntegral_mono_on (nM _).int.integrableOn (Nice.const _).int.integrableOn (Skill.at_meas _) fun e he => ?_
    have h2 : Grain.low S best T e ≤ best h := hS.real h e he _ (Grain.low_mem hS e).2 fun k => low_le hS k e
    refine le_min ?_ ?_
    · exact mul_nonpos_of_nonpos_of_nonneg (by simp only [neg_nonpos]; positivity) (le_max_left _ _)
    · rw [le_div_iff₀ hb]
      have : -(1 / (1 - β)) * max 0 (x - Grain.low S best T e) * (1 - β) = - max 0 (x - Grain.low S best T e) := by field_simp
      rw [this]; linarith [le_max_right 0 (x - Grain.low S best T e)]
  induction n generalizing h with
  | zero => exact hbase h
  | succ n ih =>
    rw [owe, mul_min_of_nonneg _ _ measureReal_nonneg]
    refine le_min (hbase h) ?_
    have hV := owe_plans (A := S) h0 h1 hB hS.mem
    have nO : Nice fun e => owe S β best n x (S.out h.length e :: h) :=
      ⟨(measurable_of_countable fun o => owe S β best n x (o :: h)).comp (S.out_meas _), B / (1 - β), fun e => (hV.good n).abs h1 hx hxB _⟩
    have step : ∫ e in S.at_ h, -(1 / (1 - β)) * max 0 (x - Grain.low S best T e) ∂S.law ≤ ∫ e in S.at_ h, owe S β best n x (S.out h.length e :: h) ∂S.law := by
      refine split_out (nM _) nO h fun o => (ih (o :: h)).trans (le_of_eq ?_)
      rw [← smul_eq_mul, ← setIntegral_const]
      exact setIntegral_congr_fun (Skill.at_meas _) fun e he => by rw [show S.out h.length e = o from he.2]
    have nL : Nice fun e => S.loss h.length e - x := (loss_nice _).sub (Nice.const x)
    calc _ ≤ ∫ e in S.at_ h, (S.loss h.length e - x + β * (-(1 / (1 - β)) * max 0 (x - Grain.low S best T e))) ∂S.law := by
          refine integral_mono (nM _).int.integrableOn (nL.add ((nM _).smul β)).int.integrableOn fun e => ?_
          have h2 := le_max_right 0 (x - Grain.low S best T e)
          have h3 := low_le hS h.length e
          have h4 : β * (-(1 / (1 - β)) * max 0 (x - Grain.low S best T e)) = -(1 / (1 - β)) * max 0 (x - Grain.low S best T e) + max 0 (x - Grain.low S best T e) := by field_simp; ring
          dsimp only; rw [h4]; linarith
      _ = ∫ e in S.at_ h, (S.loss h.length e - x) ∂S.law + β * ∫ e in S.at_ h, -(1 / (1 - β)) * max 0 (x - Grain.low S best T e) ∂S.law := by
          rw [integral_add nL.int.integrableOn ((nM _).smul β).int.integrableOn, integral_const_mul]
      _ ≤ ∫ e in S.at_ h, (S.loss h.length e - x) ∂S.law + β * ∫ e in S.at_ h, owe S β best n x (S.out h.length e :: h) ∂S.law := by gcongr
      _ = ∫ e in S.at_ h, (S.loss h.length e - x + β * owe S β best n x (S.out h.length e :: h)) ∂S.law := by
          rw [integral_add nL.int.integrableOn (nO.smul β).int.integrableOn, integral_const_mul]
      _ = _ := (Skill.avg_mul _ _).symm

/-- **What a practice must promise.** If a skill whose saved state is worse than `a` is priced at `a` or less, the next practice loses in the mean no more than `a` and what the best state would save against `a` in the life after it. -/
theorem asks (hS : Course S best T L) (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {a : ℝ} (ha : 0 ≤ a) {h : List O} (hb : a < best h) (hp : keptPrice S β best h ≤ a) :
    ∫ e in S.at_ h, S.loss h.length e ∂S.law ≤ ∫ e in S.at_ h, (a + β / (1 - β) * max 0 (a - Grain.low S best T e)) ∂S.law := by
  have hprob := S.prob
  have hβ : 0 < 1 - β := by linarith
  have hV := owe_plans (A := S) h0 h1 hB hS.mem
  have haB : a ≤ B := hb.le.trans (hS.mem h).2
  have main : ∀ y, a < y → y ≤ best h → ∫ e in S.at_ h, S.loss h.length e ∂S.law ≤ ∫ e in S.at_ h, (y + β / (1 - β) * max 0 (y - Grain.low S best T e)) ∂S.law := fun y hy hyb => by
    have hy0 : 0 ≤ y := ha.trans hy.le
    have hyB : y ≤ B := hyb.trans (hS.mem h).2
    have hbase : base β best y h = 0 := min_eq_left (div_nonneg (by linarith) hβ.le)
    have h2 : ∃ n, owe S β best (n + 1) y h < 0 := by
      by_contra h3
      push Not at h3
      have h4 : ∀ n, 0 ≤ owe S β best n y h := fun n => by cases n with | zero => exact hbase.ge | succ n => exact h3 n
      exact absurd (le_kept hS h0 h1 hB hy0 hyB h4) (not_le.2 (hp.trans_lt hy))
    obtain ⟨n, hn⟩ := h2
    have h3 : S.next β (owe S β best n y) y h < 0 := by
      have h5 : min (base β best y h) (S.next β (owe S β best n y) y h) < 0 := hn
      rw [hbase] at h5; exact (min_lt_iff.1 h5).resolve_left (lt_irrefl _)
    have h4 := mul_nonpos_of_nonneg_of_nonpos (measureReal_nonneg (μ := S.law) (s := S.at_ h)) h3.le
    have h4' : ∫ e in S.at_ h, (S.loss h.length e - y + β * owe S β best n y (S.out h.length e :: h)) ∂S.law ≤ 0 := (Skill.avg_mul _ _).symm.trans_le h4
    have nO : Nice fun e => owe S β best n y (S.out h.length e :: h) :=
      ⟨(measurable_of_countable fun o => owe S β best n y (o :: h)).comp (S.out_meas _), B / (1 - β), fun e => (hV.good n).abs h1 hy0 hyB _⟩
    have nM : ∀ c : ℝ, Nice fun e => c * max 0 (y - Grain.low S best T e) := fun c => (low_nice hS hy0).smul c
    have step : ∫ e in S.at_ h, -(1 / (1 - β)) * max 0 (y - Grain.low S best T e) ∂S.law ≤ ∫ e in S.at_ h, owe S β best n y (S.out h.length e :: h) ∂S.law := by
      refine split_out (nM _) nO h fun o => (owe_ge hS h0 h1 hB hy0 hyB n (o :: h)).trans (le_of_eq ?_)
      rw [← smul_eq_mul, ← setIntegral_const]
      exact setIntegral_congr_fun (Skill.at_meas _) fun e he => by rw [show S.out h.length e = o from he.2]
    have nL : Nice fun e => S.loss h.length e := loss_nice _
    rw [integral_add (nL.sub (Nice.const y)).int.integrableOn (nO.smul β).int.integrableOn, integral_const_mul, integral_sub nL.int.integrableOn (Nice.const y).int.integrableOn] at h4'
    rw [integral_add (Nice.const y).int.integrableOn (nM _).int.integrableOn, integral_const_mul]
    rw [integral_const_mul] at step
    have h5 := mul_le_mul_of_nonneg_left step h0
    have h6 : β * (-(1 / (1 - β)) * ∫ e in S.at_ h, max 0 (y - Grain.low S best T e) ∂S.law) = -(β / (1 - β) * ∫ e in S.at_ h, max 0 (y - Grain.low S best T e) ∂S.law) := by ring
    linarith
  have hc : 0 ≤ β / (1 - β) := div_nonneg h0 hβ.le
  refine le_of_forall_pos_le_add fun ε hε => ?_
  have hD : 0 < 1 + β / (1 - β) := by linarith
  set δ := min (best h - a) (ε / (1 + β / (1 - β))) with hδ
  have hδ0 : 0 < δ := lt_min (by linarith) (by positivity)
  refine (main (a + δ) (by linarith) (by linarith [min_le_left (best h - a) (ε / (1 + β / (1 - β)))])).trans ?_
  have nR : ∀ y, 0 ≤ y → Nice fun e => y + β / (1 - β) * max 0 (y - Grain.low S best T e) := fun y hy => (Nice.const y).add ((low_nice hS hy).smul _)
  have h7 : δ * (1 + β / (1 - β)) ≤ ε := by have := min_le_right (best h - a) (ε / (1 + β / (1 - β))); rwa [← hδ, le_div_iff₀ hD] at this
  have h8 : ∫ e in S.at_ h, ((a + δ) + β / (1 - β) * max 0 (a + δ - Grain.low S best T e)) ∂S.law ≤ ∫ e in S.at_ h, ((a + β / (1 - β) * max 0 (a - Grain.low S best T e)) + ε) ∂S.law :=
    integral_mono (nR _ (by linarith)).int.integrableOn ((nR a ha).add (Nice.const ε)).int.integrableOn fun e => by
      have h9 : max 0 (a + δ - Grain.low S best T e) ≤ max 0 (a - Grain.low S best T e) + δ := max_le (by linarith [le_max_left 0 (a - Grain.low S best T e)]) (by linarith [le_max_right 0 (a - Grain.low S best T e)])
      have := mul_le_mul_of_nonneg_left h9 hc
      dsimp only; linarith
  refine h8.trans ?_
  rw [integral_add (nR a ha).int.integrableOn (Nice.const ε).int.integrableOn, setIntegral_const, smul_eq_mul]
  exact add_le_add le_rfl (mul_le_of_le_one_left hε.le measureReal_le_one)

/-! ### Evidence -/

/-- What the outcome `o` after `h` adds to the evidence for the law `D` against `G`: the log of the likelihood ratio, at most `m`. -/
noncomputable def gain (S : Skill E O B) (G D : Measure E) (m : ℝ) (o : O) (h : List O) : ℝ :=
  if G.real (S.at_ (o :: h)) = 0 then m else min m (Real.log (D.real (S.at_ (o :: h)) / G.real (S.at_ (o :: h))) - Real.log (D.real (S.at_ h) / G.real (S.at_ h)))

/-- **Evidence per practice.** Whatever a dud has shown so far, its next practice adds in the mean at least `v` to the evidence that it is one, where no single practice counts for more than `m`. -/
def Tells (S : Skill E O B) (G D : Measure E) (T : ℕ) (v m : ℝ) : Prop :=
  ∀ h : List O, h.length < T → 0 < G.real (S.at_ h) → 0 < D.real (S.at_ h) → v * D.real (S.at_ h) ≤ ∫ e in S.at_ h, gain S G D m (S.out h.length e) h ∂D

/-- The evidence for a dud is not above `log C`. -/
def fair (S : Skill E O B) (G D : Measure E) (C : ℝ) (h : List O) : Prop := D.real (S.at_ h) ≤ C * G.real (S.at_ h)

lemma at_le {D : Measure E} [IsFiniteMeasure D] (o : O) (h : List O) : D.real (S.at_ (o :: h)) ≤ D.real (S.at_ h) := measureReal_mono fun _ he => he.1

/-- **How long it takes to tell a dud.** A plan that stops once the evidence for a dud is above `log C` makes in the mean at most `(log C + m) / v` practices of a dud. The overshoot is the `m`. -/
theorem tell {G D : Measure E} [IsProbabilityMeasure G] [IsProbabilityMeasure D] {C v m : ℝ} (hC : 1 ≤ C) (hv : 0 < v) (hm : 0 ≤ m) (ht : Tells S G D T v m) :
    v * ∫ e, ∑ k ∈ range T, on S (fair S G D C) e (k + 1) ∂D ≤ Real.log C + m := by
  have hC0 : 0 < C := by linarith
  set go := fair S G D C with hgo
  have nS : ∀ n, Nice fun e => ∑ k ∈ Ico n T, on S go e (k + 1) := fun n => Nice.sum fun _ _ => on_nice _
  have hl : ∀ h : List O, go h → 0 < D.real (S.at_ h) → 0 < G.real (S.at_ h) ∧ Real.log (D.real (S.at_ h) / G.real (S.at_ h)) ≤ Real.log C := fun h hg hD => by
    have h2 : 0 < G.real (S.at_ h) := by
      rcases (measureReal_nonneg (μ := G) (s := S.at_ h)).eq_or_lt with h3 | h3
      · have : D.real (S.at_ h) ≤ C * G.real (S.at_ h) := hg
        rw [← h3, mul_zero] at this; linarith
      · exact h3
    exact ⟨h2, Real.log_le_log (by positivity) ((div_le_iff₀ h2).2 hg)⟩
  have zero : ∀ h : List O, ¬ (go h ∧ gone go h) → ∫ e in S.at_ h, ∑ k ∈ Ico h.length T, on S go e (k + 1) ∂D = 0 := fun h hg =>
    setIntegral_eq_zero_of_forall_eq_zero fun e he => sum_eq_zero fun k hk => on_off he hg (Nat.lt_succ_of_le (mem_Ico.1 hk).1)
  have main : ∀ d (h : List O), h.length + d = T → go h → 0 < D.real (S.at_ h) →
      v * ∫ e in S.at_ h, ∑ k ∈ Ico h.length T, on S go e (k + 1) ∂D ≤ D.real (S.at_ h) * (Real.log C + m - Real.log (D.real (S.at_ h) / G.real (S.at_ h))) := fun d => by
    induction d with
    | zero =>
      intro h hd hg hD
      rw [show h.length = T by omega, Ico_self]
      simp only [sum_empty, integral_zero, mul_zero]
      exact mul_nonneg hD.le (by linarith [(hl h hg hD).2])
    | succ d ih =>
      intro h hd hg hD
      obtain ⟨hG, hle⟩ := hl h hg hD
      by_cases hg' : gone go h
      swap
      · rw [zero h fun h2 => hg' h2.2, mul_zero]; exact mul_nonneg hD.le (by linarith)
      have hT := ht h (by omega) hG hD
      have hi : IntegrableOn (fun e => gain S G D m (S.out h.length e) h) (S.at_ h) D := by
        by_contra h2
        rw [integral_undef h2] at hT; linarith [mul_pos hv hD]
      set ℓ := Real.log (D.real (S.at_ h) / G.real (S.at_ h)) with hℓ
      have h1 : ∫ e in S.at_ h, ∑ k ∈ Ico h.length T, on S go e (k + 1) ∂D = D.real (S.at_ h) + ∫ e in S.at_ h, ∑ k ∈ Ico (h.length + 1) T, on S go e (k + 1) ∂D := by
        rw [setIntegral_congr_fun (Skill.at_meas _) (g := fun e => 1 + ∑ k ∈ Ico (h.length + 1) T, on S go e (k + 1)) fun e he => by
          dsimp only; rw [sum_eq_sum_Ico_succ_bot (by omega : h.length < T), on_next he, ite_eq_left ⟨hg, hg'⟩]]
        rw [integral_add (Nice.const 1).int.integrableOn (nS _).int.integrableOn, setIntegral_const, smul_eq_mul, mul_one]
      have h2 : ∫ e in S.at_ h, v * ∑ k ∈ Ico (h.length + 1) T, on S go e (k + 1) ∂D ≤ ∫ e in S.at_ h, (Real.log C + m - ℓ - gain S G D m (S.out h.length e) h) ∂D := by
        refine split_two h ((nS _).smul v).int.integrableOn ((Nice.const _).int.integrableOn.sub hi) fun o => ?_
        rw [integral_const_mul, setIntegral_congr_fun (Skill.at_meas _) (f := fun e => Real.log C + m - ℓ - gain S G D m (S.out h.length e) h) (g := fun _ => Real.log C + m - ℓ - gain S G D m o h) fun e he => by dsimp only; rw [show S.out h.length e = o from he.2], setIntegral_const, smul_eq_mul]
        rcases (measureReal_nonneg (μ := D) (s := S.at_ (o :: h))).eq_or_lt with h3 | h3
        · rw [← h3, zero_mul, setIntegral_measure_zero _ ((measureReal_eq_zero_iff (measure_ne_top _ _)).1 h3.symm), mul_zero]
        by_cases h4 : go (o :: h)
        · refine (ih (o :: h) (by rw [List.length_cons]; omega) h4 h3).trans (mul_le_mul_of_nonneg_left ?_ h3.le)
          have h5 := (hl _ h4 h3).1
          have h6 : gain S G D m o h ≤ Real.log (D.real (S.at_ (o :: h)) / G.real (S.at_ (o :: h))) - ℓ := by rw [gain, ite_eq_right h5.ne']; exact min_le_right _ _
          linarith
        · have h5 := zero (o :: h) fun h2 => h4 h2.1
          rw [List.length_cons] at h5
          rw [h5, mul_zero]
          refine mul_nonneg h3.le ?_
          have h6 : gain S G D m o h ≤ m := by rw [gain]; split_ifs; exacts [le_rfl, min_le_left _ _]
          linarith
      rw [integral_const_mul, integral_sub (Nice.const _).int.integrableOn hi, setIntegral_const, smul_eq_mul] at h2
      rw [h1, mul_add]; linarith
  have h1 : ∀ μ : Measure E, IsProbabilityMeasure μ → μ.real (S.at_ []) = 1 := fun μ _ => probReal_univ
  have h2 := main T [] (by simp) (by rw [hgo, fair, h1 D ‹_›, h1 G ‹_›]; linarith) (by rw [h1 D ‹_›]; norm_num)
  rw [h1 D ‹_›, h1 G ‹_›] at h2
  have h3 : ∫ e in S.at_ [], ∑ k ∈ Ico ([] : List O).length T, on S go e (k + 1) ∂D = ∫ e, ∑ k ∈ range T, on S go e (k + 1) ∂D := by
    rw [show S.at_ [] = Set.univ from rfl, setIntegral_univ, List.length_nil, ← range_eq_Ico]
  rw [h3] at h2; simpa using h2

/-- **The error level.** A good skill is ever taken for a dud, at the level `C`, with chance at most `1 / C`. -/
theorem mistaken {G D : Measure E} [IsProbabilityMeasure G] [IsProbabilityMeasure D] {C : ℝ} :
    C * ∫ e, (1 - on S (fair S G D C) e T) ∂G ≤ 1 := by
  set go := fair S G D C with hgo
  have nS : Nice fun e => 1 - on S go e T := (Nice.const 1).sub (on_nice _)
  have main : ∀ d (h : List O), h.length + d = T → gone go h → C * ∫ e in S.at_ h, (1 - on S go e T) ∂G ≤ D.real (S.at_ h) := fun d => by
    induction d with
    | zero =>
      intro h hd hg
      rw [setIntegral_eq_zero_of_forall_eq_zero fun e he => by rw [← hd, Nat.add_zero, on_at he, ite_eq_left hg, sub_self], mul_zero]; exact measureReal_nonneg
    | succ d ih =>
      intro h hd hg
      by_cases h2 : go h
      · rw [← integral_const_mul, show D.real (S.at_ h) = ∫ e in S.at_ h, (1 : ℝ) ∂D by rw [setIntegral_const, smul_eq_mul, mul_one]]
        refine split_two h (nS.smul C).int.integrableOn (Nice.const 1).int.integrableOn fun o => ?_
        rw [integral_const_mul, setIntegral_const, smul_eq_mul, mul_one]
        exact ih (o :: h) (by rw [List.length_cons]; omega) ⟨h2, hg⟩
      · rw [setIntegral_congr_fun (Skill.at_meas _) (g := fun _ => (1 : ℝ)) fun e he => by dsimp only; rw [on_off he (fun h3 => h2 h3.1) (by omega), sub_zero], setIntegral_const, smul_eq_mul, mul_one]
        exact (not_le.1 h2).le
  have h1 := main T [] (by simp) trivial
  rwa [show S.at_ [] = Set.univ from rfl, setIntegral_univ, probReal_univ] at h1

end One

/-! ### Many skills of two kinds -/

section Many
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}

/-- The chance that the skills other than `j` show what they have shown. -/
noncomputable def rest (A : ∀ i, Skill (E i) O B) (μ : ∀ i, Measure (E i)) (H : List ((I × Bool) × O)) (j : I) : ℝ := ∏ i ∈ univ.erase j, (μ i).real ((A i).at_ (own i H))

lemma rest_nonneg (μ : ∀ i, Measure (E i)) (H : List ((I × Bool) × O)) (j : I) : 0 ≤ rest A μ H j := prod_nonneg fun _ _ => measureReal_nonneg

lemma box_int (μ : ∀ i, Measure (E i)) [∀ i, IsProbabilityMeasure (μ i)] (H : List ((I × Bool) × O)) (j : I) {f : E j → ℝ} (hf : Nice f) :
    ∫ ω in fit A H, f (ω j) ∂Measure.pi μ = rest A μ H j * ∫ e in (A j).at_ (own j H), f e ∂μ j := by
  rw [← integral_map (μ := (Measure.pi μ).restrict (fit A H)) (measurable_pi_apply j).aemeasurable hf.1.aestronglyMeasurable, fit, Measure.restrict_pi_pi, Measure.pi_map_eval, integral_smul_measure, smul_eq_mul, ENNReal.toReal_prod, rest]
  simp [measureReal_def]

lemma pi_int (μ : ∀ i, Measure (E i)) [∀ i, IsProbabilityMeasure (μ i)] (j : I) {f : E j → ℝ} (hf : Nice f) : ∫ ω, f (ω j) ∂Measure.pi μ = ∫ e, f e ∂μ j := by
  rw [← integral_map (measurable_pi_apply j).aemeasurable hf.1.aestronglyMeasurable, Measure.pi_map_eval]; simp

variable {ν : ∀ i, Bool → Measure (E i)} [hν : ∀ i k, IsProbabilityMeasure (ν i k)] {m : (I → Bool) → ℝ}

/-- The weight, after `H`, of the worlds in which skill `j` is of kind `k`, without what `j` itself has shown. -/
noncomputable def side (A : ∀ i, Skill (E i) O B) (ν : ∀ i, Bool → Measure (E i)) (m : (I → Bool) → ℝ) (H : List ((I × Bool) × O)) (j : I) (k : Bool) : ℝ :=
  ∑ b ∈ univ.filter fun b : I → Bool => b j = k, m b * rest A (fun i => ν i (b i)) H j

lemma side_nonneg (hm : ∀ b, 0 ≤ m b) (H : List ((I × Bool) × O)) (j : I) (k : Bool) : 0 ≤ side A ν m H j k := sum_nonneg fun b _ => mul_nonneg (hm b) (rest_nonneg _ _ _)

/-- What is believed about one skill is a mixture of its two laws. -/
lemma drawn_int (hm : ∀ b, 0 ≤ m b) (H : List ((I × Bool) × O)) (j : I) {f : E j → ℝ} (hf : Nice f) :
    ∫ ω in fit A H, f (ω j) ∂drawn m ν = side A ν m H j true * ∫ e in (A j).at_ (own j H), f e ∂ν j true + side A ν m H j false * ∫ e in (A j).at_ (own j H), f e ∂ν j false := by
  have nf : Nice fun ω : ∀ i, E i => f (ω j) := ⟨hf.1.comp (measurable_pi_apply j), hf.2.imp fun C h ω => h _⟩
  have h1 : ∫ ω in fit A H, f (ω j) ∂drawn m ν = ∑ b, m b * (rest A (fun i => ν i (b i)) H j * ∫ e in (A j).at_ (own j H), f e ∂ν j (b j)) := by
    have h0 : (drawn m ν).restrict (fit A H) = ∑ b, (ENNReal.ofReal (m b) • Measure.pi fun i => ν i (b i)).restrict (fit A H) := by
      rw [drawn]; simp only [← Measure.restrictₗ_apply]; exact map_sum _ _ _
    rw [h0, integral_finsetSum_measure fun b _ => ?_]
    · refine sum_congr rfl fun b _ => ?_
      rw [Measure.restrict_smul, integral_smul_measure, ENNReal.toReal_ofReal (hm b), smul_eq_mul, box_int _ H j hf]
    · rw [Measure.restrict_smul]
      exact (nf.int.integrableOn (s := fit A H)).smul_measure ENNReal.ofReal_ne_top
  rw [h1, ← sum_filter_add_sum_filter_not univ (fun b : I → Bool => b j = true), side, side, sum_mul, sum_mul]
  have h2 : (univ.filter fun b : I → Bool => ¬ b j = true) = univ.filter fun b : I → Bool => b j = false := by ext b; simp
  rw [h2]
  congr 1 <;> refine sum_congr rfl fun b hb => ?_
  · rw [(mem_filter.1 hb).2]; ring
  · rw [(mem_filter.1 hb).2]; ring

/-- The odds that skill `j` is of the first kind lie between `lo` and `hi`, whatever kinds the others are. -/
def Odds (m : (I → Bool) → ℝ) (j : I) (lo hi : ℝ) : Prop := ∀ b : I → Bool, b j = false → lo * m b ≤ m (Function.update b j true) ∧ m (Function.update b j true) ≤ hi * m b

lemma side_flip (H : List ((I × Bool) × O)) (j : I) : side A ν m H j true = ∑ b ∈ univ.filter fun b : I → Bool => b j = false, m (Function.update b j true) * rest A (fun i => ν i (b i)) H j := by
  refine (sum_nbij' (fun b => Function.update b j true) (fun b => Function.update b j false) (fun b _ => by simp) (fun b _ => by simp) (fun b hb => ?_) (fun b hb => ?_) fun b _ => ?_).symm
  · rw [Function.update_idem, ← (mem_filter.1 hb).2, Function.update_eq_self]
  · rw [Function.update_idem, ← (mem_filter.1 hb).2, Function.update_eq_self]
  · congr 1
    exact prod_congr rfl fun i hi => by dsimp only; rw [Function.update_of_ne (ne_of_mem_erase hi)]

lemma side_odds {j : I} {lo hi : ℝ} (ho : Odds m j lo hi) (H : List ((I × Bool) × O)) : lo * side A ν m H j false ≤ side A ν m H j true ∧ side A ν m H j true ≤ hi * side A ν m H j false := by
  rw [side_flip, side, mul_sum, mul_sum]
  constructor <;> refine sum_le_sum fun b hb => ?_ <;> rw [← mul_assoc]
  · exact mul_le_mul_of_nonneg_right (ho b (mem_filter.1 hb).2).1 (rest_nonneg _ _ _)
  · exact mul_le_mul_of_nonneg_right (ho b (mem_filter.1 hb).2).2 (rest_nonneg _ _ _)

/-- A mean by the present belief about one skill. -/
lemma told_int {Q : Measure (∀ i, E i)} [IsFiniteMeasure Q] {H : List ((I × Bool) × O)} (hz : Q (fit A H) ≠ 0) (j : I) {f : E j → ℝ} (hf : Nice f) :
    ∫ e in (A j).at_ (own j H), f e ∂told A Q H j = (Q.real (fit A H))⁻¹ * ∫ ω in fit A H, f (ω j) ∂Q := by
  have hsub : fit A H ⊆ Function.eval j ⁻¹' (A j).at_ (own j H) := fun ω hω => hω j (Set.mem_univ j)
  rw [told, ite_eq_right hz, setIntegral_map (Skill.at_meas _) hf.1.aestronglyMeasurable (measurable_pi_apply j).aemeasurable, ProbabilityTheory.cond, Measure.restrict_smul, Measure.restrict_restrict ((measurable_pi_apply j) (Skill.at_meas _)),
    Set.inter_eq_right.2 hsub, integral_smul_measure, smul_eq_mul, ENNReal.toReal_inv]; rfl

/-- To compare two means by the belief is to compare them in the mixture. -/
lemma told_mix [IsFiniteMeasure (drawn m ν)] (hm : ∀ b, 0 ≤ m b) {H : List ((I × Bool) × O)} (hz : drawn m ν (fit A H) ≠ 0) (j : I) {f g : E j → ℝ} (hf : Nice f) (hg : Nice g) :
    ∫ e in (A j).at_ (own j H), f e ∂told A (drawn m ν) H j ≤ ∫ e in (A j).at_ (own j H), g e ∂told A (drawn m ν) H j ↔
      side A ν m H j true * ∫ e in (A j).at_ (own j H), f e ∂ν j true + side A ν m H j false * ∫ e in (A j).at_ (own j H), f e ∂ν j false ≤
      side A ν m H j true * ∫ e in (A j).at_ (own j H), g e ∂ν j true + side A ν m H j false * ∫ e in (A j).at_ (own j H), g e ∂ν j false := by
  have h4 : 0 < (drawn m ν).real (fit A H) := ENNReal.toReal_pos hz (measure_ne_top _ _)
  rw [told_int hz j hf, told_int hz j hg, mul_le_mul_iff_right₀ (inv_pos.2 h4), drawn_int hm H j hf, drawn_int hm H j hg]

lemma side_pos [IsFiniteMeasure (drawn m ν)] (hm : ∀ b, 0 ≤ m b) {H : List ((I × Bool) × O)} (hz : drawn m ν (fit A H) ≠ 0) {j : I} {lo hi : ℝ} (hlo : 0 < lo) (ho : Odds m j lo hi) :
    0 < side A ν m H j true ∧ 0 < side A ν m H j false := by
  have h0 := side_nonneg (A := A) (ν := ν) hm H j
  obtain ⟨h1, h2⟩ := side_odds (A := A) (ν := ν) ho H
  have h3 := drawn_int (A := A) (ν := ν) hm H j (Nice.const 1)
  have h4 : 0 < (drawn m ν).real (fit A H) := ENNReal.toReal_pos hz (measure_ne_top _ _)
  rw [setIntegral_const, smul_eq_mul, mul_one] at h3
  rw [h3] at h4
  constructor <;> refine lt_of_le_of_ne (h0 _) fun h5 => ?_
  · rw [← h5] at h1 h4
    have : side A ν m H j false = 0 := le_antisymm (by by_contra h6; exact absurd (mul_pos hlo (not_le.1 h6)) (not_lt.2 h1)) (h0 _)
    rw [this] at h4; simp at h4
  · rw [← h5] at h2 h4
    have : side A ν m H j true = 0 := le_antisymm (by simpa using h2) (h0 _)
    rw [this] at h4; simp at h4

lemma mem_shown {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] {B : ℝ} (S : Skill E O B) (e : E) (k : ℕ) : e ∈ S.at_ (shown S e k) ∧ (shown S e k).length = k := by
  induction k with
  | zero => exact ⟨Set.mem_univ _, rfl⟩
  | succ k ih => exact ⟨⟨ih.1, by rw [ih.2]; rfl⟩, by rw [shown, List.length_cons, ih.2]⟩

/-- A course of a dud: every practice loses at least `d`. -/
lemma dud_low {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] {B : ℝ} {S : Skill E O B} {best : List O → ℝ} {T : ℕ} {L d : ℝ} (hS : Course S best T L) {e : E} (he : ∀ k, d ≤ S.loss k e) : d ≤ Grain.low S best T e :=
  hS.real _ e (mem_shown S e T).1 d ((he 0).trans (S.loss_le 0 e)) he

/-- The largest evidence against a skill at which it may still be worth a practice: `a` is what the steady skill loses, `d` what a dud does, `o` the best odds of the skill whatever the others are. -/
noncomputable def limit (a d : ℝ) (N : ℕ) (o : ℝ) : ℝ := max 1 (a * (N + 1) * o / (d - a))

/-- **When a dud is let go.** If a skill that loses at least `d` when it is a dud is priced at `a < d` or less, the evidence for a dud is still below `limit`. No constant of the rule: it follows from the price. -/
theorem let_go [IsFiniteMeasure (drawn m ν)] (hB : 0 ≤ B) (hm : ∀ b, 0 ≤ m b) {j : I} (hS : Course (A j) (best j) (T j) (L j)) {lo hi a d : ℝ} (hlo : 0 < lo) (ho : Odds m j lo hi) (ha : 0 ≤ a) (had : a < d)
    (hd : ∀ᵐ e ∂ν j false, ∀ k, d ≤ (A j).loss k e) {N : ℕ} (hN : 0 < N) {H : List ((I × Bool) × O)} (hz : drawn m ν (fit A H) ≠ 0) (hb : a < best j (own j H)) (hp : news A (drawn m ν) (N / (N + 1)) best H j ≤ a) :
    fair (A j) (ν j true) (ν j false) (limit a d N hi) (own j H) := by
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have hNβ : (N : ℝ) / (N + 1) / (1 - N / (N + 1)) = N := by field_simp; ring
  have hpr := told_prob (A := A) (Q := drawn m ν) H j
  have h2 := asks (hS.under _ hpr) h0 h1 hB ha hb hp
  simp only [Grain.low, under_shown, under_at] at h2
  change ∫ e in (A j).at_ (own j H), (A j).loss (own j H).length e ∂told A (drawn m ν) H j ≤ ∫ e in (A j).at_ (own j H), (a + N / (N + 1) / (1 - N / (N + 1)) * max 0 (a - Grain.low (A j) (best j) (T j) e)) ∂told A (drawn m ν) H j at h2
  rw [hNβ] at h2
  have nM : Nice fun e => a + N * max 0 (a - Grain.low (A j) (best j) (T j) e) := (Nice.const a).add ((low_nice hS ha).smul _)
  rw [told_mix hm hz j (loss_nice _) nM] at h2
  obtain ⟨hW1, hW0⟩ := side_pos hm hz hlo ho
  have hW := (side_odds (A := A) (ν := ν) ho H).2
  set W1 := side A ν m H j true
  set W0 := side A ν m H j false
  set g := (ν j true).real ((A j).at_ (own j H)) with hg
  set f := (ν j false).real ((A j).at_ (own j H)) with hf
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have h3 : 0 ≤ ∫ e in (A j).at_ (own j H), (A j).loss (own j H).length e ∂ν j true := integral_nonneg fun e => (A j).loss_nonneg _ e
  have h4 : d * f ≤ ∫ e in (A j).at_ (own j H), (A j).loss (own j H).length e ∂ν j false := by
    rw [mul_comm, ← smul_eq_mul, hf, ← setIntegral_const]
    exact setIntegral_mono_ae (Nice.const d).int.integrableOn (loss_nice _).int.integrableOn (hd.mono fun e he => he _)
  have h5 : ∫ e in (A j).at_ (own j H), (a + N * max 0 (a - Grain.low (A j) (best j) (T j) e)) ∂ν j true ≤ a * (N + 1) * g := by
    rw [mul_comm _ g, ← smul_eq_mul, hg, ← setIntegral_const]
    refine integral_mono nM.int.integrableOn (Nice.const _).int.integrableOn fun e => ?_
    have := mul_le_mul_of_nonneg_left (max_le ha (by linarith [(Grain.low_mem hS e).1]) : max 0 (a - Grain.low (A j) (best j) (T j) e) ≤ a) hN'.le
    dsimp only; linarith
  have h6 : ∫ e in (A j).at_ (own j H), (a + N * max 0 (a - Grain.low (A j) (best j) (T j) e)) ∂ν j false ≤ a * f := by
    rw [mul_comm, ← smul_eq_mul, hf, ← setIntegral_const]
    refine setIntegral_mono_ae nM.int.integrableOn (Nice.const _).int.integrableOn (hd.mono fun e he => ?_)
    have := dud_low hS he
    dsimp only; rw [max_eq_left (by linarith)]; linarith
  have hg0 : 0 ≤ g := measureReal_nonneg
  have h7 : W0 * ((d - a) * f) ≤ W0 * (a * (N + 1) * hi * g) := by
    have h8 := mul_nonneg hW1.le h3
    have h9 := mul_le_mul_of_nonneg_left h4 hW0.le
    have h10 := mul_le_mul_of_nonneg_left h5 hW1.le
    have h11 := mul_le_mul_of_nonneg_left h6 hW0.le
    have h12 : W1 * (a * (N + 1) * g) ≤ hi * W0 * (a * (N + 1) * g) := mul_le_mul_of_nonneg_right hW (by positivity)
    nlinarith
  have h8 := le_of_mul_le_mul_left h7 hW0
  have h9 : f ≤ a * (N + 1) * hi / (d - a) * g := by
    rw [div_mul_eq_mul_div, le_div_iff₀ (by linarith)]; linarith
  exact h9.trans (mul_le_mul_of_nonneg_right (le_max_right _ _) hg0)

/-- What a price has ruled out if the skill is good: what a plan loses on it, and what the plan loses on a dud, by the odds. -/
lemma good_hope [IsFiniteMeasure (drawn m ν)] (hB : 0 ≤ B) (hm : ∀ b, 0 ≤ m b) {j : I} (hS : Course (A j) (best j) (T j) (L j)) {lo hi : ℝ} (hlo : 0 < lo) (ho : Odds m j lo hi) {β : ℝ} (h0 : 0 < β) (h1 : β < 1)
    {H : List ((I × Bool) × O)} (hz : drawn m ν (fit A H) ≠ 0) {x : ℝ} (hx : 0 ≤ x) (hp : x ≤ news A (drawn m ν) β best H j) (go : List O → Prop) :
    ∫ e in (A j).at_ (own j H), on (A j) go e (T j) * max 0 (x - Grain.low (A j) (best j) (T j) e) ∂ν j true ≤
      (1 - β) / β ^ T j * (∫ e in (A j).at_ (own j H), spend (A j) go (T j) 0 e ∂ν j true + 1 / lo * ∫ e in (A j).at_ (own j H), spend (A j) go (T j) 0 e ∂ν j false) := by
  have hb : 0 < 1 - β := by linarith
  have hpr := told_prob (A := A) (Q := drawn m ν) H j
  have h2 := plan_hope (hS.under _ hpr) h0 h1 hB hx hp go
  simp only [Grain.low, on, spend, under_shown, under_at] at h2
  rw [← integral_const_mul] at h2
  change ∫ e in (A j).at_ (own j H), on (A j) go e (T j) * max 0 (x - Grain.low (A j) (best j) (T j) e) ∂told A (drawn m ν) H j ≤ ∫ e in (A j).at_ (own j H), (1 - β) / β ^ T j * spend (A j) go (T j) 0 e ∂told A (drawn m ν) H j at h2
  rw [told_mix hm hz j (nice_mul (on_nice _) (low_nice hS hx)) ((spend_nice _).smul _), integral_const_mul, integral_const_mul] at h2
  obtain ⟨hW1, hW0⟩ := side_pos hm hz hlo ho
  have hW := (side_odds (A := A) (ν := ν) ho H).1
  set W1 := side A ν m H j true
  set W0 := side A ν m H j false
  have h3 : 0 ≤ ∫ e in (A j).at_ (own j H), on (A j) go e (T j) * max 0 (x - Grain.low (A j) (best j) (T j) e) ∂ν j false := integral_nonneg fun e => mul_nonneg (on_mem e _).1 (le_max_left _ _)
  have h4 : 0 ≤ ∫ e in (A j).at_ (own j H), spend (A j) go (T j) 0 e ∂ν j false := integral_nonneg fun e => spend_nonneg 0 e
  have hc : 0 ≤ (1 - β) / β ^ T j := by positivity
  set X := ∫ e in (A j).at_ (own j H), spend (A j) go (T j) 0 e ∂ν j false
  set Y := ∫ e in (A j).at_ (own j H), spend (A j) go (T j) 0 e ∂ν j true
  set c := (1 - β) / β ^ T j
  refine le_of_mul_le_mul_left ?_ hW1
  have h5 := mul_nonneg hW0.le h3
  have h6 : W0 ≤ W1 * (1 / lo) := by rw [mul_one_div, le_div_iff₀ hlo]; linarith
  have h7 := mul_le_mul_of_nonneg_right h6 (mul_nonneg hc h4)
  calc _ ≤ W1 * (c * Y) + W0 * (c * X) := by linarith
    _ ≤ W1 * (c * Y) + W1 * (1 / lo) * (c * X) := by linarith
    _ = _ := by ring

/-- What the belief excludes does not happen. -/
lemma never_out (hm : ∀ b, 0 < m b) (b : I → Bool) {H : List ((I × Bool) × O)} (hz : drawn m ν (fit A H) = 0) : Measure.pi (fun i => ν i (b i)) (fit A H) = 0 := by
  rw [drawn, _root_.sum_apply, sum_eq_zero_iff] at hz
  have := hz b (mem_univ b)
  rw [_root_.smul_apply, smul_eq_mul, mul_eq_zero] at this
  exact this.resolve_left (by simpa using hm b)

lemma seen_ok (hm : ∀ b, 0 < m b) (b : I → Bool) (σ : List ((I × Bool) × O) → I × Bool) : ∀ᵐ ω ∂Measure.pi (fun i => ν i (b i)), ∀ t, drawn m ν (fit A (hist (sees A) σ ω t)) ≠ 0 := by
  refine ae_all_iff.2 fun t => ?_
  rw [ae_iff]
  refine measure_mono_null (t := ⋃ H ∈ {H | drawn m ν (fit A H) = 0}, fit A H) (fun ω hω => ?_) ((measure_biUnion_null_iff (Set.to_countable _)).2 fun H hH => never_out hm b hH)
  have h1 : ω ∈ {ω' | hist (sees A) σ ω' t = hist (sees A) σ ω t} := rfl
  rw [cell] at h1
  exact Set.mem_biUnion (by simpa using hω) h1

lemma over_two {Q Q' : Measure (∀ i, E i)} [IsFiniteMeasure Q] [IsFiniteMeasure Q'] {σ : List ((I × Bool) × O) → I × Bool} (t : ℕ) {D D' : (∀ i, E i) → ℝ} (hD : Nice D) (hD' : Nice D')
    (h : ∀ ω0, 0 ≤ ∫ ω in fit A (hist (sees A) σ ω0 t), D ω ∂Q + ∫ ω in fit A (hist (sees A) σ ω0 t), D' ω ∂Q') : 0 ≤ ∫ ω, D ω ∂Q + ∫ ω, D' ω ∂Q' := by
  let _ : MeasurableSpace (List ((I × Bool) × O)) := ⊤
  have hm : ∀ H, MeasurableSet {ω | hist (sees A) σ ω t = H} := fun H => Price.hist_meas (A := A) (σ := σ) t (measurableSet_singleton H)
  have h1 : (⋃ H, {ω | hist (sees A) σ ω t = H}) = Set.univ := by ext ω; simp
  have hd : Pairwise (Function.onFun Disjoint fun H => {ω | hist (sees A) σ ω t = H}) := fun H H' hne => Set.disjoint_left.2 fun ω h2 h3 => hne (h2.symm.trans h3)
  rw [← setIntegral_univ, ← setIntegral_univ (f := D'), ← h1]
  refine (((hasSum_integral_iUnion hm hd hD.int.integrableOn).add (hasSum_integral_iUnion hm hd hD'.int.integrableOn))).nonneg fun H => ?_
  by_cases h2 : ∃ ω0, hist (sees A) σ ω0 t = H
  · obtain ⟨ω0, rfl⟩ := h2; rw [cell]; exact h ω0
  · rw [show {ω | hist (sees A) σ ω t = H} = ∅ by ext ω; simpa using fun h3 => h2 ⟨ω, h3⟩]; simp

end Many

/-! ### The loss in a true world -/

section True
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}
  {ν : ∀ i, Bool → Measure (E i)} [hν : ∀ i k, IsProbabilityMeasure (ν i k)] {m : (I → Bool) → ℝ}

/-- What it costs to tell a dud, up to the odds `C` against it: `(log C + u) / v` practices, but never more than to build the skill. -/
noncomputable def telling (B L v u C : ℝ) : ℝ := min L (B * ((Real.log C + u) / v))

lemma spend_dud {j : I} (hB : 0 ≤ B) (hS : Course (A j) (best j) (T j) (L j)) {v u C : ℝ} (hC : 1 ≤ C) (hv : 0 < v) (hu : 0 ≤ u) (ht : Tells (A j) (ν j true) (ν j false) (T j) v u) :
    ∫ e, spend (A j) (fair (A j) (ν j true) (ν j false) C) (T j) 0 e ∂ν j false ≤ telling B (L j) v u C := by
  set go := fair (A j) (ν j true) (ν j false) C with hgo
  refine le_min ?_ ?_
  · have := integral_mono (μ := ν j false) (spend_nice (S := A j) (go := go) (T := T j) 0).int (Nice.const (L j)).int fun e => spend_le hS 0 e
    rwa [integral_const, probReal_univ, one_smul] at this
  · have h1 := tell hC hv hu ht
    have h2 : ∫ e, spend (A j) go (T j) 0 e ∂ν j false ≤ ∫ e, B * ∑ k ∈ range (T j), on (A j) go e (k + 1) ∂ν j false := by
      refine integral_mono (spend_nice _).int ((Nice.sum fun _ _ => on_nice _).smul B).int fun e => ?_
      dsimp only
      rw [spend, ← range_eq_Ico, mul_sum]
      exact sum_le_sum fun k _ => mul_le_mul_of_nonneg_right ((A j).loss_le k e) (on_mem e _).1
    rw [integral_const_mul] at h2
    refine h2.trans (mul_le_mul_of_nonneg_left ?_ hB)
    rw [le_div_iff₀ hv]; linarith

/-- **What a good skill may still save when it is not practised.** In the true world `b`, where skill `j` is good, and at any time `t`: the mean of what its best state would save against any `x` up to its price and up to `a`. The `1 / C` is the chance that the skill was taken for a dud. -/
theorem left_good (hB : 0 ≤ B) (hm : ∀ b, 0 < m b) [IsFiniteMeasure (drawn m ν)] {b : I → Bool} {j : I} (hj : b j = true) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {lo hi : ℝ} (hlo : 0 < lo) (ho : Odds m j lo hi) {β : ℝ} (h0 : 0 < β) (h1 : β < 1)
    {v u C a : ℝ} (hC : 1 ≤ C) (hv : 0 < v) (hu : 0 ≤ u) (ht : Tells (A j) (ν j true) (ν j false) (T j) v u) (ha : 0 ≤ a) {x : List ((I × Bool) × O) → ℝ} (hx : ∀ H, 0 ≤ x H ∧ x H ≤ a) (hxp : ∀ H, x H ≤ news A (drawn m ν) β best H j)
    (σ : List ((I × Bool) × O) → I × Bool) (t : ℕ) :
    Nice (fun ω : ∀ i, E i => max 0 (x (hist (sees A) σ ω t) - Grain.low (A j) (best j) (T j) (ω j))) ∧
    ∫ ω, max 0 (x (hist (sees A) σ ω t) - Grain.low (A j) (best j) (T j) (ω j)) ∂Measure.pi (fun i => ν i (b i)) ≤ (1 - β) / β ^ T j * (L j + 1 / lo * telling B (L j) v u C) + a * (1 / C) := by
  have hb : 0 < 1 - β := by linarith
  have hC0 : 0 < C := by linarith
  set go := fair (A j) (ν j true) (ν j false) C with hgo
  set μ := Measure.pi fun i => ν i (b i)
  set b' := Function.update b j false with hb'
  set μ' := Measure.pi fun i => ν i (b' i)
  set c := (1 - β) / β ^ T j with hc
  have hc0 : 0 ≤ c := by positivity
  have nE : ∀ {f : E j → ℝ}, Nice f → Nice fun ω : ∀ i, E i => f (ω j) := fun hf => ⟨hf.1.comp (measurable_pi_apply j), hf.2.imp fun C h ω => h _⟩
  have nD : Nice fun ω : ∀ i, E i => max 0 (x (hist (sees A) σ ω t) - Grain.low (A j) (best j) (T j) (ω j)) := by
    refine Price.hist_nice (A := A) (σ := σ) (F := fun H ω => max 0 (x H - Grain.low (A j) (best j) (T j) (ω j))) (C := a) t (fun H => (nE (low_nice (hS j) (hx H).1)).1) fun H ω => ?_
    rw [abs_of_nonneg (le_max_left _ _)]; exact max_le ha (by linarith [(Grain.low_mem (hS j) (ω j)).1, (hx H).2])
  have nO : Nice fun ω : ∀ i, E i => on (A j) go (ω j) (T j) := nE (on_nice _)
  have nP : Nice fun ω : ∀ i, E i => spend (A j) go (T j) 0 (ω j) := nE (spend_nice _)
  refine ⟨nD, ?_⟩
  have key : 0 ≤ ∫ ω, (c * spend (A j) go (T j) 0 (ω j) - on (A j) go (ω j) (T j) * max 0 (x (hist (sees A) σ ω t) - Grain.low (A j) (best j) (T j) (ω j))) ∂μ + ∫ ω, c * (1 / lo) * spend (A j) go (T j) 0 (ω j) ∂μ' := by
    refine over_two (A := A) (σ := σ) t ((nP.smul c).sub (nice_mul nO nD)) (nP.smul _) fun ω0 => ?_
    set H := hist (sees A) σ ω0 t with hH
    by_cases hz : drawn m ν (fit A H) = 0
    · rw [setIntegral_measure_zero _ (never_out hm b hz), setIntegral_measure_zero _ (never_out hm b' hz), add_zero]
    have nf : Nice fun e => c * spend (A j) go (T j) 0 e - on (A j) go e (T j) * max 0 (x H - Grain.low (A j) (best j) (T j) e) := ((spend_nice _).smul c).sub (nice_mul (on_nice _) (low_nice (hS j) (hx H).1))
    rw [setIntegral_congr_fun (fit_meas H) (g := fun ω => c * spend (A j) go (T j) 0 (ω j) - on (A j) go (ω j) (T j) * max 0 (x H - Grain.low (A j) (best j) (T j) (ω j))) fun ω hω => by
      have h2 : hist (sees A) σ ω t = H := by
        have : ω ∈ {ω | hist (sees A) σ ω t = hist (sees A) σ ω0 t} := by rw [cell]; exact hω
        exact this
      dsimp only; rw [h2]]
    rw [box_int (fun i => ν i (b i)) H j nf, box_int (fun i => ν i (b' i)) H j ((spend_nice _).smul (c * (1 / lo)))]
    have h2 : rest A (fun i => ν i (b' i)) H j = rest A (fun i => ν i (b i)) H j := prod_congr rfl fun i hi => by dsimp only; rw [hb', Function.update_of_ne (ne_of_mem_erase hi)]
    have h3 := good_hope hB (fun b => (hm b).le) (hS j) hlo ho h0 h1 hz (hx H).1 (hxp H) go
    rw [h2, hj, show b' j = false by rw [hb', Function.update_self], ← mul_add, integral_sub ((spend_nice _).smul c).int.integrableOn (nice_mul (on_nice _) (low_nice (hS j) (hx H).1)).int.integrableOn, integral_const_mul, integral_const_mul]
    refine mul_nonneg (rest_nonneg _ _ _) ?_
    rw [← hc] at h3; linarith
  rw [integral_sub (nP.smul c).int (nice_mul nO nD).int, integral_const_mul, integral_const_mul, pi_int (fun i => ν i (b i)) j (spend_nice (S := A j) (go := go) (T := T j) 0), pi_int (fun i => ν i (b' i)) j (spend_nice (S := A j) (go := go) (T := T j) 0), hj, show b' j = false by rw [hb', Function.update_self]] at key
  have h4 : ∫ e, spend (A j) go (T j) 0 e ∂ν j true ≤ L j := by
    have := integral_mono (μ := ν j true) (spend_nice (S := A j) (go := go) (T := T j) 0).int (Nice.const (L j)).int fun e => spend_le (hS j) 0 e
    rwa [integral_const, probReal_univ, one_smul] at this
  have h5 := spend_dud (ν := ν) hB (hS j) hC hv hu ht
  have h6 : ∫ ω, (1 - on (A j) go (ω j) (T j)) ∂μ ≤ 1 / C := by
    rw [pi_int (fun i => ν i (b i)) j ((Nice.const 1).sub (on_nice (S := A j) (go := go) (T j))), hj, le_div_iff₀ hC0, mul_comm]
    exact mistaken
  have h7 : ∫ ω, max 0 (x (hist (sees A) σ ω t) - Grain.low (A j) (best j) (T j) (ω j)) ∂μ ≤ ∫ ω, (on (A j) go (ω j) (T j) * max 0 (x (hist (sees A) σ ω t) - Grain.low (A j) (best j) (T j) (ω j)) + a * (1 - on (A j) go (ω j) (T j))) ∂μ := by
    refine integral_mono nD.int ((nice_mul nO nD).add (((Nice.const 1).sub nO).smul a)).int fun ω => ?_
    have h8 : max 0 (x (hist (sees A) σ ω t) - Grain.low (A j) (best j) (T j) (ω j)) ≤ a := max_le ha (by linarith [(Grain.low_mem (hS j) (ω j)).1, (hx (hist (sees A) σ ω t)).2])
    have := mul_le_mul_of_nonneg_left h8 (sub_nonneg.2 (on_mem (S := A j) (go := go) (ω j) (T j)).2)
    dsimp only; linarith
  rw [integral_add (nice_mul nO nD).int (((Nice.const 1).sub nO).smul a).int, integral_const_mul] at h7
  have h8 := mul_le_mul_of_nonneg_left h6 ha
  have h9 := mul_le_mul_of_nonneg_left h4 hc0
  have h10 := mul_le_mul_of_nonneg_left h5 (mul_nonneg hc0 (one_div_nonneg.2 hlo.le))
  change ∫ ω, _ ∂μ ≤ _
  calc _ ≤ c * L j + c * (1 / lo) * telling B (L j) v u C + a * (1 / C) := by linarith
    _ = _ := by ring

/-- The steady skill is not practised: its price is what it loses. -/
lemma steady_news {Q : Measure (∀ i, E i)} [IsFiniteMeasure Q] {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {s : I} (hS : Course (A s) (best s) (T s) (L s)) {a : ℝ} (hs : ∀ h, best s h = a) (H : List ((I × Bool) × O)) : a ≤ news A Q β best H s := by
  have hpr := told_prob (A := A) (Q := Q) H s
  have hS' := hS.under _ hpr
  have ha := hS.mem []
  rw [hs] at ha
  have hl : ∀ k e, a ≤ (A s).loss k e := fun k e => (hs _).symm.trans_le (hS.saved k e)
  have hbase : ∀ h, base β (best s) a h = 0 := fun h => by rw [base, hs, sub_self, zero_div, min_self]
  refine le_kept hS' h0 h1 hB ha.1 ha.2 fun n => ?_
  suffices h2 : ∀ n h, 0 ≤ owe (under (A s) (told A Q H s) hpr) β (best s) n a h from h2 n _
  intro n
  induction n with
  | zero => exact fun h => (hbase h).ge
  | succ n ih => exact fun h => le_min (hbase h).ge (mul_nonneg (inv_nonneg.2 measureReal_nonneg) (setIntegral_nonneg (Skill.at_meas _) fun e _ => add_nonneg (sub_nonneg.2 (hl _ e)) (mul_nonneg h0 (ih _))))

lemma life_pow_le {N T : ℕ} (hN : 0 < N) : (N : ℝ) * ((1 - N / (N + 1)) / (N / (N + 1)) ^ T) ≤ Real.exp (T / N) := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have h1 : (N : ℝ) * (1 - N / (N + 1)) ≤ 1 := by rw [show (1 : ℝ) - N / (N + 1) = 1 / (N + 1) by field_simp; ring, mul_one_div, div_le_one (by positivity)]; linarith
  have h2 : 1 / ((N : ℝ) / (N + 1)) ^ T ≤ Real.exp (T / N) := by
    rw [← one_div_pow, show (1 : ℝ) / (N / (N + 1)) = 1 / N + 1 by field_simp; ring]
    refine (pow_le_pow_left₀ (by positivity) (Real.add_one_le_exp (1 / (N : ℝ))) T).trans (le_of_eq ?_)
    rw [← Real.exp_natCast_mul]; congr 1; ring
  calc (N : ℝ) * ((1 - N / (N + 1)) / (N / (N + 1)) ^ T) = N * (1 - N / (N + 1)) * (1 / ((N : ℝ) / (N + 1)) ^ T) := by ring
    _ ≤ 1 * Real.exp (T / N) := mul_le_mul h1 h2 (by positivity) zero_le_one
    _ = _ := one_mul _

/-- **A dud costs what it takes to tell it, not what it takes to build it.** Skill `s` is steady and loses `a` in every episode. Any other skill `i` is of one of two kinds, with any laws `ν i true` and `ν i false` of its course. Skills of the second kind, the duds, lose at least `d > a` in every practice, and each practice of one adds in the mean at least `v i` to the evidence that it is a dud (at most `u i` counted for one practice).
The belief is any law `m` of the kinds of all skills together, and then of their courses; the odds of skill `i` lie between `lo i` and `hi i` whatever kinds the others are. The rule is least price under this belief. In every true world, where the kinds are `b`, it loses over `N` episodes, against the best practice of that world in every episode, at most:
* for each dud what it costs to tell it up to the odds `limit`;
* for each good skill its building loss, and for giving it up by mistake once more about that and `1 / lo i` times the cost of telling a dud up to the odds `C`, and `a N / C`. `C` is not of the rule: take any. -/
theorem told_apart (hB : 0 ≤ B) (hm : ∀ b, 0 < m b) [IsFiniteMeasure (drawn m ν)] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a d : ℝ} (hs : ∀ h, best s h = a) (had : a < d) (hd : ∀ i ≠ s, ∀ᵐ e ∂ν i false, ∀ k, d ≤ (A i).loss k e)
    {lo hi v u : I → ℝ} (hlo : ∀ i, 0 < lo i) (ho : ∀ i ≠ s, Odds m i (lo i) (hi i)) (hv : ∀ i, 0 < v i) (hu : ∀ i, 0 ≤ u i) (ht : ∀ i ≠ s, Tells (A i) (ν i true) (ν i false) (T i) (v i) (u i)) {C : ℝ} (hC : 1 ≤ C)
    {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A (drawn m ν) (N / (N + 1)) best) r) (b : I → Bool) :
    behind A best (Measure.pi fun i => ν i (b i)) r N ≤ ∑ i ∈ univ.erase s, if b i = true then L i + Real.exp (T i / N) * (L i + 1 / lo i * telling B (L i) (v i) (u i) C) + a * N / C else telling B (L i) (v i) (u i) (limit a d N (hi i)) := by
  have : Nonempty I := ⟨s⟩
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hC0 : 0 < C := by linarith
  obtain ⟨-, h1, -⟩ := life_discount hN
  have h0 : (0 : ℝ) < N / (N + 1) := by positivity
  have hsize := fun T => life_pow_le (T := T) hN
  set β : ℝ := N / (N + 1) with hβd
  set μ := Measure.pi fun i => ν i (b i) with hμ
  have hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B := fun i => (hS i).mem
  have ha : 0 ≤ a := by rw [← hs []]; exact (hbest s []).1
  set G := news A (drawn m ν) β best with hG
  have hGm := news_mem (A := A) (Q := drawn m ν) h0.le h1 hB hbest
  have hGs : ∀ H, G H s = a := fun H => le_antisymm ((hGm H s).2.trans (hs _).le) (steady_news h0.le h1 hB (hS s) hs H)
  set x : List ((I × Bool) × O) → ℝ := fun H => G H (r H).1 with hx
  have hxa : ∀ H, 0 ≤ x H ∧ x H ≤ a := fun H => ⟨(hGm H _).1, (hr.least H s).trans (hGs H).le⟩
  have never : ∀ H, r H ≠ (s, true) := fun H h2 => by
    have := hr.practise H (by rw [h2]); rw [h2] at this; dsimp only at this; rw [hs] at this; exact absurd (hGs H) this.ne
  have cap : ∀ ω t i, (own i (hist (sees A) r ω t)).length ≤ T i := fun ω t => by
    induction t with
    | zero => exact fun i => Nat.zero_le _
    | succ t ih =>
      intro i
      rw [own_next]
      split_ifs with h2
      · rw [List.length_cons]
        by_contra h3
        have h4 := hr.practise (hist (sees A) r ω t) (by rw [h2])
        rw [h2] at h4
        exact absurd (done_price ((hS i).under _ _) h0.le h1 hB (by have := ih i; dsimp only; omega)) (not_le.2 h4)
      · exact ih i
  have none : ∀ ω t, own s (hist (sees A) r ω t) = [] := fun ω t => by
    induction t with
    | zero => rfl
    | succ t ih => rw [own_next, ite_eq_right (never _)]; exact ih
  have at_own : ∀ ω t i, ω i ∈ (A i).at_ (own i (hist (sees A) r ω t)) := fun ω t i => by
    have h2 : ω ∈ {ω' | hist (sees A) r ω' t = hist (sees A) r ω t} := rfl
    rw [cell] at h2; exact h2 i (Set.mem_univ i)
  set P : (∀ i, E i) → ℕ → ℝ := fun ω t => if (r (hist (sees A) r ω t)).2 then lost A best r ω t else 0 with hP
  have nP : ∀ t, Nice (P · t) := fun t => Price.hist_nice (A := A) (σ := r) (F := fun H ω => if (r H).2 then cost A best H (r H) ω else 0) (C := B) t
    (fun H => by split_ifs; exacts [cost_meas hbest H _, measurable_const]) fun H ω => by
      have := cost_mem (A := A) hbest H (r H) ω
      split_ifs; exacts [by rw [abs_of_nonneg this.1]; exact this.2, by rw [abs_zero]; exact hB]
  have paid : ∀ ω t, ∑ s ∈ range t, P ω s = ∑ i, ∑ k ∈ range (own i (hist (sees A) r ω t)).length, (A i).loss k (ω i) := fun ω t => by
    induction t with
    | zero => exact (sum_eq_zero fun i _ => rfl).symm
    | succ t ih =>
      rw [sum_range_succ, ih]
      have h2 : ∀ i, ∑ k ∈ range (own i (hist (sees A) r ω (t + 1))).length, (A i).loss k (ω i) = ∑ k ∈ range (own i (hist (sees A) r ω t)).length, (A i).loss k (ω i) + if i = (r (hist (sees A) r ω t)).1 then P ω t else 0 := fun i => by
        rw [own_next]
        obtain ⟨j, d, hm⟩ : ∃ j d, r (hist (sees A) r ω t) = (j, d) := ⟨_, _, rfl⟩
        have hl : lost A best r ω t = cost A best (hist (sees A) r ω t) (j, d) ω := by rw [lost, hm]
        simp only [hP, hl, cost, hm]
        by_cases hij : i = j
        · subst hij; cases d
          · simp
          · rw [ite_eq_left rfl, List.length_cons, sum_range_succ]; simp only [ite_true]
        · simp [hij, Ne.symm hij]
      rw [sum_congr rfl fun i _ => h2 i, sum_add_distrib, sum_ite_eq' univ, ite_eq_left (mem_univ _)]
  -- the evidence that a dud has shown while it was still practised
  set go : ∀ i, List O → Prop := fun i => fair (A i) (ν i true) (ν i false) (limit a d N (hi i)) with hgo
  set F : ∀ i, E i → ℝ := fun i e => if b i = true then L i else spend (A i) (go i) (T i) 0 e with hF
  have duds : ∀ᵐ ω ∂μ, ∀ i ≠ s, b i = false → ∀ k, d ≤ (A i).loss k (ω i) := by
    refine ae_all_iff.2 fun i => Filter.eventually_imp_distrib_left.2 fun hi => Filter.eventually_imp_distrib_left.2 fun hbi => ?_
    have h2 := (measurePreserving_eval (fun i => ν i (b i)) i).quasiMeasurePreserving.ae (p := fun e => ∀ k, d ≤ (A i).loss k e) (by rw [hbi]; exact hd i hi)
    exact h2
  have paid_le : ∀ᵐ ω ∂μ, ∑ t ∈ range N, P ω t ≤ ∑ i ∈ univ.erase s, F i (ω i) := by
    filter_upwards [duds, seen_ok hm b r] with ω hω hsee
    rw [paid, ← add_sum_erase _ _ (mem_univ s), none, List.length_nil, range_zero, sum_empty, zero_add]
    refine sum_le_sum fun i hi' => ?_
    have his := ne_of_mem_erase hi'
    simp only [hF]
    split_ifs with hbi
    · exact (sum_le_sum_of_subset_of_nonneg (range_mono (cap ω N i)) fun k _ _ => (A i).loss_nonneg k _).trans ((hS i).cost _)
    · have hdud := hω i his (by simpa using hbi)
      have h2 : ∀ t, ∀ k < (own i (hist (sees A) r ω t)).length, go i (shown (A i) (ω i) k) := fun t => by
        induction t with
        | zero => exact fun k hk => absurd hk (Nat.not_lt_zero k)
        | succ t ih =>
          intro k hk
          rw [own_next] at hk
          split_ifs at hk with h3
          · rw [List.length_cons] at hk
            rcases (Nat.lt_succ_iff.1 hk).lt_or_eq with h4 | h4
            · exact ih k h4
            · rw [h4, shown_at (at_own ω t i)]
              refine let_go hB (fun b => (hm b).le) (hS i) (hlo i) (ho i his) ha had (hd i his) hN (hsee t) ?_ ?_
              · exact had.trans_le ((hS i).real _ _ (at_own ω t i) d ((hdud 0).trans ((A i).loss_le 0 _)) hdud)
              · have := (hxa (hist (sees A) r ω t)).2
                simp only [hx, h3] at this; exact this
          · exact ih k hk
      rw [spend, ← range_eq_Ico]
      refine le_trans (sum_le_sum fun k hk => ?_) (sum_le_sum_of_subset_of_nonneg (range_mono (cap ω N i)) fun k _ _ => mul_nonneg ((A i).loss_nonneg k _) (on_mem _ _).1)
      rw [all_on fun l hl => h2 N l (by have := mem_range.1 hk; omega), mul_one]
  set D : I → (∀ i, E i) → ℕ → ℝ := fun j ω t => if b j = true then max 0 (x (hist (sees A) r ω t) - Grain.low (A j) (best j) (T j) (ω j)) else 0 with hD
  have D0 : ∀ j ω t, 0 ≤ D j ω t := fun j ω t => by simp only [hD]; split_ifs; exacts [le_max_left _ _, le_rfl]
  have each : ∀ᵐ ω ∂μ, ∀ t, lost A best r ω t - floor A ω ≤ P ω t + ∑ j ∈ univ.erase s, D j ω t := by
    filter_upwards [duds] with ω hω t
    have hsum : 0 ≤ ∑ j ∈ univ.erase s, D j ω t := sum_nonneg fun j _ => D0 j ω t
    have hfl : 0 ≤ floor A ω := le_ciInf fun p => (A p.1).loss_nonneg _ _
    by_cases h2 : (r (hist (sees A) r ω t)).2 = true
    · simp only [hP, h2, ite_true]; linarith
    · have h3 := hr.live (hist (sees A) r ω t) (by simpa using h2)
      have h4 : lost A best r ω t = x (hist (sees A) r ω t) := by rw [hx]; dsimp only; rw [h3, lost, cost, ite_eq_right h2]
      have h5 : lost A best r ω t - ∑ j ∈ univ.erase s, D j ω t ≤ floor A ω := le_ciInf fun p => by
        rw [h4]
        have h7 := (hxa (hist (sees A) r ω t)).2
        by_cases hps : p.1 = s
        · have h8 : a ≤ loses A p.1 p.2 ω := by
            obtain ⟨p1, p2⟩ := p
            dsimp only at hps ⊢; subst hps
            exact (hs _).symm.trans_le ((hS p1).saved p2 (ω p1))
          linarith
        by_cases hbp : b p.1 = true
        · have h6 : D p.1 ω t ≤ ∑ j ∈ univ.erase s, D j ω t := single_le_sum (f := fun j => D j ω t) (fun j _ => D0 j ω t) (mem_erase.2 ⟨hps, mem_univ _⟩)
          have h8 : x (hist (sees A) r ω t) - Grain.low (A p.1) (best p.1) (T p.1) (ω p.1) ≤ D p.1 ω t := by simp only [hD, hbp, ite_true]; exact le_max_right _ _
          have h9 : Grain.low (A p.1) (best p.1) (T p.1) (ω p.1) ≤ loses A p.1 p.2 ω := low_le (hS p.1) p.2 (ω p.1)
          linarith
        · have h8 : d ≤ loses A p.1 p.2 ω := hω p.1 hps (by simpa using hbp) p.2
          linarith
      have h6 : P ω t = 0 := by simp only [hP]; rw [ite_eq_right h2]
      rw [h6]; linarith
  have good := fun j (hj : j ≠ s) (hbj : b j = true) t => left_good hB hm hbj hS (hlo j) (ho j hj) h0 h1 hC (hv j) (hu j) (ht j hj) ha hxa (fun H => hr.least H j) r t
  have nD : ∀ j ∈ univ.erase s, ∀ t, Nice (D j · t) := fun j hj t => by
    by_cases hbj : b j = true
    · simp only [hD, hbj, ite_true]; exact (good j (ne_of_mem_erase hj) hbj t).1
    · simp only [hD, hbj]; exact Nice.const 0
  have nF : ∀ i, Nice fun ω : ∀ i, E i => F i (ω i) := fun i => by
    simp only [hF]; split_ifs
    · exact Nice.const _
    · exact ⟨(spend_nice _).1.comp (measurable_pi_apply i), (spend_nice (S := A i) (go := go i) (T := T i) 0).2.imp fun C h ω => h _⟩
  set R : I → ℝ := fun j => if b j = true then (1 - β) / β ^ T j * (L j + 1 / lo j * telling B (L j) (v j) (u j) C) + a * (1 / C) else 0 with hR
  have hope : ∀ j ∈ univ.erase s, ∀ t, ∫ ω, D j ω t ∂μ ≤ R j := fun j hj t => by
    by_cases hbj : b j = true
    · simp only [hD, hR, hbj, ite_true]; exact (good j (ne_of_mem_erase hj) hbj t).2
    · simp [hD, hR, hbj]
  have step : ∀ t, ∫ ω, (lost A best r ω t - floor A ω) ∂μ ≤ ∫ ω, P ω t ∂μ + ∑ j ∈ univ.erase s, R j := fun t => by
    have nDs : Nice fun ω => ∑ j ∈ univ.erase s, D j ω t := Nice.sum fun j hj => nD j hj t
    refine (integral_mono_ae ((lost_nice (A := A) hbest t).sub floor_nice).int ((nP t).add nDs).int (each.mono fun ω h => h t)).trans ?_
    rw [integral_add (nP t).int nDs.int, integral_finsetSum _ fun j hj => (nD j hj t).int]
    exact add_le_add le_rfl (sum_le_sum fun j hj => hope j hj t)
  refine (sum_le_sum fun t _ => step t).trans ?_
  rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, ← integral_finsetSum _ fun t _ => (nP t).int, mul_sum]
  have h2 := integral_mono_ae (μ := μ) (Nice.sum fun t _ => nP t).int (Nice.sum (s := univ.erase s) fun i _ => nF i).int paid_le
  rw [integral_finsetSum _ fun i _ => (nF i).int] at h2
  refine (add_le_add_left h2 _).trans ?_
  rw [← sum_add_distrib]
  refine sum_le_sum fun i hi' => ?_
  have his := ne_of_mem_erase hi'
  by_cases hbi : b i = true
  · simp only [hF, hR, hbi, ite_true]
    rw [integral_const, probReal_univ, one_smul, mul_add, ← mul_assoc, add_assoc]
    have h3 : 0 ≤ L i := by
      obtain ⟨e⟩ := nonempty_of_isProbabilityMeasure (ν i true)
      exact (spend_nonneg (go := go i) (T := T i) 0 e).trans (spend_le (hS i) 0 e)
    have h4 : 0 ≤ telling B (L i) (v i) (u i) C := le_min h3 (mul_nonneg hB (div_nonneg (add_nonneg (Real.log_nonneg hC) (hu i)) (hv i).le))
    have h5 := mul_le_mul_of_nonneg_right (hsize (T i)) (add_nonneg h3 (mul_nonneg (one_div_nonneg.2 (hlo i).le) h4))
    have h6 : N * (a * (1 / C)) = a * N / C := by ring
    rw [h6]; linarith
  · simp only [hF, hR, hbi]
    have h3 := spend_dud (ν := ν) hB (hS i) (C := limit a d N (hi i)) (le_max_left _ _) (hv i) (hu i) (ht i his)
    have h4 := pi_int (fun i => ν i (b i)) i (spend_nice (S := A i) (go := go i) (T := T i) 0)
    rw [show b i = false by simpa using hbi] at h4
    simp only [Bool.false_eq_true, ite_false, mul_zero, add_zero]
    exact h4.trans_le h3

end True

/-! ### What any agent must pay -/

section Must
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Finite O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}
  {ν : ∀ i, Bool → Measure (E i)} [hν : ∀ i k, IsProbabilityMeasure (ν i k)] {σ : List ((I × Bool) × O) → I × Bool}

/-- The evidence after `h` for the law `D` against `G`. -/
noncomputable def ev {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] (S : Skill E O B) (G D : Measure E) (h : List O) : ℝ := Real.log (D.real (S.at_ h) / G.real (S.at_ h))

/-- In its first `c` practices a dud adds in the mean no more than `J` a practice to the evidence that it is one, and shows nothing that is impossible for a good skill. (Later it may: a good skill that comes good is seen to.) -/
def Hides {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] (S : Skill E O B) (G D : Measure E) (c : ℕ) (J : ℝ) : Prop :=
  ∀ h : List O, h.length < c → 0 < D.real (S.at_ h) → (∀ o, 0 < D.real (S.at_ (o :: h)) → 0 < G.real (S.at_ (o :: h))) ∧ ∫ e in S.at_ h, (ev S G D (S.out h.length e :: h) - ev S G D h) ∂D ≤ J * D.real (S.at_ h)

/-- What the first `c` practices showed. -/
def cut {O : Type*} (c : ℕ) (h : List O) : List O := h.drop (h.length - c)

lemma cut_short {O : Type*} {c : ℕ} {h : List O} (hc : h.length ≤ c) : cut c h = h := by rw [cut, Nat.sub_eq_zero_of_le hc, List.drop_zero]

lemma cut_long {O : Type*} {c : ℕ} {h : List O} (hc : c ≤ h.length) (o : O) : cut c (o :: h) = cut c h := by
  rw [cut, cut, List.length_cons, show h.length + 1 - c = (h.length - c) + 1 by omega, List.drop_succ_cons]

lemma cut_at {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] (S : Skill E O B) (c : ℕ) (h : List O) : S.at_ h ⊆ S.at_ (cut c h) := by
  unfold cut
  induction h generalizing c with
  | nil => simp
  | cons o h ih =>
    rcases le_or_gt (h.length + 1) c with h1 | h1
    · rw [List.length_cons, Nat.sub_eq_zero_of_le h1, List.drop_zero]
    · rw [List.length_cons, show h.length + 1 - c = (h.length - c) + 1 by omega, List.drop_succ_cons]
      exact fun e he => ih c he.1

lemma hist_fin (t : ℕ) : (Set.range fun ω : ∀ i, E i => hist (sees A) σ ω t).Finite := by
  induction t with
  | zero => exact (Set.finite_singleton []).subset (by rintro _ ⟨ω, rfl⟩; rfl)
  | succ t ih => exact (Set.Finite.image2 List.cons (Set.finite_univ (α := (I × Bool) × O)) ih).subset (by rintro _ ⟨ω, rfl⟩; exact ⟨_, Set.mem_univ _, _, ⟨ω, rfl⟩, rfl⟩)

lemma hist_fun (t : ℕ) (φ : List ((I × Bool) × O) → ℝ) : Nice fun ω : ∀ i, E i => φ (hist (sees A) σ ω t) := by
  let _ : MeasurableSpace (List ((I × Bool) × O)) := ⊤
  obtain ⟨C, hC⟩ := ((hist_fin (A := A) (σ := σ) t).image fun H => |φ H|).bddAbove
  exact ⟨(measurable_from_top (f := φ)).comp (Price.hist_meas t), C, fun ω => hC ⟨_, ⟨ω, rfl⟩, rfl⟩⟩

/-- What moves a function of the first `c` outcomes of skill `j` is the practices of `j`. -/
lemma climb {b : I → Bool} {j : I} (hj : b j = false) (f : List O → ℝ) (c : ℕ) {J : ℝ} (hJ0 : 0 ≤ J)
    (hJ : ∀ h : List O, h.length < c → 0 < (ν j false).real ((A j).at_ h) → ∫ e in (A j).at_ h, (f ((A j).out h.length e :: h) - f h) ∂ν j false ≤ J * (ν j false).real ((A j).at_ h)) (t : ℕ) :
    ∫ ω, f (cut c (own j (hist (sees A) σ ω t))) ∂Measure.pi (fun i => ν i (b i)) ≤ f [] + J * ∫ ω, ((own j (hist (sees A) σ ω t)).length : ℝ) ∂Measure.pi (fun i => ν i (b i)) := by
  set μ := Measure.pi fun i => ν i (b i)
  have n1 : ∀ t, Nice fun ω : ∀ i, E i => f (cut c (own j (hist (sees A) σ ω t))) := fun t => hist_fun t fun H => f (cut c (own j H))
  have n2 : ∀ t, Nice fun ω : ∀ i, E i => ((own j (hist (sees A) σ ω t)).length : ℝ) := fun t => hist_fun t fun H => ((own j H).length : ℝ)
  induction t with
  | zero =>
    have h2 : ∀ ω, own j (hist (sees A) σ ω 0) = [] := fun ω => rfl
    have h3 : cut c ([] : List O) = [] := List.drop_nil
    simp [h2, h3]
  | succ t ih =>
    have key : 0 ≤ ∫ ω, (J * (((own j (hist (sees A) σ ω (t + 1))).length : ℝ) - (own j (hist (sees A) σ ω t)).length) - (f (cut c (own j (hist (sees A) σ ω (t + 1)))) - f (cut c (own j (hist (sees A) σ ω t))))) ∂μ := by
      refine over_history (A := A) (σ := σ) t ((((n2 _).sub (n2 _)).smul J).sub ((n1 _).sub (n1 _))) fun ω0 => ?_
      set H := hist (sees A) σ ω0 t with hH
      have hist_eq : ∀ ω ∈ fit A H, hist (sees A) σ ω t = H := fun ω hω => by
        have : ω ∈ {ω | hist (sees A) σ ω t = hist (sees A) σ ω0 t} := by rw [cell]; exact hω
        exact this
      by_cases hr : σ H = (j, true)
      · by_cases hl : (own j H).length < c
        · obtain ⟨C, hC⟩ := (Set.finite_range fun o => |f (o :: own j H)|).bddAbove
          have nf : Nice fun e => f ((A j).out (own j H).length e :: own j H) := ⟨(measurable_of_countable fun o => f (o :: own j H)).comp ((A j).out_meas _), C, fun e => hC ⟨_, rfl⟩⟩
          have nf' : Nice fun e => J - (f ((A j).out (own j H).length e :: own j H) - f (own j H)) := (Nice.const J).sub (nf.sub (Nice.const _))
          rw [setIntegral_congr_fun (fit_meas H) (g := fun ω => J - (f ((A j).out (own j H).length (ω j) :: own j H) - f (own j H))) fun ω hω => by
            dsimp only; rw [own_next, hist_eq ω hω, ite_eq_left hr, cut_short hl.le, cut_short (by rw [List.length_cons]; omega), List.length_cons]; push_cast; ring]
          rw [box_int (fun i => ν i (b i)) H j nf', hj, integral_sub (Nice.const J).int.integrableOn (nf.sub (Nice.const _)).int.integrableOn, setIntegral_const, smul_eq_mul]
          refine mul_nonneg (rest_nonneg _ _ _) ?_
          rcases (measureReal_nonneg (μ := ν j false) (s := (A j).at_ (own j H))).eq_or_lt with h3 | h3
          · rw [← h3, zero_mul, setIntegral_measure_zero _ ((measureReal_eq_zero_iff (measure_ne_top _ _)).1 h3.symm), sub_zero]
          · linarith [hJ _ hl h3]
        · refine setIntegral_nonneg (fit_meas H) fun ω hω => ?_
          rw [own_next, hist_eq ω hω, ite_eq_left hr, cut_long (not_lt.1 hl), List.length_cons]; push_cast; linarith
      · rw [setIntegral_eq_zero_of_forall_eq_zero fun ω hω => by rw [own_next, hist_eq ω hω, ite_eq_right hr]; ring]
    rw [integral_sub (((n2 _).sub (n2 _)).smul J).int ((n1 _).sub (n1 _)).int, integral_const_mul, integral_sub (n2 _).int (n2 _).int, integral_sub (n1 _).int (n1 _).int] at key
    linarith

/-- **Two worlds that differ in one skill.** `b` is a world where `j` is a dud; in the other, `j` is good. `F` is an event of the history with at most `n` practices of `j`. For any agent and any `c`: to make `F` likely in the first world and unlikely in the second takes practices of `j` in the first. -/
theorem must_pay {b : I → Bool} {j : I} (hj : b j = false) {n : ℕ} {J : ℝ} (hJ0 : 0 ≤ J) (hJ : Hides (A j) (ν j true) (ν j false) n J) (t : ℕ) {F : Set (List ((I × Bool) × O))} (hF : ∀ H ∈ F, (own j H).length ≤ n) {c : ℝ} (hc : 0 < c) :
    (Measure.pi fun i => ν i (b i)).real {ω | hist (sees A) σ ω t ∈ F} * (1 + Real.log c) ≤
      J * ∫ ω, ((own j (hist (sees A) σ ω t)).length : ℝ) ∂Measure.pi (fun i => ν i (b i)) + c * (Measure.pi fun i => ν i (Function.update b j true i)).real {ω | hist (sees A) σ ω t ∈ F} + Real.exp (-1) := by
  set b' := Function.update b j true with hb'
  set μ := Measure.pi fun i => ν i (b i)
  set μ' := Measure.pi fun i => ν i (b' i)
  set f := ev (A j) (ν j true) (ν j false) with hf
  -- the likelihood ratio the other way round does not grow in the mean
  set ρ : List O → ℝ := fun h => (ν j true).real ((A j).at_ h) / (ν j false).real ((A j).at_ h) with hρ
  have hρ0 : ∀ h, 0 ≤ ρ h := fun h => div_nonneg measureReal_nonneg measureReal_nonneg
  have one : ∀ k, (ν j k).real ((A j).at_ []) = 1 := fun k => probReal_univ
  have small : ∫ ω, ρ (cut n (own j (hist (sees A) σ ω t))) ∂μ ≤ 1 := by
    have h1 := climb (A := A) (σ := σ) (ν := ν) hj ρ n (J := 0) le_rfl (fun h _ hD => ?_) t
    · rw [zero_mul, add_zero, hρ] at h1; dsimp only at h1; rwa [one, one, div_one] at h1
    obtain ⟨C, hC⟩ := (Set.finite_range fun o => |ρ (o :: h)|).bddAbove
    have nf : Nice fun e => ρ ((A j).out h.length e :: h) := ⟨(measurable_of_countable fun o => ρ (o :: h)).comp ((A j).out_meas _), C, fun e => hC ⟨_, rfl⟩⟩
    rw [integral_sub nf.int.integrableOn (Nice.const _).int.integrableOn, setIntegral_const, smul_eq_mul, zero_mul, show (ν j false).real ((A j).at_ h) * ρ h = ∫ e in (A j).at_ h, (1 : ℝ) ∂ν j true by
      rw [setIntegral_const, smul_eq_mul, mul_one, hρ]; dsimp only; field_simp]
    refine sub_nonpos.2 (split_two h nf.int.integrableOn (Nice.const 1).int.integrableOn fun o => ?_)
    rw [setIntegral_congr_fun (Skill.at_meas _) (g := fun _ => ρ (o :: h)) fun e he => by dsimp only; rw [show (A j).out h.length e = o from he.2], setIntegral_const, setIntegral_const, smul_eq_mul, smul_eq_mul, mul_one, hρ]
    dsimp only
    rcases (measureReal_nonneg (μ := ν j false) (s := (A j).at_ (o :: h))).eq_or_lt with h3 | h3
    · rw [← h3, zero_mul]; exact measureReal_nonneg
    · exact le_of_eq (by field_simp)
  have n1 : Nice fun ω : ∀ i, E i => f (cut n (own j (hist (sees A) σ ω t))) := hist_fun t fun H => f (cut n (own j H))
  have n2 : Nice fun ω : ∀ i, E i => ρ (cut n (own j (hist (sees A) σ ω t))) := hist_fun t fun H => ρ (cut n (own j H))
  have n3 : ∀ x y : ℝ, Nice fun ω : ∀ i, E i => if hist (sees A) σ ω t ∈ F then x else y := fun x y => hist_fun t fun H => if H ∈ F then x else y
  have key : 0 ≤ ∫ ω, (f (cut n (own j (hist (sees A) σ ω t))) + Real.exp (-1) * ρ (cut n (own j (hist (sees A) σ ω t))) - if hist (sees A) σ ω t ∈ F then 1 + Real.log c else 0) ∂μ + ∫ ω, (if hist (sees A) σ ω t ∈ F then c else 0) ∂μ' := by
    refine over_two (A := A) (σ := σ) t ((n1.add (n2.smul _)).sub (n3 _ _)) (n3 _ _) fun ω0 => ?_
    set H := hist (sees A) σ ω0 t with hH
    have hist_eq : ∀ ω ∈ fit A H, hist (sees A) σ ω t = H := fun ω hω => by
      have : ω ∈ {ω | hist (sees A) σ ω t = hist (sees A) σ ω0 t} := by rw [cell]; exact hω
      exact this
    rw [setIntegral_congr_fun (fit_meas H) (g := fun _ => f (cut n (own j H)) + Real.exp (-1) * ρ (cut n (own j H)) - if H ∈ F then 1 + Real.log c else 0) fun ω hω => by dsimp only; rw [hist_eq ω hω],
      setIntegral_congr_fun (fit_meas H) (f := fun ω => if hist (sees A) σ ω t ∈ F then c else 0) (g := fun _ => if H ∈ F then c else 0) fun ω hω => by dsimp only; rw [hist_eq ω hω]]
    rw [box_int (fun i => ν i (b i)) H j (Nice.const (f (cut n (own j H)) + Real.exp (-1) * ρ (cut n (own j H)) - if H ∈ F then 1 + Real.log c else 0)), box_int (fun i => ν i (b' i)) H j (Nice.const (if H ∈ F then c else 0))]
    have h2 : rest A (fun i => ν i (b' i)) H j = rest A (fun i => ν i (b i)) H j := prod_congr rfl fun i hi => by dsimp only; rw [hb', Function.update_of_ne (ne_of_mem_erase hi)]
    rw [h2, ← mul_add, hj, show b' j = true by rw [hb', Function.update_self], setIntegral_const, setIntegral_const, smul_eq_mul, smul_eq_mul]
    refine mul_nonneg (rest_nonneg _ _ _) ?_
    have he := Real.exp_pos (-1)
    by_cases hHF : H ∈ F
    · rw [ite_eq_left hHF, ite_eq_left hHF, cut_short (hF H hHF)]
      have hG : 0 ≤ (ν j true).real ((A j).at_ (own j H)) := measureReal_nonneg
      have hρH := mul_nonneg he.le (hρ0 (own j H))
      rcases (measureReal_nonneg (μ := ν j false) (s := (A j).at_ (own j H))).eq_or_lt with h3 | h3
      · rw [← h3, zero_mul, zero_add]; exact mul_nonneg hG hc.le
      rcases hG.eq_or_lt with h4 | h4
      · -- a dud cannot have shown what a good skill cannot, before `n` practices
        exfalso
        have : ∀ h : List O, h.length ≤ n → 0 < (ν j false).real ((A j).at_ h) → 0 < (ν j true).real ((A j).at_ h) := fun h => by
          cases h with
          | nil => exact fun _ _ => by rw [one]; exact one_pos
          | cons o h => exact fun hl hD => (hJ h (by rw [List.length_cons] at hl; omega) (hD.trans_le (at_le o h))).1 o hD
        exact absurd h4 (this _ (hF H hHF) h3).ne
      set g := (ν j true).real ((A j).at_ (own j H))
      set d := (ν j false).real ((A j).at_ (own j H))
      have h5 : f (own j H) = Real.log d - Real.log g := by rw [hf, ev, Real.log_div h3.ne' h4.ne']
      have h6 := Real.log_le_sub_one_of_pos (show 0 < c * g / d from div_pos (mul_pos hc h4) h3)
      rw [Real.log_div (mul_pos hc h4).ne' h3.ne', Real.log_mul hc.ne' h4.ne'] at h6
      have h7 := mul_le_mul_of_nonneg_left h6 h3.le
      have h8 : d * (c * g / d - 1) = c * g - d := by field_simp
      have h9 := mul_nonneg h3.le hρH
      rw [h5]; rw [h8] at h7; linarith
    · rw [ite_eq_right hHF, ite_eq_right hHF, sub_zero, mul_zero, add_zero]
      rcases (measureReal_nonneg (μ := ν j false) (s := (A j).at_ (own j H))).eq_or_lt with h3 | h3
      · rw [← h3, zero_mul]
      refine mul_nonneg h3.le ?_
      have h4 : 0 < (ν j false).real ((A j).at_ (cut n (own j H))) := h3.trans_le (measureReal_mono (cut_at (A j) n _))
      rcases (measureReal_nonneg (μ := ν j true) (s := (A j).at_ (cut n (own j H)))).eq_or_lt with h5 | h5
      · rw [hf, ev, hρ]; dsimp only; rw [← h5]; simp
      · have h6 : f (cut n (own j H)) = - Real.log (ρ (cut n (own j H))) := by rw [hf, ev, hρ, ← Real.log_inv, inv_div]
        have h7 : 0 < ρ (cut n (own j H)) := div_pos h5 h4
        have h8 := Real.log_le_sub_one_of_pos (mul_pos he h7)
        rw [Real.log_mul he.ne' h7.ne', Real.log_exp] at h8
        rw [h6]; linarith
  have two : ∀ (ρ : Measure (∀ i, E i)) [IsProbabilityMeasure ρ] (x : ℝ), ∫ ω, (if hist (sees A) σ ω t ∈ F then x else 0) ∂ρ = ρ.real {ω | hist (sees A) σ ω t ∈ F} * x := fun ρ _ x => by
    have hm : MeasurableSet {ω : ∀ i, E i | hist (sees A) σ ω t ∈ F} := by
      let _ : MeasurableSpace (List ((I × Bool) × O)) := ⊤
      exact Price.hist_meas (A := A) (σ := σ) t (show MeasurableSet F from trivial)
    rw [← smul_eq_mul, ← setIntegral_const, ← integral_indicator hm]
    exact integral_congr_ae (ae_of_all _ fun ω => by by_cases h : hist (sees A) σ ω t ∈ F <;> simp [Set.indicator, h])
  rw [integral_sub (n1.add (n2.smul _)).int (n3 _ _).int, integral_add n1.int (n2.smul _).int, integral_const_mul, two μ, two μ'] at key
  have h1 := climb (A := A) (σ := σ) (ν := ν) hj f n hJ0 (fun h hl hD => (hJ h hl hD).2) t
  have h2 : f [] = 0 := by rw [hf, ev, one, one]; simp
  have h3 := mul_le_mul_of_nonneg_left small (Real.exp_pos (-1)).le
  rw [h2, zero_add] at h1
  linarith

/-- An agent that in the good world seldom stops before `n` practices makes many in the world where the skill is a dud. -/
lemma must_try {b : I → Bool} {j : I} (hj : b j = false) {J : ℝ} (hJ0 : 0 < J) {n : ℕ} (hJ : Hides (A j) (ν j true) (ν j false) (n - 1) J) (t : ℕ) {δ : ℝ} (hδ : 0 < δ)
    (hF : (Measure.pi fun i => ν i (Function.update b j true i)).real {ω | (own j (hist (sees A) σ ω t)).length < n} ≤ δ) :
    min ((n : ℝ) / 2) ((Real.log (1 / (2 * δ)) / 2 - Real.exp (-1)) / J) ≤ ∫ ω, ((own j (hist (sees A) σ ω t)).length : ℝ) ∂Measure.pi (fun i => ν i (b i)) := by
  set μ := Measure.pi fun i => ν i (b i)
  set F : Set (List ((I × Bool) × O)) := {H | (own j H).length < n}
  have nl : Nice fun ω : ∀ i, E i => ((own j (hist (sees A) σ ω t)).length : ℝ) := hist_fun t fun H => ((own j H).length : ℝ)
  rcases le_total (1 / 2) (μ.real {ω | hist (sees A) σ ω t ∈ F}) with h | h
  · refine (min_le_right _ _).trans ?_
    rw [div_le_iff₀ hJ0]
    have h1 := must_pay (A := A) (σ := σ) hj hJ0.le hJ t (F := F) (fun H hH => by have : (own j H).length < n := hH; omega) (c := 1 / (2 * δ)) (by positivity)
    have h2 : 1 / (2 * δ) * (Measure.pi fun i => ν i (Function.update b j true i)).real {ω | hist (sees A) σ ω t ∈ F} ≤ 1 / 2 :=
      (mul_le_mul_of_nonneg_left hF (by positivity)).trans (le_of_eq (by field_simp))
    rcases le_total 0 (1 + Real.log (1 / (2 * δ))) with h3 | h3
    · have := mul_le_mul_of_nonneg_right h h3
      linarith
    · have h4 : 0 ≤ J * ∫ ω, ((own j (hist (sees A) σ ω t)).length : ℝ) ∂μ := mul_nonneg hJ0.le (integral_nonneg fun ω => Nat.cast_nonneg _)
      linarith [Real.exp_pos (-1)]
  · refine (min_le_left _ _).trans ?_
    have hm : MeasurableSet {ω : ∀ i, E i | hist (sees A) σ ω t ∈ F} := by
      let _ : MeasurableSpace (List ((I × Bool) × O)) := ⊤
      exact Price.hist_meas (A := A) (σ := σ) t (show MeasurableSet F from trivial)
    have h1 : ∫ ω, {ω | hist (sees A) σ ω t ∈ F}ᶜ.indicator (fun _ => (n : ℝ)) ω ∂μ ≤ ∫ ω, ((own j (hist (sees A) σ ω t)).length : ℝ) ∂μ := by
      refine integral_mono ((Nice.const (n : ℝ)).int.indicator hm.compl) nl.int fun ω => ?_
      by_cases h2 : hist (sees A) σ ω t ∈ F
      · rw [Set.indicator_of_notMem (by simpa using h2)]; exact Nat.cast_nonneg _
      · rw [Set.indicator_of_mem h2]; exact_mod_cast not_lt.1 h2
    rw [integral_indicator hm.compl, setIntegral_const, smul_eq_mul, probReal_compl_eq_one_sub hm] at h1
    have h2 : (n : ℝ) * (1 / 2) ≤ n * (1 - μ.real {ω | hist (sees A) σ ω t ∈ F}) := mul_le_mul_of_nonneg_left (by linarith) (Nat.cast_nonneg n)
    linarith

/-- **No agent does without telling the duds.** Skill `s` loses `a` for ever. In the world without a good skill every practice loses at least `d > a`. In the world where only `j` is good, nothing better than `a` comes before `n j` practices of it, and then something that saves `g` per episode. An agent, of whatever kind, that loses at most `R` in each of these worlds has
`R ≥ (d - a) ∑ j, min (n j / 2) ((log (g N / (2 R)) / 2 - 1 / e) / J j)`: about `1 / J` practices for every dud, times the log of what the life is worth over what the agent loses. -/
theorem no_better (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a d g R : ℝ} (hs : ∀ h, best s h = a) (hs' : ∀ k e, (A s).loss k e = a) (hd : ∀ i ≠ s, ∀ᵐ e ∂ν i false, ∀ k, d ≤ (A i).loss k e) (had : a < d)
    {n : I → ℕ} (hn : ∀ i ≠ s, ∀ᵐ e ∂ν i true, (∀ k < n i, a ≤ (A i).loss k e) ∧ (∀ k < n i, a ≤ best i (shown (A i) e k)) ∧ ∃ k, (A i).loss k e ≤ a - g) (hg : 0 < g)
    {J : I → ℝ} (hJ0 : ∀ i, 0 < J i) (hJ : ∀ i ≠ s, Hides (A i) (ν i true) (ν i false) (n i - 1) (J i)) {N : ℕ} (hN : 0 < N) (hR : 0 < R)
    (h0 : behind A best (Measure.pi fun i => ν i false) σ N ≤ R) (h1 : ∀ j ≠ s, behind A best (Measure.pi fun i => ν i (Function.update (fun _ => false) j true i)) σ N ≤ R) :
    (d - a) * ∑ j ∈ univ.erase s, min ((n j : ℝ) / 2) ((Real.log (g * N / (2 * R)) / 2 - Real.exp (-1)) / J j) ≤ R := by
  have : Nonempty I := ⟨s⟩
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B := fun i => (hS i).mem
  have at_own : ∀ (ω : ∀ i, E i) t i, ω i ∈ (A i).at_ (own i (hist (sees A) σ ω t)) := fun ω t i => by
    have h2 : ω ∈ {ω' | hist (sees A) σ ω' t = hist (sees A) σ ω t} := rfl
    rw [cell] at h2; exact h2 i (Set.mem_univ i)
  have fl : ∀ (ω : ∀ i, E i) i k, floor A ω ≤ (A i).loss k (ω i) := fun ω i k => ciInf_le (f := fun p : I × ℕ => loses A p.1 p.2 ω) ⟨0, by rintro _ ⟨p, rfl⟩; exact (A _).loss_nonneg _ _⟩ (i, k)
  have above : ∀ ω t, floor A ω ≤ lost A best σ ω t := fun ω t => by
    rw [lost, cost]; split_ifs
    · exact fl ω _ _
    · exact (hS _).real _ _ (at_own ω t _) _ ((fl ω s 0).trans ((A s).loss_le _ _)) fun k => fl ω _ k
  have len_mono : ∀ ω i {t t'}, t ≤ t' → (own i (hist (sees A) σ ω t)).length ≤ (own i (hist (sees A) σ ω t')).length := fun ω i t t' h =>
    monotone_nat_of_le_succ (f := fun t => (own i (hist (sees A) σ ω t)).length) (fun t => by rw [own_next]; split_ifs <;> simp) h
  -- the world without a good skill
  have all : ∀ᵐ ω ∂Measure.pi (fun i => ν i false), ∀ i ≠ s, ∀ k, d ≤ (A i).loss k (ω i) := by
    refine ae_all_iff.2 fun i => Filter.eventually_imp_distrib_left.2 fun hi => ?_
    exact (measurePreserving_eval (fun i => ν i false) i).quasiMeasurePreserving.ae (p := fun e => ∀ k, d ≤ (A i).loss k e) (hd i hi)
  have nl : ∀ t j, Nice fun ω : ∀ i, E i => ((own j (hist (sees A) σ ω t)).length : ℝ) := fun t j => hist_fun t fun H => ((own j H).length : ℝ)
  have pay : ∀ t, (d - a) * ∑ j ∈ univ.erase s, (∫ ω, ((own j (hist (sees A) σ ω (t + 1))).length : ℝ) ∂Measure.pi (fun i => ν i false) - ∫ ω, ((own j (hist (sees A) σ ω t)).length : ℝ) ∂Measure.pi (fun i => ν i false)) ≤ ∫ ω, (lost A best σ ω t - floor A ω) ∂Measure.pi (fun i => ν i false) := fun t => by
    have h2 : ∀ j, ∫ ω, ((own j (hist (sees A) σ ω (t + 1))).length : ℝ) ∂Measure.pi (fun i => ν i false) - ∫ ω, ((own j (hist (sees A) σ ω t)).length : ℝ) ∂Measure.pi (fun i => ν i false) = ∫ ω, (((own j (hist (sees A) σ ω (t + 1))).length : ℝ) - (own j (hist (sees A) σ ω t)).length) ∂Measure.pi (fun i => ν i false) := fun j => (integral_sub (nl _ j).int (nl _ j).int).symm
    simp_rw [h2]
    have nd : ∀ j, Nice fun ω : ∀ i, E i => ((own j (hist (sees A) σ ω (t + 1))).length : ℝ) - (own j (hist (sees A) σ ω t)).length := fun j => (nl _ j).sub (nl _ j)
    rw [← integral_finsetSum _ fun j _ => (nd j).int, ← integral_const_mul]
    refine integral_mono_ae ((Nice.sum fun j _ => nd j).smul _).int ((lost_nice (A := A) hbest t).sub floor_nice).int (all.mono fun ω hω => ?_)
    dsimp only
    have h3 : ∀ j, (((own j (hist (sees A) σ ω (t + 1))).length : ℝ) - (own j (hist (sees A) σ ω t)).length) = if σ (hist (sees A) σ ω t) = (j, true) then 1 else 0 := fun j => by
      rw [own_next]; split_ifs <;> simp
    simp_rw [h3]
    have h4 : floor A ω ≤ a := (fl ω s 0).trans (hs' 0 _).le
    obtain ⟨i, q, hm⟩ : ∃ i q, σ (hist (sees A) σ ω t) = (i, q) := ⟨_, _, rfl⟩
    rw [hm]
    by_cases hi : i = s
    · rw [sum_eq_zero fun j hj => ite_eq_right fun h5 => ne_of_mem_erase hj (by rw [← hi]; exact (congrArg Prod.fst h5).symm), mul_zero]
      exact sub_nonneg.2 (above ω t)
    · have h5 : ∑ j ∈ univ.erase s, (if (i, q) = (j, true) then (1 : ℝ) else 0) ≤ 1 := by
        refine (sum_le_sum (g := fun j => if i = j then (1 : ℝ) else 0) fun j _ => ?_).trans (by rw [sum_ite_eq]; split_ifs <;> norm_num)
        by_cases h6 : (i, q) = (j, true)
        · rw [ite_eq_left h6, ite_eq_left (congrArg Prod.fst h6)]
        · rw [ite_eq_right h6]; split_ifs <;> norm_num
      have h6 : d ≤ lost A best σ ω t := by
        rw [lost, cost, hm]; dsimp only; split_ifs
        · exact hω i hi _
        · exact (hS i).real _ _ (at_own ω t i) d ((hω i hi 0).trans ((A i).loss_le _ _)) (hω i hi)
      have h7 := mul_le_mul_of_nonneg_left h5 (sub_nonneg.2 had.le)
      linarith
  have total : (d - a) * ∑ j ∈ univ.erase s, ∫ ω, ((own j (hist (sees A) σ ω N)).length : ℝ) ∂Measure.pi (fun i => ν i false) ≤ R := by
    refine le_trans (le_of_eq ?_) ((sum_le_sum fun t _ => pay t).trans h0)
    rw [← mul_sum, sum_comm]
    congr 1
    refine sum_congr rfl fun j _ => ?_
    rw [sum_range_sub (fun t => ∫ ω, ((own j (hist (sees A) σ ω t)).length : ℝ) ∂Measure.pi (fun i => ν i false))]
    have h2 : ∀ ω : ∀ i, E i, own j (hist (sees A) σ ω 0) = [] := fun ω => rfl
    simp [h2]
  refine le_trans (mul_le_mul_of_nonneg_left (sum_le_sum fun j hj => ?_) (sub_nonneg.2 had.le)) total
  have hjs := ne_of_mem_erase hj
  have h2 := must_try (A := A) (σ := σ) (ν := ν) (b := fun _ => false) (j := j) rfl (hJ0 j) (hJ j hjs) N (δ := R / (g * N)) (by positivity) ?_
  · rwa [show 1 / (2 * (R / (g * N))) = g * N / (2 * R) by field_simp] at h2
  -- the world where `j` is good
  set b := Function.update (fun _ : I => false) j true with hb
  set μ := Measure.pi fun i => ν i (b i) with hμ
  set F : Set (∀ i, E i) := {ω | (own j (hist (sees A) σ ω N)).length < n j} with hF
  have hm : MeasurableSet F := by
    let _ : MeasurableSpace (List ((I × Bool) × O)) := ⊤
    exact Price.hist_meas (A := A) (σ := σ) N (show MeasurableSet {H | (own j H).length < n j} from trivial)
  have world : ∀ᵐ ω ∂μ, (∀ i ≠ s, i ≠ j → ∀ k, d ≤ (A i).loss k (ω i)) ∧ ((∀ k < n j, a ≤ (A j).loss k (ω j)) ∧ (∀ k < n j, a ≤ best j (shown (A j) (ω j) k)) ∧ ∃ k, (A j).loss k (ω j) ≤ a - g) := by
    refine Filter.Eventually.and (ae_all_iff.2 fun i => Filter.eventually_imp_distrib_left.2 fun hi => Filter.eventually_imp_distrib_left.2 fun hij => ?_) ?_
    · exact (measurePreserving_eval (fun i => ν i (b i)) i).quasiMeasurePreserving.ae (p := fun e => ∀ k, d ≤ (A i).loss k e) (by rw [hb, Function.update_of_ne hij]; exact hd i hi)
    · exact (measurePreserving_eval (fun i => ν i (b i)) j).quasiMeasurePreserving.ae (p := fun e => (∀ k < n j, a ≤ (A j).loss k e) ∧ (∀ k < n j, a ≤ best j (shown (A j) e k)) ∧ ∃ k, (A j).loss k e ≤ a - g) (by rw [hb, Function.update_self]; exact hn j hjs)
  have each : ∀ t ∈ range N, μ.real F * g ≤ ∫ ω, (lost A best σ ω t - floor A ω) ∂μ := fun t ht => by
    rw [← smul_eq_mul, ← setIntegral_const, ← integral_indicator hm]
    refine integral_mono_ae ((Nice.const g).int.indicator hm) ((lost_nice (A := A) hbest t).sub floor_nice).int (world.mono fun ω hω => ?_)
    dsimp only
    by_cases hωF : ω ∈ F
    swap
    · rw [Set.indicator_of_notMem hωF]; exact sub_nonneg.2 (above ω t)
    rw [Set.indicator_of_mem hωF]
    obtain ⟨h3, h4, h5, k0, h6⟩ := hω
    have h7 : (own j (hist (sees A) σ ω t)).length < n j := (len_mono ω j (mem_range.1 ht).le).trans_lt hωF
    have h8 := (fl ω j k0).trans h6
    have h9 : a ≤ lost A best σ ω t := by
      obtain ⟨i, q, hm⟩ : ∃ i q, σ (hist (sees A) σ ω t) = (i, q) := ⟨_, _, rfl⟩
      rw [lost, cost, hm]; dsimp only
      by_cases his : i = s
      · subst his; split_ifs; exacts [(hs' _ _).ge, (hs _).ge]
      by_cases hij : i = j
      · subst hij; split_ifs
        · exact h4 _ h7
        · have := h5 _ h7
          rwa [shown_at (at_own ω t i)] at this
      · split_ifs
        · exact had.le.trans (h3 i his hij _)
        · exact had.le.trans ((hS i).real _ _ (at_own ω t i) d ((h3 i his hij 0).trans ((A i).loss_le _ _)) (h3 i his hij))
    linarith
  have h3 := (sum_le_sum each).trans (h1 j hjs)
  rw [sum_const, card_range, nsmul_eq_mul] at h3
  rw [le_div_iff₀ (by positivity)]; linarith

end Must

/-! ### How often a good skill is left for the steady one -/

section Dropped
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}

/-- Episode `t` is lived by the steady skill `s`, though the best state of skill `j` would save `g`. -/
def missed (A : ∀ i, Skill (E i) O B) (best : I → List O → ℝ) (T : I → ℕ) (r : List ((I × Bool) × O) → I × Bool) (s j : I) (a g : ℝ) (t : ℕ) : Set (∀ i, E i) :=
  {ω | r (hist (sees A) r ω t) = (s, false) ∧ Grain.low (A j) (best j) (T j) (ω j) ≤ a - g}

/-- **The rule sets its own error level, under its belief.** Whatever the belief `Q`: the chance that an episode is lived by the steady skill while skill `j` would save `g` is at most `exp (T / N) L / (g N)`. It is the chance of both, not the chance given that the skill is good. -/
theorem dropped_belief {Q : Measure (∀ i, E i)} [IsProbabilityMeasure Q] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a g : ℝ} (hs : ∀ h, best s h = a) (hg : 0 < g) {N : ℕ} (hN : 0 < N)
    {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A Q (N / (N + 1)) best) r) (j : I) (t : ℕ) : Q.real (missed A best T r s j a g t) ≤ Real.exp (T j / N) * L j / (g * N) := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  obtain ⟨-, h1, -⟩ := life_discount hN
  have h0 : (0 : ℝ) < N / (N + 1) := by positivity
  have hsize := life_pow_le (T := T j) hN
  set β : ℝ := N / (N + 1)
  obtain ⟨n1, h2⟩ := news_hope (Q := Q) h0 h1 hB hS j r t
  have h3 := mul_meas_ge_le_integral_of_nonneg (μ := Q) (ae_of_all _ fun ω => le_max_left 0 (news A Q β best (hist (sees A) r ω t) j - Grain.low (A j) (best j) (T j) (ω j))) n1.int g
  have h4 : Q.real (missed A best T r s j a g t) ≤ Q.real {ω | g ≤ max 0 (news A Q β best (hist (sees A) r ω t) j - Grain.low (A j) (best j) (T j) (ω j))} := measureReal_mono fun ω hω => by
    have h5 := hr.live (hist (sees A) r ω t) (by rw [hω.1])
    have h6 := hr.least (hist (sees A) r ω t) j
    rw [hω.1] at h5 h6; dsimp only at h5 h6; rw [hs] at h5
    have h7 := hω.2
    change g ≤ max 0 _
    rw [le_max_iff]; right; linarith
  have hL : 0 ≤ L j := by
    have := (A j).prob; obtain ⟨e⟩ := nonempty_of_isProbabilityMeasure (A j).law
    exact (sum_nonneg fun k _ => (A j).loss_nonneg k e).trans ((hS j).cost e)
  rw [le_div_iff₀ (by positivity)]
  have h5 := mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_left h4 hg.le).trans (h3.trans h2)) hN'.le
  have h6 := mul_le_mul_of_nonneg_right hsize hL
  calc _ = N * (g * Q.real (missed A best T r s j a g t)) := by ring
    _ ≤ N * (L j * (1 - β) / β ^ T j) := h5
    _ = N * ((1 - β) / β ^ T j) * L j := by ring
    _ ≤ _ := h6

/-- **And in the true world**, where the kinds are `b` and `j` is good: the odds enter, and the chance `1 / C` that the skill looked like a dud. -/
theorem dropped_true {ν : ∀ i, Bool → Measure (E i)} [hν : ∀ i k, IsProbabilityMeasure (ν i k)] {m : (I → Bool) → ℝ} (hB : 0 ≤ B) (hm : ∀ b, 0 < m b) [IsFiniteMeasure (drawn m ν)] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a g : ℝ} (hs : ∀ h, best s h = a) (hg : 0 < g)
    {j : I} {lo hi v u : ℝ} (hlo : 0 < lo) (ho : Odds m j lo hi) (hv : 0 < v) (hu : 0 ≤ u) (ht : Tells (A j) (ν j true) (ν j false) (T j) v u) {C : ℝ} (hC : 1 ≤ C) {N : ℕ} (hN : 0 < N)
    {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A (drawn m ν) (N / (N + 1)) best) r) {b : I → Bool} (hj : b j = true) (t : ℕ) :
    (Measure.pi fun i => ν i (b i)).real (missed A best T r s j a g t) ≤ Real.exp (T j / N) * (L j + 1 / lo * telling B (L j) v u C) / (g * N) + a / (g * C) := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hC0 : 0 < C := by linarith
  obtain ⟨-, h1, -⟩ := life_discount hN
  have h0 : (0 : ℝ) < N / (N + 1) := by positivity
  have hsize := life_pow_le (T := T j) hN
  set β : ℝ := N / (N + 1)
  set μ := Measure.pi fun i => ν i (b i)
  have hGm := news_mem (A := A) (Q := drawn m ν) h0.le h1 hB fun i => (hS i).mem
  set x : List ((I × Bool) × O) → ℝ := fun H => news A (drawn m ν) β best H (r H).1 with hx
  have hxa : ∀ H, 0 ≤ x H ∧ x H ≤ a := fun H => ⟨(hGm H _).1, (hr.least H s).trans ((hGm H s).2.trans (hs _).le)⟩
  have ha : 0 ≤ a := (hxa []).1.trans (hxa []).2
  obtain ⟨n1, h2⟩ := left_good hB hm hj hS hlo ho h0 h1 hC hv hu ht ha hxa (fun H => hr.least H j) r t
  have h3 := mul_meas_ge_le_integral_of_nonneg (μ := μ) (ae_of_all _ fun ω => le_max_left 0 (x (hist (sees A) r ω t) - Grain.low (A j) (best j) (T j) (ω j))) n1.int g
  have h4 : μ.real (missed A best T r s j a g t) ≤ μ.real {ω | g ≤ max 0 (x (hist (sees A) r ω t) - Grain.low (A j) (best j) (T j) (ω j))} := measureReal_mono fun ω hω => by
    have h5 := hr.live (hist (sees A) r ω t) (by rw [hω.1])
    have h6 : x (hist (sees A) r ω t) = a := by rw [hx]; dsimp only; rw [h5, hω.1]; exact hs _
    have h7 := hω.2
    change g ≤ max 0 _
    rw [le_max_iff]; right; linarith
  have hY : 0 ≤ L j + 1 / lo * telling B (L j) v u C := by
    obtain ⟨e⟩ := nonempty_of_isProbabilityMeasure (ν j true)
    have h3 : 0 ≤ L j := (spend_nonneg (go := fun _ => True) (T := T j) 0 e).trans (spend_le (hS j) 0 e)
    exact add_nonneg h3 (mul_nonneg (one_div_nonneg.2 hlo.le) (le_min h3 (mul_nonneg hB (div_nonneg (add_nonneg (Real.log_nonneg hC) hu) hv.le))))
  set Y := L j + 1 / lo * telling B (L j) v u C
  have h5 := (mul_le_mul_of_nonneg_left h4 hg.le).trans (h3.trans h2)
  have h6 := mul_le_mul_of_nonneg_right hsize hY
  have h7 : g * N * (Real.exp (T j / N) * Y / (g * N) + a / (g * C)) = Real.exp (T j / N) * Y + N * (a * (1 / C)) := by field_simp
  refine le_of_mul_le_mul_left ?_ (mul_pos hg hN')
  rw [h7]
  calc _ = N * (g * μ.real (missed A best T r s j a g t)) := by ring
    _ ≤ N * ((1 - β) / β ^ T j * Y + a * (1 / C)) := mul_le_mul_of_nonneg_left h5 hN'.le
    _ = N * ((1 - β) / β ^ T j) * Y + N * (a * (1 / C)) := by ring
    _ ≤ _ := by linarith

end Dropped

/-! ### A share that is not known -/

lemma evens_eq {I : Type*} [Fintype I] (b : I → Bool) : ((Fintype.card I).choose #{i | b i = true} : ℝ) * ((Fintype.card I + 1) * evens b) = 1 := by
  set s := #{i | b i = true} with hs
  obtain ⟨f, hf⟩ := Nat.exists_eq_add_of_le (show s ≤ Fintype.card I from card_le_univ _)
  have h1 : evens b = ∫ x in (0 : ℝ)..1, x ^ s * (1 - x) ^ f := by
    unfold evens; simp_rw [lots_eq, ← hs, hf, Nat.add_sub_cancel_left]
  have h2 := urn s f
  rw [h1, hf]; push_cast at h2 ⊢; exact h2

lemma evens_pos {I : Type*} [Fintype I] (b : I → Bool) : 0 < evens b := by
  refine lt_of_le_of_ne (evens_nonneg b) fun h => ?_
  have := evens_eq b
  rw [← h] at this; simp at this

/-- With a uniform share of good skills among `n`, the odds of one lie between `1 / n` and `n`, whatever the others are. -/
lemma evens_odds {I : Type*} [Fintype I] (j : I) : Odds (evens (I := I)) j (1 / Fintype.card I) (Fintype.card I) := fun b hj => by
  set n := Fintype.card I with hn
  set s := #{i | b i = true} with hs
  have hu : #{i | Function.update b j true i = true} = s + 1 := by
    rw [hs, ← card_insert_of_notMem (a := j) (s := univ.filter fun i => b i = true) (by simp [hj])]
    congr 1; ext i; by_cases h : i = j
    · subst h; simp
    · simp [h]
  have hsn : s + 1 ≤ n := by rw [← hu]; exact card_le_univ _
  have h1 := evens_eq b
  have h2 := evens_eq (Function.update b j true)
  rw [hu, ← hn] at h2; rw [← hs, ← hn] at h1
  have h3 : (n.choose (s + 1) : ℝ) * (s + 1) = n.choose s * (n - s) := by
    have := Nat.choose_succ_right_eq n s
    have h4 : ((n.choose (s + 1) * (s + 1) : ℕ) : ℝ) = (n.choose s * (n - s) : ℕ) := by exact_mod_cast this
    rw [Nat.cast_mul, Nat.cast_mul, Nat.cast_sub (by omega)] at h4; push_cast at h4; exact h4
  have hc : (0 : ℝ) < n.choose s := by exact_mod_cast Nat.choose_pos (by omega)
  have hn1 : (0 : ℝ) < n + 1 := by positivity
  have hs1 : (s : ℝ) + 1 ≤ n := by exact_mod_cast hsn
  set x := evens b
  set y := evens (Function.update b j true)
  have hx : 0 < x := evens_pos b
  have hy : 0 < y := evens_pos _
  -- the odds are `(s + 1) / (n - s)`
  have h5 : (n - s : ℝ) * y = (s + 1) * x := by
    have h6 : (n.choose s : ℝ) * (n + 1) * ((n - s) * y) = n.choose s * (n + 1) * ((s + 1) * x) := by
      calc (n.choose s : ℝ) * (n + 1) * ((n - s) * y) = (n.choose s * (n - s)) * ((n + 1) * y) := by ring
        _ = (s + 1) * (n.choose (s + 1) * ((n + 1) * y)) := by rw [← h3]; ring
        _ = (s + 1) * (n.choose s * ((n + 1) * x)) := by rw [h1, h2]
        _ = _ := by ring
    exact mul_left_cancel₀ (mul_pos hc hn1).ne' h6
  have h0 : (0 : ℝ) ≤ s := Nat.cast_nonneg s
  have hn0 : (0 : ℝ) < n := by linarith
  constructor
  · rw [one_div, inv_mul_le_iff₀ hn0]
    nlinarith
  · nlinarith

/-! ### A case in which everything holds: coins -/

section Coins
variable {n : ℕ}

/-- What practices after the first `n` showed. -/
def late (n : ℕ) (h : List Bool) : List Bool := h.take (h.length - n)

lemma late_mono (o : Bool) (h : List Bool) (ht : true ∈ late n h) : true ∈ late n (o :: h) := by
  unfold late at *
  by_cases hl : h.length ≤ n
  · rw [Nat.sub_eq_zero_of_le hl] at ht; simp at ht
  · rw [List.length_cons, show h.length + 1 - n = (h.length - n) + 1 by omega, List.take_succ_cons]; exact List.mem_cons_of_mem _ ht

/-- A skill whose first `n` practices each show a toss of a coin and lose 1. From then on it shows whether it is good: then it loses nothing, else 1 for ever. A course is `(is it good, the tosses)`. -/
noncomputable def tossed (n : ℕ) : Skill (Bool × (Fin n → Bool)) Bool 1 where
  law := (Measure.dirac false).prod (Measure.pi fun _ => Measure.dirac false)
  prob := inferInstance
  out k e := if h : k < n then e.2 ⟨k, h⟩ else e.1
  loss k e := if n ≤ k ∧ e.1 = true then 0 else 1
  out_meas _ := measurable_of_finite _
  loss_meas _ := measurable_of_finite _
  loss_nonneg _ _ := by split_ifs <;> norm_num
  loss_le _ _ := by split_ifs <;> norm_num

noncomputable def tossedBest (n : ℕ) (h : List Bool) : ℝ := if true ∈ late n h then 0 else 1

lemma tossed_late (e : Bool × (Fin n → Bool)) (k : ℕ) : true ∈ late n (shown (tossed n) e k) ↔ n < k ∧ e.1 = true := by
  induction k with
  | zero => simp [late, shown]
  | succ k ih =>
    have hl := (mem_shown (tossed n) e k).2
    by_cases hk : k < n
    · have : late n (shown (tossed n) e (k + 1)) = [] := by rw [late, (mem_shown (tossed n) e (k + 1)).2, show k + 1 - n = 0 by omega, List.take_zero]
      rw [this]; simp; omega
    · have : late n (shown (tossed n) e (k + 1)) = e.1 :: late n (shown (tossed n) e k) := by
        rw [late, late, shown, List.length_cons, hl, show k + 1 - n = (k - n) + 1 by omega, List.take_succ_cons]; simp [tossed, hk]
      rw [this, List.mem_cons, ih]
      constructor
      · rintro (h | h); exacts [⟨by omega, h.symm⟩, ⟨by omega, h.2⟩]
      · exact fun h => Or.inl h.2.symm

lemma tossed_course (n : ℕ) : Course (tossed n) (tossedBest n) (n + 1) (n + 1) where
  mem h := by unfold tossedBest; split_ifs <;> norm_num
  anti o h := by
    unfold tossedBest
    by_cases h1 : true ∈ late n h
    · rw [ite_eq_left h1, ite_eq_left (late_mono o h h1)]
    · rw [ite_eq_right h1]; split_ifs <;> norm_num
  real h e he c hc hl := by
    rw [tossedBest]
    split_ifs with h1
    · rw [← shown_at he, tossed_late] at h1
      have := hl n; simpa [tossed, h1.2] using this
    · exact hc
  saved k e := by
    rw [tossedBest]
    by_cases h1 : n ≤ k ∧ e.1 = true
    · rw [ite_eq_left ((tossed_late e (k + 1)).2 ⟨by omega, h1.2⟩)]; exact (tossed n).loss_nonneg k e
    · have : (tossed n).loss k e = 1 := ite_eq_right h1
      rw [this]; split_ifs <;> norm_num
  done k e := by
    by_cases hk : k < n + 1
    · exact ⟨k, hk, le_rfl⟩
    · refine ⟨n, by omega, ?_⟩
      have h1 : n ≤ k := by omega
      simp [tossed, h1]
  cost e := by
    refine (sum_le_sum fun k _ => (tossed n).loss_le k e).trans ?_
    simp

/-- The law of the courses of one kind: good or not, and the chance that a toss shows `true`. -/
noncomputable def tosses (n : ℕ) (k : Bool) (p : ℝ) : Measure (Bool × (Fin n → Bool)) := (Measure.dirac k).prod (Measure.pi fun _ => coin p)

lemma tosses_prob {p : ℝ} (hp : 0 ≤ p ∧ p ≤ 1) (k : Bool) : IsProbabilityMeasure (tosses n k p) := by
  have := coin_prob hp; unfold tosses; infer_instance

/-- The chance of one toss. -/
noncomputable def face (p : ℝ) (o : Bool) : ℝ := if o then p else 1 - p

/-- What is left open for each toss after `h`. -/
noncomputable def open_ (n : ℕ) : List Bool → Fin n → Set Bool
  | [] => fun _ => Set.univ
  | o :: h => fun k => if (k : ℕ) = h.length then {o} else open_ n h k

lemma open_cons (o : Bool) (h : List Bool) (k : Fin n) : open_ n (o :: h) k = if (k : ℕ) = h.length then {o} else open_ n h k := rfl

lemma open_univ (h : List Bool) (k : Fin n) (hk : h.length ≤ k) : open_ n h k = Set.univ := by
  induction h with
  | nil => rfl
  | cons o h ih => rw [List.length_cons] at hk; rw [open_cons, ite_eq_right (by omega), ih (by omega)]

lemma tossed_at (h : List Bool) (hl : h.length ≤ n) : (tossed n).at_ h = Set.univ ×ˢ Set.pi Set.univ (open_ n h) := by
  induction h with
  | nil => ext e; simp [Skill.at_, open_]
  | cons o h ih =>
    rw [List.length_cons] at hl
    rw [Skill.at_, ih (by omega)]
    ext e
    have ho : (tossed n).out h.length e = e.2 ⟨h.length, by omega⟩ := by simp [tossed, show h.length < n by omega]
    simp only [Set.mem_inter_iff, Set.mem_ofPred_eq, ho, Set.mem_prod, Set.mem_univ, true_and, Set.mem_pi, forall_const, open_cons]
    constructor
    · rintro ⟨h1, h2⟩ k
      split_ifs with hk
      · have : k = ⟨h.length, by omega⟩ := Fin.ext hk
        rw [this]; exact h2
      · exact h1 k
    · intro h1
      refine ⟨fun k => ?_, by simpa using h1 ⟨h.length, by omega⟩⟩
      by_cases hk : (k : ℕ) = h.length
      · rw [open_univ h k hk.ge]; trivial
      · have := h1 k; rwa [ite_eq_right hk] at this

lemma tosses_real {p : ℝ} (hp : 0 ≤ p ∧ p ≤ 1) (k : Bool) (h : List Bool) (hl : h.length ≤ n) : (tosses n k p).real ((tossed n).at_ h) = ∏ i, (coin p).real (open_ n h i) := by
  have := coin_prob hp
  rw [tossed_at h hl, tosses, measureReal_prod_prod, measureReal_def (Measure.pi _), Measure.pi_pi, ENNReal.toReal_prod]
  simp [measureReal_def]

lemma tosses_next {p : ℝ} (hp : 0 ≤ p ∧ p ≤ 1) (k o : Bool) (h : List Bool) (hl : h.length < n) : (tosses n k p).real ((tossed n).at_ (o :: h)) = face p o * (tosses n k p).real ((tossed n).at_ h) := by
  have := coin_prob hp
  rw [tosses_real hp k _ (by rw [List.length_cons]; omega), tosses_real hp k _ hl.le, ← mul_prod_erase univ _ (mem_univ (⟨h.length, hl⟩ : Fin n)), ← mul_prod_erase univ (fun i => (coin p).real (open_ n h i)) (mem_univ (⟨h.length, hl⟩ : Fin n)),
    open_univ h _ le_rfl, probReal_univ, one_mul]
  congr 1
  · rw [open_cons, ite_eq_left rfl, face]; cases o; exacts [(coin_real hp).2, (coin_real hp).1]
  · refine prod_congr rfl fun i hi => ?_
    rw [open_cons, ite_eq_right fun h1 => ne_of_mem_erase hi (Fin.ext h1)]

lemma face_pos {p : ℝ} (hp : 0 < p ∧ p < 1) (o : Bool) : 0 < face p o := by cases o; exacts [sub_pos.2 hp.2, hp.1]

lemma tosses_pos {p : ℝ} (hp : 0 < p ∧ p < 1) (k : Bool) (h : List Bool) (hl : h.length ≤ n) : 0 < (tosses n k p).real ((tossed n).at_ h) := by
  have := tosses_prob (n := n) ⟨hp.1.le, hp.2.le⟩ k
  induction h with
  | nil => rw [show (tossed n).at_ [] = Set.univ from rfl, probReal_univ]; exact one_pos
  | cons o h ih => rw [List.length_cons] at hl; rw [tosses_next ⟨hp.1.le, hp.2.le⟩ k o h (by omega)]; exact mul_pos (face_pos hp o) (ih (by omega))

/-- The evidence in one toss of a dud's coin `q` against a good skill's coin `p`, in the mean. -/
noncomputable def nats (q p : ℝ) : ℝ := q * Real.log (q / p) + (1 - q) * Real.log ((1 - q) / (1 - p))

lemma nats_pos {p q : ℝ} (hp : 0 < p ∧ p < 1) (hq : 0 < q ∧ q < 1) (h : p ≠ q) : 0 < nats q p := by
  have hq' := sub_pos.2 hq.2
  have hp' := sub_pos.2 hp.2
  have h1 := Real.log_lt_sub_one_of_pos (div_pos hp.1 hq.1) (by rw [ne_eq, div_eq_one_iff_eq hq.1.ne']; exact h)
  have h2 := Real.log_le_sub_one_of_pos (div_pos hp' hq')
  rw [← inv_div q p, Real.log_inv, inv_div] at h1
  rw [← inv_div (1 - q) (1 - p), Real.log_inv, inv_div] at h2
  have h3 := mul_lt_mul_of_pos_left h1 hq.1
  have h4 := mul_le_mul_of_nonneg_left h2 hq'.le
  have h5 : q * (p / q - 1) = p - q := by field_simp [hq.1.ne']
  have h6 : (1 - q) * ((1 - p) / (1 - q) - 1) = q - p := by field_simp [hq'.ne']; ring
  rw [nats]; linarith

lemma split_bool {μ : Measure (Bool × (Fin n → Bool))} [IsFiniteMeasure μ] (h : List Bool) (φ : Bool → ℝ) :
    ∫ e in (tossed n).at_ h, φ ((tossed n).out h.length e) ∂μ = μ.real ((tossed n).at_ (true :: h)) * φ true + μ.real ((tossed n).at_ (false :: h)) * φ false := by
  have h1 : (tossed n).at_ h = (tossed n).at_ (true :: h) ∪ (tossed n).at_ (false :: h) := by
    ext e; simp only [Skill.at_, Set.mem_union, Set.mem_inter_iff, Set.mem_ofPred_eq]
    cases (tossed n).out h.length e <;> simp
  have h2 : Disjoint ((tossed n).at_ (true :: h)) ((tossed n).at_ (false :: h)) := Set.disjoint_left.2 fun e h3 h4 => by have := h3.2.symm.trans h4.2; simp at this
  have go : ∀ o, ∫ e in (tossed n).at_ (o :: h), φ ((tossed n).out h.length e) ∂μ = μ.real ((tossed n).at_ (o :: h)) * φ o := fun o => by
    rw [setIntegral_congr_fun (Skill.at_meas _) (g := fun _ => φ o) fun e he => by dsimp only; rw [show (tossed n).out h.length e = o from he.2], setIntegral_const, smul_eq_mul]
  rw [h1, setIntegral_union h2 (Skill.at_meas _) (Integrable.of_finite).integrableOn (Integrable.of_finite).integrableOn, go, go]

variable {p q : ℝ} (hp : 0 < p ∧ p < 1) (hq : 0 < q ∧ q < 1)
include hp hq

lemma toss_step (o : Bool) (h : List Bool) (hl : h.length < n) : Real.log ((tosses n false q).real ((tossed n).at_ (o :: h)) / (tosses n true p).real ((tossed n).at_ (o :: h))) - Real.log ((tosses n false q).real ((tossed n).at_ h) / (tosses n true p).real ((tossed n).at_ h)) = Real.log (face q o / face p o) := by
  rw [tosses_next ⟨hq.1.le, hq.2.le⟩ false o h hl, tosses_next ⟨hp.1.le, hp.2.le⟩ true o h hl, mul_div_mul_comm, Real.log_mul (div_pos (face_pos hq o) (face_pos hp o)).ne' (div_pos (tosses_pos hq false h hl.le) (tosses_pos hp true h hl.le)).ne']; ring

/-- The evidence of the tosses: each adds `nats q p`; the practice after them settles it. -/
lemma tossed_tells {u : ℝ} (hu : ∀ o, Real.log (face q o / face p o) ≤ u) : Tells (tossed n) (tosses n true p) (tosses n false q) (n + 1) (nats q p) u := fun h hl hG hD => by
  have := tosses_prob (n := n) ⟨hq.1.le, hq.2.le⟩ false
  have := tosses_prob (n := n) ⟨hp.1.le, hp.2.le⟩ true
  set D := (tosses n false q).real ((tossed n).at_ h)
  rw [split_bool (μ := tosses n false q) h fun o => gain (tossed n) (tosses n true p) (tosses n false q) u o h]
  have hnu : nats q p ≤ u := by
    have h1 := mul_le_mul_of_nonneg_left (hu true) hq.1.le
    have h2 := mul_le_mul_of_nonneg_left (hu false) (sub_pos.2 hq.2).le
    simp only [face, ite_true, Bool.false_eq_true, ite_false] at h1 h2
    rw [nats]; linarith
  by_cases hn : h.length < n
  · have hg : ∀ o, gain (tossed n) (tosses n true p) (tosses n false q) u o h = Real.log (face q o / face p o) := fun o => by
      rw [gain, ite_eq_right (tosses_pos hp true (o :: h) (by rw [List.length_cons]; omega)).ne', toss_step hp hq o h hn, min_eq_right (hu o)]
    rw [hg, hg, tosses_next ⟨hq.1.le, hq.2.le⟩ false _ h hn, tosses_next ⟨hq.1.le, hq.2.le⟩ false _ h hn]
    simp only [face, ite_true, Bool.false_eq_true, ite_false, nats]
    exact le_of_eq (by ring)
  · -- the last practice: a dud shows `false`, which a good skill never does
    have hk : ∀ (k : Bool) (x : ℝ), 0 ≤ x ∧ x ≤ 1 → (tosses n k x).real ((tossed n).at_ ((!k) :: h)) = 0 := fun k x hx => by
      have := coin_prob hx
      refine (measureReal_eq_zero_iff (by have := tosses_prob (n := n) hx k; exact measure_ne_top _ _)).2 (measure_mono_null (t := {!k} ×ˢ Set.univ) (fun e he => ?_) ?_)
      · have : (tossed n).out h.length e = !k := he.2
        simp only [tossed, hn, dite_false] at this
        exact ⟨this, trivial⟩
      · rw [tosses, Measure.prod_prod, Measure.dirac_apply' _ (measurableSet_singleton _)]; cases k <;> simp
    have hk0 : (tosses n false q).real ((tossed n).at_ (true :: h)) = 0 := hk false q ⟨hq.1.le, hq.2.le⟩
    have h1 : (tosses n false q).real ((tossed n).at_ (false :: h)) = D := by
      have := split_bool (μ := tosses n false q) h fun _ => 1
      rw [setIntegral_const, smul_eq_mul, mul_one, mul_one, mul_one, hk0, zero_add] at this
      exact this.symm
    have hk1 : (tosses n true p).real ((tossed n).at_ (false :: h)) = 0 := hk true p ⟨hp.1.le, hp.2.le⟩
    rw [hk0, zero_mul, zero_add, h1, gain, ite_eq_left hk1, mul_comm]
    exact mul_le_mul_of_nonneg_left hnu measureReal_nonneg

lemma tossed_hides : Hides (tossed n) (tosses n true p) (tosses n false q) (n - 1) (nats q p) := fun h hl hD => by
  have hn : h.length < n := by omega
  have := tosses_prob (n := n) ⟨hq.1.le, hq.2.le⟩ false
  refine ⟨fun o _ => tosses_pos hp true (o :: h) (by rw [List.length_cons]; omega), ?_⟩
  rw [split_bool (μ := tosses n false q) h fun o => ev (tossed n) (tosses n true p) (tosses n false q) (o :: h) - ev (tossed n) (tosses n true p) (tosses n false q) h]
  simp only [ev]
  rw [toss_step hp hq _ h hn, toss_step hp hq _ h hn, tosses_next ⟨hq.1.le, hq.2.le⟩ false _ h hn, tosses_next ⟨hq.1.le, hq.2.le⟩ false _ h hn]
  simp only [face, ite_true, Bool.false_eq_true, ite_false, nats]
  exact le_of_eq (by ring)

omit hp hq

/-- The steady skill, on the same courses. -/
noncomputable def calm (n : ℕ) {a : ℝ} (ha : 0 ≤ a ∧ a ≤ 1) : Skill (Bool × (Fin n → Bool)) Bool 1 where
  law := (Measure.dirac false).prod (Measure.pi fun _ => Measure.dirac false)
  prob := inferInstance
  out _ _ := false
  loss _ _ := a
  out_meas _ := measurable_const
  loss_meas _ := measurable_const
  loss_nonneg _ _ := ha.1
  loss_le _ _ := ha.2

lemma calm_course (n : ℕ) {a : ℝ} (ha : 0 ≤ a ∧ a ≤ 1) : Course (calm n ha) (fun _ => a) 1 a :=
  ⟨fun _ => ha, fun _ _ => le_rfl, fun _ _ _ _ _ h => h 0, fun _ _ => le_rfl, fun _ _ => ⟨0, one_pos, le_rfl⟩, fun _ => by simp [calm]⟩

variable {K : ℕ} {a : ℝ}

/-- One steady skill and `K` that toss. -/
noncomputable def table (K n : ℕ) (ha : 0 ≤ a ∧ a ≤ 1) (i : Option (Fin K)) : Skill (Bool × (Fin n → Bool)) Bool 1 := if i = none then calm n ha else tossed n
noncomputable def tableBest (K n : ℕ) (a : ℝ) (i : Option (Fin K)) : List Bool → ℝ := if i = none then fun _ => a else tossedBest n

lemma table_course (ha : 0 ≤ a ∧ a ≤ 1) (i : Option (Fin K)) : Course (table K n ha i) (tableBest K n a i) (if i = none then 1 else n + 1) (if i = none then a else n + 1) := by
  unfold table tableBest; split_ifs; exacts [calm_course n ha, by exact_mod_cast tossed_course n]

lemma skip_none {inst : DecidableEq (Option (Fin K))} (f : Option (Fin K) → ℝ) : ∑ i ∈ univ.erase none, f i = ∑ j : Fin K, f (some j) := by
  have h1 := add_sum_erase univ f (mem_univ none)
  rw [Fintype.sum_option] at h1; linarith

/-- The world in which only skill `j` is good. -/
def only (j : Fin K) (i : Option (Fin K)) : Bool := decide (i = some j)

lemma one_good {inst : DecidableEq (Option (Fin K))} (j : Fin K) (i : Option (Fin K)) : @Function.update _ _ inst (fun _ => false) (some j) true i = only j i := by
  by_cases h : i = some j
  · subst h; rw [Function.update_self]; simp [only]
  · rw [Function.update_of_ne h]; simp [only, h]

/-- Good skills toss the coin `p`, duds the coin `q`. -/
noncomputable def sides (K n : ℕ) (p q : ℝ) (_ : Option (Fin K)) (k : Bool) : Measure (Bool × (Fin n → Bool)) := tosses n k (if k then p else q)

lemma sides_prob (hp : 0 < p ∧ p < 1) (hq : 0 < q ∧ q < 1) (i : Option (Fin K)) (k : Bool) : IsProbabilityMeasure (sides K n p q i k) := by
  unfold sides; cases k; exacts [tosses_prob ⟨hq.1.le, hq.2.le⟩ _, tosses_prob ⟨hp.1.le, hp.2.le⟩ _]

lemma tosses_kind {x : ℝ} (hx : 0 ≤ x ∧ x ≤ 1) (k : Bool) : ∀ᵐ e ∂tosses n k x, e.1 = k := by
  have := coin_prob hx
  exact Measure.quasiMeasurePreserving_fst.ae (p := fun g => g = k) (by rw [ae_dirac_iff (measurableSet_singleton k)])

/-- **Coins, from above.** One steady skill that loses `a < 1`, and `K` skills that lose 1 in each of `n` practices, while each shows a toss: of the coin `p` for a good skill, of `q` for a dud. The next practice shows if the skill is good. Which are good is not known, nor the share of them, which is uniform beforehand. In every true world least price loses at most the sum over the `K` skills of
`n + 1 + exp ((n + 1) / N) (n + 1 + (K + 1) tell N) + a` for a good one and `tell (a (N + 1) (K + 1) / (1 - a))` for a dud, with `tell C = min (n + 1) ((log C + u) / I)` and `I` the evidence of a toss in the mean, `nats q p`. -/
theorem coins (ha : 0 ≤ a ∧ a < 1) (hp : 0 < p ∧ p < 1) (hq : 0 < q ∧ q < 1) (hpq : p ≠ q) {u : ℝ} (hu0 : 0 ≤ u) (hu : ∀ o, Real.log (face q o / face p o) ≤ u) {N : ℕ} (hN : 0 < N) :
    let A := table K n ⟨ha.1, ha.2.le⟩
    ∃ _ : IsFiniteMeasure (drawn evens (sides K n p q)), ∃ r, Keeps (tableBest K n a) (news A (drawn evens (sides K n p q)) (N / (N + 1)) (tableBest K n a)) r ∧ ∀ b : Option (Fin K) → Bool,
      behind A (tableBest K n a) (Measure.pi fun i => sides K n p q i (b i)) r N ≤
        ∑ j : Fin K, if b (some j) = true then (n + 1 : ℝ) + Real.exp ((n + 1 : ℕ) / N) * (n + 1 + (K + 1) * telling 1 (n + 1) (nats q p) u N) + a else telling 1 (n + 1) (nats q p) u (limit a 1 N (K + 1)) := by
  intro A
  have hν : ∀ i k, IsProbabilityMeasure (sides K n p q i k) := sides_prob hp hq
  have hprob : IsProbabilityMeasure (drawn evens (sides K n p q)) := evens_prob
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hS := fun i => table_course (K := K) (n := n) ⟨ha.1, ha.2.le⟩ i
  obtain ⟨h0, h1, -⟩ := life_discount hN
  obtain ⟨r, hr⟩ := rule_had (A := A) (best := tableBest K n a) (drawn evens (sides K n p q)) h0 h1 zero_le_one fun i => (hS i).mem
  refine ⟨inferInstance, r, hr, fun b => ?_⟩
  have hcard : (Fintype.card (Option (Fin K)) : ℝ) = K + 1 := by simp
  have key := told_apart (A := A) (s := none) (a := a) (d := 1) (lo := fun _ => 1 / (K + 1)) (hi := fun _ => K + 1) (v := fun _ => nats q p) (u := fun _ => u) (C := N) zero_le_one evens_pos hS (fun h => by simp [tableBest]) ha.2
    (fun i hi => ?_) (fun _ => by positivity) (fun i _ => by have := evens_odds i; rwa [hcard] at this) (fun _ => nats_pos hp hq hpq) (fun _ => hu0) (fun i hi => ?_) (by exact_mod_cast hN) hN hr b
  · rw [skip_none] at key
    refine key.trans (le_of_eq (sum_congr rfl fun j _ => ?_))
    have hi : (some j : Option (Fin K)) ≠ none := by simp
    simp only [hi, ite_false, one_div_one_div]
    rw [mul_div_cancel_right₀ a hN'.ne']
  · have h2 : A i = tossed n := ite_eq_right hi
    rw [h2]
    refine (tosses_kind ⟨hq.1.le, hq.2.le⟩ false).mono fun e he k => ?_
    simp [tossed, he]
  · have h2 : A i = tossed n := ite_eq_right hi
    simp only [h2, hi, ite_false]
    exact tossed_tells hp hq hu

/-- **Coins, from below.** Any agent that loses at most `R` both where no skill is good and in each world where one is, has `R ≥ (1 - a) K min (n / 2) ((log (a N / (2 R)) / 2 - 1 / e) / I)`, with the same `I`. -/
theorem coins_must (ha : 0 < a ∧ a < 1) (hp : 0 < p ∧ p < 1) (hq : 0 < q ∧ q < 1) (hpq : p ≠ q) {N : ℕ} (hN : 0 < N) {R : ℝ} (hR : 0 < R) {σ : List ((Option (Fin K) × Bool) × Bool) → Option (Fin K) × Bool}
    (h0 : behind (table K n ⟨ha.1.le, ha.2.le⟩) (tableBest K n a) (Measure.pi fun i => sides K n p q i false) σ N ≤ R)
    (h1 : ∀ j : Fin K, behind (table K n ⟨ha.1.le, ha.2.le⟩) (tableBest K n a) (Measure.pi fun i => sides K n p q i (only j i)) σ N ≤ R) :
    (1 - a) * (K * min ((n : ℝ) / 2) ((Real.log (a * N / (2 * R)) / 2 - Real.exp (-1)) / nats q p)) ≤ R := by
  have hν : ∀ i k, IsProbabilityMeasure (sides K n p q i k) := sides_prob hp hq
  have hS := fun i => table_course (K := K) (n := n) ⟨ha.1.le, ha.2.le⟩ i
  have key := no_better (A := table K n ⟨ha.1.le, ha.2.le⟩) (s := none) (a := a) (d := 1) (g := a) (R := R) (n := fun _ => n) (J := fun _ => nats q p) hS (fun h => by simp [tableBest]) (fun k e => by simp [table, calm]) (fun i hi => ?_) ha.2 (fun i hi => ?_) ha.1
    (fun _ => nats_pos hp hq hpq) (fun i hi => ?_) hN hR h0 (fun i hi => ?_)
  · rw [skip_none, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at key
    exact key
  · have h2 : table K n ⟨ha.1.le, ha.2.le⟩ i = tossed n := ite_eq_right hi
    rw [h2]
    refine (tosses_kind ⟨hq.1.le, hq.2.le⟩ false).mono fun e he k => ?_
    simp [tossed, he]
  · have h2 : table K n ⟨ha.1.le, ha.2.le⟩ i = tossed n := ite_eq_right hi
    have h3 : tableBest K n a i = tossedBest n := ite_eq_right hi
    rw [h2, h3]
    refine (tosses_kind ⟨hp.1.le, hp.2.le⟩ true).mono fun e he => ⟨fun k hk => ?_, fun k hk => ?_, n, ?_⟩
    · have : (tossed n).loss k e = 1 := ite_eq_right fun h => by omega
      rw [this]; exact ha.2.le
    · rw [tossedBest, ite_eq_right fun h => by have := ((tossed_late e k).1 h).1; omega]; exact ha.2.le
    · simp [tossed, he]
  · have h2 : table K n ⟨ha.1.le, ha.2.le⟩ i = tossed n := ite_eq_right hi
    rw [h2]; exact tossed_hides hp hq
  · obtain ⟨j, rfl⟩ := Option.ne_none_iff_exists'.1 hi
    simp only [one_good]; exact h1 j

end Coins

end Evidence
end Practice
end Bamdp

#print axioms Bamdp.Practice.Evidence.asks
#print axioms Bamdp.Practice.Evidence.let_go
#print axioms Bamdp.Practice.Evidence.plan_hope
#print axioms Bamdp.Practice.Evidence.tell
#print axioms Bamdp.Practice.Evidence.mistaken
#print axioms Bamdp.Practice.Evidence.left_good
#print axioms Bamdp.Practice.Evidence.told_apart
#print axioms Bamdp.Practice.Evidence.dropped_belief
#print axioms Bamdp.Practice.Evidence.dropped_true
#print axioms Bamdp.Practice.Evidence.must_pay
#print axioms Bamdp.Practice.Evidence.no_better
#print axioms Bamdp.Practice.Evidence.evens_odds
#print axioms Bamdp.Practice.Evidence.coins
#print axioms Bamdp.Practice.Evidence.coins_must
