import BamdpCommonLaw
import Mathlib.MeasureTheory.Measure.Sub

/-!
# What a broad belief costs

The belief about each skill, `ν i`, is another law than the true one, `μ i`, but keeps a part of it: `ν i ≥ w i * μ i` as measures. Skills are independent under both. Practice may show progress of any kind. States are saved, losses are in `[0, B]`,
and the rule is that of least price under the belief. All losses are counted in the true world.

* `hope_le`: what a price has ruled out. As long as a skill is priced at `x` or more, the believed mean of what its best state would save against `x` is at most `L (1 - β) / β ^ T` per episode, with `L` the loss of building it. For a life of `N` episodes and `T ≤ N` that is about `e L / N`.
  Read backwards it is a cliff for any kind of skill: once (weight) * (saved per episode) * `N` is above `e L`, the price is below `x`, and the skill is tried before anything that costs `x`.
* `grain`: the rule loses at most `∑ i, L i * (1 + e / w i)` more than the best practice of the world in every episode. The doubt is paid once by each skill. It does not multiply to `w ^ (-K)`, and `N` does not enter. It rules out that visible progress leads the rule astray again and again.
* `hope_breaks`: it is paid by each skill, though, and not once by all. With a belief that keeps half of the truth and hopes for the other half, least price loses `(1 - a) K` where another agent loses nothing, and at most 2 need be lost if the belief were true.
  So no constant times what the best agent loses in the true world is a bound, even for one skill, and none times what it would lose in the believed world is, unless it grows with `K`. These skills show nothing until they come good: visible progress is not needed for this, false hope is enough.
* `cliff`: skills that show nothing until they come good, each with one time at which it may do so. Doubt of the part `w` changes nothing at all, and the loss is at most `1 + e` times that of any agent in the true world, if for each skill
  `e * (loss of building) ≤ w * (true chance) * (saved per episode) * N`.
* `cliff_below`: if `w * (true chance) * (1 + saved * N) * e < (1 - a) * (loss of building)`, the rule never tries, and loses all that could have been saved. So the threshold is right up to a factor of about `e ^ 2 / (1 - a)`, and `1 / w` in `grain` cannot be avoided.

## Is there a plainer rule?
To practise every skill `T i` times and then live by the best loses at most `∑ i, L i` and needs no belief. It must know `T`, and pays nearly all of it every time. So `grain` compares with that rule: a broad belief costs at most `1 + e / w` times its bound, and has the chance to do better.
With `w = 1` `grain` says less than `kept_const`.
For `cliff` a plain rule would have to know `M j / q j` for the order of the skills.

## Limits
`T i ≤ N` in `grain`. One `w` for all in `cliff`, and one loss while building: with doubts that differ the order of the skills changes, and only `grain` is left. A skill with several times at which it may come good is not covered by `cliff`: silence then sharpens the doubt.
A belief that gives the true course no weight at all is not covered, nor are skills that change when others are practised.
-/

open MeasureTheory
open scoped BigOperators
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false

namespace Bamdp
namespace Practice
namespace Grain
open Finset Price CommonLaw

/-! ### Skills that show progress -/

section One
variable {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] {B : ℝ}

/-- The same skill, its course drawn from another law. -/
noncomputable def under (S : Skill E O B) (ν : Measure E) (hν : IsProbabilityMeasure ν) : Skill E O B := { S with law := ν, prob := hν }

/-- What the first practices show, newest first. -/
def shown (S : Skill E O B) (e : E) : ℕ → List O
  | 0 => []
  | k + 1 => S.out k e :: shown S e k

/-- What is asked of a skill. `real`: a saved state is no better than the best of the course. `saved`: what a practice lost can be had again. `done`: after `T` practices nothing better comes. `cost`: these `T` practices lose at most `L`. -/
structure Course (S : Skill E O B) (best : List O → ℝ) (T : ℕ) (L : ℝ) : Prop where
  mem : ∀ h, 0 ≤ best h ∧ best h ≤ B
  anti : ∀ o h, best (o :: h) ≤ best h
  real : ∀ h e, e ∈ S.at_ h → ∀ c ≤ B, (∀ k, c ≤ S.loss k e) → c ≤ best h
  saved : ∀ k e, best (shown S e (k + 1)) ≤ S.loss k e
  done : ∀ k e, ∃ k' < T, S.loss k' e ≤ S.loss k e
  cost : ∀ e, ∑ k ∈ range T, S.loss k e ≤ L

variable {S : Skill E O B} {best : List O → ℝ} {T : ℕ} {L : ℝ}

lemma under_at (S : Skill E O B) (ν : Measure E) (hν : IsProbabilityMeasure ν) (h : List O) : (under S ν hν).at_ h = S.at_ h := by
  induction h with
  | nil => rfl
  | cons o h ih => rw [Skill.at_, Skill.at_, ih]; rfl

lemma under_shown (S : Skill E O B) (ν : Measure E) (hν : IsProbabilityMeasure ν) (e : E) (k : ℕ) : shown (under S ν hν) e k = shown S e k := by
  induction k with
  | zero => rfl
  | succ k ih => rw [shown, shown, ih]; rfl

lemma Course.under (hS : Course S best T L) (ν : Measure E) (hν : IsProbabilityMeasure ν) : Course (Grain.under S ν hν) best T L :=
  ⟨hS.mem, hS.anti, fun h e he => hS.real h e (by rwa [under_at] at he), fun k e => by rw [under_shown]; exact hS.saved k e, hS.done, hS.cost⟩

/-- What the best state of the course loses. -/
noncomputable def low (S : Skill E O B) (best : List O → ℝ) (T : ℕ) (e : E) : ℝ := best (shown S e T)

lemma shown_at {h : List O} {e : E} (he : e ∈ S.at_ h) : shown S e h.length = h := by
  induction h with
  | nil => rfl
  | cons o h ih => rw [List.length_cons, shown, ih he.1]; exact congrArg (· :: h) he.2

lemma low_mem (hS : Course S best T L) (e : E) : 0 ≤ low S best T e ∧ low S best T e ≤ B := hS.mem _

lemma low_le (hS : Course S best T L) (k : ℕ) (e : E) : low S best T e ≤ S.loss k e := by
  obtain ⟨k', h1, h2⟩ := hS.done k e
  exact ((antitone_nat_of_succ_le (f := fun k => best (shown S e k)) (fun k => hS.anti _ _) (Nat.succ_le_of_lt h1)).trans (hS.saved k' e)).trans h2

lemma low_eq (hS : Course S best T L) {h : List O} {e : E} (he : e ∈ S.at_ h) (hT : T ≤ h.length) : best h = low S best T e := by
  refine le_antisymm ?_ (hS.real h e he _ (low_mem hS e).2 fun k => low_le hS k e)
  conv_lhs => rw [← shown_at he]
  exact antitone_nat_of_succ_le (f := fun k => best (shown S e k)) (fun k => hS.anti _ _) hT

variable [MeasurableSingletonClass O] [Countable O] {β : ℝ}

lemma split_out {f g : E → ℝ} (hf : Nice f) (hg : Nice g) (h : List O) (hle : ∀ o, ∫ e in S.at_ (o :: h), f e ∂S.law ≤ ∫ e in S.at_ (o :: h), g e ∂S.law) :
    ∫ e in S.at_ h, f e ∂S.law ≤ ∫ e in S.at_ h, g e ∂S.law := by
  have h1 : (⋃ o, S.at_ (o :: h)) = S.at_ h := by ext e; simp [Skill.at_]
  have hd : Pairwise (Function.onFun Disjoint fun o => S.at_ (o :: h)) := fun o o' hne => Set.disjoint_left.2 fun e h2 h3 => hne (h2.2.symm.trans h3.2)
  rw [← sub_nonneg, ← integral_sub hg.int.integrableOn hf.int.integrableOn, ← h1, integral_iUnion (fun o => Skill.at_meas _) hd (hg.sub hf).int.integrableOn]
  refine tsum_nonneg fun o => ?_
  rw [integral_sub hg.int.integrableOn hf.int.integrableOn]; exact sub_nonneg.2 (hle o)

lemma shown_meas (φ : List O → ℝ) (k : ℕ) : Measurable fun e => φ (shown S e k) := by
  induction k generalizing φ with
  | zero => exact (measurable_const : Measurable fun _ : E => φ [])
  | succ k ih =>
    have h1 : Measurable fun q : O × E => φ (q.1 :: shown S q.2 k) := measurable_from_prod_countable_right fun o => ih fun h => φ (o :: h)
    exact h1.comp ((S.out_meas k).prodMk measurable_id)

lemma low_nice (hS : Course S best T L) {x : ℝ} (hx : 0 ≤ x) : Nice fun e => max 0 (x - low S best T e) :=
  ⟨measurable_const.max (measurable_const.sub (shown_meas best T)), x, fun e => by
    rw [abs_of_nonneg (le_max_left _ _)]; exact max_le hx (by linarith [(low_mem hS e).1])⟩

lemma owe_le (hS : Course S best T L) (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {x : ℝ} (hx : 0 ≤ x) (hxB : x ≤ B) (d : ℕ) (h : List O) (hd : h.length + d = T) :
    S.law.real (S.at_ h) * owe S β best d x h ≤ ∫ e in S.at_ h, (∑ k ∈ Ico h.length T, S.loss k e - β ^ d / (1 - β) * max 0 (x - low S best T e)) ∂S.law := by
  have hb : 0 < 1 - β := by linarith
  have nG : ∀ (m d : ℕ), Nice fun e => ∑ k ∈ Ico m T, S.loss k e - β ^ d / (1 - β) * max 0 (x - low S best T e) := fun m d =>
    (Nice.sum fun k _ => ⟨S.loss_meas k, B, fun e => by rw [abs_of_nonneg (S.loss_nonneg k e)]; exact S.loss_le k e⟩).sub ((low_nice hS hx).smul _)
  induction d generalizing h with
  | zero =>
    rw [← smul_eq_mul, ← setIntegral_const]
    refine setIntegral_mono_on (Nice.const _).int.integrableOn (nG _ _).int.integrableOn (Skill.at_meas _) fun e he => le_of_eq ?_
    rw [show h.length = T by omega, Ico_self, sum_empty, owe, base, low_eq hS he (by omega), pow_zero]
    rcases le_total x (low S best T e) with h2 | h2
    · rw [max_eq_left (by linarith), min_eq_left (div_nonneg (by linarith) hb.le)]; ring
    · rw [max_eq_right (by linarith), min_eq_right (div_nonpos_of_nonpos_of_nonneg (by linarith) hb.le)]; ring
  | succ d ih =>
    have hV := owe_plans (A := S) h0 h1 hB hS.mem
    have nO : Nice fun e => owe S β best d x (S.out h.length e :: h) :=
      ⟨(measurable_of_countable fun o => owe S β best d x (o :: h)).comp (S.out_meas _), B / (1 - β), fun e => (hV.good d).abs h1 hx hxB _⟩
    have step : ∫ e in S.at_ h, owe S β best d x (S.out h.length e :: h) ∂S.law ≤ ∫ e in S.at_ h, (∑ k ∈ Ico (h.length + 1) T, S.loss k e - β ^ d / (1 - β) * max 0 (x - low S best T e)) ∂S.law := by
      refine split_out nO (nG _ _) h fun o => ?_
      refine le_trans (le_of_eq ?_) (ih (o :: h) (by rw [List.length_cons]; omega))
      rw [← smul_eq_mul, ← setIntegral_const]
      exact setIntegral_congr_fun (Skill.at_meas _) fun e he => by rw [show S.out h.length e = o from he.2]
    have nL : Nice fun e => S.loss h.length e := ⟨S.loss_meas _, B, fun e => by rw [abs_of_nonneg (S.loss_nonneg _ e)]; exact S.loss_le _ e⟩
    calc S.law.real (S.at_ h) * owe S β best (d + 1) x h ≤ S.law.real (S.at_ h) * S.next β (owe S β best d x) x h := mul_le_mul_of_nonneg_left (min_le_right _ _) measureReal_nonneg
      _ = ∫ e in S.at_ h, (S.loss h.length e - x + β * owe S β best d x (S.out h.length e :: h)) ∂S.law := Skill.avg_mul _ _
      _ ≤ ∫ e in S.at_ h, (S.loss h.length e + β * owe S β best d x (S.out h.length e :: h)) ∂S.law :=
        integral_mono ((nL.sub (Nice.const x)).add (nO.smul β)).int.integrableOn (nL.add (nO.smul β)).int.integrableOn fun e => by dsimp only; linarith
      _ = ∫ e in S.at_ h, S.loss h.length e ∂S.law + β * ∫ e in S.at_ h, owe S β best d x (S.out h.length e :: h) ∂S.law := by
        rw [integral_add nL.int.integrableOn (nO.smul β).int.integrableOn, integral_const_mul]
      _ ≤ ∫ e in S.at_ h, S.loss h.length e ∂S.law + β * ∫ e in S.at_ h, (∑ k ∈ Ico (h.length + 1) T, S.loss k e - β ^ d / (1 - β) * max 0 (x - low S best T e)) ∂S.law := by gcongr
      _ = ∫ e in S.at_ h, (S.loss h.length e + β * (∑ k ∈ Ico (h.length + 1) T, S.loss k e - β ^ d / (1 - β) * max 0 (x - low S best T e))) ∂S.law := by
        rw [integral_add nL.int.integrableOn ((nG _ _).smul β).int.integrableOn, integral_const_mul]
      _ ≤ _ := integral_mono (nL.add ((nG _ _).smul β)).int.integrableOn (nG _ _).int.integrableOn fun e => by
        dsimp only
        rw [sum_eq_sum_Ico_succ_bot (by omega : h.length < T), pow_succ]
        have h2 : β * ∑ k ∈ Ico (h.length + 1) T, S.loss k e ≤ ∑ k ∈ Ico (h.length + 1) T, S.loss k e :=
          mul_le_of_le_one_left (sum_nonneg fun k _ => S.loss_nonneg k e) h1.le
        have h3 : β * (β ^ d / (1 - β) * max 0 (x - low S best T e)) = β ^ d * β / (1 - β) * max 0 (x - low S best T e) := by ring
        rw [mul_sub, h3]; linarith

/-- **What a price has already ruled out.** Up to its price, the mean of what the skill's best state would save per episode is at most the loss of the practices, spread over the episodes left. -/
theorem hope_le (hS : Course S best T L) (h0 : 0 < β) (h1 : β < 1) (hB : 0 ≤ B) {x : ℝ} (hx : 0 ≤ x) {h : List O} (hxp : x ≤ keptPrice S β best h) :
    ∫ e in S.at_ h, max 0 (x - low S best T e) ∂S.law ≤ S.law.real (S.at_ h) * (L * (1 - β) / β ^ T) := by
  have hb : 0 < 1 - β := by linarith
  have hV := owe_plans (A := S) h0.le h1 hB hS.mem
  have hxb : x ≤ best h := hxp.trans (priceOf_mem h0.le h1 hB hS.mem hV h).2
  have hxB : x ≤ B := hxb.trans (hS.mem h).2
  have hL : ∀ e, 0 ≤ L := fun e => (sum_nonneg fun k _ => S.loss_nonneg k e).trans (hS.cost e)
  have hL : 0 ≤ L := by
    have := S.prob; obtain ⟨e⟩ := nonempty_of_isProbabilityMeasure S.law; exact hL e
  rcases le_or_gt T h.length with hT | hT
  · refine le_trans (le_of_eq (setIntegral_eq_zero_of_forall_eq_zero fun e he => ?_)) (mul_nonneg measureReal_nonneg (by positivity))
    rw [← low_eq hS he hT]; exact max_eq_left (by linarith)
  · obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le hT.le
    have h2 : 0 ≤ owe S β best d x h := (saved_below h0.le h1 hB hS.mem hV hx hxp).ge.trans ((min_le_right _ _).trans (inf_le h0.le h1 hB hS.mem hV hx hxB h d))
    have h3 := (mul_nonneg measureReal_nonneg h2).trans (owe_le hS h0.le h1 hB hx hxB d h hd.symm)
    have nS : Nice fun e => ∑ k ∈ Ico h.length T, S.loss k e := Nice.sum fun k _ => ⟨S.loss_meas k, B, fun e => by rw [abs_of_nonneg (S.loss_nonneg k e)]; exact S.loss_le k e⟩
    rw [integral_sub nS.int.integrableOn ((low_nice hS hx).smul _).int.integrableOn, integral_const_mul] at h3
    have h4 : ∫ e in S.at_ h, ∑ k ∈ Ico h.length T, S.loss k e ∂S.law ≤ S.law.real (S.at_ h) * L := by
      rw [← smul_eq_mul, ← setIntegral_const]
      exact integral_mono nS.int.integrableOn (Nice.const L).int.integrableOn fun e =>
        (sum_le_sum_of_subset_of_nonneg (fun k hk => mem_range.2 (mem_Ico.1 hk).2) fun k _ _ => S.loss_nonneg k e).trans (hS.cost e)
    set J := ∫ e in S.at_ h, max 0 (x - low S best T e) ∂S.law
    have hJ : 0 ≤ J := integral_nonneg fun e => le_max_left _ _
    have h5 : β ^ T ≤ β ^ d := pow_le_pow_of_le_one h0.le h1.le (by omega)
    have h6 : β ^ T / (1 - β) * J ≤ S.law.real (S.at_ h) * L := (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right h5 hb.le) hJ).trans (by linarith)
    have h7 : 0 < β ^ T := pow_pos h0 T
    rw [show S.law.real (S.at_ h) * (L * (1 - β) / β ^ T) = S.law.real (S.at_ h) * L * ((1 - β) / β ^ T) by ring, ← div_le_iff₀ (div_pos hb h7), div_div_eq_mul_div]
    refine le_trans (le_of_eq ?_) h6; ring

/-- A skill that is done has no more to offer than what it has saved. -/
lemma done_price (hS : Course S best T L) (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {h : List O} (hT : T ≤ h.length) : best h ≤ keptPrice S β best h := by
  have hb : 0 < 1 - β := by linarith
  have hV := owe_plans (A := S) h0 h1 hB hS.mem
  have hbase : ∀ x h, x = best h → base β best x h = 0 := fun x h h2 => by rw [base, h2, sub_self, zero_div, min_self]
  have h2 : ∀ n (h : List O) x, x = best h → T ≤ h.length → 0 ≤ owe S β best n x h := fun n => by
    induction n with
    | zero => exact fun h x hx _ => (hbase x h hx).ge
    | succ n ih =>
      intro h x hx hT
      refine le_min (hbase x h hx).ge (mul_nonneg (inv_nonneg.2 measureReal_nonneg) (setIntegral_nonneg (Skill.at_meas _) fun e he => ?_))
      have h3 : best h = low S best T e := low_eq hS he hT
      have h4 : best (S.out h.length e :: h) = low S best T e := low_eq hS (show e ∈ S.at_ (S.out h.length e :: h) from ⟨he, rfl⟩) (by rw [List.length_cons]; omega)
      have h5 := mul_nonneg h0 (ih (S.out h.length e :: h) x (by rw [hx, h3, h4]) (by rw [List.length_cons]; omega))
      linarith [low_le hS h.length e]
  exact le_csSup ⟨B, fun _ hx => hx.2.1⟩ ⟨(hS.mem h).1, (hS.mem h).2, le_antisymm (saved_nonpos h0 h1 hB hS.mem hV _ _) (le_min (hbase _ h rfl).ge (le_ciInf fun n => h2 n h _ rfl hT))⟩

end One

/-! ### One skill's law at a time -/

section Many
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}

/-- To change the law of one skill for one that keeps `w` of it costs a factor `1 / w`. -/
lemma one_law {ν : ∀ i, Measure (E i)} (hν : ∀ i, IsProbabilityMeasure (ν i)) {μ : ∀ i, Measure (E i)} (hμ : ∀ i, IsProbabilityMeasure (μ i)) {w : ℝ} (hw : 0 ≤ w) {j : I} (h : ENNReal.ofReal w • μ j ≤ ν j) (h' : ∀ i ≠ j, ν i = μ i)
    {f : (∀ i, E i) → ℝ} (hf : Nice f) (h0 : ∀ ω, 0 ≤ f ω) : w * ∫ ω, f ω ∂Measure.pi μ ≤ ∫ ω, f ω ∂Measure.pi ν := by
  have : IsFiniteMeasure (ENNReal.ofReal w • μ j) := (μ j).smul_finite ENNReal.ofReal_ne_top
  have hsub : ν j - ENNReal.ofReal w • μ j + ENNReal.ofReal w • μ j = ν j := Measure.sub_add_cancel_of_le h
  have hfin : ∀ i, IsFiniteMeasure (Function.update ν j (ν j - ENNReal.ofReal w • μ j) i) := fun i => by
    by_cases hi : i = j
    · subst hi; rw [Function.update_self]; infer_instance
    · rw [Function.update_of_ne hi]; infer_instance
  have hpi : Measure.pi ν = ENNReal.ofReal w • Measure.pi μ + Measure.pi (Function.update ν j (ν j - ENNReal.ofReal w • μ j)) := by
    refine Measure.pi_eq fun s hs => ?_
    rw [_root_.add_apply, _root_.smul_apply, Measure.pi_pi, Measure.pi_pi, smul_eq_mul]
    rw [← mul_prod_erase univ _ (mem_univ j), ← mul_prod_erase univ (fun i => ν i (s i)) (mem_univ j), ← mul_prod_erase univ (fun i => Function.update ν j (ν j - ENNReal.ofReal w • μ j) i (s i)) (mem_univ j), Function.update_self]
    have h1 : ∏ i ∈ univ.erase j, Function.update ν j (ν j - ENNReal.ofReal w • μ j) i (s i) = ∏ i ∈ univ.erase j, μ i (s i) := prod_congr rfl fun i hi => by rw [Function.update_of_ne (ne_of_mem_erase hi), h' i (ne_of_mem_erase hi)]
    have h2 : ∏ i ∈ univ.erase j, ν i (s i) = ∏ i ∈ univ.erase j, μ i (s i) := prod_congr rfl fun i hi => by rw [h' i (ne_of_mem_erase hi)]
    rw [h1, h2, ← mul_assoc, ← add_mul]
    congr 1
    conv_rhs => rw [← hsub]
    rw [_root_.add_apply, _root_.smul_apply, smul_eq_mul, add_comm]
  have h3 : ∫ ω, f ω ∂(ENNReal.ofReal w • Measure.pi μ) = w * ∫ ω, f ω ∂Measure.pi μ := by rw [integral_smul_measure, ENNReal.toReal_ofReal hw, smul_eq_mul]
  rw [← h3, hpi]
  have : IsFiniteMeasure (ENNReal.ofReal w • Measure.pi μ) := (Measure.pi μ).smul_finite ENNReal.ofReal_ne_top
  rw [integral_add_measure hf.int hf.int]
  exact le_add_of_nonneg_right (integral_nonneg h0)

/-- The skills under a belief. -/
noncomputable abbrev believed (A : ∀ i, Skill (E i) O B) (ν : ∀ i, Measure (E i)) (hν : ∀ i, IsProbabilityMeasure (ν i)) : ∀ i, Skill (E i) O B := fun i => under (A i) (ν i) (hν i)

/-- In a believed law of skill `j` and any laws of the others: how much skill `j` may still save per episode, by the price that the rule sees. -/
lemma hope_at {β : ℝ} (h0 : 0 < β) (h1 : β < 1) (hB : 0 ≤ B) {ν : ∀ i, Measure (E i)} {hν : ∀ i, IsProbabilityMeasure (ν i)} {j : I} (hS : Course (A j) (best j) (T j) (L j)) (σ : List ((I × Bool) × O) → I × Bool) (t : ℕ) :
    ∫ ω, max 0 (keptPrice (believed A ν hν j) β (best j) (own j (hist (sees A) σ ω t)) - low (A j) (best j) (T j) (ω j)) ∂Measure.pi ν ≤ L j * (1 - β) / β ^ T j := by
  set S := believed A ν hν j with hSd
  have hS' : Course S (best j) (T j) (L j) := hS.under _ _
  have hV := owe_plans (A := S) h0.le h1 hB hS'.mem
  have hp : ∀ h, 0 ≤ keptPrice S β (best j) h ∧ keptPrice S β (best j) h ≤ best j h := priceOf_mem h0.le h1 hB hS'.mem hV
  have nF : Nice fun ω => max 0 (keptPrice S β (best j) (own j (hist (sees A) σ ω t)) - low (A j) (best j) (T j) (ω j)) := by
    refine Price.hist_nice (A := A) (σ := σ) (F := fun H ω => max 0 (keptPrice S β (best j) (own j H) - low (A j) (best j) (T j) (ω j))) (C := B) t (fun H => ((low_nice hS (hp _).1).1).comp (measurable_pi_apply j)) fun H ω => ?_
    rw [abs_of_nonneg (le_max_left _ _)]; exact max_le hB (by linarith [(low_mem hS (ω j)).1, (hp (own j H)).2, (hS.mem (own j H)).2])
  have key : 0 ≤ ∫ ω, (L j * (1 - β) / β ^ T j - max 0 (keptPrice S β (best j) (own j (hist (sees A) σ ω t)) - low (A j) (best j) (T j) (ω j))) ∂prior (believed A ν hν) := by
    refine Price.by_history (A := believed A ν hν) (σ := σ) t ((Nice.const _).sub nF) fun ω0 => ?_
    set h := own j (hist (sees A) σ ω0 t) with hh
    have nf : Nice fun e => L j * (1 - β) / β ^ T j - max 0 (keptPrice S β (best j) h - low (A j) (best j) (T j) e) := (Nice.const _).sub (low_nice hS (hp _).1)
    have hm : MeasurableSet {ω | hist (sees (believed A ν hν)) σ ω t = hist (sees (believed A ν hν)) σ ω0 t} := by rw [cell]; exact box_meas (A := believed A ν hν) _
    rw [setIntegral_congr_fun hm (g := fun ω => L j * (1 - β) / β ^ T j - max 0 (keptPrice S β (best j) h - low (A j) (best j) (T j) (ω j))) fun ω hω => by
      have h2 : hist (sees A) σ ω t = hist (sees A) σ ω0 t := hω
      dsimp only; rw [h2]]
    rw [cell]
    refine (mul_nonneg measureReal_nonneg (mul_nonneg (inv_nonneg.2 measureReal_nonneg) ?_)).trans_eq (box_integral (A := believed A ν hν) (strip (hist (sees A) σ ω0 t)) j nf).symm
    change 0 ≤ ∫ e in S.at_ h, _ ∂S.law
    rw [integral_sub (Nice.const _).int.integrableOn (low_nice hS (hp _).1).int.integrableOn, setIntegral_const, smul_eq_mul]
    have h3 := hope_le hS' h0 h1 hB (hp h).1 le_rfl
    simp only [low, hSd, under_shown] at h3 ⊢
    exact sub_nonneg.2 h3
  have h2 : prior (believed A ν hν) = Measure.pi ν := rfl
  rw [h2, integral_sub (Nice.const _).int nF.int, integral_const, probReal_univ, one_smul] at key
  linarith

/-- **What a broad belief can cost, for any skills that show progress.** Skills are independent, their best states are saved, and skill `i` has shown its best after `T i` practices, which lose at most `L i` in all. The belief about skill `i` is any law that keeps `w i` of the true one.
Then least price under the belief loses in the true world, against the best practice there is in every episode, at most the sum of `L i (1 + e / w i)`: each skill once, with its own weight, and however long the life. -/
theorem grain {ν : ∀ i, Measure (E i)} {hν : ∀ i, IsProbabilityMeasure (ν i)} (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {w : I → ℝ} (hw : ∀ i, 0 < w i) (hg : ∀ i, ENNReal.ofReal (w i) • (A i).law ≤ ν i) {N : ℕ} (hN : 0 < N) (hT : ∀ i, T i ≤ N)
    {r : List ((I × Bool) × O) → I × Bool} (hr : Rule best (fun i => keptPrice (believed A ν hν i) (N / (N + 1)) (best i)) r) :
    short A best r N ≤ ∑ i, L i * (1 + Real.exp 1 / w i) := by
  have : Nonempty I := ⟨(r []).1⟩
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  obtain ⟨-, h1, hb⟩ := life_discount hN
  have h0 : (0 : ℝ) < N / (N + 1) := by positivity
  have hβ : 1 - (N : ℝ) / (N + 1) = 1 / (N + 1) := by field_simp; ring
  have hβi : (1 : ℝ) / (N / (N + 1)) = 1 + 1 / N := by field_simp
  set β : ℝ := N / (N + 1) with hβd
  have hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B := fun i => (hS i).mem
  have hS' : ∀ i, Course (believed A ν hν i) (best i) (T i) (L i) := fun i => (hS i).under _ _
  set G : I → List O → ℝ := fun i => keptPrice (believed A ν hν i) β (best i) with hG
  have hL : ∀ i (e : E i), 0 ≤ L i := fun i e => (sum_nonneg fun k _ => (A i).loss_nonneg k e).trans ((hS i).cost e)
  -- no skill is practised once it is done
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
        exact absurd (done_price (hS' i) h0.le h1 hB (by have := ih i; dsimp only; omega)) (not_le.2 h4)
      · exact ih i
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
  have paid_le : ∀ ω t, ∑ s ∈ range t, P ω s ≤ ∑ i, L i := fun ω t => by
    rw [paid]
    exact sum_le_sum fun i _ => (sum_le_sum_of_subset_of_nonneg (range_mono (cap ω t i)) fun k _ _ => (A i).loss_nonneg k _).trans ((hS i).cost _)
  -- an episode of living loses no more than each skill may still save by its price
  set D : I → (∀ i, E i) → ℕ → ℝ := fun j ω t => max 0 (G j (own j (hist (sees A) r ω t)) - low (A j) (best j) (T j) (ω j)) with hD
  have each : ∀ ω t, lost A best r ω t - floor A ω ≤ P ω t + ∑ j, D j ω t := fun ω t => by
    have hsum : 0 ≤ ∑ j, D j ω t := sum_nonneg fun j _ => le_max_left _ _
    have hfl : 0 ≤ floor A ω := le_ciInf fun p => (A p.1).loss_nonneg _ _
    by_cases h2 : (r (hist (sees A) r ω t)).2 = true
    · simp only [hP, h2, ite_true]; linarith
    · have h3 : G (r (hist (sees A) r ω t)).1 (own (r (hist (sees A) r ω t)).1 (hist (sees A) r ω t)) = best _ _ := hr.live _ (by simpa using h2)
      have h4 : lost A best r ω t = G (r (hist (sees A) r ω t)).1 (own (r (hist (sees A) r ω t)).1 (hist (sees A) r ω t)) := by rw [h3, lost, cost, ite_eq_right h2]
      have h5 : lost A best r ω t - ∑ j, D j ω t ≤ floor A ω := le_ciInf fun p => by
        have h6 : D p.1 ω t ≤ ∑ j, D j ω t := single_le_sum (f := fun j => D j ω t) (fun j _ => le_max_left _ _) (mem_univ p.1)
        have h7 := hr.least (hist (sees A) r ω t) p.1
        have h8 : G p.1 (own p.1 (hist (sees A) r ω t)) - low (A p.1) (best p.1) (T p.1) (ω p.1) ≤ D p.1 ω t := le_max_right _ _
        have h9 : low (A p.1) (best p.1) (T p.1) (ω p.1) ≤ loses A p.1 p.2 ω := low_le (hS p.1) p.2 (ω p.1)
        rw [h4]; linarith
      have h6 : P ω t = 0 := by simp only [hP]; rw [ite_eq_right h2]
      rw [h6]; linarith
  have nD : ∀ j t, Nice (D j · t) := fun j t => by
    have hp : ∀ h, 0 ≤ G j h ∧ G j h ≤ best j h := priceOf_mem h0.le h1 hB (hbest j) (owe_plans (A := believed A ν hν j) h0.le h1 hB (hbest j))
    refine Price.hist_nice (A := A) (σ := r) (F := fun H ω => max 0 (G j (own j H) - low (A j) (best j) (T j) (ω j))) (C := B) t (fun H => ((low_nice (hS j) (hp _).1).1).comp (measurable_pi_apply j)) fun H ω => ?_
    rw [abs_of_nonneg (le_max_left _ _)]; exact max_le hB (by linarith [(low_mem (hS j) (ω j)).1, (hp (own j H)).2, (hbest j (own j H)).2])
  have hope : ∀ j t, ∫ ω, D j ω t ∂prior A ≤ L j * (1 - β) / β ^ T j / w j := fun j t => by
    rw [le_div_iff₀ (hw j), mul_comm]
    set ν' : ∀ i, Measure (E i) := fun i => if i = j then ν i else (A i).law with hν'
    have p' : ∀ i, IsProbabilityMeasure (ν' i) := fun i => by simp only [hν']; split_ifs; exacts [hν i, (A i).prob]
    refine (one_law p' (fun i => (A i).prob) (hw j).le (j := j) (by simp only [hν', ite_true]; exact hg j) (fun i hi => ite_eq_right hi) (nD j t) fun ω => le_max_left _ _).trans ?_
    have h2 := hope_at (A := A) (best := best) (ν := ν') (hν := p') h0 h1 hB (hS j) r t
    have h3 : believed A ν' p' j = believed A ν hν j := by
      have h4 : ν' j = ν j := ite_eq_left rfl
      have : ∀ (a b : Measure (E j)) (ha : IsProbabilityMeasure a) (hb : IsProbabilityMeasure b), a = b → under (A j) a ha = under (A j) b hb := fun a b ha hb h => by subst h; rfl
      exact this _ _ _ _ h4
    rwa [h3] at h2
  have hsize : ∀ j, N * (L j * (1 - β) / β ^ T j / w j) ≤ L j * (Real.exp 1 / w j) := fun j => by
    have hLj : 0 ≤ L j := by
      have := (A j).prob; obtain ⟨e⟩ := nonempty_of_isProbabilityMeasure (A j).law; exact hL j e
    have h2 : 1 / β ^ T j ≤ Real.exp 1 := by
      rw [← one_div_pow, hβi]
      calc (1 + 1 / (N : ℝ)) ^ T j ≤ (1 + 1 / (N : ℝ)) ^ N := pow_le_pow_right₀ (by linarith [one_div_pos.2 hN']) (hT j)
        _ ≤ Real.exp (1 / N) ^ N := pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp (1 / (N : ℝ))]) _
        _ = Real.exp 1 := by rw [← Real.exp_natCast_mul]; congr 1; field_simp
    have h3 : N * (1 - β) ≤ 1 := by rw [hβ, mul_one_div, div_le_one (by positivity)]; linarith
    have h4 : 0 ≤ 1 / β ^ T j := by positivity
    have h5 : N * (1 - β) * (1 / β ^ T j) ≤ 1 * Real.exp 1 := mul_le_mul h3 h2 h4 zero_le_one
    calc N * (L j * (1 - β) / β ^ T j / w j) = N * (1 - β) * (1 / β ^ T j) * (L j / w j) := by ring
      _ ≤ 1 * Real.exp 1 * (L j / w j) := mul_le_mul_of_nonneg_right h5 (div_nonneg hLj (hw j).le)
      _ = _ := by ring
  have step : ∀ t, loss A best r t - ∫ ω, floor A ω ∂prior A ≤ ∫ ω, P ω t ∂prior A + ∑ j, L j * (1 - β) / β ^ T j / w j := fun t => by
    rw [loss, ← integral_sub (lost_nice (A := A) hbest t).int floor_nice.int]
    refine (integral_mono ((lost_nice (A := A) hbest t).sub floor_nice).int ((nP t).add (Nice.sum fun j _ => nD j t)).int (each · t)).trans ?_
    rw [integral_add (nP t).int (Nice.sum fun j _ => nD j t).int, integral_finsetSum _ fun j _ => (nD j t).int]
    exact add_le_add le_rfl (sum_le_sum fun j _ => hope j t)
  refine (sum_le_sum fun t _ => step t).trans ?_
  rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, ← integral_finsetSum _ fun t _ => (nP t).int, mul_sum]
  have h2 := integral_mono (μ := prior A) (Nice.sum fun t _ => nP t).int (Nice.const (∑ i, L i)).int fun ω => paid_le ω N
  rw [integral_const, probReal_univ, one_smul] at h2
  refine (add_le_add h2 (sum_le_sum fun j _ => hsize j)).trans (le_of_eq ?_)
  rw [← sum_add_distrib]; exact sum_congr rfl fun i _ => by ring

end Many

/-! ### Skills that show nothing until they come good -/

section Hope
variable {K : ℕ} {a : ℝ}

/-- Skill `none` always loses `a`; the others lose 1 until they come good, and nothing from then on. -/
def toll (a : ℝ) (i : Option (Fin K)) : ℝ := if i = none then a else 1

lemma toll_mem (ha : 0 ≤ a ∧ a ≤ 1) (i : Option (Fin K)) : 0 ≤ toll a i ∧ toll a i ≤ 1 := by unfold toll; split_ifs; exacts [ha, ⟨zero_le_one, le_rfl⟩]

lemma toll_some (j : Fin K) : toll a (some j) = 1 := ite_eq_right (by simp)

/-- A skill that can be had comes good after `M i` practices. -/
def start (M : Option (Fin K) → ℕ) (i : Option (Fin K)) (e : Bool) : ℕ∞ := if i ≠ none ∧ e = true then M i else ⊤

/-- Each skill but `none`, on its own, can be had with chance `q i`, and else never comes good. -/
noncomputable abbrev gamble (ha : 0 ≤ a ∧ a ≤ 1) {q : Option (Fin K) → ℝ} (hq : ∀ i, 0 ≤ q i ∧ q i ≤ 1) (M : Option (Fin K) → ℕ) : Option (Fin K) → Skill Bool Bool 1 :=
  world (fun i => coin (q i)) (fun i => coin_prob (hq i)) (toll a) (toll_mem ha) (start M) fun _ _ => (Set.toFinite _).measurableSet

/-- A belief that keeps the part `w` of a true chance `q`, and of its opposite, keeps the part `w` of the true law. -/
lemma coin_grain {w q p : ℝ} (hw : 0 ≤ w) (h1 : w * q ≤ p) (h2 : w * (1 - q) ≤ 1 - p) : ENNReal.ofReal w • coin q ≤ coin p := by
  rw [coin, coin, smul_add, smul_smul, smul_smul, ← ENNReal.ofReal_mul hw, ← ENNReal.ofReal_mul hw]
  refine add_le_add (Measure.le_iff.2 fun s _ => ?_) (Measure.le_iff.2 fun s _ => ?_) <;>
  · rw [_root_.smul_apply, _root_.smul_apply]; gcongr

lemma coin_integral {p : ℝ} (hp : 0 ≤ p ∧ p ≤ 1) (f : Bool → ℝ) : ∫ e, f e ∂coin p = p * f true + (1 - p) * f false := by
  have := coin_prob hp
  rw [integral_fintype .of_finite, Fintype.sum_bool, (coin_real hp).1, (coin_real hp).2]; rfl

lemma under_one {x y : ℝ} (hx : x ≤ 1) (h0 : 0 ≤ y) (hy : y ≤ 1) : x * y ≤ 1 := (mul_le_of_le_one_left h0 hx).trans hy

section OneSkill
variable {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1) (ha : 0 ≤ a ∧ a ≤ 1) {q : Option (Fin K) → ℝ} (hq : ∀ i, 0 ≤ q i ∧ q i ≤ 1) (M : Option (Fin K) → ℕ)
include h0 h1

lemma le_price (i : Option (Fin K)) {x : ℝ} (hx : 0 ≤ x ∧ x ≤ 1) {h : List Bool} :
    x ≤ keptPrice (gamble ha hq M i) β (saves (toll a) i) h ↔ ∀ m, 0 ≤ owe (gamble ha hq M i) β (saves (toll a) i) m x h := by
  have hS : Saves (gamble ha hq M) (saves (toll a)) := comes_saves
  have hV := owe_plans (A := gamble ha hq M i) h0 h1 zero_le_one (hS.mem i)
  constructor
  · intro h2 m
    exact (saved_below h0 h1 zero_le_one (hS.mem i) hV hx.1 h2).ge.trans ((min_le_right _ _).trans (inf_le h0 h1 zero_le_one (hS.mem i) hV hx.1 hx.2 h m))
  · intro h2
    exact le_csSup ⟨1, fun _ hx => hx.2.1⟩ ⟨hx.1, hx.2, le_antisymm (saved_nonpos h0 h1 zero_le_one (hS.mem i) hV _ _) (le_min (h2 0) (le_ciInf h2))⟩

lemma price_range (i : Option (Fin K)) (h : List Bool) : 0 ≤ keptPrice (gamble ha hq M i) β (saves (toll a) i) h ∧ keptPrice (gamble ha hq M i) β (saves (toll a) i) h ≤ saves (toll a) i h := by
  have hS : Saves (gamble ha hq M) (saves (toll a)) := comes_saves
  exact priceOf_mem h0 h1 zero_le_one (hS.mem i) (owe_plans h0 h1 zero_le_one (hS.mem i)) h

/-- What can no longer come good, or never could, is priced at what it loses. -/
lemma price_dead (i : Option (Fin K)) (h : List Bool) (hh : true ∉ h) (hd : ∀ (g : List Bool), true ∉ g → h.length ≤ g.length → ∀ e ∈ (gamble ha hq M i).at_ g, ¬ start M i e ≤ g.length) :
    toll a i ≤ keptPrice (gamble ha hq M i) β (saves (toll a) i) h := by
  have hb := toll_mem (K := K) ha
  refine (le_price h0 h1 ha hq M i (hb i)).2 fun m => ?_
  have hbase : ∀ g : List Bool, true ∉ g → 0 ≤ base β (saves (toll a) i) (toll a i) g := fun g hg => by
    refine le_min le_rfl (div_nonneg ?_ (by linarith))
    rw [saves_silent hb hg]; split_ifs <;> linarith [(hb i).2]
  suffices h2 : ∀ m (g : List Bool), true ∉ g → h.length ≤ g.length → 0 ≤ owe (gamble ha hq M i) β (saves (toll a) i) m (toll a i) g from h2 m h hh le_rfl
  intro m
  induction m with
  | zero => exact fun g hg _ => hbase g hg
  | succ m ih =>
    intro g hg hl
    refine le_min (hbase g hg) (mul_nonneg (inv_nonneg.2 measureReal_nonneg) (setIntegral_nonneg (Set.toFinite _).measurableSet fun e he => ?_))
    have h3 : (gamble ha hq M i).loss g.length e = toll a i := ite_eq_right (hd g hg hl e he)
    have h4 : (gamble ha hq M i).out g.length e = false := decide_eq_false (hd g hg hl e he)
    rw [h3, h4, sub_self, zero_add]; exact mul_nonneg h0 (ih _ (by simpa using hg) (by simp; omega))

lemma steady_price (h : List Bool) (hh : true ∉ h) : a ≤ keptPrice (gamble ha hq M none) β (saves (toll a) (none : Option (Fin K))) h :=
  price_dead h0 h1 ha hq M none h hh fun g _ _ e _ => by simp [start]

lemma steady_le (h : List Bool) : keptPrice (gamble ha hq M none) β (saves (toll a) (none : Option (Fin K))) h ≤ a := by
  by_cases ht : true ∈ h
  · exact (price_range h0 h1 ha hq M none h).2.trans ((saves_true (toll_mem ha) ht).le.trans ha.1)
  · have hS : Saves (gamble ha hq M) (saves (toll a)) := comes_saves
    have h2 : h = List.replicate h.length false := List.eq_replicate_iff.2 ⟨rfl, fun o ho => by cases o; rfl; exact absurd ho ht⟩
    rw [h2]
    exact still_price (fun k e => by simp [comes, start]) (fun k e => by simp [comes, start, toll]) h0 h1 zero_le_one (hS.mem none) _

omit h0 h1 in
lemma at_silent (j : Fin K) (h : List Bool) (hh : true ∉ h) : (gamble ha hq M (some j)).at_ h = {e | e = true → h.length ≤ M (some j)} := by
  induction h with
  | nil => ext e; simp [Skill.at_]
  | cons o h ih =>
    obtain rfl : o = false := by cases o; rfl; simp at hh
    rw [Skill.at_, ih (by simpa using hh)]
    ext e; cases e <;> simp [comes, start]; omega

lemma late_price (j : Fin K) (h : List Bool) (hh : true ∉ h) (hM : M (some j) < h.length) : 1 ≤ keptPrice (gamble ha hq M (some j)) β (saves (toll a) (some j)) h := by
  have := price_dead h0 h1 ha hq M (some j) h hh fun g hg hl e he => by
    rw [at_silent ha hq M j g hg] at he
    cases e
    · simp [start]
    · have := he rfl; omega
  simpa [toll] using this

end OneSkill

section Build
variable {N : ℕ} (hN : 0 < N) (ha : 0 ≤ a ∧ a ≤ 1) {q : Option (Fin K) → ℝ} (hq : ∀ i, 0 ≤ q i ∧ q i ≤ 1) (M : Option (Fin K) → ℕ) (j : Fin K)

/-- What is lost by building on after `n` practices at the charge `x`. -/
noncomputable def build (N : ℕ) (p : ℝ) (m : ℕ) (x : ℝ) (n : ℕ) : ℝ := (1 - x) * geo ((N : ℝ) / (N + 1)) (m + 1 - n) - p * ((N : ℝ) / (N + 1)) ^ (m - n) * (1 + N * x)

lemma build_step (p x : ℝ) {m n : ℕ} (h : n < m) : build N p m x n = 1 - x + (N : ℝ) / (N + 1) * build N p m x (n + 1) := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_lt h
  rw [build, build, show n + d + 1 + 1 - n = (d + 1) + 1 by omega, show n + d + 1 - n = d + 1 by omega, show n + d + 1 + 1 - (n + 1) = d + 1 by omega, show n + d + 1 - (n + 1) = d by omega, geo_succ, pow_succ]
  ring

lemma build_last (p x : ℝ) (m : ℕ) : build N p m x m = 1 - x - p * (1 + N * x) := by
  rw [build, show m + 1 - m = 0 + 1 by omega, geo_succ, Nat.sub_self]; simp [geo]

lemma next_early (φ : List Bool → ℝ) (β x : ℝ) (h : List Bool) (hh : true ∉ h) (hl : h.length < M (some j)) : (gamble ha hq M (some j)).next β φ x h = 1 - x + β * φ (false :: h) := by
  have h2 : (gamble ha hq M (some j)).at_ h = Set.univ := by rw [at_silent ha hq M j h hh]; ext e; simp [hl.le]
  rw [Skill.next, Skill.avg, h2, probReal_univ, inv_one, one_mul, setIntegral_univ]
  have h3 : ∀ e, ¬ start M (some j) e ≤ h.length := fun e => by cases e <;> simp [start, hl]
  have h4 : ∀ e, (gamble ha hq M (some j)).loss h.length e - x + β * φ ((gamble ha hq M (some j)).out h.length e :: h) = 1 - x + β * φ (false :: h) := fun e => by
    rw [show (gamble ha hq M (some j)).loss h.length e = 1 from (ite_eq_right (h3 e)).trans (toll_some (a := a) j), show (gamble ha hq M (some j)).out h.length e = false from decide_eq_false (h3 e)]
  simp_rw [h4]
  rw [integral_const, probReal_univ, one_smul]

lemma next_last (φ : List Bool → ℝ) (β x : ℝ) (h : List Bool) (hh : true ∉ h) (hl : h.length = M (some j)) :
    (gamble ha hq M (some j)).next β φ x h = q (some j) * (0 - x + β * φ (true :: h)) + (1 - q (some j)) * (1 - x + β * φ (false :: h)) := by
  have h2 : (gamble ha hq M (some j)).at_ h = Set.univ := by rw [at_silent ha hq M j h hh]; ext e; simp [hl]
  rw [Skill.next, Skill.avg, h2, probReal_univ, inv_one, one_mul, setIntegral_univ]
  refine (coin_integral (hq (some j)) _).trans ?_
  have h3 : start M (some j) true ≤ h.length := by simp [start, hl]
  have h4 : ¬ start M (some j) false ≤ h.length := by simp [start]
  have h5 : (gamble ha hq M (some j)).loss h.length true = 0 := by simp only [comes, h3, ite_true]
  have h6 : (gamble ha hq M (some j)).loss h.length false = 1 := by simp only [comes, h4, ite_false, toll_some]
  rw [h5, h6, show (gamble ha hq M (some j)).out h.length true = true from decide_eq_true h3, show (gamble ha hq M (some j)).out h.length false = false from decide_eq_false h4]

include hN

lemma le_build {x : ℝ} (hx : 0 ≤ x ∧ x ≤ 1) {h : List Bool} (hh : true ∉ h) (hl : h.length ≤ M (some j)) :
    x ≤ keptPrice (gamble ha hq M (some j)) (N / (N + 1)) (saves (toll a) (some j)) h ↔ 0 ≤ build N (q (some j)) (M (some j)) x h.length := by
  have hb := toll_mem (K := K) ha
  have hS : Saves (gamble ha hq M) (saves (toll a)) := comes_saves
  obtain ⟨h0, h1, hb1⟩ := life_discount hN
  have hNβ : (N : ℝ) / (N + 1) * (N + 1) = N := by field_simp
  rw [le_price h0 h1 ha hq M (some j) hx]
  have hbase : ∀ g : List Bool, true ∉ g → 0 ≤ base ((N : ℝ) / (N + 1)) (saves (toll a) (some j)) x g := fun g hg => by
    refine le_min le_rfl (div_nonneg ?_ (by linarith))
    rw [saves_silent hb hg]; rw [toll_some]; split_ifs <;> linarith [hx.2]
  have hV := owe_plans (A := gamble ha hq M (some j)) h0 h1 zero_le_one (hS.mem (some j))
  have hq' := hq (some j)
  constructor
  · intro h2
    suffices h3 : ∀ d (g : List Bool), true ∉ g → g.length + d = M (some j) → owe (gamble ha hq M (some j)) (N / (N + 1)) (saves (toll a) (some j)) (d + 1) x g ≤ build N (q (some j)) (M (some j)) x g.length from
      (h2 _).trans (h3 (M (some j) - h.length) h hh (by omega))
    intro d
    induction d with
    | zero =>
      intro g hg hl
      refine (min_le_right _ _).trans ?_
      rw [next_last ha hq M j _ _ _ g hg (by omega), show g.length = M (some j) by omega, build_last]
      have h4 : owe (gamble ha hq M (some j)) (N / (N + 1)) (saves (toll a) (some j)) 0 x (true :: g) ≤ -(x * (N + 1)) := by
        refine (min_le_right _ _).trans (le_of_eq ?_)
        rw [saves_true hb (by simp), zero_sub, neg_div, div_eq_mul_one_div, hb1]
      have h5 : owe (gamble ha hq M (some j)) (N / (N + 1)) (saves (toll a) (some j)) 0 x (false :: g) ≤ 0 := min_le_left _ _
      have h6 := mul_le_mul_of_nonneg_left h4 h0
      have h7 := mul_nonpos_of_nonneg_of_nonpos h0 h5
      rw [show (N : ℝ) / (N + 1) * -(x * (N + 1)) = -(x * (N / (N + 1) * (N + 1))) by ring, hNβ] at h6
      nlinarith [mul_le_mul_of_nonneg_left h6 hq'.1, mul_le_mul_of_nonneg_left h7 (sub_nonneg.2 hq'.2)]
    | succ d ih =>
      intro g hg hl
      refine (min_le_right _ _).trans ?_
      rw [next_early ha hq M j _ _ _ g hg (by omega), build_step _ _ (by omega)]
      have := mul_le_mul_of_nonneg_left (ih (false :: g) (by simpa using hg) (by simp; omega)) h0
      rw [List.length_cons] at this; linarith
  · intro h2 m
    suffices h3 : ∀ m (g : List Bool), true ∉ g → g.length ≤ M (some j) → min 0 (build N (q (some j)) (M (some j)) x g.length) ≤ owe (gamble ha hq M (some j)) (N / (N + 1)) (saves (toll a) (some j)) m x g from
      (le_min le_rfl h2).trans (h3 m h hh hl)
    intro m
    induction m with
    | zero => exact fun g hg _ => (min_le_left _ _).trans (hbase g hg)
    | succ m ih =>
      intro g hg hl
      refine le_min ((min_le_left _ _).trans (hbase g hg)) ?_
      rcases hl.lt_or_eq with hl | hl
      · rw [next_early ha hq M j _ _ _ g hg hl, build_step _ _ hl]
        have h4 := mul_le_mul_of_nonneg_left (ih (false :: g) (by simpa using hg) (by simpa using hl)) h0
        rw [List.length_cons] at h4
        rcases le_total 0 (build N (q (some j)) (M (some j)) x (g.length + 1)) with h5 | h5
        · rw [min_eq_left h5, mul_zero] at h4; exact (min_le_left _ _).trans (by linarith [hx.2])
        · rw [min_eq_right h5] at h4; exact (min_le_right _ _).trans (by linarith)
      · rw [next_last ha hq M j _ _ _ g hg hl, hl, build_last]
        refine (min_le_right _ _).trans ?_
        have h4 := ((hV.good m).bound x (true :: g) hx.1 hx.2).1
        rw [div_eq_mul_one_div, hb1] at h4
        have h5 : 0 ≤ owe (gamble ha hq M (some j)) (N / (N + 1)) (saves (toll a) (some j)) m x (false :: g) :=
          (le_price h0 h1 ha hq M (some j) hx).1 (hx.2.trans (late_price h0 h1 ha hq M j (false :: g) (by simpa using hg) (by simp; omega))) m
        have h6 := mul_le_mul_of_nonneg_left h4 h0
        have h7 := mul_nonneg h0 h5
        rw [show (N : ℝ) / (N + 1) * -(x * (N + 1)) = -(x * (N / (N + 1) * (N + 1))) by ring, hNβ] at h6
        nlinarith [mul_le_mul_of_nonneg_left h6 hq'.1, mul_le_mul_of_nonneg_left h7 (sub_nonneg.2 hq'.2)]

include hq in
/-- The price of a skill that is still being built. -/
lemma price_build {h : List Bool} (hh : true ∉ h) (hl : h.length ≤ M (some j)) :
    ∃ R Q : ℝ, (R = geo ((N : ℝ) / (N + 1)) (M (some j) + 1 - h.length) ∧ Q ≤ q (some j)) ∧ 1 ≤ R ∧ 0 ≤ Q ∧ Q ≤ 1 ∧ ∀ (w : ℝ) (hw : ∀ i, 0 ≤ w * q i ∧ w * q i ≤ 1), 0 ≤ w * Q ∧ w * Q ≤ 1 ∧
      keptPrice (gamble ha hw M (some j)) (N / (N + 1)) (saves (toll a) (some j)) h = (R - w * Q) / (R + N * (w * Q)) := by
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hp := pow_nonneg h0 (M (some j) - h.length)
  have hp1 : ((N : ℝ) / (N + 1)) ^ (M (some j) - h.length) ≤ 1 := pow_le_one₀ h0 h1.le
  have hR : 1 ≤ geo ((N : ℝ) / (N + 1)) (M (some j) + 1 - h.length) := by
    rw [show M (some j) + 1 - h.length = (M (some j) - h.length) + 1 by omega, geo_succ]
    linarith [mul_nonneg h0 (geo_mem h0 h1 (M (some j) - h.length)).1]
  have hq' := hq (some j)
  refine ⟨_, q (some j) * ((N : ℝ) / (N + 1)) ^ (M (some j) - h.length), ⟨rfl, mul_le_of_le_one_right hq'.1 hp1⟩, hR, mul_nonneg hq'.1 hp, under_one hq'.2 hp hp1, fun w hw => ?_⟩
  have hw' := hw (some j)
  rw [← mul_assoc]
  have hQ0 := mul_nonneg hw'.1 hp
  have hQ1 := under_one hw'.2 hp hp1
  refine ⟨hQ0, hQ1, ?_⟩
  set R := geo ((N : ℝ) / (N + 1)) (M (some j) + 1 - h.length)
  have key := fun x hx => le_build (x := x) hN ha hw M j hx hh hl
  have hbd : ∀ x, build N (w * q (some j)) (M (some j)) x h.length = R - w * q (some j) * ((N : ℝ) / (N + 1)) ^ (M (some j) - h.length) - x * (R + N * (w * q (some j) * ((N : ℝ) / (N + 1)) ^ (M (some j) - h.length))) := fun x => by rw [build]; ring
  set Q := w * q (some j) * ((N : ℝ) / (N + 1)) ^ (M (some j) - h.length)
  have hD : 0 < R + N * Q := by linarith [mul_nonneg hN'.le hQ0]
  have hb := toll_mem (K := K) ha
  have hr := price_range h0 h1 ha hw M (some j) h
  refine le_antisymm ?_ ((key _ ⟨div_nonneg (by linarith) hD.le, (div_le_one hD).2 (by linarith [mul_nonneg hN'.le hQ0])⟩).2 ?_)
  · have h3 := (key _ ⟨hr.1, hr.2.trans ?_⟩).1 le_rfl
    · rw [hbd] at h3; rw [le_div_iff₀ hD]; linarith
    · rw [saves_silent hb hh, toll_some]; split_ifs <;> exact le_rfl
  · rw [hbd, div_mul_cancel₀ _ hD.ne', sub_self]

end Build

/-- A discount that fits the life leaves `1 / e` of its last episode. -/
lemma life_pow {N : ℕ} (hN : 0 < N) : 1 ≤ Real.exp 1 * ((N : ℝ) / (N + 1)) ^ N := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have h1 : (1 + 1 / (N : ℝ)) ^ N ≤ Real.exp 1 := calc
    (1 + 1 / (N : ℝ)) ^ N ≤ Real.exp (1 / N) ^ N := pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp (1 / (N : ℝ))]) _
    _ = Real.exp 1 := by rw [← Real.exp_natCast_mul]; congr 1; field_simp
  calc (1 : ℝ) = (1 + 1 / (N : ℝ)) ^ N * ((N : ℝ) / (N + 1)) ^ N := by rw [← mul_pow, show (1 + 1 / (N : ℝ)) * (N / (N + 1)) = 1 by field_simp, one_pow]
    _ ≤ _ := mul_le_mul_of_nonneg_right h1 (by positivity)

section Cliff
variable {N : ℕ} (hN : 0 < N) (ha : 0 ≤ a ∧ a ≤ 1) {q : Option (Fin K) → ℝ} (hq : ∀ i, 0 ≤ q i ∧ q i ≤ 1) (M : Option (Fin K) → ℕ) {w : ℝ}

lemma doubt_mem (hw : 0 ≤ w ∧ w ≤ 1) (hq : ∀ i, 0 ≤ q i ∧ q i ≤ 1) (i : Option (Fin K)) : 0 ≤ w * q i ∧ w * q i ≤ 1 := ⟨mul_nonneg hw.1 (hq i).1, under_one hw.2 (hq i).1 (hq i).2⟩

include hN

/-- Finished, steady or late: the price does not depend on the belief. -/
lemma price_fixed (i : Option (Fin K)) (h : List Bool) (hf : true ∈ h ∨ i = none ∨ M i < h.length) :
    ∃ g, (g = 0 ∨ a ≤ g) ∧ 0 ≤ g ∧ ∀ (w : ℝ) (hw : ∀ i, 0 ≤ w * q i ∧ w * q i ≤ 1), keptPrice (gamble ha hw M i) (N / (N + 1)) (saves (toll a) i) h = g := by
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have hb := toll_mem (K := K) ha
  by_cases ht : true ∈ h
  · refine ⟨0, .inl rfl, le_rfl, fun w hw => ?_⟩
    have := price_range h0 h1 ha hw M i h
    rw [saves_true hb ht] at this; exact le_antisymm this.2 this.1
  · rcases i with _ | j
    · exact ⟨a, .inr le_rfl, ha.1, fun w hw => le_antisymm (steady_le h0 h1 ha hw M h) (steady_price h0 h1 ha hw M h ht)⟩
    · have hl : M (some j) < h.length := by simpa [ht] using hf
      refine ⟨1, .inr ha.2, zero_le_one, fun w hw => le_antisymm ((price_range h0 h1 ha hw M _ h).2.trans ?_) (late_price h0 h1 ha hw M j h ht hl)⟩
      rw [saves_silent hb ht, toll_some]; split_ifs <;> exact le_rfl

include hq

/-- Above the threshold every skill still being built is believed to be worth it. -/
lemma worth (hw : 0 < w ∧ w ≤ 1) (j : Fin K) (h : Real.exp 1 * (M (some j) + 1) ≤ w * q (some j) * a * N) {g : List Bool} (hg : true ∉ g) (hl : g.length ≤ M (some j)) :
    keptPrice (gamble ha (doubt_mem ⟨hw.1.le, hw.2⟩ hq) M (some j)) (N / (N + 1)) (saves (toll a) (some j)) g < a := by
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have hw' := doubt_mem ⟨hw.1.le, hw.2⟩ hq
  set p := w * q (some j) with hp
  have hp' : 0 ≤ p ∧ p ≤ 1 := hw' (some j)
  have hNp : p * a * N ≤ N := by have := under_one hp'.2 ha.1 ha.2; nlinarith [(Nat.cast_nonneg N : (0 : ℝ) ≤ N)]
  have he : 1 ≤ Real.exp 1 := Real.one_le_exp zero_le_one
  have hM0 : (0 : ℝ) ≤ M (some j) := Nat.cast_nonneg _
  have hMN : M (some j) ≤ N := by exact_mod_cast (show ((M (some j) : ℕ) : ℝ) ≤ N by nlinarith)
  have hp0 : 0 < p := by
    rcases hp'.1.lt_or_eq with h2 | h2
    · exact h2
    · rw [← h2, zero_mul, zero_mul] at h; nlinarith
  by_contra hlt
  have h3 := (le_build hN ha hw' M j ha hg hl).1 (not_lt.1 hlt)
  rw [build, ← hp] at h3
  have h4 : geo ((N : ℝ) / (N + 1)) (M (some j) + 1 - g.length) ≤ M (some j) + 1 := by
    refine (sum_le_sum fun t _ => pow_le_one₀ h0 h1.le).trans ?_
    rw [sum_const, card_range, nsmul_eq_mul, mul_one]; exact_mod_cast Nat.sub_le _ _
  have h5 : 1 ≤ Real.exp 1 * ((N : ℝ) / (N + 1)) ^ (M (some j) - g.length) := (life_pow hN).trans (mul_le_mul_of_nonneg_left (pow_le_pow_of_le_one h0 h1.le (by omega)) (by linarith))
  have h6 : (1 - a) * geo ((N : ℝ) / (N + 1)) (M (some j) + 1 - g.length) ≤ M (some j) + 1 := (mul_le_of_le_one_left (geo_mem h0 h1 _).1 (by linarith [ha.1])).trans h4
  have h7 : 0 ≤ p * (1 + N * a) := mul_nonneg hp'.1 (by have := mul_nonneg (Nat.cast_nonneg N : (0 : ℝ) ≤ N) ha.1; linarith)
  have h8 := mul_le_mul_of_nonneg_left h5 h7
  have h9 := mul_le_mul_of_nonneg_left (h3.trans (sub_le_sub_right h6 _)) (by linarith : 0 ≤ Real.exp 1)
  linarith

/-- **The cliff**: a doubt above the threshold costs nothing. Each skill `j` can be had with chance `q j`, after `M j` practices, and is believed in with the part `w` of that chance.
If the loss of building it, `M j + 1`, is at most `1 / e` of what it is believed to save in `N` episodes, `w * q j * a * N`, then the rule of least price under the doubt is one under the true law, so that it loses at most `1 + e` times what any agent in the true world loses. -/
theorem cliff (hw : 0 < w ∧ w ≤ 1) (h : ∀ j : Fin K, Real.exp 1 * (M (some j) + 1) ≤ w * q (some j) * a * N) {r : List ((Option (Fin K) × Bool) × Bool) → Option (Fin K) × Bool}
    (hr : Rule (saves (toll a)) (fun i => keptPrice (gamble ha (doubt_mem ⟨hw.1.le, hw.2⟩ hq) M i) (N / (N + 1)) (saves (toll a) i)) r) (σ : List ((Option (Fin K) × Bool) × Bool) → Option (Fin K) × Bool) :
    short (gamble ha hq M) (saves (toll a)) r N ≤ (1 + Real.exp 1) * short (gamble ha hq M) (saves (toll a)) σ N := by
  have hb := toll_mem (K := K) ha
  have hS : Saves (gamble ha hq M) (saves (toll a)) := comes_saves
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hq1 : ∀ i, 0 ≤ 1 * q i ∧ 1 * q i ≤ 1 := by simpa using hq
  have hw' := doubt_mem ⟨hw.1.le, hw.2⟩ hq
  have e1 : gamble ha hq M = gamble ha hq1 M := by congr 1; funext i; rw [one_mul]
  set P := fun i => keptPrice (gamble ha hw' M i) (N / (N + 1)) (saves (toll a) i) with hP
  set T := fun i => keptPrice (gamble ha hq1 M i) (N / (N + 1)) (saves (toll a) i) with hT
  -- each skill is either priced the same, or still being built
  have kind : ∀ i g, (P i g = T i g ∧ (P i g = 0 ∨ a ≤ P i g) ∧ 0 ≤ T i g) ∨ (P i g < a ∧ saves (toll a) i g = 1 ∧ ∃ R Q : ℝ, 1 ≤ R ∧ 0 ≤ Q ∧ Q ≤ 1 ∧ P i g = (R - w * Q) / (R + N * (w * Q)) ∧ T i g = (R - Q) / (R + N * Q)) := fun i g => by
    by_cases hf : true ∈ g ∨ i = none ∨ M i < g.length
    · obtain ⟨c, h2, h3, h4⟩ := price_fixed hN ha M i g hf
      exact .inl ⟨(h4 w hw').trans (h4 1 hq1).symm, by rw [hP]; dsimp only; rw [h4 w hw']; exact h2, by rw [hT]; dsimp only; rw [h4 1 hq1]; exact h3⟩
    · push Not at hf
      obtain ⟨j, rfl⟩ := Option.ne_none_iff_exists'.1 hf.2.1
      obtain ⟨R, Q, -, h2, h3, h4, h5⟩ := price_build hN ha hq M j hf.1 hf.2.2
      refine .inr ⟨worth hN ha hq M hw j (h j) hf.1 hf.2.2, ?_, R, Q, h2, h3, h4, (h5 w hw').2.2, (h5 1 hq1).2.2.trans (by rw [one_mul])⟩
      rw [saves_silent hb hf.1, toll_some]; split_ifs <;> rfl
  have low : ∀ i g, T i g ≤ P i g := fun i g => by
    rcases kind i g with ⟨h2, -⟩ | ⟨-, -, R, Q, h2, h3, h4, h5, h6⟩
    · exact h2.ge
    · have h7 := mul_nonneg hw.1.le h3
      have h8 : w * Q ≤ Q := mul_le_of_le_one_left h3 hw.2
      rw [h5, h6]
      exact div_le_div₀ (by linarith) (by linarith) (by linarith [mul_nonneg hN'.le h7]) (by linarith [mul_le_mul_of_nonneg_left h8 hN'.le])
  have order : ∀ i j g g', P i g ≤ P j g' → T i g ≤ T j g' := fun i j g g' hle => by
    rcases kind j g' with ⟨h2, -⟩ | ⟨hj, -, R', Q', h2, h3, h4, h5, h6⟩
    · exact (low i g).trans (hle.trans h2.le)
    · rcases kind i g with ⟨k2, k3, -⟩ | ⟨-, -, R, Q, k2, k3, k4, k5, k6⟩
      · rcases k3 with k3 | k3
        · rw [← k2, k3, h6]; exact div_nonneg (by linarith) (by linarith [mul_nonneg hN'.le h3])
        · exact absurd (k3.trans hle) (not_le.2 hj)
      · have d1 := mul_nonneg hw.1.le h3
        have d2 := mul_nonneg hw.1.le k3
        rw [k5, h5, div_le_div_iff₀ (by linarith [mul_nonneg hN'.le d2]) (by linarith [mul_nonneg hN'.le d1])] at hle
        have h7 : (w * (N + 1)) * (R * Q') ≤ (w * (N + 1)) * (R' * Q) := by linarith
        have h8 := le_of_mul_le_mul_left h7 (mul_pos hw.1 (by linarith))
        rw [k6, h6, div_le_div_iff₀ (by linarith [mul_nonneg hN'.le k3]) (by linarith [mul_nonneg hN'.le h3])]
        nlinarith [mul_le_mul_of_nonneg_left h8 (by linarith : (0 : ℝ) ≤ N + 1)]
  have hr' : Rule (saves (toll a)) T r := by
    refine ⟨fun H j => order _ _ _ _ (hr.least H j), fun H h2 => (low _ _).trans_lt (hr.practise H h2), fun H h2 => ?_⟩
    rcases kind (r H).1 (own (r H).1 H) with ⟨h3, -⟩ | ⟨h3, h4, -⟩
    · exact h3.symm.trans (hr.live H h2)
    · have h5 := hr.live H h2
      change P _ _ = _ at h5
      rw [h4] at h5; linarith [ha.2]
  rw [e1]
  exact kept_const_exp (A := gamble ha hq1 M) comes_saves zero_le_one hN hr' σ

/-- **Below it the doubt costs without bound.** If building is believed not to pay for itself, the rule stays with the steady skill for all `N` episodes, and loses `a * q j` in each of them that a skill `j` would have saved. -/
theorem cliff_below (hw : 0 ≤ w ∧ w ≤ 1) (hM : ∀ j : Fin K, M (some j) ≤ N) (h : ∀ j : Fin K, Real.exp 1 * (w * q (some j) * (1 + a * N)) < (1 - a) * (M (some j) + 1)) {r : List ((Option (Fin K) × Bool) × Bool) → Option (Fin K) × Bool}
    (hr : Rule (saves (toll a)) (fun i => keptPrice (gamble ha (doubt_mem hw hq) M i) (N / (N + 1)) (saves (toll a) i)) r) (j : Fin K) :
    a * q (some j) * N ≤ short (gamble ha hq M) (saves (toll a)) r N := by
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have hw' := doubt_mem hw hq
  have hb := toll_mem (K := K) ha
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have : Nonempty (Option (Fin K)) := ⟨none⟩
  have hS : Saves (gamble ha hq M) (saves (toll a)) := comes_saves
  have dear : ∀ j : Fin K, a < keptPrice (gamble ha hw' M (some j)) (N / (N + 1)) (saves (toll a) (some j)) [] := fun j => by
    obtain ⟨R, Q, ⟨hR, hQ⟩, h2, h3, -, h5⟩ := price_build hN ha hq M j (h := []) (by simp) (Nat.zero_le _)
    have h6 : (M (some j) + 1) * ((N : ℝ) / (N + 1)) ^ N ≤ R := by
      rw [hR, geo, List.length_nil, Nat.sub_zero]
      refine le_trans (le_of_eq ?_) (sum_le_sum fun t ht => pow_le_pow_of_le_one h0 h1.le (show t ≤ N by have := mem_range.1 ht; have := hM j; omega))
      rw [sum_const, card_range, nsmul_eq_mul]; push_cast; rfl
    have hD := mul_nonneg hN'.le (h5 w hw').1
    rw [(h5 w hw').2.2, lt_div_iff₀ (by linarith)]
    have h7 : 0 ≤ 1 + a * N := by linarith [mul_nonneg ha.1 hN'.le]
    have h8 : w * Q * (1 + a * N) ≤ w * q (some j) * (1 + a * N) := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hQ hw.1) h7
    have h9 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (life_pow hN) (by positivity : (0 : ℝ) ≤ M (some j) + 1)) (sub_nonneg.2 ha.2)
    have h10 := mul_le_mul_of_nonneg_left h6 (sub_nonneg.2 ha.2)
    have h11 : Real.exp 1 * (w * q (some j) * (1 + a * N)) < Real.exp 1 * ((1 - a) * R) := by
      refine (h j).trans_le ?_
      have := mul_le_mul_of_nonneg_left h10 (Real.exp_pos 1).le
      linarith
    have h12 := lt_of_mul_lt_mul_left h11 (Real.exp_pos 1).le
    linarith
  have stay : ∀ ω t, (∀ j : Fin K, own (some j) (hist (sees (gamble ha hq M)) r ω t) = []) ∧ (r (hist (sees (gamble ha hq M)) r ω t)).1 = none := fun ω t => by
    have go : ∀ H, (∀ j : Fin K, own (some j) H = []) → (r H).1 = none := fun H h2 => by
      rcases hi : (r H).1 with _ | j
      · rfl
      · have h3 := hr.least H none
        rw [hi, h2 j] at h3
        exact absurd (h3.trans (steady_le h0 h1 ha hw' M _)) (not_le.2 (dear j))
    induction t with
    | zero => exact ⟨fun _ => rfl, go _ fun _ => rfl⟩
    | succ t ih =>
      have h2 : ∀ j : Fin K, own (some j) (hist (sees (gamble ha hq M)) r ω (t + 1)) = [] := fun j => by
        rw [own_next, ite_eq_right fun h3 => by have := ih.2; rw [h3] at this; simp at this]; exact ih.1 j
      exact ⟨h2, go _ h2⟩
  have each : ∀ t, a ≤ loss (gamble ha hq M) (saves (toll a)) r t := fun t => by
    have := integral_mono (μ := prior (gamble ha hq M)) (Nice.const a).int (lost_nice (A := gamble ha hq M) hS.mem t).int (g := fun ω => lost (gamble ha hq M) (saves (toll a)) r ω t) fun ω => ?_
    · rwa [integral_const, probReal_univ, one_smul] at this
    · change a ≤ lost (gamble ha hq M) (saves (toll a)) r ω t
      rw [lost, cost, (stay ω t).2]
      have silent : true ∉ own none (hist (sees (gamble ha hq M)) r ω t) := by
        rw [own_hist, pre_mem]; rintro ⟨k, -, h2⟩; simp [comes, start] at h2
      split_ifs
      · simp [comes, start, toll]
      · rw [saves_silent hb silent]; split_ifs; exacts [ha.2, by simp [toll]]
  have best : ∫ ω, floor (gamble ha hq M) ω ∂prior (gamble ha hq M) ≤ a * (1 - q (some j)) := by
    have h2 : ∀ ω, floor (gamble ha hq M) ω ≤ (fun e : Bool => if e then 0 else a) (ω (some j)) := fun ω => by
      cases hω : ω (some j)
      · exact (floor_le ω none 0).trans (by simp [loses, comes, start, toll])
      · exact (floor_le ω (some j) (M (some j))).trans (by simp [loses, comes, start, hω])
    refine (integral_mono floor_nice.int (.of_finite) h2).trans (le_of_eq ?_)
    have h3 := mean_one (gamble ha hq M) (some j) (f := fun e : Bool => if e then (0 : ℝ) else a) ⟨measurable_of_finite _, a, fun e => by cases e <;> simp [abs_of_nonneg ha.1, ha.1]⟩
    refine h3.trans ((coin_integral (hq (some j)) _).trans ?_)
    simp [mul_comm]
  have h2 : ∑ _t ∈ range N, a * q (some j) ≤ short (gamble ha hq M) (saves (toll a)) r N := sum_le_sum fun t _ => by linarith [each t]
  rwa [sum_const, card_range, nsmul_eq_mul, mul_comm] at h2

end Cliff

/-- These skills are skills in the sense of `grain`. -/
lemma gamble_course (ha : 0 ≤ a ∧ a ≤ 1) {q : Option (Fin K) → ℝ} (hq : ∀ i, 0 ≤ q i ∧ q i ≤ 1) (M : Option (Fin K) → ℕ) (i : Option (Fin K)) : Course (gamble ha hq M i) (saves (toll a) i) (M i + 1) (M i + 1) := by
  have hS : Saves (gamble ha hq M) (saves (toll a)) := comes_saves
  have hb := toll_mem (K := K) ha i
  refine ⟨hS.mem i, hS.anti i, hS.real i, fun k e => ?_, fun k e => ⟨M i, Nat.lt_succ_self _, ?_⟩, fun e => ?_⟩
  · refine (min_le_right _ _).trans (le_of_eq ?_)
    by_cases h : start M i e ≤ k <;> simp [comes, h]
  · by_cases h : i ≠ none ∧ e = true
    · have : start M i e ≤ M i := by rw [start, ite_eq_left h]
      simp only [comes, this, ite_true]; split_ifs; exacts [le_rfl, hb.1]
    · have h2 : ∀ k : ℕ, ¬ start M i e ≤ k := fun k => by rw [start, ite_eq_right h]; simp
      simp only [comes, h2, ite_false]; exact le_rfl
  · refine (sum_le_sum fun k _ => (gamble ha hq M i).loss_le k e).trans (le_of_eq ?_)
    simp

/-! ### False hope is paid for by each skill -/

/-- No skill is good. -/
noncomputable abbrev barren (K : ℕ) (ha : 0 ≤ a ∧ a ≤ 1) := gamble (K := K) ha (q := fun _ => 0) (fun _ => ⟨le_rfl, zero_le_one⟩) 0

/-- Each skill but `none` is good from its first practice on with chance 1/2, on its own. -/
noncomputable abbrev hopeful (K : ℕ) (ha : 0 ≤ a ∧ a ≤ 1) := gamble (K := K) ha (q := fun _ => 1 / 2) (fun _ => half_mem) 0

/-- The belief keeps half of the truth. -/
lemma half_true : ENNReal.ofReal (1 / 2) • coin 0 ≤ coin (1 / 2) := coin_grain (by norm_num) (by norm_num) (by norm_num)

/-- Try one skill after the other, live by the first that is good, and else keep to the steady one. -/
noncomputable def hunt (H : List ((Option (Fin K) × Bool) × Bool)) : Option (Fin K) × Bool :=
  if h : ∃ j : Fin K, true ∈ own (some j) H then (some h.choose, false) else if h : H.length < K then (some ⟨H.length, h⟩, true) else (none, true)

lemma fresh_price {N : ℕ} (hN : 0 < N) (ha : 0 < a ∧ a ≤ 1) (haN : 1 ≤ a * N) (j : Fin K) : keptPrice (hopeful K ⟨ha.1.le, ha.2⟩ (some j)) (N / (N + 1)) (saves (toll a) (some j)) [] < a := by
  by_contra hlt
  have h2 := (le_build hN ⟨ha.1.le, ha.2⟩ (fun _ => half_mem) 0 j ⟨ha.1.le, ha.2⟩ (h := []) (by simp) (Nat.zero_le _)).1 (not_lt.1 hlt)
  rw [show ([] : List Bool).length = (0 : Option (Fin K) → ℕ) (some j) from rfl, build_last] at h2
  linarith [ha.1]

lemma floor_top (ha : 0 ≤ a ∧ a ≤ 1) {p : ℝ} (hp : 0 ≤ p ∧ p ≤ 1) (ω : Option (Fin K) → Bool) : floor (gamble ha (q := fun _ => p) (fun _ => hp) 0) ω ≤ a := (floor_le ω none 0).trans (by simp [loses, comes, start, toll])

lemma floor_bare (ha : 0 ≤ a ∧ a ≤ 1) {p : ℝ} (hp : 0 ≤ p ∧ p ≤ 1) {ω : Option (Fin K) → Bool} (h : ∀ j, ω (some j) = false) : a ≤ floor (gamble ha (q := fun _ => p) (fun _ => hp) 0) ω :=
  le_ciInf fun p => by
    obtain ⟨(_ | j), k⟩ := p
    · simp [loses, comes, start, toll]
    · simpa [loses, comes, start, toll, h j] using ha.2

lemma sure (ha' : 0 ≤ a ∧ a ≤ 1) : ∀ᵐ ω ∂prior (barren K ha'), ∀ i, ω i = false := ae_all_iff.2 fun i => by
  have := (measurePreserving_eval (fun i => (barren K ha' i).law) i).measureReal_preimage (s := {true}) (measurableSet_singleton true).nullMeasurableSet
  have h2 : (prior (barren K ha')).real {ω | ω i = true} = 0 := this.trans (coin_real ⟨le_rfl, zero_le_one⟩).1
  refine (measure_mono_null (fun ω hω => ?_) ((measureReal_eq_zero_iff (measure_ne_top _ _)).1 h2))
  simpa using hω

lemma early {N : ℕ} (hN : 0 < N) (ha : 0 < a ∧ a ≤ 1) (haN : 1 ≤ a * N) {r : List ((Option (Fin K) × Bool) × Bool) → Option (Fin K) × Bool} (hr : Rule (saves (toll a)) (fun i => keptPrice (hopeful K ⟨ha.1.le, ha.2⟩ i) (N / (N + 1)) (saves (toll a) i)) r) {t : ℕ} (ht : t < K) :
    1 ≤ loss (barren K ⟨ha.1.le, ha.2⟩) (saves (toll a)) r t := by
  have ha' : 0 ≤ a ∧ a ≤ 1 := ⟨ha.1.le, ha.2⟩
  have hb := toll_mem (K := K) ha'
  have : Nonempty (Option (Fin K)) := ⟨none⟩
  have hS : Saves (barren K ha') (saves (toll a)) := comes_saves
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have := integral_mono_ae (μ := prior (barren K ha')) (Nice.const 1).int (lost_nice (A := barren K ha') hS.mem t).int (g := fun ω => lost (barren K ha') (saves (toll a)) r ω t) ((sure ha').mono fun ω hω => ?_)
  · rwa [integral_const, probReal_univ, one_smul] at this
  · change 1 ≤ lost (barren K ha') (saves (toll a)) r ω t
    have silent : ∀ i, true ∉ own i (hist (sees (barren K ha')) r ω t) := fun i => by
      rw [own_hist, pre_mem]; rintro ⟨k, -, h2⟩; simp [comes, start, hω i] at h2
    obtain ⟨j, hj⟩ : ∃ j : Fin K, own (some j) (hist (sees (barren K ha')) r ω t) = [] := by
      by_contra hne
      push Not at hne
      have h2 := sum_own (hist (sees (barren K ha')) r ω t)
      rw [hist_length, Fintype.sum_option] at h2
      have h3 : ∑ _j : Fin K, 1 ≤ ∑ j : Fin K, (own (some j) (hist (sees (barren K ha')) r ω t)).length := sum_le_sum fun j _ => List.length_pos_of_ne_nil (hne j)
      simp only [sum_const, card_univ, Fintype.card_fin, smul_eq_mul, mul_one] at h3
      omega
    have h2 := hr.least (hist (sees (barren K ha')) r ω t) (some j)
    rcases hi : (r (hist (sees (barren K ha')) r ω t)).1 with _ | i
    · have h3 := steady_price (K := K) (q := fun _ => 1 / 2) h0 h1 ha' (fun _ => half_mem) 0 _ (silent none)
      rw [hi, hj] at h2
      exact absurd (h3.trans h2) (not_le.2 (fresh_price hN ha haN j))
    · rw [lost, cost, hi]
      split_ifs
      · simp [comes, start, toll, hω (some i)]
      · rw [saves_silent hb (silent (some i))]; simp [toll]

lemma hunt_inv (ha' : 0 ≤ a ∧ a ≤ 1) (ω : Option (Fin K) → Bool) (t : ℕ) : (∃ j : Fin K, true ∈ own (some j) (hist (sees (hopeful K ha')) hunt ω t)) ∨ ∀ j : Fin K, (j : ℕ) < t → ω (some j) = false := by
  induction t with
  | zero => exact .inr fun j hj => absurd hj (Nat.not_lt_zero _)
  | succ t ih =>
    by_cases hg : ∃ j : Fin K, true ∈ own (some j) (hist (sees (hopeful K ha')) hunt ω t)
    · obtain ⟨j, hj⟩ := hg
      refine .inl ⟨j, ?_⟩
      rw [own_next]; split_ifs; exacts [List.mem_cons_of_mem _ hj, hj]
    · have ih := ih.resolve_left hg
      by_cases ht : t < K
      · have hm : hunt (hist (sees (hopeful K ha')) hunt ω t) = (some ⟨t, ht⟩, true) := by simp only [hunt, dite_eq_right hg, hist_length, dite_eq_left ht]
        by_cases hω : ω (some ⟨t, ht⟩) = true
        · refine .inl ⟨⟨t, ht⟩, ?_⟩
          rw [own_next, ite_eq_left hm]; exact List.mem_cons.2 (.inl (by simp [comes, start, hω]))
        · refine .inr fun j hj => ?_
          rcases Nat.lt_succ_iff_lt_or_eq.1 hj with h2 | h2
          · exact ih j h2
          · rw [show j = ⟨t, ht⟩ from Fin.ext h2]; simpa using hω
      · exact .inr fun j _ => ih j (by omega)

lemma hunt_loss (ha' : 0 ≤ a ∧ a ≤ 1) (t : ℕ) : loss (hopeful K ha') (saves (toll a)) hunt t - ∫ ω, floor (hopeful K ha') ω ∂prior (hopeful K ha') ≤ (1 / 2) ^ t := by
  have hb := toll_mem (K := K) ha'
  have : Nonempty (Option (Fin K)) := ⟨none⟩
  have hS' : Saves (hopeful K ha') (saves (toll a)) := comes_saves
  rw [loss, ← integral_sub (lost_nice (A := hopeful K ha') hS'.mem t).int floor_nice.int]
  set s : Set (Option (Fin K) → Bool) := {ω | t < K ∧ ∀ j : Fin K, (j : ℕ) < t → ω (some j) = false} with hs
  have hsm : MeasurableSet s := (Set.toFinite _).measurableSet
  have h2 : ∀ ω, lost (hopeful K ha') (saves (toll a)) hunt ω t - floor (hopeful K ha') ω ≤ s.indicator (fun _ => 1) ω := fun ω => by
    have hfl : 0 ≤ floor (hopeful K ha') ω := le_ciInf fun p => (hopeful K ha' p.1).loss_nonneg _ _
    have hl : lost (hopeful K ha') (saves (toll a)) hunt ω t ≤ 1 := (cost_mem (A := hopeful K ha') hS'.mem _ _ _).2
    have hi : 0 ≤ s.indicator (fun _ => (1 : ℝ)) ω := Set.indicator_nonneg (fun _ _ => zero_le_one) ω
    by_cases hg : ∃ j : Fin K, true ∈ own (some j) (hist (sees (hopeful K ha')) hunt ω t)
    · have hm : hunt (hist (sees (hopeful K ha')) hunt ω t) = (some hg.choose, false) := by simp only [hunt, dite_eq_left hg]
      have h3 : lost (hopeful K ha') (saves (toll a)) hunt ω t = 0 := by rw [lost, hm, cost]; exact saves_true hb hg.choose_spec
      linarith
    · have h3 := (hunt_inv ha' ω t).resolve_left hg
      by_cases ht : t < K
      · rw [Set.indicator_of_mem (show ω ∈ s from ⟨ht, h3⟩)]; linarith
      · have hm : hunt (hist (sees (hopeful K ha')) hunt ω t) = (none, true) := by simp only [hunt, dite_eq_right hg, hist_length, dite_eq_right ht]
        have h4 : lost (hopeful K ha') (saves (toll a)) hunt ω t = a := by rw [lost, hm, cost]; simp [comes, start, toll]
        have h5 := floor_bare ha' half_mem fun j => h3 j (by omega)
        linarith
  refine (integral_mono ((lost_nice (A := hopeful K ha') hS'.mem t).sub floor_nice).int (g := s.indicator fun _ => 1) (.of_finite) h2).trans ?_
  rw [integral_indicator hsm, setIntegral_const, smul_eq_mul, mul_one]
  by_cases ht : t < K
  · have h3 : s = Set.pi Set.univ fun i : Option (Fin K) => if ∃ j : Fin K, i = some j ∧ (j : ℕ) < t then {false} else Set.univ := by
      ext ω
      simp only [hs, Set.mem_ofPred_eq, ht, true_and, Set.mem_univ_pi]
      constructor
      · intro h i; split_ifs with h4
        · obtain ⟨j, rfl, h5⟩ := h4; exact h j h5
        · trivial
      · intro h j hj; have := h (some j); rw [ite_eq_left ⟨j, rfl, hj⟩] at this; exact this
    have h4 : ∀ j : Fin K, ((hopeful K ha' (some j)).law (if ∃ j' : Fin K, some j = some j' ∧ (j' : ℕ) < t then {false} else Set.univ)).toReal = if (j : ℕ) < t then 1 / 2 else 1 := fun j => by
      by_cases hj : (j : ℕ) < t
      · rw [ite_eq_left ⟨j, rfl, hj⟩, ite_eq_left hj]; exact (coin_real half_mem).2.trans (by norm_num)
      · rw [ite_eq_right (by rintro ⟨j', h5, h6⟩; exact hj (by rwa [Option.some_inj.1 h5])), ite_eq_right hj, measure_univ, ENNReal.toReal_one]
    rw [h3, measureReal_def, prior, Measure.pi_pi, ENNReal.toReal_prod, Fintype.prod_option, prod_congr rfl fun j _ => h4 j, ite_eq_right (by simp), measure_univ, ENNReal.toReal_one, one_mul,
      Fin.prod_univ_eq_prod_range (fun j => if j < t then (1 / 2 : ℝ) else 1) K, prod_ite, prod_const, prod_const_one, mul_one]
    rw [show (range K).filter (fun j => j < t) = range t by ext j; simp only [mem_filter, mem_range]; omega, card_range]
  · have : s = ∅ := by ext ω; simp [hs, ht]
    rw [this, measureReal_empty]; positivity

/-- **The cost of a broad belief does multiply with the skills**: once for each, if the belief hopes where there is nothing. In truth no skill is good; the belief about each keeps half of the truth (`half_true`) and gives the other half to its being good.
Least price under the belief tries every skill and loses `(1 - a) K` or more. In the true world an agent that keeps to the steady skill loses nothing, and in the believed world one that tries them in turn loses at most 2. -/
theorem hope_breaks {N : ℕ} (hN : 0 < N) (hK : K ≤ N) (ha : 0 < a ∧ a ≤ 1) (haN : 1 ≤ a * N) :
    (∀ r, Rule (saves (toll a)) (fun i => keptPrice (hopeful K ⟨ha.1.le, ha.2⟩ i) (N / (N + 1)) (saves (toll a) i)) r → (1 - a) * K ≤ short (barren K ⟨ha.1.le, ha.2⟩) (saves (toll a)) r N) ∧
    (∃ σ, short (barren K ⟨ha.1.le, ha.2⟩) (saves (toll a)) σ N ≤ 0) ∧ ∃ σ, short (hopeful K ⟨ha.1.le, ha.2⟩) (saves (toll a)) σ N ≤ 2 := by
  have ha' : 0 ≤ a ∧ a ≤ 1 := ⟨ha.1.le, ha.2⟩
  have hb := toll_mem (K := K) ha'
  have : Nonempty (Option (Fin K)) := ⟨none⟩
  have hS : Saves (barren K ha') (saves (toll a)) := comes_saves
  have hS' : Saves (hopeful K ha') (saves (toll a)) := comes_saves
  obtain ⟨h0, h1, -⟩ := life_discount hN
  refine ⟨fun r hr => ?_, ⟨fun _ => (none, true), ?_⟩, hunt, (sum_le_sum fun t _ => hunt_loss ha' t).trans (sum_geometric_two_le N)⟩
  · have hF : ∫ ω, floor (barren K ha') ω ∂prior (barren K ha') ≤ a := by
      have := integral_mono (μ := prior (barren K ha')) floor_nice.int (Nice.const a).int (floor_top ha' ⟨le_refl (0 : ℝ), zero_le_one⟩)
      rwa [integral_const, probReal_univ, one_smul] at this
    have h2 : ∑ _t ∈ range K, (1 - a) ≤ ∑ t ∈ range K, (loss (barren K ha') (saves (toll a)) r t - ∫ ω, floor (barren K ha') ω ∂prior (barren K ha')) := sum_le_sum fun t ht => by linarith [early hN ha haN hr (mem_range.1 ht)]
    rw [sum_const, card_range, nsmul_eq_mul] at h2
    refine (le_of_eq (mul_comm _ _)).trans (h2.trans (sum_le_sum_of_subset_of_nonneg (range_mono hK) fun t _ _ => sub_nonneg.2 (floor_le_loss hS zero_le_one r t)))
  · refine sum_nonpos fun t _ => sub_nonpos.2 (integral_mono_ae (lost_nice (A := barren K ha') hS.mem t).int floor_nice.int ((sure ha').mono fun ω hω => ?_))
    refine le_trans (le_of_eq ?_) (floor_bare ha' ⟨le_refl (0 : ℝ), zero_le_one⟩ fun j => hω _)
    simp [lost, cost, comes, start, toll]

/-- `grain` holds in this world, and its bound is right up to a constant. -/
example {N : ℕ} (hN : 0 < N) (ha : 0 ≤ a ∧ a ≤ 1) {r : List ((Option (Fin K) × Bool) × Bool) → Option (Fin K) × Bool} (hr : Rule (saves (toll a)) (fun i => keptPrice (hopeful K ha i) (N / (N + 1)) (saves (toll a) i)) r) :
    short (barren K ha) (saves (toll a)) r N ≤ (K + 1) * (1 + 2 * Real.exp 1) := by
  have := grain (A := barren K ha) (ν := fun _ => coin (1 / 2)) (hν := fun _ => coin_prob half_mem) (w := fun _ => 1 / 2) (T := fun _ => 1) (L := fun _ => 1) zero_le_one
    (fun i => by simpa using gamble_course ha (fun _ => ⟨le_refl (0 : ℝ), zero_le_one⟩) 0 i) (fun _ => by norm_num) (fun _ => half_true) hN (fun _ => hN) hr
  refine this.trans (le_of_eq ?_)
  simp; ring

end Hope

end Grain
end Practice
end Bamdp

#print axioms Bamdp.Practice.Grain.hope_le
#print axioms Bamdp.Practice.Grain.grain
#print axioms Bamdp.Practice.Grain.hope_breaks
#print axioms Bamdp.Practice.Grain.cliff
#print axioms Bamdp.Practice.Grain.cliff_below
