import BamdpPrice

/-!
# Least price when the law of practice is unknown and common to all skills

`kept_const` in `BamdpPrice` needs skills that are independent under the agent's belief. If how practice unfolds is itself unknown and the same for all, they are independent only once the law is known.

* `common_breaks`: least price then has no constant. `K` skills and a steady one that always loses 1/4. With chance `1 / K` the law is kind, and each skill is good with chance `1 / K`; else none is. One practice of any
  skill loses 1 and shows the law. No skill's own price counts that this look serves the other `K - 1`, so least price never looks and loses at least `K / 8` in `K ^ 2` episodes. Another agent loses at most 2.
  The rule may price as it likes after a first look. The two laws are ordered: whatever the world, no practice loses more under the kind law. So an order by speed does not help. `common_rule`: there is such a rule.
* `learn_first`: not knowing the law need be paid for only once. Let `T` episodes tell the law; then follow least price for that law as if from the start. Under every law the loss is at most
  `T B + N B * (chance the law told is wrong) + (1 + e) *` what any agent loses, even one told the law beforehand. This is a plain rule: explore the law, then commit to it.
* `slow_safe`: a law that is wrong and never corrected, for skills that show nothing until they come good. Believed to come good later than they do, by a factor `c` at most: `c (1 + e)`, however many skills.
* `fast_breaks`: the other side has no bound. Believed one practice too fast, least price gives up just before the skill comes good and loses `a / 2` in every episode; another agent loses at most 2 in the whole life.
* `doubt_once`: a take-off that is doubted. Each skill, on its own, is believed to come good with only `w` times the true chance (at least), and no sooner than it does. The factor is `(1 + e) / w`, once and not for each
  skill, against what any agent loses in the believed world. Why once: in a world where some skill comes good, it is enough that one of those skills is believed in.
* `doubt_real`: that factor is needed, with a single doubted skill. In `1 / w` episodes least price never tries and loses 1/4 in each; an agent that tries twice loses at most 2, in the true world and in the believed one.

What each excludes. `common_breaks`: any constant for least price with prices per skill, however exact the belief. `learn_first`: that the cost of not knowing the law must grow with the skills, if there is a cheap way to tell it.
`slow_safe`: that an error on the slow side costs more than its own factor. `fast_breaks`: any bound by the size of the error on the fast side. `doubt_once`: that doubts about many skills multiply. `doubt_real`: a cost of doubt that grows only like `log (1 / w)`, unless something is learned without paying for it.

Computed (`benchmarks/bamdp_reference_v1/common_law.py`, job 47305, exact, forecasts written first).
* World of `common_breaks`, steady loss .05, all agents, `K` = 1 to 5: least price over optimum 1.00, 1.11, 1.44, 1.78, 2.14. A named agent, `K` = 4 to 64: at least 1.7, 3.1, 5.9, 11.6, 22.9.
* Two laws with chance 1/2 each, ordered by speed: at least 2.4, 4.8, 9.6 at `K` = 16, 32, 64. So a prior bounded below does not help either.
* Practice shows only a hint, likelihood ratio 2 at most: at least 1.2, 1.7, 2.7, 4.5 at `K` = 32, 64, 128, 256. So a bounded ratio does not help; growth is slower.
* Ten skills, good with chance .3 after 20 practices, steady loss .1. Loss over that with the true belief: believed 19, 4.2 at `N` = 1,000 and 32 at 20,000; believed 30, at most 1.34; believed 80, 3.0.
* Doubt (`benchmarks/bamdp_reference_v1/doubt.py`, job 47318, exact, forecasts first; take-off after 20 practices, never told better). Loss over that with `w` = 1: 1.0 down to `w` = 1/33, then 91 at 1/100, the most there was to lose;
  the same for 1, 10 and 100 skills. With 10 skills and less to lose (job 47317), one doubt common to all: 1.5 at `w` = 1/5, 8.7 at 1/10, where a doubt for each skill still costs nothing, since every failure feeds the common doubt.
* The other error, a false hope that each skill pays after 20 practices (chance 1/2, none does): 19 for each skill if the hopes are separate, 19 in all if the law is common.

What it does not say.
* Losses are within `[0, B]`, `B` known: the best pay possible is finite. If pay has no bound but a finite mean, and is cut at `B`, the cut adds at most `N` times the mean of what the best skill pays above `B` (by hand). If half of the promised
  gain sits in a few draws in ten thousand, that term is about half of the promised gain, and the theorems say little.
* `doubt_once` compares with the believed world, where trying is often in vain. Against an agent in the true world alone no factor in `w` holds, even with one skill (by hand, and job 47318): it comes good after 1 practice, or with chance
  `ε` after `1 / ε`; with `w` = 1/2 the loss is 6, 16, 51, 151 at `1 / ε` = 10, 30, 100, 300, against 2.
* If the doubt is about a law common to all, any agent loses under the true law at most `1 / w` times its mean loss under the belief, since no loss is negative (by hand). Least price then lacks its own constant (`common_breaks`).
* One network serves all skills, and a skill left alone may come back better. Not covered.
* No condition is given under which least price itself keeps a constant while the law is learned. That is open.
* `learn_first` needs a way to tell the law that is cheap; how cheap it can be is not studied, nor whether `T B` is needed. It treats a wrong law as a loss of the whole life.
* `slow_safe` takes the true and the believed time for each world. For one silent skill only the chances count, so it is enough that the believed chance to be good by `k` lies between the true ones at `k / c` and `k` (by hand).
  Skills that show progress before they come good are not covered, here and in `doubt_once`: there a slow belief may also take a good skill for a bad one.
* `Settles` breaks ties: who has a skill that came good lives by it. `settles_exists`: the rule can be had that way.
* No claim that anything here is new.
-/

open MeasureTheory
open scoped BigOperators
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace CommonLaw
open Finset Price


/-! ### Skills that come good all at once -/

section Silent
variable {E : Type*} [MeasurableSpace E]

/-- A skill that loses `b` and shows nothing until `τ` practices are done, and loses nothing from then on. `τ = ⊤`: it never comes good. -/
noncomputable def comes (μ : Measure E) (hμ : IsProbabilityMeasure μ) (b : ℝ) (hb : 0 ≤ b ∧ b ≤ 1) (τ : E → ℕ∞) (hτ : ∀ k : ℕ, MeasurableSet {e | τ e ≤ k}) : Skill E Bool 1 where
  law := μ
  prob := hμ
  out k e := decide (τ e ≤ k)
  loss k e := if τ e ≤ k then 0 else b
  out_meas k := by
    refine measurable_to_bool ?_
    have : (fun e => decide (τ e ≤ k)) ⁻¹' {true} = {e | τ e ≤ k} := by ext e; simp
    rw [this]; exact hτ k
  loss_meas k := Measurable.ite (hτ k) measurable_const measurable_const
  loss_nonneg k e := by split_ifs; exacts [le_rfl, hb.1]
  loss_le k e := by split_ifs; exacts [zero_le_one, hb.2]

lemma pre_mem {I : Type*} {F : I → Type*} [∀ i, MeasurableSpace (F i)] {i : I} {O : Type*} [MeasurableSpace O] {B : ℝ} (S : Skill (F i) O B) (e : F i) (o : O) (L : ℕ) : o ∈ pre S e L ↔ ∃ k < L, S.out k e = o := by
  induction L with
  | zero => simp [pre]
  | succ L ih =>
    rw [pre, List.mem_cons, ih]
    constructor
    · rintro (h | ⟨k, h1, h2⟩)
      exacts [⟨L, Nat.lt_succ_self L, h.symm⟩, ⟨k, by omega, h2⟩]
    · rintro ⟨k, h1, h2⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 h1 with h | rfl
      exacts [.inr ⟨k, h, h2⟩, .inl h2.symm]

end Silent

/-- What a saved state loses: `b` until the skill has come good, 0 after it, 1 before any practice. -/
noncomputable def saves {I : Type*} (b : I → ℝ) (i : I) : List Bool → ℝ := record 1 fun o => if o then 0 else b i

section Slow
variable {I : Type*} [Fintype I] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {μ : ∀ i, Measure (E i)} {hμ : ∀ i, IsProbabilityMeasure (μ i)} {b : I → ℝ} {hb : ∀ i, 0 ≤ b i ∧ b i ≤ 1}

lemma saves_true (hb : ∀ i, 0 ≤ b i ∧ b i ≤ 1) {i : I} {h : List Bool} (ht : true ∈ h) : saves b i h = 0 := by
  induction h with
  | nil => simp at ht
  | cons o h ih =>
    have h0 : 0 ≤ saves b i h := by
      clear ih ht
      induction h with
      | nil => exact zero_le_one
      | cons o h ih => exact le_min ih (by change 0 ≤ if o then 0 else b i; split_ifs; exacts [le_rfl, (hb i).1])
    change min (saves b i h) (if o then 0 else b i) = 0
    rcases List.mem_cons.1 ht with h1 | h1
    · rw [← h1]; simpa using h0
    · rw [ih h1]; exact min_eq_left (by split_ifs; exacts [le_rfl, (hb i).1])

lemma saves_silent (hb : ∀ i, 0 ≤ b i ∧ b i ≤ 1) {i : I} {h : List Bool} (ht : true ∉ h) : saves b i h = if h.length = 0 then 1 else b i := by
  induction h with
  | nil => rfl
  | cons o h ih =>
    obtain rfl : o = false := by cases o; rfl; simp at ht
    change min (saves b i h) (b i) = _
    rw [ih fun h1 => ht (List.mem_cons_of_mem _ h1)]
    simp only [List.length_cons, Nat.succ_ne_zero, ite_false]
    split_ifs; exacts [min_eq_right (hb i).2, min_self _]

lemma comes_saves {τ : ∀ i, E i → ℕ∞} {hτ : ∀ i (k : ℕ), MeasurableSet {e | τ i e ≤ k}} : Saves (fun i => comes (μ i) (hμ i) (b i) (hb i) (τ i) (hτ i)) (saves b) :=
  record_saves (A := fun i => comes (μ i) (hμ i) (b i) (hb i) (τ i) (hτ i)) zero_le_one (fun i o => by split_ifs; exacts [⟨le_rfl, zero_le_one⟩, hb i]) fun i k e => by simp [comes]

/-- Who has a skill that came good lives by it. -/
def Settles (r : List ((I × Bool) × Bool) → I × Bool) : Prop := ∀ H, (∃ i, true ∈ own i H) → (r H).2 = false ∧ true ∈ own (r H).1 H

variable {τ τ' : ∀ i, E i → ℕ∞} {hτ : ∀ i (k : ℕ), MeasurableSet {e | τ i e ≤ k}} {hτ' : ∀ i (k : ℕ), MeasurableSet {e | τ' i e ≤ k}} {c : ℕ}

/-- The skills with the times `τ`. -/
noncomputable abbrev world (μ : ∀ i, Measure (E i)) (hμ : ∀ i, IsProbabilityMeasure (μ i)) (b : I → ℝ) (hb : ∀ i, 0 ≤ b i ∧ b i ≤ 1) (τ : ∀ i, E i → ℕ∞) (hτ : ∀ i (k : ℕ), MeasurableSet {e | τ i e ≤ k}) :
    ∀ i, Skill (E i) Bool 1 := fun i => comes (μ i) (hμ i) (b i) (hb i) (τ i) (hτ i)

/-- The rule can be had that way. -/
lemma settles_exists [Nonempty I] {g : I → List Bool → ℝ} (h0 : ∀ i h, 0 ≤ g i h) (hg : ∀ i h, g i h ≤ saves b i h) (hb : ∀ i, 0 ≤ b i ∧ b i ≤ 1) : ∃ r, Rule (saves b) g r ∧ Settles r := by
  obtain ⟨r, hr⟩ := rule_exists hg
  refine ⟨fun H => if h : ∃ i, true ∈ own i H then (h.choose, false) else r H, ⟨fun H j => ?_, fun H h2 => ?_, fun H h2 => ?_⟩, fun H h => ?_⟩
  · by_cases h : ∃ i, true ∈ own i H
    · rw [dite_eq_left h]; exact ((hg _ _).trans (saves_true hb h.choose_spec).le).trans (h0 _ _)
    · rw [dite_eq_right h]; exact hr.least H j
  · by_cases h : ∃ i, true ∈ own i H
    · rw [dite_eq_left h] at h2; simp at h2
    · rw [dite_eq_right h] at h2 ⊢; exact hr.practise H h2
  · by_cases h : ∃ i, true ∈ own i H
    · rw [dite_eq_left h]; exact le_antisymm (hg _ _) ((saves_true hb h.choose_spec).le.trans (h0 _ _))
    · rw [dite_eq_right h] at h2 ⊢; exact hr.live H h2
  · simp only [dite_eq_left h]; exact ⟨trivial, h.choose_spec⟩

lemma own_next {O : Type*} [Nonempty O] [MeasurableSpace O] {B : ℝ} {A : ∀ i, Skill (E i) O B} {σ : List ((I × Bool) × O) → I × Bool} {ω : ∀ i, E i} (i : I) (t : ℕ) : own i (hist (sees A) σ ω (t + 1)) =
    if σ (hist (sees A) σ ω t) = (i, true) then (A i).out (own i (hist (sees A) σ ω t)).length (ω i) :: own i (hist (sees A) σ ω t) else own i (hist (sees A) σ ω t) := by
  rw [hist]
  obtain ⟨j, d, h⟩ : ∃ j d, σ (hist (sees A) σ ω t) = (j, d) := ⟨_, _, rfl⟩
  rw [h]
  by_cases hj : j = i
  · subst hj
    cases d
    · rw [own_live, ite_eq_right (by simp)]
    · rw [own_try, ite_eq_left rfl, ← own_length]; rfl
  · rw [own_other hj, ite_eq_right (by simp [hj])]

lemma lost_settled {A : ∀ i, Skill (E i) Bool 1} {σ : List ((I × Bool) × Bool) → I × Bool} {ω : ∀ i, E i} {t : ℕ} (hb : ∀ i, 0 ≤ b i ∧ b i ≤ 1) (hs : Settles σ)
    (h : ∃ i, true ∈ own i (hist (sees A) σ ω t)) : lost A (saves b) σ ω t = 0 := by
  obtain ⟨h1, h2⟩ := hs _ h
  rw [lost, cost, h1]; exact saves_true hb h2

/-- Along any course the rule loses no more than in the world it believes in, if skills come good no later than it believes. -/
lemma lost_sooner (h : ∀ i e, τ i e ≤ τ' i e) {r : List ((I × Bool) × Bool) → I × Bool} (hs : Settles r) (ω : ∀ i, E i) (t : ℕ) :
    lost (world μ hμ b hb τ hτ) (saves b) r ω t ≤ lost (world μ hμ b hb τ' hτ') (saves b) r ω t := by
  set A := world μ hμ b hb τ hτ
  set A' := world μ hμ b hb τ' hτ'
  have key : (∃ i, true ∈ own i (hist (sees A) r ω t)) ∨ hist (sees A) r ω t = hist (sees A') r ω t := by
    induction t with
    | zero => exact .inr rfl
    | succ t ih =>
      rcases ih with ⟨i, hi⟩ | ih
      · refine .inl ⟨i, ?_⟩
        rw [own_next]; split_ifs; exacts [List.mem_cons_of_mem _ hi, hi]
      · obtain ⟨i, d, hm⟩ : ∃ i d, r (hist (sees A) r ω t) = (i, d) := ⟨_, _, rfl⟩
        cases d
        · right; rw [hist, hist, ← ih, hm]; rfl
        · by_cases h1 : τ i (ω i) ≤ (own i (hist (sees A) r ω t)).length
          · left; refine ⟨i, ?_⟩
            rw [own_next, ite_eq_left hm]
            exact List.mem_cons.2 (.inl (by simp only [A, comes, h1, decide_true]))
          · right
            rw [own_length] at h1
            have h2 : ¬ τ' i (ω i) ≤ tries (i, true) (hist (sees A) r ω t) := fun h3 => h1 ((h i _).trans h3)
            rw [hist, hist, ← ih, hm]
            congr 2
            simp only [sees, ite_true, A, A', comes, h1, h2]
  rcases key with h1 | h1
  · rw [lost_settled hb hs h1]; exact (cost_mem (A := A') (comes_saves (hμ := hμ) (hb := hb) (hτ := hτ')).mem _ _ _).1
  · rw [lost, lost, ← h1, cost, cost]
    split_ifs
    · simp only [A, A', comes]
      split_ifs with h2 h3 h3
      exacts [le_rfl, (hb _).1, absurd ((h _ _).trans h3) h2, le_rfl]
    · exact le_rfl

/-! An agent for the slower world: each move of `σ` is made `c` times, and what `σ` would have seen is filled in as silence. -/

/-- The history of `σ` as long as nothing comes good. -/
noncomputable def quiet (σ : List ((I × Bool) × Bool) → I × Bool) : ℕ → List ((I × Bool) × Bool)
  | 0 => []
  | u + 1 => (σ (quiet σ u), if (σ (quiet σ u)).2 then false else Classical.arbitrary Bool) :: quiet σ u

noncomputable def slowly (σ : List ((I × Bool) × Bool) → I × Bool) (c : ℕ) (H : List ((I × Bool) × Bool)) : I × Bool :=
  if h : ∃ i, true ∈ own i H then (h.choose, false) else σ (quiet σ (H.length / c))

lemma slowly_settles (σ : List ((I × Bool) × Bool) → I × Bool) (c : ℕ) : Settles (slowly σ c) := fun H h => by
  simp only [slowly, dite_eq_left h]; exact ⟨trivial, h.choose_spec⟩

lemma quiet_len (σ : List ((I × Bool) × Bool) → I × Bool) (i : I) (u : ℕ) :
    (own i (quiet σ (u + 1))).length = (own i (quiet σ u)).length + if σ (quiet σ u) = (i, true) then 1 else 0 := by
  rw [quiet]
  obtain ⟨j, d, h⟩ : ∃ j d, σ (quiet σ u) = (j, d) := ⟨_, _, rfl⟩
  rw [h]
  by_cases hj : j = i
  · subst hj
    cases d
    · rw [own_live, ite_eq_right (by simp)]; rfl
    · rw [own_try, ite_eq_left (rfl : (j, true) = (j, true)), List.length_cons]
  · rw [own_other hj, ite_eq_right (by simp [hj])]; rfl

lemma lost_slower (hc : 0 < c) (h : ∀ i e, τ' i e ≤ c * τ i e) (h' : ∀ i e, τ i e ≤ τ' i e) (σ : List ((I × Bool) × Bool) → I × Bool) (ω : ∀ i, E i) (t : ℕ) :
    lost (world μ hμ b hb τ' hτ') (saves b) (slowly σ c) ω t ≤ lost (world μ hμ b hb τ hτ) (saves b) σ ω (t / c) := by
  set A := world μ hμ b hb τ hτ
  set A' := world μ hμ b hb τ' hτ'
  set H' := hist (sees A') (slowly σ c) ω with hH'
  by_cases hs : ∃ i, true ∈ own i (H' t)
  · rw [lost_settled hb (slowly_settles σ c) hs]; exact (cost_mem (A := A) (comes_saves (hμ := hμ) (hb := hb) (hτ := hτ)).mem _ _ _).1
  -- nothing came good yet: how often each skill was practised
  have hq : ∀ s ≤ t, ¬ ∃ i, true ∈ own i (H' s) := fun s hst ⟨i, hi⟩ => hs ⟨i, by
    rw [hH', own_hist, pre_mem] at hi ⊢
    obtain ⟨k, h1, h2⟩ := hi
    exact ⟨k, h1.trans_le (own_mono i hst), h2⟩⟩
  have move : ∀ s ≤ t, slowly σ c (H' s) = σ (quiet σ (s / c)) := fun s hst => by rw [slowly, dite_eq_right (hq s hst), hH', hist_length]
  have len : ∀ s ≤ t, ∀ i, (own i (H' s)).length = c * (own i (quiet σ (s / c))).length + if σ (quiet σ (s / c)) = (i, true) then s % c else 0 := fun s => by
    induction s with
    | zero => intro _ i; simp [hH', hist, own, strip, about, quiet]
    | succ s ih =>
      intro hst i
      have h1 := ih (by omega) i
      have h2 : (own i (H' (s + 1))).length = (own i (H' s)).length + if σ (quiet σ (s / c)) = (i, true) then 1 else 0 := by
        rw [hH', own_next, ← hH', move s (by omega)]; split_ifs <;> simp
      rw [h2, h1]
      have hm := Nat.mod_lt s hc
      have hd := Nat.div_add_mod s c
      by_cases h3 : s % c + 1 = c
      · have h4 : (s + 1) / c = s / c + 1 := by
          rw [show s + 1 = c * (s / c + 1) by rw [mul_add]; omega, Nat.mul_div_cancel_left _ hc]
        have h5 : (s + 1) % c = 0 := by rw [show s + 1 = c * (s / c + 1) by rw [mul_add]; omega, Nat.mul_mod_right]
        rw [h4, h5, quiet_len]
        split_ifs <;> first | (rw [mul_add]; omega) | omega
      · have h4 : (s + 1) / c = s / c := by
          rw [show s + 1 = (s % c + 1) + c * (s / c) by omega, Nat.add_mul_div_left _ _ hc, Nat.div_eq_of_lt (by omega : s % c + 1 < c), zero_add]
        have h5 : (s + 1) % c = s % c + 1 := by
          conv_lhs => rw [show s + 1 = (s % c + 1) + c * (s / c) by omega, Nat.add_mul_mod_self_left]
          exact Nat.mod_eq_of_lt (by omega)
        rw [h4, h5]; split_ifs <;> omega
  have late : ∀ i k, k < (own i (H' t)).length → ¬ τ' i (ω i) ≤ k := fun i k hk h1 => hs ⟨i, by
    rw [hH', own_hist, pre_mem]; exact ⟨k, hk, by simp only [A', comes, h1, decide_true]⟩⟩
  have slow : ∀ {i : I} {k : ℕ}, τ i (ω i) ≤ k → τ' i (ω i) ≤ (c * k : ℕ) := fun {i k} h1 => (h i _).trans (by push_cast; gcongr)
  -- so `σ` has seen nothing either
  have same : ∀ v ≤ t / c, hist (sees A) σ ω v = quiet σ v := fun v => by
    induction v with
    | zero => intro _; rfl
    | succ v ih =>
      intro hv
      rw [hist, quiet, ih (by omega)]
      congr 2
      rw [sees]
      split_ifs with h1
      · set i := (σ (quiet σ v)).1
        have hi : σ (quiet σ v) = (i, true) := Prod.ext rfl h1
        rw [hi, ← own_length]
        change decide (τ i (ω i) ≤ ((own i (quiet σ v)).length : ℕ)) = false
        refine decide_eq_false fun h2 => late i _ ?_ (slow h2)
        rw [len t le_rfl]
        have h3 : (own i (quiet σ (v + 1))).length ≤ (own i (quiet σ (t / c))).length := by
          have : Monotone fun u => (own i (quiet σ u)).length := monotone_nat_of_le_succ fun u => by rw [quiet_len]; exact Nat.le_add_right _ _
          exact this hv
        rw [quiet_len, ite_eq_left hi] at h3
        have := Nat.mul_le_mul_left c h3
        rw [mul_add] at this; omega
      · rfl
  have h1 := move t le_rfl
  rw [lost, lost, ← hH', h1, same _ le_rfl, cost, cost]
  set m := σ (quiet σ (t / c)) with hm
  have h2 := len t le_rfl m.1
  split_ifs with h3
  · rw [← hm, ite_eq_left (show m = (m.1, true) from Prod.ext rfl h3)] at h2
    simp only [A, A', comes]
    split_ifs with h4 h5 h5
    · exact le_rfl
    · exact (hb _).1
    · exact absurd ((slow h5).trans (by rw [h2]; exact_mod_cast Nat.le_add_right _ _)) h4
    · exact le_rfl
  · rw [← hm, ite_eq_right (show ¬ m = (m.1, true) from fun h4 => h3 (by rw [h4]))] at h2
    have h4 : true ∉ own m.1 (quiet σ (t / c)) := by
      rw [← same _ le_rfl, own_hist, pre_mem]
      rintro ⟨k, h5, h6⟩
      rw [same _ le_rfl] at h5
      have h7 : τ m.1 (ω m.1) ≤ k := by simpa [A, comes] using h6
      exact late _ (c * k) (by rw [h2, add_zero]; exact Nat.mul_lt_mul_of_pos_left h5 hc) (slow h7)
    rw [saves_silent hb fun h5 => hs ⟨_, h5⟩, saves_silent hb h4, h2, add_zero]
    simp only [Nat.mul_eq_zero, hc.ne', false_or]; exact le_rfl

lemma sum_div (hc : 0 < c) {f : ℕ → ℝ} (hf : ∀ u, 0 ≤ f u) (N : ℕ) : ∑ t ∈ range N, f (t / c) ≤ c * ∑ u ∈ range N, f u := by
  have h1 : ∀ n, ∑ t ∈ range (c * n), f (t / c) = c * ∑ u ∈ range n, f u := fun n => by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [mul_add, mul_one, sum_range_add, ih, sum_range_succ, mul_add]
      congr 1
      rw [sum_congr rfl fun x hx => by rw [Nat.mul_add_div hc, Nat.div_eq_of_lt (mem_range.1 hx), add_zero]]
      simp
  rw [← h1]; exact sum_le_sum_of_subset_of_nonneg (range_mono (Nat.le_mul_of_pos_left N hc)) fun t _ _ => hf _

/-- **A law believed too slow, never corrected.** Skills show nothing until they come good, each at its own time and independently; the rule is least price under a belief in which every skill comes good later than it does
(`τ ≤ τ'`), by a factor `c` at most (`τ' ≤ c τ`). The two times may be tied together in any way. The rule loses at most `c (1 + e)` times what any agent loses that knows the true law. -/
theorem slow_safe {N : ℕ} (hN : 0 < N) (hc : 0 < c) (h' : ∀ i e, τ i e ≤ τ' i e) (h : ∀ i e, τ' i e ≤ c * τ i e) {r : List ((I × Bool) × Bool) → I × Bool}
    (hr : Rule (saves b) (fun i => keptPrice (world μ hμ b hb τ' hτ' i) (N / (N + 1)) (saves b i)) r) (hs : Settles r) (σ : List ((I × Bool) × Bool) → I × Bool) :
    short (world μ hμ b hb τ hτ) (saves b) r N ≤ c * (1 + Real.exp 1) * short (world μ hμ b hb τ hτ) (saves b) σ N := by
  have : Nonempty I := ⟨(σ []).1⟩
  set A := world μ hμ b hb τ hτ with hA
  set A' := world μ hμ b hb τ' hτ' with hA'
  have hS : Saves A (saves b) := comes_saves
  have hS' : Saves A' (saves b) := comes_saves
  have hP : prior A' = prior A := rfl
  have hF : ∀ ω, floor A' ω = floor A ω := fun ω => by
    have hle : ∀ (B B' : ∀ i, Skill (E i) Bool 1), (∀ i k, ∃ k', (B i).loss k' (ω i) ≤ (B' i).loss k (ω i)) → floor B ω ≤ floor B' ω := fun B B' h1 =>
      le_ciInf fun p => by obtain ⟨k', h2⟩ := h1 p.1 p.2; exact (floor_le ω p.1 k').trans h2
    refine le_antisymm (hle _ _ fun i k => ⟨c * k, ?_⟩) (hle _ _ fun i k => ⟨k, ?_⟩)
    · simp only [A, A', comes]
      split_ifs with h1 h2 h2
      exacts [le_rfl, (hb i).1, absurd ((h i _).trans (by push_cast; gcongr)) h1, le_rfl]
    · simp only [A, A', comes]
      split_ifs with h1 h2 h2
      exacts [le_rfl, (hb i).1, absurd ((h' i _).trans h2) h1, le_rfl]
  have hF' : ∫ ω, floor A' ω ∂prior A' = ∫ ω, floor A ω ∂prior A := by rw [hP]; exact integral_congr_ae (.of_forall hF)
  have h1 : short A (saves b) r N ≤ short A' (saves b) r N := sum_le_sum fun t _ => by
    rw [hF']; exact sub_le_sub_right (integral_mono (lost_nice (A := A) hS.mem t).int (lost_nice (A := A') hS'.mem t).int fun ω => lost_sooner h' hs ω t) _
  have h2 : short A' (saves b) (slowly σ c) N ≤ c * short A (saves b) σ N := by
    refine le_trans (sum_le_sum fun t _ => ?_) (sum_div hc (f := fun u => loss A (saves b) σ u - ∫ ω, floor A ω ∂prior A) (fun u => sub_nonneg.2 (floor_le_loss hS zero_le_one σ u)) N)
    rw [hF']; exact sub_le_sub_right (integral_mono (lost_nice (A := A') hS'.mem t).int (lost_nice (A := A) hS.mem (t / c)).int fun ω => lost_slower hc h h' σ ω t) _
  calc _ ≤ _ := h1
    _ ≤ (1 + Real.exp 1) * short A' (saves b) (slowly σ c) N := kept_const_exp hS' zero_le_one hN hr _
    _ ≤ (1 + Real.exp 1) * (c * short A (saves b) σ N) := mul_le_mul_of_nonneg_left h2 (by positivity)
    _ = _ := by ring

end Slow


/-! ### A law believed too fast by one practice -/

section Fast

/-- A coin that shows `true` with chance `p`. -/
noncomputable def coin (p : ℝ) : Measure Bool := ENNReal.ofReal p • Measure.dirac true + ENNReal.ofReal (1 - p) • Measure.dirac false

lemma coin_prob {p : ℝ} (h : 0 ≤ p ∧ p ≤ 1) : IsProbabilityMeasure (coin p) := ⟨by
  simp only [coin, _root_.add_apply, _root_.smul_apply, Measure.dirac_apply_of_mem (Set.mem_univ _), smul_eq_mul, mul_one]
  rw [← ENNReal.ofReal_add h.1 (sub_nonneg.2 h.2)]; norm_num⟩

lemma coin_real {p : ℝ} (h : 0 ≤ p ∧ p ≤ 1) : (coin p).real {true} = p ∧ (coin p).real {false} = 1 - p := by
  have h1 : coin p {true} = ENNReal.ofReal p := by simp [coin]
  have h2 : coin p {false} = ENNReal.ofReal (1 - p) := by simp [coin]
  rw [measureReal_def, measureReal_def, h1, h2, ENNReal.toReal_ofReal h.1, ENNReal.toReal_ofReal (sub_nonneg.2 h.2)]
  exact ⟨rfl, rfl⟩

lemma half_mem : (0 : ℝ) ≤ 1 / 2 ∧ (1 / 2 : ℝ) ≤ 1 := by norm_num

/-- A skill that always shows and loses the same has no price above that loss. -/
lemma still_price {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {B : ℝ} {S : Skill E O B} {o : O} {a β : ℝ} {best : List O → ℝ} (ho : ∀ k e, S.out k e = o) (hl : ∀ k e, S.loss k e = a)
    (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) (hbest : ∀ h, 0 ≤ best h ∧ best h ≤ B) (n : ℕ) : keptPrice S β best (List.replicate n o) ≤ a := by
  have hV := owe_plans (A := S) h0 h1 hB hbest
  have hat : S.at_ (List.replicate n o) = Set.univ := by
    induction n with
    | zero => rfl
    | succ n ih => rw [List.replicate_succ, Skill.at_, ih, Set.univ_inter]; exact Set.eq_univ_of_forall fun e => ho _ e
  refine csSup_le ⟨0, le_rfl, hB, saved_zero h0 h1 hB hbest hV _⟩ fun x hx => ?_
  have h2 := hx.2.2.ge.trans ((min_le_right _ _).trans (inf_le h0 h1 hB hbest hV hx.1 hx.2.1 (List.replicate n o) 1))
  have h3 := h2.trans (min_le_right _ _)
  have h4 : S.next β (owe S β best 0 x) x (List.replicate n o) ≤ a - x := by
    refine (Skill.avg_le (Skill.nice_step ((hV.good 0).abs h1 hx.1 hx.2.1) x _) (Nice.const (a - x)) le_rfl (fun e => ?_) _).trans (by rw [add_zero, Skill.avg_one (by rw [hat, probReal_univ]; exact one_ne_zero)])
    have h6 : owe S β best 0 x (S.out (List.replicate n o).length e :: List.replicate n o) ≤ 0 := min_le_left _ _
    rw [hl]; nlinarith
  linarith

/-- Skill `true` comes good after `k` practices in the worlds `good`, else never. Skill `false` never does. -/
def due {E : Type*} (good : E → Bool) (k : ℕ) (i : Bool) (e : E) : ℕ∞ := if i && good e then k else ⊤

/-- Skill `true` loses 1 until it comes good, skill `false` always loses `a`. -/
def price2 (a : ℝ) (i : Bool) : ℝ := if i then 1 else a

lemma price2_mem {a : ℝ} (ha : 0 ≤ a ∧ a ≤ 1) (i : Bool) : 0 ≤ price2 a i ∧ price2 a i ≤ 1 := by cases i; exacts [ha, ⟨zero_le_one, le_rfl⟩]

/-- The world in which skill `true`, if good, comes good after `k` practices. -/
noncomputable abbrev pair (a : ℝ) (ha : 0 ≤ a ∧ a ≤ 1) (k : ℕ) : Bool → Skill Bool Bool 1 :=
  world (fun _ => coin (1 / 2)) (fun _ => coin_prob half_mem) (price2 a) (price2_mem ha) (due id k) fun _ _ => (Set.toFinite _).measurableSet

/-- Practise skill `true` twice, and live by it if it came good; else keep to skill `false`. -/
noncomputable def twice (H : List ((Bool × Bool) × Bool)) : Bool × Bool := if true ∈ own true H then (true, false) else if (own true H).length < 2 then (true, true) else (false, true)

lemma try_twice {E : Type*} [MeasurableSpace E] {μ : Bool → Measure E} {hμ : ∀ i, IsProbabilityMeasure (μ i)} {a : ℝ} (ha : 0 ≤ a ∧ a ≤ 1) {good : E → Bool} {hτ : ∀ i (k : ℕ), MeasurableSet {e | due good 1 i e ≤ k}} (N : ℕ) :
    short (world μ hμ (price2 a) (price2_mem ha) (due good 1) hτ) (saves (price2 a)) twice N ≤ 2 := by
  have hb := price2_mem ha
  set A := world μ hμ (price2 a) hb (due good 1) hτ with hA
  have hS : Saves A (saves (price2 a)) := comes_saves
  have hf2 : ∀ ω : Bool → E, good (ω true) = false → a ≤ floor A ω := fun ω h => le_ciInf fun p => by
    obtain ⟨(_ | _), k⟩ := p
    · change a ≤ if due good 1 false (ω false) ≤ (k : ℕ∞) then (0 : ℝ) else a
      simp [due]
    · change a ≤ if due good 1 true (ω true) ≤ (k : ℕ∞) then (0 : ℝ) else 1
      simp [due, h, ha.2]
  have hF : 0 ≤ ∫ ω, floor A ω ∂prior A := integral_nonneg fun ω => le_ciInf fun p => (A p.1).loss_nonneg _ _
  have hσ : ∀ H, twice H = if true ∈ own true H then (true, false) else if (own true H).length < 2 then (true, true) else (false, true) := fun _ => rfl
  have e0 : ∀ ω : Bool → E, own true (hist (sees A) twice ω 1) = [false] := fun ω => by
    rw [own_next, ite_eq_left (by simp [hσ, hist, own, strip, about])]
    simp only [hist, own, strip, about, A, comes, List.length_nil]
    congr 1; cases hg : good (ω true) <;> simp [due, hg]
  have e1 : ∀ ω : Bool → E, own true (hist (sees A) twice ω 2) = [good (ω true), false] := fun ω => by
    rw [own_next, e0, ite_eq_left (by simp [hσ, e0])]
    simp only [A, comes, List.length_singleton]
    congr 1; cases hg : good (ω true) <;> simp [due, hg]
  have e2 : ∀ (ω : Bool → E) t, own true (hist (sees A) twice ω (t + 2)) = [good (ω true), false] := fun ω t => by
    induction t with
    | zero => exact e1 ω
    | succ t ih =>
      rw [show t + 1 + 2 = (t + 2) + 1 by ring, own_next, ih, ite_eq_right]
      simp only [hσ, ih]; cases good (ω true) <;> simp
  have late : ∀ (ω : Bool → E) t, lost A (saves (price2 a)) twice ω (t + 2) ≤ floor A ω := fun ω t => by
    rw [lost, cost]
    cases hω : good (ω true)
    · have : twice (hist (sees A) twice ω (t + 2)) = (false, true) := by simp [hσ, e2, hω]
      rw [this]
      refine le_trans ?_ (hf2 ω hω)
      simp [A, comes, due, price2]
    · have : twice (hist (sees A) twice ω (t + 2)) = (true, false) := by simp [hσ, e2, hω]
      rw [this]
      change saves (price2 a) true _ ≤ _
      rw [saves_true hb (by rw [e2, hω]; simp)]
      exact le_ciInf fun p => (A _).loss_nonneg _ _
  have h2 : ∀ t, loss A (saves (price2 a)) twice (t + 2) - ∫ ω, floor A ω ∂prior A ≤ 0 := fun t =>
    sub_nonpos.2 (integral_mono (lost_nice (A := A) hS.mem _).int floor_nice.int fun ω => late ω t)
  have h3 : ∀ t, loss A (saves (price2 a)) twice t - ∫ ω, floor A ω ∂prior A ≤ 1 := fun t => by
    have := (loss_mem (A := A) (σ := twice) hS.mem t).2
    linarith
  have h4 : ∀ n, ∑ t ∈ range n, (loss A (saves (price2 a)) twice t - ∫ ω, floor A ω ∂prior A) ≤ 2 := fun n => by
    have : ∀ n, ∑ t ∈ range (n + 2), (loss A (saves (price2 a)) twice t - ∫ ω, floor A ω ∂prior A) ≤ 2 := fun n => by
      induction n with
      | zero => rw [sum_range_succ, sum_range_succ, sum_range_zero]; linarith [h3 0, h3 1]
      | succ n ih => rw [show n + 1 + 2 = (n + 2) + 1 by ring, sum_range_succ]; linarith [h2 n]
    exact (sum_le_sum_of_subset_of_nonneg (range_mono (by omega : n ≤ n + 2)) fun t _ _ => sub_nonneg.2 (floor_le_loss hS zero_le_one twice t)).trans (this n)
  exact h4 N

/-- **A law believed too fast by one practice, never corrected, costs the life.** One skill is good with chance 1/2 and then comes good after one practice; the belief is right but for that it expects this one practice
sooner. Every rule of least price under that belief gives up after a practice at most and loses `a / 2` in each episode; an agent that tries twice loses at most 2 in all. -/
theorem fast_breaks {N : ℕ} (hN : 0 < N) {a : ℝ} (ha : 0 ≤ a ∧ a < 1) :
    (∀ r, Rule (saves (price2 a)) (fun i => keptPrice (pair a ⟨ha.1, ha.2.le⟩ 0 i) (N / (N + 1)) (saves (price2 a) i)) r → a / 2 * N ≤ short (pair a ⟨ha.1, ha.2.le⟩ 1) (saves (price2 a)) r N) ∧
    ∃ σ, short (pair a ⟨ha.1, ha.2.le⟩ 1) (saves (price2 a)) σ N ≤ 2 := by
  have ha' : 0 ≤ a ∧ a ≤ 1 := ⟨ha.1, ha.2.le⟩
  have hb := price2_mem ha'
  set A := pair a ha' 1 with hA
  set A' := pair a ha' 0 with hA'
  have hS : Saves A (saves (price2 a)) := comes_saves
  obtain ⟨h0, h1, -⟩ := life_discount hN
  set β : ℝ := N / (N + 1)
  have hbest : ∀ i h, 0 ≤ saves (price2 a) i h ∧ saves (price2 a) i h ≤ 1 := hS.mem
  have hV := fun i => owe_plans (A := A' i) h0 h1 zero_le_one (hbest i)
  have hB : 0 < 1 - β := by linarith
  -- the floor
  have hf1 : ∀ ω : Bool → Bool, ω true = true → floor A ω ≤ 0 := fun ω h => (floor_le ω true 1).trans (by
    change (if due id 1 true (ω true) ≤ (1 : ℕ) then (0 : ℝ) else 1) ≤ 0; rw [h]; simp [due])
  have hfa : ∀ ω, floor A ω ≤ a := fun ω => (floor_le ω false 0).trans (by
    change (if due id 1 false (ω false) ≤ ((0 : ℕ) : ℕ∞) then (0 : ℝ) else a) ≤ a; split_ifs; exacts [ha.1, le_rfl])
  have hf2 : ∀ ω : Bool → Bool, ω true = false → a ≤ floor A ω := fun ω h => le_ciInf fun p => by
    obtain ⟨(_ | _), k⟩ := p
    · change a ≤ if due id 1 false (ω false) ≤ (k : ℕ∞) then (0 : ℝ) else a
      simp [due]
    · change a ≤ if due id 1 true (ω true) ≤ (k : ℕ∞) then (0 : ℝ) else 1
      rw [h]; simp [due, ha.2.le]
  have hms : MeasurableSet {ω : Bool → Bool | ω true = false} := (measurable_pi_apply (X := fun _ : Bool => Bool) true) (measurableSet_singleton false)
  have hhalf : (prior A).real {ω | ω true = false} = 1 / 2 := by
    have := (measurePreserving_eval (fun i => (A i).law) true).measureReal_preimage (s := {false}) (measurableSet_singleton false).nullMeasurableSet
    exact this.trans ((coin_real half_mem).2.trans (by norm_num))
  have hF : ∫ ω, floor A ω ∂prior A = a / 2 := by
    have h2 : floor A = {ω : Bool → Bool | ω true = false}.indicator fun _ => a := by
      ext ω
      rw [Set.indicator_apply]
      split_ifs with h
      · exact le_antisymm (hfa ω) (hf2 ω h)
      · exact le_antisymm (hf1 ω (by simpa using h)) (le_ciInf fun p => (A _).loss_nonneg _ _)
    rw [h2, integral_indicator hms, setIntegral_const, hhalf, smul_eq_mul]; ring
  refine ⟨fun r hr => ?_, ?_⟩
  · -- in the true world skill `false` shows nothing and skill `true` nothing at its first practice
    have quiet : ∀ (ω : Bool → Bool) t, own false (hist (sees A) r ω t) = List.replicate (own false (hist (sees A) r ω t)).length false := fun ω t =>
      List.eq_replicate_iff.2 ⟨rfl, fun o ho => by
        rw [own_hist, pre_mem] at ho; obtain ⟨k, -, h2⟩ := ho; rw [← h2]; simp [A, comes, due]⟩
    have cheap : ∀ n, keptPrice (A' false) β (saves (price2 a) false) (List.replicate n false) ≤ a :=
      still_price (fun k e => by simp [A', comes, due]) (fun k e => by simp [A', comes, due, price2]) h0 h1 zero_le_one (hbest false)
    have dear : (1 : ℝ) ≤ keptPrice (A' true) β (saves (price2 a) true) [false] := by
      have hdead : ∀ h : List Bool, ∀ e ∈ (A' true).at_ (h ++ [false]), e = false := fun h => by
        induction h with
        | nil => rintro e ⟨-, h2⟩; cases e; rfl; exact absurd h2 (by simp [A', comes, due])
        | cons o h ih => exact fun e he => ih e he.1
      have h2 : ∀ n (h : List Bool), true ∉ h → 0 ≤ owe (A' true) β (saves (price2 a) true) n 1 (h ++ [false]) := fun n => by
        have h3 : ∀ h : List Bool, true ∉ h → 0 ≤ base β (saves (price2 a) true) 1 (h ++ [false]) := fun h hh => by
          refine le_min le_rfl (div_nonneg ?_ hB.le)
          rw [saves_silent hb (by simpa using hh)]; simp [price2]
        induction n with
        | zero => exact h3
        | succ n ih =>
          intro h hh
          refine le_min (h3 h hh) (mul_nonneg (inv_nonneg.2 measureReal_nonneg) (setIntegral_nonneg (Set.toFinite _).measurableSet fun e he => ?_))
          have h5 : e = false := hdead h e he
          have h6 : (A' true).loss (h ++ [false]).length e = 1 := by rw [h5]; simp [A', comes, due, price2]
          have h7 : (A' true).out (h ++ [false]).length e = false := by rw [h5]; simp [A', comes, due]
          rw [h6, h7, sub_self, zero_add]
          exact mul_nonneg h0 (ih (false :: h) (by simpa using hh))
      exact le_csSup ⟨1, fun _ hx => hx.2.1⟩ ⟨zero_le_one, le_rfl, le_antisymm (saved_nonpos h0 h1 zero_le_one (hbest true) (hV true) 1 _) (le_min (h2 0 [] (by simp)) (le_ciInf fun n => h2 n [] (by simp)))⟩
    have once : ∀ (ω : Bool → Bool) t, own true (hist (sees A) r ω t) = [] ∨ own true (hist (sees A) r ω t) = [false] := fun ω t => by
      induction t with
      | zero => exact .inl rfl
      | succ t ih =>
        rw [own_next]
        split_ifs with h2
        · rcases ih with h3 | h3
          · right; rw [h3]; simp only [A, comes, List.length_nil]
            congr 1; cases ω true <;> simp [due]
          · have h4 := hr.least (hist (sees A) r ω t) false
            rw [h2, h3, quiet ω t] at h4
            exact absurd (dear.trans (h4.trans (cheap _))) (not_le.2 ha.2)
        · exact ih
    have each : ∀ t ω, a ≤ lost A (saves (price2 a)) r ω t := fun t ω => by
      set H := hist (sees A) r ω t with hH
      have ho : true ∉ own true H := by rcases once ω t with h2 | h2 <;> rw [h2] <;> simp
      have hq : true ∉ own false H := by rw [quiet ω t, List.mem_replicate]; simp
      have hq' : true ∉ own (r H).1 H := by cases (r H).1; exacts [hq, ho]
      rw [lost, ← hH, cost]
      split_ifs with h2
      · rcases hi : (r H).1 with _ | _
        · simp [A, comes, due, price2]
        · have h3 : (own true H).length = 0 := by
            rcases once ω t with h3 | h3
            · rw [← hH] at h3; rw [h3]; rfl
            · have h4 := hr.least H false
              rw [hi, h3, quiet ω t] at h4
              exact absurd (dear.trans (h4.trans (cheap _))) (not_le.2 ha.2)
          rw [h3]
          have : ¬ due id 1 true (ω true) ≤ ((0 : ℕ) : ℕ∞) := by cases ω true <;> simp [due]
          change a ≤ if due id 1 true (ω true) ≤ ((0 : ℕ) : ℕ∞) then (0 : ℝ) else 1
          rw [ite_eq_right this]; exact ha.2.le
      · rw [saves_silent hb hq']
        split_ifs
        · exact ha.2.le
        · cases (r H).1; exacts [le_rfl, ha.2.le]
    have h2 : ∀ t, a ≤ loss A (saves (price2 a)) r t := fun t => by
      have := integral_mono (μ := prior A) (Nice.const a).int (lost_nice (A := A) hS.mem t).int (each t)
      rwa [integral_const, probReal_univ, one_smul] at this
    have h3 := sum_le_sum fun t (_ : t ∈ range N) => sub_le_sub_right (h2 t) (a / 2)
    rw [sum_const, card_range, nsmul_eq_mul] at h3
    rw [short, hF]; linarith
  · exact ⟨twice, try_twice ha' N⟩

end Fast


/-! ### A law common to all skills -/

section Common

/-- One skill under a belief about the law: the law is `θ` with chance `w θ`, and the skill is then `S θ`. -/
noncomputable def mix {Θ E O : Type*} [Fintype Θ] [MeasurableSpace Θ] [DiscreteMeasurableSpace Θ] [MeasurableSpace E] [MeasurableSpace O] {B : ℝ} (w : Θ → ℝ) (hw : (∀ θ, 0 ≤ w θ) ∧ ∑ θ, w θ = 1) (S : Θ → Skill E O B) : Skill (Θ × E) O B where
  law := ∑ θ, ENNReal.ofReal (w θ) • (S θ).law.map (Prod.mk θ)
  prob := ⟨by
    have h : ∀ θ, (S θ).law.map (Prod.mk θ) Set.univ = 1 := fun θ => by rw [Measure.map_apply measurable_prodMk_left MeasurableSet.univ, Set.preimage_univ, measure_univ]
    simp only [Measure.finsetSum_apply, _root_.smul_apply, h, smul_eq_mul, mul_one]
    rw [← ENNReal.ofReal_sum_of_nonneg fun θ _ => hw.1 θ, hw.2, ENNReal.ofReal_one]⟩
  out k p := (S p.1).out k p.2
  loss k p := (S p.1).loss k p.2
  out_meas k := measurable_from_prod_countable_right fun θ => (S θ).out_meas k
  loss_meas k := measurable_from_prod_countable_right fun θ => (S θ).loss_meas k
  loss_nonneg k p := (S p.1).loss_nonneg k p.2
  loss_le k p := (S p.1).loss_le k p.2

lemma mix_real {Θ E O : Type*} [Fintype Θ] [MeasurableSpace Θ] [DiscreteMeasurableSpace Θ] [MeasurableSpace E] [MeasurableSpace O] {B : ℝ} {w : Θ → ℝ} {hw : (∀ θ, 0 ≤ w θ) ∧ ∑ θ, w θ = 1} {S : Θ → Skill E O B}
    {s : Set (Θ × E)} (hs : MeasurableSet s) : (mix w hw S).law.real s = ∑ θ, w θ * (S θ).law.real (Prod.mk θ ⁻¹' s) := by
  simp only [measureReal_def, mix, Measure.finsetSum_apply, _root_.smul_apply, smul_eq_mul, Measure.map_apply measurable_prodMk_left hs]
  rw [ENNReal.toReal_sum fun θ _ => ENNReal.mul_ne_top ENNReal.ofReal_ne_top (measure_ne_top _ _)]
  exact sum_congr rfl fun θ _ => by rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal (hw.1 θ)]

variable {K : ℕ}

lemma chance (hK : 0 < K) : 0 ≤ 1 / (K : ℝ) ∧ 1 / (K : ℝ) ≤ 1 := by
  have : (1 : ℝ) ≤ K := by exact_mod_cast hK
  exact ⟨by positivity, by rw [div_le_one (by linarith)]; exact this⟩

/-- The law is the kind one (`true`) with chance `1 / K`. -/
noncomputable def odds (K : ℕ) (θ : Bool) : ℝ := if θ then 1 / K else 1 - 1 / K

lemma odds_mem (hK : 0 < K) : (∀ θ, 0 ≤ odds K θ) ∧ ∑ θ, odds K θ = 1 :=
  ⟨fun θ => by cases θ; exacts [sub_nonneg.2 (chance hK).2, (chance hK).1], by simp [odds]⟩

/-- Skill `none` always loses 1/4 and shows nothing. Each other skill loses 1 at its first practice, which shows the law and whether the skill is good. A good skill loses nothing from then on, any other goes on losing 1.
Under the kind law each is good with chance `1 / K`, on its own; under the other law none is. -/
noncomputable def look (hK : 0 < K) (θ : Bool) (i : Option (Fin K)) : Skill Bool (Bool × Bool) 1 where
  law := coin (1 / K)
  prob := coin_prob (chance hK)
  out _ e := if i = none then (false, false) else (θ, θ && e)
  loss k e := if i = none then 1 / 4 else if 0 < k ∧ θ = true ∧ e = true then 0 else 1
  out_meas _ := .of_discrete
  loss_meas _ := .of_discrete
  loss_nonneg k e := by split_ifs <;> norm_num
  loss_le k e := by split_ifs <;> norm_num

/-- The price of a skill at first, when the law is not known. -/
noncomputable def firstPrice (hK : 0 < K) (i : Option (Fin K)) : List (Bool × Bool) → ℝ :=
  keptPrice (mix (odds K) (odds_mem hK) fun θ => look hK θ i) ((K ^ 2 : ℕ) / ((K ^ 2 : ℕ) + 1)) fun _ => 1

lemma first_steady (hK : 0 < K) (n : ℕ) : firstPrice hK none (List.replicate n (false, false)) ≤ 1 / 4 := by
  obtain ⟨h0, h1, -⟩ := life_discount (N := K ^ 2) (by positivity)
  exact still_price (fun k e => by simp [mix, look]) (fun k e => by simp [mix, look]) h0 h1 zero_le_one (fun _ => ⟨zero_le_one, le_rfl⟩) n

lemma first_new (hK : 0 < K) (j : Fin K) : 1 / 2 ≤ firstPrice hK (some j) [] := by
  obtain ⟨h0, h1, -⟩ := life_discount (N := K ^ 2) (by positivity)
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  have hN : ((K ^ 2 : ℕ) : ℝ) / ((K ^ 2 : ℕ) + 1) / (1 - ((K ^ 2 : ℕ) : ℝ) / ((K ^ 2 : ℕ) + 1)) = K ^ 2 := by push_cast; field_simp; ring
  rw [firstPrice]
  set β : ℝ := ((K ^ 2 : ℕ) : ℝ) / ((K ^ 2 : ℕ) + 1)
  set S := mix (odds K) (odds_mem hK) fun θ => look hK θ (some j) with hS
  have hB : 0 < 1 - β := by linarith
  have hbest : ∀ h : List (Bool × Bool), (0 : ℝ) ≤ 1 ∧ (1 : ℝ) ≤ 1 := fun _ => ⟨zero_le_one, le_rfl⟩
  have hV := owe_plans (A := S) h0 h1 zero_le_one hbest
  have hbase : ∀ h, base β (fun _ : List (Bool × Bool) => (1 : ℝ)) (1 / 2) h = 0 := fun h => min_eq_left (div_nonneg (by norm_num) hB.le)
  -- a skill seen to be no good is worth nothing
  have bad : ∀ n (h : List (Bool × Bool)) (θ : Bool), 0 ≤ owe S β (fun _ => 1) n (1 / 2) ((θ, false) :: h) := fun n => by
    induction n with
    | zero => exact fun h θ => (hbase _).ge
    | succ n ih =>
      intro h θ
      refine le_min (hbase _).ge (mul_nonneg (inv_nonneg.2 measureReal_nonneg) (setIntegral_nonneg (Skill.at_meas _) fun e he => ?_))
      have h2 : S.out h.length e = (θ, false) := he.2
      have h3 : (e.1 && e.2) = false := by simpa [S, mix, look] using congrArg Prod.snd h2
      have h4 : S.out ((θ, false) :: h).length e = (e.1, false) := by simp [S, mix, look, h3]
      have h5 : S.loss ((θ, false) :: h).length e = 1 := by
        have : ¬ (e.1 = true ∧ e.2 = true) := by rintro ⟨h6, h7⟩; simp [h6, h7] at h3
        simp [S, mix, look, this]
      rw [h4, h5]
      have := mul_nonneg h0 (ih ((θ, false) :: h) e.1); linarith
  have good : S.law.real {p | (p.1 && p.2) = true} = 1 / K ^ 2 := by
    rw [hS, mix_real (Set.toFinite _).measurableSet, Fintype.sum_bool]
    have h2 : Prod.mk true ⁻¹' {p : Bool × Bool | (p.1 && p.2) = true} = {true} := by ext e; simp
    have h3 : Prod.mk false ⁻¹' {p : Bool × Bool | (p.1 && p.2) = true} = ∅ := by ext e; simp
    rw [h2, h3]
    change odds K true * (coin (1 / K)).real {true} + _ * (coin (1 / K)).real ∅ = _
    rw [(coin_real (chance hK)).1, measureReal_empty]; simp only [odds, ite_true]; field_simp; ring
  have first : ∀ n, 0 ≤ owe S β (fun _ => 1) n (1 / 2) [] := fun n => by
    cases n with
    | zero => exact (hbase _).ge
    | succ n =>
      refine le_min (hbase _).ge ?_
      rw [Skill.next, Skill.avg, show S.at_ [] = Set.univ from rfl, probReal_univ, inv_one, one_mul, setIntegral_univ]
      set G : Set (Bool × Bool) := {p | (p.1 && p.2) = true}
      have hG : MeasurableSet G := (Set.toFinite _).measurableSet
      have h2 : ∀ e, 1 / 2 - G.indicator (fun _ => β * (1 / 2 / (1 - β))) e ≤ S.loss ([] : List (Bool × Bool)).length e - 1 / 2 + β * owe S β (fun _ => 1) n (1 / 2) (S.out ([] : List (Bool × Bool)).length e :: []) := fun e => by
        have h3 : S.loss ([] : List (Bool × Bool)).length e = 1 := by simp [S, mix, look]
        rw [h3, Set.indicator_apply]
        split_ifs with h4
        · have := mul_le_mul_of_nonneg_left ((hV.good n).bound (1 / 2) (S.out ([] : List (Bool × Bool)).length e :: []) (by norm_num) (by norm_num)).1 h0
          linarith
        · have h5 : S.out ([] : List (Bool × Bool)).length e = (e.1, false) := by
            have : (e.1 && e.2) = false := by simpa [G] using h4
            simp [S, mix, look, this]
          rw [h5]; have := mul_nonneg h0 (bad n [] e.1); linarith
      have h6 : Nice (G.indicator fun _ => β * (1 / 2 / (1 - β))) := ⟨measurable_const.indicator hG, β * (1 / 2 / (1 - β)), fun e => by
        have : 0 ≤ β * (1 / 2 / (1 - β)) := by positivity
        rw [Set.indicator_apply]; split_ifs; exacts [(abs_of_nonneg this).le, by rw [abs_zero]; exact this]⟩
      refine le_trans (le_of_eq ?_) (integral_mono (μ := S.law) ((Nice.const _).sub h6).int (Skill.nice_step ((hV.good n).abs h1 (by norm_num) (by norm_num)) (1 / 2) []).int h2)
      rw [integral_sub (Nice.const _).int h6.int, integral_const, probReal_univ, one_smul, integral_indicator hG, setIntegral_const, good, smul_eq_mul, show β * (1 / 2 / (1 - β)) = 1 / 2 * (β / (1 - β)) by ring, hN]
      field_simp; norm_num
  exact le_csSup ⟨1, fun _ hx => hx.2.1⟩ ⟨by norm_num, by norm_num, le_antisymm (saved_nonpos h0 h1 zero_le_one hbest hV _ _) (le_min (hbase _).ge (le_ciInf first))⟩

end Common

section Break
variable {K : ℕ}

/-- If no skill is good the kind law is no help. -/
lemma look_floor (hK : 0 < K) (θ : Bool) (ω : Option (Fin K) → Bool) : floor (look hK θ) ω = if θ = true ∧ ∃ j, ω (some j) = true then 0 else 1 / 4 := by
  have : Nonempty (Option (Fin K)) := ⟨none⟩
  split_ifs with h
  · obtain ⟨h1, j, h2⟩ := h
    exact le_antisymm ((floor_le ω (some j) 1).trans (by simp [loses, look, h1, h2])) (le_ciInf fun p => (look hK θ p.1).loss_nonneg _ _)
  · refine le_antisymm ((floor_le ω none 0).trans (by simp [loses, look])) (le_ciInf fun p => ?_)
    obtain ⟨(_ | j), k⟩ := p
    · simp [loses, look]
    · have : ¬ (0 < k ∧ θ = true ∧ ω (some j) = true) := fun h1 => h ⟨h1.2.1, j, h1.2.2⟩
      simp only [loses, look, this, ite_false, reduceCtorEq]; norm_num

lemma look_saves (hK : 0 < K) (θ : Bool) : Saves (look hK θ) fun _ _ => 1 := harmless_saves zero_le_one fun i k e => by
  simp only [look]
  split_ifs with h1 h2 h3 h3
  exacts [le_rfl, le_rfl, zero_le_one, absurd ⟨Nat.succ_pos k, h3.2⟩ h2, le_rfl]

/-- Under the kind law no skill is good with chance at most 1/2. -/
lemma none_good (hK : 0 < K) : ∫ ω, floor (look hK true) ω ∂prior (look hK true) ≤ 1 / 8 := by
  set s : Set (Option (Fin K) → Bool) := Set.pi Set.univ fun i => if i = none then Set.univ else {false}
  have hs : MeasurableSet s := MeasurableSet.univ_pi fun i => (Set.toFinite _).measurableSet
  have h1 : (prior (look hK true)).real s = (1 - 1 / K) ^ K := by
    rw [measureReal_def, prior, Measure.pi_pi, ENNReal.toReal_prod, Fintype.prod_option]
    have h2 : ∀ j : Fin K, ((look hK true (some j)).law (if (some j) = none then Set.univ else {false})).toReal = 1 - 1 / K := fun j => by
      rw [ite_eq_right (by simp)]; exact (coin_real (chance hK)).2
    rw [prod_congr rfl fun j _ => h2 j, ite_eq_left rfl, measure_univ, ENNReal.toReal_one, one_mul, prod_const, card_univ, Fintype.card_fin]
  have h2 : (1 - 1 / (K : ℝ)) ^ K ≤ 1 / 2 := by
    refine (Real.one_sub_div_pow_le_exp_neg (by exact_mod_cast hK)).trans ?_
    rw [Real.exp_neg, ← one_div]
    exact one_div_le_one_div_of_le two_pos (by linarith [Real.add_one_le_exp (1 : ℝ)])
  have h3 : ∀ ω, floor (look hK true) ω ≤ s.indicator (fun _ => 1 / 4) ω := fun ω => by
    rw [look_floor, Set.indicator_apply]
    split_ifs with h4 h5 h5
    · norm_num
    · exact le_rfl
    · exact le_rfl
    · refine absurd (fun i _ => ?_) h5
      rcases i with _ | j
      · simp
      · have : ω (some j) = false := by by_contra h6; exact h4 ⟨rfl, j, by simpa using h6⟩
        simp [this]
  have h4 : Nice (s.indicator fun _ => (1 / 4 : ℝ)) := ⟨measurable_const.indicator hs, 1 / 4, fun e => by rw [Set.indicator_apply]; split_ifs <;> norm_num⟩
  refine (integral_mono floor_nice.int h4.int h3).trans ?_
  rw [integral_indicator hs, setIntegral_const, h1, smul_eq_mul]; linarith

/-- Look at one new skill after another while that can help. -/
noncomputable def looker (H : List ((Option (Fin K) × Bool) × (Bool × Bool))) : Option (Fin K) × Bool :=
  if h : ∃ j : Fin K, ∃ o ∈ own (some j) H, o.2 = true then (some h.choose, true)
  else if h : (∀ j : Fin K, ∀ o ∈ own (some j) H, o.1 = true) ∧ ∃ j : Fin K, own (some j) H = [] then (some h.2.choose, true) else (none, true)

/-- **When the law of practice is common to all skills and not known, least price has no constant.** Whatever rule practises a skill of least price as long as only the steady skill was practised, each price that of the skill alone under the belief about the law,
loses `K / 8` and more in `K ^ 2` episodes; an agent that looks at one skill to learn the law, and goes on only if it is the kind one, loses at most 2. The rule may do what it likes after a first look: it never takes one. -/
theorem common_breaks (hK : 0 < K) :
    (∀ r : List ((Option (Fin K) × Bool) × (Bool × Bool)) → Option (Fin K) × Bool,
      (∀ H, (∀ j, own (some j) H = []) → ∀ i, firstPrice hK (r H).1 (own (r H).1 H) ≤ firstPrice hK i (own i H)) → (K : ℝ) / 8 ≤ ∑ θ, odds K θ * short (look hK θ) (fun _ _ => 1) r (K ^ 2)) ∧
    ∃ σ, ∑ θ, odds K θ * short (look hK θ) (fun _ _ => 1) σ (K ^ 2) ≤ 2 := by
  have : Nonempty (Option (Fin K)) := ⟨none⟩
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  have hS := look_saves hK
  refine ⟨fun r hr => ?_, looker, ?_⟩
  · have pick : ∀ ω t, (∀ j, own (some j) (hist (sees (look hK true)) r ω t) = []) → (r (hist (sees (look hK true)) r ω t)).1 = none := fun ω t h => by
      have quiet : own none (hist (sees (look hK true)) r ω t) = List.replicate (own none (hist (sees (look hK true)) r ω t)).length (false, false) :=
        List.eq_replicate_iff.2 ⟨rfl, fun o ho => by rw [own_hist, pre_mem] at ho; obtain ⟨k, -, h2⟩ := ho; rw [← h2]; simp [look]⟩
      rcases hi : (r (hist (sees (look hK true)) r ω t)).1 with _ | j
      · rfl
      · have h2 := hr _ h none
        rw [hi, h j, quiet] at h2
        linarith [first_new hK j, first_steady hK (own none (hist (sees (look hK true)) r ω t)).length]
    have never : ∀ ω t j, own (some j) (hist (sees (look hK true)) r ω t) = [] := fun ω t => by
      induction t with
      | zero => exact fun _ => rfl
      | succ t ih => intro j; rw [own_next, ite_eq_right fun h => by have := pick ω t ih; rw [h] at this; simp at this]; exact ih j
    have h1 : ∀ t, 1 / 4 ≤ loss (look hK true) (fun _ _ => 1) r t := fun t => by
      have := integral_mono (μ := prior (look hK true)) (Nice.const (1 / 4)).int (lost_nice (A := look hK true) (hS true).mem t).int (g := fun ω => lost (look hK true) (fun _ _ => 1) r ω t) fun ω => by
        change _ ≤ lost _ _ _ _ _
        rw [lost, cost, pick ω t (never ω t)]; split_ifs <;> simp [look] <;> norm_num
      rwa [integral_const, probReal_univ, one_smul] at this
    have h2 : (1 / 8 : ℝ) * K ^ 2 ≤ short (look hK true) (fun _ _ => 1) r (K ^ 2) := by
      have := sum_le_sum fun t (_ : t ∈ range (K ^ 2)) => show (1 / 8 : ℝ) ≤ loss (look hK true) (fun _ _ => 1) r t - ∫ ω, floor (look hK true) ω ∂prior (look hK true) by linarith [h1 t, none_good hK]
      rw [sum_const, card_range, nsmul_eq_mul] at this; push_cast at this; rw [short]; linarith
    have h3 : 0 ≤ short (look hK false) (fun _ _ => 1) r (K ^ 2) := sum_nonneg fun t _ => sub_nonneg.2 (floor_le_loss (hS false) zero_le_one r t)
    rw [Fintype.sum_bool]
    have h4 := mul_nonneg ((odds_mem hK).1 false) h3
    have h5 := mul_le_mul_of_nonneg_left h2 (chance hK).1
    have h6 : 1 / (K : ℝ) * (1 / 8 * K ^ 2) = K / 8 := by field_simp
    have h7 : odds K true = 1 / K := rfl
    rw [h7]; linarith
  · -- each episode either looks at a new skill or loses no more than the best practice there is
    set n : Bool → (Option (Fin K) → Bool) → ℕ → ℕ := fun θ ω t => (univ.filter fun j : Fin K => own (some j) (hist (sees (look hK θ)) looker ω t) ≠ []).card with hn
    have count : ∀ θ ω t, n θ ω t ≤ (if θ then K else 1) ∧ ∑ s ∈ range t, (lost (look hK θ) (fun _ _ => 1) looker ω s - floor (look hK θ) ω) ≤ n θ ω t := fun θ ω t => by
      induction t with
      | zero => simp [hn, hist, own, strip, about]
      | succ t ih =>
        have hyes : ∀ j, looker (hist (sees (look hK θ)) looker ω t) = (some j, true) → own (some j) (hist (sees (look hK θ)) looker ω (t + 1)) ≠ [] := fun j h => by
          rw [own_next, ite_eq_left h]; simp
        have hno : ∀ j, looker (hist (sees (look hK θ)) looker ω t) ≠ (some j, true) → own (some j) (hist (sees (look hK θ)) looker ω (t + 1)) = own (some j) (hist (sees (look hK θ)) looker ω t) := fun j h => by
          rw [own_next, ite_eq_right h]
        have hkeep : ∀ j, own (some j) (hist (sees (look hK θ)) looker ω t) ≠ [] → own (some j) (hist (sees (look hK θ)) looker ω (t + 1)) ≠ [] := fun j h => by
          by_cases h2 : looker (hist (sees (look hK θ)) looker ω t) = (some j, true)
          exacts [hyes j h2, by rwa [hno j h2]]
        have hmem : ∀ j, ∀ o ∈ own (some j) (hist (sees (look hK θ)) looker ω t), o = (θ, θ && ω (some j)) := fun j o ho => by
          rw [own_hist, pre_mem] at ho; obtain ⟨k, -, h2⟩ := ho; rw [← h2]; simp [look]
        have hlost : lost (look hK θ) (fun _ _ => 1) looker ω t ≤ 1 := (cost_mem (A := look hK θ) (hS θ).mem _ _ _).2
        have hfl := look_floor hK θ ω
        have stay : ∀ i, looker (hist (sees (look hK θ)) looker ω t) = (i, true) → (∀ j, i = some j → own (some j) (hist (sees (look hK θ)) looker ω t) ≠ []) → n θ ω (t + 1) ≤ n θ ω t := fun i hi h => by
          refine card_le_card fun j hj => ?_
          rw [mem_filter] at hj ⊢
          refine ⟨mem_univ _, fun h2 => hj.2 ?_⟩
          rw [hno j fun h3 => h j (by rw [hi] at h3; exact congrArg Prod.fst h3) h2]; exact h2
        have step : (lost (look hK θ) (fun _ _ => 1) looker ω t - floor (look hK θ) ω ≤ 0 ∧ n θ ω (t + 1) ≤ n θ ω t) ∨ (n θ ω t + 1 ≤ n θ ω (t + 1) ∧ n θ ω (t + 1) ≤ if θ then K else 1) := by
          rw [lost]
          set H := hist (sees (look hK θ)) looker ω t with hH
          by_cases h1 : ∃ j : Fin K, ∃ o ∈ own (some j) H, o.2 = true
          · left
            have hm : looker H = (some h1.choose, true) := by rw [looker, dite_eq_left h1]
            obtain ⟨o, h2, h3⟩ := h1.choose_spec
            rw [hmem _ o h2, Bool.and_eq_true] at h3
            refine ⟨?_, stay _ hm fun j hj h4 => ?_⟩
            · have h5 : 0 < (own (some h1.choose) H).length := List.length_pos_of_mem h2
              have h6 : floor (look hK θ) ω = 0 := hfl.trans (ite_eq_left ⟨h3.1, _, h3.2⟩)
              rw [hm, cost, h6]
              simp only [look, ite_true, reduceCtorEq, ite_false, sub_zero, ite_eq_left (And.intro h5 h3)]; exact le_rfl
            · rw [Option.some_inj.1 hj] at h2; rw [h4] at h2; simp at h2
          · by_cases h2 : (∀ j : Fin K, ∀ o ∈ own (some j) H, o.1 = true) ∧ ∃ j : Fin K, own (some j) H = []
            · right
              have hm : looker H = (some h2.2.choose, true) := by rw [looker, dite_eq_right h1, dite_eq_left h2]
              set i := h2.2.choose
              have hi : own (some i) H = [] := h2.2.choose_spec
              have h3 : own (some i) (hist (sees (look hK θ)) looker ω (t + 1)) ≠ [] := hyes _ hm
              refine ⟨?_, ?_⟩
              · rw [← card_insert_of_notMem (s := univ.filter fun j : Fin K => own (some j) H ≠ []) (a := i) (by simp [hi])]
                refine card_le_card fun j hj => mem_filter.2 ⟨mem_univ _, ?_⟩
                rcases mem_insert.1 hj with rfl | hj
                · exact h3
                · exact hkeep _ (mem_filter.1 hj).2
              · cases θ
                · refine card_le_one.2 fun j hj j' hj' => ?_
                  have only : ∀ j, own (some j) (hist (sees (look hK false)) looker ω (t + 1)) ≠ [] → j = i := fun j hj => by
                    by_contra h4
                    rw [hno j fun h5 => h4 (Option.some_inj.1 (congrArg Prod.fst (hm.symm.trans h5))).symm] at hj
                    obtain ⟨o, ho⟩ := List.exists_mem_of_ne_nil _ hj
                    have h5 := h2.1 j o ho
                    rw [hmem j o ho] at h5; simp at h5
                  rw [only j (mem_filter.1 hj).2, only j' (mem_filter.1 hj').2]
                · exact (card_filter_le _ _).trans (by simp)
            · left
              have hm : looker H = (none, true) := by rw [looker, dite_eq_right h1, dite_eq_right h2]
              refine ⟨?_, stay _ hm fun j hj => by simp at hj⟩
              have h3 : ¬ (θ = true ∧ ∃ j, ω (some j) = true) := by
                rintro ⟨h4, j, h5⟩
                by_cases h6 : own (some j) H = []
                · exact h2 ⟨fun j o ho => by rw [hmem j o ho]; exact h4, j, h6⟩
                · obtain ⟨o, ho⟩ := List.exists_mem_of_ne_nil _ h6
                  exact h1 ⟨j, o, ho, by rw [hmem j o ho, h4, h5]; rfl⟩
              rw [hm, cost, hfl, ite_eq_right h3]; simp [look]
        rw [sum_range_succ]
        rcases step with ⟨h1, h2⟩ | ⟨h1, h2⟩
        · have h3 : n θ ω t ≤ n θ ω (t + 1) := card_le_card fun j hj => by
            rw [mem_filter] at hj ⊢
            exact ⟨mem_univ _, hkeep j hj.2⟩
          have h4 : (n θ ω t : ℝ) ≤ n θ ω (t + 1) := by exact_mod_cast h3
          exact ⟨h2.trans ih.1, by linarith [ih.2]⟩
        · have h3 : (n θ ω t : ℝ) + 1 ≤ n θ ω (t + 1) := by exact_mod_cast h1
          have h4 : 0 ≤ floor (look hK θ) ω := by rw [hfl]; split_ifs <;> norm_num
          exact ⟨h2, by linarith [ih.2]⟩
    have total : ∀ θ, short (look hK θ) (fun _ _ => 1) looker (K ^ 2) ≤ if θ then (K : ℝ) else 1 := fun θ => by
      have h1 : short (look hK θ) (fun _ _ => 1) looker (K ^ 2) = ∫ ω, ∑ s ∈ range (K ^ 2), (lost (look hK θ) (fun _ _ => 1) looker ω s - floor (look hK θ) ω) ∂prior (look hK θ) := by
        rw [integral_finsetSum _ fun s _ => ((lost_nice (A := look hK θ) (hS θ).mem s).sub floor_nice).int]
        exact sum_congr rfl fun s _ => (integral_sub (lost_nice (A := look hK θ) (hS θ).mem s).int floor_nice.int).symm
      rw [h1]
      refine (integral_mono (g := fun _ => if θ then (K : ℝ) else 1) (Nice.sum fun s _ => (lost_nice (A := look hK θ) (hS θ).mem s).sub floor_nice).int (Nice.const _).int fun ω => ?_).trans (by rw [integral_const, probReal_univ, one_smul])
      refine (count θ ω _).2.trans ?_
      have := (count θ ω (K ^ 2)).1
      cases θ <;> simp only [Bool.false_eq_true, ite_false, ite_true] at this ⊢ <;> exact_mod_cast this
    rw [Fintype.sum_bool]
    have h1 := mul_le_mul_of_nonneg_left (total true) ((odds_mem hK).1 true)
    have h2 := mul_le_mul_of_nonneg_left (total false) ((odds_mem hK).1 false)
    simp only [odds, ite_true, Bool.false_eq_true, ite_false] at h1 h2 ⊢
    have h3 : 1 / (K : ℝ) * K = 1 := by field_simp
    linarith [(chance hK).1]

/-- Such a rule exists. -/
lemma common_rule (hK : 0 < K) : ∃ r : List ((Option (Fin K) × Bool) × (Bool × Bool)) → Option (Fin K) × Bool, ∀ H, (∀ j, own (some j) H = []) → ∀ i, firstPrice hK (r H).1 (own (r H).1 H) ≤ firstPrice hK i (own i H) := by
  have : Nonempty (Option (Fin K)) := ⟨none⟩
  obtain ⟨h0, h1, -⟩ := life_discount (N := K ^ 2) (by positivity)
  obtain ⟨r, hr⟩ := rule_exists (best := fun (_ : Option (Fin K)) (_ : List (Bool × Bool)) => (1 : ℝ)) (g := firstPrice hK) fun i h =>
    (priceOf_mem h0 h1 zero_le_one (fun _ => ⟨zero_le_one, le_rfl⟩) (owe_plans h0 h1 zero_le_one fun _ => ⟨zero_le_one, le_rfl⟩) h).2
  exact ⟨r, fun H _ => hr.least H⟩

end Break


/-! ### Not knowing the law need be paid for only once -/

section Learn
variable {Θ I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {best : I → List O → ℝ}

/-- Some world that fits what `H` shows. -/
noncomputable def fill (A : ∀ i, Skill (E i) O B) (ω0 : ∀ i, E i) (H : List ((I × Bool) × O)) : ∀ i, E i :=
  if h : ∃ ω, ∀ i, own i H = pre (A i) (ω i) (own i H).length then h.choose else ω0

/-- The history rule `r` would have by now, had it been followed since episode `T`. All it would have seen is known. -/
noncomputable def replay (A : ∀ i, Skill (E i) O B) (r : List ((I × Bool) × O) → I × Bool) (ω0 : ∀ i, E i) (T : ℕ) (H : List ((I × Bool) × O)) : List ((I × Bool) × O) := hist (sees A) r (fill A ω0 H) (H.length - T)

/-- Make the move `m` of a rule whose history is `R`; but where the skill was practised more often already, and more practice may harm it, live by what is saved. -/
noncomputable def ahead (A : ∀ i, Skill (E i) O B) (m : I × Bool) (R H : List ((I × Bool) × O)) : I × Bool :=
  if m.2 = true ∧ ((∀ k e, (A m.1).loss (k + 1) e ≤ (A m.1).loss k e) ∨ (own m.1 R).length = (own m.1 H).length) then m else (m.1, false)

/-- Follow the rule `r` as if from the start. -/
noncomputable def catchUp (A : ∀ i, Skill (E i) O B) (r : List ((I × Bool) × O) → I × Bool) (ω0 : ∀ i, E i) (T : ℕ) (H : List ((I × Bool) × O)) : I × Bool := ahead A (r (replay A r ω0 T H)) (replay A r ω0 T H) H

lemma pre_out {i : I} (S : Skill (E i) O B) {e e' : E i} {L : ℕ} (h : pre S e L = pre S e' L) : ∀ k < L, S.out k e = S.out k e' := by
  induction L with
  | zero => intro k hk; omega
  | succ L ih =>
    rw [pre, pre, List.cons.injEq] at h
    intro k hk
    rcases Nat.lt_succ_iff_lt_or_eq.1 hk with h1 | rfl
    exacts [ih h.2 k h1, h.1]

/-- Practice done before never sets a rule back: `t` episodes after episode `T` the agent loses no more than the rule does in its episode `t`. -/
lemma lost_catchUp {A : ∀ i, Skill (E i) O B} (hS : Saves A best) {r σ : List ((I × Bool) × O) → I × Bool} {ω0 ω : ∀ i, E i} {T : ℕ}
    (hσ : ∀ t, σ (hist (sees A) σ ω (T + t)) = catchUp A r ω0 T (hist (sees A) σ ω (T + t))) (t : ℕ) :
    lost A best σ ω (T + t) ≤ lost A best r ω t := by
  set H := fun t => hist (sees A) σ ω (T + t) with hH
  have back : ∀ t, (∀ i, (own i (hist (sees A) r ω t)).length ≤ (own i (H t)).length) → replay A r ω0 T (H t) = hist (sees A) r ω t := fun t h => by
    have hex : ∃ ω' : ∀ i, E i, ∀ i, own i (H t) = pre (A i) (ω' i) (own i (H t)).length := ⟨ω, fun i => own_hist i _⟩
    have h1 : ∀ i, ∀ k < (own i (H t)).length, (A i).out k (fill A ω0 (H t) i) = (A i).out k (ω i) := fun i => by
      have h2 := hex.choose_spec i
      rw [fill, dite_eq_left hex]
      exact pre_out _ (h2.symm.trans (own_hist i _))
    rw [replay, hH]
    simp only [hist_length, Nat.add_sub_cancel_left]
    have h3 : ∀ s ≤ t, hist (sees A) r (fill A ω0 (H t)) s = hist (sees A) r ω s := fun s => by
      induction s with
      | zero => exact fun _ => rfl
      | succ s ih =>
        intro hs
        rw [hist, hist, ih (by omega)]
        obtain ⟨i, d, hm⟩ : ∃ i d, r (hist (sees A) r ω s) = (i, d) := ⟨_, _, rfl⟩
        rw [hm]
        congr 2
        cases d
        · rfl
        · rw [sees, sees, ite_eq_left rfl, ite_eq_left rfl, ← own_length]
          refine h1 i _ (lt_of_lt_of_le ?_ (h i))
          refine lt_of_lt_of_le ?_ (own_mono (A := A) (σ := r) (ω := ω) i hs)
          change _ < (own i (hist (sees A) r ω (s + 1))).length
          rw [own_next, ite_eq_left hm, List.length_cons]; exact Nat.lt_succ_self _
    exact h3 t le_rfl
  have hahead : ∀ t i, (own i (hist (sees A) r ω t)).length ≤ (own i (H t)).length := fun t => by
    induction t with
    | zero => exact fun i => Nat.zero_le _
    | succ t ih =>
      intro i
      have h1 := hσ t
      change σ (H t) = catchUp A r ω0 T (H t) at h1
      rw [catchUp, back t ih] at h1
      have hup : (own i (H t)).length ≤ (own i (H (t + 1))).length := own_mono (A := A) (σ := σ) (ω := ω) i (by omega)
      rw [own_next]
      split_ifs with h2
      · rw [h2, ahead] at h1
        rw [List.length_cons]
        split_ifs at h1 with h3
        · change _ ≤ (own i (hist (sees A) σ ω (T + t + 1))).length
          rw [own_next, ite_eq_left h1, List.length_cons]; exact Nat.succ_le_succ (ih i)
        · have h4 : (own i (hist (sees A) r ω t)).length ≠ (own i (H t)).length := fun h4 => h3 ⟨rfl, .inr h4⟩
          have := ih i; omega
      · exact (ih i).trans hup
  have h1 := hσ t
  change σ (H t) = catchUp A r ω0 T (H t) at h1
  rw [catchUp, back t (hahead t)] at h1
  rw [lost, lost, show hist (sees A) σ ω (T + t) = H t from rfl, h1]
  obtain ⟨i, d, hm⟩ : ∃ i d, r (hist (sees A) r ω t) = (i, d) := ⟨_, _, rfl⟩
  rw [hm, ahead]
  have hle := hahead t i
  have hbest : Antitone fun k => best i (pre (A i) (ω i) k) := antitone_nat_of_succ_le fun k => hS.anti i _ _
  have hk : own i (H t) = pre (A i) (ω i) (own i (H t)).length := own_hist i _
  have hk' : own i (hist (sees A) r ω t) = pre (A i) (ω i) (own i (hist (sees A) r ω t)).length := own_hist i _
  cases d
  · simp only [Bool.false_eq_true, false_and, ite_false, cost]
    rw [hk, hk']; exact hbest hle
  · split_ifs with h3
    · simp only [cost, ite_true]
      rcases h3.2 with h4 | h4
      · exact antitone_nat_of_succ_le (f := fun k => (A i).loss k (ω i)) (fun k => h4 k _) hle
      · exact (congrArg (fun k => (A i).loss k (ω i)) h4.symm).le
    · simp only [cost, ite_true, Bool.false_eq_true, ite_false]
      have h4 : ¬ ∀ k e, (A i).loss (k + 1) e ≤ (A i).loss k e := fun h4 => h3 ⟨rfl, .inl h4⟩
      have h5 : (own i (hist (sees A) r ω t)).length ≠ (own i (H t)).length := fun h5 => h3 ⟨rfl, .inr h5⟩
      rw [hk]
      exact (hbest (Nat.succ_le_of_lt (lt_of_le_of_ne hle h5))).trans (((hS.lasting i).resolve_left h4) _ _)

/-- **Not knowing the law need be paid for only once.** Let `T` episodes of some agent `π` tell the law, wrong with chance `err` under law `θ`. Then to follow `π` for `T` episodes and least price for the law it told from there on
loses, under every law, at most `T B`, plus `B` in each episode if the law told is wrong, plus `1 + e` times what any agent loses that was told the law beforehand. Neither `T` nor the factor counts the skills. -/
theorem learn_first [Nonempty (∀ i, E i)] {A : Θ → ∀ i, Skill (E i) O B} (hS : ∀ θ, Saves (A θ) best) (hB : 0 ≤ B) {N : ℕ} (hN : 0 < N) {r : Θ → List ((I × Bool) × O) → I × Bool}
    (hr : ∀ θ, Rule best (fun i => keptPrice (A θ i) (N / (N + 1)) (best i)) (r θ)) (π : List ((I × Bool) × O) → I × Bool) (T : ℕ) (tell : List ((I × Bool) × O) → Θ) :
    ∃ σ, ∀ θ (told : List ((I × Bool) × O) → I × Bool),
      short (A θ) best σ N ≤ T * B + N * B * (prior (A θ)).real {ω | tell (hist (sees (A θ)) π ω T) ≠ θ} + (1 + Real.exp 1) * short (A θ) best told N := by
  obtain ⟨ω0⟩ := ‹Nonempty (∀ i, E i)›
  let σ : List ((I × Bool) × O) → I × Bool := fun H => if H.length < T then π H else catchUp (A (tell (H.drop (H.length - T)))) (r (tell (H.drop (H.length - T)))) ω0 T H
  refine ⟨σ, fun θ told => ?_⟩
  have : Nonempty I := ⟨(told []).1⟩
  have early : ∀ ω t, t ≤ T → hist (sees (A θ)) σ ω t = hist (sees (A θ)) π ω t := fun ω t => by
    induction t with
    | zero => exact fun _ => rfl
    | succ t ih =>
      intro ht
      have h1 : σ (hist (sees (A θ)) π ω t) = π (hist (sees (A θ)) π ω t) := by simp only [σ, hist_length]; rw [ite_eq_left (by omega)]
      rw [hist, hist, ih (by omega), h1]
  have drop : ∀ ω t, (hist (sees (A θ)) σ ω (T + t)).drop t = hist (sees (A θ)) π ω T := fun ω t => by
    induction t with
    | zero => exact early ω T le_rfl
    | succ t ih => rw [← ih]; rfl
  set W := {ω | tell (hist (sees (A θ)) π ω T) ≠ θ} with hW
  have hWm : MeasurableSet W := Price.hist_meas (A := A θ) (σ := π) T (show MeasurableSet[⊤] {H | tell H ≠ θ} from MeasurableSpace.measurableSet_top)
  have late : ∀ ω t, lost (A θ) best σ ω (T + t) ≤ lost (A θ) best (r θ) ω t + W.indicator (fun _ => B) ω := fun ω t => by
    rw [Set.indicator_apply]
    split_ifs with h
    · have h1 : lost (A θ) best σ ω (T + t) ≤ B := (cost_mem (A := A θ) (hS θ).mem _ _ _).2
      have h2 : 0 ≤ lost (A θ) best (r θ) ω t := (cost_mem (A := A θ) (hS θ).mem _ _ _).1
      linarith
    · rw [add_zero]
      refine lost_catchUp (ω0 := ω0) (hS θ) (fun t => ?_) t
      have h1 : tell (hist (sees (A θ)) π ω T) = θ := not_not.1 h
      simp only [σ]
      rw [hist_length, ite_eq_right (by omega), Nat.add_sub_cancel_left, drop, h1]
  have hind : Nice (W.indicator fun _ => B) := ⟨measurable_const.indicator hWm, B, fun e => by rw [Set.indicator_apply]; split_ifs; exacts [(abs_of_nonneg hB).le, by rw [abs_zero]; exact hB]⟩
  set F := ∫ ω, floor (A θ) ω ∂prior (A θ)
  set q := (prior (A θ)).real W
  have hlate : ∀ t, loss (A θ) best σ (T + t) - F ≤ loss (A θ) best (r θ) t - F + B * q := fun t => by
    have h1 := integral_mono (μ := prior (A θ)) (lost_nice (A := A θ) (hS θ).mem (T + t)).int ((lost_nice (A := A θ) (hS θ).mem t).add hind).int (late · t)
    rw [integral_add (lost_nice (A := A θ) (hS θ).mem t).int hind.int, integral_indicator hWm, setIntegral_const, smul_eq_mul] at h1
    change loss (A θ) best σ (T + t) ≤ loss (A θ) best (r θ) t + q * B at h1
    linarith
  have h0 : ∀ σ t, 0 ≤ loss (A θ) best σ t - F := fun σ t => sub_nonneg.2 (floor_le_loss (hS θ) hB σ t)
  have hF : 0 ≤ F := integral_nonneg fun ω => le_ciInf fun p => (A θ p.1).loss_nonneg _ _
  have hq : 0 ≤ B * q := mul_nonneg hB measureReal_nonneg
  have h2 : short (A θ) best σ N ≤ ∑ t ∈ range (T + N), (loss (A θ) best σ t - F) := sum_le_sum_of_subset_of_nonneg (range_mono (by omega)) fun t _ _ => h0 _ t
  rw [sum_range_add] at h2
  have h3 : ∑ t ∈ range T, (loss (A θ) best σ t - F) ≤ T * B := by
    have := sum_le_sum fun t (_ : t ∈ range T) => show loss (A θ) best σ t - F ≤ B by linarith [(loss_mem (A := A θ) (σ := σ) (hS θ).mem t).2]
    rwa [sum_const, card_range, nsmul_eq_mul] at this
  have h4 : ∑ t ∈ range N, (loss (A θ) best σ (T + t) - F) ≤ short (A θ) best (r θ) N + N * (B * q) := by
    refine (sum_le_sum fun t _ => hlate t).trans (le_of_eq ?_)
    rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul]; rfl
  have h5 := kept_const_exp (hS θ) hB hN (hr θ) told
  linarith

end Learn


/-! ### A take-off that is given too little weight -/

section Doubt
variable {I E : Type*} [Fintype I] [MeasurableSpace E] {μ : I → Measure E} {hμ : ∀ i, IsProbabilityMeasure (μ i)} {b : I → ℝ} {hb : ∀ i, 0 ≤ b i ∧ b i ≤ 1} {w : ℝ}
  {τ : I → E → ℕ∞} {hτ : ∀ i (k : ℕ), MeasurableSet {e | τ i e ≤ k}} {τ' : I → E × Bool → ℕ∞} {hτ' : ∀ i (k : ℕ), MeasurableSet {e | τ' i e ≤ k}}

/-- The belief about a skill: its course, and a coin of chance `w`. -/
noncomputable def doubted (μ : I → Measure E) (w : ℝ) (i : I) : Measure (E × Bool) := (μ i).prod (coin w)

lemma doubted_prob (hμ : ∀ i, IsProbabilityMeasure (μ i)) (hw : 0 ≤ w ∧ w ≤ 1) (i : I) : IsProbabilityMeasure (doubted μ w i) := by
  have := hμ i; have := coin_prob hw; unfold doubted; infer_instance

/-- **Doubting a take-off costs a factor `1 / w`, once and not for each skill.** Skills show nothing until they come good. Belief: each skill, on its own, comes good no sooner than it truly does, and if it truly comes good at all then,
with chance `w` at least, it is believed to come good at some time, however late. Then least price under the belief loses in the true world at most `(1 + e) / w` times what any agent loses in the believed world. -/
theorem doubt_once {N : ℕ} (hN : 0 < N) (hw : 0 ≤ w ∧ w ≤ 1) (h : ∀ i e, τ i e.1 ≤ τ' i e) (h' : ∀ i e, τ i e ≠ ⊤ → τ' i (e, true) ≠ ⊤) {r : List ((I × Bool) × Bool) → I × Bool}
    (hr : Rule (saves b) (fun i => keptPrice (world (doubted μ w) (doubted_prob hμ hw) b hb τ' hτ' i) (N / (N + 1)) (saves b i)) r) (hs : Settles r) (σ : List ((I × Bool) × Bool) → I × Bool) :
    w * short (world μ hμ b hb τ hτ) (saves b) r N ≤ (1 + Real.exp 1) * short (world (doubted μ w) (doubted_prob hμ hw) b hb τ' hτ') (saves b) σ N := by
  have hne : Nonempty I := ⟨(σ []).1⟩
  have hc := coin_prob hw
  set A := world μ hμ b hb τ hτ with hA
  set A' := world (doubted μ w) (doubted_prob hμ hw) b hb τ' hτ' with hA'
  have hS : Saves A (saves b) := comes_saves
  have hS' : Saves A' (saves b) := comes_saves
  refine le_trans ?_ (kept_const_exp hS' zero_le_one hN hr σ)
  -- the true world, with the coins thrown and not looked at
  have hτ1 : ∀ i (k : ℕ), MeasurableSet {e : E × Bool | τ i e.1 ≤ k} := fun i k => measurable_fst (hτ i k)
  have same : ∀ (ω : I → E) (c : I → Bool) t, hist (sees (world (doubted μ w) (doubted_prob hμ hw) b hb (fun i e => τ i e.1) hτ1)) r (fun i => (ω i, c i)) t = hist (sees A) r ω t := fun ω c t => by
    induction t with
    | zero => rfl
    | succ t ih => rw [hist, hist, ih]; rfl
  have hlost : ∀ (ω : I → E) (c : I → Bool) t, lost A (saves b) r ω t ≤ lost A' (saves b) r (fun i => (ω i, c i)) t := fun ω c t => by
    refine le_trans (le_of_eq ?_) (lost_sooner (hτ := hτ1) (hτ' := hτ') h hs (fun i => (ω i, c i)) t)
    rw [lost, lost, same]; rfl
  have h0 : ∀ ω t, 0 ≤ lost A (saves b) r ω t - floor A ω := fun ω t => sub_nonneg.2 (floor_le_lost hS zero_le_one r ω t)
  have h0' : ∀ ω t, 0 ≤ lost A' (saves b) r ω t - floor A' ω := fun ω t => sub_nonneg.2 (floor_le_lost hS' zero_le_one r ω t)
  -- one coin is enough
  have one : ∀ ω : I → E, ∃ i, ∀ c : I → Bool, c i = true → floor A' (fun i => (ω i, c i)) ≤ floor A ω := fun ω => by
    by_cases hg : ∃ i, τ i (ω i) ≠ ⊤
    · obtain ⟨i, hi⟩ := hg
      refine ⟨i, fun c hci => ?_⟩
      obtain ⟨k, hk⟩ := WithTop.ne_top_iff_exists.1 (h' i _ hi)
      refine ((floor_le _ i k).trans (le_of_eq ?_)).trans (le_ciInf fun p => (A p.1).loss_nonneg _ _)
      change (if τ' i (ω i, c i) ≤ (k : ℕ∞) then (0 : ℝ) else b i) = 0
      rw [hci]; exact ite_eq_left hk.symm.le
    · push Not at hg
      refine ⟨hne.some, fun c _ => le_ciInf fun p => (floor_le _ p.1 p.2).trans (le_of_eq ?_)⟩
      have h1 : τ' p.1 (ω p.1, c p.1) = ⊤ := top_le_iff.1 ((hg p.1).symm.le.trans (h p.1 (ω p.1, c p.1)))
      change (if τ' p.1 (ω p.1, c p.1) ≤ (p.2 : ℕ∞) then (0 : ℝ) else b p.1) = if τ p.1 (ω p.1) ≤ (p.2 : ℕ∞) then (0 : ℝ) else b p.1
      rw [h1, hg]
  rw [short, short, mul_sum]
  refine sum_le_sum fun t _ => ?_
  have n1 : Nice fun ω => lost A (saves b) r ω t - floor A ω := (lost_nice (A := A) hS.mem t).sub floor_nice
  have n2 : Nice fun ω => lost A' (saves b) r ω t - floor A' ω := (lost_nice (A := A') hS'.mem t).sub floor_nice
  rw [loss, loss, ← integral_sub (lost_nice (A := A) hS.mem t).int floor_nice.int, ← integral_sub (lost_nice (A := A') hS'.mem t).int floor_nice.int]
  have mp := (measurePreserving_arrowProdEquivProdArrow E Bool I μ fun _ => coin w).symm
  have hP : prior A' = Measure.pi fun i => (μ i).prod (coin w) := rfl
  have hint : Integrable (fun z : (I → E) × (I → Bool) => lost A' (saves b) r (fun i => (z.1 i, z.2 i)) t - floor A' fun i => (z.1 i, z.2 i)) ((Measure.pi μ).prod (Measure.pi fun _ => coin w)) :=
    mp.integrable_comp_of_integrable (g := fun ω => lost A' (saves b) r ω t - floor A' ω) (hP ▸ n2.int)
  have split : ∫ ω, (lost A' (saves b) r ω t - floor A' ω) ∂prior A' = ∫ ω, ∫ c, (lost A' (saves b) r (fun i => (ω i, c i)) t - floor A' fun i => (ω i, c i)) ∂(Measure.pi fun _ : I => coin w) ∂Measure.pi μ := by
    rw [← integral_prod _ hint, hP]
    exact (mp.integral_comp' (g := fun ω => lost A' (saves b) r ω t - floor A' ω)).symm
  rw [split, ← integral_const_mul]
  refine integral_mono (n1.smul w).int hint.integral_prod_left fun ω => ?_
  obtain ⟨i, hi⟩ := one ω
  have hm : MeasurableSet {c : I → Bool | c i = true} := (Set.toFinite _).measurableSet
  have hcoin : (Measure.pi fun _ : I => coin w).real {c | c i = true} = w :=
    ((measurePreserving_eval (fun _ : I => coin w) i).measureReal_preimage (s := {true}) (measurableSet_singleton true).nullMeasurableSet).trans (coin_real hw).1
  calc w * (lost A (saves b) r ω t - floor A ω) = ∫ c, {c : I → Bool | c i = true}.indicator (fun _ => lost A (saves b) r ω t - floor A ω) c ∂Measure.pi fun _ : I => coin w := by
        rw [integral_indicator hm, setIntegral_const, hcoin, smul_eq_mul]
    _ ≤ _ := integral_mono .of_finite .of_finite fun c => by
        rw [Set.indicator_apply]
        split_ifs with h3
        · exact sub_le_sub (hlost ω c t) (hi c h3)
        · exact h0' _ t

end Doubt


section Real
variable {w : ℝ}

/-- The steady skill of `price2` loses 1/4. -/
lemma quarter : (0 : ℝ) ≤ 1 / 4 ∧ (1 / 4 : ℝ) ≤ 1 := by norm_num

/-- Skill `true` comes good after one practice, for sure. -/
noncomputable abbrev sure : Bool → Skill Unit Bool 1 := world (fun _ => Measure.dirac ()) (fun _ => inferInstance) (price2 (1 / 4)) (price2_mem quarter) (due (fun _ => true) 1) fun _ _ => (Set.toFinite _).measurableSet

/-- The same, but believed only with chance `w`; else it never comes good. -/
noncomputable abbrev unsure (hw : 0 ≤ w ∧ w ≤ 1) : Bool → Skill (Unit × Bool) Bool 1 :=
  world (doubted (fun _ => Measure.dirac ()) w) (doubted_prob (fun _ => inferInstance) hw) (price2 (1 / 4)) (price2_mem quarter) (due Prod.snd 1) fun _ _ => (Set.toFinite _).measurableSet

/-- **The factor `1 / w` is real**, and with one skill to doubt. In up to `1 / w` episodes least price under the belief never tries and loses 1/4 in each. An agent that tries twice loses at most 2 in all, in the true world and in the believed one. -/
theorem doubt_real {N : ℕ} (hN : 0 < N) (hw : 0 ≤ w ∧ w ≤ 1) (hwN : w * N ≤ 1) :
    (∀ r, Rule (saves (price2 (1 / 4))) (fun i => keptPrice (unsure hw i) (N / (N + 1)) (saves (price2 (1 / 4)) i)) r → (N : ℝ) / 4 ≤ short sure (saves (price2 (1 / 4))) r N) ∧
    ∃ σ, short sure (saves (price2 (1 / 4))) σ N ≤ 2 ∧ short (unsure hw) (saves (price2 (1 / 4))) σ N ≤ 2 := by
  refine ⟨fun r hr => ?_, twice, try_twice quarter N, try_twice quarter N⟩
  have hb := price2_mem quarter
  have hS : Saves sure (saves (price2 (1 / 4))) := comes_saves
  have hS' : Saves (unsure hw) (saves (price2 (1 / 4))) := comes_saves
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hβ : (N : ℝ) / (N + 1) / (1 - N / (N + 1)) = N := by field_simp; ring
  set β : ℝ := N / (N + 1)
  have hB : 0 < 1 - β := by linarith
  have hbest : ∀ h, 0 ≤ saves (price2 (1 / 4)) true h ∧ saves (price2 (1 / 4)) true h ≤ 1 := hS'.mem true
  have hV := owe_plans (A := unsure hw true) h0 h1 zero_le_one hbest
  have dear : (1 / 2 : ℝ) ≤ keptPrice (unsure hw true) β (saves (price2 (1 / 4)) true) [] := by
    have hbase : ∀ h : List Bool, true ∉ h → 0 ≤ base β (saves (price2 (1 / 4)) true) (1 / 2) h := fun h hh => by
      refine le_min le_rfl (div_nonneg ?_ hB.le)
      rw [saves_silent hb hh]; simp [price2]; norm_num
    have dead : ∀ n (h : List Bool), true ∉ h → 0 ≤ owe (unsure hw true) β (saves (price2 (1 / 4)) true) n (1 / 2) (h ++ [false, false]) := fun n => by
      induction n with
      | zero => exact fun h hh => hbase _ (by simpa using hh)
      | succ n ih =>
        intro h hh
        refine le_min (hbase _ (by simpa using hh)) (mul_nonneg (inv_nonneg.2 measureReal_nonneg) (setIntegral_nonneg (Set.toFinite _).measurableSet fun e he => ?_))
        have h5 : e.2 = false := by
          have : ∀ h : List Bool, ∀ e ∈ (unsure hw true).at_ (h ++ [false, false]), e.2 = false := fun h => by
            induction h with
            | nil => rintro e ⟨-, h2⟩; by_contra h3; exact absurd h2 (by simp [comes, due, h3])
            | cons o h ih => exact fun e he => ih e he.1
          exact this h e he
        have h6 : (unsure hw true).loss (h ++ [false, false]).length e = 1 := by simp [comes, due, price2, h5]
        have h7 : (unsure hw true).out (h ++ [false, false]).length e = false := by simp [comes, due, h5]
        rw [h6, h7]
        have := mul_nonneg h0 (ih (false :: h) (by simpa using hh)); linarith!
    have hlaw : (unsure hw true).law.real {e | e.2 = true} = w := by
      have h2 : {e : Unit × Bool | e.2 = true} = Set.univ ×ˢ {true} := by ext e; simp
      have := coin_prob hw
      change ((Measure.dirac ()).prod (coin w)).real _ = w
      rw [h2, measureReal_prod_prod, probReal_univ, one_mul, (coin_real hw).1]
    have second : ∀ n, -(w * (1 / 2 / (1 - β))) ≤ owe (unsure hw true) β (saves (price2 (1 / 4)) true) n (1 / 2) [false] := fun n => by
      have hx : 0 ≤ 1 / 2 / (1 - β) := by positivity
      have hneg : -(w * (1 / 2 / (1 - β))) ≤ 0 := neg_nonpos.2 (mul_nonneg hw.1 hx)
      cases n with
      | zero => exact hneg.trans (hbase _ (by simp))
      | succ n =>
        refine le_min (hneg.trans (hbase _ (by simp))) ?_
        have hat : (unsure hw true).at_ [false] = Set.univ := Set.eq_univ_of_forall fun e => ⟨trivial, by cases h5 : e.2 <;> simp [comes, due, h5]⟩
        rw [Skill.next, Skill.avg, hat, probReal_univ, inv_one, one_mul, setIntegral_univ]
        set G : Set (Unit × Bool) := {e | e.2 = true}
        have hG : MeasurableSet G := (Set.toFinite _).measurableSet
        have h6 : Nice (G.indicator fun _ => -(1 / 2 / (1 - β))) := ⟨measurable_const.indicator hG, 1 / 2 / (1 - β), fun e => by
          rw [Set.indicator_apply]; split_ifs; exacts [by rw [abs_neg, abs_of_nonneg hx], by rw [abs_zero]; exact hx]⟩
        refine le_trans (le_of_eq ?_) (integral_mono (μ := (unsure hw true).law) h6.int (Skill.nice_step ((hV.good n).abs h1 (by norm_num) (by norm_num)) (1 / 2) [false]).int fun e => ?_)
        · rw [integral_indicator hG, setIntegral_const, hlaw, smul_eq_mul]; ring
        · dsimp only
          rw [Set.indicator_apply]
          split_ifs with h4
          · have h7 := mul_le_mul_of_nonneg_left ((hV.good n).bound (1 / 2) ((unsure hw true).out [false].length e :: [false]) (by norm_num) (by norm_num)).1 h0
            have h8 := (unsure hw true).loss_nonneg [false].length e
            have h9 : 1 / 2 + β * (1 / 2 / (1 - β)) = 1 / 2 / (1 - β) := by field_simp; ring
            linarith
          · have h5 : e.2 = false := by simpa [G] using h4
            have h6 : (unsure hw true).loss [false].length e = 1 := by simp [comes, due, price2, h5]
            have h7 : (unsure hw true).out [false].length e = false := by simp [comes, due, h5]
            rw [h6, h7]
            have := mul_nonneg h0 (dead n [] (by simp)); simp only [List.nil_append] at this; linarith
    have first : ∀ n, 0 ≤ owe (unsure hw true) β (saves (price2 (1 / 4)) true) n (1 / 2) [] := fun n => by
      cases n with
      | zero => exact hbase _ (by simp)
      | succ n =>
        refine le_min (hbase _ (by simp)) ?_
        rw [Skill.next, Skill.avg, show (unsure hw true).at_ [] = Set.univ from rfl, probReal_univ, inv_one, one_mul, setIntegral_univ]
        refine integral_nonneg fun e => ?_
        have h6 : (unsure hw true).loss ([] : List Bool).length e = 1 := by cases h5 : e.2 <;> simp [comes, due, price2, h5]
        have h7 : (unsure hw true).out ([] : List Bool).length e = false := by cases h5 : e.2 <;> simp [comes, due, h5]
        change 0 ≤ (unsure hw true).loss ([] : List Bool).length e - 1 / 2 + β * _
        rw [h6, h7]
        have h8 := mul_le_mul_of_nonneg_left (second n) h0
        have h9 : β * -(w * (1 / 2 / (1 - β))) = -(w * (β / (1 - β)) / 2) := by ring
        rw [h9, hβ] at h8; linarith
    exact le_csSup ⟨1, fun _ hx => hx.2.1⟩ ⟨by norm_num, by norm_num, le_antisymm (saved_nonpos h0 h1 zero_le_one hbest hV _ _) (le_min (hbase _ (by simp)) (le_ciInf first))⟩
  have pick : ∀ ω t, own true (hist (sees sure) r ω t) = [] → (r (hist (sees sure) r ω t)).1 = false := fun ω t h => by
    have quiet : own false (hist (sees sure) r ω t) = List.replicate (own false (hist (sees sure) r ω t)).length false :=
      List.eq_replicate_iff.2 ⟨rfl, fun o ho => by rw [own_hist, pre_mem] at ho; obtain ⟨k, -, h2⟩ := ho; rw [← h2]; simp [comes, due]⟩
    by_contra hi
    have h2 := hr.least (hist (sees sure) r ω t) false
    rw [show (r (hist (sees sure) r ω t)).1 = true by simpa using hi, h, quiet] at h2
    have h3 := still_price (S := unsure hw false) (o := false) (a := 1 / 4) (fun k e => by simp [comes, due]) (fun k e => by simp [comes, due, price2]) h0 h1 zero_le_one (hS'.mem false) (own false (hist (sees sure) r ω t)).length
    linarith [dear.trans (h2.trans h3)]
  have never : ∀ ω t, own true (hist (sees sure) r ω t) = [] := fun ω t => by
    induction t with
    | zero => rfl
    | succ t ih => rw [own_next, ite_eq_right fun h => by have := pick ω t ih; rw [h] at this; simp at this]; exact ih
  have each : ∀ ω t, 1 / 4 ≤ lost sure (saves (price2 (1 / 4))) r ω t - floor sure ω := fun ω t => by
    have h2 : floor sure ω ≤ 0 := (floor_le ω true 1).trans (by simp [loses, comes, due])
    have h3 : 1 / 4 ≤ lost sure (saves (price2 (1 / 4))) r ω t := by
      rw [lost, cost, pick ω t (never ω t)]
      split_ifs
      · simp [comes, due, price2]
      · have : true ∉ own false (hist (sees sure) r ω t) := by
          rw [own_hist, pre_mem]; rintro ⟨k, -, h4⟩; simp [comes, due] at h4
        rw [saves_silent hb this]; split_ifs; exacts [by norm_num, le_rfl]
    linarith
  have h2 := sum_le_sum fun t (_ : t ∈ range N) => show 1 / 4 ≤ loss sure (saves (price2 (1 / 4))) r t - ∫ ω, floor sure ω ∂prior sure by
    rw [loss, ← integral_sub (lost_nice (A := sure) hS.mem t).int floor_nice.int]
    have := integral_mono (μ := prior sure) (Nice.const (1 / 4)).int ((lost_nice (A := sure) hS.mem t).sub floor_nice).int (each · t)
    rwa [integral_const, probReal_univ, one_smul] at this
  rw [sum_const, card_range, nsmul_eq_mul] at h2
  rw [short]; linarith

end Real

end CommonLaw
end Practice
end Bamdp

#print axioms Bamdp.Practice.CommonLaw.common_breaks
#print axioms Bamdp.Practice.CommonLaw.common_rule
#print axioms Bamdp.Practice.CommonLaw.learn_first
#print axioms Bamdp.Practice.CommonLaw.slow_safe
#print axioms Bamdp.Practice.CommonLaw.settles_exists
#print axioms Bamdp.Practice.CommonLaw.fast_breaks
#print axioms Bamdp.Practice.CommonLaw.doubt_once
#print axioms Bamdp.Practice.CommonLaw.doubt_real
