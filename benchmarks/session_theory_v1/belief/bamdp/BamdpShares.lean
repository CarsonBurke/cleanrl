import BamdpGrain
import Mathlib.Probability.ConditionalProbability
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-!
# Least price when skills tell about each other

The belief is a law of all skills together. It has unknowns in common, such as the share of skills that ever change and the share of those that pay, and learns them within the life. `told`: the belief about one skill given everything seen on all of them. `news`: its price by that belief, as if the others were not there.
It moves when others are practised: a dud lowers the price of a good skill not yet tried, a success raises the price of duds. `Keeps`: least price with these prices, worked out afresh in every episode. All losses are counted in the true world.

* `together`: the additive bound survives, for any belief about all skills together and any visible progress. If the belief keeps the part `w` of the true law of the whole world, the loss is at most `(∑ i, L i) (1 + e / w)`. With `w = 1` (the truth is drawn from the belief) it is `(1 + e) ∑ i, L i`, whatever the skills have in common.
* `one_share`, `two_shares`: a uniform share keeps one part in `n + 1` of every true share, for `n` skills; two of them one part in `(n + 1) ^ 2`. So to learn a share costs a factor `n + 1` once, not a factor for each skill.
* `goes_on`: skills that show nothing until they come good. After `k` duds the next is believed good with chance `p k` (`1 / (k + 2)` for a uniform share, `uniform_next`). As long as `e (M + 1) ≤ p k * a * N` for some skill that is not done, least price practises one. So it tries all `K` if `K + 1 ≤ a N / (e (M + 1))`.
* `gives_up`: after a dud, if `e * p k * (1 + a N) < (1 - a) (M + 1)` for all that are left, it stays with the steady skill.
* `every_world`, `uniform_world`: the loss in every single true world, not in a mean. Each skill is built at most once; and only if `a N < e C (K + 1)`, with `C` the most that building one loses, can it give up too soon, which costs at most `e C (K + 1)` more, once and not for each skill.
* `news_alone`: with independent skills these are the prices of `BamdpPrice`. `rule_had`: the rule can be had for any belief.

What each excludes. `together`: that discouragement and false hope can grow with the life, or multiply over skills. `one_share`: a cost of the unknown share that is exponential in the skills. `uniform_world`: that good skills are given up while the threshold holds, in any order of successes and duds.

## Is there a plainer rule?
For silent skills, yes: "practise each skill `M + 1` times, and stop after `a N / (e (M + 1))` duds" has the bound of `uniform_world`. The belief finds the threshold by itself and orders skills that differ; but there it knows `M`. In `one_share` it need not: the laws of the two kinds may hold any spread of times.

## Computed (`benchmarks/bamdp_reference_v1/learned_shares.py`, job 47349, exact, forecasts written first)
* Duds until it gives up, `a` = .5, uniform share, building `L` = 5, 20, 50: 98, 23, 8 at `N` = 500 and 198, 48, 18 at 1,000. `a N / (e L)` says 18, 4.6, 1.8 and 37, 9.2, 3.7, which is on the safe side by about `e / (1 - a)`. Two shares: 79, 16, 5 and 164, 37, 12.
* Silent skills of one kind, mean under the belief: at most 1.07 times what the best agent loses, up to `K` = 34. Each dud lowers all prices and the first success ends the search, so a look has no worth for others that its own price leaves out.
* Unlike skills, cheap ones that tell the share and dear ones that pay: at most 1.27 in a search over worlds, `K` = 2 to 34. The kind and unkind law of `common_breaks` gave 11 at 32.
* Progress that shows, two kinds, worst true world, loss / (K L): 17, 3.4, 2.6, 1.1 at `K` = 1 to 4 (fewer worlds tried at larger `K`). No sign that the factor `n + 1` of `one_share` is needed on top of the sum.

## Limits
In `together` `w` is a weight of the whole world. If each skill's own course is also doubted, each on its own with weight `w'`, that weight holds `w' ^ K`, and `grain`, which avoids this, needs skills that are independent under the belief. A doubt about a law common to all counts once.
`one_share` says little for a short life: with 34 skills its factor is 96, and `∑ i, L i` times that is more than there is to lose. Whether the factor can go for visible progress is open; `uniform_world` does without it for silent skills. The chance `p k` of two shares is computed, not proved.
In `goes_on` to `uniform_world` the belief knows after how many practices a good skill comes good. Losses are in `[0, B]`, `T i ≤ N`. Practice of one skill that improves another is not covered. No claim that anything here is new.
-/

open MeasureTheory
open scoped BigOperators
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false

namespace Bamdp
namespace Practice
namespace Shares
open Finset Price CommonLaw Grain

/-! ### Skills that tell about each other -/

section Joint
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ}

/-- The worlds that fit what all practices have shown. -/
noncomputable def fit (A : ∀ i, Skill (E i) O B) (H : List ((I × Bool) × O)) : Set (∀ i, E i) := Set.pi Set.univ fun i => (A i).at_ (own i H)

/-- The belief about skill `i` alone, given everything seen on all skills (its first law, where the belief has no chance for what was seen). -/
noncomputable def told (A : ∀ i, Skill (E i) O B) (Q : Measure (∀ i, E i)) (H : List ((I × Bool) × O)) (i : I) : Measure (E i) :=
  if Q (fit A H) = 0 then (A i).law else (ProbabilityTheory.cond Q (fit A H)).map (Function.eval i)

variable {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ} {Q μ : Measure (∀ i, E i)}

lemma fit_meas (H : List ((I × Bool) × O)) : MeasurableSet (fit A H) := box_meas (A := A) _

lemma told_prob [IsFiniteMeasure Q] (H : List ((I × Bool) × O)) (i : I) : IsProbabilityMeasure (told A Q H i) := by
  unfold told; split_ifs with h
  · exact (A i).prob
  · have := ProbabilityTheory.cond_isProbabilityMeasure (μ := Q) h
    exact (Measure.isProbabilityMeasure_map_iff (measurable_pi_apply i).aemeasurable).2 this

/-- The price of skill `i` alone, by the present belief about it. What others show moves it. -/
noncomputable def news (A : ∀ i, Skill (E i) O B) (Q : Measure (∀ i, E i)) [IsFiniteMeasure Q] (β : ℝ) (best : I → List O → ℝ) (H : List ((I × Bool) × O)) (i : I) : ℝ :=
  keptPrice (under (A i) (told A Q H i) (told_prob H i)) β (best i) (own i H)

/-- The rule of least price, for prices that may move with everything seen. -/
structure Keeps (best : I → List O → ℝ) (g : List ((I × Bool) × O) → I → ℝ) (r : List ((I × Bool) × O) → I × Bool) : Prop where
  least : ∀ H j, g H (r H).1 ≤ g H j
  practise : ∀ H, (r H).2 = true → g H (r H).1 < best (r H).1 (own (r H).1 H)
  live : ∀ H, (r H).2 = false → g H (r H).1 = best (r H).1 (own (r H).1 H)

omit [Fintype I] [Nonempty O] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] in
lemma keeps_exists [Finite I] [Nonempty I] {g : List ((I × Bool) × O) → I → ℝ} (hg : ∀ H i, g H i ≤ best i (own i H)) : ∃ r, Keeps best g r := by
  choose r hr using fun H => Finite.exists_min (g H)
  exact ⟨fun H => (r H, decide (g H (r H) < best (r H) (own (r H) H))), hr, fun H h => by simpa using h, fun H h => le_antisymm (hg _ _) (by simpa using h)⟩

/-- What agent `σ` loses over the best practice of the world in every one of `N` episodes, in the mean over the worlds by any law `μ`. -/
noncomputable def behind (A : ∀ i, Skill (E i) O B) (best : I → List O → ℝ) (μ : Measure (∀ i, E i)) (σ : List ((I × Bool) × O) → I × Bool) (N : ℕ) : ℝ :=
  ∑ t ∈ range N, ∫ ω, (lost A best σ ω t - floor A ω) ∂μ

lemma behind_prior [Nonempty I] (hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B) (σ : List ((I × Bool) × O) → I × Bool) (N : ℕ) : behind A best (prior A) σ N = short A best σ N :=
  sum_congr rfl fun t _ => integral_sub (lost_nice (A := A) hbest t).int floor_nice.int

lemma news_mem [IsFiniteMeasure Q] {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) (hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B) (H : List ((I × Bool) × O)) (i : I) :
    0 ≤ news A Q β best H i ∧ news A Q β best H i ≤ best i (own i H) := priceOf_mem h0 h1 hB (hbest i) (owe_plans h0 h1 hB (hbest i)) _

/-- What a price has ruled out, counted in the worlds that fit everything seen. -/
lemma told_hope [IsFiniteMeasure Q] {β : ℝ} (h0 : 0 < β) (h1 : β < 1) (hB : 0 ≤ B) (j : I) (hS : Course (A j) (best j) (T j) (L j)) (H : List ((I × Bool) × O)) :
    ∫ ω in fit A H, max 0 (news A Q β best H j - Grain.low (A j) (best j) (T j) (ω j)) ∂Q ≤ Q.real (fit A H) * (L j * (1 - β) / β ^ T j) := by
  by_cases hz : Q (fit A H) = 0
  · rw [setIntegral_measure_zero _ hz, measureReal_def, hz, ENNReal.toReal_zero, zero_mul]
  have := ProbabilityTheory.cond_isProbabilityMeasure (μ := Q) hz
  set S := under (A j) (told A Q H j) (told_prob H j) with hSd
  have hS' : Course S (best j) (T j) (L j) := hS.under _ _
  have hp : 0 ≤ news A Q β best H j := (priceOf_mem h0.le h1 hB hS'.mem (owe_plans (A := S) h0.le h1 hB hS'.mem) _).1
  have h2 := hope_le hS' h0 h1 hB hp (h := own j H) le_rfl
  have nf := low_nice hS hp
  have hlaw : S.law = (ProbabilityTheory.cond Q (fit A H)).map (Function.eval j) := ite_eq_right hz
  have hsub : fit A H ⊆ Function.eval j ⁻¹' (A j).at_ (own j H) := fun ω hω => hω j (Set.mem_univ j)
  have hL : 0 ≤ L j * (1 - β) / β ^ T j := by
    have : 0 ≤ L j := by
      have := (A j).prob; obtain ⟨e⟩ := nonempty_of_isProbabilityMeasure (A j).law
      exact (sum_nonneg fun k _ => (A j).loss_nonneg k e).trans (hS.cost e)
    exact div_nonneg (mul_nonneg this (by linarith)) (by positivity)
  simp only [Grain.low, hSd, under_shown, under_at] at h2
  rw [← hSd, hlaw] at h2
  change ∫ e in (A j).at_ (own j H), max 0 (news A Q β best H j - Grain.low (A j) (best j) (T j) e) ∂_ ≤ _ at h2
  have h3 := h2.trans (mul_le_of_le_one_left hL measureReal_le_one)
  rw [setIntegral_map (Skill.at_meas _) nf.1.aestronglyMeasurable (measurable_pi_apply j).aemeasurable, ProbabilityTheory.cond, Measure.restrict_smul, Measure.restrict_restrict ((measurable_pi_apply j) (Skill.at_meas _)),
    Set.inter_eq_right.2 hsub, integral_smul_measure, smul_eq_mul, ENNReal.toReal_inv] at h3
  have h4 : 0 < Q.real (fit A H) := ENNReal.toReal_pos hz (measure_ne_top _ _)
  rw [← measureReal_def, inv_mul_le_iff₀ h4] at h3; exact h3

lemma over_history [IsFiniteMeasure Q] {σ : List ((I × Bool) × O) → I × Bool} (t : ℕ) {D : (∀ i, E i) → ℝ} (hD : Nice D)
    (h : ∀ ω0, 0 ≤ ∫ ω in fit A (hist (sees A) σ ω0 t), D ω ∂Q) : 0 ≤ ∫ ω, D ω ∂Q := by
  let _ : MeasurableSpace (List ((I × Bool) × O)) := ⊤
  have hm : ∀ H, MeasurableSet {ω | hist (sees A) σ ω t = H} := fun H => Price.hist_meas (A := A) (σ := σ) t (measurableSet_singleton H)
  have h1 : (⋃ H, {ω | hist (sees A) σ ω t = H}) = Set.univ := by ext ω; simp
  rw [← setIntegral_univ, ← h1, integral_iUnion hm (fun H H' hne => Set.disjoint_left.2 fun ω h2 h3 => hne (h2.symm.trans h3)) hD.int.integrableOn]
  refine tsum_nonneg fun H => ?_
  by_cases h2 : ∃ ω0, hist (sees A) σ ω0 t = H
  · obtain ⟨ω0, rfl⟩ := h2; rw [cell]; exact h ω0
  · rw [show {ω | hist (sees A) σ ω t = H} = ∅ by ext ω; simpa using fun h3 => h2 ⟨ω, h3⟩]; simp

lemma news_hope [IsProbabilityMeasure Q] {β : ℝ} (h0 : 0 < β) (h1 : β < 1) (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) (j : I) (σ : List ((I × Bool) × O) → I × Bool) (t : ℕ) :
    Nice (fun ω => max 0 (news A Q β best (hist (sees A) σ ω t) j - Grain.low (A j) (best j) (T j) (ω j))) ∧
    ∫ ω, max 0 (news A Q β best (hist (sees A) σ ω t) j - Grain.low (A j) (best j) (T j) (ω j)) ∂Q ≤ L j * (1 - β) / β ^ T j := by
  have hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B := fun i => (hS i).mem
  have hp := news_mem (A := A) (Q := Q) h0.le h1 hB hbest
  have nF : Nice (fun ω => max 0 (news A Q β best (hist (sees A) σ ω t) j - Grain.low (A j) (best j) (T j) (ω j))) := by
    refine Price.hist_nice (A := A) (σ := σ) (F := fun H ω => max 0 (news A Q β best H j - Grain.low (A j) (best j) (T j) (ω j))) (C := B) t (fun H => ((low_nice (hS j) (hp _ _).1).1).comp (measurable_pi_apply j)) fun H ω => ?_
    rw [abs_of_nonneg (le_max_left _ _)]; exact max_le hB (by linarith [(Grain.low_mem (hS j) (ω j)).1, (hp H j).2, (hbest j (own j H)).2])
  refine ⟨nF, ?_⟩
  have key : 0 ≤ ∫ ω, (L j * (1 - β) / β ^ T j - max 0 (news A Q β best (hist (sees A) σ ω t) j - Grain.low (A j) (best j) (T j) (ω j))) ∂Q := by
    refine over_history (A := A) (σ := σ) t ((Nice.const _).sub nF) fun ω0 => ?_
    set H := hist (sees A) σ ω0 t with hH
    have nf : Nice fun ω : ∀ i, E i => max 0 (news A Q β best H j - Grain.low (A j) (best j) (T j) (ω j)) :=
      ⟨((low_nice (hS j) (hp _ _).1).1).comp (measurable_pi_apply j), (low_nice (hS j) (hp _ _).1).2.imp fun C h ω => h _⟩
    rw [setIntegral_congr_fun (fit_meas H) (g := fun ω => L j * (1 - β) / β ^ T j - max 0 (news A Q β best H j - Grain.low (A j) (best j) (T j) (ω j))) fun ω hω => by
      have h2 : hist (sees A) σ ω t = H := by
        have : ω ∈ {ω | hist (sees A) σ ω t = hist (sees A) σ ω0 t} := by rw [cell]; exact hω
        exact this
      dsimp only; rw [h2]]
    rw [integral_sub (Nice.const _).int.integrableOn nf.int.integrableOn, setIntegral_const, smul_eq_mul]
    exact sub_nonneg.2 (told_hope h0 h1 hB j (hS j) H)
  rw [integral_sub (Nice.const _).int nF.int, integral_const, probReal_univ, one_smul] at key
  linarith

/-- **Least price when skills tell about each other.** Skills show progress of any kind, their best states are saved, and skill `i` has shown its best after `T i` practices, which lose at most `L i` in all. The belief `Q` is any law of all skills together: what is seen on one may move the price of every other.
If `Q` keeps the part `w` of the true law `μ`, least price loses at most `(∑ i, L i) (1 + e / w)` in the true world, against the best practice there is in every episode. `w` is paid once: it is a weight of the whole world. Nor need skills be independent in truth. -/
theorem together [IsProbabilityMeasure Q] [IsProbabilityMeasure μ] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {w : ℝ} (hw : 0 < w) (hg : ENNReal.ofReal w • μ ≤ Q) {N : ℕ} (hN : 0 < N) (hT : ∀ i, T i ≤ N)
    {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A Q (N / (N + 1)) best) r) : behind A best μ r N ≤ (∑ i, L i) * (1 + Real.exp 1 / w) := by
  have : Nonempty I := ⟨(r []).1⟩
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  obtain ⟨-, h1, hb⟩ := life_discount hN
  have h0 : (0 : ℝ) < N / (N + 1) := by positivity
  have hβ : 1 - (N : ℝ) / (N + 1) = 1 / (N + 1) := by field_simp; ring
  have hβi : (1 : ℝ) / (N / (N + 1)) = 1 + 1 / N := by field_simp
  set β : ℝ := N / (N + 1) with hβd
  have hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B := fun i => (hS i).mem
  set G := news A Q β best with hG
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
  set D : I → (∀ i, E i) → ℕ → ℝ := fun j ω t => max 0 (G (hist (sees A) r ω t) j - Grain.low (A j) (best j) (T j) (ω j)) with hD
  have each : ∀ ω t, lost A best r ω t - floor A ω ≤ P ω t + ∑ j, D j ω t := fun ω t => by
    have hsum : 0 ≤ ∑ j, D j ω t := sum_nonneg fun j _ => le_max_left _ _
    have hfl : 0 ≤ floor A ω := le_ciInf fun p => (A p.1).loss_nonneg _ _
    by_cases h2 : (r (hist (sees A) r ω t)).2 = true
    · simp only [hP, h2, ite_true]; linarith
    · have h3 := hr.live (hist (sees A) r ω t) (by simpa using h2)
      have h4 : lost A best r ω t = G (hist (sees A) r ω t) (r (hist (sees A) r ω t)).1 := by rw [h3, lost, cost, ite_eq_right h2]
      have h5 : lost A best r ω t - ∑ j, D j ω t ≤ floor A ω := le_ciInf fun p => by
        have h6 : D p.1 ω t ≤ ∑ j, D j ω t := single_le_sum (f := fun j => D j ω t) (fun j _ => le_max_left _ _) (mem_univ p.1)
        have h7 := hr.least (hist (sees A) r ω t) p.1
        have h8 : G (hist (sees A) r ω t) p.1 - Grain.low (A p.1) (best p.1) (T p.1) (ω p.1) ≤ D p.1 ω t := le_max_right _ _
        have h9 : Grain.low (A p.1) (best p.1) (T p.1) (ω p.1) ≤ loses A p.1 p.2 ω := low_le (hS p.1) p.2 (ω p.1)
        rw [h4]; linarith
      have h6 : P ω t = 0 := by simp only [hP]; rw [ite_eq_right h2]
      rw [h6]; linarith
  have nD : ∀ j t, Nice (D j · t) := fun j t => (news_hope (Q := Q) h0 h1 hB hS j r t).1
  have hope : ∀ j t, ∫ ω, D j ω t ∂μ ≤ L j * (1 - β) / β ^ T j / w := fun j t => by
    rw [le_div_iff₀ hw, mul_comm]
    refine le_trans ?_ (news_hope (Q := Q) h0 h1 hB hS j r t).2
    have h5 : ∫ ω, D j ω t ∂(ENNReal.ofReal w • μ) = w * ∫ ω, D j ω t ∂μ := by rw [integral_smul_measure, ENNReal.toReal_ofReal hw.le, smul_eq_mul]
    rw [← h5]
    exact integral_mono_measure hg (ae_of_all _ fun ω => le_max_left _ _) (nD j t).int
  have hsize : ∀ j, N * (L j * (1 - β) / β ^ T j / w) ≤ L j * (Real.exp 1 / w) := fun j => by
    have hLj : 0 ≤ L j := by
      have := (A j).prob; obtain ⟨e⟩ := nonempty_of_isProbabilityMeasure (A j).law
      exact (sum_nonneg fun k _ => (A j).loss_nonneg k e).trans ((hS j).cost e)
    have h2 : 1 / β ^ T j ≤ Real.exp 1 := by
      rw [← one_div_pow, hβi]
      calc (1 + 1 / (N : ℝ)) ^ T j ≤ (1 + 1 / (N : ℝ)) ^ N := pow_le_pow_right₀ (by linarith [one_div_pos.2 hN']) (hT j)
        _ ≤ Real.exp (1 / N) ^ N := pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp (1 / (N : ℝ))]) _
        _ = Real.exp 1 := by rw [← Real.exp_natCast_mul]; congr 1; field_simp
    have h3 : N * (1 - β) ≤ 1 := by rw [hβ, mul_one_div, div_le_one (by positivity)]; linarith
    have h4 : 0 ≤ 1 / β ^ T j := by positivity
    have h5 : N * (1 - β) * (1 / β ^ T j) ≤ 1 * Real.exp 1 := mul_le_mul h3 h2 h4 zero_le_one
    calc N * (L j * (1 - β) / β ^ T j / w) = N * (1 - β) * (1 / β ^ T j) * (L j / w) := by ring
      _ ≤ 1 * Real.exp 1 * (L j / w) := mul_le_mul_of_nonneg_right h5 (div_nonneg hLj hw.le)
      _ = _ := by ring
  have step : ∀ t, ∫ ω, (lost A best r ω t - floor A ω) ∂μ ≤ ∫ ω, P ω t ∂μ + ∑ j, L j * (1 - β) / β ^ T j / w := fun t => by
    refine (integral_mono ((lost_nice (A := A) hbest t).sub floor_nice).int ((nP t).add (Nice.sum fun j _ => nD j t)).int (each · t)).trans ?_
    rw [integral_add (nP t).int (Nice.sum fun j _ => nD j t).int, integral_finsetSum _ fun j _ => (nD j t).int]
    exact add_le_add le_rfl (sum_le_sum fun j _ => hope j t)
  refine (sum_le_sum fun t _ => step t).trans ?_
  rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, ← integral_finsetSum _ fun t _ => (nP t).int, mul_sum]
  have h2 := integral_mono (μ := μ) (Nice.sum fun t _ => nP t).int (Nice.const (∑ i, L i)).int fun ω => paid_le ω N
  rw [integral_const, probReal_univ, one_smul] at h2
  refine (add_le_add h2 (sum_le_sum fun j _ => hsize j)).trans (le_of_eq ?_)
  rw [← sum_mul]; ring

end Joint

/-! ### Shares that are learned within the life -/

section Share

/-- The chance of the kinds `b` if each skill is of the first kind with chance `x`, on its own. -/
def lots {I : Type*} [Fintype I] (x : ℝ) (b : I → Bool) : ℝ := ∏ i, if b i then x else 1 - x

/-- The same if the share `x` is not known and uniform beforehand. -/
noncomputable def evens {I : Type*} [Fintype I] (b : I → Bool) : ℝ := ∫ x in (0 : ℝ)..1, lots x b

variable {I : Type*} [Fintype I]

lemma lots_eq (x : ℝ) (b : I → Bool) : lots x b = x ^ #{i | b i = true} * (1 - x) ^ (Fintype.card I - #{i | b i = true}) := by
  rw [lots, prod_ite, prod_const, prod_const, ← card_univ, ← card_filter_add_card_filter_not (s := univ) (fun i => b i = true), Nat.add_sub_cancel_left]

lemma lots_nonneg {x : ℝ} (hx : 0 ≤ x ∧ x ≤ 1) (b : I → Bool) : 0 ≤ lots x b := prod_nonneg fun i _ => by split_ifs; exacts [hx.1, sub_nonneg.2 hx.2]

lemma lots_cont (b : I → Bool) : Continuous fun x : ℝ => lots x b := by
  simp_rw [lots_eq]; fun_prop

lemma evens_nonneg (b : I → Bool) : 0 ≤ evens b := intervalIntegral.integral_nonneg zero_le_one fun x hx => lots_nonneg ⟨hx.1, hx.2⟩ b

/-- `∫ x ^ s (1 - x) ^ f`, by parts. -/
lemma urn (s f : ℕ) : ((s + f).choose s : ℝ) * ((s + f + 1 : ℕ) * ∫ x in (0 : ℝ)..1, x ^ s * (1 - x) ^ f) = 1 := by
  induction f generalizing s with
  | zero =>
    simp only [Nat.add_zero, Nat.choose_self, pow_zero, mul_one, integral_pow]
    push_cast; field_simp; simp
  | succ f ih =>
    have hd : ∀ x ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt (fun x : ℝ => x ^ (s + 1) * (1 - x) ^ (f + 1)) ((s + 1) * (x ^ s * (1 - x) ^ (f + 1)) - (f + 1) * (x ^ (s + 1) * (1 - x) ^ f)) x := fun x _ => by
      have h1 := (hasDerivAt_pow (s + 1) x).mul (((hasDerivAt_id x).const_sub 1).pow (f + 1))
      refine h1.congr_deriv ?_
      simp only [Nat.add_sub_cancel, id, Pi.pow_apply]; push_cast; ring
    have hi : ∀ m n : ℕ, IntervalIntegrable (fun x : ℝ => x ^ m * (1 - x) ^ n) volume 0 1 := fun m n => (by fun_prop : Continuous fun x : ℝ => x ^ m * (1 - x) ^ n).intervalIntegrable _ _
    have h2 := intervalIntegral.integral_eq_sub_of_hasDerivAt hd (((hi s (f + 1)).const_mul _).sub ((hi (s + 1) f).const_mul _))
    rw [intervalIntegral.integral_sub ((hi s (f + 1)).const_mul _) ((hi (s + 1) f).const_mul _), intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul] at h2
    simp only [sub_self, zero_pow (Nat.succ_ne_zero _), mul_zero, zero_mul] at h2
    have h3 := ih (s + 1)
    have h4 : ((s + (f + 1)).choose s : ℝ) * (f + 1) = (s + 1 + f).choose (s + 1) * (s + 1) := by
      have := Nat.choose_succ_right_eq (s + (f + 1)) s
      rw [show s + (f + 1) - s = f + 1 by omega] at this
      rw [show s + 1 + f = s + (f + 1) by omega]; exact_mod_cast this.symm
    rw [show s + 1 + f + 1 = s + (f + 1) + 1 by omega] at h3
    have hf : (0 : ℝ) < f + 1 := by positivity
    set J := ∫ x in (0 : ℝ)..1, x ^ s * (1 - x) ^ (f + 1)
    set J' := ∫ x in (0 : ℝ)..1, x ^ (s + 1) * (1 - x) ^ f
    refine mul_left_cancel₀ hf.ne' ?_
    calc ((f : ℝ) + 1) * (((s + (f + 1)).choose s : ℝ) * ((s + (f + 1) + 1 : ℕ) * J)) = ((s + (f + 1)).choose s * (f + 1)) * ((s + (f + 1) + 1 : ℕ) * J) := by ring
      _ = (s + 1 + f).choose (s + 1) * ((s + (f + 1) + 1 : ℕ) * ((s + 1) * J)) := by rw [h4]; ring
      _ = (f + 1) * ((s + 1 + f).choose (s + 1) * ((s + (f + 1) + 1 : ℕ) * J')) := by rw [show (s + 1 : ℝ) * J = (f + 1) * J' by linarith]; ring
      _ = _ := by rw [h3]

/-- **A uniform share keeps one part in `n + 1` of every true share**, for `n` skills. -/
lemma evens_keeps {x : ℝ} (hx : 0 ≤ x ∧ x ≤ 1) (b : I → Bool) : lots x b ≤ (Fintype.card I + 1) * evens b := by
  set s := #{i | b i = true} with hs
  have hsn : s ≤ Fintype.card I := card_le_univ _
  obtain ⟨f, hf⟩ := Nat.exists_eq_add_of_le hsn
  have h1 : evens b = ∫ x in (0 : ℝ)..1, x ^ s * (1 - x) ^ f := by
    unfold evens; simp_rw [lots_eq, ← hs, hf, Nat.add_sub_cancel_left]
  have h2 := urn s f
  rw [← h1] at h2
  have h3 : ((s + f).choose s : ℝ) * (x ^ s * (1 - x) ^ f) ≤ 1 := by
    have h4 := add_pow x (1 - x) (s + f)
    rw [show x + (1 - x) = 1 by ring, one_pow] at h4
    refine le_trans (le_of_eq ?_) ((single_le_sum (f := fun m => x ^ m * (1 - x) ^ (s + f - m) * ((s + f).choose m : ℝ)) (fun m _ => ?_) (mem_range.2 (show s < s + f + 1 by omega))).trans h4.symm.le)
    · rw [Nat.add_sub_cancel_left]; ring
    · have := hx.1; have := sub_nonneg.2 hx.2; positivity
  have hc : (0 : ℝ) < (s + f).choose s := by exact_mod_cast Nat.choose_pos (by omega)
  rw [lots_eq, ← hs, hf, Nat.add_sub_cancel_left]
  refine le_of_mul_le_mul_left ?_ hc
  refine h3.trans (le_of_eq ?_)
  push_cast at h2 ⊢; linarith

/-- The chance that the skills in `D` are all of the second kind. -/
lemma lots_none (x : ℝ) (D : Finset I) : ∑ b : I → Bool, (if ∀ i ∈ D, b i = false then lots x b else 0) = (1 - x) ^ #D := by
  have h1 := Finset.prod_univ_sum (fun i : I => if i ∈ D then ({false} : Finset Bool) else univ) fun _ o => if o then x else 1 - x
  rw [← sum_filter]
  have h2 : (univ.filter fun b : I → Bool => ∀ i ∈ D, b i = false) = Fintype.piFinset fun i : I => if i ∈ D then ({false} : Finset Bool) else univ := by
    ext b; simp only [mem_filter, mem_univ, true_and, Fintype.mem_piFinset]
    exact forall_congr' fun i => by by_cases hi : i ∈ D <;> simp [hi]
  rw [h2]
  refine (h1.symm.trans ?_)
  have h3 : ∀ i : I, (∑ o ∈ if i ∈ D then ({false} : Finset Bool) else univ, if o then x else 1 - x) = if i ∈ D then 1 - x else 1 := fun i => by
    split_ifs <;> simp
  rw [prod_congr rfl fun i _ => h3 i, prod_ite, prod_const, prod_const_one, mul_one, filter_mem_eq_inter, univ_inter]

lemma evens_none (D : Finset I) : ∑ b : I → Bool, (if ∀ i ∈ D, b i = false then evens b else 0) = 1 / (#D + 1) := by
  have h1 : ∀ b : I → Bool, (if ∀ i ∈ D, b i = false then evens b else 0) = ∫ x in (0 : ℝ)..1, if ∀ i ∈ D, b i = false then lots x b else 0 := fun b => by
    split_ifs; exacts [rfl, by simp]
  rw [sum_congr rfl fun b _ => h1 b, ← intervalIntegral.integral_finsetSum fun b _ => ?_]
  · simp_rw [lots_none]
    rw [intervalIntegral.integral_comp_sub_left (fun x => x ^ #D) 1]; simp
  · split_ifs; exacts [(lots_cont b).intervalIntegrable _ _, continuous_const.intervalIntegrable _ _]

/-- Kinds drawn with the weights `m`, then each skill's course by the law of its kind. -/
noncomputable def drawn {κ : Type*} [Fintype κ] {E : I → Type*} [∀ i, MeasurableSpace (E i)] (m : (I → κ) → ℝ) (ν : ∀ i, κ → Measure (E i)) : Measure (∀ i, E i) :=
  ∑ b, ENNReal.ofReal (m b) • Measure.pi fun i => ν i (b i)

variable {κ : Type*} [Fintype κ] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {ν : ∀ i, κ → Measure (E i)}

lemma drawn_prob (hν : ∀ i k, IsProbabilityMeasure (ν i k)) {m : (I → κ) → ℝ} (h0 : ∀ b, 0 ≤ m b) (h1 : ∑ b, m b = 1) : IsProbabilityMeasure (drawn m ν) := ⟨by
  rw [drawn, _root_.sum_apply]
  simp only [_root_.smul_apply, measure_univ, smul_eq_mul, mul_one]
  rw [← ENNReal.ofReal_sum_of_nonneg fun b _ => h0 b, h1, ENNReal.ofReal_one]⟩

lemma drawn_keeps {m m' : (I → κ) → ℝ} {w : ℝ} (hw : 0 ≤ w) (h : ∀ b, w * m b ≤ m' b) : ENNReal.ofReal w • drawn m ν ≤ drawn m' ν := by
  rw [drawn, smul_sum]
  refine sum_le_sum fun b _ => ?_
  rw [smul_smul, ← ENNReal.ofReal_mul hw]
  refine Measure.le_iff.2 fun s _ => ?_
  rw [_root_.smul_apply, _root_.smul_apply]; exact mul_le_mul_left (ENNReal.ofReal_le_ofReal (h b)) _

lemma lots_one (x : ℝ) : ∑ b : I → Bool, lots x b = 1 := by simpa using lots_none (I := I) x ∅
lemma evens_one : ∑ b : I → Bool, evens b = 1 := by simpa using evens_none (I := I) ∅

variable {O : Type*} [Nonempty O] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}

/-- The two shares: `a` of the skills are live, and `b` of those pay. The second lot is drawn for every skill; it shows only in a live one. -/
def pairs (f g : (I → Bool) → ℝ) (k : I → Bool × Bool) : ℝ := f (fun i => (k i).1) * g fun i => (k i).2

lemma pairs_one {f g : (I → Bool) → ℝ} (hf : ∑ b, f b = 1) (hg : ∑ b, g b = 1) : ∑ k, pairs f g k = 1 := by
  rw [← Equiv.sum_comp (Equiv.arrowProdEquivProdArrow I (fun _ => Bool) fun _ => Bool).symm, Fintype.sum_prod_type]
  change ∑ x, ∑ y, f x * g y = 1
  simp_rw [← mul_sum, hg, mul_one, hf]

instance evens_prob {ν : ∀ i, Bool → Measure (E i)} [hν : ∀ i k, IsProbabilityMeasure (ν i k)] : IsProbabilityMeasure (drawn evens ν) := drawn_prob hν evens_nonneg evens_one

instance pairs_prob {ν : ∀ i, Bool × Bool → Measure (E i)} [hν : ∀ i k, IsProbabilityMeasure (ν i k)] : IsProbabilityMeasure (drawn (pairs evens evens) ν) :=
  drawn_prob hν (fun k => mul_nonneg (evens_nonneg _) (evens_nonneg _)) (pairs_one evens_one evens_one)

/-- **A share that is learned within the life costs at most a factor `n + 1`, paid once.** Skills are of two kinds, with any laws and any visible progress. The true share is `a`; the belief takes it as uniform, and prices each skill by what all of them have shown. -/
theorem one_share {ν : ∀ i, Bool → Measure (E i)} [hν : ∀ i k, IsProbabilityMeasure (ν i k)] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {N : ℕ} (hN : 0 < N) (hT : ∀ i, T i ≤ N) {a : ℝ} (ha : 0 ≤ a ∧ a ≤ 1)
    {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A (drawn evens ν) (N / (N + 1)) best) r) :
    behind A best (drawn (lots a) ν) r N ≤ (∑ i, L i) * (1 + Real.exp 1 * (Fintype.card I + 1)) := by
  have := drawn_prob hν (lots_nonneg ha) (lots_one a)
  have hn : (0 : ℝ) < Fintype.card I + 1 := by positivity
  have h1 := together (μ := drawn (lots a) ν) hB hS (w := 1 / (Fintype.card I + 1)) (by positivity) (drawn_keeps (by positivity) fun b => by
    rw [one_div, inv_mul_le_iff₀ hn]; exact evens_keeps ha b) hN hT hr
  rwa [div_div_eq_mul_div, div_one] at h1

/-- The same for the two shares, live skills and those among them that pay. -/
theorem two_shares {ν : ∀ i, Bool × Bool → Measure (E i)} [hν : ∀ i k, IsProbabilityMeasure (ν i k)] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {N : ℕ} (hN : 0 < N) (hT : ∀ i, T i ≤ N) {a b : ℝ} (ha : 0 ≤ a ∧ a ≤ 1) (hb : 0 ≤ b ∧ b ≤ 1)
    {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A (drawn (pairs evens evens) ν) (N / (N + 1)) best) r) :
    behind A best (drawn (pairs (lots a) (lots b)) ν) r N ≤ (∑ i, L i) * (1 + Real.exp 1 * (Fintype.card I + 1) ^ 2) := by
  have := drawn_prob (m := pairs (lots a) (lots b)) hν (fun k => mul_nonneg (lots_nonneg ha _) (lots_nonneg hb _)) (pairs_one (lots_one a) (lots_one b))
  have hn : (0 : ℝ) < Fintype.card I + 1 := by positivity
  have h1 := together (μ := drawn (pairs (lots a) (lots b)) ν) hB hS (w := 1 / (Fintype.card I + 1) ^ 2) (by positivity) (drawn_keeps (by positivity) fun k => by
    rw [one_div, inv_mul_le_iff₀ (by positivity)]
    refine (mul_le_mul (evens_keeps ha _) (evens_keeps hb _) (lots_nonneg hb _) (mul_nonneg hn.le (evens_nonneg _))).trans (le_of_eq ?_)
    unfold pairs; ring) hN hT hr
  rwa [div_div_eq_mul_div, div_one] at h1

end Share

/-! ### When it goes on, and when it gives up -/

section Silent
variable {K : ℕ} {a : ℝ}

/-- A steady skill that loses `a`, and `K` skills that lose 1 and show nothing until they come good after `M` practices, if they are good. Which are good is the world. (The law written here is not used: the belief is a law of all of them.) -/
noncomputable abbrev silent (ha : 0 ≤ a ∧ a ≤ 1) (M : Option (Fin K) → ℕ) : Option (Fin K) → Skill Bool Bool 1 := Grain.gamble ha (q := fun _ => 1) (fun _ => ⟨zero_le_one, le_rfl⟩) M

/-- The worlds in which the skills in `D` are duds. -/
def duds (D : Finset (Fin K)) : Set (Option (Fin K) → Bool) := {ω | ∀ i ∈ D, ω (some i) = false}

/-- After `k` duds and no good skill, the next one is good with chance `p k`. -/
def Next (Q : Measure (Option (Fin K) → Bool)) (p : ℕ → ℝ) : Prop :=
  ∀ (D : Finset (Fin K)) (j : Fin K), j ∉ D → 0 < Q.real (duds D) ∧ Q.real (duds D ∩ {ω | ω (some j) = true}) = p #D * Q.real (duds D)

/-- The skills that turned out duds. -/
noncomputable def out (M : Option (Fin K) → ℕ) (H : List ((Option (Fin K) × Bool) × Bool)) : Finset (Fin K) := univ.filter fun j => M (some j) < (own (some j) H).length

variable (ha : 0 ≤ a ∧ a ≤ 1) (M : Option (Fin K) → ℕ) {Q : Measure (Option (Fin K) → Bool)} [IsProbabilityMeasure Q] {p : ℕ → ℝ} {H : List ((Option (Fin K) × Bool) × Bool)}

lemma silent_fit (hH : ∀ i, true ∉ own i H) : fit (silent ha M) H = duds (out M H) := by
  ext ω
  simp only [fit, duds, out, Set.mem_univ_pi, Set.mem_ofPred_eq, mem_filter, mem_univ, true_and]
  constructor
  · intro h j hj
    have := h (some j)
    rw [at_silent ha _ M j _ (hH _)] at this
    by_contra h2
    have := this (by simpa using h2); omega
  · intro h i
    rcases i with _ | j
    · have : ∀ g : List Bool, true ∉ g → ω none ∈ (silent ha M none).at_ g := fun g hg => by
        induction g with
        | nil => exact Set.mem_univ _
        | cons o g ih =>
          obtain rfl : o = false := by cases o; rfl; simp at hg
          exact ⟨ih (by simpa using hg), by simp [comes, start]⟩
      exact this _ (hH none)
    · rw [at_silent ha _ M j _ (hH _)]
      intro h2
      by_contra h3
      rw [h j (not_le.1 h3)] at h2; simp at h2

lemma is_coin (ν : Measure Bool) [IsProbabilityMeasure ν] : ν = coin (ν.real {true}) := by
  have h1 : 0 ≤ ν.real {true} ∧ ν.real {true} ≤ 1 := ⟨measureReal_nonneg, measureReal_le_one⟩
  have := coin_prob h1
  have h3 : ν.real {false} = 1 - ν.real {true} := by
    have := measureReal_compl (μ := ν) (measurableSet_singleton true)
    rwa [show ({true}ᶜ : Set Bool) = {false} by ext x; cases x <;> simp, probReal_univ] at this
  refine Measure.ext_of_singleton fun o => ?_
  rw [← measureReal_eq_measureReal_iff]
  cases o
  · rw [h3, (coin_real h1).2]
  · rw [(coin_real h1).1]

/-- Every price is one of a skill on its own, with some chance. -/
lemma news_coin (β : ℝ) (i : Option (Fin K)) : ∃ q : ℝ, ∃ hq : ∀ _ : Option (Fin K), 0 ≤ q ∧ q ≤ 1, q = (told (silent ha M) Q H i).real {true} ∧
    news (silent ha M) Q β (saves (toll a)) H i = keptPrice (Grain.gamble ha hq M i) β (saves (toll a) i) (own i H) := by
  have := told_prob (A := silent ha M) (Q := Q) H i
  refine ⟨_, fun _ => ⟨measureReal_nonneg, measureReal_le_one⟩, rfl, ?_⟩
  have go : ∀ (ν ν' : Measure Bool) (h : IsProbabilityMeasure ν) (h' : IsProbabilityMeasure ν'), ν = ν' → keptPrice (under (silent ha M i) ν h) β (saves (toll a) i) (own i H) = keptPrice (under (silent ha M i) ν' h') β (saves (toll a) i) (own i H) := fun ν ν' h h' e => by subst e; rfl
  exact go _ _ _ (coin_prob ⟨measureReal_nonneg, measureReal_le_one⟩) (is_coin _)

/-- A skill that is not done is priced by what the duds so far leave of its chance. -/
lemma news_next (hQ : Next Q p) (hH : ∀ i, true ∉ own i H) {j : Fin K} (hj : j ∉ out M H) (β : ℝ) : ∃ hq : ∀ _ : Option (Fin K), 0 ≤ p #(out M H) ∧ p #(out M H) ≤ 1,
    news (silent ha M) Q β (saves (toll a)) H (some j) = keptPrice (Grain.gamble ha hq M (some j)) β (saves (toll a) (some j)) (own (some j) H) := by
  obtain ⟨q, hq, h1, h2⟩ := news_coin ha M (Q := Q) (H := H) β (some j)
  obtain ⟨h3, h4⟩ := hQ _ j hj
  have hz : Q (fit (silent ha M) H) ≠ 0 := by rw [silent_fit ha M hH]; exact (ENNReal.toReal_pos_iff.1 h3).1.ne'
  have h5 : (told (silent ha M) Q H (some j)).real {true} = p #(out M H) := by
    rw [told, ite_eq_right hz, measureReal_def, Measure.map_apply (measurable_pi_apply _) (measurableSet_singleton _), ProbabilityTheory.cond_apply (fit_meas H), ENNReal.toReal_mul, ENNReal.toReal_inv, silent_fit ha M hH]
    change (Q.real (duds (out M H)))⁻¹ * Q.real (duds (out M H) ∩ {ω | ω (some j) = true}) = _
    rw [h4]; field_simp
  rw [h5] at h1; subst h1
  exact ⟨hq, h2⟩

variable {N : ℕ} (hN : 0 < N) {r : List ((Option (Fin K) × Bool) × Bool) → Option (Fin K) × Bool} (hr : Keeps (saves (toll a)) (news (silent ha M) Q (N / (N + 1)) (saves (toll a))) r)
include hN

lemma news_steady (hH : ∀ i, true ∉ own i H) : a ≤ news (silent ha M) Q (N / (N + 1)) (saves (toll a)) H none := by
  obtain ⟨h0, h1, -⟩ := life_discount hN
  obtain ⟨q, hq, -, h2⟩ := news_coin ha M (Q := Q) (H := H) (N / (N + 1)) none
  rw [h2]; exact steady_price h0 h1 ha hq M _ (hH none)

/-- An unfinished skill is worth it while `p k` is above the threshold of `cliff`. -/
lemma news_worth (hQ : Next Q p) (hH : ∀ i, true ∉ own i H) {j : Fin K} (hj : j ∉ out M H) (h : Real.exp 1 * (M (some j) + 1) ≤ p #(out M H) * a * N) :
    news (silent ha M) Q (N / (N + 1)) (saves (toll a)) H (some j) < a := by
  obtain ⟨hq, h2⟩ := news_next ha M hQ hH hj (N / (N + 1))
  rw [h2]
  have hl : (own (some j) H).length ≤ M (some j) := by simpa [out] using hj
  have h3 := Grain.worth hN ha hq M (w := 1) ⟨one_pos, le_rfl⟩ j (by simpa using h) (hH _) hl
  have e : ∀ (q q' : Option (Fin K) → ℝ) (hq : ∀ i, 0 ≤ q i ∧ q i ≤ 1) (hq' : ∀ i, 0 ≤ q' i ∧ q' i ≤ 1), q = q' → keptPrice (Grain.gamble ha hq M (some j)) (N / (N + 1)) (saves (toll a) (some j)) (own (some j) H) = keptPrice (Grain.gamble ha hq' M (some j)) (N / (N + 1)) (saves (toll a) (some j)) (own (some j) H) := fun q q' _ _ h => by subst h; rfl
  rwa [e _ _ _ hq (funext fun _ => one_mul _)] at h3

/-- And not worth it below. -/
lemma news_dear (hQ : Next Q p) (hH : ∀ i, true ∉ own i H) {j : Fin K} (hM : M (some j) ≤ N) (hj : own (some j) H = []) (h : Real.exp 1 * (p #(out M H) * (1 + a * N)) < (1 - a) * (M (some j) + 1)) :
    a < news (silent ha M) Q (N / (N + 1)) (saves (toll a)) H (some j) := by
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  obtain ⟨hq, e⟩ := news_next ha M hQ hH (j := j) (by simp [out, hj]) (N / (N + 1))
  have hq1 : ∀ i : Option (Fin K), 0 ≤ 1 * p #(out M H) ∧ 1 * p #(out M H) ≤ 1 := by simpa using hq
  obtain ⟨R, W, ⟨hR, hW⟩, h2, h3, -, h5⟩ := price_build hN ha hq M j (h := []) (by simp) (Nat.zero_le _)
  have e2 : ∀ (q q' : Option (Fin K) → ℝ) (hq : ∀ i, 0 ≤ q i ∧ q i ≤ 1) (hq' : ∀ i, 0 ≤ q' i ∧ q' i ≤ 1), q = q' → keptPrice (Grain.gamble ha hq M (some j)) (N / (N + 1)) (saves (toll a) (some j)) [] = keptPrice (Grain.gamble ha hq' M (some j)) (N / (N + 1)) (saves (toll a) (some j)) [] := fun q q' _ _ h => by subst h; rfl
  rw [e, hj, ← e2 _ _ hq1 hq (funext fun _ => one_mul _), (h5 1 hq1).2.2, one_mul, lt_div_iff₀ (by linarith [mul_nonneg hN'.le h3])]
  have h6 : (M (some j) + 1) * ((N : ℝ) / (N + 1)) ^ N ≤ R := by
    rw [hR, geo, List.length_nil, Nat.sub_zero]
    refine le_trans (le_of_eq ?_) (sum_le_sum fun t ht => pow_le_pow_of_le_one h0 h1.le (show t ≤ N by have := mem_range.1 ht; omega))
    rw [sum_const, card_range, nsmul_eq_mul]; push_cast; rfl
  have h8 : W * (1 + a * N) ≤ p #(out M H) * (1 + a * N) := mul_le_mul_of_nonneg_right hW (by linarith [mul_nonneg ha.1 hN'.le])
  have h9 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (life_pow hN) (by positivity : (0 : ℝ) ≤ M (some j) + 1)) (sub_nonneg.2 ha.2)
  have h10 := mul_le_mul_of_nonneg_left h6 (sub_nonneg.2 ha.2)
  have h11 : Real.exp 1 * (p #(out M H) * (1 + a * N)) < Real.exp 1 * ((1 - a) * R) := by
    refine h.trans_le ?_
    have := mul_le_mul_of_nonneg_left h10 (Real.exp_pos 1).le
    linarith
  have h12 := lt_of_mul_lt_mul_left h11 (Real.exp_pos 1).le
  linarith

include hr

/-- What is chosen loses no more than any price, unless a skill is being built. -/
lemma chosen (ω : Option (Fin K) → Bool) (t : ℕ) (hb : ∀ j, r (hist (sees (silent ha M)) r ω t) ≠ (some j, true)) (i : Option (Fin K)) :
    lost (silent ha M) (saves (toll a)) r ω t ≤ news (silent ha M) Q (N / (N + 1)) (saves (toll a)) (hist (sees (silent ha M)) r ω t) i := by
  set H := hist (sees (silent ha M)) r ω t with hH
  refine le_trans ?_ (hr.least H i)
  obtain ⟨m, d, hm⟩ : ∃ m d, r H = (m, d) := ⟨_, _, rfl⟩
  cases d
  · have h2 := hr.live H (by rw [hm])
    rw [h2, lost, ← hH, cost, hm]; simp
  · rcases m with _ | j
    · have h3 : ∀ i, i = none → true ∉ own i H := fun i hi => by rw [hH, own_hist, pre_mem]; rintro ⟨k, -, h2⟩; simp [comes, start, hi] at h2
      obtain ⟨h0, h1, -⟩ := life_discount hN
      obtain ⟨q, hq, -, h2⟩ := news_coin ha M (Q := Q) (H := H) (N / (N + 1)) none
      have h4 : lost (silent ha M) (saves (toll a)) r ω t = a := by rw [lost, ← hH, cost, hm]; simp [comes, start, toll]
      rw [h4, hm, h2]; exact steady_price h0 h1 ha hq M _ (h3 none rfl)
    · exact absurd hm (hb j)

/-- **It goes on as long as the threshold says.** Nothing has come good yet, and `k` skills were duds. If for some skill that is not done `e (M + 1) ≤ p k * a * N`, least price practises one that is not done. -/
theorem goes_on (hQ : Next Q p) (hH : ∀ i, true ∉ own i H) {j : Fin K} (hj : j ∉ out M H) (h : Real.exp 1 * (M (some j) + 1) ≤ p #(out M H) * a * N) :
    ∃ i, i ∉ out M H ∧ r H = (some i, true) := by
  have hb := toll_mem (K := K) ha
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have h2 := (hr.least H (some j)).trans_lt (news_worth ha M hN hQ hH hj h)
  obtain ⟨m, d, hm⟩ : ∃ m d, r H = (m, d) := ⟨_, _, rfl⟩
  rw [hm] at h2
  rcases m with _ | i
  · exact absurd (news_steady ha M hN hH) (not_le.2 h2)
  · have hbest : saves (toll a) (some i) (own (some i) H) = 1 := by rw [saves_silent hb (hH _), toll_some]; split_ifs <;> rfl
    refine ⟨i, fun hi => ?_, ?_⟩
    · obtain ⟨q, hq, -, h3⟩ := news_coin ha M (Q := Q) (H := H) (N / (N + 1)) (some i)
      have := late_price h0 h1 ha hq M i _ (hH _) (by simpa [out] using hi)
      rw [← h3] at this; dsimp only at h2; linarith [ha.2]
    · cases d
      · have := hr.live H (by rw [hm])
        rw [hm] at this; dsimp only at this h2; rw [hbest] at this; linarith [ha.2]
      · exact hm

/-- **And it stops by itself.** Nothing has come good, and every skill was either a dud or not tried yet. If for those `e * p k * (1 + a N) < (1 - a) (M + 1)`, least price stays with the steady skill. -/
theorem gives_up (hQ : Next Q p) (ha1 : a < 1) (hH : ∀ i, true ∉ own i H) (h : ∀ j ∉ out M H, own (some j) H = [] ∧ M (some j) ≤ N ∧ Real.exp 1 * (p #(out M H) * (1 + a * N)) < (1 - a) * (M (some j) + 1)) :
    (r H).1 = none := by
  obtain ⟨h0, h1, -⟩ := life_discount hN
  obtain ⟨m, d, hm⟩ : ∃ m d, r H = (m, d) := ⟨_, _, rfl⟩
  have h2 := hr.least H none
  obtain ⟨q, hq, -, h3⟩ := news_coin ha M (Q := Q) (H := H) (N / (N + 1)) none
  have h4 := h2.trans (h3.le.trans (steady_le h0 h1 ha hq M _))
  rw [hm] at h4 ⊢
  rcases m with _ | i
  · rfl
  · exfalso
    by_cases hi : i ∈ out M H
    · obtain ⟨q, hq, -, h3⟩ := news_coin ha M (Q := Q) (H := H) (N / (N + 1)) (some i)
      have := late_price h0 h1 ha hq M i _ (hH _) (by simpa [out] using hi)
      rw [← h3] at this; dsimp only at h4; linarith
    · obtain ⟨h5, h6, h7⟩ := h i hi
      exact absurd h4 (not_le.2 (news_dear ha M hN hQ hH h6 h5 h7))

/-- **What it costs in any true world `ω`**, not in a mean: each skill is built at most once, and if the last chance does not reach the threshold, no more is lost by giving up than `e C / p`, with `C` the most that building loses. If it does, nothing is. -/
theorem every_world (hQ : Next Q p) {p0 C : ℝ} (hp0 : 0 < p0) (hp : ∀ k < K, p0 ≤ p k) (hC : ∀ j : Fin K, (M (some j) : ℝ) + 1 ≤ C) (ω : Option (Fin K) → Bool) :
    ∑ t ∈ range N, (lost (silent ha M) (saves (toll a)) r ω t - floor (silent ha M) ω) ≤ ∑ j : Fin K, ((M (some j) : ℝ) + 1) + if Real.exp 1 * C ≤ p0 * a * N then 0 else Real.exp 1 * C / p0 := by
  have hb := toll_mem (K := K) ha
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have : Nonempty (Option (Fin K)) := ⟨none⟩
  have hS : Saves (silent ha M) (saves (toll a)) := comes_saves
  set h' : ℕ → List ((Option (Fin K) × Bool) × Bool) := fun t => hist (sees (silent ha M)) r ω t with hh'
  -- how often skills are built
  set P : ℕ → ℝ := fun t => if ∃ j, r (h' t) = (some j, true) then 1 else 0 with hP
  have cap : ∀ t (j : Fin K), (own (some j) (h' t)).length ≤ M (some j) + 1 := fun t j => by
    induction t with
    | zero => exact Nat.zero_le _
    | succ t ih =>
      simp only [hh'] at ih ⊢
      rw [own_next]
      split_ifs with h2
      · rw [List.length_cons]
        by_contra h3
        have h4 := hr.practise _ (by rw [h2])
        rw [h2] at h4
        exact absurd (done_price ((gamble_course ha (fun _ => ⟨zero_le_one, le_rfl⟩) M (some j)).under _ _) h0 h1 zero_le_one (by dsimp only; omega)) (not_le.2 h4)
      · exact ih
  have paid : ∀ t, ∑ s ∈ range t, P s = ∑ j : Fin K, ((own (some j) (h' t)).length : ℝ) := fun t => by
    induction t with
    | zero => exact (sum_eq_zero fun i _ => Nat.cast_zero).symm
    | succ t ih =>
      rw [sum_range_succ, ih]
      have h2 : ∀ j : Fin K, ((own (some j) (h' (t + 1))).length : ℝ) = (own (some j) (h' t)).length + if r (h' t) = (some j, true) then 1 else 0 := fun j => by
        simp only [hh']; rw [own_next]; split_ifs <;> simp
      rw [sum_congr rfl fun j _ => h2 j, sum_add_distrib]
      congr 1
      by_cases h3 : ∃ j, r (h' t) = (some j, true)
      · obtain ⟨j, hj⟩ := h3
        have h4 : ∀ i : Fin K, (r (h' t) = (some i, true)) = (j = i) := fun i => by rw [hj]; simp
        simp only [hP, h4]; simp
      · simp only [hP, ite_eq_right h3]
        exact (sum_eq_zero fun j _ => ite_eq_right fun h4 => h3 ⟨j, h4⟩).symm
  set R : ℝ := if Real.exp 1 * C ≤ p0 * a * N then 0 else a with hR
  have hR0 : 0 ≤ R := by rw [hR]; split_ifs; exacts [le_rfl, ha.1]
  have hfl : 0 ≤ floor (silent ha M) ω := le_ciInf fun p => (silent ha M p.1).loss_nonneg _ _
  have each : ∀ t, lost (silent ha M) (saves (toll a)) r ω t - floor (silent ha M) ω ≤ P t + R := fun t => by
    have hP0 : 0 ≤ P t := by simp only [hP]; split_ifs <;> norm_num
    by_cases hbd : ∃ j, r (h' t) = (some j, true)
    · have h2 : P t = 1 := ite_eq_left hbd
      have h3 := (cost_mem (A := silent ha M) hS.mem (h' t) (r (h' t)) ω).2
      rw [h2]; change cost _ _ (h' t) _ ω - _ ≤ _; linarith
    have hch := chosen ha M hN hr ω t (fun j hj => hbd ⟨j, hj⟩)
    have hnone : lost (silent ha M) (saves (toll a)) r ω t ≤ a := by
      obtain ⟨q, hq, -, h3⟩ := news_coin ha M (Q := Q) (H := h' t) (N / (N + 1)) none
      exact (hch none).trans (h3.le.trans (steady_le h0 h1 ha hq M _))
    by_cases hg : ∃ j : Fin K, ω (some j) = true
    · obtain ⟨j, hj⟩ := hg
      by_cases hs : ∀ i, true ∉ own i (h' t)
      · by_cases hth : Real.exp 1 * C ≤ p0 * a * N
        · exfalso
          have hjD : j ∉ out M (h' t) := by
            simp only [out, mem_filter, mem_univ, true_and, not_lt]
            by_contra h3
            refine hs (some j) ?_
            simp only [hh']; rw [own_hist, pre_mem]
            exact ⟨M (some j), not_le.1 h3, by simp [comes, start, hj]⟩
          have hcard : #(out M (h' t)) < K := by
            have := card_lt_card (ssubset_univ_iff.2 fun h3 : out M (h' t) = univ => hjD (h3 ▸ mem_univ j))
            simpa using this
          obtain ⟨i, -, h4⟩ := goes_on ha M hN hr hQ hs hjD (((mul_le_mul_of_nonneg_left (hC j) (Real.exp_pos 1).le).trans hth).trans (by have := hp _ hcard; have := ha.1; gcongr))
          exact hbd ⟨i, h4⟩
        · rw [hR, ite_eq_right hth]; linarith
      · push Not at hs
        obtain ⟨i, hi⟩ := hs
        have h3 := (news_mem (A := silent ha M) (Q := Q) h0 h1 zero_le_one hS.mem (h' t) i).2
        rw [saves_true hb hi] at h3
        linarith [(hch i).trans h3]
    · have h3 : a ≤ floor (silent ha M) ω := le_ciInf fun p => by
        obtain ⟨(_ | j), k⟩ := p
        · simp [loses, comes, start, toll]
        · have : ω (some j) = false := by by_contra h4; exact hg ⟨j, by simpa using h4⟩
          simpa [loses, comes, start, toll, this] using ha.2
      linarith
  refine (sum_le_sum fun t _ => each t).trans ?_
  rw [sum_add_distrib, paid, sum_const, card_range, nsmul_eq_mul]
  refine add_le_add (sum_le_sum fun j _ => by exact_mod_cast cap N j) ?_
  rw [hR]; split_ifs with h3
  · simp
  · rw [le_div_iff₀ hp0]; push Not at h3; linarith

omit hN hr

lemma sure_kinds {I : Type*} [Fintype I] (b : I → Bool) : (Measure.pi fun i => Measure.dirac (b i)) = Measure.dirac b := by
  refine Measure.pi_eq fun s hs => ?_
  rw [Measure.dirac_apply' _ (MeasurableSet.univ_pi hs)]
  by_cases h : ∀ i, b i ∈ s i
  · rw [Set.indicator_of_mem (by simpa using h), prod_congr rfl fun i _ => Measure.dirac_apply_of_mem (h i)]; simp
  · push Not at h
    obtain ⟨i, hi⟩ := h
    rw [Set.indicator_of_notMem (by simpa using ⟨i, hi⟩), prod_eq_zero (mem_univ i) (by rw [Measure.dirac_apply' _ (hs i), Set.indicator_of_notMem hi])]

/-- Which skills are good, if the share of them is uniform beforehand. -/
noncomputable abbrev unknown (K : ℕ) : Measure (Option (Fin K) → Bool) := drawn evens fun _ b => Measure.dirac b

lemma evens_duds {I : Type*} [Fintype I] (D : Finset I) : (drawn evens fun (_ : I) b => Measure.dirac b).real {b | ∀ i ∈ D, b i = false} = 1 / (#D + 1) := by
  rw [← evens_none D, measureReal_def, drawn, _root_.sum_apply, ENNReal.toReal_sum fun b _ => by rw [_root_.smul_apply, sure_kinds]; exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top (measure_ne_top _ _)]
  refine sum_congr rfl fun b _ => ?_
  rw [_root_.smul_apply, sure_kinds, smul_eq_mul, ENNReal.toReal_mul, ENNReal.toReal_ofReal (evens_nonneg b), Measure.dirac_apply' _ (Set.toFinite _).measurableSet]
  by_cases h : ∀ i ∈ D, b i = false
  · rw [Set.indicator_of_mem (by exact h), ite_eq_left h]; simp
  · rw [Set.indicator_of_notMem (by exact h), ite_eq_right h]; simp

lemma unknown_duds (D : Finset (Fin K)) : (unknown K).real (duds D) = 1 / (#D + 1) := by
  have h1 := evens_duds (D.map Function.Embedding.some)
  rw [card_map] at h1
  rw [← h1]; congr 1; ext ω; simp [duds]

/-- With a uniform share the chance after `k` duds is `1 / (k + 2)`. -/
theorem uniform_next : Next (unknown K) fun k => 1 / (k + 2) := fun D j hj => by
  have h1 := unknown_duds D
  have h2 := unknown_duds (insert j D)
  rw [card_insert_of_notMem hj] at h2
  have h3 : duds D ∩ {ω | ω (some j) = true} = duds D \ duds (insert j D) := by
    ext ω; simp only [duds, Set.mem_inter_iff, Set.mem_ofPred_eq, Set.mem_sdiff, mem_insert, forall_eq_or_imp, not_and]
    refine and_congr_right fun h => ⟨fun h4 h5 => by rw [h4] at h5; simp at h5, fun h4 => ?_⟩
    by_contra h5; exact h4 (by simpa using h5) h
  have h4 : duds (insert j D) ⊆ duds D := fun ω h i hi => h i (mem_insert_of_mem hi)
  refine ⟨by rw [h1]; positivity, ?_⟩
  rw [h3, measureReal_sdiff h4 (Set.toFinite _).measurableSet, h1, h2]
  push_cast; field_simp; ring

/-- **A uniform share, in numbers**: least price tries all `K` skills if `e (M + 1) (K + 1) ≤ a N`, so that in every true world it loses no more than building each skill once. Else it may give up, and loses at most `e (K + 1) C` more. -/
theorem uniform_world {C : ℝ} (hN : 0 < N) (hr : Keeps (saves (toll a)) (news (silent ha M) (unknown K) (N / (N + 1)) (saves (toll a))) r) (hC : ∀ j : Fin K, (M (some j) : ℝ) + 1 ≤ C) (ω : Option (Fin K) → Bool) :
    ∑ t ∈ range N, (lost (silent ha M) (saves (toll a)) r ω t - floor (silent ha M) ω) ≤ ∑ j : Fin K, ((M (some j) : ℝ) + 1) + if Real.exp 1 * C * (K + 1) ≤ a * N then 0 else Real.exp 1 * C * (K + 1) := by
  have hK' : (0 : ℝ) < K + 1 := by positivity
  refine (every_world ha M hN hr uniform_next (p0 := 1 / (K + 1)) (C := C) (by positivity) (fun k hk => one_div_le_one_div_of_le (by positivity) ?_) hC ω).trans (le_of_eq ?_)
  · have : (k : ℝ) + 1 ≤ K := by exact_mod_cast hk
    linarith
  · have h1 : Real.exp 1 * C ≤ 1 / (K + 1) * a * N ↔ Real.exp 1 * C * (K + 1) ≤ a * N := by
      rw [mul_assoc (1 / ((K : ℝ) + 1)), one_div, le_inv_mul_iff₀ hK', mul_comm ((K : ℝ) + 1)]
    simp only [h1, div_div_eq_mul_div, div_one]

end Silent

/-! ### Checks -/

section Checks
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ}

/-- The rule can be had, for any belief about all skills together. -/
lemma rule_had [Nonempty I] (Q : Measure (∀ i, E i)) [IsFiniteMeasure Q] {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) (hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B) : ∃ r, Keeps best (news A Q β best) r :=
  keeps_exists fun H i => (news_mem h0 h1 hB hbest H i).2

/-- If skills are independent under the belief, others tell nothing, and the price is the one of `BamdpPrice`. -/
lemma news_alone {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) (i : I) (hbest : ∀ h, 0 ≤ best i h ∧ best i h ≤ B) (H : List ((I × Bool) × O)) : news A (prior A) β best H i = keptPrice (A i) β (best i) (own i H) := by
  have hp := told_prob (A := A) (Q := prior A) H i
  set S := under (A i) (told A (prior A) H i) hp with hS
  have key : ∀ g : List O, (A i).at_ g ⊆ (A i).at_ (own i H) → ∀ f : E i → ℝ, Nice f → S.avg g f = (A i).avg g f := fun g hg f hf => by
    by_cases hz : prior A (fit A H) = 0
    · have h1 : told A (prior A) H i = (A i).law := ite_eq_left hz
      rw [Skill.avg, Skill.avg, hS, under_at]; change ((told A (prior A) H i).real _)⁻¹ * ∫ e in _, f e ∂told A (prior A) H i = _; rw [h1]
    · have h4 : (prior A).real (fit A H) ≠ 0 := (ENNReal.toReal_pos hz (measure_ne_top _ _)).ne'
      have int : ∀ f : E i → ℝ, Nice f → ∫ e in (A i).at_ g, f e ∂told A (prior A) H i = ((A i).law.real ((A i).at_ (own i H)))⁻¹ * ∫ e in (A i).at_ g, f e ∂(A i).law := fun f hf => by
        have hm := Skill.at_meas (A := A i) g
        have hn : Nice (((A i).at_ g).indicator f) := ⟨hf.1.indicator hm, hf.2.imp fun C h e => by
          by_cases he : e ∈ (A i).at_ g
          · rw [Set.indicator_of_mem he]; exact h e
          · rw [Set.indicator_of_notMem he, abs_zero]; exact (abs_nonneg _).trans (h e)⟩
        rw [← integral_indicator hm, told, ite_eq_right hz, integral_map (measurable_pi_apply i).aemeasurable hn.1.aestronglyMeasurable, ProbabilityTheory.cond, integral_smul_measure, ENNReal.toReal_inv, smul_eq_mul]
        have h2 := box_integral (A := A) (strip H) i hn
        change ∫ ω in fit A H, _ ∂prior A = (prior A).real (fit A H) * (A i).avg (own i H) _ at h2
        change ((prior A).real (fit A H))⁻¹ * _ = _
        rw [h2, inv_mul_cancel_left₀ h4, Skill.avg, setIntegral_indicator hm, Set.inter_eq_right.2 hg]
      have h5 : (A i).law.real ((A i).at_ (own i H)) ≠ 0 := fun h => hz (by
        have := (prior A).real (fit A H)
        have h6 := measure_mono_null (show fit A H ⊆ Function.eval i ⁻¹' (A i).at_ (own i H) from fun ω hω => hω i (Set.mem_univ i))
          (((measurePreserving_eval (fun i => (A i).law) i).measure_preimage (Skill.at_meas _).nullMeasurableSet).trans ((measureReal_eq_zero_iff (measure_ne_top _ _)).1 h))
        exact h6)
      have one := int (fun _ => 1) (Nice.const 1)
      rw [setIntegral_const, setIntegral_const, smul_eq_mul, smul_eq_mul, mul_one, mul_one] at one
      rw [Skill.avg, Skill.avg, hS, under_at]
      change ((told A (prior A) H i).real _)⁻¹ * ∫ e in _, f e ∂told A (prior A) H i = _
      rw [int f hf, one, mul_inv, inv_inv]
      field_simp
  have go : ∀ n x, 0 ≤ x → x ≤ B → ∀ g : List O, (A i).at_ g ⊆ (A i).at_ (own i H) → owe S β (best i) n x g = owe (A i) β (best i) n x g := fun n x hx hxB => by
    induction n with
    | zero => exact fun g _ => rfl
    | succ n ih =>
      intro g hg
      have h2 : S.next β (owe S β (best i) n x) x g = (A i).next β (owe (A i) β (best i) n x) x g := by
        rw [Skill.next, Skill.next, ← key g hg _ (Skill.nice_step (A := A i) (fun h => ((owe_plans (A := A i) h0 h1 hB hbest).good n).abs h1 hx hxB h) x g)]
        refine congrArg _ (funext fun e => ?_)
        rw [ih (S.out g.length e :: g) fun e' he' => hg he'.1]; rfl
      change min _ (S.next _ _ _ _) = min _ ((A i).next _ _ _ _)
      rw [h2]
  rw [news, ← hS, keptPrice, keptPrice, priceOf, priceOf]
  congr 1; ext x
  simp only [Set.mem_ofPred_eq]
  refine and_congr_right fun hx => and_congr_right fun hxB => ?_
  rw [saved, saved, iInf_congr fun n => go n x hx hxB _ subset_rfl]

end Checks

end Shares
end Practice
end Bamdp

#print axioms Bamdp.Practice.Shares.together
#print axioms Bamdp.Practice.Shares.one_share
#print axioms Bamdp.Practice.Shares.two_shares
#print axioms Bamdp.Practice.Shares.goes_on
#print axioms Bamdp.Practice.Shares.gives_up
#print axioms Bamdp.Practice.Shares.every_world
#print axioms Bamdp.Practice.Shares.uniform_next
#print axioms Bamdp.Practice.Shares.uniform_world
#print axioms Bamdp.Practice.Shares.news_alone
#print axioms Bamdp.Practice.Shares.rule_had
