import BamdpWholeLife
import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.MeasureTheory.Function.SpecialFunctions.Basic

/-!
# How many trials one life holds, and what must be known to make up for them

The setting is that of `BamdpWholeLife`. Any policy with any memory; what it practises is read from its past and its act (`kind`), so no draw need be kept (`BamdpWholeBlend.forget`). A practice shows nothing of the world until it was done `τ` times, and a wrong one then shows only that it was wrong (`hq`). If wrong trials tell more, the counts here can collapse (`review/onelife`).

* `tested`: the chance that a life makes the world speak is exactly the chance that the acts of a life that shows nothing would make another world speak, drawn afresh from what is known at the start. A policy only chooses which worlds its acts test.
* `few_draws`, `few_draws_pay`: so `t` acts are at most `t / τ` trials, each worth the chance `P` of the best single guess.
* `needed`: to get the share `φ` of what could be gained, `P` must be at least `2 φ τ / (N + 1)`.
* `soon`: if a trial succeeds with a chance of at least `β` given all that is remembered, at most `1 / β` trials are lost in the mean. `β` is the chance in every world and `P` the chance over worlds of one guess; `β ≤ P` always, and where the two are alike, as in worlds that differ only by which trial is good, `needed` is of the right order. For half of the gain `P` has to be about `1 / m` at least, and `β = 1.6 / m` is enough, with `m` trials in the life (the 1.6 by hand, from the power in `soon`).
* `few_nats`: any likeness between the trials: one may tell of all others. The chance to reach a goal is at most (nats that the acts show + 1) / log (1 / `p`), `p` the chance to be there by luck.
* `wait_le`: how long to go on. Acts lost ≤ (mean length of a hold) / (`p` × chance that a hold lasts `τ` acts). A hold is all acts of one kind in a row; how likely it is to last is a property of the policy given what it remembers. `wait_cut`: at most `τ / p` if `τ` is known. `wait_free`: go on with chance `k / (k + 1)` after `k` acts; then at most `(1 + log N) τ / p` for every `τ`, and nobody sets it.

What it does not say.
* `P` is necessary and no target: one guess that fails may lower the next. `few_guesses` in `review/onelife` counts the best `j` guesses together. At 50 trials the bound of `wait_free` is above the whole life unless `p` is above 14%.
* `few_draws` is about worlds where a wrong trial shows nothing at all. If wrong trials show a little, `few_nats` is what is left, and that is an upper bound on what can be got: enough nats do not make a learner that uses them.
* `wait` is a count for trials that are independent and equally good. It is not derived from `life`.
* Practice counts in total. If it is forgotten in between, less is possible, so the bounds hold.
* Not new in kind: needle in a haystack, Fano's inequality, restarts of a search with unknown length (Luby, Sinclair, Zuckerman).
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace FewDraws
universe u
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
  {σ : Measure S} [IsProbabilityMeasure σ] {κ : Kernel S Θ} [IsMarkovKernel κ] {q : World Θ S A O} [∀ t, IsMarkovKernel (q t)] {r : ∀ t, Kernel (Past S A O t × A) O} [∀ t, IsMarkovKernel (r t)]
  {π : Policy S A O} [∀ t, IsMarkovKernel (π t)]

/-! ### What is known at the start -/

/-- The start of a life: `s` is all that is remembered of other lives and tasks, and `κ s` is what it says of the world. -/
noncomputable def known (σ : Measure S) (κ : Kernel S Θ) : Measure (Θ × S) := (σ ⊗ₘ κ).map Prod.swap

instance known_prob : IsProbabilityMeasure (known σ κ) := (Measure.isProbabilityMeasure_map_iff measurable_swap.aemeasurable).2 inferInstance

/-- What was remembered at the start. -/
def root : ∀ t, Past S A O t → S
  | 0, s => s
  | t + 1, h => root t h.1

lemma root_meas : ∀ t, Measurable (root (S := S) (A := A) (O := O) t)
  | 0 => measurable_id
  | t + 1 => (root_meas t).comp measurable_fst

/-- A world that shows nothing of `θ`. -/
noncomputable def blank (r : ∀ t, Kernel (Past S A O t × A) O) : World Θ S A O := fun t => (r t).comap (fun y => (y.1.2, y.2)) (by fun_prop)

instance blank_markov (t : ℕ) : IsMarkovKernel (blank (Θ := Θ) r t) := by unfold blank; infer_instance

lemma lint_known {f : Θ × S → ℝ≥0∞} (hf : Measurable f) : ∫⁻ x, f x ∂known σ κ = ∫⁻ s, ∫⁻ θ, f (θ, s) ∂κ s ∂σ := by
  have h : Measurable fun y : S × Θ => f y.swap := hf.comp measurable_swap
  rw [known, lintegral_map hf measurable_swap, Measure.lintegral_compProd h]; rfl

/-- A life that shows nothing leaves what is known of the world as it was at the start. -/
lemma as_before : ∀ t {f : Θ × Past S A O t → ℝ≥0∞}, Measurable f →
    ∫⁻ x, f x ∂life (known σ κ) (blank r) π t = ∫⁻ x, ∫⁻ θ, f (θ, x.2) ∂κ (root t x.2) ∂life (known σ κ) (blank r) π t
  | 0, f, hf => by
    have h1 : Measurable fun x : Θ × S => ∫⁻ θ, f (θ, x.2) ∂κ x.2 := by
      have := (hf.comp measurable_swap).lintegral_kernel_prod_right' (κ := κ)
      exact this.comp measurable_snd
    change ∫⁻ x, f x ∂known σ κ = ∫⁻ x : Θ × S, ∫⁻ θ, f (θ, x.2) ∂κ x.2 ∂known σ κ
    rw [lint_known hf, lint_known h1]
    exact lintegral_congr fun s => by simp
  | t + 1, f, hf => by
    set Φ : Θ × Past S A O t → ℝ≥0∞ := fun x => ∫⁻ a, ∫⁻ o, f (x.1, (x.2, (a, o))) ∂blank r t (x, a) ∂π t x.2 with hΦ
    have mΦ : Measurable Φ := inner_meas' t (inner_meas t hf)
    have h1 : Measurable fun x : Θ × Past S A O (t + 1) => ∫⁻ θ, f (θ, x.2) ∂κ (root (t + 1) x.2) := by
      have h2 : Measurable fun y : Past S A O (t + 1) × Θ => f (y.2, y.1) := hf.comp measurable_swap
      have := h2.lintegral_kernel_prod_right' (κ := κ.comap (root (t + 1)) (root_meas (t + 1)))
      simp only [Kernel.comap_apply] at this
      exact this.comp measurable_snd
    rw [lint_succ t hf, lint_succ t h1]
    refine (as_before t mΦ).trans (lintegral_congr fun x => ?_)
    have m1 : Measurable fun y : (Θ × A) × O => f (y.1.1, (x.2, (y.1.2, y.2))) := hf.comp (Measurable.prodMk (by fun_prop) (Measurable.prodMk measurable_const (by fun_prop)))
    have m2 : Measurable fun y : Θ × A => ∫⁻ o, f (y.1, (x.2, (y.2, o))) ∂r t (x.2, y.2) := by
      have := m1.lintegral_kernel_prod_right' (κ := (r t).comap (fun y : Θ × A => (x.2, y.2)) (by fun_prop))
      simpa only [Kernel.comap_apply] using this
    change ∫⁻ θ, ∫⁻ a, ∫⁻ o, f (θ, (x.2, (a, o))) ∂r t (x.2, a) ∂π t x.2 ∂κ (root t x.2) = ∫⁻ a, ∫⁻ o, ∫⁻ θ, f (θ, (x.2, (a, o))) ∂κ (root t x.2) ∂r t (x.2, a) ∂π t x.2
    rw [lintegral_lintegral_swap m2.aemeasurable]
    refine lintegral_congr fun a => ?_
    have m3 : Measurable fun y : Θ × O => f (y.1, (x.2, (a, y.2))) := hf.comp (Measurable.prodMk (by fun_prop) (Measurable.prodMk measurable_const (by fun_prop)))
    exact lintegral_lintegral_swap m3.aemeasurable

lemma root_law : ∀ t {f : S → ℝ≥0∞}, Measurable f → ∫⁻ x, f (root t x.2) ∂life (known σ κ) q π t = ∫⁻ s, f s ∂σ
  | 0, f, hf => by
    change ∫⁻ x : Θ × S, f x.2 ∂known σ κ = _
    have h : Measurable fun x : Θ × S => f x.2 := hf.comp measurable_snd
    rw [lint_known h]; simp
  | t + 1, f, hf => by
    rw [lint_succ t (f := fun x => f (root (t + 1) x.2)) ((hf.comp (root_meas (t + 1))).comp measurable_snd), ← root_law t hf]
    simp [root]

/-! ### Few draws -/

section Few
variable {R : ∀ t, Set ((Θ × Past S A O t) × A)}

/-- The world has shown itself. -/
def Loud (R : ∀ t, Set ((Θ × Past S A O t) × A)) : ∀ t, Set (Θ × Past S A O t)
  | 0 => ∅
  | t + 1 => {x | (x.1, x.2.1) ∈ Loud R t ∨ ((x.1, x.2.1), x.2.2.1) ∈ R t}

lemma loud_meas (hR : ∀ t, MeasurableSet (R t)) : ∀ t, MeasurableSet (Loud R t)
  | 0 => MeasurableSet.empty
  | t + 1 => by
    have h1 : Measurable fun x : Θ × Past S A O (t + 1) => (x.1, x.2.1) := by fun_prop
    have h2 : Measurable fun x : Θ × Past S A O (t + 1) => ((x.1, x.2.1), x.2.2.1) := by fun_prop
    exact ((loud_meas hR t).preimage h1).union ((hR t).preimage h2)

/-- Until it shows itself the world is lived in like one that shows nothing. -/
lemma hush {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = blank r t y) : ∀ t {f : Θ × Past S A O t → ℝ≥0∞}, Measurable f →
    ∫⁻ x, (Loud R t)ᶜ.indicator f x ∂life μ q π t = ∫⁻ x, (Loud R t)ᶜ.indicator f x ∂life μ (blank r) π t
  | 0, f, _ => rfl
  | t + 1, f, hf => by
    classical
    have hf' := hf.indicator (loud_meas hR (t + 1)).compl
    set F : Θ × Past S A O t → ℝ≥0∞ := fun x => ∫⁻ a, ∫⁻ o, (Loud R (t + 1))ᶜ.indicator f (x.1, (x.2, (a, o))) ∂blank r t (x, a) ∂π t x.2 with hF
    have mF : Measurable F := inner_meas' t (inner_meas t hf')
    have h0 : ∀ x ∈ Loud R t, ∀ a o, (Loud R (t + 1))ᶜ.indicator f (x.1, (x.2, (a, o))) = 0 := fun x hx a o => Set.indicator_of_notMem (by simp [Loud, hx]) _
    have h1 : ∀ x, F x = (Loud R t)ᶜ.indicator F x := fun x => by
      by_cases hx : x ∈ Loud R t
      · rw [Set.indicator_of_notMem (by simpa using hx)]; simp only [hF, h0 x hx, lintegral_zero]
      · rw [Set.indicator_of_mem (by simpa using hx)]
    rw [lint_succ t hf', lint_succ t hf']
    calc _ = ∫⁻ x, (Loud R t)ᶜ.indicator F x ∂life μ q π t := lintegral_congr fun x => ?_
      _ = ∫⁻ x, (Loud R t)ᶜ.indicator F x ∂life μ (blank r) π t := hush hR hq t mF
      _ = _ := lintegral_congr fun x => (h1 x).symm
    rw [← h1]
    by_cases hx : x ∈ Loud R t
    · simp only [hF, h0 x hx, lintegral_zero]
    refine lintegral_congr fun a => ?_
    by_cases ha : (x, a) ∈ R t
    · have h2 : ∀ o, (Loud R (t + 1))ᶜ.indicator f (x.1, (x.2, (a, o))) = 0 := fun o => Set.indicator_of_notMem (by simp [Loud, ha]) _
      simp only [h2, lintegral_zero]
    · rw [hq t (x, a) hx ha]

lemma loud_same {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = blank r t y) (t : ℕ) :
    life μ q π t (Loud R t) = life μ (blank r) π t (Loud R t) := by
  have hL := loud_meas hR t
  have h1 := hush (μ := μ) (π := π) hR hq t (f := 1) measurable_one
  rw [lintegral_indicator_one hL.compl, lintegral_indicator_one hL.compl] at h1
  have p1 : IsProbabilityMeasure (life μ q π t) := life_prob t
  have p2 : IsProbabilityMeasure (life μ (blank (Θ := Θ) r) π t) := life_prob t
  have h2 := prob_compl_eq_one_sub (μ := life μ q π t) hL.compl
  have h3 := prob_compl_eq_one_sub (μ := life μ (blank r) π t) hL.compl
  rw [compl_compl] at h2 h3
  rw [h2, h3, h1]

variable {Z : Type*} (kind : ∀ t, Past S A O t × A → Z)

/-- What was practised, act by act. -/
def seq : ∀ t, Past S A O t → List Z
  | 0, _ => []
  | t + 1, h => kind t (h.1, h.2.1) :: seq t h.1

lemma seq_len : ∀ t (h : Past S A O t), (seq kind t h).length = t
  | 0, _ => rfl
  | t + 1, h => by rw [seq, List.length_cons, seq_len t]

/-- **What a life tests.** Any policy, with any memory. The chance that the world has shown itself within `t` acts is the chance that the acts of a life that shows nothing would have made another world speak, one drawn afresh from what is known at the start. So a policy, however it remembers, only chooses which worlds its acts test. -/
theorem tested (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = blank r t y) (t : ℕ) :
    life (known σ κ) q π t (Loud R t) = ∫⁻ x, κ (root t x.2) {θ | (θ, x.2) ∈ Loud R t} ∂life (known σ κ) (blank r) π t := by
  have hL := loud_meas hR t
  rw [loud_same hR hq, ← lintegral_indicator_one hL, as_before t (measurable_one.indicator hL)]
  refine lintegral_congr fun x => ?_
  have h3 : MeasurableSet {θ | (θ, x.2) ∈ Loud R t} := measurable_prodMk_right hL
  rw [← lintegral_indicator_one h3]; rfl

open Classical in
/-- **A life holds few trials.** Any policy, with any memory; no draw is kept, or many are. `kind` names what an act practises, read from the past and the act, in any set `Z`. The world shows nothing of itself until something that is good in it has been practised `τ` times, in one piece or not. `P s` bounds the chance of any single thing to be good, given all that is known at the start.
Then the chance that the world has shown itself within `t` acts is at most `t / τ` times the mean of `P`. -/
theorem few_draws (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = blank r t y) {Good : Θ → Z → Prop} {τ : ℕ} (hτ : 0 < τ)
    (hs : ∀ t y, y ∈ R t → Good y.1.1 (kind t (y.1.2, y.2)) ∧ τ ≤ (seq kind t y.1.2).count (kind t (y.1.2, y.2)) + 1) {P : S → ℝ≥0∞} (mP : Measurable P) (hP : ∀ s z, κ s {θ | Good θ z} ≤ P s) (t : ℕ) :
    life (known σ κ) q π t (Loud R t) ≤ (t / τ : ℕ) * ∫⁻ s, P s ∂σ := by
  have h1 : ∀ t (x : Θ × Past S A O t), x ∈ Loud R t → ∃ z, Good x.1 z ∧ τ ≤ (seq kind t x.2).count z := fun t => by
    induction t with
    | zero => intro x hx; exact absurd hx (Set.notMem_empty _)
    | succ t ih =>
      rintro x (hx | hx)
      · obtain ⟨z, h2, h3⟩ := ih _ hx
        exact ⟨z, h2, h3.trans (List.count_le_count_cons ..)⟩
      · obtain ⟨h2, h3⟩ := hs t _ hx
        exact ⟨_, h2, by rw [seq, List.count_cons_self]; exact h3⟩
  have h2 : ∀ h : Past S A O t, κ (root t h) {θ | (θ, h) ∈ Loud R t} ≤ (t / τ : ℕ) * P (root t h) := fun h => by
    set J := (seq kind t h).toFinset.filter fun z => τ ≤ (seq kind t h).count z with hJ
    have h3 : J.card * τ ≤ t := by
      calc J.card * τ = ∑ _z ∈ J, τ := by simp
        _ ≤ ∑ z ∈ J, (seq kind t h).count z := Finset.sum_le_sum fun z hz => (Finset.mem_filter.1 hz).2
        _ ≤ ∑ z ∈ (seq kind t h).toFinset, (seq kind t h).count z := Finset.sum_le_sum_of_subset (Finset.filter_subset _ _)
        _ = t := by rw [List.sum_toFinset_count_eq_length, seq_len]
    calc _ ≤ κ (root t h) (⋃ z ∈ J, {θ | Good θ z}) := measure_mono fun θ hθ => by
          obtain ⟨z, h4, h5⟩ := h1 t _ hθ
          exact Set.mem_biUnion (Finset.mem_coe.2 (Finset.mem_filter.2 ⟨List.mem_toFinset.2 (List.count_pos_iff.1 (hτ.trans_le h5)), h5⟩)) h4
      _ ≤ ∑ z ∈ J, κ (root t h) {θ | Good θ z} := measure_biUnion_finset_le _ _
      _ ≤ ∑ _z ∈ J, P (root t h) := Finset.sum_le_sum fun z _ => hP _ z
      _ = J.card * P (root t h) := by simp
      _ ≤ _ := by gcongr; exact (Nat.le_div_iff_mul_le hτ).2 h3
  have hL := loud_meas hR t
  have mPr : Measurable fun x : Θ × Past S A O t => P (root t x.2) := (mP.comp (root_meas t)).comp measurable_snd
  rw [loud_same hR hq, ← lintegral_indicator_one hL, as_before t (measurable_one.indicator hL), ← root_law (κ := κ) (q := blank r) (π := π) t mP, ← lintegral_const_mul _ mPr]
  refine lintegral_mono fun x => ?_
  have h3 : MeasurableSet {θ | (θ, x.2) ∈ Loud R t} := measurable_prodMk_right hL
  calc _ = ∫⁻ θ, {θ | (θ, x.2) ∈ Loud R t}.indicator 1 θ ∂κ (root t x.2) := rfl
    _ ≤ _ := by rw [lintegral_indicator_one h3]; exact h2 x.2

open Classical in
/-- **What it means for pay.** Pay is at most `u` per act until the world has shown itself, and at most `u + G` after. Of the `N G` that could be gained, any policy gets in the mean at most the share `N P / (2 τ)`, about: half of the number of trials that the life holds, times the chance of the best single guess. -/
theorem few_draws_pay (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = blank r t y) {Good : Θ → Z → Prop} {τ : ℕ} (hτ : 0 < τ)
    (hs : ∀ t y, y ∈ R t → Good y.1.1 (kind t (y.1.2, y.2)) ∧ τ ≤ (seq kind t y.1.2).count (kind t (y.1.2, y.2)) + 1) {P : S → ℝ≥0∞} (mP : Measurable P) (hP : ∀ s z, κ s {θ | Good θ z} ≤ P s)
    {g : ∀ t, Θ × Past S A O (t + 1) → ℝ≥0∞} {u G : ℝ≥0∞} (h0 : ∀ t x, x ∉ Loud R (t + 1) → g t x ≤ u) (h1 : ∀ t x, g t x ≤ u + G) (N : ℕ) :
    ∑ t ∈ Finset.range N, ∫⁻ x, g t x ∂life (known σ κ) q π (t + 1) ≤ N * u + G * ((∫⁻ s, P s ∂σ) * ∑ t ∈ Finset.range N, ((t + 1) / τ : ℕ)) := by
  have h2 : ∀ t, ∫⁻ x, g t x ∂life (known σ κ) q π (t + 1) ≤ u + G * (((t + 1) / τ : ℕ) * ∫⁻ s, P s ∂σ) := fun t => by
    have hL := loud_meas hR (t + 1)
    have p1 : IsProbabilityMeasure (life (known σ κ) q π (t + 1)) := life_prob (t + 1)
    calc _ ≤ ∫⁻ x, (u + G * (Loud R (t + 1)).indicator 1 x) ∂life (known σ κ) q π (t + 1) := lintegral_mono fun x => by
          by_cases hx : x ∈ Loud R (t + 1)
          · simpa [hx] using h1 t x
          · simpa [hx] using h0 t x hx
      _ = u + G * life (known σ κ) q π (t + 1) (Loud R (t + 1)) := by
        rw [lintegral_add_left measurable_const, lintegral_const_mul _ (measurable_one.indicator hL), lintegral_indicator_one hL]; simp
      _ ≤ _ := by gcongr; exact few_draws kind hR hq hτ hs mP hP (t + 1)
  refine (Finset.sum_le_sum fun t _ => h2 t).trans (le_of_eq ?_)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
  simp [mul_comm]

open Classical in
/-- **What must be known at the start.** To get the share `φ` of all that could be gained, by any policy with any memory, the best single guess must be good with a chance of at least `2 φ τ / (N + 1)`: `2 φ` over the number of trials that the life holds. -/
theorem needed (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = blank r t y) {Good : Θ → Z → Prop} {τ : ℕ} (hτ : 0 < τ)
    (hs : ∀ t y, y ∈ R t → Good y.1.1 (kind t (y.1.2, y.2)) ∧ τ ≤ (seq kind t y.1.2).count (kind t (y.1.2, y.2)) + 1) {P : S → ℝ≥0∞} (mP : Measurable P) (hP : ∀ s z, κ s {θ | Good θ z} ≤ P s)
    {g : ∀ t, Θ × Past S A O (t + 1) → ℝ≥0∞} {u G φ : ℝ≥0∞} (hu : u ≠ ⊤) (hG : G ≠ 0) (hG' : G ≠ ⊤) (h0 : ∀ t x, x ∉ Loud R (t + 1) → g t x ≤ u) (h1 : ∀ t x, g t x ≤ u + G) {N : ℕ} (hN : 0 < N)
    (hφ : N * u + φ * (N * G) ≤ ∑ t ∈ Finset.range N, ∫⁻ x, g t x ∂life (known σ κ) q π (t + 1)) : 2 * φ * τ ≤ (N + 1) * ∫⁻ s, P s ∂σ := by
  have h2 := hφ.trans (few_draws_pay kind hR hq hτ hs mP hP h0 h1 N)
  have h3 : φ * (N * G) ≤ G * ((∫⁻ s, P s ∂σ) * ∑ t ∈ Finset.range N, ((t + 1) / τ : ℕ)) := (ENNReal.add_le_add_iff_left (ENNReal.mul_ne_top (ENNReal.natCast_ne_top N) hu)).1 h2
  have h4 : φ * N ≤ (∫⁻ s, P s ∂σ) * ∑ t ∈ Finset.range N, ((t + 1) / τ : ℕ) := by
    rw [← ENNReal.mul_le_mul_iff_right hG hG']; convert h3 using 1; ring
  have h5 : (∑ t ∈ Finset.range N, (t + 1) / τ) * τ * 2 ≤ N * (N + 1) := by
    have h7 : N * (N + 1) = (∑ i ∈ Finset.range (N + 1), i) * 2 := by rw [Finset.sum_range_id_mul_two, Nat.add_sub_cancel, mul_comm]
    rw [Finset.sum_mul, h7, Finset.sum_range_succ' _ N]
    exact Nat.mul_le_mul_right 2 ((Finset.sum_le_sum fun t _ => Nat.div_mul_le_self _ _).trans (by simp))
  have h6 : (∑ t ∈ Finset.range N, (((t + 1) / τ : ℕ) : ℝ≥0∞)) * τ * 2 ≤ N * (N + 1) := by exact_mod_cast h5
  have hN0 : (N : ℝ≥0∞) ≠ 0 := by exact_mod_cast hN.ne'
  rw [← ENNReal.mul_le_mul_iff_right hN0 (ENNReal.natCast_ne_top N)]
  calc _ = φ * N * (τ * 2) := by ring
    _ ≤ (∫⁻ s, P s ∂σ) * (∑ t ∈ Finset.range N, ((t + 1) / τ : ℕ)) * (τ * 2) := by gcongr
    _ = (∫⁻ s, P s ∂σ) * ((∑ t ∈ Finset.range N, (((t + 1) / τ : ℕ) : ℝ≥0∞)) * τ * 2) := by push_cast; ring
    _ ≤ (∫⁻ s, P s ∂σ) * (N * (N + 1)) := by gcongr
    _ = _ := by ring

/-- **And that is about enough.** An act is here a whole trial: what it holds may be long, and certain given what is remembered. If the chance of a trial that makes the world speak is at least `β`, **given all that is remembered**, as long as the world has not spoken, then `n` trials without it have a chance of at most `(1 - β) ^ n`, and at most `1 / β` trials are lost in the mean. The trials need not be independent, and nothing need be drawn and kept. -/
theorem soon {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] (hR : ∀ t, MeasurableSet (R t)) {β : ℝ≥0∞} (hβ : ∀ t, ∀ x ∉ Loud R t, β ≤ π t x.2 {a | (x, a) ∈ R t}) :
    (∀ n, life μ q π n (Loud R n)ᶜ ≤ (1 - β) ^ n) ∧ ∀ N, ∑ n ∈ Finset.range N, life μ q π n (Loud R n)ᶜ ≤ β⁻¹ := by
  classical
  have h1 : ∀ n, life μ q π n (Loud R n)ᶜ ≤ (1 - β) ^ n := fun n => by
    induction n with
    | zero => have := life_prob (μ := μ) (q := q) (π := π) 0; rw [pow_zero]; exact prob_le_one
    | succ n ih =>
      have hL := (loud_meas hR (n + 1)).compl
      rw [← lintegral_indicator_one hL, lint_succ n (measurable_one.indicator hL)]
      calc _ ≤ ∫⁻ x, (Loud R n)ᶜ.indicator (fun _ => 1 - β) x ∂life μ q π n := lintegral_mono fun x => ?_
        _ = (1 - β) * life μ q π n (Loud R n)ᶜ := by rw [lintegral_indicator (loud_meas hR n).compl, setLIntegral_const]
        _ ≤ _ := by rw [pow_succ']; gcongr
      have hS : MeasurableSet {a | (x, a) ∈ R n} := measurable_prodMk_left (hR n)
      have h2 : ∀ a o, (Loud R (n + 1))ᶜ.indicator (1 : Θ × Past S A O (n + 1) → ℝ≥0∞) (x.1, (x.2, (a, o))) = if x ∈ Loud R n ∨ (x, a) ∈ R n then 0 else 1 := fun a o => by
        by_cases h : x ∈ Loud R n ∨ (x, a) ∈ R n
        · rw [Set.indicator_of_notMem (Set.notMem_compl_iff.2 h), ite_eq_left h]
        · rw [Set.indicator_of_mem (show _ ∈ (Loud R (n + 1))ᶜ from h), ite_eq_right h]; rfl
      simp only [h2, lintegral_const, measure_univ, mul_one]
      by_cases hx : x ∈ Loud R n
      · simp [hx]
      · rw [Set.indicator_of_mem (show x ∈ (Loud R n)ᶜ from hx)]
        have h3 : ∀ a, (if x ∈ Loud R n ∨ (x, a) ∈ R n then (0 : ℝ≥0∞) else 1) = {a | (x, a) ∈ R n}ᶜ.indicator 1 a := fun a => by
          by_cases h : (x, a) ∈ R n <;> simp [hx, h]
        simp only [h3]
        rw [lintegral_indicator_one hS.compl, prob_compl_eq_one_sub hS]
        exact tsub_le_tsub_left (hβ n x hx) 1
  refine ⟨h1, fun N => (Finset.sum_le_sum fun n _ => h1 n).trans ((sum_le_tsum _).trans ?_)⟩
  rw [ENNReal.tsum_geometric]
  exact ENNReal.inv_le_inv.2 (by
    by_cases h : Nonempty (Θ × Past S A O 0)
    · obtain ⟨x⟩ := h
      have : β ≤ 1 := (hβ 0 x (Set.notMem_empty x)).trans prob_le_one
      rw [ENNReal.sub_sub_cancel ENNReal.one_ne_top this]
    · exact absurd (nonempty_of_isProbabilityMeasure μ) h)

/-- Such worlds exist for all `R`: one of two things is seen, and it says no more than whether the world has shown itself. -/
theorem such_worlds (no yes : O) (hR : ∀ t, MeasurableSet (R t)) : ∃ q : World Θ S A O, (∀ t, IsMarkovKernel (q t)) ∧
    (∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = blank (fun _ => Kernel.const _ (Measure.dirac no)) t y) ∧ ∀ t, ∀ y ∈ R t, q t y = Measure.dirac yes := by
  classical
  have hE : ∀ t, MeasurableSet (Prod.fst ⁻¹' Loud R t ∪ R t) := fun t => ((loud_meas hR t).preimage measurable_fst).union (hR t)
  refine ⟨fun t => Kernel.piecewise (hE t) (Kernel.const _ (Measure.dirac yes)) (Kernel.const _ (Measure.dirac no)), fun t => inferInstance, fun t y h1 h2 => ?_, fun t y h => ?_⟩
  · rw [Kernel.piecewise_apply, ite_eq_right (fun h => h.elim h1 h2)]; simp [blank, Kernel.comap_apply]
  · rw [Kernel.piecewise_apply, ite_eq_left (show y ∈ Prod.fst ⁻¹' Loud R t ∪ R t from Or.inr h)]; simp

end Few

/-! ### Few nats -/

section Nats
variable {ℓ : ∀ t, ((Θ × Past S A O t) × A) × O → ℝ}

/-- Product of the likelihood ratios of all that was seen. -/
def evid (ℓ : ∀ t, ((Θ × Past S A O t) × A) × O → ℝ) : ∀ t, Θ × Past S A O t → ℝ
  | 0, _ => 1
  | t + 1, x => evid ℓ t (x.1, x.2.1) * ℓ t (((x.1, x.2.1), x.2.2.1), x.2.2.2)

lemma evid_step (t : ℕ) : Measurable fun x : Θ × Past S A O (t + 1) => (((x.1, x.2.1), x.2.2.1), x.2.2.2) := by fun_prop

lemma evid_meas (h : ∀ t, Measurable (ℓ t)) : ∀ t, Measurable (evid ℓ t)
  | 0 => measurable_const
  | t + 1 => ((evid_meas h t).comp (by fun_prop : Measurable fun x : Θ × Past S A O (t + 1) => (x.1, x.2.1))).mul ((h t).comp (evid_step t))

lemma evid_pos (h : ∀ t y, 0 < ℓ t y) : ∀ t x, 0 < evid ℓ t x
  | 0, _ => one_pos
  | t + 1, x => mul_pos (evid_pos h t _) (h _ _)

lemma evid_life {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] (mℓ : ∀ t, Measurable (ℓ t)) (pℓ : ∀ t y, 0 < ℓ t y) (hq : ∀ t y, q t y = (blank r t y).withDensity fun o => ENNReal.ofReal (ℓ t (y, o))) : ∀ t,
    life μ q π t = (life μ (blank r) π t).withDensity fun x => ENNReal.ofReal (evid ℓ t x)
  | 0 => by simp [life, evid]
  | t + 1 => by
    have mE := fun t => (evid_meas mℓ t).ennreal_ofReal
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    have mf : Measurable fun x : Θ × Past S A O (t + 1) => ENNReal.ofReal (evid ℓ (t + 1) x) * f x := (mE (t + 1)).mul hf
    have m1 : Measurable fun x : Θ × Past S A O (t + 1) => ENNReal.ofReal (ℓ t (((x.1, x.2.1), x.2.2.1), x.2.2.2)) * f x := ((mℓ t).comp (evid_step t)).ennreal_ofReal.mul hf
    set F : Θ × Past S A O t → ℝ≥0∞ := fun x : Θ × Past S A O t => ∫⁻ a, ∫⁻ o, ENNReal.ofReal (ℓ t ((x, a), o)) * f (x.1, (x.2, (a, o))) ∂blank r t (x, a) ∂π t x.2 with hF
    have mF : Measurable F := inner_meas' t (inner_meas (q := blank r) t m1)
    have ho : ∀ (x : Θ × Past S A O t) (a : A), Measurable fun o => f (x.1, (x.2, (a, o))) := fun x a => hf.comp (Measurable.prodMk measurable_const (Measurable.prodMk measurable_const (by fun_prop)))
    have hl : ∀ (x : Θ × Past S A O t) (a : A), Measurable fun o => ENNReal.ofReal (ℓ t ((x, a), o)) := fun x a => ((mℓ t).comp measurable_prodMk_left).ennreal_ofReal
    rw [lintegral_withDensity_eq_lintegral_mul _ (mE (t + 1)) hf, lint_succ t hf]
    change _ = ∫⁻ x : Θ × Past S A O (t + 1), ENNReal.ofReal (evid ℓ (t + 1) x) * f x ∂life μ (blank r) π (t + 1)
    rw [lint_succ t mf]
    calc _ = ∫⁻ x, F x ∂life μ q π t := lintegral_congr fun x => lintegral_congr fun a => by
          rw [hq, lintegral_withDensity_eq_lintegral_mul _ (hl x a) (ho x a)]; rfl
      _ = ∫⁻ x, ENNReal.ofReal (evid ℓ t x) * F x ∂life μ (blank r) π t := by
        rw [evid_life mℓ pℓ hq t, lintegral_withDensity_eq_lintegral_mul _ (mE t) mF]; rfl
      _ = _ := lintegral_congr fun x => by
        have m2 : Measurable fun a => ∫⁻ o, ENNReal.ofReal (ℓ t ((x, a), o)) * f (x.1, (x.2, (a, o))) ∂blank r t (x, a) := by
          have h5 := (inner_meas (q := blank r) t m1).comp (measurable_prodMk_left (x := x))
          exact h5
        change ENNReal.ofReal (evid ℓ t x) * ∫⁻ a, ∫⁻ o, ENNReal.ofReal (ℓ t ((x, a), o)) * f (x.1, (x.2, (a, o))) ∂blank r t (x, a) ∂π t x.2 = _
        rw [← lintegral_const_mul _ m2]
        refine lintegral_congr fun a => ?_
        have m3 : Measurable fun o => ENNReal.ofReal (ℓ t ((x, a), o)) * f (x.1, (x.2, (a, o))) := (hl x a).mul (ho x a)
        rw [← lintegral_const_mul _ m3]
        refine lintegral_congr fun o => ?_
        rw [evid, ENNReal.ofReal_mul (evid_pos pℓ t _).le, mul_assoc]

lemma life_past {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] (t : ℕ) : (life μ q π (t + 1)).map (fun x => (x.1, x.2.1)) = life μ q π t := by
  have hp : Measurable fun x : Θ × Past S A O (t + 1) => (x.1, x.2.1) := by fun_prop
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  have hfp : Measurable fun x : Θ × Past S A O (t + 1) => f (x.1, x.2.1) := hf.comp hp
  rw [lintegral_map hf hp, lint_succ t hfp]
  simp

/-- **A life holds few nats.** Any policy, and any likeness between draws: one draw may tell of all others. `ℓ` is how much likelier what is seen is in the world than in one that shows nothing of it, and `c t` bounds the mean of its logarithm, act by act: the nats that an act shows.
`E` is any goal, a law of the draw that is good in this world, say, and `p` is the chance to be there by luck, given all that is known at the start. Then the chance to be there after `n` acts is at most `(∑ c t + 1) / log (1 / p)`. -/
theorem few_nats (mℓ : ∀ t, Measurable (ℓ t)) (pℓ : ∀ t y, 0 < ℓ t y) (hq : ∀ t y, q t y = (blank r t y).withDensity fun o => ENNReal.ofReal (ℓ t (y, o))) {n : ℕ} {c : ℕ → ℝ}
    (hi : ∀ t < n, Integrable (fun x : Θ × Past S A O (t + 1) => Real.log (ℓ t (((x.1, x.2.1), x.2.2.1), x.2.2.2))) (life (known σ κ) q π (t + 1)))
    (hc : ∀ t < n, ∫ x, Real.log (ℓ t (((x.1, x.2.1), x.2.2.1), x.2.2.2)) ∂life (known σ κ) q π (t + 1) ≤ c t)
    {E : Set (Θ × Past S A O n)} (mE : MeasurableSet E) {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) (hp : ∀ h, κ (root n h) {θ | (θ, h) ∈ E} ≤ ENNReal.ofReal p) :
    (life (known σ κ) q π n).real E ≤ (∑ t ∈ Finset.range n, c t + 1) / Real.log (1 / p) := by
  classical
  set Q := life (known σ κ) q π n with hQ
  set P0 := life (known σ κ) (blank r) π n with hP0
  have pQ : IsProbabilityMeasure Q := life_prob n
  have pP : IsProbabilityMeasure P0 := life_prob n
  -- the nats of a life are the nats of its acts
  have hlog : ∀ t ≤ n, Integrable (fun x => Real.log (evid ℓ t x)) (life (known σ κ) q π t) ∧ ∫ x, Real.log (evid ℓ t x) ∂life (known σ κ) q π t ≤ ∑ s ∈ Finset.range t, c s := fun t => by
    induction t with
    | zero => intro _; simp [evid]
    | succ t ih =>
      intro ht
      obtain ⟨i1, h1⟩ := ih (by omega)
      have hp : Measurable fun x : Θ × Past S A O (t + 1) => (x.1, x.2.1) := by fun_prop
      have ml : Measurable fun x => Real.log (evid ℓ t x) := (evid_meas mℓ t).log
      rw [← life_past t] at i1 h1
      have i2 : Integrable (fun x : Θ × Past S A O (t + 1) => Real.log (evid ℓ t (x.1, x.2.1))) (life (known σ κ) q π (t + 1)) := (integrable_map_measure ml.aestronglyMeasurable hp.aemeasurable).1 i1
      rw [integral_map hp.aemeasurable ml.aestronglyMeasurable] at h1
      have e1 : (fun x : Θ × Past S A O (t + 1) => Real.log (evid ℓ (t + 1) x)) = fun x => Real.log (evid ℓ t (x.1, x.2.1)) + Real.log (ℓ t (((x.1, x.2.1), x.2.2.1), x.2.2.2)) := by
        funext x; rw [evid, Real.log_mul (evid_pos pℓ t _).ne' (pℓ t _).ne']
      rw [e1, Finset.sum_range_succ]
      exact ⟨i2.add (hi t ht), by rw [integral_add i2 (hi t ht)]; exact add_le_add h1 (hc t ht)⟩
  obtain ⟨iL, hL⟩ := hlog n le_rfl
  set lam := Real.log (1 / p) with hlam
  have hlam0 : 0 < lam := Real.log_pos (by rw [lt_div_iff₀ hp0]; linarith)
  set w : Θ × Past S A O n → ℝ := fun x => 1 + (1 / p - 1) * E.indicator 1 x with hw
  have mI : Measurable (E.indicator (1 : Θ × Past S A O n → ℝ)) := measurable_one.indicator mE
  have mw : Measurable w := (mI.const_mul _).const_add 1
  have hP0E : P0.real E ≤ p := by
    refine ENNReal.toReal_le_of_le_ofReal hp0.le ?_
    rw [← lintegral_indicator_one mE, hP0, as_before n (measurable_one.indicator mE)]
    refine (lintegral_mono fun x => ?_).trans_eq (by rw [lintegral_const, measure_univ, mul_one])
    have h3 : MeasurableSet {θ | (θ, x.2) ∈ E} := measurable_prodMk_right mE
    calc _ = ∫⁻ θ, {θ | (θ, x.2) ∈ E}.indicator 1 θ ∂κ (root n x.2) := rfl
      _ ≤ _ := by rw [lintegral_indicator_one h3]; exact hp x.2
  have iI : ∀ (m : Measure (Θ × Past S A O n)) [IsProbabilityMeasure m], Integrable (E.indicator (1 : Θ × Past S A O n → ℝ)) m := fun m _ => (integrable_const (1 : ℝ)).indicator mE
  have mE' := (evid_meas mℓ n).ennreal_ofReal
  have hfin : ∀ᵐ x ∂P0, ENNReal.ofReal (evid ℓ n x) < ⊤ := Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top
  have e2 : (fun x => (ENNReal.ofReal (evid ℓ n x)).toReal • (w x / evid ℓ n x)) = w := by
    funext x; rw [ENNReal.toReal_ofReal (evid_pos pℓ n x).le, smul_eq_mul, mul_div_cancel₀ _ (evid_pos pℓ n x).ne']
  have iw : Integrable w P0 := (integrable_const 1).add ((iI P0).const_mul _)
  have hQP : Q = P0.withDensity fun x => ENNReal.ofReal (evid ℓ n x) := evid_life mℓ pℓ hq n
  have i3 : Integrable (fun x => w x / evid ℓ n x) Q := by
    rw [hQP, integrable_withDensity_iff_integrable_smul' mE' hfin, e2]; exact iw
  have h3 : ∫ x, w x / evid ℓ n x ∂Q ≤ 2 := by
    rw [hQP, integral_withDensity_eq_integral_toReal_smul mE' hfin, e2, hw, integral_add (integrable_const _) ((iI P0).const_mul _), integral_const_mul, integral_indicator_one mE]
    have h4 : (1 / p - 1) * P0.real E ≤ (1 / p - 1) * p := mul_le_mul_of_nonneg_left hP0E (by rw [sub_nonneg, le_div_iff₀ hp0]; linarith)
    have h5 : (1 / p - 1) * p = 1 - p := by field_simp
    simp only [integral_const, probReal_univ, smul_eq_mul, mul_one]
    linarith
  have h6 : ∀ x, lam * E.indicator 1 x ≤ Real.log (evid ℓ n x) + (w x / evid ℓ n x - 1) := fun x => by
    have he := evid_pos pℓ n x
    have hw0 : 0 < w x := by
      have : 0 ≤ (1 / p - 1) * E.indicator 1 x := mul_nonneg (by rw [sub_nonneg, le_div_iff₀ hp0]; linarith) (Set.indicator_nonneg (fun _ _ => zero_le_one) _)
      rw [hw]; beta_reduce; linarith
    have h7 := Real.log_le_sub_one_of_pos (div_pos hw0 he)
    rw [Real.log_div hw0.ne' he.ne'] at h7
    have h8 : lam * E.indicator 1 x = Real.log (w x) := by
      by_cases hx : x ∈ E <;> simp [hw, hx, hlam]
    linarith
  have h9 := integral_mono ((iI Q).const_mul lam) (iL.add (i3.sub (integrable_const 1))) h6
  rw [integral_const_mul, integral_indicator_one mE] at h9
  have h10 : ∫ x, (Real.log (evid ℓ n x) + (w x / evid ℓ n x - 1)) ∂Q = ∫ x, Real.log (evid ℓ n x) ∂Q + (∫ x, w x / evid ℓ n x ∂Q - 1) := by
    rw [integral_add iL (g := fun x => w x / evid ℓ n x - 1) (i3.sub (integrable_const 1)), integral_sub i3 (integrable_const 1)]; simp only [integral_const, probReal_univ, smul_eq_mul, mul_one]; rfl
  have h11 : lam * Q.real E ≤ ∫ x, (Real.log (evid ℓ n x) + (w x / evid ℓ n x - 1)) ∂Q := h9
  rw [le_div_iff₀ hlam0, mul_comm]
  linarith

end Nats

/-! ### How long to hold -/

section Hold
open Finset
variable {s : ℕ → ℝ} {p : ℝ} {τ : ℕ}

/-- Mean number of acts lost, of `n` that are left, from the start of a new draw. `s j` is the chance that a hold lasts at least `j` acts if nothing shows. A draw is good with chance `p`; if it is and is held for `τ` acts it shows, and is kept: nothing is lost any more. Otherwise a new draw is made. -/
noncomputable def wait (s : ℕ → ℝ) (p : ℝ) (τ : ℕ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => ∑ j ∈ range (n + 1), s (j + 1) + ∑ j : Fin n, (s (j + 1) - s (j + 2)) * (if τ ≤ j + 1 then 1 - p else 1) * wait s p τ (n - j)
decreasing_by omega

/-- **One formula for all ways to hold.** However it is decided how long a draw is held: at most (mean length of a hold) / (chance of a good draw × chance that a hold lasts long enough) acts are lost. -/
theorem wait_le (h1 : s 1 = 1) (ha : Antitone s) (h0 : ∀ j, 0 ≤ s j) (hp0 : 0 < p) (hp1 : p ≤ 1) (hτ : 0 < τ) (hs : 0 < s τ) (N : ℕ) :
    ∀ n ≤ N, wait s p τ n ≤ (∑ j ∈ range N, s (j + 1)) / (p * s τ) := by
  set W := (∑ j ∈ range N, s (j + 1)) / (p * s τ) with hW
  have hps : 0 < p * s τ := mul_pos hp0 hs
  have hW0 : 0 ≤ W := div_nonneg (sum_nonneg fun _ _ => h0 _) hps.le
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro hn
    cases n with
    | zero => rw [wait]; exact hW0
    | succ n =>
      have h2 : ∑ j ∈ range (n + 1), s (j + 1) ≤ p * s τ * W := by
        rw [hW, mul_div_cancel₀ _ hps.ne']
        exact sum_le_sum_of_subset_of_nonneg (range_subset_range.2 hn) fun _ _ _ => h0 _
      have h3 : ∑ j : Fin n, (s (j + 1) - s (j + 2)) * (if τ ≤ (j : ℕ) + 1 then 1 - p else 1) * wait s p τ (n - j) ≤ (∑ j ∈ range n, (s (j + 1) - s (j + 2)) * (if τ ≤ j + 1 then 1 - p else 1)) * W := by
        rw [sum_mul, ← Fin.sum_univ_eq_sum_range fun j => (s (j + 1) - s (j + 2)) * (if τ ≤ j + 1 then 1 - p else 1) * W]
        refine sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (ih _ (by omega) (by omega)) (mul_nonneg (sub_nonneg.2 (ha (by omega))) (by split_ifs <;> linarith))
      have h4 : ∀ m, ∑ j ∈ range m, (s (j + 1) - s (j + 2)) * (if τ ≤ j + 1 then 1 - p else 1) = 1 - s (m + 1) - if τ ≤ m + 1 then p * (s τ - s (m + 1)) else 0 := fun m => by
        induction m with
        | zero =>
          rw [sum_range_zero, h1]
          split_ifs with h
          · have : τ = 1 := by omega
            subst this; rw [h1]; ring
          · ring
        | succ m ihm =>
          rw [sum_range_succ, ihm]
          rcases lt_trichotomy τ (m + 2) with h | h | h
          · rw [ite_eq_left (by omega), ite_eq_left (by omega), ite_eq_left (by omega)]; ring
          · subst h; rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]; ring
          · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]; ring
      rw [wait]
      refine (add_le_add h2 h3).trans ?_
      rw [h4, ← add_mul]
      refine mul_le_of_le_one_left hW0 ?_
      have h5 := h0 (n + 1)
      split_ifs with h
      · nlinarith
      · have h6 : s τ ≤ s (n + 1) := ha (by omega)
        nlinarith

/-- A draw held for `τ` acts and no longer: `τ / p`. -/
theorem wait_cut (hp0 : 0 < p) (hp1 : p ≤ 1) (hτ : 0 < τ) (N : ℕ) : wait (fun j => if j ≤ τ then 1 else 0) p τ N ≤ τ / p := by
  refine (wait_le (s := fun j => if j ≤ τ then 1 else 0) (by simp; omega) (fun a b h => ?_) (fun j => by positivity) hp0 hp1 hτ (by simp) N N le_rfl).trans ?_
  · beta_reduce; split_ifs <;> first | omega | norm_num
  · simp only [le_refl, ite_true, mul_one]
    refine div_le_div_of_nonneg_right ?_ hp0.le
    rw [sum_ite, sum_const_zero, add_zero, sum_const, nsmul_eq_mul, mul_one]
    exact_mod_cast (card_le_card (t := range τ) fun j hj => by simp at hj ⊢; omega).trans_eq (card_range τ)

/-- **Nobody sets the holding time.** At each act the draw is kept with chance `k / (k + 1)`, `k` its age, so that a hold lasts at least `j` acts with chance `1 / j`. For every `τ` at once at most `(1 + log N) τ / p` acts are lost. -/
theorem wait_free (hp0 : 0 < p) (hp1 : p ≤ 1) (hτ : 0 < τ) (N : ℕ) : wait (fun j => if j = 0 then 1 else 1 / (j : ℝ)) p τ N ≤ (1 + Real.log N) * τ / p := by
  have hτ' : (0 : ℝ) < τ := by exact_mod_cast hτ
  refine (wait_le (s := fun j => if j = 0 then 1 else 1 / (j : ℝ)) (by simp) (fun a b h => ?_) (fun j => by positivity) hp0 hp1 hτ (by simp [hτ.ne', hτ']) N N le_rfl).trans ?_
  · beta_reduce
    rcases Nat.eq_zero_or_pos a with rfl | ha
    · rw [ite_eq_left rfl]
      split_ifs with h1
      · exact le_rfl
      · have hb : (1 : ℝ) ≤ b := by exact_mod_cast Nat.one_le_iff_ne_zero.2 h1
        rw [div_le_one (by linarith)]; exact hb
    · rw [ite_eq_right (by omega), ite_eq_right (by omega)]
      exact one_div_le_one_div_of_le (by exact_mod_cast ha) (by exact_mod_cast h)
  · have h1 : ∑ j ∈ range N, (if j + 1 = 0 then 1 else 1 / ((j + 1 : ℕ) : ℝ)) ≤ 1 + Real.log N := by
      induction N with
      | zero => simp
      | succ N ih =>
        rcases Nat.eq_zero_or_pos N with rfl | hN
        · simp
        have hN' : (0 : ℝ) < N := by exact_mod_cast hN
        have h2 := Real.log_le_sub_one_of_pos (x := (N : ℝ) / (N + 1)) (by positivity)
        rw [Real.log_div hN'.ne' (by positivity)] at h2
        have h3 : (N : ℝ) / (N + 1) - 1 = -(1 / ((N : ℝ) + 1)) := by field_simp; ring
        rw [sum_range_succ, ite_eq_right (by omega)]
        push_cast
        push_cast at ih
        linarith
    rw [ite_eq_right hτ.ne', show (1 + Real.log N) * τ / p = (1 + Real.log N) / (p * (1 / τ)) by field_simp]
    exact div_le_div_of_nonneg_right h1 (by positivity)
end Hold
end FewDraws
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.FewDraws.such_worlds
#print axioms Bamdp.WholeLife.FewDraws.tested
#print axioms Bamdp.WholeLife.FewDraws.few_draws
#print axioms Bamdp.WholeLife.FewDraws.few_draws_pay
#print axioms Bamdp.WholeLife.FewDraws.needed
#print axioms Bamdp.WholeLife.FewDraws.soon
#print axioms Bamdp.WholeLife.FewDraws.few_nats
#print axioms Bamdp.WholeLife.FewDraws.wait_le
#print axioms Bamdp.WholeLife.FewDraws.wait_cut
#print axioms Bamdp.WholeLife.FewDraws.wait_free
