import BamdpPractice

/-!
# Skills that must be practised: rough prices, harm, one skill moving another

`BamdpPractice` prices a skill by the least (expected loss) / (expected length) over all stretches of practice and practises a skill of least price. It takes the prices as exact,
the skills as independent, and practice as harmless. Here each of the three is loosened. `β` is the discount, `K` the number of skills, `N` the number of episodes, `β = N / (N + 1)`
when `N` is fixed, and `q = (1 + 1/N)^(N-1) < e`.

**Rough prices.** An agent starts a stretch whose true expected loss per practice is at most `y`, with `y ≤ ρ (least price) + ε`, and goes on with it to its own stopping point.
* `commits_le`: its discounted loss is at most `ρ` times that of any agent plus `(ε + δ) / (1 - β)`, that is `ε + δ` per episode. It may drop a stretch early if what is left
  of it costs at least `y` per practice, up to a debt `δ`. `commits_exists`: there is one for every `ε > 0` with `ρ = 1`, `δ = 0`.
* `rough_const`: the same for `N` episodes: `shortfall ≤ ρ (q + c) shortfall' + ρ D + q (N + 1) ((ρ - 1) F + ε + δ)`, `F` the mean least loss, `c` and `D` as below.
* `hopping`: if instead the agent looks at the estimates afresh in every episode, a factor `ρ > 1` however near 1 is enough to make it lose nearly `K` times the optimum. The skills
  are equal and known in full. The estimates favour the skill practised least, so it goes round and finishes nothing.
* `near_rested`: one model that is wrong but the same throughout does not hop. If the true losses are within a factor and an amount of a model with independent skills, the rule computed
  from the model keeps its bound with factor `l1 l2` and `(l1 e2 + e1) / (1 - β)` more. An error `e` in the loss of a practice, either way, costs `2 e` per episode.

**Skills that move each other.**
* `coupled_ratio`: equal spending (chance as 1 / predicted loss) keeps its factor `K` for any prior when the loss of a practice depends on all that was done before, if practice of other
  skills raises it by at most a factor `l` and an amount `e`: `K (l loss + N e)`. Help from other skills need not be bounded.
* `help_unseen`: the rule of least price does not survive help. Three skills, all known: one practice of the first makes the second free. A price per skill with the others held fixed does
  not see this, and the rule loses `N / 2` against 1.
* `tied_le`, `tied_const`: skills tied under the true prior, which has a density between `1 / l2` and `l1` against a prior with independent skills. The rule for that prior keeps its bound
  with a further factor `l1 l2`.

**Harm.** `Harm A c D`: loss counted from the best practice in the world, whatever a practice lost, the later practices of that skill lose at most `c` times that, but for a total of `D`.
* `harm_const`: the rule of least price loses at most `(q + c) shortfall' + D`. Harmless practice is `c = 1`, `D = 0` (`harm_mono`).
* `harm_needed`: for every `c > 1` it can lose `1 + c` times the optimum, or as near as one likes, with `D = 0`. So the factor for this rule grows with `c`, between `1 + c` and `e + c`.

What it does not say.
* `ρ` and `ε` compare true prices. A bound on how wrong a learner's forecasts are has to be turned into them.
* In `near_rested` and `coupled_ratio` what a practice shows depends only on how often that skill was practised. Only the loss may depend on the others.
* `hopping` is a worst case over estimates within the factor, not a statement about estimates with independent noise.
* No claim that anything here is new.
-/

open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice

namespace Skill
variable {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] {B : ℝ} {A : Skill E O B} {β : ℝ} [MeasurableSingletonClass O] [Countable O]
  {f : ℕ → E → ℝ} {S : ℕ → List O → Prop} {F x : ℝ}

lemma stretch_abs (h0 : 0 ≤ β) (h1 : β < 1) (hF : 0 ≤ F) (hfm : ∀ k, Measurable (f k)) (hf : ∀ k e, |f k e| ≤ F) (n : ℕ) (h : List O) :
    |stretch A β f S n h| ≤ F / (1 - β) := by
  have hb : 0 < 1 - β := by linarith
  have hC : 0 ≤ F / (1 - β) := by positivity
  induction n generalizing h with
  | zero => simpa [stretch] using hC
  | succ n ih =>
    have hn := stretch_nice (A := A) (S := S) h0 hF hfm hf n h
    have h2 : ∀ e, |f h.length e + β * (if S n (A.out h.length e :: h) then stretch A β f S n (A.out h.length e :: h) else 0)| ≤ F / (1 - β) := by
      intro e
      have h3 : |if S n (A.out h.length e :: h) then stretch A β f S n (A.out h.length e :: h) else 0| ≤ F / (1 - β) := by
        split_ifs; · exact ih _
        · simpa using hC
      calc _ ≤ F + β * (F / (1 - β)) := (abs_add_le _ _).trans (add_le_add (hf _ _) (by rw [abs_mul, abs_of_nonneg h0]; exact mul_le_mul_of_nonneg_left h3 h0))
        _ = _ := by field_simp; ring
    have h3 := avg_le (A := A) hn (Nice.const 0) hC (fun e => by simpa using (abs_le.1 (h2 e)).2) h
    have h4 := avg_le (A := A) (Nice.const 0) hn hC (fun e => by linarith [(abs_le.1 (h2 e)).1]) h
    have h5 := avg_const (A := A) le_rfl h
    rw [abs_le, stretch]; constructor <;> linarith [h5.1, h5.2]

lemma stretch_nonneg (h0 : 0 ≤ β) (hF : 0 ≤ F) (hfm : ∀ k, Measurable (f k)) (hf : ∀ k e, 0 ≤ f k e ∧ f k e ≤ F) (n : ℕ) (h : List O) :
    0 ≤ stretch A β f S n h := by
  induction n generalizing h with
  | zero => exact le_rfl
  | succ n ih =>
    have hn := stretch_nice (A := A) (S := S) h0 hF hfm (fun k e => by rw [abs_of_nonneg (hf k e).1]; exact (hf k e).2) n h
    have h4 := avg_le (A := A) (Nice.const 0) hn le_rfl (fun e => by
      have h5 : 0 ≤ if S n (A.out h.length e :: h) then stretch A β f S n (A.out h.length e :: h) else 0 := by
        split_ifs; · exact ih _
        · exact le_rfl
      have := mul_nonneg h0 h5; have := (hf h.length e).1; linarith) h
    have h5 := avg_const (A := A) le_rfl h
    rw [stretch]; linarith [h5.2]
end Skill

/-! ### Rough prices: finish what was started -/

/-- A stretch in progress: the skill, when to go on (as in `Skill.stretch`), and how many practices are allowed after the next one. -/
structure Plan (I O : Type*) where
  skill : I
  go : ℕ → List O → Prop
  left : ℕ

section Rough
variable {I O : Type*} [Fintype I] [MeasurableSpace O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} (A : ∀ i, Skill (E i) O B) (β : ℝ)

/-- The least price of any skill. -/
noncomputable def minPrice (H : List (I × O)) : ℝ := ⨅ i, (A i).price β (about i H)

/-- Expected loss of the rest of the stretch, the next practice included, minus `y` for each of its expected practices. -/
noncomputable def worth (p : Plan I O) (y : ℝ) (H : List (I × O)) : ℝ :=
  (A p.skill).stretch β (A p.skill).loss p.go (p.left + 1) (about p.skill H) - y * (A p.skill).stretch β (fun _ _ => 1) p.go (p.left + 1) (about p.skill H)

/-- The same after the next practice, if that shows what makes the history of the skill `h`. -/
noncomputable def owed (p : Plan I O) (y : ℝ) (h : List O) : ℝ :=
  if p.go p.left h then (A p.skill).stretch β (A p.skill).loss p.go p.left h - y * (A p.skill).stretch β (fun _ _ => 1) p.go p.left h else 0

/-- A stretch that may be started: its expected loss per practice is at most `y`, and `y` is at most `ρ` times the least price plus `ε`. -/
structure Fresh (ρ ε : ℝ) (p : Plan I O) (y : ℝ) (H : List (I × O)) : Prop where
  nonneg : 0 ≤ y
  good : worth A β p y H ≤ 0
  near : y ≤ ρ * minPrice A β H + ε

/-- An agent that starts roughly best stretches and finishes them. It may drop a stretch when what is left of it costs as much per practice as the whole was taken
for, up to a debt `δ`. Prices are looked at only when a stretch starts. -/
structure Commits (ρ ε δ : ℝ) (pl : List (I × O) → Plan I O) (y : List (I × O) → ℝ) : Prop where
  start : Fresh A β ρ ε (pl []) (y []) []
  step : ∀ H o, ((pl H).go (pl H).left (o :: about (pl H).skill H) ∧ (pl H).left ≠ 0 ∧
      pl (((pl H).skill, o) :: H) = ⟨(pl H).skill, (pl H).go, (pl H).left - 1⟩ ∧ y (((pl H).skill, o) :: H) = y H) ∨
    (Fresh A β ρ ε (pl (((pl H).skill, o) :: H)) (y (((pl H).skill, o) :: H)) (((pl H).skill, o) :: H) ∧ -δ ≤ owed A β (pl H) (y H) (o :: about (pl H).skill H))

/-- The highest least price there has been. -/
noncomputable def lowMin : List (I × O) → ℝ
  | [] => 0
  | _ :: H => max (lowMin H) (minPrice A β H)

variable {A} {β} [MeasurableSingletonClass O] [Countable O]

lemma minPrice_le (H : List (I × O)) (i : I) : minPrice A β H ≤ (A i).price β (about i H) := ciInf_le (Set.finite_range _).bddBelow i

section
variable (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B)
include h0 h1 hB

lemma minPrice_mem [Nonempty I] (H : List (I × O)) : 0 ≤ minPrice A β H ∧ minPrice A β H ≤ B := by
  obtain ⟨i⟩ := ‹Nonempty I›
  exact ⟨le_ciInf fun i => (Skill.price_mem h0 h1 hB _).1, (minPrice_le H i).trans (Skill.price_mem h0 h1 hB _).2⟩

lemma lowMin_mem [Nonempty I] (H : List (I × O)) : 0 ≤ lowMin A β H ∧ lowMin A β H ≤ B := by
  induction H with
  | nil => exact ⟨le_rfl, hB⟩
  | cons e H ih => exact ⟨ih.1.trans (le_max_left _ _), max_le ih.2 (minPrice_mem h0 h1 hB _).2⟩

/-- In every world: the highest least prices along the play of any agent `r` are at most what any agent `σ` is charged. -/
lemma lowMin_le_fee (r σ : List (I × O) → I) (ω : ∀ i, E i) (n : ℕ) :
    ∑ t ∈ Finset.range n, β ^ t * lowMin A β (hist (shows A) r ω (t + 1)) ≤ ∑ t ∈ Finset.range n, β ^ t * fee A β σ (hist (shows A) σ ω t) := by
  have h2 := sum_discount h0 h1.le (x := fun t => fee A β σ (hist (shows A) σ ω t) - lowMin A β (hist (shows A) r ω (t + 1))) (fun T => ?_) n
  · simp only [mul_sub, Finset.sum_sub_distrib] at h2; linarith
  rw [Finset.sum_sub_distrib, sub_nonneg]
  refine sum_ge_of_rank T _ (Finset.card_range T) fun t ht => ?_
  clear ht
  have hex : lowMin A β (hist (shows A) r ω (t + 1)) = 0 ∨ ∃ s ≤ t, lowMin A β (hist (shows A) r ω (t + 1)) = minPrice A β (hist (shows A) r ω s) := by
    induction t with
    | zero =>
      rcases max_choice (lowMin A β (hist (shows A) r ω 0)) (minPrice A β (hist (shows A) r ω 0)) with h | h
      · exact Or.inl h
      · exact Or.inr ⟨0, le_rfl, h⟩
    | succ t ih =>
      rcases max_choice (lowMin A β (hist (shows A) r ω (t + 1))) (minPrice A β (hist (shows A) r ω (t + 1))) with h | h
      · have h3 : lowMin A β (hist (shows A) r ω (t + 1 + 1)) = lowMin A β (hist (shows A) r ω (t + 1)) := h
        rw [h3]; exact ih.imp id fun ⟨s, hs, h4⟩ => ⟨s, hs.trans t.le_succ, h4⟩
      · exact Or.inr ⟨t + 1, le_rfl, h⟩
  rcases hex with h3 | ⟨s0, hs0, h3⟩
  · rw [Finset.filter_eq_empty_iff.2]; · simp
    intro s _; rw [h3, not_lt]; exact (top_mem h0 h1 hB _ _).1.trans (le_max_left _ _)
  · refine le_trans (Finset.card_le_card ?_) ((count_within (A := A) σ ω (fun i => tries i (hist (shows A) r ω s0)) T).trans_le
      ((Finset.sum_le_sum fun i _ => min_le_left _ _).trans (by rw [sum_tries, hist_length]; exact hs0)))
    refine Finset.monotone_filter_right _ fun s _ hs => ?_
    by_contra h4
    rw [not_lt] at h4
    refine absurd hs (not_lt.2 ?_)
    rw [h3]
    refine (minPrice_le _ (σ (hist (shows A) σ ω s))).trans ?_
    rw [fee, about_hist, about_hist]
    exact (le_max_right _ _).trans (top_mono (β := β) (A _) (ω _) (Nat.succ_le_succ h4))

/-- Fees over a life are at most the loss. -/
lemma fee_total (σ : List (I × O) → I) (n : ℕ) :
    ∑ t ∈ Finset.range n, β ^ t * ∫ ω, fee A β σ (hist (shows A) σ ω t) ∂prior A ≤ ∑ t ∈ Finset.range n, β ^ t * lossAt A σ t := by
  set Q : List (I × O) → ℝ := fun H => ∑ i, (A i).debt β ((A i).top β (about i H)) (about i H) with hQ
  have hQb : ∀ H, |Q H| ≤ _ := fun H => pot_abs (A := A) h0 h1 hB (fun i => top_mem h0 h1 hB i (about i H)) H
  have ns := fun t => step_nice (A := A) h0 h1 hB σ t hQb (fee_abs (A := A) h0 h1 hB σ)
  have k1 := telescope (β := β) (x := fun t => lossAt A σ t) (f := fun t => ∫ ω, fee A β σ (hist (shows A) σ ω t) ∂prior A)
    (p := fun t => ∫ ω, Q (hist (shows A) σ ω t) ∂prior A) h0 (fun t => by
      have h2 := fee_step (A := A) h0 h1 hB σ t
      rw [integral_sub (((ns t).1.sub (ns t).2.1).add ((ns (t + 1)).2.2.smul β)).int (ns t).2.2.int,
        integral_add ((ns t).1.sub (ns t).2.1).int ((ns (t + 1)).2.2.smul β).int, integral_sub (ns t).1.int (ns t).2.1.int, integral_const_mul] at h2
      exact h2) n
  have k5 : ∫ ω, Q (hist (shows A) σ ω 0) ∂prior A = 0 := by simp [hist, hQ, about, Skill.top, Skill.debt_zero h0 h1]
  have k6 : ∫ ω, Q (hist (shows A) σ ω n) ∂prior A ≤ 0 :=
    integral_nonpos fun ω => (debt_sum_bound (A := A) h0 h1 hB (fun i => top_mem h0 h1 hB i _) _).2
  rw [k5] at k1
  nlinarith [mul_le_mul_of_nonneg_left k6 (pow_nonneg h0 n)]

variable {ρ ε δ : ℝ} {pl : List (I × O) → Plan I O} {y : List (I × O) → ℝ}

lemma worth_abs {Y : ℝ} (p : Plan I O) {y : ℝ} (hy : 0 ≤ y ∧ y ≤ Y) (H : List (I × O)) : |worth A β p y H| ≤ (B + Y) / (1 - β) := by
  have hb : 0 < 1 - β := by linarith
  have h2 := Skill.stretch_abs (A := A p.skill) (S := p.go) h0 h1 hB (A p.skill).loss_meas (fun k e => by
    rw [abs_of_nonneg ((A p.skill).loss_nonneg k e)]; exact (A p.skill).loss_le k e) (p.left + 1) (about p.skill H)
  have h3 := Skill.stretch_abs (A := A p.skill) (S := p.go) (f := fun _ _ => 1) h0 h1 zero_le_one (fun _ => measurable_const) (fun _ _ => by simp) (p.left + 1) (about p.skill H)
  refine (abs_sub _ _).trans ?_
  rw [add_div, abs_mul, abs_of_nonneg hy.1]
  refine add_le_add h2 ((mul_le_mul hy.2 h3 (abs_nonneg _) (hy.1.trans hy.2)).trans (le_of_eq (by ring)))

/-- Along the play the price paid is within the promised distance of the highest least price so far. -/
lemma commits_level [Nonempty I] (hρ : 0 ≤ ρ) (hc : Commits A β ρ ε δ pl y) (ω : ∀ i, E i) (t : ℕ) :
    0 ≤ y (hist (shows A) (fun H => (pl H).skill) ω t) ∧
      y (hist (shows A) (fun H => (pl H).skill) ω t) ≤ ρ * lowMin A β (hist (shows A) (fun H => (pl H).skill) ω (t + 1)) + ε := by
  induction t with
  | zero =>
    exact ⟨hc.start.nonneg, hc.start.near.trans (by
      have := mul_le_mul_of_nonneg_left (le_max_right (lowMin A β ([] : List (I × O))) (minPrice A β [])) hρ
      change _ ≤ ρ * max (lowMin A β []) (minPrice A β []) + ε; linarith)⟩
  | succ t ih =>
    set H := hist (shows A) (fun H => (pl H).skill) ω t
    obtain ⟨o, ho⟩ : ∃ o, hist (shows A) (fun H => (pl H).skill) ω (t + 1) = ((pl H).skill, o) :: H := ⟨_, rfl⟩
    have h2 : lowMin A β (hist (shows A) (fun H => (pl H).skill) ω (t + 1 + 1)) =
        max (lowMin A β (hist (shows A) (fun H => (pl H).skill) ω (t + 1))) (minPrice A β (hist (shows A) (fun H => (pl H).skill) ω (t + 1))) := rfl
    rcases hc.step H o with ⟨-, -, -, h3⟩ | ⟨h3, -⟩
    · rw [h2]
      have := mul_le_mul_of_nonneg_left (le_max_left (lowMin A β (hist (shows A) (fun H => (pl H).skill) ω (t + 1)))
        (minPrice A β (hist (shows A) (fun H => (pl H).skill) ω (t + 1)))) hρ
      rw [ho] at this ⊢; rw [h3]
      rw [ho] at ih; exact ⟨ih.1, by linarith [ih.2]⟩
    · rw [h2]
      have := mul_le_mul_of_nonneg_left (le_max_right (lowMin A β (hist (shows A) (fun H => (pl H).skill) ω (t + 1)))
        (minPrice A β (hist (shows A) (fun H => (pl H).skill) ω (t + 1)))) hρ
      rw [ho] at this ⊢
      exact ⟨h3.nonneg, h3.near.trans (by linarith)⟩

end

/-- Bounded prices, so that the levels can be averaged. -/
noncomputable def clip (Y y : ℝ) : ℝ := max 0 (min Y y)

/-- An agent that starts stretches within a factor `ρ` and an amount `ε` of the least price, and finishes them up to a debt `δ`, loses at most `ρ` times what any
agent loses, plus `ε + δ` per episode. Discounted; the last term vanishes with `n`. -/
theorem commits_le (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {ρ ε δ : ℝ} (hρ : 0 ≤ ρ) (hε : 0 ≤ ε) (hδ : 0 ≤ δ)
    {pl : List (I × O) → Plan I O} {y : List (I × O) → ℝ} (hc : Commits A β ρ ε δ pl y) (σ : List (I × O) → I) (n : ℕ) :
    ∑ t ∈ Finset.range n, β ^ t * lossAt A (fun H => (pl H).skill) t ≤
      ρ * ∑ t ∈ Finset.range n, β ^ t * lossAt A σ t + (ε + δ) / (1 - β) + β ^ n * ((B + (ρ * B + ε)) / (1 - β)) := by
  have : Nonempty I := ⟨σ []⟩
  have hb : 0 < 1 - β := by linarith
  set r : List (I × O) → I := fun H => (pl H).skill with hr
  set Y := ρ * B + ε with hY
  have hY0 : 0 ≤ Y := by positivity
  have hcl : ∀ z, 0 ≤ clip Y z ∧ clip Y z ≤ Y := fun z => ⟨le_max_left _ _, max_le hY0 (min_le_left _ _)⟩
  have hlev := commits_level (A := A) h0 h1 hB hρ hc
  have hlB := lowMin_mem (A := A) h0 h1 hB
  have hid : ∀ ω t, clip Y (y (hist (shows A) r ω t)) = y (hist (shows A) r ω t) := by
    intro ω t
    have h2 := hlev ω t
    have h3 : y (hist (shows A) r ω t) ≤ Y := h2.2.trans (by
      have := mul_le_mul_of_nonneg_left (hlB (hist (shows A) (fun H => (pl H).skill) ω (t + 1))).2 hρ; rw [hY]; linarith)
    rw [clip, min_eq_right h3, max_eq_right h2.1]
  set P : List (I × O) → ℝ := fun H => worth A β (pl H) (clip Y (y H)) H with hP
  have hPb : ∀ H, |P H| ≤ _ := fun H => worth_abs (A := A) h0 h1 hB (pl H) (hcl (y H)) H
  have hyb : ∀ H, |clip Y (y H)| ≤ Y := fun H => by rw [abs_of_nonneg (hcl _).1]; exact (hcl _).2
  have nr := fun t => step_nice (A := A) h0 h1 hB r t hPb hyb
  have nl := fun t => step_nice (A := A) h0 h1 hB r t hPb (ch := lowMin A β) (D := B) fun H => by rw [abs_of_nonneg (hlB H).1]; exact (hlB H).2
  have nf := fun t => step_nice (A := A) h0 h1 hB σ t (Φ := fun _ => 0) (C := 0) (by simp) (fee_abs (A := A) h0 h1 hB σ)
  -- one episode
  have hstep : ∀ t, 0 ≤ ∫ ω, (δ - (paid (shows A) (loses A) r ω t - clip Y (y (hist (shows A) r ω t)) + β * P (hist (shows A) r ω (t + 1)) - P (hist (shows A) r ω t))) ∂prior A := by
    intro t
    refine by_history r t ((Nice.const δ).sub ((((nr t).1.sub (nr t).2.1).add ((nr (t + 1)).2.2.smul β)).sub (nr t).2.2)) fun ω0 => ?_
    set H := hist (shows A) r ω0 t with hH
    set p := pl H with hp
    have hφ : ∀ h, |owed A β p (clip Y (y H)) h| ≤ (B + Y) / (1 - β) := by
      intro h
      rw [owed]; split_ifs
      · have h2 := Skill.stretch_abs (A := A p.skill) (S := p.go) h0 h1 hB (A p.skill).loss_meas (fun k e => by
          rw [abs_of_nonneg ((A p.skill).loss_nonneg k e)]; exact (A p.skill).loss_le k e) p.left h
        have h3 := Skill.stretch_abs (A := A p.skill) (S := p.go) (f := fun _ _ => 1) h0 h1 zero_le_one (fun _ => measurable_const) (fun _ _ => by simp) p.left h
        refine (abs_sub _ _).trans ?_
        rw [add_div, abs_mul, abs_of_nonneg (hcl _).1]
        exact add_le_add h2 ((mul_le_mul (hcl _).2 h3 (abs_nonneg _) hY0).trans (le_of_eq (by ring)))
      · rw [abs_zero]; positivity
    have hP1 : P H = (A p.skill).next β (owed A β p (clip Y (y H))) (clip Y (y H)) (about p.skill H) := by
      rw [hP]; exact Skill.stretch_sub h0 hB _ _
    have h2 := step_mean (A := A) (β := -β) r ω0 t (φ := fun h => -owed A β p (clip Y (y H)) h) (x := clip Y (y H)) (c := -P H) (by simpa using hφ) (i := p.skill)
    have h3 : (A p.skill).next (-β) (fun h => -owed A β p (clip Y (y H)) h) (clip Y (y H)) (about p.skill H) = P H := by
      rw [hP1, Skill.next, Skill.next]; congr 1; funext e; ring
    rw [← hH, h3, add_neg_cancel, mul_zero] at h2
    have hm : MeasurableSet {ω | hist (shows A) r ω t = hist (shows A) r ω0 t} := by rw [cell_eq]; exact box_meas _
    rw [← neg_nonpos, ← integral_neg]
    refine le_trans (setIntegral_mono_on ?_ ?_ hm fun ω hω => ?_) h2.le
    · exact ((Nice.const δ).sub ((((nr t).1.sub (nr t).2.1).add ((nr (t + 1)).2.2.smul β)).sub (nr t).2.2)).neg.int.integrableOn
    · refine Integrable.integrableOn ?_
      have hn := Skill.nice_step (A := A p.skill) (β := -β) (φ := fun h => -owed A β p (clip Y (y H)) h) (by simpa using hφ) (clip Y (y H)) (about p.skill H)
      rw [about_length] at hn
      have hn' : Nice fun ω : ∀ i, E i => loses A p.skill (tries p.skill H) ω - clip Y (y H) +
          -β * -owed A β p (clip Y (y H)) (shows A p.skill (tries p.skill H) ω :: about p.skill H) := ⟨hn.1.comp (measurable_pi_apply p.skill), hn.2.imp fun C h e => h _⟩
      exact (hn'.add (Nice.const _)).int
    · have hω : hist (shows A) r ω t = H := hω
      have h4 : paid (shows A) (loses A) r ω t = loses A p.skill (tries p.skill H) ω := by rw [paid, hω]
      obtain ⟨o, ho, ho'⟩ : ∃ o, hist (shows A) r ω (t + 1) = (p.skill, o) :: H ∧ o = shows A p.skill (tries p.skill H) ω := by
        refine ⟨_, ?_, rfl⟩; rw [hist, hω]
      have hyH : clip Y (y H) = y H := by rw [← hω]; exact hid ω t
      have h5 : P (hist (shows A) r ω (t + 1)) ≤ owed A β p (clip Y (y H)) (o :: about p.skill H) + δ := by
        have hy' := hid ω (t + 1)
        rw [ho] at hy'
        rw [ho, hP]; dsimp only; rw [hy', hyH]
        rcases hc.step H o with ⟨h6, h7, h8, h9⟩ | ⟨h6, h7⟩
        · rw [h8, h9, owed, ite_eq_left h6, worth]
          dsimp only
          rw [Nat.sub_add_cancel (Nat.one_le_iff_ne_zero.2 h7), about_self]; linarith
        · linarith [h6.good]
      have h6 : β * P (hist (shows A) r ω (t + 1)) ≤ β * owed A β p (clip Y (y H)) (o :: about p.skill H) + δ := by
        have := mul_le_mul_of_nonneg_left h5 h0; nlinarith
      rw [h4, hω, ← ho']; linarith
  have k1 := telescope (β := β) (x := fun t => -lossAt A r t) (f := fun t => -∫ ω, clip Y (y (hist (shows A) r ω t)) ∂prior A - δ)
    (p := fun t => -∫ ω, P (hist (shows A) r ω t) ∂prior A) h0 (fun t => by
      have h2 := hstep t
      rw [integral_sub (Nice.const δ).int ((((nr t).1.sub (nr t).2.1).add ((nr (t + 1)).2.2.smul β)).sub (nr t).2.2).int,
        integral_sub (((nr t).1.sub (nr t).2.1).add ((nr (t + 1)).2.2.smul β)).int (nr t).2.2.int,
        integral_add ((nr t).1.sub (nr t).2.1).int ((nr (t + 1)).2.2.smul β).int, integral_sub (nr t).1.int (nr t).2.1.int, integral_const_mul] at h2
      have h3 : lossAt A r t = ∫ ω, paid (shows A) (loses A) r ω t ∂prior A := rfl
      rw [← h3] at h2; simp at h2; linarith) n
  have hgeo : ∑ t ∈ Finset.range n, β ^ t ≤ 1 / (1 - β) := by
    rw [one_div, ← tsum_geometric_of_lt_one h0 h1]
    exact (summable_geometric_of_lt_one h0 h1).sum_le_tsum _ fun t _ => pow_nonneg h0 t
  have k2 : ∑ t ∈ Finset.range n, β ^ t * ∫ ω, clip Y (y (hist (shows A) r ω t)) ∂prior A ≤
      ρ * ∑ t ∈ Finset.range n, β ^ t * ∫ ω, lowMin A β (hist (shows A) r ω (t + 1)) ∂prior A + ε * ∑ t ∈ Finset.range n, β ^ t := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun t _ => ?_
    have h2 := integral_mono (μ := prior A) (nr t).2.1.int (((nl (t + 1)).2.1.smul ρ).add (Nice.const ε)).int fun ω => by
      dsimp only; rw [hid ω t]; exact (hlev ω t).2
    rw [integral_add ((nl (t + 1)).2.1.smul ρ).int (Nice.const ε).int, integral_const_mul] at h2
    simp only [integral_const, probReal_univ, one_smul] at h2
    calc _ ≤ β ^ t * (ρ * ∫ ω, lowMin A β (hist (shows A) r ω (t + 1)) ∂prior A + ε) := mul_le_mul_of_nonneg_left h2 (pow_nonneg h0 t)
      _ = _ := by ring
  have k3 : ∑ t ∈ Finset.range n, β ^ t * ∫ ω, lowMin A β (hist (shows A) r ω (t + 1)) ∂prior A ≤
      ∑ t ∈ Finset.range n, β ^ t * ∫ ω, fee A β σ (hist (shows A) σ ω t) ∂prior A := by
    simp only [← integral_const_mul]
    rw [← integral_finsetSum _ fun t _ => ((nl (t + 1)).2.1.smul _).int, ← integral_finsetSum _ fun t _ => ((nf t).2.1.smul _).int]
    exact integral_mono (Nice.sum fun t _ => (nl (t + 1)).2.1.smul _).int (Nice.sum fun t _ => (nf t).2.1.smul _).int
      fun ω => lowMin_le_fee h0 h1 hB r σ ω n
  have k4 : ∫ ω, P (hist (shows A) r ω 0) ∂prior A ≤ 0 := by
    refine integral_nonpos fun ω => ?_
    have h2 := hid ω 0
    change worth A β (pl []) (clip Y (y [])) [] ≤ 0
    rw [show clip Y (y []) = y [] from h2]; exact hc.start.good
  have k7 : -((B + Y) / (1 - β)) ≤ ∫ ω, P (hist (shows A) r ω n) ∂prior A := by
    have := integral_mono (μ := prior A) (Nice.const _).int (nr n).2.2.int fun ω => (abs_le.1 (hPb (hist (shows A) r ω n))).1
    simpa using this
  have hbn := mul_le_mul_of_nonneg_left k7 (pow_nonneg h0 n)
  have k8 := mul_le_mul_of_nonneg_left (k3.trans (fee_total (A := A) h0 h1 hB σ n)) hρ
  have k9 := mul_le_mul_of_nonneg_left hgeo (add_nonneg hε hδ)
  simp only [mul_neg, mul_sub, Finset.sum_neg_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul] at k1
  rw [mul_one_div] at k9
  nlinarith

/-- There is such an agent for every `ε > 0`, with `ρ = 1` and no debt. -/
theorem commits_exists [Nonempty I] (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {ε : ℝ} (hε : 0 < ε) : ∃ pl y, Commits A β 1 ε 0 pl y := by
  have hf : ∀ H : List (I × O), ∃ p : Plan I O, Fresh A β 1 ε p (minPrice A β H + ε) H := by
    intro H
    obtain ⟨i, hi⟩ := exists_eq_ciInf_of_finite (f := fun i => (A i).price β (about i H))
    have hm := minPrice_mem (A := A) h0 h1 hB H
    have hi : (A i).price β (about i H) = minPrice A β H := hi
    have ht : ∀ S n, 0 ≤ (A i).stretch β (fun _ _ => 1) S n (about i H) := fun S n =>
      Skill.stretch_nonneg h0 zero_le_one (fun _ => measurable_const) (fun _ _ => ⟨zero_le_one, le_rfl⟩) n _
    rcases lt_or_ge (minPrice A β H) B with h2 | h2
    · obtain ⟨S, n, h3⟩ := Skill.price_tight (A := A i) (x := min (minPrice A β H + ε) B) h0 h1 hB (h := about i H) (by rw [hi]; exact lt_min (by linarith) h2) (min_le_right _ _)
      refine ⟨⟨i, S, n⟩, by linarith [hm.1], ?_, by linarith⟩
      have := mul_le_mul_of_nonneg_right (min_le_left (minPrice A β H + ε) B) (ht S (n + 1))
      rw [worth]; dsimp only; linarith
    · refine ⟨⟨i, fun _ _ => True, 0⟩, by linarith [hm.1], ?_, by linarith⟩
      rw [worth]; dsimp only
      rw [Skill.stretch_sub h0 hB]
      have h3 := Skill.avg_le (A := A i) (Skill.nice_step (A := A i) (β := β) (φ := fun _ => 0) (C := 0) (by simp) (minPrice A β H + ε) (about i H)) (Nice.const 0) le_rfl
        (fun e => by have := (A i).loss_le (about i H).length e; simp; linarith) (about i H)
      have h4 := (Skill.avg_const (A := A i) le_rfl (about i H)).1
      rw [Skill.next]; simp only [Skill.stretch, mul_zero, sub_self, ite_self] at h3 ⊢; linarith
  choose fr hfr using hf
  let st : List (I × O) → Plan I O × ℝ := fun H => List.rec (motive := fun _ => Plan I O × ℝ) (fr [], minPrice A β [] + ε)
    (fun e H s => if s.1.go s.1.left (e.2 :: about s.1.skill H) ∧ s.1.left ≠ 0 then (⟨s.1.skill, s.1.go, s.1.left - 1⟩, s.2) else (fr (e :: H), minPrice A β (e :: H) + ε)) H
  refine ⟨fun H => (st H).1, fun H => (st H).2, hfr [], fun H o => ?_⟩
  have h2 : st (((st H).1.skill, o) :: H) = if (st H).1.go (st H).1.left (o :: about (st H).1.skill H) ∧ (st H).1.left ≠ 0 then
      (⟨(st H).1.skill, (st H).1.go, (st H).1.left - 1⟩, (st H).2) else (fr (((st H).1.skill, o) :: H), minPrice A β (((st H).1.skill, o) :: H) + ε) := rfl
  by_cases h3 : (st H).1.go (st H).1.left (o :: about (st H).1.skill H) ∧ (st H).1.left ≠ 0
  · left; rw [h2, ite_eq_left h3]; exact ⟨h3.1, h3.2, rfl, rfl⟩
  · right; rw [h2, ite_eq_right h3]
    refine ⟨hfr _, ?_⟩
    rw [owed]; split_ifs with h4
    · have h5 : (st H).1.left = 0 := by by_contra h6; exact h3 ⟨h4, h6⟩
      rw [h5]; simp [Skill.stretch]
    · simp

end Rough


/-! ### Known courses -/

/-- A skill whose practice number `k` surely loses `a k`. -/
noncomputable def course (B : ℝ) (a : ℕ → ℝ) (ha : ∀ k, 0 ≤ a k ∧ a k ≤ B) : Skill Unit Unit B where
  law := Measure.dirac ()
  prob := inferInstance
  out _ _ := ()
  loss k _ := a k
  out_meas _ := measurable_const
  loss_meas _ := measurable_const
  loss_nonneg k _ := (ha k).1
  loss_le k _ := (ha k).2

section Course
variable {B : ℝ} {a : ℕ → ℝ} {ha : ∀ k, 0 ≤ a k ∧ a k ≤ B} {β : ℝ}

lemma course_at (h : List Unit) : (course B a ha).at_ h = Set.univ := by
  induction h with
  | nil => rfl
  | cons o h ih => rw [Skill.at_, ih]; ext; simp

lemma course_avg (h : List Unit) (f : Unit → ℝ) : (course B a ha).avg h f = f () := by
  rw [Skill.avg, course_at]; simp [course]

/-- The price is at least `x` if every practice from now on loses at least `x`. -/
lemma course_price_ge (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {x : ℝ} (hxB : x ≤ B) {h : List Unit}
    (hx : ∀ k, h.length ≤ k → x ≤ a k) : x ≤ (course B a ha).price β h := by
  by_contra h2
  obtain ⟨S, n, h3⟩ := Skill.price_tight h0 h1 hB (not_le.1 h2) hxB
  refine absurd h3 (not_lt.2 ?_)
  have key : ∀ n h', h.length ≤ h'.length → x * (course B a ha).stretch β (fun _ _ => 1) S n h' ≤ (course B a ha).stretch β (course B a ha).loss S n h' := by
    intro n
    induction n with
    | zero => intro h' _; simp [Skill.stretch]
    | succ n ih =>
      intro h' hl
      rw [Skill.stretch, Skill.stretch, course_avg, course_avg]
      have h4 := ih ((course B a ha).out h'.length () :: h') (by simp; omega)
      have h5 : x ≤ (course B a ha).loss h'.length () := hx _ hl
      split_ifs
      · nlinarith [mul_le_mul_of_nonneg_left h4 h0]
      · simpa using h5
  exact key _ _ le_rfl

lemma course_price_le (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) (h : List Unit) : (course B a ha).price β h ≤ a h.length := by
  have := Skill.price_mul_le (A := course B a ha) h0 h1 hB (fun _ _ => False) 1 h
  rw [Skill.stretch, Skill.stretch, course_avg, course_avg] at this
  simpa [Skill.stretch, course] using this
end Course

/-- Loses `V` in each of the first `M` practices and nothing after. -/
noncomputable def invest (V : ℝ) (hV : 0 ≤ V) (M : ℕ) : Skill Unit Unit V :=
  course V (fun k => if k < M then V else 0) fun k => by split_ifs <;> simp [hV]

/-- Its price after `h`: what is left of the investment, spread over the rest of a discounted life. -/
lemma invest_price {V : ℝ} (hV : 0 ≤ V) {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1) (M : ℕ) (h : List Unit) :
    (invest V hV M).price β h = V * (1 - β ^ (M - h.length)) := by
  have hb : 0 < 1 - β := by linarith
  have hp : ∀ m, 0 ≤ β ^ m ∧ β ^ m ≤ 1 := fun m => ⟨pow_nonneg h0 m, pow_le_one₀ h0 h1.le⟩
  refine le_antisymm ?_ ?_
  · -- practise for ever
    have h2 : ∀ n h', (invest V hV M).stretch β (invest V hV M).loss (fun _ _ => True) n h' ≤ V * (1 - β ^ (M - h'.length)) / (1 - β) ∧
        (invest V hV M).stretch β (fun _ _ => 1) (fun _ _ => True) n h' = (1 - β ^ n) / (1 - β) := by
      intro n
      induction n with
      | zero => intro h'; simp only [Skill.stretch, pow_zero, sub_self, zero_div, and_true]; exact div_nonneg (mul_nonneg hV (by linarith [(hp (M - h'.length)).2])) hb.le
      | succ n ih =>
        intro h'
        have ih' := ih (() :: h')
        rw [Skill.stretch, Skill.stretch, invest, course_avg, course_avg]
        rw [invest] at ih'
        simp only [ite_true]
        change (if h'.length < M then V else 0) + β * Skill.stretch _ β _ _ n (() :: h') ≤ _ ∧ 1 + β * Skill.stretch _ β _ _ n (() :: h') = _
        refine ⟨?_, by rw [ih'.2, pow_succ]; field_simp; ring⟩
        have h3 := mul_le_mul_of_nonneg_left ih'.1 h0
        rw [List.length_cons] at h3
        split_ifs with h4
        · obtain ⟨m, hm⟩ : ∃ m, M - h'.length = m + 1 := ⟨M - h'.length - 1, by omega⟩
          rw [show M - (h'.length + 1) = m by omega] at h3
          rw [hm, pow_succ]
          refine (add_le_add le_rfl h3).trans (le_of_eq ?_); field_simp; ring
        · rw [show M - (h'.length + 1) = 0 by omega] at h3
          rw [show M - h'.length = 0 by omega]; simpa using h3
    have h3 : ∀ n, (invest V hV M).price β h * ((1 - β ^ n) / (1 - β)) ≤ V * (1 - β ^ (M - h.length)) / (1 - β) := fun n => by
      rw [← (h2 n h).2]; exact (Skill.price_mul_le h0 h1 hV _ n h).trans (h2 n h).1
    have h4 : Tendsto (fun n => (invest V hV M).price β h * ((1 - β ^ n) / (1 - β))) atTop (𝓝 ((invest V hV M).price β h * ((1 - 0) / (1 - β)))) :=
      (((tendsto_pow_atTop_nhds_zero_of_lt_one h0 h1).const_sub 1).div_const _).const_mul _
    have h5 := le_of_tendsto' h4 h3
    rw [sub_zero, mul_one_div, div_le_div_iff_of_pos_right hb] at h5; exact h5
  · by_contra h2
    set x := V * (1 - β ^ (M - h.length)) with hx
    have hxV : x ≤ V := mul_le_of_le_one_right hV (by linarith [(hp (M - h.length)).1])
    obtain ⟨S, n, h3⟩ := Skill.price_tight h0 h1 hV (not_le.1 h2) hxV
    have key : ∀ n h', h.length ≤ h'.length → (V * (1 - β ^ (M - h'.length)) - x) / (1 - β) ≤
        (invest V hV M).stretch β (invest V hV M).loss S n h' - x * (invest V hV M).stretch β (fun _ _ => 1) S n h' := by
      have hu : ∀ h' : List Unit, h.length ≤ h'.length → (V * (1 - β ^ (M - h'.length)) - x) / (1 - β) ≤ 0 := by
        intro h' hl
        refine div_nonpos_of_nonpos_of_nonneg (sub_nonpos.2 (mul_le_mul_of_nonneg_left (sub_le_sub_left ?_ _) hV)) hb.le
        exact pow_le_pow_of_le_one h0 h1.le (by omega)
      intro n
      induction n with
      | zero => intro h' hl; simpa [Skill.stretch] using hu h' hl
      | succ n ih =>
        intro h' hl
        have ih' := ih (() :: h') (by simp; omega)
        have hu' := hu (() :: h') (by simp; omega)
        rw [Skill.stretch, Skill.stretch, invest, course_avg, course_avg]
        rw [invest] at ih'
        change _ ≤ (if h'.length < M then V else 0) + β * (if S n (() :: h') then Skill.stretch _ β _ S n (() :: h') else 0) -
          x * (1 + β * (if S n (() :: h') then Skill.stretch _ β _ S n (() :: h') else 0))
        have h4 : (V * (1 - β ^ (M - h'.length)) - x) / (1 - β) = (if h'.length < M then V else 0) - x + β * ((V * (1 - β ^ (M - (() :: h').length)) - x) / (1 - β)) := by
          rw [List.length_cons]
          split_ifs with h4
          · obtain ⟨m, hm⟩ : ∃ m, M - h'.length = m + 1 := ⟨M - h'.length - 1, by omega⟩
            rw [show M - (h'.length + 1) = m by omega, hm, pow_succ]; field_simp; ring
          · rw [show M - (h'.length + 1) = 0 by omega, show M - h'.length = 0 by omega]; field_simp; ring
        rw [h4]
        split_ifs at * <;> nlinarith [mul_le_mul_of_nonneg_left ih' h0, mul_le_mul_of_nonneg_left hu' h0]
    have h4 := key (n + 1) h le_rfl
    rw [← hx, sub_self, zero_div] at h4
    linarith

/-! ### Hopping on rough prices -/

section Hop
variable {I : Type*} [Fintype I] [Nonempty I]

/-- A skill practised least. -/
noncomputable def least (H : List (I × Unit)) : I := (Finite.exists_min fun i => tries i H).choose
lemma least_le (H : List (I × Unit)) (i : I) : tries (least H) H ≤ tries i H := (Finite.exists_min fun i => tries i H).choose_spec i

/-- `K` equal investments. -/
noncomputable def equal (I : Type*) (M : ℕ) (_ : I) : Skill Unit Unit 1 := invest 1 zero_le_one M

lemma step_ratio {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1) (m : ℕ) : (m : ℝ) * (1 - β ^ (m + 1)) ≤ (m + 1) * (1 - β ^ m) := by
  have hb : 0 < 1 - β := by linarith
  have h2 : (m : ℝ) * β ^ m * (1 - β) ≤ 1 - β ^ m := by
    induction m with
    | zero => simp
    | succ m ih =>
      push_cast; rw [pow_succ]
      have h3 : β ^ m * β ≤ β ^ m := mul_le_of_le_one_right (pow_nonneg h0 m) h1.le
      have h4 := pow_nonneg h0 m
      have h5 : (m : ℝ) * (β ^ m * β) * (1 - β) ≤ m * β ^ m * (1 - β) :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h3 m.cast_nonneg) hb.le
      nlinarith [mul_le_mul_of_nonneg_right h3 hb.le]
  rw [pow_succ]; nlinarith

/-- Prices known to within a factor `ρ`, however near 1, and an agent that at every episode practises a skill whose estimate is least: it can lose as many times the
optimum as there are skills. The skills are equal and known in full. -/
theorem hopping {ρ κ : ℝ} (hρ : 1 < ρ) (hκ : κ < Fintype.card I) (hκ0 : 0 ≤ κ) : ∃ (M : ℕ) (β : ℝ) (est : List (I × Unit) → I → ℝ) (r : List (I × Unit) → I),
    0 < β ∧ β < 1 ∧ (∀ H i, (equal I M i).price β (about i H) / ρ ≤ est H i ∧ est H i ≤ ρ * (equal I M i).price β (about i H)) ∧
    (∀ H i, est H (r H) ≤ est H i) ∧
    ∃ n0, ∀ n ≥ n0, ∀ i, κ * ∑ t ∈ Finset.range n, β ^ t * lossAt (equal I M) (fun _ => i) t < ∑ t ∈ Finset.range n, β ^ t * lossAt (equal I M) r t := by
  set K : ℝ := (Fintype.card I : ℝ) with hK
  have hKpos : 0 < K := by rw [hK]; exact_mod_cast Fintype.card_pos
  have hρ0 : 0 < ρ := by linarith
  -- how near the end two equal skills can still be confused
  obtain ⟨m0, hm0⟩ := exists_nat_gt (1 / (ρ - 1))
  have hm0' : ∀ m : ℕ, m0 ≤ m → ((m : ℝ) + 1) ≤ ρ * m := by
    intro m hm
    have h2 : (m0 : ℝ) ≤ m := by exact_mod_cast hm
    rw [div_lt_iff₀ (by linarith)] at hm0; nlinarith
  obtain ⟨m1, hm1⟩ := exists_nat_gt (κ * (m0 + 1) / (K - κ) + 1)
  set M := m1 + m0 + 1 with hM
  have hm1pos : 0 < m1 := by
    have h2 : 0 ≤ κ * (m0 + 1) / (K - κ) := div_nonneg (by positivity) (by linarith)
    have : (0 : ℝ) < m1 := by linarith
    exact_mod_cast this
  have hgap : κ * M < K * m1 := by
    have h2 : κ * (m0 + 1) / (K - κ) < m1 := by linarith
    rw [div_lt_iff₀ (by linarith)] at h2; rw [hM]; push_cast; nlinarith
  -- a life long enough
  obtain ⟨β, h0, h1, hβ⟩ : ∃ β : ℝ, 0 < β ∧ β < 1 ∧ κ * M < K * m1 * β ^ (Fintype.card I * m1) := by
    have h2 : Tendsto (fun β : ℝ => K * m1 * β ^ (Fintype.card I * m1)) (𝓝[<] 1) (𝓝 (K * m1 * 1 ^ (Fintype.card I * m1))) :=
      ((continuous_const.mul (continuous_pow _)).tendsto 1).mono_left nhdsWithin_le_nhds
    rw [one_pow, mul_one] at h2
    obtain ⟨β, h3, h4⟩ := ((h2.eventually (lt_mem_nhds hgap)).and (Ioo_mem_nhdsLT (show (0 : ℝ) < 1 by norm_num))).exists
    exact ⟨β, h4.1, h4.2, h3⟩
  set P : List (I × Unit) → I → ℝ := fun H i => (equal I M i).price β (about i H) with hP
  have hPe : ∀ H i, P H i = 1 - β ^ (M - tries i H) := fun H i => by
    rw [hP]; dsimp only; rw [equal, invest_price zero_le_one h0.le h1, about_length, one_mul]
  have hP0 : ∀ H i, 0 ≤ P H i := fun H i => by rw [hPe]; linarith [pow_le_one₀ h0.le h1.le (n := M - tries i H)]
  set est : List (I × Unit) → I → ℝ := fun H i => if i = least H then P H i / ρ else ρ * P H i with hest
  have hro : ∀ x : ℝ, 0 ≤ x → x / ρ ≤ x ∧ x ≤ ρ * x := fun x hx => ⟨div_le_self hx hρ.le, by nlinarith⟩
  have hex : ∀ H, ∃ i, (∀ j, est H i ≤ est H j) ∧ ((∀ j, est H (least H) ≤ est H j) → i = least H) := by
    intro H
    by_cases h2 : ∀ j, est H (least H) ≤ est H j
    · exact ⟨_, h2, fun _ => rfl⟩
    · obtain ⟨i, hi⟩ := Finite.exists_min (est H); exact ⟨i, hi, fun h3 => absurd h3 h2⟩
  choose r hr1 hr2 using hex
  refine ⟨M, β, est, r, h0, h1, fun H i => ?_, hr1, Fintype.card I * m1, fun n hn i => ?_⟩
  · have h2 := hro _ (hP0 H i)
    rw [hest]; dsimp only; split_ifs
    · exact ⟨le_rfl, h2.1.trans h2.2⟩
    · exact ⟨h2.1.trans h2.2, le_rfl⟩
  -- it goes round
  have hround : ∀ (ω : I → Unit) t, t ≤ Fintype.card I * m1 → ∀ i j, tries i (hist (shows (equal I M)) r ω t) ≤ tries j (hist (shows (equal I M)) r ω t) + 1 := by
    intro ω t
    induction t with
    | zero => intro _ i j; simp [hist, tries]
    | succ t ih =>
      intro ht i j
      have ih := ih (by omega)
      set H := hist (shows (equal I M)) r ω t
      have h2 : tries (least H) H < m1 := by
        by_contra h3
        have h4 : ∑ _i : I, m1 ≤ ∑ i, tries i H := Finset.sum_le_sum fun i _ => (not_lt.1 h3).trans (least_le H i)
        rw [sum_tries, hist_length] at h4; simp at h4; omega
      have h3 : r H = least H := by
        refine hr2 H fun j => ?_
        rw [hest]; dsimp only; rw [ite_eq_left rfl]
        split_ifs with h4
        · rw [h4]
        · rw [div_le_iff₀ hρ0, hPe, hPe]
          have h5 := ih j (least H); have h6 := least_le H j
          have h7 : 1 - β ^ (M - tries (least H) H) ≤ ρ * (1 - β ^ (M - tries j H)) := by
            rcases Nat.lt_or_ge (tries (least H) H) (tries j H) with h8 | h8
            · obtain ⟨m, hm⟩ : ∃ m, M - tries j H = m := ⟨_, rfl⟩
              rw [hm, show M - tries (least H) H = m + 1 by omega]
              have h9 := step_ratio h0.le h1 m
              have h10 := hm0' m (by omega)
              have h11 : (0 : ℝ) < m := by
                have : 0 < m := by omega
                exact_mod_cast this
              have h12 : 0 ≤ 1 - β ^ m := by linarith [pow_le_one₀ h0.le h1.le (n := m)]
              nlinarith [mul_le_mul_of_nonneg_right h10 h12]
            · rw [show tries j H = tries (least H) H by omega]
              have := hP0 H (least H); rw [hPe] at this; nlinarith
          have h8 := hP0 H j; rw [hPe] at h8; nlinarith [mul_nonneg hρ0.le h8]
      rw [tries_step, tries_step, show hist (shows (equal I M)) r ω t = H from rfl, h3]
      have h4 := ih i j; have h5 := least_le H j; have h6 := least_le H i; have h7 := ih i (least H); have h8 := ih (least H) j
      split_ifs with h9 h10 h10
      · omega
      · subst h9; omega
      · omega
      · omega
  have hone : ∀ t < Fintype.card I * m1, lossAt (equal I M) r t = 1 := by
    intro t ht
    have : ∀ ω, paid (shows (equal I M)) (loses (equal I M)) r ω t = 1 := by
      intro ω
      have h2 := hround ω t ht.le
      set H := hist (shows (equal I M)) r ω t with hH
      have h3 : tries (least H) H < m1 := by
        by_contra h3
        have h4 : ∑ _i : I, m1 ≤ ∑ i, tries i H := Finset.sum_le_sum fun i _ => (not_lt.1 h3).trans (least_le H i)
        rw [sum_tries, hist_length] at h4; simp at h4; omega
      have h4 := h2 (r H) (least H)
      change (if tries (r H) H < M then (1 : ℝ) else 0) = 1
      rw [ite_eq_left (by omega)]
    rw [lossAt]; simp_rw [this]; simp
  have hconst : ∑ t ∈ Finset.range n, β ^ t * lossAt (equal I M) (fun _ => i) t ≤ M := by
    have hl : ∀ t, lossAt (equal I M) (fun _ => i) t = if t < M then 1 else 0 := by
      intro t
      have h2 : ∀ (ω : I → Unit) t, tries i (hist (shows (equal I M)) (fun _ => i) ω t) = t := by
        intro ω t; induction t with
        | zero => rfl
        | succ t ih => rw [tries_step, ih, ite_eq_left rfl]
      have : ∀ ω, paid (shows (equal I M)) (loses (equal I M)) (fun _ => i) ω t = if t < M then 1 else 0 := by
        intro ω
        change (if tries i (hist (shows (equal I M)) (fun _ => i) ω t) < M then (1 : ℝ) else 0) = _
        rw [h2]
      rw [lossAt]; simp_rw [this]; simp
    calc _ ≤ ∑ t ∈ Finset.range n, (if t < M then (1 : ℝ) else 0) := Finset.sum_le_sum fun t _ => by
          rw [hl]; exact mul_le_of_le_one_left (by split_ifs <;> norm_num) (pow_le_one₀ h0.le h1.le)
      _ = ((Finset.range n).filter (· < M)).card := by rw [Finset.sum_ite]; simp
      _ ≤ M := by
          exact_mod_cast (Finset.card_le_card (t := Finset.range M) fun t ht => Finset.mem_range.2 (Finset.mem_filter.1 ht).2).trans (Finset.card_range M).le
  calc _ ≤ κ * M := mul_le_mul_of_nonneg_left hconst hκ0
    _ < K * m1 * β ^ (Fintype.card I * m1) := hβ
    _ = ∑ t ∈ Finset.range (Fintype.card I * m1), β ^ (Fintype.card I * m1) := by simp [hK]
    _ ≤ ∑ t ∈ Finset.range (Fintype.card I * m1), β ^ t * lossAt (equal I M) r t := Finset.sum_le_sum fun t ht => by
        have h2 := Finset.mem_range.1 ht
        rw [hone t h2, mul_one]; exact pow_le_pow_of_le_one h0.le h1.le h2.le
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hn) fun t _ _ => mul_nonneg (pow_nonneg h0.le t) (lossAt_mem _ _).1

end Hop


/-! ### A fixed number of episodes, with rough prices and some harm -/

section Fixed
variable {I O : Type*} [Fintype I] [MeasurableSpace O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} (A : ∀ i, Skill (E i) O B)

/-- Practice may harm. Loss counted from the best practice of the world: whatever a practice of a skill lost, the later practices of that skill lose at most `c` times
that, but for a total of `D` over all of them. -/
def Harm (c D : ℝ) : Prop := ∀ (ω : ∀ i, E i) i k n,
  ∑ j ∈ Finset.range n, max 0 (loses A i (k + 1 + j) ω - floor A ω - c * (loses A i k ω - floor A ω)) ≤ D

/-- Expected loss in episode `t` when the worlds have law `P`, which need not be the independent prior. -/
noncomputable def lossIn (P : Measure (∀ i, E i)) (σ : List (I × O) → I) (t : ℕ) : ℝ := ∫ ω, paid (shows A) (loses A) σ ω t ∂P

/-- Loss over `N` episodes beyond the best practice of the world. -/
noncomputable def shortIn (P : Measure (∀ i, E i)) (σ : List (I × O) → I) (N : ℕ) : ℝ := ∑ t ∈ Finset.range N, (lossIn A P σ t - ∫ ω, floor A ω ∂P)

variable {A} [MeasurableSingletonClass O] [Countable O]

lemma lossIn_at (σ : List (I × O) → I) (t : ℕ) : lossIn A (prior A) σ t = lossAt A σ t := rfl
lemma lossIn_prior (σ : List (I × O) → I) (N : ℕ) : shortIn A (prior A) σ N = shortfall A σ N := rfl

lemma paid_nice (σ : List (I × O) → I) (t : ℕ) : Nice (paid (shows A) (loses A) σ · t) :=
  hist_nice (F := fun H ω => loses A (σ H) (tries (σ H) H) ω) (C := B) σ t
    (fun H => ((A _).loss_meas _).comp (measurable_pi_apply _)) fun H ω => by rw [loses, abs_of_nonneg ((A _).loss_nonneg _ _)]; exact (A _).loss_le _ _

/-- Skills that never get worse are the case `c = 1`, `D = 0`. -/
lemma harm_mono (hA : ∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e) : Harm A 1 0 := by
  intro ω i k n
  refine Finset.sum_nonpos fun j _ => max_le le_rfl ?_
  have := antitone_nat_of_succ_le (f := fun k => (A i).loss k (ω i)) (fun k => hA i k _) (show k ≤ k + 1 + j by omega)
  dsimp only at this; rw [loses, loses]; linarith

variable {i0 : I} {σ : List (I × O) → I} {N u : ℕ} {c D β : ℝ}

/-- Repeating for ever what was practised in episode `u`: the discounted loss from episode `N` on. -/
lemma goOn_harm (h0 : 0 ≤ β) (h1 : β < 1) (hc : 0 ≤ c) (hA : Harm A c D) (hu : u < N) (ω : ∀ i, E i) (n : ℕ) :
    ∑ s ∈ Finset.range n, β ^ (N + s) * (paid (shows A) (loses A) (goOn i0 σ N u) ω (N + s) - floor A ω) ≤
      β ^ N * (c * (paid (shows A) (loses A) σ ω u - floor A ω) * (1 / (1 - β)) + D) := by
  set i := σ (hist (shows A) σ ω u) with hi
  set k := tries i (hist (shows A) σ ω u) with hk
  set k1 := tries i (hist (shows A) σ ω N) with hk1
  have hkk : k + 1 ≤ k1 := by
    have h2 := tries_mono (y := shows A) (σ := σ) (ω := ω) i (Nat.succ_le_of_lt hu)
    dsimp only at h2; rwa [Nat.succ_eq_add_one, tries_step, ite_eq_left rfl] at h2
  have hch : ∀ s, goOn i0 σ N u (hist (shows A) (goOn i0 σ N u) ω (N + s)) = i := by
    intro s
    have h2 := chosen_hist (A := A) (i0 := i0) (σ := goOn i0 σ N u) (u := u) (t := N + s) ω (by omega)
    rw [goOn, hist_length, ite_eq_right (by omega), h2, goOn_hist ω hu.le, goOn, hist_length, ite_eq_left hu]
  have htr : ∀ s, tries i (hist (shows A) (goOn i0 σ N u) ω (N + s)) = k1 + s := by
    intro s
    induction s with
    | zero => rw [Nat.add_zero, goOn_hist ω le_rfl]; rfl
    | succ s ih => rw [← Nat.add_assoc, tries_step, ih, hch, ite_eq_left rfl]; rfl
  have hp : ∀ s, paid (shows A) (loses A) (goOn i0 σ N u) ω (N + s) = loses A i (k1 + s) ω := fun s => by rw [paid, hch, htr]
  have hpu : paid (shows A) (loses A) σ ω u = loses A i k ω := rfl
  set z := loses A i k ω - floor A ω with hz
  have hz0 : 0 ≤ z := sub_nonneg.2 (floor_le ω i k)
  set X : ℕ → ℝ := fun j => max 0 (loses A i (k + 1 + j) ω - floor A ω - c * z) with hX
  have hgeo : ∑ t ∈ Finset.range n, β ^ t ≤ 1 / (1 - β) := by
    rw [one_div, ← tsum_geometric_of_lt_one h0 h1]
    exact (summable_geometric_of_lt_one h0 h1).sum_le_tsum _ fun t _ => pow_nonneg h0 t
  have hsum : ∑ s ∈ Finset.range n, X (k1 - (k + 1) + s) ≤ D := by
    refine le_trans ?_ (hA ω i k (k1 - (k + 1) + n))
    rw [Finset.sum_range_add]
    exact le_add_of_nonneg_left (Finset.sum_nonneg fun _ _ => le_max_left _ _)
  rw [hpu]
  calc _ ≤ ∑ s ∈ Finset.range n, (β ^ N * (c * z) * β ^ s + β ^ N * X (k1 - (k + 1) + s)) := Finset.sum_le_sum fun s _ => by
        rw [hp, pow_add]
        have h2 : loses A i (k1 + s) ω - floor A ω ≤ c * z + X (k1 - (k + 1) + s) := by
          have := le_max_right 0 (loses A i (k + 1 + (k1 - (k + 1) + s)) ω - floor A ω - c * z)
          rw [show k + 1 + (k1 - (k + 1) + s) = k1 + s by omega] at this
          rw [hX]; dsimp only; rw [show k + 1 + (k1 - (k + 1) + s) = k1 + s by omega]; linarith
        have h3 : β ^ s * X (k1 - (k + 1) + s) ≤ X (k1 - (k + 1) + s) := mul_le_of_le_one_left (le_max_left _ _) (pow_le_one₀ h0 h1.le)
        calc _ ≤ β ^ N * β ^ s * (c * z + X (k1 - (k + 1) + s)) := mul_le_mul_of_nonneg_left h2 (by positivity)
          _ = β ^ N * (c * z) * β ^ s + β ^ N * (β ^ s * X (k1 - (k + 1) + s)) := by ring
          _ ≤ _ := add_le_add le_rfl (mul_le_mul_of_nonneg_left h3 (pow_nonneg h0 N))
    _ = β ^ N * (c * z * ∑ s ∈ Finset.range n, β ^ s + ∑ s ∈ Finset.range n, X (k1 - (k + 1) + s)) := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]; ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (add_le_add (mul_le_mul_of_nonneg_left hgeo (mul_nonneg hc hz0)) hsum) (pow_nonneg h0 N)

/-- From a discounted bound to a bound for `N` episodes. `r` is any agent whose discounted loss, with discount `N / (N + 1)`, is within a factor `ρ` and an amount `κ` of
every other agent's, for worlds of any law `P`. -/
theorem fixed_of_discounted (P : Measure (∀ i, E i)) [IsProbabilityMeasure P] {ρ κ C : ℝ} (hρ : 1 ≤ ρ) (hc : 0 ≤ c) (hA : Harm A c D) (hN : 0 < N)
    {r : List (I × O) → I} (hr : ∀ (σ : List (I × O) → I) n, ∑ t ∈ Finset.range n, ((N : ℝ) / (N + 1)) ^ t * lossIn A P r t ≤
      ρ * ∑ t ∈ Finset.range n, ((N : ℝ) / (N + 1)) ^ t * lossIn A P σ t + κ + ((N : ℝ) / (N + 1)) ^ n * C) (σ : List (I × O) → I) :
    shortIn A P r N ≤ ρ * ((1 + 1 / (N : ℝ)) ^ (N - 1) + c) * shortIn A P σ N + ρ * D +
      (1 + 1 / (N : ℝ)) ^ (N - 1) * ((ρ - 1) * (N + 1) * ∫ ω, floor A ω ∂P + κ) := by
  have : Nonempty I := ⟨σ []⟩
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  set β : ℝ := N / (N + 1) with hβ
  have h0 : 0 < β := by positivity
  have h1 : β < 1 := by rw [hβ, div_lt_one (by positivity)]; linarith
  have hb : 1 / (1 - β) = N + 1 := by rw [hβ]; field_simp; ring
  have hD : 0 ≤ D := by
    obtain ⟨i⟩ := ‹Nonempty I›
    have : Nonempty (∀ i, E i) := P.nonempty_of_neZero
    exact (hA (Classical.arbitrary _) i 0 0).trans' (by simp)
  set F := ∫ ω, floor A ω ∂P with hF
  have hF0 : 0 ≤ F := integral_nonneg fun ω => le_ciInf fun p => (A _).loss_nonneg _ _
  have hfl : ∀ (σ : List (I × O) → I) t, 0 ≤ lossIn A P σ t - F := fun σ t =>
    sub_nonneg.2 (integral_mono (floor_nice (A := A)).int (paid_nice (A := A) σ t).int fun ω => floor_le ω _ _)
  have hgeo : ∀ n, ∑ t ∈ Finset.range n, β ^ t ≤ N + 1 := fun n => by
    rw [← hb, one_div, ← tsum_geometric_of_lt_one h0.le h1]
    exact (summable_geometric_of_lt_one h0.le h1).sum_le_tsum _ fun t _ => pow_nonneg h0.le t
  set T := (ρ - 1) * (N + 1) * F + κ with hT
  have key : ∀ u < N, β ^ (N - 1) * shortIn A P r N ≤ ρ * (shortIn A P σ N + β ^ N * (c * (lossIn A P σ u - F) * (N + 1) + D)) + T := by
    intro u hu
    set R := ρ * (shortIn A P σ N + β ^ N * (c * (lossIn A P σ u - F) * (N + 1) + D)) + T with hR
    have h2 : Tendsto (fun n => R + β ^ (N + n) * C) atTop (𝓝 R) := by
      have h3 : Tendsto (fun n => β ^ (N + n)) atTop (𝓝 0) := by
        simpa [pow_add] using (tendsto_pow_atTop_nhds_zero_of_lt_one h0.le h1).const_mul (β ^ N)
      simpa using (h3.mul_const C).const_add R
    refine ge_of_tendsto' h2 fun n => ?_
    have h3 := hr (goOn (σ []) σ N u) (N + n)
    have h4 : β ^ (N - 1) * shortIn A P r N ≤ ∑ t ∈ Finset.range (N + n), β ^ t * (lossIn A P r t - F) := by
      rw [Finset.sum_range_add, shortIn, Finset.mul_sum]
      refine le_add_of_le_of_nonneg (Finset.sum_le_sum fun t ht => mul_le_mul_of_nonneg_right ?_ (hfl r t))
        (Finset.sum_nonneg fun t _ => mul_nonneg (pow_nonneg h0.le _) (hfl r _))
      exact pow_le_pow_of_le_one h0.le h1.le (by have := Finset.mem_range.1 ht; omega)
    have h5 : ∑ t ∈ Finset.range (N + n), β ^ t * (lossIn A P (goOn (σ []) σ N u) t - F) ≤
        shortIn A P σ N + β ^ N * (c * (lossIn A P σ u - F) * (N + 1) + D) := by
      rw [Finset.sum_range_add]
      refine add_le_add (Finset.sum_le_sum fun t ht => ?_) ?_
      · have h6 : lossIn A P (goOn (σ []) σ N u) t = lossIn A P σ t := by
          refine integral_congr_ae (ae_of_all _ fun ω => ?_)
          dsimp only
          rw [paid, paid, goOn_hist ω (Finset.mem_range.1 ht).le, goOn, hist_length, ite_eq_left (Finset.mem_range.1 ht)]
        rw [h6]; exact mul_le_of_le_one_left (hfl σ t) (pow_le_one₀ h0.le h1.le)
      · have h6 : ∀ s, β ^ (N + s) * (lossIn A P (goOn (σ []) σ N u) (N + s) - F) =
            ∫ ω, β ^ (N + s) * (paid (shows A) (loses A) (goOn (σ []) σ N u) ω (N + s) - floor A ω) ∂P := fun s => by
          rw [integral_const_mul, integral_sub (paid_nice (A := A) _ _).int (floor_nice (A := A)).int]; rfl
        simp_rw [h6]
        rw [← integral_finsetSum _ fun s _ => (((paid_nice (A := A) _ _).sub (floor_nice (A := A))).smul _).int]
        refine (integral_mono (Nice.sum fun s _ => ((paid_nice (A := A) _ _).sub (floor_nice (A := A))).smul _).int
          (((((paid_nice (A := A) σ u).sub (floor_nice (A := A))).smul (β ^ N * c * (N + 1))).add (Nice.const (β ^ N * D))).int) fun ω => ?_).trans (le_of_eq ?_)
        · refine (goOn_harm h0.le h1 hc hA hu ω n).trans (le_of_eq ?_)
          rw [hb]; ring
        · rw [integral_add (((paid_nice (A := A) σ u).sub (floor_nice (A := A))).smul _).int (Nice.const _).int, integral_const_mul, integral_sub (paid_nice (A := A) _ _).int (floor_nice (A := A)).int]
          simp only [integral_const, probReal_univ, one_smul]
          change β ^ N * c * (N + 1) * (lossIn A P σ u - F) + β ^ N * D = _
          ring
    have h7 := mul_le_mul_of_nonneg_left h5 (show 0 ≤ ρ by linarith)
    have h8 := mul_le_mul_of_nonneg_left (hgeo (N + n)) (mul_nonneg (sub_nonneg.2 hρ) hF0)
    simp only [mul_sub, Finset.sum_sub_distrib] at h4 h5 h7
    rw [← Finset.sum_mul] at h4 h7
    rw [hR, hT]
    linarith
  have h2 := Finset.sum_le_sum fun u (hu : u ∈ Finset.range N) => key u (Finset.mem_range.1 hu)
  have h9 : ∑ u ∈ Finset.range N, (ρ * (shortIn A P σ N + β ^ N * (c * (lossIn A P σ u - F) * (N + 1) + D)) + T) =
      N * (ρ * (shortIn A P σ N + β ^ N * D) + T) + ρ * β ^ N * c * (N + 1) * shortIn A P σ N := by
    rw [show shortIn A P σ N = ∑ t ∈ Finset.range N, (lossIn A P σ t - F) from rfl]
    set S := ∑ t ∈ Finset.range N, (lossIn A P σ t - F) with hS
    calc _ = ∑ u ∈ Finset.range N, ((ρ * (S + β ^ N * D) + T) + ρ * β ^ N * c * (N + 1) * (lossIn A P σ u - F)) := Finset.sum_congr rfl fun u _ => by ring
      _ = _ := by rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← hS]; simp; ring
  rw [h9] at h2
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h2
  have h3 : β ^ N * (N + 1) = N * β ^ (N - 1) := by
    obtain ⟨m, rfl⟩ : ∃ m, N = m + 1 := ⟨N - 1, by omega⟩
    rw [Nat.add_sub_cancel, pow_succ, hβ]; field_simp
  have hp : 0 < β ^ (N - 1) := pow_pos h0 _
  have hS0 : 0 ≤ shortIn A P σ N := Finset.sum_nonneg fun t _ => hfl σ t
  have h4 : β ^ (N - 1) * shortIn A P r N ≤ ρ * (shortIn A P σ N + β ^ N * D) + T + ρ * β ^ (N - 1) * c * shortIn A P σ N := by
    refine le_of_mul_le_mul_left ?_ hN'
    calc _ ≤ _ := h2
      _ = N * (ρ * (shortIn A P σ N + β ^ N * D) + T) + ρ * c * shortIn A P σ N * (β ^ N * (N + 1)) := by ring
      _ = _ := by rw [h3]; ring
  have h5 : (1 + 1 / (N : ℝ)) ^ (N - 1) * β ^ (N - 1) = 1 := by
    rw [← mul_pow, hβ, show (1 + 1 / (N : ℝ)) * (N / (N + 1)) = 1 by field_simp, one_pow]
  have h6 : β ^ N * D ≤ β ^ (N - 1) * D := mul_le_mul_of_nonneg_right (pow_le_pow_of_le_one h0.le h1.le (Nat.sub_le _ _)) hD
  set q := (1 + 1 / (N : ℝ)) ^ (N - 1) with hq
  refine le_of_mul_le_mul_left ?_ hp
  calc _ ≤ _ := h4
    _ ≤ ρ * (shortIn A P σ N + β ^ (N - 1) * D) + T + ρ * β ^ (N - 1) * c * shortIn A P σ N := by
        have := mul_le_mul_of_nonneg_left h6 (show 0 ≤ ρ by linarith); linarith
    _ = ρ * (q * β ^ (N - 1) * shortIn A P σ N + β ^ (N - 1) * D) + q * β ^ (N - 1) * T + ρ * β ^ (N - 1) * c * shortIn A P σ N := by rw [h5]; ring
    _ = _ := by ring

lemma factor_le_exp (hN : 0 < N) : (1 + 1 / (N : ℝ)) ^ (N - 1) ≤ Real.exp 1 := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  calc (1 + 1 / (N : ℝ)) ^ (N - 1) ≤ (1 + 1 / (N : ℝ)) ^ N := pow_le_pow_right₀ (by linarith [one_div_pos.2 hN']) (Nat.sub_le _ _)
    _ ≤ Real.exp (1 / N) ^ N := pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp (1 / (N : ℝ))]) _
    _ = Real.exp 1 := by rw [← Real.exp_natCast_mul]; congr 1; field_simp

lemma life_discount (hN : 0 < N) : (0 : ℝ) ≤ N / (N + 1) ∧ (N : ℝ) / (N + 1) < 1 ∧ 1 / (1 - (N : ℝ) / (N + 1)) = N + 1 := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  refine ⟨by positivity, by rw [div_lt_one (by positivity)]; linarith, by field_simp; ring⟩

/-- Exact prices, some harm. -/
theorem harm_const (hB : 0 ≤ B) (hc : 0 ≤ c) (hA : Harm A c D) (hN : 0 < N) {r : List (I × O) → I} (hr : Cheapest A (N / (N + 1)) r) (σ : List (I × O) → I) :
    shortfall A r N ≤ ((1 + 1 / (N : ℝ)) ^ (N - 1) + c) * shortfall A σ N + D := by
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have := fixed_of_discounted (A := A) (prior A) (ρ := 1) (κ := 0) (C := Fintype.card I * (B / (1 - (N : ℝ) / (N + 1)))) le_rfl hc hA hN (r := r)
    (fun σ n => by simpa [lossIn_at] using cheapest_le h0 h1 hB hr σ n) σ
  simpa [lossIn_prior] using this

/-- Rough prices, stretches finished, some harm. An error of `ε` in the forecast pay per practice costs `3 ε` per episode, a factor `ρ` costs a factor and `3 (ρ - 1)`
times the least loss of the world per episode. -/
theorem rough_const (hB : 0 ≤ B) (hc : 0 ≤ c) (hA : Harm A c D) (hN : 0 < N) {ρ ε δ : ℝ} (hρ : 1 ≤ ρ) (hε : 0 ≤ ε) (hδ : 0 ≤ δ)
    {pl : List (I × O) → Plan I O} {y : List (I × O) → ℝ} (hpl : Commits A (N / (N + 1)) ρ ε δ pl y) (σ : List (I × O) → I) :
    shortfall A (fun H => (pl H).skill) N ≤ ρ * ((1 + 1 / (N : ℝ)) ^ (N - 1) + c) * shortfall A σ N + ρ * D +
      (1 + 1 / (N : ℝ)) ^ (N - 1) * (N + 1) * ((ρ - 1) * ∫ ω, floor A ω ∂prior A + ε + δ) := by
  obtain ⟨h0, h1, hb⟩ := life_discount hN
  have := fixed_of_discounted (A := A) (prior A) hρ hc hA hN (r := fun H => (pl H).skill) (commits_le h0 h1 hB (by linarith) hε hδ hpl) σ
  rw [div_eq_mul_one_div (ε + δ), hb] at this
  simp only [lossIn_prior] at this
  exact this.trans (le_of_eq (by ring))

/-! ### Skills nearly independent, a model nearly right -/

/-- The rule computed from independent skills `A`, played in a world where expected losses are `T`: whatever the two have to do with each other, if `T` is within a factor
and an amount of what the model says, for the rule from above and for the competitor from below, the bound survives. -/
lemma near_model (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {r : List (I × O) → I} (hr : Cheapest A β r) (σ : List (I × O) → I) {T : (List (I × O) → I) → ℕ → ℝ}
    {l1 l2 e1 e2 : ℝ} (hl : 0 ≤ l1) (he1 : 0 ≤ e1) (he2 : 0 ≤ e2) (h2 : ∀ t, T r t ≤ l1 * lossAt A r t + e1) (h3 : ∀ t, lossAt A σ t ≤ l2 * T σ t + e2) (n : ℕ) :
    ∑ t ∈ Finset.range n, β ^ t * T r t ≤ l1 * l2 * ∑ t ∈ Finset.range n, β ^ t * T σ t + (l1 * e2 + e1) / (1 - β) +
      β ^ n * (l1 * (Fintype.card I * (B / (1 - β)))) := by
  have hgeo : ∑ t ∈ Finset.range n, β ^ t ≤ 1 / (1 - β) := by
    rw [one_div, ← tsum_geometric_of_lt_one h0 h1]
    exact (summable_geometric_of_lt_one h0 h1).sum_le_tsum _ fun t _ => pow_nonneg h0 t
  have a1 : ∑ t ∈ Finset.range n, β ^ t * T r t ≤ l1 * ∑ t ∈ Finset.range n, β ^ t * lossAt A r t + e1 * ∑ t ∈ Finset.range n, β ^ t := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun t _ => (mul_le_mul_of_nonneg_left (h2 t) (pow_nonneg h0 t)).trans (le_of_eq (by ring))
  have a2 : ∑ t ∈ Finset.range n, β ^ t * lossAt A σ t ≤ l2 * ∑ t ∈ Finset.range n, β ^ t * T σ t + e2 * ∑ t ∈ Finset.range n, β ^ t := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun t _ => (mul_le_mul_of_nonneg_left (h3 t) (pow_nonneg h0 t)).trans (le_of_eq (by ring))
  have a3 := cheapest_le h0 h1 hB hr σ n
  have a4 := mul_le_mul_of_nonneg_left hgeo (show 0 ≤ l1 * e2 + e1 by positivity)
  have a5 := mul_le_mul_of_nonneg_left (a3.trans (add_le_add a2 le_rfl)) hl
  rw [div_eq_mul_one_div]
  linarith

/-- The true loss `G` of a practice may depend on everything done so far, other skills included, and lie off the model by a factor and an amount. -/
theorem near_rested (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {r : List (I × O) → I} (hr : Cheapest A β r) (σ : List (I × O) → I)
    {G : I → List (I × O) → (∀ i, E i) → ℝ} (hG : ∀ i H, Measurable (G i H)) {l1 l2 e1 e2 : ℝ} (hl1 : 0 ≤ l1) (he1 : 0 ≤ e1) (he2 : 0 ≤ e2)
    (hG0 : ∀ i H ω, 0 ≤ G i H ω) (h2 : ∀ i H ω, G i H ω ≤ l1 * loses A i (tries i H) ω + e1) (h3 : ∀ i H ω, loses A i (tries i H) ω ≤ l2 * G i H ω + e2) (n : ℕ) :
    let T := fun (τ : List (I × O) → I) t => ∫ ω, G (τ (hist (shows A) τ ω t)) (hist (shows A) τ ω t) ω ∂prior A
    ∑ t ∈ Finset.range n, β ^ t * T r t ≤ l1 * l2 * ∑ t ∈ Finset.range n, β ^ t * T σ t + (l1 * e2 + e1) / (1 - β) +
      β ^ n * (l1 * (Fintype.card I * (B / (1 - β)))) := by
  intro T
  have hn : ∀ τ t, Nice fun ω => G (τ (hist (shows A) τ ω t)) (hist (shows A) τ ω t) ω := fun τ t =>
    hist_nice (A := A) (F := fun H ω => G (τ H) H ω) (C := l1 * B + e1) τ t (fun H => hG _ _) fun H ω => by
      rw [abs_of_nonneg (hG0 _ _ _)]
      exact (h2 _ _ _).trans (add_le_add (mul_le_mul_of_nonneg_left ((A _).loss_le _ _) hl1) le_rfl)
  refine near_model h0 h1 hB hr σ (T := T) hl1 he1 he2 (fun t => ?_) (fun t => ?_) n
  · have := integral_mono (μ := prior A) (hn r t).int (((paid_nice (A := A) r t).smul l1).add (Nice.const e1)).int fun ω => h2 _ _ ω
    rw [integral_add ((paid_nice (A := A) r t).smul l1).int (Nice.const e1).int, integral_const_mul] at this
    simpa [T, lossAt] using this
  · have := integral_mono (μ := prior A) (paid_nice (A := A) σ t).int (((hn σ t).smul l2).add (Nice.const e2)).int fun ω => h3 _ _ ω
    rw [integral_add ((hn σ t).smul l2).int (Nice.const e2).int, integral_const_mul] at this
    simpa [T, lossAt] using this

lemma lossIn_le {P Q : Measure (∀ i, E i)} [IsProbabilityMeasure P] [IsProbabilityMeasure Q] {l : ℝ≥0∞} (hl : l ≠ ∞) (h : P ≤ l • Q) (σ : List (I × O) → I) (t : ℕ) :
    lossIn A P σ t ≤ l.toReal * lossIn A Q σ t := by
  rw [lossIn, lossIn, ← smul_eq_mul, ← integral_smul_measure]
  exact integral_mono_measure h (ae_of_all _ fun ω => (A _).loss_nonneg _ _) ((paid_nice (A := A) σ t).int.smul_measure hl)

/-- Skills tied under the true prior `P`, which has a density between `1 / l2` and `l1` against some prior with independent skills. The rule that takes them for independent
loses at most `l1 * l2` times what any agent loses, discounted, the Bayes optimum for `P` included. -/
theorem tied_le (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {r : List (I × O) → I} (hr : Cheapest A β r) {P : Measure (∀ i, E i)} [IsProbabilityMeasure P]
    {l1 l2 : ℝ≥0∞} (hl1 : l1 ≠ ∞) (hl2 : l2 ≠ ∞) (h2 : P ≤ l1 • prior A) (h3 : prior A ≤ l2 • P) (σ : List (I × O) → I) (n : ℕ) :
    ∑ t ∈ Finset.range n, β ^ t * lossIn A P r t ≤ l1.toReal * l2.toReal * ∑ t ∈ Finset.range n, β ^ t * lossIn A P σ t +
      β ^ n * (l1.toReal * (Fintype.card I * (B / (1 - β)))) := by
  simpa using near_model h0 h1 hB hr σ (T := lossIn A P) ENNReal.toReal_nonneg le_rfl le_rfl
    (fun t => by rw [add_zero]; exact lossIn_le hl1 h2 r t) (fun t => by rw [add_zero]; exact lossIn_le hl2 h3 σ t) n

/-- The same for `N` episodes, some harm allowed. -/
theorem tied_const (hB : 0 ≤ B) (hc : 0 ≤ c) (hA : Harm A c D) (hN : 0 < N) {r : List (I × O) → I} (hr : Cheapest A (N / (N + 1)) r)
    {P : Measure (∀ i, E i)} [IsProbabilityMeasure P] {l1 l2 : ℝ≥0∞} (hl1 : l1 ≠ ∞) (hl2 : l2 ≠ ∞) (h2 : P ≤ l1 • prior A) (h3 : prior A ≤ l2 • P) (σ : List (I × O) → I) :
    shortIn A P r N ≤ l1.toReal * (((1 + 1 / (N : ℝ)) ^ (N - 1) + c) * (l2.toReal * shortIn A P σ N) + D) := by
  have : Nonempty I := ⟨σ []⟩
  have key : ∀ {P Q : Measure (∀ i, E i)} [IsProbabilityMeasure P] [IsProbabilityMeasure Q] {l : ℝ≥0∞}, l ≠ ∞ → P ≤ l • Q → ∀ σ : List (I × O) → I,
      shortIn A P σ N ≤ l.toReal * shortIn A Q σ N := by
    intro P Q _ _ l hl h σ
    have hn := fun t => (paid_nice (A := A) σ t).sub (floor_nice (A := A))
    rw [shortIn, shortIn, Finset.mul_sum]
    refine Finset.sum_le_sum fun t _ => ?_
    rw [lossIn, lossIn, ← integral_sub (paid_nice (A := A) σ t).int (floor_nice (A := A)).int, ← integral_sub (paid_nice (A := A) σ t).int (floor_nice (A := A)).int, ← smul_eq_mul, ← integral_smul_measure]
    exact integral_mono_measure h (ae_of_all _ fun ω => sub_nonneg.2 (floor_le ω _ _)) ((hn t).int.smul_measure hl)
  refine (key hl1 h2 r).trans (mul_le_mul_of_nonneg_left ((harm_const hB hc hA hN hr σ).trans (add_le_add (mul_le_mul_of_nonneg_left (key hl2 h3 σ) (by positivity)) le_rfl))
    ENNReal.toReal_nonneg)

end Fixed


/-! ### Harm costs at least its own size -/

/-- Practice that harms by a factor `c`: the rule of least price can lose `1 + c` times the optimum. Skill `true` loses 1 a practice and, after `N - 1` practices, `c` for ever;
skill `false` is an investment, dearer per practice than 1 but not than `c`. The rule puts the investment off until the last episode. -/
theorem harm_needed {c κ : ℝ} (hc : 1 < c) (hκ : κ < 1 + c) : ∃ (N : ℕ) (B : ℝ) (A : Bool → Skill Unit Unit B), 0 < N ∧ 0 ≤ B ∧ Harm A c 0 ∧
    ∃ σ : List (Bool × Unit) → Bool, 0 < shortfall A σ N ∧ ∀ r, Cheapest A (N / (N + 1)) r → κ * shortfall A σ N < shortfall A r N := by
  obtain ⟨v, hv1, hvc, hvκ⟩ : ∃ v, 1 < v ∧ v < c ∧ κ < 1 + v := by
    obtain ⟨v, h1, h2⟩ := exists_between (max_lt hc (show κ - 1 < c by linarith))
    exact ⟨v, (max_lt_iff.1 h1).1, h2, by linarith [(max_lt_iff.1 h1).2]⟩
  obtain ⟨m0, hm0⟩ := exists_nat_gt ((|κ| * c + c) / (1 + v - κ))
  obtain ⟨m, hm, hmc, hm1⟩ : ∃ m : ℕ, (|κ| * c + c) / (1 + v - κ) < m ∧ c < m ∧ 1 ≤ m := by
    obtain ⟨m1, hm1⟩ := exists_nat_gt c
    exact ⟨max m0 (max m1 1), hm0.trans_le (by exact_mod_cast le_max_left _ _), hm1.trans_le (by exact_mod_cast (le_max_left m1 1).trans (le_max_right m0 _)),
      (le_max_right m1 1).trans (le_max_right m0 _)⟩
  set V : ℝ := (m + 2) * v with hV
  have hm' : (0 : ℝ) ≤ m := m.cast_nonneg
  have hVc : c ≤ V := by rw [hV]; nlinarith
  have hV0 : 0 ≤ V := by linarith
  set a : ℕ → ℝ := fun k => if k < m then 1 else c with ha
  have hab : ∀ k, 0 ≤ a k ∧ a k ≤ V := fun k => by rw [ha]; dsimp only; split_ifs <;> constructor <;> linarith
  set A : Bool → Skill Unit Unit V := fun b => if b then course V a hab else invest V hV0 1 with hA
  have lt : ∀ k ω, loses A true k ω = a k := fun k ω => rfl
  have lf : ∀ k ω, loses A false k ω = if k < 1 then V else 0 := fun k ω => rfl
  have hfl : ∀ ω, floor A ω = 0 := fun ω => le_antisymm ((floor_le ω false 1).trans (by rw [lf]; simp)) (le_ciInf fun p => (A _).loss_nonneg _ _)
  have hsh : ∀ σ N, shortfall A σ N = ∑ t ∈ Finset.range N, lossAt A σ t := fun σ N => by simp [shortfall, hfl]
  have ha1 : ∀ k, 1 ≤ a k ∧ a k ≤ c := fun k => by rw [ha]; dsimp only; split_ifs <;> constructor <;> linarith
  refine ⟨m + 1, V, A, Nat.succ_pos _, hV0, ?_, fun _ => true, ?_, ?_⟩
  · intro ω i k n
    refine Finset.sum_nonpos fun j _ => max_le le_rfl ?_
    rw [hfl]; cases i
    · rw [lf, lf, ite_eq_right (by omega)]; split_ifs <;> nlinarith
    · rw [lt, lt]; nlinarith [(ha1 k).1, (ha1 (k + 1 + j)).2]
  all_goals
    have hσt : ∀ ω t, tries true (hist (shows A) (fun _ => true) ω t) = t := by
      intro ω t; induction t with
      | zero => rfl
      | succ t ih => rw [tries_step, ih, ite_eq_left rfl]
    have hσl : ∀ t, lossAt A (fun _ => true) t = a t := by
      intro t
      have : ∀ ω, paid (shows A) (loses A) (fun _ => true) ω t = a t := fun ω => by rw [paid, hσt, lt]
      rw [lossAt]; simp_rw [this]; simp
    have hσs : shortfall A (fun _ => true) (m + 1) = m + c := by
      rw [hsh, Finset.sum_range_succ, hσl, Finset.sum_congr rfl fun t ht => show lossAt A (fun _ => true) t = 1 by
        rw [hσl, ha]; exact ite_eq_left (Finset.mem_range.1 ht)]
      rw [ha]; simp
  · rw [hσs]; linarith
  intro r hr
  obtain ⟨h0, h1, -⟩ := life_discount (Nat.succ_pos m)
  set β : ℝ := ((m + 1 : ℕ) : ℝ) / ((m + 1 : ℕ) + 1) with hβ
  have hpf : (A false).price β [] = v := by
    change (invest V hV0 1).price β [] = v
    rw [invest_price hV0 h0 h1, hβ, hV]; push_cast; simp only [List.length_nil, Nat.sub_zero, pow_one]; field_simp; ring
  have hrun : ∀ ω t, t ≤ m → tries true (hist (shows A) r ω t) = t ∧ about false (hist (shows A) r ω t) = [] ∧ r (hist (shows A) r ω t) = decide (t < m) := by
    intro ω t
    have go : ∀ t ≤ m, tries true (hist (shows A) r ω t) = t → about false (hist (shows A) r ω t) = [] → r (hist (shows A) r ω t) = decide (t < m) := by
      intro t ht h2 h3
      by_contra h4
      have h5 := hr (hist (shows A) r ω t) (!r (hist (shows A) r ω t))
      rcases Nat.lt_or_ge t m with h6 | h6
      · have h7 : r (hist (shows A) r ω t) = false := by simpa [h6] using h4
        rw [h7, h3, hpf] at h5
        have h8 := h5.trans (course_price_le (ha := hab) h0 h1 hV0 (about true (hist (shows A) r ω t)))
        rw [about_length, h2, ha] at h8; dsimp only at h8; rw [ite_eq_left h6] at h8; linarith
      · have h7 : r (hist (shows A) r ω t) = true := by
          cases h8 : r (hist (shows A) r ω t)
          · rw [h8] at h4; simp at h4; omega
          · rfl
        rw [h7] at h5; simp only [Bool.not_true] at h5; rw [h3, hpf] at h5
        have h8 := (course_price_ge (ha := hab) h0 h1 hV0 hVc (h := about true (hist (shows A) r ω t)) (fun k hk => ?_)).trans h5
        · linarith
        · rw [about_length, h2] at hk; rw [ha]; dsimp only; rw [ite_eq_right (by omega)]
    induction t with
    | zero => intro ht; exact ⟨rfl, rfl, go 0 ht rfl rfl⟩
    | succ t ih =>
      intro ht
      obtain ⟨h2, h3, h4⟩ := ih (by omega)
      have h5 : r (hist (shows A) r ω t) = true := by rw [h4]; simp; omega
      have h6 : tries true (hist (shows A) r ω (t + 1)) = t + 1 := by rw [tries_step, h2, h5, ite_eq_left rfl]
      have h7 : about false (hist (shows A) r ω (t + 1)) = [] := by rw [hist, h5, about_other (by decide), h3]
      exact ⟨h6, h7, go _ ht h6 h7⟩
  have hrl : ∀ t ≤ m, lossAt A r t = if t < m then 1 else V := by
    intro t ht
    have : ∀ ω, paid (shows A) (loses A) r ω t = if t < m then 1 else V := by
      intro ω
      obtain ⟨h2, h3, h4⟩ := hrun ω t ht
      rcases Nat.lt_or_ge t m with h6 | h6
      · have h5 : r (hist (shows A) r ω t) = true := by rw [h4]; simpa using h6
        rw [paid, h5, lt, h2, ha]; simp [h6]
      · have h5 : r (hist (shows A) r ω t) = false := by rw [h4]; simpa using h6
        rw [paid, h5, lf, ← about_length, h3]; simp [not_lt.2 h6]
    rw [lossAt]; simp_rw [this]; simp
  have hrs : shortfall A r (m + 1) = m + V := by
    rw [hsh, Finset.sum_range_succ, hrl m le_rfl, Finset.sum_congr rfl fun t ht => show lossAt A r t = 1 by
      rw [hrl t (Finset.mem_range.1 ht).le]; exact ite_eq_left (Finset.mem_range.1 ht)]
    simp
  rw [hrs, hσs, hV]
  rw [div_lt_iff₀ (by linarith)] at hm
  nlinarith [mul_le_mul_of_nonneg_right (le_abs_self κ) (show 0 ≤ c by linarith)]

/-! ### Practice of one skill moves the others -/

section Coupled
variable {Ω I O : Type*} [MeasurableSpace Ω] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O]

/-- What agent `σ` loses in episode `t` when the loss `g i H ω` of a practice depends on all that was done before. -/
noncomputable def paidOn (y : I → ℕ → Ω → O) (g : I → List (I × O) → Ω → ℝ≥0∞) (σ : List (I × O) → I) (ω : Ω) (t : ℕ) : ℝ≥0∞ :=
  g (σ (hist y σ ω t)) (hist y σ ω t) ω

/-- `risk` for such losses. -/
noncomputable def riskOn (μ : Measure Ω) (y : I → ℕ → Ω → O) (g : I → List (I × O) → Ω → ℝ≥0∞) (p : List (I × O) → I → ℝ≥0∞) : ℕ → List (I × O) → ℝ≥0∞
  | 0, _ => 0
  | n + 1, H => ∑ i, p H i * (∫⁻ ω in {ω | fits y ω H}, g i H ω ∂μ + ∑' o, riskOn μ y g p n ((i, o) :: H))

/-- Equal spending: chances go as 1 / (predicted loss). -/
structure BalancedOn (μ : Measure Ω) (y : I → ℕ → Ω → O) (g : I → List (I × O) → Ω → ℝ≥0∞) (p : List (I × O) → I → ℝ≥0∞) : Prop where
  one : ∀ H, ∑ i, p H i = 1
  same : ∀ H i j, p H i * ∫⁻ ω in {ω | fits y ω H}, g i H ω ∂μ ≤ p H j * ∫⁻ ω in {ω | fits y ω H}, g j H ω ∂μ

/-- More practice of the other skills raises the loss of a practice by at most a factor `l` and an amount `e`. With `l = 1`, `e = 0`: it only helps. How much it may help is not
bounded. -/
def Drift (y : I → ℕ → Ω → O) (g : I → List (I × O) → Ω → ℝ≥0∞) (l e : ℝ≥0∞) : Prop :=
  ∀ i H H' ω, fits y ω H → fits y ω H' → (∀ j, tries j H' ≤ tries j H) → tries i H' = tries i H → g i H ω ≤ l * g i H' ω + e

variable {μ : Measure Ω} {y : I → ℕ → Ω → O} {g : I → List (I × O) → Ω → ℝ≥0∞} {p : List (I × O) → I → ℝ≥0∞} {l e : ℝ≥0∞}

theorem balancedOn_exists [Nonempty I] [IsFiniteMeasure μ] {B : ℝ≥0∞} (hB : B ≠ ⊤) (hg : ∀ i H ω, g i H ω ≤ B) : ∃ p, BalancedOn μ y g p := by
  choose q hq using fun H0 : List (I × O) => balanced_exists (μ := μ) (y := y) (f := fun i _ => g i H0) hB fun i _ ω => hg i H0 ω
  exact ⟨fun H => q H H, fun H => (hq H).one H, fun H => (hq H).same H⟩

/-- At the competitor's first practice outside `H` it has practised nothing more often than `H` has. -/
lemma first_uncovered_all {σ : List (I × O) → I} {H : List (I × O)} {N : ℕ} (hN : H.length < N) :
    ∃ b, ∀ ω, fits y ω H → ∃ t < N, σ (hist y σ ω t) = b ∧ tries b (hist y σ ω t) = tries b H ∧ ∀ j, tries j (hist y σ ω t) ≤ tries j H := by
  have hex : ∀ ω, ∃ t, t < N ∧ tries (σ (hist y σ ω t)) H ≤ tries (σ (hist y σ ω t)) (hist y σ ω t) := by
    intro ω
    obtain ⟨i, -, hi⟩ : ∃ i ∈ Finset.univ, tries i H < tries i (hist y σ ω N) :=
      Finset.exists_lt_of_sum_lt (by rw [sum_tries, sum_tries, hist_length]; exact hN)
    obtain ⟨s, hs, h1, h2⟩ := visit_of_lt hi
    exact ⟨s, hs, by rw [h1, h2]⟩
  by_cases hω : ∃ ω, fits y ω H
  · obtain ⟨ω, hω⟩ := hω
    obtain ⟨h1, h2⟩ := Nat.find_spec (hex ω)
    have hmin : ∀ s < Nat.find (hex ω), tries (σ (hist y σ ω s)) (hist y σ ω s) < tries (σ (hist y σ ω s)) H := by
      intro s hs; by_contra h3; exact Nat.find_min (hex ω) hs ⟨hs.trans h1, not_lt.1 h3⟩
    have hall : ∀ j, tries j (hist y σ ω (Nat.find (hex ω))) ≤ tries j H := by
      intro j; by_contra h3
      obtain ⟨s, hs, h4, h5⟩ := visit_of_lt (not_le.1 h3)
      have := hmin s hs; rw [h4, h5] at this; exact lt_irrefl _ this
    refine ⟨σ (hist y σ ω (Nat.find (hex ω))), fun ω' h' => ⟨_, h1, by rw [← hist_agree hω h' hmin], ?_, ?_⟩⟩
    · rw [← hist_agree hω h' hmin]; exact le_antisymm (hall _) h2
    · rw [← hist_agree hω h' hmin]; exact hall
  · exact ⟨σ [], fun ω h => absurd ⟨ω, h⟩ hω⟩

/-- What the competitor loses in practices that the counts `c` do not cover. -/
noncomputable def restOn (y : I → ℕ → Ω → O) (g : I → List (I × O) → Ω → ℝ≥0∞) (σ : List (I × O) → I) (N : ℕ) (c : I → ℕ) (ω : Ω) : ℝ≥0∞ :=
  ∑ t ∈ Finset.range N, if c (σ (hist y σ ω t)) ≤ tries (σ (hist y σ ω t)) (hist y σ ω t) then paidOn y g σ ω t else 0

lemma restOn_anti {σ : List (I × O) → I} {N : ℕ} {c c' : I → ℕ} (h : ∀ i, c i ≤ c' i) (ω : Ω) : restOn y g σ N c' ω ≤ restOn y g σ N c ω := by
  refine Finset.sum_le_sum fun t _ => ?_
  split_ifs with h1 h2 h2
  · exact le_rfl
  · exact absurd ((h _).trans h1) h2
  · exact zero_le
  · exact le_rfl

lemma restOn_step (hd : Drift y g l e) {σ : List (I × O) → I} {N : ℕ} {b : I} {H : List (I × O)} {ω : Ω} (hω : fits y ω H)
    (h : ∃ t < N, σ (hist y σ ω t) = b ∧ tries b (hist y σ ω t) = tries b H ∧ ∀ j, tries j (hist y σ ω t) ≤ tries j H) :
    g b H ω + l * restOn y g σ N (fun i => tries i H + if b = i then 1 else 0) ω ≤ l * restOn y g σ N (fun i => tries i H) ω + e := by
  obtain ⟨t, ht, h1, h2, h3⟩ := h
  have ht' := Finset.mem_range.2 ht
  have h5 : g b H ω ≤ l * paidOn y g σ ω t + e := by rw [paidOn, h1]; exact hd b H _ ω hω (fits_hist t) h3 h2
  have h6 : paidOn y g σ ω t + restOn y g σ N (fun i => tries i H + if b = i then 1 else 0) ω ≤ restOn y g σ N (fun i => tries i H) ω := by
    rw [restOn, restOn, ← Finset.add_sum_erase _ _ ht', ← Finset.add_sum_erase _ _ ht', ← add_assoc]
    refine add_le_add ?_ (Finset.sum_le_sum fun s _ => ?_)
    · rw [ite_eq_right (by rw [h1, h2]; simp), add_zero, ite_eq_left (by rw [h1, h2])]
    · have hc : tries (σ (hist y σ ω s)) H ≤ tries (σ (hist y σ ω s)) H + if b = σ (hist y σ ω s) then 1 else 0 := Nat.le_add_right _ _
      generalize (tries (σ (hist y σ ω s)) H + if b = σ (hist y σ ω s) then 1 else 0) = c' at hc ⊢
      split_ifs with h3 h4 h4
      · exact le_rfl
      · exact absurd (hc.trans h3) h4
      · exact zero_le
      · exact le_rfl
  calc _ ≤ (l * paidOn y g σ ω t + e) + l * restOn y g σ N (fun i => tries i H + if b = i then 1 else 0) ω := add_le_add h5 le_rfl
    _ = l * (paidOn y g σ ω t + restOn y g σ N (fun i => tries i H + if b = i then 1 else 0) ω) + e := by ring
    _ ≤ _ := add_le_add (mul_le_mul_right h6 l) le_rfl

lemma riskOn_le (hy : ∀ i k, Measurable (y i k)) (hg : ∀ i H, Measurable (g i H)) (hd : Drift y g l e) (hp : BalancedOn μ y g p) (hl : l ≠ ⊤) (σ : List (I × O) → I) (N : ℕ) :
    ∀ n H, n + H.length ≤ N → riskOn μ y g p n H ≤
      Fintype.card I * (l * ∫⁻ ω in {ω | fits y ω H}, restOn y g σ N (fun i => tries i H) ω ∂μ + n * e * μ {ω | fits y ω H})
  | 0, H, _ => by simp [riskOn]
  | n + 1, H, hn => by
    obtain ⟨b, hb⟩ := first_uncovered_all (y := y) (σ := σ) (H := H) (N := N) (by omega)
    set K : ℝ≥0∞ := (Fintype.card I : ℝ≥0∞)
    set v := μ {ω | fits y ω H} with hv
    set L : I → ℝ≥0∞ := fun i => ∫⁻ ω in {ω | fits y ω H}, g i H ω ∂μ with hL
    set R : ℝ≥0∞ := ∫⁻ ω in {ω | fits y ω H}, restOn y g σ N (fun i => tries i H) ω ∂μ with hR
    set R' : I → ℝ≥0∞ := fun i => ∫⁻ ω in {ω | fits y ω H}, restOn y g σ N (fun j => tries j H + if i = j then 1 else 0) ω ∂μ with hR'
    have hvs : ∀ i, ∑' o, μ {ω | fits y ω ((i, o) :: H)} = v := fun i => by
      have := split_outcome (μ := μ) hy H i fun _ => 1
      simpa using this
    have h1 : ∀ i, ∑' o, riskOn μ y g p n ((i, o) :: H) ≤ K * (l * R' i + n * e * v) := by
      intro i
      calc _ ≤ ∑' o, K * (l * ∫⁻ ω in {ω | fits y ω ((i, o) :: H)}, restOn y g σ N (fun j => tries j H + if i = j then 1 else 0) ω ∂μ + n * e * μ {ω | fits y ω ((i, o) :: H)}) :=
            tsum_le_tsum fun o => riskOn_le hy hg hd hp hl σ N n ((i, o) :: H) (by simp; omega)
        _ = _ := by rw [ENNReal.tsum_mul_left, CompleteLattice.summable.tsum_add CompleteLattice.summable, ENNReal.tsum_mul_left, ENNReal.tsum_mul_left, split_outcome hy, hvs]
    have h2 : ∀ i, R' i ≤ R := fun i => lintegral_mono fun ω => restOn_anti (fun j => Nat.le_add_right _ _) ω
    have h3 : L b + l * R' b ≤ l * R + e * v := by
      rw [hL, hR', hR, hv]; dsimp only
      rw [← lintegral_const_mul' _ _ hl, ← lintegral_const_mul' _ _ hl, ← lintegral_add_left (hg _ _), ← setLIntegral_const, ← lintegral_add_right _ measurable_const]
      exact setLIntegral_mono' (fits_meas hy H) fun ω hω => restOn_step hd hω (hb ω hω)
    have h4 : ∑ i, p H i * L i ≤ K * (p H b * L b) := by
      refine (Finset.sum_le_card_nsmul _ _ _ fun i _ => hp.same H i b).trans ?_
      rw [nsmul_eq_mul, Finset.card_univ]
    calc riskOn μ y g p (n + 1) H = ∑ i, p H i * L i + ∑ i, p H i * ∑' o, riskOn μ y g p n ((i, o) :: H) := by
          rw [riskOn, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => mul_add _ _ _
      _ ≤ K * (p H b * L b) + ∑ i, p H i * (K * (l * R' i + n * e * v)) := add_le_add h4 (Finset.sum_le_sum fun i _ => mul_le_mul_right (h1 i) _)
      _ = K * (p H b * (L b + l * R' b + n * e * v)) + ∑ i ∈ Finset.univ.erase b, p H i * (K * (l * R' i + n * e * v)) := by
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ b)]; ring
      _ ≤ K * (p H b * (l * R + e * v + n * e * v)) + ∑ i ∈ Finset.univ.erase b, p H i * (K * (l * R + e * v + n * e * v)) := by
          gcongr with i
          exact (mul_le_mul_right (h2 i) l).trans (le_add_of_nonneg_right zero_le)
      _ = ∑ i, p H i * (K * (l * R + e * v + n * e * v)) := by rw [← Finset.add_sum_erase _ _ (Finset.mem_univ b)]; ring
      _ = _ := by rw [← Finset.sum_mul, hp.one, one_mul]; push_cast; ring

/-- Any prior, and the loss of a practice may depend on all that was done before, other skills included. If practice of others raises it by at most a factor `l` and an amount
`e`, equal spending loses at most `K` times (`l` times what any agent loses, plus `e` per episode). -/
theorem coupled_ratio [IsProbabilityMeasure μ] (hy : ∀ i k, Measurable (y i k)) (hg : ∀ i H, Measurable (g i H)) (hd : Drift y g l e) (hp : BalancedOn μ y g p) (hl : l ≠ ⊤)
    (σ : List (I × O) → I) (N : ℕ) : riskOn μ y g p N [] ≤ Fintype.card I * (l * ∫⁻ ω, ∑ t ∈ Finset.range N, paidOn y g σ ω t ∂μ + N * e) := by
  simpa [restOn, tries, fits] using riskOn_le hy hg hd hp hl σ N N [] (by simp)

/-- `riskOn` and `paidOn` are one yardstick. -/
theorem riskOn_eq (hy : ∀ i k, Measurable (y i k)) (hg : ∀ i H, Measurable (g i H)) (σ : List (I × O) → I) (N : ℕ) :
    riskOn μ y g (fun H i => if i = σ H then 1 else 0) N [] = ∫⁻ ω, ∑ t ∈ Finset.range N, paidOn y g σ ω t ∂μ := by
  have key : ∀ n H, (∀ ω, fits y ω H → hist y σ ω H.length = H) →
      riskOn μ y g (fun H i => if i = σ H then 1 else 0) n H = ∫⁻ ω in {ω | fits y ω H}, ∑ t ∈ Finset.range n, paidOn y g σ ω (H.length + t) ∂μ := by
    intro n
    induction n with
    | zero => intro H _; simp [riskOn]
    | succ n ih =>
      intro H hH
      have h1 : ∀ o ω, fits y ω ((σ H, o) :: H) → hist y σ ω ((σ H, o) :: H).length = (σ H, o) :: H := by
        intro o ω h; rw [List.length_cons, hist, hH ω h.1, h.2]
      rw [riskOn, Finset.sum_eq_single (σ H) (fun i _ hi => by simp [hi]) (by simp), ite_eq_left rfl, one_mul, tsum_congr fun o => ih _ (h1 o)]
      simp only [List.length_cons]
      rw [split_outcome hy, ← lintegral_add_left (hg _ _)]
      refine setLIntegral_congr_fun (fits_meas hy H) fun ω hω => ?_
      rw [Finset.sum_range_succ', add_comm, paidOn, add_zero, hH ω hω]
      exact congrArg (· + _) (Finset.sum_congr rfl fun t _ => by rw [add_assoc, add_comm 1 t])
  simpa [fits] using key N [] fun ω _ => rfl

end Coupled

/-! ### Help from another skill is invisible to a price per skill -/

inductive Three | first | goal | safe
  deriving DecidableEq, Fintype
open Three

/-- One practice of `first`, at loss 1, makes `goal` free. Before that `goal` loses 1. `safe` always loses 1/2. -/
noncomputable def key3 (i : Three) (c : Three → ℕ) : ℝ := match i with
  | first => 1
  | goal => if c first = 0 then 1 else 0
  | safe => 1 / 2

lemma key3_mem (i : Three) (c : Three → ℕ) : 0 ≤ key3 i c ∧ key3 i c ≤ 1 := by
  cases i <;> simp only [key3] <;> (try split_ifs) <;> norm_num

/-- The price of skill `i` when the others stay as they are. -/
noncomputable def alonePrice (β : ℝ) (i : Three) (H : List (Three × Unit)) : ℝ :=
  (course 1 (fun k => key3 i (Function.update (fun j => tries j H) i k)) fun _ => key3_mem _ _).price β (about i H)

/-- Everything is known, practice of one skill only helps the others, and there are three skills. A rule of least price per skill, others held fixed, never makes the investment that
helps another skill, whatever its discount: its loss grows for ever, against 1. -/
theorem help_unseen {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1) :
    (∀ i c c', (∀ j, c' j ≤ c j) → key3 i c ≤ key3 i c') ∧
    ∃ σ : List (Three × Unit) → Three, ∀ r, (∀ H i, alonePrice β (r H) H ≤ alonePrice β i H) → ∀ N : ℕ,
      let L := fun (τ : List (Three × Unit) → Three) => ∑ t ∈ Finset.range N,
        key3 (τ (hist (fun _ _ _ => ()) τ () t)) fun j => tries j (hist (fun _ _ _ => ()) τ () t)
      L σ ≤ 1 ∧ L r = N / 2 := by
  refine ⟨fun i c c' h => ?_, fun H => if tries first H = 0 then first else goal, fun r hr N => ⟨?_, ?_⟩⟩
  · cases i <;> simp only [key3] <;> try exact le_rfl
    have := h first; split_ifs <;> first | omega | norm_num
  · set σ : List (Three × Unit) → Three := fun H => if tries first H = 0 then first else goal with hσ
    have h2 : ∀ t, tries first (hist (fun _ _ _ => ()) σ () (t + 1)) = 1 := by
      intro t; induction t with
      | zero => rw [tries_step]; simp [hist, tries, hσ]
      | succ t ih =>
        have h4 : σ (hist (fun _ _ _ => ()) σ () (t + 1)) = goal := by
          change (if tries first (hist (fun _ _ _ => ()) σ () (t + 1)) = 0 then first else goal) = goal
          rw [ih]; rfl
        rw [tries_step, ih, h4]; simp
    have h3 : ∀ t, key3 (σ (hist (fun _ _ _ => ()) σ () t)) (fun j => tries j (hist (fun _ _ _ => ()) σ () t)) = if t = 0 then 1 else 0 := by
      intro t; cases t with
      | zero => simp [hist, tries, hσ, key3]
      | succ t =>
        have h4 : σ (hist (fun _ _ _ => ()) σ () (t + 1)) = goal := by
          change (if tries first (hist (fun _ _ _ => ()) σ () (t + 1)) = 0 then first else goal) = goal
          rw [h2]; rfl
        rw [h4]; simp [key3, h2]
    simp_rw [h3]; rw [Finset.sum_ite_eq']; split_ifs <;> norm_num
  · have hs : ∀ H, tries first H = 0 → r H = safe := by
      intro H hH
      have h2 : alonePrice β safe H ≤ 1 / 2 := course_price_le h0 h1 zero_le_one _
      have h3 := hr H safe
      have h4 : ∀ i, i ≠ safe → 1 ≤ alonePrice β i H := by
        intro i hi
        refine course_price_ge h0 h1 zero_le_one le_rfl fun k _ => ?_
        cases i
        · simp [key3]
        · simp [key3, hH]
        · exact absurd rfl hi
      by_contra h5
      linarith [h4 _ h5]
    have h2 : ∀ t, tries first (hist (fun _ _ _ => ()) r () t) = 0 := by
      intro t; induction t with
      | zero => rfl
      | succ t ih => rw [tries_step, ih, hs _ ih]; simp
    dsimp only
    rw [Finset.sum_congr rfl fun t _ => show key3 (r (hist (fun _ _ _ => ()) r () t)) (fun j => tries j (hist (fun _ _ _ => ()) r () t)) = 1 / 2 by rw [hs _ (h2 t)]; rfl]
    simp; ring

end Practice
end Bamdp

#print axioms Bamdp.Practice.commits_le
#print axioms Bamdp.Practice.commits_exists
#print axioms Bamdp.Practice.invest_price
#print axioms Bamdp.Practice.hopping
#print axioms Bamdp.Practice.harm_mono
#print axioms Bamdp.Practice.fixed_of_discounted
#print axioms Bamdp.Practice.harm_const
#print axioms Bamdp.Practice.rough_const
#print axioms Bamdp.Practice.near_rested
#print axioms Bamdp.Practice.tied_le
#print axioms Bamdp.Practice.tied_const
#print axioms Bamdp.Practice.harm_needed
#print axioms Bamdp.Practice.balancedOn_exists
#print axioms Bamdp.Practice.coupled_ratio
#print axioms Bamdp.Practice.riskOn_eq
#print axioms Bamdp.Practice.help_unseen
