import BamdpPracticeRough

/-!
# Finds that are kept, and prices that are only nearly right

`BamdpPractice` prices a skill by the least (expected loss) / (expected length) over all stretches of practice, assumes that practice never makes a skill worse, and takes the prices as
exact. Here every state of a skill is saved and one may go back to the best of them, and the prices may come from a poorer set of plans than all of them. Skills are independent.
A move is `(i, true)`, practise skill `i`, or `(i, false)`, live by the best that skill `i` has saved, which loses `best i h` after practices that showed `h` and shows nothing new.
`N` episodes, `β = N / (N + 1)`, `q = (1 + 1/N)^(N-1) < e`. `short σ N`: expected loss of `σ` in `N` episodes, less that of the best practice there is in the world (`F` on average).

**Finds that are kept.**
* `keptPrice`: the least expected loss per episode over all ways to practise a skill, stop on what is seen, and live by the best found. The rule (`Rule`) takes a skill of least price,
  practises it while its price is below the loss of its best saved state, and else lives by that state. It decides afresh in every episode.
* `kept_optimal`: with a discount no agent does better. `kept_const`, `kept_const_exp`: in `N` episodes `short r ≤ (1 + q) short σ`, a factor below `1 + e`, for any number of skills.
* `Saves` is what is asked for. `record_saves`: it holds if each practice shows what its state loses, whatever practice does to the learner. "Practice never makes a skill worse" is
  not needed. `harmless_saves`: it also holds under that assumption with nothing saved.

**Prices that are off.** A set of plans (`Plans`) gives a price (`priceOf`) if what is left of a plan after one practice is again a plan of the set.
* `price_le`, `price_const`: if that price is at most `ρ (least price) + ε`, the rule that looks at it afresh in every episode has
  `short r ≤ ρ (1 + q) short σ + q (N + 1) ((ρ - 1) F + ε)`. There is no hopping between skills, as there is (`hopping`) for estimates that are off by a factor in any other way.
* `looks`, `look_const`: one look is such a set. Practise `b` times whatever it shows, then live by the best found, leave, or practise `c` times more, `b` and `c` free, counted from now.
* `one_look_unbounded`: `ρ` has no bound for one look. A skill is dead or not, which the first practice shows; if not, practice `M` shows whether it comes good, chance 1/2, and until
  then it costs 1 per episode. A steady skill loses 1/5. In `M^2` episodes the rule by one look loses at least `M / 10`, another agent at most 2.

What it does not say.
* The loss of a saved state is seen without noise. With noise the expected loss of the best saved state can rise with more practice, `Saves.anti` fails, and nothing here applies.
* Practice `k + 1` of a skill does not depend on the saved state it starts from. A choice between saved states to practise from is not covered.
* Nothing bounds `ρ` for one look in a given family of beliefs, such as Gaussian ones.
* The gap in `one_look_unbounded` is against best stopping. Whether two looks, or any fixed number, have a constant is not proved either way.
* No claim that anything here is new.
-/

open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace Price

/-! ### Agents that practise a skill or live by what it has saved -/

section Tape
variable {I O : Type*} [Nonempty O] {E : I → Type*} [MeasurableSpace O] [∀ i, MeasurableSpace (E i)] {B : ℝ}

/-- The practices in a history. -/
def strip : List ((I × Bool) × O) → List (I × O)
  | [] => []
  | e :: H => if e.1.2 then (e.1.1, e.2) :: strip H else strip H

/-- What the practices of skill `i` have shown, newest first. Living by a skill shows nothing new. -/
noncomputable def own (i : I) (H : List ((I × Bool) × O)) : List O := about i (strip H)

/-- Move `(i, true)`: practise skill `i`. Move `(i, false)`: live by the best that skill `i` has saved. -/
noncomputable def sees (A : ∀ i, Skill (E i) O B) (m : I × Bool) (k : ℕ) (ω : ∀ i, E i) : O := if m.2 then (A m.1).out k (ω m.1) else Classical.arbitrary O

/-- What move `m` loses after `H`. `best i h`: what an episode by the best saved state of skill `i` loses, after practices that showed `h`. -/
noncomputable def cost (A : ∀ i, Skill (E i) O B) (best : I → List O → ℝ) (H : List ((I × Bool) × O)) (m : I × Bool) (ω : ∀ i, E i) : ℝ :=
  if m.2 then (A m.1).loss (own m.1 H).length (ω m.1) else best m.1 (own m.1 H)

variable {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {σ : List ((I × Bool) × O) → I × Bool} {ω ω0 : ∀ i, E i}

lemma strip_length (H : List ((I × Bool) × O)) : (strip H).length ≤ H.length := by
  induction H with
  | nil => rfl
  | cons e H ih => rw [strip]; split_ifs <;> simp <;> omega

lemma own_try (i : I) (o : O) (H : List ((I × Bool) × O)) : own i (((i, true), o) :: H) = o :: own i H := by simp [own, strip, about]
lemma own_live (i j : I) (o : O) (H : List ((I × Bool) × O)) : own j (((i, false), o) :: H) = own j H := by simp [own, strip]
lemma own_other {i j : I} (h : i ≠ j) (b : Bool) (o : O) (H : List ((I × Bool) × O)) : own j (((i, b), o) :: H) = own j H := by cases b <;> simp [own, strip, about, h]

lemma own_length (i : I) (H : List ((I × Bool) × O)) : (own i H).length = tries (i, true) H := by
  induction H with
  | nil => rfl
  | cons e H ih =>
    obtain ⟨⟨j, b⟩, o⟩ := e
    by_cases h : j = i
    · subst h
      cases b
      · rw [own_live, ih]; simp [tries]
      · rw [own_try, List.length_cons, ih]; simp [tries]
    · rw [own_other h, ih]; simp [tries, h]

lemma sum_own [Fintype I] (H : List ((I × Bool) × O)) : ∑ i, (own i H).length ≤ H.length := by
  have : ∑ i, (own i H).length = (strip H).length := by simp only [own, about_length, sum_tries]
  rw [this]; exact strip_length H

lemma fits_own {H : List ((I × Bool) × O)} (h : fits (sees A) ω0 H) : fits (sees A) ω H ↔ ω ∈ Set.pi Set.univ fun i => (A i).at_ (own i H) := by
  induction H with
  | nil => simp [fits, own, strip, about, Skill.at_]
  | cons e H ih =>
    obtain ⟨⟨i, b⟩, o⟩ := e
    rw [fits, ih h.1, Set.mem_univ_pi, Set.mem_univ_pi]
    have h2 := h.2
    cases b
    · simp only [own_live]
      exact ⟨fun h3 => h3.1, fun h3 => ⟨h3, h2⟩⟩
    · constructor
      · rintro ⟨h3, h4⟩ j
        by_cases hj : i = j
        · subst hj; rw [own_try]; exact ⟨h3 i, by rw [own_length]; simpa [sees] using h4⟩
        · rw [own_other hj]; exact h3 j
      · intro h3
        refine ⟨fun j => ?_, ?_⟩
        · by_cases hj : i = j
          · subst hj; have := h3 i; rw [own_try] at this; exact this.1
          · have := h3 j; rwa [own_other hj] at this
        · have := h3 i; rw [own_try] at this; have := this.2; rw [own_length] at this; simpa [sees] using this

lemma cell (t : ℕ) : {ω | hist (sees A) σ ω t = hist (sees A) σ ω0 t} = Set.pi Set.univ fun i => (A i).at_ (own i (hist (sees A) σ ω0 t)) := by
  ext ω
  rw [← fits_own (fits_hist t), Set.mem_ofPred_eq]
  constructor
  · intro h; rw [← h]; exact fits_hist t
  · intro h
    refine (hist_agree (fits_hist t) h fun s hs => ?_).symm
    refine lt_of_lt_of_le ?_ (tries_mono _ (Nat.succ_le_of_lt hs))
    dsimp only; rw [tries_step, ite_eq_left rfl]; exact Nat.lt_succ_self _

lemma own_hist (i : I) (t : ℕ) : own i (hist (sees A) σ ω t) = pre (A i) (ω i) (own i (hist (sees A) σ ω t)).length := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [hist]
    obtain ⟨j, b, h⟩ : ∃ j b, σ (hist (sees A) σ ω t) = (j, b) := ⟨_, _, rfl⟩
    rw [h]
    by_cases hj : j = i
    · subst hj
      cases b
      · rw [own_live]; exact ih
      · rw [own_try, List.length_cons, pre, ← ih]; simp [sees, own_length]
    · rw [own_other hj]; exact ih

lemma own_mono (i : I) : Monotone fun t => (own i (hist (sees A) σ ω t)).length := fun s t h => by
  simp only [own_length]; exact tries_mono _ h

variable [MeasurableSingletonClass O] [Countable O] [Fintype I]

lemma hist_meas (t : ℕ) : @Measurable _ _ _ ⊤ fun ω => hist (sees A) σ ω t := by
  let _ : MeasurableSpace (List ((I × Bool) × O)) := ⊤
  refine measurable_to_countable' fun H => ?_
  by_cases h : ∃ ω0, hist (sees A) σ ω0 t = H
  · obtain ⟨ω0, rfl⟩ := h
    have := cell (A := A) (σ := σ) (ω0 := ω0) t
    change MeasurableSet {ω | hist (sees A) σ ω t = hist (sees A) σ ω0 t}
    rw [this]; exact box_meas (A := A) _
  · convert MeasurableSet.empty; ext ω; simpa using fun h1 => h ⟨ω, h1⟩

lemma hist_nice (t : ℕ) {F : List ((I × Bool) × O) → (∀ i, E i) → ℝ} {C : ℝ} (hm : ∀ H, Measurable (F H)) (hC : ∀ H ω, |F H ω| ≤ C) :
    Nice fun ω => F (hist (sees A) σ ω t) ω := by
  let _ : MeasurableSpace (List ((I × Bool) × O)) := ⊤
  refine ⟨?_, C, fun ω => hC _ _⟩
  have h1 : Measurable fun q : List ((I × Bool) × O) × (∀ i, E i) => F q.1 q.2 := measurable_from_prod_countable_right hm
  exact h1.comp ((hist_meas t).prodMk measurable_id)

lemma by_history (t : ℕ) {D : (∀ i, E i) → ℝ} (hD : Nice D)
    (h : ∀ ω0, 0 ≤ ∫ ω in {ω | hist (sees A) σ ω t = hist (sees A) σ ω0 t}, D ω ∂prior A) : 0 ≤ ∫ ω, D ω ∂prior A := by
  let _ : MeasurableSpace (List ((I × Bool) × O)) := ⊤
  have hm : ∀ H, MeasurableSet {ω | hist (sees A) σ ω t = H} := fun H => hist_meas (A := A) (σ := σ) t (measurableSet_singleton H)
  have h1 : (⋃ H, {ω | hist (sees A) σ ω t = H}) = Set.univ := by ext ω; simp
  rw [← setIntegral_univ, ← h1, integral_iUnion hm (fun H H' hne => Set.disjoint_left.2 fun ω h2 h3 => hne (h2.symm.trans h3)) hD.int.integrableOn]
  refine tsum_nonneg fun H => ?_
  by_cases h2 : ∃ ω0, hist (sees A) σ ω0 t = H
  · obtain ⟨ω0, rfl⟩ := h2; exact h ω0
  · rw [show {ω | hist (sees A) σ ω t = H} = ∅ by ext ω; simpa using fun h3 => h2 ⟨ω, h3⟩]; simp

variable (A best) in
/-- What agent `σ` loses in episode `t`. -/
noncomputable def lost (σ : List ((I × Bool) × O) → I × Bool) (ω : ∀ i, E i) (t : ℕ) : ℝ := cost A best (hist (sees A) σ ω t) (σ (hist (sees A) σ ω t)) ω

variable (A best) in
/-- Its mean. -/
noncomputable def loss (σ : List ((I × Bool) × O) → I × Bool) (t : ℕ) : ℝ := ∫ ω, lost A best σ ω t ∂prior A

variable (hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B)
include hbest

lemma cost_mem (H : List ((I × Bool) × O)) (m : I × Bool) (ω : ∀ i, E i) : 0 ≤ cost A best H m ω ∧ cost A best H m ω ≤ B := by
  rw [cost]; split_ifs
  · exact ⟨(A _).loss_nonneg _ _, (A _).loss_le _ _⟩
  · exact hbest _ _

lemma cost_meas (H : List ((I × Bool) × O)) (m : I × Bool) : Measurable (cost A best H m) := by
  unfold cost; split_ifs
  · exact ((A _).loss_meas _).comp (measurable_pi_apply _)
  · exact measurable_const

lemma lost_nice (t : ℕ) : Nice (lost A best σ · t) :=
  hist_nice (F := fun H ω => cost A best H (σ H) ω) (C := B) t (fun H => cost_meas hbest H _) fun H ω => by
    have := cost_mem (A := A) hbest H (σ H) ω
    rw [abs_of_nonneg this.1]; exact this.2

lemma loss_mem (t : ℕ) : 0 ≤ loss A best σ t ∧ loss A best σ t ≤ B := by
  refine ⟨integral_nonneg fun ω => (cost_mem hbest _ _ _).1, ?_⟩
  have h2 := integral_mono (μ := prior A) (lost_nice (A := A) (σ := σ) hbest t).int (Nice.const B).int fun ω => (cost_mem (A := A) hbest (hist (sees A) σ ω t) (σ (hist (sees A) σ ω t)) ω).2
  rwa [integral_const, probReal_univ, one_smul] at h2

omit hbest in
/-- One practice, seen from the history. `Φ` may change only with the practised skill. -/
lemma step_try {β C c : ℝ} (t : ℕ) (ω0 : ∀ i, E i) {Φ ch : List ((I × Bool) × O) → ℝ} {φ : List O → ℝ} {i : I} (hm : σ (hist (sees A) σ ω0 t) = (i, true)) (hφ : ∀ h, |φ h| ≤ C)
    (hΦ : ∀ o, Φ (((i, true), o) :: hist (sees A) σ ω0 t) = φ (o :: own i (hist (sees A) σ ω0 t)) + c) :
    ∫ ω in {ω | hist (sees A) σ ω t = hist (sees A) σ ω0 t}, (lost A best σ ω t - ch (hist (sees A) σ ω t) + β * Φ (hist (sees A) σ ω (t + 1)) - Φ (hist (sees A) σ ω t)) ∂prior A =
    (prior A).real {ω | hist (sees A) σ ω t = hist (sees A) σ ω0 t} *
      ((A i).next β φ (ch (hist (sees A) σ ω0 t)) (own i (hist (sees A) σ ω0 t)) + (β * c - Φ (hist (sees A) σ ω0 t))) := by
  set H := hist (sees A) σ ω0 t with hH
  have h1 : ∀ ω ∈ {ω | hist (sees A) σ ω t = H}, lost A best σ ω t - ch (hist (sees A) σ ω t) + β * Φ (hist (sees A) σ ω (t + 1)) - Φ (hist (sees A) σ ω t) =
      ((A i).loss (own i H).length (ω i) - ch H + β * φ ((A i).out (own i H).length (ω i) :: own i H)) + (β * c - Φ H) := fun ω hω => by
    have hω : hist (sees A) σ ω t = H := hω
    rw [lost, hist, hω, hm]
    simp only [cost, sees, ite_true]
    rw [hΦ, own_length]; ring
  rw [setIntegral_congr_fun (by rw [hH, cell]; exact box_meas (A := A) _) h1]
  have hn := Skill.nice_step (A := A i) (β := β) hφ (ch H) (own i H)
  have hn' : Nice fun ω : ∀ i, E i => (A i).loss (own i H).length (ω i) - ch H + β * φ ((A i).out (own i H).length (ω i) :: own i H) :=
    ⟨hn.1.comp (measurable_pi_apply i), hn.2.imp fun C h e => h _⟩
  rw [integral_add hn'.int (Nice.const _).int, setIntegral_const, smul_eq_mul, mul_add]
  refine congrArg (· + _) ?_
  rw [hH, cell]
  exact box_integral (A := A) (strip H) i hn

omit hbest in
/-- One episode of living by what is saved. -/
lemma step_live {β : ℝ} (t : ℕ) (ω0 : ∀ i, E i) {Φ ch : List ((I × Bool) × O) → ℝ} {i : I} (hm : σ (hist (sees A) σ ω0 t) = (i, false)) :
    ∫ ω in {ω | hist (sees A) σ ω t = hist (sees A) σ ω0 t}, (lost A best σ ω t - ch (hist (sees A) σ ω t) + β * Φ (hist (sees A) σ ω (t + 1)) - Φ (hist (sees A) σ ω t)) ∂prior A =
    (prior A).real {ω | hist (sees A) σ ω t = hist (sees A) σ ω0 t} *
      (best i (own i (hist (sees A) σ ω0 t)) - ch (hist (sees A) σ ω0 t) + β * Φ (((i, false), Classical.arbitrary O) :: hist (sees A) σ ω0 t) - Φ (hist (sees A) σ ω0 t)) := by
  set H := hist (sees A) σ ω0 t with hH
  have h1 : ∀ ω ∈ {ω | hist (sees A) σ ω t = H}, lost A best σ ω t - ch (hist (sees A) σ ω t) + β * Φ (hist (sees A) σ ω (t + 1)) - Φ (hist (sees A) σ ω t) =
      best i (own i H) - ch H + β * Φ (((i, false), Classical.arbitrary O) :: H) - Φ H := fun ω hω => by
    have hω : hist (sees A) σ ω t = H := hω
    rw [lost, hist, hω, hm]; simp [cost, sees]
  rw [setIntegral_congr_fun (by rw [hH, cell]; exact box_meas (A := A) _) h1, setIntegral_const, smul_eq_mul]

omit hbest in
/-- A history that happens leaves every skill possible, or it has chance 0. -/
lemma alive_or (t : ℕ) (ω0 : ∀ i, E i) (i : I) : (prior A).real {ω | hist (sees A) σ ω t = hist (sees A) σ ω0 t} = 0 ∨ (A i).law.real ((A i).at_ (own i (hist (sees A) σ ω0 t))) ≠ 0 := by
  rw [cell, Measure.real, prior, Measure.pi_pi, ENNReal.toReal_prod]
  by_cases h : (A i).law.real ((A i).at_ (own i (hist (sees A) σ ω0 t))) = 0
  · exact Or.inl (Finset.prod_eq_zero (Finset.mem_univ i) h)
  · exact Or.inr h

omit hbest in
/-- How many of the first `T` practices come before their skill has the count `c`. -/
lemma early_tries (ω : ∀ i, E i) (c : I → ℕ) (T : ℕ) :
    ((Finset.range T).filter fun s => (σ (hist (sees A) σ ω s)).2 = true ∧ (own (σ (hist (sees A) σ ω s)).1 (hist (sees A) σ ω s)).length < c (σ (hist (sees A) σ ω s)).1).card ≤
      ∑ i, min (c i) (own i (hist (sees A) σ ω T)).length := by
  induction T with
  | zero => simp
  | succ T ih =>
    have mono : ∀ j, min (c j) (own j (hist (sees A) σ ω T)).length ≤ min (c j) (own j (hist (sees A) σ ω (T + 1))).length := fun j => min_le_min le_rfl (own_mono j T.le_succ)
    rw [Finset.range_add_one, Finset.filter_insert]
    split_ifs with h
    · rw [Finset.card_insert_of_notMem (by simp)]
      refine (Nat.succ_le_succ ih).trans (Finset.sum_lt_sum (fun j _ => mono j) ⟨(σ (hist (sees A) σ ω T)).1, Finset.mem_univ _, ?_⟩)
      have h2 : (own (σ (hist (sees A) σ ω T)).1 (hist (sees A) σ ω (T + 1))).length = (own (σ (hist (sees A) σ ω T)).1 (hist (sees A) σ ω T)).length + 1 := by
        rw [own_length, own_length, tries_step, ite_eq_left (show σ (hist (sees A) σ ω T) = ((σ (hist (sees A) σ ω T)).1, true) from Prod.ext rfl h.1)]
      rw [h2]; omega
    · exact ih.trans (Finset.sum_le_sum fun j _ => mono j)
end Tape

/-! ### What agents are charged, and what the rule pays -/

section Two
variable {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] {B : ℝ}

/-- `U x h`: a floor under (loss - `x` per episode) for whatever is still done with the skill after `h`, practising and living by it in any order. `p h`: up to this charge nothing can be saved on it.
What such a pair charges is paid by every agent (`due_total`). -/
structure Due (A : Skill E O B) (β : ℝ) (best p : List O → ℝ) (U : ℝ → List O → ℝ) : Prop where
  mem : ∀ h, 0 ≤ p h ∧ p h ≤ best h
  bound : ∀ x h, 0 ≤ x → x ≤ B → -(x / (1 - β)) ≤ U x h ∧ U x h ≤ 0
  zero : ∀ x h, 0 ≤ x → x ≤ p h → U x h = 0
  go : ∀ x h, 0 ≤ x → x ≤ B → U x h ≤ A.next β (U x) x h
  live : ∀ x h, 0 ≤ x → x ≤ B → (1 - β) * U x h ≤ best h - x

/-- `g h`: the price the rule puts on the skill. `D x h`: what it expects to save on it if `x` is charged for each episode. `step`: a price below what living by the skill loses is met by practice,
and what is left after one practice is counted again in `D`. -/
structure Offer (A : Skill E O B) (β : ℝ) (best g : List O → ℝ) (D : ℝ → List O → ℝ) : Prop where
  mem : ∀ h, 0 ≤ g h ∧ g h ≤ best h
  bound : ∀ x h, 0 ≤ x → x ≤ B → -(x / (1 - β)) ≤ D x h ∧ D x h ≤ 0
  zero : ∀ x h, 0 ≤ x → x ≤ g h → D x h = 0
  lip : ∀ x x' h, 0 ≤ x → x ≤ x' → x' ≤ B → D x h ≤ D x' h + (x' - x) / (1 - β)
  step : ∀ x h, A.law.real (A.at_ h) ≠ 0 → g h < best h → g h ≤ x → x ≤ best h → A.next β (D x) x h ≤ D x h

/-- `D`, and above `best h` what is saved by living by the skill as well. -/
noncomputable def ext (best : List O → ℝ) (D : ℝ → List O → ℝ) (x : ℝ) (h : List O) (β : ℝ) : ℝ := D (min x (best h)) h - (x - min x (best h)) / (1 - β)

variable {A : Skill E O B} {β : ℝ} {best g : List O → ℝ} {D : ℝ → List O → ℝ} [MeasurableSingletonClass O] [Countable O]
  (h0 : 0 ≤ β) (h1 : β < 1) (hbest : ∀ h, 0 ≤ best h ∧ best h ≤ B) (hD : Offer A β best g D)
include h0 h1 hbest hD

lemma ext_bound {x : ℝ} (hx : 0 ≤ x) (h : List O) : -(x / (1 - β)) ≤ ext best D x h β ∧ ext best D x h β ≤ 0 := by
  have hb : 0 < 1 - β := by linarith
  have h2 := hD.bound (min x (best h)) h (le_min hx (hbest h).1) ((min_le_right _ _).trans (hbest h).2)
  have h3 : 0 ≤ (x - min x (best h)) / (1 - β) := div_nonneg (sub_nonneg.2 (min_le_left _ _)) hb.le
  refine ⟨?_, by rw [ext]; linarith [h2.2]⟩
  rw [ext, sub_div]; linarith [h2.1]

lemma ext_abs {x : ℝ} (hx : 0 ≤ x) (h : List O) : |ext best D x h β| ≤ x / (1 - β) :=
  abs_le.2 ⟨(ext_bound h0 h1 hbest hD hx h).1, (ext_bound h0 h1 hbest hD hx h).2.trans (div_nonneg hx (by linarith))⟩

lemma ext_zero {x : ℝ} (hx : 0 ≤ x) {h : List O} (hg : x ≤ g h) : ext best D x h β = 0 := by
  rw [ext, min_eq_left (hg.trans (hD.mem h).2), hD.zero x h hx hg]; simp

/-- A price that is what living loses: from there on living saves all that is counted. -/
lemma ext_live {x : ℝ} {h : List O} (hg : g h = best h) (hx : best h ≤ x) : best h - x ≤ (1 - β) * ext best D x h β := by
  have hb : 0 < 1 - β := by linarith
  rw [ext, min_eq_right hx, hD.zero _ h (hbest h).1 hg.ge, zero_sub, mul_neg, mul_div_cancel₀ _ hb.ne']; linarith

lemma ext_step (anti : ∀ o h, best (o :: h) ≤ best h) {x : ℝ} {h : List O} (hh : A.law.real (A.at_ h) ≠ 0) (hg : g h < best h) (hx : g h ≤ x) :
    A.next β (fun h => ext best D x h β) x h ≤ ext best D x h β := by
  have hb : 0 < 1 - β := by linarith
  have hx0 := (hD.mem h).1.trans hx
  set b := min x (best h) with hbd
  have hb0 : 0 ≤ b := le_min hx0 (hbest h).1
  have hbx : b ≤ x := min_le_left _ _
  have hbB : b ≤ B := (min_le_right _ _).trans (hbest h).2
  set c := (x - b) / (1 - β) with hcd
  have hc : 0 ≤ c := div_nonneg (by linarith) hb.le
  have hDb : ∀ h, |D b h| ≤ b / (1 - β) := fun h => abs_le.2 ⟨(hD.bound b h hb0 hbB).1, (hD.bound b h hb0 hbB).2.trans (div_nonneg hb0 hb.le)⟩
  have e1 : A.avg h (fun e => A.loss h.length e - x + β * ext best D x (A.out h.length e :: h) β + c) ≤ A.avg h (fun e => A.loss h.length e - b + β * D b (A.out h.length e :: h)) := by
    refine (Skill.avg_le ((Skill.nice_step (A := A) (ext_abs h0 h1 hbest hD hx0) x h).add (Nice.const c)) (Skill.nice_step (A := A) hDb b h) le_rfl (fun e => ?_) h).trans_eq (add_zero _)
    set h' := A.out h.length e :: h
    have h3 : ext best D x h' β ≤ D b h' - c := by
      rcases le_total x (best h') with h4 | h4
      · have h5 : b = x := min_eq_left (h4.trans (anti _ _))
        rw [ext, min_eq_left h4, hcd, h5]
      · rw [ext, min_eq_right h4]
        rcases le_total (best h') b with h5 | h5
        · have h6 := hD.lip (best h') b h' (hbest h').1 h5 hbB
          have h7 : (x - best h') / (1 - β) = (b - best h') / (1 - β) + c := by rw [hcd, ← add_div]; congr 1; ring
          linarith
        · have h8 : b = best h' := le_antisymm h5 (le_min h4 (anti _ _))
          rw [hcd, h8]
    have h4 : x - b = c - β * c := by rw [hcd]; field_simp
    have h5 := mul_le_mul_of_nonneg_left h3 h0
    rw [mul_sub] at h5
    linarith
  have e2 : A.avg h (fun e => A.loss h.length e - x + β * ext best D x (A.out h.length e :: h) β + c) = A.next β (fun h => ext best D x h β) x h + c := by
    have e3 := Skill.avg_one hh c
    rw [Skill.avg] at e3
    rw [Skill.next, Skill.avg, Skill.avg, integral_add (Skill.nice_step (A := A) (ext_abs h0 h1 hbest hD hx0) x h).int (Nice.const c).int, mul_add, e3]
  have e3 := hD.step b h hh hg (le_min hx hg.le) (min_le_right _ _)
  rw [e2] at e1
  change _ ≤ A.next β (D b) b h at e1
  rw [ext]; linarith
end Two

section Many
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B}
  {best p g : I → List O → ℝ} {U D : I → ℝ → List O → ℝ} {β : ℝ} [MeasurableSingletonClass O] [Countable O]

/-- The highest value before `h`. -/
noncomputable def peak (p : List O → ℝ) : List O → ℝ
  | [] => 0
  | _ :: h => max (peak p h) (p h)

/-- The highest least price met so far. -/
noncomputable def level (g : I → List O → ℝ) (r : List ((I × Bool) × O) → I × Bool) : List ((I × Bool) × O) → ℝ
  | [] => 0
  | _ :: H => max (level g r H) (g (r H).1 (own (r H).1 H))

/-- What move `m` is charged: the highest price the skill has had, and for living by it at least what that loses. -/
noncomputable def charge (best p : I → List O → ℝ) (m : I × Bool) (H : List ((I × Bool) × O)) : ℝ :=
  max (max (peak (p m.1) (own m.1 H)) (p m.1 (own m.1 H))) (if m.2 then 0 else best m.1 (own m.1 H))

/-- **The rule**, looked at afresh in every episode: a skill of least price; it is lived by if that is its price, and practised if practice is cheaper. -/
structure Rule (best g : I → List O → ℝ) (r : List ((I × Bool) × O) → I × Bool) : Prop where
  least : ∀ H j, g (r H).1 (own (r H).1 H) ≤ g j (own j H)
  practise : ∀ H, (r H).2 = true → g (r H).1 (own (r H).1 H) < best (r H).1 (own (r H).1 H)
  live : ∀ H, (r H).2 = false → g (r H).1 (own (r H).1 H) = best (r H).1 (own (r H).1 H)

lemma rule_exists [Nonempty I] (hg : ∀ i h, g i h ≤ best i h) : ∃ r, Rule best g r := by
  choose r hr using fun H : List ((I × Bool) × O) => Finite.exists_min fun i => g i (own i H)
  refine ⟨fun H => (r H, decide (g (r H) (own (r H) H) < best (r H) (own (r H) H))), hr, fun H h => by simpa using h, fun H h => le_antisymm (hg _ _) (by simpa using h)⟩

lemma peak_mem {p : List O → ℝ} (hB : 0 ≤ B) (hp : ∀ h, 0 ≤ p h ∧ p h ≤ B) (h : List O) : 0 ≤ peak p h ∧ peak p h ≤ B := by
  induction h with
  | nil => exact ⟨le_rfl, hB⟩
  | cons o h ih => exact ⟨ih.1.trans (le_max_left _ _), max_le ih.2 (hp h).2⟩

lemma peak_mono (p : List O → ℝ) (S : Skill (E i) O B) (e : E i) : Monotone fun k => peak p (pre S e k) := monotone_nat_of_le_succ fun _ => le_max_left _ _

lemma peak_rough {p g : List O → ℝ} {ρ ε : ℝ} (hρ : 0 ≤ ρ) (hε : 0 ≤ ε) (h : ∀ h, g h ≤ ρ * p h + ε) (l : List O) : peak g l ≤ ρ * peak p l + ε := by
  induction l with
  | nil => simpa [peak] using hε
  | cons o l ih => exact max_le (ih.trans (by gcongr; exact le_max_left _ _)) ((h l).trans (by gcongr; exact le_max_right _ _))

variable (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) (hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B)
include h0 h1 hB hbest

omit h0 h1 in
lemma charge_mem (hp : ∀ i h, 0 ≤ p i h ∧ p i h ≤ best i h) (m : I × Bool) (H : List ((I × Bool) × O)) : 0 ≤ charge best p m H ∧ charge best p m H ≤ B := by
  have h2 := peak_mem hB (fun h => ⟨(hp m.1 h).1, (hp m.1 h).2.trans (hbest _ _).2⟩) (own m.1 H)
  refine ⟨h2.1.trans ((le_max_left _ _).trans (le_max_left _ _)), max_le (max_le h2.2 ((hp _ _).2.trans (hbest _ _).2)) ?_⟩
  split_ifs; exacts [hB, (hbest _ _).2]

omit h0 h1 in
lemma level_mem (hg : ∀ i h, 0 ≤ g i h ∧ g i h ≤ best i h) (r : List ((I × Bool) × O) → I × Bool) (H : List ((I × Bool) × O)) : 0 ≤ level g r H ∧ level g r H ≤ B := by
  induction H with
  | nil => exact ⟨le_rfl, hB⟩
  | cons e H ih => exact ⟨ih.1.trans (le_max_left _ _), max_le ih.2 ((hg _ _).2.trans (hbest _ _).2)⟩

/-- **In every world** the prices the rule meets, put in order, are the least that any agent can be charged, however it mixes practice and living. -/
lemma level_le_charge (anti : ∀ i o h, best i (o :: h) ≤ best i h) (hg : ∀ i h, 0 ≤ g i h ∧ g i h ≤ best i h) {r : List ((I × Bool) × O) → I × Bool} (hr : Rule best g r)
    (σ : List ((I × Bool) × O) → I × Bool) (ω : ∀ i, E i) (n : ℕ) :
    ∑ t ∈ Finset.range n, β ^ t * level g r (hist (sees A) r ω (t + 1)) ≤ ∑ t ∈ Finset.range n, β ^ t * charge best g (σ (hist (sees A) σ ω t)) (hist (sees A) σ ω t) := by
  have h2 := sum_discount h0 h1.le (x := fun t => charge best g (σ (hist (sees A) σ ω t)) (hist (sees A) σ ω t) - level g r (hist (sees A) r ω (t + 1))) (fun T => ?_) n
  · simp only [mul_sub, Finset.sum_sub_distrib] at h2; linarith
  rw [Finset.sum_sub_distrib, sub_nonneg]
  refine sum_ge_of_rank T _ (Finset.card_range T) fun t ht => ?_
  clear ht
  have hex : level g r (hist (sees A) r ω (t + 1)) = 0 ∨ ∃ s ≤ t, level g r (hist (sees A) r ω (t + 1)) = g (r (hist (sees A) r ω s)).1 (own (r (hist (sees A) r ω s)).1 (hist (sees A) r ω s)) := by
    induction t with
    | zero =>
      rcases max_choice (level g r (hist (sees A) r ω 0)) (g (r (hist (sees A) r ω 0)).1 (own (r (hist (sees A) r ω 0)).1 (hist (sees A) r ω 0))) with h | h
      · exact Or.inl h
      · exact Or.inr ⟨0, le_rfl, h⟩
    | succ t ih =>
      rcases max_choice (level g r (hist (sees A) r ω (t + 1))) (g (r (hist (sees A) r ω (t + 1))).1 (own (r (hist (sees A) r ω (t + 1))).1 (hist (sees A) r ω (t + 1)))) with h | h
      · have h3 : level g r (hist (sees A) r ω (t + 1 + 1)) = level g r (hist (sees A) r ω (t + 1)) := h
        rw [h3]; exact ih.imp id fun ⟨s, hs, h4⟩ => ⟨s, hs.trans t.le_succ, h4⟩
      · exact Or.inr ⟨t + 1, le_rfl, h⟩
  rcases hex with h3 | ⟨s0, hs0, h3⟩
  · rw [Finset.filter_eq_empty_iff.2]; · simp
    intro s _; rw [h3, not_lt]; exact (charge_mem hB hbest hg _ _).1
  · refine le_trans (Finset.card_le_card ?_) ((early_tries (A := A) (σ := σ) ω (fun i => (own i (hist (sees A) r ω s0)).length) T).trans
      ((Finset.sum_le_sum fun i _ => min_le_left _ _).trans ((sum_own _).trans (by rw [hist_length]; exact hs0))))
    refine Finset.monotone_filter_right _ fun s _ hs => ?_
    rw [h3] at hs
    set i := (σ (hist (sees A) σ ω s)).1 with hi
    have hk := own_hist (A := A) (σ := σ) (ω := ω) i s
    have hc := own_hist (A := A) (σ := r) (ω := ω) i s0
    set k := (own i (hist (sees A) σ ω s)).length
    set c := (own i (hist (sees A) r ω s0)).length
    have hL := hs.trans_le (hr.least (hist (sees A) r ω s0) i)
    rw [hc] at hL
    have h5 : k < c := by
      by_contra h4
      rw [not_lt] at h4
      refine absurd hL (not_lt.2 (le_trans ?_ (le_max_left _ _)))
      rw [← hi, hk]
      exact (le_max_right _ _).trans (peak_mono (g i) (A i) (ω i) (Nat.succ_le_succ h4))
    refine ⟨?_, h5⟩
    by_contra h6
    refine absurd hL (not_lt.2 (le_trans ?_ (le_max_right _ _)))
    rw [ite_eq_right h6, ← hi, hk]
    refine (hg i _).2.trans ?_
    exact antitone_nat_of_succ_le (f := fun k => best i (pre (A i) (ω i) k)) (fun k => anti i _ _) h5.le

omit hbest in
lemma pot_bound {F : I → ℝ → List O → ℝ} (hF : ∀ i x h, 0 ≤ x → x ≤ B → -(x / (1 - β)) ≤ F i x h ∧ F i x h ≤ 0) {x : I → ℝ} (hx : ∀ i, 0 ≤ x i ∧ x i ≤ B) (H : List ((I × Bool) × O)) :
    (-(Fintype.card I * (B / (1 - β))) ≤ ∑ i, F i (x i) (own i H) ∧ ∑ i, F i (x i) (own i H) ≤ 0) ∧ |∑ i, F i (x i) (own i H)| ≤ Fintype.card I * (B / (1 - β)) := by
  have hb : 0 < 1 - β := by linarith
  have h2 : -(Fintype.card I * (B / (1 - β))) ≤ ∑ i, F i (x i) (own i H) ∧ ∑ i, F i (x i) (own i H) ≤ 0 := by
    refine ⟨?_, Finset.sum_nonpos fun i _ => (hF i _ _ (hx i).1 (hx i).2).2⟩
    calc _ = ∑ _i : I, -(B / (1 - β)) := by simp
      _ ≤ _ := Finset.sum_le_sum fun i _ => (neg_le_neg (div_le_div_of_nonneg_right (hx i).2 hb.le)).trans (hF i _ _ (hx i).1 (hx i).2).1
  exact ⟨h2, abs_le.2 ⟨h2.1, h2.2.trans (by positivity)⟩⟩

lemma gain_nice {σ : List ((I × Bool) × O) → I × Bool} (t : ℕ) {Φ ch : List ((I × Bool) × O) → ℝ} {C C' : ℝ} (hΦ : ∀ H, |Φ H| ≤ C) (hch : ∀ H, |ch H| ≤ C') :
    Nice (lost A best σ · t) ∧ Nice (fun ω => ch (hist (sees A) σ ω t)) ∧ Nice (fun ω => Φ (hist (sees A) σ ω t)) :=
  ⟨lost_nice hbest t, hist_nice (F := fun H _ => ch H) t (fun _ => measurable_const) fun H _ => hch H, hist_nice (F := fun H _ => Φ H) t (fun _ => measurable_const) fun H _ => hΦ H⟩

/-- **Any agent pays at least its charges.** -/
lemma due_total (hU : ∀ i, Due (A i) β (best i) (p i) (U i)) (σ : List ((I × Bool) × O) → I × Bool) (n : ℕ) :
    ∑ t ∈ Finset.range n, β ^ t * ∫ ω, charge best p (σ (hist (sees A) σ ω t)) (hist (sees A) σ ω t) ∂prior A ≤ ∑ t ∈ Finset.range n, β ^ t * loss A best σ t := by
  have hb : 0 < 1 - β := by linarith
  have hpk : ∀ i h, 0 ≤ peak (p i) h ∧ peak (p i) h ≤ B := fun i h => peak_mem hB (fun h => ⟨((hU i).mem h).1, ((hU i).mem h).2.trans (hbest _ _).2⟩) h
  set Φ : List ((I × Bool) × O) → ℝ := fun H => ∑ i, U i (peak (p i) (own i H)) (own i H) with hΦd
  set ch : List ((I × Bool) × O) → ℝ := fun H => charge best p (σ H) H with hchd
  have hΦ2 := fun H => pot_bound h0 h1 hB (fun i => (hU i).bound) (fun i => hpk i (own i H)) H
  have hc0 : ∀ H, 0 ≤ ch H ∧ ch H ≤ B := fun H => charge_mem hB hbest (fun i => (hU i).mem) _ _
  have hn := fun t => gain_nice (A := A) h0 h1 hB hbest (σ := σ) t (fun H => (hΦ2 H).2) (fun H => by rw [abs_of_nonneg (hc0 H).1]; exact (hc0 H).2)
  have k1 := telescope (β := β) (x := fun t => loss A best σ t) (f := fun t => ∫ ω, ch (hist (sees A) σ ω t) ∂prior A) (p := fun t => ∫ ω, Φ (hist (sees A) σ ω t) ∂prior A) h0 (fun t => by
      have h2 : 0 ≤ ∫ ω, (lost A best σ ω t - ch (hist (sees A) σ ω t) + β * Φ (hist (sees A) σ ω (t + 1)) - Φ (hist (sees A) σ ω t)) ∂prior A := by
        refine by_history (A := A) (σ := σ) t ((((hn t).1.sub (hn t).2.1).add ((hn (t + 1)).2.2.smul β)).sub (hn t).2.2) fun ω0 => ?_
        set H := hist (sees A) σ ω0 t with hH
        obtain ⟨i, b, hm⟩ : ∃ i b, σ H = (i, b) := ⟨_, _, rfl⟩
        have hsum : Φ H = U i (peak (p i) (own i H)) (own i H) + ∑ j ∈ Finset.univ.erase i, U j (peak (p j) (own j H)) (own j H) := (Finset.add_sum_erase _ _ (Finset.mem_univ i)).symm
        have hc : ∑ j ∈ Finset.univ.erase i, U j (peak (p j) (own j H)) (own j H) ≤ 0 := Finset.sum_nonpos fun j _ => ((hU j).bound _ _ (hpk j _).1 (hpk j _).2).2
        have hp := (hU i).mem (own i H)
        cases b with
        | true =>
          have e1 : ch H = max (peak (p i) (own i H)) (p i (own i H)) := by simp only [hchd, charge, hm, ite_true]; exact max_eq_left ((hpk i _).1.trans (le_max_left _ _))
          rw [step_try t ω0 (β := β) (Φ := Φ) (ch := ch) (φ := U i (ch H)) (c := ∑ j ∈ Finset.univ.erase i, U j (peak (p j) (own j H)) (own j H)) (C := ch H / (1 - β)) hm
            (fun h => abs_le.2 ⟨((hU i).bound _ h (hc0 H).1 (hc0 H).2).1, ((hU i).bound _ h (hc0 H).1 (hc0 H).2).2.trans (div_nonneg (hc0 H).1 hb.le)⟩) (fun o => ?_)]
          · refine mul_nonneg measureReal_nonneg ?_
            have h2 := (hU i).go (ch H) (own i H) (hc0 H).1 (hc0 H).2
            have h3 : U i (peak (p i) (own i H)) (own i H) ≤ U i (ch H) (own i H) := by
              rcases max_choice (peak (p i) (own i H)) (p i (own i H)) with h | h
              · rw [e1, h]
              · rw [e1, h, (hU i).zero _ _ hp.1 le_rfl]; exact ((hU i).bound _ _ (hpk i _).1 (hpk i _).2).2
            rw [← hH, hsum]; nlinarith
          · rw [hΦd]; dsimp only
            rw [← hH, ← Finset.add_sum_erase _ _ (Finset.mem_univ i), own_try, e1]
            refine congrArg₂ (· + ·) rfl (Finset.sum_congr rfl fun j hj => ?_)
            rw [own_other (Finset.ne_of_mem_erase hj).symm]
        | false =>
          rw [step_live t ω0 (β := β) (Φ := Φ) (ch := ch) hm]
          refine mul_nonneg measureReal_nonneg ?_
          rw [← hH, show Φ (((i, false), Classical.arbitrary O) :: H) = Φ H by simp only [hΦd, own_live]]
          have e1 : ch H = max (peak (p i) (own i H)) (best i (own i H)) := by simp only [hchd, charge, hm]; rw [max_assoc]; congr 1; exact max_eq_right hp.2
          have h2 := (hU i).live (peak (p i) (own i H)) (own i H) (hpk i _).1 (hpk i _).2
          have h4 : (1 - β) * U i (peak (p i) (own i H)) (own i H) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hb.le ((hU i).bound _ _ (hpk i _).1 (hpk i _).2).2
          have h5 : (1 - β) * U i (peak (p i) (own i H)) (own i H) ≤ best i (own i H) - ch H := by
            rcases max_choice (peak (p i) (own i H)) (best i (own i H)) with h | h <;> rw [e1, h]
            · exact h2
            · simpa using h4
          rw [hsum]; nlinarith [mul_nonpos_of_nonneg_of_nonpos hb.le hc]
      rw [integral_sub (((hn t).1.sub (hn t).2.1).add ((hn (t + 1)).2.2.smul β)).int (hn t).2.2.int,
        integral_add ((hn t).1.sub (hn t).2.1).int ((hn (t + 1)).2.2.smul β).int, integral_sub (hn t).1.int (hn t).2.1.int, integral_const_mul] at h2
      exact h2) n
  have k5 : ∫ ω, Φ (hist (sees A) σ ω 0) ∂prior A = 0 := by
    have : ∀ i, U i 0 [] = 0 := fun i => (hU i).zero 0 [] le_rfl ((hU i).mem []).1
    simp [hist, hΦd, own, strip, about, peak, this]
  have k6 : ∫ ω, Φ (hist (sees A) σ ω n) ∂prior A ≤ 0 := integral_nonpos fun ω => (hΦ2 _).1.2
  rw [k5] at k1
  nlinarith [mul_le_mul_of_nonneg_left k6 (pow_nonneg h0 n)]

omit h0 h1 hbest in
/-- While the rule is busy with one skill, every other still costs at least the highest price met. -/
lemma level_others (hg : ∀ i h, 0 ≤ g i h ∧ g i h ≤ best i h) {r : List ((I × Bool) × O) → I × Bool} (hr : Rule best g r) (ω : ∀ i, E i) (t : ℕ) :
    ∃ k, ∀ j ≠ k, level g r (hist (sees A) r ω t) ≤ g j (own j (hist (sees A) r ω t)) := by
  induction t with
  | zero => exact ⟨(r []).1, fun j _ => (hg _ _).1⟩
  | succ t ih =>
    obtain ⟨k, hk⟩ := ih
    obtain ⟨i, b, hm⟩ : ∃ i b, r (hist (sees A) r ω t) = (i, b) := ⟨_, _, rfl⟩
    have hl := hr.least (hist (sees A) r ω t)
    rw [hm] at hl
    refine ⟨i, fun j hj => ?_⟩
    rw [hist, hm, own_other hj.symm, level, hm]
    refine max_le ?_ (hl j)
    by_cases h2 : j = k
    · subst h2; exact (hk _ hj.symm).trans (hl j)
    · exact hk j h2

/-- **The rule pays at most the least prices it has met.** -/
lemma rule_total (anti : ∀ i o h, best i (o :: h) ≤ best i h) (hD : ∀ i, Offer (A i) β (best i) (g i) (D i)) {r : List ((I × Bool) × O) → I × Bool} (hr : Rule best g r) (n : ℕ) :
    ∑ t ∈ Finset.range n, β ^ t * loss A best r t ≤ ∑ t ∈ Finset.range n, β ^ t * ∫ ω, level g r (hist (sees A) r ω (t + 1)) ∂prior A + β ^ n * (Fintype.card I * (B / (1 - β))) := by
  have hb : 0 < 1 - β := by linarith
  let F : I → ℝ → List O → ℝ := fun i x h => ext (best i) (D i) x h β
  have hF : ∀ i x h, 0 ≤ x → x ≤ B → -(x / (1 - β)) ≤ F i x h ∧ F i x h ≤ 0 := fun i x h hx _ => ext_bound h0 h1 (hbest i) (hD i) hx h
  have hl := level_mem hB hbest (fun i => (hD i).mem) r
  set Φ : List ((I × Bool) × O) → ℝ := fun H => ∑ i, F i (level g r H) (own i H) with hΦd
  set ch : List ((I × Bool) × O) → ℝ := fun H => max (level g r H) (g (r H).1 (own (r H).1 H)) with hchd
  have hΦ2 := fun H => pot_bound h0 h1 hB hF (fun _ => hl H) H
  have hc0 : ∀ H, 0 ≤ ch H ∧ ch H ≤ B := fun H => ⟨(hl H).1.trans (le_max_left _ _), max_le (hl H).2 (((hD _).mem _).2.trans (hbest _ _).2)⟩
  have hn := fun t => gain_nice (A := A) h0 h1 hB hbest (σ := r) t (fun H => (hΦ2 H).2) (fun H => by rw [abs_of_nonneg (hc0 H).1]; exact (hc0 H).2)
  have k2 := telescope (β := β) (x := fun t => -loss A best r t) (f := fun t => -∫ ω, ch (hist (sees A) r ω t) ∂prior A) (p := fun t => -∫ ω, Φ (hist (sees A) r ω t) ∂prior A) h0 (fun t => by
      have h2 : ∫ ω, (lost A best r ω t - ch (hist (sees A) r ω t) + β * Φ (hist (sees A) r ω (t + 1)) - Φ (hist (sees A) r ω t)) ∂prior A ≤ 0 := by
        rw [← neg_nonneg, ← integral_neg]
        refine by_history (A := A) (σ := r) t ((((hn t).1.sub (hn t).2.1).add ((hn (t + 1)).2.2.smul β)).sub (hn t).2.2).neg fun ω0 => ?_
        rw [integral_neg, neg_nonneg]
        set H := hist (sees A) r ω0 t with hH
        obtain ⟨i, b, hm⟩ : ∃ i b, r H = (i, b) := ⟨_, _, rfl⟩
        have hleast := hr.least H
        rw [hm] at hleast
        have e0 : ch H = max (level g r H) (g i (own i H)) := by simp only [hchd, hm]
        have hc : ∑ j ∈ Finset.univ.erase i, F j (ch H) (own j H) ≤ 0 := Finset.sum_nonpos fun j _ => (hF j _ _ (hc0 H).1 (hc0 H).2).2
        have hzero : ∀ j, ∀ x, 0 ≤ x → x ≤ g j (own j H) → F j x (own j H) = 0 := fun j x hx hxg => ext_zero h0 h1 (hbest j) (hD j) hx hxg
        -- what is saved at the new level less what was counted at the old one
        have hdrop : F i (ch H) (own i H) + β * ∑ j ∈ Finset.univ.erase i, F j (ch H) (own j H) ≤ Φ H := by
          rcases le_total (level g r H) (g i (own i H)) with h3 | h3
          · have h4 : Φ H = 0 := Finset.sum_eq_zero fun j _ => hzero j _ (hl H).1 (h3.trans (hleast j))
            rw [h4, hzero i _ (hc0 H).1 (by rw [e0, max_eq_right h3])]; nlinarith
          · have h4 : ch H = level g r H := by rw [e0, max_eq_left h3]
            have h5 : ∑ j ∈ Finset.univ.erase i, F j (level g r H) (own j H) = 0 := by
              obtain ⟨k, hk⟩ := level_others (A := A) hB (fun i => (hD i).mem) hr ω0 t
              refine Finset.sum_eq_zero fun j hj => hzero j _ (hl H).1 ?_
              by_cases h6 : j = k
              · subst h6; exact (hk i (Finset.ne_of_mem_erase hj).symm).trans (hleast j)
              · exact hk j h6
            have h6 : Φ H = F i (level g r H) (own i H) := by rw [hΦd]; dsimp only; rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), h5, add_zero]
            rw [h6, h4, h5]; simp
        cases b with
        | true =>
          rw [step_try t ω0 (β := β) (Φ := Φ) (ch := ch) (φ := F i (ch H)) (c := ∑ j ∈ Finset.univ.erase i, F j (ch H) (own j H)) (C := ch H / (1 - β)) hm (ext_abs h0 h1 (hbest i) (hD i) (hc0 H).1) (fun o => ?_)]
          · rcases alive_or (A := A) (σ := r) t ω0 i with h2 | h2
            · rw [h2, zero_mul]
            · refine mul_nonpos_of_nonneg_of_nonpos measureReal_nonneg ?_
              have hp := hr.practise H (by rw [hm])
              rw [hm] at hp
              have h3 := ext_step h0 h1 (hbest i) (hD i) (anti i) h2 hp (x := ch H) (by rw [e0]; exact le_max_right _ _)
              rw [← hH]
              change (A i).next β (F i (ch H)) (ch H) (own i H) ≤ F i (ch H) (own i H) at h3
              linarith
          · rw [hΦd]; dsimp only
            have e2 : level g r (((i, true), o) :: H) = ch H := rfl
            rw [← hH, ← Finset.add_sum_erase _ _ (Finset.mem_univ i), own_try, e2]
            refine congrArg₂ (· + ·) rfl (Finset.sum_congr rfl fun j hj => ?_)
            rw [own_other (Finset.ne_of_mem_erase hj).symm]
        | false =>
          rw [step_live t ω0 (β := β) (Φ := Φ) (ch := ch) hm]
          refine mul_nonpos_of_nonneg_of_nonpos measureReal_nonneg ?_
          have hp := hr.live H (by rw [hm])
          rw [hm] at hp
          have h3 := ext_live h0 h1 (hbest i) (hD i) hp (x := ch H) (by rw [e0, ← hp]; exact le_max_right _ _)
          have e2 : Φ (((i, false), Classical.arbitrary O) :: H) = F i (ch H) (own i H) + ∑ j ∈ Finset.univ.erase i, F j (ch H) (own j H) := by
            simp only [hΦd, own_live]; exact (Finset.add_sum_erase _ _ (Finset.mem_univ i)).symm
          rw [← hH, e2]
          change _ ≤ (1 - β) * F i (ch H) (own i H) at h3
          linarith
      rw [integral_sub (((hn t).1.sub (hn t).2.1).add ((hn (t + 1)).2.2.smul β)).int (hn t).2.2.int,
        integral_add ((hn t).1.sub (hn t).2.1).int ((hn (t + 1)).2.2.smul β).int, integral_sub (hn t).1.int (hn t).2.1.int, integral_const_mul] at h2
      have h3 : loss A best r t = ∫ ω, lost A best r ω t ∂prior A := rfl
      rw [← h3] at h2; linarith) n
  have k4 : ∫ ω, Φ (hist (sees A) r ω 0) ∂prior A = 0 := by
    have : ∀ i, F i 0 [] = 0 := fun i => ext_zero h0 h1 (hbest i) (hD i) le_rfl ((hD i).mem []).1
    simp [hist, hΦd, own, strip, about, level, this]
  have k7 : -(Fintype.card I * (B / (1 - β))) ≤ ∫ ω, Φ (hist (sees A) r ω n) ∂prior A := by
    have := integral_mono (μ := prior A) (Nice.const _).int (hn n).2.2.int fun ω => (hΦ2 (hist (sees A) r ω n)).1.1
    simpa using this
  simp only [mul_neg, Finset.sum_neg_distrib] at k2
  change _ ≤ ∑ t ∈ Finset.range n, β ^ t * ∫ ω, ch (hist (sees A) r ω t) ∂prior A + _
  nlinarith [mul_le_mul_of_nonneg_left k7 (pow_nonneg h0 n)]

/-- **The rule of least price with prices that are off.** `p` charges every agent (`Due`), `g` is the price the rule goes by (`Offer`), and `g ≤ ρ p + ε`. The rule looks at its prices afresh in every episode.
Its discounted loss is at most `ρ` times that of any agent, and `ε` per episode, up to a remainder that vanishes with `n`. -/
theorem price_le (anti : ∀ i o h, best i (o :: h) ≤ best i h) (hU : ∀ i, Due (A i) β (best i) (p i) (U i)) (hD : ∀ i, Offer (A i) β (best i) (g i) (D i)) {ρ ε : ℝ} (hρ : 1 ≤ ρ) (hε : 0 ≤ ε)
    (near : ∀ i h, g i h ≤ ρ * p i h + ε) {r : List ((I × Bool) × O) → I × Bool} (hr : Rule best g r) (σ : List ((I × Bool) × O) → I × Bool) (n : ℕ) :
    ∑ t ∈ Finset.range n, β ^ t * loss A best r t ≤ ρ * ∑ t ∈ Finset.range n, β ^ t * loss A best σ t + ε / (1 - β) + β ^ n * (Fintype.card I * (B / (1 - β))) := by
  have hb : 0 < 1 - β := by linarith
  have a1 := rule_total (A := A) h0 h1 hB hbest anti hD hr n
  have a2 := due_total (A := A) h0 h1 hB hbest hU σ n
  have hl := level_mem hB hbest (fun i => (hD i).mem) r
  have hcg := charge_mem hB hbest (fun i => (hD i).mem)
  have hcp := charge_mem hB hbest (fun i => (hU i).mem)
  have nl := fun t => hist_nice (A := A) (σ := r) (F := fun H _ => level g r H) (C := B) t (fun H => measurable_const) fun H _ => by rw [abs_of_nonneg (hl H).1]; exact (hl H).2
  have ng := fun t => hist_nice (A := A) (σ := σ) (F := fun H _ => charge best g (σ H) H) (C := B) t (fun H => measurable_const) fun H _ => by rw [abs_of_nonneg (hcg _ H).1]; exact (hcg _ H).2
  have np := fun t => hist_nice (A := A) (σ := σ) (F := fun H _ => charge best p (σ H) H) (C := B) t (fun H => measurable_const) fun H _ => by rw [abs_of_nonneg (hcp _ H).1]; exact (hcp _ H).2
  have a3 : ∑ t ∈ Finset.range n, β ^ t * ∫ ω, level g r (hist (sees A) r ω (t + 1)) ∂prior A ≤ ∑ t ∈ Finset.range n, β ^ t * ∫ ω, charge best g (σ (hist (sees A) σ ω t)) (hist (sees A) σ ω t) ∂prior A := by
    simp only [← integral_const_mul]
    rw [← integral_finsetSum _ fun t _ => ((nl (t + 1)).smul _).int, ← integral_finsetSum _ fun t _ => ((ng t).smul _).int]
    exact integral_mono (Nice.sum fun t _ => (nl (t + 1)).smul _).int (Nice.sum fun t _ => (ng t).smul _).int fun ω => level_le_charge h0 h1 hB hbest anti (fun i => (hD i).mem) hr σ ω n
  have hch : ∀ m H, charge best g m H ≤ ρ * charge best p m H + ε := fun m H => by
    have h2 := peak_rough (by linarith) hε (near m.1) (own m.1 H)
    refine max_le (max_le (h2.trans ?_) ((near _ _).trans ?_)) ?_
    · gcongr; exact (le_max_left _ _).trans (le_max_left _ _)
    · gcongr; exact (le_max_right _ _).trans (le_max_left _ _)
    · have h3 := (hcp m H).1
      have h4 : (if m.2 then 0 else best m.1 (own m.1 H)) ≤ charge best p m H := le_max_right _ _
      nlinarith
  have a4 : ∀ t, ∫ ω, charge best g (σ (hist (sees A) σ ω t)) (hist (sees A) σ ω t) ∂prior A ≤ ρ * ∫ ω, charge best p (σ (hist (sees A) σ ω t)) (hist (sees A) σ ω t) ∂prior A + ε := fun t => by
    have := integral_mono (μ := prior A) (ng t).int (((np t).smul ρ).add (Nice.const ε)).int fun ω => hch _ _
    rwa [integral_add ((np t).smul ρ).int (Nice.const ε).int, integral_const_mul, integral_const, probReal_univ, one_smul] at this
  have a5 := Finset.sum_le_sum fun t (_ : t ∈ Finset.range n) => mul_le_mul_of_nonneg_left (a4 t) (pow_nonneg h0 t)
  have a6 : ∑ t ∈ Finset.range n, β ^ t * (ρ * ∫ ω, charge best p (σ (hist (sees A) σ ω t)) (hist (sees A) σ ω t) ∂prior A + ε) =
      ρ * ∑ t ∈ Finset.range n, β ^ t * ∫ ω, charge best p (σ (hist (sees A) σ ω t)) (hist (sees A) σ ω t) ∂prior A + ε * ∑ t ∈ Finset.range n, β ^ t := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun t _ => by ring
  have a7 : ∑ t ∈ Finset.range n, β ^ t ≤ 1 / (1 - β) := by
    rw [one_div, ← tsum_geometric_of_lt_one h0 h1]; exact (summable_geometric_of_lt_one h0 h1).sum_le_tsum _ fun t _ => pow_nonneg h0 t
  have a8 := mul_le_mul_of_nonneg_left a7 hε
  have a9 := mul_le_mul_of_nonneg_left a2 (by linarith : 0 ≤ ρ)
  rw [mul_one_div] at a8
  linarith
end Many

/-! ### Prices from any set of plans that can be taken up again in the middle -/

section Plans
variable {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] {B : ℝ} {J : Type*}

/-- What is saved by living by the skill for good, or leaving it, if `x` is charged for each episode. -/
noncomputable def base (β : ℝ) (best : List O → ℝ) (x : ℝ) (h : List O) : ℝ := min 0 ((best h - x) / (1 - β))

/-- Bounded, falling in the charge, and not faster than a charge for every episode to come. -/
structure Good (B β : ℝ) (φ : ℝ → List O → ℝ) : Prop where
  bound : ∀ x h, 0 ≤ x → x ≤ B → -(x / (1 - β)) ≤ φ x h ∧ φ x h ≤ B / (1 - β)
  anti : ∀ x x' h, 0 ≤ x → x ≤ x' → x' ≤ B → φ x' h ≤ φ x h
  lip : ∀ x x' h, 0 ≤ x → x ≤ x' → x' ≤ B → φ x h ≤ φ x' h + (x' - x) / (1 - β)

/-- A set `V` of plans for one skill, `V j x h` the expected loss of plan `j` after `h` less `x` for each of its episodes. After any practice, what is left of a plan is a plan of the set, unless it leaves the skill or lives by it for good. -/
structure Plans (A : Skill E O B) (β : ℝ) (best : List O → ℝ) (V : J → ℝ → List O → ℝ) : Prop where
  good : ∀ j, Good B β (V j)
  step : ∀ j x h, 0 ≤ x → x ≤ B → 0 ≤ V j x h ∨ (best h - x) / (1 - β) ≤ V j x h ∨ ∃ j', A.next β (V j' x) x h ≤ V j x h

/-- The most that can be saved with one of the plans, or without. -/
noncomputable def saved (β : ℝ) (best : List O → ℝ) (V : J → ℝ → List O → ℝ) (x : ℝ) (h : List O) : ℝ := min (base β best x h) (⨅ j, V j x h)

/-- The price by these plans: the largest charge at which none of them saves anything. -/
noncomputable def priceOf (B β : ℝ) (best : List O → ℝ) (V : J → ℝ → List O → ℝ) (h : List O) : ℝ := sSup {x | 0 ≤ x ∧ x ≤ B ∧ saved β best V x h = 0}

variable {A : Skill E O B} {β : ℝ} {best : List O → ℝ} {V : J → ℝ → List O → ℝ} [MeasurableSingletonClass O] [Countable O]
  (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) (hbest : ∀ h, 0 ≤ best h ∧ best h ≤ B)

lemma Good.abs {φ : ℝ → List O → ℝ} (hφ : Good B β φ) (h1 : β < 1) {x : ℝ} (hx : 0 ≤ x) (hxB : x ≤ B) (h : List O) : |φ x h| ≤ B / (1 - β) :=
  abs_le.2 ⟨(neg_le_neg (div_le_div_of_nonneg_right hxB (by linarith))).trans (hφ.bound x h hx hxB).1, (hφ.bound x h hx hxB).2⟩

lemma next_mono (h0 : 0 ≤ β) {φ ψ : List O → ℝ} {C D x : ℝ} (hφ : ∀ h, |φ h| ≤ C) (hψ : ∀ h, |ψ h| ≤ D) (hle : ∀ h, φ h ≤ ψ h) (h : List O) : A.next β φ x h ≤ A.next β ψ x h := by
  have := Skill.next_le (A := A) h0 hφ hψ le_rfl (c := 0) (x := x) (x' := x) (fun h => by rw [add_zero]; exact hle h) (by rw [sub_self, mul_zero, add_zero]) h
  rwa [add_zero] at this

include h0 h1 hB

omit h0 [MeasurableSingletonClass O] [Countable O] in
lemma good_zero : Good B β fun _ (_ : List O) => 0 := by
  have hb : 0 < 1 - β := by linarith
  exact ⟨fun x _ hx _ => ⟨neg_nonpos.2 (div_nonneg hx hb.le), div_nonneg hB hb.le⟩, fun _ _ _ _ _ _ => le_rfl, fun x x' _ _ h _ => by simpa using div_nonneg (sub_nonneg.2 h) hb.le⟩

omit h0 [MeasurableSingletonClass O] [Countable O] in
include hbest in
lemma good_base : Good B β (base β best) := by
  have hb : 0 < 1 - β := by linarith
  refine ⟨fun x h hx _ => ⟨le_min (neg_nonpos.2 (div_nonneg hx hb.le)) ?_, (min_le_left _ _).trans (div_nonneg hB hb.le)⟩, fun x x' h _ hxx _ => ?_, fun x x' h _ hxx _ => ?_⟩
  · rw [← neg_div]; exact div_le_div_of_nonneg_right (by linarith [(hbest h).1]) hb.le
  · exact min_le_min le_rfl (div_le_div_of_nonneg_right (by linarith) hb.le)
  · rw [base, base, ← min_add_add_right]
    refine min_le_min (by linarith [div_nonneg (sub_nonneg.2 hxx) hb.le]) (le_of_eq ?_)
    rw [← add_div]; congr 1; ring

omit h0 h1 hB [MeasurableSingletonClass O] [Countable O] in
lemma good_min {φ ψ : ℝ → List O → ℝ} (hφ : Good B β φ) (hψ : Good B β ψ) : Good B β fun x h => min (φ x h) (ψ x h) :=
  ⟨fun x h hx hxB => ⟨le_min (hφ.bound x h hx hxB).1 (hψ.bound x h hx hxB).1, (min_le_left _ _).trans (hφ.bound x h hx hxB).2⟩,
    fun x x' h hx hxx hB => min_le_min (hφ.anti x x' h hx hxx hB) (hψ.anti x x' h hx hxx hB),
    fun x x' h hx hxx hB => by rw [← min_add_add_right]; exact min_le_min (hφ.lip x x' h hx hxx hB) (hψ.lip x x' h hx hxx hB)⟩

lemma good_next {φ : ℝ → List O → ℝ} (hφ : Good B β φ) : Good B β fun x => A.next β (φ x) x := by
  have hb : 0 < 1 - β := by linarith
  refine ⟨fun x h hx hxB => ⟨?_, ?_⟩, fun x x' h hx hxx hxB => ?_, fun x x' h hx hxx hxB => ?_⟩
  · have h2 : 0 ≤ x / (1 - β) := div_nonneg hx hb.le
    have h3 : A.avg h (fun _ => 0) ≤ A.next β (φ x) x h + x / (1 - β) :=
      Skill.avg_le (Nice.const 0) (Skill.nice_step (hφ.abs h1 hx hxB) x h) h2 (fun e => by
        have h4 := mul_le_mul_of_nonneg_left (hφ.bound x (A.out h.length e :: h) hx hxB).1 h0
        have h5 : x + β * (x / (1 - β)) = x / (1 - β) := by field_simp; ring
        linarith [A.loss_nonneg h.length e]) h
    linarith [(Skill.avg_const (A := A) le_rfl h).2]
  · have h2 : 0 ≤ B / (1 - β) := div_nonneg hB hb.le
    have h3 : A.next β (φ x) x h ≤ A.avg h (fun _ => B / (1 - β)) + 0 :=
      Skill.avg_le (Skill.nice_step (hφ.abs h1 hx hxB) x h) (Nice.const _) le_rfl (fun e => by
        have h4 := mul_le_mul_of_nonneg_left (hφ.bound x (A.out h.length e :: h) hx hxB).2 h0
        have h5 : B + β * (B / (1 - β)) = B / (1 - β) := by field_simp; ring
        linarith [A.loss_le h.length e]) h
    linarith [(Skill.avg_const (A := A) h2 h).1]
  · simpa using Skill.next_le (A := A) h0 (hφ.abs h1 (hx.trans hxx) hxB) (hφ.abs h1 hx (hxx.trans hxB)) le_rfl (c := 0) (x := x') (x' := x) (fun h => by simpa using hφ.anti x x' h hx hxx hxB) (by linarith) h
  · have he : x' - x + β * ((x' - x) / (1 - β)) = (x' - x) / (1 - β) := by field_simp; ring
    exact Skill.next_le (A := A) h0 (hφ.abs h1 hx (hxx.trans hxB)) (hφ.abs h1 (hx.trans hxx) hxB) (div_nonneg (by linarith) hb.le) (fun h => hφ.lip x x' h hx hxx hxB) he.le h

section
variable [Nonempty J] (hV : Plans A β best V)
include hbest hV

lemma inf_le {x : ℝ} (hx : 0 ≤ x) (hxB : x ≤ B) (h : List O) (j : J) : ⨅ j, V j x h ≤ V j x h :=
  ciInf_le ⟨-(x / (1 - β)), by rintro _ ⟨j, rfl⟩; exact ((hV.good j).bound x h hx hxB).1⟩ j

lemma good_saved : Good B β (saved β best V) := by
  have hg : Good B β fun x h => ⨅ j, V j x h := by
    refine ⟨fun x h hx hxB => ⟨le_ciInf fun j => ((hV.good j).bound x h hx hxB).1, ?_⟩, fun x x' h hx hxx hxB => ?_, fun x x' h hx hxx hxB => ?_⟩
    · obtain ⟨j⟩ := ‹Nonempty J›; exact (inf_le h0 h1 hB hbest hV hx hxB h j).trans ((hV.good j).bound x h hx hxB).2
    · exact le_ciInf fun j => (inf_le h0 h1 hB hbest hV (hx.trans hxx) hxB h j).trans ((hV.good j).anti x x' h hx hxx hxB)
    · rw [← sub_le_iff_le_add]; refine le_ciInf fun j => ?_
      rw [sub_le_iff_le_add]; exact (inf_le h0 h1 hB hbest hV hx (hxx.trans hxB) h j).trans ((hV.good j).lip x x' h hx hxx hxB)
  exact good_min (good_base h1 hB hbest) hg

lemma saved_nonpos (x : ℝ) (h : List O) : saved β best V x h ≤ 0 := (min_le_left _ _).trans (min_le_left _ _)

lemma saved_zero (h : List O) : saved β best V 0 h = 0 := by
  have := ((good_saved h0 h1 hB hbest hV).bound 0 h le_rfl hB).1
  simp at this; exact le_antisymm (saved_nonpos h0 h1 hB hbest hV 0 h) this

lemma priceOf_mem (h : List O) : 0 ≤ priceOf B β best V h ∧ priceOf B β best V h ≤ best h := by
  have hb : 0 < 1 - β := by linarith
  refine ⟨le_csSup ⟨B, fun _ hx => hx.2.1⟩ ⟨le_rfl, hB, saved_zero h0 h1 hB hbest hV h⟩, csSup_le ⟨0, le_rfl, hB, saved_zero h0 h1 hB hbest hV h⟩ fun x hx => ?_⟩
  have h2 : 0 ≤ (best h - x) / (1 - β) := hx.2.2.ge.trans ((min_le_left _ _).trans (min_le_right _ _))
  by_contra h3
  exact absurd h2 (not_le.2 (div_neg_of_neg_of_pos (by linarith) hb))

lemma saved_below {x : ℝ} (hx : 0 ≤ x) {h : List O} (hxp : x ≤ priceOf B β best V h) : saved β best V x h = 0 := by
  have hb : 0 < 1 - β := by linarith
  have hG := good_saved h0 h1 hB hbest hV
  have hxB : x ≤ B := hxp.trans ((priceOf_mem h0 h1 hB hbest hV h).2.trans (hbest h).2)
  refine le_antisymm (saved_nonpos h0 h1 hB hbest hV x h) (le_of_forall_pos_le_add fun ε hε => ?_)
  obtain ⟨z, ⟨hz0, hzB, hz⟩, h2⟩ := exists_lt_of_lt_csSup (s := {x | 0 ≤ x ∧ x ≤ B ∧ saved β best V x h = 0}) ⟨0, le_rfl, hB, saved_zero h0 h1 hB hbest hV h⟩
    (lt_of_lt_of_le (sub_lt_self x (mul_pos hε hb)) hxp)
  rcases le_total x z with h3 | h3
  · linarith [hG.anti x z h hx h3 hzB]
  · have h4 := hG.lip z x h hz0 h3 hxB
    have h5 : (x - z) / (1 - β) ≤ ε := by rw [div_le_iff₀ hb]; linarith
    linarith

/-- **Such a set of plans gives a price one can go by**, however far it is from the least. -/
theorem offer : Offer A β best (priceOf B β best V) (saved β best V) := by
  have hb : 0 < 1 - β := by linarith
  have hG := good_saved h0 h1 hB hbest hV
  have hm := priceOf_mem h0 h1 hB hbest hV
  have key : ∀ x h, priceOf B β best V h < x → x ≤ best h → A.next β (saved β best V x) x h ≤ saved β best V x h := fun x h hx hxb => by
    have hx0 := (hm h).1.trans hx.le
    have hxB := hxb.trans (hbest h).2
    have hneg : saved β best V x h < 0 := lt_of_le_of_ne (saved_nonpos h0 h1 hB hbest hV x h) fun h2 =>
      absurd (le_csSup (s := {x | 0 ≤ x ∧ x ≤ B ∧ saved β best V x h = 0}) ⟨B, fun _ hy => hy.2.1⟩ ⟨hx0, hxB, h2⟩) (not_le.2 hx)
    have hlive : 0 ≤ (best h - x) / (1 - β) := div_nonneg (by linarith) hb.le
    have h2 : min 0 (A.next β (saved β best V x) x h) ≤ saved β best V x h := by
      refine le_min (le_min (min_le_left _ _) ((min_le_left _ _).trans hlive)) (le_ciInf fun j => ?_)
      rcases hV.step j x h hx0 hxB with h3 | h3 | ⟨j', h3⟩
      · exact (min_le_left _ _).trans h3
      · exact (min_le_left _ _).trans (hlive.trans h3)
      · refine (min_le_right _ _).trans (le_trans ?_ h3)
        exact next_mono h0 (hG.abs h1 hx0 hxB) ((hV.good j').abs h1 hx0 hxB) (fun h => (min_le_right _ _).trans (inf_le h0 h1 hB hbest hV hx0 hxB h j')) h
    rcases min_le_iff.1 h2 with h3 | h3
    · exact absurd hneg (not_lt.2 h3)
    · exact h3
  refine ⟨hm, fun x h hx hxB => ⟨(hG.bound x h hx hxB).1, saved_nonpos h0 h1 hB hbest hV x h⟩, fun x h hx hxp => saved_below h0 h1 hB hbest hV hx hxp, fun x x' h => hG.lip x x' h, fun x h _ hg hx hxb => ?_⟩
  rcases hx.lt_or_eq with h2 | h2
  · exact key x h h2 hxb
  · subst h2
    set g := priceOf B β best V h
    rw [saved_below h0 h1 hB hbest hV (hm h).1 le_rfl]
    refine le_of_forall_pos_le_add fun ε hε => ?_
    set x' := min (best h) (g + ε * (1 - β)) with hx'
    have h3 : g < x' := lt_min hg (by nlinarith)
    have h4 := key x' h h3 (min_le_left _ _)
    have h5 := (good_next (A := A) h0 h1 hB hG).lip g x' h (hm h).1 h3.le ((min_le_left _ _).trans (hbest h).2)
    have h6 : (x' - g) / (1 - β) ≤ ε := by rw [div_le_iff₀ hb]; linarith [min_le_right (best h) (g + ε * (1 - β))]
    have h7 := saved_nonpos h0 h1 hB hbest hV x' h
    linarith

/-- Better plans, lower price. -/
lemma priceOf_mono {J' : Type*} {V' : J' → ℝ → List O → ℝ} [Nonempty J'] (hV' : Plans A β best V') (hle : ∀ j x h, 0 ≤ x → x ≤ B → saved β best V' x h ≤ V j x h) (h : List O) :
    priceOf B β best V' h ≤ priceOf B β best V h := by
  refine csSup_le ⟨0, le_rfl, hB, saved_zero h0 h1 hB hbest hV' h⟩ fun x hx => le_csSup ⟨B, fun _ hx => hx.2.1⟩ ⟨hx.1, hx.2.1, le_antisymm (saved_nonpos h0 h1 hB hbest hV x h) ?_⟩
  exact le_min (hx.2.2.ge.trans (min_le_left _ _)) (le_ciInf fun j => hx.2.2.ge.trans (hle j x h hx.1 hx.2.1))
end

/-! ### All plans: best stopping -/

/-- The least that can be reached within `n` practices, deciding anew after each whether to go on, to live by the skill or to leave it. -/
noncomputable def owe (A : Skill E O B) (β : ℝ) (best : List O → ℝ) : ℕ → ℝ → List O → ℝ
  | 0 => base β best
  | n + 1 => fun x h => min (base β best x h) (A.next β (owe A β best n x) x h)

/-- **The price of a skill whose finds are kept**: least expected loss per episode over all ways to practise it, stop on what is seen, and then live by the best found. -/
noncomputable def keptPrice (A : Skill E O B) (β : ℝ) (best : List O → ℝ) : List O → ℝ := priceOf B β best (owe A β best)

include hbest

lemma owe_plans : Plans A β best (owe A β best) := by
  refine ⟨fun n => ?_, fun n x h hx _ => ?_⟩
  · induction n with
    | zero => exact good_base h1 hB hbest
    | succ n ih => exact good_min (good_base h1 hB hbest) (good_next h0 h1 hB ih)
  · have hs : ∀ y, base β best x h ≤ y → 0 ≤ y ∨ (best h - x) / (1 - β) ≤ y := fun y hy => min_le_iff.1 hy
    cases n with
    | zero => rcases hs _ le_rfl with h2 | h2; exacts [Or.inl h2, Or.inr (Or.inl h2)]
    | succ n =>
      change 0 ≤ min _ _ ∨ _ ≤ min _ _ ∨ ∃ j', _ ≤ min _ _
      rcases min_choice (base β best x h) (A.next β (owe A β best n x) x h) with h2 | h2 <;> rw [h2]
      · rcases hs _ le_rfl with h3 | h3; exacts [Or.inl h3, Or.inr (Or.inl h3)]
      · exact Or.inr (Or.inr ⟨n, le_rfl⟩)

lemma owe_succ {x : ℝ} (hx : 0 ≤ x) (hxB : x ≤ B) (n : ℕ) (h : List O) : owe A β best (n + 1) x h ≤ owe A β best n x h := by
  induction n generalizing h with
  | zero => exact min_le_left _ _
  | succ n ih =>
    refine min_le_min le_rfl ?_
    have hV := owe_plans (A := A) h0 h1 hB hbest
    exact next_mono h0 ((hV.good (n + 1)).abs h1 hx hxB) ((hV.good n).abs h1 hx hxB) ih h

lemma owe_lim {x : ℝ} (hx : 0 ≤ x) (hxB : x ≤ B) (h : List O) : Tendsto (fun n => owe A β best n x h) atTop (𝓝 (saved β best (owe A β best) x h)) := by
  have hV := owe_plans (A := A) h0 h1 hB hbest
  have h2 : saved β best (owe A β best) x h = ⨅ n, owe A β best n x h := min_eq_right (inf_le h0 h1 hB hbest hV hx hxB h 0)
  rw [h2]
  exact tendsto_atTop_ciInf (antitone_nat_of_succ_le fun n => owe_succ h0 h1 hB hbest hx hxB n h) ⟨-(x / (1 - β)), by rintro _ ⟨j, rfl⟩; exact ((hV.good j).bound x h hx hxB).1⟩

/-- **Every agent is charged at least this price.** -/
theorem due : Due A β best (keptPrice A β best) (saved β best (owe A β best)) := by
  have hb : 0 < 1 - β := by linarith
  have hV := owe_plans (A := A) h0 h1 hB hbest
  have hG := good_saved h0 h1 hB hbest hV
  refine ⟨priceOf_mem h0 h1 hB hbest hV, fun x h hx hxB => ⟨(hG.bound x h hx hxB).1, saved_nonpos h0 h1 hB hbest hV x h⟩, fun x h hx hxp => saved_below h0 h1 hB hbest hV hx hxp, fun x h hx hxB => ?_, fun x h _ _ => ?_⟩
  · have h2 : Tendsto (fun n => A.next β (owe A β best n x) x h) atTop (𝓝 (A.next β (saved β best (owe A β best) x) x h)) := by
      refine Tendsto.const_mul _ (tendsto_integral_of_dominated_convergence (fun _ => B + x + β * (B / (1 - β))) (fun n => ?_) (integrable_const _) (fun n => ?_) ?_)
      · exact (Skill.nice_step ((hV.good n).abs h1 hx hxB) x h).1.aestronglyMeasurable
      · refine ae_of_all _ fun e => ?_
        have h3 := A.loss_nonneg h.length e; have h4 := A.loss_le h.length e
        have h5 := abs_le.1 ((hV.good n).abs h1 hx hxB (A.out h.length e :: h))
        rw [Real.norm_eq_abs, abs_le]
        constructor <;> nlinarith [mul_le_mul_of_nonneg_left h5.1 h0, mul_le_mul_of_nonneg_left h5.2 h0]
      · exact ae_of_all _ fun e => ((owe_lim h0 h1 hB hbest hx hxB _).const_mul β).const_add _
    exact le_of_tendsto_of_tendsto' ((tendsto_add_atTop_iff_nat 1).2 (owe_lim h0 h1 hB hbest hx hxB h)) h2 fun n => min_le_right _ _
  · have h2 : saved β best (owe A β best) x h ≤ (best h - x) / (1 - β) := (min_le_left _ _).trans (min_le_right _ _)
    rw [le_div_iff₀ hb] at h2; linarith

/-! ### One look -/

/-- Practise `c` times, whatever it shows. -/
noncomputable def follow (A : Skill E O B) (β : ℝ) : ℕ → ℝ → List O → ℝ
  | 0 => fun _ _ => 0
  | c + 1 => fun x => A.next β (follow A β c x) x

/-- **One look**: practise `b` times whatever it shows, then live by the best found, leave, or practise `c` times more whatever it shows. -/
noncomputable def look (A : Skill E O B) (β : ℝ) (best : List O → ℝ) : ℕ → ℕ → ℝ → List O → ℝ
  | 0, c => fun x h => min (base β best x h) (follow A β c x h)
  | b + 1, c => fun x => A.next β (look A β best b c x) x

/-- Both kinds, for all `b` and `c`, counted from now. -/
noncomputable def looks (A : Skill E O B) (β : ℝ) (best : List O → ℝ) : ℕ ⊕ ℕ × ℕ → ℝ → List O → ℝ := Sum.elim (follow A β) fun q => look A β best q.1 q.2

/-- The price by the best single look. -/
noncomputable def lookPrice (A : Skill E O B) (β : ℝ) (best : List O → ℝ) : List O → ℝ := priceOf B β best (looks A β best)

lemma looks_plans : Plans A β best (looks A β best) := by
  have hf : ∀ c, Good B β (follow A β c) := fun c => by
    induction c with
    | zero => exact good_zero h1 hB
    | succ c ih => exact good_next h0 h1 hB ih
  have hstep : ∀ c x h, 0 ≤ follow A β c x h ∨ ∃ j', A.next β (looks A β best j' x) x h ≤ follow A β c x h := fun c x h => by
    cases c with
    | zero => exact Or.inl le_rfl
    | succ c => exact Or.inr ⟨Sum.inl c, le_rfl⟩
  refine ⟨?_, ?_⟩
  · rintro (c | ⟨b, c⟩)
    · exact hf c
    · induction b with
      | zero => exact good_min (good_base h1 hB hbest) (hf c)
      | succ b ih => exact good_next h0 h1 hB ih
  · rintro (c | ⟨_ | b, c⟩) x h hx hxB
    · exact (hstep c x h).imp id Or.inr
    · change 0 ≤ min _ _ ∨ _ ≤ min _ _ ∨ ∃ j', _ ≤ min _ _
      rcases min_choice (base β best x h) (follow A β c x h) with h2 | h2 <;> rw [h2]
      · rcases min_le_iff.1 (le_refl (base β best x h)) with h3 | h3; exacts [Or.inl h3, Or.inr (Or.inl h3)]
      · exact (hstep c x h).imp id Or.inr
    · exact Or.inr (Or.inr ⟨Sum.inr (b, c), le_rfl⟩)

/-- One look is never better than best stopping. -/
lemma keptPrice_le_look (h : List O) : keptPrice A β best h ≤ lookPrice A β best h := by
  have hD := due (A := A) h0 h1 hB hbest
  have hL := looks_plans (A := A) h0 h1 hB hbest
  have hG := good_saved h0 h1 hB hbest (owe_plans (A := A) h0 h1 hB hbest)
  set D := saved β best (owe A β best) with hDdef
  have hnext : ∀ (ψ : ℝ → List O → ℝ), Good B β ψ → ∀ x, 0 ≤ x → x ≤ B → (∀ h, D x h ≤ ψ x h) → ∀ h, D x h ≤ A.next β (ψ x) x h := fun ψ hψ x hx hxB hj h =>
    (hD.go x h hx hxB).trans (next_mono h0 (hG.abs h1 hx hxB) (hψ.abs h1 hx hxB) hj h)
  have hf : ∀ c x, 0 ≤ x → x ≤ B → ∀ h, D x h ≤ follow A β c x h := fun c x hx hxB => by
    induction c with
    | zero => exact fun h => (hD.bound x h hx hxB).2
    | succ c ih => exact hnext (follow A β c) (hL.good (Sum.inl c)) x hx hxB ih
  have hl : ∀ b c x, 0 ≤ x → x ≤ B → ∀ h, D x h ≤ look A β best b c x h := fun b c x hx hxB => by
    induction b with
    | zero => exact fun h => le_min (min_le_left _ _) (hf c x hx hxB h)
    | succ b ih => exact hnext (look A β best b c) (hL.good (Sum.inr (b, c))) x hx hxB ih
  refine priceOf_mono h0 h1 hB hbest hL (owe_plans h0 h1 hB hbest) ?_ h
  rintro (c | ⟨b, c⟩) x h hx hxB
  · exact hf c x hx hxB h
  · exact hl b c x hx hxB h
end Plans

/-! ### A life of `N` episodes -/

section Life
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B}
  {best : I → List O → ℝ} [MeasurableSingletonClass O] [Countable O]

/-- What is asked of `best i h`, the loss of an episode by the best saved state. `real`: it is no less than the least loss of the skill's course. `lasting`: what an episode lost can be had again.
Either practice never makes the skill worse, or every state is saved and seen for what it is. -/
structure Saves (A : ∀ i, Skill (E i) O B) (best : I → List O → ℝ) : Prop where
  mem : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B
  anti : ∀ i o h, best i (o :: h) ≤ best i h
  real : ∀ i h e, e ∈ (A i).at_ h → ∀ c ≤ B, (∀ k, c ≤ (A i).loss k e) → c ≤ best i h
  lasting : ∀ i, (∀ k e, (A i).loss (k + 1) e ≤ (A i).loss k e) ∨ ∀ k e, best i (pre (A i) e (k + 1)) ≤ (A i).loss k e

lemma pre_at (S : Skill (E i) O B) (e : E i) (k : ℕ) : (pre S e k).length = k ∧ e ∈ S.at_ (pre S e k) := by
  induction k with
  | zero => exact ⟨rfl, Set.mem_univ _⟩
  | succ k ih => exact ⟨by rw [pre, List.length_cons, ih.1], ih.2, by rw [Set.mem_ofPred_eq, ih.1]⟩

variable (A best) in
/-- Expected pay lost over `N` episodes, against the best practice of the world in every one of them. -/
noncomputable def short (σ : List ((I × Bool) × O) → I × Bool) (N : ℕ) : ℝ := ∑ t ∈ Finset.range N, (loss A best σ t - ∫ ω, floor A ω ∂prior A)

variable (hS : Saves A best) (hB : 0 ≤ B)
include hS hB

lemma floor_le_lost [Nonempty I] (σ : List ((I × Bool) × O) → I × Bool) (ω : ∀ i, E i) (t : ℕ) : floor A ω ≤ lost A best σ ω t := by
  rw [lost, cost]; split_ifs
  · exact floor_le ω _ _
  · rw [own_hist]
    refine hS.real _ _ _ (pre_at _ _ _).2 _ ?_ fun k => floor_le ω _ k
    obtain ⟨i⟩ := ‹Nonempty I›
    exact (floor_le ω i 0).trans ((A i).loss_le _ _)

lemma floor_le_loss [Nonempty I] (σ : List ((I × Bool) × O) → I × Bool) (t : ℕ) : ∫ ω, floor A ω ∂prior A ≤ loss A best σ t :=
  integral_mono floor_nice.int (lost_nice (σ := σ) hS.mem t).int fun ω => floor_le_lost hS hB σ ω t

omit hS hB in
variable (A) in
/-- To have again what move `m` lost: go on practising if that does no harm, else live by what is saved. -/
noncomputable def again (m : I × Bool) : I × Bool := if m.2 = true ∧ ∀ k e, (A m.1).loss (k + 1) e ≤ (A m.1).loss k e then m else (m.1, false)

omit hS hB in
variable (A) in
/-- Follow `σ` for `N` episodes, then have again and again what episode `u` lost. -/
noncomputable def goOn (σ : List ((I × Bool) × O) → I × Bool) (N u : ℕ) (H : List ((I × Bool) × O)) : I × Bool := if H.length < N then σ H else again A (chosen (σ []) u H)

omit hS hB in
lemma goOn_hist {σ : List ((I × Bool) × O) → I × Bool} {N u : ℕ} (ω : ∀ i, E i) {t : ℕ} (ht : t ≤ N) : hist (sees A) (goOn A σ N u) ω t = hist (sees A) σ ω t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    have h1 : goOn A σ N u (hist (sees A) σ ω t) = σ (hist (sees A) σ ω t) := by rw [goOn, hist_length, ite_eq_left (by omega)]
    rw [hist, ih (by omega), h1]; rfl

omit hS hB in
lemma chosen_hist {σ : List ((I × Bool) × O) → I × Bool} {i0 : I × Bool} {u : ℕ} (ω : ∀ i, E i) {t : ℕ} (ht : u < t) : chosen i0 u (hist (sees A) σ ω t) = σ (hist (sees A) σ ω u) := by
  induction t with
  | zero => omega
  | succ t ih =>
    rw [hist, chosen, hist_length]
    split_ifs with h
    · rw [h]
    · exact ih (by omega)

omit hB in
lemma goOn_loss {σ : List ((I × Bool) × O) → I × Bool} {N u : ℕ} (hu : u < N) (t : ℕ) : loss A best (goOn A σ N u) t ≤ if t < N then loss A best σ t else loss A best σ u := by
  split_ifs with ht
  · refine le_of_eq (integral_congr_ae (ae_of_all _ fun ω => ?_))
    dsimp only
    rw [lost, lost, goOn_hist ω ht.le, goOn, hist_length, ite_eq_left ht]
  · refine integral_mono (lost_nice (σ := goOn A σ N u) hS.mem t).int (lost_nice (σ := σ) hS.mem u).int fun ω => ?_
    dsimp only
    set H := hist (sees A) (goOn A σ N u) ω t with hH
    set H' := hist (sees A) σ ω u with hH'
    have h1 : goOn A σ N u H = again A (σ H') := by
      have h2 := chosen_hist (A := A) (i0 := σ []) (σ := goOn A σ N u) ω (show u < t by omega)
      rw [goOn, hist_length, ite_eq_right ht, h2, goOn_hist ω hu.le, goOn, hist_length, ite_eq_left hu]
    obtain ⟨i, b, hm⟩ : ∃ i b, σ H' = (i, b) := ⟨_, _, rfl⟩
    have hk := own_hist (A := A) (σ := goOn A σ N u) (ω := ω) i t
    have hk' := own_hist (A := A) (σ := σ) (ω := ω) i u
    rw [← hH] at hk; rw [← hH'] at hk'
    have e1 : hist (sees A) (goOn A σ N u) ω u = H' := goOn_hist ω hu.le
    have hle : (own i H').length ≤ (own i H).length := by rw [← e1]; exact own_mono (A := A) (σ := goOn A σ N u) (ω := ω) i (by omega : u ≤ t)
    have hbest : ∀ k k', k ≤ k' → best i (pre (A i) (ω i) k') ≤ best i (pre (A i) (ω i) k) := fun k k' h => antitone_nat_of_succ_le (f := fun k => best i (pre (A i) (ω i) k)) (fun k => hS.anti i _ _) h
    rw [lost, lost, ← hH, ← hH', h1, hm]
    cases b with
    | false =>
      simp only [again, cost, false_and, ite_false, Bool.false_eq_true]
      rw [hk, hk']; exact hbest _ _ hle
    | true =>
      by_cases hc : ∀ k e, (A i).loss (k + 1) e ≤ (A i).loss k e
      · rw [again, ite_eq_left ⟨rfl, hc⟩]
        simp only [cost, ite_true]
        exact antitone_nat_of_succ_le (f := fun k => (A i).loss k (ω i)) (fun k => hc k _) hle
      · rw [again, ite_eq_right fun h => hc h.2]
        simp only [cost, ite_true, ite_false, Bool.false_eq_true]
        have hlt : (own i H').length + 1 ≤ (own i H).length := by
          have h3 : (own i (hist (sees A) (goOn A σ N u) ω (u + 1))).length = (own i H').length + 1 := by
            rw [goOn_hist ω (by omega : u + 1 ≤ N), hist, ← hH', hm, own_try, List.length_cons]
          rw [← h3]; exact own_mono (A := A) (σ := goOn A σ N u) (ω := ω) i (by omega : u + 1 ≤ t)
        rw [hk]
        exact (hbest _ _ hlt).trans (((hS.lasting i).resolve_left hc) _ _)

/-- **From a discount to `N` episodes.** What the rule loses with discount `N / (N + 1)` against every agent bounds what it loses in `N` episodes, if an episode's loss can be had again. -/
theorem life_le {N : ℕ} (hN : 0 < N) {ρ κ C : ℝ} (hρ : 1 ≤ ρ) {r : List ((I × Bool) × O) → I × Bool}
    (hr : ∀ (σ : List ((I × Bool) × O) → I × Bool) n, ∑ t ∈ Finset.range n, ((N : ℝ) / (N + 1)) ^ t * loss A best r t ≤ ρ * ∑ t ∈ Finset.range n, ((N : ℝ) / (N + 1)) ^ t * loss A best σ t + κ + ((N : ℝ) / (N + 1)) ^ n * C)
    (σ : List ((I × Bool) × O) → I × Bool) :
    short A best r N ≤ ρ * (1 + (1 + 1 / (N : ℝ)) ^ (N - 1)) * short A best σ N + (1 + 1 / (N : ℝ)) ^ (N - 1) * ((ρ - 1) * (N + 1) * ∫ ω, floor A ω ∂prior A + κ) := by
  have : Nonempty I := ⟨(σ []).1⟩
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  obtain ⟨-, h1, hb⟩ := life_discount hN
  set β : ℝ := N / (N + 1) with hβ
  have h0 : 0 < β := by positivity
  have hb0 : 0 < 1 - β := by linarith
  set F := ∫ ω, floor A ω ∂prior A with hF
  have hF0 : 0 ≤ F := integral_nonneg fun ω => le_ciInf fun p => (A _).loss_nonneg _ _
  have hr0 : ∀ t, 0 ≤ loss A best r t - F := fun t => sub_nonneg.2 (floor_le_loss hS hB r t)
  have hs0 : ∀ t, 0 ≤ loss A best σ t - F := fun t => sub_nonneg.2 (floor_le_loss hS hB σ t)
  have hgeo : ∀ n, ∑ t ∈ Finset.range n, β ^ t ≤ N + 1 := fun n => by
    rw [← hb, one_div, ← tsum_geometric_of_lt_one h0.le h1]
    exact (summable_geometric_of_lt_one h0.le h1).sum_le_tsum _ fun t _ => pow_nonneg h0.le t
  have key : ∀ u < N, β ^ (N - 1) * short A best r N ≤ ρ * (short A best σ N + β ^ N * (N + 1) * (loss A best σ u - F)) + ((ρ - 1) * (N + 1) * F + κ) := by
    intro u hu
    have h2 : Tendsto (fun n => ρ * (short A best σ N + β ^ N * (N + 1) * (loss A best σ u - F)) + ((ρ - 1) * (N + 1) * F + κ) + β ^ (N + n) * C) atTop
        (𝓝 (ρ * (short A best σ N + β ^ N * (N + 1) * (loss A best σ u - F)) + ((ρ - 1) * (N + 1) * F + κ))) := by
      have h3 : Tendsto (fun n => β ^ (N + n)) atTop (𝓝 0) := by
        simpa [pow_add] using (tendsto_pow_atTop_nhds_zero_of_lt_one h0.le h1).const_mul (β ^ N)
      simpa using (h3.mul_const C).const_add (ρ * (short A best σ N + β ^ N * (N + 1) * (loss A best σ u - F)) + ((ρ - 1) * (N + 1) * F + κ))
    refine ge_of_tendsto' h2 fun n => ?_
    have h3 := hr (goOn A σ N u) (N + n)
    have h4 : β ^ (N - 1) * short A best r N ≤ ∑ t ∈ Finset.range (N + n), β ^ t * (loss A best r t - F) := by
      rw [Finset.sum_range_add, short, Finset.mul_sum]
      refine le_add_of_le_of_nonneg (Finset.sum_le_sum fun t ht => mul_le_mul_of_nonneg_right ?_ (hr0 t))
        (Finset.sum_nonneg fun t _ => mul_nonneg (pow_nonneg h0.le _) (hr0 _))
      exact pow_le_pow_of_le_one h0.le h1.le (by have := Finset.mem_range.1 ht; omega)
    have h5 : ∑ t ∈ Finset.range (N + n), β ^ t * (loss A best (goOn A σ N u) t - F) ≤ short A best σ N + β ^ N * (N + 1) * (loss A best σ u - F) := by
      rw [Finset.sum_range_add]
      refine add_le_add (Finset.sum_le_sum fun t ht => ?_) ?_
      · have h6 := goOn_loss (σ := σ) hS hu t
        rw [ite_eq_left (Finset.mem_range.1 ht)] at h6
        calc _ ≤ β ^ t * (loss A best σ t - F) := mul_le_mul_of_nonneg_left (by linarith) (pow_nonneg h0.le t)
          _ ≤ _ := mul_le_of_le_one_left (hs0 t) (pow_le_one₀ h0.le h1.le)
      · calc _ ≤ ∑ t ∈ Finset.range n, β ^ N * (loss A best σ u - F) * β ^ t := Finset.sum_le_sum fun t _ => by
              have h6 := goOn_loss (σ := σ) hS hu (N + t)
              rw [ite_eq_right (by omega)] at h6
              rw [pow_add]
              have := mul_le_mul_of_nonneg_left (sub_le_sub_right h6 F) (mul_nonneg (pow_nonneg h0.le N) (pow_nonneg h0.le t))
              linarith
          _ = β ^ N * (loss A best σ u - F) * ∑ t ∈ Finset.range n, β ^ t := by rw [Finset.mul_sum]
          _ ≤ β ^ N * (loss A best σ u - F) * (N + 1) := mul_le_mul_of_nonneg_left (hgeo n) (mul_nonneg (pow_nonneg h0.le N) (hs0 u))
          _ = _ := by ring
    have h6 : (ρ - 1) * F * ∑ t ∈ Finset.range (N + n), β ^ t ≤ (ρ - 1) * F * (N + 1) := mul_le_mul_of_nonneg_left (hgeo _) (mul_nonneg (by linarith) hF0)
    have h7 := mul_le_mul_of_nonneg_left h5 (by linarith : 0 ≤ ρ)
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul] at h4 h7
    simp only [mul_sub]
    linarith
  have h2 := Finset.sum_le_sum fun u (hu : u ∈ Finset.range N) => key u (Finset.mem_range.1 hu)
  have h2' : ∑ u ∈ Finset.range N, (ρ * (short A best σ N + β ^ N * (N + 1) * (loss A best σ u - F)) + ((ρ - 1) * (N + 1) * F + κ)) =
      ρ * ((N : ℝ) * short A best σ N + β ^ N * (N + 1) * short A best σ N) + N * ((ρ - 1) * (N + 1) * F + κ) := by
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum]
    simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    rfl
  rw [h2', Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h2
  have h3 : β ^ N * (N + 1) = N * β ^ (N - 1) := by
    obtain ⟨m, rfl⟩ : ∃ m, N = m + 1 := ⟨N - 1, by omega⟩
    rw [Nat.add_sub_cancel, pow_succ, hβ]; field_simp
  rw [h3] at h2
  have hp : 0 < β ^ (N - 1) := pow_pos h0 _
  have h4 : β ^ (N - 1) * short A best r N ≤ ρ * (1 + β ^ (N - 1)) * short A best σ N + ((ρ - 1) * (N + 1) * F + κ) := by
    refine le_of_mul_le_mul_left ?_ hN'
    calc _ ≤ _ := h2
      _ = _ := by ring
  have h5 : (1 + 1 / (N : ℝ)) ^ (N - 1) * β ^ (N - 1) = 1 := by
    rw [← mul_pow, hβ, show (1 + 1 / (N : ℝ)) * (N / (N + 1)) = 1 by field_simp, one_pow]
  have hq : 0 ≤ (1 + 1 / (N : ℝ)) ^ (N - 1) := by positivity
  calc short A best r N = (1 + 1 / (N : ℝ)) ^ (N - 1) * (β ^ (N - 1) * short A best r N) := by rw [← mul_assoc, h5, one_mul]
    _ ≤ (1 + 1 / (N : ℝ)) ^ (N - 1) * (ρ * (1 + β ^ (N - 1)) * short A best σ N + ((ρ - 1) * (N + 1) * F + κ)) := mul_le_mul_of_nonneg_left h4 hq
    _ = ρ * ((1 + 1 / (N : ℝ)) ^ (N - 1) + (1 + 1 / (N : ℝ)) ^ (N - 1) * β ^ (N - 1)) * short A best σ N + (1 + 1 / (N : ℝ)) ^ (N - 1) * ((ρ - 1) * (N + 1) * F + κ) := by ring
    _ = _ := by rw [h5]; ring

/-- **Prices that are off, `N` episodes.** The rule goes by the price of any set of plans that can be taken up again in the middle (`Plans`), looks at it afresh in every episode, and that price is within a factor `ρ` and an amount `ε` of the least.
It loses at most `ρ (1 + (1 + 1/N)^(N-1))` times what any agent loses, and below `e` times `(ρ - 1) F + ε` for each episode, `F` the mean least loss of the world. -/
theorem price_const {J : I → Type*} [∀ i, Nonempty (J i)] {V : ∀ i, J i → ℝ → List O → ℝ} {N : ℕ} (hN : 0 < N) (hV : ∀ i, Plans (A i) (N / (N + 1)) (best i) (V i)) {ρ ε : ℝ} (hρ : 1 ≤ ρ) (hε : 0 ≤ ε)
    (near : ∀ i h, priceOf B (N / (N + 1)) (best i) (V i) h ≤ ρ * keptPrice (A i) (N / (N + 1)) (best i) h + ε) {r : List ((I × Bool) × O) → I × Bool} (hr : Rule best (fun i => priceOf B (N / (N + 1)) (best i) (V i)) r)
    (σ : List ((I × Bool) × O) → I × Bool) :
    short A best r N ≤ ρ * (1 + (1 + 1 / (N : ℝ)) ^ (N - 1)) * short A best σ N + (1 + 1 / (N : ℝ)) ^ (N - 1) * (N + 1) * ((ρ - 1) * ∫ ω, floor A ω ∂prior A + ε) := by
  obtain ⟨h0, h1, hb⟩ := life_discount hN
  have := life_le hS hB hN hρ (fun σ n => price_le (A := A) h0 h1 hB hS.mem hS.anti (fun i => due h0 h1 hB (hS.mem i)) (fun i => offer h0 h1 hB (hS.mem i) (hV i)) hρ hε near hr σ n) σ
  rw [div_eq_mul_one_div ε, hb] at this
  exact this.trans (le_of_eq (by ring))

/-- **Finds that are kept.** The rule of least price, exact, in `N` episodes: at most `1 + (1 + 1/N)^(N-1) < 1 + e` times the loss of any agent, however many skills, and nothing is asked of what practice does. -/
theorem kept_const {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Rule best (fun i => keptPrice (A i) (N / (N + 1)) (best i)) r) (σ : List ((I × Bool) × O) → I × Bool) :
    short A best r N ≤ (1 + (1 + 1 / (N : ℝ)) ^ (N - 1)) * short A best σ N := by
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have := price_const hS hB hN (fun i => owe_plans h0 h1 hB (hS.mem i)) le_rfl le_rfl (fun i h => by rw [one_mul, add_zero]; exact le_rfl) hr σ
  simpa using this

omit hS hB in
/-- **The rule of least price is optimal under a discount**, with finds that are kept. -/
theorem kept_optimal {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) (hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B) (anti : ∀ i o h, best i (o :: h) ≤ best i h)
    {r : List ((I × Bool) × O) → I × Bool} (hr : Rule best (fun i => keptPrice (A i) β (best i)) r) (σ : List ((I × Bool) × O) → I × Bool) :
    ∑' t, β ^ t * loss A best r t ≤ ∑' t, β ^ t * loss A best σ t := by
  have hs : ∀ σ : List ((I × Bool) × O) → I × Bool, Summable fun t => β ^ t * loss A best σ t := fun σ =>
    ((summable_geometric_of_lt_one h0 h1).mul_right B).of_nonneg_of_le (fun t => mul_nonneg (pow_nonneg h0 t) (loss_mem hbest t).1) fun t => mul_le_mul_of_nonneg_left (loss_mem hbest t).2 (pow_nonneg h0 t)
  have h2 := fun n => price_le (A := A) h0 h1 hB hbest anti (fun i => due h0 h1 hB (hbest i)) (fun i => offer h0 h1 hB (hbest i) (owe_plans h0 h1 hB (hbest i))) le_rfl le_rfl
    (fun i h => by rw [one_mul, add_zero]; exact le_rfl) hr σ n
  refine le_of_tendsto_of_tendsto' (hs r).hasSum.tendsto_sum_nat ?_ h2
  have h3 := ((hs σ).hasSum.tendsto_sum_nat.const_mul 1).add ((tendsto_pow_atTop_nhds_zero_of_lt_one h0 h1).mul_const (Fintype.card I * (B / (1 - β))))
  simpa using h3

/-- The factor is below `1 + e < 3.72`. -/
theorem kept_const_exp {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Rule best (fun i => keptPrice (A i) (N / (N + 1)) (best i)) r) (σ : List ((I × Bool) × O) → I × Bool) :
    short A best r N ≤ (1 + Real.exp 1) * short A best σ N := by
  have : Nonempty I := ⟨(σ []).1⟩
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  refine (kept_const hS hB hN hr σ).trans (mul_le_mul_of_nonneg_right (add_le_add le_rfl ?_) (Finset.sum_nonneg fun t _ => sub_nonneg.2 (floor_le_loss hS hB σ t)))
  calc (1 + 1 / (N : ℝ)) ^ (N - 1) ≤ (1 + 1 / (N : ℝ)) ^ N := pow_le_pow_right₀ (by linarith [one_div_pos.2 hN']) (Nat.sub_le _ _)
    _ ≤ Real.exp (1 / N) ^ N := pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp (1 / (N : ℝ))]) _
    _ = Real.exp 1 := by rw [← Real.exp_natCast_mul]; congr 1; field_simp

/-- One look instead of best stopping: the same with the factor by which its price is above the least. -/
theorem look_const {N : ℕ} (hN : 0 < N) {ρ ε : ℝ} (hρ : 1 ≤ ρ) (hε : 0 ≤ ε) (near : ∀ i h, lookPrice (A i) (N / (N + 1)) (best i) h ≤ ρ * keptPrice (A i) (N / (N + 1)) (best i) h + ε)
    {r : List ((I × Bool) × O) → I × Bool} (hr : Rule best (fun i => lookPrice (A i) (N / (N + 1)) (best i)) r) (σ : List ((I × Bool) × O) → I × Bool) :
    short A best r N ≤ ρ * (1 + (1 + 1 / (N : ℝ)) ^ (N - 1)) * short A best σ N + (1 + 1 / (N : ℝ)) ^ (N - 1) * (N + 1) * ((ρ - 1) * ∫ ω, floor A ω ∂prior A + ε) := by
  obtain ⟨h0, h1, -⟩ := life_discount hN
  exact price_const hS hB hN (fun i => looks_plans h0 h1 hB (hS.mem i)) hρ hε near hr σ
end Life

section Instances
variable {I O : Type*} [MeasurableSpace O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B}

/-- The least loss seen so far, `B` before any practice. -/
noncomputable def record (B : ℝ) (see : O → ℝ) : List O → ℝ
  | [] => B
  | o :: h => min (record B see h) (see o)

/-- **States that are saved and seen for what they are**: each practice shows what its state loses. Then nothing else is needed. Practice may make the learner worse as often and as much as it likes. -/
theorem record_saves (hB : 0 ≤ B) {see : I → O → ℝ} (h01 : ∀ i o, 0 ≤ see i o ∧ see i o ≤ B) (hsee : ∀ i k e, (A i).loss k e = see i ((A i).out k e)) : Saves A fun i => record B (see i) := by
  refine ⟨fun i h => ?_, fun i o h => min_le_left _ _, fun i h e he c hc hk => ?_, fun i => Or.inr fun k e => (min_le_right _ _).trans_eq (hsee i k e).symm⟩
  · induction h with
    | nil => exact ⟨hB, le_rfl⟩
    | cons o h ih => exact ⟨le_min ih.1 (h01 i o).1, (min_le_left _ _).trans ih.2⟩
  · induction h with
    | nil => exact hc
    | cons o h ih => exact le_min (ih he.1) (by rw [← he.2, ← hsee]; exact hk _)

/-- Practice that never harms, and nothing saved: the case of `practice_const`. -/
theorem harmless_saves (hB : 0 ≤ B) (hA : ∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e) : Saves A fun _ _ => B :=
  ⟨fun _ _ => ⟨hB, le_rfl⟩, fun _ _ _ => le_rfl, fun _ _ _ _ _ hc _ => hc, fun i => Or.inl (hA i)⟩
end Instances

/-! ### A world where one look is not enough -/

section Stages

/-- Three courses: 0 comes good, 1 looks well at first and comes to nothing, 2 is dead. -/
noncomputable def stageLaw (a : ℝ) : Measure (Fin 3) := ENNReal.ofReal a • Measure.dirac 0 + ENNReal.ofReal a • Measure.dirac 1 + ENNReal.ofReal (1 - 2 * a) • Measure.dirac 2

lemma stageLaw_real {a : ℝ} (h0 : 0 ≤ a) (h1 : 2 * a ≤ 1) (s : Set (Fin 3)) :
    (stageLaw a).real s = a * (if 0 ∈ s then 1 else 0) + a * (if 1 ∈ s then 1 else 0) + (1 - 2 * a) * if 2 ∈ s then 1 else 0 := by
  have hs : MeasurableSet s := MeasurableSet.of_discrete
  have e : stageLaw a s = ENNReal.ofReal (a * (if 0 ∈ s then 1 else 0) + a * (if 1 ∈ s then 1 else 0) + (1 - 2 * a) * if 2 ∈ s then 1 else 0) := by
    rw [ENNReal.ofReal_add (by split_ifs <;> linarith) (by split_ifs <;> linarith), ENNReal.ofReal_add (by split_ifs <;> linarith) (by split_ifs <;> linarith)]
    simp only [stageLaw, FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Measure.dirac_apply' _ hs, Set.indicator_apply, Pi.one_apply]
    congr 1
    · congr 1 <;> split_ifs <;> simp
    · split_ifs <;> simp
  rw [measureReal_def, e, ENNReal.toReal_ofReal]
  split_ifs <;> linarith

lemma stageLaw_prob {a : ℝ} (h0 : 0 ≤ a) (h1 : 2 * a ≤ 1) : IsProbabilityMeasure (stageLaw a) := by
  constructor
  have h2 := stageLaw_real h0 h1 Set.univ
  simp only [Set.mem_univ, ite_true, mul_one] at h2
  have h3 : (stageLaw a).real Set.univ = 1 := by rw [h2]; ring
  rw [measureReal_def] at h3
  rw [← ENNReal.ofReal_toReal (a := stageLaw a Set.univ) (fun h => by rw [h] at h3; simp at h3), h3, ENNReal.ofReal_one]

/-- A skill found out in two stages. The first practice shows whether it is dead (chance `1 - 2 a`), practice `M` whether it comes good (chance 1/2 if not dead). It loses 1 until then and nothing once good. -/
noncomputable def staged (M : ℕ) (a : ℝ) (h0 : 0 ≤ a) (h1 : 2 * a ≤ 1) : Skill (Fin 3) Bool 1 where
  law := stageLaw a
  prob := stageLaw_prob h0 h1
  out k e := if k = 0 then decide (e ≠ 2) else decide (e = 0 ∧ M ≤ k)
  loss k e := if e = 0 ∧ M ≤ k then 0 else 1
  out_meas _ := measurable_of_countable _
  loss_meas _ := measurable_of_countable _
  loss_nonneg k e := by split_ifs <;> norm_num
  loss_le k e := by split_ifs <;> norm_num

/-- A skill that is known and always loses 1/5. -/
noncomputable def steady (a : ℝ) (h0 : 0 ≤ a) (h1 : 2 * a ≤ 1) : Skill (Fin 3) Bool 1 where
  law := stageLaw a
  prob := stageLaw_prob h0 h1
  out _ _ := false
  loss _ _ := 1 / 5
  out_meas _ := measurable_const
  loss_meas _ := measurable_const
  loss_nonneg _ _ := by norm_num
  loss_le _ _ := by norm_num

variable {E : Type*} [MeasurableSpace E] {S : Skill E Bool 1} {β x : ℝ}

/-- Chance of the outcomes `h`. -/
noncomputable def mass (S : Skill E Bool 1) (h : List Bool) : ℝ := S.law.real (S.at_ h)
/-- Chance of the outcomes `h` and of a skill that comes good. -/
noncomputable def well (S : Skill (Fin 3) Bool 1) (h : List Bool) : ℝ := S.law.real (S.at_ h ∩ {0})

lemma cell_true (h : List Bool) : S.at_ h ∩ {e | S.out h.length e = true} = S.at_ (true :: h) := rfl
lemma cell_false (h : List Bool) : S.at_ h \ {e | S.out h.length e = true} = S.at_ (false :: h) := by
  ext e; simp [Skill.at_]

lemma mass_split (h : List Bool) (s : Set E) : S.law.real (S.at_ h ∩ s) = S.law.real (S.at_ (true :: h) ∩ s) + S.law.real (S.at_ (false :: h) ∩ s) := by
  have ht : MeasurableSet {e | S.out h.length e = true} := S.out_meas _ (measurableSet_singleton true)
  rw [← measureReal_inter_add_sdiff (s := S.at_ h ∩ s) ht, ← cell_true, ← cell_false]
  congr 2 <;> ext e <;> simp only [Set.mem_inter_iff, Set.mem_sdiff] <;> tauto

lemma mass_next {φ : List Bool → ℝ} {C : ℝ} (hφ : ∀ h, |φ h| ≤ C) (h : List Bool) :
    mass S h * S.next β φ x h = ∫ e in S.at_ h, (S.loss h.length e - x) ∂S.law + β * (mass S (true :: h) * φ (true :: h) + mass S (false :: h) * φ (false :: h)) := by
  have ht : MeasurableSet {e | S.out h.length e = true} := S.out_meas _ (measurableSet_singleton true)
  have hn1 : Nice fun e => S.loss h.length e - x := Nice.sub ⟨S.loss_meas _, 1, fun e => abs_le.2 ⟨by linarith [S.loss_nonneg h.length e], S.loss_le _ _⟩⟩ (Nice.const x)
  have hn2 : Nice fun e => φ (S.out h.length e :: h) := ⟨(measurable_of_countable fun o => φ (o :: h)).comp (S.out_meas _), C, fun e => hφ _⟩
  rw [mass, Skill.next, Skill.avg_mul, integral_add hn1.int (hn2.smul β).int, integral_const_mul]
  congr 2
  rw [← integral_inter_add_sdiff ht hn2.int.integrableOn, cell_true, cell_false]
  congr 1
  · rw [setIntegral_congr_fun (g := fun _ => φ (true :: h)) (Skill.at_meas _) (fun e he => by have : S.out h.length e = true := he.2; simp only [this]), setIntegral_const, smul_eq_mul]; rfl
  · rw [setIntegral_congr_fun (g := fun _ => φ (false :: h)) (Skill.at_meas _) (fun e he => by have : S.out h.length e = false := he.2; simp only [this]), setIntegral_const, smul_eq_mul]; rfl

lemma at_pre {S : Skill E Bool 1} {e e' : E} (k : ℕ) (h : e' ∈ S.at_ (pre (E := fun _ : Bool => E) (i := true) S e k)) : ∀ j < k, S.out j e' = S.out j e := by
  induction k with
  | zero => intro j hj; omega
  | succ k ih =>
    intro j hj
    rcases Nat.lt_succ_iff_lt_or_eq.1 hj with h2 | rfl
    · exact ih h.1 j h2
    · have h2 := h.2; rw [Set.mem_ofPred_eq, (pre_at (E := fun _ : Bool => E) (i := true) S e j).1] at h2; exact h2

section Bounds
variable {M : ℕ} {a : ℝ} (ha0 : 0 ≤ a) (ha1 : 2 * a ≤ 1) (h0 : 0 ≤ β) (h1 : β < 1)

local notation "T" => staged M a ha0 ha1
lemma good_le (h : List Bool) : well T h ≤ mass T h := measureReal_mono Set.inter_subset_left

lemma m_split (h : List Bool) : mass T h = mass T (true :: h) + mass T (false :: h) := by
  simpa [mass] using mass_split (S := T) h Set.univ
lemma g_split (h : List Bool) : well T h = well T (true :: h) + well T (false :: h) := mass_split (S := T) h {0}

lemma twins (h : List Bool) (hh : h.length ≤ M) : (0 : Fin 3) ∈ Skill.at_ T h → (1 : Fin 3) ∈ Skill.at_ T h := by
  induction h with
  | nil => exact fun _ => Set.mem_univ _
  | cons o h ih =>
    intro h2
    have hl : h.length < M := by simpa using hh
    refine ⟨ih hl.le h2.1, ?_⟩
    rw [← h2.2]
    simp only [Set.mem_ofPred_eq, staged]
    split_ifs with h3
    · decide
    · simp; omega

lemma half (h : List Bool) (hh : h.length ≤ M) : 2 * well T h ≤ mass T h := by
  have e1 : well T h = a * (if 0 ∈ Skill.at_ T h then 1 else 0) := by
    refine (stageLaw_real ha0 ha1 _).trans ?_; simp [Set.mem_inter_iff]
  have e2 := stageLaw_real ha0 ha1 (Skill.at_ T h)
  rw [e1]; change _ ≤ (stageLaw a).real _
  rw [e2]
  have h3 := twins ha0 ha1 h hh
  by_cases h4 : (0 : Fin 3) ∈ Skill.at_ T h
  · have h5 := h3 h4
    simp only [h4, h5, ite_true]; split_ifs <;> linarith
  · simp only [h4, ite_false]; split_ifs <;> linarith

lemma pay_ge (h : List Bool) : (1 - x) * mass T h - well T h ≤ ∫ e in Skill.at_ T h, (Skill.loss T h.length e - x) ∂Skill.law T := by
  have h2 : ∫ e in Skill.at_ T h, ((1 - x) - ({0} : Set (Fin 3)).indicator 1 e) ∂Skill.law T = (1 - x) * mass T h - well T h := by
    rw [integral_sub (integrable_const _) (Integrable.of_finite), setIntegral_const, setIntegral_indicator MeasurableSet.of_discrete]
    simp [mul_comm, mass, well]
  rw [← h2]
  refine integral_mono Integrable.of_finite Integrable.of_finite fun e => ?_
  simp only [staged, Set.indicator_apply, Set.mem_singleton_iff, Pi.one_apply]
  by_cases he : e = 0 <;> simp only [he, true_and, false_and, ite_true, ite_false] <;> (try split_ifs) <;> linarith

lemma pay_early (h : List Bool) (hh : h.length < M) : ∫ e in Skill.at_ T h, (Skill.loss T h.length e - x) ∂Skill.law T = (1 - x) * mass T h := by
  rw [show (fun e => Skill.loss T h.length e - x) = fun _ => 1 - x from funext fun e => by simp only [staged]; rw [ite_eq_right fun h => absurd h.2 (by omega)], setIntegral_const, smul_eq_mul, mul_comm]; rfl

/-- `1 + β + ... + β^(n-1)`. -/
noncomputable def geo (β : ℝ) (n : ℕ) : ℝ := ∑ t ∈ Finset.range n, β ^ t
lemma geo_succ (n : ℕ) : geo β (n + 1) = 1 + β * geo β n := by
  rw [geo, Finset.sum_range_succ', geo, Finset.mul_sum, pow_zero, add_comm]; congr 1; exact Finset.sum_congr rfl fun t _ => by rw [pow_succ']

include h0 h1

lemma geo_mem (n : ℕ) : 0 ≤ geo β n ∧ geo β n ≤ 1 / (1 - β) := by
  refine ⟨Finset.sum_nonneg fun t _ => pow_nonneg h0 t, ?_⟩
  rw [one_div, ← tsum_geometric_of_lt_one h0 h1]
  exact (summable_geometric_of_lt_one h0 h1).sum_le_tsum _ fun t _ => pow_nonneg h0 t

lemma T_good (j : ℕ ⊕ ℕ × ℕ) : Good 1 β (looks T β (fun _ => 1) j) := (looks_plans (A := T) h0 h1 zero_le_one (fun _ => ⟨zero_le_one, le_rfl⟩)).good j

lemma follow_succ (c : ℕ) (h : List Bool) : mass T h * follow T β (c + 1) (1 / 4) h = ∫ e in Skill.at_ T h, (Skill.loss T h.length e - 1 / 4) ∂Skill.law T +
    β * (mass T (true :: h) * follow T β c (1 / 4) (true :: h) + mass T (false :: h) * follow T β c (1 / 4) (false :: h)) :=
  mass_next (S := T) (φ := follow T β c (1 / 4)) ((T_good (M := M) ha0 ha1 h0 h1 (Sum.inl c)).abs h1 (x := 1 / 4) (by norm_num) (by norm_num)) h

lemma look_succ (b c : ℕ) (h : List Bool) : mass T h * look T β (fun _ => 1) (b + 1) c (1 / 4) h = ∫ e in Skill.at_ T h, (Skill.loss T h.length e - 1 / 4) ∂Skill.law T +
    β * (mass T (true :: h) * look T β (fun _ => 1) b c (1 / 4) (true :: h) + mass T (false :: h) * look T β (fun _ => 1) b c (1 / 4) (false :: h)) :=
  mass_next (S := T) (φ := look T β (fun _ => 1) b c (1 / 4)) ((T_good (M := M) ha0 ha1 h0 h1 (Sum.inr (b, c))).abs h1 (x := 1 / 4) (by norm_num) (by norm_num)) h

lemma follow_ge (c : ℕ) (h : List Bool) : ((1 - 1 / 4) * mass T h - well T h) * geo β c ≤ mass T h * follow T β c (1 / 4) h := by
  induction c generalizing h with
  | zero => simp [follow, geo]
  | succ c ih =>
    rw [follow_succ (M := M) ha0 ha1 h0 h1, geo_succ]
    have h2 := pay_ge (M := M) ha0 ha1 (x := 1 / 4) h
    have h3 := mul_le_mul_of_nonneg_left (add_le_add (ih (true :: h)) (ih (false :: h))) h0
    have h4 := m_split (M := M) ha0 ha1 h
    have h5 := g_split (M := M) ha0 ha1 h
    refine le_trans (le_of_eq ?_) (add_le_add h2 h3)
    rw [h4, h5]; ring

lemma look_zero (c : ℕ) (h : List Bool) : mass T h * look T β (fun _ => 1) 0 c (1 / 4) h = min 0 (mass T h * follow T β c (1 / 4) h) := by
  have hb : (0 : ℝ) ≤ (1 - 1 / 4) / (1 - β) := div_nonneg (by norm_num) (by linarith)
  change _ * min (base _ _ _ _) _ = _
  rw [base, min_eq_left hb, mul_min_of_nonneg _ _ (show 0 ≤ mass T h from measureReal_nonneg), mul_zero]

lemma look_before (b c : ℕ) (h : List Bool) (hh : h.length + b ≤ M) : 0 ≤ mass T h * look T β (fun _ => 1) b c (1 / 4) h := by
  induction b generalizing h with
  | zero =>
    rw [look_zero ha0 ha1 h0 h1]
    refine le_min le_rfl (le_trans (mul_nonneg ?_ (geo_mem h0 h1 c).1) (follow_ge ha0 ha1 h0 h1 c h))
    have h2 := half (M := M) ha0 ha1 h (by omega)
    have h3 := good_le (M := M) ha0 ha1 h
    have h4 : 0 ≤ well T h := measureReal_nonneg
    linarith
  | succ b ih =>
    rw [look_succ (M := M) ha0 ha1 h0 h1, pay_early ha0 ha1 h (by omega)]
    exact add_nonneg (mul_nonneg (by norm_num) measureReal_nonneg) (mul_nonneg h0 (add_nonneg (ih _ (by rw [List.length_cons]; omega)) (ih _ (by rw [List.length_cons]; omega))))

lemma look_any (b c : ℕ) (h : List Bool) : -(well T h / (4 * (1 - β))) ≤ mass T h * look T β (fun _ => 1) b c (1 / 4) h := by
  have hb : 0 < 1 - β := by linarith
  have hg0 : ∀ h, 0 ≤ well T h := fun h => measureReal_nonneg
  induction b generalizing h with
  | zero =>
    rw [look_zero ha0 ha1 h0 h1]
    have h3 := good_le (M := M) ha0 ha1 h
    have h4 := hg0 h
    refine le_min (neg_nonpos.2 (div_nonneg h4 (by linarith))) (le_trans ?_ (follow_ge ha0 ha1 h0 h1 c h))
    obtain ⟨h5, h6⟩ := geo_mem h0 h1 c
    have h7 := mul_le_mul_of_nonneg_left h6 h4
    have h8 : well T h / (4 * (1 - β)) = well T h * (1 / (1 - β)) / 4 := by field_simp
    rw [h8]
    nlinarith [mul_nonneg (sub_nonneg.2 h3) h5]
  | succ b ih =>
    rw [look_succ (M := M) ha0 ha1 h0 h1]
    have h2 := pay_ge (M := M) ha0 ha1 (x := 1 / 4) h
    have h3 := mul_le_mul_of_nonneg_left (add_le_add (ih (true :: h)) (ih (false :: h))) h0
    have h5 := g_split (M := M) ha0 ha1 h
    have h6 := good_le (M := M) ha0 ha1 h
    refine le_trans ?_ (add_le_add h2 h3)
    have h7 : ∀ y : ℝ, y / (4 * (1 - β)) = y / 4 + β * (y / (4 * (1 - β))) := fun y => by field_simp; ring
    have h8 := h7 (well T h)
    have h9 : β * (-(well T (true :: h) / (4 * (1 - β))) + -(well T (false :: h) / (4 * (1 - β)))) =
        -(β * (well T h / (4 * (1 - β)))) := by rw [h5]; ring
    rw [h9]; linarith

lemma look_after (j b c : ℕ) (h : List Bool) (hh : h.length + j = M) (hj : j ≤ b) : 3 / 4 * mass T h * geo β j - well T h / (4 * (1 - β)) ≤ mass T h * look T β (fun _ => 1) b c (1 / 4) h := by
  induction j generalizing b h with
  | zero => simpa [geo] using look_any (M := M) ha0 ha1 h0 h1 b c h
  | succ j ih =>
    obtain ⟨b, rfl⟩ : ∃ b', b = b' + 1 := ⟨b - 1, by omega⟩
    rw [look_succ (M := M) ha0 ha1 h0 h1, pay_early ha0 ha1 h (by omega), geo_succ]
    have h3 := mul_le_mul_of_nonneg_left (add_le_add (ih b (true :: h) (by rw [List.length_cons]; omega) (by omega)) (ih b (false :: h) (by rw [List.length_cons]; omega) (by omega))) h0
    have h4 := m_split (M := M) ha0 ha1 h
    have h5 := g_split (M := M) ha0 ha1 h
    have h6 : 0 ≤ well T h / (4 * (1 - β)) := div_nonneg measureReal_nonneg (by linarith)
    refine le_trans ?_ (add_le_add le_rfl h3)
    have h9 : β * (3 / 4 * mass T (true :: h) * geo β j - well T (true :: h) / (4 * (1 - β)) +
        (3 / 4 * mass T (false :: h) * geo β j - well T (false :: h) / (4 * (1 - β)))) =
        3 / 4 * mass T h * (β * geo β j) - β * (well T h / (4 * (1 - β))) := by rw [h4, h5]; ring
    rw [h9]
    nlinarith [mul_nonneg h6 (sub_nonneg.2 h1.le)]
end Bounds

/-- One look prices the staged skill at 1/4 or more. -/
lemma look_blind {M : ℕ} (hM : 1 ≤ M) (ha0 : (0 : ℝ) ≤ 1 / (2 * M)) (ha1 : 2 * (1 / (2 * (M : ℝ))) ≤ 1) :
    1 / 4 ≤ lookPrice (staged M (1 / (2 * M)) ha0 ha1) (((M ^ 2 : ℕ) : ℝ) / ((M ^ 2 : ℕ) + 1)) (fun _ => 1) [] := by
  have hM' : (1 : ℝ) ≤ M := by exact_mod_cast hM
  have hN : 0 < M ^ 2 := by positivity
  obtain ⟨h0, h1, hb⟩ := life_discount hN
  set β : ℝ := ((M ^ 2 : ℕ) : ℝ) / ((M ^ 2 : ℕ) + 1) with hβ
  set S := staged M (1 / (2 * M)) ha0 ha1 with hS
  have hbest : ∀ h : List Bool, (0 : ℝ) ≤ 1 ∧ (1 : ℝ) ≤ 1 := fun _ => ⟨zero_le_one, le_rfl⟩
  have hV := looks_plans (A := S) h0 h1 zero_le_one hbest
  have hm : mass S [] = 1 := by change S.law.real Set.univ = 1; simp
  have hG : well S [] = 1 / (2 * M) := by
    change (stageLaw _).real (Set.univ ∩ {0}) = _
    rw [stageLaw_real ha0 ha1]; simp
  have hgeo : (M : ℝ) / 2 ≤ geo β M := by
    have h2 : ∀ t ∈ Finset.range M, (1 : ℝ) / 2 ≤ β ^ t := fun t ht => by
      have ht' : (t : ℝ) ≤ M := by exact_mod_cast (Finset.mem_range.1 ht).le
      have h3 := one_add_mul_le_pow (a := β - 1) (by linarith) t
      have h4 : β - 1 = -(1 / ((M : ℝ) ^ 2 + 1)) := by rw [hβ]; push_cast; field_simp; ring
      rw [add_sub_cancel, h4] at h3
      refine le_trans ?_ h3
      have h5 : (t : ℝ) * (1 / ((M : ℝ) ^ 2 + 1)) ≤ 1 / 2 := by
        rw [mul_one_div, div_le_div_iff₀ (by positivity) (by norm_num)]; nlinarith [sq_nonneg ((M : ℝ) - 1)]
      linarith
    have h3 := Finset.card_nsmul_le_sum _ _ _ h2
    rw [Finset.card_range, nsmul_eq_mul] at h3; rw [geo]; linarith
  refine le_csSup ⟨1, fun _ hy => hy.2.1⟩ ⟨by norm_num, by norm_num, le_antisymm (saved_nonpos h0 h1 zero_le_one hbest hV _ _) (le_min (le_min le_rfl (div_nonneg (by norm_num) (by linarith))) (le_ciInf ?_))⟩
  rintro (c | ⟨b, c⟩)
  · have h2 := follow_ge (M := M) ha0 ha1 h0 h1 c []
    rw [← hS, hm, hG, one_mul] at h2
    exact (mul_nonneg (by linarith) (geo_mem h0 h1 c).1).trans h2
  · change 0 ≤ look S β (fun _ => 1) b c (1 / 4) []
    rcases le_total b M with h2 | h2
    · have h3 := look_before (M := M) ha0 ha1 h0 h1 b c [] (by simpa using h2)
      rwa [← hS, hm, one_mul] at h3
    · have h3 := look_after (M := M) ha0 ha1 h0 h1 M b c [] (by simp) h2
      rw [← hS, hm, hG, one_mul] at h3
      refine le_trans ?_ h3
      have h4 : 1 / (2 * (M : ℝ)) / (4 * (1 - β)) = 1 / (2 * M) * (1 / (1 - β)) / 4 := by field_simp
      rw [h4, hb]; push_cast
      have h5 : 1 / (2 * (M : ℝ)) * ((M : ℝ) ^ 2 + 1) ≤ M := by rw [one_div_mul_eq_div, div_le_iff₀ (by positivity)]; nlinarith
      linarith

/-- The two skills: `true` the staged one, `false` the steady one. -/
noncomputable def two (M : ℕ) (a : ℝ) (h0 : 0 ≤ a) (h1 : 2 * a ≤ 1) : Bool → Skill (Fin 3) Bool 1 := fun i => cond i (staged M a h0 h1) (steady a h0 h1)

/-- How often it is worth practising the staged skill, unless it is good. -/
def cap (M : ℕ) (e : Fin 3) : ℕ := if e = 2 then 1 else M + 1

/-- Practise the staged skill while it may still come good, else the steady one. -/
noncomputable def patient (A : Bool → Skill (Fin 3) Bool 1) (M : ℕ) (H : List ((Bool × Bool) × Bool)) : Bool × Bool := (decide (∃ e ∈ (A true).at_ (own true H), (own true H).length < cap M e ∨ e = 0), true)

lemma patient_step {M : ℕ} (hM : 1 ≤ M) {a : ℝ} (h0 : 0 ≤ a) (h1 : 2 * a ≤ 1) {e : Fin 3} {k : ℕ} (hk : cap M e ≤ k) (he : e ≠ 0) :
    ¬ ∃ e' ∈ (staged M a h0 h1).at_ (pre (E := fun _ : Bool => Fin 3) (i := true) (staged M a h0 h1) e k), k < cap M e' ∨ e' = 0 := by
  rintro ⟨e', h2, h3⟩
  have h4 := at_pre k h2
  have hk1 : 0 < k := by rw [cap] at hk; split_ifs at hk <;> omega
  have h5 := h4 0 hk1
  simp only [staged, ite_true, decide_eq_decide] at h5
  by_cases he2 : e = 2
  · have h6 : e' = 2 := by by_contra h; exact h5.1 h he2
    subst he2; subst h6
    rcases h3 with h3 | h3
    · omega
    · exact absurd h3 (by decide)
  · have hkM : M < k := by rw [cap, ite_eq_right he2] at hk; omega
    have h6 := h4 M hkM
    simp only [staged, show M ≠ 0 by omega, ite_false, he, le_refl, and_true, decide_eq_decide, iff_false] at h6
    rcases h3 with h3 | h3
    · have : cap M e' ≤ M + 1 := by rw [cap]; split_ifs <;> omega
      omega
    · exact h6 h3

/-- **One look has no constant.** For every `M` there are two skills, never made worse by practice, for which every rule that goes by the best single look, afresh in every episode,
loses at least `M / 10` in `M^2` episodes, and another agent at most 2. By `kept_const` the rule that may stop at any time then loses at most `2 (1 + e)`. -/
theorem one_look_unbounded {M : ℕ} (hM : 1 ≤ M) : ∃ A : Bool → Skill (Fin 3) Bool 1, (∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e) ∧
    (∃ r, Rule (fun _ _ => 1) (fun i => lookPrice (A i) (((M ^ 2 : ℕ) : ℝ) / ((M ^ 2 : ℕ) + 1)) fun _ => 1) r) ∧
    (∀ r, Rule (fun _ _ => 1) (fun i => lookPrice (A i) (((M ^ 2 : ℕ) : ℝ) / ((M ^ 2 : ℕ) + 1)) fun _ => 1) r → (M : ℝ) / 10 ≤ short A (fun _ _ => 1) r (M ^ 2)) ∧
    ∃ σ, short A (fun _ _ => 1) σ (M ^ 2) ≤ 2 := by
  have hM' : (1 : ℝ) ≤ M := by exact_mod_cast hM
  have ha0 : (0 : ℝ) ≤ 1 / (2 * M) := by positivity
  have ha1 : 2 * (1 / (2 * (M : ℝ))) ≤ 1 := by rw [mul_one_div, div_le_one (by positivity)]; linarith
  have hN : 0 < M ^ 2 := by positivity
  obtain ⟨h0, h1, -⟩ := life_discount hN
  set β : ℝ := ((M ^ 2 : ℕ) : ℝ) / ((M ^ 2 : ℕ) + 1) with hβ
  set A := two M (1 / (2 * M)) ha0 ha1 with hA
  have hbest : ∀ h : List Bool, (0 : ℝ) ≤ 1 ∧ (1 : ℝ) ≤ 1 := fun _ => ⟨zero_le_one, le_rfl⟩
  have hbest' : ∀ (i : Bool) (h : List Bool), (0 : ℝ) ≤ (fun _ _ => 1 : Bool → List Bool → ℝ) i h ∧ (fun _ _ => 1 : Bool → List Bool → ℝ) i h ≤ 1 := fun _ _ => ⟨zero_le_one, le_rfl⟩
  have hV := fun i => looks_plans (A := A i) h0 h1 zero_le_one hbest
  have hdown : ∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e := by
    rintro (_ | _) k e
    · exact le_rfl
    · change (if e = 0 ∧ M ≤ k + 1 then (0 : ℝ) else 1) ≤ if e = 0 ∧ M ≤ k then 0 else 1
      by_cases h2 : e = 0 ∧ M ≤ k
      · rw [ite_eq_left h2, ite_eq_left ⟨h2.1, by omega⟩]
      · rw [ite_eq_right h2]; split_ifs <;> norm_num
  -- the marginal of the staged skill
  have hmarg : ∀ e : Fin 3, (prior A).real {ω | ω true = e} = (stageLaw (1 / (2 * M))).real {e} := fun e => by
    have h2 := (measurePreserving_eval (fun i => (A i).law) true).measureReal_preimage (s := {e}) (MeasurableSet.of_discrete (s := {e})).nullMeasurableSet
    exact h2
  have hp0 : (prior A).real {ω | ω true = 0} = 1 / (2 * M) := by rw [hmarg, stageLaw_real ha0 ha1]; simp
  have hp1 : (prior A).real {ω | ω true = 1} = 1 / (2 * M) := by rw [hmarg, stageLaw_real ha0 ha1]; simp
  have hms : ∀ e : Fin 3, MeasurableSet {ω : Bool → Fin 3 | ω true = e} := fun e => (measurable_pi_apply (X := fun _ : Bool => Fin 3) true) (measurableSet_singleton e)
  have hind : ∀ e : Fin 3, Nice ({ω : Bool → Fin 3 | ω true = e}.indicator (1 : (Bool → Fin 3) → ℝ)) := fun e =>
    ⟨measurable_one.indicator (hms e), 1, fun ω => by rw [Set.indicator_apply]; split_ifs <;> simp⟩
  have hint : ∀ e : Fin 3, ∫ ω, {ω : Bool → Fin 3 | ω true = e}.indicator (1 : (Bool → Fin 3) → ℝ) ω ∂prior A = (prior A).real {ω | ω true = e} := fun e => integral_indicator_one (hms e)
  -- the floor
  have hf5 : ∀ ω : Bool → Fin 3, floor A ω ≤ 1 / 5 := fun ω => floor_le ω false 0
  have hf0 : ∀ ω : Bool → Fin 3, 0 ≤ floor A ω := fun ω => le_ciInf fun p => (A _).loss_nonneg _ _
  have hfg : ∀ ω : Bool → Fin 3, ω true = 0 → floor A ω ≤ 0 := fun ω h => (floor_le ω true M).trans (by
    change (if ω true = 0 ∧ M ≤ M then (0 : ℝ) else 1) ≤ 0; simp [h])
  have hfb : ∀ ω : Bool → Fin 3, ω true ≠ 0 → 1 / 5 ≤ floor A ω := fun ω h => le_ciInf fun p => by
    obtain ⟨(_ | _), k⟩ := p
    · exact le_rfl
    · change 1 / 5 ≤ if ω true = 0 ∧ M ≤ k then (0 : ℝ) else 1
      simp only [h, false_and, ite_false]; norm_num
  refine ⟨A, hdown, rule_exists fun i h => (priceOf_mem h0 h1 zero_le_one hbest (hV i) h).2, fun r hr => ?_, patient A M, ?_⟩
  · have hsafe : ∀ (e : Fin 3) k, (A false).at_ (pre (E := fun _ : Bool => Fin 3) (i := false) (A false) e k) = Set.univ := fun e k => by
      induction k with
      | zero => rfl
      | succ k ih => rw [pre, Skill.at_, ih, Set.univ_inter]; exact Set.eq_univ_of_forall fun _ => rfl
    have hcheap : ∀ h, (A false).at_ h = Set.univ → lookPrice (A false) β (fun _ => 1) h ≤ 1 / 5 := fun h hh => by
      refine csSup_le ⟨0, le_rfl, zero_le_one, saved_zero h0 h1 zero_le_one hbest (hV false) h⟩ fun x hx => ?_
      have h2 := hx.2.2.ge.trans ((min_le_right _ _).trans (inf_le h0 h1 zero_le_one hbest (hV false) hx.1 hx.2.1 h (Sum.inl 1)))
      have h3 : looks (A false) β (fun _ => 1) (Sum.inl 1) x h = 1 / 5 - x := by
        change (A false).avg h (fun _ => 1 / 5 - x + β * 0) = _
        rw [Skill.avg_one (by rw [hh]; simp), mul_zero, add_zero]
      linarith
    have hmove : ∀ ω t H, H = hist (sees A) r ω t → own true H = [] → r H = (false, true) := by
        intro ω t H hH ho
        have h2 := hr.least H false
        have h3 : lookPrice (A false) β (fun _ => 1) (own false H) ≤ 1 / 5 := hcheap _ (by rw [hH, own_hist]; exact hsafe _ _)
        have h4 : 1 / 4 ≤ lookPrice (A true) β (fun _ => 1) [] := look_blind hM ha0 ha1
        have h5 : (r H).1 = false := by
          rcases h6 : (r H).1 with _ | _
          · rfl
          · rw [h6, ho] at h2; linarith
        refine Prod.ext h5 ?_
        rcases h6 : (r H).2 with _ | _
        · have h7 := hr.live H h6
          linarith
        · rfl
    have hstay : ∀ ω t, own true (hist (sees A) r ω t) = [] ∧ r (hist (sees A) r ω t) = (false, true) := fun ω t => by
      induction t with
      | zero => exact ⟨rfl, hmove ω 0 _ rfl rfl⟩
      | succ t ih =>
        have h2 : own true (hist (sees A) r ω (t + 1)) = [] := by
          rw [hist, ih.2, own_other (by decide), ih.1]
        exact ⟨h2, hmove ω _ _ rfl h2⟩
    have hloss : ∀ t, loss A (fun _ _ => 1) r t = 1 / 5 := fun t => by
      have h2 : ∀ ω, lost A (fun _ _ => 1) r ω t = 1 / 5 := fun ω => by rw [lost, (hstay ω t).2]; rfl
      rw [loss, integral_congr_ae (ae_of_all _ h2)]; simp
    have hfl : ∫ ω, floor A ω ∂prior A ≤ 1 / 5 - 1 / 5 * (1 / (2 * M)) := by
      rw [← hp0, ← hint, ← integral_const_mul]
      have h2 : (1 : ℝ) / 5 = ∫ _, (1 / 5 : ℝ) ∂prior A := by simp
      nth_rw 1 [h2]
      rw [← integral_sub (integrable_const _) ((hind 0).smul _).int]
      refine integral_mono (floor_nice (A := A)).int ((Nice.const _).sub ((hind 0).smul _)).int fun ω => ?_
      dsimp only
      by_cases h3 : ω true = 0
      · rw [Set.indicator_of_mem (show ω ∈ {ω : Bool → Fin 3 | ω true = 0} from h3)]; simpa using hfg ω h3
      · rw [Set.indicator_of_notMem (show ω ∉ {ω : Bool → Fin 3 | ω true = 0} from h3)]; simpa using hf5 ω
    rw [short, Finset.sum_congr rfl fun t _ => by rw [hloss t], Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    calc (M : ℝ) / 10 = ((M ^ 2 : ℕ) : ℝ) * (1 / 5 * (1 / (2 * M))) := by push_cast; field_simp; norm_num
      _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (Nat.cast_nonneg _)
  · set σ := patient A M with hσ
    have hpath : ∀ ω n, ∑ t ∈ Finset.range n, (lost A (fun _ _ => 1) σ ω t - floor A ω) ≤ (min (own true (hist (sees A) σ ω n)).length (cap M (ω true)) : ℕ) := fun ω n => by
      induction n with
      | zero => simp
      | succ n ih =>
        rw [Finset.sum_range_succ]
        have hown := own_hist (A := A) (σ := σ) (ω := ω) true n
        have hmono := own_mono (A := A) (σ := σ) (ω := ω) true (Nat.le_succ n)
        dsimp only at hmono
        set H := hist (sees A) σ ω n with hH
        set k := (own true H).length with hk
        have hmem : ω true ∈ (A true).at_ (own true H) := by rw [hown]; exact (pre_at (E := fun _ : Bool => Fin 3) (i := true) (A true) (ω true) _).2
        by_cases hc : k < cap M (ω true)
        · have hgo : σ H = (true, true) := by
            rw [hσ, patient, decide_eq_true ⟨ω true, hmem, Or.inl hc⟩]
          have h2 : (own true (hist (sees A) σ ω (n + 1))).length = k + 1 := by rw [hist, ← hH, hgo, own_try, List.length_cons]
          rw [h2, min_eq_left (by omega : k + 1 ≤ _)]
          rw [min_eq_left hc.le] at ih
          have h3 := (cost_mem (A := A) hbest' H (σ H) ω).2
          rw [lost, ← hH]; push_cast; linarith [hf0 ω]
        · push Not at hc
          have h2 : lost A (fun _ _ => 1) σ ω n - floor A ω ≤ 0 := by
            rw [lost, ← hH]
            by_cases he : ω true = 0
            · have hgo : σ H = (true, true) := by
                rw [hσ, patient, decide_eq_true ⟨ω true, hmem, Or.inr he⟩]
              rw [hgo]
              have hkM : M ≤ k := by rw [cap, he, ite_eq_right (by decide)] at hc; omega
              have h3 : cost A (fun _ _ => 1) H (true, true) ω = 0 := by
                change (if ω true = 0 ∧ M ≤ k then (0 : ℝ) else 1) = 0
                rw [ite_eq_left ⟨he, hkM⟩]
              rw [h3]; linarith [hf0 ω]
            · have hgo : σ H = (false, true) := by
                rw [hσ, patient, decide_eq_false]
                rw [← hk, hown]
                exact patient_step hM ha0 ha1 hc he
              rw [hgo]
              have h3 : cost A (fun _ _ => 1) H (false, true) ω = 1 / 5 := rfl
              rw [h3]; linarith [hfb ω he]
          rw [min_eq_right hc] at ih; rw [min_eq_right (hc.trans hmono)]; linarith
    have hln := fun t => lost_nice (A := A) (σ := σ) hbest' t
    have hfn := floor_nice (A := A)
    have hsum : short A (fun _ _ => 1) σ (M ^ 2) = ∫ ω, ∑ t ∈ Finset.range (M ^ 2), (lost A (fun _ _ => 1) σ ω t - floor A ω) ∂prior A := by
      rw [integral_finsetSum _ fun t _ => ((hln t).sub hfn).int, short]
      exact Finset.sum_congr rfl fun t _ => (integral_sub (hln t).int hfn.int).symm
    rw [hsum]
    set I0 := {ω : Bool → Fin 3 | ω true = 0}.indicator (1 : (Bool → Fin 3) → ℝ)
    set I1 := {ω : Bool → Fin 3 | ω true = 1}.indicator (1 : (Bool → Fin 3) → ℝ)
    calc _ ≤ ∫ ω, (1 + (M * I0 ω + M * I1 ω)) ∂prior A := by
          refine integral_mono (Nice.sum fun t _ => (hln t).sub hfn).int ((Nice.const 1).add (((hind 0).smul M).add ((hind 1).smul M))).int fun ω => (hpath ω _).trans ?_
          have h2 : ((min (own true (hist (sees A) σ ω (M ^ 2))).length (cap M (ω true)) : ℕ) : ℝ) ≤ cap M (ω true) := by exact_mod_cast min_le_right _ _
          refine h2.trans ?_
          have h3 : ∀ e : Fin 3, e = 0 ∨ e = 1 ∨ e = 2 := by decide
          simp only [I0, I1, Set.indicator_apply, Set.mem_ofPred_eq, Pi.one_apply]
          rcases h3 (ω true) with h | h | h <;> rw [h] <;> simp [cap] <;> linarith
      _ = 1 + (M * (1 / (2 * M)) + M * (1 / (2 * M))) := by
          rw [integral_add (integrable_const _) (((hind 0).smul M).add ((hind 1).smul M)).int, integral_add ((hind 0).smul M).int ((hind 1).smul M).int, integral_const_mul, integral_const_mul, hint 0, hint 1, hp0, hp1]
          simp
      _ = 2 := by field_simp; norm_num
end Stages

end Price
end Practice
end Bamdp

#print axioms Bamdp.Practice.Price.price_le
#print axioms Bamdp.Practice.Price.offer
#print axioms Bamdp.Practice.Price.due
#print axioms Bamdp.Practice.Price.kept_optimal
#print axioms Bamdp.Practice.Price.keptPrice_le_look
#print axioms Bamdp.Practice.Price.price_const
#print axioms Bamdp.Practice.Price.kept_const
#print axioms Bamdp.Practice.Price.kept_const_exp
#print axioms Bamdp.Practice.Price.look_const
#print axioms Bamdp.Practice.Price.record_saves
#print axioms Bamdp.Practice.Price.harmless_saves
#print axioms Bamdp.Practice.Price.rule_exists
#print axioms Bamdp.Practice.Price.one_look_unbounded
