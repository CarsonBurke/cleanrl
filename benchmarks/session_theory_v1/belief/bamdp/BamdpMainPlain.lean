import BamdpMain


/-!
# `main` without prices

`main` in `BamdpMain` is not about least price. It holds for any rule that is `Sane`: what it practises passes a one-practice test by the belief, and when it lives by a state, no plan it had to look at has hope left against that state.

* `main_any`: the bound of `main` for every such rule, for the plans `G` that it looked at.
* `plain_sane`, `plain_exists`, `main_plain`: **a rule without prices, discount or best stopping.** Practise, in any order, a skill for which some plan in `G` has a believed saving over `N` episodes, against the best state held, that exceeds its believed loss. If there is none, live by the best.
  With `G` = go on to the end, both are plain means under the belief.
* `main_sharp`: the bound without the waiting that `main` charges while the rule practises and after a skill is built.
* `never_less`: whatever plans and exceptions are picked, `main` charges about one extra building loss for each good skill.

What it does not say. That the order of practice does not matter: `main` cannot see it. In a small world computed exactly least price loses 3.25, in turn 3.47, least hopeful first 5.07.
Everything that `BamdpMain` does not cover is not covered here.

Written by the independent reader of `BamdpMain`.
-/

/-! Reader's file. `main` without prices: which rules have the bound of `BamdpMain.main`? -/
open MeasureTheory
open scoped BigOperators
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
namespace Bamdp
namespace Practice
namespace Main
open Finset Price CommonLaw Grain Shares Evidence WrongLaws

section Any
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}
  {Q P : Measure (∀ i, E i)}

/-- All that the proof of `main` uses of the rule. It practises only what passes `Worth` and is not done, in any order; and when it practises nothing, no plan of `G` has hope against what it lives by. -/
structure Sane (A : ∀ i, Skill (E i) O B) (best : I → List O → ℝ) (T : I → ℕ) (Q : Measure (∀ i, E i)) (N : ℕ) (a : ℝ) (G : I → Set (List O → Prop)) (r : List ((I × Bool) × O) → I × Bool) : Prop where
  practise : ∀ H, (r H).2 = true → Worth A best T Q N a (r H).1 H ∧ (own (r H).1 H).length < T (r H).1
  live : ∀ H, (r H).2 = false → best (r H).1 (own (r H).1 H) ≤ a ∧ ∀ j, ∀ go ∈ G j, ∫ ω in fit A H, on (A j) go (ω j) (T j) * max 0 (best (r H).1 (own (r H).1 H) - low A best T j ω) ∂Q ≤ Real.exp (T j / N) / N * ∫ ω in fit A H, spend (A j) go (T j) 0 (ω j) ∂Q

/-- **`main` for every such rule.** Same bound, same proof. -/
theorem main_any [IsFiniteMeasure Q] [IsProbabilityMeasure P] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a : ℝ} (hs : best s [] ≤ a) {N : ℕ} (hN : 0 < N) {G : I → Set (List O → Prop)} {r : List ((I × Bool) × O) → I × Bool} (hr : Sane A best T Q N a G r)
    {J : Finset I} (hJ : ∀ i ∉ J, ∀ᵐ ω ∂P, a ≤ low A best T i ω) {go : I → List O → Prop} (hgo : ∀ i, ∀ᵐ ω ∂P, ∀ t, Worth A best T Q N a i (hist (sees A) r ω t) → go i (own i (hist (sees A) r ω t)))
    (way : I → List O → Prop) (hway : ∀ j, way j ∈ G j) {c : I → List ((I × Bool) × O) → ℝ} (hc : ∀ j H, 0 ≤ c j H) {bad : I → Set (List ((I × Bool) × O))} (hb : ∀ j ∈ J, ∀ H ∉ bad j, Backs A best T P Q (way j) j H (c j H)) (n : ℕ) :
    behind A best P r n ≤ ∑ i, ∫ ω, spend (A i) (go i) (T i) 0 (ω i) ∂P + ∑ t ∈ range n, ∑ j ∈ J, (∫ ω, wait A T Q N a way c bad j (hist (sees A) r ω t) ∂P + a * ∫ ω, (1 - on (A j) (way j) (ω j) (T j)) ∂P) := by
  have : Nonempty I := ⟨s⟩
  have hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B := fun i => (hS i).mem
  have ha : 0 ≤ a := (hbest s []).1.trans hs
  have hsa : ∀ h, best s h ≤ a := fun h => by
    induction h with
    | nil => exact hs
    | cons o h ih => exact ((hS s).anti o h).trans ih
  set x : List ((I × Bool) × O) → ℝ := fun H => if (r H).2 = true then 0 else best (r H).1 (own (r H).1 H) with hx
  have hxa : ∀ H, 0 ≤ x H ∧ x H ≤ a := fun H => by
    simp only [hx]
    by_cases h : (r H).2 = true
    · rw [ite_eq_left h]; exact ⟨le_rfl, ha⟩
    · rw [ite_eq_right h]; exact ⟨(hbest _ _).1, (hr.live H (by simpa using h)).1⟩
  have cap : ∀ ω t i, (own i (hist (sees A) r ω t)).length ≤ T i := fun ω t => by
    induction t with
    | zero => exact fun i => Nat.zero_le _
    | succ t ih =>
      intro i
      rw [own_next]
      split_ifs with h2
      · rw [List.length_cons]
        have h4 := (hr.practise (hist (sees A) r ω t) (by rw [h2])).2
        rw [h2] at h4
        exact h4
      · exact ih i
  have at_own : ∀ ω t i, ω i ∈ (A i).at_ (own i (hist (sees A) r ω t)) := fun ω t i => by
    have h2 : ω ∈ {ω' | hist (sees A) r ω' t = hist (sees A) r ω t} := rfl
    rw [cell] at h2; exact h2 i (Set.mem_univ i)
  have still : ∀ H j, ∫ ω in fit A H, on (A j) (way j) (ω j) (T j) * max 0 (x H - low A best T j ω) ∂Q ≤ Real.exp (T j / N) / N * ∫ ω in fit A H, spend (A j) (way j) (T j) 0 (ω j) ∂Q := fun H j => by
    simp only [hx]
    by_cases h : (r H).2 = true
    · simp only [h, ite_true]
      have h1 : ∀ ω, max 0 (0 - low A best T j ω) = 0 := fun ω => max_eq_left (by linarith [(Grain.low_mem (hS j) (ω j)).1, show low A best T j ω = Grain.low (A j) (best j) (T j) (ω j) from rfl])
      simp only [h1, mul_zero, integral_zero]
      exact mul_nonneg (by positivity) (integral_nonneg fun ω => spend_nonneg _ _)
    · rw [ite_eq_right h]; exact (hr.live H (by simpa using h)).2 j _ (hway j)
  -- what practice loses, skill by skill
  set Z : (∀ i, E i) → ℕ → ℝ := fun ω t => if (r (hist (sees A) r ω t)).2 then lost A best r ω t else 0 with hZ
  have paid : ∀ ω t, ∑ s ∈ range t, Z ω s = ∑ i, ∑ k ∈ range (own i (hist (sees A) r ω t)).length, (A i).loss k (ω i) := fun ω t => by
    induction t with
    | zero => exact (sum_eq_zero fun i _ => rfl).symm
    | succ t ih =>
      rw [sum_range_succ, ih]
      have h2 : ∀ i, ∑ k ∈ range (own i (hist (sees A) r ω (t + 1))).length, (A i).loss k (ω i) = ∑ k ∈ range (own i (hist (sees A) r ω t)).length, (A i).loss k (ω i) + if i = (r (hist (sees A) r ω t)).1 then Z ω t else 0 := fun i => by
        rw [own_next]
        obtain ⟨j, d, hm⟩ : ∃ j d, r (hist (sees A) r ω t) = (j, d) := ⟨_, _, rfl⟩
        have hl : lost A best r ω t = cost A best (hist (sees A) r ω t) (j, d) ω := by rw [lost, hm]
        simp only [hZ, hl, cost, hm]
        by_cases hij : i = j
        · subst hij; cases d
          · simp
          · rw [ite_eq_left rfl, List.length_cons, sum_range_succ]; simp only [ite_true]
        · simp [hij, Ne.symm hij]
      rw [sum_congr rfl fun i _ => h2 i, sum_add_distrib, sum_ite_eq' univ, ite_eq_left (mem_univ _)]
  have paid_le : ∀ᵐ ω ∂P, ∑ t ∈ range n, Z ω t ≤ ∑ i, spend (A i) (go i) (T i) 0 (ω i) := by
    filter_upwards [ae_all_iff.2 hgo] with ω hω
    rw [paid]
    refine sum_le_sum fun i _ => ?_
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
            have h5 := (hr.practise (hist (sees A) r ω t) (by rw [h3])).1
            rw [h3] at h5
            exact hω i t h5
        · exact ih k hk
    rw [spend, ← range_eq_Ico]
    refine le_trans (sum_le_sum fun k hk => ?_) (sum_le_sum_of_subset_of_nonneg (range_mono (cap ω n i)) fun k _ _ => mul_nonneg ((A i).loss_nonneg k _) (on_mem _ _).1)
    rw [all_on fun l hl => h2 n l (by have := mem_range.1 hk; omega), mul_one]
  -- what is lost by not practising
  set D : I → (∀ i, E i) → ℕ → ℝ := fun j ω t => max 0 (x (hist (sees A) r ω t) - low A best T j ω) with hD
  have nD : ∀ j t, Nice (D j · t) := fun j t => by
    refine Price.hist_nice (A := A) (σ := r) (F := fun H ω => max 0 (x H - low A best T j ω)) (C := a) t (fun H => (low_nice hS (hxa H).1 j).1) fun H ω => ?_
    rw [abs_of_nonneg (le_max_left _ _)]
    exact max_le ha (by linarith [(Grain.low_mem (hS j) (ω j)).1, (hxa H).2, show low A best T j ω = Grain.low (A j) (best j) (T j) (ω j) from rfl])
  have D0 : ∀ j ω t, 0 ≤ D j ω t := fun j ω t => le_max_left _ _
  have each : ∀ᵐ ω ∂P, ∀ t, lost A best r ω t - floor A ω ≤ Z ω t + ∑ j ∈ J, D j ω t := by
    filter_upwards [ae_all_iff.2 fun i => Filter.eventually_imp_distrib_left.2 (hJ i)] with ω hω t
    have hsum : 0 ≤ ∑ j ∈ J, D j ω t := sum_nonneg fun j _ => D0 j ω t
    have hfl : 0 ≤ floor A ω := le_ciInf fun p => (A p.1).loss_nonneg _ _
    by_cases h2 : (r (hist (sees A) r ω t)).2 = true
    · simp only [hZ, h2, ite_true]; linarith
    · have h4 : lost A best r ω t = x (hist (sees A) r ω t) := by rw [hx]; dsimp only; rw [ite_eq_right h2, lost, cost, ite_eq_right h2]
      have h5 : lost A best r ω t - ∑ j ∈ J, D j ω t ≤ floor A ω := le_ciInf fun p => by
        rw [h4]
        have h9 : low A best T p.1 ω ≤ loses A p.1 p.2 ω := low_le (hS p.1) p.2 (ω p.1)
        by_cases hp : p.1 ∈ J
        · have h6 : D p.1 ω t ≤ ∑ j ∈ J, D j ω t := single_le_sum (f := fun j => D j ω t) (fun j _ => D0 j ω t) hp
          have h8 : x (hist (sees A) r ω t) - low A best T p.1 ω ≤ D p.1 ω t := le_max_right _ _
          linarith
        · linarith [hω p.1 hp, (hxa (hist (sees A) r ω t)).2]
      have h6 : Z ω t = 0 := by simp only [hZ]; rw [ite_eq_right h2]
      rw [h6]; linarith
  have nO : ∀ j, Nice fun ω : ∀ i, E i => 1 - on (A j) (way j) (ω j) (T j) := fun j => (Nice.const 1).sub ⟨(on_nice (S := A j) (go := way j) (T j)).1.comp (measurable_pi_apply j), (on_nice (S := A j) (go := way j) (T j)).2.imp fun _ h _ => h _⟩
  have waits : ∀ j ∈ J, ∀ t, ∫ ω, D j ω t ∂P ≤ ∫ ω, wait A T Q N a way c bad j (hist (sees A) r ω t) ∂P + a * ∫ ω, (1 - on (A j) (way j) (ω j) (T j)) ∂P := fun j hj t => by
    have nW := wait_nice (A := A) (Q := Q) hS ha N way hc bad r j t
    have key := over_two (A := A) (σ := r) (Q := P) (Q' := P) t ((nW.add ((nO j).smul a)).sub (nD j t)) (Nice.const 0) fun ω0 => ?_
    · rw [integral_sub (nW.add ((nO j).smul a)).int (nD j t).int, integral_add nW.int ((nO j).smul a).int, integral_const_mul, integral_zero, add_zero] at key; linarith
    rw [integral_zero, add_zero]
    set H := hist (sees A) r ω0 t with hH
    have hcell : ∀ ω ∈ fit A H, hist (sees A) r ω t = H := fun ω hω => by
      have : ω ∈ {ω | hist (sees A) r ω t = hist (sees A) r ω0 t} := by rw [cell]; exact hω
      exact this
    have hDa : ∀ ω, max 0 (x H - low A best T j ω) ≤ a := fun ω => max_le ha (by linarith [(Grain.low_mem (hS j) (ω j)).1, (hxa H).2, show low A best T j ω = Grain.low (A j) (best j) (T j) (ω j) from rfl])
    have nS := saved_nice (A := A) hS (hxa H).1 (way j) j
    -- what the plan sees through, and `a` for the rest
    refine le_trans (b := ∫ ω in fit A H, (wait A T Q N a way c bad j H - on (A j) (way j) (ω j) (T j) * max 0 (x H - low A best T j ω)) ∂P) ?_ ?_
    · rw [integral_sub (Nice.const _).int.integrableOn nS.int.integrableOn, setIntegral_const, smul_eq_mul, sub_nonneg]
      have hall : ∫ ω in fit A H, on (A j) (way j) (ω j) (T j) * max 0 (x H - low A best T j ω) ∂P ≤ P.real (fit A H) * a := by
        rw [← smul_eq_mul, ← setIntegral_const]
        exact integral_mono nS.int.integrableOn (Nice.const _).int.integrableOn fun ω => (mul_le_of_le_one_left (le_max_left _ _) (on_mem _ _).2).trans (hDa ω)
      unfold wait
      split_ifs with hbad
      · exact hall
      rw [mul_min_of_nonneg _ _ measureReal_nonneg]
      refine le_min hall ((backed hS (hxa H).1 (hb j hj H hbad)).trans ?_)
      rw [mul_comm _ (P.real _), mul_left_comm (Real.exp _ / _)]
      refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ (hc j H)) measureReal_nonneg
      rw [owed, ← mul_div_assoc]
      exact div_le_div_of_nonneg_right (still H j) measureReal_nonneg
    · refine setIntegral_mono_on ((Nice.const _).sub nS).int.integrableOn ((nW.add ((nO j).smul a)).sub (nD j t)).int.integrableOn (fit_meas H) fun ω hω => ?_
      simp only [hD]; rw [hcell ω hω]
      have h2 := on_mem (S := A j) (go := way j) (ω j) (T j)
      have h3 := mul_le_mul_of_nonneg_left (hDa ω) (sub_nonneg.2 h2.2)
      linarith
  have nE : ∀ i, Nice fun ω : ∀ i, E i => spend (A i) (go i) (T i) 0 (ω i) := fun i => ⟨(spend_nice _).1.comp (measurable_pi_apply i), (spend_nice (S := A i) (go := go i) (T := T i) 0).2.imp fun _ h _ => h _⟩
  have total : ∀ᵐ ω ∂P, ∑ t ∈ range n, (lost A best r ω t - floor A ω) ≤ ∑ i, spend (A i) (go i) (T i) 0 (ω i) + ∑ t ∈ range n, ∑ j ∈ J, D j ω t := by
    filter_upwards [each, paid_le] with ω h2 h3
    refine (sum_le_sum fun t _ => h2 t).trans ?_
    rw [sum_add_distrib]; exact add_le_add h3 le_rfl
  have nDs : ∀ t, Nice fun ω => ∑ j ∈ J, D j ω t := fun t => Nice.sum fun j _ => nD j t
  have h2 := integral_mono_ae (Nice.sum fun t _ => (lost_nice (A := A) hbest t).sub floor_nice).int ((Nice.sum fun i _ => nE i).add (Nice.sum fun t _ => nDs t)).int total
  rw [integral_finsetSum _ fun t _ => ((lost_nice (A := A) hbest t).sub floor_nice).int, integral_add (Nice.sum fun i _ => nE i).int (Nice.sum fun t _ => nDs t).int, integral_finsetSum _ fun i _ => (nE i).int, integral_finsetSum _ fun t _ => (nDs t).int] at h2
  refine h2.trans (add_le_add le_rfl (sum_le_sum fun t _ => ?_))
  rw [integral_finsetSum _ fun j _ => (nD j t).int]
  exact sum_le_sum fun j hj => waits j hj t


/-- `wait`, but nothing while the rule practises and nothing once skill `j` is built. -/
noncomputable def waitS (A : ∀ i, Skill (E i) O B) (T : I → ℕ) (Q : Measure (∀ i, E i)) (N : ℕ) (a : ℝ) (way : I → List O → Prop) (c : I → List ((I × Bool) × O) → ℝ) (bad : I → Set (List ((I × Bool) × O))) (r : List ((I × Bool) × O) → I × Bool) (j : I) (H : List ((I × Bool) × O)) : ℝ :=
  if (r H).2 = true ∨ T j ≤ (own j H).length then 0 else wait A T Q N a way c bad j H

lemma waitS_nice [IsFiniteMeasure Q] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {a : ℝ} (ha : 0 ≤ a) (N : ℕ) (way : I → List O → Prop) {c : I → List ((I × Bool) × O) → ℝ} (hc : ∀ j H, 0 ≤ c j H) (bad : I → Set (List ((I × Bool) × O))) (r : List ((I × Bool) × O) → I × Bool) (j : I) (t : ℕ) :
    Nice fun ω : ∀ i, E i => waitS A T Q N a way c bad r j (hist (sees A) r ω t) := by
  refine Price.hist_nice (A := A) (σ := r) (F := fun H _ => waitS A T Q N a way c bad r j H) (C := a) t (fun _ => measurable_const) fun H _ => ?_
  have h1 : 0 ≤ Real.exp (T j / N) / N * (c j H * owed A T Q (way j) j H) := mul_nonneg (by positivity) (mul_nonneg (hc j H) (owed_mem hS _ j H).1)
  unfold waitS wait
  split_ifs
  · rw [abs_zero]; exact ha
  · rw [abs_of_nonneg ha]
  · rw [abs_of_nonneg (le_min ha h1)]; exact min_le_left _ _

/-- **Sharper, same proof**: waiting is charged only in episodes that practise nothing, for good skills not yet built. -/
theorem main_sharp [IsFiniteMeasure Q] [IsProbabilityMeasure P] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a : ℝ} (hs : best s [] ≤ a) {N : ℕ} (hN : 0 < N) {G : I → Set (List O → Prop)} {r : List ((I × Bool) × O) → I × Bool} (hr : Sane A best T Q N a G r) (hle : ∀ H, (r H).2 = false → ∀ j, best (r H).1 (own (r H).1 H) ≤ best j (own j H))
    {J : Finset I} (hJ : ∀ i ∉ J, ∀ᵐ ω ∂P, a ≤ low A best T i ω) {go : I → List O → Prop} (hgo : ∀ i, ∀ᵐ ω ∂P, ∀ t, Worth A best T Q N a i (hist (sees A) r ω t) → go i (own i (hist (sees A) r ω t)))
    (way : I → List O → Prop) (hway : ∀ j, way j ∈ G j) {c : I → List ((I × Bool) × O) → ℝ} (hc : ∀ j H, 0 ≤ c j H) {bad : I → Set (List ((I × Bool) × O))} (hb : ∀ j ∈ J, ∀ H ∉ bad j, Backs A best T P Q (way j) j H (c j H)) (n : ℕ) :
    behind A best P r n ≤ ∑ i, ∫ ω, spend (A i) (go i) (T i) 0 (ω i) ∂P + ∑ t ∈ range n, ∑ j ∈ J, (∫ ω, waitS A T Q N a way c bad r j (hist (sees A) r ω t) ∂P + a * ∫ ω, (1 - on (A j) (way j) (ω j) (T j)) ∂P) := by
  have : Nonempty I := ⟨s⟩
  have hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B := fun i => (hS i).mem
  have ha : 0 ≤ a := (hbest s []).1.trans hs
  have hsa : ∀ h, best s h ≤ a := fun h => by
    induction h with
    | nil => exact hs
    | cons o h ih => exact ((hS s).anti o h).trans ih
  set x : List ((I × Bool) × O) → ℝ := fun H => if (r H).2 = true then 0 else best (r H).1 (own (r H).1 H) with hx
  have hxa : ∀ H, 0 ≤ x H ∧ x H ≤ a := fun H => by
    simp only [hx]
    by_cases h : (r H).2 = true
    · rw [ite_eq_left h]; exact ⟨le_rfl, ha⟩
    · rw [ite_eq_right h]; exact ⟨(hbest _ _).1, (hr.live H (by simpa using h)).1⟩
  have cap : ∀ ω t i, (own i (hist (sees A) r ω t)).length ≤ T i := fun ω t => by
    induction t with
    | zero => exact fun i => Nat.zero_le _
    | succ t ih =>
      intro i
      rw [own_next]
      split_ifs with h2
      · rw [List.length_cons]
        have h4 := (hr.practise (hist (sees A) r ω t) (by rw [h2])).2
        rw [h2] at h4
        exact h4
      · exact ih i
  have at_own : ∀ ω t i, ω i ∈ (A i).at_ (own i (hist (sees A) r ω t)) := fun ω t i => by
    have h2 : ω ∈ {ω' | hist (sees A) r ω' t = hist (sees A) r ω t} := rfl
    rw [cell] at h2; exact h2 i (Set.mem_univ i)
  have still : ∀ H j, ∫ ω in fit A H, on (A j) (way j) (ω j) (T j) * max 0 (x H - low A best T j ω) ∂Q ≤ Real.exp (T j / N) / N * ∫ ω in fit A H, spend (A j) (way j) (T j) 0 (ω j) ∂Q := fun H j => by
    simp only [hx]
    by_cases h : (r H).2 = true
    · simp only [h, ite_true]
      have h1 : ∀ ω, max 0 (0 - low A best T j ω) = 0 := fun ω => max_eq_left (by linarith [(Grain.low_mem (hS j) (ω j)).1, show low A best T j ω = Grain.low (A j) (best j) (T j) (ω j) from rfl])
      simp only [h1, mul_zero, integral_zero]
      exact mul_nonneg (by positivity) (integral_nonneg fun ω => spend_nonneg _ _)
    · rw [ite_eq_right h]; exact (hr.live H (by simpa using h)).2 j _ (hway j)
  -- what practice loses, skill by skill
  set Z : (∀ i, E i) → ℕ → ℝ := fun ω t => if (r (hist (sees A) r ω t)).2 then lost A best r ω t else 0 with hZ
  have paid : ∀ ω t, ∑ s ∈ range t, Z ω s = ∑ i, ∑ k ∈ range (own i (hist (sees A) r ω t)).length, (A i).loss k (ω i) := fun ω t => by
    induction t with
    | zero => exact (sum_eq_zero fun i _ => rfl).symm
    | succ t ih =>
      rw [sum_range_succ, ih]
      have h2 : ∀ i, ∑ k ∈ range (own i (hist (sees A) r ω (t + 1))).length, (A i).loss k (ω i) = ∑ k ∈ range (own i (hist (sees A) r ω t)).length, (A i).loss k (ω i) + if i = (r (hist (sees A) r ω t)).1 then Z ω t else 0 := fun i => by
        rw [own_next]
        obtain ⟨j, d, hm⟩ : ∃ j d, r (hist (sees A) r ω t) = (j, d) := ⟨_, _, rfl⟩
        have hl : lost A best r ω t = cost A best (hist (sees A) r ω t) (j, d) ω := by rw [lost, hm]
        simp only [hZ, hl, cost, hm]
        by_cases hij : i = j
        · subst hij; cases d
          · simp
          · rw [ite_eq_left rfl, List.length_cons, sum_range_succ]; simp only [ite_true]
        · simp [hij, Ne.symm hij]
      rw [sum_congr rfl fun i _ => h2 i, sum_add_distrib, sum_ite_eq' univ, ite_eq_left (mem_univ _)]
  have paid_le : ∀ᵐ ω ∂P, ∑ t ∈ range n, Z ω t ≤ ∑ i, spend (A i) (go i) (T i) 0 (ω i) := by
    filter_upwards [ae_all_iff.2 hgo] with ω hω
    rw [paid]
    refine sum_le_sum fun i _ => ?_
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
            have h5 := (hr.practise (hist (sees A) r ω t) (by rw [h3])).1
            rw [h3] at h5
            exact hω i t h5
        · exact ih k hk
    rw [spend, ← range_eq_Ico]
    refine le_trans (sum_le_sum fun k hk => ?_) (sum_le_sum_of_subset_of_nonneg (range_mono (cap ω n i)) fun k _ _ => mul_nonneg ((A i).loss_nonneg k _) (on_mem _ _).1)
    rw [all_on fun l hl => h2 n l (by have := mem_range.1 hk; omega), mul_one]
  -- what is lost by not practising
  set D : I → (∀ i, E i) → ℕ → ℝ := fun j ω t => max 0 (x (hist (sees A) r ω t) - low A best T j ω) with hD
  have nD : ∀ j t, Nice (D j · t) := fun j t => by
    refine Price.hist_nice (A := A) (σ := r) (F := fun H ω => max 0 (x H - low A best T j ω)) (C := a) t (fun H => (low_nice hS (hxa H).1 j).1) fun H ω => ?_
    rw [abs_of_nonneg (le_max_left _ _)]
    exact max_le ha (by linarith [(Grain.low_mem (hS j) (ω j)).1, (hxa H).2, show low A best T j ω = Grain.low (A j) (best j) (T j) (ω j) from rfl])
  have D0 : ∀ j ω t, 0 ≤ D j ω t := fun j ω t => le_max_left _ _
  have each : ∀ᵐ ω ∂P, ∀ t, lost A best r ω t - floor A ω ≤ Z ω t + ∑ j ∈ J, D j ω t := by
    filter_upwards [ae_all_iff.2 fun i => Filter.eventually_imp_distrib_left.2 (hJ i)] with ω hω t
    have hsum : 0 ≤ ∑ j ∈ J, D j ω t := sum_nonneg fun j _ => D0 j ω t
    have hfl : 0 ≤ floor A ω := le_ciInf fun p => (A p.1).loss_nonneg _ _
    by_cases h2 : (r (hist (sees A) r ω t)).2 = true
    · simp only [hZ, h2, ite_true]; linarith
    · have h4 : lost A best r ω t = x (hist (sees A) r ω t) := by rw [hx]; dsimp only; rw [ite_eq_right h2, lost, cost, ite_eq_right h2]
      have h5 : lost A best r ω t - ∑ j ∈ J, D j ω t ≤ floor A ω := le_ciInf fun p => by
        rw [h4]
        have h9 : low A best T p.1 ω ≤ loses A p.1 p.2 ω := low_le (hS p.1) p.2 (ω p.1)
        by_cases hp : p.1 ∈ J
        · have h6 : D p.1 ω t ≤ ∑ j ∈ J, D j ω t := single_le_sum (f := fun j => D j ω t) (fun j _ => D0 j ω t) hp
          have h8 : x (hist (sees A) r ω t) - low A best T p.1 ω ≤ D p.1 ω t := le_max_right _ _
          linarith
        · linarith [hω p.1 hp, (hxa (hist (sees A) r ω t)).2]
      have h6 : Z ω t = 0 := by simp only [hZ]; rw [ite_eq_right h2]
      rw [h6]; linarith
  have nO : ∀ j, Nice fun ω : ∀ i, E i => 1 - on (A j) (way j) (ω j) (T j) := fun j => (Nice.const 1).sub ⟨(on_nice (S := A j) (go := way j) (T j)).1.comp (measurable_pi_apply j), (on_nice (S := A j) (go := way j) (T j)).2.imp fun _ h _ => h _⟩
  have waits : ∀ j ∈ J, ∀ t, ∫ ω, D j ω t ∂P ≤ ∫ ω, waitS A T Q N a way c bad r j (hist (sees A) r ω t) ∂P + a * ∫ ω, (1 - on (A j) (way j) (ω j) (T j)) ∂P := fun j hj t => by
    have nW := waitS_nice (A := A) (Q := Q) hS ha N way hc bad r j t
    have key := over_two (A := A) (σ := r) (Q := P) (Q' := P) t ((nW.add ((nO j).smul a)).sub (nD j t)) (Nice.const 0) fun ω0 => ?_
    · rw [integral_sub (nW.add ((nO j).smul a)).int (nD j t).int, integral_add nW.int ((nO j).smul a).int, integral_const_mul, integral_zero, add_zero] at key; linarith
    rw [integral_zero, add_zero]
    set H := hist (sees A) r ω0 t with hH
    have hcell : ∀ ω ∈ fit A H, hist (sees A) r ω t = H := fun ω hω => by
      have : ω ∈ {ω | hist (sees A) r ω t = hist (sees A) r ω0 t} := by rw [cell]; exact hω
      exact this
    have hDa : ∀ ω, max 0 (x H - low A best T j ω) ≤ a := fun ω => max_le ha (by linarith [(Grain.low_mem (hS j) (ω j)).1, (hxa H).2, show low A best T j ω = Grain.low (A j) (best j) (T j) (ω j) from rfl])
    have nS := saved_nice (A := A) hS (hxa H).1 (way j) j
    -- what the plan sees through, and `a` for the rest
    refine le_trans (b := ∫ ω in fit A H, (waitS A T Q N a way c bad r j H - on (A j) (way j) (ω j) (T j) * max 0 (x H - low A best T j ω)) ∂P) ?_ ?_
    · rw [integral_sub (Nice.const _).int.integrableOn nS.int.integrableOn, setIntegral_const, smul_eq_mul, sub_nonneg]
      have hall : ∫ ω in fit A H, on (A j) (way j) (ω j) (T j) * max 0 (x H - low A best T j ω) ∂P ≤ P.real (fit A H) * a := by
        rw [← smul_eq_mul, ← setIntegral_const]
        exact integral_mono nS.int.integrableOn (Nice.const _).int.integrableOn fun ω => (mul_le_of_le_one_left (le_max_left _ _) (on_mem _ _).2).trans (hDa ω)
      unfold waitS
      by_cases hoff : (r H).2 = true ∨ T j ≤ (own j H).length
      · rw [ite_eq_left hoff, mul_zero]
        refine le_of_eq ((setIntegral_congr_fun (fit_meas H) (g := fun _ => (0 : ℝ)) fun ω hω => ?_).trans (by simp))
        have h1 : 0 ≤ low A best T j ω := (Grain.low_mem (hS j) (ω j)).1
        have h2 : x H ≤ low A best T j ω := by
          simp only [hx]
          by_cases h : (r H).2 = true
          · rw [ite_eq_left h]; exact h1
          · rw [ite_eq_right h]
            exact (hle H (by simpa using h) j).trans (Grain.low_eq (hS j) (hω j (Set.mem_univ j)) (hoff.resolve_left h)).le
        dsimp only; rw [max_eq_left (by linarith), mul_zero]
      rw [ite_eq_right hoff]
      unfold wait
      split_ifs with hbad
      · exact hall
      rw [mul_min_of_nonneg _ _ measureReal_nonneg]
      refine le_min hall ((backed hS (hxa H).1 (hb j hj H hbad)).trans ?_)
      rw [mul_comm _ (P.real _), mul_left_comm (Real.exp _ / _)]
      refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ (hc j H)) measureReal_nonneg
      rw [owed, ← mul_div_assoc]
      exact div_le_div_of_nonneg_right (still H j) measureReal_nonneg
    · refine setIntegral_mono_on ((Nice.const _).sub nS).int.integrableOn ((nW.add ((nO j).smul a)).sub (nD j t)).int.integrableOn (fit_meas H) fun ω hω => ?_
      simp only [hD]; rw [hcell ω hω]
      have h2 := on_mem (S := A j) (go := way j) (ω j) (T j)
      have h3 := mul_le_mul_of_nonneg_left (hDa ω) (sub_nonneg.2 h2.2)
      linarith
  have nE : ∀ i, Nice fun ω : ∀ i, E i => spend (A i) (go i) (T i) 0 (ω i) := fun i => ⟨(spend_nice _).1.comp (measurable_pi_apply i), (spend_nice (S := A i) (go := go i) (T := T i) 0).2.imp fun _ h _ => h _⟩
  have total : ∀ᵐ ω ∂P, ∑ t ∈ range n, (lost A best r ω t - floor A ω) ≤ ∑ i, spend (A i) (go i) (T i) 0 (ω i) + ∑ t ∈ range n, ∑ j ∈ J, D j ω t := by
    filter_upwards [each, paid_le] with ω h2 h3
    refine (sum_le_sum fun t _ => h2 t).trans ?_
    rw [sum_add_distrib]; exact add_le_add h3 le_rfl
  have nDs : ∀ t, Nice fun ω => ∑ j ∈ J, D j ω t := fun t => Nice.sum fun j _ => nD j t
  have h2 := integral_mono_ae (Nice.sum fun t _ => (lost_nice (A := A) hbest t).sub floor_nice).int ((Nice.sum fun i _ => nE i).add (Nice.sum fun t _ => nDs t)).int total
  rw [integral_finsetSum _ fun t _ => ((lost_nice (A := A) hbest t).sub floor_nice).int, integral_add (Nice.sum fun i _ => nE i).int (Nice.sum fun t _ => nDs t).int, integral_finsetSum _ fun i _ => (nE i).int, integral_finsetSum _ fun t _ => (nDs t).int] at h2
  refine h2.trans (add_le_add le_rfl (sum_le_sum fun t _ => ?_))
  rw [integral_finsetSum _ fun j _ => (nD j t).int]
  exact sum_le_sum fun j hj => waits j hj t


/-- Least price is such a rule, for all plans. -/
theorem keeps_sane [IsFiniteMeasure Q] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a : ℝ} (hs : best s [] ≤ a) {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A Q (N / (N + 1)) best) r) :
    Sane A best T Q N a (fun _ => Set.univ) r := by
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have hsa : ∀ h, best s h ≤ a := fun h => by
    induction h with
    | nil => exact hs
    | cons o h ih => exact ((hS s).anti o h).trans ih
  have hGm := news_mem (A := A) (Q := Q) h0 h1 hB (fun i => (hS i).mem)
  have hxa : ∀ H, news A Q (N / (N + 1)) best H (r H).1 ≤ a := fun H => (hr.least H s).trans ((hGm H s).2.trans (hsa _))
  refine ⟨fun H h => ⟨worth hB hS hN (hxa H) (hr.practise H h), ?_⟩, fun H h => ?_⟩
  · by_contra h3
    exact absurd (done_price ((hS _).under _ _) h0 h1 hB (not_lt.1 h3)) (not_le.2 (hr.practise H h))
  · rw [← hr.live H h]
    exact ⟨hxa H, fun j go _ => hope hB hS hN (hGm H _).1 (hr.least H j) go⟩

/-- **A plain rule.** `y H`: the least that a saved state loses. Practise, in any order, any skill for which some plan loses less by the belief than `N` times what it would save against `y`; if no plan of `G` does, live by `y`. No price, no discount, no best stopping. -/
structure Plain (A : ∀ i, Skill (E i) O B) (best : I → List O → ℝ) (T : I → ℕ) (Q : Measure (∀ i, E i)) (N : ℕ) (G : I → Set (List O → Prop)) (y : List ((I × Bool) × O) → ℝ) (r : List ((I × Bool) × O) → I × Bool) : Prop where
  least : ∀ H j, y H ≤ best j (own j H)
  practise : ∀ H, (r H).2 = true → ∃ go, ∫ ω in fit A H, spend (A (r H).1) go (T (r H).1) 0 (ω (r H).1) ∂Q < N * ∫ ω in fit A H, on (A (r H).1) go (ω (r H).1) (T (r H).1) * max 0 (y H - low A best T (r H).1 ω) ∂Q
  live : ∀ H, (r H).2 = false → best (r H).1 (own (r H).1 H) = y H ∧ ∀ j, ∀ go ∈ G j, N * ∫ ω in fit A H, on (A j) go (ω j) (T j) * max 0 (y H - low A best T j ω) ∂Q ≤ ∫ ω in fit A H, spend (A j) go (T j) 0 (ω j) ∂Q

theorem plain_sane [IsFiniteMeasure Q] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a : ℝ} (hs : best s [] ≤ a) {N : ℕ} (hN : 0 < N) {G : I → Set (List O → Prop)} {y : List ((I × Bool) × O) → ℝ} {r : List ((I × Bool) × O) → I × Bool} (hr : Plain A best T Q N G y r) :
    Sane A best T Q N a G r := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hsa : ∀ h, best s h ≤ a := fun h => by
    induction h with
    | nil => exact hs
    | cons o h ih => exact ((hS s).anti o h).trans ih
  have hya : ∀ H, y H ≤ a := fun H => (hr.least H s).trans (hsa _)
  refine ⟨fun H h => ?_, fun H h => ?_⟩
  · obtain ⟨go, hgo⟩ := hr.practise H h
    set j := (r H).1
    have at_own : ∀ ω ∈ fit A H, ω j ∈ (A j).at_ (own j H) := fun ω hω => hω j (Set.mem_univ j)
    have l0 : ∀ ω, 0 ≤ low A best T j ω := fun ω => (Grain.low_mem (hS j) (ω j)).1
    have hs0 : 0 ≤ ∫ ω in fit A H, spend (A j) go (T j) 0 (ω j) ∂Q := integral_nonneg fun ω => spend_nonneg _ _
    have hpos : 0 < ∫ ω in fit A H, on (A j) go (ω j) (T j) * max 0 (y H - low A best T j ω) ∂Q := (mul_pos_iff_of_pos_left hN').1 (hs0.trans_lt hgo)
    have hlen : (own j H).length < T j := by
      by_contra h3
      refine hpos.ne' ((setIntegral_congr_fun (fit_meas H) (g := fun _ => (0 : ℝ)) fun ω hω => ?_).trans (by simp))
      have h4 : best j (own j H) = low A best T j ω := Grain.low_eq (hS j) (at_own ω hω) (not_lt.1 h3)
      have := hr.least H j
      dsimp only; rw [max_eq_left (by linarith), mul_zero]
    have hy : 0 < y H := by
      by_contra h3
      refine hpos.ne' ((setIntegral_congr_fun (fit_meas H) (g := fun _ => (0 : ℝ)) fun ω hω => ?_).trans (by simp))
      dsimp only; rw [max_eq_left (by linarith [l0 ω]), mul_zero]
    have nL : Nice fun ω : ∀ i, E i => (A j).loss (own j H).length (ω j) := ⟨(loss_nice (S := A j) _).1.comp (measurable_pi_apply j), (loss_nice (S := A j) _).2.imp fun _ h _ => h _⟩
    have nS : Nice fun ω : ∀ i, E i => spend (A j) go (T j) 0 (ω j) := ⟨(spend_nice _).1.comp (measurable_pi_apply j), (spend_nice (S := A j) (go := go) (T := T j) 0).2.imp fun _ h _ => h _⟩
    have nM := low_nice (A := A) hS hy.le j
    -- the next practice is part of what the plan loses
    have h1 : ∫ ω in fit A H, (A j).loss (own j H).length (ω j) ∂Q ≤ ∫ ω in fit A H, spend (A j) go (T j) 0 (ω j) ∂Q := by
      by_cases hg : gone go (own j H) ∧ go (own j H)
      · refine setIntegral_mono_on nL.int.integrableOn nS.int.integrableOn (fit_meas H) fun ω hω => ?_
        have h5 : on (A j) go (ω j) ((own j H).length + 1) = 1 := by
          have := on_at (go := go) (at_own ω hω)
          rw [on, prod_range_succ, shown_at (at_own ω hω), ite_eq_left hg.2, mul_one]
          rwa [ite_eq_left hg.1] at this
        have := single_le_sum (f := fun k => (A j).loss k (ω j) * on (A j) go (ω j) (k + 1)) (fun k _ => mul_nonneg ((A j).loss_nonneg k _) (on_mem _ _).1) (mem_Ico.2 ⟨Nat.zero_le _, hlen⟩)
        rwa [h5, mul_one] at this
      · refine absurd ((setIntegral_congr_fun (fit_meas H) (g := fun _ => (0 : ℝ)) fun ω hω => ?_).trans (by simp)) hpos.ne'
        have h5 : on (A j) go (ω j) ((own j H).length + 1) = 0 := by
          have := on_at (go := go) (at_own ω hω)
          rw [on, prod_range_succ, shown_at (at_own ω hω)]
          rw [on] at this; rw [this]
          by_cases h6 : gone go (own j H)
          · rw [ite_eq_right fun h7 => hg ⟨h6, h7⟩, mul_zero]
          · rw [ite_eq_right h6, zero_mul]
        have h6 := le_antisymm ((on_anti (S := A j) (go := go) (ω j) (Nat.succ_le_of_lt hlen)).trans h5.le) (on_mem _ _).1
        dsimp only; rw [h6, zero_mul]
    have h2 : ∫ ω in fit A H, on (A j) go (ω j) (T j) * max 0 (y H - low A best T j ω) ∂Q ≤ ∫ ω in fit A H, max 0 (y H - low A best T j ω) ∂Q :=
      integral_mono (saved_nice (A := A) hS hy.le go j).int.integrableOn nM.int.integrableOn fun ω => mul_le_of_le_one_left (le_max_left _ _) (on_mem _ _).2
    have h3 : ∫ ω in fit A H, (A j).loss (own j H).length (ω j) ∂Q < N * ∫ ω in fit A H, max 0 (y H - low A best T j ω) ∂Q := h1.trans_lt (hgo.trans_le (mul_le_mul_of_nonneg_left h2 hN'.le))
    set gap := N * ∫ ω in fit A H, max 0 (y H - low A best T j ω) ∂Q - ∫ ω in fit A H, (A j).loss (own j H).length (ω j) ∂Q with hgap
    have hgap0 : 0 < gap := sub_pos.2 h3
    set q := Q.real (fit A H) with hq
    have hq0 : 0 ≤ q := measureReal_nonneg
    set ε := min (y H) (gap / (N * (q + 1))) with hε
    have hε0 : 0 < ε := lt_min hy (by positivity)
    have hεy : ε ≤ y H := min_le_left _ _
    have hεg : N * ε * q ≤ gap := by
      have h5 : ε * (N * (q + 1)) ≤ gap := (le_div_iff₀ (by positivity)).1 (min_le_right _ _)
      have : 0 ≤ N * ε := by positivity
      linarith
    refine ⟨⟨y H - ε, by linarith, by linarith [hya H], by linarith [hr.least H j], ?_⟩, hlen⟩
    have h6 : ∫ ω in fit A H, (N * max 0 (y H - low A best T j ω) - N * ε) ∂Q ≤ ∫ ω in fit A H, (y H - ε + N * max 0 (y H - ε - low A best T j ω)) ∂Q := by
      refine integral_mono ((nM.smul N).sub (Nice.const _)).int.integrableOn ((Nice.const (y H - ε)).add ((low_nice (A := A) hS (by linarith) j).smul N)).int.integrableOn fun ω => ?_
      have h7 : max 0 (y H - low A best T j ω) ≤ max 0 (y H - ε - low A best T j ω) + ε := max_le (by linarith [le_max_left 0 (y H - ε - low A best T j ω)]) (by linarith [le_max_right 0 (y H - ε - low A best T j ω)])
      have h8 := mul_le_mul_of_nonneg_left h7 hN'.le
      dsimp only; linarith
    rw [integral_sub (nM.smul N).int.integrableOn (Nice.const _).int.integrableOn, integral_const_mul, setIntegral_const, smul_eq_mul] at h6
    refine le_trans ?_ h6
    rw [← hq]; linarith
  · obtain ⟨h1, h2⟩ := hr.live H h
    rw [h1]
    refine ⟨hya H, fun j go hg => ?_⟩
    have h3 : 0 ≤ ∫ ω in fit A H, spend (A j) go (T j) 0 (ω j) ∂Q := integral_nonneg fun ω => spend_nonneg _ _
    have h4 : (1 : ℝ) ≤ Real.exp (T j / N) := Real.one_le_exp (by positivity)
    rw [div_mul_eq_mul_div, le_div_iff₀ hN', mul_comm]
    exact (h2 j go hg).trans (le_mul_of_one_le_left h3 h4)

/-- Such a rule exists for every belief and every nonempty choice of plans. -/
theorem plain_exists [Nonempty I] (N : ℕ) (G : I → Set (List O → Prop)) : ∃ y r, Plain A best T Q N G y r := by
  choose m hm using fun H : List ((I × Bool) × O) => Finite.exists_min fun i => best i (own i H)
  have h : ∀ H : List ((I × Bool) × O), ∃ d : I × Bool, (d.2 = true → ∃ go, ∫ ω in fit A H, spend (A d.1) go (T d.1) 0 (ω d.1) ∂Q < N * ∫ ω in fit A H, on (A d.1) go (ω d.1) (T d.1) * max 0 (best (m H) (own (m H) H) - low A best T d.1 ω) ∂Q) ∧
      (d.2 = false → best d.1 (own d.1 H) = best (m H) (own (m H) H) ∧ ∀ j, ∀ go ∈ G j, N * ∫ ω in fit A H, on (A j) go (ω j) (T j) * max 0 (best (m H) (own (m H) H) - low A best T j ω) ∂Q ≤ ∫ ω in fit A H, spend (A j) go (T j) 0 (ω j) ∂Q) := fun H => by
    by_cases h1 : ∃ j, ∃ go ∈ G j, ∫ ω in fit A H, spend (A j) go (T j) 0 (ω j) ∂Q < N * ∫ ω in fit A H, on (A j) go (ω j) (T j) * max 0 (best (m H) (own (m H) H) - low A best T j ω) ∂Q
    · obtain ⟨j, go, -, h2⟩ := h1
      exact ⟨(j, true), fun _ => ⟨go, h2⟩, fun h => absurd h (by simp)⟩
    · refine ⟨(m H, false), fun h => absurd h (by simp), fun _ => ⟨rfl, fun j go hg => not_lt.1 fun h2 => h1 ⟨j, go, hg, h2⟩⟩⟩
  choose r hr using h
  exact ⟨fun H => best (m H) (own (m H) H), r, hm, fun H => (hr H).1, fun H => (hr H).2⟩

/-- **The bound of `main` for the plain rule**, word for word. -/
theorem main_plain [IsFiniteMeasure Q] [IsProbabilityMeasure P] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a : ℝ} (hs : best s [] ≤ a) {N : ℕ} (hN : 0 < N) {G : I → Set (List O → Prop)} {y : List ((I × Bool) × O) → ℝ} {r : List ((I × Bool) × O) → I × Bool} (hr : Plain A best T Q N G y r)
    {J : Finset I} (hJ : ∀ i ∉ J, ∀ᵐ ω ∂P, a ≤ low A best T i ω) {go : I → List O → Prop} (hgo : ∀ i, ∀ᵐ ω ∂P, ∀ t, Worth A best T Q N a i (hist (sees A) r ω t) → go i (own i (hist (sees A) r ω t)))
    (way : I → List O → Prop) (hway : ∀ j, way j ∈ G j) {c : I → List ((I × Bool) × O) → ℝ} (hc : ∀ j H, 0 ≤ c j H) {bad : I → Set (List ((I × Bool) × O))} (hb : ∀ j ∈ J, ∀ H ∉ bad j, Backs A best T P Q (way j) j H (c j H)) (n : ℕ) :
    behind A best P r n ≤ ∑ i, ∫ ω, spend (A i) (go i) (T i) 0 (ω i) ∂P + ∑ t ∈ range n, ∑ j ∈ J, (∫ ω, wait A T Q N a way c bad j (hist (sees A) r ω t) ∂P + a * ∫ ω, (1 - on (A j) (way j) (ω j) (T j)) ∂P) :=
  main_any hB hS hs hN (plain_sane hS hs hN hr) hJ hgo way hway hc hb n

/-- `main` itself, from `main_any`. -/
example [IsFiniteMeasure Q] [IsProbabilityMeasure P] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a : ℝ} (hs : best s [] ≤ a) {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A Q (N / (N + 1)) best) r)
    {J : Finset I} (hJ : ∀ i ∉ J, ∀ᵐ ω ∂P, a ≤ low A best T i ω) {go : I → List O → Prop} (hgo : ∀ i, ∀ᵐ ω ∂P, ∀ t, Worth A best T Q N a i (hist (sees A) r ω t) → go i (own i (hist (sees A) r ω t)))
    (way : I → List O → Prop) {c : I → List ((I × Bool) × O) → ℝ} (hc : ∀ j H, 0 ≤ c j H) {bad : I → Set (List ((I × Bool) × O))} (hb : ∀ j ∈ J, ∀ H ∉ bad j, Backs A best T P Q (way j) j H (c j H)) (n : ℕ) :
    behind A best P r n ≤ ∑ i, ∫ ω, spend (A i) (go i) (T i) 0 (ω i) ∂P + ∑ t ∈ range n, ∑ j ∈ J, (∫ ω, wait A T Q N a way c bad j (hist (sees A) r ω t) ∂P + a * ∫ ω, (1 - on (A j) (way j) (ω j) (T j)) ∂P) :=
  main_any hB hS hs hN (keeps_sane hB hS hs hN hr) hJ hgo way (fun _ => Set.mem_univ _) hc hb n

/-- **What the bound cannot go below.** If skill `j` loses `l` or more in its `T j` practices, then in every episode the terms of `main` for `j` are at least `min a (exp (T / N) / N * l)`, whatever plan, factor and exceptions the reader picks: also after `j` is built and nothing is lost any more. -/
theorem never_less [IsFiniteMeasure Q] [IsProbabilityMeasure P] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {a : ℝ} (ha : 0 ≤ a) {N : ℕ} (hN : 0 < N) (r : List ((I × Bool) × O) → I × Bool) (way : I → List O → Prop) {c : I → List ((I × Bool) × O) → ℝ} (hc : ∀ j H, 0 ≤ c j H) {bad : I → Set (List ((I × Bool) × O))} {j : I}
    (hb : ∀ H ∉ bad j, Backs A best T P Q (way j) j H (c j H)) {l : ℝ} (hl0 : 0 ≤ l) (hl : ∀ e, l ≤ ∑ k ∈ range (T j), (A j).loss k e) (t : ℕ) :
    min a (Real.exp (T j / N) / N * l) ≤ ∫ ω, wait A T Q N a way c bad j (hist (sees A) r ω t) ∂P + a * ∫ ω, (1 - on (A j) (way j) (ω j) (T j)) ∂P := by
  set κ := Real.exp (T j / N) / N with hκ
  have hκ0 : 0 ≤ κ := by positivity
  set m := min a (κ * l) with hm
  have hm0 : 0 ≤ m := le_min ha (by positivity)
  have nO : Nice fun ω : ∀ i, E i => on (A j) (way j) (ω j) (T j) := ⟨(on_nice (S := A j) (go := way j) (T j)).1.comp (measurable_pi_apply j), (on_nice (S := A j) (go := way j) (T j)).2.imp fun _ h _ => h _⟩
  have nW := wait_nice (A := A) (Q := Q) hS ha N way hc bad r j t
  have nR := ((Nice.const (E := ∀ i, E i) 1).sub nO).smul a
  have key := over_two (A := A) (σ := r) (Q := P) (Q' := P) t ((nW.add nR).sub (Nice.const m)) (Nice.const 0) fun ω0 => ?_
  · rw [integral_sub (nW.add nR).int (Nice.const _).int, integral_add nW.int nR.int, integral_const_mul, integral_const, probReal_univ, one_smul, integral_zero, add_zero] at key; linarith
  rw [integral_zero, add_zero]
  set H := hist (sees A) r ω0 t with hH
  have hcell : ∀ ω ∈ fit A H, hist (sees A) r ω t = H := fun ω hω => by
    have : ω ∈ {ω | hist (sees A) r ω t = hist (sees A) r ω0 t} := by rw [cell]; exact hω
    exact this
  -- chance of running through, by any law
  have run : ∀ μ : Measure (∀ i, E i), IsFiniteMeasure μ → ∫ ω in fit A H, on (A j) (way j) (ω j) (T j) ∂μ = μ.real (fit A H ∩ met A best T (way j) j B) := fun μ _ => by
    have hset : MeasurableSet (met A best T (way j) j B) := (nO.1 (measurableSet_singleton 1)).inter (measurableSet_le ((shown_meas (S := A j) (best j) (T j)).comp (measurable_pi_apply j)) measurable_const)
    have h1 : ∀ ω : ∀ i, E i, on (A j) (way j) (ω j) (T j) = (met A best T (way j) j B).indicator (fun _ => (1 : ℝ)) ω := fun ω => by
      have h01 : on (A j) (way j) (ω j) (T j) = 0 ∨ on (A j) (way j) (ω j) (T j) = 1 := by rw [on, prod_ite_zero]; split_ifs <;> simp
      rcases h01 with h | h
      · rw [h, Set.indicator_of_notMem fun h2 => by rw [h2.1] at h; norm_num at h]
      · rw [h, Set.indicator_of_mem (show ω ∈ met A best T (way j) j B from ⟨h, (Grain.low_mem (hS j) (ω j)).2⟩)]
    simp only [h1]
    rw [setIntegral_indicator hset, setIntegral_const, smul_eq_mul, mul_one]
  have hrw : ∫ ω in fit A H, (wait A T Q N a way c bad j (hist (sees A) r ω t) + a * (1 - on (A j) (way j) (ω j) (T j)) - m) ∂P = ∫ ω in fit A H, ((wait A T Q N a way c bad j H + a - m) - a * on (A j) (way j) (ω j) (T j)) ∂P :=
    setIntegral_congr_fun (fit_meas H) fun ω hω => by rw [hcell ω hω]; ring
  rw [hrw, integral_sub (Nice.const _).int.integrableOn (nO.smul a).int.integrableOn, setIntegral_const, smul_eq_mul, integral_const_mul, run P inferInstance]
  set p := P.real (fit A H)
  set pr := P.real (fit A H ∩ met A best T (way j) j B)
  have hp : 0 ≤ p := measureReal_nonneg
  have hpr : 0 ≤ pr := measureReal_nonneg
  have hprp : pr ≤ p := measureReal_mono Set.inter_subset_left
  have hma : m ≤ a := min_le_left _ _
  have want : m * pr ≤ p * wait A T Q N a way c bad j H := by
    unfold wait
    split_ifs with hbad
    · nlinarith
    rw [mul_min_of_nonneg _ _ hp]
    refine le_min (by nlinarith) ?_
    have h1 := hb H hbad B
    have h2 : l * Q.real (fit A H ∩ met A best T (way j) j B) ≤ ∫ ω in fit A H, spend (A j) (way j) (T j) 0 (ω j) ∂Q := by
      rw [← run Q inferInstance, ← integral_const_mul]
      have nE : Nice fun ω : ∀ i, E i => spend (A j) (way j) (T j) 0 (ω j) := ⟨(spend_nice _).1.comp (measurable_pi_apply j), (spend_nice (S := A j) (go := way j) (T := T j) 0).2.imp fun _ h _ => h _⟩
      refine integral_mono (nO.smul l).int.integrableOn nE.int.integrableOn fun ω => ?_
      dsimp only
      rw [spend, ← range_eq_Ico]
      refine (mul_le_mul_of_nonneg_right (hl (ω j)) (on_mem _ _).1).trans ?_
      rw [sum_mul]
      exact sum_le_sum fun k hk => mul_le_mul_of_nonneg_left (on_anti _ (Nat.succ_le_of_lt (mem_range.1 hk))) ((A j).loss_nonneg _ _)
    have h3 : l * (Q.real (fit A H ∩ met A best T (way j) j B) / Q.real (fit A H)) ≤ owed A T Q (way j) j H := by
      rw [owed, ← mul_div_assoc]; exact div_le_div_of_nonneg_right h2 measureReal_nonneg
    have h4 : l * pr ≤ p * (c j H * owed A T Q (way j) j H) := by
      have h5 := mul_le_mul_of_nonneg_left h1 hl0
      have h6 := mul_le_mul_of_nonneg_left h3 (mul_nonneg hp (hc j H))
      refine h5.trans (le_trans (le_of_eq ?_) (h6.trans (le_of_eq ?_))) <;> ring
    calc m * pr ≤ κ * l * pr := mul_le_mul_of_nonneg_right (min_le_right _ _) hpr
      _ = κ * (l * pr) := by ring
      _ ≤ κ * (p * (c j H * owed A T Q (way j) j H)) := mul_le_mul_of_nonneg_left h4 hκ0
      _ = _ := by ring
  have h9 := mul_le_mul_of_nonneg_right hma (sub_nonneg.2 hprp)
  nlinarith

end Any
end Main
end Practice
end Bamdp
#print axioms Bamdp.Practice.Main.main_any
#print axioms Bamdp.Practice.Main.keeps_sane
#print axioms Bamdp.Practice.Main.plain_sane
#print axioms Bamdp.Practice.Main.plain_exists
#print axioms Bamdp.Practice.Main.main_plain
#print axioms Bamdp.Practice.Main.never_less
#print axioms Bamdp.Practice.Main.main_sharp
