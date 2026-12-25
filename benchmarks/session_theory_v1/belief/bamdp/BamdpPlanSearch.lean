import BamdpPlan
import BamdpTargetSharp

/-!
# The bonus search, and what known moves leave to learn

`quotient_search`: if the next bonus is (hope - return) / reach of the plan just found, the search ends after at most as many updates as there are different positive chances of a visit. It needs exact planning, a first plan that can reach the target, and
returns below the hope. (Dinkelbach 1967, from memory.)
`search_exists`: for all known moves and bounded pay a rule with the bound of `search_ratio` exists.
`nothing_to_learn`: with known moves and known mean pay one plan loses nothing in any world. HalfCheetah has known pay and unknown moves, the reverse of what `BamdpPlan` assumes.
`tax_needed`: for the rule of `learned_ratio` the factor in front of `N e` is real, about `3 (|J| - 1)` for small `e` (one example).
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Target

/-! Search by quotients (Dinkelbach): the next bonus is the price of the plan just found. -/
/-- `v σ`: return, `R σ`: chance of a visit, `h`: hope, above every return. Start from the price of some plan. After as many planning problems as there are different positive chances of a visit, plus one, the plan has the least price. -/
theorem quotient_search {Pl : Type*} [Fintype Pl] {v R : Pl → ℝ} {h : ℝ} (hv : ∀ σ, v σ < h) (hR : ∀ σ, 0 ≤ R σ) {s : ℕ → Pl} (h0 : 0 < R (s 0))
    (hs : ∀ n σ, v σ + R σ * ((h - v (s n)) / R (s n)) ≤ v (s (n + 1)) + R (s (n + 1)) * ((h - v (s n)) / R (s n))) :
    ∃ n ≤ ((Finset.univ.image R).filter (0 < ·)).card, 0 < R (s n) ∧ ∀ σ, 0 < R σ → (h - v (s n)) / R (s n) ≤ (h - v σ) / R σ := by
  set b := fun n => (h - v (s n)) / R (s n) with hb
  have pos : ∀ n, 0 < R (s n) := fun n => by
    induction n with
    | zero => exact h0
    | succ n ih =>
      have h1 := hs n (s n)
      rw [mul_div_cancel₀ _ ih.ne'] at h1
      have h2 := hv (s (n + 1))
      refine lt_of_le_of_ne (hR _) fun h3 => ?_
      rw [← h3, zero_mul] at h1; linarith
  have e : ∀ n, R (s n) * b n = h - v (s n) := fun n => mul_div_cancel₀ _ (pos n).ne'
  -- the bonus never rises, and if it stays it is the least price
  have dn : ∀ n, b (n + 1) ≤ b n := fun n => by
    have h1 := hs n (s n)
    change v (s n) + R (s n) * b n ≤ v (s (n + 1)) + R (s (n + 1)) * b n at h1
    rw [e] at h1
    exact (div_le_iff₀ (pos (n + 1))).2 (by linarith)
  have done : ∀ n, b (n + 1) = b n → ∀ σ, 0 < R σ → b n ≤ (h - v σ) / R σ := fun n hn σ hσ => by
    have h1 := hs n σ
    change v σ + R σ * b n ≤ v (s (n + 1)) + R (s (n + 1)) * b n at h1
    rw [← hn, e] at h1
    exact (le_div_iff₀ hσ).2 (by rw [← hn]; linarith)
  by_contra hcon
  push Not at hcon
  set S := (Finset.univ.image R).filter (0 < ·) with hS
  have lt : ∀ n ≤ S.card, b (n + 1) < b n := fun n hn => lt_of_le_of_ne (dn n) fun h => by
    obtain ⟨σ, h1, h2⟩ := hcon n hn (pos n)
    exact absurd (done n h σ h1) (not_le.2 h2)
  -- then the chance of a visit falls each time
  have fall : ∀ n < S.card, R (s (n + 2)) < R (s (n + 1)) := fun n hn => by
    have h1 := hs n (s (n + 2))
    have h2 := hs (n + 1) (s (n + 1))
    change v (s (n + 2)) + R (s (n + 2)) * b n ≤ v (s (n + 1)) + R (s (n + 1)) * b n at h1
    change v (s (n + 1)) + R (s (n + 1)) * b (n + 1) ≤ v (s (n + 2)) + R (s (n + 2)) * b (n + 1) at h2
    have h3 := lt n hn.le
    refine lt_of_le_of_ne (by nlinarith) fun h4 => ?_
    rw [h4] at h1 h2
    have h5 : v (s (n + 2)) = v (s (n + 1)) := le_antisymm (by linarith) (by linarith)
    have h6 : b (n + 2) = b (n + 1) := by simp only [hb]; rw [h4, h5]
    exact absurd h6 (lt (n + 1) hn).ne
  have anti : ∀ m n, m < n → n ≤ S.card → R (s (n + 1)) < R (s (m + 1)) := fun m n hmn => by
    induction n, hmn using Nat.le_induction with
    | base => intro h; exact fall m h
    | succ n _ ih => intro h; exact (fall n h).trans (ih (by omega))
  have inj : Set.InjOn (fun n => R (s (n + 1))) (Finset.range (S.card + 1)) := fun m hm n hn h => by
    have hm := Finset.mem_range.1 hm
    have hn := Finset.mem_range.1 hn
    rcases lt_trichotomy m n with h1 | h1 | h1
    · exact absurd h (anti m n h1 (by omega)).ne'
    · exact h1
    · exact absurd h (anti n m h1 (by omega)).ne
  have := Finset.card_le_card_of_injOn _ (fun n _ => by simp [hS, pos (n + 1)]) inj (t := S)
  simp at this

section Known
variable {Θ Y S A I : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype S] [Fintype A] [DecidableEq S] [DecidableEq A] [Nonempty A] [Fintype I]
  [MeasurableSpace S] [MeasurableSingletonClass S] {T : ℕ} {lik : Option (Fin T × S × A) → Kernel Θ Y} [∀ j, IsMarkovKernel (lik j)] {nxt : Y → S} {pay : Y → ℝ≥0∞} {B : ℝ≥0∞}

/-- Known moves and known mean pay: one plan loses nothing in any world. There is nothing to learn. -/
theorem nothing_to_learn (h : ∀ j θ θ', (lik j θ).map nxt = (lik j θ').map nxt) (hp : ∀ j θ θ', ∫⁻ y, pay y ∂lik j θ = ∫⁻ y, pay y ∂lik j θ') [Nonempty Θ] :
    ∃ σ, ∀ θ, (game lik nxt pay).cost σ θ = 0 := by
  have e : ∀ σ θ θ', ret lik nxt (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay σ θ = ret lik nxt (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay σ θ' := fun σ θ θ' => by
    rw [ret_eq, ret_eq]
    exact Finset.sum_congr rfl fun j _ => by rw [reach_congr lik nxt pay lik nxt pay (fun j => h j θ θ') σ j, hp j θ θ']
  obtain ⟨σ, hσ⟩ := Finite.exists_max fun σ => ret lik nxt (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay σ (Classical.arbitrary Θ)
  refine ⟨σ, fun θ => tsub_eq_zero_of_le (iSup_le fun σ' => ?_)⟩
  rw [e σ' θ (Classical.arbitrary Θ), e σ θ (Classical.arbitrary Θ)]; exact hσ σ'

/-- For all known moves and bounded pay a rule with the bound of `search_ratio` exists. -/
theorem search_exists (h : ∀ j θ θ', (lik j θ).map nxt = (lik j θ').map nxt) (hB : B ≠ ∞) (hpay : ∀ y, pay y ≤ B) (μ : Measure Θ) [IsProbabilityMeasure μ] :
    ∃ (p : Hist (Option (Fin T × S × A)) Y → Option (Fin T × S × A) → ℝ≥0∞) (s : Hist (Option (Fin T × S × A)) Y → Option (Fin T × S × A) → Fin T → Unit → S → A), (∀ H, ∑ i, p H i = 1) ∧
    ∀ (w : Hist (Option (Fin T × S × A)) Y → I → ℝ≥0∞) (t : Hist (Option (Fin T × S × A)) Y → I → Fin T → Unit → S → A) (_ : ∀ H, ∑ i, w H i = 1) (N : ℕ),
    ∫⁻ θ, (game lik nxt pay).loss p s N [] θ ∂μ ≤ ((1 + T * Fintype.card S * Fintype.card A) * (1 + T * Fintype.card S) : ℕ) * ∫⁻ θ, (game lik nxt pay).loss w t N [] θ ∂μ := by
  obtain ⟨θ₀⟩ : Nonempty Θ := by
    by_contra hne; rw [not_nonempty_iff] at hne; exact IsProbabilityMeasure.ne_zero μ (Measure.eq_zero_of_isEmpty μ)
  have hR : ∀ σ j θ, (game lik nxt pay).reach σ j θ = (game lik nxt pay).reach σ j θ₀ := fun σ j θ => known_moves lik nxt pay h θ₀ σ j θ
  choose s hs using fun H j => exists_found (μ := μ) (R := fun σ j => (game lik nxt pay).reach σ j θ₀) hR hB hpay le_rfl H j
  obtain ⟨p, hp, -, hp1⟩ := search_draw (μ := μ) hR hB hpay s
  refine ⟨p, s, hp, fun w t hw N => ?_⟩
  simpa using search_ratio (μ := μ) hR hB hpay one_ne_zero ENNReal.one_ne_top hs hp hp1 (t := t) hw N
end Known

/-! The factor `|J|` in front of `N e` is real for the rule of `learned_ratio`. -/
section Tax
variable {k : ℕ} {e : ℝ≥0}
/-- One world, `k + 1` behaviours. Behaviour 0 loses nothing, the others 1. Each shows its own target, and nothing is unknown. -/
noncomputable def plainWorld (k : ℕ) : World Unit (Fin (k + 1)) Unit (Fin (k + 1)) := ⟨fun _ => Kernel.const _ (Measure.dirac ()), fun _ => inferInstance, fun a => .ask a fun _ => .stop,
  fun a _ => if a = 0 then 0 else 1, fun _ => measurable_const⟩

noncomputable def raised (e : ℝ≥0) (j : Fin (k + 1)) : ℝ≥0 := if j = 0 then 3 * e else 1 + e
noncomputable def odds' (k : ℕ) (e : ℝ≥0) (j : Fin (k + 1)) : ℝ≥0 := (if j = 0 then 1 + e else 3 * e) / (1 + e + 3 * e * k)

lemma pw_visit (a j : Fin (k + 1)) (u) : j ∈ ((plainWorld k).tree a).visit u ↔ j = a := by simp [plainWorld, Tree.visit]

theorem tax_needed (he : 0 < e) (μ : Measure Unit) [IsProbabilityMeasure μ] :
    let G := plainWorld k; let m := fun j : Fin (k + 1) => ((raised e j : ℝ≥0) : ℝ≥0∞); let p := fun j : Fin (k + 1) => ((odds' k e j : ℝ≥0) : ℝ≥0∞)
    -- what `learned_ratio` asks, with `c = 1`, `r = 1`, the plan `j` for target `j`, always
    (∀ H j, IsProbabilityMeasure (G.belief μ H) → expect G μ H (G.cost j) + e ≤ m j) ∧ (∀ H j, IsProbabilityMeasure (G.belief μ H) → m j ≤ expect G μ H (G.cost j) + 3 * e) ∧
    (∀ H σ j, expect G μ H (price (taxed G e) j j) ≤ 1 * expect G μ H (price (taxed G e) σ j)) ∧ Clock G Finset.univ ∧ (∀ σ, (span G σ).card ≤ 1) ∧ ∑ i, p i = 1 ∧
    (∀ j, ∑ i, p i * m i ≤ Fintype.card (Fin (k + 1)) * (p j * m j)) ∧
    -- the rule loses `3 k N e / (1 + e + 3 k e)`, behaviour 0 nothing
    ∀ N : ℕ, ∫⁻ θ, G.loss (fun _ => p) (fun _ j => j) N [] θ ∂μ = N * (3 * k * e / (1 + e + 3 * e * k) : ℝ≥0) ∧ ∫⁻ θ, plain G (fun _ => 0) N [] θ ∂μ = 0 := by
  intro G m p
  have hD : (1 + e + 3 * e * k : ℝ≥0) ≠ 0 := by positivity
  have ex : ∀ H j, IsProbabilityMeasure (G.belief μ H) → expect G μ H (G.cost j) = if j = 0 then 0 else 1 := fun H j hP => by
    change ∫⁻ _, (if j = 0 then 0 else 1 : ℝ≥0∞) ∂G.belief μ H = _; rw [lintegral_const, measure_univ, mul_one]
  have sp : ∑ i, odds' k e i = 1 := by
    rw [Fin.sum_univ_succ]
    simp only [odds', if_true, Fin.succ_ne_zero, if_false, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
    try ring
  have pm : ∀ j, odds' k e j * raised e j = 3 * e * (1 + e) / (1 + e + 3 * e * k) := fun j => by
    unfold odds' raised; split_ifs <;> ring
  have ls : ∑ i, odds' k e i * (if i = 0 then 0 else 1) = 3 * k * e / (1 + e + 3 * e * k) := by
    rw [Fin.sum_univ_succ]
    simp only [odds', if_true, mul_zero, zero_add, Fin.succ_ne_zero, if_false, mul_one, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  refine ⟨fun H j hP => ?_, fun H j hP => ?_, fun H σ j => ?_, fun σ u => ?_, fun σ => ?_, ?_, fun j => ?_, fun N => ⟨?_, ?_⟩⟩
  · rw [ex H j hP]; simp only [m, raised]; split_ifs
    · rw [zero_add]; push_cast; exact le_mul_of_one_le_left zero_le (by norm_num)
    · push_cast; exact le_rfl
  · rw [ex H j hP]; simp only [m, raised]; split_ifs
    · rw [zero_add]; push_cast; exact le_rfl
    · push_cast; exact add_le_add le_rfl (le_mul_of_one_le_left zero_le (by norm_num))
  · rw [one_mul]
    refine lintegral_mono fun θ => ?_
    by_cases h : j = σ
    · rw [h]
    · have hr : G.reach σ j θ = 0 := by simp [G, World.reach, pw_visit, h]
      have : price (taxed G e) σ j θ = ∞ := by
        change (G.cost σ θ + e) / G.reach σ j θ = ∞
        rw [hr, ENNReal.div_zero]; simp [he.ne']
      rw [this]; exact le_top
  · simp [G, plainWorld, Tree.visit]
  · have : span G σ ⊆ {σ} := fun j hj => by
      obtain ⟨u, hu⟩ := by simpa only [span, Finset.mem_filter, Finset.mem_univ, true_and] using hj
      rw [pw_visit] at hu; simp [hu]
    exact (Finset.card_le_card this).trans (by simp)
  · simp only [p]; exact_mod_cast sp
  · refine le_of_eq ?_
    have : ∑ i, odds' k e i * raised e i = Fintype.card (Fin (k + 1)) * (odds' k e j * raised e j) := by
      simp only [pm, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    simp only [p, m]; exact_mod_cast this
  · have : ∀ n H θ, G.loss (fun _ => p) (fun _ j => j) n H θ = n * (3 * k * e / (1 + e + 3 * e * k) : ℝ≥0) := fun n => by
      induction n with
      | zero => intro H θ; simp [World.loss, World.total]
      | succ n ih =>
        intro H θ
        simp only [World.loss, World.total] at ih ⊢
        simp only [ih, lintegral_const, measure_univ, mul_one, mul_add, Finset.sum_add_distrib]
        rw [← Finset.sum_mul, show ∑ i, p i = 1 by simp only [p]; exact_mod_cast sp, one_mul]
        have h2 : ∑ i, p i * G.cost i θ = ((3 * k * e / (1 + e + 3 * e * k) : ℝ≥0) : ℝ≥0∞) := by
          rw [← ls]; simp only [p, G, plainWorld]; push_cast; exact Finset.sum_congr rfl fun i _ => by split_ifs <;> simp
        rw [h2]; push_cast; ring
    simp only [this]; rw [lintegral_const, measure_univ, mul_one]
  · have : ∀ n H θ, plain G (fun _ => 0) n H θ = 0 := fun n => by
      induction n with
      | zero => intro H θ; simp [plain, World.loss, World.total]
      | succ n ih => intro H θ; rw [plain_succ]; simp only [ih, lintegral_zero, add_zero]; simp [G, plainWorld]
    simp [this]
end Tax
end Target
end Bamdp
#print axioms Bamdp.Target.quotient_search
#print axioms Bamdp.Target.nothing_to_learn
#print axioms Bamdp.Target.search_exists
#print axioms Bamdp.Target.tax_needed
