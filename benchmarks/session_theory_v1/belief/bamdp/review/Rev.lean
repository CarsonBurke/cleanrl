import BamdpPractice
open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
namespace Bamdp.Practice.Rev

/-! 1. the price is the infimum of the ratio for every history of positive chance; at null histories it is `B`. -/
section Price
variable {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] {B : ℝ} {A : Skill E O B} [MeasurableSingletonClass O] [Countable O] {β : ℝ}

lemma avg_nonneg {f : E → ℝ} (hf : ∀ e, 0 ≤ f e) (h : List O) : 0 ≤ A.avg h f :=
  mul_nonneg (inv_nonneg.2 measureReal_nonneg) (integral_nonneg hf)

lemma avg_one {h : List O} (hh : A.law.real (A.at_ h) ≠ 0) (c : ℝ) : A.avg h (fun _ => c) = c := by
  rw [Skill.avg, setIntegral_const, smul_eq_mul, inv_mul_cancel_left₀ hh]

lemma time_nonneg (h0 : 0 ≤ β) (S : ℕ → List O → Prop) : ∀ n h, 0 ≤ Skill.stretch A β (fun _ _ => 1) S n h
  | 0, _ => le_rfl
  | n + 1, h => avg_nonneg (fun e => by
      have := time_nonneg h0 S n (A.out h.length e :: h)
      split_ifs <;> positivity) h

lemma time_ge (h0 : 0 ≤ β) (S : ℕ → List O → Prop) (n : ℕ) {h : List O} (hh : A.law.real (A.at_ h) ≠ 0) :
    1 ≤ Skill.stretch A β (fun _ _ => 1) S (n + 1) h := by
  have h2 := Skill.stretch_nice (A := A) (S := S) (f := fun _ _ => 1) h0 zero_le_one (fun _ => measurable_const) (fun _ _ => by simp) n h
  have h3 := Skill.avg_le (A := A) (Nice.const 1) h2 le_rfl (fun e => by
    have := time_nonneg (A := A) h0 S n (A.out h.length e :: h)
    have : 0 ≤ β * (if S n (A.out h.length e :: h) then Skill.stretch A β (fun _ _ => 1) S n (A.out h.length e :: h) else 0) := by
      split_ifs <;> positivity
    simpa using this) h
  rw [avg_one hh, add_zero] at h3; exact h3

theorem price_isGLB (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {h : List O} (hh : A.law.real (A.at_ h) ≠ 0) :
    IsGLB {q | ∃ S n, q = Skill.stretch A β A.loss S (n + 1) h / Skill.stretch A β (fun _ _ => 1) S (n + 1) h} (A.price β h) := by
  constructor
  · rintro _ ⟨S, n, rfl⟩
    rw [le_div_iff₀ (zero_lt_one.trans_le (time_ge h0 S n hh))]
    exact Skill.price_mul_le h0 h1 hB S (n + 1) h
  · intro c hc
    by_contra h2
    rw [not_le] at h2
    have hcB : c ≤ B := by
      refine (hc ⟨fun _ _ => False, 0, rfl⟩).trans ?_
      rw [div_le_iff₀ (zero_lt_one.trans_le (time_ge h0 _ 0 hh))]
      have h3 : Skill.stretch A β (fun _ _ => 1) (fun _ _ => False) (0 + 1) h = 1 := by
        simp [Skill.stretch, avg_one hh]
      rw [h3, mul_one]
      have h4 := Skill.avg_le (A := A) (f := fun e => A.loss h.length e) (g := fun _ => B)
        ⟨A.loss_meas _, B, fun e => by rw [abs_of_nonneg (A.loss_nonneg _ e)]; exact A.loss_le _ e⟩ (Nice.const B) le_rfl (fun e => by simpa using A.loss_le _ e) h
      rw [avg_one hh, add_zero] at h4
      simpa [Skill.stretch] using h4
    obtain ⟨S, n, h3⟩ := Skill.price_tight h0 h1 hB h2 hcB
    have h4 := hc ⟨S, n, rfl⟩
    rw [le_div_iff₀ (zero_lt_one.trans_le (time_ge h0 S n hh))] at h4
    linarith

theorem price_null (hB : 0 ≤ B) {h : List O} (hh : A.law.real (A.at_ h) = 0) : A.price β h = B := by
  have h2 : ∀ x n, A.least β n x h = 0 := by
    intro x n; cases n with
    | zero => rfl
    | succ n => rw [Skill.least, Skill.next, Skill.avg, hh]; simp
  have h3 : {x | 0 ≤ x ∧ x ≤ B ∧ A.debt β x h = 0} = Set.Icc 0 B := by
    ext x; simp [Skill.debt, h2]
  rw [Skill.price, h3, csSup_Icc hB]
end Price

/-! 2. three independent stochastic skills, monotone, positive unavoidable shortfall: all hypotheses of `practice_const` hold together. -/
noncomputable def maybe : Skill Bool Bool 1 where
  law := (2⁻¹ : ℝ≥0∞) • Measure.dirac true + (2⁻¹ : ℝ≥0∞) • Measure.dirac false
  prob := ⟨by simp [ENNReal.inv_two_add_inv_two]⟩
  out _ e := e
  loss k e := if k = 0 then 1 else if e then 0 else 1
  out_meas _ := measurable_id
  loss_meas _ := measurable_of_countable _
  loss_nonneg k e := by split_ifs <;> norm_num
  loss_le k e := by split_ifs <;> norm_num

theorem maybe_mono (k : ℕ) (e : Bool) : maybe.loss (k + 1) e ≤ maybe.loss k e := by
  simp only [maybe]; split_ifs <;> first | (exfalso; omega) | norm_num

theorem maybe_random : maybe.law.real {true} = 1 / 2 ∧ maybe.law.real {false} = 1 / 2 := by
  constructor <;> simp [maybe, Measure.real]

noncomputable abbrev Three : Fin 3 → Skill Bool Bool 1 := fun _ => maybe

theorem three_floor : ∫ ω, floor Three ω ∂prior Three ≤ 1 / 2 := by
  have h2 : ∀ ω : Fin 3 → Bool, floor Three ω ≤ if ω 0 then 0 else 1 := fun ω => by
    simpa [loses, maybe] using floor_le (A := Three) ω 0 1
  have h3 : ∫ ω : Fin 3 → Bool, (if ω 0 then (0:ℝ) else 1) ∂prior Three = 1 / 2 := by
    rw [mean_one Three 0 (f := fun e => if e then (0:ℝ) else 1) ⟨measurable_of_countable _, 1, fun e => by cases e <;> simp⟩]
    have hi : ∀ m : Measure Bool, IsFiniteMeasure m → Integrable (fun e : Bool => if e then (0:ℝ) else 1) m := fun m _ => Integrable.of_finite
    change ∫ e, _ ∂((2⁻¹ : ℝ≥0∞) • Measure.dirac true + (2⁻¹ : ℝ≥0∞) • Measure.dirac false) = _
    rw [integral_add_measure (hi _ (Measure.smul_finite _ (by simp))) (hi _ (Measure.smul_finite _ (by simp))), integral_smul_measure, integral_smul_measure, integral_dirac, integral_dirac]
    simp
  rw [← h3]
  exact integral_mono (floor_nice (A := Three)).int Integrable.of_finite h2

/-- Every agent has shortfall at least 1/2, and the theorem applies with a rule that exists. -/
theorem nontrivial_instance (N : ℕ) (hN : 0 < N) : ∃ r, Cheapest Three (N / (N + 1)) r ∧ ∀ σ, 1 / 2 ≤ shortfall Three σ N ∧
    shortfall Three r N ≤ (1 + (1 + 1 / (N : ℝ)) ^ (N - 1)) * shortfall Three σ N := by
  obtain ⟨r, hr⟩ := cheapest_exists Three ((N : ℝ) / (N + 1))
  refine ⟨r, hr, fun σ => ⟨?_, practice_const zero_le_one (fun _ => maybe_mono) hN hr σ⟩⟩
  have h1 : lossAt Three σ 0 = 1 := by simp [lossAt, paid, hist, tries, loses, maybe]
  have h2 : ∀ t ∈ Finset.range N, 0 ≤ lossAt Three σ t - ∫ ω, floor Three ω ∂prior Three := fun t _ => sub_nonneg.2 (floor_le_lossAt σ t)
  refine le_trans ?_ (Finset.single_le_sum h2 (Finset.mem_range.2 hN))
  rw [h1]; linarith [three_floor]

/-! 3. For every `N`: a skill free after `N` practices against one that always loses `1 - β^N`. The least-price rule may practise the first for the whole life:
pay 0 (loss `N`), while the other earns `β^N N ≥ N/e`. Ratio of losses `1 / (1 - β^N)`: 2 at `N = 1`, where the bound is 2, and `e/(e-1)` in the limit. -/
noncomputable def flat (s : ℝ) (h0 : 0 ≤ s) (h1 : s ≤ 1) : Skill Unit Unit 1 where
  law := Measure.dirac ()
  prob := inferInstance
  out _ _ := ()
  loss _ _ := s
  out_meas _ := measurable_const
  loss_meas _ := measurable_const
  loss_nonneg _ _ := h0
  loss_le _ _ := h1

lemma flat_price {s : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1) (β : ℝ) (h : List Unit) : s ≤ (flat s hs0 hs1).price β h := by
  have key : ∀ n h, (flat s hs0 hs1).least β n s h = 0 := by
    intro n; induction n with
    | zero => intro h; rfl
    | succ n ih =>
      intro h; rw [Skill.least, Skill.next]
      have : (fun e => (flat s hs0 hs1).loss h.length e - s + β * (flat s hs0 hs1).least β n s ((flat s hs0 hs1).out h.length e :: h)) = fun _ => 0 := by
        funext e; rw [ih]; simp [flat]
      rw [this]; simp [Skill.avg]
  refine le_csSup ⟨1, fun _ hx => hx.2.1⟩ ⟨hs0, hs1, ?_⟩
  rw [Skill.debt]; simp only [key]; exact ciInf_const

lemma invest_price {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1) (M : ℕ) (h : List Unit) : (investment M).price β h ≤ 1 - β ^ M := by
  have hb : 0 < 1 - β := by linarith
  have hp := (Skill.price_mem (A := investment M) h0 h1 zero_le_one h).1
  have h2 : ∀ n, (investment M).price β h * ∑ t ∈ Finset.range (M + n), β ^ t ≤ ∑ t ∈ Finset.range M, β ^ t := by
    intro n
    have h3 := Skill.price_mul_le (A := investment M) h0 h1 zero_le_one (fun _ _ => True) (M + n) h
    rw [investment_stretch, investment_stretch, Finset.sum_range_add (fun t => β ^ t * (investment M).loss _ _)] at h3
    have h4 : ∑ t ∈ Finset.range n, β ^ (M + t) * (investment M).loss (h.length + (M + t)) () = 0 :=
      Finset.sum_eq_zero fun t _ => by simp only [investment]; rw [if_neg (by omega), mul_zero]
    rw [h4, add_zero] at h3
    refine (le_of_eq (by simp)).trans (h3.trans (Finset.sum_le_sum fun t _ => ?_))
    exact mul_le_of_le_one_right (pow_nonneg h0 t) ((investment M).loss_le _ _)
  have h3 : Tendsto (fun n => (investment M).price β h * ∑ t ∈ Finset.range (M + n), β ^ t) atTop (𝓝 ((investment M).price β h * (1 - β)⁻¹)) := by
    refine Tendsto.const_mul _ ?_
    have := (hasSum_geometric_of_lt_one h0 h1).tendsto_sum_nat
    simpa only [add_comm M] using (tendsto_add_atTop_iff_nat M).2 this
  have h4 := le_of_tendsto' h3 h2
  rw [geom_sum_eq h1.ne, ← div_eq_mul_inv, ← neg_div_neg_eq (β ^ M - 1), neg_sub, neg_sub, div_le_div_iff_of_pos_right hb] at h4
  exact h4

theorem no_pay (N : ℕ) (hN : 0 < N) : ∃ A : Bool → Skill Unit Unit 1, (∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e) ∧
    ∃ r, Cheapest A (N / (N + 1)) r ∧ (∀ t < N, lossAt A r t = 1) ∧ (∀ t, lossAt A (fun _ => false) t = 1 - ((N : ℝ) / (N + 1)) ^ N) ∧
      shortfall A r N * (1 - ((N : ℝ) / (N + 1)) ^ N) = shortfall A (fun _ => false) N ∧ 0 < shortfall A (fun _ => false) N := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  set β : ℝ := N / (N + 1) with hβ
  have h0 : 0 < β := by positivity
  have h1 : β < 1 := by rw [hβ, div_lt_one (by positivity)]; linarith
  have hpow : β ^ N ≤ 1 := pow_le_one₀ h0.le h1.le
  have hpow' : β ^ N < 1 := pow_lt_one₀ h0.le h1 hN.ne'
  have hpos := pow_pos h0 N
  set A : Bool → Skill Unit Unit 1 := fun i => if i then investment N else flat (1 - β ^ N) (by linarith) (by linarith) with hA
  have hcount : ∀ ω t, tries true (hist (shows A) (fun _ => true) ω t) = t := by
    intro ω t; induction t with
    | zero => rfl
    | succ t ih => rw [tries_step, ih]; simp
  have hF : ∫ ω, floor A ω ∂prior A = 0 := by
    have h2 : ∀ ω, floor A ω = 0 := fun ω => le_antisymm ((floor_le (A := A) ω true N).trans (by change (if N < N then (1:ℝ) else 0) ≤ 0; simp))
      (le_ciInf fun p => (A _).loss_nonneg _ _)
    simp [h2]
  have hr : ∀ t < N, lossAt A (fun _ => true) t = 1 := by
    intro t ht
    have h2 : ∀ ω, paid (shows A) (loses A) (fun _ => true) ω t = 1 := by
      intro ω; rw [paid, hcount]; change (if t < N then (1:ℝ) else 0) = 1; simp [ht]
    rw [lossAt]; simp_rw [h2]; simp
  have hs : ∀ t, lossAt A (fun _ => false) t = 1 - β ^ N := by
    intro t
    have h2 : ∀ ω, paid (shows A) (loses A) (fun _ => false) ω t = 1 - β ^ N := fun ω => rfl
    rw [lossAt]; simp_rw [h2]; simp
  have e1 : shortfall A (fun _ => true) N = N := by
    rw [shortfall, hF, Finset.sum_congr rfl fun t ht => by rw [hr t (Finset.mem_range.1 ht), sub_zero]]; simp
  have e2 : shortfall A (fun _ => false) N = N * (1 - β ^ N) := by rw [shortfall, hF]; simp [hs]; ring
  have hmono : ∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e := by
    intro i k e
    cases i
    · exact le_rfl
    · exact investment_mono N k e
  refine ⟨A, hmono, fun _ => true, fun H j => ?_, hr, hs, by rw [e1, e2], by rw [e2]; exact mul_pos hN' (by linarith)⟩
  cases j
  · exact (invest_price h0.le h1 N _).trans (flat_price _ _ β _)
  · exact le_rfl

/-! 4. `forecast_needed` with the number of episodes fixed before the agent is chosen would be stronger; see report. -/
end Bamdp.Practice.Rev
#print axioms Bamdp.Practice.Rev.price_isGLB
#print axioms Bamdp.Practice.Rev.price_null
#print axioms Bamdp.Practice.Rev.nontrivial_instance
#print axioms Bamdp.Practice.Rev.no_pay

/-! 5. For every `N` the constant is at least 2: a skill free after one practice (price `1/(N+1)`) against one that always loses `1/(N+1)`. The prices tie; the rule that
takes the constant skill `N - 1` times and invests in the last episode is `Cheapest`. -/
namespace Bamdp.Practice.Rev
lemma invest_price_ge {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1) : 1 - β ≤ (investment 1).price β [] := by
  have hb : 0 < 1 - β := by linarith
  have h2 : ∀ (h : List Unit), (investment 1).at_ h = Set.univ := by
    intro h; induction h with
    | nil => rfl
    | cons o h ih => rw [Skill.at_, ih]; ext; simp
  refine le_csSup ⟨1, fun _ hx => hx.2.1⟩ ⟨hb.le, by linarith, ?_⟩
  have key : ∀ n, (investment 1).least β n (1 - β) [] = 0 := by
    intro n; cases n with
    | zero => rfl
    | succ n =>
      rw [Skill.least, Skill.next, Skill.avg, h2]
      have h4 := (Skill.least_bound (A := investment 1) h0 h1 hb.le n [()]).1
      rw [div_self hb.ne'] at h4
      have h5 : ((investment 1).loss 0 () : ℝ) = 1 := by simp [investment]
      have h6 := mul_le_mul_of_nonneg_left h4 h0
      have h7 : (investment 1).law = Measure.dirac () := rfl
      rw [h7]
      simp only [Measure.restrict_univ, integral_dirac, List.length_nil]
      have h8 : (investment 1).out 0 () = () := rfl
      rw [h8, h5]
      refine min_eq_left ?_
      simp only [measureReal_def, measure_univ, ENNReal.toReal_one, inv_one, one_mul]
      linarith
  rw [Skill.debt]; simp only [key]; exact ciInf_const

theorem at_least_two (N : ℕ) (hN : 0 < N) : ∃ A : Bool → Skill Unit Unit 1, (∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e) ∧
    ∃ r, Cheapest A (N / (N + 1)) r ∧ 0 < shortfall A (fun _ => false) N ∧ shortfall A r N = 2 * shortfall A (fun _ => false) N := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  set β : ℝ := N / (N + 1) with hβ
  have h0 : 0 < β := by positivity
  have h1 : β < 1 := by rw [hβ, div_lt_one (by positivity)]; linarith
  set A : Bool → Skill Unit Unit 1 := fun i => if i then investment 1 else flat (1 - β) (by linarith) (by linarith) with hA
  obtain ⟨r0, hr0⟩ := cheapest_exists A β
  have flat_le : ∀ h : List Unit, (flat (1 - β) (by linarith) (by linarith)).price β h ≤ 1 - β := by
    intro h
    have h2 : ∀ h, (flat (1 - β) (by linarith) (by linarith)).at_ h = Set.univ := by
      intro h; induction h with
      | nil => rfl
      | cons o h ih => rw [Skill.at_, ih]; ext; simp
    have h3 := Skill.price_mul_le (A := flat (1 - β) (by linarith) (by linarith)) h0.le h1 zero_le_one (fun _ _ => False) 1 h
    simp only [Skill.stretch, Skill.avg, h2, if_false, mul_zero, add_zero] at h3
    have h4 : (flat (1 - β) (by linarith) (by linarith)).law = Measure.dirac () := rfl
    have h5 : ∀ k e, (flat (1 - β) (by linarith) (by linarith)).loss k e = 1 - β := fun _ _ => rfl
    simp only [h4, h5] at h3
    simpa using h3
  set r : List (Bool × Unit) → Bool := fun H => if about true H = [] then decide (N ≤ H.length + 1) else r0 H with hr
  have hcheap : Cheapest A β r := by
    intro H j
    by_cases h : about true H = []
    · have e1 : r H = decide (N ≤ H.length + 1) := by simp [hr, h]
      have hup : (A (r H)).price β (about (r H) H) ≤ 1 - β := by
        cases hh : r H
        · exact flat_le _
        · rw [h]; exact (invest_price h0.le h1 1 []).trans (by rw [pow_one])
      refine hup.trans ?_
      cases j
      · exact flat_price _ _ β _
      · rw [h]; exact invest_price_ge h0.le h1
    · have e1 : r H = r0 H := by simp [hr, h]
      rw [e1]; exact hr0 H j
  have hrn : ∀ H, about true H = [] → r H = decide (N ≤ H.length + 1) := fun H h => if_pos h
  clear_value r
  have hnone : ∀ ω t, t < N → about true (hist (shows A) r ω t) = [] := by
    intro ω t; induction t with
    | zero => intro _; rfl
    | succ t ih =>
      intro ht
      have h2 := ih (by omega)
      have h3 : r (hist (shows A) r ω t) = false := by
        rw [hrn _ h2, hist_length]; exact decide_eq_false (by omega)
      rw [hist, h3, about_other (by decide), h2]
  have hloss : ∀ t < N, lossAt A r t = if t + 1 = N then 1 else 1 - β := by
    intro t ht
    have h2 : ∀ ω, paid (shows A) (loses A) r ω t = if t + 1 = N then 1 else 1 - β := by
      intro ω
      have h3 := hnone ω t ht
      have h4 : r (hist (shows A) r ω t) = decide (N ≤ t + 1) := by rw [hrn _ h3, hist_length]
      have h5 : tries true (hist (shows A) r ω t) = 0 := by rw [← about_length, h3]; rfl
      rw [paid, h4]
      split_ifs with h6
      · rw [decide_eq_true (by omega), h5]; change (if 0 < 1 then (1:ℝ) else 0) = 1; simp
      · rw [decide_eq_false (by omega)]; rfl
    rw [lossAt]; simp_rw [h2]; simp
  have hs : ∀ t, lossAt A (fun _ => false) t = 1 - β := by
    intro t
    have h2 : ∀ ω, paid (shows A) (loses A) (fun _ => false) ω t = 1 - β := fun ω => rfl
    rw [lossAt]; simp_rw [h2]; simp
  have hF : ∫ ω, floor A ω ∂prior A = 0 := by
    have h2 : ∀ ω, floor A ω = 0 := fun ω => le_antisymm ((floor_le (A := A) ω true 1).trans (by change (if 1 < 1 then (1:ℝ) else 0) ≤ 0; simp))
      (le_ciInf fun p => (A _).loss_nonneg _ _)
    simp [h2]
  have e2 : shortfall A (fun _ => false) N = N * (1 - β) := by rw [shortfall, hF]; simp [hs]; ring
  have e1 : shortfall A r N = (N - 1) * (1 - β) + 1 := by
    obtain ⟨m, rfl⟩ : ∃ m, N = m + 1 := ⟨N - 1, by omega⟩
    rw [shortfall, hF, Finset.sum_range_succ, hloss m (by omega), Finset.sum_congr rfl fun t ht => by
      rw [hloss t (by have := Finset.mem_range.1 ht; omega), if_neg (by have := Finset.mem_range.1 ht; omega)]]
    simp; ring
  have e3 : 1 - β = 1 / (N + 1) := by rw [hβ]; field_simp; ring
  have hmono : ∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e := by
    intro i k e
    cases i
    · exact le_rfl
    · exact investment_mono 1 k e
  refine ⟨A, hmono, r, hcheap, by rw [e2]; exact mul_pos hN' (by linarith), ?_⟩
  rw [e1, e2, e3]; field_simp; ring
end Bamdp.Practice.Rev
#print axioms Bamdp.Practice.Rev.at_least_two
