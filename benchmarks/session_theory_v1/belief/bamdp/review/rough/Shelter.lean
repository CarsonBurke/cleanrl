import BamdpWrongLaws

/-! Reader's file on `BamdpWrongLaws`: a sharper `no_shelter`, and what `coins_late` is worth. -/

open MeasureTheory
open scoped BigOperators
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false

namespace Bamdp
namespace Practice
namespace WrongLaws
open Finset Price CommonLaw Grain Shares Evidence

section Shelter
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}
  {ν : ∀ i, Bool → Measure (E i)} [hν : ∀ i k, IsProbabilityMeasure (ν i k)]

/-- Before the `c`-th practice of `j` two worlds that differ only in what `j` shows from then on cannot be told apart, by any agent: the chance of getting there is the same. -/
lemma same_chance (σ : List ((I × Bool) × O) → I × Bool) {j : I} {c : ℕ} (same : ∀ h : List O, h.length < c → (ν j true).real ((A j).at_ h) = (ν j false).real ((A j).at_ h)) (t : ℕ) :
    (Measure.pi fun i => ν i (Function.update (fun _ => false) j true i)) {ω | (own j (hist (sees A) σ ω t)).length < c} = (Measure.pi fun i => ν i false) {ω | (own j (hist (sees A) σ ω t)).length < c} := by
  let _ : MeasurableSpace (List ((I × Bool) × O)) := ⊤
  have hm : ∀ H, MeasurableSet {ω | hist (sees A) σ ω t = H} := fun H => Price.hist_meas (A := A) (σ := σ) t (measurableSet_singleton H)
  have hF : {ω | (own j (hist (sees A) σ ω t)).length < c} = ⋃ H ∈ {H | (own j H).length < c}, {ω | hist (sees A) σ ω t = H} := by ext ω; simp
  have hd : ({H | (own j H).length < c} : Set (List ((I × Bool) × O))).PairwiseDisjoint fun H => {ω | hist (sees A) σ ω t = H} := fun H _ H' _ hne => Set.disjoint_left.2 fun ω h2 h3 => hne (h2.symm.trans h3)
  rw [hF, measure_biUnion (Set.to_countable _) hd fun H _ => hm H, measure_biUnion (Set.to_countable _) hd fun H _ => hm H]
  refine tsum_congr fun ⟨H, hH⟩ => ?_
  by_cases h2 : ∃ ω0, hist (sees A) σ ω0 t = H
  · obtain ⟨ω0, rfl⟩ := h2
    dsimp only
    rw [cell, Measure.pi_pi, Measure.pi_pi]
    refine prod_congr rfl fun i _ => ?_
    by_cases hi : i = j
    · subst hi
      rw [Function.update_self]
      exact (ENNReal.toReal_eq_toReal_iff' (measure_ne_top _ _) (measure_ne_top _ _)).1 (same _ hH)
    · rw [Function.update_of_ne hi]
  · dsimp only
    rw [show {ω | hist (sees A) σ ω t = H} = ∅ by ext ω; simpa using fun h3 => h2 ⟨ω, h3⟩]; simp

/-- **`no_shelter` without its half, its constant and its condition.** With `S = (d - a) ∑ n j`, any agent has `R ≥ S (1 - R / (g N))`, that is `R ≥ S g N / (S + g N)`, for every `R`. Signals may be countable. -/
theorem no_shelter_sharp {σ : List ((I × Bool) × O) → I × Bool} (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a d g R : ℝ} (hs : ∀ h, best s h = a) (hs' : ∀ k e, (A s).loss k e = a) (hd : ∀ i ≠ s, ∀ᵐ e ∂ν i false, ∀ k, d ≤ (A i).loss k e) (had : a < d)
    {n : I → ℕ} (hn : ∀ i ≠ s, ∀ᵐ e ∂ν i true, (∀ k < n i, a ≤ (A i).loss k e) ∧ (∀ k < n i, a ≤ best i (shown (A i) e k)) ∧ ∃ k, (A i).loss k e ≤ a - g) (hg : 0 < g)
    (same : ∀ i ≠ s, ∀ h : List O, h.length < n i → (ν i true).real ((A i).at_ h) = (ν i false).real ((A i).at_ h)) {N : ℕ} (hN : 0 < N)
    (h0 : behind A best (Measure.pi fun i => ν i false) σ N ≤ R) (h1 : ∀ j ≠ s, behind A best (Measure.pi fun i => ν i (Function.update (fun _ => false) j true i)) σ N ≤ R) :
    (d - a) * ∑ j ∈ univ.erase s, (n j : ℝ) * (1 - R / (g * N)) ≤ R := by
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
  have len_le : ∀ (ω : ∀ i, E i) i t, (own i (hist (sees A) σ ω t)).length ≤ t := fun ω i t => by
    induction t with
    | zero => exact Nat.zero_le _
    | succ t ih => rw [own_next]; split_ifs <;> [(rw [List.length_cons]; omega); omega]
  have all : ∀ᵐ ω ∂Measure.pi (fun i => ν i false), ∀ i ≠ s, ∀ k, d ≤ (A i).loss k (ω i) := by
    refine ae_all_iff.2 fun i => Filter.eventually_imp_distrib_left.2 fun hi => ?_
    exact (measurePreserving_eval (fun i => ν i false) i).quasiMeasurePreserving.ae (p := fun e => ∀ k, d ≤ (A i).loss k e) (hd i hi)
  have nl : ∀ t j, Nice fun ω : ∀ i, E i => ((own j (hist (sees A) σ ω t)).length : ℝ) := fun t j => by
    have := Price.hist_nice (A := A) (σ := σ) (F := fun H _ => ((min (own j H).length t : ℕ) : ℝ)) (C := t) t (fun _ => measurable_const) fun H _ => by
      rw [abs_of_nonneg (Nat.cast_nonneg _)]; exact_mod_cast min_le_right _ _
    refine (congrArg Nice (funext fun ω => ?_)).mp this
    rw [min_eq_left (len_le ω j t)]
  -- in the world without a good skill every practice is dear
  have pay : ∀ t, (d - a) * ∑ j ∈ univ.erase s, (∫ ω, ((own j (hist (sees A) σ ω (t + 1))).length : ℝ) ∂Measure.pi (fun i => ν i false) - ∫ ω, ((own j (hist (sees A) σ ω t)).length : ℝ) ∂Measure.pi (fun i => ν i false)) ≤ ∫ ω, (lost A best σ ω t - floor A ω) ∂Measure.pi (fun i => ν i false) := fun t => by
    simp_rw [fun j => (integral_sub (nl (t + 1) j).int (nl t j).int (μ := Measure.pi fun i => ν i false)).symm]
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
  have h4 : (Measure.pi fun i => ν i false).real F ≤ R / (g * N) := by
    rw [measureReal_def, ← same_chance (A := A) (ν := ν) σ (same j hjs) N, ← measureReal_def, le_div_iff₀ (by positivity)]
    linarith
  -- where `j` is tried `n j` times
  have h5 : (n j : ℝ) * (1 - (Measure.pi fun i => ν i false).real F) ≤ ∫ ω, ((own j (hist (sees A) σ ω N)).length : ℝ) ∂Measure.pi (fun i => ν i false) := by
    rw [← probReal_compl_eq_one_sub hm, mul_comm, ← smul_eq_mul, ← setIntegral_const, ← integral_indicator hm.compl]
    refine integral_mono ((Nice.const _).int.indicator hm.compl) (nl N j).int fun ω => ?_
    by_cases h : ω ∈ F
    · rw [Set.indicator_of_notMem (by simpa using h)]; exact Nat.cast_nonneg _
    · rw [Set.indicator_of_mem (by simpa using h)]; exact_mod_cast not_lt.1 h
  exact (mul_le_mul_of_nonneg_left (by linarith) (Nat.cast_nonneg _)).trans h5

/-- In the regime of `no_shelter` this gives more: the factor 1/2 there is above 3/4 here. -/
theorem beats_no_shelter {g N R : ℝ} (hg : 0 < g) (hN : 0 < N) (h : R < g * N / (2 * Real.exp (2 * Real.exp (-1)))) : 3 / 4 < 1 - R / (g * N) := by
  have h2 : (2 : ℝ) ≤ Real.exp (2 * Real.exp (-1)) := by
    have h4 : (0.356 : ℝ) ≤ Real.exp (-1) := by
      have h3 : (15 / 16 : ℝ) ≤ Real.exp (-1 / 16) := by have := Real.add_one_le_exp (-1 / 16 : ℝ); linarith
      have h5 : Real.exp (-1) = Real.exp (-1 / 16) ^ 16 := by rw [← Real.exp_natCast_mul]; congr 1; norm_num
      rw [h5]; exact le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num) h3 16)
    have h5 : (1.419 : ℝ) ≤ Real.exp (Real.exp (-1)) := le_trans (by nlinarith) (Real.quadratic_le_exp_of_nonneg (Real.exp_pos _).le)
    have h6 : (2 * Real.exp (-1)) = Real.exp (-1) + Real.exp (-1) := by ring
    rw [h6, Real.exp_add]; nlinarith
  have h7 : R / (g * N) < 1 / (2 * Real.exp (2 * Real.exp (-1))) := by
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]; rw [lt_div_iff₀ (by positivity)] at h; linarith
  have h8 : 1 / (2 * Real.exp (2 * Real.exp (-1))) ≤ 1 / 4 := by apply one_div_le_one_div_of_le <;> linarith
  linarith

end Shelter

/-- **What `coins_late` charges for one good skill is at least twice what a learner without any belief loses in all**, by building every skill once (`K (n + 1)`) or by never trying (`a N`), whichever is less. For every `C`, every weight `w ≤ 1`, every start. `x = exp ((n + 1) / N)`. -/
theorem coins_late_weak {K n N : ℕ} {a w C x : ℝ} (ha : 0 ≤ a) (hw : 0 < w) (hw1 : w ≤ 1) (hC : 0 < C) (hx : 1 ≤ x) :
    2 * min (K * (n + 1) : ℝ) (a * N) ≤ (n + 1 : ℝ) + x * ((n + 1) * (1 + C * (K + 1))) + a * N / (w * C) := by
  set m := min (K * (n + 1) : ℝ) (a * N)
  have h1 : m ≤ K * (n + 1) := min_le_left _ _
  have h2 : m ≤ a * N := min_le_right _ _
  have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg _
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  have hm : 0 ≤ m := le_min (by positivity) (by positivity)
  have h3 : m / C ≤ a * N / (w * C) := by
    rw [div_le_div_iff₀ hC (by positivity)]
    have : w * m ≤ a * N := (mul_le_of_le_one_left hm hw1).trans h2
    nlinarith
  have h4 : C * m ≤ x * ((n + 1) * (1 + C * (K + 1))) := by
    have h5 : C * m ≤ (n + 1) * (1 + C * (K + 1)) := by nlinarith [mul_le_mul_of_nonneg_left h1 hC.le, mul_nonneg hC.le (by linarith : (0:ℝ) ≤ n + 1)]
    exact h5.trans (le_mul_of_one_le_left (by positivity) hx)
  have h6 : 2 * m ≤ C * m + m / C := by
    have h7 : (C * m + m / C) - 2 * m = m * (C - 1) ^ 2 / C := by field_simp; ring
    have : 0 ≤ m * (C - 1) ^ 2 / C := by positivity
    linarith
  linarith

end WrongLaws
end Practice
end Bamdp

#print axioms Bamdp.Practice.WrongLaws.no_shelter_sharp
#print axioms Bamdp.Practice.WrongLaws.beats_no_shelter
#print axioms Bamdp.Practice.WrongLaws.coins_late_weak
