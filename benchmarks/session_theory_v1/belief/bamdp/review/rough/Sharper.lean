import BamdpMainRough

/-! Reader's file on `BamdpMainRough`: what the bounds are worth against an agent that builds everything, and sharper forms. -/

open MeasureTheory
open scoped BigOperators
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false

namespace Bamdp
namespace Practice
namespace Main
namespace Rough
open Finset Price CommonLaw Grain Shares Evidence

section Joint
variable {Ω ι : Type*} [m0 : MeasurableSpace Ω] {Q P : Measure Ω}

/-- `joint` with any numbers `c j t` in the test. `joint` is `c j t = ∫ hold, C j + e j t`; `learned` is with what is still to be lost. Then a plan that has been carried out costs holding nothing. No `n ≤ N`, no sign or integrability of `C`. -/
theorem joint_left {w : ℝ} (hw : 0 < w) (hg : ENNReal.ofReal w • P ≤ Q) {J : Finset ι} {N n : ℕ} (hN : 0 < N) {hold : ℕ → Set Ω} (mh : ∀ t, MeasurableSet (hold t)) {lost : ℕ → Ω → ℝ} {floor K : Ω → ℝ} {r : ι → Ω → ℝ}
    (il : ∀ t, Integrable (lost t) P) (ifl : Integrable floor P) (iK : Integrable K P) (iS : ∀ j t, Integrable (fun ω => max 0 (lost t ω - r j ω)) Q) (floor0 : ∀ ω, 0 ≤ floor ω)
    (paid : ∀ᵐ ω ∂P, ∑ t ∈ range n, (if ω ∈ hold t then 0 else lost t ω) ≤ K ω) (cover : ∀ᵐ ω ∂P, ∀ t, ω ∈ hold t → lost t ω - floor ω ≤ ∑ j ∈ J, max 0 (lost t ω - r j ω))
    {c : ι → ℕ → ℝ} (test : ∀ j ∈ J, ∀ t < n, N * ∫ ω in hold t, max 0 (lost t ω - r j ω) ∂Q ≤ c j t) :
    ∑ t ∈ range n, ∫ ω, (lost t ω - floor ω) ∂P ≤ ∫ ω, K ω ∂P + (∑ j ∈ J, (∑ t ∈ range n, c j t) / N) / w := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have toP : ∀ f : Ω → ℝ, Integrable f Q → Integrable f P := fun f hf =>
    (integrable_smul_measure (ENNReal.ofReal_pos.2 hw).ne' ENNReal.ofReal_ne_top).1 (hf.mono_measure hg)
  set S : ι → ℕ → Ω → ℝ := fun j t => (hold t).indicator fun ω => max 0 (lost t ω - r j ω) with hS
  have S0 : ∀ j t ω, 0 ≤ S j t ω := fun j t ω => Set.indicator_nonneg (fun _ _ => le_max_left _ _) ω
  have iSQ : ∀ j t, Integrable (S j t) Q := fun j t => (iS j t).indicator (mh t)
  have path : ∀ᵐ ω ∂P, ∑ t ∈ range n, (lost t ω - floor ω) ≤ K ω + ∑ t ∈ range n, ∑ j ∈ J, S j t ω := by
    filter_upwards [paid, cover] with ω h1 h2
    refine le_trans ?_ (add_le_add h1 le_rfl)
    rw [← sum_add_distrib]
    refine sum_le_sum fun t _ => ?_
    by_cases h : ω ∈ hold t
    · simp only [hS, Set.indicator_of_mem h, ite_eq_left h, zero_add]; exact h2 t h
    · rw [ite_eq_right h]; linarith [floor0 ω, sum_nonneg fun j (_ : j ∈ J) => S0 j t ω]
  have iSs : ∀ t, Integrable (fun ω => ∑ j ∈ J, S j t ω) P := fun t => integrable_finsetSum _ fun j _ => toP _ (iSQ j t)
  have h1 := integral_mono_ae (integrable_finsetSum _ fun t _ => (il t).sub ifl) (iK.add (integrable_finsetSum (range n) fun t _ => iSs t)) path
  rw [integral_finsetSum _ fun t _ => (il t).sub ifl, integral_add' iK (integrable_finsetSum _ fun t _ => iSs t), integral_finsetSum _ fun t _ => iSs t, sum_congr rfl fun t _ => integral_finsetSum J fun j _ => toP _ (iSQ j t), sum_comm] at h1
  refine h1.trans (add_le_add le_rfl ?_)
  rw [le_div_iff₀ hw, Finset.sum_mul]
  refine sum_le_sum fun j hj => ?_
  rw [Finset.sum_mul, Finset.sum_div]
  refine sum_le_sum fun t ht => ?_
  have h3 := integral_mono_measure hg (Filter.Eventually.of_forall (S0 j t)) (iSQ j t)
  rw [integral_smul_measure, ENNReal.toReal_ofReal hw.le, smul_eq_mul, mul_comm] at h3
  refine h3.trans ?_
  rw [le_div_iff₀ hN', mul_comm, hS, integral_indicator (mh t)]
  exact test j hj t (mem_range.1 ht)

/-- **The price of holding in `joint` is never below that of carrying out every listed plan once, in the mean by the truth.** For any share `w`. So the bound cannot show that the belief is of use on the plans of the list. -/
theorem joint_ge_all {w : ℝ} (hw : 0 < w) (hg : ENNReal.ofReal w • P ≤ Q) {J : Finset ι} {C : ι → Ω → ℝ} (iC : ∀ j, Integrable (C j) Q) (C0 : ∀ j ω, 0 ≤ C j ω) :
    ∑ j ∈ J, ∫ ω, C j ω ∂P ≤ (∑ j ∈ J, ∫ ω, C j ω ∂Q) / w := by
  rw [le_div_iff₀ hw, sum_mul]
  refine sum_le_sum fun j _ => ?_
  have h3 := integral_mono_measure hg (Filter.Eventually.of_forall (C0 j)) (iC j)
  rwa [integral_smul_measure, ENNReal.toReal_ofReal hw.le, smul_eq_mul, mul_comm] at h3

end Joint

section Plain
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}
  {Q P : Measure (∀ i, E i)}

lemma at_own (r : List ((I × Bool) × O) → I × Bool) (ω : ∀ i, E i) (t : ℕ) (i : I) : ω i ∈ (A i).at_ (own i (hist (sees A) r ω t)) := by
  have h2 : ω ∈ {ω' | hist (sees A) r ω' t = hist (sees A) r ω t} := rfl
  rw [cell] at h2; exact h2 i (Set.mem_univ i)

/-- What building skill `j` loses in all. -/
noncomputable def build (A : ∀ i, Skill (E i) O B) (T : I → ℕ) (j : I) (ω : ∀ i, E i) : ℝ := ∑ k ∈ range (T j), (A j).loss k (ω j)

lemma left_abs (hS : ∀ i, Course (A i) (best i) (T i) (L i)) (j : I) (H : List ((I × Bool) × O)) (ω : ∀ i, E i) : |left A T j H ω| ≤ L j := by
  have h0 : 0 ≤ left A T j H ω := sum_nonneg fun k _ => (A j).loss_nonneg k _
  rw [abs_of_nonneg h0]
  exact (sum_le_sum_of_subset_of_nonneg (fun k hk => mem_range.2 (mem_Ico.1 hk).2) fun k _ _ => (A j).loss_nonneg k _).trans ((hS j).cost _)

/-- **Building everything once needs no belief.** One rule, in every world and for every length of life: it loses at most the sum of the buildings. (Stated by hand in `BamdpMainRough`.) -/
theorem build_all [Nonempty I] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) : ∃ r : List ((I × Bool) × O) → I × Bool, ∀ (ω : ∀ i, E i) (n : ℕ), ∑ t ∈ range n, (lost A best r ω t - floor A ω) ≤ ∑ i, build A T i ω := by
  choose m hm using fun H : List ((I × Bool) × O) => Finite.exists_min fun i => best i (own i H)
  set r : List ((I × Bool) × O) → I × Bool := fun H => if h : ∃ j, (own j H).length < T j then (h.choose, true) else (m H, false) with hr
  refine ⟨r, fun ω n => ?_⟩
  have fl : 0 ≤ floor A ω := le_ciInf fun p => (A p.1).loss_nonneg _ _
  have no_late : ∀ H, ¬ Late T r H := fun H h => by
    by_cases h1 : ∃ j, (own j H).length < T j
    · have h2 := h.2; simp only [hr, h1, dite_true] at h2; exact absurd h1.choose_spec (not_lt.2 h2)
    · have h2 := h.1; simp only [hr, h1, dite_false] at h2; exact absurd h2 (by simp)
  have no_stray : ∀ i, ω ∉ strays A T r (fun _ _ => True) n i := fun i h => by obtain ⟨t, -, -, -, h2⟩ := h; exact h2 trivial
  have h1 := paid hS r (fun _ _ => True) n ω
  have h2 : ∀ i, spend (A i) (fun _ => True) (T i) 0 (ω i) ≤ build A T i ω := fun i => by
    rw [spend, ← range_eq_Ico]
    exact sum_le_sum fun k _ => mul_le_of_le_one_right ((A i).loss_nonneg _ _) (on_mem _ _).2
  refine le_trans (sum_le_sum fun t _ => ?_) (h1.trans ?_)
  · set H := hist (sees A) r ω t with hH
    by_cases h : ∃ j, (own j H).length < T j
    · have : (r H).2 = true := by simp only [hr, h, dite_true]
      rw [ite_eq_left this]; linarith
    · have h3 : r H = (m H, false) := by simp only [hr, h, dite_false]
      have h4 : lost A best r ω t = best (m H) (own (m H) H) := by rw [lost, ← hH, h3, cost]; simp
      rw [ite_eq_right (by rw [h3]; simp), sub_nonpos, h4]
      refine le_ciInf fun p => (hm H p.1).trans ?_
      rw [low_eq (hS p.1) (at_own r ω t p.1) (not_lt.1 fun h5 => h ⟨_, h5⟩)]
      exact low_le (hS p.1) p.2 (ω p.1)
  · simp only [no_late, no_stray, ite_false, sum_const_zero, add_zero]
    exact sum_le_sum fun i _ => h2 i

/-- **`plain_rough` never beats building everything, if every skill may be good.** With `J` all skills, the second term of its bound alone is at least the mean loss, by the truth, of building every skill once, whatever `w`, the plans `go` and the errors. -/
theorem plain_ge_all [IsFiniteMeasure Q] {w : ℝ} (hw : 0 < w) (hg : ENNReal.ofReal w • P ≤ Q) {N : ℕ} {err : I → ℝ} (he : ∀ j, 0 ≤ err j) :
    ∑ j, ∫ ω, build A T j ω ∂P ≤ (∑ j, (∫ ω, ∑ k ∈ range (T j), (A j).loss k (ω j) ∂Q + err j / N)) / w := by
  have nC : ∀ j, Nice fun ω : ∀ i, E i => build A T j ω := fun j => Nice.sum fun k _ => ⟨(loss_nice (S := A j) k).1.comp (measurable_pi_apply j), (loss_nice (S := A j) k).2.imp fun _ h _ => h _⟩
  refine (joint_ge_all (J := univ) hw hg (fun j => (nC j).int) fun j ω => sum_nonneg fun k _ => (A j).loss_nonneg k _).trans (div_le_div_of_nonneg_right (sum_le_sum fun j _ => ?_) hw.le)
  exact le_add_of_nonneg_right (div_nonneg (he j) (Nat.cast_nonneg _))

/-- **`plain_rough`, charging only what is still to be lost.** Same hypotheses. In each episode in which the rule holds, skill `j` is charged a part `1 / N` of what is left of its building, and nothing once it is built. -/
theorem plain_left [IsProbabilityMeasure Q] [IsProbabilityMeasure P] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a : ℝ} (hs : best s [] ≤ a) {w : ℝ} (hw : 0 < w) (hg : ENNReal.ofReal w • P ≤ Q) {N n : ℕ} (hN : 0 < N) {y : List ((I × Bool) × O) → ℝ} (hy : ∀ H i, y H ≤ best i (own i H))
    {est e : List ((I × Bool) × O) → I → ℝ} {M : ℝ} (he : ∀ H j, |e H j| ≤ M) {r : List ((I × Bool) × O) → I × Bool} {J : Finset I} (hr : ∀ H, (r H).2 = false → best (r H).1 (own (r H).1 H) = y H ∧ ∀ j ∈ J, est H j ≤ 0) (hJ : ∀ i ∉ J, ∀ᵐ ω ∂P, a ≤ low A best T i ω)
    (off : ∀ H, (r H).2 = false → ∀ j ∈ J, ∫ ω in fit A H, (N * max 0 (y H - low A best T j ω) - left A T j H ω) ∂Q ≤ (est H j + e H j) * Q.real (fit A H)) :
    behind A best P r n ≤ ∫ ω, ∑ t ∈ range n, (if (r (hist (sees A) r ω t)).2 = true then lost A best r ω t else 0) ∂P +
      (∑ j ∈ J, (∑ t ∈ range n, ∫ ω in {ω | (r (hist (sees A) r ω t)).2 = false}, (left A T j (hist (sees A) r ω t) ω + e (hist (sees A) r ω t) j) ∂Q) / N) / w := by
  have : Nonempty I := ⟨s⟩
  have hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B := fun i => (hS i).mem
  have hsa : ∀ h, best s h ≤ a := fun h => by
    induction h with
    | nil => exact hs
    | cons o h ih => exact ((hS s).anti o h).trans ih
  have low0 : ∀ j ω, 0 ≤ low A best T j ω := fun j ω => (Grain.low_mem (hS j) (ω j)).1
  have mh : ∀ t, MeasurableSet {ω : ∀ i, E i | (r (hist (sees A) r ω t)).2 = false} := fun t => hist_event r t {H | (r H).2 = false}
  have nl := fun t => lost_nice (A := A) (σ := r) hbest t
  have lm : ∀ t ω, 0 ≤ lost A best r ω t ∧ lost A best r ω t ≤ B := fun t ω => cost_mem (A := A) hbest _ _ ω
  have nK : ∀ t, Nice fun ω : ∀ i, E i => if (r (hist (sees A) r ω t)).2 = true then lost A best r ω t else 0 := fun t => by
    refine ⟨Measurable.ite (hist_event r t {H | (r H).2 = true}) (nl t).1 measurable_const, B, fun ω => ?_⟩
    dsimp only; split_ifs
    · rw [abs_of_nonneg (lm t ω).1]; exact (lm t ω).2
    · rw [abs_zero]; exact (lm t ω).1.trans (lm t ω).2
  have nS : ∀ j t, Nice fun ω : ∀ i, E i => max 0 (lost A best r ω t - low A best T j ω) := fun j t => by
    have m1 : Measurable (low A best T j) := (shown_meas (S := A j) (best j) (T j)).comp (measurable_pi_apply j)
    exact ⟨measurable_const.max ((nl t).1.sub m1), B, fun ω => by rw [abs_of_nonneg (le_max_left _ _)]; exact max_le ((lm t ω).1.trans (lm t ω).2) (by linarith [(lm t ω).2, low0 j ω])⟩
  refine joint_left (P := P) (Q := Q) hw hg hN (J := J) mh (lost := fun t ω => lost A best r ω t) (floor := floor A) (r := low A best T)
    (K := fun ω => ∑ t ∈ range n, (if (r (hist (sees A) r ω t)).2 = true then lost A best r ω t else 0))
    (c := fun j t => ∫ ω in {ω | (r (hist (sees A) r ω t)).2 = false}, (left A T j (hist (sees A) r ω t) ω + e (hist (sees A) r ω t) j) ∂Q)
    (fun t => (nl t).int) floor_nice.int (Nice.sum fun t _ => nK t).int (fun j t => (nS j t).int) (fun ω => le_ciInf fun p => (A p.1).loss_nonneg _ _) ?_ ?_ ?_
  · refine Filter.Eventually.of_forall fun ω => le_of_eq (sum_congr rfl fun t _ => ?_)
    cases h : (r (hist (sees A) r ω t)).2 <;> simp [h]
  · filter_upwards [ae_all_iff.2 fun i => Filter.eventually_imp_distrib_left.2 (hJ i)] with ω hω t h
    change (r (hist (sees A) r ω t)).2 = false at h
    have h4 : lost A best r ω t = y (hist (sees A) r ω t) := by rw [lost, cost, ite_eq_right (by rw [h]; simp)]; exact (hr _ h).1
    have h0 : ∀ j ∈ J, 0 ≤ max 0 (lost A best r ω t - low A best T j ω) := fun j _ => le_max_left _ _
    rw [sub_le_comm]
    refine le_ciInf fun p => ?_
    have h9 : low A best T p.1 ω ≤ loses A p.1 p.2 ω := low_le (hS p.1) p.2 (ω p.1)
    by_cases hp : p.1 ∈ J
    · have h6 := single_le_sum h0 hp
      have h7 := le_max_right 0 (lost A best r ω t - low A best T p.1 ω)
      linarith
    · linarith [hω p.1 hp, sum_nonneg h0, (hy (hist (sees A) r ω t) s).trans (hsa _)]
  · intro j hj t _
    set Z : Set (∀ i, E i) := {ω | (r (hist (sees A) r ω t)).2 = false}
    have hL : ∀ H ω, |left A T j H ω| ≤ L j := left_abs hS j
    have nE : Nice fun ω : ∀ i, E i => left A T j (hist (sees A) r ω t) ω + e (hist (sees A) r ω t) j :=
      Price.hist_nice (A := A) (σ := r) (F := fun H ω => left A T j H ω + e H j) (C := L j + M) t (fun H => (left_nice j H).1.add measurable_const) fun H ω => (abs_add_le _ _).trans (add_le_add (hL H ω) (he H j))
    have nZ : ∀ f : (∀ i, E i) → ℝ, Nice f → Nice (Z.indicator f) := fun f hf => ⟨hf.1.indicator (mh t), hf.2.imp fun c hc ω => by
      by_cases h : ω ∈ Z
      · rw [Set.indicator_of_mem h]; exact hc ω
      · rw [Set.indicator_of_notMem h, abs_zero]; exact (abs_nonneg _).trans (hc ω)⟩
    have h1 := over_two (A := A) (σ := r) (Q := Q) (Q' := Q) t ((nZ _ nE).sub ((nZ _ (nS j t)).smul N)) (Nice.const 0) fun ω0 => ?_
    · rw [integral_zero, add_zero, integral_sub (nZ _ nE).int ((nZ _ (nS j t)).smul N).int, integral_const_mul, integral_indicator (mh t), integral_indicator (mh t)] at h1
      linarith
    rw [integral_zero, add_zero]
    set H := hist (sees A) r ω0 t with hH
    have hcell : ∀ ω ∈ fit A H, hist (sees A) r ω t = H := fun ω hω => by
      have : ω ∈ {ω | hist (sees A) r ω t = hist (sees A) r ω0 t} := by rw [cell]; exact hω
      exact this
    by_cases h : (r H).2 = false
    · have hy0 : 0 ≤ y H := (hr H h).1 ▸ (hbest _ _).1
      have hZ : ∀ ω ∈ fit A H, ω ∈ Z := fun ω hω => by change (r (hist (sees A) r ω t)).2 = false; rw [hcell ω hω]; exact h
      have h2 := off H h j hj
      have h3 : ∫ ω in fit A H, (Z.indicator (fun ω => left A T j (hist (sees A) r ω t) ω + e (hist (sees A) r ω t) j) ω - N * Z.indicator (fun ω => max 0 (lost A best r ω t - low A best T j ω)) ω) ∂Q =
          ∫ ω in fit A H, (e H j - (N * max 0 (y H - low A best T j ω) - left A T j H ω)) ∂Q := by
        refine setIntegral_congr_fun (fit_meas H) fun ω hω => ?_
        beta_reduce
        rw [Set.indicator_of_mem (hZ ω hω), Set.indicator_of_mem (hZ ω hω), hcell ω hω, show lost A best r ω t = y H by rw [lost, hcell ω hω, cost, ite_eq_right (by rw [h]; simp)]; exact (hr _ h).1]
        ring
      rw [h3, integral_sub (Nice.const _).int.integrableOn (((low_nice hS hy0 j).smul N).sub (left_nice j H)).int.integrableOn, setIntegral_const, smul_eq_mul]
      have h4 := mul_nonpos_of_nonpos_of_nonneg ((hr H h).2 j hj) (measureReal_nonneg (μ := Q) (s := fit A H))
      linarith
    · refine le_of_eq ((setIntegral_congr_fun (fit_meas H) (g := fun _ => (0 : ℝ)) fun ω hω => ?_).trans (by simp)).symm
      have hZ : ω ∉ Z := fun h' => h (by have h'' : (r (hist (sees A) r ω t)).2 = false := h'; rwa [hcell ω hω] at h'')
      simp only [Set.indicator_of_notMem hZ]; ring

/-- **By its own belief the plain rule never loses more than building everything once.** The truth is the belief. The rule never practises a skill that is built, and once it holds it holds for good (true if its numbers depend only on what the practices showed). `plain_rough` gives up to twice this. -/
theorem plain_le_all [IsProbabilityMeasure Q] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) (s : I) {N n : ℕ} (hN : 0 < N) (hn : n ≤ N) {y : List ((I × Bool) × O) → ℝ} (hy : ∀ H i, y H ≤ best i (own i H))
    {est e : List ((I × Bool) × O) → I → ℝ} {M : ℝ} (he : ∀ H j, |e H j| ≤ M) {r : List ((I × Bool) × O) → I × Bool} (hr : ∀ H, (r H).2 = false → best (r H).1 (own (r H).1 H) = y H ∧ ∀ j, est H j ≤ 0)
    (off : ∀ H, (r H).2 = false → ∀ j, ∫ ω in fit A H, (N * max 0 (y H - low A best T j ω) - left A T j H ω) ∂Q ≤ (est H j + e H j) * Q.real (fit A H))
    (fresh : ∀ H, (r H).2 = true → (own (r H).1 H).length < T (r H).1) (stays : ∀ H i o, (r H).2 = false → (r (((i, false), o) :: H)).2 = false) :
    behind A best Q r n ≤ ∑ i, ∫ ω, build A T i ω ∂Q + (∑ j, ∑ t ∈ range n, ∫ ω in {ω | (r (hist (sees A) r ω t)).2 = false}, e (hist (sees A) r ω t) j ∂Q) / N := by
  have : Nonempty I := ⟨s⟩
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have key := plain_left (P := Q) (Q := Q) (n := n) hS (s := s) (a := best s []) le_rfl one_pos (by simp) hN hy he (J := univ) (fun H h => ⟨(hr H h).1, fun j _ => (hr H h).2 j⟩) (fun i hi => absurd (mem_univ i) hi) (fun H h j _ => off H h j)
  rw [div_one] at key
  have mh : ∀ t, MeasurableSet {ω : ∀ i, E i | (r (hist (sees A) r ω t)).2 = false} := fun t => hist_event r t {H | (r H).2 = false}
  have hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B := fun i => (hS i).mem
  have hL : ∀ j H ω, |left A T j H ω| ≤ L j := left_abs hS
  have n1 : ∀ j t, Nice fun ω : ∀ i, E i => left A T j (hist (sees A) r ω t) ω := fun j t => Price.hist_nice (A := A) (σ := r) (F := fun H ω => left A T j H ω) t (fun H => (left_nice j H).1) fun H ω => hL j H ω
  have n2 : ∀ j t, Nice fun ω : ∀ i, E i => e (hist (sees A) r ω t) j := fun j t => Price.hist_nice (A := A) (σ := r) (F := fun H _ => e H j) t (fun _ => measurable_const) fun H _ => he H j
  have nl := fun t => lost_nice (A := A) (σ := r) hbest t
  have lm : ∀ t ω, 0 ≤ lost A best r ω t ∧ lost A best r ω t ≤ B := fun t ω => cost_mem (A := A) hbest _ _ ω
  have nK : ∀ t, Nice fun ω : ∀ i, E i => if (r (hist (sees A) r ω t)).2 = true then lost A best r ω t else 0 := fun t => by
    refine ⟨Measurable.ite (hist_event r t {H | (r H).2 = true}) (nl t).1 measurable_const, B, fun ω => ?_⟩
    dsimp only; split_ifs
    · rw [abs_of_nonneg (lm t ω).1]; exact (lm t ω).2
    · rw [abs_zero]; exact (lm t ω).1.trans (lm t ω).2
  have nI : ∀ j t, Nice ({ω : ∀ i, E i | (r (hist (sees A) r ω t)).2 = false}.indicator fun ω => left A T j (hist (sees A) r ω t) ω) := fun j t => ⟨(n1 j t).1.indicator (mh t), (n1 j t).2.imp fun c hc ω => by
      by_cases h : ω ∈ {ω : ∀ i, E i | (r (hist (sees A) r ω t)).2 = false}
      · rw [Set.indicator_of_mem h]; exact hc ω
      · rw [Set.indicator_of_notMem h, abs_zero]; exact (abs_nonneg _).trans (hc ω)⟩
  have nC : ∀ j, Nice fun ω : ∀ i, E i => build A T j ω := fun j => Nice.sum fun k _ => ⟨(loss_nice (S := A j) k).1.comp (measurable_pi_apply j), (loss_nice (S := A j) k).2.imp fun _ h _ => h _⟩
  -- in each world: what practice loses, and the charge for what is left
  have path : ∀ ω : ∀ i, E i, ∑ t ∈ range n, (if (r (hist (sees A) r ω t)).2 = true then lost A best r ω t else 0) + (∑ j, ∑ t ∈ range n, {ω : ∀ i, E i | (r (hist (sees A) r ω t)).2 = false}.indicator (fun ω => left A T j (hist (sees A) r ω t) ω) ω) / N ≤ ∑ i, build A T i ω := fun ω => by
    set H := fun t => hist (sees A) r ω t with hH
    have live : ∀ t, (r (H t)).2 = false → (∀ i, own i (H (t + 1)) = own i (H t)) ∧ (r (H (t + 1))).2 = false := fun t h => by
      refine ⟨fun i => ?_, ?_⟩
      · simp only [hH]; rw [own_next, ite_eq_right]; intro h2; have := congrArg Prod.snd h2; simp only [hH] at h; rw [h] at this; exact absurd this (by simp)
      · obtain ⟨i, hi⟩ : ∃ i, r (H t) = (i, false) := ⟨(r (H t)).1, Prod.ext rfl h⟩
        have h2 := stays (H t) i (sees A (i, false) (tries (i, false) (H t)) ω) h
        change (r (hist (sees A) r ω (t + 1))).2 = false
        rw [hist]; change (r ((r (H t), sees A (r (H t)) (tries (r (H t)) (H t)) ω) :: H t)).2 = false
        rwa [hi]
    have settled : ∀ t, (r (H t)).2 = false → ∀ d, (∀ i, own i (H (t + d)) = own i (H t)) ∧ (r (H (t + d))).2 = false := fun t h d => by
      induction d with
      | zero => exact ⟨fun _ => rfl, h⟩
      | succ d ih => exact ⟨fun i => ((live _ ih.2).1 i).trans (ih.1 i), (live _ ih.2).2⟩
    have mono : ∀ i {t t'}, t ≤ t' → (own i (H t)).length ≤ (own i (H t')).length := fun i t t' h =>
      monotone_nat_of_le_succ (f := fun t => (own i (H t)).length) (fun t => by simp only [hH]; rw [own_next]; split_ifs <;> simp) h
    set go : I → List O → Prop := fun i h => h.length < (own i (H n)).length with hgo
    have h1 := paid hS r go n ω
    have no_stray : ∀ i, ω ∉ strays A T r go n i := fun i h => by
      obtain ⟨t, ht, h2, -, h3⟩ := h
      refine h3 ((Nat.lt_succ_self _).trans_le (le_trans (le_of_eq ?_) (mono i (Nat.succ_le_of_lt ht))))
      simp only [hH]; rw [own_next, ite_eq_left h2]; rfl
    have no_late : ∀ t, ¬ Late T r (hist (sees A) r ω t) := fun t h => absurd (fresh _ h.1) (not_lt.2 h.2)
    simp only [no_stray, no_late, ite_false, sum_const_zero, add_zero] at h1
    have hsp : ∀ i, spend (A i) (go i) (T i) 0 (ω i) + left A T i (H n) ω ≤ build A T i ω := fun i => by
      have h2 : ∀ k, on (A i) (go i) (ω i) (k + 1) ≤ if k < (own i (H n)).length then 1 else 0 := fun k => by
        split_ifs with h3
        · exact (on_mem _ _).2
        · refine le_of_eq (prod_eq_zero (mem_range.2 (Nat.lt_succ_self k)) (ite_eq_right ?_))
          simp only [hgo, (mem_shown (A i) (ω i) k).2]; exact h3
      rw [spend, left, build, ← range_eq_Ico, show Ico (own i (H n)).length (T i) = (range (T i)).filter fun k => ¬ k < (own i (H n)).length by ext k; simp only [mem_Ico, mem_filter, mem_range]; omega, sum_filter, ← sum_add_distrib]
      refine sum_le_sum fun k _ => ?_
      have h4 := mul_le_mul_of_nonneg_left (h2 k) ((A i).loss_nonneg k (ω i))
      by_cases h3 : k < (own i (H n)).length
      · rw [ite_eq_left h3, mul_one] at h4; rw [ite_eq_right (not_not.2 h3), add_zero]; exact h4
      · rw [ite_eq_right h3, mul_zero] at h4; rw [ite_eq_left h3]; linarith
    have left0 : ∀ i, 0 ≤ left A T i (H n) ω := fun i => sum_nonneg fun k _ => (A i).loss_nonneg k _
    have h5 : (∑ j, ∑ t ∈ range n, {ω : ∀ i, E i | (r (hist (sees A) r ω t)).2 = false}.indicator (fun ω => left A T j (hist (sees A) r ω t) ω) ω) / N ≤ ∑ j, left A T j (H n) ω := by
      rw [div_le_iff₀ hN', sum_mul]
      refine sum_le_sum fun j _ => ?_
      calc _ ≤ ∑ _t ∈ range n, left A T j (H n) ω := sum_le_sum fun t ht => ?_
        _ = n * left A T j (H n) ω := by rw [sum_const, card_range, nsmul_eq_mul]
        _ ≤ _ := by rw [mul_comm]; exact mul_le_mul_of_nonneg_left (by exact_mod_cast hn) (left0 j)
      by_cases h : (r (H t)).2 = false
      · rw [Set.indicator_of_mem (show ω ∈ {ω : ∀ i, E i | (r (hist (sees A) r ω t)).2 = false} from h)]
        obtain ⟨d, rfl⟩ : ∃ d, n = t + d := ⟨n - t, by have := mem_range.1 ht; omega⟩
        rw [left, left, (settled t h d).1 j]
      · rw [Set.indicator_of_notMem (show ω ∉ {ω : ∀ i, E i | (r (hist (sees A) r ω t)).2 = false} from h)]; exact left0 j
    have h6 := sum_le_sum fun i (_ : i ∈ univ) => hsp i
    rw [sum_add_distrib] at h6
    exact (add_le_add h1 h5).trans h6
  have h1 := integral_mono (μ := Q) ((Nice.sum fun t _ => nK t).add ((Nice.sum (s := univ) fun j _ => Nice.sum (s := range n) fun t _ => nI j t).smul (N : ℝ)⁻¹)).int (Nice.sum (s := univ) fun i _ => nC i).int fun ω => by
    have := path ω; rw [div_eq_inv_mul] at this; exact this
  rw [integral_add (Nice.sum fun t _ => nK t).int ((Nice.sum (s := univ) fun j _ => Nice.sum (s := range n) fun t _ => nI j t).smul _).int, integral_const_mul, integral_finsetSum _ fun j _ => (Nice.sum fun t _ => nI j t).int, integral_finsetSum _ fun i _ => (nC i).int] at h1
  have h2 : ∀ j, ∑ t ∈ range n, ∫ ω in {ω | (r (hist (sees A) r ω t)).2 = false}, (left A T j (hist (sees A) r ω t) ω + e (hist (sees A) r ω t) j) ∂Q =
      ∫ ω, ∑ t ∈ range n, {ω : ∀ i, E i | (r (hist (sees A) r ω t)).2 = false}.indicator (fun ω => left A T j (hist (sees A) r ω t) ω) ω ∂Q + ∑ t ∈ range n, ∫ ω in {ω | (r (hist (sees A) r ω t)).2 = false}, e (hist (sees A) r ω t) j ∂Q := fun j => by
    rw [integral_finsetSum _ fun t _ => (nI j t).int, ← sum_add_distrib]
    refine sum_congr rfl fun t _ => ?_
    rw [integral_indicator (mh t), ← integral_add (n1 j t).int.integrableOn (n2 j t).int.integrableOn]
  refine key.trans ?_
  simp only [h2, add_div, sum_add_distrib]
  rw [← Finset.sum_div, ← Finset.sum_div]
  rw [← div_eq_inv_mul] at h1
  linarith

end Plain
end Rough
end Main

end Practice
end Bamdp

#print axioms Bamdp.Practice.Main.Rough.joint_left
#print axioms Bamdp.Practice.Main.Rough.build_all
#print axioms Bamdp.Practice.Main.Rough.plain_ge_all
#print axioms Bamdp.Practice.Main.Rough.plain_left
#print axioms Bamdp.Practice.Main.Rough.plain_le_all
