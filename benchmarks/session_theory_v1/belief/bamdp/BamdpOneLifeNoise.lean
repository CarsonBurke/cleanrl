import BamdpOneLifeChecks
import BamdpLifeTame

/-!
# One agent for one life, with noise

The memory's rule is `learner`: one function of what was explored and paid. Pay is `Tame`: its mean, given all that was known, is linear in known features, and it is no wilder than normal noise. Pay between 0 and `p` is (`tame_of_bounded`), normal noise is (`tame_of_noisy`).
`noisy_memory`: then `Sure` and the bound on the noise hold at all times at once with chance `1 - 2 δ`, the floor's episodes included. `noisy_life`: so do (i) and (ii') of `one_life`.
-/

open MeasureTheory ProbabilityTheory Matrix Finset
open scoped ENNReal
open Bamdp.Gaussian Bamdp.Frozen Bamdp.LifeList Bamdp.Practice Bamdp.Practice.Course Bamdp.Practice.Begin
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp.OneLife

variable {k W Ω : Type*} [Fintype k] [DecidableEq k] [Finite W] [Nonempty W] {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} [IsProbabilityMeasure Pr] {ℱ : Filtration ℕ mΩ}
variable {s ℓ β : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ} {ψ g : List W → W → k → ℝ} {b K : ℕ} {skill : ℕ → W} {pay : Ω → List W → W → ℝ} {pick : List (W × ℝ) → W}

/-- What was explored so far, and what is explored now, are known at time `t`. -/
def Known (ℱ : Filtration ℕ mΩ) (b K : ℕ) (skill : ℕ → W) (pick : List (W × ℝ) → W) (pay : Ω → List W → W → ℝ) (t : ℕ) : Prop :=
  (∀ L, MeasurableSet[ℱ t] {ω | hist b K skill pick (pay ω) t = L}) ∧ ∀ a, MeasurableSet[ℱ t] {ω | did b K skill pick (pay ω) t = a}

lemma known_pair {t : ℕ} (h : Known ℱ b K skill pick pay t) (j : List W × W) : MeasurableSet[ℱ t] {ω | (hist b K skill pick (pay ω) t, did b K skill pick (pay ω) t) = j} := by
  have : {ω | (hist b K skill pick (pay ω) t, did b K skill pick (pay ω) t) = j} = {ω | hist b K skill pick (pay ω) t = j.1} ∩ {ω | did b K skill pick (pay ω) t = j.2} := by ext ω; simp [Prod.ext_iff]
  rw [this]; exact MeasurableSet.inter (h.1 _) (h.2 _)

lemma known_feat {t : ℕ} (h : Known ℱ b K skill pick pay t) : Measurable[ℱ t] fun ω => g (hist b K skill pick (pay ω) t) (did b K skill pick (pay ω) t) := by
  let _ : MeasurableSpace Ω := ℱ t
  exact meas_at (J := List W × W) (F := fun j _ => g j.1 j.2) (fun _ => measurable_const) (known_pair h)

lemma known_came (mpay : ∀ l a, Measurable[ℱ (l.length + 1)] fun ω => pay ω l a) {t : ℕ} (h : Known ℱ b K skill pick pay t) : Measurable[ℱ (t + 1)] fun ω => came b K skill pick (pay ω) t := by
  let _ : MeasurableSpace Ω := ℱ (t + 1)
  have := meas_at (J := List W × W) (F := fun j ω => if j.1.length = t then pay ω j.1 j.2 else 0) (fun j => by
    split_ifs with e
    · have := mpay j.1 j.2; rw [e] at this; exact this
    · exact measurable_const) fun j => ℱ.mono (Nat.le_succ t) _ (known_pair h j)
  convert this using 2 with ω
  simp only [hist_length, ite_true]; rfl

/-- The learner knows each of its choices when it makes it. -/
theorem known (hs : 0 < s) (hP : P0.PosDef) (mpay : ∀ l a, Measurable[ℱ (l.length + 1)] fun ω => pay ω l a) (hpick : pick = learner s ℓ β P0 S0 ψ g) : ∀ t, Known ℱ b K skill pick pay t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    have h1 : ∀ L, MeasurableSet[ℱ t] {ω | hist b K skill pick (pay ω) t = L} := by
      cases t with
      | zero => intro L; simp only [hist, tale, List.map_nil]; exact MeasurableSet.const _
      | succ t =>
        intro L
        have h := ih t (by omega)
        cases L with
        | nil => simp only [hist, tale, List.map_cons, reduceCtorEq]; exact MeasurableSet.const _
        | cons a L =>
          have : {ω | hist b K skill pick (pay ω) (t + 1) = a :: L} = {ω | hist b K skill pick (pay ω) t = L} ∩ {ω | did b K skill pick (pay ω) t = a} := by
            ext ω
            have : hist b K skill pick (pay ω) (t + 1) = did b K skill pick (pay ω) t :: hist b K skill pick (pay ω) t := rfl
            simp only [Set.mem_ofPred_eq, Set.mem_inter_iff, this, List.cons.injEq]; exact and_comm
          rw [this]; exact ℱ.mono (Nat.le_succ t) _ (MeasurableSet.inter (h.1 _) (h.2 _))
    refine ⟨h1, fun a => ?_⟩
    by_cases hf : (t + 1) % b = 0
    · simp only [did, choice, hf, ite_true]; exact MeasurableSet.const _
    · simp only [did, choice, hf, ite_false]
      let _ : MeasurableSpace Ω := ℱ t
      let Φ : Ω → ℕ → k → ℝ := fun ω u => g (hist b K skill pick (pay ω) u) (did b K skill pick (pay ω) u)
      let Y : Ω → ℕ → ℝ := fun ω u => came b K skill pick (pay ω) u
      have hm := meas_memory (v := s) (ℓ := ℓ) (P0 := P0) (S0 := S0) (φ := Φ) (y := Y) (t := t) hs hP (fun u hu => (known_feat (ih u hu)).mono (ℱ.mono hu.le) le_rfl) (fun u hu => (known_came mpay (ih u hu)).mono (ℱ.mono hu) le_rfl)
      have h3 := meas_at (F := fun j ω => cov s P0 (Φ ω) (min j t)) (fun j => (hm _ (min_le_right _ _)).1) (hm t le_rfl).2.2
      have h4 := meas_at (F := fun j ω => center s P0 S0 (Φ ω) (Y ω) (min j t)) (fun j => (hm _ (min_le_right _ _)).2.1) (hm t le_rfl).2.2
      simp only [fun ω => min_eq_left (fresh_le (ℓ := ℓ) (φ := Φ ω) hs hP t)] at h3 h4
      have h5 : ∀ c, Measurable fun ω => ψ (hist b K skill pick (pay ω) t) c := fun c => meas_at (F := fun L _ => ψ L c) (fun _ => measurable_const) h1
      have h6 : ∀ c, Measurable fun ω => view s ℓ β P0 S0 ψ g (tale b K skill pick (pay ω) t) c := fun c => by
        simp only [view_tale hs hP]
        exact (meas_dot (h5 c) h4).add ((meas_dot (h5 c) (meas_mulVec h3 (h5 c))).sqrt.const_mul β)
      have h7 := meas_top (F := fun ω => view s ℓ β P0 S0 ψ g (tale b K skill pick (pay ω) t)) h6 a
      have e : ∀ ω, pick (tale b K skill pick (pay ω) t) = top (view s ℓ β P0 S0 ψ g (tale b K skill pick (pay ω) t)) := fun ω => congrFun hpick _
      simp only [e]; exact h7

/-- Pay that is tame for each want after each past is tame along the life. -/
theorem tame_life (tame : ∀ l a, Tame Pr (ℱ l.length) s (fun _ => g l a ⬝ᵥ θ) fun ω => pay ω l a) {t : ℕ} (h : Known ℱ b K skill pick pay t) :
    Tame Pr (ℱ t) s (fun ω => g (hist b K skill pick (pay ω) t) (did b K skill pick (pay ω) t) ⬝ᵥ θ) fun ω => came b K skill pick (pay ω) t := by
  intro x G mG
  let E : List W × W → Set Ω := fun j => {ω | (hist b K skill pick (pay ω) t, did b K skill pick (pay ω) t) = j}
  have mE : ∀ j, MeasurableSet (E j) := fun j => ℱ.le _ _ (known_pair h j)
  have hU : (⋃ j, E j) = Set.univ := by ext ω; simp [E]
  have hd : Pairwise (Function.onFun Disjoint E) := fun i j hij => Set.disjoint_left.2 fun ω h1 h2 => hij (h1.symm.trans h2)
  have split : ∀ F : Ω → ℝ≥0∞, ∫⁻ ω, F ω ∂Pr = ∑' j, ∫⁻ ω in E j, F ω ∂Pr := fun F => by rw [← lintegral_iUnion mE hd, hU, Measure.restrict_univ]
  rw [split, split]
  refine tsum_le_tsum fun j => ?_
  by_cases hj : j.1.length = t
  swap
  · have : E j = ∅ := by
      ext ω; simp only [E, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
      intro e; rw [← e] at hj; exact hj (hist_length t)
    simp [this]
  have T := tame j.1 j.2 x (fun ω => (E j).indicator G ω) (by
    rw [hj]
    let _ : MeasurableSpace Ω := ℱ t
    exact mG.indicator (known_pair h j))
  rw [← lintegral_indicator (mE j), ← lintegral_indicator (mE j)]
  refine le_trans (le_of_eq (lintegral_congr fun ω => ?_)) T
  by_cases hω : ω ∈ E j
  · have e : (hist b K skill pick (pay ω) t, did b K skill pick (pay ω) t) = j := hω
    have e1 : came b K skill pick (pay ω) t = pay ω j.1 j.2 := by rw [← e]; rfl
    have e2 : g (hist b K skill pick (pay ω) t) (did b K skill pick (pay ω) t) = g j.1 j.2 := by rw [← e]
    simp only [Set.indicator_of_mem hω, e1, e2]
  · simp only [Set.indicator_of_notMem hω, zero_mul]

/-- **The memory is right with noise and a floor.** With chance `1 - 2 δ`, at all times at once: the estimate is within `β` widths, and exploring has paid no less than its means but for `Z`. `β` and `Z` do not depend on the number of wants. -/
theorem noisy_memory [Nonempty k] {H : ℕ} {Λ Z δ : ℝ} (hs : 0 < s) (hP : P0.PosDef) (mpay : ∀ l a, Measurable[ℱ (l.length + 1)] fun ω => pay ω l a) (tame : ∀ l a, Tame Pr (ℱ l.length) s (fun _ => g l a ⬝ᵥ θ) fun ω => pay ω l a)
    (hpick : pick = learner s ℓ β P0 S0 ψ g) (hL0 : 0 ≤ Λ) (hL : ∀ l a, g l a ⬝ᵥ g l a ≤ Λ) (hδ : 0 < δ) (hδ1 : δ ≤ 1)
    (hβ : √(Belief.energy P0 S0 θ + room s Λ H P0 + 2 * Real.log (1 / δ)) ≤ β) (hZ : √(2 * s * H * Real.log (1 / δ)) ≤ Z) :
    let φ : Ω → ℕ → k → ℝ := fun ω t => g (hist b K skill pick (pay ω) t) (did b K skill pick (pay ω) t)
    Pr {ω | ¬ (Sure β (cov s P0 (φ ω)) (center s P0 S0 (φ ω) (came b K skill pick (pay ω))) θ H ∧
      ∀ x ≤ H, ∑ t ∈ range x, (φ ω t ⬝ᵥ θ - came b K skill pick (pay ω) t) ≤ Z)} ≤ ENNReal.ofReal (2 * δ) := by
  intro φ
  have hk := known (b := b) (K := K) (skill := skill) (ℓ := ℓ) (β := β) (S0 := S0) (ψ := ψ) (g := g) hs hP mpay hpick
  have mφ : ∀ t, Measurable[ℱ t] fun ω => φ ω t := fun t => known_feat (hk t)
  have my : ∀ t, Measurable[ℱ (t + 1)] fun ω => came b K skill pick (pay ω) t := fun t => known_came mpay (hk t)
  have h1 := sure_tame (S0 := S0) (θ := θ) (y := fun ω t => came b K skill pick (pay ω) t) mφ my hs hP hδ H fun t _ => tame_life tame (hk t)
  have h2 := sum_tame (m := fun ω t => φ ω t ⬝ᵥ θ) (y := fun ω t => came b K skill pick (pay ω) t) (fun t => by let _ : MeasurableSpace Ω := ℱ t; exact meas_dot (mφ t) measurable_const) my hs (fun _ => True) hδ hδ1 H
    fun t _ => tame_life tame (hk t)
  rw [two_mul, ENNReal.ofReal_add hδ.le hδ.le]
  refine le_trans (measure_mono ?_) ((measure_union_le _ _).trans (add_le_add h1 h2))
  intro ω hω
  by_contra hno
  rw [Set.mem_union, not_or] at hno
  obtain ⟨n1, n2⟩ := hno
  refine hω ⟨fun n hn x => ?_, fun x hx => ?_⟩
  · have h3 : Belief.energy (cov s P0 (φ ω) n) (center s P0 S0 (φ ω) (came b K skill pick (pay ω)) n) θ < Belief.energy P0 S0 θ + (Real.log P0.det - Real.log (cov s P0 (φ ω) n).det) + 2 * Real.log (1 / δ) :=
      not_le.1 fun h => n1 ⟨n, hn, h⟩
    have h4 : Real.log P0.det - Real.log (cov s P0 (φ ω) n).det ≤ room s Λ H P0 := by
      have a1 := bits_le (φ := φ ω) hs hP hL0 (fun t => hL _ _) H
      have a2 : Real.log P0.det - Real.log (cov s P0 (φ ω) n).det ≤ Real.log P0.det - Real.log (cov s P0 (φ ω) H).det := by
        rw [← bits hs hP, ← bits hs hP]
        exact sum_le_sum_of_subset_of_nonneg (range_mono hn) fun t _ _ => bit_nonneg hs hP t
      linarith
    exact (off_le (cov_pos hs hP n) _ _ _).trans (mul_le_mul_of_nonneg_right ((Real.sqrt_le_sqrt (by linarith)).trans hβ) (width_nonneg _ _))
  · exact (not_lt.1 fun h => n2 ⟨x, hx, by simpa only [ite_true] using h⟩).trans hZ

/-- No single pay is off by more than `η`, but for a chance that falls like that of a normal draw. -/
theorem tame_tail {Ω : Type*} {𝒢 : MeasurableSpace Ω} {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} [IsProbabilityMeasure Pr] {m y : Ω → ℝ} (mm : Measurable m) (my : Measurable y) (T : Tame Pr 𝒢 s m y) (hs : 0 < s) {η : ℝ} (hη : 0 ≤ η) : Pr {ω | η < |y ω - m ω|} ≤ ENNReal.ofReal (2 * Real.exp (-(η ^ 2 / (2 * s)))) := by
  have side : ∀ x : ℝ, |x| = η / s → Pr {ω | η * (η / s) < x * (y ω - m ω)} ≤ ENNReal.ofReal (Real.exp (-(η ^ 2 / (2 * s)))) := fun x hx => by
    have h := T x (fun _ => 1) (@measurable_const _ _ _ 𝒢 _)
    simp only [one_mul, lintegral_one, measure_univ] at h
    have hx2 : x ^ 2 = (η / s) ^ 2 := by rw [← sq_abs, hx]
    have h1 := meas_ge_le_lintegral_div (μ := Pr) (f := fun ω => ENNReal.ofReal (Real.exp (x * (y ω - m ω) - x ^ 2 * s / 2)))
      (((((my.sub mm).const_mul x).sub_const (x ^ 2 * s / 2)).exp).ennreal_ofReal.aemeasurable) (ε := ENNReal.ofReal (Real.exp (η ^ 2 / (2 * s)))) (ENNReal.ofReal_pos.2 (Real.exp_pos _)).ne' ENNReal.ofReal_ne_top
    refine (measure_mono fun ω hω => ?_).trans (h1.trans ?_)
    · refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
      have hω' : η * (η / s) < x * (y ω - m ω) := hω
      rw [hx2]
      have : η * (η / s) - (η / s) ^ 2 * s / 2 = η ^ 2 / (2 * s) := by field_simp; ring
      linarith
    · refine (ENNReal.div_le_div_right h _).trans_eq ?_
      rw [← ENNReal.ofReal_one, ← ENNReal.ofReal_div_of_pos (Real.exp_pos _), Real.exp_neg, one_div]
  have hη' : 0 ≤ η / s := div_nonneg hη hs.le
  rcases hη.eq_or_lt with h0 | hpos
  · rw [← h0]; simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div, neg_zero, Real.exp_zero, mul_one]
    exact prob_le_one.trans (by rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal one_le_two)
  have hp : 0 < η / s := div_pos hpos hs
  rw [two_mul, ENNReal.ofReal_add (Real.exp_nonneg _) (Real.exp_nonneg _)]
  refine (measure_mono ?_).trans ((measure_union_le _ _).trans (add_le_add (side (η / s) (abs_of_nonneg hη')) (side (-(η / s)) (by rw [abs_neg, abs_of_nonneg hη']))))
  intro ω hω
  rcases lt_abs.1 (show η < |y ω - m ω| from hω) with h | h
  · left; show η * (η / s) < η / s * (y ω - m ω); rw [mul_comm]; exact mul_lt_mul_of_pos_left h hp
  · right; show η * (η / s) < -(η / s) * (y ω - m ω)
    have := mul_lt_mul_of_pos_left h hp
    linarith

/-- A mean plus a normal draw independent of the past is tame, for any want after any past: the hypothesis `tame` below holds for the draws of `review/NoiseExists.lean`. -/
theorem tame_indep (hs : 0 < s) {u : ℕ → Ω → ℝ} (mu : ∀ t, Measurable (u t)) (ind : ∀ t, @IndepFun Ω Ω ℝ mΩ (ℱ t) _ id (u t) Pr) (law : ∀ t, Pr.map (u t) = volume.withDensity fun x => ENNReal.ofReal (Belief.normal 0 s x)) (l : List W) (a : W) :
    Tame Pr (ℱ l.length) s (fun _ => g l a ⬝ᵥ θ) fun ω => g l a ⬝ᵥ θ + u l.length ω :=
  tame_of_noisy (𝒢 := fun t => ℱ t) (φ := fun _ _ => g l a) hs (fun t => @measurable_const _ _ _ (ℱ t) _) (noisy_of_indep (𝒢 := fun t => ℱ t) (fun t => ℱ.le t) (fun t => @measurable_const _ _ _ (ℱ t) _) mu ind law) l.length

/-- The chance that some explored episode is off by more than `η`. -/
theorem all_near (hs : 0 < s) (mpay : ∀ l a, Measurable[ℱ (l.length + 1)] fun ω => pay ω l a) (tame : ∀ l a, Tame Pr (ℱ l.length) s (fun _ => g l a ⬝ᵥ θ) fun ω => pay ω l a) (hk : ∀ t, Known ℱ b K skill pick pay t) {η : ℝ} (hη : 0 ≤ η) (N : ℕ) :
    Pr {ω | ∃ x < N, η < |came b K skill pick (pay ω) x - g (hist b K skill pick (pay ω) x) (did b K skill pick (pay ω) x) ⬝ᵥ θ|} ≤ ENNReal.ofReal (N * (2 * Real.exp (-(η ^ 2 / (2 * s))))) := by
  have h1 : ∀ x, Pr {ω | η < |came b K skill pick (pay ω) x - g (hist b K skill pick (pay ω) x) (did b K skill pick (pay ω) x) ⬝ᵥ θ|} ≤ ENNReal.ofReal (2 * Real.exp (-(η ^ 2 / (2 * s)))) := fun x =>
    tame_tail (Pr := Pr) (𝒢 := ℱ x) (meas_dot ((known_feat (hk x)).mono (ℱ.le _) le_rfl) measurable_const) ((known_came mpay (hk x)).mono (ℱ.le _) le_rfl) (tame_life tame (hk x)) hs hη
  have e : {ω | ∃ x < N, η < |came b K skill pick (pay ω) x - g (hist b K skill pick (pay ω) x) (did b K skill pick (pay ω) x) ⬝ᵥ θ|} =
      ⋃ x ∈ range N, {ω | η < |came b K skill pick (pay ω) x - g (hist b K skill pick (pay ω) x) (did b K skill pick (pay ω) x) ⬝ᵥ θ|} := by ext ω; simp
  rw [e]
  refine (measure_biUnion_finset_le _ _).trans ((sum_le_sum fun x _ => h1 x).trans_eq ?_)
  rw [sum_const, card_range, nsmul_eq_mul, ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]

/-- What noise does to one life, in one outcome: all pays within `η` of their means `m`, which lie between 0 and `p`, and exploring never more than `Z` behind its means. -/
lemma pathwise {v : ℕ → ℝ} {N n0 : ℕ} {α C κ p Z η : ℝ} {y z m : ℕ → ℝ} (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hη : 0 ≤ η) (hκ : η ≤ κ) (hm : ∀ x, 0 ≤ m x ∧ m x ≤ p) (near : ∀ x < N, |y x - m x| ≤ η) (hz : ∀ t, -η ≤ z t)
    (sum : ∀ x ≤ N - n0, ∑ t ∈ range x, (m t - y t) ≤ Z) (hn : Begins v N α C n0) (hp : reach v N n0 ≤ p) (low : (1 + α) * Z ≤ C + α * ∑ i ∈ range n0, v (i + 1) ∨ ∀ x, 0 ≤ y x) :
    (∑ i ∈ range N, v (i + 1) ≤ (1 + α) * (life v N α C κ y z N).got + C + (1 + α) * η) ∧
    ∀ {A : ℕ → ℝ} {L : ℝ}, (∀ x ≤ N - n0, A x - L ≤ ∑ i ∈ range x, y i) → Covers v N α C n0 A L p → (life v N α C κ y z N).got = ∑ i ∈ range n0, v (i + 1) + ∑ i ∈ range (N - n0), y i := by
  have hE : 0 ≤ ∑ i ∈ range n0, v (i + 1) := sum_nonneg fun k _ => sure_nonneg hv h0 _
  refine ⟨safe_neg hv h0 hα hC hη (fun x hx => by have := (abs_le.1 (near x hx)).1; linarith [(hm x).1]) hz fun _ s => rule_affords hv h0 hα s, fun {A L} behind cov => ?_⟩
  refine (stays_noise hv h0 hα hC hn hp (fun x hx => by have := (abs_le.1 (near x (by omega))).2; linarith [(hm x).2]) (fun x hx => ?_) behind cov).1
  rcases low with low | low
  · have h1 := sum x (by omega)
    rw [sum_sub_distrib] at h1
    have h2 : 0 ≤ ∑ t ∈ range x, m t := sum_nonneg fun t _ => (hm t).1
    have h3 := mul_le_mul_of_nonneg_left (by linarith : -Z ≤ ∑ i ∈ range x, y i) (by linarith : 0 ≤ 1 + α)
    linarith
  · have h1 := mul_nonneg (by linarith : 0 ≤ 1 + α) (sum_nonneg fun i (_ : i ∈ range x) => low i)
    have h2 := mul_nonneg hα hE
    linarith

lemma base_noise {H : ℕ} {Z : ℝ} {φ : ℕ → k → ℝ} {y : ℕ → ℝ} {fl : ℕ → Prop} (hm : ∀ t, 0 ≤ φ t ⬝ᵥ θ) (h : ∀ x ≤ H, ∑ t ∈ range x, (φ t ⬝ᵥ θ - y t) ≤ Z) : ∀ x ≤ H, ∑ t ∈ range x, (base fl φ t ⬝ᵥ θ - y t) ≤ Z := fun x hx =>
  (sum_le_sum fun t _ => by
    unfold base; split_ifs
    · rw [zero_dotProduct]; linarith [hm t]
    · exact le_rfl).trans (h x hx)

variable {v : ℕ → ℝ} {N n0 : ℕ} {α C κ p X Λ Z δ η ε : ℝ} {z : Ω → ℕ → ℝ}

/-- **One life with noise, for wants that stay as they are.** Finitely many wants whose mean pay `q a ⬝ᵥ θ` is between 0 and `p`, noise that is tame of size `s` (normal, or any bounded pay), an earner without noise, the floor's episodes written into the memory. `near`: with chance `1 - ε` no pay is off by more than `η`, and finds are credited `κ ≥ η` less.
With chance `1 - 2 δ - ε`: `(i)` never practising makes at most `(1 + α)` times as much, plus `C + (1 + α) η`; `(ii')` where the allowance covers what is open, the life is within `lost` of `N` episodes of any want. The rule, `β` and `lost` do not know how many wants there are, and the rule does not know `θ`. -/
theorem noisy_life [Nonempty k] {q : W → k → ℝ} (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hn : Begins v N α C n0) (hp : reach v N n0 ≤ p)
    (hs : 0 < s) (hP : P0.PosDef) (hℓ : 0 < ℓ) (mpay : ∀ l a, Measurable[ℱ (l.length + 1)] fun ω => pay ω l a) (tame : ∀ l a, Tame Pr (ℱ l.length) s (fun _ => q a ⬝ᵥ θ) fun ω => pay ω l a)
    (hpick : pick = learner s ℓ β P0 S0 (fun _ => q) fun _ => q) (hq : ∀ a, 0 ≤ q a ⬝ᵥ θ ∧ q a ⬝ᵥ θ ≤ p) (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ) (hL0 : 0 ≤ Λ) (hδ : 0 < δ) (hδ1 : δ ≤ 1)
    (hβ : √(Belief.energy P0 S0 θ + room s Λ (N - n0) P0 + 2 * Real.log (1 / δ)) ≤ β) (hZ : √(2 * s * (N - n0 : ℕ) * Real.log (1 / δ)) ≤ Z) (hη : 0 ≤ η) (hκ : η ≤ κ) (hz : ∀ ω t, -η ≤ z ω t)
    (low : (1 + α) * Z ≤ C + α * ∑ i ∈ range n0, v (i + 1) ∨ ∀ ω l a, 0 ≤ pay ω l a) (near : Pr {ω | ∃ x < N, η < |came b K skill pick (pay ω) x - q (did b K skill pick (pay ω) x) ⬝ᵥ θ|} ≤ ENNReal.ofReal ε) (hε : 0 ≤ ε) :
    Pr {ω | ¬ ((∑ i ∈ range N, v (i + 1) ≤ (1 + α) * (agent v N α C κ b K skill pick (pay ω) (z ω) N).got + C + (1 + α) * η) ∧
      ∀ a, Covers v N α C n0 (fun x => (x - (x / b : ℕ)) * (q a ⬝ᵥ θ)) (lost s ℓ β X Λ 0 0 Z P0 (N - n0)) p →
        N * (q a ⬝ᵥ θ) ≤ (agent v N α C κ b K skill pick (pay ω) (z ω) N).got + lost s ℓ β X Λ 0 0 Z P0 (N - n0) + (n0 + ((N - n0) / b : ℕ)) * (q a ⬝ᵥ θ))} ≤ ENNReal.ofReal (2 * δ + ε) := by
  have hm := noisy_memory (H := N - n0) (b := b) (K := K) (skill := skill) (ψ := fun _ => q) (g := fun _ => q) hs hP mpay tame hpick hL0 (fun _ => hL) hδ hδ1 hβ hZ
  rw [ENNReal.ofReal_add (by linarith) hε]
  refine (measure_mono ?_).trans ((measure_union_le _ _).trans (add_le_add hm near))
  intro ω hω
  by_contra hno
  rw [Set.mem_union, not_or] at hno
  obtain ⟨sure, noise⟩ := not_not.1 hno.1
  have hnear : ∀ x < N, |came b K skill pick (pay ω) x - q (did b K skill pick (pay ω) x) ⬝ᵥ θ| ≤ η := fun x hx => not_lt.1 fun h => hno.2 ⟨x, hx, h⟩
  obtain ⟨p1, p2⟩ := pathwise (κ := κ) (m := fun t => q (did b K skill pick (pay ω) t) ⬝ᵥ θ) hv h0 hα hC hη hκ (fun x => hq _) hnear (hz ω) noise hn hp (low.imp_right fun h x => h _ _ _)
  refine hω ⟨p1, fun a hc => ?_⟩
  have hβ0 : 0 ≤ β := (Real.sqrt_nonneg _).trans hβ
  have h1 := still_behind hs hP hℓ hβ0 (learner_still hs hP hpick hX hL sure (base_noise (fun t => (hq _).1) noise)) a
  have mc : ∀ x, (((range x).filter fun t => ¬ onFloor b t).card : ℝ) = x - (x / b : ℕ) := memory_count b
  simp only [mc] at h1
  have h2 := p2 h1 hc
  have h3 := h1 _ le_rfl
  have h4 : 0 ≤ ∑ k ∈ range n0, v (k + 1) := sum_nonneg fun k _ => sure_nonneg hv h0 _
  rw [h2]; rw [Nat.cast_sub hn.1.le] at h3; linarith

/-- `noisy_life` with normal noise, and any other tame noise: `ε = 2 N exp(-η² / (2 s))`. -/
theorem noisy_life_normal [Nonempty k] {q : W → k → ℝ} (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hn : Begins v N α C n0) (hp : reach v N n0 ≤ p)
    (hs : 0 < s) (hP : P0.PosDef) (hℓ : 0 < ℓ) (mpay : ∀ l a, Measurable[ℱ (l.length + 1)] fun ω => pay ω l a) (tame : ∀ l a, Tame Pr (ℱ l.length) s (fun _ => q a ⬝ᵥ θ) fun ω => pay ω l a)
    (hpick : pick = learner s ℓ β P0 S0 (fun _ => q) fun _ => q) (hq : ∀ a, 0 ≤ q a ⬝ᵥ θ ∧ q a ⬝ᵥ θ ≤ p) (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ) (hL0 : 0 ≤ Λ) (hδ : 0 < δ) (hδ1 : δ ≤ 1)
    (hβ : √(Belief.energy P0 S0 θ + room s Λ (N - n0) P0 + 2 * Real.log (1 / δ)) ≤ β) (hZ : √(2 * s * (N - n0 : ℕ) * Real.log (1 / δ)) ≤ Z) (hη : 0 ≤ η) (hκ : η ≤ κ) (hz : ∀ ω t, -η ≤ z ω t) (low : (1 + α) * Z ≤ C + α * ∑ i ∈ range n0, v (i + 1)) :
    Pr {ω | ¬ ((∑ i ∈ range N, v (i + 1) ≤ (1 + α) * (agent v N α C κ b K skill pick (pay ω) (z ω) N).got + C + (1 + α) * η) ∧
      ∀ a, Covers v N α C n0 (fun x => (x - (x / b : ℕ)) * (q a ⬝ᵥ θ)) (lost s ℓ β X Λ 0 0 Z P0 (N - n0)) p →
        N * (q a ⬝ᵥ θ) ≤ (agent v N α C κ b K skill pick (pay ω) (z ω) N).got + lost s ℓ β X Λ 0 0 Z P0 (N - n0) + (n0 + ((N - n0) / b : ℕ)) * (q a ⬝ᵥ θ))} ≤ ENNReal.ofReal (2 * δ + N * (2 * Real.exp (-(η ^ 2 / (2 * s))))) :=
  noisy_life hv h0 hα hC hn hp hs hP hℓ mpay tame hpick hq hX hL hL0 hδ hδ1 hβ hZ hη hκ hz (.inl low) (all_near (g := fun _ => q) hs mpay tame (known hs hP mpay hpick) hη N) (by positivity)

/-- **Bounded pay**: any law on `[0, p1]` with mean `q a ⬝ᵥ θ` given the past, with `s = p1²`, `κ ≥ p1`, and nothing asked of `C`. -/
theorem noisy_life_bounded [Nonempty k] {q : W → k → ℝ} {p1 : ℝ} (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hn : Begins v N α C n0) (hp : reach v N n0 ≤ p) (hp1 : 0 < p1)
    (hP : P0.PosDef) (hℓ : 0 < ℓ) (mpay : ∀ l a, Measurable[ℱ (l.length + 1)] fun ω => pay ω l a) (hpay : ∀ ω l a, 0 ≤ pay ω l a ∧ pay ω l a ≤ p1)
    (mean : ∀ l a (G : Ω → ℝ≥0∞), Measurable[ℱ l.length] G → ∫⁻ ω, G ω * ENNReal.ofReal (pay ω l a) ∂Pr = ∫⁻ ω, G ω * ENNReal.ofReal (q a ⬝ᵥ θ) ∂Pr)
    (hpick : pick = learner (p1 ^ 2) ℓ β P0 S0 (fun _ => q) fun _ => q) (hq : ∀ a, 0 ≤ q a ⬝ᵥ θ ∧ q a ⬝ᵥ θ ≤ p) (hq1 : ∀ a, q a ⬝ᵥ θ ≤ p1) (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ) (hL0 : 0 ≤ Λ) (hδ : 0 < δ) (hδ1 : δ ≤ 1)
    (hβ : √(Belief.energy P0 S0 θ + room (p1 ^ 2) Λ (N - n0) P0 + 2 * Real.log (1 / δ)) ≤ β) (hZ : √(2 * p1 ^ 2 * (N - n0 : ℕ) * Real.log (1 / δ)) ≤ Z) (hκ : p1 ≤ κ) (hz : ∀ ω t, 0 ≤ z ω t) :
    Pr {ω | ¬ ∀ a, Covers v N α C n0 (fun x => (x - (x / b : ℕ)) * (q a ⬝ᵥ θ)) (lost (p1 ^ 2) ℓ β X Λ 0 0 Z P0 (N - n0)) p →
        N * (q a ⬝ᵥ θ) ≤ (agent v N α C κ b K skill pick (pay ω) (z ω) N).got + lost (p1 ^ 2) ℓ β X Λ 0 0 Z P0 (N - n0) + (n0 + ((N - n0) / b : ℕ)) * (q a ⬝ᵥ θ)} ≤ ENNReal.ofReal (2 * δ) := by
  have h := noisy_life (z := z) (b := b) (K := K) (skill := skill) (ε := 0) hv h0 hα hC hn hp (by positivity) hP hℓ mpay (fun l a => tame_of_bounded (Pr := Pr) (𝒢 := ℱ l.length) (ℱ.le _) hp1 (@measurable_const _ _ _ (ℱ l.length) _) ((mpay l a).mono (ℱ.le _) le_rfl) (fun ω => hpay ω l a) (fun _ => ⟨(hq a).1, hq1 a⟩) (mean l a))
    hpick hq hX hL hL0 hδ hδ1 hβ hZ hp1.le hκ (fun ω t => by linarith [hz ω t]) (.inr fun ω l a => (hpay ω l a).1) (by
      refine (measure_mono_null (t := ∅) (fun ω h => ?_) measure_empty).trans_le zero_le
      obtain ⟨x, _, h⟩ := h
      have h1 : 0 ≤ came b K skill pick (pay ω) x ∧ came b K skill pick (pay ω) x ≤ p1 := hpay ω _ _
      have h2 := (hq (did b K skill pick (pay ω) x)).1
      have h3 := hq1 (did b K skill pick (pay ω) x)
      exact absurd h (not_lt.2 (abs_le.2 ⟨by linarith, by linarith⟩))) le_rfl
  rw [add_zero] at h
  exact (measure_mono fun ω hω => by intro h2; exact hω h2.2).trans h

/-- **One life with noise, for wants that practice changes**, the floor's practice included. `planned`: the features of the pay to come. The same rule, with chance `1 - 2 δ - ε` at once for all wants `a` and all bounds `D` on the promises that hold in the outcome: the life is within `lost` of staying with `a` in all the memory's episodes. -/
theorem noisy_growth [Nonempty k] {Z' : Type*} {mv : ℕ → Z' → W → Z'} {f : ℕ → Z' → W → k → ℝ} {z0 : Z'} {c : ℝ} (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hn : Begins v N α C n0) (hp : reach v N n0 ≤ p)
    (hs : 0 < s) (hP : P0.PosDef) (hℓ : 0 < ℓ) (mpay : ∀ l a, Measurable[ℱ (l.length + 1)] fun ω => pay ω l a) (tame : ∀ l a, Tame Pr (ℱ l.length) s (fun _ => f l.length (after' mv z0 l) a ⬝ᵥ θ) fun ω => pay ω l a)
    (hpick : pick = learner s ℓ β P0 S0 (fun l => planned mv f b K skill (N - n0 - l.length) l.length (after' mv z0 l)) fun l => f l.length (after' mv z0 l)) (hq : ∀ t x a, 0 ≤ f t x a ⬝ᵥ θ ∧ f t x a ⬝ᵥ θ ≤ p)
    (hX : ∀ t x a, f t x a ⬝ᵥ P0 *ᵥ f t x a ≤ X) (hL : ∀ t x a, f t x a ⬝ᵥ f t x a ≤ Λ) (hL0 : 0 ≤ Λ) (hδ : 0 < δ) (hδ1 : δ ≤ 1) (hc0 : 0 ≤ c)
    (hc : ∀ t < N - n0, ¬ onFloor b t → ∀ x a a', planned mv f b K skill (N - n0 - t) t x a ⬝ᵥ θ - planned mv f b K skill (N - n0 - (t + 1)) (t + 1) (mv t x a') a ⬝ᵥ θ ≤ f t x a' ⬝ᵥ θ + c)
    (hβ : √(Belief.energy P0 S0 θ + room s Λ (N - n0) P0 + 2 * Real.log (1 / δ)) ≤ β) (hZ : √(2 * s * (N - n0 : ℕ) * Real.log (1 / δ)) ≤ Z) (hη : 0 ≤ η) (hκ : η ≤ κ) (hz : ∀ ω t, -η ≤ z ω t)
    (low : (1 + α) * Z ≤ C + α * ∑ i ∈ range n0, v (i + 1) ∨ ∀ ω l a, 0 ≤ pay ω l a)
    (near : Pr {ω | ∃ x < N, η < |came b K skill pick (pay ω) x - f (hist b K skill pick (pay ω) x).length (after' mv z0 (hist b K skill pick (pay ω) x)) (did b K skill pick (pay ω) x) ⬝ᵥ θ|} ≤ ENNReal.ofReal ε) (hε : 0 ≤ ε) :
    let φ : Ω → ℕ → k → ℝ := fun ω t => f (hist b K skill pick (pay ω) t).length (after' mv z0 (hist b K skill pick (pay ω) t)) (did b K skill pick (pay ω) t)
    let ψ : Ω → ℕ → W → k → ℝ := fun ω t => planned mv f b K skill (N - n0 - (hist b K skill pick (pay ω) t).length) (hist b K skill pick (pay ω) t).length (after' mv z0 (hist b K skill pick (pay ω) t))
    Pr {ω | ¬ ∀ a D, 0 ≤ D → (∀ t < N - n0, owed s ℓ β c 0 P0 (ψ ω) (φ ω) (fun t a => ψ ω t a ⬝ᵥ θ) (wants b K skill pick (pay ω)) (center s P0 S0 (φ ω) (came b K skill pick (pay ω))) a t ≤ D) →
        Covers v N α C n0 (fun x => ψ ω 0 a ⬝ᵥ θ - ψ ω x a ⬝ᵥ θ) (lost s ℓ β X Λ D 0 Z P0 (N - n0)) p →
        ∑ i ∈ range n0, v (i + 1) + planned mv f b K skill (N - n0) 0 z0 a ⬝ᵥ θ ≤ (agent v N α C κ b K skill pick (pay ω) (z ω) N).got + lost s ℓ β X Λ D 0 Z P0 (N - n0)} ≤ ENNReal.ofReal (2 * δ + ε) := by
  intro φ ψ
  have hm := noisy_memory (H := N - n0) (b := b) (K := K) (skill := skill) (g := fun l => f l.length (after' mv z0 l)) hs hP mpay tame hpick hL0 (fun _ => hL _ _) hδ hδ1 hβ hZ
  rw [ENNReal.ofReal_add (by linarith) hε]
  refine (measure_mono ?_).trans ((measure_union_le _ _).trans (add_le_add hm near))
  intro ω hω
  by_contra hno
  rw [Set.mem_union, not_or] at hno
  obtain ⟨sure, noise⟩ := not_not.1 hno.1
  have hnear : ∀ x < N, |came b K skill pick (pay ω) x - φ ω x ⬝ᵥ θ| ≤ η := fun x hx => not_lt.1 fun h => hno.2 ⟨x, hx, h⟩
  obtain ⟨-, p2⟩ := pathwise (κ := κ) (m := fun t => φ ω t ⬝ᵥ θ) hv h0 hα hC hη hκ (fun x => hq _ _ _) hnear (hz ω) noise hn hp (low.imp_right fun h x => h _ _ _)
  refine hω fun a D hD promise hcov => ?_
  have hβ0 : 0 ≤ β := (Real.sqrt_nonneg _).trans hβ
  have h := learner_right (a := a) hs hP hpick hX hL hc0 hc hD sure (base_noise (fun t => (hq _ _ _).1) noise) promise
  have h1 := linear_behind hs hP hℓ hβ0 h
  have h2 := p2 h1 hcov
  have h3 := h1 _ le_rfl
  have h4 : ψ ω (N - n0) a = 0 := h.lived.last a
  have h5 : ψ ω 0 a = planned mv f b K skill (N - n0) 0 z0 a := rfl
  change ψ ω 0 a ⬝ᵥ θ - ψ ω (N - n0) a ⬝ᵥ θ - _ ≤ _ at h3
  rw [h4, zero_dotProduct, h5] at h3
  rw [h2]; linarith

end Bamdp.OneLife

#print axioms Bamdp.OneLife.known
#print axioms Bamdp.OneLife.tame_life
#print axioms Bamdp.OneLife.noisy_memory
#print axioms Bamdp.OneLife.tame_tail
#print axioms Bamdp.OneLife.tame_indep
#print axioms Bamdp.OneLife.all_near
#print axioms Bamdp.OneLife.noisy_life
#print axioms Bamdp.OneLife.noisy_life_normal
#print axioms Bamdp.OneLife.noisy_life_bounded
#print axioms Bamdp.OneLife.noisy_growth
