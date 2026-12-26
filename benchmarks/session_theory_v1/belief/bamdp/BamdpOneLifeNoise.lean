import BamdpOneLifeChecks
import BamdpLifeTame

/-!
# One agent for one life, with noise

The memory's rule is `learner`: one function of what was explored and paid. Pay is `Tame`: its mean, given all that was known, is linear in known features, and it is no wilder than normal noise. Pay between 0 and `p` is (`tame_of_bounded`), normal noise is (`tame_of_noisy`).
**On average over the worlds** (`bayes_near`, `bayes_all`, `learns_all`, `bayes_late`), against any agent, told the world or not, with nothing like `one_want` assumed, and with ours one function in all worlds.
* Taken for granted: pay of a want is its share `ρ a n`, known, of a pay in the end that is linear in known features; practice of one want does nothing for another; pay lies in `[0, p1]`; what a rival gets for a find is at most what the best want pays in the mean.
* If the earner pays the same each time, that is all: every world is covered, those too in which no want is worth it, and `learns_all` gives an `N0` that does not depend on the prior. `review/CoinWorld.lean` has the class with nothing left to assume, in which who does not learn falls short.
* `N0` is large: for 10 wants, `α = 1 / 2` and an earner that pays half of the most, the bound needs about `3 · 10⁷` episodes, `4 · 10⁶` with its free numbers chosen well.
* A plain rule, try each want about `N^(2/3)` times and settle on the best, has the same guarantee in every world and for all `α` at once, from 43,678 episodes on in that example (by hand, THEORY.md), so the mean over worlds adds nothing here; and `u x ω t ≤ θ x a` leaves out a rival who keeps a lucky find that goes on paying.
* The promise is a factor `1 + α`, not nearness to the Bayes-optimal agent for a prior: where no want is worth it the rule does lose about that factor (computed, `review/CoinWorld.lean` worlds, job 47162).
* If the earner still rises, worlds whose best want lies between what it pays and what it can come to are left to the set `A`.
* `late_seen`: one episode behind, the rule reads no pay of the earner before it was paid. The price is two episodes.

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

/-! ### Wants that must be practised before they pay -/
section Ripe
variable {k W : Type*} [Fintype k] [DecidableEq k] {s ℓ β X Λ Z p G : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ} {H : ℕ} {q : W → k → ℝ} {φ : ℕ → k → ℝ} {w : ℕ → W} {S : ℕ → k → ℝ} {y : ℕ → ℝ} {fl : ℕ → Prop} {r : ℕ → ℝ}

lemma width_smul (P : Matrix k k ℝ) (x : k → ℝ) {c : ℝ} (hc : 0 ≤ c) : width P (c • x) = c * width P x := by
  unfold LifeList.width
  rw [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, ← mul_assoc, Real.sqrt_mul (mul_nonneg hc hc), Real.sqrt_mul_self hc]

/-- `still_behind` for wants that pay the share `r t ≤ 1` of what they pay in the end. The memory ranks them by what they pay in the end. What is not paid yet is lost once, and no promise is broken: there is no `D`. -/
theorem ripe_behind [Nonempty k] (hs : 0 < s) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β)
    (pick : ∀ t < H, ∀ b, q b ⬝ᵥ S (fresh s ℓ P0 φ t) + β * width (cov s P0 φ (fresh s ℓ P0 φ t)) (q b) ≤ q (w t) ⬝ᵥ S (fresh s ℓ P0 φ t) + β * width (cov s P0 φ (fresh s ℓ P0 φ t)) (q (w t)))
    (shown : ∀ t < H, ¬ fl t → φ t = r t • q (w t)) (hr : ∀ t, 0 ≤ r t ∧ r t ≤ 1) (sure : Sure β (cov s P0 φ) S θ H) (unit : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X) (size : ∀ t, φ t ⬝ᵥ φ t ≤ Λ)
    (noise : ∀ x ≤ H, ∑ t ∈ range x, (base fl φ t ⬝ᵥ θ - y t) ≤ Z) (debt : ∀ x ≤ H, ∑ t ∈ range x, (1 - r t) ≤ G) (hp : 0 ≤ p) {a : W} (ha : q a ⬝ᵥ θ ≤ p) :
    ∀ x ≤ H, ((range x).filter fun t => ¬ fl t).card * (q a ⬝ᵥ θ) - (lost s ℓ β X Λ 0 0 Z P0 H + G * p) ≤ ∑ t ∈ range x, y t := by
  intro x hx
  have hlearn := mul_le_mul_of_nonneg_left (learning (H := H) hs hP hℓ unit size hx) (mul_nonneg zero_le_two hβ)
  have key : ∀ t ∈ range x, (if ¬ fl t then q a ⬝ᵥ θ else 0) ≤ base fl φ t ⬝ᵥ θ + 2 * β * width (cov s P0 φ (fresh s ℓ P0 φ t)) (φ t) + (1 - r t) * p := fun t ht => by
    have ht := (mem_range.1 ht).trans_le hx
    obtain ⟨r0, r1⟩ := hr t
    have h9 : 0 ≤ (1 - r t) * p := mul_nonneg (sub_nonneg.2 r1) hp
    by_cases hf : fl t
    · simp only [base, hf, not_true_eq_false, ite_false, ite_true, zero_dotProduct, zero_add]
      exact add_nonneg (mul_nonneg (mul_nonneg zero_le_two hβ) (width_nonneg _ _)) h9
    · have h1 := pick t ht a
      have hr := (fresh_le (ℓ := ℓ) (φ := φ) hs hP t).trans ht.le
      have h2 := (abs_le.1 (sure _ hr (q a))).1
      have h3 := (abs_le.1 (sure _ hr (q (w t)))).2
      rw [dotProduct_sub] at h2 h3
      have h4 : q a ⬝ᵥ θ ≤ q (w t) ⬝ᵥ θ + 2 * β * width (cov s P0 φ (fresh s ℓ P0 φ t)) (q (w t)) := by linarith
      have h5 := mul_le_mul_of_nonneg_left h4 r0
      have h6 := mul_le_mul_of_nonneg_left ha (sub_nonneg.2 r1)
      have h7 : width (cov s P0 φ (fresh s ℓ P0 φ t)) (φ t) = r t * width (cov s P0 φ (fresh s ℓ P0 φ t)) (q (w t)) := by rw [shown t ht hf, width_smul _ _ r0]
      have h8 : φ t ⬝ᵥ θ = r t * (q (w t) ⬝ᵥ θ) := by rw [shown t ht hf, smul_dotProduct, smul_eq_mul]
      simp only [base, hf, not_false_eq_true, ite_true, ite_false]
      rw [h7, h8]; linarith
  have h1 := sum_le_sum key
  rw [← sum_filter, sum_const, nsmul_eq_mul, sum_add_distrib, sum_add_distrib, ← mul_sum, ← sum_mul] at h1
  have h2 := noise x hx
  rw [sum_sub_distrib] at h2
  have h3 := mul_le_mul_of_nonneg_right (debt x hx) hp
  rw [lost]; linarith

/-- Features of an episode of `a` after the wants `l`: the share that is ripe by own practice, of what it pays in the end. -/
noncomputable def ripe (ρ : W → ℕ → ℝ) (q : W → k → ℝ) (l : List W) (a : W) : k → ℝ := ρ a (l.count a) • q a

variable {ρ : W → ℕ → ℝ} {b K : ℕ} {skill : ℕ → W} {pick : List (W × ℝ) → W} {pay : List W → W → ℝ}

/-- A sum over episodes, sorted by want and by how often it was practised before. -/
lemma sum_counts [Fintype W] (h : W → ℕ → ℝ) : ∀ x, ∑ t ∈ range x, h (did b K skill pick pay t) ((hist b K skill pick pay t).count (did b K skill pick pay t)) = ∑ a, ∑ n ∈ range ((hist b K skill pick pay x).count a), h a n
  | 0 => by simp [hist, tale]
  | x + 1 => by
    have e : hist b K skill pick pay (x + 1) = did b K skill pick pay x :: hist b K skill pick pay x := rfl
    have h1 : ∀ a, ∑ n ∈ range ((hist b K skill pick pay (x + 1)).count a), h a n = ∑ n ∈ range ((hist b K skill pick pay x).count a), h a n + if did b K skill pick pay x = a then h a ((hist b K skill pick pay x).count a) else 0 := fun a => by
      rw [e, List.count_cons]
      by_cases h2 : did b K skill pick pay x = a
      · simp [h2, sum_range_succ]
      · simp [h2]
    rw [sum_range_succ, sum_counts h x, sum_congr rfl fun a _ => h1 a, sum_add_distrib, sum_ite_eq]
    simp

/-- Each want ripens once. -/
lemma debt_le [Fintype W] (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (hG : ∑ a, ∑ n ∈ range H, (1 - ρ a n) ≤ G) : ∀ x ≤ H, ∑ t ∈ range x, (1 - ρ (did b K skill pick pay t) ((hist b K skill pick pay t).count (did b K skill pick pay t))) ≤ G := fun x hx => by
  rw [sum_counts fun a n => 1 - ρ a n]
  refine (sum_le_sum fun a _ => sum_le_sum_of_subset_of_nonneg (range_mono ?_) fun n _ _ => sub_nonneg.2 (hρ a n).2).trans hG
  exact List.count_le_length.trans (by rw [hist_length]; exact hx)

end Ripe

/-! ### Every other agent in the same world -/
section Rival
variable {W Ω : Type*}

/-- What an agent can do with an episode: earn (`none`), use a saved find (`some none`), practise want `a` (`some (some a)`). -/
abbrev Act (W : Type*) := Option (Option W)

/-- The wants practised in the first `t` episodes, newest first. -/
def past (d : ℕ → Act W) : ℕ → List W
  | 0 => []
  | t + 1 => match d t with
    | some (some a) => a :: past d t
    | _ => past d t

/-- How often the agent earned in the first `t` episodes. -/
def owns (d : ℕ → Act W) : ℕ → ℕ
  | 0 => 0
  | t + 1 => owns d t + if d t = none then 1 else 0

/-- What episode `t` pays. The earner and the wants are those of `one_life`. `u t`: what a saved find pays in episode `t`. -/
def makes (v : ℕ → ℝ) (pay : List W → W → ℝ) (u : ℕ → ℝ) (d : ℕ → Act W) (t : ℕ) : ℝ := match d t with
  | none => v (owns d t + 1)
  | some none => u t
  | some (some a) => pay (past d t) a

/-- **Any agent**: what it does may depend on the world, on lots, on all that was paid so far, and on nothing that is drawn later. The Bayes-optimal agent and one that is told the world are such. `ℱ n`: what is known after `n` episodes of practice. -/
def Causal {mΩ : MeasurableSpace Ω} (ℱ : Filtration ℕ mΩ) (d : Ω → ℕ → Act W) : Prop := ∀ t (L : List W) c, MeasurableSet[ℱ L.length] {ω | past (d ω) t = L ∧ d ω t = c}

variable [Finite W] {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} [IsProbabilityMeasure Pr] {ℱ : Filtration ℕ mΩ} {d : Ω → ℕ → Act W} {v : ℕ → ℝ} {pay : Ω → List W → W → ℝ} {u : Ω → ℕ → ℝ}

lemma owns_le (d : ℕ → Act W) : ∀ t, owns d t ≤ t
  | 0 => le_rfl
  | t + 1 => by rw [owns]; have := owns_le d t; split_ifs <;> omega

lemma causal_do (h : Causal ℱ d) (t : ℕ) (c : Act W) : MeasurableSet {ω | d ω t = c} := by
  have : {ω | d ω t = c} = ⋃ L, {ω | past (d ω) t = L ∧ d ω t = c} := by ext ω; simp
  rw [this]; exact MeasurableSet.iUnion fun L => ℱ.le _ _ (h t L c)

lemma causal_owns (h : Causal ℱ d) : ∀ t, Measurable fun ω => owns (d ω) t
  | 0 => measurable_const
  | t + 1 => (causal_owns h t).add (Measurable.ite (causal_do h t none) measurable_const measurable_const)

lemma causal_makes (h : Causal ℱ d) (mpay : ∀ l a, Measurable fun ω => pay ω l a) (mu : ∀ t, Measurable fun ω => u ω t) (t : ℕ) : Measurable fun ω => makes v (pay ω) (u ω) (d ω) t := by
  have h1 := meas_at (m := mΩ) (J := (List W × Act W) × ℕ) (F := fun j ω => match j.1.2 with
      | none => v (j.2 + 1)
      | some none => u ω t
      | some (some a) => pay ω j.1.1 a) (fun j => by
    rcases j with ⟨⟨L, c⟩, n⟩
    rcases c with _ | _ | a
    · exact measurable_const
    · exact mu t
    · exact mpay L a) (τ := fun ω => ((past (d ω) t, d ω t), owns (d ω) t)) fun j => by
    have : {ω | ((past (d ω) t, d ω t), owns (d ω) t) = j} = {ω | past (d ω) t = j.1.1 ∧ d ω t = j.1.2} ∩ (fun ω => owns (d ω) t) ⁻¹' {j.2} := by ext ω; simp [Prod.ext_iff]
    rw [this]; exact (ℱ.le _ _ (h t _ _)).inter (causal_owns h t (measurableSet_singleton _))
  exact h1

/-- If neither the earner nor a find nor, in the mean and after any practice, a want pays more than `B`, then no agent makes more than `B` in the episode in the mean. -/
lemma makes_le (h : Causal ℱ d) {B : ℝ} {t : ℕ} (hv : ∀ n ≤ t, v (n + 1) ≤ B) (hu : ∀ ω, u ω t ≤ B)
    (mean : ∀ l a (F : Ω → ℝ≥0∞), Measurable[ℱ l.length] F → ∫⁻ ω, F ω * ENNReal.ofReal (pay ω l a) ∂Pr ≤ ∫⁻ ω, F ω * ENNReal.ofReal B ∂Pr) : ∫⁻ ω, ENNReal.ofReal (makes v (pay ω) (u ω) (d ω) t) ∂Pr ≤ ENNReal.ofReal B := by
  let E : List W × Act W → Set Ω := fun j => {ω | past (d ω) t = j.1 ∧ d ω t = j.2}
  have mE : ∀ j, MeasurableSet (E j) := fun j => ℱ.le _ _ (h t _ _)
  have hU : (⋃ j, E j) = Set.univ := by ext ω; simp [E]
  have hd : Pairwise (Function.onFun Disjoint E) := fun i j hij => Set.disjoint_left.2 fun ω h1 h2 => hij (Prod.ext (h1.1.symm.trans h2.1) (h1.2.symm.trans h2.2))
  have split : ∀ F : Ω → ℝ≥0∞, ∫⁻ ω, F ω ∂Pr = ∑' j, ∫⁻ ω in E j, F ω ∂Pr := fun F => by rw [← lintegral_iUnion mE hd, hU, Measure.restrict_univ]
  have hB : ∫⁻ _, ENNReal.ofReal B ∂Pr = ENNReal.ofReal B := by simp
  rw [← hB, split, split]
  refine tsum_le_tsum fun j => ?_
  obtain ⟨L, c⟩ := j
  rcases c with _ | _ | a
  · refine setLIntegral_mono' (mE _) fun ω hω => ENNReal.ofReal_le_ofReal ?_
    have e : d ω t = none := hω.2
    simp only [makes, e]; exact hv _ (owns_le _ _)
  · refine setLIntegral_mono' (mE _) fun ω hω => ENNReal.ofReal_le_ofReal ?_
    have e : d ω t = some none := hω.2
    simp only [makes, e]; exact hu ω
  · have hm := mean L a ((E (L, some (some a))).indicator fun _ => 1) (by
      let _ : MeasurableSpace Ω := ℱ L.length
      exact measurable_const.indicator (h t L _))
    rw [← lintegral_indicator (mE _), ← lintegral_indicator (mE _)]
    refine le_trans (le_of_eq (lintegral_congr fun ω => ?_)) (hm.trans (le_of_eq (lintegral_congr fun ω => ?_)))
    · by_cases hω : ω ∈ E (L, some (some a))
      · have e : d ω t = some (some a) := hω.2
        have e2 : past (d ω) t = L := hω.1
        simp only [Set.indicator_of_mem hω, makes, e, e2, one_mul]
      · simp only [Set.indicator_of_notMem hω, zero_mul]
    · by_cases hω : ω ∈ E (L, some (some a))
      · simp only [Set.indicator_of_mem hω, one_mul]
      · simp only [Set.indicator_of_notMem hω, zero_mul]

/-- What an agent makes in `N` episodes, in the mean. -/
noncomputable def value (Pr : Measure Ω) (v : ℕ → ℝ) (pay : Ω → List W → W → ℝ) (u : Ω → ℕ → ℝ) (d : Ω → ℕ → Act W) (N : ℕ) : ℝ≥0∞ := ∫⁻ ω, ∑ t ∈ range N, ENNReal.ofReal (makes v (pay ω) (u ω) (d ω) t) ∂Pr

lemma value_le (h : Causal ℱ d) (mpay : ∀ l a, Measurable fun ω => pay ω l a) (mu : ∀ t, Measurable fun ω => u ω t) {N : ℕ} {B : ℕ → ℝ} (hB : ∀ t < N, 0 ≤ B t) (hv : ∀ t < N, ∀ n ≤ t, v (n + 1) ≤ B t) (hu : ∀ ω, ∀ t < N, u ω t ≤ B t)
    (mean : ∀ t < N, ∀ l a (F : Ω → ℝ≥0∞), Measurable[ℱ l.length] F → ∫⁻ ω, F ω * ENNReal.ofReal (pay ω l a) ∂Pr ≤ ∫⁻ ω, F ω * ENNReal.ofReal (B t) ∂Pr) : value Pr v pay u d N ≤ ENNReal.ofReal (∑ t ∈ range N, B t) := by
  rw [value, lintegral_finsetSum _ fun t _ => (causal_makes h mpay mu t).ennreal_ofReal, ENNReal.ofReal_sum_of_nonneg fun t ht => hB t (mem_range.1 ht)]
  exact sum_le_sum fun t ht => makes_le h (hv t (mem_range.1 ht)) (fun ω => hu ω t (mem_range.1 ht)) (mean t (mem_range.1 ht))
end Rival

/-! ### Near every agent, on average over the worlds -/
section Near
variable {k W Ω : Type*} [Fintype k] [DecidableEq k] [Fintype W] [Nonempty W] {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} [IsProbabilityMeasure Pr] {ℱ : Filtration ℕ mΩ}
variable {ℓ β p1 X Λ G Z δ κ α C m : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ} {b K N n0 : ℕ} {skill : ℕ → W} {pay : Ω → List W → W → ℝ} {pick : List (W × ℝ) → W} {ρ : W → ℕ → ℝ} {q : W → k → ℝ} {v : ℕ → ℝ} {z u : Ω → ℕ → ℝ} {d : Ω → ℕ → Act W}

/-- **A world.** Pay of a want is drawn from `[0, p1]` by any law whose mean, given all that was known, is the share `ρ a n` that `n` practices of it have ripened, of `q a ⬝ᵥ θ`. -/
structure World (Pr : Measure Ω) (ℱ : Filtration ℕ mΩ) (ρ : W → ℕ → ℝ) (q : W → k → ℝ) (p1 : ℝ) (θ : k → ℝ) (pay : Ω → List W → W → ℝ) : Prop where
  known : ∀ l a, Measurable[ℱ (l.length + 1)] fun ω => pay ω l a
  bounds : ∀ ω l a, 0 ≤ pay ω l a ∧ pay ω l a ≤ p1
  mean : ∀ l a (F : Ω → ℝ≥0∞), Measurable[ℱ l.length] F → ∫⁻ ω, F ω * ENNReal.ofReal (pay ω l a) ∂Pr = ∫⁻ ω, F ω * ENNReal.ofReal (ripe ρ q l a ⬝ᵥ θ) ∂Pr

/-- `covers_near_all`, from what the life has made. -/
lemma near_all (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hn : n0 < N) {A y : ℕ → ℝ} {L p got : ℝ} (hp0 : 0 ≤ p) (hy : ∀ x, 0 ≤ y x) (hgot : got = ∑ i ∈ range n0, v (i + 1) + ∑ i ∈ range (N - n0), y i) (behind : ∀ x ≤ N - n0, A x - L ≤ ∑ i ∈ range x, y i)
    (afford : Covers v N α C n0 A L p) : N * p ≤ (1 + α) * got + C + n0 * p := by
  obtain ⟨H, hH⟩ : ∃ H, N - n0 = H + 1 := ⟨N - n0 - 1, by omega⟩
  have h2 := afford H (by omega)
  have h3 := behind H (by omega)
  rw [show N - (n0 + H + 2) = 0 by omega, Nat.cast_zero, mul_zero, add_zero] at h2
  rw [hgot, hH, sum_range_succ]
  have hE : 0 ≤ ∑ k ∈ range n0, v (k + 1) := sum_nonneg fun k _ => sure_nonneg hv h0 _
  have h4 := mul_le_mul_of_nonneg_left h3 (by linarith : 0 ≤ 1 + α)
  have h5 := mul_nonneg (by linarith : 0 ≤ 1 + α) (hy H)
  have h6 : (N : ℝ) = n0 + (H + 1) := by exact_mod_cast (by omega : N = n0 + (H + 1))
  rw [h6]; linarith

/-- In one world whose best want pays `m` in the end, at least what the earner can still come to: with chance `1 - 2 δ` the life makes, up to `1 + α`, more than `m` in every episode but `n0`. -/
theorem ripe_life [Nonempty k] (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hn : Begins v N α C n0) (hp1 : 0 < p1) (hP : P0.PosDef) (hℓ : 0 < ℓ) (world : World Pr ℱ ρ q p1 θ pay)
    (hpick : pick = learner (p1 ^ 2) ℓ β P0 S0 (fun _ => q) (ripe ρ q)) (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (hG : ∑ a, ∑ n ∈ range (N - n0), (1 - ρ a n) ≤ G) (hq : ∀ a, 0 ≤ q a ⬝ᵥ θ ∧ q a ⬝ᵥ θ ≤ m) {a0 : W} (ha0 : q a0 ⬝ᵥ θ = m) (hm1 : m ≤ p1)
    (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ) (hδ : 0 < δ) (hδ1 : δ ≤ 1) (hβ : √(Belief.energy P0 S0 θ + room (p1 ^ 2) Λ (N - n0) P0 + 2 * Real.log (1 / δ)) ≤ β) (hZ : √(2 * p1 ^ 2 * (N - n0 : ℕ) * Real.log (1 / δ)) ≤ Z)
    (hκ : p1 ≤ κ) (hz : ∀ ω t, 0 ≤ z ω t) (hp : reach v N n0 ≤ m) (cov : Covers v N α C n0 (fun x => (x - (x / b : ℕ)) * m) (lost (p1 ^ 2) ℓ β X Λ 0 0 Z P0 (N - n0) + G * m) m) :
    Pr {ω | ¬ N * m ≤ (1 + α) * (agent v N α C κ b K skill pick (pay ω) (z ω) N).got + C + n0 * m} ≤ ENNReal.ofReal (2 * δ) := by
  have hs : 0 < p1 ^ 2 := by positivity
  have hm0 : 0 ≤ m := (hq a0).1.trans (hq a0).2
  have hr : ∀ l a, 0 ≤ ripe ρ q l a ⬝ᵥ θ ∧ ripe ρ q l a ⬝ᵥ θ ≤ m := fun l a => by
    rw [ripe, smul_dotProduct, smul_eq_mul]
    exact ⟨mul_nonneg (hρ _ _).1 (hq a).1, (mul_le_of_le_one_left (hq a).1 (hρ _ _).2).trans (hq a).2⟩
  have small : ∀ {c x : ℝ}, 0 ≤ c → c ≤ 1 → 0 ≤ x → c * (c * x) ≤ x := fun {c x} h1 h2 h3 => (mul_le_of_le_one_left (mul_nonneg h1 h3) h2).trans (mul_le_of_le_one_left h3 h2)
  have hL' : ∀ l a, ripe ρ q l a ⬝ᵥ ripe ρ q l a ≤ Λ := fun l a => by
    rw [ripe, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
    exact (small (hρ _ _).1 (hρ _ _).2 (dotProduct_self_star_nonneg (q a))).trans (hL a)
  have hX' : ∀ l a, ripe ρ q l a ⬝ᵥ P0 *ᵥ ripe ρ q l a ≤ X := fun l a => by
    rw [ripe, mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
    exact (small (hρ _ _).1 (hρ _ _).2 (form_nonneg hP (q a))).trans (hX a)
  have hL0 : 0 ≤ Λ := (dotProduct_self_star_nonneg (q a0)).trans (hL a0)
  have tame : ∀ l a, Tame Pr (ℱ l.length) (p1 ^ 2) (fun _ => ripe ρ q l a ⬝ᵥ θ) fun ω => pay ω l a := fun l a =>
    tame_of_bounded (Pr := Pr) (𝒢 := ℱ l.length) (ℱ.le _) hp1 (@measurable_const _ _ _ (ℱ l.length) _) ((world.known l a).mono (ℱ.le _) le_rfl) (fun ω => world.bounds ω l a) (fun _ => ⟨(hr l a).1, (hr l a).2.trans hm1⟩) (world.mean l a)
  have hm := noisy_memory (H := N - n0) (b := b) (K := K) (skill := skill) (g := ripe ρ q) hs hP world.known tame hpick hL0 hL' hδ hδ1 hβ hZ
  refine (measure_mono fun ω hω => ?_).trans hm
  intro hno
  obtain ⟨sure, noise⟩ := hno
  refine hω ?_
  have hy : ∀ x, 0 ≤ came b K skill pick (pay ω) x ∧ came b K skill pick (pay ω) x ≤ p1 := fun x => world.bounds ω _ _
  let φ : ℕ → k → ℝ := fun t => ripe ρ q (hist b K skill pick (pay ω) t) (did b K skill pick (pay ω) t)
  obtain ⟨-, p2⟩ := pathwise (κ := κ) (z := z ω) (y := came b K skill pick (pay ω)) (m := fun t => φ t ⬝ᵥ θ) (η := p1) hv h0 hα hC hp1.le hκ (fun x => hr _ _)
    (fun x _ => abs_le.2 ⟨by linarith [(hy x).1, (hr (hist b K skill pick (pay ω) x) (did b K skill pick (pay ω) x)).2], by linarith [(hy x).2, (hr (hist b K skill pick (pay ω) x) (did b K skill pick (pay ω) x)).1]⟩)
    (fun t => by linarith [hz ω t]) noise hn hp (.inr fun x => (hy x).1)
  have h1 := ripe_behind (fl := onFloor b) (w := wants b K skill pick (pay ω)) (r := fun t => ρ (did b K skill pick (pay ω) t) ((hist b K skill pick (pay ω) t).count (did b K skill pick (pay ω) t))) (q := q) (φ := φ) hs hP hℓ ((Real.sqrt_nonneg _).trans hβ)
    (fun t _ a => learner_picks (ψ := fun _ => q) (g := ripe ρ q) hs hP hpick t a) (fun t _ h => by rw [← did_memory h]; rfl) (fun t => hρ _ _) sure (fun t => hX' _ _) (fun t => hL' _ _) (base_noise (fun t => (hr _ _).1) noise) (debt_le hρ hG) hm0 ha0.le
  have mc : ∀ x, (((range x).filter fun t => ¬ onFloor b t).card : ℝ) = x - (x / b : ℕ) := memory_count b
  simp only [mc, ha0] at h1
  exact near_all hv h0 hα hn.1 hm0 (fun x => (hy x).1) (p2 h1 cov) h1 cov

/-- `ripe_life` on average: what the best want can make is near what the life makes. -/
lemma near_best [Nonempty k] (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hn : Begins v N α C n0) (hp1 : 0 < p1) (hP : P0.PosDef) (hℓ : 0 < ℓ) (world : World Pr ℱ ρ q p1 θ pay)
    (hpick : pick = learner (p1 ^ 2) ℓ β P0 S0 (fun _ => q) (ripe ρ q)) (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (hG : ∑ a, ∑ n ∈ range (N - n0), (1 - ρ a n) ≤ G) (hq : ∀ a, 0 ≤ q a ⬝ᵥ θ ∧ q a ⬝ᵥ θ ≤ m) {a0 : W} (ha0 : q a0 ⬝ᵥ θ = m) (hm1 : m ≤ p1)
    (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ) (hδ : 0 < δ) (hδ1 : δ ≤ 1) (hβ : √(Belief.energy P0 S0 θ + room (p1 ^ 2) Λ (N - n0) P0 + 2 * Real.log (1 / δ)) ≤ β) (hZ : √(2 * p1 ^ 2 * (N - n0 : ℕ) * Real.log (1 / δ)) ≤ Z)
    (hκ : p1 ≤ κ) (hz : ∀ ω t, 0 ≤ z ω t) (hp : reach v N n0 ≤ m) (cov : Covers v N α C n0 (fun x => (x - (x / b : ℕ)) * m) (lost (p1 ^ 2) ℓ β X Λ 0 0 Z P0 (N - n0) + G * m) m) :
    ENNReal.ofReal (N * m) ≤ ENNReal.ofReal (1 + α) * ∫⁻ ω, ENNReal.ofReal (agent v N α C κ b K skill pick (pay ω) (z ω) N).got ∂Pr + ENNReal.ofReal (C + n0 * m + 2 * δ * (N * m)) := by
  have hm0 : 0 ≤ m := (hq a0).1.trans (hq a0).2
  have hg0 : ∀ ω, 0 ≤ (agent v N α C κ b K skill pick (pay ω) (z ω) N).got := fun ω => got_nonneg hv h0 (fun x => (world.bounds ω _ _).1) (hz ω) N
  have hα1 : 0 ≤ 1 + α := by linarith
  have h2 := ripe_life (b := b) (K := K) (skill := skill) (z := z) hv h0 hα hC hn hp1 hP hℓ world hpick hρ hG hq ha0 hm1 hX hL hδ hδ1 hβ hZ hκ hz hp cov
  set Bad := {ω | ¬ N * m ≤ (1 + α) * (agent v N α C κ b K skill pick (pay ω) (z ω) N).got + C + n0 * m}
  let D := toMeasurable Pr Bad
  have mD : MeasurableSet D := measurableSet_toMeasurable _ _
  have hD : Pr D ≤ ENNReal.ofReal (2 * δ) := (measure_toMeasurable Bad).trans_le h2
  have hNm : 0 ≤ N * m := mul_nonneg (Nat.cast_nonneg _) hm0
  have hr0 : 0 ≤ C + n0 * m := add_nonneg hC (mul_nonneg (Nat.cast_nonneg _) hm0)
  have h3 : ∀ ω, ENNReal.ofReal (N * m) ≤ ENNReal.ofReal (1 + α) * ENNReal.ofReal (agent v N α C κ b K skill pick (pay ω) (z ω) N).got + (ENNReal.ofReal (C + n0 * m) + D.indicator (fun _ => ENNReal.ofReal (N * m)) ω) := fun ω => by
    by_cases hω : ω ∈ D
    · rw [Set.indicator_of_mem hω]; exact le_add_self.trans le_add_self
    · have h4 : N * m ≤ (1 + α) * (agent v N α C κ b K skill pick (pay ω) (z ω) N).got + C + n0 * m := by
        by_contra hno; exact hω (subset_toMeasurable _ _ hno)
      rw [Set.indicator_of_notMem hω, add_zero, ← ENNReal.ofReal_mul hα1, ← ENNReal.ofReal_add (mul_nonneg hα1 (hg0 ω)) hr0]
      exact ENNReal.ofReal_le_ofReal (by linarith)
  have mI : Measurable fun ω => ENNReal.ofReal (C + n0 * m) + D.indicator (fun _ => ENNReal.ofReal (N * m)) ω := (measurable_const.indicator mD).const_add _
  calc ENNReal.ofReal (N * m) = ∫⁻ _, ENNReal.ofReal (N * m) ∂Pr := by simp
    _ ≤ _ := lintegral_mono h3
    _ = ENNReal.ofReal (1 + α) * ∫⁻ ω, ENNReal.ofReal (agent v N α C κ b K skill pick (pay ω) (z ω) N).got ∂Pr + (ENNReal.ofReal (C + n0 * m) + ENNReal.ofReal (N * m) * Pr D) := by
      rw [lintegral_add_right _ mI, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_add_left measurable_const, lintegral_indicator_const mD]; simp
    _ ≤ _ := by
      rw [ENNReal.ofReal_add hr0 (by positivity), ENNReal.ofReal_mul (show 0 ≤ 2 * δ by positivity), mul_comm (ENNReal.ofReal (2 * δ))]
      gcongr

/-- `safe` on average. -/
lemma near_sure (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (world : World Pr ℱ ρ q p1 θ pay) (hz : ∀ ω t, 0 ≤ z ω t) :
    ENNReal.ofReal (∑ t ∈ range N, v (t + 1)) ≤ ENNReal.ofReal (1 + α) * ∫⁻ ω, ENNReal.ofReal (agent v N α C κ b K skill pick (pay ω) (z ω) N).got ∂Pr + ENNReal.ofReal C := by
  have hg0 : ∀ ω, 0 ≤ (agent v N α C κ b K skill pick (pay ω) (z ω) N).got := fun ω => got_nonneg hv h0 (fun x => (world.bounds ω _ _).1) (hz ω) N
  have hα1 : 0 ≤ 1 + α := by linarith
  have h2 : ∀ ω, ENNReal.ofReal (∑ t ∈ range N, v (t + 1)) ≤ ENNReal.ofReal (1 + α) * ENNReal.ofReal (agent v N α C κ b K skill pick (pay ω) (z ω) N).got + ENNReal.ofReal C := fun ω => by
    rw [← ENNReal.ofReal_mul hα1, ← ENNReal.ofReal_add (mul_nonneg hα1 (hg0 ω)) hC]
    exact ENNReal.ofReal_le_ofReal (safe hv h0 hα hC (fun x => (world.bounds ω _ _).1) (hz ω) fun _ s => rule_affords hv h0 hα s)
  calc ENNReal.ofReal (∑ t ∈ range N, v (t + 1)) = ∫⁻ _, ENNReal.ofReal (∑ t ∈ range N, v (t + 1)) ∂Pr := by simp
    _ ≤ _ := lintegral_mono h2
    _ = _ := by rw [lintegral_add_right _ measurable_const, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]; simp

/-- In this world no episode of practice pays more than `B` in the mean. -/
lemma World.top (world : World Pr ℱ ρ q p1 θ pay) (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) {B : ℝ} (hq : ∀ a, 0 ≤ q a ⬝ᵥ θ ∧ q a ⬝ᵥ θ ≤ B) (l : List W) (a : W) (F : Ω → ℝ≥0∞) (mF : Measurable[ℱ l.length] F) :
    ∫⁻ ω, F ω * ENNReal.ofReal (pay ω l a) ∂Pr ≤ ∫⁻ ω, F ω * ENNReal.ofReal B ∂Pr := by
  rw [world.mean l a F mF]
  refine lintegral_mono fun ω => mul_le_mul' le_rfl (ENNReal.ofReal_le_ofReal ?_)
  rw [ripe, smul_dotProduct, smul_eq_mul]
  exact (mul_le_of_le_one_left (hq a).1 (hρ _ _).2).trans (hq a).2

/-- **One world, against any agent** in it: one that knows the world, too. Either the best want pays at least what the earner can still come to, and the allowance covers what is open, or no want ever pays more than the earner does at the start. -/
theorem near_any [Nonempty k] (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hn : Begins v N α C n0) (hp1 : 0 < p1) (hP : P0.PosDef) (hℓ : 0 < ℓ) (world : World Pr ℱ ρ q p1 θ pay)
    (hpick : pick = learner (p1 ^ 2) ℓ β P0 S0 (fun _ => q) (ripe ρ q)) (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (hG : ∑ a, ∑ n ∈ range (N - n0), (1 - ρ a n) ≤ G) (hq : ∀ a, 0 ≤ q a ⬝ᵥ θ ∧ q a ⬝ᵥ θ ≤ m) {a0 : W} (ha0 : q a0 ⬝ᵥ θ = m) (hm1 : m ≤ p1)
    (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ) (hδ : 0 < δ) (hδ1 : δ ≤ 1) (hβ : √(Belief.energy P0 S0 θ + room (p1 ^ 2) Λ (N - n0) P0 + 2 * Real.log (1 / δ)) ≤ β) (hZ : √(2 * p1 ^ 2 * (N - n0 : ℕ) * Real.log (1 / δ)) ≤ Z)
    (hκ : p1 ≤ κ) (hz : ∀ ω t, 0 ≤ z ω t) (case : reach v N n0 ≤ m ∧ Covers v N α C n0 (fun x => (x - (x / b : ℕ)) * m) (lost (p1 ^ 2) ℓ β X Λ 0 0 Z P0 (N - n0) + G * m) m ∨ m ≤ v 1)
    (hd : Causal ℱ d) (mu : ∀ t, Measurable fun ω => u ω t) (hu : ∀ ω t, u ω t ≤ m) :
    value Pr v pay u d N ≤ ENNReal.ofReal (1 + α) * ∫⁻ ω, ENNReal.ofReal (agent v N α C κ b K skill pick (pay ω) (z ω) N).got ∂Pr + ENNReal.ofReal (C + n0 * m + 2 * δ * (N * m)) := by
  have hm0 : 0 ≤ m := (hq a0).1.trans (hq a0).2
  have mpay : ∀ l a, Measurable fun ω => pay ω l a := fun l a => (world.known l a).mono (ℱ.le _) le_rfl
  rcases case with ⟨hp, cov⟩ | hm
  · refine le_trans ?_ (near_best (b := b) (K := K) (skill := skill) (z := z) hv h0 hα hC hn hp1 hP hℓ world hpick hρ hG hq ha0 hm1 hX hL hδ hδ1 hβ hZ hκ hz hp cov)
    have := value_le (v := v) (N := N) (B := fun _ => m) hd mpay mu (fun _ _ => hm0) (fun t ht n hnt => ?_) (fun ω t _ => hu ω t) fun t _ => world.top hρ hq
    · simpa using this
    · rcases le_total n0 n with h | h
      · exact (reach_le hv h (by omega)).trans hp
      · exact (hv.1 (by omega : n + 1 ≤ n0 + 1)).trans ((reach_self hv _).trans hp)
  · have h1 : value Pr v pay u d N ≤ ENNReal.ofReal (∑ t ∈ range N, v (t + 1)) :=
      value_le hd mpay mu (fun t _ => sure_nonneg hv h0 _) (fun t _ n hnt => hv.1 (by omega)) (fun ω t _ => (hu ω t).trans (hm.trans (hv.1 (by omega)))) fun t _ => world.top hρ fun a => ⟨(hq a).1, ((hq a).2.trans hm).trans (hv.1 (by omega))⟩
    refine (h1.trans (near_sure (κ := κ) (b := b) (K := K) (skill := skill) (pick := pick) (z := z) hv h0 hα hC world hz)).trans ?_
    gcongr
    have : 0 ≤ n0 * m := by positivity
    have : 0 ≤ 2 * δ * (N * m) := by positivity
    linarith

/-- No agent makes more than `P` an episode, if nothing pays more in the mean. -/
lemma value_top (world : World Pr ℱ ρ q p1 θ pay) (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) {P : ℝ} (hP0 : 0 ≤ P) (hq : ∀ a, 0 ≤ q a ⬝ᵥ θ ∧ q a ⬝ᵥ θ ≤ P) (hvP : ∀ t < N, v (t + 1) ≤ P) (hd : Causal ℱ d) (mu : ∀ t, Measurable fun ω => u ω t) (hu : ∀ ω t, u ω t ≤ P) : value Pr v pay u d N ≤ ENNReal.ofReal (N * P) := by
  have := value_le (v := v) (N := N) (B := fun _ => P) hd (fun l a => (world.known l a).mono (ℱ.le _) le_rfl) mu (fun _ _ => hP0) (fun t ht n hnt => hvP n (by omega)) (fun ω t _ => hu ω t) fun t _ => world.top hρ hq
  simpa using this

/-- From most worlds to the average. -/
lemma over_worlds {Θ : Type*} [MeasurableSpace Θ] {μ : Measure Θ} [IsProbabilityMeasure μ] {f g : Θ → ℝ≥0∞} {A : Set Θ} {c r U δ' : ℝ} (hr : 0 ≤ r) (hU : 0 ≤ U) (hδ' : 0 ≤ δ') (mA : MeasurableSet A) (hA : μ A ≤ ENNReal.ofReal δ') (good : ∀ x ∉ A, f x ≤ ENNReal.ofReal c * g x + ENNReal.ofReal r) (bad : ∀ x ∈ A, f x ≤ ENNReal.ofReal U) :
    ∫⁻ x, f x ∂μ ≤ ENNReal.ofReal c * ∫⁻ x, g x ∂μ + ENNReal.ofReal (r + δ' * U) := by
  have h1 : ∀ x, f x ≤ ENNReal.ofReal c * g x + (ENNReal.ofReal r + A.indicator (fun _ => ENNReal.ofReal U) x) := fun x => by
    by_cases hx : x ∈ A
    · rw [Set.indicator_of_mem hx]; exact (bad x hx).trans (le_add_self.trans le_add_self)
    · rw [Set.indicator_of_notMem hx, add_zero]; exact good x hx
  have mI : Measurable fun x => ENNReal.ofReal r + A.indicator (fun _ => ENNReal.ofReal U) x := (measurable_const.indicator mA).const_add _
  refine (lintegral_mono h1).trans ?_
  rw [lintegral_add_right _ mI, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_add_left measurable_const, lintegral_indicator_const mA, lintegral_const, measure_univ, mul_one]
  refine add_le_add le_rfl ?_
  rw [ENNReal.ofReal_add hr (by positivity), mul_comm δ', ENNReal.ofReal_mul hU]
  gcongr

/-- **On average over the worlds**, for any prior `μ` and any agents `d x`, which may be told the world `x`: the Bayes-optimal agent is one. Ours is one function of what it has seen, `learner`, in every world. `m x`: what the best want of world `x` pays in the end. `A`: the worlds in which the allowance does not cover what is open, or the belief is too far off. -/
theorem bayes_near [Nonempty k] {Θ : Type*} [MeasurableSpace Θ] {μ : Measure Θ} [IsProbabilityMeasure μ] {Pr : Θ → Measure Ω} [∀ x, IsProbabilityMeasure (Pr x)] {ℱ : Θ → Filtration ℕ mΩ} {θ : Θ → k → ℝ} {m : Θ → ℝ} {pay : Θ → Ω → List W → W → ℝ} {z u : Θ → Ω → ℕ → ℝ} {d : Θ → Ω → ℕ → Act W} {A : Set Θ} {P δ' : ℝ}
    (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hn : Begins v N α C n0) (hp1 : 0 < p1) (hP : P0.PosDef) (hℓ : 0 < ℓ) (world : ∀ x, World (Pr x) (ℱ x) ρ q p1 (θ x) (pay x))
    (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (hG : ∑ a, ∑ n ∈ range (N - n0), (1 - ρ a n) ≤ G) (hq : ∀ x a, 0 ≤ q a ⬝ᵥ θ x ∧ q a ⬝ᵥ θ x ≤ m x) (best : ∀ x, ∃ a, q a ⬝ᵥ θ x = m x) (hmP : ∀ x, m x ≤ P) (hPp : P ≤ p1) (hvP : ∀ t < N, v (t + 1) ≤ P)
    (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ) (hδ : 0 < δ) (hδ1 : δ ≤ 1) (hZ : √(2 * p1 ^ 2 * (N - n0 : ℕ) * Real.log (1 / δ)) ≤ Z) (hκ : p1 ≤ κ) (hz : ∀ x ω t, 0 ≤ z x ω t) (hd : ∀ x, Causal (ℱ x) (d x)) (mu : ∀ x t, Measurable fun ω => u x ω t) (hu : ∀ x ω t, u x ω t ≤ m x)
    (mA : MeasurableSet A) (hA : μ A ≤ ENNReal.ofReal δ') (hδ' : 0 ≤ δ') (hβ : ∀ x ∉ A, √(Belief.energy P0 S0 (θ x) + room (p1 ^ 2) Λ (N - n0) P0 + 2 * Real.log (1 / δ)) ≤ β)
    (case : ∀ x ∉ A, reach v N n0 ≤ m x ∧ Covers v N α C n0 (fun t => (t - (t / b : ℕ)) * m x) (lost (p1 ^ 2) ℓ β X Λ 0 0 Z P0 (N - n0) + G * m x) (m x) ∨ m x ≤ v 1) :
    ∫⁻ x, value (Pr x) v (pay x) (u x) (d x) N ∂μ ≤ ENNReal.ofReal (1 + α) * ∫⁻ x, ∫⁻ ω, ENNReal.ofReal (agent v N α C κ b K skill (learner (p1 ^ 2) ℓ β P0 S0 (fun _ => q) (ripe ρ q)) (pay x ω) (z x ω) N).got ∂Pr x ∂μ + ENNReal.ofReal (C + n0 * P + (2 * δ + δ') * (N * P)) := by
  obtain ⟨x0⟩ : Nonempty Θ := by
    by_contra h; rw [not_nonempty_iff] at h
    have := measure_univ (μ := μ); rw [Set.eq_empty_of_isEmpty (Set.univ : Set Θ), measure_empty] at this; exact zero_ne_one this
  have hm0 : ∀ x, 0 ≤ m x := fun x => (best x).elim fun a _ => (hq x a).1.trans (hq x a).2
  have hPP : 0 ≤ P := (hm0 x0).trans (hmP x0)
  rw [show C + n0 * P + (2 * δ + δ') * (N * P) = C + n0 * P + 2 * δ * (N * P) + δ' * (N * P) by ring]
  refine over_worlds (μ := μ) (r := C + n0 * P + 2 * δ * (N * P)) (U := N * P) (by positivity) (by positivity) hδ' mA hA (fun x hx => ?_) fun x _ => value_top (N := N) (v := v) (world x) hρ hPP (fun a => ⟨(hq x a).1, (hq x a).2.trans (hmP x)⟩) hvP (hd x) (mu x) fun ω t => (hu x ω t).trans (hmP x)
  obtain ⟨a0, ha0⟩ := best x
  refine (near_any (b := b) (K := K) (skill := skill) (z := z x) hv h0 hα hC hn hp1 hP hℓ (world x) rfl hρ hG (hq x) ha0 ((hmP x).trans hPp) hX hL hδ hδ1 (hβ x hx) hZ hκ (hz x) (case x hx) (hd x) (mu x) (hu x)).trans ?_
  have := hmP x
  gcongr

/-- **Every world**, if the earner pays the same `e` each time: no world is set aside, and none has to be good for learning. If the best want pays less than `e`, earning is right and the allowance pays for finding out. `E`: a bound on how far off the belief at the start may be. -/
theorem bayes_all [Nonempty k] {Θ : Type*} [MeasurableSpace Θ] {μ : Measure Θ} [IsProbabilityMeasure μ] {Pr : Θ → Measure Ω} [∀ x, IsProbabilityMeasure (Pr x)] {ℱ : Θ → Filtration ℕ mΩ} {θ : Θ → k → ℝ} {m : Θ → ℝ} {pay : Θ → Ω → List W → W → ℝ} {z u : Θ → Ω → ℕ → ℝ} {d : Θ → Ω → ℕ → Act W} {P E e : ℝ}
    (he : 0 ≤ e) (hα : 0 ≤ α) (hC : 0 ≤ C) (hp1 : 0 < p1) (hP : P0.PosDef) (hℓ : 0 < ℓ) (world : ∀ x, World (Pr x) (ℱ x) ρ q p1 (θ x) (pay x))
    (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (hG : ∑ a, ∑ n ∈ range N, (1 - ρ a n) ≤ G) (hq : ∀ x a, 0 ≤ q a ⬝ᵥ θ x ∧ q a ⬝ᵥ θ x ≤ m x) (best : ∀ x, ∃ a, q a ⬝ᵥ θ x = m x) (hmP : ∀ x, m x ≤ P) (hPp : P ≤ p1) (heP : e ≤ P)
    (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ) (hδ : 0 < δ) (hδ1 : δ ≤ 1) (hZ : √(2 * p1 ^ 2 * N * Real.log (1 / δ)) ≤ Z) (hκ : p1 ≤ κ) (hz : ∀ x ω t, 0 ≤ z x ω t) (hd : ∀ x, Causal (ℱ x) (d x)) (mu : ∀ x t, Measurable fun ω => u x ω t) (hu : ∀ x ω t, u x ω t ≤ m x)
    (hE : ∀ x, Belief.energy P0 S0 (θ x) ≤ E) (hβ : √(E + room (p1 ^ 2) Λ N P0 + 2 * Real.log (1 / δ)) ≤ β) (hN : 2 ≤ N) (hb : 1 ≤ (1 + α) * (1 - 1 / b)) (long : (1 + α) * (2 * P + (lost (p1 ^ 2) ℓ β X Λ 0 0 Z P0 N + G * P)) ≤ C + ((1 + α) * (1 - 1 / b) - 1) * (e * N)) :
    ∫⁻ x, value (Pr x) (fun _ => e) (pay x) (u x) (d x) N ∂μ ≤ ENNReal.ofReal (1 + α) * ∫⁻ x, ∫⁻ ω, ENNReal.ofReal (agent (fun _ => e) N α C κ b K skill (learner (p1 ^ 2) ℓ β P0 S0 (fun _ => q) (ripe ρ q)) (pay x ω) (z x ω) N).got ∂Pr x ∂μ + ENNReal.ofReal (C + 2 * δ * (N * P)) := by
  have hv : (fun _ : ℕ => e) ∈ Slowing := ⟨fun _ _ _ => le_rfl, fun _ _ _ => le_rfl⟩
  have hR : reach (fun _ => e) N 0 = e := by simp [reach]
  have hPP : 0 ≤ P := he.trans heP
  have hG0 : 0 ≤ G := (sum_nonneg fun a _ => sum_nonneg fun n _ => sub_nonneg.2 (hρ a n).2).trans hG
  have hZ0 : 0 ≤ Z := (Real.sqrt_nonneg _).trans hZ
  have hβ0 : 0 ≤ β := (Real.sqrt_nonneg _).trans hβ
  have hN' : (2 : ℝ) ≤ N := by exact_mod_cast hN
  have hbα : (1 + α) * (1 - 1 / (b : ℝ)) - 1 ≤ α := by
    have : 0 ≤ (1 + α) * (1 / (b : ℝ)) := by positivity
    linarith
  have hl0 : 0 ≤ lost (p1 ^ 2) ℓ β X Λ 0 0 Z P0 N := by rw [lost, mul_zero, add_zero]; positivity
  have heN : 0 ≤ e * N := by positivity
  have hαe := mul_le_mul_of_nonneg_right hbα heN
  have hn : Begins (fun _ => e) N α C 0 := by
    refine ⟨by omega, fun n hn => absurd hn (Nat.not_lt_zero _), ?_⟩
    have h2 : ((N - 2 : ℕ) : ℝ) = N - 2 := by push_cast [hN]; ring
    have h3 : 0 ≤ (1 + α) * (lost (p1 ^ 2) ℓ β X Λ 0 0 Z P0 N + G * P) := by positivity
    have h4 : (1 + α) * (2 * e) ≤ (1 + α) * (2 * P) := by gcongr
    constructor
    · simp only [earning, Book.clock, hR, Nat.cast_zero, range_zero, sum_empty, zero_add, h2]; linarith
    · simp only [earning, Book.clock, Nat.cast_zero, range_zero, sum_empty, zero_add, mul_zero, zero_mul, add_zero]; exact hC
  have key := bayes_near (μ := μ) (A := ∅) (δ' := 0) (n0 := 0) (P := P) (b := b) (K := K) (skill := skill) (z := z) (S0 := S0) (β := β) (C := C) hv he hα hC hn hp1 hP hℓ world hρ hG hq best hmP hPp (fun _ _ => heP) hX hL hδ hδ1 hZ hκ hz hd mu hu .empty (by simp) le_rfl
    (fun x _ => (Real.sqrt_le_sqrt (by have := hE x; rw [Nat.sub_zero]; linarith)).trans hβ) fun x _ => by
      rcases le_total (m x) e with h | h
      · exact .inr h
      · refine .inl ⟨hR.trans_le h, covers (B := 0) hv he hα (by omega) h (fun t => (sub_zero _).le) ?_ ?_⟩
        all_goals
          have hmx : 0 ≤ m x := he.trans h
          have a1 : (1 + α) * (2 * m x + (lost (p1 ^ 2) ℓ β X Λ 0 0 Z P0 N + G * m x)) ≤ (1 + α) * (2 * P + (lost (p1 ^ 2) ℓ β X Λ 0 0 Z P0 N + G * P)) := by have := hmP x; gcongr
          have a2 : ((1 + α) * (1 - 1 / b) - 1) * (e * N) ≤ ((1 + α) * (1 - 1 / b) - 1) * (m x * N) := by have : 0 ≤ (1 + α) * (1 - 1 / (b : ℝ)) - 1 := by linarith
                                                                                                          gcongr
          simp only [Nat.sub_zero, add_zero, Nat.cast_zero, sub_zero]; linarith
  simpa using key

end Near

/-! ### Long lives -/
section Long
open Filter Topology
variable {k W Ω : Type*} [Fintype k] [DecidableEq k] [Fintype W] [Nonempty W] {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} [IsProbabilityMeasure Pr] {ℱ : Filtration ℕ mΩ}
variable {ℓ β p1 X Λ G Z δ κ α C m : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ} {b K N n0 : ℕ} {skill : ℕ → W} {pay : Ω → List W → W → ℝ} {pick : List (W × ℝ) → W} {ρ : W → ℕ → ℝ} {q : W → k → ℝ} {v : ℕ → ℝ} {z u : Ω → ℕ → ℝ} {d : Ω → ℕ → Act W}

/-- A logarithm is small against a square root. -/
lemma log_sqrt {A B : ℝ} (hA : 0 < A) (hB : 0 ≤ B) : Tendsto (fun H : ℕ => Real.log (A + H * B) / √H) atTop (𝓝 0) := by
  have hs : Tendsto (fun H : ℕ => √(H : ℝ)) atTop atTop := Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop
  have h1 : Tendsto (fun H : ℕ => Real.log (H : ℝ) / √H) atTop (𝓝 0) := by
    have := ((isLittleO_log_rpow_atTop (r := 1 / 2) (by norm_num)).tendsto_div_nhds_zero).comp tendsto_natCast_atTop_atTop (α := ℕ)
    refine this.congr fun H => ?_
    simp only [Function.comp_def, Real.sqrt_eq_rpow]
  have h2 : Tendsto (fun H : ℕ => Real.log (A + B) / √(H : ℝ) + Real.log (H : ℝ) / √H) atTop (𝓝 0) := by simpa using (hs.const_div_atTop (Real.log (A + B))).add h1
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (hs.const_div_atTop (Real.log A)) h2 ?_ ?_
  · refine Eventually.of_forall fun H => div_le_div_of_nonneg_right (Real.log_le_log hA ?_) (Real.sqrt_nonneg _)
    linarith [mul_nonneg (Nat.cast_nonneg H : (0 : ℝ) ≤ H) hB]
  · filter_upwards [eventually_ge_atTop 1] with H hH
    have hH' : (1 : ℝ) ≤ H := by exact_mod_cast hH
    rw [← add_div, ← Real.log_mul (by positivity) (by positivity)]
    refine div_le_div_of_nonneg_right (Real.log_le_log (by positivity) ?_) (Real.sqrt_nonneg _)
    linarith [mul_nonneg hA.le (sub_nonneg.2 hH')]

/-- What may be lost is a vanishing part of a long life, noise and all, when the chance left out is `1 / N`. -/
lemma lost_noisy [Nonempty k] {s ℓ X Λ E : ℝ} {P0 : Matrix k k ℝ} (hs : 0 < s) (hP : P0.PosDef) (hL : 0 ≤ Λ) :
    Tendsto (fun N : ℕ => lost s ℓ √(E + room s Λ N P0 + 2 * Real.log N) X Λ 0 0 √(2 * s * N * Real.log N) P0 N / N) atTop (𝓝 0) := by
  have hd : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  have hsq : Tendsto (fun H : ℕ => √(H : ℝ)) atTop atTop := Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop
  have hr : Tendsto (fun N : ℕ => room s Λ N P0 / √N) atTop (𝓝 0) := by
    have h2 := log_sqrt (A := P0⁻¹.trace / Fintype.card k) (B := Λ / s / Fintype.card k) (div_pos (trace_inv_pos hP) hd) (by positivity)
    have h3 := (hsq.const_div_atTop (Real.log P0.det)).add (h2.const_mul (Fintype.card k : ℝ))
    rw [mul_zero, add_zero] at h3
    refine h3.congr fun H => ?_
    rw [room, add_div, mul_div_assoc', add_div, mul_div_assoc']
  have hl : Tendsto (fun N : ℕ => Real.log (N : ℝ) / √N) atTop (𝓝 0) := by
    have := log_sqrt (A := 1) (B := 1) one_pos zero_le_one
    have h1 : Tendsto (fun N : ℕ => Real.log (1 + (N : ℝ) * 1) / √N) atTop (𝓝 0) := this
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h1 ?_ ?_
    · exact Eventually.of_forall fun N => div_nonneg (Real.log_natCast_nonneg N) (Real.sqrt_nonneg _)
    · filter_upwards [eventually_ge_atTop 1] with N hN
      have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
      exact div_le_div_of_nonneg_right (Real.log_le_log (by linarith) (by linarith)) (Real.sqrt_nonneg _)
  have hb : Tendsto (fun N : ℕ => (E + room s Λ N P0 + 2 * Real.log N) / √N) atTop (𝓝 0) := by
    have := ((hsq.const_div_atTop E).add hr).add (hl.const_mul 2)
    simp only [mul_zero, add_zero] at this
    exact this.congr fun N => by ring
  have h1 : Tendsto (fun N : ℕ => √(2 * s * (Real.log N / √N) / √N) + 2 * (√((E + room s Λ N P0 + 2 * Real.log N) / √N) * √(Real.exp ℓ * (s + X) * (room s Λ N P0 / √N)))) atTop (𝓝 0) := by
    have a := ((hl.const_mul (2 * s)).div_atTop hsq).sqrt
    have c := ((hb.sqrt).mul ((hr.const_mul (Real.exp ℓ * (s + X))).sqrt)).const_mul 2
    simpa using a.add c
  refine h1.congr' ?_
  filter_upwards [eventually_ge_atTop 1] with N hN
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  set q := √(N : ℝ) with hq
  have hq0 : 0 < q := Real.sqrt_pos.2 hN'
  have hqq : (N : ℝ) = q * q := (Real.mul_self_sqrt hN'.le).symm
  have e1 : √(2 * s * (Real.log N / q) / q) = √(2 * s * N * Real.log N) / N := by
    rw [show 2 * s * N * Real.log N = N * N * (2 * s * (Real.log N / q) / q) by rw [hqq]; field_simp, Real.sqrt_mul (by positivity), Real.sqrt_mul_self hN'.le]; field_simp
  have e2 : √((E + room s Λ N P0 + 2 * Real.log N) / q) * √(Real.exp ℓ * (s + X) * (room s Λ N P0 / q)) = √(E + room s Λ N P0 + 2 * Real.log N) * √(N * (Real.exp ℓ * ((s + X) * room s Λ N P0))) / N := by
    rw [Real.sqrt_div' _ hq0.le, show Real.exp ℓ * (s + X) * (room s Λ N P0 / q) = Real.exp ℓ * ((s + X) * room s Λ N P0) / q by ring, Real.sqrt_div' _ hq0.le, Real.sqrt_mul hN'.le, ← hq, div_mul_div_comm, Real.mul_self_sqrt hq0.le, hqq]
    field_simp
  rw [e1, e2, lost]; ring

/-- The average of what gets small gets small. -/
lemma mean_small {f : ℕ → ℝ} (h0 : ∀ n, 0 ≤ f n) (h1 : ∀ n, f n ≤ 1) (hf : Tendsto f atTop (𝓝 0)) : Tendsto (fun N : ℕ => (N : ℝ)⁻¹ * ∑ n ∈ range N, f n) atTop (𝓝 0) := by
  rw [Metric.tendsto_atTop] at hf ⊢
  intro ε hε
  obtain ⟨M, hM⟩ := hf (ε / 2) (by positivity)
  obtain ⟨M', hM'⟩ := exists_nat_gt (2 * M / ε)
  refine ⟨max M' 1, fun N hN => ?_⟩
  have hN1 : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
  have hN2 : 2 * M / ε < N := hM'.trans_le (by exact_mod_cast (le_max_left _ _).trans hN)
  rw [div_lt_iff₀ hε] at hN2
  have hs : ∑ n ∈ range N, f n ≤ M + N * (ε / 2) := by
    have h2 : ∀ n, f n ≤ (if n < M then 1 else 0) + ε / 2 := fun n => by
      split_ifs with h
      · linarith [h1 n]
      · have := hM n (not_lt.1 h); rw [Real.dist_eq, sub_zero, abs_of_nonneg (h0 n)] at this; linarith
    refine (sum_le_sum fun n _ => h2 n).trans ?_
    rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, sum_ite, sum_const_zero, add_zero, sum_const, nsmul_eq_mul, mul_one]
    have : ((range N).filter fun n => n < M).card ≤ M := (card_le_card fun n hn => mem_range.2 (mem_filter.1 hn).2).trans (card_range M).le
    have : (((range N).filter fun n => n < M).card : ℝ) ≤ M := by exact_mod_cast this
    linarith
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (mul_nonneg (by positivity) (sum_nonneg fun n _ => h0 n)), inv_mul_lt_iff₀ hN1]
  linarith

/-- Wants that get to their end pay owe a vanishing part of a long life. -/
lemma debt_small (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (hρ1 : ∀ a, Tendsto (ρ a) atTop (𝓝 1)) : Tendsto (fun N : ℕ => (∑ a, ∑ n ∈ range N, (1 - ρ a n)) / N) atTop (𝓝 0) := by
  have h : ∀ a, Tendsto (fun N : ℕ => (N : ℝ)⁻¹ * ∑ n ∈ range N, (1 - ρ a n)) atTop (𝓝 0) := fun a => by
    have h1 : Tendsto (fun n => 1 - ρ a n) atTop (𝓝 0) := by simpa using (hρ1 a).const_sub 1
    exact mean_small (fun n => sub_nonneg.2 (hρ a n).2) (fun n => by linarith [(hρ a n).1]) h1
  have := tendsto_finsetSum (univ : Finset W) fun a _ => h a
  rw [sum_const_zero] at this
  refine this.congr fun N => ?_
  rw [← mul_sum]; ring

/-- **Long enough lives exist, and how long does not depend on the prior.** Given how wants ripen (each in the end), the memory's numbers, `e` and `α`: from some `N0` on, for every prior over the worlds within `E`, any chances with the right means, and any agent, told the world or not, ours makes in the mean at least as much but for the factor `1 + α` and two episodes. -/
theorem learns_all [Nonempty k] {E e : ℝ} (he : 0 < e) (hα : 0 < α) (hb : 1 + α < α * b) (hp1 : 0 < p1) (hep : e ≤ p1) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (hρ1 : ∀ a, Tendsto (ρ a) atTop (𝓝 1)) (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ) :
    ∃ N0 : ℕ, ∀ N ≥ N0, let β := √(E + room (p1 ^ 2) Λ N P0 + 2 * Real.log N)
      ∀ {Ω : Type*} {mΩ : MeasurableSpace Ω} {Θ : Type*} [MeasurableSpace Θ] {μ : Measure Θ} [IsProbabilityMeasure μ] {Pr : Θ → Measure Ω} [∀ x, IsProbabilityMeasure (Pr x)] {ℱ : Θ → Filtration ℕ mΩ} {θ : Θ → k → ℝ} {m : Θ → ℝ} {pay : Θ → Ω → List W → W → ℝ} {z u : Θ → Ω → ℕ → ℝ} {d : Θ → Ω → ℕ → Act W}, (∀ x, World (Pr x) (ℱ x) ρ q p1 (θ x) (pay x)) →
      (∀ x a, 0 ≤ q a ⬝ᵥ θ x ∧ q a ⬝ᵥ θ x ≤ m x) → (∀ x, ∃ a, q a ⬝ᵥ θ x = m x) → (∀ x, m x ≤ p1) → (∀ x, Belief.energy P0 S0 (θ x) ≤ E) → (∀ x ω t, 0 ≤ z x ω t) → (∀ x, Causal (ℱ x) (d x)) → (∀ x t, Measurable fun ω => u x ω t) → (∀ x ω t, u x ω t ≤ m x) →
      ∫⁻ x, value (Pr x) (fun _ => e) (pay x) (u x) (d x) N ∂μ ≤ ENNReal.ofReal (1 + α) * ∫⁻ x, ∫⁻ ω, ENNReal.ofReal (agent (fun _ => e) N α 0 p1 b K skill (learner (p1 ^ 2) ℓ β P0 S0 (fun _ => q) (ripe ρ q)) (pay x ω) (z x ω) N).got ∂Pr x ∂μ + ENNReal.ofReal (2 * p1) := by
  have hb0 : 0 < b := by
    rcases Nat.eq_zero_or_pos b with h | h
    · rw [h, Nat.cast_zero, mul_zero] at hb; linarith
    · exact h
  have hb' : (0 : ℝ) < b := by exact_mod_cast hb0
  have hr2 : 0 < (1 + α) * (1 - 1 / (b : ℝ)) - 1 := by
    rw [show (1 + α) * (1 - 1 / (b : ℝ)) - 1 = (α * b - (1 + α)) / b by field_simp; ring]; exact div_pos (by linarith) hb'
  have hL0 : 0 ≤ Λ := (dotProduct_self_star_nonneg (q (Classical.arbitrary W))).trans (hL _)
  have h1 : Tendsto (fun N : ℕ => (1 + α) * (2 * p1 / N + (lost (p1 ^ 2) ℓ √(E + room (p1 ^ 2) Λ N P0 + 2 * Real.log N) X Λ 0 0 √(2 * p1 ^ 2 * N * Real.log N) P0 N / N + (∑ a, ∑ n ∈ range N, (1 - ρ a n)) / N * p1))) atTop (𝓝 0) := by
    have := ((tendsto_const_div_atTop_nhds_zero_nat (2 * p1)).add ((lost_noisy (ℓ := ℓ) (X := X) (E := E) (by positivity : 0 < p1 ^ 2) hP hL0).add ((debt_small hρ hρ1).mul_const p1))).const_mul (1 + α)
    simpa using this
  obtain ⟨N1, hN1⟩ := eventually_atTop.1 (h1.eventually (gt_mem_nhds (mul_pos hr2 he)))
  refine ⟨max N1 2, fun N hN => ?_⟩
  intro β Ω mΩ Θ _ μ _ Pr _ ℱ θ m pay z u d world hq best hm hE hz hd mu hu
  have hN2 : 2 ≤ N := (le_max_right _ _).trans hN
  have hNp : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
  have h2 := hN1 N ((le_max_left _ _).trans hN)
  have key := bayes_all (μ := μ) (Pr := Pr) (ℱ := ℱ) (z := z) (P := p1) (E := E) (δ := 1 / N) (κ := p1) (C := 0) (b := b) (K := K) (skill := skill) (S0 := S0) (β := β) (Z := √(2 * p1 ^ 2 * N * Real.log N)) he.le hα.le le_rfl hp1 hP hℓ world hρ le_rfl hq best hm le_rfl hep hX hL (by positivity)
    ((div_le_one hNp).2 (by exact_mod_cast (by omega : 1 ≤ N))) (by rw [one_div_one_div]) le_rfl hz hd mu hu hE (by rw [one_div_one_div]) hN2 (by linarith) (by
      have h3 := mul_le_mul_of_nonneg_right h2.le hNp.le
      calc _ = (1 + α) * (2 * p1 / N + (lost (p1 ^ 2) ℓ √(E + room (p1 ^ 2) Λ N P0 + 2 * Real.log N) X Λ 0 0 √(2 * p1 ^ 2 * N * Real.log N) P0 N / N + (∑ a, ∑ n ∈ range N, (1 - ρ a n)) / N * p1)) * N := by field_simp; rfl
        _ ≤ _ := h3.trans (by rw [zero_add, mul_assoc]))
  refine key.trans_eq ?_
  rw [zero_add, show 2 * (1 / (N : ℝ)) * (N * p1) = 2 * p1 by field_simp]
end Long

/-! ### One episode behind: nothing used before it is seen -/
section Late
variable {k W Ω : Type*} [Fintype k] [DecidableEq k] [Fintype W] [Nonempty W] {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} [IsProbabilityMeasure Pr] {ℱ : Filtration ℕ mΩ}
variable {ℓ β p1 X Λ G Z δ κ α C m : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ} {b K N n0 : ℕ} {skill : ℕ → W} {pay : Ω → List W → W → ℝ} {pick : List (W × ℝ) → W} {ρ : W → ℕ → ℝ} {q : W → k → ℝ} {v : ℕ → ℝ} {z u : Ω → ℕ → ℝ} {d : Ω → ℕ → Act W}

/-- The rule run one episode behind: two episodes of the earner first, then the rule on books that credit the earner's pay one episode late. This is the state of those books `t` episodes later. -/
noncomputable abbrev lateBooks (v : ℕ → ℝ) (M : ℕ) (α C κ : ℝ) (y z : ℕ → ℝ) (t : ℕ) : Book := life (fun n => v (n + 1)) M α C κ y z t

/-- What it does then. -/
noncomputable def lateDo (v : ℕ → ℝ) (M : ℕ) (α C κ : ℝ) (y z : ℕ → ℝ) (t : ℕ) : Do := rule (fun n => v (n + 1)) M α C (lateBooks v M α C κ y z t)

/-- What such a life of `M + 2` episodes is really paid. -/
noncomputable def lateGot (v : ℕ → ℝ) (M : ℕ) (α C κ : ℝ) (y z : ℕ → ℝ) : ℝ := v 1 + v 2 + ∑ t ∈ range M, match lateDo v M α C κ y z t with
  | .earn => v ((lateBooks v M α C κ y z t).own + 3)
  | .use => z t
  | .practise => y (lateBooks v M α C κ y z t).seen

variable {M : ℕ} {y ζ : ℕ → ℝ}

lemma slowing_next (hv : v ∈ Slowing) : (fun n => v (n + 1)) ∈ Slowing := ⟨fun _ _ h => hv.1 (by omega), fun _ _ h => hv.2 (by omega)⟩

/-- The books credit no more than what is paid. -/
lemma late_ge (hv : v ∈ Slowing) : v 1 + v 2 + (lateBooks v M α C κ y ζ M).got ≤ lateGot v M α C κ y ζ := by
  unfold lateGot
  suffices h : ∀ T, (lateBooks v M α C κ y ζ T).got ≤ ∑ t ∈ range T, match lateDo v M α C κ y ζ t with
      | .earn => v ((lateBooks v M α C κ y ζ t).own + 3)
      | .use => ζ t
      | .practise => y (lateBooks v M α C κ y ζ t).seen by linarith [h M]
  intro T
  induction T with
  | zero => simp [lateBooks, life, live]
  | succ T ih =>
    rw [sum_range_succ, lateBooks, life, live]
    unfold lateDo at ih ⊢
    rw [lateBooks, life] at ih ⊢
    cases h : rule (fun n => v (n + 1)) M α C (live (fun n => v (n + 1)) κ y ζ (fun _ => rule (fun n => v (n + 1)) M α C) T) <;> simp only [step]
    · have := hv.1 (show (live (fun n => v (n + 1)) κ y ζ (fun _ => rule (fun n => v (n + 1)) M α C) T).own + 1 + 1 ≤ (live (fun n => v (n + 1)) κ y ζ (fun _ => rule (fun n => v (n + 1)) M α C) T).own + 3 by omega)
      linarith
    · linarith
    · linarith

/-- **It uses only pay it has seen.** After `t` of the books' episodes the earner was asked `own + 2` times. If two earners agree on those pays, the books are the same and so is what is done next. Nothing is read of an earner at `0`. -/
theorem late_seen {w : ℕ → ℝ} : ∀ t, (∀ n, 1 ≤ n → n ≤ (lateBooks v M α C κ y ζ t).own + 2 → v n = w n) → lateBooks v M α C κ y ζ t = lateBooks w M α C κ y ζ t ∧ lateDo v M α C κ y ζ t = lateDo w M α C κ y ζ t := by
  have act : ∀ s : Book, (∀ n, 1 ≤ n → n ≤ s.own + 2 → v n = w n) → rule (fun n => v (n + 1)) M α C s = rule (fun n => w (n + 1)) M α C s := fun s h => by
    have h1 := h (s.own + 1) (by omega) (by omega)
    have h2 := h (s.own + 1 + 1) (by omega) (by omega)
    have hr : reach (fun n => v (n + 1)) M s.own = reach (fun n => w (n + 1)) M s.own := by simp only [reach, h1, h2]
    have e1 : Room (fun n => v (n + 1)) M α C s = Room (fun n => w (n + 1)) M α C s := by simp only [Room, hr, h2]
    have e2 : Affords (fun n => v (n + 1)) M α C s = Affords (fun n => w (n + 1)) M α C s := by simp only [Affords, hr, h2]
    by_cases r : Room (fun n => w (n + 1)) M α C s
    · rw [rule, rule, ite_eq_left (e1.mpr r), ite_eq_left r]
    · rw [rule, rule, ite_eq_right (e1.symm ▸ r), ite_eq_right r]
      by_cases a : Affords (fun n => w (n + 1)) M α C s ∧ reach (fun n => w (n + 1)) M s.own ≤ s.ref
      · rw [ite_eq_left a, ite_eq_left ⟨e2.mpr a.1, hr ▸ a.2⟩]
      · rw [ite_eq_right a, ite_eq_right fun h => a ⟨e2.mp h.1, hr ▸ h.2⟩]
  intro t
  induction t with
  | zero => exact fun h => ⟨rfl, act _ h⟩
  | succ t ih =>
    intro h
    have e : ∀ v : ℕ → ℝ, lateBooks v M α C κ y ζ (t + 1) = step (fun n => v (n + 1)) κ y ζ t (lateBooks v M α C κ y ζ t) (lateDo v M α C κ y ζ t) := fun _ => rfl
    have mono : (lateBooks v M α C κ y ζ t).own ≤ (lateBooks v M α C κ y ζ (t + 1)).own := by
      rw [e]; cases lateDo v M α C κ y ζ t <;> simp [step]
    obtain ⟨h1, h2⟩ := ih fun n a b => h n a (by omega)
    have h3 : lateBooks v M α C κ y ζ (t + 1) = lateBooks w M α C κ y ζ (t + 1) := by
      rw [e w, ← h1, ← h2, e v]
      cases hd : lateDo v M α C κ y ζ t with
      | earn =>
        have : (lateBooks v M α C κ y ζ (t + 1)).own = (lateBooks v M α C κ y ζ t).own + 1 := by rw [e, hd]; rfl
        have := h ((lateBooks v M α C κ y ζ t).own + 1 + 1) (by omega) (by omega)
        simp only [step, this]
      | use => rfl
      | practise => rfl
    refine ⟨h3, ?_⟩
    have := act _ h
    unfold lateDo; rw [this, h3]

/-- **Safe one behind.** Never practising makes at most `1 + α` times as much, plus `C` and one episode of the earner at its best. -/
theorem late_safe (hv : v ∈ Slowing) (h0 : 0 ≤ v 1) (hα : 0 ≤ α) (hC : 0 ≤ C) (hy : ∀ x, 0 ≤ y x) (hz : ∀ t, 0 ≤ ζ t) : ∑ t ∈ range (M + 2), v (t + 1) ≤ (1 + α) * lateGot v M α C κ y ζ + C + v (M + 2) := by
  have h1 := safe (κ := κ) (N := M) (slowing_next hv) h0 hα hC hy hz fun _ s => rule_affords (slowing_next hv) h0 hα s
  have h2 := late_ge (M := M) (α := α) (C := C) (κ := κ) (y := y) (ζ := ζ) hv
  have h3 : ∑ t ∈ range (M + 2), v (t + 1) = v 1 + ∑ t ∈ range M, v (t + 1 + 1) + v (M + 2) := by
    rw [sum_range_succ, sum_range_succ', add_comm (∑ _ ∈ _, _)]
  have h4 := mul_le_mul_of_nonneg_left h2 (by linarith : 0 ≤ 1 + α)
  have h5 : 0 ≤ v 2 := h0.trans (hv.1 (by norm_num))
  have h6 := mul_nonneg hα h0
  have h7 := mul_nonneg hα h5
  rw [h3]; linarith

/-- `near_any` for the rule one behind. `P`: nothing pays more in the mean. -/
theorem late_any [Nonempty k] {P : ℝ} (hv : v ∈ Slowing) (h0 : 0 ≤ v 1) (hα : 0 ≤ α) (hC : 0 ≤ C) (hn : Begins (fun n => v (n + 1)) M α C n0) (hp1 : 0 < p1) (hP : P0.PosDef) (hℓ : 0 < ℓ) (world : World Pr ℱ ρ q p1 θ pay)
    (hpick : pick = learner (p1 ^ 2) ℓ β P0 S0 (fun _ => q) (ripe ρ q)) (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (hG : ∑ a, ∑ n ∈ range (M - n0), (1 - ρ a n) ≤ G) (hq : ∀ a, 0 ≤ q a ⬝ᵥ θ ∧ q a ⬝ᵥ θ ≤ m) {a0 : W} (ha0 : q a0 ⬝ᵥ θ = m) (hmP : m ≤ P) (hPp : P ≤ p1) (hvP : v (M + 2) ≤ P)
    (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ) (hδ : 0 < δ) (hδ1 : δ ≤ 1) (hβ : √(Belief.energy P0 S0 θ + room (p1 ^ 2) Λ (M - n0) P0 + 2 * Real.log (1 / δ)) ≤ β) (hZ : √(2 * p1 ^ 2 * (M - n0 : ℕ) * Real.log (1 / δ)) ≤ Z)
    (hκ : p1 ≤ κ) (hz : ∀ ω t, 0 ≤ z ω t) (case : reach (fun n => v (n + 1)) M n0 ≤ m ∧ Covers (fun n => v (n + 1)) M α C n0 (fun x => (x - (x / b : ℕ)) * m) (lost (p1 ^ 2) ℓ β X Λ 0 0 Z P0 (M - n0) + G * m) m ∨ m ≤ v 2)
    (hd : Causal ℱ d) (mu : ∀ t, Measurable fun ω => u ω t) (hu : ∀ ω t, u ω t ≤ m) :
    value Pr v pay u d (M + 2) ≤ ENNReal.ofReal (1 + α) * ∫⁻ ω, ENNReal.ofReal (lateGot v M α C κ (came b K skill pick (pay ω)) (z ω)) ∂Pr + ENNReal.ofReal (C + n0 * m + 2 * δ * (M * m) + 2 * P) := by
  have hw := slowing_next hv
  have hm0 : 0 ≤ m := (hq a0).1.trans (hq a0).2
  have hPP := hm0.trans hmP
  have mpay : ∀ l a, Measurable fun ω => pay ω l a := fun l a => (world.known l a).mono (ℱ.le _) le_rfl
  have hr : 0 ≤ C + n0 * m + 2 * δ * (M * m) := by positivity
  have mono : ENNReal.ofReal (1 + α) * ∫⁻ ω, ENNReal.ofReal (agent (fun n => v (n + 1)) M α C κ b K skill pick (pay ω) (z ω) M).got ∂Pr ≤ ENNReal.ofReal (1 + α) * ∫⁻ ω, ENNReal.ofReal (lateGot v M α C κ (came b K skill pick (pay ω)) (z ω)) ∂Pr := by
    refine mul_le_mul' le_rfl (lintegral_mono fun ω => ENNReal.ofReal_le_ofReal ?_)
    have h2 : 0 ≤ v 2 := h0.trans (hv.1 (by norm_num))
    exact le_trans (by linarith) (late_ge (M := M) (α := α) (C := C) (κ := κ) hv)
  -- any agent makes at most `f t` in episode `t`, but for the last two
  have rival : ∀ f : ℕ → ℝ, (∀ t, 0 ≤ f t) → (∀ t < M, ∀ n ≤ t, v (n + 1) ≤ f t) → (∀ t < M, m ≤ f t) → value Pr v pay u d (M + 2) ≤ ENNReal.ofReal (∑ t ∈ range M, f t) + ENNReal.ofReal (2 * P) := fun f f0 f1 f2 => by
    have hB : ∀ t, m ≤ if t < M then f t else P := fun t => by split_ifs with h; exacts [f2 t h, hmP]
    have := value_le (v := v) (N := M + 2) (B := fun t => if t < M then f t else P) hd mpay mu (fun t _ => hm0.trans (hB t)) (fun t ht n hnt => ?_) (fun ω t _ => (hu ω t).trans (hB t)) fun t _ => world.top hρ fun a => ⟨(hq a).1, (hq a).2.trans (hB t)⟩
    · refine this.trans_eq ?_
      rw [← ENNReal.ofReal_add (sum_nonneg fun t _ => f0 t) (by positivity), sum_range_succ, sum_range_succ]
      simp only [lt_irrefl, ite_false, show ¬ M + 1 < M by omega]
      rw [sum_congr rfl fun t ht => ite_eq_left (mem_range.1 ht)]; congr 1; ring
    · split_ifs with h
      · exact f1 t h n hnt
      · exact (hv.1 (by omega)).trans hvP
  rw [ENNReal.ofReal_add hr (by positivity), ← add_assoc]
  rcases case with ⟨hp, cov⟩ | hm
  · refine (rival (fun _ => m) (fun _ => hm0) (fun t ht n hnt => ?_) fun _ _ => le_rfl).trans (add_le_add ?_ le_rfl)
    · refine (hv.1 (by omega : n + 1 ≤ n + 1 + 1)).trans ?_
      rcases le_total n0 n with h | h
      · exact (reach_le hw h (by omega)).trans hp
      · exact (hv.1 (by omega : n + 1 + 1 ≤ n0 + 1 + 1)).trans ((reach_self hw _).trans hp)
    · rw [sum_const, card_range, nsmul_eq_mul]
      exact (near_best (b := b) (K := K) (skill := skill) (z := z) hw h0 hα hC hn hp1 hP hℓ world hpick hρ hG hq ha0 (hmP.trans hPp) hX hL hδ hδ1 hβ hZ hκ hz hp cov).trans (add_le_add mono le_rfl)
  · refine (rival (fun t => v (t + 1 + 1)) (fun t => h0.trans (hv.1 (by omega))) (fun t _ n hnt => hv.1 (by omega)) fun t _ => hm.trans (hv.1 (by omega))).trans (add_le_add ?_ le_rfl)
    refine (near_sure (v := fun n => v (n + 1)) (κ := κ) (b := b) (K := K) (skill := skill) (pick := pick) (z := z) hw h0 hα hC world hz).trans (add_le_add mono (ENNReal.ofReal_le_ofReal ?_))
    have : 0 ≤ n0 * m := by positivity
    have : 0 ≤ 2 * δ * (M * m) := by positivity
    linarith

/-- **On average over the worlds, with nothing used before it is seen**: `bayes_near` for the rule one behind, in a life of `M + 2` episodes. -/
theorem bayes_late [Nonempty k] {Θ : Type*} [MeasurableSpace Θ] {μ : Measure Θ} [IsProbabilityMeasure μ] {Pr : Θ → Measure Ω} [∀ x, IsProbabilityMeasure (Pr x)] {ℱ : Θ → Filtration ℕ mΩ} {θ : Θ → k → ℝ} {m : Θ → ℝ} {pay : Θ → Ω → List W → W → ℝ} {z u : Θ → Ω → ℕ → ℝ} {d : Θ → Ω → ℕ → Act W} {A : Set Θ} {P δ' : ℝ}
    (hv : v ∈ Slowing) (h0 : 0 ≤ v 1) (hα : 0 ≤ α) (hC : 0 ≤ C) (hn : Begins (fun n => v (n + 1)) M α C n0) (hp1 : 0 < p1) (hP : P0.PosDef) (hℓ : 0 < ℓ) (world : ∀ x, World (Pr x) (ℱ x) ρ q p1 (θ x) (pay x))
    (hρ : ∀ a n, 0 ≤ ρ a n ∧ ρ a n ≤ 1) (hG : ∑ a, ∑ n ∈ range (M - n0), (1 - ρ a n) ≤ G) (hq : ∀ x a, 0 ≤ q a ⬝ᵥ θ x ∧ q a ⬝ᵥ θ x ≤ m x) (best : ∀ x, ∃ a, q a ⬝ᵥ θ x = m x) (hmP : ∀ x, m x ≤ P) (hPp : P ≤ p1) (hvP : v (M + 2) ≤ P)
    (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ) (hδ : 0 < δ) (hδ1 : δ ≤ 1) (hZ : √(2 * p1 ^ 2 * (M - n0 : ℕ) * Real.log (1 / δ)) ≤ Z) (hκ : p1 ≤ κ) (hz : ∀ x ω t, 0 ≤ z x ω t) (hd : ∀ x, Causal (ℱ x) (d x)) (mu : ∀ x t, Measurable fun ω => u x ω t) (hu : ∀ x ω t, u x ω t ≤ m x)
    (mA : MeasurableSet A) (hA : μ A ≤ ENNReal.ofReal δ') (hδ' : 0 ≤ δ') (hβ : ∀ x ∉ A, √(Belief.energy P0 S0 (θ x) + room (p1 ^ 2) Λ (M - n0) P0 + 2 * Real.log (1 / δ)) ≤ β)
    (case : ∀ x ∉ A, reach (fun n => v (n + 1)) M n0 ≤ m x ∧ Covers (fun n => v (n + 1)) M α C n0 (fun t => (t - (t / b : ℕ)) * m x) (lost (p1 ^ 2) ℓ β X Λ 0 0 Z P0 (M - n0) + G * m x) (m x) ∨ m x ≤ v 2) :
    ∫⁻ x, value (Pr x) v (pay x) (u x) (d x) (M + 2) ∂μ ≤ ENNReal.ofReal (1 + α) * ∫⁻ x, ∫⁻ ω, ENNReal.ofReal (lateGot v M α C κ (came b K skill (learner (p1 ^ 2) ℓ β P0 S0 (fun _ => q) (ripe ρ q)) (pay x ω)) (z x ω)) ∂Pr x ∂μ + ENNReal.ofReal (C + (n0 + 2) * P + 2 * δ * (M * P) + δ' * ((M + 2) * P)) := by
  obtain ⟨x0⟩ : Nonempty Θ := by
    by_contra h; rw [not_nonempty_iff] at h
    have := measure_univ (μ := μ); rw [Set.eq_empty_of_isEmpty (Set.univ : Set Θ), measure_empty] at this; exact zero_ne_one this
  have hm0 : ∀ x, 0 ≤ m x := fun x => (best x).elim fun a _ => (hq x a).1.trans (hq x a).2
  have hPP : 0 ≤ P := (hm0 x0).trans (hmP x0)
  refine over_worlds (μ := μ) (by positivity) (by positivity) hδ' mA hA (fun x hx => ?_) fun x _ => ?_
  · obtain ⟨a0, ha0⟩ := best x
    refine (late_any (b := b) (K := K) (skill := skill) (z := z x) hv h0 hα hC hn hp1 hP hℓ (world x) rfl hρ hG (hq x) ha0 (hmP x) hPp hvP hX hL hδ hδ1 (hβ x hx) hZ hκ (hz x) (case x hx) (hd x) (mu x) (hu x)).trans ?_
    rw [show C + (n0 + 2) * P + 2 * δ * (M * P) = C + n0 * P + 2 * δ * (M * P) + 2 * P by ring]
    have := hmP x
    gcongr
  · have := value_top (N := M + 2) (v := v) (world x) hρ hPP (fun a => ⟨(hq x a).1, (hq x a).2.trans (hmP x)⟩) (fun t ht => (hv.1 (by omega)).trans hvP) (hd x) (mu x) fun ω t => (hu x ω t).trans (hmP x)
    simpa using this
end Late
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
#print axioms Bamdp.OneLife.ripe_behind
#print axioms Bamdp.OneLife.value_le
#print axioms Bamdp.OneLife.ripe_life
#print axioms Bamdp.OneLife.near_any
#print axioms Bamdp.OneLife.bayes_near
#print axioms Bamdp.OneLife.bayes_all
#print axioms Bamdp.OneLife.learns_all
#print axioms Bamdp.OneLife.late_seen
#print axioms Bamdp.OneLife.late_safe
#print axioms Bamdp.OneLife.late_any
#print axioms Bamdp.OneLife.bayes_late
