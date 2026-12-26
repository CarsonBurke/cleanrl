import BamdpSmallSteps
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic

/-!
# `stuck` and `kept_lot` for policies

The setting is that of `BamdpWholeLife`: any worlds, any acts, any law at the start. At each time `t` some acts, `D t`, go on with a practice; which they are may depend on the past. Pay (`bet`): each act that goes on, all before having done so, costs `c`; the `m + 1`-th earns `G`; all else is 0.

* `fresh`: every policy whose chance to go on, **given all that is remembered**, is at most `κ` at every act, earns at most 0 if `κ ^ m * G ≤ c * ∑ j ≤ m, κ ^ j`. `fresh_eq`: with the chance `κ` at every act the pay is `κ * (κ ^ m * G - c * ∑ j ≤ m, κ ^ j)`, so this is just where never to begin stops being best. `stuck` asks for `κ ^ m * G ≤ c`, which is more than needed.
* `kept_draw`: a draw that is remembered from the start and followed. The pay is `z * (G - (m + 1) c)`, `z` the chance that the draw says to go on.
* `own_acts`: **the same pay without any draw kept**: begin with chance `z`, then go on because you have begun.
* `contrast`: all in one world with one continuous draw at hand. Following the draw, every act goes on with the chance `z` only, as seen without the draw, and the pay is above 0. The policies with chances up to `κ` given the past (they see the draw too) have at most 0, for `κ` much above `z`.
So what is stuck is not noise without a draw. It is a policy whose act is uncertain at every step **given what it remembers**. What the draw or the first act does is to make the later acts certain.
* `start_linear`: pay is an integral over what is remembered at the start. So it is linear in the law of a draw made there, for any two laws, and with no ratio between them.
-/

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace Review

universe u
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
  {μ : Measure (Θ × S)} {q : World Θ S A O} {π : Policy S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (π t)]
  {D : ∀ t, Set (Past S A O t × A)} {c G κ z : ℝ} {m N : ℕ}

/-- All acts so far went on. -/
def On (D : ∀ t, Set (Past S A O t × A)) : ∀ t, Set (Past S A O t)
  | 0 => Set.univ
  | t + 1 => {h | h.1 ∈ On D t ∧ (h.1, h.2.1) ∈ D t}

lemma on_meas (hD : ∀ t, MeasurableSet (D t)) : ∀ t, MeasurableSet (On D t)
  | 0 => MeasurableSet.univ
  | t + 1 => ((on_meas hD t).preimage (past_meas t)).inter ((hD t).preimage (act_meas t))

open Classical in
/-- The pay: a cost for each act that goes on, `G` at the `m + 1`-th, nothing once one did not go on. -/
noncomputable def bet (D : ∀ t, Set (Past S A O t × A)) (c G : ℝ) (m t : ℕ) (h : Past S A O (t + 1)) : ℝ := (On D (t + 1)).indicator (fun _ => if t < m then -c else if t = m then G - c else 0) h

/-- The chance that the first `t` acts all went on. -/
noncomputable def far (μ : Measure (Θ × S)) (q : World Θ S A O) (π : Policy S A O) (D : ∀ t, Set (Past S A O t × A)) (t : ℕ) : ℝ := (life μ q π t).real (Prod.snd ⁻¹' On D t)

lemma far_zero : far μ q π D 0 = 1 := by have := life_prob (μ := μ) (q := q) (π := π) 0; simp [far, On]

lemma far_nonneg (t : ℕ) : 0 ≤ far μ q π D t := measureReal_nonneg

/-- One act more: any part of the pasts, and those of them from which the act goes on. -/
lemma on_succ (hD : ∀ t, MeasurableSet (D t)) (t : ℕ) {E : Set (Past S A O t)} (hE : MeasurableSet E) :
    life μ q π (t + 1) (Prod.snd ⁻¹' {h | h.1 ∈ E ∧ (h.1, h.2.1) ∈ D t}) = ∫⁻ x, (Prod.snd ⁻¹' E).indicator (fun x => π t x.2 {a | (x.2, a) ∈ D t}) x ∂life μ q π t := by
  classical
  have mE : MeasurableSet (Prod.snd ⁻¹' {h | h.1 ∈ E ∧ (h.1, h.2.1) ∈ D t} : Set (Θ × Past S A O (t + 1))) := ((hE.preimage (past_meas t)).inter ((hD t).preimage (act_meas t))).preimage measurable_snd
  rw [← lintegral_indicator_one mE, lint_succ t (measurable_one.indicator mE)]
  refine lintegral_congr fun x => ?_
  have mD : MeasurableSet {a | (x.2, a) ∈ D t} := measurable_prodMk_left (hD t)
  by_cases hx : x.2 ∈ E
  · rw [Set.indicator_of_mem (by exact hx), ← lintegral_indicator_one mD]
    refine lintegral_congr fun a => ?_
    by_cases ha : (x.2, a) ∈ D t <;> simp [Set.indicator, hx, ha]
  · rw [Set.indicator_of_notMem (by exact hx)]
    simp [Set.indicator, hx]

/-- What `bet` pays in the mean. -/
lemma bet_worth (hD : ∀ t, MeasurableSet (D t)) (hN : m < N) : worth μ q π (bet D c G m) N = G * far μ q π D (m + 1) - c * ∑ t ∈ range (m + 1), far μ q π D (t + 1) := by
  have h1 : ∀ t, mean μ q π (t + 1) (bet D c G m t) = (if t < m then -c else if t = m then G - c else 0) * far μ q π D (t + 1) := fun t => by
    have e : ∀ x : Θ × Past S A O (t + 1), bet D c G m t x.2 = (Prod.snd ⁻¹' On D (t + 1)).indicator (fun _ => if t < m then -c else if t = m then G - c else 0) x := fun x => rfl
    simp only [mean, e]
    rw [integral_indicator ((on_meas hD (t + 1)).preimage measurable_snd), setIntegral_const, far, smul_eq_mul, mul_comm]
  rw [worth, ← sum_subset (range_subset_range.2 hN) fun t _ ht => by
    rw [h1]; have := mem_range.not.1 ht; rw [ite_eq_right (by omega), ite_eq_right (by omega), zero_mul]]
  rw [sum_range_succ, sum_congr rfl fun t ht => by rw [h1, ite_eq_left (mem_range.1 ht)], h1, ite_eq_right (lt_irrefl m), ite_eq_left rfl, sum_range_succ, ← mul_sum]; ring

/-- **Uncertain at every act: stuck.** `π` is any policy, what it remembers may hold any draw. Given that, it goes on with a chance of at most `κ`, at every act. -/
theorem fresh (hD : ∀ t, MeasurableSet (D t)) (hκ0 : 0 ≤ κ) (hκ : ∀ t p, π t p {a | (p, a) ∈ D t} ≤ ENNReal.ofReal κ) (hc : 0 ≤ c) (h : κ ^ m * G ≤ c * ∑ j ∈ range (m + 1), κ ^ j) (hN : m < N) :
    worth μ q π (bet D c G m) N ≤ 0 := by
  have h1 : ∀ t, far μ q π D (t + 1) ≤ κ * far μ q π D t := fun t => by
    have hP := life_prob (μ := μ) (q := q) (π := π) t
    have mO : MeasurableSet (Prod.snd ⁻¹' On D t : Set (Θ × Past S A O t)) := (on_meas hD t).preimage measurable_snd
    have h2 : life μ q π (t + 1) (Prod.snd ⁻¹' On D (t + 1)) ≤ ENNReal.ofReal κ * life μ q π t (Prod.snd ⁻¹' On D t) := by
      rw [← lintegral_indicator_one mO, ← lintegral_const_mul _ (measurable_one.indicator mO)]
      refine (on_succ hD t (on_meas hD t)).trans_le (lintegral_mono fun x => ?_)
      by_cases hx : x ∈ (Prod.snd ⁻¹' On D t : Set (Θ × Past S A O t))
      · rw [Set.indicator_of_mem hx, Set.indicator_of_mem hx, Pi.one_apply, mul_one]; exact hκ t x.2
      · rw [Set.indicator_of_notMem hx, Set.indicator_of_notMem hx, mul_zero]
    have h3 := ENNReal.toReal_mono (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (measure_ne_top _ _)) h2
    rwa [ENNReal.toReal_mul, ENNReal.toReal_ofReal hκ0] at h3
  have h2 : ∀ j t, far μ q π D (t + j) ≤ κ ^ j * far μ q π D t := fun j t => by
    induction j with
    | zero => simp
    | succ j ih => calc _ ≤ κ * far μ q π D (t + j) := h1 (t + j)
        _ ≤ κ * (κ ^ j * far μ q π D t) := mul_le_mul_of_nonneg_left ih hκ0
        _ = _ := by ring
  rw [bet_worth hD hN]
  have f0 := far_nonneg (μ := μ) (q := q) (π := π) (D := D)
  rcases (f0 (m + 1)).eq_or_lt with h3 | h3
  · rw [← h3, mul_zero, zero_sub]; exact neg_nonpos.2 (mul_nonneg hc (sum_nonneg fun t _ => f0 _))
  have hκp : 0 < κ := hκ0.lt_of_ne fun h4 => by have := h1 m; rw [← h4, zero_mul] at this; exact absurd h3 (not_lt.2 this)
  have h4 : far μ q π D (m + 1) * ∑ j ∈ range (m + 1), κ ^ j ≤ κ ^ m * ∑ t ∈ range (m + 1), far μ q π D (t + 1) := by
    rw [mul_sum, mul_sum]
    refine sum_le_sum fun t ht => ?_
    have h5 := mem_range.1 ht
    have h6 := h2 (m - t) (t + 1)
    rw [show t + 1 + (m - t) = m + 1 by omega] at h6
    calc _ ≤ κ ^ (m - t) * far μ q π D (t + 1) * κ ^ t := mul_le_mul_of_nonneg_right h6 (by positivity)
      _ = κ ^ (m - t + t) * far μ q π D (t + 1) := by rw [pow_add]; ring
      _ = _ := by rw [Nat.sub_add_cancel (by omega)]
  refine le_of_mul_le_mul_left ?_ (pow_pos hκp m)
  have h5 := mul_le_mul_of_nonneg_left h h3.le
  have h6 := mul_le_mul_of_nonneg_left h4 hc
  nlinarith

/-- The chance that the act goes on, given the past, is known: the pay. -/
theorem fresh_eq (hD : ∀ t, MeasurableSet (D t)) (hκ0 : 0 ≤ κ) (hκ : ∀ t p, π t p {a | (p, a) ∈ D t} = ENNReal.ofReal κ) (hN : m < N) :
    worth μ q π (bet D c G m) N = κ * (κ ^ m * G - c * ∑ j ∈ range (m + 1), κ ^ j) := by
  have h1 : ∀ t, far μ q π D t = κ ^ t := fun t => by
    induction t with
    | zero => rw [far_zero, pow_zero]
    | succ t ih =>
      have mO : MeasurableSet (Prod.snd ⁻¹' On D t : Set (Θ × Past S A O t)) := (on_meas hD t).preimage measurable_snd
      have h2 : life μ q π (t + 1) (Prod.snd ⁻¹' On D (t + 1)) = ENNReal.ofReal κ * life μ q π t (Prod.snd ⁻¹' On D t) := by
        refine (on_succ hD t (on_meas hD t)).trans ?_
        simp only [hκ]
        rw [lintegral_indicator_const mO]
      rw [far, Measure.real, h2, ENNReal.toReal_mul, ENNReal.toReal_ofReal hκ0, pow_succ', ← ih]; rfl
  rw [bet_worth hD hN]; simp only [h1, pow_succ, ← sum_mul]; ring

/-- What was remembered at the start. -/
def begun : ∀ t, Past S A O t → S
  | 0, p => p
  | t + 1, h => begun t h.1

lemma begun_meas : ∀ t, Measurable (begun (S := S) (A := A) (O := O) t)
  | 0 => measurable_id
  | t + 1 => (begun_meas t).comp (past_meas t)

open Classical in
/-- What is common to the next two: from the first act on nothing is left to chance. -/
lemma sure (hD : ∀ t, MeasurableSet (D t)) {z : ℝ} (h : ∀ t, far μ q π D (t + 1) = z) (hN : m < N) : worth μ q π (bet D c G m) N = z * (G - (m + 1) * c) := by
  rw [bet_worth hD hN]; simp only [h, sum_const, card_range, nsmul_eq_mul]; push_cast; ring

open Classical in
/-- **A draw that is remembered and followed.** `Z`: what was drawn at the start says to go on. -/
theorem kept_draw (hD : ∀ t, MeasurableSet (D t)) {Z : Set S} (hZ : MeasurableSet Z) (h : ∀ t p, π t p {a | (p, a) ∈ D t} = if begun t p ∈ Z then 1 else 0) (hN : m < N) :
    (∀ t, far μ q π D (t + 1) = μ.real (Prod.snd ⁻¹' Z)) ∧ worth μ q π (bet D c G m) N = μ.real (Prod.snd ⁻¹' Z) * (G - (m + 1) * c) := by
  have mZ : ∀ t, MeasurableSet {p : Past S A O t | begun t p ∈ Z} := fun t => hZ.preimage (begun_meas t)
  have hs : ∀ t (E : Set (Past S A O t)), MeasurableSet E → ∫⁻ x, (Prod.snd ⁻¹' E).indicator (fun x : Θ × Past S A O t => π t x.2 {a | (x.2, a) ∈ D t}) x ∂life μ q π t = life μ q π t (Prod.snd ⁻¹' (E ∩ {p | begun t p ∈ Z})) := fun t E hE => by
    rw [← lintegral_indicator_one ((hE.inter (mZ t)).preimage measurable_snd)]
    refine lintegral_congr fun x => ?_
    by_cases h1 : x.2 ∈ E <;> by_cases h2 : begun t x.2 ∈ Z <;> simp [Set.indicator, h, h1, h2]
  have h1 : ∀ t, life μ q π t (Prod.snd ⁻¹' (On D t ∩ {p | begun t p ∈ Z})) = μ (Prod.snd ⁻¹' Z) := fun t => by
    induction t with
    | zero => simp only [On, Set.univ_inter]; rfl
    | succ t ih =>
      have e : (On D (t + 1) ∩ {p | begun (t + 1) p ∈ Z}) = {h : Past S A O (t + 1) | h.1 ∈ On D t ∩ {p | begun t p ∈ Z} ∧ (h.1, h.2.1) ∈ D t} := by
        ext h; simp only [On, begun, Set.mem_inter_iff, Set.mem_ofPred_eq]; tauto
      rw [e, on_succ hD t ((on_meas hD t).inter (mZ t)), hs t _ ((on_meas hD t).inter (mZ t)), Set.inter_assoc, Set.inter_self, ih]
  have h2 : ∀ t, far μ q π D (t + 1) = μ.real (Prod.snd ⁻¹' Z) := fun t => by
    rw [far, Measure.real, Measure.real, ← h1 t, ← hs t _ (on_meas hD t)]; exact congrArg _ (on_succ hD t (on_meas hD t))
  exact ⟨h2, sure hD h2 hN⟩

open Classical in
/-- **The same without a draw kept**: begin with chance `z`, then go on for the reason that you have begun. The policy remembers its own acts, and that is enough. -/
theorem own_acts (hD : ∀ t, MeasurableSet (D t)) (hz : 0 ≤ z) (h0 : ∀ p, π 0 p {a | (p, a) ∈ D 0} = ENNReal.ofReal z) (h : ∀ t p, p ∈ On D (t + 1) → π (t + 1) p {a | (p, a) ∈ D (t + 1)} = 1) (hN : m < N) :
    worth μ q π (bet D c G m) N = z * (G - (m + 1) * c) := by
  have h1 : ∀ t, far μ q π D (t + 1) = z := fun t => by
    induction t with
    | zero =>
      have h2 : life μ q π (0 + 1) (Prod.snd ⁻¹' On D (0 + 1)) = ENNReal.ofReal z := by
        have hP := life_prob (μ := μ) (q := q) (π := π) 0
        refine (on_succ hD 0 (on_meas hD 0)).trans ?_
        simp only [h0]; rw [lintegral_indicator_const ((on_meas hD 0).preimage measurable_snd)]; simp [On]
      rw [far, Measure.real, h2, ENNReal.toReal_ofReal hz]
    | succ t ih =>
      have h2 : life μ q π (t + 1 + 1) (Prod.snd ⁻¹' On D (t + 1 + 1)) = life μ q π (t + 1) (Prod.snd ⁻¹' On D (t + 1)) := by
        refine (on_succ hD (t + 1) (on_meas hD (t + 1))).trans ?_
        rw [← lintegral_indicator_one ((on_meas hD (t + 1)).preimage measurable_snd)]
        refine lintegral_congr fun x => ?_
        by_cases hx : x ∈ (Prod.snd ⁻¹' On D (t + 1) : Set (Θ × Past S A O (t + 1)))
        · rw [Set.indicator_of_mem hx, Set.indicator_of_mem hx, h t x.2 hx]; rfl
        · rw [Set.indicator_of_notMem hx, Set.indicator_of_notMem hx]
      rw [far, Measure.real, h2]; exact ih
  exact sure hD h1 hN

/-! ### All in one world -/

/-- Follow the draw: go on if and only if it is at most `z`. -/
noncomputable def follow (z : ℝ) : Policy ℝ Bool Unit := fun t => Kernel.deterministic (fun p => decide (begun t p ≤ z)) (measurable_to_bool (by
  have : (fun p : Past ℝ Bool Unit t => decide (begun t p ≤ z)) ⁻¹' {true} = begun t ⁻¹' Set.Iic z := by ext p; simp
  rw [this]; exact measurableSet_Iic.preimage (begun_meas t)))

/-- One world, one number drawn evenly from `[0, 1]` at the start. -/
noncomputable def drawn : Measure (Unit × ℝ) := (Measure.dirac ()).prod (volume.restrict (Set.Icc 0 1))

instance : IsProbabilityMeasure (volume.restrict (Set.Icc (0 : ℝ) 1)) := ⟨by simp⟩
instance : IsProbabilityMeasure drawn := by unfold drawn; infer_instance
instance (z : ℝ) (t : ℕ) : IsMarkovKernel (follow z t) := by unfold follow; infer_instance

/-- To go on is `true`. -/
def yes (t : ℕ) : Set (Past ℝ Bool Unit t × Bool) := {y | y.2 = true}

/-- **The contrast, as one statement about policies.** One world, one continuous draw at the start that every policy remembers.
Following the draw: each act goes on with the chance `z` (seen without the draw), and the pay is `z (G - (m + 1) c)`, more than 0. Any policy whose chance to go on, given all that it remembers, is at most `κ` at every act: at most 0, as long as `κ ^ m G ≤ c ∑ κ ^ j`. -/
theorem contrast (hz0 : 0 < z) (hz1 : z ≤ 1) (hκ0 : 0 ≤ κ) (hc : 0 ≤ c) (hG : (m + 1) * c < G) (h : κ ^ m * G ≤ c * ∑ j ∈ range (m + 1), κ ^ j) (hN : m < N) (q : World Unit ℝ Bool Unit) [∀ t, IsMarkovKernel (q t)] :
    (∀ t, far drawn q (follow z) yes (t + 1) = z) ∧ worth drawn q (follow z) (bet yes c G m) N = z * (G - (m + 1) * c) ∧ 0 < worth drawn q (follow z) (bet yes c G m) N ∧
      ∀ π : Policy ℝ Bool Unit, (∀ t, IsMarkovKernel (π t)) → (∀ t p, π t p {true} ≤ ENNReal.ofReal κ) → worth drawn q π (bet yes c G m) N ≤ 0 := by
  classical
  have hD : ∀ t, MeasurableSet (yes t) := fun t => measurableSet_eq_fun measurable_snd measurable_const
  have e : drawn.real (Prod.snd ⁻¹' Set.Iic z) = z := by
    have h1 : (Prod.snd ⁻¹' Set.Iic z : Set (Unit × ℝ)) = Set.univ ×ˢ Set.Iic z := by ext x; simp
    rw [Measure.real, h1, drawn, Measure.prod_prod, Measure.restrict_apply measurableSet_Iic]
    have h2 : Set.Iic z ∩ Set.Icc 0 1 = Set.Icc 0 z := by
      ext x; simp only [Set.mem_inter_iff, Set.mem_Iic, Set.mem_Icc]
      exact ⟨fun h => ⟨h.2.1, h.1⟩, fun h => ⟨h.2, h.1, h.2.trans hz1⟩⟩
    rw [h2]; simp [hz0.le]
  obtain ⟨h1, h2⟩ := kept_draw (μ := drawn) (q := q) (π := follow z) (c := c) (G := G) hD (measurableSet_Iic (a := z)) (fun t p => by
    have : {a | (p, a) ∈ yes t} = {true} := by ext a; simp [yes]
    rw [this, follow, Kernel.deterministic_apply, Measure.dirac_apply' _ (measurableSet_singleton _)]
    by_cases hp : begun t p ≤ z <;> simp [hp]) hN
  rw [e] at h1 h2
  refine ⟨h1, h2, by rw [h2]; exact mul_pos hz0 (by linarith), fun π _ hπ => fresh hD hκ0 (fun t p => ?_) hc h hN⟩
  have : {a | (p, a) ∈ yes t} = {true} := by ext a; simp [yes]
  rw [this]; exact hπ t p

/-- The hypotheses can be met: six acts at cost 1 each, gain 10, a draw followed with chance 1/100, against chances up to 1/2. -/
example : 0 < worth drawn (fun _ => Kernel.const _ (Measure.dirac ())) (follow (1 / 100)) (bet yes 1 10 5) 6 ∧
    ∀ π : Policy ℝ Bool Unit, (∀ t, IsMarkovKernel (π t)) → (∀ t p, π t p {true} ≤ ENNReal.ofReal (1 / 2)) → worth drawn (fun _ => Kernel.const _ (Measure.dirac ())) π (bet yes 1 10 5) 6 ≤ 0 :=
  (contrast (z := 1 / 100) (κ := 1 / 2) (c := 1) (G := 10) (m := 5) (N := 6) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [sum_range_succ]) (by norm_num) _).2.2

/-- **Pay is linear in the law of what is remembered at the start**, a draw kept for life with it. For any two laws, as far apart as you like, no ratio is needed, and nothing depends on the length of the life. -/
theorem start_linear (g : ∀ t, Past S A O (t + 1) → ℝ≥0∞) (hg : ∀ t, Measurable (g t)) (N : ℕ) : pay μ q π g N = ∫⁻ x, pay (Measure.dirac x) q π g N ∂μ := by
  have h1 : ∀ t {f : Θ × Past S A O t → ℝ≥0∞}, Measurable f → (Measurable fun x => ∫⁻ y, f y ∂life (Measure.dirac x) q π t) ∧ ∫⁻ y, f y ∂life μ q π t = ∫⁻ x, ∫⁻ y, f y ∂life (Measure.dirac x) q π t ∂μ := fun t => by
    induction t with
    | zero => intro f hf; simp only [life, lintegral_dirac' _ hf]; exact ⟨hf, trivial⟩
    | succ t ih =>
      intro f hf
      have h2 := ih (inner_meas' (π := π) t (inner_meas (q := q) t hf))
      simp only [fun x : Θ × S => lint_succ (μ := Measure.dirac x) (q := q) (π := π) t hf, lint_succ (μ := μ) (q := q) (π := π) t hf]
      exact h2
  have h2 := fun t => h1 (t + 1) (f := fun x => g t x.2) ((hg t).comp measurable_snd)
  simp only [pay]
  rw [lintegral_finsetSum _ fun t _ => (h2 t).1]
  exact sum_congr rfl fun t _ => (h2 t).2

end Review
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.Review.fresh
#print axioms Bamdp.WholeLife.Review.fresh_eq
#print axioms Bamdp.WholeLife.Review.kept_draw
#print axioms Bamdp.WholeLife.Review.own_acts
#print axioms Bamdp.WholeLife.Review.contrast
#print axioms Bamdp.WholeLife.Review.start_linear
