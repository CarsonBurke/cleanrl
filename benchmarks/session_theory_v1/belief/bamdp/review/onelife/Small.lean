import BamdpBodyKnown

/-! Reader's small additions to `wait_le`, `insured` and `linear_stuck`. -/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace Reader
open FewDraws
universe u

section Hold
open Finset

/-- Hold for `a` acts, then on with falling chance `a / j`, and never beyond `b`. For every `τ` from `a` to `b` at once at most `(1 + log (b / a)) τ / p` acts are lost: the price is for not knowing `τ` within its range, not for the length of the life. -/
theorem wait_range {p : ℝ} {τ a b : ℕ} (hp0 : 0 < p) (hp1 : p ≤ 1) (ha : 0 < a) (h1 : a ≤ τ) (h2 : τ ≤ b) (N : ℕ) :
    wait (fun j => if j ≤ a then 1 else if j ≤ b then (a : ℝ) / j else 0) p τ N ≤ (1 + Real.log (b / a)) * τ / p := by
  have ha' : (0 : ℝ) < a := by exact_mod_cast ha
  have hτ : 0 < τ := ha.trans_le h1
  have hτ' : (0 : ℝ) < τ := by exact_mod_cast hτ
  set s : ℕ → ℝ := fun j => if j ≤ a then 1 else if j ≤ b then (a : ℝ) / j else 0 with hs
  have sτ : s τ = a / τ := by
    simp only [hs]; split_ifs with h
    · have : τ = a := le_antisymm h h1
      rw [this, div_self ha'.ne']
    · rfl
  have s0 : ∀ j, 0 ≤ s j := fun j => by simp only [hs]; split_ifs <;> positivity
  have hsum : ∀ n, ∑ j ∈ range n, s (j + 1) ≤ a * (1 + Real.log (b / a)) := by
    have h3 : ∀ n, a ≤ n → n ≤ b → ∑ j ∈ range n, s (j + 1) ≤ a * (1 + Real.log (n / a)) := fun n hn => by
      induction n, hn using Nat.le_induction with
      | base =>
        intro _
        rw [div_self ha'.ne', Real.log_one, add_zero, mul_one]
        refine (sum_le_sum fun j _ => show s (j + 1) ≤ 1 from ?_).trans (by simp)
        simp only [hs]; split_ifs with h4 h5
        · exact le_rfl
        · rw [div_le_one (by positivity)]; exact_mod_cast (not_le.1 h4).le
        · exact zero_le_one
      | succ n hn ih =>
        intro hb
        have hn' : (0 : ℝ) < n := ha'.trans_le (by exact_mod_cast hn)
        have h4 := Real.log_le_sub_one_of_pos (x := (n : ℝ) / (n + 1)) (by positivity)
        rw [Real.log_div hn'.ne' (by positivity)] at h4
        have h5 : (n : ℝ) / (n + 1) - 1 = -(1 / ((n : ℝ) + 1)) := by field_simp; ring
        have h6 := ih (by omega)
        rw [Real.log_div hn'.ne' ha'.ne'] at h6
        rw [sum_range_succ, show s (n + 1) = a / ((n + 1 : ℕ) : ℝ) by simp only [hs]; rw [ite_eq_right (by omega), ite_eq_left (by omega)], Real.log_div (by positivity) ha'.ne']
        push_cast
        have h7 : (a : ℝ) / (n + 1) = a * (1 / (n + 1)) := by ring
        rw [h7]
        have h8 := mul_le_mul_of_nonneg_left (show 1 / ((n : ℝ) + 1) ≤ Real.log (n + 1) - Real.log n by linarith) ha'.le
        linarith
    intro n
    have h9 := h3 b (h1.trans h2) le_rfl
    refine le_trans ?_ h9
    rcases le_total n b with h | h
    · exact sum_le_sum_of_subset_of_nonneg (range_subset_range.2 h) fun _ _ _ => s0 _
    · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h
      rw [sum_range_add, sum_eq_zero (s := range d) fun j _ => show s (b + j + 1) = 0 by simp only [hs]; rw [ite_eq_right (by omega), ite_eq_right (by omega)], add_zero]
  refine (wait_le (s := s) (by simp only [hs]; rw [ite_eq_left (by omega)]) (fun i j h => ?_) s0 hp0 hp1 hτ (by rw [sτ]; positivity) N N le_rfl).trans ?_
  · simp only [hs]
    by_cases hj : j ≤ a
    · rw [ite_eq_left hj, ite_eq_left (h.trans hj)]
    · rw [ite_eq_right hj]
      have hj' : (a : ℝ) ≤ j := by exact_mod_cast (not_le.1 hj).le
      by_cases hb : j ≤ b
      · rw [ite_eq_left hb]
        by_cases hi : i ≤ a
        · rw [ite_eq_left hi, div_le_one (ha'.trans_le hj')]; exact hj'
        · rw [ite_eq_right hi, ite_eq_left (h.trans hb)]
          have hi' : (0 : ℝ) < i := ha'.trans (by exact_mod_cast not_le.1 hi)
          exact div_le_div_of_nonneg_left ha'.le hi' (by exact_mod_cast h)
      · rw [ite_eq_right hb]; exact s0 i
  · rw [sτ, div_le_iff₀ (by positivity)]
    refine (hsum N).trans (le_of_eq ?_)
    field_simp
end Hold

section Insure
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
  {q : World Θ S A O} [∀ t, IsMarkovKernel (q t)] {π : Policy S A O} [∀ t, IsMarkovKernel (π t)] {R : ∀ t, Set ((Θ × Past S A O t) × A)}

/-- `insured`, but the share is kept back only until the world has spoken. As stated there, `γ ν ≤ π t p` for every past, the learner pays the share `γ` of its acts for the rest of its life. -/
theorem insured_until {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] (hR : ∀ t, MeasurableSet (R t)) {ν : Measure A} [IsProbabilityMeasure ν] {γ β₀ : ℝ≥0∞} (hγ1 : γ ≤ 1) (hγ : ∀ t, ∀ x ∉ Loud R t, γ • ν ≤ π t x.2) (h0 : ∀ t, ∀ x ∉ Loud R t, β₀ ≤ ν {a | (x, a) ∈ R t}) (N : ℕ) :
    ∑ n ∈ Finset.range N, life μ q π n (Loud R n)ᶜ ≤ (γ * β₀)⁻¹ := by
  obtain ⟨x⟩ : Nonempty (Θ × Past S A O 0) := nonempty_of_isProbabilityMeasure μ
  have hb : β₀ ≤ 1 := (h0 0 x (Set.notMem_empty x)).trans prob_le_one
  simpa using BodyKnown.trust (μ := μ) (q := q) (π := π) hR (k := 0) (β := γ * β₀) (mul_le_one hγ1 hb) (fun t _ x hx => (by gcongr; exact h0 t x hx : γ * β₀ ≤ γ * ν {a | (x, a) ∈ R t}).trans (hγ t x hx _)) N
end Insure

section Exists
variable {M W S A O : Type u} [mM : MeasurableSpace M] [mW : MeasurableSpace W] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]

/-- What `BodyKnown.few_draws` and `needed` ask of the world can be had for every `R` and every way to move `r`. -/
theorem such_bodies {R : ∀ t, Set (((M × W) × Past S A O t) × A)} (hR : ∀ t, MeasurableSet (R t)) (r : World M S A O) [∀ t, IsMarkovKernel (r t)] (yes : O) : ∃ q : World (M × W) S A O, (∀ t, IsMarkovKernel (q t)) ∧
    (∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = BodyKnown.bare r t y) ∧ ∀ t, ∀ y ∈ R t, q t y = Measure.dirac yes := by
  classical
  have hE : ∀ t, MeasurableSet (Prod.fst ⁻¹' Loud R t ∪ R t) := fun t => ((loud_meas hR t).preimage measurable_fst).union (hR t)
  refine ⟨fun t => Kernel.piecewise (hE t) (Kernel.const _ (Measure.dirac yes)) (BodyKnown.bare r t), fun t => inferInstance, fun t y h1 h2 => ?_, fun t y h => ?_⟩
  · rw [Kernel.piecewise_apply, ite_eq_right (fun h => h.elim h1 h2)]
  · rw [Kernel.piecewise_apply, ite_eq_left (show y ∈ Prod.fst ⁻¹' Loud R t ∪ R t from Or.inr h)]; simp
end Exists

open BodyKnown
/-- `linear_stuck` hangs on the start: from `exp θ ≥ 1.3`, `θ ≥ .27`, the slope is up for good. -/
theorem linear_free {x : ℝ} (h1 : 13 / 10 ≤ x) : 0 < tilted x (fun z => z * valley z) - tilted x (fun z => z) * tilted x valley := by
  have v1 : valley (-1) = 0 := by norm_num [valley]
  have v2 : valley 1 = -1 := by norm_num [valley]
  have v3 : valley 2 = 1 := by norm_num [valley]
  have h0 : 0 < x := by linarith
  have : tilted x (fun z => z * valley z) - tilted x (fun z => z) * tilted x valley = (4 * x ^ 2 * (3 * x + 2 * x ^ 3 - 8)) / (4 + 4 * x ^ 2 + x ^ 3) ^ 2 := by
    simp only [tilted, v1, v2, v3]; field_simp; ring
  rw [this]
  refine div_pos (mul_pos (by positivity) ?_) (by positivity)
  nlinarith [mul_self_nonneg (x - 13 / 10), mul_nonneg (sub_nonneg.2 h1) (mul_self_nonneg x), mul_nonneg (sub_nonneg.2 h1) h0.le]

/-- And on the claim being a straight line: at `θ = 0` the slope for `z ^ 2`, which a learner of the spread follows too, is up. -/
theorem square_free : tilted 1 (fun z => z ^ 2 * valley z) - tilted 1 (fun z => z ^ 2) * tilted 1 valley = 4 / 9 := by
  norm_num [tilted, valley]
end Reader
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.Reader.wait_range
#print axioms Bamdp.WholeLife.Reader.insured_until
#print axioms Bamdp.WholeLife.Reader.such_bodies
#print axioms Bamdp.WholeLife.Reader.linear_free
#print axioms Bamdp.WholeLife.Reader.square_free
