import BamdpCampaignDrift

/-!
# An instance of `campaign_four`

`instance_four`: three uncertain skills, tied under the prior, that meet every hypothesis.
-/

/-! Three skills of one hidden ease: success has chance 3/4 at every practice of every skill, or 1/4. A skill loses 1 at first, 2 after a failure, 1 after a first success, and nothing after two. The tape has `D + 1` tries of each skill; a life of `N ≤ D + 1` episodes never leaves it. -/
open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
namespace Bamdp
namespace Practice
namespace Tied

abbrev World (D : ℕ) := Fin 3 × Fin (D + 1) → Bool
variable {D : ℕ}

/-- Success with chance `a / 4`. -/
noncomputable def coin (a b : ℕ) : Measure Bool := (a / 4 : ℝ≥0∞) • Measure.dirac true + (b / 4 : ℝ≥0∞) • Measure.dirac false
lemma coin_prob {a b : ℕ} (h : a + b = 4) : IsProbabilityMeasure (coin a b) := ⟨by
  have h1 : (a : ℝ≥0∞) + b = 4 := by exact_mod_cast h
  simp only [coin, FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul, measure_univ, mul_one]
  rw [← ENNReal.add_div, h1]; exact ENNReal.div_self (by norm_num) (by norm_num)⟩
instance : IsProbabilityMeasure (coin 3 1) := coin_prob rfl
instance : IsProbabilityMeasure (coin 1 3) := coin_prob rfl
lemma coin_true (a b : ℕ) : coin a b {true} = a / 4 := by simp [coin]

/-- The prior: all skills are easy or all are hard. -/
noncomputable def law (D : ℕ) : Measure (World D) := (1 / 2 : ℝ≥0∞) • Measure.pi (fun _ => coin 3 1) + (1 / 2 : ℝ≥0∞) • Measure.pi (fun _ => coin 1 3)
instance : IsFiniteMeasure (law D) := by
  refine ⟨?_⟩
  simp only [law, FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul, measure_univ, mul_one]
  exact ENNReal.add_lt_top.2 ⟨by simp, by simp⟩

def shown (i : Fin 3) (k : ℕ) (ω : World D) : Bool := if h : k < D + 1 then ω (i, ⟨k, h⟩) else true
def wins (i : Fin 3) (k : ℕ) (ω : World D) : ℕ := ((Finset.range k).filter fun j => shown i j ω = true).card
noncomputable def toll (i : Fin 3) (k : ℕ) (ω : World D) : ℝ≥0∞ := if 2 ≤ wins i k ω then 0 else if k ≠ 0 ∧ shown i (k - 1) ω = false then 2 else 1

lemma hy (i : Fin 3) (k : ℕ) : Measurable (shown (D := D) i k) := measurable_of_countable _
lemma toll_meas (i : Fin 3) (k : ℕ) : Measurable (toll (D := D) i k) := measurable_of_countable _

lemma foreseen : Foreseen (shown (D := D)) toll := Check.foreseen_iff.2 fun i k ω ω' h => by
  have h1 : wins i k ω = wins i k ω' := by
    unfold wins; congr 1; exact Finset.filter_congr fun j hj => by rw [h j (Finset.mem_range.1 hj)]
  have h2 : (k ≠ 0 ∧ shown i (k - 1) ω = false) ↔ (k ≠ 0 ∧ shown i (k - 1) ω' = false) := and_congr_right fun hk => by rw [h (k - 1) (by omega)]
  simp only [toll, h1, h2]

lemma all_true (a b : ℕ) [IsProbabilityMeasure (coin a b)] (s : Finset (Fin 3 × Fin (D + 1))) :
    Measure.pi (fun _ : Fin 3 × Fin (D + 1) => coin a b) {ω | ∀ x ∈ s, ω x = true} = (a / 4) ^ s.card := by
  have h1 : {ω : World D | ∀ x ∈ s, ω x = true} = Set.pi Set.univ fun x => if x ∈ s then {true} else Set.univ := by
    ext ω; simp only [Set.mem_ofPred_eq, Set.mem_pi, Set.mem_univ, true_implies]
    exact forall_congr' fun x => by split_ifs with h <;> simp [h]
  rw [h1, Measure.pi_pi, Finset.prod_congr rfl fun x _ => show coin a b (if x ∈ s then {true} else Set.univ) = if x ∈ s then (a / 4 : ℝ≥0∞) else 1 by
    split_ifs <;> first | exact coin_true a b | exact measure_univ, Finset.prod_ite_mem]
  simp

lemma one_true (a b : ℕ) [IsProbabilityMeasure (coin a b)] (i : Fin 3) : Measure.pi (fun _ : Fin 3 × Fin (D + 1) => coin a b) {ω | shown i 0 ω = true} = a / 4 := by
  simpa [shown] using all_true (D := D) a b {(i, 0)}

lemma two_true (a b : ℕ) [IsProbabilityMeasure (coin a b)] {i j : Fin 3} (h : i ≠ j) :
    Measure.pi (fun _ : Fin 3 × Fin (D + 1) => coin a b) {ω | shown i 0 ω = true ∧ shown j 0 ω = true} = (a / 4) * (a / 4) := by
  have := all_true (D := D) a b {(i, 0), (j, 0)}
  rw [Finset.card_pair (by simpa using h), pow_two] at this
  simpa [shown] using this

/-- The instance meets every hypothesis of `campaign_four`. The skills are uncertain (a first try works with chance 1/2, which decides whether the second loses 1 or 2) and tied
(two first tries both work with chance 5/16, not 1/4). -/
theorem instance_four (D N : ℕ) :
    (∃ P, Greedy (law D) shown toll N Set.univ 1 P ∧ ∀ σ : List (Fin 3 × Bool) → Fin 3,
      ∫⁻ ω, ∑ t ∈ Finset.range N, paid shown toll (runs 0 P) ω t ∂law D ≤ 4 * ∫⁻ ω, ∑ t ∈ Finset.range N, paid shown toll σ ω t ∂law D) ∧
    (∀ i, law D {ω | shown i 0 ω = true} = 1 / 2) ∧ (∀ i j, i ≠ j → law D {ω | shown i 0 ω = true ∧ shown j 0 ω = true} = 5 / 16) ∧
    (∀ i (ω : World D), toll i 0 ω = 1 ∧ toll i 1 ω = if shown i 0 ω then 1 else 2) := by
  refine ⟨campaign_four (B := 2) hy toll_meas foreseen (by norm_num) (fun i k ω => ?_) 0, fun i => ?_, fun i j h => ?_, fun i ω => ⟨?_, ?_⟩⟩
  · unfold toll; split_ifs <;> norm_num
  · simp only [law, FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul, one_true]
    rw [← mul_add, ← ENNReal.add_div]; norm_num
    rw [ENNReal.div_self (by norm_num) (by norm_num), mul_one]
  · simp only [law, FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul, two_true _ _ h]
    rw [← ENNReal.toReal_eq_toReal_iff' (by finiteness) (by finiteness), ENNReal.toReal_add (by finiteness) (by finiteness)]
    simp; norm_num
  · simp [toll, wins]
  · have : wins i 1 ω ≤ 1 := by unfold wins; simpa using Finset.card_filter_le (Finset.range 1) fun j => shown i j ω = true
    rw [toll, ite_eq_right (by omega)]; cases h : shown i 0 ω <;> simp [h]
end Tied
end Practice
end Bamdp
#print axioms Bamdp.Practice.Tied.instance_four
