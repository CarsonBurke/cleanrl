import BamdpMainRough

/-! Reader's file: the hypotheses of `plain_rough` hold together in the world of `Evidence.coins`, with a truth that is not the belief and a good set that is not everything. -/

open MeasureTheory
open scoped BigOperators
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false

namespace Bamdp
namespace Practice
namespace Main
namespace Rough
open Finset Price CommonLaw Grain Shares Evidence

/-- `K` skills, any number of which may be good by the belief; in truth only `j` is. One rule (exact means, it looks at all skills and is not told `j`), and the bound of `plain_rough` with `J = {j}`, `e = 0`, for every `j`. -/
theorem plain_rough_coins {K n : ℕ} {a p q : ℝ} (ha : 0 ≤ a ∧ a < 1) (hp : 0 < p ∧ p < 1) (hq : 0 < q ∧ q < 1) {N : ℕ} (hN : 0 < N) :
    let A := table K n ⟨ha.1, ha.2.le⟩
    let T : Option (Fin K) → ℕ := fun i => if i = none then 1 else n + 1
    let L : Option (Fin K) → ℝ := fun i => if i = none then a else n + 1
    let Q := drawn evens (sides K n p q)
    ∃ r, ∀ (j : Fin K) (go : Option (Fin K) → List Bool → Prop) (n' : ℕ), n' ≤ N →
      behind A (tableBest K n a) (Measure.pi fun i => sides K n p q i (only j i)) r n' ≤
        practice A T L (Measure.pi fun i => sides K n p q i (only j i)) r go n' + (∫ ω, ∑ k ∈ range (T (some j)), (A (some j)).loss k (ω (some j)) ∂Q) / evens (only j) := by
  intro A T L Q
  have hν : ∀ i k, IsProbabilityMeasure (sides K n p q i k) := sides_prob hp hq
  have hprob : IsProbabilityMeasure Q := evens_prob
  have hS := fun i => table_course (K := K) (n := n) ⟨ha.1, ha.2.le⟩ i
  obtain ⟨y, est, r, hy, -, hr, off⟩ := exact_exists (A := A) (best := tableBest K n a) (T := T) (Q := Q) N univ
  refine ⟨r, fun j go n' hn => ?_⟩
  set b := only j (K := K)
  have hg : ENNReal.ofReal (evens b) • (Measure.pi fun i => sides K n p q i (b i)) ≤ Q :=
    Measure.le_iff.2 fun s _ => by
      simp only [Q, drawn, _root_.sum_apply]
      exact single_le_sum (f := fun b' : Option (Fin K) → Bool => (ENNReal.ofReal (evens b') • Measure.pi fun i => sides K n p q i (b' i)) s) (fun _ _ => zero_le) (@Finset.mem_univ _ (_) _)
  have key := plain_rough (A := A) (T := T) (L := L) (P := Measure.pi fun i => sides K n p q i (b i)) (J := {some j}) (e := fun _ _ => 0) (M := 0) hS (s := none) (a := a) (by simp [tableBest]) (evens_pos b) hg hN hn hy (fun _ _ => ⟨le_rfl, le_rfl⟩)
    (fun H h => ⟨(hr H h).1, fun i _ => (hr H h).2 i (mem_univ i)⟩) (fun i hi => ?_) (fun H _ i _ => by rw [add_zero]; exact (off H i).le) go
  · simpa using key
  · have hij : i ≠ some j := by simpa using hi
    by_cases h : i = none
    · subst h; exact Filter.Eventually.of_forall fun ω => by simp [low, Grain.low, tableBest]
    · have h1 : b i = false := by simp [b, only, hij]
      have h2 := (measurePreserving_eval (fun i => sides K n p q i (b i)) i).quasiMeasurePreserving.ae (p := fun e => e.1 = false) (by rw [h1]; exact tosses_kind ⟨hq.1.le, hq.2.le⟩ false)
      filter_upwards [h2] with ω hω
      have h3 : A i = tossed n := ite_eq_right h
      have h4 : tableBest K n a i = tossedBest n := ite_eq_right h
      change a ≤ Grain.low (A i) (tableBest K n a i) (T i) (ω i)
      rw [Grain.low, h3, h4, tossedBest, ite_eq_right fun h5 => ?_]
      · exact ha.2.le
      · have := ((tossed_late _ _).1 h5).2
        have h6 : (ω i).1 = false := hω
        rw [h6] at this; exact absurd this (by simp)

end Rough
end Main
end Practice
end Bamdp

#print axioms Bamdp.Practice.Main.Rough.plain_rough_coins
