import BamdpMovesBelief

/-!
# A reading of `BamdpMovesBelief`

The theorems hold, and can be met: a solution of the equation and an agent that goes by it are there for every `Moves` (`moves_agent`), and the smallest body, one act, one number, one feature, any real number for a way, is a `Moves` (`small`, `small_agent`).

What is free: every agent loses at most `2 P N` (`at_most`).
-/

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace MovesBelief
namespace Checks
open OneLineMemory OneEquation EnoughBits

instance blank_one {W S : Type*} [MeasurableSpace W] [MeasurableSpace S] (π : Measure W) [IsProbabilityMeasure π] (s : S) : IsProbabilityMeasure (blank π s) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance

section Any
variable {W U : Type*} {E : Type} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace E] {d k H : ℕ} (V : Moves W U E d k H)

/-- **What `moves_near` speaks of is there**: a critic, and an agent that goes by it. -/
theorem moves_agent [Nonempty U] [MeasurableSpace.CountablyGenerated E] (π : Measure W) [IsProbabilityMeasure π] {N : ℕ} (hN : 0 < N) {z : ℕ → ℝ≥0∞} (hz : ∀ m, 0 < z m) :
    ∃ C : Says W (V.Few N), Solves V.exact Set.univ C ∧ ∃ act wr, Goes V.exact Set.univ C z (blank π (V.nought N)) act wr ∧
      loses V.exact (blank π (V.nought N)) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * (ENNReal.ofReal (Real.exp 1) * (full V.exact N (blank π (V.nought N)) + ENNReal.ofReal ((4 * H * d + 1) * V.P / N))) + ∑ m ∈ range N, 2 * z m := by
  obtain ⟨C, hC⟩ := solution (S := V.Few N) V.exact (G := Set.univ) ⟨keep, trivial⟩
  have : Nonempty (Rule (V.Few N) U) := ⟨⟨fun _ => Classical.arbitrary U, measurable_const⟩⟩
  obtain ⟨act, wr, h⟩ := agent_exists V.exact Set.univ C ⟨keep, trivial⟩ hz (blank π (V.nought N))
  exact ⟨C, hC, act, wr, h, V.moves_near hN hC hz h⟩

/-- Whatever is done, no more is lost. -/
theorem at_most [Nonempty U] [MeasurableSpace.CountablyGenerated E] (π : Measure W) [IsProbabilityMeasure π] {S : Type} [MeasurableSpace S] (s : S) (act : ℕ → Rule S U) (wr : ℕ → Rule (S × Path E d H) S) (N : ℕ) :
    loses V.exact (blank π s) act wr N ≤ N * ENNReal.ofReal (2 * V.P) := by
  unfold loses
  refine (sum_le_card_nsmul _ _ (ENNReal.ofReal (2 * V.P)) fun m _ => ?_).trans (by simp)
  refine (lintegral_mono fun x => V.lack_le V.mean_meas V.best_meas _).trans ?_
  rw [lintegral_const, measure_univ, mul_one]
end Any

/-- What is cut off beyond one. -/
noncomputable def cut (x : ℝ) : ℝ := max (-1) (min x 1)
lemma cut_le (x : ℝ) : |cut x| ≤ 1 := abs_le.2 ⟨le_max_left _ _, max_le (by norm_num) (min_le_right _ _)⟩
lemma cut_meas : Measurable cut := by unfold cut; fun_prop

/-- **The smallest body**: one act, `next = A · cut (act) + noise`, paid by the place, cut. A way is any real number. -/
noncomputable def small : Moves (Box 1 1 1) ℝ Unit 1 1 1 :=
  plain (U := ℝ) (X := ℝ) (d := 1) (k := 1) (H := 1) (phi := fun _ p _ => cut p.2) (fun _ => measurable_pi_iff.2 fun _ => cut_meas.comp measurable_snd) (act := fun _ p => p.1) (fun _ => measurable_fst)
    (pay := fun x : Unit × (Fin 1 → ℝ) => cut (x.2 0)) (cut_meas.comp (by fun_prop : Measurable fun x : Unit × (Fin 1 → ℝ) => x.2 0)) (v := 1) one_ne_zero one_pos one_pos (fun _ _ _ => cut_le _) one_pos (fun _ => cut_le _)

theorem small_agent (π : Measure (Box 1 1 1)) [IsProbabilityMeasure π] {N : ℕ} (hN : 0 < N) :
    ∃ C : Says (Box 1 1 1) (small.Few N), Solves small.exact Set.univ C ∧ ∃ act wr, Goes small.exact Set.univ C (fun _ => 1) (blank π (small.nought N)) act wr ∧
      loses small.exact (blank π (small.nought N)) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * (ENNReal.ofReal (Real.exp 1) * (full small.exact N (blank π (small.nought N)) + ENNReal.ofReal (5 / N))) + ∑ _ ∈ range N, 2 * 1 := by
  have h := moves_agent small π hN (z := fun _ => 1) fun _ => one_pos
  have e : (4 * ((1 : ℕ) : ℝ) * ((1 : ℕ) : ℝ) + 1) * small.P / N = 5 / N := by
    have : small.P = 1 := rfl
    rw [this]; norm_num
  rwa [e] at h

/-- Two numbers a state: place times feature, and feature times feature. -/
example (N : ℕ) : Nat.card (small.Few N) = (2 * small.size N + 1) ^ 2 := small.few_count N

end Checks
end MovesBelief
end Bamdp

#print axioms Bamdp.MovesBelief.Checks.moves_agent
#print axioms Bamdp.MovesBelief.Checks.at_most
#print axioms Bamdp.MovesBelief.Checks.small_agent
