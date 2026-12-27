import Mathlib.Probability.Kernel.Composition.Comp
import Mathlib.Topology.Algebra.InfiniteSum.ENNReal

/-!
# The cost of forgetting for an arbitrary recurrent agent

Freeze a controller. R x m is its expected remaining loss relative to informed
control when started in situation x with memory m. Given a joint law of x and
the visible record z, how little loss is possible if control passes to it now?
Take an infimum over measurable initializations. No representation of a posterior,
finite memory, measurable argmin or independence of observations is required.

`erasure` separates lost information from suboptimal use of what survives a write.
`ratio` is the accounting part of the lifetime comparison. Prefix laws, informed
costs, the bound at the start (`init`), the single-step bound and a vanishing tail
(`tail`) are inputs. The tail is asked of EVERY rival, also of one whose cost has no
end, so one that never learns in an endless life can leave the theorem empty. Neither identifying the true law nor
checking those bounds from one life is claimed.
-/

open Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

namespace Bamdp.Astra

variable {X Z M Y : Type*} [MeasurableSpace X] [MeasurableSpace Z]
  [MeasurableSpace M] [MeasurableSpace Y]

/-- Z can include all public inputs. M is the controller's own state space. -/
noncomputable def handoff (R : X → M → ℝ≥0∞) (μ : Measure (X × Z)) : ℝ≥0∞ :=
  ⨅ (q : Kernel Z M) (_ : IsMarkovKernel q), ∫⁻ p, ∫⁻ m, R p.1 m ∂q p.2 ∂μ

/-- The initialization must now use the output of W. -/
noncomputable def through (R : X → M → ℝ≥0∞) (μ : Measure (X × Z))
    (W : Kernel Z Y) : ℝ≥0∞ :=
  ⨅ (q : Kernel Y M) (_ : IsMarkovKernel q),
    ∫⁻ p, ∫⁻ y, ∫⁻ m, R p.1 m ∂q y ∂W p.2 ∂μ

/-- Postprocessing cannot create a better handoff. -/
theorem garble (R : X → M → ℝ≥0∞) (hR : Measurable (Function.uncurry R))
    (μ : Measure (X × Z)) (W : Kernel Z Y) [IsMarkovKernel W] :
    handoff R μ ≤ through R μ W := by
  refine le_iInf fun q => le_iInf fun hq => ?_
  unfold handoff
  refine iInf_le_of_le (q ∘ₖ W) (iInf_le_of_le (by infer_instance : IsMarkovKernel (q ∘ₖ W)) ?_)
  exact le_of_eq (lintegral_congr fun p =>
    Kernel.lintegral_comp q W p.2 (hR.comp measurable_prodMk_left))

/-- With finite losses, the first gap is erasure and the second is avoidable
even with the surviving signal. Here W itself writes the controller's state. -/
theorem erasure (R : X → M → ℝ≥0∞) (hR : Measurable (Function.uncurry R))
    (μ : Measure (X × Z)) (W : Kernel Z M) [IsMarkovKernel W] :
    handoff R μ ≤ through R μ W ∧
    through R μ W ≤ ∫⁻ p, ∫⁻ m, R p.1 m ∂W p.2 ∂μ := by
  refine ⟨garble R hR μ W, ?_⟩
  unfold through
  refine iInf_le_of_le Kernel.id (iInf_le_of_le (by infer_instance : IsMarkovKernel (Kernel.id : Kernel M M)) ?_)
  exact le_of_eq (lintegral_congr fun _ =>
    lintegral_congr fun m => Kernel.lintegral_id' (hR.comp measurable_prodMk_left) m)

/-- π ranges over the competitors. μ π t is their joint law at time t and
c π t their expected informed opportunity cost. Histories may be tagged by t.
δ covers the controller's actual initialization. -/
theorem ratio {Policy : Type*} (R : X → M → ℝ≥0∞) (μ : Policy → ℕ → Measure (X × Z))
    (c : Policy → ℕ → ℝ≥0∞) {ρ δ J : ℝ≥0∞} (pos : ρ ≠ 0) (fin : ρ ≠ ∞)
    (init : ∀ π, J ≤ handoff R (μ π 0) + δ)
    (step : ∀ π t, handoff R (μ π t) ≤ ρ * c π t + handoff R (μ π (t+1)))
    (tail : ∀ π, Tendsto (fun t => handoff R (μ π t)) atTop (𝓝 0)) :
    J ≤ ρ * (⨅ π, ∑' t, c π t) + δ := by
  rw [ENNReal.mul_iInf_of_ne pos fin, ENNReal.iInf_add]
  refine le_iInf fun π => (init π).trans (add_le_add_left ?_ δ)
  have partialBound (n : ℕ) :
      handoff R (μ π 0) ≤ ρ * (∑ t ∈ range n, c π t) + handoff R (μ π n) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ, mul_add, add_assoc]
      exact ih.trans (add_le_add_right (step π n) _)
  have lim := (tendsto_const_nhds (x := ρ * ∑' t, c π t)).add (tail π)
  rw [add_zero] at lim
  exact ge_of_tendsto' lim fun n =>
    (partialBound n).trans (add_le_add_left (mul_le_mul_right (sum_le_tsum _) _) _)

end Bamdp.Astra

#print axioms Bamdp.Astra.erasure
#print axioms Bamdp.Astra.ratio
