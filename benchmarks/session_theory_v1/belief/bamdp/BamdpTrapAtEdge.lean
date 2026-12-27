import BamdpOwnWorth

/-!
# The trap is only where departures vanish

A worth that promises little and keeps it is a trap (`BamdpOwnWorth`). The one that goes with looking is this: looks are worth nothing while news isn't used, and use of news is worth nothing while there are no looks. When does an agent that follows the slope of its own return, in how it departs AND in how it uses news, get stuck there?

`L U c` is what is lost with departures of shape `U` and use `c`, `F U` what is lost at `U` with the best use for it.

* `no_trap`: let `F` be convex, use be the best for `U₀`, and a small step AWAY from any better `U₁`, use held fixed, raise what is lost by less than any share of the step. Then there is no better `U₁`. So where departures can be made smaller in every way as well as larger, no slope means the best there is.
* `edge`: one way, price `a u`, use `c`, `L = a u + b ((1 - c u)² + c² u)`. At `u = 0`, `c = 0` no small step helps, not in both at once either: `c ≤ a / (2 b)` never gains. `better`: yet for `2 a < b` looking and using are better (the true line is `a < b`). It takes both: with nothing shown but some use left, `(1 - c)² < 1 - a / b`, there is a slope toward looking.

**Reading.** The slope alone is enough wherever some departure is left in every way: there use has a slope toward reading what is shown, and once it reads departures have a slope toward the right size. The trap is the edge itself, where nothing is shown and use is poor. So an agent need not be told how much to look, only not start blind, or go blind in some way: it must come with some spread in what it does, as any agent that draws its acts does. That spread is a start, not a floor to hold it to.

## Limits

* `F` convex is `BamdpShapeConvex`: the idealised loss, below that of an agent that draws one departure a turn, which can have false tops of its own, shallow where a turn shows little (`BamdpDrawn`). And looks apart from use: where the same acts do both the top of the idealised loss is a poor guide (`BamdpSharedHill`).
* That following the slope doesn't run INTO the edge isn't shown here. Where use lags behind, departures only cost, and shrink. For one way, `BamdpOffTheEdge`.
* That use is the best for `U₀` where it has no slope holds for use linear in what is kept, or as rich as one likes; not for any network.
-/

namespace Bamdp
namespace TrapAtEdge

variable {E C : Type*} [AddCommGroup E] [Module ℝ E]

/-- **No slope, no better**, where one can step back. -/
theorem no_trap {K : Set E} {F : E → ℝ} (convex : ConvexOn ℝ K F) {L : E → C → ℝ} (least : ∀ U ∈ K, ∀ c, F U ≤ L U c) {U₀ : E} {c₀ : C} (best : L U₀ c₀ = F U₀) {U₁ : E} (h₁ : U₁ ∈ K)
    (flat : ∀ ε > 0, ∃ s > (0 : ℝ), U₀ - s • (U₁ - U₀) ∈ K ∧ L (U₀ - s • (U₁ - U₀)) c₀ ≤ L U₀ c₀ + ε * s) : F U₀ ≤ F U₁ := by
  refine le_of_forall_pos_le_add fun ε ε0 => ?_
  obtain ⟨s, s0, inside, step⟩ := flat ε ε0
  have q : 0 < 1 + s := by linarith
  have h := convex.2 inside h₁ (show 0 ≤ 1 / (1 + s) by positivity) (show 0 ≤ s / (1 + s) by positivity) (by field_simp)
  have e : (1 / (1 + s)) • (U₀ - s • (U₁ - U₀)) + (s / (1 + s)) • U₁ = U₀ := by
    have e1 : (1 / (1 + s)) • (U₀ - s • (U₁ - U₀)) + (s / (1 + s)) • U₁ = (1 / (1 + s) * (1 + s)) • U₀ + (s / (1 + s) - 1 / (1 + s) * s) • U₁ := by module
    have e2 : 1 / (1 + s) * (1 + s) = 1 := by field_simp
    have e3 : s / (1 + s) - 1 / (1 + s) * s = 0 := by ring
    rw [e1, e2, e3, one_smul, zero_smul, add_zero]
  rw [e] at h
  simp only [smul_eq_mul] at h
  have f := least _ inside c₀
  have m := mul_le_mul_of_nonneg_left h q.le
  have m' : (1 + s) * (1 / (1 + s) * F (U₀ - s • (U₁ - U₀)) + s / (1 + s) * F U₁) = F (U₀ - s • (U₁ - U₀)) + s * F U₁ := by field_simp
  rw [m'] at m
  have : s * F U₀ ≤ s * (F U₁ + ε) := by linarith
  exact le_of_mul_le_mul_left this s0

/-- One way to look, one use. -/
def lost (a b u c : ℝ) : ℝ := a * u + b * ((1 - c * u) ^ 2 + c ^ 2 * u)

/-- **At the edge no small step helps**, in both at once either. -/
theorem edge {a b u c : ℝ} (b0 : 0 < b) (u0 : 0 ≤ u) (small : c ≤ a / (2 * b)) : lost a b 0 0 ≤ lost a b u c := by
  have h : 2 * b * c ≤ a := by rw [le_div_iff₀ (by positivity)] at small; linarith
  have h1 := mul_le_mul_of_nonneg_right h u0
  have h2 : 0 ≤ b * ((c * u) ^ 2 + c ^ 2 * u) := by positivity
  unfold lost; nlinarith

/-- **And yet.** -/
theorem better {a b : ℝ} (h : 2 * a < b) : lost a b 1 (1 / 2) < lost a b 0 0 := by
  unfold lost; norm_num; linarith

end TrapAtEdge
end Bamdp
#print axioms Bamdp.TrapAtEdge.no_trap
#print axioms Bamdp.TrapAtEdge.edge
#print axioms Bamdp.TrapAtEdge.better
