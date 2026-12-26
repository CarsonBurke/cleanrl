import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.CondexpL2
import Mathlib.Probability.Process.Filtration
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

/-!
# A write is an error in what was believed

* `write_is_error`: erase along a key, then add the new value, is the same as adding (new value less what was believed) along that key.
* `corrected`, `untouched`: for a key of length one the memory then says the new value there, and says what it said before at right angles to it.
* `foreseen`: a belief whose next write has a mean that can be told beforehand is wrong by just that much: moving there now lowers its squared error by the square of it. So a right belief can't foresee its own writes.
* `life_pays`: the error of temporal difference is the write to the claim of worth, and a life earns its first claim and the sum of them.
* `doubt_is_writes`: for right beliefs the squared error now is the sum of the squares of all writes to come, plus what is still wrong at the end. Doubt needs no place of its own: it is how much one will yet be overwritten.

What it does not say. `foreseen` and `doubt_is_writes` are about means over the prior, for one number and beliefs that are conditional means; they are Pythagoras and the orthogonal steps of a martingale, not new. They say nothing about how to act. With noise a part of what is seen is not an error of belief, and the write has to be smaller.
-/

open MeasureTheory
namespace Bamdp
namespace Writes

section Memory
variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- Erase what is said along `k`, then add `v` there. -/
noncomputable def write (M : E → F) (k : E) (v : F) (x : E) : F := (M x - inner ℝ k x • M k) + inner ℝ k x • v

/-- **A write is the error of what was believed**, put along the key. -/
theorem write_is_error (M : E → F) (k : E) (v : F) (x : E) : write M k v x - M x = inner ℝ k x • (v - M k) := by
  rw [write, smul_sub]; abel

theorem corrected (M : E → F) {k : E} (hk : ‖k‖ = 1) (v : F) : write M k v k = v := by
  simp [write, hk]

theorem untouched (M : E → F) {k x : E} (h : inner ℝ k x = 0) (v : F) : write M k v x = M x := by
  simp [write, h]
end Memory

section Belief
variable {Ω : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ] {θ : Ω → ℝ}

/-- What is still wrong with a belief is at right angles to all that was known. -/
lemma pyth {G : MeasurableSpace Ω} (hG : G ≤ m0) (hθ : MemLp θ 2 μ) {Y : Ω → ℝ} (hY : StronglyMeasurable[G] Y) (hY2 : MemLp Y 2 μ) :
    ∫ ω, (θ ω - Y ω) ^ 2 ∂μ = ∫ ω, (θ ω - (μ[θ|G]) ω) ^ 2 ∂μ + ∫ ω, ((μ[θ|G]) ω - Y ω) ^ 2 ∂μ := by
  have hX : MemLp (μ[θ|G]) 2 μ := (hθ.condExp one_le_two)
  have hi : Integrable θ μ := hθ.integrable (by norm_num)
  set D : Ω → ℝ := μ[θ|G] - Y with hD
  have hDm : StronglyMeasurable[G] D := stronglyMeasurable_condExp.sub hY
  have hD2 : MemLp D 2 μ := hX.sub hY2
  have hR2 : MemLp (θ - μ[θ|G]) 2 μ := hθ.sub hX
  have hprod : Integrable (D * (θ - μ[θ|G])) μ := hD2.integrable_mul hR2
  have h0 : μ[θ - μ[θ|G]|G] =ᵐ[μ] 0 := by
    have a := condExp_sub hi (integrable_condExp (m := G) (f := θ) (μ := μ)) G
    have b : μ[μ[θ|G]|G] = μ[θ|G] := condExp_of_stronglyMeasurable hG stronglyMeasurable_condExp integrable_condExp
    filter_upwards [a] with ω h
    rw [h, Pi.sub_apply, b]; simp
  have hz : ∫ ω, (D * (θ - μ[θ|G])) ω ∂μ = 0 := by
    rw [← integral_condExp hG]
    have c := condExp_mul_of_stronglyMeasurable_left hDm hprod (hR2.integrable (by norm_num))
    rw [integral_congr_ae (g := fun _ => (0:ℝ))]
    · simp
    · filter_upwards [c, h0] with ω h1 h2
      rw [h1, Pi.mul_apply, h2]; simp
  have e : (fun ω => (θ ω - Y ω) ^ 2) = fun ω => ((θ ω - (μ[θ|G]) ω) ^ 2 + ((μ[θ|G]) ω - Y ω) ^ 2) + 2 * (D * (θ - μ[θ|G])) ω := by
    funext ω; simp only [hD, Pi.mul_apply, Pi.sub_apply]; ring
  have i1 : Integrable (fun ω => (θ ω - (μ[θ|G]) ω) ^ 2) μ := hR2.integrable_sq
  have i2 : Integrable (fun ω => ((μ[θ|G]) ω - Y ω) ^ 2) μ := hD2.integrable_sq
  have s1 := integral_add (f := fun ω => (θ ω - (μ[θ|G]) ω) ^ 2 + ((μ[θ|G]) ω - Y ω) ^ 2) (g := fun ω => 2 * (D * (θ - μ[θ|G])) ω) (i1.add i2) (hprod.const_mul 2)
  have s2 := integral_add i1 i2
  rw [e, s1, s2, integral_const_mul, hz]; ring

/-- **A write that can be foreseen is an error that could be mended now.** `X` is what is believed, `G` what is known now, `G'` what will be known, `d` the mean of the coming write. -/
theorem foreseen {G G' : MeasurableSpace Ω} (h : G ≤ G') (hG' : G' ≤ m0) (hθ : MemLp θ 2 μ) {X : Ω → ℝ} (hX : StronglyMeasurable[G] X) (hX2 : MemLp X 2 μ) :
    ∫ ω, (θ ω - X ω) ^ 2 ∂μ = ∫ ω, (θ ω - (X ω + (μ[μ[θ|G'] - X|G]) ω)) ^ 2 ∂μ + ∫ ω, ((μ[μ[θ|G'] - X|G]) ω) ^ 2 ∂μ := by
  have hG := h.trans hG'
  have hXi : Integrable X μ := hX2.integrable (by norm_num)
  have hd : ∀ᵐ ω ∂μ, (μ[μ[θ|G'] - X|G]) ω = (μ[θ|G]) ω - X ω := by
    have a := condExp_sub (integrable_condExp (m := G') (f := θ) (μ := μ)) hXi G
    have b := condExp_condExp_of_le (f := θ) (μ := μ) h hG'
    have c : μ[X|G] = X := condExp_of_stronglyMeasurable hG hX hXi
    filter_upwards [a, b] with ω h1 h2
    rw [h1, Pi.sub_apply, h2, c]
  rw [pyth hG hθ hX hX2]
  congr 1
  · refine integral_congr_ae ?_
    filter_upwards [hd] with ω h1
    simp only [h1]; ring
  · refine integral_congr_ae ?_
    filter_upwards [hd] with ω h1
    simp only [h1]

/-- **Doubt is the writes still to come.** -/
theorem doubt_is_writes (K : Filtration ℕ m0) (hθ : MemLp θ 2 μ) (n : ℕ) :
    ∫ ω, (θ ω - (μ[θ|K 0]) ω) ^ 2 ∂μ = ∑ t ∈ Finset.range n, ∫ ω, ((μ[θ|K (t + 1)]) ω - (μ[θ|K t]) ω) ^ 2 ∂μ + ∫ ω, (θ ω - (μ[θ|K n]) ω) ^ 2 ∂μ := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [ih, Finset.sum_range_succ, pyth (K.le (n + 1)) hθ (stronglyMeasurable_condExp.mono (K.mono n.le_succ)) (hθ.condExp one_le_two)]; ring
end Belief

/-- **A life earns its first claim and all its errors of worth.** `F t` is the pay the learner claims for the acts left after `t`, read after it has learnt from act `t - 1`, and `r t + F (t + 1) - F t` is the write to that claim. -/
theorem life_pays (F r : ℕ → ℝ) {N : ℕ} (h : F N = 0) : ∑ t ∈ Finset.range N, r t = F 0 + ∑ t ∈ Finset.range N, (r t + F (t + 1) - F t) := by
  have : ∑ t ∈ Finset.range N, (F (t + 1) - F t) = F N - F 0 := Finset.sum_range_sub F N
  have e : ∑ t ∈ Finset.range N, (r t + F (t + 1) - F t) = ∑ t ∈ Finset.range N, r t + ∑ t ∈ Finset.range N, (F (t + 1) - F t) := by
    rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun t _ => by ring
  rw [e, this, h]; ring

end Writes
end Bamdp

#print axioms Bamdp.Writes.write_is_error
#print axioms Bamdp.Writes.corrected
#print axioms Bamdp.Writes.untouched
#print axioms Bamdp.Writes.foreseen
#print axioms Bamdp.Writes.doubt_is_writes
#print axioms Bamdp.Writes.life_pays
