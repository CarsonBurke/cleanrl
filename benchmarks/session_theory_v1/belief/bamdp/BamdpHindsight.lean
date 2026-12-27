import Mathlib.Probability.Kernel.Composition.IntegralCompProd
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Tactic

/-!
# What was learnt later tells the earlier act how to move

Moves not known: a landing is `y = W f + noise`, `W` unknown, `f` the key gone to, noise `v` in each number. The idea is Astra's. Hold the places the body came to, and ask how likely they would have been had other keys been gone to at the same places, `f + Δ`. That hangs on `W`, and the memory after the pay came knows most of `W`.

* `odds`: the chance of a landing under the new key is that under the old one times `exp ell`.
* `told_later`: the mean of `ell` by a belief with mean `M` and second moment `C = mean of Wᵀ W` is `(Δ · (Mᵀ y - C f) - Δ · C Δ / 2) / v`. For a KDA memory of `d` outputs `C = Mᵀ M + d P`. So it is had from the memory and the life lived, with no world drawn and no critic fitted.
* `improves`: for a pay `G ≥ 0` that comes at the end of a stretch, the new course brings, in the mean by the agent's own forecast, at least the old one's `G` and the mean of `G` times those sums over the stretch, by the belief AFTER it. Pays at many turns add up, each with its own stretch.
* `best_key`: what is to be gone up is a quadratic in `Δ`, highest where `A (f + Δ) = b`, `A` the sum of pay times `C`, `b` that of pay times `Mᵀ y`: a least squares fit of keys to the landings that paid.

**Reading.** `Δ` is the change of key AT THE SAME LANDINGS. If the course acts by its memory, other earlier keys leave another memory, and so other later keys: `Δ` holds that change too, and is then no straight function of the course's numbers, so `best_key` no longer gives the whole course at one stroke. With the memory held as it was the promise can fail: in a two-unknown body with acts leaning hard on the memory .0082 was promised and .0061 gained; with it redone .0051. So read, the course may be any rule on all seen so far, and what an act teaches is counted in it by the acts it makes better later. Weights as belief, one objective, and its slope read by the belief.

## Limits

* The promise is for the MEAN over the agent's own forecast, and `b` and `A` are means over lives that have the same past. One life gives one draw of each. What ties like pasts to one another has to come from somewhere, and isn't here.
* The landings must have chance in them: all rests on the old keys giving the new landings now and then. With `v` near nought `ell` blows up. HalfCheetah's moves have none. A misfit of the keys can't stand in for chance: it comes back each time, and is read as luck that paid.
* The bound is loose. In a small body with two unknowns its slope was the true one and its price on change about 8 times too steep (five changes, a million lives each; the memory was wrongly held still there, which hardly showed), so it vouches for small steps only.
* `improves` is for one stretch with `L` the sum of `ell` over it; that lives under the old course and the belief after them make up `ν ⊗ₘ β` is Bayes' rule, put in by who uses it.
* It goes up from a course that is held, and may stop where no small change helps. From rest a course that acts by its memory's mean is told nothing, even if it would use what a look taught: a look's worth goes as its square there, so its slope is nought (`BamdpExactBody` and `BamdpSizeOfATry` treat the start from rest).
* Pay is read off the landings. Pay on the act itself adds a term.
* `G ≥ 0`: to add a constant to pay changes how good the bound is, and a large one makes it poor.
-/

namespace BamdpHindsight

open MeasureTheory ProbabilityTheory Matrix Finset

variable {d k : Type*} [Fintype d] [Fintype k]

/-- The log of how much likelier the landing `y` is from key `f + Δ` than from `f`. -/
noncomputable def ell (v : ℝ) (y : d → ℝ) (f Δ : k → ℝ) (W : Matrix d k ℝ) : ℝ :=
  ((W *ᵥ Δ) ⬝ᵥ (y - W *ᵥ f) - (W *ᵥ Δ) ⬝ᵥ (W *ᵥ Δ) / 2) / v

/-- The chance of a landing but for a constant. -/
noncomputable def lands (v : ℝ) (y : d → ℝ) (f : k → ℝ) (W : Matrix d k ℝ) : ℝ :=
  Real.exp (-((y - W *ᵥ f) ⬝ᵥ (y - W *ᵥ f)) / (2 * v))

theorem odds {v : ℝ} (hv : v ≠ 0) (y : d → ℝ) (f Δ : k → ℝ) (W : Matrix d k ℝ) :
    lands v y (f + Δ) W = lands v y f W * Real.exp (ell v y f Δ W) := by
  have e : y - W *ᵥ (f + Δ) = (y - W *ᵥ f) - W *ᵥ Δ := by rw [mulVec_add]; abel
  rw [lands, lands, ell, ← Real.exp_add, e]
  congr 1
  generalize y - W *ᵥ f = r
  rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm r (W *ᵥ Δ)]
  field_simp
  ring

/-- `ell` is linear in `W` and `Wᵀ W`. -/
lemma ell_eq (v : ℝ) (y : d → ℝ) (f Δ : k → ℝ) (W : Matrix d k ℝ) :
    ell v y f Δ W = ((∑ a, ∑ i, W a i * (Δ i * y a))
      - ∑ i, ∑ j, (Wᵀ * W) i j * (Δ i * f j + Δ i * Δ j / 2)) / v := by
  have h1 : (W *ᵥ Δ) ⬝ᵥ y = ∑ a, ∑ i, W a i * (Δ i * y a) := by
    simp only [dotProduct, mulVec, sum_mul]
    exact sum_congr rfl fun a _ => sum_congr rfl fun i _ => by ring
  have h2 : ∀ g : k → ℝ, (W *ᵥ Δ) ⬝ᵥ (W *ᵥ g) = ∑ i, ∑ j, (Wᵀ * W) i j * (Δ i * g j) := by
    intro g
    rw [dotProduct_mulVec, vecMul_mulVec, ← dotProduct_mulVec]
    simp only [dotProduct, mulVec, mul_sum]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  rw [ell, dotProduct_sub, h1, h2, h2]
  congr 1
  rw [sub_sub, sum_div, ← sum_add_distrib]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  rw [sum_div, ← sum_add_distrib]
  exact sum_congr rfl fun j _ => by ring

/-- What the belief says of it, from its mean `M` and second moment `C`. -/
noncomputable def told (v : ℝ) (M : Matrix d k ℝ) (C : Matrix k k ℝ) (y : d → ℝ) (f Δ : k → ℝ) : ℝ :=
  (Δ ⬝ᵥ (Mᵀ *ᵥ y - C *ᵥ f) - Δ ⬝ᵥ C *ᵥ Δ / 2) / v

/-- **The belief's mean of `ell`.** -/
theorem told_later [MeasurableSpace (Matrix d k ℝ)] {β : Measure (Matrix d k ℝ)} {M : Matrix d k ℝ}
    {C : Matrix k k ℝ} (h1 : ∀ a i, Integrable (fun W : Matrix d k ℝ => W a i) β)
    (h2 : ∀ i j, Integrable (fun W : Matrix d k ℝ => (Wᵀ * W) i j) β)
    (hM : ∀ a i, ∫ W, W a i ∂β = M a i) (hC : ∀ i j, ∫ W, (Wᵀ * W) i j ∂β = C i j)
    (v : ℝ) (y : d → ℝ) (f Δ : k → ℝ) :
    Integrable (ell v y f Δ) β ∧ ∫ W, ell v y f Δ W ∂β = told v M C y f Δ := by
  have i1 : Integrable (fun W : Matrix d k ℝ => ∑ a, ∑ i, W a i * (Δ i * y a)) β :=
    integrable_finsetSum _ fun a _ => integrable_finsetSum _ fun i _ => (h1 a i).mul_const _
  have i2 : Integrable (fun W : Matrix d k ℝ =>
      ∑ i, ∑ j, (Wᵀ * W) i j * (Δ i * f j + Δ i * Δ j / 2)) β :=
    integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (h2 i j).mul_const _
  have e : ell v y f Δ = fun W => ((∑ a, ∑ i, W a i * (Δ i * y a))
      - ∑ i, ∑ j, (Wᵀ * W) i j * (Δ i * f j + Δ i * Δ j / 2)) / v :=
    funext fun W => ell_eq v y f Δ W
  refine ⟨by rw [e]; exact (i1.sub i2).div_const v, ?_⟩
  rw [e, integral_div, integral_sub i1 i2, told]
  congr 1
  rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun i _ => (h1 a i).mul_const _,
    integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (h2 i j).mul_const _]
  simp_rw [integral_finsetSum _ fun i _ => (h1 _ i).mul_const _,
    integral_finsetSum _ fun j _ => (h2 _ j).mul_const _, integral_mul_const, hM, hC]
  have s1 : ∑ a, ∑ i, M a i * (Δ i * y a) = Δ ⬝ᵥ (Mᵀ *ᵥ y) := by
    rw [sum_comm]
    simp only [dotProduct, mulVec, transpose_apply, mul_sum]
    exact sum_congr rfl fun i _ => sum_congr rfl fun a _ => by ring
  have s2 : ∑ i, ∑ j, C i j * (Δ i * f j + Δ i * Δ j / 2) = Δ ⬝ᵥ C *ᵥ f + Δ ⬝ᵥ C *ᵥ Δ / 2 := by
    simp only [dotProduct, mulVec, mul_sum, sum_div, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  rw [s1, s2, dotProduct_sub]; ring

/-- **The new course brings at least so much more.** `ν` the law of lives under the old course, `β h` the
belief after life `h`, `L` the log of how much likelier `h` is in a body `W` under the new course. -/
theorem improves {H Θ : Type*} [MeasurableSpace H] [MeasurableSpace Θ] {ν : Measure H} [SFinite ν]
    {β : Kernel H Θ} [IsSFiniteKernel β] {G : H → ℝ} (hG : ∀ h, 0 ≤ G h) {L : H × Θ → ℝ}
    (i0 : Integrable (fun x => G x.1) (ν ⊗ₘ β)) (i1 : Integrable (fun x => G x.1 * L x) (ν ⊗ₘ β))
    (i2 : Integrable (fun x => G x.1 * Real.exp (L x)) (ν ⊗ₘ β)) :
    ∫ h, G h * ∫ θ, L (h, θ) ∂β h ∂ν
      ≤ ∫ x, G x.1 * Real.exp (L x) ∂(ν ⊗ₘ β) - ∫ x, G x.1 ∂(ν ⊗ₘ β) := by
  rw [← integral_sub i2 i0]
  have e : ∫ h, G h * ∫ θ, L (h, θ) ∂β h ∂ν = ∫ x, G x.1 * L x ∂(ν ⊗ₘ β) := by
    rw [Measure.integral_compProd i1]
    simp_rw [integral_const_mul]
  rw [e]
  refine integral_mono i1 (i2.sub i0) fun x => ?_
  have := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (L x)) (hG x.1)
  simp only
  linarith

/-- **The best key at a past**: least squares on the landings that paid. -/
theorem best_key {A : Matrix k k ℝ} (sym : Aᵀ = A) (pos : ∀ x, 0 ≤ x ⬝ᵥ A *ᵥ x) {b f Δ₀ : k → ℝ}
    (h : A *ᵥ (f + Δ₀) = b) (Δ : k → ℝ) :
    Δ ⬝ᵥ (b - A *ᵥ f) - Δ ⬝ᵥ A *ᵥ Δ / 2 ≤ Δ₀ ⬝ᵥ (b - A *ᵥ f) - Δ₀ ⬝ᵥ A *ᵥ Δ₀ / 2 := by
  have e : b - A *ᵥ f = A *ᵥ Δ₀ := by rw [← h, mulVec_add]; abel
  have c : Δ₀ ⬝ᵥ A *ᵥ Δ = Δ ⬝ᵥ A *ᵥ Δ₀ := by
    rw [dotProduct_mulVec, ← mulVec_transpose, sym, dotProduct_comm]
  have p := pos (Δ - Δ₀)
  rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, c] at p
  rw [e]
  linarith

end BamdpHindsight

#print axioms BamdpHindsight.odds
#print axioms BamdpHindsight.told_later
#print axioms BamdpHindsight.improves
#print axioms BamdpHindsight.best_key
