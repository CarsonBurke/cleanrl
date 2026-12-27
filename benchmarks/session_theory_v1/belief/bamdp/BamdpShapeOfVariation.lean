import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Function.L1Space.Integrable

/-!
# Return alone can link what has to go together

`BamdpHeldVariation`: to look (at a cost), and to use what was seen, pay only together, and to vary each by itself is a loss. Where can the link come from, if nobody installs it?

An agent varies about its old way: `w` is how far it goes in looking and writing, `r` in using. Near the old way let the return be any quadratic

  `J = j - c w + s r + a w² + b r² + k w r`.

`k > 0` says that the two help one another. `c > 0` is the price of looking.

* `mean_return`: for ANY joint law of `w` and `r`, with means `mw`, `mr`, the mean return hangs on how they go together by `k * E[w r]` and by nothing else.
* `trapped`: with no use and no link, more looking is a loss at the rate `c`. If use alone gains nothing either (`s ≤ 0`, `b ≤ 0`), that is all that a learner of the means can see near the old way. If `s > 0`, use may grow by itself and make looking pay.
* `linked`: let `w` and `r` vary by THEMSELVES, each with mean nought. Then the return goes with their product by exactly `k E[w²] E[r²]`: neither the price `c` nor any other part of the return comes in. That needs `E[w] = 0`: the old way must be able to look LESS as well as more, and is then paid back the price. If it can't (`w ≥ 0`), varying has `E[w] > 0` and costs `c E[w]`, of FIRST order, and the trap stays for small variation. A law of variation that is itself moved toward what returned more thus gains a link between the two, and with the sign of `k`.
* `link_pays`: and the link raises the mean return, at the rate `k`, with the means and the sizes left as they are.

So the trap is one of the means. If the SHAPE of the variation answers to the return as well, the way out has a slope from the start, and that slope is of the one objective: no bonus, no list of habits to try, no holding time.

## Limits

* Quadratic, so near the old way, and for two things that go together. For three with no gain from any pair all pair links are blind, by hand; a longer chain needs links of its own order.
* The slope goes as the product of two variances. It is small if the variation is, and nothing here says how many lives it takes to see it in the noise.
* `linked` asks for variation that is there to begin with, in both. Its size isn't derived. If either is nought, nothing is seen. By hand: the return moves the size too, at the rates `a` and `b`. If both are below nought the variation shrinks in each, and a joint direction grows only if `k² > 4 a b`; else, if also `c = s = 0`, the old way is a true local best and return alone stays there.
* Which `w` and `r` an agent has to vary is given by its make.
* That a given rule of learning follows this slope isn't shown.
* Not new in kind, from memory and not looked up: covariance adapted by the return (evolution strategies, natural gradients of a Gaussian law, whose slope in the covariance is half the mean Hessian).
-/

open MeasureTheory
namespace Bamdp
namespace ShapeOfVariation

/-- The return near the old way. -/
def J (j c s a b k w r : ℝ) : ℝ := j - c * w + s * r + a * w ^ 2 + b * r ^ 2 + k * (w * r)

variable {j c s a b k : ℝ}

/-- **How they go together comes in by one number.** -/
theorem mean_return {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] {w r : Ω → ℝ} (h1 : Integrable w μ) (h2 : Integrable r μ) (h3 : Integrable (fun x => w x ^ 2) μ) (h4 : Integrable (fun x => r x ^ 2) μ) (h5 : Integrable (fun x => w x * r x) μ) :
    ∫ x, J j c s a b k (w x) (r x) ∂μ = j - c * ∫ x, w x ∂μ + s * ∫ x, r x ∂μ + a * ∫ x, w x ^ 2 ∂μ + b * ∫ x, r x ^ 2 ∂μ + k * ∫ x, w x * r x ∂μ := by
  unfold J
  have i0 : Integrable (fun _ : Ω => j) μ := integrable_const _
  have i1 := i0.sub (h1.const_mul c)
  have i2 := i1.add (h2.const_mul s)
  have i3 := i2.add (h3.const_mul a)
  have i4 := i3.add (h4.const_mul b)
  have e5 := integral_add i4 (h5.const_mul k)
  have e4 := integral_add i3 (h4.const_mul b)
  have e3 := integral_add i2 (h3.const_mul a)
  have e2 := integral_add i1 (h2.const_mul s)
  have e1 := integral_sub i0 (h1.const_mul c)
  simp only [Pi.add_apply, Pi.sub_apply, integral_const_mul, integral_const, probReal_univ, one_smul] at e1 e2 e3 e4 e5
  rw [e5, e4, e3, e2, e1]

/-- **What the means see.** With no use, to look more is a loss. -/
theorem trapped {m : ℝ} (m0 : 0 < m) (small : a * m < c) : J j c s a b k m 0 < J j c s a b k 0 0 := by
  unfold J; nlinarith

/-- **The link costs nothing to the rest, and pays at the rate `k`.** -/
theorem link_pays {Ω : Type*} [MeasurableSpace Ω] {μ μ' : Measure Ω} [IsProbabilityMeasure μ] [IsProbabilityMeasure μ'] {w r : Ω → ℝ}
    (h1 : Integrable w μ) (h2 : Integrable r μ) (h3 : Integrable (fun x => w x ^ 2) μ) (h4 : Integrable (fun x => r x ^ 2) μ) (h5 : Integrable (fun x => w x * r x) μ)
    (h1' : Integrable w μ') (h2' : Integrable r μ') (h3' : Integrable (fun x => w x ^ 2) μ') (h4' : Integrable (fun x => r x ^ 2) μ') (h5' : Integrable (fun x => w x * r x) μ')
    (e1 : ∫ x, w x ∂μ' = ∫ x, w x ∂μ) (e2 : ∫ x, r x ∂μ' = ∫ x, r x ∂μ) (e3 : ∫ x, w x ^ 2 ∂μ' = ∫ x, w x ^ 2 ∂μ) (e4 : ∫ x, r x ^ 2 ∂μ' = ∫ x, r x ^ 2 ∂μ) :
    ∫ x, J j c s a b k (w x) (r x) ∂μ' - ∫ x, J j c s a b k (w x) (r x) ∂μ = k * (∫ x, w x * r x ∂μ' - ∫ x, w x * r x ∂μ) := by
  rw [mean_return h1 h2 h3 h4 h5, mean_return h1' h2' h3' h4' h5', e1, e2, e3, e4]; ring

/-- **The return makes the link.** `w` and `r` vary by themselves about the old way; the return goes with their product by `k` and the two variances, whatever looking costs. -/
theorem linked {P Q : Measure ℝ} [IsProbabilityMeasure P] [IsProbabilityMeasure Q] (hP : ∀ n ≤ 3, Integrable (fun w : ℝ => w ^ n) P) (hQ : ∀ n ≤ 3, Integrable (fun r : ℝ => r ^ n) Q) (mP : ∫ w, w ∂P = 0) (mQ : ∫ r, r ∂Q = 0) :
    ∫ x : ℝ × ℝ, x.1 * x.2 * J j c s a b k x.1 x.2 ∂P.prod Q = k * ((∫ w, w ^ 2 ∂P) * ∫ r, r ^ 2 ∂Q) := by
  have I : ∀ n ≤ 3, ∀ m ≤ 3, Integrable (fun x : ℝ × ℝ => x.1 ^ n * x.2 ^ m) (P.prod Q) := fun n hn m hm => (hP n hn).mul_prod (hQ m hm)
  have E : ∀ n m : ℕ, ∫ x : ℝ × ℝ, x.1 ^ n * x.2 ^ m ∂P.prod Q = (∫ w, w ^ n ∂P) * ∫ r, r ^ m ∂Q := fun n m => integral_prod_mul (fun w : ℝ => w ^ n) (fun r : ℝ => r ^ m)
  have p1 : ∫ w : ℝ, w ^ 1 ∂P = 0 := by simpa using mP
  have q1 : ∫ r : ℝ, r ^ 1 ∂Q = 0 := by simpa using mQ
  have split : (fun x : ℝ × ℝ => x.1 * x.2 * J j c s a b k x.1 x.2) = fun x => j * (x.1 ^ 1 * x.2 ^ 1) + (-c) * (x.1 ^ 2 * x.2 ^ 1) + s * (x.1 ^ 1 * x.2 ^ 2) + a * (x.1 ^ 3 * x.2 ^ 1) + b * (x.1 ^ 1 * x.2 ^ 3) + k * (x.1 ^ 2 * x.2 ^ 2) := by
    funext x; unfold J; ring
  have i1 := (I 1 (by norm_num) 1 (by norm_num)).const_mul j
  have i2 := (I 2 (by norm_num) 1 (by norm_num)).const_mul (-c)
  have i3 := (I 1 (by norm_num) 2 (by norm_num)).const_mul s
  have i4 := (I 3 (by norm_num) 1 (by norm_num)).const_mul a
  have i5 := (I 1 (by norm_num) 3 (by norm_num)).const_mul b
  have i6 := (I 2 (by norm_num) 2 (by norm_num)).const_mul k
  have e6 := integral_add (((((i1.add i2).add i3).add i4).add i5)) i6
  have e5 := integral_add ((((i1.add i2).add i3).add i4)) i5
  have e4 := integral_add (((i1.add i2).add i3)) i4
  have e3 := integral_add ((i1.add i2)) i3
  have e2 := integral_add i1 i2
  simp only [Pi.add_apply, integral_const_mul, E, p1, q1, zero_mul, mul_zero, add_zero] at e2 e3 e4 e5 e6
  rw [split, e6, e5, e4, e3, e2]; ring

end ShapeOfVariation
end Bamdp
#print axioms Bamdp.ShapeOfVariation.mean_return
#print axioms Bamdp.ShapeOfVariation.trapped
#print axioms Bamdp.ShapeOfVariation.link_pays
#print axioms Bamdp.ShapeOfVariation.linked
