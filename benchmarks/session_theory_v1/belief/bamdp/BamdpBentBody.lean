import BamdpOneBody
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.MeanValue

/-!
# One body with a bend: which reading of one life can be trusted

**A side result, not the Bayes-adaptive problem:** no prior, no belief, no worth of finding out.

`BamdpOneBody` had a return that rises alike everywhere. Here `R x` is any mean return at weights `x`, `d x` its slope there. From weights `x`, with turns left, a stretch ends in `o` with weight `p`, and the weights step by `st`, whose mean is `c d x` (`step_mean`: `c = η u` for steps by return times departure, whatever even price the bend puts on them).

* `products_below`: if `R` lies below its tangents, the products of each step with all steps before it are, in the mean, at most `c` times what the life gained over staying put. So they can only say too little: a sum above the price means that departures paid, one below it means nothing.
* `two_draws`: if the bend is the same everywhere, let `B` be a second reading of the slope at each place, drawn apart from the step. Half of each step times `B` before it and `B` after it, times the turns left, is in the mean exactly the gain.
* `held`: the weights a distance `m` off in each way, bend `h`, noise left out, and `l = log u` moved by the slope of its own turn alone, which is the price. Then `log m - (2 η / (ρ D)) l` stays as it is: `m` falls only as `u ^ (2 η / (ρ D))`. With many ways `D` sharing one `u`, departures die long before the weights arrive.

**Reading.** The ordinary slope of a turn sees what a departure costs in that turn. What it brings comes later, through the weights, and has to be credited there. That credit needs no other lives: the mean is over the agent's own draws.

In the reader's runs (64 weights, one bent body, 3,000 stretches of 32 acts, 8 lives, loss for each weight, spread begun at .001 / .01 / .1): ordinary slope 606 / 145 / 43.5; with the credit through the weights added 57.1 / 37.3 / 31.4; best of the set spreads tried 64.6. So it buys mostly that the start no longer matters. That credit was let fade by .99 a stretch, a number set by hand, and it and `u` were held in bounds. With 4 weights it was unreliable.

## Limits

* Gains here are over staying put, not the slope of the life in `u`, which is what an agent would follow. In a bent body the two differ, and nothing here says how to follow the second.
* `two_draws` spends a second draw at each place, needs one bend everywhere, and its noise isn't bounded here.
* `products_below` needs `R` under all its tangents. Returns of bodies like the cheetah's are not.
* `held` leaves noise out and has one bend and one distance for all ways.
* `η` is given. Use is there from the start because it was set by hand.
* Nothing that small steps can't reach. If two bodies are alike near the weights, a learner that stays near does the same in both, so nothing it lives through can favour looking further.
-/

namespace BamdpBentBody

open Finset
open scoped RealInnerProductSpace

variable {E O Q S N : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [Fintype O] [Fintype Q] [Fintype S] [Fintype N]

/-- The step by return times departure has mean `η u d`, for any price `k` that is even over the draws. -/
theorem step_mean {q : S → ℝ} {w : S → E} {pe e : N → ℝ} {u D : ℝ}
    (hq : BamdpOneBody.Draws q w u D) (hp : BamdpOneBody.Noise pe e) {k : S → ℝ}
    (hk : ∑ s, (q s * k s) • w s = 0) (η r b : ℝ) (d : E) :
    ∑ s, ∑ i, (q s * pe i) • ((η * (r + ⟪d, w s⟫ - k s + e i - b)) • w s) = (η * u) • d := by
  have h1 : ∀ s, ∑ i, (q s * pe i) • ((η * (r + ⟪d, w s⟫ - k s + e i - b)) • w s)
      = (η * (r - b)) • (q s • w s) + η • ((q s * ⟪d, w s⟫) • w s)
        - η • ((q s * k s) • w s) := by
    intro s
    have h2 : ∑ i, q s * pe i * (η * (r + ⟪d, w s⟫ - k s + e i - b))
        = q s * (η * (r + ⟪d, w s⟫ - k s - b)) := by
      have : ∀ i, q s * pe i * (η * (r + ⟪d, w s⟫ - k s + e i - b))
          = pe i * (q s * (η * (r + ⟪d, w s⟫ - k s - b))) + q s * η * (pe i * e i) := by
        intro i; ring
      simp_rw [this, sum_add_distrib, ← sum_mul, ← mul_sum, hp.one, hp.mean]
      ring
    simp_rw [smul_smul]
    rw [← sum_smul, h2, ← add_smul, ← sub_smul]
    congr 1; ring
  simp_rw [h1, sum_sub_distrib, sum_add_distrib, ← smul_sum, hq.mean, hq.each, hk, smul_zero,
    zero_add, sub_zero, smul_smul]

/-- The mean of the returns over `n` stretches. -/
def total (R : E → ℝ) (p : ℕ → E → O → ℝ) (st : ℕ → E → O → E) : ℕ → E → ℝ
  | 0, _ => 0
  | n + 1, x => ∑ o, p n x o * (R x + total R p st n (x + st n x o))

/-- The products of each step with all before it; `z` is the sum of the steps so far. -/
def products (p : ℕ → E → O → ℝ) (st : ℕ → E → O → E) : ℕ → E → E → ℝ
  | 0, _, _ => 0
  | n + 1, x, z => ∑ o, p n x o * (⟪z, st n x o⟫ + products p st n (x + st n x o) (z + st n x o))

/-- Half of each step times a second reading `B` of the slope before and after it, times the turns left. -/
noncomputable def both (p : ℕ → E → O → ℝ) (st : ℕ → E → O → E) (v : Q → ℝ) (B : E → Q → E) : ℕ → E → ℝ
  | 0, _ => 0
  | n + 1, x => ∑ o, p n x o * (n * (∑ i, ∑ j, v i * v j *
      (⟪st n x o, B x i + B (x + st n x o) j⟫ / 2)) + both p st v B n (x + st n x o))

variable {R : E → ℝ} {d : E → E} {p : ℕ → E → O → ℝ} {st : ℕ → E → O → E} {c : ℝ}

/-- **Under a return that lies below its tangents the products never say too much.** -/
theorem products_below (h0 : ∀ n x o, 0 ≤ p n x o) (h1 : ∀ n x, ∑ o, p n x o = 1)
    (hm : ∀ n x, ∑ o, p n x o • st n x o = c • d x) (hc : 0 ≤ c)
    (hR : ∀ x y, R y ≤ R x + ⟪d x, y - x⟫) (x₀ : E) (n : ℕ) :
    ∀ x, products p st n x (x - x₀) ≤ c * (total R p st n x - n * R x₀) := by
  induction n with
  | zero => intro x; simp [products, total]
  | succ n ih =>
    intro x
    have hz : ∑ o, p n x o * ⟪x - x₀, st n x o⟫ = c * ⟪d x, x - x₀⟫ := by
      simp_rw [← inner_smul_right, ← inner_sum]
      rw [hm, inner_smul_right, inner_smul_right, real_inner_comm]
    have ht : ⟪d x, x - x₀⟫ ≤ R x - R x₀ := by
      have := hR x x₀
      rw [← neg_sub x x₀, inner_neg_right] at this
      linarith
    have hi : ∑ o, p n x o * products p st n (x + st n x o) (x - x₀ + st n x o)
        ≤ ∑ o, p n x o * (c * (total R p st n (x + st n x o) - n * R x₀)) := by
      refine sum_le_sum fun o _ => mul_le_mul_of_nonneg_left ?_ (h0 n x o)
      have := ih (x + st n x o)
      rwa [add_sub_right_comm] at this
    have he : ∑ o, p n x o * (c * (total R p st n (x + st n x o) - n * R x₀))
        = c * ∑ o, p n x o * total R p st n (x + st n x o) - c * (n * R x₀) := by
      simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, h1, mul_sum]
      rw [one_mul]; congr 1; exact sum_congr rfl fun o _ => by ring
    have hT : total R p st (n + 1) x = R x + ∑ o, p n x o * total R p st n (x + st n x o) := by
      simp_rw [total, mul_add, sum_add_distrib, ← sum_mul, h1, one_mul]
    rw [hT, products]
    simp_rw [mul_add, sum_add_distrib]
    rw [hz]
    have := mul_le_mul_of_nonneg_left ht hc
    push_cast
    nlinarith [hi, he]

/-- **With one bend everywhere, a second draw makes the reading exact.** -/
theorem two_draws (h1 : ∀ n x, ∑ o, p n x o = 1) {v : Q → ℝ} {B : E → Q → E}
    (hv : ∑ i, v i = 1) (hB : ∀ x, ∑ i, v i • B x i = d x)
    (hR : ∀ x y, R y - R x = ⟪y - x, d x + d y⟫ / 2) (n : ℕ) :
    ∀ x, both p st v B n x = total R p st n x - n * R x := by
  have hs : ∀ (s x y : E), ∑ i, ∑ j, v i * v j * (⟪s, B x i + B y j⟫ / 2) = ⟪s, d x + d y⟫ / 2 := by
    intro s x y
    have h2 : ∀ i, ∑ j, v i * v j * (⟪s, B x i + B y j⟫ / 2)
        = ⟪s, v i • B x i⟫ / 2 + v i * (⟪s, d y⟫ / 2) := by
      intro i
      have : ∀ j, v i * v j * (⟪s, B x i + B y j⟫ / 2)
          = v j * (v i * ⟪s, B x i⟫ / 2) + v i / 2 * ⟪s, v j • B y j⟫ := by
        intro j; rw [inner_add_right, inner_smul_right]; ring
      simp_rw [this, sum_add_distrib, ← sum_mul, ← mul_sum, ← inner_sum, hv, hB, inner_smul_right]
      ring
    simp_rw [h2, sum_add_distrib, ← sum_div, ← sum_mul, ← inner_sum, hv, hB, inner_add_right]
    ring
  induction n with
  | zero => intro x; simp [both, total]
  | succ n ih =>
    intro x
    have h3 : ∀ o, p n x o * (n * (∑ i, ∑ j, v i * v j *
          (⟪st n x o, B x i + B (x + st n x o) j⟫ / 2)) + both p st v B n (x + st n x o))
        = p n x o * (R x + total R p st n (x + st n x o)) - p n x o * ((n + 1) * R x) := by
      intro o
      have := hR x (x + st n x o)
      rw [add_sub_cancel_left] at this
      rw [hs, ih, ← this]; ring
    simp_rw [both, h3, sum_sub_distrib, ← sum_mul, h1, total]
    push_cast; ring

/-- **Moved by its own turn's slope alone, spread is used up as the weights come near.** -/
theorem held {η h ρ D : ℝ} (hρ : ρ ≠ 0) (hD : D ≠ 0) {m l : ℝ → ℝ} (h0 : ∀ t, 0 < m t)
    (hm : ∀ t, HasDerivAt m (-(η * Real.exp (l t) * h * m t)) t)
    (hl : ∀ t, HasDerivAt l (-(ρ * (Real.exp (l t) * h * D / 2))) t) (t : ℝ) :
    Real.log (m t) - 2 * η / (ρ * D) * l t = Real.log (m 0) - 2 * η / (ρ * D) * l 0 := by
  have hd : ∀ t, HasDerivAt (fun t => Real.log (m t) - 2 * η / (ρ * D) * l t) 0 t := by
    intro t
    have h1 := ((hm t).log (h0 t).ne').sub ((hl t).const_mul (2 * η / (ρ * D)))
    have h2 : -(η * Real.exp (l t) * h * m t) / m t
        - 2 * η / (ρ * D) * -(ρ * (Real.exp (l t) * h * D / 2)) = 0 := by
      have := (h0 t).ne'
      field_simp
      ring
    rw [h2] at h1
    exact h1
  exact is_const_of_deriv_eq_zero (fun t => (hd t).differentiableAt) (fun t => (hd t).deriv) t 0

end BamdpBentBody

#print axioms BamdpBentBody.step_mean
#print axioms BamdpBentBody.products_below
#print axioms BamdpBentBody.two_draws
#print axioms BamdpBentBody.held
