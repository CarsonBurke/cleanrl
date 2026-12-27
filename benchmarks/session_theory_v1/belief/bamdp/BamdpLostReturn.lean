import BamdpFastThenSlow

/-!
# From doubt to lost return

`BamdpFastThenSlow` bounds doubt and the price of departures. Here both are return that is lost. The return of an act `a` in the mean is `θ ⬝ a - (c / 2) a ⬝ a`, `θ` hidden, best at `a = θ / c`.

* `lost_eq`: what an act loses beside the best is `(1 / (2 c)) |c a - θ|²`.
* `departing`: a departure of mean nought and mean square `u` each way adds `(c / 2) u D` to what use loses, wherever use is.
* `whole_life`: let the hidden part (and the noise) be `h`, with weights `q`, and let use be as near to its best, in the mean, as doubt allows: the mean of `|c m - θ|²` is at most that of `left` (`near`). Then with `u` fit to `T` all that is lost in a life is at most `D √(2 T (D / l + 1 + log T)) + D / (2 c l)`.

**Reading.** A safe bound for one steady `u`: of the order `D √(T log T)` once `log T` is above `D / l`, what isn't known at birth beside the noise. Not advice on how much to depart: at little noise a steady departure was seen to lose up to 200 times what a few looks at the start did (at noise 1 those did worse).

## Limits

* `near` is asked for, not shown, and it doesn't ask that use go by news only: use that knows the answer has it too. For use that goes by news it holds with `=` for `m = (mean of θ given what was seen) / c`, with normal prior and noise (by hand), but then `m` has no bound and `short` asks for one. By hand again: cut the normal prior to the ball `|θ| ≤ c (1 - √(u D))` and act on the mean of THAT belief. It lies in the ball, and cutting a normal to a convex set doesn't raise its covariance, so both hold. Cutting only the act isn't enough where the ball doesn't hold the best one: there the error stays.
* `h` ranges over finitely many cases, which a normal law doesn't.
* The return is one hill in the act with a known bend `c`, the same all ways, and the act shows `θ ⬝ a` plus noise 1. `u` is fit to `T` and given.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace LostReturn
open LessToLearn AnyLife CheapForecast

variable {d S H : Type*} [Fintype d] [DecidableEq d] [Fintype S] [DecidableEq S] [Fintype H] {T : ℕ}

/-- The return of an act, in the mean. -/
noncomputable def gets (c : ℝ) (θ a : d → ℝ) : ℝ := θ ⬝ᵥ a - c / 2 * (a ⬝ᵥ a)

/-- What an act loses beside the best. -/
noncomputable def lost (c : ℝ) (θ a : d → ℝ) : ℝ := gets c θ (c⁻¹ • θ) - gets c θ a

theorem lost_eq {c : ℝ} (c0 : 0 < c) (θ a : d → ℝ) : lost c θ a = 1 / (2 * c) * ((c • a - θ) ⬝ᵥ (c • a - θ)) := by
  unfold lost gets
  simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm a θ]
  field_simp; ring

/-- **A departure adds its price and no more.** -/
theorem departing [Nonempty S] (c : ℝ) (θ m : d → ℝ) {w : S → d → ℝ} (nought : ∑ s, w s = 0) {r : ℝ} (long : ∀ s, w s ⬝ᵥ w s = r) :
    (Fintype.card S : ℝ)⁻¹ * ∑ s, lost c θ (m + w s) = lost c θ m + c / 2 * r := by
  have n : (Fintype.card S : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have z : ∀ x : d → ℝ, ∑ s, x ⬝ᵥ w s = 0 := fun x => by rw [← dotProduct_sum, nought, dotProduct_zero]
  have e : ∀ s, lost c θ (m + w s) = lost c θ m + c / 2 * r - θ ⬝ᵥ w s + c * (m ⬝ᵥ w s) := fun s => by
    unfold lost gets
    rw [dotProduct_add, dotProduct_add, add_dotProduct, add_dotProduct, long, dotProduct_comm (w s) m]; ring
  simp only [e, sum_add_distrib, sum_sub_distrib, ← mul_sum, z, sum_const, card_univ, nsmul_eq_mul]
  field_simp; ring

/-- **What a whole life loses.** -/
theorem whole_life [Nonempty d] {l c : ℝ} (l0 : 0 < l) (c0 : 0 < c) (T0 : 0 < T) {q : H → ℝ} (q0 : ∀ h, 0 ≤ q h) (q1 : ∑ h, q h = 1) (θ : H → d → ℝ)
    {m : H → ℕ → (Fin T → d × Bool) → d → ℝ} (hm : ∀ h, ByPast (m h)) {u : ℝ} (hu : u = √(4 * (Fintype.card d / l + (1 + Real.log T)) / (2 * c ^ 2 * T)))
    (short : ∀ h ω t, act (m h) (side d u) ω t ⬝ᵥ act (m h) (side d u) ω t ≤ 1)
    (near : ∀ t < T, ∑ h, q h * mean (fun ω => (c • m h t ω - θ h) ⬝ᵥ (c • m h t ω - θ h)) ≤ ∑ h, q h * mean (left l (m h) (side d u) t)) :
    ∑ h, q h * ∑ t ∈ range T, mean (fun ω => lost c (θ h) (act (m h) (side d u) ω t))
      ≤ 1 / (2 * c) * (2 * Fintype.card d * √(2 * c ^ 2 * T * (Fintype.card d / l + (1 + Real.log T))) + Fintype.card d / l) := by
  have u0 : 0 ≤ u := by rw [hu]; positivity
  have n : (Fintype.card (Fin T → d × Bool) : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have k0 : 0 ≤ 1 / (2 * c) := by positivity
  have one_turn : ∀ h, ∀ t < T, mean (fun ω => lost c (θ h) (act (m h) (side d u) ω t))
      = 1 / (2 * c) * mean (fun ω => (c • m h t ω - θ h) ⬝ᵥ (c • m h t ω - θ h)) + c / 2 * (u * Fintype.card d) := fun h t ht => by
    rw [← redraw ⟨t, ht⟩]
    simp only [act_drawn (hm h) ht]
    simp only [departing c (θ h) _ (side_nought u) (side_long u0)]
    simp only [lost_eq c0]
    unfold mean
    simp only [mul_add, sum_add_distrib, mul_sum]
    congr 1
    · exact sum_congr rfl fun _ _ => by ring
    · rw [sum_const, card_univ, nsmul_eq_mul, ← mul_assoc, mul_inv_cancel₀ n, one_mul]
  have each : ∀ t ∈ range T, ∑ h, q h * mean (fun ω => lost c (θ h) (act (m h) (side d u) ω t))
      ≤ ∑ h, q h * (1 / (2 * c) * (2 * c ^ 2 / 2 * (u * Fintype.card d) + mean (left l (m h) (side d u) t))) := fun t ht => by
    have ht := mem_range.1 ht
    have e1 : ∑ h, q h * mean (fun ω => lost c (θ h) (act (m h) (side d u) ω t))
        = 1 / (2 * c) * ∑ h, q h * mean (fun ω => (c • m h t ω - θ h) ⬝ᵥ (c • m h t ω - θ h)) + c / 2 * (u * Fintype.card d) := by
      rw [sum_congr rfl fun h _ => by rw [one_turn h t ht, mul_add], sum_add_distrib, ← sum_mul, q1, one_mul, mul_sum]
      congr 1; exact sum_congr rfl fun _ _ => by ring
    have e2 : ∑ h, q h * (1 / (2 * c) * (2 * c ^ 2 / 2 * (u * Fintype.card d) + mean (left l (m h) (side d u) t)))
        = 1 / (2 * c) * ∑ h, q h * mean (left l (m h) (side d u) t) + c / 2 * (u * Fintype.card d) := by
      have : ∀ h, q h * (1 / (2 * c) * (2 * c ^ 2 / 2 * (u * Fintype.card d) + mean (left l (m h) (side d u) t)))
          = 1 / (2 * c) * (q h * mean (left l (m h) (side d u) t)) + q h * (c / 2 * (u * Fintype.card d)) := fun h => by field_simp; ring
      rw [sum_congr rfl fun h _ => this h, sum_add_distrib, ← sum_mul, q1, one_mul, mul_sum]
    rw [e1, e2]
    exact add_le_add_left (mul_le_mul_of_nonneg_left (near t ht) k0) _
  have swap : ∀ f : H → ℕ → ℝ, ∑ h, q h * ∑ t ∈ range T, f h t = ∑ t ∈ range T, ∑ h, q h * f h t := fun f => by
    simp only [mul_sum]; exact sum_comm
  rw [swap]
  refine (sum_le_sum each).trans ?_
  rw [← swap]
  have a := sum_le_sum fun h (_ : h ∈ (univ : Finset H)) => mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (FastThenSlow.life l0 (by positivity : 0 < 2 * c ^ 2) T0 (hm h) hu (short h)) k0) (q0 h)
  rw [← sum_mul, q1, one_mul] at a
  simpa only [mul_sum] using a

end LostReturn
end Bamdp
#print axioms Bamdp.LostReturn.lost_eq
#print axioms Bamdp.LostReturn.departing
#print axioms Bamdp.LostReturn.whole_life
